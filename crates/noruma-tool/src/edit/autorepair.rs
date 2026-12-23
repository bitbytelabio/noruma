//! Syntax auto-repair: when an edit breaks a file that parsed before it, ask a model to fix the
//! smallest broken region (port of omp `edit/auto-repair.ts`).

use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_llm::provider::Provider;
use noruma_llm::types::{CompletionRequest, Message};
use noruma_syntax::parses_cleanly;
use regex::Regex;
use similar::TextDiff;

use super::env::EditEnv;
use super::fuzzy::diff_line_runs;
use super::write::{PlannedWrite, commit, display_path};
use crate::tool::ToolContext;

/// Context lines around the reverted hunks.
const CONTEXT: usize = 6;
/// Largest region sent for repair.
const MAX_REGION: usize = 150;
/// Hunk count up to which pairs are tried.
const PAIR_LIMIT: usize = 24;
const ATTEMPTS: usize = 2;
const MAX_TOKENS: u32 = 8192;
const TIMEOUT: Duration = Duration::from_secs(60);

fn parses(path: &Path, text: &str) -> bool {
    let code = if text.is_empty() { "\n" } else { text };
    parses_cleanly(path, code) == Some(true)
}

/// A changed region of a before→after line diff (half-open line ranges).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hunk {
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
}

fn hunks(a: &str, b: &str) -> Vec<Hunk> {
    let mut out: Vec<Hunk> = Vec::new();
    let (mut o, mut t) = (0, 0);
    for run in diff_line_runs(a, b) {
        if !run.added && !run.removed {
            o += run.count;
            t += run.count;
            continue;
        }
        let f = if run.removed { run.count } else { 0 };
        let g = if run.added { run.count } else { 0 };
        match out.last_mut() {
            Some(h) if h.a_end == o && h.b_end == t => {
                h.a_end += f;
                h.b_end += g;
            }
            _ => out.push(Hunk {
                a_start: o,
                a_end: o + f,
                b_start: t,
                b_end: t + g,
            }),
        }
        o += f;
        t += g;
    }
    out
}

/// `b` with the chosen hunks reverted to `a`'s lines.
fn revert(a: &[&str], b: &[&str], hs: &[Hunk], pick: &[usize]) -> String {
    let mut sorted = pick.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<&str> = Vec::with_capacity(b.len());
    let mut at = 0;
    for i in sorted {
        let h = hs[i];
        out.extend_from_slice(&b[at..h.b_start]);
        out.extend_from_slice(&a[h.a_start..h.a_end]);
        at = h.b_end;
    }
    out.extend_from_slice(&b[at..]);
    out.join("\n")
}

/// Smallest hunk set whose revert makes the file parse: singles, then pairs (bounded), then a
/// greedy peel that re-applies hunks one at a time while the file keeps parsing.
fn culprit_hunks(path: &Path, a: &[&str], b: &[&str], hs: &[Hunk]) -> Option<Vec<usize>> {
    let n = hs.len();
    if n == 0 {
        return None;
    }
    let ok = |pick: &[usize]| parses(path, &revert(a, b, hs, pick));
    for i in 0..n {
        if ok(&[i]) {
            return Some(vec![i]);
        }
    }
    if n <= PAIR_LIMIT {
        for i in 0..n {
            for j in i + 1..n {
                if ok(&[i, j]) {
                    return Some(vec![i, j]);
                }
            }
        }
    }
    let mut keep: Vec<usize> = (0..n).collect();
    for i in 0..n {
        let trial: Vec<usize> = keep.iter().copied().filter(|&k| k != i).collect();
        if ok(&trial) {
            keep = trial;
        }
    }
    // Reverting every remaining hunk must parse; an empty set means the pre-image is broken.
    if keep.is_empty() || !ok(&keep) {
        return None;
    }
    Some(keep)
}

/// The localized broken region plus its parseable pre-image reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepairRegion {
    /// Replaced line span `[b_start, b_end)` in the broken file.
    pub b_start: usize,
    pub b_end: usize,
    /// The broken region as it exists on disk.
    pub broken_text: String,
    /// Post-image context with culprit hunks reverted; splicing it restores the parse.
    pub reference_text: String,
    /// Tree-sitter language name of the file.
    pub language: String,
}

/// Localizes the parse breakage of `prev → next` to at most `MAX_REGION` (150) lines.
pub fn compute_repair_region(path: &Path, prev: &str, next: &str) -> Option<RepairRegion> {
    let a: Vec<&str> = prev.split('\n').collect();
    let b: Vec<&str> = next.split('\n').collect();
    let hs = hunks(prev, next);
    let mut culprits: Vec<Hunk> = culprit_hunks(path, &a, &b, &hs)?
        .into_iter()
        .map(|i| hs[i])
        .collect();
    culprits.sort_by_key(|h| h.b_start);
    let (first, last) = (culprits[0], culprits[culprits.len() - 1]);
    let start = first.b_start.saturating_sub(CONTEXT);
    let end = (last.b_end + CONTEXT).min(b.len());
    if end - start > MAX_REGION {
        return None;
    }
    let mut reference: Vec<&str> = Vec::new();
    let mut at = start;
    for h in &culprits {
        reference.extend_from_slice(&b[at..h.b_start]);
        reference.extend_from_slice(&a[h.a_start..h.a_end]);
        at = h.b_end;
    }
    reference.extend_from_slice(&b[at..end]);
    Some(RepairRegion {
        b_start: start,
        b_end: end,
        broken_text: b[start..end].join("\n"),
        reference_text: reference.join("\n"),
        language: noruma_syntax::language_name(path).unwrap_or_else(|| "source".into()),
    })
}

/// Re-indents a candidate by trimmed-line alignment: candidate lines equal to a source line
/// modulo whitespace take the source line verbatim.
fn realign_to_source(src: &[&str], candidate: &str) -> String {
    let out: Vec<&str> = candidate.split('\n').collect();
    let st: Vec<&str> = src.iter().copied().map(str::trim).collect();
    let ot: Vec<&str> = out.iter().copied().map(str::trim).collect();
    let mut merged: Vec<&str> = Vec::new();
    let (mut si, mut oi) = (0, 0);
    for run in diff_line_runs(&st.join("\n"), &ot.join("\n")) {
        if !run.added && !run.removed {
            merged.extend_from_slice(&src[si..si + run.count]);
            si += run.count;
            oi += run.count;
        } else if run.removed {
            si += run.count;
        } else {
            merged.extend_from_slice(&out[oi..oi + run.count]);
            oi += run.count;
        }
    }
    merged.join("\n")
}

/// Strips one wrapping markdown code fence.
fn strip_fence(s: &str) -> &str {
    static FENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^```[^\n]*\n([\s\S]*?)\n?```$").expect("fixed pattern compiles")
    });
    let t = s.trim();
    FENCE
        .captures(t)
        .and_then(|c| c.get(1))
        .map_or(t, |m| m.as_str())
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn splice(b: &[&str], r: &RepairRegion, candidate: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    out.extend_from_slice(&b[..r.b_start]);
    out.extend(candidate.split('\n'));
    out.extend_from_slice(&b[r.b_end..]);
    out.join("\n")
}

/// The repair prompt (omp `edit/auto-repair.md`).
fn prompt(r: &RepairRegion, previous: Option<&str>) -> String {
    let lang = &r.language;
    let mut s = format!(
        "An automated edit just modified a region of a {lang} file and the file no longer parses. The BEFORE region parsed; the AFTER region contains the syntax error.\n\nBEFORE (valid {lang}):\n```\n{}\n```\n\nAFTER (broken):\n```\n{}\n```\n\nTask: output the corrected AFTER region. Keep the intended change from BEFORE to AFTER; fix ONLY the syntax error (e.g. stray/missing braces, duplicated or truncated lines). Do not revert the intended change. Output only the corrected code, no commentary, no code fence.",
        r.reference_text, r.broken_text
    );
    if let Some(p) = previous {
        s.push_str(&format!(
            "\n\nA previous attempt produced the following, and the file STILL did not parse after splicing it in place of the AFTER region. Produce a better correction. Reproduce the surrounding context lines of AFTER exactly (including leading whitespace); the output replaces the AFTER region line-for-line.\n\nPREVIOUS ATTEMPT (rejected):\n```\n{p}\n```"
        ));
    }
    s.push('\n');
    s
}

/// A successful region repair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionRepair {
    /// The full repaired file text.
    pub content: String,
    pub region: RepairRegion,
    /// Completions consumed (1 = first shot, 2 = feedback retry).
    pub attempts: usize,
}

/// Repairs one parse regression with `complete` (prompt → reply; `None` aborts). Accepts the
/// first candidate (realigned against the broken region or the reference, or verbatim) that
/// is not a revert of the intended change and makes the whole file parse. One feedback retry.
pub async fn repair_parse_regression<F, Fut>(
    path: &Path,
    prev: &str,
    next: &str,
    mut complete: F,
) -> Option<RegionRepair>
where
    F: FnMut(String) -> Fut,
    Fut: Future<Output = Option<String>>,
{
    let region = compute_repair_region(path, prev, next)?;
    let b: Vec<&str> = next.split('\n').collect();
    let reference_norm = collapse_ws(&region.reference_text);
    let mut previous: Option<String> = None;
    for attempt in 1..=ATTEMPTS {
        let reply = complete(prompt(&region, previous.as_deref())).await?;
        let candidate = strip_fence(&reply).to_owned();
        let reference_lines: Vec<&str> = region.reference_text.split('\n').collect();
        let mut seen = HashSet::new();
        let variants = [
            realign_to_source(&b[region.b_start..region.b_end], &candidate),
            realign_to_source(&reference_lines, &candidate),
            candidate.clone(),
        ];
        for v in variants {
            if !seen.insert(v.clone()) || collapse_ws(&v) == reference_norm {
                continue;
            }
            let content = splice(&b, &region, &v);
            if parses(path, &content) {
                return Some(RegionRepair {
                    content,
                    region,
                    attempts: attempt,
                });
            }
        }
        previous = Some(candidate);
    }
    None
}

async fn ask(provider: &dyn Provider, ctx: &Ctx, body: String) -> Option<String> {
    let (child, cancel) = ctx.with_timeout(TIMEOUT);
    let req = CompletionRequest {
        messages: vec![Message::user_text(body)],
        max_tokens: Some(MAX_TOKENS),
        ..CompletionRequest::default()
    };
    let res = tokio::select! {
        r = provider.complete(&child, req) => r.ok(),
        () = child.done() => None,
    };
    cancel.cancel();
    res.map(|c| c.message.text())
}

fn warning(rel: &str) -> String {
    format!(
        "Warning: {rel} no longer parses after this edit. The change was applied; re-read the edited region and fix the syntax, or revert if unintended."
    )
}

/// Checks every written file; returns notes to append to the tool result. A file that parsed
/// before and fails after is repaired when a provider is configured, else flagged.
pub async fn check(
    env: &EditEnv,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
    files: &[PlannedWrite],
) -> Vec<String> {
    let mut notes = Vec::new();
    for w in files {
        let (Some(before), Some(after)) = (&w.before, &w.after) else {
            continue;
        };
        let before_ok = parses_cleanly(&w.path, before) == Some(true);
        if !before_ok || parses_cleanly(&w.path, after) != Some(false) {
            continue;
        }
        let rel = display_path(tc, &w.path);
        let provider = env
            .settings()
            .auto_repair
            .enabled
            .then(|| env.repair_provider())
            .flatten();
        let Some(provider) = provider else {
            notes.push(warning(&rel));
            continue;
        };
        let fixed =
            repair_parse_regression(&w.path, before, after, |p| ask(provider.as_ref(), ctx, p))
                .await
                .map(|r| r.content);
        let Some(fixed) = fixed else {
            notes.push(warning(&rel));
            continue;
        };
        // Fails when the file changed while the model was at work.
        let repaired = PlannedWrite {
            before: Some(after.clone()),
            after: Some(fixed.clone()),
            move_from: None,
            ..w.clone()
        };
        if let Err(e) = commit(env, vec![repaired]) {
            notes.push(format!("{} (no automatic repair: {e})", warning(&rel)));
            continue;
        }
        let tag_header = if env.hashline() {
            let tag = super::hashline::format::compute_file_hash(&fixed);
            format!(
                "\nUpdated header: {}",
                super::hashline::format::format_hashline_header(&rel, &tag)
            )
        } else {
            String::new()
        };
        let diff = TextDiff::from_lines(after.as_str(), fixed.as_str())
            .unified_diff()
            .context_radius(3)
            .header(&rel, &rel)
            .to_string();
        notes.push(format!(
            "Note: {rel} stopped parsing after this edit; an automatic syntax repair was applied on top:{tag_header}\n{}\nReview the repaired region; adjust it if the repair guessed wrong.",
            diff.trim_end()
        ));
    }
    notes
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;

    use super::*;
    use crate::edit::settings::EditSettings;
    use crate::edit::test_support::{FakeProvider, TestDir, call};

    // Ported from omp v18.0.5 `packages/coding-agent/src/edit/auto-repair.test.ts`.

    const PATH: &str = "/repo/src/sample.ts";

    fn path() -> &'static Path {
        Path::new(PATH)
    }

    fn source_parses(text: &str) -> bool {
        parses(path(), text)
    }

    /// A parseable base file with distinct sections so multi-hunk edits stay apart.
    fn base() -> String {
        let mut lines = vec![
            "export function alpha(a: number): number {".to_owned(),
            "\treturn a + 1;".into(),
            "}".into(),
            String::new(),
        ];
        lines.extend((0..10).map(|i| format!("export const pad{i} = {i};")));
        lines.extend([
            String::new(),
            "export function beta(b: number): number {".into(),
            "\tconst doubled = b * 2;".into(),
            "\treturn doubled;".into(),
            "}".into(),
            String::new(),
        ]);
        lines.extend((0..10).map(|i| format!("export const tail{i} = {i};")));
        lines.extend([
            String::new(),
            "export function gamma(c: number): number {".into(),
            "\treturn c - 1;".into(),
            "}".into(),
        ]);
        lines.join("\n")
    }

    fn broken() -> String {
        base().replace("const doubled = b * 2;", "const doubled = (b * 2;")
    }

    /// The fenced block following `marker` in a built prompt.
    fn fenced_after(built: &str, marker: &str) -> String {
        built
            .split(marker)
            .nth(1)
            .and_then(|rest| rest.split("```").nth(1))
            .expect("prompt section")
            .trim()
            .to_owned()
    }

    #[test]
    fn compute_repair_region_isolates_the_breaking_hunk() {
        let next = base()
            .replace("return a + 1;", "return a + 2;")
            .replace("const doubled = b * 2;", "const doubled = (b * 2;");
        assert!(!source_parses(&next));
        let region = compute_repair_region(path(), &base(), &next).expect("region");
        assert!(!region.broken_text.contains("return a + 2;"));
        assert!(region.broken_text.contains("(b * 2;"));
        assert_eq!(region.language, "typescript");
        let lines: Vec<&str> = next.split('\n').collect();
        let mut spliced: Vec<&str> = lines[..region.b_start].to_vec();
        spliced.extend(region.reference_text.split('\n'));
        spliced.extend_from_slice(&lines[region.b_end..]);
        assert!(source_parses(&spliced.join("\n")));
    }

    #[test]
    fn compute_repair_region_rejects_oversized_spans() {
        let body: Vec<String> = (0..200).map(|i| format!("\tconst v{i} = {i};")).collect();
        let body = body.join("\n");
        let prev = format!("export function big(): void {{\n{body}\n}}\n");
        let next = format!(
            "export function big(: void {{\n{}\n}}\n",
            body.replace("const", "let")
        );
        assert!(source_parses(&prev));
        assert!(!source_parses(&next));
        assert_eq!(compute_repair_region(path(), &prev, &next), None);
    }

    #[tokio::test]
    async fn accepts_a_candidate_that_keeps_the_intended_change() {
        let repair = repair_parse_regression(path(), &base(), &broken(), |built| async move {
            assert!(built.contains("(b * 2;"));
            assert!(built.contains("const doubled = b * 2;"));
            Some(fenced_after(&built, "AFTER (broken):").replace("(b * 2;", "(b * 2);"))
        })
        .await
        .expect("repaired");
        assert_eq!(repair.attempts, 1);
        assert!(source_parses(&repair.content));
        assert!(repair.content.contains("const doubled = (b * 2);"));
        assert!(
            repair
                .content
                .contains("export function alpha(a: number): number {")
        );
    }

    #[tokio::test]
    async fn rejects_a_revert_candidate() {
        let calls = Cell::new(0);
        let repair = repair_parse_regression(path(), &base(), &broken(), |built| {
            calls.set(calls.get() + 1);
            async move { Some(fenced_after(&built, "BEFORE (valid typescript):")) }
        })
        .await;
        assert_eq!(repair, None);
        assert_eq!(calls.get(), 2);
    }

    #[tokio::test]
    async fn rescues_a_candidate_that_lost_its_indentation() {
        let repair = repair_parse_regression(path(), &base(), &broken(), |built| async move {
            let region = fenced_after(&built, "AFTER (broken):").replace("(b * 2;", "(b * 2);");
            Some(
                region
                    .split('\n')
                    .map(str::trim_start)
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        })
        .await
        .expect("repaired");
        assert!(source_parses(&repair.content));
        assert!(repair.content.contains("\treturn doubled;"));
        assert!(repair.content.contains("\treturn a + 1;"));
        assert!(repair.content.contains("(b * 2);"));
    }

    #[tokio::test]
    async fn feeds_the_failed_attempt_back() {
        let calls = Cell::new(0);
        let repair = repair_parse_regression(path(), &base(), &broken(), |built| {
            calls.set(calls.get() + 1);
            let n = calls.get();
            async move {
                if n == 1 {
                    return Some("const doubled = (b * 2;".to_owned());
                }
                assert!(built.contains("PREVIOUS ATTEMPT (rejected):"));
                assert!(built.contains("const doubled = (b * 2;"));
                Some(fenced_after(&built, "AFTER (broken):").replace("(b * 2;", "(b * 2);"))
            }
        })
        .await
        .expect("repaired on retry");
        assert_eq!(repair.attempts, 2);
        assert!(source_parses(&repair.content));
    }

    #[tokio::test]
    async fn gives_up_after_the_retry() {
        let repair = repair_parse_regression(path(), &base(), &broken(), |_| async {
            Some("const doubled = (b * 2; // still broken".to_owned())
        })
        .await;
        assert_eq!(repair, None);
    }

    // noruma-specific: the edit tools run the repair and report it.

    #[tokio::test]
    async fn edit_dropping_brace_is_repaired() {
        let d = TestDir::new("autorepair");
        d.write("lib.rs", "fn a() {\n    let x = 1;\n}\n\nfn b() {}\n");
        let fixed_region = "fn a() {\n    let x = 2;\n}\n\nfn b() {}\n";
        let provider = Arc::new(FakeProvider::new(move |_| Ok(fixed_region.to_owned())));
        let env = EditEnv::new(EditSettings::default(), Some(provider));
        let tools = crate::edit::tools::replace_tools(&env);
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"lib.rs","old_string":"    let x = 1;\n}","new_string":"    let x = 2;"}),
        )
        .await;
        let body = out.flatten();
        assert!(body.contains("Note: lib.rs stopped parsing after this edit; an automatic syntax repair was applied on top"), "{body}");
        let now = d.read("lib.rs");
        assert_eq!(
            parses_cleanly(Path::new("lib.rs"), &now),
            Some(true),
            "{now}"
        );
        assert!(now.contains("let x = 2;"));
    }

    #[tokio::test]
    async fn no_provider_warns() {
        let d = TestDir::new("autorepair-warn");
        d.write("lib.rs", "fn a() {\n}\n");
        let env = EditEnv::new(EditSettings::default(), None);
        let tools = crate::edit::tools::replace_tools(&env);
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"lib.rs","old_string":"}","new_string":""}),
        )
        .await;
        assert!(
            out.flatten()
                .contains("Warning: lib.rs no longer parses after this edit.")
        );
    }

    /// The repair model takes seconds; what someone else wrote meanwhile is not overwritten.
    #[tokio::test]
    async fn repair_does_not_overwrite_a_newer_change() {
        let d = TestDir::new("autorepair-race");
        d.write("lib.rs", "fn a() {\n    let x = 1;\n}\n\nfn b() {}\n");
        let path = d.path("lib.rs");
        let provider = Arc::new(FakeProvider::new(move |_| {
            std::fs::write(&path, "// rewritten by someone else\n").unwrap();
            Ok("fn a() {\n    let x = 2;\n}\n\nfn b() {}\n".to_owned())
        }));
        let env = EditEnv::new(EditSettings::default(), Some(provider));
        let tools = crate::edit::tools::replace_tools(&env);
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"lib.rs","old_string":"    let x = 1;\n}","new_string":"    let x = 2;"}),
        )
        .await;
        assert_eq!(d.read("lib.rs"), "// rewritten by someone else\n");
        assert!(
            out.flatten().contains("no longer parses"),
            "{}",
            out.flatten()
        );
    }
}
