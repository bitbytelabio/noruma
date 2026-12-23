//! Find: semantic code search. A lexical pre-rank narrows the tree, then a judge model scores
//! file names, keyword sketches, and finally full passages (port of omp `tools/jfind/cascade`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use noruma_llm::context::Ctx;
use noruma_llm::provider::Provider;
use noruma_llm::types::{CompletionRequest, Message};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::edit::write::display_path;
use crate::error::Result;
use crate::helpers::{capture, resolve_path};
use crate::input::decode;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, error_result, run_fn, text,
};
use crate::walk::{PathSpec, WalkOpts, default_root, walk_files_until};

/// Find configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct FindOptions {
    /// Key into the host's model table for the judge; empty uses the session provider.
    pub model: String,
    /// Minimum judge probability for a hit.
    pub threshold: f64,
    /// Wall-clock budget for one search.
    pub timeout: Duration,
}

impl Default for FindOptions {
    fn default() -> Self {
        FindOptions {
            model: String::new(),
            threshold: 0.2,
            timeout: Duration::from_secs(90),
        }
    }
}

const FILENAME_BATCH: usize = 64;
const CANDIDATES: usize = 128;
const READ_FILES: usize = 20;
const PASSAGES_PER_FILE: usize = 24;
const PASSAGE_MAX_BYTES: usize = 8192;
const PASSAGE_LINES: usize = 40;
const SKETCH_BYTES: usize = 384;
const SKETCH_BATCH: usize = 48;
const SKETCH_KEEP: f64 = 0.45;
const VERIFY_MAX: usize = 40;
const VERIFY_BATCH_BYTES: usize = 24576;
const CONCURRENCY: usize = 16;
const FILE_MAX_BYTES: u64 = 4 * 1024 * 1024;
const FALLBACK_LINES: usize = 20;
const RANGES_PER_HIT: usize = 3;

const JUDGE_SYSTEM: &str = "You are a relevance judge for code search. For each numbered item, estimate the probability (0 to 1) that it implements or directly answers the query. Reply with only JSON: {\"answers\":[{\"id\":<int>,\"p\":<float>}]}";

const STOPWORDS: &[&str] = &[
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "when",
    "what",
    "where",
    "which",
    "how",
    "does",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
    "not",
    "but",
    "all",
    "any",
    "can",
    "will",
    "its",
    "use",
    "used",
    "using",
    "get",
    "set",
    "file",
    "files",
    "code",
    "function",
    "functions",
    "method",
    "class",
    "find",
    "implement",
    "implements",
    "implementation",
];

const SKIP_DIRS: [&str; 10] = [
    "dist",
    "build",
    "out",
    "target",
    "node_modules",
    "vendor",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
];

/// Semantic search judged by `judge`.
#[must_use]
pub fn find_tool(judge: Arc<dyn Provider>, opts: FindOptions) -> Tool {
    build(Spec {
        name: "Find".into(),
        description: "Semantic search: describe behavior, get the files and line ranges that implement it, scored 0-1 by a judge model. Use Grep for known literals.".into(),
        prompt: "Describe what the code does in plain language; put identifiers you expect to appear in grep_keywords. Scores are comparable probabilities; below ~0.4 is weak evidence.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "query",
                        prop("string", "plain-language description of the behavior to locate"),
                    ),
                    (
                        "grep_keywords",
                        Value::Object(map([
                            ("type", s("array")),
                            ("description", s("Likely verbatim terms; may be empty.")),
                            ("items", Value::Object(map([("type", s("string"))]))),
                        ])),
                    ),
                    ("path", prop("string", "Directory or file to search (default working directory).")),
                ])),
            ),
            ("required", any_strings(&["query", "grep_keywords"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(move |ctx, input, tc| {
            let judge = Arc::clone(&judge);
            let opts = opts.clone();
            Box::pin(async move { run_find(judge, &opts, ctx, input, tc).await })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FindIn {
    query: String,
    grep_keywords: Vec<String>,
    path: String,
}

/// Query terms: explicit keywords plus content words of the query, lowercase and unique.
fn keywords(query: &str, extra: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let explicit = extra.iter().map(|k| k.trim().to_lowercase());
    let words = query
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|w| w.chars().count() >= 3 && !STOPWORDS.contains(&w.as_str()));
    for k in explicit.chain(words) {
        if !k.is_empty() && seen.insert(k.clone()) {
            out.push(k);
        }
    }
    out
}

/// Credential files and directories never sent to the judge.
fn secret_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.starts_with(".env")
        || ["id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"]
            .iter()
            .any(|k| n.starts_with(k))
        || [".pem", ".key", ".p12", ".pfx", ".tfvars", ".kdbx"]
            .iter()
            .any(|ext| n.ends_with(ext))
        || matches!(
            n.as_str(),
            ".netrc"
                | ".npmrc"
                | ".pypirc"
                | "credentials"
                | ".ssh"
                | ".aws"
                | ".gnupg"
                | ".docker"
        )
}

/// No component of `path` names a credential file or directory.
fn not_secret(path: &Path) -> bool {
    !path
        .components()
        .any(|c| secret_name(&c.as_os_str().to_string_lossy()))
}

/// Outside build/vendor directories (checked on the path relative to the search root).
fn eligible(rel: &str) -> bool {
    let mut parts = rel.split('/').peekable();
    while let Some(p) = parts.next() {
        if parts.peek().is_some() && SKIP_DIRS.contains(&p) {
            return false;
        }
    }
    true
}

fn read_text(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > FILE_MAX_BYTES {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    if super::files::is_binary(&data) {
        return None;
    }
    Some(String::from_utf8_lossy(&data).into_owned())
}

/// A candidate file.
struct Cand {
    path: PathBuf,
    rel: String,
    lex: f64,
    name_p: Option<f64>,
}

/// A window of consecutive lines, 1-based inclusive.
#[derive(Clone)]
struct Passage {
    file: usize,
    start: usize,
    end: usize,
    text: String,
    hits: Vec<(usize, String)>,
}

impl Passage {
    fn numbered(&self) -> String {
        self.text
            .split('\n')
            .enumerate()
            .map(|(i, l)| format!("{}: {l}", self.start + i))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn sketch(&self) -> String {
        let mut s = String::new();
        for (n, l) in &self.hits {
            let line = format!("{n}: {}\n", l.trim());
            if s.len() + line.len() > SKETCH_BYTES {
                let room = SKETCH_BYTES.saturating_sub(s.len());
                s.push_str(&line[..super::helpers::char_safe_len(&line, room)]);
                break;
            }
            s.push_str(&line);
        }
        s.trim_end().to_owned()
    }

    fn snippet(&self) -> String {
        let first = self
            .text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or_default();
        let cut = super::helpers::char_safe_len(first, 100);
        first[..cut].to_owned()
    }
}

/// The part of a line around its first keyword that a sketch has room for; `None` when no keyword
/// is in it.
fn keyword_window(line: &str, kws: &[String]) -> Option<String> {
    let low = line.to_lowercase();
    let at = kws.iter().filter_map(|k| low.find(k.as_str())).min()?;
    if line.len() <= SKETCH_BYTES {
        return Some(line.to_owned());
    }
    // Lowercasing may move offsets a little; the window is wide enough for that.
    let start = line.floor_char_boundary(at.saturating_sub(SKETCH_BYTES / 4));
    let end = line.floor_char_boundary(start + SKETCH_BYTES);
    Some(line[start..end].to_owned())
}

/// Cuts `content` into windows of at most [`PASSAGE_LINES`] lines and [`PASSAGE_MAX_BYTES`]
/// bytes. A longer line (a minified bundle is a single one) becomes several windows.
fn passages(file: usize, content: &str, kws: &[String]) -> Vec<Passage> {
    let body = content.strip_suffix('\n').unwrap_or(content);
    let lines: Vec<&str> = body.split('\n').collect();
    let mut out = Vec::new();
    let mut push = |start: usize, end: usize, text: String, hits: Vec<(usize, String)>| {
        if !text.trim().is_empty() {
            out.push(Passage {
                file,
                start,
                end,
                text,
                hits,
            });
        }
    };
    let mut i = 0;
    while i < lines.len() {
        if lines[i].len() > PASSAGE_MAX_BYTES {
            let mut rest = lines[i];
            i += 1;
            while !rest.is_empty() {
                let (part, tail) = rest.split_at(rest.floor_char_boundary(PASSAGE_MAX_BYTES));
                rest = tail;
                let hits = keyword_window(part, kws).map(|w| (i, w));
                push(i, i, part.to_owned(), hits.into_iter().collect());
            }
            continue;
        }
        let start = i;
        let mut bytes = 0;
        let mut hits = Vec::new();
        while i < lines.len() && i - start < PASSAGE_LINES {
            let l = lines[i];
            if bytes + l.len() > PASSAGE_MAX_BYTES {
                break;
            }
            bytes += l.len() + 1;
            hits.extend(keyword_window(l, kws).map(|w| (i + 1, w)));
            i += 1;
        }
        push(start + 1, i, lines[start..i].join("\n"), hits);
    }
    out
}

#[derive(Default)]
struct Stats {
    requests: AtomicUsize,
    failed: AtomicUsize,
    unanswered: AtomicUsize,
    tokens: AtomicU64,
}

struct Judge<'a> {
    provider: &'a dyn Provider,
    ctx: Ctx,
    query: &'a str,
    stats: Stats,
}

fn parse_answers(reply: &str, n: usize) -> Vec<Option<f64>> {
    #[derive(Deserialize)]
    struct Answer {
        id: i64,
        p: f64,
    }
    #[derive(Deserialize)]
    struct Answers {
        answers: Vec<Answer>,
    }
    let mut out = vec![None; n];
    for (start, _) in reply.match_indices('{') {
        let mut it = serde_json::Deserializer::from_str(&reply[start..]).into_iter::<Answers>();
        if let Some(Ok(a)) = it.next() {
            for ans in a.answers {
                if let Ok(i) = usize::try_from(ans.id)
                    && i < n
                    && (0.0..=1.0).contains(&ans.p)
                {
                    out[i] = Some(ans.p);
                }
            }
            return out;
        }
    }
    out
}

impl Judge<'_> {
    /// Scores `items`; `None` for a failed request.
    async fn score(&self, kind: &str, items: &[String]) -> Option<Vec<Option<f64>>> {
        let mut body = format!("Query: {}\nKind: {kind}\nItems:\n", self.query);
        for (i, it) in items.iter().enumerate() {
            let _ = writeln!(body, "[{i}] {it}");
        }
        let req = CompletionRequest {
            system: vec![JUDGE_SYSTEM.to_owned()],
            messages: vec![Message::user_text(body)],
            max_tokens: Some(2048),
            temperature: Some(0.0),
            ..CompletionRequest::default()
        };
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        let res = tokio::select! {
            r = self.provider.complete(&self.ctx, req) => r.ok(),
            () = self.ctx.done() => None,
        };
        let Some(c) = res else {
            self.stats.failed.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.stats.tokens.fetch_add(
            c.usage.input_tokens.saturating_add(c.usage.output_tokens),
            Ordering::Relaxed,
        );
        let ps = parse_answers(&c.message.text(), items.len());
        let missing = ps.iter().filter(|p| p.is_none()).count();
        self.stats.unanswered.fetch_add(missing, Ordering::Relaxed);
        Some(ps)
    }

    async fn score_indexed(
        &self,
        i: usize,
        kind: &str,
        items: &[String],
    ) -> (usize, Option<Vec<Option<f64>>>) {
        (i, self.score(kind, items).await)
    }

    /// Scores every batch concurrently; results in input order.
    async fn score_batches(
        &self,
        kind: &str,
        batches: Vec<Vec<String>>,
    ) -> Vec<Option<Vec<Option<f64>>>> {
        // Boxed and collected up front: a lazy `map` closure in the stream type trips the
        // higher-ranked `Send` check of the tool's future.
        type Scored = (usize, Option<Vec<Option<f64>>>);
        let futs: Vec<futures::future::BoxFuture<'_, Scored>> = batches
            .iter()
            .enumerate()
            .map(|(i, b)| -> futures::future::BoxFuture<'_, Scored> {
                Box::pin(self.score_indexed(i, kind, b))
            })
            .collect();
        let mut out: Vec<(usize, Option<Vec<Option<f64>>>)> = futures::stream::iter(futs)
            .buffer_unordered(CONCURRENCY)
            .collect()
            .await;
        out.sort_by_key(|(i, _)| *i);
        out.into_iter().map(|(_, r)| r).collect()
    }

    fn timed_out(&self) -> bool {
        self.ctx.err().is_some()
    }
}

fn kb(n: usize) -> String {
    format!("{:.1} KB", n as f64 / 1024.0)
}

/// Hits per file: score and merged ranges `(start, end, p, snippet)`.
struct Hit {
    rel: String,
    score: f64,
    lines: usize,
    partial: bool,
    ranges: Vec<(usize, usize, f64, String)>,
}

async fn run_find(
    provider: Arc<dyn Provider>,
    opts: &FindOptions,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: FindIn = decode(input)?;
    let query = r#in.query.trim();
    if query.is_empty() {
        return Ok(error_result(
            "Error: `query` must be a non-empty description",
        ));
    }
    let started = Instant::now();
    let kws = keywords(query, &r#in.grep_keywords);
    let root = if r#in.path.trim().is_empty() {
        default_root(tc)
    } else {
        resolve_path(tc, r#in.path.trim())
    };
    let scope = if r#in.path.trim().is_empty() {
        String::new()
    } else {
        format!(" in {}", display_path(tc, &root))
    };
    let single_file = root.is_file();
    let (deadline_ctx, cancel) = ctx.with_timeout(opts.timeout);
    // The stage the deadline expired in, for the timeout message.
    let mut stage = None;
    let spec = PathSpec::root(root.clone());
    let opts_walk = WalkOpts {
        hidden: false,
        ..WalkOpts::default()
    };
    let out_of_time = || deadline_ctx.err().is_some();
    let files = match walk_files_until(tc, &spec, opts_walk, &[], &out_of_time) {
        Ok(f) => f,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };

    // Lexical pre-rank.
    let mut cands: Vec<Cand> = Vec::new();
    let mut counts: Vec<Vec<usize>> = Vec::new();
    for f in files {
        // Reading is synchronous; let other tasks of the runtime run in between.
        tokio::task::yield_now().await;
        if out_of_time() {
            break;
        }
        let rel = display_path(tc, &f.path);
        if !not_secret(Path::new(&f.rel)) || (!single_file && !eligible(&f.rel)) {
            continue;
        }
        let Some(content) = read_text(&f.path) else {
            continue;
        };
        let low = content.to_lowercase();
        counts.push(
            kws.iter()
                .map(|k| low.matches(k.as_str()).count())
                .collect(),
        );
        cands.push(Cand {
            path: f.path,
            rel,
            lex: 0.0,
            name_p: None,
        });
    }
    if out_of_time() {
        stage = Some("reading files");
    }
    let listed = cands.len();
    let n = listed as f64;
    let idf: Vec<f64> = (0..kws.len())
        .map(|k| {
            let df = counts.iter().filter(|c| c[k] > 0).count() as f64;
            (1.0 + n / (1.0 + df)).ln()
        })
        .collect();
    for (c, cnt) in cands.iter_mut().zip(&counts) {
        let rel_low = c.rel.to_lowercase();
        c.lex = kws
            .iter()
            .enumerate()
            .map(|(k, kw)| {
                let in_path = if rel_low.contains(kw.as_str()) {
                    3.0
                } else {
                    0.0
                };
                idf[k] * (cnt[k].min(5) as f64 + in_path)
            })
            .sum();
    }
    cands.sort_by(|a, b| b.lex.total_cmp(&a.lex).then_with(|| a.rel.cmp(&b.rel)));
    cands.truncate(CANDIDATES);

    let judge = Judge {
        provider: provider.as_ref(),
        ctx: deadline_ctx,
        query,
        stats: Stats::default(),
    };

    // Filename ranking picks the files to read.
    let mut scored_names = 0;
    let read_set: Vec<usize> = if single_file || cands.len() <= 2 {
        (0..cands.len()).collect()
    } else {
        let batches: Vec<Vec<String>> = cands
            .chunks(FILENAME_BATCH)
            .map(|c| c.iter().map(|x| x.rel.clone()).collect())
            .collect();
        let results = judge.score_batches("filenames", batches).await;
        for (bi, r) in results.into_iter().enumerate() {
            if let Some(ps) = r {
                for (j, p) in ps.into_iter().enumerate() {
                    if p.is_some() {
                        scored_names += 1;
                    }
                    cands[bi * FILENAME_BATCH + j].name_p = p;
                }
            }
        }
        let mut pick: Vec<usize> = (0..cands.len().min(2)).collect();
        let mut rest: Vec<usize> = (2..cands.len()).collect();
        rest.sort_by(|&a, &b| {
            let (pa, pb) = (
                cands[a].name_p.unwrap_or(0.0),
                cands[b].name_p.unwrap_or(0.0),
            );
            pb.total_cmp(&pa)
                .then(cands[b].lex.total_cmp(&cands[a].lex))
        });
        pick.extend(rest.into_iter().take(READ_FILES.saturating_sub(pick.len())));
        pick
    };
    if judge.timed_out() {
        stage.get_or_insert("filename ranking");
    }

    // Passages of the read set.
    let mut read_bytes = 0;
    let mut all: Vec<Passage> = Vec::new();
    let mut lines_seen: HashMap<usize, usize> = HashMap::new();
    for &ci in &read_set {
        let Some(content) = read_text(&cands[ci].path) else {
            continue;
        };
        read_bytes += content.len();
        let mut ps = passages(ci, &content, &kws);
        ps.sort_by_key(|p| std::cmp::Reverse(p.hits.len()));
        if !single_file {
            let hit = ps.iter().filter(|p| !p.hits.is_empty()).count();
            if hit == 0 {
                ps.sort_by_key(|p| p.start);
                ps.truncate(2);
            } else {
                ps.truncate(hit.min(PASSAGES_PER_FILE));
            }
        }
        all.extend(ps);
    }
    let files_read = read_set.len();
    let passages_read = all.len();

    // Sketch scoring narrows to the passages worth verifying.
    let to_verify: Vec<Passage> = if single_file {
        all.into_iter().take(VERIFY_MAX).collect()
    } else {
        let mut scored: Vec<(f64, Passage)> = Vec::new();
        let batches: Vec<Vec<String>> = all
            .chunks(SKETCH_BATCH)
            .map(|c| {
                c.iter()
                    .map(|p| {
                        format!(
                            "{}:{}-{}\n{}",
                            cands[p.file].rel,
                            p.start,
                            p.end,
                            p.sketch()
                        )
                    })
                    .collect()
            })
            .collect();
        let results = judge.score_batches("passages", batches).await;
        for (bi, r) in results.into_iter().enumerate() {
            let Some(ps) = r else { continue };
            for (j, p) in ps.into_iter().enumerate() {
                if let Some(p) = p.filter(|p| *p >= SKETCH_KEEP) {
                    scored.push((p, all[bi * SKETCH_BATCH + j].clone()));
                }
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(VERIFY_MAX)
            .map(|(_, p)| p)
            .collect()
    };
    if judge.timed_out() {
        stage.get_or_insert("sketch scoring");
    }

    // Verification over full numbered passages, ≤3 per request, grouped by file.
    let mut by_file: Vec<(usize, Vec<Passage>)> = Vec::new();
    for p in to_verify {
        match by_file.iter_mut().find(|(f, _)| *f == p.file) {
            Some((_, v)) => v.push(p),
            None => by_file.push((p.file, vec![p])),
        }
    }
    let mut chunks: Vec<Vec<Passage>> = Vec::new();
    for (_, ps) in by_file {
        let mut cur: Vec<Passage> = Vec::new();
        let mut bytes = 0;
        for p in ps {
            if cur.len() == 3 || (!cur.is_empty() && bytes + p.text.len() > VERIFY_BATCH_BYTES) {
                chunks.push(std::mem::take(&mut cur));
                bytes = 0;
            }
            bytes += p.text.len();
            cur.push(p);
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }
    }
    let batches: Vec<Vec<String>> = chunks
        .iter()
        .map(|c| {
            c.iter()
                .map(|p| {
                    format!(
                        "{}:{}-{}\n{}",
                        cands[p.file].rel,
                        p.start,
                        p.end,
                        p.numbered()
                    )
                })
                .collect()
        })
        .collect();
    let results = judge.score_batches("verify", batches).await;
    let timed_out = judge.timed_out();
    cancel.cancel();
    let mut verified = 0;
    let mut per_file: HashMap<usize, Vec<(Passage, f64)>> = HashMap::new();
    let mut partial_files: HashSet<usize> = HashSet::new();
    for (chunk, r) in chunks.iter().zip(results) {
        let Some(ps) = r else {
            for p in chunk {
                partial_files.insert(p.file);
            }
            continue;
        };
        for (p, s) in chunk.iter().zip(ps) {
            *lines_seen.entry(p.file).or_default() += p.end + 1 - p.start;
            if let Some(s) = s {
                verified += 1;
                per_file.entry(p.file).or_default().push((p.clone(), s));
            }
        }
    }
    let mut hits: Vec<Hit> = Vec::new();
    for (fi, mut ps) in per_file {
        let score = ps.iter().map(|(_, s)| *s).fold(0.0, f64::max);
        if score < opts.threshold {
            continue;
        }
        ps.retain(|(_, s)| *s >= opts.threshold);
        ps.sort_by_key(|(p, _)| p.start);
        let mut ranges: Vec<(usize, usize, f64, String)> = Vec::new();
        for (p, s) in ps {
            match ranges.last_mut() {
                Some(r) if p.start <= r.1 + 1 => {
                    r.1 = r.1.max(p.end);
                    r.2 = r.2.max(s);
                }
                _ => ranges.push((p.start, p.end, s, p.snippet())),
            }
        }
        ranges.sort_by(|a, b| b.2.total_cmp(&a.2));
        ranges.truncate(RANGES_PER_HIT);
        hits.push(Hit {
            rel: cands[fi].rel.clone(),
            score,
            lines: lines_seen.get(&fi).copied().unwrap_or(0),
            partial: partial_files.contains(&fi),
            ranges,
        });
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.rel.cmp(&b.rel)));

    let requests = judge.stats.requests.load(Ordering::Relaxed);
    let failed = judge.stats.failed.load(Ordering::Relaxed);
    let unavailable = requests > 0 && failed == requests && !timed_out;
    let q = query;
    let secs = format!("{:.1}s", opts.timeout.as_secs_f64());
    let mut out: Vec<String> = Vec::new();
    if unavailable {
        out.push(format!("find unavailable for \"{q}\"{scope}: all {requests} judge requests failed, nothing was judged. This is not evidence of absence; use Grep."));
    } else if timed_out && verified == 0 {
        let stage = stage.unwrap_or("verification");
        out.push(format!("find timed out after {secs} at \"{stage}\", before any passage was verified. This is not evidence of absence; narrow `path`, or use Grep."));
    } else if listed == 0 {
        let where_ = if scope.is_empty() {
            " in the workspace"
        } else {
            scope.as_str()
        };
        out.push(format!("no eligible files{where_}: find skips gitignored, hidden, binary and credential files and build/vendor dirs (dist, build, out, target, node_modules, …). Grep with `gitignore: false` searches them."));
    } else if hits.is_empty() {
        out.push(format!(
            "no hits for \"{q}\"{scope} (τ {:.2})",
            opts.threshold
        ));
        if single_file && passages_read > VERIFY_MAX {
            out.push(format!("not exhaustive: {VERIFY_MAX} of {passages_read} passages of the file were judged, those with a keyword first. Add likely verbatim terms to `grep_keywords`, or use Grep."));
        }
        if files_read < listed {
            out.push(format!("not exhaustive: passages were verified in {files_read} of {listed} eligible files; the others may still match. Narrow `path` or use Grep."));
        }
    } else {
        out.push(format!(
            "{} hit(s) for \"{q}\"{scope} (τ {:.2}), strongest first",
            hits.len(),
            opts.threshold
        ));
    }
    if timed_out && verified > 0 {
        out.push(format!("partial: timed out after {secs} with {verified} passages verified; unverified files may still match. Narrow `path` for a complete search."));
    }
    if !unavailable && failed > 0 {
        out.push(format!(
            "partial: {failed} of {requests} judge requests failed; unjudged files may still match"
        ));
    }
    if !hits.is_empty() {
        out.push(String::new());
    }
    for h in &hits {
        let judged = if h.partial {
            format!("{} lines judged, partial", h.lines)
        } else {
            format!("{} lines judged", h.lines)
        };
        out.push(format!("{}  {:.2}  {judged}", h.rel, h.score));
        for (a, b, p, snip) in &h.ranges {
            let span = if a == b {
                a.to_string()
            } else {
                format!("{a}-{b}")
            };
            out.push(format!("  {}:{span}  {p:.2}  {snip}", h.rel));
        }
    }
    if unavailable {
        let fallback = lexical_fallback(&cands, &kws);
        if !fallback.is_empty() {
            out.push(String::new());
            out.push("unranked literal keyword matches (not semantically judged):".into());
            out.extend(fallback);
        }
    }
    let unanswered = judge.stats.unanswered.load(Ordering::Relaxed);
    let unanswered = if unanswered > 0 {
        format!(" · {unanswered} unanswered")
    } else {
        String::new()
    };
    out.push(String::new());
    out.push(format!(
        "listed {listed} · scored {scored_names} filenames · read {files_read} files ({}) · verified {verified} passages · {requests} requests{unanswered} · {} tokens · {:.1}s wall",
        kb(read_bytes),
        judge.stats.tokens.load(Ordering::Relaxed),
        started.elapsed().as_secs_f64()
    ));
    let body = capture(tc, &out.join("\n"));
    Ok(if unavailable {
        error_result(body)
    } else {
        text(body)
    })
}

/// Keyword-hit lines, round-robin across files in lexical order, for when judging failed.
fn lexical_fallback(cands: &[Cand], kws: &[String]) -> Vec<String> {
    let mut per_file: Vec<Vec<String>> = Vec::new();
    for c in cands.iter().filter(|c| c.lex > 0.0) {
        let Some(content) = read_text(&c.path) else {
            continue;
        };
        let lines: Vec<String> = content
            .lines()
            .enumerate()
            .filter(|(_, l)| {
                let low = l.to_lowercase();
                kws.iter().any(|k| low.contains(k.as_str()))
            })
            .take(FALLBACK_LINES)
            .map(|(i, l)| {
                let t = l.trim();
                let cut = super::helpers::char_safe_len(t, 160);
                format!("  {}:{}  {}", c.rel, i + 1, &t[..cut])
            })
            .collect();
        if !lines.is_empty() {
            per_file.push(lines);
        }
    }
    let mut out = Vec::new();
    for round in 0.. {
        let mut any = false;
        for f in &per_file {
            if let Some(l) = f.get(round) {
                if out.len() >= FALLBACK_LINES {
                    return out;
                }
                out.push(l.clone());
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::test_support::{FakeProvider, TestDir, call};

    fn item_ids(body: &str, pred: impl Fn(&str) -> bool) -> String {
        // Items are "[i] text" blocks; answer each id by whether its block satisfies `pred`.
        let mut answers = Vec::new();
        let mut cur: Option<(usize, String)> = None;
        let mut flush = |c: Option<(usize, String)>| {
            if let Some((id, t)) = c {
                let p = if pred(&t) { 0.9 } else { 0.05 };
                answers.push(format!("{{\"id\":{id},\"p\":{p}}}"));
            }
        };
        for line in body.lines().skip_while(|l| *l != "Items:").skip(1) {
            if let Some(rest) = line.strip_prefix('[')
                && let Some((id, t)) = rest.split_once("] ")
                && let Ok(id) = id.parse()
            {
                flush(cur.take());
                cur = Some((id, t.to_owned()));
            } else if let Some((_, t)) = cur.as_mut() {
                t.push('\n');
                t.push_str(line);
            }
        }
        flush(cur);
        format!("{{\"answers\":[{}]}}", answers.join(","))
    }

    fn tree() -> TestDir {
        let d = TestDir::new("find");
        d.write(
            "src/auth.rs",
            "use std::time::Instant;\n\npub struct Token { expires: Instant }\n\n/// Refresh an expired OAuth token.\npub fn refresh_token(t: &mut Token) {\n    if t.expires < Instant::now() {\n        // exchange the refresh token for a new access token\n    }\n}\n",
        );
        d.write(
            "src/ui.rs",
            "pub fn render() {\n    println!(\"hello\");\n}\n",
        );
        d.write("src/db.rs", "pub fn connect() {}\n");
        d
    }

    #[tokio::test]
    async fn judged_hit_ranks_auth_first() {
        let d = tree();
        let provider = Arc::new(FakeProvider::new(|req| {
            let body = req.messages[0].text();
            Ok(item_ids(&body, |t| {
                t.contains("auth") || t.contains("refresh")
            }))
        }));
        let tool = find_tool(provider, FindOptions::default());
        let out = call(
            &tool,
            &d,
            serde_json::json!({"query":"refresh expired oauth tokens","grep_keywords":["refresh_token"]}),
        )
        .await;
        let body = out.flatten();
        assert!(!out.is_error, "{body}");
        let lines: Vec<&str> = body.lines().collect();
        assert!(
            lines[0].starts_with("1 hit(s) for \"refresh expired oauth tokens\""),
            "{body}"
        );
        assert!(lines[2].starts_with("src/auth.rs  0.90"), "{body}");
        assert!(lines[3].starts_with("  src/auth.rs:1-10  0.90"), "{body}");
    }

    #[tokio::test]
    async fn failing_judge_reports_unavailable_with_fallback() {
        let d = tree();
        let provider = Arc::new(FakeProvider::new(|_| {
            Err(noruma_llm::LlmError::message("boom"))
        }));
        let tool = find_tool(provider, FindOptions::default());
        let out = call(
            &tool,
            &d,
            serde_json::json!({"query":"refresh expired oauth tokens","grep_keywords":[]}),
        )
        .await;
        let body = out.flatten();
        assert!(out.is_error);
        assert!(
            body.starts_with("find unavailable for \"refresh expired oauth tokens\": all "),
            "{body}"
        );
        assert!(
            body.contains(
                "unranked literal keyword matches (not semantically judged):\n  src/auth.rs:"
            ),
            "{body}"
        );
    }

    #[test]
    fn keyword_extraction() {
        assert_eq!(
            keywords(
                "Where do we refresh the OAuth token?",
                &["Token".into(), " ".into()]
            ),
            ["token", "refresh", "oauth"]
        );
        assert!(eligible("src/a.rs"));
        assert!(!eligible("target/debug/a.rs"));
        for secret in [
            "conf/.env.local",
            "/home/u/.aws/config",
            "/home/u/.ssh/id_ed25519",
            "x/prod.tfvars",
        ] {
            assert!(!not_secret(Path::new(secret)), "{secret}");
        }
        assert!(not_secret(Path::new("/home/u/project/src/key_utils.rs")));
        assert_eq!(
            parse_answers(
                "sure: {\"answers\":[{\"id\":1,\"p\":0.5},{\"id\":0,\"p\":7}]} trailing",
                2
            ),
            [None, Some(0.5)]
        );
        assert_eq!(
            parse_answers(
                "Note: {foo} is mentioned, so: {\"answers\":[{\"id\":0,\"p\":0.8}]}",
                1
            ),
            [Some(0.8)]
        );
    }

    /// A judge that finds `needle` and notes the size of the largest request it got.
    fn needle_judge(needle: &'static str) -> (Arc<FakeProvider>, Arc<AtomicUsize>) {
        let largest = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&largest);
        let p = FakeProvider::new(move |req| {
            let body = req.messages[0].text();
            seen.fetch_max(body.len(), Ordering::Relaxed);
            Ok(item_ids(&body, |t| t.contains(needle)))
        });
        (Arc::new(p), largest)
    }

    /// A minified bundle is one line of megabytes; the judge gets pieces of it.
    #[tokio::test]
    async fn long_lines_are_judged_in_pieces() {
        let d = TestDir::new("find-minified");
        let filler = "var a=function(){return 1};".repeat(40_000);
        d.write("a.js", format!("{filler}refreshOauthToken(){filler}"));
        d.write("b.js", "x\n");
        d.write("c.js", "y\n");
        for path in ["", "a.js"] {
            let (judge, largest) = needle_judge("refreshOauthToken");
            let out = call(
                &find_tool(judge, FindOptions::default()),
                &d,
                serde_json::json!({"query":"where is the token refreshed","grep_keywords":["refreshOauthToken"],"path":path}),
            )
            .await
            .flatten();
            assert!(out.contains("  a.js:1  0.90"), "{out}");
            let n = largest.load(Ordering::Relaxed);
            assert!(n < 60_000, "path {path:?}: a request of {n} bytes");
        }
    }

    /// In a named file larger than one search verifies, the passages with keywords come first,
    /// and the result says when some were left out.
    #[tokio::test]
    async fn a_large_named_file_is_not_judged_by_its_beginning() {
        let d = TestDir::new("find-large");
        let mut body = String::new();
        for i in 0..4000 {
            body.push_str(&if i == 3500 {
                "refresh_token();\n".into()
            } else {
                format!("line{i}\n")
            });
        }
        d.write("big.rs", body);
        let (judge, _) = needle_judge("refresh_token");
        let tool = find_tool(judge, FindOptions::default());
        let ask = async |kw: &str| {
            call(
                &tool,
                &d,
                serde_json::json!({"query":"zzz","grep_keywords":[kw],"path":"big.rs"}),
            )
            .await
            .flatten()
        };
        let out = ask("refresh_token").await;
        assert!(out.contains("big.rs:3481-3520"), "{out}");
        let out = ask("nowhere").await;
        assert!(out.contains("not exhaustive: 40 of 100 passages"), "{out}");
    }

    #[tokio::test]
    async fn the_budget_covers_the_lexical_pass() {
        let d = tree();
        let (judge, _) = needle_judge("x");
        let opts = FindOptions {
            timeout: Duration::ZERO,
            ..FindOptions::default()
        };
        let out = call(
            &find_tool(judge, opts),
            &d,
            serde_json::json!({"query":"refresh token","grep_keywords":[]}),
        )
        .await
        .flatten();
        assert!(
            out.starts_with("find timed out after 0.0s at \"reading files\""),
            "{out}"
        );
        assert!(out.contains("listed 0 "), "{out}");
    }
}
