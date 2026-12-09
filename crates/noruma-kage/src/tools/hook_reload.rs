//! `kage_hook_reload`: checks, dry-runs and installs tamper hooks and scan rules.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use kage_proxy::{HookDef, compile_hooks, dry_run_hook, validate_hook_def};
use kage_rewrite::{
    Matchers, OUTCOME_APPLIED, OUTCOME_ERROR, PHASE_REQUEST, PHASE_RESPONSE, PHASE_WS_MESSAGE,
};
use kage_scan::{ScanInput, Scanner};
use noruma_permission::Decision;
use noruma_syntax::Lang;
use noruma_syntax::tree_sitter::Tree;
use noruma_tool::tool::{BoolFn, Tool, constant};
use serde::Deserialize;

use super::flow::{flow_id, render, rewrite_input, view};
use super::{Def, Reply, boolean, kage_tool, object, one_of, parse, string};
use crate::error::{KageError, Result};
use crate::runtime::{KageHandle, Shared, lock};
use crate::uri::is_slot;

const DESCRIPTION: &str = "Check, dry-run and install a Rhai tamper hook or passive scan rule in a \
named slot. Hooks define on_request(req), on_response(req, resp) or on_ws_message(req, msg); \
scan rules define rules() and scan(ex). The source is syntax-checked and compiled; with \
dry_run_uri it runs once against that flow and shows what changed. activate=true installs it \
in the live proxy (an empty source removes the slot) and needs approval. Hooks live in memory; \
scan rules persist in the data directory.";

const SCAN_RULE: &str = "scan_rule";
const BODY_PREVIEW: usize = 512;

/// One installed hook or scan rule.
pub(crate) struct Slot {
    id: i64,
    phase: String,
    host: String,
    url_regex: String,
    source: String,
    rev: i32,
}

/// Installed slots by name.
#[derive(Default)]
pub(crate) struct HookSlots {
    slots: BTreeMap<String, Slot>,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct HookIn {
    slot: String,
    phase: String,
    source: String,
    host: String,
    url_regex: String,
    dry_run_uri: Option<String>,
    activate: bool,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let schema = object(
        [
            ("slot", string("slot name, [a-z][a-z0-9_]{0,31}")),
            (
                "phase",
                one_of(
                    &[PHASE_REQUEST, PHASE_RESPONSE, PHASE_WS_MESSAGE, SCAN_RULE],
                    "hook phase, or scan_rule",
                ),
            ),
            (
                "source",
                string("Rhai source; empty with activate removes the slot"),
            ),
            (
                "host",
                string("hooks only: exact host or *.suffix (default all)"),
            ),
            ("url_regex", string("hooks only: regex over path and query")),
            ("dry_run_uri", string("kage://flow URI to dry-run against")),
            ("activate", boolean("install in the live proxy")),
        ],
        &["slot", "phase", "source", "activate"],
    );
    let read_only: BoolFn =
        std::sync::Arc::new(|input| parse::<HookIn>(input).is_some_and(|i| !i.activate));
    kage_tool(
        Def {
            name: "kage_hook_reload",
            description: DESCRIPTION,
            schema,
            read_only: Some(read_only),
            concurrent: constant(false),
            permissions: Some(std::sync::Arc::new(|_, input, _| {
                match parse::<HookIn>(input) {
                    Some(i) if !i.activate => Decision::allow(),
                    Some(i) => Decision::ask(format!(
                        "kage_hook_reload: {} {} hook {} on {}",
                        if i.source.trim().is_empty() {
                            "remove"
                        } else {
                            "install"
                        },
                        i.phase,
                        i.slot,
                        if i.host.is_empty() {
                            "all hosts"
                        } else {
                            &i.host
                        }
                    )),
                    None => Decision::ask("kage_hook_reload: change a hook"),
                }
            })),
        },
        h,
        run,
    )
}

/// The first syntax error of `source` as `line L, column C` (1-based).
fn syntax_error(source: &str) -> Option<String> {
    let Some(tree) = noruma_syntax::parse_tree(Lang::Rhai, source) else {
        return Some("line 1, column 1 (unparsable)".to_owned());
    };
    first_error(&tree).map(|(row, col)| format!("line {}, column {}", row + 1, col + 1))
}

fn first_error(tree: &Tree) -> Option<(usize, usize)> {
    if !tree.root_node().has_error() {
        return None;
    }
    let mut cursor = tree.walk();
    loop {
        let node = cursor.node();
        if node.is_error() || node.is_missing() {
            let p = node.start_position();
            return Some((p.row, p.column));
        }
        if node.has_error() && cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                break;
            }
            if !cursor.goto_parent() {
                return None;
            }
        }
    }
}

/// The scanner of `dir` plus the rule `slot`, refusing any warning.
fn scan_rule_scanner(scratch: &Path, slot: &str, source: &str) -> Result<Scanner> {
    let res = (|| {
        std::fs::create_dir_all(scratch)?;
        std::fs::write(scratch.join(format!("{slot}.rhai")), source)?;
        let (scanner, warnings) = Scanner::with_dir(scratch);
        if warnings.is_empty() {
            Ok(scanner)
        } else {
            Err(KageError::Input(warnings.join("; ")))
        }
    })();
    let _ = std::fs::remove_dir_all(scratch);
    res
}

async fn run(h: KageHandle, input: HookIn) -> Result<Reply> {
    if !is_slot(&input.slot) {
        return Err(KageError::Input(format!(
            "slot {:?} must match [a-z][a-z0-9_]{{0,31}}",
            input.slot
        )));
    }
    let scan_rule = input.phase == SCAN_RULE;
    if !scan_rule
        && ![PHASE_REQUEST, PHASE_RESPONSE, PHASE_WS_MESSAGE].contains(&input.phase.as_str())
    {
        return Err(KageError::Input(format!("unknown phase {:?}", input.phase)));
    }
    let remove = input.source.trim().is_empty();
    if remove && !input.activate {
        return Err(KageError::Input("source is empty".into()));
    }
    if remove && input.dry_run_uri.is_some() {
        return Err(KageError::Input(
            "nothing to dry-run: source is empty".into(),
        ));
    }
    let s = &h.inner;
    let mut out = String::new();
    let existing = {
        let slots = lock(&s.hooks);
        slots
            .slots
            .get(&input.slot)
            .map(|old| (old.id, old.rev, old.phase.clone()))
    };
    let (id, rev) = match existing {
        // Hooks and scan rules live in different engines: one slot never moves between them,
        // or the old one would keep running unlisted.
        Some((_, _, phase)) if (phase == SCAN_RULE) != scan_rule => {
            return Err(KageError::Input(format!(
                "slot {} holds phase {phase}; remove it with phase {phase} first",
                input.slot
            )));
        }
        Some((id, rev, _)) => (id, rev + 1),
        None => (i64::try_from(s.next_id()).unwrap_or(i64::MAX), 1),
    };

    let mut def = None;
    let mut rule_scanner = None;
    if !remove {
        if let Some(at) = syntax_error(&input.source) {
            return Err(KageError::Input(format!("rhai syntax error at {at}")));
        }
        if scan_rule {
            let scratch = s.scan_rules_dir().join(format!(".check-{id}"));
            let (slot, source) = (input.slot.clone(), input.source.clone());
            let scanner =
                tokio::task::spawn_blocking(move || scan_rule_scanner(&scratch, &slot, &source))
                    .await
                    .map_err(|e| KageError::Task(e.to_string()))??;
            rule_scanner = Some(scanner);
        } else {
            let d = HookDef {
                id,
                name: input.slot.clone(),
                enabled: true,
                phase: input.phase.clone(),
                priority: 0,
                matchers: Matchers {
                    host: input.host.clone(),
                    url_regex: input.url_regex.clone(),
                    ..Matchers::default()
                },
                source: input.source.clone(),
                source_sha256: String::new(),
                version: rev,
                note: String::new(),
            };
            validate_hook_def(&d)?;
            def = Some(d);
        }
    }

    if let Some(uri) = &input.dry_run_uri {
        let v = view(&h, &flow_id(uri)?, 2 << 20).await?;
        if let Some(d) = &def {
            if d.phase == PHASE_WS_MESSAGE {
                return Err(KageError::Input(
                    "dry run supports request and response hooks".into(),
                ));
            }
            let res = dry_run_hook(d, rewrite_input(&v)?, &s.trace_key)?;
            if let Some(line) = res.lines.iter().find(|l| l.outcome == OUTCOME_ERROR) {
                return Err(KageError::Input(format!("hook failed: {}", line.reason)));
            }
            let _ = writeln!(out, "dry run changed={}", res.changed);
            let applied = res.lines.iter().filter(|l| l.outcome == OUTCOME_APPLIED);
            for l in applied {
                let _ = writeln!(out, "  {} {}", l.action, l.field);
            }
            let body = if d.phase == PHASE_REQUEST {
                &res.request.body
            } else {
                &res.response.body
            };
            let _ = writeln!(
                out,
                "body after hook:\n{}",
                render(&body[..body.len().min(BODY_PREVIEW)])
            );
        } else if let Some(scanner) = rule_scanner.take() {
            let o = tokio::task::spawn_blocking(move || {
                scanner.scan(&ScanInput {
                    url: &v.url,
                    url_template: &v.url_template,
                    method: &v.method,
                    status: v.status,
                    req_head: &v.req_head,
                    req_body: &v.req_body,
                    resp_head: &v.resp_head,
                    resp_body: &v.resp_body,
                    content_type: &v.content_type,
                })
            })
            .await
            .map_err(|e| KageError::Task(e.to_string()))?;
            let _ = writeln!(out, "dry run issues={}", o.issues.len());
            for i in &o.issues {
                let _ = writeln!(out, "  {} {}: {}", i.rule_id, i.title, i.evidence);
            }
            for e in &o.errors {
                let _ = writeln!(out, "  error {}: {}", e.script, e.message);
            }
        }
    }

    let active = if input.activate {
        let slot = (!remove).then(|| Slot {
            id,
            phase: input.phase.clone(),
            host: input.host.clone(),
            url_regex: input.url_regex.clone(),
            source: input.source.clone(),
            rev,
        });
        if scan_rule {
            install_scan_rule(&h, &input.slot, slot).await?;
        } else {
            install_hook(s, &input.slot, slot)?;
        }
        !remove
    } else {
        false
    };
    let head = format!(
        "kage://hook/{} rev={rev} phase={} active={active}\n",
        input.slot, input.phase
    );
    out.insert_str(0, &head);
    Ok(Reply::new(
        out,
        format!("call kage_inspect kage://hook/{}", input.slot),
    ))
}

/// Puts `slot` (or removes it on `None`) and recompiles the live hook set; on a compile error
/// the previous slot stays.
fn install_hook(s: &Shared, name: &str, slot: Option<Slot>) -> Result<()> {
    let mut slots = lock(&s.hooks);
    let old = match slot {
        Some(new) => slots.slots.insert(name.to_owned(), new),
        None => slots.slots.remove(name),
    };
    let defs: Vec<HookDef> = slots
        .slots
        .iter()
        .filter(|(_, sl)| sl.phase != SCAN_RULE)
        .map(|(n, sl)| HookDef {
            id: sl.id,
            name: n.clone(),
            enabled: true,
            phase: sl.phase.clone(),
            priority: 0,
            matchers: Matchers {
                host: sl.host.clone(),
                url_regex: sl.url_regex.clone(),
                ..Matchers::default()
            },
            source: sl.source.clone(),
            source_sha256: String::new(),
            version: sl.rev,
            note: String::new(),
        })
        .collect();
    let (set, mut errors) = compile_hooks(&defs, &s.trace_key);
    if let Some(err) = slots.slots.get(name).and_then(|sl| errors.remove(&sl.id)) {
        match old {
            Some(o) => slots.slots.insert(name.to_owned(), o),
            None => slots.slots.remove(name),
        };
        return Err(err.into());
    }
    s.traffic
        .set_tamper_hooks((!defs.is_empty()).then(|| std::sync::Arc::new(set)));
    Ok(())
}

/// Writes or deletes `_scan_rules/<name>.rhai` and reloads the scanner.
async fn install_scan_rule(h: &KageHandle, name: &str, slot: Option<Slot>) -> Result<()> {
    let s = std::sync::Arc::clone(&h.inner);
    let name = name.to_owned();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let dir = s.scan_rules_dir();
        let path = dir.join(format!("{name}.rhai"));
        let mut slots = lock(&s.hooks);
        match slot {
            Some(sl) => {
                std::fs::create_dir_all(&dir)?;
                std::fs::write(&path, &sl.source)?;
                slots.slots.insert(name, sl);
            }
            None => {
                match std::fs::remove_file(&path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
                slots.slots.remove(&name);
            }
        }
        s.set_scanner(crate::runtime::load_scanner(&dir));
        Ok(())
    })
    .await
    .map_err(|e| KageError::Task(e.to_string()))?
}

/// The `kage://hook/<slot>` view.
pub(crate) fn describe(h: &KageHandle, name: &str) -> Result<String> {
    let slots = lock(&h.inner.hooks);
    let sl = slots
        .slots
        .get(name)
        .ok_or_else(|| KageError::NotFound(format!("kage://hook/{name}")))?;
    Ok(format!(
        "phase={} host={} url_regex={} rev={}\n{}",
        sl.phase,
        if sl.host.is_empty() { "*" } else { &sl.host },
        sl.url_regex,
        sl.rev,
        sl.source
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syntax_errors_name_the_line() {
        assert_eq!(
            syntax_error("fn on_request(req) { req.method = \"PUT\"; }"),
            None
        );
        let err = syntax_error("fn on_request(req) {").expect("unclosed block");
        assert!(err.starts_with("line 1"), "{err}");
        let err = syntax_error("let a = 1;\nlet b = ;\n").expect("missing expression");
        assert!(err.starts_with("line 2"), "{err}");
    }
}
