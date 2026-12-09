//! `kage_intruder_run`: Turbo-Intruder-style Rhai attacks as background jobs.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kage_intruder::{Limits, RunConfig, TableRow};
use noruma_permission::Decision;
use noruma_tool::tool::{Tool, constant};
use serde::Deserialize;
use tokio_util::sync::CancellationToken;

use super::flow::{endpoint, flow_id, raw_h1, view};
use super::{Def, Reply, bounded, integer, kage_tool, object, parse, string, strings};
use crate::error::{KageError, Result};
use crate::guard::GateMode;
use crate::runtime::{KageHandle, lock};

const DESCRIPTION: &str = "Run a Turbo-Intruder-style Rhai attack against a recorded request. Give \
`example` (a bundled script name) or `script` (Rhai defining queue_requests(target, wordlists) \
and handle_response(req, interesting); wordlist entries are `wordlists.custom`). Connections \
stay inside the scope plus the run's own endpoint; scripts cannot read files. Runs as a \
background job: waits up to wait_ms, then prints kage://job/<n> with a status histogram and \
interesting rows; poll it with kage_inspect, stop it with `cancel`.";

const MAX_ROWS: usize = 10_000;
const MAX_LOG: usize = 64 << 10;
const MAX_RUNNING: usize = 2;
const KEEP_FINISHED: usize = 16;
const SHOWN_ROWS: usize = 20;

/// Where a job is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JobState {
    Running,
    Done,
    Failed(String),
    Cancelled,
}

/// One intruder run.
pub(crate) struct Job {
    state: JobState,
    rows: Vec<TableRow>,
    dropped: u64,
    log: String,
    script_error: Option<String>,
    callback_errors: u64,
    cancel: CancellationToken,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct IntruderIn {
    base_uri: Option<String>,
    example: Option<String>,
    script: Option<String>,
    endpoint: Option<String>,
    base_input: String,
    wordlist: Vec<String>,
    wait_ms: Option<u64>,
    cancel: Option<u64>,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let names: Vec<&str> = kage_intruder::EXAMPLES.iter().map(|(n, _)| *n).collect();
    let example_desc = format!("bundled script: {}", names.join(", "));
    let schema = object(
        [
            (
                "base_uri",
                string("kage://flow URI of the base request (target.req)"),
            ),
            ("example", string(&example_desc)),
            ("script", string("inline Rhai attack script")),
            (
                "endpoint",
                string("scheme://host:port to attack (default: the flow's)"),
            ),
            ("base_input", string("target.base_input")),
            ("wordlist", strings("entries of wordlists.custom")),
            (
                "wait_ms",
                integer("how long to wait for the job, 0-30000 (default 3000)"),
            ),
            (
                "cancel",
                integer("job number to cancel (other fields ignored)"),
            ),
        ],
        &[],
    );
    kage_tool(
        Def {
            name: "kage_intruder_run",
            description: DESCRIPTION,
            schema,
            read_only: constant(false),
            concurrent: constant(false),
            permissions: Some(Arc::new(|_, input, _| match parse::<IntruderIn>(input) {
                Some(i) if i.cancel.is_some() => Decision::allow(),
                Some(i) => Decision::ask(format!(
                    "kage_intruder_run: {} against {}",
                    i.example.as_deref().unwrap_or("inline script"),
                    i.endpoint
                        .as_deref()
                        .or(i.base_uri.as_deref())
                        .unwrap_or("?")
                )),
                None => Decision::ask("kage_intruder_run: run an attack"),
            })),
        },
        h,
        run,
    )
}

async fn run(h: KageHandle, input: IntruderIn) -> Result<Reply> {
    let s = &h.inner;
    if let Some(id) = input.cancel {
        let job = lock(&s.jobs)
            .get(&id)
            .cloned()
            .ok_or_else(|| KageError::NotFound(format!("kage://job/{id}")))?;
        lock(&job).cancel.cancel();
        let text = summary(id, &lock(&job));
        return Ok(Reply::new(
            text,
            format!("call kage_inspect kage://job/{id}"),
        ));
    }
    let wait = bounded("wait_ms", input.wait_ms.unwrap_or(3000), 0..=30_000)?;
    let script = match (&input.example, &input.script) {
        (Some(name), None) => kage_intruder::example(name)
            .map_err(KageError::Input)?
            .to_owned(),
        (None, Some(src)) => src.clone(),
        _ => {
            return Err(KageError::Input(
                "give exactly one of example or script".into(),
            ));
        }
    };
    let running = lock(&s.jobs)
        .values()
        .filter(|j| lock(j).state == JobState::Running)
        .count();
    if running >= MAX_RUNNING {
        return Err(KageError::Input(format!(
            "{MAX_RUNNING} intruder jobs already running"
        )));
    }
    let url = match (&input.endpoint, &input.base_uri) {
        (Some(e), _) => e.clone(),
        (None, Some(uri)) => view(&h, &flow_id(uri)?, 0).await?.url,
        (None, None) => return Err(KageError::Input("give base_uri or endpoint".into())),
    };
    let (ep, host) = endpoint(&url)?;
    let request = match &input.base_uri {
        Some(uri) => raw_h1(&h, &flow_id(uri)?).await?,
        None => Vec::new(),
    };

    let id = s.next_id();
    let cancel = s.cancel.child_token();
    let job = Arc::new(Mutex::new(Job {
        state: JobState::Running,
        rows: Vec::new(),
        dropped: 0,
        log: String::new(),
        script_error: None,
        callback_errors: 0,
        cancel: cancel.clone(),
    }));
    {
        let mut jobs = lock(&s.jobs);
        jobs.insert(id, Arc::clone(&job));
        prune(&mut jobs);
    }
    let sink_job = Arc::clone(&job);
    let log_job = Arc::clone(&job);
    let extra_wordlists = if input.wordlist.is_empty() {
        Vec::new()
    } else {
        vec![("custom".to_owned(), Arc::from(input.wordlist.join("\n")))]
    };
    let cfg = RunConfig {
        script,
        request,
        endpoint: ep,
        base_input: input.base_input,
        on_table_add: Some(Arc::new(move |row: &TableRow| {
            let mut j = lock(&sink_job);
            if j.rows.len() < MAX_ROWS {
                j.rows.push(row.clone());
            } else {
                j.dropped += 1;
            }
        })),
        log: Some(Arc::new(move |line: &str| {
            let mut j = lock(&log_job);
            if j.log.len() + line.len() < MAX_LOG {
                j.log.push_str(line);
                j.log.push('\n');
            }
        })),
        open_file: Some(Arc::new(|_| Err("file access is disabled".to_owned()))),
        resolve: None,
        resolve_udp: None,
        scope_gate: Some(s.guard.gate(GateMode::Strict {
            extra_host: Some(host),
        })),
        check_request: None,
        persona: None,
        limits: Limits {
            max_concurrent_connections: 50,
            max_operations: s.intruder_max_operations,
            max_expr_depth: 64,
            max_function_expr_depth: 32,
            max_randstr_len: 4096,
        },
        cancel: cancel.clone(),
        extra_wordlists,
    };
    let net = s.net.clone();
    let done_job = Arc::clone(&job);
    let mut task = tokio::task::spawn_blocking(move || {
        let res = kage_intruder::run(cfg, net);
        let mut j = lock(&done_job);
        match res {
            Ok(outcome) => {
                let mut rows = outcome.rows;
                if rows.len() > MAX_ROWS {
                    j.dropped = (rows.len() - MAX_ROWS) as u64;
                    rows.truncate(MAX_ROWS);
                }
                j.rows = rows;
                j.script_error = outcome.script_error;
                j.callback_errors = outcome.callback_errors;
                j.state = if cancel.is_cancelled() {
                    JobState::Cancelled
                } else {
                    JobState::Done
                };
            }
            Err(e) => j.state = JobState::Failed(e.to_string()),
        }
    });
    // The job keeps running once the wait is over; dropping the handle detaches it.
    let _ = tokio::time::timeout(Duration::from_millis(wait), &mut task).await;
    let text = summary(id, &lock(&job));
    Ok(Reply::new(
        text,
        format!("call kage_inspect kage://job/{id}"),
    ))
}

/// Drops the oldest finished jobs beyond [`KEEP_FINISHED`].
fn prune(jobs: &mut BTreeMap<u64, Arc<Mutex<Job>>>) {
    let finished: Vec<u64> = jobs
        .iter()
        .filter(|(_, j)| lock(j).state != JobState::Running)
        .map(|(id, _)| *id)
        .collect();
    let excess = finished.len().saturating_sub(KEEP_FINISHED);
    for id in &finished[..excess] {
        jobs.remove(id);
    }
}

/// The `kage://job/<n>` summary.
pub(crate) fn summary(id: u64, job: &Job) -> String {
    let state = match &job.state {
        JobState::Running => "running".to_owned(),
        JobState::Done => "done".to_owned(),
        JobState::Failed(e) => format!("failed ({e})"),
        JobState::Cancelled => "cancelled".to_owned(),
    };
    let mut out = format!(
        "kage://job/{id} state={state} rows={} dropped={}\n",
        job.rows.len(),
        job.dropped
    );
    if let Some(e) = &job.script_error {
        let _ = writeln!(out, "script_error={e}");
    }
    if job.callback_errors > 0 {
        let _ = writeln!(out, "callback_errors={}", job.callback_errors);
    }
    let mut histogram: BTreeMap<i64, usize> = BTreeMap::new();
    for r in &job.rows {
        *histogram.entry(r.status).or_default() += 1;
    }
    let statuses: Vec<String> = histogram.iter().map(|(s, n)| format!("{s}×{n}")).collect();
    let _ = writeln!(out, "statuses: {}", statuses.join(" "));
    let interesting: Vec<&TableRow> = job.rows.iter().filter(|r| r.interesting).collect();
    let shown = if interesting.is_empty() {
        job.rows.iter().take(SHOWN_ROWS).collect()
    } else {
        interesting.into_iter().take(SHOWN_ROWS).collect::<Vec<_>>()
    };
    for r in shown {
        let _ = writeln!(
            out,
            "#{} {} len={} words={} ttlb={}us {}{}",
            r.id,
            r.status,
            r.length,
            r.word_count,
            r.ttlb_us,
            r.words.join("/"),
            r.error
                .as_deref()
                .map(|e| format!(" error={e}"))
                .unwrap_or_default()
        );
    }
    if matches!(job.state, JobState::Failed(_)) || job.script_error.is_some() {
        let tail_start = job.log.len().saturating_sub(512);
        let tail_start = job.log.ceil_char_boundary(tail_start);
        let _ = write!(out, "log:\n{}", &job.log[tail_start..]);
    }
    out
}

/// The request or response text of row `row`.
pub(crate) fn row_text(job: &Job, row: u64, request: bool) -> Result<String> {
    let r = job
        .rows
        .iter()
        .find(|r| r.id == row)
        .ok_or_else(|| KageError::NotFound(format!("row {row}")))?;
    Ok(if request {
        r.request.clone()
    } else {
        r.response
            .clone()
            .unwrap_or_else(|| format!("no response: {}", r.error.as_deref().unwrap_or("?")))
    })
}
