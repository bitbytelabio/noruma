//! Running one agent: permits, isolation, output file, child creation, structured-output
//! reminders, classification, report rendering, and background launch.

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use noruma_harness::{Inbox, TerminalReason};
use noruma_llm::context::Ctx;
use noruma_llm::types::Usage;
use noruma_permission::PermissionMode;
use noruma_tool::schema::Schema;
use noruma_tool::task::{ExternalSpec, ExternalTask, KIND_AGENT, Manager};
use noruma_tool::tool::{EmitFn, ProgressInfo};

use crate::error::Result;

use super::definition::AgentDefinition;
use super::isolation::{self, Worktree};
use super::prompts::{
    ChildPrompt, MISSING_SUBMIT_WARNING, SCHEMA_OVERRIDE_WARNING, child_system_prompt,
    submit_reminder,
};
use super::registry::{AgentRegistry, AgentStatus};
use super::runtime::{AgentTree, ChildOutcome, ChildSession, ChildSpec, Subagents, ToolObserver};
use super::submit::{SubmitSlot, Submitted};

/// Reminders sent to a child that ends without calling `SubmitResult`.
const MAX_SUBMIT_REMINDERS: u32 = 3;

/// Outcome of one agent run, as reported to the spawning model.
#[derive(Clone, Debug)]
pub(crate) struct AgentReport {
    pub id: String,
    pub agent: String,
    pub status: AgentStatus,
    pub reason: &'static str,
    pub turns: usize,
    pub usage: Usage,
    pub output_path: Option<PathBuf>,
    pub text: String,
    pub isolation_note: String,
}

impl AgentReport {
    /// `completed`, `failed` or `cancelled`.
    pub const fn status_word(&self) -> &'static str {
        match self.status {
            AgentStatus::Failed => "failed",
            AgentStatus::Cancelled => "cancelled",
            AgentStatus::Running | AgentStatus::Idle | AgentStatus::Done => "completed",
        }
    }

    pub const fn ok(&self) -> bool {
        matches!(self.status, AgentStatus::Idle | AgentStatus::Done)
    }

    /// The `<agent …>` block, the text cut to `max_chars` characters.
    pub fn render(&self, max_chars: usize) -> String {
        let mut b = format!(
            "<agent id=\"{}\" agent=\"{}\" status=\"{}\"",
            self.id,
            self.agent,
            self.status_word()
        );
        if !self.ok() {
            let _ = write!(b, " reason=\"{}\"", self.reason);
        }
        let output_path = self.output_path.as_deref().unwrap_or(Path::new(""));
        let _ = writeln!(
            b,
            " resumable=\"{}\" turns=\"{}\" tokens_in=\"{}\" tokens_out=\"{}\" output=\"{}\">",
            self.status == AgentStatus::Idle,
            self.turns,
            self.usage.input_tokens,
            self.usage.output_tokens,
            output_path.display()
        );
        b.push_str(&truncate(&self.text, max_chars, output_path));
        b.push('\n');
        if !self.isolation_note.is_empty() {
            b.push_str(&self.isolation_note);
            b.push('\n');
        }
        b.push_str("</agent>");
        b
    }

    /// The completion notification summary.
    pub fn summary(&self) -> String {
        let output_path = self.output_path.as_deref().unwrap_or(Path::new(""));
        format!(
            "Agent {} ({}) {} after {} turns. Result:\n{}",
            self.id,
            self.agent,
            self.status_word(),
            self.turns,
            truncate(&self.text, 2000, output_path)
        )
    }
}

/// The first `max` characters of `s`, with a pointer to the full output when cut.
pub(crate) fn truncate(s: &str, max: usize, path: &Path) -> String {
    match s.char_indices().nth(max) {
        None => s.to_owned(),
        Some((i, _)) => format!("{}\n…[truncated; full output: {}]", &s[..i], path.display()),
    }
}

/// A resolved new agent run.
pub(crate) struct Launch {
    pub id: String,
    pub def: AgentDefinition,
    pub task: String,
    pub context: String,
    /// Selected model key (`None` = inherit the spawning session's model).
    pub model: Option<String>,
    pub effort: Option<String>,
    pub permission_mode: PermissionMode,
    pub schema: Option<Schema>,
    pub isolated: bool,
    pub inbox: Arc<Inbox>,
    /// The spawning call's working directory (isolation source).
    pub working_dir: Option<PathBuf>,
    /// Foreground progress callback.
    pub emit: Option<EmitFn>,
    /// The background task to complete (background runs only).
    pub ext: Option<ExternalTask>,
}

/// The agent's output file.
pub(crate) fn output_file(tree: &AgentTree, id: &str) -> PathBuf {
    tree.artifacts_dir.join(format!("{id}.md"))
}

/// Creates the output file of `id`; false when it exists. Sessions of one task share the
/// directory, and each of them numbers its agents from one.
pub(crate) fn claim_output(tree: &AgentTree, id: &str) -> bool {
    let created = fs::create_dir_all(&tree.artifacts_dir).and_then(|()| {
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output_file(tree, id))
    });
    // Without the file the agent still runs; `start_log` reports the error.
    !matches!(created, Err(e) if e.kind() == io::ErrorKind::AlreadyExists)
}

/// Marks an agent failed whose run ends without a report: its code panicked, or the call that
/// waited for it was dropped. Otherwise it would count as running, and take messages, forever.
struct Unreported<'a> {
    registry: &'a AgentRegistry,
    id: String,
    /// Runs the registry had counted before this one.
    runs: u32,
}

impl<'a> Unreported<'a> {
    fn new(tree: &'a AgentTree, id: &str) -> Self {
        Self {
            registry: &tree.registry,
            id: id.to_owned(),
            runs: tree.registry.runs(id),
        }
    }
}

impl Drop for Unreported<'_> {
    fn drop(&mut self) {
        self.registry.fail_unreported(&self.id, self.runs);
    }
}

fn early(
    id: &str,
    agent: &str,
    status: AgentStatus,
    reason: &'static str,
    text: String,
) -> AgentReport {
    AgentReport {
        id: id.to_owned(),
        agent: agent.to_owned(),
        status,
        reason,
        turns: 0,
        usage: Usage::default(),
        output_path: None,
        text,
        isolation_note: String::new(),
    }
}

/// Records a finished run: updates the registry before signalling the background task waiter,
/// so a woken parent calling `SendMessage` sees the final status and session immediately instead
/// of pushing into a stopped child's inbox.
fn settle(
    tree: &AgentTree,
    ext: Option<ExternalTask>,
    report: &AgentReport,
    outcome: &ChildOutcome,
    session: Option<Box<dyn ChildSession>>,
) {
    tree.registry
        .finish(&report.id, report.status, outcome, session);
    if let Some(ext) = ext {
        ext.finish(report.ok(), &report.summary());
    }
}

/// Runs a new agent to completion and records it in the registry.
pub(crate) async fn run_one(
    sa: &Subagents,
    tree: &AgentTree,
    ctx: &Ctx,
    mut l: Launch,
) -> AgentReport {
    let _unreported = Unreported::new(tree, &l.id);
    let ext = l.ext.take();
    let finish_early = |r: AgentReport, ext: Option<ExternalTask>| {
        let outcome = ChildOutcome {
            reason: if r.status == AgentStatus::Cancelled {
                TerminalReason::AbortedStreaming
            } else {
                TerminalReason::ModelError
            },
            error: (r.status == AgentStatus::Failed).then(|| r.text.clone()),
            ..ChildOutcome::default()
        };
        settle(tree, ext, &r, &outcome, None);
        r
    };
    let name = l.def.name.clone();
    let permit = tokio::select! {
        p = sa.permits.acquire() => p.ok(),
        () = ctx.done() => None,
    };
    if permit.is_none() || ctx.err().is_some() {
        return finish_early(
            early(
                &l.id,
                &name,
                AgentStatus::Cancelled,
                "cancelled",
                "cancelled before start".into(),
            ),
            ext,
        );
    }
    let worktree = if l.isolated {
        let default_iso = super::options::IsolationOptions::default();
        let iso = tree.opts.isolation.as_ref().unwrap_or(&default_iso);
        let sid = tree.session_id();
        let sid = if sid.is_empty() { "noruma" } else { &sid };
        match isolation::setup(iso, l.working_dir.as_deref(), &format!("{sid}-{}", l.id)).await {
            Ok(wt) => Some(wt),
            Err(e) => {
                return finish_early(
                    early(
                        &l.id,
                        &name,
                        AgentStatus::Failed,
                        "error",
                        format!("isolation setup failed: {e}"),
                    ),
                    ext,
                );
            }
        }
    } else {
        None
    };
    let log = start_log(tree, &l.id, &name, &l.task);
    tree.registry
        .update(&l.id, |i| i.output_path.clone_from(&log));
    let system_prompt = child_system_prompt(
        tree,
        &ChildPrompt {
            def: &l.def,
            context: &l.context,
            id: &l.id,
            owner: &sa.owner,
            worktree: worktree.as_ref().map(|w| w.dir.as_path()),
            schema: l.schema.as_ref(),
        },
    );
    let slot = l.schema.map(SubmitSlot::new);
    if let Some(slot) = &slot {
        tree.registry.set_slot(&l.id, Arc::clone(slot));
    }
    let max_turns = l
        .def
        .max_turns
        .filter(|&n| n > 0)
        .or_else(|| tree.opts.max_turns.filter(|&n| n > 0));
    let thinking_level = l
        .effort
        .as_deref()
        .and_then(|s| s.parse().ok())
        .or(l.def.thinking_level);
    let spec = ChildSpec {
        agent_id: l.id.clone(),
        definition: l.def,
        system_prompt,
        model: l.model,
        reasoning_effort: l.effort,
        thinking_level,
        working_dir: worktree.as_ref().map(|w| w.child_cwd.clone()),
        permission_mode: l.permission_mode,
        max_turns,
        max_duration: tree.opts.max_duration,
        depth: sa.depth + 1,
        inbox: l.inbox,
        submit: slot.clone(),
        transcript_session_id: tree.session_id(),
    };
    let session = match sa.factory.create(ctx, spec).await {
        Ok(s) => s,
        Err(e) => {
            if let Some(wt) = &worktree {
                isolation::cleanup(wt).await;
            }
            let mut r = early(&l.id, &name, AgentStatus::Failed, "error", e.to_string());
            r.output_path.clone_from(&log);
            write_result(log.as_deref(), &r);
            return finish_early(r, ext);
        }
    };
    drive(
        tree,
        ctx,
        Drive {
            id: l.id,
            agent: name,
            session,
            input: l.task,
            slot,
            worktree,
            log,
            emit: l.emit,
            ext,
        },
    )
    .await
}

/// A run of an existing session.
pub(crate) struct Drive {
    pub id: String,
    pub agent: String,
    pub session: Box<dyn ChildSession>,
    pub input: String,
    pub slot: Option<Arc<SubmitSlot>>,
    pub worktree: Option<Worktree>,
    pub log: Option<PathBuf>,
    pub emit: Option<EmitFn>,
    pub ext: Option<ExternalTask>,
}

/// Runs `d.input` on `d.session`, classifies the outcome, writes the output file and records
/// the run in the registry.
pub(crate) async fn drive(tree: &AgentTree, ctx: &Ctx, mut d: Drive) -> AgentReport {
    let _unreported = Unreported::new(tree, &d.id);
    let observer = observer(d.log.clone(), d.emit.clone(), &d.id);
    let mut outcome = if ctx.err().is_some() {
        ChildOutcome {
            reason: TerminalReason::AbortedStreaming,
            ..Default::default()
        }
    } else {
        d.session.run(ctx, d.input, Arc::clone(&observer)).await
    };
    if let Some(slot) = &d.slot {
        let mut n = 0;
        while n < MAX_SUBMIT_REMINDERS
            && !slot.is_filled()
            && outcome.reason == TerminalReason::Completed
            && outcome.error.is_none()
            && ctx.err().is_none()
        {
            n += 1;
            let more = d
                .session
                .run(ctx, submit_reminder(n), Arc::clone(&observer))
                .await;
            outcome.usage += more.usage;
            outcome.turns = outcome.turns.saturating_add(more.turns);
            outcome.text = more.text;
            outcome.reason = more.reason;
            outcome.error = more.error;
        }
    }
    // A message that arrived as the child stopped: its sender was told that it is delivered.
    let inbox = tree.registry.inbox(&d.id);
    while let Some(inbox) = &inbox
        && outcome.reason == TerminalReason::Completed
        && outcome.error.is_none()
        && ctx.err().is_none()
        && !inbox.is_empty()
    {
        let messages = inbox.drain().join("\n\n");
        let more = d.session.run(ctx, messages, Arc::clone(&observer)).await;
        outcome.usage += more.usage;
        outcome.turns = outcome.turns.saturating_add(more.turns);
        if !more.text.trim().is_empty() {
            if !outcome.text.trim().is_empty() {
                outcome.text.push_str("\n\n");
            }
            outcome.text.push_str(&more.text);
        }
        outcome.reason = more.reason;
        outcome.error = more.error;
    }
    let submitted = d.slot.as_ref().and_then(|s| s.take());
    let status = classify(ctx, &outcome, submitted.as_ref(), d.worktree.is_some());
    let mut note = String::new();
    if let Some(wt) = &d.worktree {
        let apply = tree.opts.isolation.as_ref().is_none_or(|i| i.apply);
        let patch = tree.artifacts_dir.join(format!("{}.patch", d.id));
        note = isolation::finalize(wt, apply, status == AgentStatus::Done, &patch).await;
        isolation::cleanup(wt).await;
    }
    let text = result_text(&outcome, status, d.slot.is_some(), submitted.as_ref());
    let reason = match outcome.reason {
        TerminalReason::Completed if status == AgentStatus::Cancelled => "cancelled",
        TerminalReason::Completed if outcome.error.is_some() => "error",
        other => other.as_str(),
    };
    let report = AgentReport {
        id: d.id.clone(),
        agent: d.agent,
        status,
        reason,
        turns: outcome.turns,
        usage: outcome.usage,
        output_path: d.log.clone(),
        text,
        isolation_note: note,
    };
    write_result(d.log.as_deref(), &report);
    if let (Some(log), Some(Submitted::Data { data, .. })) = (&d.log, &submitted) {
        let json = log.with_extension("json");
        if let Err(e) = fs::write(&json, serde_json::to_vec_pretty(data).unwrap_or_default()) {
            tracing::warn!("subagent: write {}: {e}", json.display());
        }
    }
    settle(tree, d.ext, &report, &outcome, Some(d.session));
    report
}

fn classify(
    ctx: &Ctx,
    o: &ChildOutcome,
    submitted: Option<&Submitted>,
    isolated: bool,
) -> AgentStatus {
    if ctx.err().is_some() || o.reason.is_aborted() {
        return AgentStatus::Cancelled;
    }
    if o.error.is_some()
        || o.reason != TerminalReason::Completed
        || matches!(submitted, Some(Submitted::Error(_)))
    {
        return AgentStatus::Failed;
    }
    if isolated {
        AgentStatus::Done
    } else {
        AgentStatus::Idle
    }
}

fn result_text(
    o: &ChildOutcome,
    status: AgentStatus,
    has_schema: bool,
    submitted: Option<&Submitted>,
) -> String {
    let mut text = match submitted {
        Some(Submitted::Data {
            data,
            schema_overridden,
        }) => {
            let pretty = serde_json::to_string_pretty(data).unwrap_or_default();
            if *schema_overridden {
                format!("{SCHEMA_OVERRIDE_WARNING}\n\n{pretty}")
            } else {
                pretty
            }
        }
        Some(Submitted::Error(e)) => format!("Blocked: {e}"),
        None if has_schema && status != AgentStatus::Cancelled => {
            format!("{MISSING_SUBMIT_WARNING}\n\n{}", o.text)
        }
        None => o.text.clone(),
    };
    if status == AgentStatus::Cancelled {
        let partial = text.trim();
        text = if partial.is_empty() {
            format!("[cancelled after {} turns]", o.turns)
        } else {
            format!("[cancelled after {} turns]\n{partial}", o.turns)
        };
    }
    if let Some(e) = &o.error {
        if text.trim().is_empty() {
            text = format!("Error: {e}");
        } else {
            let _ = write!(text, "\n\nError: {e}");
        }
    }
    if text.trim().is_empty() {
        "(no output)".into()
    } else {
        text
    }
}

/// Reports each tool a child calls to its output file and the foreground progress callback.
fn observer(log: Option<PathBuf>, emit: Option<EmitFn>, id: &str) -> ToolObserver {
    let id = id.to_owned();
    Arc::new(move |tool: &str| {
        if let Some(path) = &log {
            let appended = fs::OpenOptions::new()
                .append(true)
                .open(path)
                .and_then(|mut f| writeln!(f, "- {tool}"));
            if let Err(e) = appended {
                tracing::warn!("subagent: append {}: {e}", path.display());
            }
        }
        if let Some(emit) = &emit {
            emit(ProgressInfo {
                message: format!("{id}: {tool}"),
            });
        }
    })
}

/// Writes the running header of `{id}.md`; `None` when it cannot be written.
fn start_log(tree: &AgentTree, id: &str, agent: &str, task: &str) -> Option<PathBuf> {
    let path = output_file(tree, id);
    let written = fs::create_dir_all(&tree.artifacts_dir).and_then(|()| {
        fs::write(
            &path,
            format!("# Agent {id} ({agent})\nstatus: running\n\n## Task\n{task}\n\n## Activity\n"),
        )
    });
    match written {
        Ok(()) => Some(path),
        Err(e) => {
            tracing::warn!("subagent: write {}: {e}", path.display());
            None
        }
    }
}

/// Appends a resumed run's message to `{id}.md` and marks it running again.
pub(crate) fn resume_log(path: Option<&Path>, message: &str) -> Option<PathBuf> {
    let path = path.filter(|p| !p.as_os_str().is_empty())?;
    let body = fs::read_to_string(path).ok()?;
    let mut body = set_status(&body, "running");
    let _ = write!(body, "\n## Message\n{message}\n\n## Activity\n");
    match fs::write(path, body) {
        Ok(()) => Some(path.to_path_buf()),
        Err(e) => {
            tracing::warn!("subagent: write {}: {e}", path.display());
            None
        }
    }
}

fn set_status(body: &str, word: &str) -> String {
    let mut out = String::with_capacity(body.len() + 16);
    let mut done = false;
    for line in body.split_inclusive('\n') {
        if !done && line.starts_with("status: ") {
            let _ = writeln!(out, "status: {word}");
            done = true;
        } else {
            out.push_str(line);
        }
    }
    out
}

fn write_result(log: Option<&Path>, r: &AgentReport) {
    let Some(path) = log else {
        return;
    };
    let body = fs::read_to_string(path).unwrap_or_default();
    let mut body = set_status(&body, r.status_word());
    let _ = write!(body, "\n## Result\n{}\n", r.text);
    if !r.isolation_note.is_empty() {
        let _ = writeln!(body, "\n{}", r.isolation_note);
    }
    if let Err(e) = fs::write(path, body) {
        tracing::warn!("subagent: write {}: {e}", path.display());
    }
}

/// Registers `id` as a background task whose cancel function the registry also holds. The run
/// must get the returned context and hand the [`ExternalTask`] to [`settle`] through its
/// `Launch` or `Drive`. The context is cancelled with the task manager's root but carries
/// `parent`'s session metadata and extensions.
pub(crate) fn register_background(
    tasks: &Manager,
    tree: &AgentTree,
    parent: &Ctx,
    id: &str,
    command: String,
    description: String,
) -> Result<(Ctx, ExternalTask)> {
    let (cctx, cancel) = tasks.root_ctx().with_cancel_values_of(parent);
    let ext = tasks.register_external(ExternalSpec {
        id: id.to_owned(),
        kind: KIND_AGENT.into(),
        command,
        description,
        output_path: output_file(tree, id).to_string_lossy().into_owned(),
        cancel: Some(cancel.clone()),
        hold_stop: true,
    })?;
    tree.registry.set_cancel(id, cancel);
    Ok((cctx, ext))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_on_char_boundary() {
        assert_eq!(truncate("héllo", 10, Path::new("/p")), "héllo");
        assert_eq!(
            truncate("héllo", 2, Path::new("/p")),
            "hé\n…[truncated; full output: /p]"
        );
    }

    #[test]
    fn replaces_status_line() {
        assert_eq!(
            set_status("# A\nstatus: running\n\nstatus: x\n", "failed"),
            "# A\nstatus: failed\n\nstatus: x\n"
        );
    }

    #[test]
    fn classify_marks_unfinished_budget_and_hook_stops_failed() {
        let ctx = Ctx::background();
        for reason in [
            TerminalReason::MaxTurns,
            TerminalReason::Timeout,
            TerminalReason::StopHookPrevented,
            TerminalReason::HookStopped,
        ] {
            let o = ChildOutcome {
                reason,
                ..ChildOutcome::default()
            };
            assert_eq!(
                classify(&ctx, &o, None, true),
                AgentStatus::Failed,
                "{reason}"
            );
            assert_eq!(
                classify(&ctx, &o, None, false),
                AgentStatus::Failed,
                "{reason}"
            );
        }
        let ok = ChildOutcome {
            reason: TerminalReason::Completed,
            ..ChildOutcome::default()
        };
        assert_eq!(classify(&ctx, &ok, None, true), AgentStatus::Done);
        assert_eq!(classify(&ctx, &ok, None, false), AgentStatus::Idle);
    }
}
