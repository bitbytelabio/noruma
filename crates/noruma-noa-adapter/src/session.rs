//! Shared state for the NOA compactor and `Compress` tool, plus `materialize` and
//! `rebuild_from_history`.

use std::fmt;
use std::mem;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use chrono::{DateTime, SecondsFormat, Utc};
use noruma_llm::types::{ContentBlock, Message, Role};
use noruma_noa::types::{COMPRESS_TOOL_NAME, NUDGE_MESSAGE_ID};
use noruma_noa::{
    ApplyInput, ApplyResult, Archiver, CompressRange, CompressionState, Config, CoreMessage,
    NoaContentType, NoaRole, NudgeSections, ProcessTurnInput, RebuildInput, active_blocks,
    create_initial_state, default_config, nudge_growth_floor, rebuild_state_from_log,
    render_nudge_text, run_prune_only, validate_config,
};

use crate::compactor::estimate_messages;
use crate::error::{NoaAdapterError, Result};
use crate::guards::{DeadRangeTracker, bound_tool_copies};
use crate::project::{ReassembleOptions, Sidecar, project, reassemble};
use crate::storage::{
    InheritOptions, StateStore, inherit_state, join_path, new_file_archiver, new_reuse_archiver,
};

/// Non-fatal diagnostics callback.
pub type OnWarn = Arc<dyn Fn(&str) + Send + Sync>;
/// Clock callback.
pub type NowFn = Arc<dyn Fn() -> DateTime<Utc> + Send + Sync>;

/// Configures one NOA-managed session.
#[derive(Clone, Default)]
pub struct Options {
    /// Directory where archives and state live. Required.
    pub archive_base_dir: PathBuf,
    /// Subdirectory under `archive_base_dir`; enable defaults to the agent session ID.
    pub session_id: String,
    /// Overrides the defaults (`None` uses `default_config(model_context_limit)`).
    pub config: Option<Config>,
    /// Sizes the default config (`None` defaults to 200,000).
    pub model_context_limit: Option<u64>,
    /// Ancestors to inherit a ledger from, nearest first.
    pub parent_session_ids: Vec<String>,
    /// Non-fatal diagnostics callback.
    pub on_warn: Option<OnWarn>,
    /// Clock callback (`None` uses the system clock).
    pub now: Option<NowFn>,
}

/// Fields guarded by [`Session`]'s mutex.
#[derive(Default)]
struct Inner {
    state: CompressionState,
    last_view: Vec<CoreMessage>,
    sidecar: Option<Sidecar>,
    last_token_count: u64,
    last_sent_tokens: u64,
    attempts: usize,
    suppressed_at_tokens: u64,
    nudged_last_turn: bool,
    last_truncated_count: usize,
    provider_tokens: u64,
    emergency_floor: u64,
    dead_range: DeadRangeTracker,
    last_compress_at: u64,
    provider_tokens_at: u64,
    sent_generation: u64,
    sent_len: usize,
    previous_nudge: noruma_noa::types::NudgeState,
    migrate_legacy: bool,
}

/// State shared between the harness [`crate::Compactor`] and the `Compress` tool.
pub struct Session {
    mu: Mutex<Inner>,
    cfg: Config,
    store: StateStore,
    archiver: Arc<dyn Archiver + Send + Sync>,
    root: String,
    session_id: String,
    now: NowFn,
    on_warn: Option<OnWarn>,
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

pub(crate) fn new_session(o: Options) -> Result<Session> {
    if o.archive_base_dir.as_os_str().is_empty() {
        return Err(NoaAdapterError::NoArchiveDir);
    }
    let valid_id =
        |id: &str| !id.trim().is_empty() && id != "." && id != ".." && !id.contains(['/', '\\']);
    if !valid_id(&o.session_id) || o.parent_session_ids.iter().any(|id| !valid_id(id)) {
        return Err(NoaAdapterError::Store(
            "expected a nonempty single-component session ID".into(),
        ));
    }
    let mut cfg = o
        .config
        .unwrap_or_else(|| default_config(o.model_context_limit.unwrap_or(0)));
    if cfg.model_context_limit == 0 {
        cfg.model_context_limit = 200_000;
    }
    let now: NowFn = o.now.unwrap_or_else(|| Arc::new(Utc::now));
    let root = join_path(&o.archive_base_dir, &o.session_id);
    let s = Session {
        mu: Mutex::new(Inner::default()),
        store: StateStore::new(&root),
        archiver: new_file_archiver(&root),
        root: root.clone(),
        session_id: o.session_id.clone(),
        now,
        on_warn: o.on_warn,
        cfg,
    };
    for w in validate_config(&s.cfg) {
        s.warn(&format!("config: {w}"));
    }
    let mut st = match s.store.load(&o.session_id, &root) {
        Ok(st) => st,
        Err(e) => {
            s.warn(&format!("state: {e} — starting from an empty state"));
            create_initial_state(&o.session_id, &root)
        }
    };
    let migrate_legacy = st.message_refs.by_raw.keys().any(|id| id.starts_with("h_"));
    if !s.store.exists()
        && st.blocks().is_empty()
        && !o.parent_session_ids.is_empty()
        && let Some((inherited, from)) = inherit_state(&InheritOptions {
            archive_base_dir: o.archive_base_dir,
            session_id: o.session_id,
            parent_ids: o.parent_session_ids,
        })
    {
        s.warn(&format!(
            "inherited {} block(s) from session {from}",
            inherited.blocks().len()
        ));
        st = inherited;
    }
    s.lock().migrate_legacy = migrate_legacy;
    s.lock().state = st;
    Ok(s)
}

impl Session {
    pub(crate) fn session_id(&self) -> &str {
        &self.session_id
    }

    pub(crate) fn reset(&self) {
        let mut s = self.lock();
        let mut state = create_initial_state(&self.session_id, &self.root);
        state.next_block_id = s.state.next_block_id;
        let saved = self.store.save(&state);
        *s = Inner {
            state,
            ..Default::default()
        };
        drop(s);
        if let Err(e) = saved {
            self.warn(&format!("state reset failed: {e}"));
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.mu
            .lock()
            .unwrap_or_else(|e| panic!("noaadapter: session lock: {e}"))
    }

    fn warn(&self, msg: &str) {
        if let Some(f) = &self.on_warn {
            f(&format!("noa: {msg}"));
        }
    }

    #[must_use]
    pub fn archive_root(&self) -> &str {
        &self.root
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    #[must_use]
    pub fn state(&self) -> CompressionState {
        self.lock().state.clone()
    }

    /// History projected for one request; `msgs` is never written back.
    #[must_use]
    pub fn view(&self, msgs: &[Message]) -> Vec<Message> {
        let mut guard = self.lock();
        self.render(&mut guard, msgs)
    }

    pub(crate) fn preview_tokens(&self, msgs: &[Message]) -> u64 {
        let mut s = self.lock();
        // The rejected request was not answered. Restore its nudge cadence,
        // then run the candidate exclusively on disposable state.
        s.state.nudge = s.previous_nudge.clone();
        s.nudged_last_turn = false;
        let mut preview = Inner {
            state: s.state.clone(),
            attempts: s.attempts,
            suppressed_at_tokens: s.suppressed_at_tokens,
            emergency_floor: s.emergency_floor,
            provider_tokens: s.provider_tokens,
            provider_tokens_at: s.provider_tokens_at,
            last_compress_at: s.last_compress_at,
            sent_len: s.sent_len,
            ..Default::default()
        };
        drop(s);
        self.render(&mut preview, msgs);
        preview.last_sent_tokens
    }

    fn render(&self, s: &mut Inner, msgs: &[Message]) -> Vec<Message> {
        let (cores, sc) = project(msgs);
        if mem::take(&mut s.migrate_legacy) {
            migrate_replayed_prefix(&mut s.state, &cores);
        }
        let anchor = if s.provider_tokens_at < s.last_compress_at {
            0
        } else {
            s.provider_tokens
        };
        s.sent_generation = s.state.stats.compression_count;
        s.previous_nudge = s.state.nudge.clone();

        let mut cfg = self.cfg.clone();
        if s.emergency_floor > 0 {
            cfg.model_context_limit = s.emergency_floor;
        }
        let (res, tokens) = noruma_noa::pipeline::process_turn_sized(ProcessTurnInput {
            messages: cores,
            state: mem::take(&mut s.state),
            config: cfg.clone(),
            token_count: anchor,
            count_tokens: None,
        });
        s.last_token_count = tokens;
        if msgs.len() > s.sent_len {
            self.note_prior_turn_outcome(s, msgs);
        }
        s.sent_len = msgs.len();
        s.state = res.state;
        s.last_truncated_count = res.truncated_count;

        let mut view = res.messages;
        s.nudged_last_turn = false;
        if let Some(n) = res.nudge
            && self.nudge_allowed(s, tokens)
        {
            let (_voice, text) = render_nudge_text(&n, &NudgeSections::default());
            view.push(CoreMessage {
                id: NUDGE_MESSAGE_ID.into(),
                role: NoaRole::User,
                content_type: NoaContentType::Text,
                text,
                ..CoreMessage::default()
            });
            s.nudged_last_turn = true;
        }
        let mut out = reassemble(&view, msgs, &sc, tagging(&mut s.state));
        let limit = cfg.model_context_limit;
        let target = limit.saturating_mul(7) / 10;
        let mut size = estimate_messages(&out);
        if limit > 0 && size > target {
            let state = &s.state;
            // Only tagged text changes. Images and other non-text costs stay in size.
            let (bounded, trimmed) = bound_tool_copies(view, target, size, |m| {
                let suffix = state
                    .message_refs
                    .by_raw
                    .get(&m.id)
                    .and_then(|r| {
                        state
                            .token_snapshot
                            .get(r)
                            .map(|&n| 1 + crate::identity::ref_tag(r, m, n).len())
                    })
                    .unwrap_or_default();
                ((m.text.len() + suffix) / 4) as u64
            });
            view = bounded;
            if trimmed > 0 {
                s.last_truncated_count += trimmed;
                out = reassemble(&view, msgs, &sc, tagging(&mut s.state));
                size = estimate_messages(&out);
            }
        }
        // A request-only nudge is neither archivable history nor reclaimed context.
        if s.nudged_last_turn {
            view.pop();
        }
        if s.last_truncated_count > 0 {
            crate::project::restore_tool_results(&mut view, msgs, &sc);
        }
        if !s
            .last_view
            .iter()
            .map(|m| &m.id)
            .eq(view.iter().map(|m| &m.id))
        {
            s.dead_range.reset();
        }
        s.sidecar = Some(sc);
        s.last_view = view;
        s.last_sent_tokens = size;
        out
    }

    /// Failure ladder; suppression lifts after a full cadence step.
    fn nudge_allowed(&self, s: &mut Inner, token_count: u64) -> bool {
        if s.attempts < self.cfg.max_compress_attempts {
            return true;
        }
        if token_count.saturating_sub(s.suppressed_at_tokens) >= nudge_growth_floor(&self.cfg) {
            s.attempts = 0;
            s.suppressed_at_tokens = 0;
            return true;
        }
        false
    }

    /// A real user turn resets the ladder; an ignored nudge counts as a failure.
    fn note_prior_turn_outcome(&self, s: &mut Inner, msgs: &[Message]) {
        let Some(last) = msgs.last() else { return };
        if is_real_user_turn(last) {
            s.attempts = 0;
            s.suppressed_at_tokens = 0;
            s.nudged_last_turn = false;
            return;
        }
        if s.nudged_last_turn && !last_assistant_called_compress(msgs) {
            self.note_failed_attempt(s);
            s.nudged_last_turn = false;
        }
    }

    /// Applies one `Compress` call against the shared state.
    pub(crate) fn apply_compression(
        &self,
        ranges: &[CompressRange],
        call_id: &str,
    ) -> Result<(ApplyResult, u64, u64)> {
        let mut s = self.lock();
        let now = (self.now)();
        let res = noruma_noa::apply_compression(ApplyInput {
            ranges: ranges.to_vec(),
            messages: s.last_view.clone(),
            state: s.state.clone(),
            config: self.cfg.clone(),
            call_id: call_id.to_owned(),
            archiver: Some(Arc::clone(&self.archiver)),
            created_at: now.to_rfc3339_opts(SecondsFormat::Secs, true),
            now: now.timestamp(),
            count_tokens: None,
        });
        let before: u64 = s
            .last_view
            .iter()
            .map(|m| noruma_noa::default_count_tokens(&m.text))
            .sum();
        let mut after = before;
        if !res.blocks_created.is_empty() {
            if let Err(e) = self.store.save(&res.state) {
                for block in &res.blocks_created {
                    let _ = self.archiver.remove(&block.archive_path);
                }
                return Err(e);
            }
            let removed: std::collections::HashSet<_> = res
                .blocks_created
                .iter()
                .flat_map(|b| {
                    b.direct_message_ids.iter().cloned().chain(
                        b.direct_block_ids
                            .iter()
                            .map(|id| noruma_noa::refs::summary_message_id(id)),
                    )
                })
                .collect();
            after = s
                .last_view
                .iter()
                .filter(|m| !removed.contains(&m.id))
                .map(|m| noruma_noa::default_count_tokens(&m.text))
                .sum::<u64>()
                + res
                    .blocks_created
                    .iter()
                    .map(|b| {
                        noruma_noa::default_count_tokens(
                            &noruma_noa::render_summary_message(b).text,
                        )
                    })
                    .sum::<u64>();
            s.state = res.state.clone();
            s.attempts = 0;
            s.suppressed_at_tokens = 0;
            s.last_compress_at = s.state.stats.compression_count;
            s.dead_range.reset();
        } else {
            self.note_failed_attempt(&mut s);
            if unresolved(ranges, &s) {
                s.dead_range.record(ranges);
            }
        }
        Ok((res, before, after))
    }

    pub(crate) fn check_dead_range(&self, ranges: &[CompressRange]) -> Option<String> {
        let s = self.lock();
        s.dead_range
            .check(ranges, &s.state)
            .filter(|_| unresolved(ranges, &s))
    }

    pub(crate) fn record_parse_failure(&self) {
        let mut s = self.lock();
        self.note_failed_attempt(&mut s);
    }

    fn note_failed_attempt(&self, s: &mut Inner) {
        s.attempts += 1;
        if s.attempts == self.cfg.max_compress_attempts {
            s.suppressed_at_tokens = s.last_token_count;
        }
    }

    pub(crate) fn note_provider_tokens(&self, n: u64) {
        let mut s = self.lock();
        s.provider_tokens = n;
        s.provider_tokens_at = s.sent_generation;
    }

    pub(crate) fn set_emergency_floor(&self, n: u64) {
        self.lock().emergency_floor = n;
    }

    #[cfg(test)]
    pub(crate) fn tokens_before(&self) -> u64 {
        self.lock().last_token_count
    }

    pub(crate) fn sent_tokens(&self) -> u64 {
        self.lock().last_sent_tokens
    }

    #[cfg(test)]
    pub(crate) fn attempts(&self) -> usize {
        self.lock().attempts
    }

    #[cfg(test)]
    pub(crate) fn set_provider_anchor(&self, tokens: u64, at: u64, last_compress_at: u64) {
        let mut s = self.lock();
        s.provider_tokens = tokens;
        s.provider_tokens_at = at;
        s.last_compress_at = last_compress_at;
    }

    #[cfg(test)]
    pub(crate) fn resolve_for_test(&self, cores: &[CoreMessage]) -> u64 {
        let s = self.lock();
        let est = estimate_projected_tokens(cores, &s.state, &self.cfg);
        if s.provider_tokens_at < s.last_compress_at {
            est
        } else {
            est.max(s.provider_tokens)
        }
    }
}

/// Upgrade legacy same-session refs only along the contiguous replayed prefix.
/// Never infer inheritance from isolated content matches on another branch.
fn migrate_replayed_prefix(state: &mut CompressionState, cores: &[CoreMessage]) {
    use crate::identity::{ClusterCounter, derive_message_id};
    let mut counter = ClusterCounter::new();
    let mut remap = std::collections::HashMap::new();
    for (m, (r, old)) in cores.iter().zip(&mut state.message_refs.by_ref) {
        let expected = counter.next(&derive_message_id(
            m.role,
            m.content_type,
            &m.text,
            &m.tool_call_id,
            &m.tool_name,
        ));
        if expected != *old {
            break;
        }
        state.message_refs.by_raw.remove(old);
        state.message_refs.by_raw.insert(m.id.clone(), r.clone());
        remap.insert(mem::replace(old, m.id.clone()), &m.id);
    }
    for block in &mut state.blocks {
        for id in block
            .direct_message_ids
            .iter_mut()
            .chain(&mut block.effective_message_ids)
        {
            if let Some(new) = remap.get(id) {
                id.clone_from(new);
            }
        }
    }
}

fn unresolved(ranges: &[CompressRange], s: &Inner) -> bool {
    !ranges.is_empty()
        && ranges.iter().all(|r| {
            matches!(
                noruma_noa::boundaries::resolve_boundaries(
                    &r.start_ref,
                    &r.end_ref,
                    &s.last_view,
                    &s.state
                ),
                Err(noruma_noa::NoaError::BoundaryNotFound { .. })
            )
        })
}

/// View reassembly options: ref tags on, first sightings frozen into `st`.
fn tagging(st: &mut CompressionState) -> ReassembleOptions<'_> {
    ReassembleOptions {
        state: Some(st),
        tag: true,
    }
}

/// A user message with content and no tool result.
pub(crate) fn is_real_user_turn(m: &Message) -> bool {
    m.role == Role::User
        && !m.blocks().is_empty()
        && !m
            .blocks()
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolResult { .. }))
}

/// Whether the most recent assistant message called `Compress`.
pub(crate) fn last_assistant_called_compress(msgs: &[Message]) -> bool {
    msgs.iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .is_some_and(|m| {
            m.blocks().iter().any(
                |b| matches!(b, ContentBlock::ToolUse { name, .. } if name == COMPRESS_TOOL_NAME),
            )
        })
}

/// Size of the view that will be sent.
#[cfg(test)]
pub(crate) fn estimate_projected_tokens(
    cores: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
) -> u64 {
    noruma_noa::projected_token_count(cores, state, cfg, None)
}

/// Applies a session's compression state to `msgs` so the session can go on with NOA off (no ref
/// tags). Without active blocks `msgs` comes back as is; on error too.
pub fn materialize(
    msgs: Vec<Message>,
    o: Options,
) -> std::result::Result<Vec<Message>, (Vec<Message>, NoaAdapterError)> {
    if o.archive_base_dir.as_os_str().is_empty() {
        return Err((msgs, NoaAdapterError::NoArchiveDir));
    }
    let sess = match new_session(o) {
        Ok(s) => s,
        Err(e) => return Err((msgs, e)),
    };
    let mut state = sess.state();
    if active_blocks(&state).is_empty() {
        return Ok(msgs);
    }
    let (cores, sc) = project(&msgs);
    if sess.lock().migrate_legacy {
        migrate_replayed_prefix(&mut state, &cores);
    }
    let (pruned, _) = run_prune_only(&cores, state, sess.config());
    Ok(reassemble(
        &pruned,
        &msgs,
        &sc,
        ReassembleOptions::default(),
    ))
}

/// Rebuilds state by replaying the `Compress` calls in `msgs`, adopting archives on disk, and
/// saves the state.
pub fn rebuild_from_history(msgs: &[Message], o: Options) -> Result<Session> {
    let session_id = o.session_id.clone();
    let sess = new_session(o)?;
    let (cores, _) = project(msgs);
    let now = (sess.now)();
    let res = rebuild_state_from_log(&RebuildInput {
        messages: cores,
        config: sess.cfg.clone(),
        archiver: Some(new_reuse_archiver(&sess.root)),
        session_id,
        archive_root: sess.root.clone(),
        count_tokens: None,
        created_at: now.to_rfc3339_opts(SecondsFormat::Secs, true),
        now: now.timestamp(),
    });
    for w in &res.warnings {
        sess.warn(&format!("rebuild: {w}"));
    }
    sess.store.save(&res.state)?;
    sess.lock().state = res.state;
    Ok(sess)
}

#[cfg(test)]
mod tests {
    use noruma_llm::types::empty_raw_json;

    use super::*;

    const NOWHERE: &str = "/nonexistent/noa-x";

    fn opts(config: Option<Config>, limit: Option<u64>) -> Options {
        Options {
            archive_base_dir: PathBuf::from(NOWHERE),
            session_id: "s".into(),
            config,
            model_context_limit: limit,
            ..Options::default()
        }
    }

    fn sess() -> Session {
        new_session(opts(Some(default_config(20_000)), None)).expect("session")
    }

    fn call(name: &str) -> Message {
        Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "c".into(),
                name: name.into(),
                input: Some(empty_raw_json()),
                thought_signature: String::new(),
            }],
        )
    }

    fn result(body: &str) -> Message {
        Message::new(
            Role::User,
            vec![ContentBlock::ToolResult {
                tool_use_id: "c".into(),
                content: vec![ContentBlock::text(body)],
                is_error: false,
            }],
        )
    }

    #[test]
    fn new_session_requires_dir() {
        let err = new_session(Options::default()).expect_err("no archive dir");
        assert!(matches!(err, NoaAdapterError::NoArchiveDir));
        assert!(
            err.to_string()
                .starts_with("noaadapter: ArchiveBaseDir is required — ")
        );
    }

    #[test]
    fn context_limit_defaults() {
        let limit = |o| {
            new_session(o)
                .expect("session")
                .config()
                .model_context_limit
        };
        assert_eq!(limit(opts(Some(default_config(0)), None)), 200_000);
        assert_eq!(limit(opts(None, Some(50_000))), 50_000);
        assert_eq!(limit(opts(None, None)), 200_000);
    }

    #[test]
    fn config_warnings_prefixed() {
        let got = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&got);
        let mut cfg = default_config(20_000);
        cfg.tiers.tier3_trigger = 1;
        let o = Options {
            on_warn: Some(Arc::new(move |m: &str| {
                sink.lock().expect("warn sink").push(m.to_owned());
            })),
            ..opts(Some(cfg), None)
        };
        new_session(o).expect("session");
        let got = got.lock().expect("warn sink");
        assert!(
            got.iter()
                .any(|w| w == "noa: config: Tiers.Tier3Trigger (1) must exceed Tier2Trigger (5)"),
            "{got:?}"
        );
    }

    #[test]
    fn nudge_allowed_ladder() {
        let s = sess();
        let floor = nudge_growth_floor(s.config());
        let mut inner = s.lock();
        inner.attempts = 2;
        assert!(s.nudge_allowed(&mut inner, 0));
        inner.attempts = 3;
        inner.suppressed_at_tokens = 10_000;
        assert!(!s.nudge_allowed(&mut inner, 10_000 + floor - 1));
        assert_eq!(inner.attempts, 3);
        assert!(s.nudge_allowed(&mut inner, 10_000 + floor));
        assert_eq!((inner.attempts, inner.suppressed_at_tokens), (0, 0));
    }

    #[test]
    fn note_failed_attempt_suppresses_at_max() {
        let s = sess();
        let mut inner = s.lock();
        inner.last_token_count = 777;
        s.note_failed_attempt(&mut inner);
        s.note_failed_attempt(&mut inner);
        assert_eq!((inner.attempts, inner.suppressed_at_tokens), (2, 0));
        s.note_failed_attempt(&mut inner);
        assert_eq!((inner.attempts, inner.suppressed_at_tokens), (3, 777));
    }

    #[test]
    fn note_prior_turn_outcome() {
        let s = sess();
        let mut inner = s.lock();
        inner.attempts = 2;
        inner.suppressed_at_tokens = 5;
        inner.nudged_last_turn = true;
        s.note_prior_turn_outcome(&mut inner, &[]);
        assert_eq!(
            (
                inner.attempts,
                inner.suppressed_at_tokens,
                inner.nudged_last_turn
            ),
            (2, 5, true)
        );

        s.note_prior_turn_outcome(&mut inner, &[Message::user_text("next")]);
        assert_eq!(
            (
                inner.attempts,
                inner.suppressed_at_tokens,
                inner.nudged_last_turn
            ),
            (0, 0, false)
        );

        inner.nudged_last_turn = true;
        s.note_prior_turn_outcome(&mut inner, &[call("Read"), result("out")]);
        assert_eq!((inner.attempts, inner.nudged_last_turn), (1, false));

        inner.nudged_last_turn = true;
        s.note_prior_turn_outcome(&mut inner, &[call(COMPRESS_TOOL_NAME), result("panel")]);
        assert_eq!(inner.attempts, 1, "a Compress call is not a failure");
    }

    #[test]
    fn materialize_paths() {
        let msgs = vec![Message::user_text("a"), call("Read"), result("b")];
        let (back, err) = materialize(msgs.clone(), Options::default()).expect_err("no dir");
        assert!(matches!(err, NoaAdapterError::NoArchiveDir));
        assert_eq!(back, msgs);
        assert_eq!(
            materialize(msgs.clone(), opts(None, None)).expect("ok"),
            msgs
        );
    }

    #[test]
    fn view_does_not_mutate_input_and_bounds_copy() {
        let body = "compressible tool output. ".repeat(400);
        let mut msgs = vec![Message::user_text("the task")];
        for _ in 0..6 {
            msgs.push(call("Bash"));
            msgs.push(result(&body));
        }
        for _ in 0..6 {
            msgs.push(Message::user_text("recent. ".repeat(300)));
        }
        let before = msgs.clone();
        let s = sess();
        let out = s.view(&msgs);
        assert_eq!(msgs, before);
        assert!(estimate_messages(&before) > 14_000);
        assert!(estimate_messages(&out) <= 14_000);
    }
}
