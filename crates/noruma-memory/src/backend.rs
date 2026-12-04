//! Shared [`MemoryBackend`] contract bridging `noruma-memory` (local file store),
//! `noruma-nemo` (SQLite/PostgreSQL memory engine), `noruma-autolearn`, and `noruma-agentcore`.

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use chrono::Utc;
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::Message;
use noruma_tool::tool::Tool;
use serde::{Deserialize, Serialize};

use crate::error::{MemoryError, Result};
use crate::memory::Store;
use crate::relevant::render_for_injection;
use crate::tools::tools as local_memory_tools;

/// Memory write scope (`project` or cross-project `global`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    #[default]
    Project,
    Global,
}

impl MemoryScope {
    /// Canonical lowercase identifier (`"project"` or `"global"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Global => "global",
        }
    }

    /// Parses a scope string (case-insensitive; empty string defaults to [`MemoryScope::Project`]).
    pub fn parse(s: &str) -> Result<Self> {
        s.parse()
    }
}

impl fmt::Display for MemoryScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryScope {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "project" => Ok(Self::Project),
            "global" => Ok(Self::Global),
            other => Err(MemoryError::InvalidScope(other.to_owned())),
        }
    }
}

/// Request handed by `learn` to the active [`MemoryBackend`].
#[derive(Clone, Debug, Default)]
pub struct LearnedLessonRequest {
    pub memory: String,
    pub context: Option<String>,
    pub scope: MemoryScope,
    pub session_id: Option<String>,
    pub cwd: Option<String>,
}

/// Outcome returned after a lesson is persisted by a [`MemoryBackend`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LearnedLessonOutcome {
    pub id: Option<String>,
    pub summary: String,
    pub scope: MemoryScope,
}

/// Unified long-term memory backend interface used by `noruma-agentcore` and `noruma-autolearn`.
pub trait MemoryBackend: Send + Sync {
    /// Short backend identifier (`"local"`, `"nemo"`, etc.).
    fn kind(&self) -> &'static str;

    /// Whether `scope: "global"` is permitted on `learn` / `retain`.
    fn supports_global_scope(&self) -> bool {
        false
    }

    /// Whether a memory-only `learn` call requires write approval.
    ///
    /// Matches OMP semantics: `local` backend and `global` scope always require write approval;
    /// project-scoped `nemo` calls require only read-level approval.
    fn requires_write_approval_for_learn(&self, scope: MemoryScope) -> bool {
        self.kind() == "local" || scope == MemoryScope::Global
    }

    /// Optional standing developer/system instructions appended to the session system prompt.
    fn developer_instructions(&self) -> Option<String> {
        None
    }

    /// Agent-facing tools exposed by this backend (e.g. `RecallMemory`/`RecordMemory` or
    /// `recall`/`retain`/`reflect`/`memory_edit`/`read_memory`).
    fn tools(&self) -> Vec<Tool> {
        Vec::new()
    }

    /// Optional memory context to inject before a user prompt is sent to the model.
    ///
    /// `is_first_turn` is `true` when the session history is empty prior to this user turn.
    fn before_agent_start<'a>(
        &'a self,
        ctx: &'a Ctx,
        history: &'a [Message],
        user_input: &'a str,
        is_first_turn: bool,
    ) -> BoxFuture<'a, Result<Option<String>>>;

    /// Hook called after a top-level prompt finishes with the newly produced messages.
    fn on_turn_complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _new_messages: Vec<Message>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Hook called before context compaction summarizes older turns.
    fn pre_compaction_context<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _messages: &'a [Message],
    ) -> BoxFuture<'a, Result<Option<String>>> {
        Box::pin(async { Ok(None) })
    }

    /// Persists a reusable lesson captured via `learn`.
    fn save_learned_lesson<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: LearnedLessonRequest,
    ) -> BoxFuture<'a, Result<LearnedLessonOutcome>>;

    /// Drains any pending background retention, extraction, or embedding tasks.
    fn flush<'a>(&'a self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Resets session-local tracking (e.g. first-turn injection gate, turn counters).
    fn reset_session(&self) {}
}

/// Configuration for [`LocalBackend`].
#[derive(Clone, Debug)]
pub struct LocalBackendOptions {
    pub auto_inject: bool,
    pub max_inject: usize,
    pub include_index_in_prompt: bool,
    pub max_learned_inject: usize,
}

impl Default for LocalBackendOptions {
    fn default() -> Self {
        Self {
            auto_inject: true,
            max_inject: 3,
            include_index_in_prompt: true,
            max_learned_inject: 20,
        }
    }
}

/// File-backed [`MemoryBackend`] adapter wrapping [`Store`] (`MEMORY.md` + `learned.md`).
pub struct LocalBackend {
    store: Arc<Store>,
    opts: LocalBackendOptions,
    learned_injected: AtomicBool,
}

impl LocalBackend {
    #[must_use]
    pub fn new(store: Arc<Store>, opts: LocalBackendOptions) -> Self {
        Self {
            store,
            opts,
            learned_injected: AtomicBool::new(false),
        }
    }

    #[must_use]
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }
}

impl MemoryBackend for LocalBackend {
    fn kind(&self) -> &'static str {
        "local"
    }

    fn developer_instructions(&self) -> Option<String> {
        self.opts
            .include_index_in_prompt
            .then(|| self.store.system_segment())
    }

    fn tools(&self) -> Vec<Tool> {
        local_memory_tools(&self.store)
    }

    fn before_agent_start<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _history: &'a [Message],
        user_input: &'a str,
        is_first_turn: bool,
    ) -> BoxFuture<'a, Result<Option<String>>> {
        let store = Arc::clone(&self.store);
        let auto_inject = self.opts.auto_inject;
        let max_inject = if self.opts.max_inject == 0 {
            3
        } else {
            self.opts.max_inject
        };
        let max_learned = self.opts.max_learned_inject;
        let inject_learned = is_first_turn && !self.learned_injected.swap(true, Ordering::AcqRel);
        let query = user_input.to_owned();
        Box::pin(async move {
            let mut blocks = Vec::new();
            if inject_learned {
                let learned = store.render_learned_for_injection(max_learned);
                if !learned.is_empty() {
                    blocks.push(learned);
                }
            }
            if auto_inject {
                let mems = store.relevant(&query, max_inject);
                if !mems.is_empty() {
                    blocks.push(render_for_injection(&mems, Utc::now()));
                }
            }
            if blocks.is_empty() {
                Ok(None)
            } else {
                Ok(Some(blocks.join("\n\n")))
            }
        })
    }

    fn save_learned_lesson<'a>(
        &'a self,
        _ctx: &'a Ctx,
        req: LearnedLessonRequest,
    ) -> BoxFuture<'a, Result<LearnedLessonOutcome>> {
        let store = Arc::clone(&self.store);
        Box::pin(async move {
            if req.scope == MemoryScope::Global {
                return Err(MemoryError::UnsupportedScope { backend: "local" });
            }
            let res = store.save_learned_lesson(&req.memory, req.context.as_deref())?;
            if res.stored == 0 {
                return Ok(LearnedLessonOutcome {
                    id: None,
                    summary: format!(
                        "Lesson already recorded in local memory ({} total).",
                        res.total
                    ),
                    scope: MemoryScope::Project,
                });
            }
            Ok(LearnedLessonOutcome {
                id: None,
                summary: format!(
                    "Saved lesson to local memory ({} total; injected in future sessions).",
                    res.total
                ),
                scope: MemoryScope::Project,
            })
        })
    }

    fn reset_session(&self) {
        self.learned_injected.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "noruma-memory-backend-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    #[test]
    fn scope_parse_display_and_errors() {
        assert_eq!(MemoryScope::parse("").unwrap(), MemoryScope::Project);
        assert_eq!(MemoryScope::parse("project").unwrap(), MemoryScope::Project);
        assert_eq!(MemoryScope::parse("GLOBAL").unwrap(), MemoryScope::Global);
        assert_eq!(MemoryScope::Global.to_string(), "global");
        let err = MemoryScope::parse("bogus").unwrap_err();
        assert!(matches!(err, MemoryError::InvalidScope(_)));
        assert_eq!(
            err.to_string(),
            r#"invalid memory scope "bogus" (expected "project" or "global")"#
        );
    }

    #[test]
    fn local_backend_rejects_global_and_injects_learned_on_first_turn_only() {
        let dir = temp_dir("local");
        let backend = LocalBackend::new(Arc::new(Store::new(&dir)), LocalBackendOptions::default());
        let ctx = Ctx::background();

        let err = block_on(backend.save_learned_lesson(
            &ctx,
            LearnedLessonRequest {
                memory: "Global tip".into(),
                scope: MemoryScope::Global,
                ..Default::default()
            },
        ))
        .expect_err("local rejects global");
        assert!(matches!(
            err,
            MemoryError::UnsupportedScope { backend: "local" }
        ));
        assert!(
            err.to_string()
                .contains("Global memory scope is not available")
        );

        let ok = block_on(backend.save_learned_lesson(
            &ctx,
            LearnedLessonRequest {
                memory: "Always run cargo fmt before commit".into(),
                context: Some("workflow".into()),
                scope: MemoryScope::Project,
                ..Default::default()
            },
        ))
        .expect("save project lesson");
        assert!(ok.summary.contains("Saved lesson"));

        let first = block_on(backend.before_agent_start(&ctx, &[], "hi", true))
            .expect("first turn")
            .expect("injected learned");
        assert!(first.contains("Always run cargo fmt before commit"));

        let second =
            block_on(backend.before_agent_start(&ctx, &[], "hi", false)).expect("second turn");
        assert!(second.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
