//! Public entry point of the SDK. [`Session`] aggregates the provider, tools, permission
//! policy and hooks into a stateful conversation whose [`Session::prompt`] streams the agent
//! loop; [`run`] is the one-shot form. The SDK injects no system prompt of its own: the host
//! controls it through [`Options::system_prompt`].

use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Local};
use futures::StreamExt as _;
use noruma_autolearn::{
    AutoLearnController, CaptureSnapshot, LiveAutoLearnSettings, ManagedSkillStore,
    RefreshSkillsFn, TurnEndSignal, learn_tool, manage_skill_tool, render_autolearn_guidance,
};
#[cfg(feature = "browser")]
use noruma_browser::{BrowserManager, BrowserOptions};
use noruma_compaction::compaction::{Compactor as Compaction, Config, PreCompactionContextFn};
use noruma_compaction::summarizer::{metered_handoff, metered_summarizer};
#[cfg(feature = "dap")]
use noruma_dap::{DebugManager, DebugOptions};
use noruma_harness::error::HarnessError;
use noruma_harness::event::{Event, Terminal, TerminalReason, TtsrAction, TtsrEvent};
use noruma_harness::query::{
    Compactor, GoalGate, HookRunner, ModeFn, QueryDeps, QueryInput, Recorder, Settlement,
    TtsrCheckContext, TtsrRunner, TtsrSource, query,
};
use noruma_harness::{Inbox, frame_untrusted};
use noruma_llm::boundary::{BoundaryMeta, pair_tool_blocks};
use noruma_llm::context::{BoxFuture, Ctx};
#[cfg(test)]
use noruma_llm::error::LlmError;
use noruma_llm::provider::{ModelEntry, Provider};
use noruma_llm::skillmsg::{loaded_skills, skill_invocation_name};
use noruma_llm::thinking::{ThinkingBudgets, ThinkingLevel};
use noruma_llm::ttsrmsg::is_ttsr_message;
use noruma_llm::types::{CacheRetention, CompletionRequest, ContentBlock, Message, Role, Usage};
#[cfg(test)]
use noruma_llm::{context::BoxStream, provider::Completion, types::StreamEvent};
use noruma_mcp::{
    Client as McpClient, HttpConfig as McpHttpConfig, InProcessServer, InProcessTool,
    InProcessToolSpec, StdioConfig as McpStdioConfig, mcp::in_process_server,
};
use noruma_memory::{LocalBackend, LocalBackendOptions, MemoryBackend, Store as MemoryStore};
use noruma_permission::PermissionMode;
use noruma_permission::pipeline::CanUseTool;
use noruma_plan::{
    Approver, Controller, DEFAULT_MAX_NUDGES, DEFAULT_MAX_TOTAL_NUDGES, DEFAULT_MAX_VERIFICATIONS,
    GoalController, GoalDefaults, GoalSpec, GoalVerifier, complete_goal_tool, tools_with_goal,
};
use noruma_skill::discovery::{SkillDiscoveryOptions, discover as discover_skills};
use noruma_skill::skill::Registry as Skills;
use noruma_subagent::{
    AgentTree, Spawns, SubagentOptions, Subagents, agent_tool, normalize_tool_name,
    send_message_tool,
};
use noruma_tool::ask::{AskUserFunc, ask_user_question_tool};
use noruma_tool::deferred::{ToolList, UnlockSet, execute_extra_tool, search_extra_tools_tool};
use noruma_tool::edit::{EDIT_FAMILY, EditEnv, EditSettings, edit_tools};
use noruma_tool::eval::{EvalHandle, EvalOptions, eval_tool_with_handle};
use noruma_tool::find::{FindOptions, find_tool};
use noruma_tool::http::CheckRedirect;
use noruma_tool::registry::{Registry, default_tools_with};
use noruma_tool::sandbox::SandboxConfig;
use noruma_tool::shell_session::interactive_shell_disabled_with;
use noruma_tool::shell_tools::shell_session_tools_with;
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::task::{Manager, background_tasks_disabled_with};
use noruma_tool::task_tools::{
    monitor_tool, task_list_tool, task_output_tool, task_stop_tool, wait_tool,
};
use noruma_tool::todo::TodoStore;
use noruma_tool::tool::Tool;
use noruma_tool::webfetch::{WebFetchConfig, redirect_within_rules, web_fetch_tool};
use noruma_tool::websearch::{SearchSource, WebSearchConfig, web_search_tool};
use noruma_transcript::transcript::{
    RewindMode, Store as TranscriptStore, Writer, generate_session_id,
};
use noruma_ttsr::{
    ActiveRules, BucketOptions, DiscoveryOptions, Rule, Settings as TtsrSettings, TtsrManager,
    bucket_rules, discover as discover_rules, render_always_apply, render_rulebook,
};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use tracing::warn as log_warn;

use crate::checkpoint::{
    CheckpointManager, CheckpointOptions, CheckpointSummary, RewindReport, prompt_checkpoint_label,
};
use crate::error::{AgentError, Result};
use crate::subagent::{ChildLink, SessionFactory, SubagentId, SubagentToolsFn};

const DEFAULT_MCP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Receives configuration warnings during [`Session::new`].
pub type OnWarn = Arc<dyn Fn(&str) + Send + Sync>;
/// Extra `<system-reminder>` content, read before each prompt.
pub type ReminderFn = Arc<dyn Fn() -> String + Send + Sync>;
/// Host callback reporting whether goal mode is currently active (used by `AutoLearnController`).
pub type GoalModeFn = Arc<dyn Fn() -> bool + Send + Sync>;

/// Configures a [`Session`].
#[derive(Clone, Default)]
pub struct Options {
    /// The LLM backend when `model` is `None`.
    pub provider: Option<Arc<dyn Provider>>,
    /// Named models: providers plus their prompt segments. The one registry for this session and
    /// its subagents.
    pub models: HashMap<String, ModelEntry>,
    /// Key of `models` the session starts on; `None` = `provider`, no model prompt.
    pub model: Option<String>,
    /// Turns off every model's prompt segments (this session and its subagents).
    pub disable_model_prompts: bool,
    /// Host-controlled system prompt segments.
    pub system_prompt: Vec<String>,
    /// Added after `system_prompt`.
    pub append_system_prompt: Vec<String>,
    /// Index marking the cacheable prefix of the system prompt (`None` = off).
    pub dynamic_boundary: Option<usize>,
    /// `None` uses the default toolset; `Some(vec![])` registers no built-in tools.
    pub tools: Option<Vec<Tool>>,
    /// Extra tools registered on top of `tools` (or the default toolset when `tools` is `None`),
    /// without disabling managed edit-variant swapping.
    pub extra_tools: Vec<Tool>,
    /// Tools whose schemas are withheld; non-empty adds `SearchExtraTools` and
    /// `ExecuteExtraTool`.
    pub deferred_tools: Vec<String>,
    /// Which of `deferred_tools` the definition of `ExecuteExtraTool` lists, and when to use them.
    pub tool_list: Arc<ToolList>,
    /// Gates which deferred tools are callable; `None` with deferred tools seeds one holding all
    /// of them.
    pub unlock_set: Option<Arc<UnlockSet>>,
    /// Interactive approval callback.
    pub can_use_tool: Option<CanUseTool>,
    /// Allow rules.
    pub allowed_tools: Vec<String>,
    /// Deny rules.
    pub disallowed_tools: Vec<String>,
    /// Permission mode (defaults to [`PermissionMode::Default`]).
    pub permission_mode: PermissionMode,
    /// Lifecycle hooks; a runner answering [`HookRunner::as_hook_firer`] also gets
    /// `SessionStart` and `UserPromptSubmit`.
    pub hooks: Option<Arc<dyn HookRunner>>,
    /// Select the larger model window for automatic compaction (`None` defaults to true).
    pub extended_context: Option<bool>,
    /// Explicit built-in context management. Overrides model windows; `compactor` wins over both.
    /// With `compactor`, used only as the subagent built-in fallback.
    pub compaction: Option<Config>,
    /// Host-managed context; wins over `compaction`.
    pub compactor: Option<Arc<dyn Compactor>>,
    /// Non-fatal configuration warning callback.
    pub on_warn: Option<OnWarn>,
    /// Enables plan mode.
    pub plan: Option<PlanOptions>,
    /// Enables long-term memory (`LocalBackend` or `NemoBackend`).
    pub memory: Option<MemoryOptions>,
    /// Adds the `Skill` tool (pre-populated registry).
    pub skills: Option<Arc<Skills>>,
    /// Runs 3-pass skill discovery (including dead-last `managed-skills`) when `skills` is `None`.
    pub skills_discovery: Option<SkillDiscoveryOptions>,
    /// Enables managed skills (`manage_skill`), `learn`, and post-turn background knowledge
    /// capture with prompt-cache reuse.
    pub autolearn: Option<AutoLearnOptions>,
    /// Enables Time-Traveling Stream Rules and 3-bucket rule routing.
    pub ttsr: Option<TtsrOptions>,
    /// Enables the `WebFetch` tool.
    pub enable_web_fetch: bool,
    /// Optional proxy URL for `WebFetch`.
    pub web_fetch_proxy: String,
    /// Optional CA cert PEM path for `WebFetch`.
    pub web_fetch_ca_cert: String,
    /// Skips TLS verification for `WebFetch` when true.
    pub web_fetch_insecure_tls: bool,
    /// Redirect policy callback for `WebFetch`.
    pub web_fetch_check_redirect: Option<CheckRedirect>,
    /// Custom DNS resolver for `WebFetch`.
    pub web_fetch_resolver: Option<Arc<dyn reqwest::dns::Resolve>>,
    /// Disables fallback to direct client on proxy error.
    pub web_fetch_disable_direct_retry: bool,
    /// Enables `web_search`; a misconfigured backend drops the tool.
    pub enable_web_search: bool,
    /// The built-in search backend to ask while `web_search_sources` is empty.
    pub web_search_backend: String,
    /// The search sources in the order they are asked.
    pub web_search_sources: Vec<SearchSource>,
    /// Brave Search API key.
    pub brave_search_api_key: String,
    /// Tavily Search API key.
    pub tavily_search_api_key: String,
    /// Keenable Search API key.
    pub keenable_search_api_key: String,
    /// Keenable Search title.
    pub keenable_search_title: String,
    /// DeepSeek Search API key.
    pub deepseek_search_api_key: String,
    /// Exa Search API key.
    pub exa_search_api_key: String,
    /// Optional proxy URL for `web_search`.
    pub web_search_proxy: String,
    /// Optional CA cert PEM path for `web_search`.
    pub web_search_ca_cert: String,
    /// Skips TLS verification for `web_search` when true.
    pub web_search_insecure_tls: bool,
    /// Adds `TodoWrite` backed by this store.
    pub todos: Option<Arc<TodoStore>>,
    /// Adds `AskUserQuestion`.
    pub ask_user: Option<AskUserFunc>,
    /// Adds the `Debug` tool (DAP client with IDA symbol-map support).
    #[cfg(feature = "dap")]
    pub debug: Option<DebugOptions>,
    /// Adds the `Browser` tool (CDP + ShardX multi-profile browser automation).
    #[cfg(feature = "browser")]
    pub browser: Option<BrowserOptions>,
    /// Dynamic `<system-reminder>` content callback.
    pub system_reminder_func: Option<ReminderFn>,
    /// Maximum tool turns per prompt (`None` = unlimited).
    pub max_turns: Option<usize>,
    /// Wall-clock budget (`None` = off).
    pub max_duration: Option<Duration>,
    /// Wrap-up phase run when a turn or duration budget is hit.
    pub settlement: Option<Settlement>,
    /// Output token limit (`None` = harness default).
    pub max_tokens: Option<u32>,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Maximum concurrent tool calls (`None` = harness default).
    pub max_concurrency: Option<usize>,
    /// Working directory for file tools and Bash.
    pub working_dir: Option<PathBuf>,
    /// Directory where oversized tool outputs spill.
    pub tool_output_dir: Option<PathBuf>,
    /// Per-tool output budget in bytes (`None` = harness default).
    pub max_tool_output_chars: Option<usize>,
    /// Frames tool text as untrusted data.
    pub untrusted_output_boundary: bool,
    /// Extra `KEY=VALUE` entries for Bash subprocesses.
    pub bash_env: Vec<String>,
    /// Persists the conversation (see [`Session::resume`]).
    pub transcript: Option<Arc<TranscriptStore>>,
    /// Session identifier (`None` generates one).
    pub session_id: Option<String>,
    /// Output token budget for automatic continuation (`None` = off).
    pub token_budget: Option<u64>,
    /// Retry a `max_tokens` truncation with a higher cap first.
    pub escalate_max_tokens: bool,
    /// Disables background task tools and process management.
    pub disable_background_tasks: bool,
    /// Use one non-streaming request per model call.
    pub non_streaming: bool,
    /// See [`QueryInput::eager_calls`]: only for a session that is never resumed.
    pub eager_calls: bool,
    /// Overrides the loop's side-effect boundaries.
    pub deps: QueryDeps,
    /// Enables subagents: the `Agent`, `SendMessage` and (with background tasks) `Wait` tools.
    pub subagents: Option<SubagentOptions>,
    /// Builds a subagent's own toolset instead of inheriting this session's tools (`None` or a
    /// `None` result inherits). Never passed on to the child.
    pub subagent_tools: Option<SubagentToolsFn>,
    /// Per-request reasoning effort (`None` = provider's configured effort).
    pub reasoning_effort: Option<String>,
    /// Unified cross-provider thinking level (`None` = provider default / legacy fields).
    pub thinking_level: Option<ThinkingLevel>,
    /// Optional per-level thinking token budgets.
    pub thinking_budgets: Option<ThinkingBudgets>,
    /// Suppresses visible thinking summaries where supported.
    pub hide_thinking_summary: bool,
    /// Per-request Anthropic prompt-cache retention (`None` = provider's configured retention).
    pub cache_retention: Option<CacheRetention>,
    /// Keeps only the tools whose normalized name (see [`normalize_tool_name`]) is listed. The
    /// subagent tools (`Agent`, `SendMessage`, `Wait`, `SubmitResult`) are added after it.
    pub tool_allowlist: Option<Vec<String>>,
    /// Edit tool variant and behavior; `model_variants` keys match `Options.model`
    /// case-insensitively. Applies to the default toolset only (`tools: None`).
    pub edit: EditSettings,
    /// Adds the `Find` tool (semantic search judged by a model).
    pub find: Option<FindOptions>,
    /// Adds the `Eval` tool (persistent Python kernel).
    pub eval: Option<EvalOptions>,
    /// Registers the interactive PTY shell tools (`shell_open`, `shell_send`, `shell_read`,
    /// `shell_close`, `shell_list`). Requires background tasks to be enabled.
    pub enable_interactive_shell: bool,
    /// Optional OS-level sandbox applied to `Bash`, `Monitor`, and (when `apply_to_pty` is true)
    /// PTY `shell_open`. `None` disables sandboxing.
    pub sandbox: Option<SandboxConfig>,
    /// Declarative or pre-connected MCP servers managed by this session.
    pub mcp: Option<McpOptions>,
    /// Configures autonomous Goal Mode (`agy /goal` style), either activated immediately via
    /// `objective` or handed off from approved `ExitPlanMode` calls.
    pub goal: Option<GoalOptions>,
    /// Enables host-driven conversation + file-snapshot checkpointing and [`Session::rewind`].
    pub checkpoints: Option<CheckpointOptions>,
}

/// Plan mode configuration.
#[derive(Clone, Default)]
pub struct PlanOptions {
    /// `None` auto-approves plan exits.
    pub approver: Option<Approver>,
    /// Start the session in plan mode.
    pub start_in_plan_mode: bool,
    /// Permission mode entered after plan approval.
    pub target_mode: PermissionMode,
    /// When `true`, approving `ExitPlanMode` automatically activates autonomous Goal Mode with
    /// the approved plan and its `criteria`.
    pub enter_goal_on_exit: bool,
}

/// Autonomous Goal Mode configuration (`agy /goal` style).
#[derive(Clone, Default)]
pub struct GoalOptions {
    /// Initial objective for Direct Goal Mode (`None` leaves Goal Mode inactive until activated
    /// by `ExitPlanMode` or [`Session::start_goal`]).
    pub objective: Option<String>,
    /// Concrete verification criteria for the initial objective.
    pub criteria: Vec<String>,
    /// Optional host verifier executed by `CompleteGoal` (and on stop when
    /// `require_explicit_complete == Some(false)`).
    pub verifier: Option<GoalVerifier>,
    /// Cap on consecutive stop attempts without tool calls (`None` defaults to 5).
    pub max_nudges: Option<usize>,
    /// Cap on total continuation nudges across one goal (`None` defaults to 20).
    pub max_total_nudges: Option<usize>,
    /// Cap on failed host verifier attempts (`None` defaults to 10).
    pub max_verifications: Option<usize>,
    /// Require the model to call `CompleteGoal` explicitly (`None` defaults to `true`).
    pub require_explicit_complete: Option<bool>,
}

impl GoalOptions {
    fn defaults(&self) -> GoalDefaults {
        GoalDefaults {
            max_nudges: self
                .max_nudges
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_MAX_NUDGES),
            max_total_nudges: self
                .max_total_nudges
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_MAX_TOTAL_NUDGES),
            max_verifications: self
                .max_verifications
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_MAX_VERIFICATIONS),
            require_explicit_complete: self.require_explicit_complete.unwrap_or(true),
        }
    }
}

/// One MCP server entry attached through [`Options::mcp`].
#[derive(Clone)]
pub enum McpServer {
    /// Spawn and own a local stdio MCP server subprocess (closed by [`Session::close`]).
    Stdio(McpStdioConfig),
    /// Connect to a remote Streamable HTTP MCP server (closed by [`Session::close`]).
    Http(McpHttpConfig),
    /// Borrow an already-connected MCP [`McpClient`] (NOT closed by [`Session::close`]).
    Client(McpClient),
    /// Simple in-process MCP tools registered synchronously as `mcp__<server>__<tool>`.
    InProcess {
        server: String,
        tools: Vec<InProcessTool>,
    },
    /// Rich MCP 2.0 in-process tools registered synchronously as `mcp__<server>__<tool>`.
    InProcessRich {
        server: String,
        tools: Vec<InProcessToolSpec>,
    },
}

/// Configures MCP servers managed by a [`Session`].
#[derive(Clone)]
pub struct McpOptions {
    /// Servers to attach to the session.
    pub servers: Vec<McpServer>,
    /// When `true`, abort [`Session::connect_mcp`] (or the first [`Session::prompt`]) on the first
    /// server connection/discovery failure; when `false` (default), warn and continue.
    pub fail_fast: bool,
    /// Append each connected server's `server_instructions()` to the dynamic system prompt
    /// (default `true`).
    pub include_instructions: bool,
    /// Per-server connect + `tools/list` timeout (`None` defaults to 30s).
    pub connect_timeout: Option<Duration>,
    /// Defer all MCP tools behind `SearchExtraTools` / `ExecuteExtraTool` instead of sending
    /// every MCP tool schema on every model request (default `false`).
    pub defer_tools: bool,
}

impl Default for McpOptions {
    fn default() -> Self {
        Self {
            servers: Vec::new(),
            fail_fast: false,
            include_instructions: true,
            connect_timeout: None,
            defer_tools: false,
        }
    }
}

/// Long-term memory configuration (`LocalBackend` via `store`, or any [`MemoryBackend`] such as
/// `noruma_nemo::NemoBackend` via `backend`).
#[derive(Clone, Default)]
pub struct MemoryOptions {
    /// Explicit [`MemoryBackend`] (e.g. `NemoBackend` or custom host backend); wins over `store`.
    pub backend: Option<Arc<dyn MemoryBackend>>,
    /// File-backed local memory store (wrapped in [`LocalBackend`] when `backend` is `None`).
    pub store: Option<Arc<MemoryStore>>,
    /// Appends the memories relevant to each prompt (`LocalBackend`).
    pub auto_inject: bool,
    /// Maximum memories injected per turn (`None` or `Some(0)` defaults to 3).
    pub max_inject: Option<usize>,
    /// Includes the memory index in developer instructions (`LocalBackend`).
    pub include_index_in_prompt: bool,
}

/// Configures automatic post-turn knowledge capture and managed skills.
#[derive(Clone, Default)]
pub struct AutoLearnOptions {
    /// Live-mutable settings (`enabled`, `auto_continue`, `min_tool_calls`, `managed_skills_dir`).
    pub settings: LiveAutoLearnSettings,
    /// Subagent nesting depth (`0` = top-level session). Subagents (`task_depth > 0`) do NOT
    /// auto-receive `manage_skill` / `learn` unless explicitly listed in `requested_tools`.
    pub task_depth: usize,
    /// Explicit tool allowlist for subagent sessions overriding `task_depth > 0` suppression.
    pub requested_tools: Option<Vec<String>>,
    /// Optional host callback returning `true` while a goal loop is active.
    pub goal_mode_fn: Option<GoalModeFn>,
}

/// Configures Time-Traveling Stream Rules and OMP-style 3-bucket rule routing.
#[derive(Clone)]
pub struct TtsrOptions {
    /// Pre-configured manager (reused when set; otherwise built from `settings`).
    pub manager: Option<Arc<TtsrManager>>,
    /// Explicit rule list (skips filesystem discovery when `Some`).
    pub rules: Option<Vec<Rule>>,
    /// Enable automatic multi-source discovery when `rules` is `None`.
    pub discover: bool,
    /// Discovery configuration (`cwd` defaults to `Options::working_dir`).
    pub discovery: DiscoveryOptions,
    /// Runtime settings (`enabled`, `context_mode`, `interrupt_mode`, `repeat_mode`, `repeat_gap`).
    pub settings: TtsrSettings,
    /// Agent identity matched against `agents` frontmatter globs (default `"main"`).
    pub agent_name: String,
    /// Append `alwaysApply` and `rulebook` buckets into the session's system prompt (default `true`).
    pub include_rules_in_prompt: bool,
    /// Register the read-only `ReadRule` tool when `rulebook` rules are present (default `true`).
    pub enable_read_rule_tool: bool,
    /// What the rules of scope `prompt` are matched against in place of the prompt, for a host
    /// whose prompt wraps the task in other context. Not handed on to subagents.
    pub prompt_text: Option<String>,
}

impl Default for TtsrOptions {
    fn default() -> Self {
        Self {
            manager: None,
            rules: None,
            discover: false,
            discovery: DiscoveryOptions::default(),
            settings: TtsrSettings::default(),
            agent_name: String::new(),
            include_rules_in_prompt: true,
            enable_read_rule_tool: true,
            prompt_text: None,
        }
    }
}

/// Rules that load a skill, applied to one prompt: those whose class it names outright, then
/// those it only suggests, each in the order of the text. A prompt that names every class says
/// nothing about which one is meant.
const MAX_PROMPT_SKILL_RULES: usize = 4;

/// A long-lived conversation. State (messages, usage) persists across prompts;
/// [`Session::prompt`] borrows it mutably so prompts cannot overlap.
pub struct Session {
    opts: Options,
    pub(crate) registry: Arc<Registry>,
    pub(crate) compactor: Option<Arc<dyn Compactor>>,
    plan_ctrl: Option<Arc<Controller>>,
    goal_ctrl: Option<Arc<GoalController>>,
    configured_goal: Option<GoalSpec>,
    messages: Arc<Vec<Message>>,
    usage: Usage,
    session_id: String,
    store: Option<Arc<TranscriptStore>>,
    writer: Option<Arc<Writer>>,
    pub(crate) tasks: Option<Arc<Manager>>,
    unlock: Option<Arc<UnlockSet>>,
    memory_backend: Option<Arc<dyn MemoryBackend>>,
    skills_registry: Option<Arc<Skills>>,
    refresh_skills_fn: Option<RefreshSkillsFn>,
    autolearn_ctrl: Option<Arc<AutoLearnController>>,
    autolearn_guidance: Option<String>,
    goal_mode_fn: Option<GoalModeFn>,
    pending_bg_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
    ttsr_manager: Option<Arc<TtsrManager>>,
    always_apply_rules: Vec<Rule>,
    rulebook_rules: Vec<Rule>,
    active_rules: Option<Arc<ActiveRules>>,
    /// Set on a child session.
    link: Option<ChildLink>,
    /// The agent tree, owned by the root session only.
    agent_tree: Option<Arc<AgentTree>>,
    /// Messages from other agents.
    inbox: Option<Arc<Inbox>>,
    /// Owner of the Debug tool's adapter processes.
    #[cfg(feature = "dap")]
    debug: Option<Arc<DebugManager>>,
    /// Owner of the Browser tool's CDP clients and ShardX browser processes.
    #[cfg(feature = "browser")]
    browser: Option<Arc<BrowserManager>>,
    /// Owner of the Eval tool's persistent Python kernel.
    eval_handle: Option<EvalHandle>,
    default_provider: Option<Arc<dyn Provider>>,
    missing_summary_provider: bool,
    /// The context manager is the built-in compactor (no host `Options.compactor`); a model switch
    /// rebuilds it so its summarizer and handoff writer follow the selected provider.
    builtin_compaction: bool,
    /// Current model, shared with the subagent factory so an inheriting child follows a runtime
    /// switch.
    model: Arc<Mutex<LiveModel>>,
    /// Model key last written to the transcript.
    recorded_model: String,
    /// Edit settings and hashline state shared by the default file tools.
    edit_env: Arc<EditEnv>,
    /// Whether the session owns the edit tools (default toolset, edits not filtered out).
    edit_managed: bool,
    /// Shared MCP client/tool runtime (lazy-connected on first `prompt` or via `connect_mcp`).
    mcp_runtime: Option<Arc<McpRuntime>>,
    /// Async MCP server entries waiting for initial connection.
    mcp_pending: Vec<McpServer>,
    /// Stored MCP connect policy.
    mcp_cfg: McpConnectCfg,
    /// Optional host-driven conversation + file-snapshot checkpoint manager.
    checkpoints: Option<Arc<CheckpointManager>>,
    /// Guards `SessionEnd` so repeated `close_async` calls fire it at most once.
    session_ended: bool,
}

/// Event stream returned by [`Session::prompt`]. Errors arrive in [`Event::Result`].
pub type PromptStream<'s> = futures::stream::BoxStream<'s, Event>;

/// What the memory backend learns of the messages a prompt added: not the rules and skills the
/// host put ahead of it.
fn remembered(added: &[Message]) -> Vec<Message> {
    added
        .iter()
        .filter(|m| skill_invocation_name(m).is_none() && !is_ttsr_message(m))
        .cloned()
        .collect()
}

impl Session {
    /// Builds a session, applying defaults.
    #[must_use]
    pub fn new(opts: Options) -> Session {
        Session::new_with(opts, &OsSys)
    }

    /// [`Session::new`] with the process environment (`AGENT_CORE_DISABLE_BACKGROUND_TASKS`)
    /// read from `sys`.
    #[must_use]
    pub fn new_with(opts: Options, sys: &dyn Sys) -> Session {
        Session::build(opts, sys, None)
    }

    /// Builds a root session (`link` = `None`) or a subagent child.
    pub(crate) fn build(mut opts: Options, sys: &dyn Sys, link: Option<ChildLink>) -> Session {
        let default_provider = opts.provider.clone();
        // Before the compactor: the built-in summarizer captures `opts.provider`.
        if let Some(model_key) = opts.model.as_deref().filter(|s| !s.is_empty()) {
            match opts.models.get(model_key) {
                Some(e) => opts.provider = Some(Arc::clone(&e.provider)),
                None => {
                    warn(
                        &opts,
                        &format!("unknown model {model_key:?}; using provider"),
                    );
                    opts.model = None;
                }
            }
        } else {
            opts.model = None;
        }
        // Snapshot before moving build-time owned fields (`tools`, `extra_tools`, `ttsr`, etc.)
        // only when subagents are enabled.
        let subagent_base = opts.subagents.is_some().then(|| opts.clone());

        let initial_model = opts.model.clone().unwrap_or_default();
        let model = Arc::new(Mutex::new(LiveModel {
            key: initial_model.clone(),
            default_provider: default_provider.clone(),
            switched: false,
        }));
        let repair_provider = if opts.edit.auto_repair.enabled {
            resolve_model_provider(&opts, &opts.edit.auto_repair.model, "edit.autoRepair.model")
        } else {
            None
        };
        let edit_env = EditEnv::new(opts.edit.clone(), repair_provider);
        edit_env.select(&initial_model);
        let checkpoints = opts.checkpoints.take().map(|ck_opts| {
            let mgr = CheckpointManager::new(ck_opts, opts.on_warn.clone());
            if mgr.track_files() {
                edit_env.set_pre_write(Some(mgr.pre_write_hook()));
            }
            mgr
        });

        let host_tools = opts.tools.is_some();
        let mut tools = opts
            .tools
            .take()
            .unwrap_or_else(|| default_tools_with(Arc::new(OsSys), Arc::clone(&edit_env)));
        tools.extend(std::mem::take(&mut opts.extra_tools));

        if let Some(f) = &opts.find {
            match resolve_model_provider(&opts, &f.model, "find.model") {
                Some(judge) => tools.push(find_tool(judge, f.clone())),
                None => warn(
                    &opts,
                    &format!(
                        "find: no provider for judge model {:?}; Find disabled",
                        f.model
                    ),
                ),
            }
        }
        let mut eval_handle = None;
        if let Some(e) = opts.eval.take() {
            let (tool, handle) = eval_tool_with_handle(e);
            tools.push(tool);
            eval_handle = Some(handle);
        }

        // Resolve active memory backend (explicit MemoryBackend wins over file-backed Store).
        let memory_backend: Option<Arc<dyn MemoryBackend>> = opts.memory.take().and_then(|m| {
            if let Some(b) = m.backend {
                Some(b)
            } else {
                m.store.map(|s| {
                    let max_inject = m.max_inject.filter(|&n| n > 0).unwrap_or(3);
                    Arc::new(LocalBackend::new(
                        s,
                        LocalBackendOptions {
                            auto_inject: m.auto_inject,
                            max_inject,
                            include_index_in_prompt: m.include_index_in_prompt,
                            ..LocalBackendOptions::default()
                        },
                    )) as Arc<dyn MemoryBackend>
                })
            }
        });

        // Exactly one context manager: a host Compactor wins over the built-in Compaction.
        let mut missing_summary_provider = false;
        let builtin_compaction = opts.compactor.is_none();
        let automatic_context = builtin_compaction && opts.compaction.is_none();
        let cfg = if automatic_context {
            opts.provider
                .as_deref()
                .and_then(|p| model_compaction(p, opts.extended_context))
        } else {
            opts.compaction
        };
        let compactor = match (opts.compactor.take(), cfg) {
            // With a host compactor, `compaction` only seeds the subagents' built-in fallback.
            (Some(c), _) => Some(c),
            (None, Some(cfg)) if cfg.context_window != 0 => {
                missing_summary_provider = opts.provider.is_none();
                opts.provider.clone().map(|p| {
                    build_builtin_compactor(
                        cfg,
                        p,
                        opts.max_tokens,
                        opts.non_streaming,
                        memory_backend.as_ref(),
                    )
                })
            }
            (None, _) => None,
        };

        let want_goal =
            opts.goal.is_some() || opts.plan.as_ref().is_some_and(|p| p.enter_goal_on_exit);
        let mut configured_goal = None;
        let (goal_ctrl, goal_defaults) = if want_goal {
            let g_opts = opts.goal.take().unwrap_or_default();
            let defaults = g_opts.defaults();
            let ctrl = Arc::new(GoalController::new(g_opts.verifier));
            if let Some(obj) = g_opts.objective.filter(|s| !s.trim().is_empty()) {
                let spec = GoalSpec {
                    objective: obj,
                    criteria: g_opts.criteria,
                    defaults,
                };
                ctrl.activate(spec.clone());
                configured_goal = Some(spec);
            }
            tools.push(complete_goal_tool(&ctrl));
            (Some(ctrl), defaults)
        } else {
            (None, GoalDefaults::default())
        };

        let plan_ctrl = opts.plan.take().map(|p| {
            let start = if p.start_in_plan_mode {
                PermissionMode::Plan
            } else {
                opts.permission_mode
            };
            let c = Arc::new(Controller::new(start, p.target_mode));
            let handoff_goal = p.enter_goal_on_exit.then(|| goal_ctrl.clone()).flatten();
            tools.extend(tools_with_goal(&c, p.approver, handoff_goal, goal_defaults));
            c
        });

        let mut mcp_pending = Vec::new();
        let mut mcp_cfg = McpConnectCfg::default();
        let mut mcp_in_process_tools: Vec<Tool> = Vec::new();
        let has_mcp = opts.mcp.is_some();
        if let Some(m) = opts.mcp.take() {
            mcp_cfg = McpConnectCfg {
                fail_fast: m.fail_fast,
                include_instructions: m.include_instructions,
                connect_timeout: m
                    .connect_timeout
                    .filter(|d| !d.is_zero())
                    .unwrap_or(DEFAULT_MCP_CONNECT_TIMEOUT),
                defer_tools: m.defer_tools,
            };
            for srv in m.servers {
                match srv {
                    McpServer::InProcess { server, tools: ts } => {
                        let built = in_process_server(&server, &ts);
                        if mcp_cfg.defer_tools {
                            for t in &built {
                                push_unique(&mut opts.deferred_tools, t.name());
                            }
                        }
                        mcp_in_process_tools.extend(built.iter().cloned());
                        tools.extend(built);
                    }
                    McpServer::InProcessRich { server, tools: ts } => {
                        let mut builder = InProcessServer::new(server);
                        for spec in ts {
                            builder = builder.tool(spec);
                        }
                        let built = builder.build();
                        if mcp_cfg.defer_tools {
                            for t in &built {
                                push_unique(&mut opts.deferred_tools, t.name());
                            }
                        }
                        mcp_in_process_tools.extend(built.iter().cloned());
                        tools.extend(built);
                    }
                    async_srv => mcp_pending.push(async_srv),
                }
            }
        }
        let mcp_runtime = has_mcp.then(|| {
            Arc::new(McpRuntime::new(
                mcp_pending.is_empty(),
                mcp_in_process_tools,
            ))
        });

        if let Some(mb) = &memory_backend {
            tools.extend(mb.tools());
        }

        // Resolve skills: explicit registry OR 3-pass discovery (including dead-last managed-skills).
        let resolved_skill_disc: Option<SkillDiscoveryOptions> =
            opts.skills_discovery.take().map(|mut d| {
                if d.cwd.as_os_str().is_empty()
                    && let Some(wd) = &opts.working_dir
                {
                    d.cwd.clone_from(wd);
                }
                if d.managed_dir.is_none()
                    && let Some(al) = &opts.autolearn
                {
                    d.managed_dir = Some(al.settings.snapshot().resolved_managed_dir());
                }
                d
            });
        let skills_registry: Option<Arc<Skills>> = if let Some(skills) = opts.skills.take() {
            Some(skills)
        } else if let Some(disc_opts) = &resolved_skill_disc {
            let res = discover_skills(disc_opts);
            for w in &res.warnings {
                warn(&opts, w);
            }
            let reg = Arc::new(Skills::new(res.skills));
            let disc_clone = disc_opts.clone();
            reg.set_rediscover(Some(Arc::new(move || discover_skills(&disc_clone).skills)));
            Some(reg)
        } else {
            None
        };
        if let Some(skills) = &skills_registry {
            tools.push(skills.tool());
        }

        let mut ttsr_manager = None;
        let mut always_apply_rules = Vec::new();
        let mut rulebook_rules = Vec::new();
        let mut active_rules = None;
        let include_rules_in_prompt = opts
            .ttsr
            .as_ref()
            .is_some_and(|t| t.include_rules_in_prompt);
        if let Some(mut t) = opts.ttsr.take() {
            let mgr = t
                .manager
                .take()
                .unwrap_or_else(|| Arc::new(TtsrManager::new(t.settings.clone())));
            if let Some(skills) = &skills_registry {
                let skills = Arc::clone(skills);
                mgr.set_skill_resolver(Some(Arc::new(move |name: &str| {
                    skills.invoke_named(name, "").map_or_else(Vec::new, |inv| {
                        let mut msgs = vec![inv.message];
                        if !inv.notice.is_empty() {
                            msgs.push(Message::user_text(inv.notice));
                        }
                        msgs
                    })
                })));
            }
            let discovered = if let Some(explicit) = t.rules.take() {
                Some(explicit)
            } else if t.discover {
                if t.discovery.cwd.as_os_str().is_empty()
                    && let Some(wd) = &opts.working_dir
                {
                    t.discovery.cwd.clone_from(wd);
                }
                let res = discover_rules(&t.discovery);
                for w in &res.warnings {
                    warn(&opts, w);
                }
                Some(res.rules)
            } else {
                None
            };
            if let Some(raw_rules) = discovered {
                let settings = mgr.settings();
                let buckets = bucket_rules(
                    raw_rules,
                    &mgr,
                    &BucketOptions {
                        disabled_rules: settings.disabled_rules,
                        builtin_rules: settings.builtin_rules,
                        agent_name: t.agent_name,
                    },
                );
                for w in &buckets.warnings {
                    warn(&opts, w);
                }
                always_apply_rules = buckets.always_apply;
                rulebook_rules = buckets.rulebook;
                if t.enable_read_rule_tool && !rulebook_rules.is_empty() {
                    tools.push(buckets.active.read_tool());
                }
                active_rules = Some(Arc::new(buckets.active));
            } else {
                let active = ActiveRules::from_rules(mgr.rules());
                if !active.is_empty() {
                    active_rules = Some(Arc::new(active));
                }
            }
            ttsr_manager = Some(mgr);
            // What `system()` and `prompt()` read later.
            opts.ttsr = Some(TtsrOptions {
                include_rules_in_prompt,
                prompt_text: t.prompt_text,
                ..TtsrOptions::default()
            });
        }

        if opts.enable_web_fetch {
            tools.push(web_fetch_tool(&WebFetchConfig {
                proxy: opts.web_fetch_proxy.clone(),
                ca_cert: opts.web_fetch_ca_cert.clone(),
                insecure_tls: opts.web_fetch_insecure_tls,
                check_redirect: Some(redirect_within_rules(
                    opts.allowed_tools.clone(),
                    opts.disallowed_tools.clone(),
                    opts.web_fetch_check_redirect.clone(),
                )),
                resolver: opts.web_fetch_resolver.clone(),
                disable_direct_retry: opts.web_fetch_disable_direct_retry,
            }));
        }
        if opts.enable_web_search {
            // A misconfigured backend drops the tool rather than failing the session.
            if let Ok(ws) = web_search_tool(&WebSearchConfig {
                backend: opts.web_search_backend.clone(),
                sources: opts.web_search_sources.clone(),
                brave_api_key: opts.brave_search_api_key.clone(),
                tavily_api_key: opts.tavily_search_api_key.clone(),
                keenable_api_key: opts.keenable_search_api_key.clone(),
                keenable_title: opts.keenable_search_title.clone(),
                deepseek_api_key: opts.deepseek_search_api_key.clone(),
                exa_api_key: opts.exa_search_api_key.clone(),
                proxy: opts.web_search_proxy.clone(),
                ca_cert: opts.web_search_ca_cert.clone(),
                insecure_tls: opts.web_search_insecure_tls,
            }) {
                tools.push(ws);
            }
        }
        if let Some(todos) = &opts.todos {
            tools.push(todos.tool());
        }
        if let Some(ask) = opts.ask_user.take() {
            tools.push(ask_user_question_tool(Some(ask)));
        }
        #[cfg(feature = "dap")]
        let debug = opts.debug.take().map(|d| {
            let wd = opts
                .working_dir
                .as_deref()
                .unwrap_or_else(|| std::path::Path::new(""));
            DebugManager::new(d, wd)
        });
        #[cfg(feature = "dap")]
        if let Some(d) = &debug {
            tools.push(d.tool());
        }
        #[cfg(feature = "browser")]
        let browser = opts.browser.take().map(BrowserManager::new);
        #[cfg(feature = "browser")]
        if let Some(b) = &browser {
            tools.push(b.tool());
        }

        // A session id is always needed: it names the background-task folder too.
        let session_id = opts
            .session_id
            .take()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(generate_session_id);
        let mut tasks = None;
        if !background_tasks_disabled_with(sys)
            && !opts.disable_background_tasks
            && let Ok(mgr) = Manager::new(&session_id)
        {
            tasks = Some(Arc::new(mgr));
            tools.extend([
                task_output_tool(),
                task_stop_tool(),
                task_list_tool(),
                monitor_tool(),
            ]);
        }
        if opts.enable_interactive_shell {
            if interactive_shell_disabled_with(sys) {
                warn(
                    &opts,
                    "interactive shell disabled by AGENT_CORE_DISABLE_INTERACTIVE_SHELL",
                );
            } else if tasks.is_none() {
                warn(
                    &opts,
                    "interactive shell requires background tasks; shell_* tools not registered",
                );
            } else {
                let tool_sys = opts.deps.sys.clone().unwrap_or_else(|| Arc::new(OsSys));
                tools.extend(shell_session_tools_with(tool_sys));
            }
        }

        let registry = Arc::new(Registry::new(tools));
        // Build hot refresh_skills closure holding a Weak<Registry> so no Arc cycle is formed.
        let refresh_skills_fn: Option<RefreshSkillsFn> =
            if let (Some(skills), Some(disc_opts)) = (&skills_registry, resolved_skill_disc) {
                let weak_reg = Arc::downgrade(&registry);
                let skills = Arc::clone(skills);
                Some(Arc::new(move || {
                    let res = discover_skills(&disc_opts);
                    skills.replace_all(res.skills);
                    if let Some(reg) = weak_reg.upgrade() {
                        reg.add(skills.tool());
                    }
                    Ok(())
                }))
            } else {
                None
            };

        let mut autolearn_ctrl = None;
        let mut autolearn_guidance = None;
        let mut goal_mode_fn = None;
        if let Some(al) = opts.autolearn.take() {
            let snap = al.settings.snapshot();
            let managed_dir = snap.resolved_managed_dir();
            let managed_store = Arc::new(ManagedSkillStore::new(&managed_dir));
            let is_top_level = al.task_depth == 0;
            let requested = |name: &str| {
                al.requested_tools
                    .as_ref()
                    .is_some_and(|list| list.iter().any(|t| t == name))
            };
            let allow_manage_skill = snap.enabled && (is_top_level || requested("manage_skill"));
            let allow_learn =
                snap.enabled && memory_backend.is_some() && (is_top_level || requested("learn"));

            if allow_manage_skill {
                registry.add(manage_skill_tool(
                    Arc::clone(&managed_store),
                    skills_registry.clone(),
                    refresh_skills_fn.clone(),
                ));
                autolearn_guidance = Some(render_autolearn_guidance(&managed_dir));
            }
            if allow_learn && let Some(mb) = &memory_backend {
                let cwd_opt = opts
                    .working_dir
                    .as_ref()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.display().to_string());
                registry.add(learn_tool(
                    Arc::clone(mb),
                    managed_store,
                    skills_registry.clone(),
                    Some(session_id.clone()),
                    cwd_opt,
                ));
            }
            if is_top_level {
                // Controller is installed unconditionally for top-level sessions and honors live settings.
                autolearn_ctrl = Some(AutoLearnController::new(al.settings));
            }
            goal_mode_fn = al.goal_mode_fn;
        }

        let mut unlock = None;
        if !opts.deferred_tools.is_empty() {
            let set = opts
                .unlock_set
                .take()
                .unwrap_or_else(|| UnlockSet::new(&opts.deferred_tools));
            // Both tools hold the registry weakly: they live in it, and the session (and each
            // run's `QueryInput.tools`) holds it strongly while they can run.
            let weak = Arc::downgrade(&registry);
            registry.add(search_extra_tools_tool(weak.clone(), &opts.deferred_tools));
            registry.add(execute_extra_tool(
                weak,
                Some(Arc::clone(&set)),
                &opts.deferred_tools,
            ));
            unlock = Some(set);
        }
        if let Some(list) = &opts.tool_allowlist {
            let keep: HashSet<String> = list.iter().map(|n| normalize_tool_name(n)).collect();
            registry.retain(|n| keep.contains(&normalize_tool_name(n)));
        }
        let edit_managed = !host_tools && EDIT_FAMILY.iter().any(|n| registry.get(n).is_some());

        let mut agent_tree = None;
        let mut inbox = link.as_ref().map(|l| Arc::clone(&l.inbox));
        if let Some(sa_opts) = opts.subagents.take() {
            let tree = match &link {
                Some(l) => l.tree.upgrade(),
                None => {
                    let cwd = sa_opts
                        .discovery
                        .as_ref()
                        .and_then(|d| d.cwd.clone())
                        .filter(|c| !c.as_os_str().is_empty())
                        .or_else(|| {
                            opts.working_dir
                                .clone()
                                .filter(|p| !p.as_os_str().is_empty())
                        })
                        .or_else(|| std::env::current_dir().ok())
                        .unwrap_or_default();
                    let (tree, warnings) = AgentTree::new(
                        sa_opts,
                        opts.models.keys().cloned().collect(),
                        &cwd,
                        &session_id,
                    );
                    for w in &warnings {
                        warn(&opts, w);
                    }
                    inbox = Some(tree.root_inbox());
                    agent_tree = Some(Arc::clone(&tree));
                    Some(tree)
                }
            };
            if let Some(tree) = tree {
                if tree.definitions().is_empty() {
                    warn(
                        &opts,
                        "subagents: no agent definitions found; the Agent tool is not registered",
                    );
                } else {
                    let mode: ModeFn = match &plan_ctrl {
                        Some(c) => {
                            let c = Arc::clone(c);
                            Arc::new(move || c.mode())
                        }
                        None => {
                            let m = opts.permission_mode;
                            Arc::new(move || m)
                        }
                    };
                    let factory = Arc::new(SessionFactory {
                        base: subagent_base.expect("snapshot taken when subagents is Some"),
                        skills: skills_registry.clone(),
                        tree: Arc::downgrade(&tree),
                        background: tasks.is_some(),
                        model: Arc::clone(&model),
                        mcp_runtime: mcp_runtime.clone(),
                    });
                    let (depth, owner, spawns) = match &link {
                        Some(l) => (l.depth, l.agent_id.as_str(), l.spawns.clone()),
                        None => (0, "main", Spawns::All),
                    };
                    let can_spawn = depth < tree.max_depth() && spawns != Spawns::None;
                    let sa =
                        Subagents::new(&tree, factory, depth, owner, spawns, mode, tasks.is_some());
                    if can_spawn {
                        registry.add(agent_tool(Arc::clone(&sa)));
                    }
                    registry.add(send_message_tool(sa));
                    if tasks.is_some() {
                        registry.add(wait_tool());
                    }
                }
            }
        }
        if let Some(slot) = link.as_ref().and_then(|l| l.submit.as_ref()) {
            registry.add(slot.tool());
        }
        let store = opts.transcript.take();
        let writer = store.as_ref().map(|s| {
            Arc::new(match &link {
                Some(l) => s.new_writer(&l.transcript_session_id, &l.agent_id),
                None => s.new_writer(&session_id, ""),
            })
        });
        let session = Session {
            opts,
            registry,
            compactor,
            plan_ctrl,
            goal_ctrl,
            configured_goal,
            messages: Arc::default(),
            usage: Usage::default(),
            session_id,
            store,
            writer,
            tasks,
            unlock,
            memory_backend,
            skills_registry,
            refresh_skills_fn,
            autolearn_ctrl,
            autolearn_guidance,
            goal_mode_fn,
            pending_bg_tasks: Arc::new(Mutex::new(Vec::new())),
            ttsr_manager,
            always_apply_rules,
            rulebook_rules,
            active_rules,
            link,
            agent_tree,
            inbox,
            #[cfg(feature = "dap")]
            debug,
            #[cfg(feature = "browser")]
            browser,
            eval_handle,
            default_provider,
            missing_summary_provider,
            builtin_compaction,
            model,
            recorded_model: String::new(),
            edit_env,
            edit_managed,
            mcp_runtime,
            mcp_pending,
            mcp_cfg,
            checkpoints,
            session_ended: false,
        };
        session.sync_edit_tools();
        session
    }

    /// Installs the edit tools for the current model (default toolset only): the variant comes
    /// from `Options.edit` matched against the live model key, or the inherited selector.
    fn sync_edit_tools(&self) {
        if !self.edit_managed {
            return;
        }
        let live = self.model();
        let sel = if live.is_empty() {
            self.opts.edit.selector.as_str()
        } else {
            live.as_str()
        };
        self.edit_env.select(sel);
        let want = edit_tools(&self.edit_env);
        let installed = EDIT_FAMILY
            .iter()
            .filter(|n| self.registry.get(n).is_some())
            .count();
        let current = want.len() == installed
            && want.iter().all(|t| {
                self.registry
                    .get(t.name())
                    .is_some_and(|have| have.input_schema() == t.input_schema())
            });
        if current {
            return;
        }
        self.registry.retain(|n| !EDIT_FAMILY.contains(&n));
        for t in want {
            self.registry.add(t);
        }
    }

    /// Kills background tasks, closes owned MCP clients, cancels in-flight autolearn captures,
    /// and removes the task folder. Safe to call repeatedly.
    pub fn close(&mut self) {
        if let Some(ctrl) = &self.autolearn_ctrl {
            ctrl.cancel();
        }
        if let Some(t) = &self.agent_tree {
            t.shutdown();
        }
        #[cfg(feature = "dap")]
        if let Some(d) = &self.debug {
            d.shutdown();
        }
        #[cfg(feature = "browser")]
        if let Some(b) = &self.browser {
            b.shutdown();
        }
        if let Some(ev) = &self.eval_handle {
            ev.shutdown();
        }
        if let Some(rt) = &self.mcp_runtime {
            rt.close_owned();
        }
        if let Some(t) = self.tasks.take() {
            t.cleanup();
        }
    }

    /// Eagerly connects all async MCP servers configured in [`Options::mcp`] concurrently and
    /// registers their discovered tools into the session registry in declaration order.
    ///
    /// Also invoked automatically on the first [`Session::prompt`] if not called explicitly.
    /// Safe to call repeatedly; once connected, subsequent calls return `Ok(())`.
    pub async fn connect_mcp(&mut self, ctx: &Ctx) -> Result<()> {
        let Some(rt) = self.mcp_runtime.clone() else {
            return Ok(());
        };
        let _guard = rt.connect_lock.lock().await;
        if rt.is_connected() {
            return Ok(());
        }
        let timeout = self.mcp_cfg.connect_timeout;
        let fail_fast = self.mcp_cfg.fail_fast;
        let include_instructions = self.mcp_cfg.include_instructions;
        let defer_tools = self.mcp_cfg.defer_tools;
        let allow_keep: Option<HashSet<String>> = self
            .opts
            .tool_allowlist
            .as_ref()
            .map(|list| list.iter().map(|n| normalize_tool_name(n)).collect());

        let pending = self.mcp_pending.clone();
        let outcomes = futures::future::join_all(
            pending
                .into_iter()
                .map(|srv| async move { connect_one_mcp(ctx, srv, timeout).await }),
        )
        .await;

        let mut connected_clients: Vec<McpClient> = Vec::new();
        let mut owned_clients: Vec<McpClient> = Vec::new();
        let mut discovered_tools: Vec<Tool> = Vec::new();
        let mut instructions: Vec<String> = Vec::new();
        let mut newly_deferred: Vec<String> = Vec::new();
        let mut first_err: Option<noruma_mcp::McpError> = None;

        for outcome in outcomes {
            match outcome {
                McpConnectOutcome::Skip => {}
                McpConnectOutcome::Connected {
                    client,
                    is_owned,
                    tools,
                } => {
                    if is_owned {
                        owned_clients.push(client.clone());
                    }
                    if first_err.is_some() {
                        continue;
                    }
                    if include_instructions
                        && let Some(inst) = client.server_instructions()
                        && !inst.trim().is_empty()
                    {
                        instructions.push(inst);
                    }
                    for t in tools {
                        discovered_tools.push(Arc::clone(&t));
                        let allowed = allow_keep
                            .as_ref()
                            .is_none_or(|keep| keep.contains(&normalize_tool_name(t.name())));
                        if allowed {
                            if defer_tools {
                                newly_deferred.push(t.name().to_owned());
                            }
                            self.registry.add(t);
                        }
                    }
                    connected_clients.push(client);
                }
                McpConnectOutcome::Failed { label, phase, err } => {
                    if fail_fast {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    } else {
                        warn(&self.opts, &format!("mcp({label}): {phase} failed: {err}"));
                    }
                }
            }
        }

        if let Some(err) = first_err {
            for oc in owned_clients {
                let _ = oc.close();
            }
            return Err(AgentError::Mcp(err));
        }

        if !newly_deferred.is_empty() {
            for name in &newly_deferred {
                push_unique(&mut self.opts.deferred_tools, name);
            }
            let set = match &self.unlock {
                Some(existing) => {
                    existing.add(&newly_deferred);
                    Arc::clone(existing)
                }
                None => {
                    let s = UnlockSet::new(&self.opts.deferred_tools);
                    self.unlock = Some(Arc::clone(&s));
                    s
                }
            };
            let weak = Arc::downgrade(&self.registry);
            self.registry.add(search_extra_tools_tool(
                weak.clone(),
                &self.opts.deferred_tools,
            ));
            self.registry.add(execute_extra_tool(
                weak,
                Some(set),
                &self.opts.deferred_tools,
            ));
        }

        self.mcp_pending.clear();
        rt.finish_connect(
            connected_clients,
            owned_clients,
            discovered_tools,
            instructions,
        );
        Ok(())
    }

    /// Connected MCP clients managed or borrowed by this session.
    #[must_use]
    pub fn mcp_clients(&self) -> Vec<McpClient> {
        self.mcp_runtime
            .as_deref()
            .map(McpRuntime::clients)
            .unwrap_or_default()
    }

    /// Active Goal Mode controller, if configured on this session.
    #[must_use]
    pub fn goal(&self) -> Option<Arc<GoalController>> {
        self.goal_ctrl.clone()
    }

    /// Activates autonomous Goal Mode with `spec`, registering `CompleteGoal` if needed.
    pub fn start_goal(&mut self, spec: GoalSpec) {
        let ctrl = match &self.goal_ctrl {
            Some(c) => Arc::clone(c),
            None => {
                let c = Arc::new(GoalController::new(None));
                let allowed = self.opts.tool_allowlist.as_ref().is_none_or(|list| {
                    list.iter()
                        .any(|n| normalize_tool_name(n) == normalize_tool_name("CompleteGoal"))
                });
                if allowed {
                    self.registry.add(complete_goal_tool(&c));
                }
                self.goal_ctrl = Some(Arc::clone(&c));
                c
            }
        };
        ctrl.activate(spec);
    }

    /// Cancels any active goal on this session.
    pub fn cancel_goal(&self) {
        if let Some(g) = &self.goal_ctrl {
            g.cancel();
        }
    }

    /// Drains all in-flight background memory retentions, extractions, and autolearn captures.
    pub async fn flush_background(&self) {
        let handles: Vec<JoinHandle<()>> = {
            let mut g = self.pending_bg_tasks.lock().expect("pending_bg_tasks lock");
            std::mem::take(&mut *g)
        };
        for h in handles {
            let _ = h.await;
        }
        if let Some(ctrl) = &self.autolearn_ctrl {
            ctrl.flush().await;
        }
        if let Some(mb) = &self.memory_backend {
            let _ = mb.flush().await;
        }
    }

    /// Creates a manual checkpoint at the current conversation state and starts a new file-delta
    /// bucket for subsequent built-in file edits.
    pub fn checkpoint(&mut self, label: impl Into<String>) -> Result<CheckpointSummary> {
        let Some(ck) = &self.checkpoints else {
            return Err(AgentError::CheckpointsDisabled);
        };
        if let Some(w) = &self.writer {
            ck.flush_files(w);
        }
        let (summary, record) =
            ck.create(label.into(), self.messages.len(), self.model(), self.usage);
        if let Some(w) = &self.writer {
            w.record_checkpoint(&record);
        }
        Ok(summary)
    }

    /// Lists all active session checkpoints in chronological order.
    #[must_use]
    pub fn checkpoints(&self) -> Vec<CheckpointSummary> {
        self.checkpoints
            .as_deref()
            .map(CheckpointManager::list)
            .unwrap_or_default()
    }

    /// Rewinds conversation state, workspace files modified by built-in file tools, or both back
    /// to `checkpoint_id`.
    pub async fn rewind(&mut self, checkpoint_id: &str, mode: RewindMode) -> Result<RewindReport> {
        let Some(ck) = self.checkpoints.clone() else {
            return Err(AgentError::CheckpointsDisabled);
        };
        if let Some(w) = &self.writer {
            ck.flush_files(w);
        }
        let persisted = if mode != RewindMode::FilesOnly && ck.persisted(checkpoint_id) {
            let store = self.store.as_ref().ok_or(AgentError::TranscriptRequired)?;
            let records = store.load(&self.session_id, "").await?;
            let mut history = Vec::new();
            for rec in records {
                if rec
                    .checkpoint
                    .as_ref()
                    .is_some_and(|cp| cp.id == checkpoint_id)
                {
                    break;
                }
                if rec.kind == noruma_transcript::RecordKind::Boundary
                    || rec
                        .rewind
                        .is_some_and(|rw| rw.mode != RewindMode::FilesOnly)
                {
                    history.clear();
                }
                history.extend(rec.message);
            }
            Some(clean_resumed(history))
        } else {
            None
        };
        let plan = ck.rewind(checkpoint_id, mode, self.messages.len())?;

        if mode != RewindMode::ConversationOnly {
            self.edit_env.clear_snapshots();
        }
        if mode != RewindMode::FilesOnly {
            if let Some(history) = persisted {
                self.messages = Arc::new(history);
            } else if let Some(base) = plan.base {
                self.messages = Arc::new(base[..plan.message_count].to_vec());
            } else {
                Arc::make_mut(&mut self.messages).truncate(plan.message_count);
            }
            if plan.model != self.model() && self.set_model(&plan.model).is_err() {
                warn(
                    &self.opts,
                    &format!(
                        "rewind: unknown model {:?}; keeping {:?}",
                        plan.model,
                        self.model()
                    ),
                );
            }
            // Its clears and failure budget belong to the conversation that is gone.
            if let Some(c) = &self.compactor {
                c.reset();
            }
            if let Some(ctrl) = &self.autolearn_ctrl {
                ctrl.reset_turn();
            }
        }
        if mode != RewindMode::FilesOnly {
            self.record_model_if_changed();
        }
        if let Some(w) = &self.writer {
            let snapshot = (mode != RewindMode::FilesOnly).then_some(self.messages.as_slice());

            w.record_rewind(&plan.record, snapshot);
            if let Err(e) = w.flush().await {
                log_warn!("transcript: {e}");
            }
        }
        Ok(plan.report)
    }

    /// `text` written by a subagent, framed when the session treats tool output as untrusted.
    fn framed(&self, text: String) -> String {
        if self.opts.untrusted_output_boundary {
            frame_untrusted(&text)
        } else {
            text
        }
    }

    fn hook_ctx(&self, base: &Ctx) -> Ctx {
        let sid = match &self.link {
            Some(l) => l.transcript_session_id.as_str(),
            None => self.session_id.as_str(),
        };
        let mut ctx = base.with_session_id(sid);
        if let Some(l) = &self.link {
            ctx = ctx.with_extension(SubagentId(l.agent_id.clone()));
        }
        if let Some(p) = self.writer.as_ref().and_then(|w| w.path()) {
            ctx = ctx.with_transcript_path(p);
        }
        if let Some(wd) = self
            .opts
            .working_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            ctx = ctx.with_working_dir(wd);
        }
        ctx
    }

    /// Browser manager backing the `Browser` tool, if configured on this session.
    #[cfg(feature = "browser")]
    #[must_use]
    pub fn browser(&self) -> Option<&Arc<BrowserManager>> {
        self.browser.as_ref()
    }

    /// Async shutdown helper: fires `SessionEnd` hooks once, flushes pending background work, and
    /// calls [`Session::close`].
    pub async fn close_async(&mut self) {
        if !self.session_ended
            && let Some(hf) = self.opts.hooks.as_ref().and_then(|h| h.as_hook_firer())
        {
            self.session_ended = true;
            let end_ctx = self.hook_ctx(&Ctx::background());
            hf.fire_session_end(&end_ctx).await;
        }
        self.flush_background().await;
        #[cfg(feature = "browser")]
        if let Some(b) = &self.browser {
            b.shutdown_async().await;
        }
        self.close();
    }

    /// The conversation history.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    fn record_model_if_changed(&mut self) {
        let cur = self.model();
        if cur != self.recorded_model
            && let Some(w) = &self.writer
        {
            w.record_model(&cur);
            self.recorded_model = cur;
        }
    }
    /// Cumulative usage since session start or reset. Terminal usage is per prompt.
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Clears the conversation.
    pub fn reset(&mut self) {
        if let Some(w) = &self.writer {
            w.record_rewind(
                &noruma_transcript::RewindRecord {
                    mode: RewindMode::Both,
                    reset: true,
                    ..Default::default()
                },
                Some(&[]),
            );
        }
        self.messages = Arc::default();
        self.usage = Usage::default();
        if let Some(c) = &self.compactor {
            c.reset();
        }
        self.edit_env.reset();
        if let Some(mgr) = &self.ttsr_manager {
            mgr.reset_session();
        }
        if let Some(mb) = &self.memory_backend {
            mb.reset_session();
        }
        if let Some(ctrl) = &self.autolearn_ctrl {
            ctrl.reset_turn();
        }
        if let Some(g) = &self.goal_ctrl {
            g.reset();
        }
        if let Some(ck) = &self.checkpoints {
            ck.clear();
        }
    }

    /// Current session identifier.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The deferred-tool gate (`None` without deferred tools).
    #[must_use]
    pub fn unlock_set(&self) -> Option<Arc<UnlockSet>> {
        self.unlock.clone()
    }

    /// Active memory backend (`LocalBackend`, `NemoBackend`, or custom host backend).
    #[must_use]
    pub fn memory_backend(&self) -> Option<Arc<dyn MemoryBackend>> {
        self.memory_backend.clone()
    }

    /// Active autolearn controller, if installed on this top-level session.
    #[must_use]
    pub fn autolearn(&self) -> Option<Arc<AutoLearnController>> {
        self.autolearn_ctrl.clone()
    }

    /// Active skill registry, if configured or discovered.
    #[must_use]
    pub fn skills(&self) -> Option<Arc<Skills>> {
        self.skills_registry.clone()
    }

    /// Hot-refreshes discovered skills and updates the registered `Skill` tool schema in place.
    pub fn refresh_skills(&self) -> Result<()> {
        if let Some(f) = &self.refresh_skills_fn {
            f()?;
        }
        Ok(())
    }

    /// The subagent tree of a root session with [`Options::subagents`].
    #[must_use]
    pub fn agent_tree(&self) -> Option<Arc<AgentTree>> {
        self.agent_tree.clone()
    }

    /// Active TTSR manager, if TTSR is configured on this session.
    #[must_use]
    pub fn ttsr(&self) -> Option<Arc<TtsrManager>> {
        self.ttsr_manager.clone()
    }

    /// Active addressable rule snapshot (`rule://<name>`), if any rules are active.
    #[must_use]
    pub fn active_rules(&self) -> Option<Arc<ActiveRules>> {
        self.active_rules.clone()
    }

    /// Current model key (`""` = `Options.provider`).
    #[must_use]
    pub fn model(&self) -> String {
        lock_model(&self.model).key.clone()
    }

    /// Current session-level unified thinking level override (`None` = provider default).
    #[must_use]
    pub const fn thinking_level(&self) -> Option<ThinkingLevel> {
        self.opts.thinking_level
    }

    /// Updates the unified thinking level from the next prompt on (`None` restores provider default).
    pub fn set_thinking_level(&mut self, level: Option<ThinkingLevel>) {
        self.opts.thinking_level = level;
    }

    /// Current session-level per-tier thinking budgets override.
    #[must_use]
    pub const fn thinking_budgets(&self) -> Option<ThinkingBudgets> {
        self.opts.thinking_budgets
    }

    /// Updates per-tier thinking budgets from the next prompt on.
    pub fn set_thinking_budgets(&mut self, budgets: Option<ThinkingBudgets>) {
        self.opts.thinking_budgets = budgets;
    }

    /// Switches to `key` of `Options.models` from the next prompt on: its provider and prompt
    /// segments. Automatic compaction follows the model; explicit compaction keeps its summarizer
    /// unless the session started with no provider.
    pub fn set_model(&mut self, key: &str) -> Result<()> {
        let prov = if key.is_empty() {
            self.default_provider.clone()
        } else {
            self.opts.models.get(key).map(|e| Arc::clone(&e.provider))
        }
        .ok_or_else(|| AgentError::UnknownModel(key.to_owned()))?;
        self.opts.provider = Some(Arc::clone(&prov));
        // An injected call_model would bypass the selected provider.
        self.opts.deps.call_model = None;
        self.opts.deps.call_model_sync = None;
        {
            let mut live = lock_model(&self.model);
            key.clone_into(&mut live.key);
            live.switched = true;
        }
        if self.opts.edit.auto_repair.enabled && self.opts.edit.auto_repair.model.is_empty() {
            self.edit_env.set_repair_provider(Some(Arc::clone(&prov)));
        }
        if let Some(f) = &self.opts.find
            && f.model.is_empty()
        {
            let allowed = self.opts.tool_allowlist.as_ref().is_none_or(|list| {
                list.iter()
                    .any(|n| normalize_tool_name(n) == normalize_tool_name("Find"))
            });
            if allowed {
                self.registry.add(find_tool(Arc::clone(&prov), f.clone()));
            }
        }
        if self.builtin_compaction {
            let cfg = self
                .opts
                .compaction
                .or_else(|| model_compaction(prov.as_ref(), self.opts.extended_context))
                .filter(|cfg| cfg.context_window != 0);
            self.compactor = cfg.map(|cfg| {
                build_builtin_compactor(
                    cfg,
                    prov,
                    self.opts.max_tokens,
                    self.opts.non_streaming,
                    self.memory_backend.as_ref(),
                )
            });
            self.missing_summary_provider = false;
        }
        self.sync_edit_tools();
        Ok(())
    }

    /// Reloads a transcript from its last compaction boundary on, repairs it ([`clean_resumed`])
    /// and continues it. A call that was never answered gets a result that says so. [`Session::messages`] then holds only that tail; usage and injected TTSR
    /// rules cover the whole chain. The last recorded model is restored when it is still in
    /// `Options.models`; otherwise the current one is kept.
    pub async fn resume(&mut self, session_id: &str) -> Result<()> {
        if self
            .compactor
            .as_ref()
            .and_then(|c| c.bound_session())
            .is_some_and(|id| id != session_id)
        {
            return Err(AgentError::CompactorSessionMismatch);
        }
        if let Some(w) = &self.writer {
            if let Some(ck) = &self.checkpoints {
                ck.flush_files(w);
            }
            w.flush().await.map_err(AgentError::Flush)?;
        }
        let Some(store) = self.store.clone() else {
            return Err(AgentError::TranscriptRequired);
        };
        let r = if let Some(ck) = &self.checkpoints {
            store
                .resume_with_checkpoints(session_id, ck.limit())
                .await?
        } else {
            store.resume(session_id).await?
        };
        if self.session_id != session_id {
            if let Some(g) = &self.goal_ctrl {
                g.reset();
                if let Some(spec) = &self.configured_goal {
                    g.activate(spec.clone());
                }
            }
            if let Some(c) = &self.compactor {
                c.reset();
            }
        }
        self.messages = Arc::new(clean_resumed(answer_lost_calls(r.messages)));
        self.usage = r.usage;
        self.session_id = session_id.to_owned();
        if let Some(t) = &self.agent_tree {
            t.set_session_id(session_id);
        }
        self.writer = Some(Arc::new(store.resume_writer(session_id, &r.last_uuid)));
        self.recorded_model.clone_from(&r.model);
        // An unchanged key keeps a host-injected call_model.
        if (!r.model.is_empty() || r.model_recorded)
            && r.model != self.model()
            && self.set_model(&r.model).is_err()
        {
            // The next prompt records the kept model, as it differs from `recorded_model`.
            warn(
                &self.opts,
                &format!(
                    "resume: unknown model {:?}; keeping {:?}",
                    r.model,
                    self.model()
                ),
            );
        }
        if let Some(mgr) = &self.ttsr_manager {
            mgr.reset_session();
            mgr.restore_injected(&r.injected_rules);
        }
        if let Some(ck) = &self.checkpoints {
            ck.hydrate(r.checkpoints);
        }
        Ok(())
    }

    /// System segments and the dynamic boundary, shifted past the model prompt when the host put
    /// it at or after the end of the static segments.
    fn system(&self) -> (Vec<String>, Option<usize>) {
        let mut out = self.opts.system_prompt.clone();
        out.extend(self.opts.append_system_prompt.iter().cloned());
        let n0 = out.len();
        if !self.opts.disable_model_prompts
            && let Some(e) = self.opts.models.get(lock_model(&self.model).key.as_str())
        {
            out.extend(e.prompt.iter().cloned());
        }
        let added = out.len() - n0;
        let boundary = self
            .opts
            .dynamic_boundary
            .filter(|&b| b > 0)
            .map(|b| if b >= n0 { b + added } else { b });
        if let Some(mb) = &self.memory_backend
            && let Some(inst) = mb.developer_instructions()
        {
            out.push(inst);
        }
        if let Some(guidance) = &self.autolearn_guidance {
            out.push(guidance.clone());
        }
        if self
            .opts
            .ttsr
            .as_ref()
            .is_some_and(|t| t.include_rules_in_prompt)
        {
            if !self.always_apply_rules.is_empty() {
                out.push(render_always_apply(&self.always_apply_rules));
            }
            if !self.rulebook_rules.is_empty() {
                out.push(render_rulebook(&self.rulebook_rules));
            }
        }
        if let Some(rt) = &self.mcp_runtime {
            out.extend(rt.instructions());
        }
        (out, boundary)
    }

    /// Expands a leading `/skill:<name> [args]` token: on a known skill (manual-only included)
    /// rewrites `input` to a short note carrying `args` and returns the skill's guidance message,
    /// which goes right before the user message. An unknown name warns and leaves `input` as is.
    fn expand_skill_command(&self, input: &mut String) -> Option<Message> {
        let reg = self.skills_registry.as_ref()?;
        let rest = input.trim_start().strip_prefix("/skill:")?;
        let (name, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        let args = args.trim();
        let Some(inv) = reg.invoke_named(name, "") else {
            warn(
                &self.opts,
                &format!(
                    "skill: unknown skill {name:?} in /skill: command; sending the prompt as plain text"
                ),
            );
            return None;
        };
        let mut text = if args.is_empty() {
            format!(
                "The user invoked skill \"{}\" (instructions above). Follow them.",
                inv.name
            )
        } else {
            format!(
                "The user invoked skill \"{}\" (instructions above).\n\n{args}",
                inv.name
            )
        };
        if !inv.notice.is_empty() {
            text.push_str("\n\n");
            text.push_str(&inv.notice);
        }
        *input = text;
        Some(inv.message)
    }

    /// Replaces [`TtsrOptions::prompt_text`]: a resumed conversation has the rules of its first
    /// prompt already, and only what is new can trigger more.
    pub fn set_rule_prompt(&mut self, text: impl Into<String>) {
        if let Some(ttsr) = &mut self.opts.ttsr {
            ttsr.prompt_text = Some(text.into());
        }
    }

    /// The rules of scope `prompt` that `input` triggers: the messages to put ahead of it (the
    /// rules, then the skills they load that are not in the conversation yet) and their event.
    fn prompt_rules(
        &self,
        input: &str,
        invoked: Option<&Message>,
    ) -> Option<(Vec<Message>, TtsrEvent)> {
        let mgr = self.ttsr_manager.as_ref()?;
        let text = self
            .opts
            .ttsr
            .as_ref()
            .and_then(|t| t.prompt_text.as_deref())
            .unwrap_or(input);
        let hit = mgr.check_final(
            text,
            &TtsrCheckContext {
                source: TtsrSource::Prompt,
                stream_key: "prompt",
                is_final: true,
                ..TtsrCheckContext::default()
            },
        )?;
        let mut rules = hit.rules;
        rules.sort_by_key(|r| (r.prompt_only, r.offset));
        let mut loading = 0;
        rules.retain(|r| {
            loading += usize::from(!r.skills.is_empty());
            r.skills.is_empty() || loading <= MAX_PROMPT_SKILL_RULES
        });
        let mut loaded = loaded_skills(&self.messages);
        loaded.extend(invoked.and_then(skill_invocation_name));
        let mut msgs = vec![Message::user_text(
            mgr.render_message(TtsrAction::Prompt, &rules),
        )];
        msgs.extend(mgr.skill_messages(&rules, &loaded));
        let event = TtsrEvent {
            action: TtsrAction::Prompt,
            rules,
            discarded: false,
        };
        Some((msgs, event))
    }

    fn mark_rules_injected(&self, event: &TtsrEvent) {
        let names: Vec<String> = event.rules.iter().map(|r| r.name.clone()).collect();
        if let Some(mgr) = &self.ttsr_manager {
            mgr.mark_injected(&names, false);
        }
        if let Some(w) = &self.writer {
            w.record_ttsr_injection(&names);
        }
    }

    /// Appends the user message (after memory injection, hooks, and pending task notifications)
    /// and returns the loop's event stream.
    pub async fn prompt<'s>(&'s mut self, ctx: &Ctx, input: impl Into<String>) -> PromptStream<'s> {
        if self.missing_summary_provider {
            return futures::stream::once(async {
                Event::Result(Box::new(Terminal {
                    reason: TerminalReason::ModelError,
                    err: Some(HarnessError::MissingSummaryProvider),
                    ..Default::default()
                }))
            })
            .boxed();
        }
        if self
            .mcp_runtime
            .as_ref()
            .is_some_and(|rt| !rt.is_connected())
            && let Err(e) = self.connect_mcp(ctx).await
        {
            let msg = e.to_string();
            return futures::stream::once(async move {
                Event::Result(Box::new(Terminal {
                    reason: TerminalReason::ModelError,
                    err: Some(HarnessError::Message(msg)),
                    ..Terminal::default()
                }))
            })
            .boxed();
        }
        let mut input: String = input.into();
        let ctx = self.hook_ctx(ctx);
        if let Some(ck) = &self.checkpoints
            && ck.auto_checkpoint()
        {
            if let Some(w) = &self.writer {
                ck.flush_files(w);
            }
            let (_, record) = ck.create(
                prompt_checkpoint_label(&input),
                self.messages.len(),
                self.model(),
                self.usage,
            );
            if let Some(w) = &self.writer {
                w.record_checkpoint(&record);
            }
        }
        let skill_msg = self.expand_skill_command(&mut input);
        let (rule_msgs, rule_event) = self
            .prompt_rules(&input, skill_msg.as_ref())
            .map_or_else(Default::default, |(msgs, event)| (msgs, Some(event)));
        let is_first_turn = self.messages.is_empty();
        let prev_msg_len = self.messages.len();
        if let Some(mb) = &self.memory_backend {
            match mb
                .before_agent_start(&ctx, &self.messages, &input, is_first_turn)
                .await
            {
                Ok(Some(extra_mem)) if !extra_mem.is_empty() => {
                    input.push_str("\n\n");
                    input.push_str(&extra_mem);
                }
                Ok(_) => {}
                Err(e) => {
                    log_warn!("memory backend before_agent_start failed: {e}");
                }
            }
        }
        if let Some(hf) = self.opts.hooks.as_ref().and_then(|h| h.as_hook_firer()) {
            if self.messages.is_empty() {
                hf.fire_session_start(&ctx).await;
            }
            let extra = hf.fire_user_prompt_submit(&ctx, &input).await;
            if !extra.is_empty() {
                input.push_str("\n\n");
                input.push_str(&extra);
            }
        }
        if let Some(tasks) = &self.tasks {
            let notes = tasks.drain_notifications();
            if !notes.is_empty() {
                let rendered: Vec<String> = notes
                    .iter()
                    .map(noruma_tool::task::Notification::render)
                    .collect();
                let nm = Message::user_text(self.framed(rendered.join("\n")));
                if let Some(w) = &self.writer {
                    w.record_message(&nm, Usage::default());
                }
                Arc::make_mut(&mut self.messages).push(nm);
            }
        }
        if let Some(inbox) = &self.inbox {
            let msgs = inbox.drain();
            if !msgs.is_empty() {
                let mut text = msgs.join("\n\n");
                // Only its subagents write to the main session; a subagent is steered by its
                // spawner.
                if self.link.is_none() {
                    text = self.framed(text);
                }
                let im = Message::user_text(text);
                if let Some(w) = &self.writer {
                    w.record_message(&im, Usage::default());
                }
                Arc::make_mut(&mut self.messages).push(im);
            }
        }
        if let Some(event) = &rule_event {
            self.mark_rules_injected(event);
        }
        for m in rule_msgs.into_iter().chain(skill_msg) {
            if let Some(w) = &self.writer {
                w.record_message(&m, Usage::default());
            }
            Arc::make_mut(&mut self.messages).push(m);
        }
        self.record_model_if_changed();
        let user_msg = Message::user_text(input);
        if let Some(w) = &self.writer {
            w.record_message(&user_msg, Usage::default());
        }
        Arc::make_mut(&mut self.messages).push(user_msg);
        let extra = self
            .opts
            .system_reminder_func
            .as_ref()
            .map(|f| f())
            .unwrap_or_default();
        let (system_snapshot, boundary) = self.system();
        let reminder_snapshot = build_system_reminder(&extra);

        if let Some(ctrl) = &self.autolearn_ctrl {
            let in_goal = self.goal_ctrl.as_ref().is_some_and(|g| g.is_active())
                || self.goal_mode_fn.as_ref().is_some_and(|f| f());
            ctrl.on_turn_start(in_goal);
        }

        let o = &self.opts;
        let recorder = (self.writer.is_some() || self.memory_backend.is_some()).then(|| {
            Arc::new(TurnRecorder {
                writer: self.writer.clone().map(TranscriptRecorder),
                delta: self
                    .memory_backend
                    .as_ref()
                    .map(|_| Mutex::new(remembered(&self.messages[prev_msg_len..]))),
            })
        });
        // Keep the hidden prefix in the session until the attempt commits. A
        // dropped stream leaves the original history (including the prompt) intact.
        let offset = if o.hooks.is_none()
            && self.goal_ctrl.is_none()
            && self
                .compactor
                .as_ref()
                .is_none_or(|c| c.active_suffix_only())
        {
            noruma_llm::boundary::last_boundary_index(&self.messages).unwrap_or(0)
        } else {
            0
        };
        let q_input = QueryInput {
            provider: o.provider.clone(),
            system: system_snapshot.clone(),
            dynamic_boundary: boundary,
            messages: self.messages[offset..].to_vec(),
            system_reminder: reminder_snapshot.clone(),
            tools: Some(Arc::clone(&self.registry)),
            deferred_tools: o.deferred_tools.clone(),
            tool_list: Arc::clone(&o.tool_list),
            max_tokens: o.max_tokens,
            temperature: o.temperature,
            max_turns: o.max_turns,
            max_duration: o.max_duration,
            settlement: o.settlement.clone(),
            max_concurrency: o.max_concurrency,
            eager_calls: o.eager_calls,
            working_dir: o.working_dir.clone(),
            todos: o.todos.clone(),
            tool_output_dir: o.tool_output_dir.clone(),
            max_tool_output_chars: o.max_tool_output_chars,
            untrusted_output_boundary: o.untrusted_output_boundary,
            tasks: self.tasks.clone(),
            bash_env: o.bash_env.clone(),
            permission_mode: o.permission_mode,
            allowed: o.allowed_tools.clone(),
            disallowed: o.disallowed_tools.clone(),
            can_use_tool: o.can_use_tool.clone(),
            hooks: o.hooks.clone(),
            ttsr: self.ttsr_manager.clone().map(|m| m as Arc<dyn TtsrRunner>),
            compactor: self.compactor.clone(),
            token_budget: o.token_budget,
            escalate_max_tokens: o.escalate_max_tokens,
            non_streaming: o.non_streaming,
            recorder: recorder.clone().map(|r| r as Arc<dyn Recorder>),
            permission_mode_func: self.plan_ctrl.as_ref().map(|c| {
                let c = Arc::clone(c);
                Arc::new(move || c.mode()) as ModeFn
            }),
            agent_id: self
                .link
                .as_ref()
                .map(|l| l.agent_id.clone())
                .unwrap_or_default(),
            inbox: self.inbox.clone(),
            reasoning_effort: o.reasoning_effort.clone(),
            thinking_level: o.thinking_level,
            thinking_budgets: o.thinking_budgets,
            hide_thinking_summary: o.hide_thinking_summary,
            cache_retention: o.cache_retention,
            sandbox: o.sandbox.clone(),
            goal: self.goal_ctrl.clone().map(|g| g as Arc<dyn GoalGate>),
            ..QueryInput::default()
        };
        let inner = query(&ctx, q_input, o.deps.clone());

        let bg_memory = self.memory_backend.clone();
        let bg_tasks = Arc::clone(&self.pending_bg_tasks);
        let bg_autolearn = self.autolearn_ctrl.clone();
        let bg_plan = self.plan_ctrl.clone();
        let bg_goal_ctrl = self.goal_ctrl.clone();
        let bg_goal = self.goal_mode_fn.clone();
        let bg_registry = Arc::clone(&self.registry);
        let bg_provider = o.provider.clone();
        let bg_dynamic_boundary = boundary;
        let bg_deferred = o.deferred_tools.clone();
        let bg_tool_list = Arc::clone(&o.tool_list);
        let bg_max_tokens = o.max_tokens;
        let bg_temperature = o.temperature;
        let bg_working_dir = o.working_dir.clone();
        let bg_non_streaming = o.non_streaming;
        let bg_permission_mode = o.permission_mode;
        let bg_allowed = o.allowed_tools.clone();
        let bg_disallowed = o.disallowed_tools.clone();
        let bg_can_use_tool = o.can_use_tool.clone();
        let bg_deps = o.deps.clone();
        let bg_ctx = ctx.clone();
        let bg_writer = self.writer.clone();
        let bg_checkpoints = self.checkpoints.clone();

        let (messages, usage) = (&mut self.messages, &mut self.usage);
        futures::stream::iter(rule_event.map(Event::Ttsr))
            .chain(inner)
            .then(move |mut ev| {
                match &mut ev {
                    Event::ToolResult(_) => {
                        if let (Some(w), Some(ck)) = (&bg_writer, &bg_checkpoints) {
                            ck.flush_files(w);
                        }
                        if let Some(ctrl) = &bg_autolearn {
                            ctrl.on_tool_result();
                        }
                    }
                    Event::Result(t) => {
                        let prior = noruma_llm::boundary::last_boundary_index(messages);
                        let current = noruma_llm::boundary::last_boundary_index(&t.messages)
                            .map(|i| i + offset);
                        if prior != current
                            && let Some(ck) = &bg_checkpoints
                        {
                            ck.freeze(messages);
                        }
                        if offset == 0 {
                            *messages = Arc::clone(&t.messages);
                        } else {
                            let history = Arc::make_mut(messages);
                            history.truncate(offset);
                            history.append(Arc::make_mut(&mut t.messages));
                            t.messages = Arc::clone(messages);
                        }
                        *usage += t.usage;

                        let is_aborted = t.reason.is_aborted();

                        if !is_aborted
                            && let Some(mb) = &bg_memory
                            && let Some(delta) = recorder.as_ref().and_then(|r| r.delta.as_ref())
                            && tokio::runtime::Handle::try_current().is_ok()
                        {
                            let delta = std::mem::take(&mut *delta.lock().expect("turn messages"));
                            let mb = Arc::clone(mb);
                            let r_ctx = bg_ctx.clone();
                            let h = tokio::spawn(async move {
                                if let Err(e) = mb.on_turn_complete(&r_ctx, delta).await {
                                    log_warn!("memory backend on_turn_complete failed: {e}");
                                }
                            });
                            let mut guard = bg_tasks.lock().expect("pending_bg_tasks lock");
                            guard.retain(|jh| !jh.is_finished());
                            guard.push(h);
                        }

                        if let Some(ctrl) = &bg_autolearn {
                            let signal = TurnEndSignal {
                                terminal_reason: t.reason,
                                in_plan_mode: bg_plan.as_ref().is_some_and(|p| p.in_plan()),
                                in_goal_mode: bg_goal_ctrl.as_ref().is_some_and(|g| g.is_active())
                                    || bg_goal.as_ref().is_some_and(|g| g()),
                            };
                            ctrl.on_turn_end(signal, || CaptureSnapshot {
                                provider: bg_provider.clone(),
                                system: system_snapshot.clone(),
                                dynamic_boundary: bg_dynamic_boundary,
                                system_reminder: reminder_snapshot.clone(),
                                messages: t.messages.as_ref().clone(),
                                primary_registry: Arc::clone(&bg_registry),
                                deferred_tools: bg_deferred.clone(),
                                tool_list: Arc::clone(&bg_tool_list),
                                max_tokens: bg_max_tokens,
                                temperature: bg_temperature,
                                working_dir: bg_working_dir.clone(),
                                non_streaming: bg_non_streaming,
                                permission_mode: bg_plan
                                    .as_ref()
                                    .map_or(bg_permission_mode, |p| p.mode()),
                                allowed_tools: bg_allowed.clone(),
                                disallowed_tools: bg_disallowed.clone(),
                                can_use_tool: bg_can_use_tool.clone(),
                                deps: bg_deps.clone(),
                            });
                        }
                    }
                    _ => {}
                }
                // Persist any new checkpoint file snapshots and surface transcript errors.
                let flush = if matches!(&ev, Event::Result(_)) {
                    if let (Some(w), Some(ck)) = (&bg_writer, &bg_checkpoints) {
                        ck.flush_files(w);
                    }
                    bg_writer.clone()
                } else {
                    None
                };
                async move {
                    if let Some(w) = flush
                        && let Err(e) = w.flush().await
                    {
                        log_warn!("transcript: {e}");
                    }
                    ev
                }
            })
            .boxed()
    }
}

/// A session's current model.
pub(crate) struct LiveModel {
    pub default_provider: Option<Arc<dyn Provider>>,
    /// Key of `Options.models`; `""` = `Options.provider`.
    pub key: String,
    /// Set by [`Session::set_model`]: the build-time provider and injected call_model no longer
    /// apply.
    pub switched: bool,
}

#[derive(Clone, Copy)]
struct McpConnectCfg {
    fail_fast: bool,
    include_instructions: bool,
    connect_timeout: Duration,
    defer_tools: bool,
}

impl Default for McpConnectCfg {
    fn default() -> Self {
        Self {
            fail_fast: false,
            include_instructions: true,
            connect_timeout: DEFAULT_MCP_CONNECT_TIMEOUT,
            defer_tools: false,
        }
    }
}

enum McpConnectOutcome {
    Skip,
    Connected {
        client: McpClient,
        is_owned: bool,
        tools: Vec<Tool>,
    },
    Failed {
        label: String,
        phase: &'static str,
        err: noruma_mcp::McpError,
    },
}

async fn connect_one_mcp(ctx: &Ctx, srv: McpServer, timeout: Duration) -> McpConnectOutcome {
    let (tctx, _cancel) = ctx.with_timeout(timeout);
    let (client_res, is_owned, label) = match srv {
        McpServer::Stdio(cfg) => {
            let lbl = cfg.server.clone();
            (McpClient::connect_stdio(&tctx, cfg).await, true, lbl)
        }
        McpServer::Http(cfg) => {
            let lbl = cfg.server.clone();
            (McpClient::connect_http(&tctx, cfg).await, true, lbl)
        }
        McpServer::Client(c) => {
            let lbl = c
                .server_info()
                .map_or_else(|| "client".to_owned(), |i| i.name);
            (Ok(c), false, lbl)
        }
        McpServer::InProcess { .. } | McpServer::InProcessRich { .. } => {
            return McpConnectOutcome::Skip;
        }
    };
    let client = match client_res {
        Ok(c) => c,
        Err(err) => {
            return McpConnectOutcome::Failed {
                label,
                phase: "connect",
                err,
            };
        }
    };
    match client.tools(&tctx).await {
        Ok(tools) => McpConnectOutcome::Connected {
            client,
            is_owned,
            tools,
        },
        Err(err) => {
            if is_owned {
                let _ = client.close();
            }
            McpConnectOutcome::Failed {
                label,
                phase: "tools/list",
                err,
            }
        }
    }
}

fn push_unique(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|existing| existing == item) {
        list.push(item.to_owned());
    }
}

struct McpState {
    connected: bool,
    clients: Vec<McpClient>,
    owned_clients: Vec<McpClient>,
    tools: Vec<Tool>,
    instructions: Vec<String>,
}

/// Shared MCP runtime owned by a root [`Session`] and read by its subagent [`SessionFactory`].
pub(crate) struct McpRuntime {
    mu: Mutex<McpState>,
    connect_lock: AsyncMutex<()>,
}

impl McpRuntime {
    fn new(connected: bool, initial_tools: Vec<Tool>) -> Self {
        Self {
            mu: Mutex::new(McpState {
                connected,
                clients: Vec::new(),
                owned_clients: Vec::new(),
                tools: initial_tools,
                instructions: Vec::new(),
            }),
            connect_lock: AsyncMutex::new(()),
        }
    }

    fn is_connected(&self) -> bool {
        self.mu.lock().expect("mcp runtime lock").connected
    }

    fn finish_connect(
        &self,
        clients: Vec<McpClient>,
        owned_clients: Vec<McpClient>,
        tools: Vec<Tool>,
        instructions: Vec<String>,
    ) {
        let mut g = self.mu.lock().expect("mcp runtime lock");
        g.clients.extend(clients);
        g.owned_clients.extend(owned_clients);
        g.tools.extend(tools);
        g.instructions.extend(instructions);
        g.connected = true;
    }

    fn clients(&self) -> Vec<McpClient> {
        self.mu.lock().expect("mcp runtime lock").clients.clone()
    }

    pub(crate) fn tools(&self) -> Vec<Tool> {
        self.mu.lock().expect("mcp runtime lock").tools.clone()
    }

    fn instructions(&self) -> Vec<String> {
        self.mu
            .lock()
            .expect("mcp runtime lock")
            .instructions
            .clone()
    }

    fn close_owned(&self) {
        let owned = {
            let mut g = self.mu.lock().expect("mcp runtime lock");
            std::mem::take(&mut g.owned_clients)
        };
        for c in owned {
            let _ = c.close();
        }
    }
}

pub(crate) fn lock_model(m: &Mutex<LiveModel>) -> std::sync::MutexGuard<'_, LiveModel> {
    m.lock()
        .expect("model lock: no code panics while holding it")
}

/// Configuration warning for the host, if it asked for them.
fn warn(opts: &Options, msg: &str) {
    if let Some(f) = &opts.on_warn {
        f(&format!("agentcore: {msg}"));
    }
}

/// One-shot session running one prompt to completion. Returns both the final streamed text and
/// any terminal error (e.g. when a run fails after streaming partial text).
pub async fn run(
    ctx: &Ctx,
    opts: Options,
    input: impl Into<String>,
) -> (String, Option<AgentError>) {
    let mut s = CloseOnDrop(Session::new(opts));
    let (mut text, mut rerr) = (String::new(), None);
    {
        let mut events = s.0.prompt(ctx, input).await;
        while let Some(ev) = events.next().await {
            if let Event::Result(t) = ev {
                text = t.text;
                if let Some(e) = t.err {
                    rerr = Some(AgentError::from(e));
                }
            }
        }
    }
    (text, rerr)
}

/// Closes the session however [`run`] ends, including when the host drops its future mid-flight
/// or unwinds from a panic. [`Session`] itself does not implicitly close on drop so callers can
/// control background task lifetime explicitly via [`Session::close`] / [`Session::close_async`].
struct CloseOnDrop(Session);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The result of a call that a transcript leaves open.
const LOST_RESULT: &str = "the session ended before this call was answered, and it may have taken effect. Check before you repeat it.";

/// Answers each call that the end of a process left open: without a trace of it the model makes the
/// same change again.
fn answer_lost_calls(mut msgs: Vec<Message>) -> Vec<Message> {
    let lost = |(at, m): (usize, &Message)| {
        let turn = msgs[at + 1..]
            .iter()
            .take_while(|m| m.role != Role::Assistant);
        let answered: Vec<&str> = turn
            .flat_map(Message::blocks)
            .filter_map(|b| match b {
                ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
                _ => None,
            })
            .collect();
        let results: Vec<_> = m
            .blocks()
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse { id, .. } if !answered.contains(&id.as_str()) => Some(
                    ContentBlock::tool_result_text(id.clone(), LOST_RESULT, true),
                ),
                _ => None,
            })
            .collect();
        (!results.is_empty()).then(|| (at + 1, Message::new(Role::User, results)))
    };
    let lost: Vec<_> = msgs
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == Role::Assistant && m.has_tool_uses())
        .filter_map(lost)
        .collect();
    for (at, results) in lost.into_iter().rev() {
        msgs.insert(at, results);
    }
    msgs
}

/// Drops assistant thinking blocks whose signature is blank (and assistant messages left empty),
/// pairs tool blocks across the whole history, then drops trailing assistant turns that still
/// call tools.
#[must_use]
pub fn clean_resumed(msgs: Vec<Message>) -> Vec<Message> {
    let mut filtered = Vec::with_capacity(msgs.len());
    for m in msgs {
        if m.role == Role::Assistant {
            let kept: Vec<_> = m
                .blocks()
                .iter()
                .filter(|b| {
                    !matches!(
                        b,
                        ContentBlock::Thinking { signature, .. } if signature.trim().is_empty()
                    )
                })
                .cloned()
                .collect();
            if kept.is_empty() {
                continue;
            }
            filtered.push(Message::new(m.role, kept));
        } else {
            filtered.push(m);
        }
    }
    let mut msgs = pair_tool_blocks(&filtered);
    while msgs
        .last()
        .is_some_and(|l| l.role == Role::Assistant && l.has_tool_uses())
    {
        msgs.pop();
    }
    msgs
}

/// Builds the `<system-reminder>` block with today's local date and optional extra text.
#[must_use]
pub fn build_system_reminder(extra: &str) -> String {
    build_system_reminder_at(extra, &Local::now())
}

/// [`build_system_reminder`] for a specific local timestamp.
#[must_use]
pub fn build_system_reminder_at(extra: &str, now: &DateTime<Local>) -> String {
    let mut b = format!(
        "<system-reminder>\n# currentDate\nToday's date is {}.",
        now.format("%Y-%m-%d")
    );
    if !extra.is_empty() {
        b.push('\n');
        b.push_str(extra);
    }
    b.push_str("\n</system-reminder>");
    b
}

/// The transcript writer as the loop's [`Recorder`].
pub struct TranscriptRecorder(pub Arc<Writer>);

struct TurnRecorder {
    writer: Option<TranscriptRecorder>,
    delta: Option<Mutex<Vec<Message>>>,
}
impl Recorder for TurnRecorder {
    fn record_message(&self, m: &Message, u: Usage) {
        if let Some(w) = &self.writer {
            w.record_message(m, u);
        }
        if let Some(d) = &self.delta {
            d.lock().expect("turn messages").push(m.clone());
        }
    }
    fn record_compaction(&self, meta: &BoundaryMeta, snapshot: &[Message]) {
        if let Some(w) = &self.writer {
            w.record_compaction(meta, snapshot);
        }
    }
    fn record_discarded_usage(&self, u: Usage) {
        if let Some(w) = &self.writer {
            w.record_discarded_usage(u);
        }
    }
    fn record_ttsr_injection(&self, names: &[String]) {
        if let Some(w) = &self.writer {
            w.record_ttsr_injection(names);
        }
    }
}
impl Recorder for TranscriptRecorder {
    fn record_discarded_usage(&self, usage: Usage) {
        self.0.record_usage(usage);
    }
    fn record_message(&self, m: &Message, usage: Usage) {
        self.0.record_message(m, usage);
    }

    fn record_compaction(&self, meta: &BoundaryMeta, snapshot: &[Message]) {
        self.0.record_compaction(meta, snapshot);
    }

    fn record_ttsr_injection(&self, rule_names: &[String]) {
        self.0.record_ttsr_injection(rule_names);
    }
}

/// Built-in [`Compaction`] wired as the loop's [`Compactor`]. It answers no `view`: built-in
/// compaction rewrites the history in place and must not take the `ContextView` path.
pub struct BuiltinCompactor(AsyncMutex<Compaction>);

impl BuiltinCompactor {
    /// Wraps a built-in compactor.
    #[must_use]
    pub fn new(c: Compaction) -> BuiltinCompactor {
        BuiltinCompactor(AsyncMutex::new(c))
    }
}

impl Compactor for BuiltinCompactor {
    fn active_suffix_only(&self) -> bool {
        true
    }
    fn reset(&self) {
        if let Ok(mut c) = self.0.try_lock() {
            c.reset();
        }
    }
    fn view(&self, _: &Ctx, msgs: &[Message]) -> Option<Vec<Message>> {
        self.0.try_lock().ok()?.view(msgs)
    }
    fn prepare<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
        measured: u64,
        extent: usize,
        overhead: u64,
        live: &'a CompletionRequest,
    ) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move {
            let measured = if measured == 0 {
                0
            } else {
                measured.saturating_add(
                    noruma_compaction::estimate_tokens(&msgs[extent..]).saturating_mul(4) / 3,
                )
            };
            self.0
                .lock()
                .await
                .prepare(ctx, msgs, measured, overhead, Some(live))
                .await
        })
    }
    fn pre<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
        last_input_tokens: u64,
    ) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move { self.0.lock().await.pre(ctx, msgs, last_input_tokens).await })
    }

    fn reactive<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: &'a [Message],
    ) -> BoxFuture<'a, Option<Vec<Message>>> {
        Box::pin(async move { self.0.lock().await.reactive(ctx, msgs).await })
    }

    fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool {
        noruma_compaction::compaction::is_overflow(err)
    }
}

pub(crate) fn model_compaction(provider: &dyn Provider, extended: Option<bool>) -> Option<Config> {
    Some(Config {
        context_window: provider.context_window(extended.unwrap_or(true))?,
        ..Config::default()
    })
}

fn build_builtin_compactor(
    cfg: Config,
    provider: Arc<dyn Provider>,
    max_tokens: Option<u32>,
    non_streaming: bool,
    memory_backend: Option<&Arc<dyn MemoryBackend>>,
) -> Arc<dyn Compactor> {
    let mut cfg = cfg;
    let cap = if cfg.max_output_tokens == 0 {
        20_000
    } else {
        cfg.max_output_tokens.min(20_000) as u32
    };
    let cap = max_tokens.filter(|&n| n != 0).map_or(cap, |n| n.min(cap));
    cfg.max_output_tokens = u64::from(cap);
    let handoff = metered_handoff(
        Arc::clone(&provider),
        Some(cap),
        non_streaming,
        noruma_harness::query::AuxiliaryUsage::record,
    );
    let sum = metered_summarizer(
        provider,
        Some(cap),
        non_streaming,
        noruma_harness::query::AuxiliaryUsage::record,
        noruma_harness::query::RequestPrefix::of,
    );
    let mut c = Compaction::new(cfg, Some(sum)).with_handoff(handoff);
    if let Some(mb) = memory_backend {
        let mb = Arc::clone(mb);
        let hook: PreCompactionContextFn = Arc::new(move |ctx, msgs| {
            let mb = Arc::clone(&mb);
            Box::pin(async move { mb.pre_compaction_context(ctx, msgs).await.ok().flatten() })
        });
        c = c.with_pre_compaction_context(hook);
    }
    Arc::new(BuiltinCompactor::new(c))
}

/// Provider for a `models` key, or the session provider for an empty or unknown key.
fn resolve_model_provider(opts: &Options, key: &str, setting: &str) -> Option<Arc<dyn Provider>> {
    if key.is_empty() {
        return opts.provider.clone();
    }
    match opts.models.get(key) {
        Some(e) => Some(Arc::clone(&e.provider)),
        None => {
            warn(
                opts,
                &format!("{setting} {key:?} not in models; using the session provider"),
            );
            opts.provider.clone()
        }
    }
}

#[cfg(test)]
struct NilProvider;

#[cfg(test)]
impl Provider for NilProvider {
    fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
        unreachable!("test provider must not be called")
    }

    fn complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _req: CompletionRequest,
    ) -> BoxFuture<'a, std::result::Result<Completion, LlmError>> {
        unreachable!("test provider must not be called")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use noruma_harness::query::Compactor;
    use noruma_tool::schema::{map, s};
    use noruma_tool::tool::{Spec, build, run_fn, text};
    use serde_json::value::RawValue;

    use super::*;

    /// Plain host compactor (no `view`).
    struct Stub;

    impl Compactor for Stub {
        fn pre<'a>(
            &'a self,
            _: &'a Ctx,
            msgs: Vec<Message>,
            _: u64,
        ) -> BoxFuture<'a, Vec<Message>> {
            Box::pin(async move { msgs })
        }

        fn reactive<'a>(
            &'a self,
            _: &'a Ctx,
            _: &'a [Message],
        ) -> BoxFuture<'a, Option<Vec<Message>>> {
            Box::pin(async { None })
        }

        fn is_overflow(&self, _: &(dyn StdError + 'static)) -> bool {
            false
        }
    }

    fn quiet() -> Options {
        Options {
            disable_background_tasks: true,
            ..Options::default()
        }
    }

    fn recording() -> (Options, Arc<Mutex<Vec<String>>>) {
        let warns: Arc<Mutex<Vec<String>>> = Arc::default();
        let w = Arc::clone(&warns);
        let on_warn: OnWarn =
            Arc::new(move |m: &str| w.lock().expect("test lock").push(m.to_owned()));
        (
            Options {
                on_warn: Some(on_warn),
                ..quiet()
            },
            warns,
        )
    }

    #[test]
    fn codex_context_follows_the_selected_provider() {
        use noruma_llm::{ProviderConfig, ProviderFormat};

        let provider = ProviderConfig::new(ProviderFormat::OpenAiCodex, "gpt-6.3-astra")
            .build()
            .unwrap();
        for (flag, window) in [(None, 922_000), (Some(false), 272_000)] {
            let cfg = model_compaction(provider.as_ref(), flag).unwrap();
            assert_eq!(cfg.context_window, window);
        }
        let mut session = Session::new(Options {
            provider: Some(provider.clone()),
            models: HashMap::from([
                (
                    "astra".into(),
                    ModelEntry {
                        provider,
                        prompt: vec![],
                    },
                ),
                (
                    "other".into(),
                    ModelEntry {
                        provider: Arc::new(NilProvider),
                        prompt: vec![],
                    },
                ),
            ]),
            ..quiet()
        });
        assert!(session.compactor.is_some());
        session.set_model("other").unwrap();
        assert!(session.compactor.is_none());
        session.set_model("astra").unwrap();
        assert!(session.compactor.is_some());
    }

    #[test]
    fn compactor_wins_over_compaction() {
        let host: Arc<dyn Compactor> = Arc::new(Stub);
        let (opts, warns) = recording();
        let s = Session::new(Options {
            compactor: Some(Arc::clone(&host)),
            compaction: Some(Config {
                context_window: 200_000,
                ..Config::default()
            }),
            ..opts
        });
        let got = s.compactor.as_ref().expect("a compactor is installed");
        assert!(
            Arc::ptr_eq(got, &host),
            "the host compactor must win over Compaction"
        );
        let warns = warns.lock().expect("test lock");
        assert!(
            warns.is_empty(),
            "compaction next to a compactor is the subagent fallback, not a clash: {warns:?}"
        );
        let silent = Session::new(Options {
            compactor: Some(Arc::clone(&host)),
            compaction: Some(Config::default()),
            ..quiet()
        });
        assert!(
            silent
                .compactor
                .as_ref()
                .is_some_and(|c| Arc::ptr_eq(c, &host))
        );
    }

    #[test]
    fn one_context_manager_at_most_and_unwarned() {
        let host: Arc<dyn Compactor> = Arc::new(Stub);
        for (name, extra, want) in [
            (
                "compactor only",
                Options {
                    compactor: Some(Arc::clone(&host)),
                    ..quiet()
                },
                "host",
            ),
            (
                "compaction only",
                Options {
                    provider: Some(Arc::new(NilProvider)),
                    compaction: Some(Config {
                        context_window: 200_000,
                        ..Config::default()
                    }),
                    ..quiet()
                },
                "builtin",
            ),
            ("neither", quiet(), "none"),
        ] {
            let (opts, warns) = recording();
            let s = Session::new(Options {
                on_warn: opts.on_warn,
                ..extra
            });
            assert!(
                warns.lock().expect("test lock").is_empty(),
                "{name}: no warnings"
            );
            let got = match &s.compactor {
                None => "none",
                Some(c) if Arc::ptr_eq(c, &host) => "host",
                Some(c) => {
                    assert!(
                        c.view(&Ctx::background(), &[]).is_none(),
                        "the built-in compaction is no ContextView"
                    );
                    "builtin"
                }
            };
            assert_eq!(got, want, "{name}");
        }
    }

    #[test]
    fn default_tools_do_not_opt_out_of_validation() {
        let s = Session::new(Options {
            working_dir: Some(PathBuf::from("/tmp")),
            ..quiet()
        });
        let schemas = s.registry.schemas();
        assert!(!schemas.is_empty(), "None Tools is the default tool set");
        for sc in schemas {
            let t = s
                .registry
                .get(&sc.name)
                .expect("every listed schema has its tool");
            assert!(
                !t.accepts_raw_input(),
                "built-in tool {} accepts raw input",
                sc.name
            );
        }
    }

    fn tool_names(s: &Session) -> Vec<String> {
        s.registry.schemas().into_iter().map(|t| t.name).collect()
    }

    fn edit_props(s: &Session) -> Vec<String> {
        let edit = s.registry.get("Edit").expect("Edit registered");
        edit.input_schema().expect("schema")["properties"]
            .as_object()
            .expect("properties object")
            .keys()
            .cloned()
            .collect()
    }

    // The edit tools follow the active model: claude → replace, codex → apply_patch, else hashline.
    #[test]
    fn edit_variant_follows_model() {
        let entry = || ModelEntry {
            provider: Arc::new(NilProvider),
            prompt: Vec::new(),
        };
        let mut s = Session::new(Options {
            models: HashMap::from([
                ("anthropic/claude-x".to_owned(), entry()),
                ("openai-codex/gpt-y".to_owned(), entry()),
            ]),
            model: Some("anthropic/claude-x".into()),
            ..quiet()
        });
        let names = tool_names(&s);
        assert!(names.iter().any(|n| n == "MultiEdit"), "{names:?}");
        assert!(edit_props(&s).contains(&"old_string".to_owned()));
        s.set_model("openai-codex/gpt-y").expect("known model");
        let names = tool_names(&s);
        assert!(names.iter().any(|n| n == "apply_patch"), "{names:?}");
        assert!(
            !names.iter().any(|n| n == "Edit" || n == "MultiEdit"),
            "{names:?}"
        );

        let s = Session::new(quiet());
        assert_eq!(edit_props(&s), ["input"]);
        assert!(!tool_names(&s).iter().any(|n| n == "MultiEdit"));
    }

    // Background tasks: the manager and its four tools come with the session and go with close.
    #[test]
    fn task_tools_follow_the_manager() {
        let mut s = Session::new(Options {
            tools: Some(Vec::new()),
            ..Options::default()
        });
        for name in ["TaskOutput", "TaskStop", "TaskList", "Monitor"] {
            assert!(s.registry.get(name).is_some(), "{name} is registered");
        }
        assert!(s.tasks.is_some());
        s.close();
        s.close();
        assert!(s.tasks.is_none());
    }

    // SearchExtraTools and ExecuteExtraTool live in the registry they search and hold it weakly:
    // they reach the deferred tool, and dropping the session frees the registry and every tool.
    #[tokio::test]
    async fn deferred_tools_do_not_keep_the_registry_alive() {
        let probe = build(Spec {
            name: "Probe".into(),
            description: "Probe.".into(),
            prompt: String::new(),
            schema: Some(map([("type", s("object"))])),
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, _, _| Box::pin(async { Ok(text("probed")) })),
            raw_input: false,
        });
        let sess = Session::new(Options {
            tools: Some(vec![probe]),
            deferred_tools: vec!["Probe".into()],
            ..quiet()
        });
        let ctx = Ctx::background();
        for (name, input, want) in [
            (
                "SearchExtraTools",
                r#"{"query":"select:Probe"}"#,
                "## Probe",
            ),
            ("ExecuteExtraTool", r#"{"tool_name":"Probe"}"#, "probed"),
        ] {
            let t = sess
                .registry
                .get(name)
                .expect("deferred tools add both access tools");
            let raw = RawValue::from_string(input.to_owned()).expect("valid json");
            let res = t.call(&ctx, &raw, None).await.expect("decodable input");
            let got = res.flatten();
            assert!(got.contains(want), "{name}: {got}");
        }
        assert_eq!(
            Arc::strong_count(&sess.registry),
            1,
            "only the session holds its registry"
        );
        let registry = Arc::downgrade(&sess.registry);
        drop(sess);
        assert!(
            registry.upgrade().is_none(),
            "dropping the session frees the registry"
        );
    }

    #[test]
    fn system_reminder_carries_the_local_date() {
        let now = Local::now();
        let date = now.format("%Y-%m-%d");
        assert_eq!(
            build_system_reminder_at("", &now),
            format!(
                "<system-reminder>\n# currentDate\nToday's date is {date}.\n</system-reminder>"
            )
        );
        assert_eq!(
            build_system_reminder_at("extra", &now),
            format!(
                "<system-reminder>\n# currentDate\nToday's date is {date}.\nextra\n</system-reminder>"
            )
        );
    }

    #[cfg(feature = "browser")]
    #[test]
    fn browser_option_registers_tool_and_thinking_level_updates() {
        let mut sess = Session::new(Options {
            browser: Some(BrowserOptions::default()),
            thinking_level: Some(ThinkingLevel::Medium),
            ..quiet()
        });
        assert!(sess.registry.get("Browser").is_some());
        assert!(sess.browser().is_some());
        assert_eq!(sess.thinking_level(), Some(ThinkingLevel::Medium));
        sess.set_thinking_level(Some(ThinkingLevel::XHigh));
        assert_eq!(sess.thinking_level(), Some(ThinkingLevel::XHigh));
        sess.close();
    }
}
