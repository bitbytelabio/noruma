//! Port of `agentcore/agentcore.go`: the public entry point of the SDK. [`Session`] aggregates
//! the provider, tools, permission policy and hooks into a stateful conversation whose
//! [`Session::prompt`] streams the agent loop; [`run`] is the one-shot form. The SDK injects no
//! system prompt of its own: the host controls it through [`Options::system_prompt`].

use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Local};
use futures::StreamExt as _;
use futures::lock::Mutex as AsyncMutex;
use noruma_autolearn::{
    AutoLearnController, CaptureSnapshot, LiveAutoLearnSettings, ManagedSkillStore,
    RefreshSkillsFn, TurnEndSignal, learn_tool, manage_skill_tool, render_autolearn_guidance,
};
use noruma_compaction::compaction::{Compactor as Compaction, Config, PreCompactionContextFn};
use noruma_compaction::summarizer::provider_summarizer;
use noruma_dap::{DebugManager, DebugOptions};
use noruma_harness::Inbox;
use noruma_harness::event::{
    Event, KIND_RESULT, KIND_TOOL_RESULT, REASON_ABORTED_STREAMING, REASON_ABORTED_TOOLS,
};
use noruma_harness::query::{
    Compactor, HookRunner, ModeFn, QueryDeps, QueryInput, Recorder, Settlement, TtsrRunner, query,
};
use noruma_llm::boundary::{BoundaryMeta, pair_tool_blocks};
use noruma_llm::context::{BoxFuture, BoxStream, Ctx, Error, errorf};
use noruma_llm::provider::{Completion, ModelEntry, Provider};
use noruma_llm::types::{
    BLOCK_THINKING, CompletionRequest, Message, ROLE_ASSISTANT, StreamEvent, Usage, user_text,
};
use noruma_memory::{LocalBackend, LocalBackendOptions, MemoryBackend, Store as MemoryStore};
use noruma_permission::pipeline::{CanUseTool, mode};
use noruma_plan::{Approver, Controller, tools as plan_tools};
use noruma_skill::discovery::{SkillDiscoveryOptions, discover as discover_skills};
use noruma_skill::skill::Registry as Skills;
use noruma_subagent::{
    AgentTree, Spawns, SubagentOptions, Subagents, new_agent_tool, new_send_message_tool,
    normalize_tool_name,
};
use noruma_tool::ask::{AskUserFunc, new_ask_user_question};
use noruma_tool::deferred::{UnlockSet, new_execute_extra_tool, new_search_extra_tools};
use noruma_tool::edit::{EDIT_FAMILY, EditEnv, EditSettings, edit_tools};
use noruma_tool::eval::{EvalHandle, EvalOptions, new_eval_with_handle};
use noruma_tool::find::{FindOptions, new_find};
use noruma_tool::http::CheckRedirect;
use noruma_tool::registry::{Registry, default_tools_with};
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::task::{Manager, background_tasks_disabled_with};
use noruma_tool::task_tools::{
    new_monitor, new_task_list, new_task_output, new_task_stop, new_wait,
};
use noruma_tool::todo::TodoStore;
use noruma_tool::tool::Tool;
use noruma_tool::webfetch::{WebFetchConfig, new_web_fetch};
use noruma_tool::websearch::{WebSearchConfig, new_web_search};
use noruma_transcript::transcript::{
    Store as TranscriptStore, Writer, new_session_id, with_session_id, with_transcript_path,
};
use noruma_ttsr::{
    ActiveRules, BucketOptions, DiscoveryOptions, Rule, Settings as TtsrSettings, TtsrManager,
    bucket_rules, discover as discover_rules, render_always_apply, render_rulebook,
};
use tokio::task::JoinHandle;
use tracing::warn as log_warn;

use super::subagent::{ChildLink, SessionFactory};

/// `Options.OnWarn`: receives configuration warnings during [`Session::new`].
pub type OnWarn = Arc<dyn Fn(&str) + Send + Sync>;
/// `Options.SystemReminderFunc`: extra `<system-reminder>` content, read before each prompt.
pub type ReminderFn = Arc<dyn Fn() -> String + Send + Sync>;
/// Host callback reporting whether goal mode is currently active (used by `AutoLearnController`).
pub type GoalModeFn = Arc<dyn Fn() -> bool + Send + Sync>;

/// `Options`: configures a [`Session`] (FR-07). Go's zero value is [`Options::default`].
#[derive(Clone, Default)]
pub struct Options {
    /// `Provider`: the LLM backend when `model` is empty.
    pub provider: Option<Arc<dyn Provider>>,
    /// Named models: providers plus their prompt segments. The one registry for this session and
    /// its subagents.
    pub models: HashMap<String, ModelEntry>,
    /// Key of `models` the session starts on; `""` = `provider`, no model prompt.
    pub model: String,
    /// Turns off every model's prompt segments (this session and its subagents).
    pub disable_model_prompts: bool,
    /// `SystemPrompt`: host-controlled system prompt segments.
    pub system_prompt: Vec<String>,
    /// `AppendSystemPrompt`: added after `system_prompt`.
    pub append_system_prompt: Vec<String>,
    /// `DynamicBoundary`: marks the cacheable prefix.
    pub dynamic_boundary: i64,
    /// `Tools`: `None` (Go's nil) is `tool.DefaultTools()`; `Some(vec![])` is no tools.
    pub tools: Option<Vec<Tool>>,
    /// Extra tools registered on top of `tools` (or the default toolset when `tools` is `None`),
    /// without disabling managed edit-variant swapping.
    pub extra_tools: Vec<Tool>,
    /// `DeferredTools`: tools whose schemas are withheld; non-empty adds `SearchExtraTools` and
    /// `ExecuteExtraTool`.
    pub deferred_tools: Vec<String>,
    /// `UnlockSet`: gates which deferred tools are callable; `None` with deferred tools seeds
    /// one holding all of them.
    pub unlock_set: Option<Arc<UnlockSet>>,
    /// `CanUseTool`.
    pub can_use_tool: Option<CanUseTool>,
    /// `AllowedTools`.
    pub allowed_tools: Vec<String>,
    /// `DisallowedTools`.
    pub disallowed_tools: Vec<String>,
    /// `PermissionMode`: empty is `default`.
    pub permission_mode: String,
    /// `Hooks`: lifecycle hooks; a runner answering [`HookRunner::as_hook_firer`] also gets
    /// `SessionStart` and `UserPromptSubmit`.
    pub hooks: Option<Arc<dyn HookRunner>>,
    /// `Compaction`: the built-in context management, summarizing with `provider`; ignored
    /// when `compactor` is set.
    pub compaction: Option<Config>,
    /// `Compactor`: host-managed context; wins over `compaction`.
    pub compactor: Option<Arc<dyn Compactor>>,
    /// `OnWarn`.
    pub on_warn: Option<OnWarn>,
    /// `Plan`: enables plan mode.
    pub plan: Option<PlanOptions>,
    /// `Memory`: enables long-term memory (`LocalBackend` or `NemoBackend`).
    pub memory: Option<MemoryOptions>,
    /// `Skills`: adds the Skill tool (pre-populated registry).
    pub skills: Option<Arc<Skills>>,
    /// `SkillsDiscovery`: runs 3-pass skill discovery (including dead-last `managed-skills`) when
    /// `skills` is `None`.
    pub skills_discovery: Option<SkillDiscoveryOptions>,
    /// `AutoLearn`: enables managed skills (`manage_skill`), `learn`, and post-turn background
    /// knowledge capture with prompt-cache reuse.
    pub autolearn: Option<AutoLearnOptions>,
    /// `Ttsr`: enables Time-Traveling Stream Rules and 3-bucket rule routing.
    pub ttsr: Option<TtsrOptions>,
    /// `EnableWebFetch`.
    pub enable_web_fetch: bool,
    /// `WebFetchProxy`.
    pub web_fetch_proxy: String,
    /// `WebFetchCACert`.
    pub web_fetch_ca_cert: String,
    /// `WebFetchInsecureTLS`.
    pub web_fetch_insecure_tls: bool,
    /// `WebFetchCheckRedirect`.
    pub web_fetch_check_redirect: Option<CheckRedirect>,
    /// Custom DNS resolver for WebFetch.
    pub web_fetch_resolver: Option<Arc<dyn reqwest::dns::Resolve>>,
    /// `WebFetchDisableDirectRetry`.
    pub web_fetch_disable_direct_retry: bool,
    /// `EnableWebSearch`: a misconfigured backend drops the tool.
    pub enable_web_search: bool,
    /// `WebSearchBackend`.
    pub web_search_backend: String,
    /// `BraveSearchAPIKey`.
    pub brave_search_api_key: String,
    /// `TavilySearchAPIKey`.
    pub tavily_search_api_key: String,
    /// `KeenableSearchAPIKey`.
    pub keenable_search_api_key: String,
    /// `KeenableSearchTitle`.
    pub keenable_search_title: String,
    /// `DeepSeekSearchAPIKey`.
    pub deepseek_search_api_key: String,
    /// `ExaSearchAPIKey`.
    pub exa_search_api_key: String,
    /// `WebSearchProxy`.
    pub web_search_proxy: String,
    /// `WebSearchCACert`.
    pub web_search_ca_cert: String,
    /// `WebSearchInsecureTLS`.
    pub web_search_insecure_tls: bool,
    /// `Todos`: adds TodoWrite backed by this store.
    pub todos: Option<Arc<TodoStore>>,
    /// `AskUser`: adds AskUserQuestion.
    pub ask_user: Option<AskUserFunc>,
    /// `Debug`: adds the Debug tool (DAP client with IDA symbol-map support).
    pub debug: Option<DebugOptions>,
    /// `SystemReminderFunc`.
    pub system_reminder_func: Option<ReminderFn>,
    /// `MaxTurns`.
    pub max_turns: i64,
    /// Wall-clock budget (`None` = off).
    pub max_duration: Option<Duration>,
    /// `Settlement`.
    pub settlement: Option<Settlement>,
    /// `MaxTokens`.
    pub max_tokens: i64,
    /// `Temperature`.
    pub temperature: Option<f64>,
    /// `MaxConcurrency`.
    pub max_concurrency: i64,
    /// `WorkingDir`.
    pub working_dir: String,
    /// `ToolOutputDir`.
    pub tool_output_dir: String,
    /// `MaxToolOutputChars`.
    pub max_tool_output_chars: i64,
    /// `UntrustedOutputBoundary`.
    pub untrusted_output_boundary: bool,
    /// `BashEnv`.
    pub bash_env: Vec<String>,
    /// `Transcript`: persists the conversation (see [`Session::resume`]).
    pub transcript: Option<Arc<TranscriptStore>>,
    /// `SessionID`: empty generates one.
    pub session_id: String,
    /// `TokenBudget`.
    pub token_budget: i64,
    /// `EscalateMaxTokens`.
    pub escalate_max_tokens: bool,
    /// `DisableBackgroundTasks`.
    pub disable_background_tasks: bool,
    /// `NonStreaming`.
    pub non_streaming: bool,
    /// `Deps`: overrides the loop's side-effect boundaries.
    pub deps: QueryDeps,
    /// Enables subagents: the `Agent`, `SendMessage` and (with background tasks) `Wait` tools.
    pub subagents: Option<SubagentOptions>,
    /// Per-request reasoning effort (`""` = the provider's configured effort).
    pub reasoning_effort: String,
    /// Keeps only the tools whose normalized name (see [`normalize_tool_name`]) is listed. The
    /// subagent tools (`Agent`, `SendMessage`, `Wait`, `SubmitResult`) are added after it.
    pub tool_allowlist: Option<Vec<String>>,
    /// Edit tool variant and behavior; `model_variants` keys match `Options.model`
    /// case-insensitively. Applies to the default toolset only (`tools: None`).
    pub edit: EditSettings,
    /// Adds the Find tool (semantic search judged by a model).
    pub find: Option<FindOptions>,
    /// Adds the Eval tool (persistent Python kernel).
    pub eval: Option<EvalOptions>,
}

/// `PlanOptions`: plan mode.
#[derive(Clone, Default)]
pub struct PlanOptions {
    /// `Approver`: `None` auto-approves.
    pub approver: Option<Approver>,
    /// `StartInPlanMode`.
    pub start_in_plan_mode: bool,
    /// `TargetMode`: the mode after approval.
    pub target_mode: String,
}

/// `MemoryOptions`: long-term memory (`LocalBackend` via `store`, or any [`MemoryBackend`] such
/// as `noruma_nemo::NemoBackend` via `backend`).
#[derive(Clone, Default)]
pub struct MemoryOptions {
    /// `Backend`: explicit [`MemoryBackend`] (e.g. `NemoBackend` or custom host backend); wins
    /// over `store` when set.
    pub backend: Option<Arc<dyn MemoryBackend>>,
    /// `Store`: file-backed local memory store (wrapped in [`LocalBackend`] when `backend` is
    /// `None`).
    pub store: Option<Arc<MemoryStore>>,
    /// `AutoInject`: appends the memories relevant to each prompt (`LocalBackend`).
    pub auto_inject: bool,
    /// `MaxInject`: 0 or less is 3 (`LocalBackend`).
    pub max_inject: i64,
    /// `IncludeIndexInPrompt` (`LocalBackend`).
    pub include_index_in_prompt: bool,
}

/// `AutoLearnOptions`: configures automatic post-turn knowledge capture and managed skills.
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

/// `TtsrOptions`: configures Time-Traveling Stream Rules and OMP-style 3-bucket rule routing.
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
}

impl Default for TtsrOptions {
    fn default() -> TtsrOptions {
        TtsrOptions {
            manager: None,
            rules: None,
            discover: false,
            discovery: DiscoveryOptions::default(),
            settings: TtsrSettings::default(),
            agent_name: String::new(),
            include_rules_in_prompt: true,
            enable_read_rule_tool: true,
        }
    }
}

/// `Session`: a long-lived conversation. State (messages, usage) persists across prompts;
/// [`Session::prompt`] borrows it mutably, as Go forbids concurrent prompts.
pub struct Session {
    opts: Options,
    pub(crate) registry: Arc<Registry>,
    pub(crate) compactor: Option<Arc<dyn Compactor>>,
    plan_ctrl: Option<Arc<Controller>>,
    messages: Vec<Message>,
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
    debug: Option<Arc<DebugManager>>,
    /// Owner of the Eval tool's persistent Python kernel.
    eval_handle: Option<EvalHandle>,
    /// True when the built-in compactor was created with a `NilProvider` fallback.
    compactor_has_nil_provider: bool,
    /// Current model, shared with the subagent factory so an inheriting child follows a runtime
    /// switch.
    model: Arc<Mutex<LiveModel>>,
    /// Model key last written to the transcript.
    recorded_model: String,
    /// Edit settings and hashline state shared by the default file tools.
    edit_env: Arc<EditEnv>,
    /// Whether the session owns the edit tools (default toolset, edits not filtered out).
    edit_managed: bool,
}

/// The stream [`Session::prompt`] returns: Go's `iter.Seq2[harness.Event, error]`.
pub type PromptStream<'s> = futures::stream::BoxStream<'s, Result<Event, Error>>;

impl Session {
    /// `NewSession`: builds a session, applying defaults.
    pub fn new(opts: Options) -> Session {
        Session::new_with(opts, &OsSys)
    }

    /// [`Session::new`] with the process environment (`AGENT_CORE_DISABLE_BACKGROUND_TASKS`)
    /// read from `sys`.
    pub fn new_with(opts: Options, sys: &dyn Sys) -> Session {
        Session::build(opts, sys, None)
    }

    /// Builds a root session (`link` = `None`) or a subagent child.
    pub(crate) fn build(mut opts: Options, sys: &dyn Sys, link: Option<ChildLink>) -> Session {
        // Before the compactor: the built-in summarizer captures `opts.provider`.
        if !opts.model.is_empty() {
            match opts.models.get(opts.model.as_str()) {
                Some(e) => opts.provider = Some(Arc::clone(&e.provider)),
                None => {
                    warn(
                        &opts,
                        &format!("unknown model {:?}; using provider", opts.model),
                    );
                    opts.model.clear();
                }
            }
        }
        let model = Arc::new(Mutex::new(LiveModel {
            key: opts.model.clone(),
            switched: false,
        }));
        let repair_provider = if opts.edit.auto_repair.enabled {
            resolve_model_provider(&opts, &opts.edit.auto_repair.model, "edit.autoRepair.model")
        } else {
            None
        };
        let edit_env = EditEnv::new(opts.edit.clone(), repair_provider);
        edit_env.select(&opts.model);
        let host_tools = opts.tools.is_some();
        let mut tools = opts
            .tools
            .clone()
            .unwrap_or_else(|| default_tools_with(Arc::new(OsSys), Arc::clone(&edit_env)));
        tools.extend(opts.extra_tools.iter().cloned());
        if let Some(f) = &opts.find {
            match resolve_model_provider(&opts, &f.model, "find.model") {
                Some(judge) => tools.push(new_find(judge, f.clone())),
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
        if let Some(e) = &opts.eval {
            let (tool, handle) = new_eval_with_handle(e.clone());
            tools.push(tool);
            eval_handle = Some(handle);
        }
        if opts.permission_mode.is_empty() {
            opts.permission_mode = mode::DEFAULT.to_owned();
        }
        // Resolve active memory backend (explicit MemoryBackend wins over legacy file-backed Store).
        let memory_backend: Option<Arc<dyn MemoryBackend>> = opts.memory.as_ref().and_then(|m| {
            if let Some(b) = &m.backend {
                Some(Arc::clone(b))
            } else {
                m.store.as_ref().map(|s| {
                    let max_inject = if m.max_inject <= 0 {
                        3
                    } else {
                        usize::try_from(m.max_inject).unwrap_or(3)
                    };
                    Arc::new(LocalBackend::new(
                        Arc::clone(s),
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
        let mut compactor_has_nil_provider = false;
        let compactor = match (&opts.compactor, opts.compaction) {
            (Some(c), cfg) => {
                if cfg.is_some() {
                    warn(
                        &opts,
                        "both Compactor and Compaction are set — Compaction is IGNORED. \
                         They are mutually exclusive context managers; set only one.",
                    );
                }
                Some(Arc::clone(c))
            }
            (None, Some(cfg)) => {
                compactor_has_nil_provider = opts.provider.is_none();
                let p = opts
                    .provider
                    .clone()
                    .unwrap_or_else(|| Arc::new(NilProvider));
                Some(build_builtin_compactor(
                    cfg,
                    p,
                    opts.max_tokens,
                    opts.non_streaming,
                    memory_backend.as_ref(),
                ))
            }
            (None, None) => None,
        };
        let plan_ctrl = opts.plan.as_ref().map(|p| {
            let start = if p.start_in_plan_mode {
                mode::PLAN
            } else {
                &opts.permission_mode
            };
            let c = Arc::new(Controller::new(start, &p.target_mode));
            tools.extend(plan_tools(&c, p.approver.clone()));
            c
        });
        if let Some(mb) = &memory_backend {
            tools.extend(mb.tools());
        }
        // Resolve skills: explicit registry OR 3-pass discovery (which includes dead-last managed-skills).
        let resolved_skill_disc: Option<SkillDiscoveryOptions> =
            opts.skills_discovery.clone().map(|mut d| {
                if d.cwd.as_os_str().is_empty() && !opts.working_dir.is_empty() {
                    d.cwd = PathBuf::from(&opts.working_dir);
                }
                if d.managed_dir.is_none()
                    && let Some(al) = &opts.autolearn
                {
                    let dir = al.settings.snapshot().resolved_managed_dir();
                    d.managed_dir = Some(dir);
                }
                d
            });
        let skills_registry: Option<Arc<Skills>> = if let Some(skills) = &opts.skills {
            Some(Arc::clone(skills))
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
        if let Some(t) = &opts.ttsr {
            let mgr = match &t.manager {
                Some(m) => Arc::clone(m),
                None => Arc::new(TtsrManager::new(t.settings.clone())),
            };
            if let Some(skills) = &skills_registry {
                let skills = Arc::clone(skills);
                mgr.set_skill_resolver(Some(Arc::new(move |name: &str| {
                    skills.invoke_named(name, "").map_or_else(Vec::new, |inv| {
                        let mut msgs = vec![inv.message];
                        if !inv.notice.is_empty() {
                            msgs.push(user_text(inv.notice));
                        }
                        msgs
                    })
                })));
            }
            let discovered = if let Some(explicit) = &t.rules {
                Some(explicit.clone())
            } else if t.discover {
                let mut d_opts = t.discovery.clone();
                if d_opts.cwd.as_os_str().is_empty() && !opts.working_dir.is_empty() {
                    d_opts.cwd = PathBuf::from(&opts.working_dir);
                }
                let res = discover_rules(&d_opts);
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
                        agent_name: t.agent_name.clone(),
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
        }
        if opts.enable_web_fetch {
            tools.push(new_web_fetch(WebFetchConfig {
                proxy: opts.web_fetch_proxy.clone(),
                ca_cert: opts.web_fetch_ca_cert.clone(),
                insecure_tls: opts.web_fetch_insecure_tls,
                check_redirect: opts.web_fetch_check_redirect.clone(),
                resolver: opts.web_fetch_resolver.clone(),
                disable_direct_retry: opts.web_fetch_disable_direct_retry,
            }));
        }
        if opts.enable_web_search {
            // A misconfigured backend drops the tool rather than failing the session.
            if let Ok(ws) = new_web_search(&WebSearchConfig {
                backend: opts.web_search_backend.clone(),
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
        if let Some(ask) = &opts.ask_user {
            tools.push(new_ask_user_question(Some(Arc::clone(ask))));
        }
        let debug = opts
            .debug
            .as_ref()
            .map(|d| DebugManager::new(d.clone(), &opts.working_dir));
        if let Some(d) = &debug {
            tools.push(d.tool());
        }
        // A session id is always needed: it names the background-task folder too.
        let session_id = if opts.session_id.is_empty() {
            new_session_id()
        } else {
            opts.session_id.clone()
        };
        let mut tasks = None;
        if !background_tasks_disabled_with(sys)
            && !opts.disable_background_tasks
            && let Ok(mgr) = Manager::new(&session_id)
        {
            tasks = Some(Arc::new(mgr));
            tools.extend([
                new_task_output(),
                new_task_stop(),
                new_task_list(),
                new_monitor(),
            ]);
        }
        let registry = Arc::new(Registry::new(tools));
        // Build hot refresh_skills closure holding a Weak<Registry> so no Arc cycle is formed.
        let refresh_skills_fn: Option<RefreshSkillsFn> =
            if let (Some(skills), Some(disc_opts)) = (&skills_registry, &resolved_skill_disc) {
                let weak_reg = Arc::downgrade(&registry);
                let skills = Arc::clone(skills);
                let disc_opts = disc_opts.clone();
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
        if let Some(al) = &opts.autolearn {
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
                let cwd_opt = (!opts.working_dir.is_empty()).then(|| opts.working_dir.clone());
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
                autolearn_ctrl = Some(AutoLearnController::new(al.settings.clone()));
            }
            goal_mode_fn = al.goal_mode_fn.clone();
        }
        let mut unlock = None;
        if !opts.deferred_tools.is_empty() {
            let set = opts
                .unlock_set
                .clone()
                .unwrap_or_else(|| UnlockSet::new(&opts.deferred_tools));
            // Both tools hold the registry weakly: they live in it, and the session (and each
            // run's `QueryInput.tools`) holds it strongly while they can run.
            let weak = Arc::downgrade(&registry);
            registry.add(new_search_extra_tools(weak.clone(), &opts.deferred_tools));
            registry.add(new_execute_extra_tool(weak, Some(Arc::clone(&set))));
            unlock = Some(set);
        }
        if let Some(list) = &opts.tool_allowlist {
            let keep: HashSet<String> = list.iter().map(|n| normalize_tool_name(n)).collect();
            registry.retain(|n| keep.contains(&normalize_tool_name(n)));
        }
        let edit_managed = !host_tools && EDIT_FAMILY.iter().any(|n| registry.get(n).is_some());
        let mut agent_tree = None;
        let mut inbox = link.as_ref().map(|l| Arc::clone(&l.inbox));
        if let Some(sa_opts) = &opts.subagents {
            let tree = match &link {
                Some(l) => l.tree.upgrade(),
                None => {
                    let cwd = sa_opts
                        .discovery
                        .as_ref()
                        .map(|d| d.cwd.clone())
                        .filter(|c| !c.as_os_str().is_empty())
                        .or_else(|| {
                            (!opts.working_dir.is_empty()).then(|| PathBuf::from(&opts.working_dir))
                        })
                        .or_else(|| std::env::current_dir().ok())
                        .unwrap_or_default();
                    let (tree, warnings) = AgentTree::new(
                        sa_opts.clone(),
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
                            let m = opts.permission_mode.clone();
                            Arc::new(move || m.clone())
                        }
                    };
                    let factory = Arc::new(SessionFactory {
                        base: opts.clone(),
                        skills: skills_registry.clone(),
                        tree: Arc::downgrade(&tree),
                        background: tasks.is_some(),
                        model: Arc::clone(&model),
                    });
                    let (depth, owner, spawns) = match &link {
                        Some(l) => (l.depth, l.agent_id.as_str(), l.spawns.clone()),
                        None => (0, "main", Spawns::All),
                    };
                    let can_spawn = depth < tree.max_depth() && spawns != Spawns::None;
                    let sa =
                        Subagents::new(&tree, factory, depth, owner, spawns, mode, tasks.is_some());
                    if can_spawn {
                        registry.add(new_agent_tool(Arc::clone(&sa)));
                    }
                    registry.add(new_send_message_tool(sa));
                    if tasks.is_some() {
                        registry.add(new_wait());
                    }
                }
            }
        }
        if let Some(slot) = link.as_ref().and_then(|l| l.submit.as_ref()) {
            registry.add(slot.tool());
        }
        let store = opts.transcript.clone();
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
            messages: Vec::new(),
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
            debug,
            eval_handle,
            compactor_has_nil_provider,
            model,
            recorded_model: String::new(),
            edit_env,
            edit_managed,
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

    /// `Close`: kills background tasks, cancels in-flight autolearn captures, and removes the
    /// task folder. Safe to call repeatedly.
    pub fn close(&mut self) -> Result<(), Error> {
        if let Some(ctrl) = &self.autolearn_ctrl {
            ctrl.cancel();
        }
        if let Some(t) = &self.agent_tree {
            t.shutdown();
        }
        if let Some(d) = &self.debug {
            d.shutdown();
        }
        if let Some(ev) = &self.eval_handle {
            ev.shutdown();
        }
        if let Some(t) = self.tasks.take() {
            t.cleanup();
        }
        Ok(())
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

    /// Async shutdown helper: flushes pending background work and then calls [`Session::close`].
    pub async fn close_async(&mut self) -> Result<(), Error> {
        self.flush_background().await;
        self.close()
    }

    /// `Messages`: the conversation history.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// `Usage`: the token usage of the latest completed prompt (Go overwrites it with each
    /// run's `Terminal.Usage`) or of the resumed transcript.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// `Reset`: clears the conversation.
    pub fn reset(&mut self) {
        self.messages = Vec::new();
        self.usage = Usage::default();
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
    }

    /// `SessionID`.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// `UnlockSet`: the deferred-tool gate (`None` without deferred tools).
    pub fn unlock_set(&self) -> Option<Arc<UnlockSet>> {
        self.unlock.clone()
    }

    /// Active memory backend (`LocalBackend`, `NemoBackend`, or custom host backend).
    pub fn memory_backend(&self) -> Option<Arc<dyn MemoryBackend>> {
        self.memory_backend.clone()
    }

    /// Active autolearn controller, if installed on this top-level session.
    pub fn autolearn(&self) -> Option<Arc<AutoLearnController>> {
        self.autolearn_ctrl.clone()
    }

    /// Active skill registry, if configured or discovered.
    pub fn skills(&self) -> Option<Arc<Skills>> {
        self.skills_registry.clone()
    }

    /// Hot-refreshes discovered skills and updates the registered `Skill` tool schema in place.
    pub fn refresh_skills(&self) -> Result<(), String> {
        if let Some(f) = &self.refresh_skills_fn {
            f()
        } else {
            Ok(())
        }
    }

    /// The subagent tree of a root session with [`Options::subagents`].
    pub fn agent_tree(&self) -> Option<Arc<AgentTree>> {
        self.agent_tree.clone()
    }

    /// Active TTSR manager, if TTSR is configured on this session.
    pub fn ttsr(&self) -> Option<Arc<TtsrManager>> {
        self.ttsr_manager.clone()
    }

    /// Active addressable rule snapshot (`rule://<name>`), if any rules are active.
    pub fn active_rules(&self) -> Option<Arc<ActiveRules>> {
        self.active_rules.clone()
    }

    /// Current model key (`""` = `Options.provider`).
    pub fn model(&self) -> String {
        lock_model(&self.model).key.clone()
    }

    /// Switches to `key` of `Options.models` from the next prompt on: its provider and prompt
    /// segments. The built-in compaction summarizer keeps the provider it was built with (unless
    /// the session started with no provider).
    pub fn set_model(&mut self, key: &str) -> Result<(), Error> {
        let Some(e) = self.opts.models.get(key) else {
            return Err(errorf(format!("agentcore: unknown model {key:?}")));
        };
        let prov = Arc::clone(&e.provider);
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
                self.registry.add(new_find(Arc::clone(&prov), f.clone()));
            }
        }
        if self.compactor_has_nil_provider
            && self.opts.compactor.is_none()
            && let Some(cfg) = self.opts.compaction
        {
            self.compactor = Some(build_builtin_compactor(
                cfg,
                prov,
                self.opts.max_tokens,
                self.opts.non_streaming,
                self.memory_backend.as_ref(),
            ));
            self.compactor_has_nil_provider = false;
        }
        self.sync_edit_tools();
        Ok(())
    }

    /// `Resume`: reloads a transcript from its last compaction boundary on, repairs it
    /// ([`clean_resumed`]) and continues it. [`Session::messages`] then holds only that tail;
    /// usage and injected TTSR rules cover the whole chain. The last recorded model is restored
    /// when it is still in `Options.models`; otherwise the current one is kept.
    pub async fn resume(&mut self, session_id: &str) -> Result<(), Error> {
        if let Some(w) = &self.writer {
            let _ = w.flush().await;
        }
        let Some(store) = self.store.clone() else {
            return Err(errorf("agentcore: Resume requires Options.Transcript"));
        };
        let r = store.resume(session_id).await?;
        self.messages = clean_resumed(r.messages);
        self.usage = r.usage;
        self.session_id = session_id.to_owned();
        if let Some(t) = &self.agent_tree {
            t.set_session_id(session_id);
        }
        self.writer = Some(Arc::new(store.resume_writer(session_id, &r.last_uuid)));
        self.recorded_model.clone_from(&r.model);
        // An unchanged key keeps a host-injected call_model.
        if !r.model.is_empty() && r.model != self.model() && self.set_model(&r.model).is_err() {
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
        Ok(())
    }

    /// `system`: the segments and the dynamic boundary, shifted past the model prompt when the
    /// host put it at or after the end of the static segments.
    fn system(&self) -> (Vec<String>, i64) {
        let mut out = self.opts.system_prompt.clone();
        out.extend(self.opts.append_system_prompt.iter().cloned());
        let n0 = out.len();
        if !self.opts.disable_model_prompts
            && let Some(e) = self.opts.models.get(lock_model(&self.model).key.as_str())
        {
            out.extend(e.prompt.iter().cloned());
        }
        let added = i64::try_from(out.len() - n0).expect("segment count fits i64");
        let b = self.opts.dynamic_boundary;
        let boundary = if b > 0 && b >= i64::try_from(n0).expect("segment count fits i64") {
            b + added
        } else {
            b
        };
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

    /// Appends the user message (after memory injection, hooks, and pending task notifications)
    /// and returns the loop's event stream.
    pub async fn prompt<'s>(&'s mut self, ctx: &Ctx, input: impl Into<String>) -> PromptStream<'s> {
        let mut input: String = input.into();
        let skill_msg = self.expand_skill_command(&mut input);
        let is_first_turn = self.messages.is_empty();
        let prev_msg_len = self.messages.len();
        if let Some(mb) = &self.memory_backend {
            match mb
                .before_agent_start(ctx, &self.messages, &input, is_first_turn)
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
                hf.fire_session_start(ctx).await;
            }
            let extra = hf.fire_user_prompt_submit(ctx, &input).await;
            if !extra.is_empty() {
                input.push_str("\n\n");
                input.push_str(&extra);
            }
        }
        if let Some(tasks) = &self.tasks {
            let notes = tasks.drain_notifications();
            if !notes.is_empty() {
                let rendered: Vec<String> = notes.iter().map(|n| n.render()).collect();
                let nm = user_text(rendered.join("\n"));
                if let Some(w) = &self.writer {
                    w.record_message(&nm, Usage::default());
                }
                self.messages.push(nm);
            }
        }
        if let Some(inbox) = &self.inbox {
            let msgs = inbox.drain();
            if !msgs.is_empty() {
                let im = user_text(msgs.join("\n\n"));
                if let Some(w) = &self.writer {
                    w.record_message(&im, Usage::default());
                }
                self.messages.push(im);
            }
        }
        if let Some(m) = skill_msg {
            if let Some(w) = &self.writer {
                w.record_message(&m, Usage::default());
            }
            self.messages.push(m);
        }
        let user_msg = user_text(input);
        let mut ctx = ctx.clone();
        if let Some(w) = &self.writer {
            let cur = self.model();
            if cur != self.recorded_model {
                w.record_model(&cur);
                self.recorded_model = cur;
            }
            w.record_message(&user_msg, Usage::default());
            let sid = match &self.link {
                Some(l) => l.transcript_session_id.clone(),
                None => self.session_id.clone(),
            };
            ctx = with_session_id(&ctx, sid);
            if let Some(p) = w.path() {
                ctx = with_transcript_path(&ctx, p);
            }
        }
        self.messages.push(user_msg);
        let extra = self
            .opts
            .system_reminder_func
            .as_ref()
            .map(|f| f())
            .unwrap_or_default();
        let (system_snapshot, boundary) = self.system();
        let reminder_snapshot = build_system_reminder(&extra);

        if let Some(ctrl) = &self.autolearn_ctrl {
            let in_goal = self.goal_mode_fn.as_ref().is_some_and(|f| f());
            ctrl.on_turn_start(in_goal);
        }

        let o = &self.opts;
        let q_input = QueryInput {
            provider: o.provider.clone(),
            system: system_snapshot.clone(),
            dynamic_boundary: boundary,
            messages: self.messages.clone(),
            system_reminder: reminder_snapshot.clone(),
            tools: Some(Arc::clone(&self.registry)),
            deferred_tools: o.deferred_tools.clone(),
            max_tokens: o.max_tokens,
            temperature: o.temperature,
            max_turns: o.max_turns,
            max_duration: o.max_duration,
            settlement: o.settlement.clone(),
            max_concurrency: o.max_concurrency,
            working_dir: o.working_dir.clone(),
            todos: o.todos.clone(),
            tool_output_dir: o.tool_output_dir.clone(),
            max_tool_output_chars: o.max_tool_output_chars,
            untrusted_output_boundary: o.untrusted_output_boundary,
            tasks: self.tasks.clone(),
            bash_env: o.bash_env.clone(),
            permission_mode: o.permission_mode.clone(),
            allowed: o.allowed_tools.clone(),
            disallowed: o.disallowed_tools.clone(),
            can_use_tool: o.can_use_tool.clone(),
            hooks: o.hooks.clone(),
            ttsr: self.ttsr_manager.clone().map(|m| m as Arc<dyn TtsrRunner>),
            compactor: self.compactor.clone(),
            token_budget: o.token_budget,
            escalate_max_tokens: o.escalate_max_tokens,
            non_streaming: o.non_streaming,
            recorder: self
                .writer
                .as_ref()
                .map(|w| Arc::new(TranscriptRecorder(Arc::clone(w))) as Arc<dyn Recorder>),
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
            ..QueryInput::default()
        };
        let inner = query(&ctx, q_input, o.deps.clone());

        let bg_memory = self.memory_backend.clone();
        let bg_tasks = Arc::clone(&self.pending_bg_tasks);
        let bg_autolearn = self.autolearn_ctrl.clone();
        let bg_plan = self.plan_ctrl.clone();
        let bg_goal = self.goal_mode_fn.clone();
        let bg_registry = Arc::clone(&self.registry);
        let bg_provider = o.provider.clone();
        let bg_dynamic_boundary = boundary;
        let bg_deferred = o.deferred_tools.clone();
        let bg_max_tokens = o.max_tokens;
        let bg_temperature = o.temperature;
        let bg_working_dir = o.working_dir.clone();
        let bg_non_streaming = o.non_streaming;
        let bg_permission_mode = o.permission_mode.clone();
        let bg_allowed = o.allowed_tools.clone();
        let bg_disallowed = o.disallowed_tools.clone();
        let bg_can_use_tool = o.can_use_tool.clone();
        let bg_deps = o.deps.clone();
        let bg_ctx = ctx.clone();
        let bg_writer = self.writer.clone();

        let (messages, usage) = (&mut self.messages, &mut self.usage);
        inner
            .then(move |item| {
                if let Ok(ev) = &item {
                    if ev.kind == KIND_TOOL_RESULT
                        && let Some(ctrl) = &bg_autolearn
                    {
                        ctrl.on_tool_result();
                    }
                    if ev.kind == KIND_RESULT
                        && let Some(t) = &ev.terminal
                    {
                        *messages = t.messages.clone();
                        *usage = t.usage;

                        let is_aborted = t.reason == REASON_ABORTED_STREAMING
                            || t.reason == REASON_ABORTED_TOOLS;

                        if !is_aborted
                            && let Some(mb) = &bg_memory
                            && t.messages.len() > prev_msg_len
                            && tokio::runtime::Handle::try_current().is_ok()
                        {
                            let delta = t.messages[prev_msg_len..].to_vec();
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
                                terminal_reason: t.reason.to_string(),
                                in_plan_mode: bg_plan.as_ref().is_some_and(|p| p.in_plan()),
                                in_goal_mode: bg_goal.as_ref().is_some_and(|g| g()),
                            };
                            ctrl.on_turn_end(&signal, || CaptureSnapshot {
                                provider: bg_provider.clone(),
                                system: system_snapshot.clone(),
                                dynamic_boundary: bg_dynamic_boundary,
                                system_reminder: reminder_snapshot.clone(),
                                messages: t.messages.clone(),
                                primary_registry: Arc::clone(&bg_registry),
                                deferred_tools: bg_deferred.clone(),
                                max_tokens: bg_max_tokens,
                                temperature: bg_temperature,
                                working_dir: bg_working_dir.clone(),
                                non_streaming: bg_non_streaming,
                                permission_mode: bg_plan
                                    .as_ref()
                                    .map(|p| p.mode())
                                    .unwrap_or_else(|| bg_permission_mode.clone()),
                                allowed_tools: bg_allowed.clone(),
                                disallowed_tools: bg_disallowed.clone(),
                                can_use_tool: bg_can_use_tool.clone(),
                                deps: bg_deps.clone(),
                            });
                        }
                    }
                }
                // Surface transcript write errors once the prompt has settled.
                let flush = matches!(&item, Ok(ev) if ev.kind == KIND_RESULT)
                    .then(|| bg_writer.clone())
                    .flatten();
                async move {
                    if let Some(w) = flush
                        && let Err(e) = w.flush().await
                    {
                        log_warn!("transcript: {e}");
                    }
                    item
                }
            })
            .boxed()
    }
}

/// A session's current model.
pub(crate) struct LiveModel {
    /// Key of `Options.models`; `""` = `Options.provider`.
    pub key: String,
    /// Set by [`Session::set_model`]: the build-time provider and injected call_model no longer
    /// apply.
    pub switched: bool,
}

pub(crate) fn lock_model(m: &Mutex<LiveModel>) -> std::sync::MutexGuard<'_, LiveModel> {
    m.lock()
        .expect("model lock: no code panics while holding it")
}

/// `warn`: a configuration warning for the host, if it asked for them.
fn warn(opts: &Options, msg: &str) {
    if let Some(f) = &opts.on_warn {
        f(&format!("agentcore: {msg}"));
    }
}

/// `Run`: a one-shot session running one prompt to completion. Go returns `(text, err)` with
/// both set when the run ended with an error after streaming text, so the port returns the
/// pair: the final text and the terminal error.
pub async fn run(ctx: &Ctx, opts: Options, input: impl Into<String>) -> (String, Option<Error>) {
    let mut s = CloseOnDrop(Session::new(opts));
    let (mut text, mut rerr) = (String::new(), None);
    let mut failed = None;
    {
        let mut events = s.0.prompt(ctx, input).await;
        while let Some(item) = events.next().await {
            match item {
                Err(e) => {
                    failed = Some(e);
                    break;
                }
                Ok(ev) => {
                    if ev.kind == KIND_RESULT
                        && let Some(t) = ev.terminal
                    {
                        text = t.text;
                        if t.err.is_some() {
                            rerr = t.err;
                        }
                    }
                }
            }
        }
    }
    match failed {
        Some(e) => (String::new(), Some(e)),
        None => (text, rerr),
    }
}

/// Go's `defer s.Close()` in `Run`: closes the session however [`run`] ends, including when the
/// host drops its future mid-flight (where Go's cancelled context makes `Run` return) and when
/// it unwinds from a panic. [`Session`] itself has no such guard: Go never closes a session
/// from `NewSession` implicitly, so a dropped session leaves its background tasks running.
struct CloseOnDrop(Session);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        // `close` is synchronous and idempotent: it signals the task processes and removes their
        // folder without awaiting. It locks only the task manager's mutexes, which no code
        // panics while holding, so it cannot panic while unwinding.
        let _ = self.0.close();
    }
}

/// `cleanResumed`: drops assistant thinking blocks whose signature is blank (and assistant
/// messages left empty), pairs tool blocks across the whole history, then drops trailing
/// assistant turns that still call tools.
pub fn clean_resumed(msgs: Vec<Message>) -> Vec<Message> {
    let mut filtered = Vec::with_capacity(msgs.len());
    for m in msgs {
        if m.role == ROLE_ASSISTANT {
            let kept: Vec<_> = m
                .blocks()
                .iter()
                .filter(|b| !(b.r#type == BLOCK_THINKING && b.signature.trim().is_empty()))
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
        .is_some_and(|l| l.role == ROLE_ASSISTANT && l.tool_uses().is_some())
    {
        msgs.pop();
    }
    msgs
}

/// Builds the `<system-reminder>` block with today's local date and optional extra text.
pub fn build_system_reminder(extra: &str) -> String {
    build_system_reminder_at(extra, &Local::now())
}

/// [`build_system_reminder`] for a specific local timestamp.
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

/// The transcript writer as the loop's [`Recorder`] (Go's `*transcript.Writer` satisfies
/// `harness.Recorder`; the Rust transcript crate does not depend on the harness).
pub struct TranscriptRecorder(pub Arc<Writer>);

impl Recorder for TranscriptRecorder {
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

/// `*compaction.Compactor` as the loop's [`Compactor`] (Go's satisfies `harness.Compactor`; the
/// Rust compaction crate does not depend on the harness). It answers no `view`: the built-in
/// compaction rewrites the history in place and must not take the `ContextView` path.
pub struct BuiltinCompactor(AsyncMutex<Compaction>);

impl BuiltinCompactor {
    /// Wraps a built-in compactor.
    pub fn new(c: Compaction) -> BuiltinCompactor {
        BuiltinCompactor(AsyncMutex::new(c))
    }
}

impl Compactor for BuiltinCompactor {
    fn pre<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
        last_input_tokens: i64,
    ) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move { self.0.lock().await.pre(ctx, msgs, last_input_tokens).await })
    }

    fn reactive<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
    ) -> BoxFuture<'a, (Vec<Message>, bool)> {
        Box::pin(async move { self.0.lock().await.reactive(ctx, msgs).await })
    }

    fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool {
        noruma_compaction::compaction::is_overflow(Some(err))
    }
}

fn build_builtin_compactor(
    cfg: Config,
    provider: Arc<dyn Provider>,
    max_tokens: i64,
    non_streaming: bool,
    memory_backend: Option<&Arc<dyn MemoryBackend>>,
) -> Arc<dyn Compactor> {
    let sum = provider_summarizer(provider, max_tokens, non_streaming);
    let mut c = Compaction::new(cfg, Some(sum));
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

/// Go's nil `llm.Provider` handed to `compaction.ProviderSummarizer` when `Options.Provider` is
/// unset: the summary call dereferences it and crashes.
struct NilProvider;

const NIL_DEREF: &str = "runtime error: invalid memory address or nil pointer dereference";

impl Provider for NilProvider {
    fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
        // INFALLIBLE: not an error result in Go: calling a method on the nil Provider is a runtime
        // nil dereference panic (recorded as the shim's recovered panic).
        panic!("{NIL_DEREF}")
    }

    fn complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, Error>> {
        // INFALLIBLE: not an error result in Go: calling a method on the nil Provider is a runtime
        // nil dereference panic (recorded as the shim's recovered panic).
        panic!("{NIL_DEREF}")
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

    /// `stubCompactor`: a plain host compactor (no `view`).
    struct Stub;

    impl Compactor for Stub {
        fn pre<'a>(
            &'a self,
            _: &'a Ctx,
            msgs: Vec<Message>,
            _: i64,
        ) -> BoxFuture<'a, Vec<Message>> {
            Box::pin(async move { msgs })
        }

        fn reactive<'a>(
            &'a self,
            _: &'a Ctx,
            msgs: Vec<Message>,
        ) -> BoxFuture<'a, (Vec<Message>, bool)> {
            Box::pin(async move { (msgs, false) })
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

    // TestCompactorWinsOverCompaction / TestNilOnWarnIsSafe.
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
            "the host compactor must win, Compaction is ignored"
        );
        let warns = warns.lock().expect("test lock");
        assert_eq!(warns.len(), 1, "one warning for the clash: {warns:?}");
        assert!(warns[0].starts_with("agentcore: ") && warns[0].contains("Compaction is IGNORED"));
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

    // TestNoWarnWhenOnlyOneContextManager, TestCompactionUsedWhenNoCompactor,
    // TestNoContextManagerByDefault, TestBuiltinCompactionIsNotAContextView.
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

    // TestDefaultToolsDoNotOptOutOfValidation.
    #[test]
    fn default_tools_do_not_opt_out_of_validation() {
        let s = Session::new(Options {
            working_dir: "/tmp".into(),
            ..quiet()
        });
        let schemas = s.registry.schemas();
        assert!(!schemas.is_empty(), "nil Tools is the default tool set");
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
            model: "anthropic/claude-x".into(),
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

    // Background tasks: the manager and its four tools come with the session and go with Close.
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
        s.close().expect("Close never fails");
        s.close().expect("Close is idempotent");
        assert!(s.tasks.is_none());
    }

    // SearchExtraTools and ExecuteExtraTool live in the registry they search and hold it weakly:
    // they reach the deferred tool, and dropping the session frees the registry and every tool
    // (a strong reference would be a cycle; Go's GC collects it).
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
}
