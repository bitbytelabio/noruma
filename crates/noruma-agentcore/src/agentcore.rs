//! Port of `agentcore/agentcore.go`: the public entry point of the SDK. [`Session`] aggregates
//! the provider, tools, permission policy and hooks into a stateful conversation whose
//! [`Session::prompt`] streams the agent loop; [`run`] is the one-shot form. The SDK injects no
//! system prompt of its own: the host controls it through [`Options::system_prompt`].

use std::error::Error as StdError;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Local, Utc};
use futures::StreamExt as _;
use futures::lock::Mutex as AsyncMutex;
use noruma_compaction::compaction::{Compactor as Compaction, Config};
use noruma_compaction::summarizer::provider_summarizer;
use noruma_harness::event::{Event, KIND_RESULT};
use noruma_harness::query::{
    Compactor, HookRunner, ModeFn, QueryDeps, QueryInput, Recorder, Settlement, TtsrRunner, query,
};
use noruma_llm::boundary::{BoundaryMeta, pair_tool_blocks};
use noruma_llm::context::{BoxFuture, BoxStream, Ctx, Error, errorf};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{
    BLOCK_THINKING, CompletionRequest, Message, ROLE_ASSISTANT, StreamEvent, Usage, user_text,
};
use noruma_memory::Store as MemoryStore;
use noruma_memory::relevant::render_for_injection;
use noruma_memory::tools::tools as memory_tools;
use noruma_permission::pipeline::{CanUseTool, mode};
use noruma_plan::{Approver, Controller, tools as plan_tools};
use noruma_skill::skill::Registry as Skills;
use noruma_tool::ask::{AskUserFunc, new_ask_user_question};
use noruma_tool::deferred::{UnlockSet, new_execute_extra_tool, new_search_extra_tools};
use noruma_tool::http::CheckRedirect;
use noruma_tool::registry::{Registry, default_tools};
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::task::{Manager, background_tasks_disabled_with};
use noruma_tool::task_tools::{new_monitor, new_task_list, new_task_output, new_task_stop};
use noruma_tool::todo::TodoStore;
use noruma_tool::tool::Tool;
use noruma_tool::webfetch::{WebFetchConfig, new_web_fetch};
use noruma_tool::websearch::{WebSearchConfig, new_web_search};
use noruma_transcript::transcript::{
    Store as TranscriptStore, Writer, injected_ttsr_rules as transcript_injected_ttsr_rules,
    last_uuid, messages as transcript_messages, new_session_id, with_session_id,
};
use noruma_ttsr::{
    ActiveRules, BucketOptions, DiscoveryOptions, Rule, Settings as TtsrSettings, TtsrManager,
    bucket_rules, discover as discover_rules, render_always_apply, render_rulebook,
};

/// `Options.OnWarn`: receives configuration warnings during [`Session::new`].
pub type OnWarn = Arc<dyn Fn(&str) + Send + Sync>;
/// `Options.SystemReminderFunc`: extra `<system-reminder>` content, read before each prompt.
pub type ReminderFn = Arc<dyn Fn() -> String + Send + Sync>;

/// `Options`: configures a [`Session`] (FR-07). Go's zero value is [`Options::default`].
#[derive(Clone, Default)]
pub struct Options {
    /// `Provider`: the LLM backend.
    pub provider: Option<Arc<dyn Provider>>,
    /// `SystemPrompt`: host-controlled system prompt segments.
    pub system_prompt: Vec<String>,
    /// `AppendSystemPrompt`: added after `system_prompt`.
    pub append_system_prompt: Vec<String>,
    /// `DynamicBoundary`: marks the cacheable prefix.
    pub dynamic_boundary: i64,
    /// `Tools`: `None` (Go's nil) is `tool.DefaultTools()`; `Some(vec![])` is no tools.
    pub tools: Option<Vec<Tool>>,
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
    /// `Memory`: enables long-term memory.
    pub memory: Option<MemoryOptions>,
    /// `Skills`: adds the Skill tool.
    pub skills: Option<Arc<Skills>>,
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
    /// `DeepSeekSearchBaseURL`.
    pub deepseek_search_base_url: String,
    /// `DeepSeekSearchAPIKey`.
    pub deepseek_search_api_key: String,
    /// `DeepSeekSearchModel`.
    pub deepseek_search_model: String,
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

/// `MemoryOptions`: long-term memory.
#[derive(Clone, Default)]
pub struct MemoryOptions {
    /// `Store`: `None` disables the tools, injection and index.
    pub store: Option<Arc<MemoryStore>>,
    /// `AutoInject`: appends the memories relevant to each prompt.
    pub auto_inject: bool,
    /// `MaxInject`: 0 or less is 3.
    pub max_inject: i64,
    /// `IncludeIndexInPrompt`.
    pub include_index_in_prompt: bool,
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
    ttsr_manager: Option<Arc<TtsrManager>>,
    always_apply_rules: Vec<Rule>,
    rulebook_rules: Vec<Rule>,
    active_rules: Option<Arc<ActiveRules>>,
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
    pub fn new_with(mut opts: Options, sys: &dyn Sys) -> Session {
        let mut tools = opts.tools.clone().unwrap_or_else(default_tools);
        if opts.permission_mode.is_empty() {
            opts.permission_mode = mode::DEFAULT.to_owned();
        }
        // Exactly one context manager: a host Compactor wins over the built-in Compaction.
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
                let p = opts
                    .provider
                    .clone()
                    .unwrap_or_else(|| Arc::new(NilProvider));
                let sum = provider_summarizer(p, opts.max_tokens, opts.non_streaming);
                Some(
                    Arc::new(BuiltinCompactor::new(Compaction::new(cfg, Some(sum))))
                        as Arc<dyn Compactor>,
                )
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
        if let Some(store) = opts.memory.as_ref().and_then(|m| m.store.as_ref()) {
            tools.extend(memory_tools(store));
        }
        if let Some(skills) = &opts.skills {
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
                deepseek_base_url: opts.deepseek_search_base_url.clone(),
                deepseek_api_key: opts.deepseek_search_api_key.clone(),
                deepseek_model: opts.deepseek_search_model.clone(),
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
        let store = opts.transcript.clone();
        let writer = store
            .as_ref()
            .map(|s| Arc::new(s.new_writer(&session_id, "")));
        Session {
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
            ttsr_manager,
            always_apply_rules,
            rulebook_rules,
            active_rules,
        }
    }

    /// `Close`: kills background tasks and removes their folder. Safe to call repeatedly.
    pub fn close(&mut self) -> Result<(), Error> {
        if let Some(t) = self.tasks.take() {
            t.cleanup();
        }
        Ok(())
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
        if let Some(mgr) = &self.ttsr_manager {
            mgr.reset_session();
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

    /// Active TTSR manager, if TTSR is configured on this session.
    pub fn ttsr(&self) -> Option<Arc<TtsrManager>> {
        self.ttsr_manager.clone()
    }

    /// Active addressable rule snapshot (`rule://<name>`), if any rules are active.
    pub fn active_rules(&self) -> Option<Arc<ActiveRules>> {
        self.active_rules.clone()
    }

    /// `Resume`: reloads a transcript, repairs it ([`clean_resumed`]) and continues it.
    pub fn resume(&mut self, session_id: &str) -> Result<(), Error> {
        let Some(store) = &self.store else {
            return Err(errorf("agentcore: Resume requires Options.Transcript"));
        };
        let recs = store
            .load(&store.main_path(session_id))
            .map_err(|e| e.err)?;
        let (msgs, usage) = transcript_messages(&recs);
        let injected = transcript_injected_ttsr_rules(&recs);
        self.messages = clean_resumed(msgs);
        self.usage = usage;
        self.session_id = session_id.to_owned();
        self.writer = Some(Arc::new(store.resume_writer(session_id, &last_uuid(&recs))));
        if let Some(mgr) = &self.ttsr_manager {
            mgr.reset_session();
            mgr.restore_injected(&injected);
        }
        Ok(())
    }

    /// `system`.
    fn system(&self) -> Vec<String> {
        let mut out = self.opts.system_prompt.clone();
        out.extend(self.opts.append_system_prompt.iter().cloned());
        if let Some(m) = &self.opts.memory
            && m.include_index_in_prompt
            && let Some(store) = &m.store
        {
            out.push(store.system_segment());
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
        out
    }

    /// Appends the user message (after memory injection, hooks, and pending task notifications)
    /// and returns the loop's event stream.
    pub async fn prompt<'s>(&'s mut self, ctx: &Ctx, input: impl Into<String>) -> PromptStream<'s> {
        let mut input: String = input.into();
        if let Some(m) = &self.opts.memory
            && m.auto_inject
            && let Some(store) = &m.store
        {
            let max = if m.max_inject <= 0 {
                3
            } else {
                usize::try_from(m.max_inject).unwrap_or(3)
            };
            let mems = store.relevant(&input, max);
            if !mems.is_empty() {
                input.push_str("\n\n");
                input.push_str(&render_for_injection(&mems, Utc::now()));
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
        let user_msg = user_text(input);
        let mut ctx = ctx.clone();
        if let Some(w) = &self.writer {
            w.record_message(&user_msg, Usage::default());
            ctx = with_session_id(&ctx, self.session_id.clone());
        }
        self.messages.push(user_msg);
        let extra = self
            .opts
            .system_reminder_func
            .as_ref()
            .map(|f| f())
            .unwrap_or_default();
        let o = &self.opts;
        let input = QueryInput {
            provider: o.provider.clone(),
            system: self.system(),
            dynamic_boundary: o.dynamic_boundary,
            messages: self.messages.clone(),
            system_reminder: build_system_reminder(&extra),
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
            ..QueryInput::default()
        };
        let inner = query(&ctx, input, o.deps.clone());
        let (messages, usage) = (&mut self.messages, &mut self.usage);
        inner
            .map(move |item| {
                if let Ok(ev) = &item
                    && ev.kind == KIND_RESULT
                    && let Some(t) = &ev.terminal
                {
                    *messages = t.messages.clone();
                    *usage = t.usage;
                }
                item
            })
            .boxed()
    }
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

    fn record_boundary(&self, meta: &BoundaryMeta) {
        self.0.record_boundary(meta);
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
