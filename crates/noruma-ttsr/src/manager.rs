//! Runtime [`TtsrManager`] implementing [`noruma_harness::TtsrRunner`]: regex compilation,
//! scope/glob filtering, incremental stream buffering, per-file tool isolation, repeat/cooldown
//! tracking, and live settings updates.

use std::borrow::Borrow;
use std::cell::OnceCell;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

use noruma_harness::{
    TtsrAction, TtsrCheckContext, TtsrMatchOutcome, TtsrRuleInfo, TtsrRunner, TtsrSource,
};
use noruma_llm::types::Message;
use noruma_tool::deferred::EXECUTE_EXTRA_TOOL_NAME;
use regex::{Regex, RegexSet};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::runtime::{Handle, RuntimeFlavor};
use tracing::warn;

use crate::glob::{CompiledGlob, looks_like_file_glob};
use crate::inspector::{inspect_tool_final, inspect_tool_partial};
use crate::rule::{ContextMode, InterruptMode, RepeatMode, Rule, Settings};
use crate::template::{bounded_excerpt, render_rules};

/// Resolves a skill name referenced by a rule's `skills` frontmatter into the guidance messages
/// to inject; an empty vec means the skill is unknown. Called without the manager lock held.
pub type SkillResolver = Arc<dyn Fn(&str) -> Vec<Message> + Send + Sync>;

/// Streamed tool arguments up to this many bytes are checked on every delta.
const EAGER_TOOL_BYTES: usize = 4 * 1024;

/// Runs starting together compile each expression once. Only the immutable matcher is shared:
/// labels, scopes, pattern-to-rule indices and run history belong to the manager.
type CompileSlot<T> = Arc<OnceLock<Result<Arc<T>, regex::Error>>>;
type MatcherCache<K, T> = LazyLock<Mutex<FxHashMap<K, CompileSlot<T>>>>;

fn cached_matcher<K, Q, T>(
    cache: &MatcherCache<K, T>,
    limit: usize,
    key: &Q,
    compile: impl FnOnce() -> Result<T, regex::Error>,
) -> Result<Arc<T>, regex::Error>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ToOwned<Owned = K> + ?Sized,
{
    let slot = {
        let mut entries = cache.lock().expect("matcher cache lock");
        if let Some(slot) = entries.get(key) {
            Arc::clone(slot)
        } else {
            // Bound retention across edits; running sessions keep their compiled programs.
            if entries.len() >= limit {
                entries.clear();
            }
            let slot = Arc::new(OnceLock::new());
            entries.insert(key.to_owned(), Arc::clone(&slot));
            slot
        }
    };
    if let Some(result) = slot.get() {
        return result.clone();
    }
    // Both compilation and waiting on another run's compilation can starve the I/O driver.
    let load = || slot.get_or_init(|| compile().map(Arc::new)).clone();
    if Handle::try_current().is_ok_and(|h| h.runtime_flavor() == RuntimeFlavor::MultiThread) {
        tokio::task::block_in_place(load)
    } else {
        load()
    }
}

fn compile_regex(pattern: &str) -> Result<Arc<Regex>, regex::Error> {
    static CACHE: MatcherCache<String, Regex> = LazyLock::new(Mutex::default);
    cached_matcher(&CACHE, 512, pattern, || Regex::new(pattern))
}

#[derive(Clone, Debug)]
struct ToolScopeFilter {
    tool_lower: String,
    glob: Option<CompiledGlob>,
}

impl ToolScopeFilter {
    fn matches_tool_name(&self, actual: &str) -> bool {
        actual.eq_ignore_ascii_case(&self.tool_lower)
            || (self.tool_lower == "edit"
                && (actual.eq_ignore_ascii_case("multiedit")
                    || actual.eq_ignore_ascii_case("multi_edit")
                    || actual.eq_ignore_ascii_case("apply_patch")
                    || actual.eq_ignore_ascii_case("astedit")))
    }

    fn matches(&self, actual_tool: &str, paths: &[String]) -> bool {
        if !self.matches_tool_name(actual_tool) {
            return false;
        }
        match &self.glob {
            Some(g) => paths.iter().any(|p| g.is_match(p)),
            None => true,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ParsedScope {
    match_text: bool,
    match_thinking: bool,
    match_prompt: bool,
    match_all_tools: bool,
    tool_filters: Vec<ToolScopeFilter>,
}

impl ParsedScope {
    fn default_monitored() -> ParsedScope {
        ParsedScope {
            match_text: true,
            match_all_tools: true,
            ..ParsedScope::default()
        }
    }

    fn is_empty(&self) -> bool {
        !self.match_prompt && !self.watches_stream()
    }

    /// Whether anything besides the prompt is watched.
    fn watches_stream(&self) -> bool {
        self.match_text
            || self.match_thinking
            || self.match_all_tools
            || !self.tool_filters.is_empty()
    }

    fn matches_tool_name_any_path(&self, actual: &str) -> bool {
        self.match_all_tools
            || self
                .tool_filters
                .iter()
                .any(|f| f.matches_tool_name(actual))
    }

    fn matches_source(&self, source: TtsrSource, tool_name: &str, paths: &[String]) -> bool {
        match source {
            TtsrSource::Text => self.match_text,
            TtsrSource::Thinking => self.match_thinking,
            TtsrSource::Prompt => self.match_prompt,
            TtsrSource::Tool => {
                self.match_all_tools
                    || self
                        .tool_filters
                        .iter()
                        .any(|f| f.matches(tool_name, paths))
            }
        }
    }
}

/// Where a rule matched.
struct Found {
    offset: usize,
    excerpt: String,
    /// See [`TtsrRuleInfo::prompt_only`].
    prompt_only: bool,
}

#[derive(Clone, Debug)]
struct CompiledRule {
    rule: Rule,
    regexes: Vec<Arc<Regex>>,
    /// Tried on the prompt only.
    prompt_regexes: Vec<Arc<Regex>>,
    scope: ParsedScope,
    globs: Vec<CompiledGlob>,
}

impl CompiledRule {
    fn effective_interrupt_mode(&self, global: InterruptMode) -> InterruptMode {
        self.rule.interrupt_mode.unwrap_or(global)
    }

    fn effective_repeat_mode(&self, global: RepeatMode) -> RepeatMode {
        self.rule.repeat_mode.unwrap_or(global)
    }

    fn interrupts(&self, source: TtsrSource, global: InterruptMode) -> bool {
        // Nothing streams yet when the prompt is checked.
        if source == TtsrSource::Prompt {
            return false;
        }
        match self.effective_interrupt_mode(global) {
            InterruptMode::Always => true,
            InterruptMode::Never => false,
            InterruptMode::ProseOnly => matches!(source, TtsrSource::Text | TtsrSource::Thinking),
            InterruptMode::ToolOnly => matches!(source, TtsrSource::Tool),
        }
    }

    fn matches_scope_and_globs(
        &self,
        source: TtsrSource,
        tool_name: &str,
        paths: &[String],
    ) -> bool {
        let watched = self.scope.matches_source(source, tool_name, paths)
            || (source == TtsrSource::Prompt && !self.prompt_regexes.is_empty());
        if !watched {
            return false;
        }
        if !self.globs.is_empty() {
            return paths
                .iter()
                .any(|p| self.globs.iter().any(|g| g.is_match(p)));
        }
        true
    }

    /// The earliest match for `source`; on the prompt a `condition` goes before a
    /// `promptCondition`.
    fn first_match(&self, source: TtsrSource, text: &str) -> Option<Found> {
        let earliest = |regexes: &[Arc<Regex>]| {
            regexes
                .iter()
                .filter_map(|re| re.find(text).map(|m| m.range()))
                .min_by_key(|range| range.start)
        };
        let on_prompt = source == TtsrSource::Prompt;
        let by_condition = (!on_prompt || self.scope.match_prompt)
            .then(|| earliest(&self.regexes))
            .flatten();
        let prompt_only = by_condition.is_none();
        let range =
            by_condition.or_else(|| on_prompt.then(|| earliest(&self.prompt_regexes)).flatten())?;
        Some(Found {
            offset: range.start,
            excerpt: bounded_excerpt(text, range),
            prompt_only,
        })
    }
}

/// One pass over the patterns that watch a stream, to leave out the rules that cannot match.
struct StreamSet {
    set: Arc<RegexSet>,
    /// The rule of each pattern in `set`.
    pattern_to_rule: Vec<usize>,
    /// Rules with the pattern `.*`, which is not in `set`.
    catch_all_rules: Vec<usize>,
}

impl StreamSet {
    /// `None` when the patterns are too large for one set.
    fn new(rules: &[CompiledRule]) -> Option<StreamSet> {
        // Pattern order matters: the set returns indices, not the expressions themselves.
        static SETS: MatcherCache<Vec<String>, RegexSet> = LazyLock::new(Mutex::default);
        let mut patterns = Vec::new();
        let mut pattern_to_rule = Vec::new();
        let mut catch_all_rules = Vec::new();
        for (idx, c) in rules.iter().enumerate() {
            if !c.scope.watches_stream() {
                continue;
            }
            for re in &c.regexes {
                if re.as_str() == ".*" {
                    catch_all_rules.push(idx);
                } else {
                    patterns.push(re.as_str().to_owned());
                    pattern_to_rule.push(idx);
                }
            }
        }
        let set = cached_matcher(&SETS, 16, patterns.as_slice(), || RegexSet::new(&patterns));
        Some(StreamSet {
            set: set.ok()?,
            pattern_to_rule,
            catch_all_rules,
        })
    }

    /// Which of the `rules` rules may match `text`; `None` when none does.
    fn candidates(&self, rules: usize, text: &str) -> Option<Vec<bool>> {
        if self.catch_all_rules.is_empty() && !self.set.is_match(text) {
            return None;
        }
        let mut mask = vec![false; rules];
        for pattern in &self.set.matches(text) {
            mask[self.pattern_to_rule[pattern]] = true;
        }
        for &rule in &self.catch_all_rules {
            mask[rule] = true;
        }
        Some(mask)
    }
}

struct CoreState {
    settings: Settings,
    rules: Vec<CompiledRule>,
    by_name: FxHashSet<String>,
    /// Compiled at the first check that uses it; `None` inside when it cannot be compiled.
    stream_set: OnceCell<Option<StreamSet>>,
    /// Cached per-source interrupting capability flags.
    has_interrupting_text: bool,
    has_interrupting_thinking: bool,
    has_interrupting_tool: bool,
    /// Rule name -> `turn_count` when last injected.
    injected: FxHashMap<String, u64>,
    /// Completed turns observed via [`TtsrManager::on_turn_end`].
    turn_count: u64,
    /// Deduplication of `stream_key -> {rule_name}` notifications within one attempt.
    notified_in_attempt: FxHashMap<String, FxHashSet<String>>,
    skill_resolver: Option<SkillResolver>,
}

impl CoreState {
    fn is_active(&self) -> bool {
        self.settings.enabled && !self.rules.is_empty()
    }

    fn rebuild_index(&mut self) {
        let global_im = self.settings.interrupt_mode;
        self.has_interrupting_text = self
            .rules
            .iter()
            .any(|c| c.scope.match_text && c.interrupts(TtsrSource::Text, global_im));
        self.has_interrupting_thinking = self
            .rules
            .iter()
            .any(|c| c.scope.match_thinking && c.interrupts(TtsrSource::Thinking, global_im));
        self.has_interrupting_tool = self.rules.iter().any(|c| {
            (c.scope.match_all_tools || !c.scope.tool_filters.is_empty())
                && c.interrupts(TtsrSource::Tool, global_im)
        });

        self.stream_set = OnceCell::new();
    }

    fn stream_set(&self) -> Option<&StreamSet> {
        self.stream_set
            .get_or_init(|| StreamSet::new(&self.rules))
            .as_ref()
    }

    fn insert_compiled_rule(&mut self, rule: Rule) -> (bool, Vec<String>) {
        let mut warnings = Vec::new();
        if !self.settings.enabled {
            return (false, warnings);
        }
        if rule.name.is_empty() || self.by_name.contains(&rule.name) {
            return (false, warnings);
        }
        if !rule.has_condition() {
            return (false, warnings);
        }

        let mut regexes = Vec::new();
        let mut glob_shorthand_filters = Vec::new();
        let mut has_glob_shorthand = false;

        for raw in rule.condition.iter().flatten() {
            let pat = raw.trim();
            if pat.is_empty() {
                continue;
            }
            if looks_like_file_glob(pat) {
                has_glob_shorthand = true;
                let compiled = CompiledGlob::compile(pat);
                for tool_lower in ["edit", "write"] {
                    glob_shorthand_filters.push(ToolScopeFilter {
                        tool_lower: tool_lower.into(),
                        glob: Some(compiled.clone()),
                    });
                }
            } else {
                match compile_regex(pat) {
                    Ok(re) => regexes.push(re),
                    Err(e) => warnings.push(invalid_regex(&rule.name, pat, &e)),
                }
            }
        }
        let mut prompt_regexes = Vec::new();
        for raw in rule.prompt_condition.iter().flatten() {
            let pat = raw.trim();
            if pat.is_empty() {
                continue;
            }
            match compile_regex(pat) {
                Ok(re) => prompt_regexes.push(re),
                Err(e) => warnings.push(invalid_regex(&rule.name, pat, &e)),
            }
        }

        if has_glob_shorthand
            && !regexes.iter().any(|r| r.as_str() == ".*")
            && let Ok(re) = compile_regex(".*")
        {
            regexes.push(re);
        }

        if regexes.is_empty() && prompt_regexes.is_empty() {
            return (false, warnings);
        }

        let mut scope = match rule.scope.as_ref().filter(|s| !s.is_empty()) {
            Some(tokens) => parse_scope(tokens, &rule.name, &mut warnings),
            None if has_glob_shorthand || regexes.is_empty() => ParsedScope::default(),
            None => ParsedScope::default_monitored(),
        };
        scope.tool_filters.extend(glob_shorthand_filters);

        if scope.is_empty() && prompt_regexes.is_empty() {
            warnings.push(format!(
                "ttsr: rule {:?} excluded because parsed scope matches no stream",
                rule.name
            ));
            return (false, warnings);
        }

        let globs = rule
            .globs
            .as_ref()
            .map(|gs| gs.iter().map(|g| CompiledGlob::compile(g)).collect())
            .unwrap_or_default();
        self.by_name.insert(rule.name.clone());
        self.rules.push(CompiledRule {
            rule,
            regexes,
            prompt_regexes,
            scope,
            globs,
        });
        (true, warnings)
    }
}

/// What one stream produced so far.
#[derive(Default)]
struct StreamBuffer {
    text: String,
    /// Length at which streamed tool arguments are checked again.
    next_check: usize,
}

impl StreamBuffer {
    /// Whether the arguments grew enough for another check, which decodes and matches all of
    /// them. Spacing the checks of long arguments by an eighth of their length keeps the total
    /// work linear; [`TtsrRunner::check_final`] still sees the complete arguments before the
    /// tool is dispatched.
    fn tool_check_due(&mut self) -> bool {
        let len = self.text.len();
        if len < self.next_check {
            return false;
        }
        if len > EAGER_TOOL_BYTES {
            self.next_check = len + len / 8;
        }
        true
    }
}

struct State {
    core: CoreState,
    /// Per-attempt incremental buffers keyed by `stream_key`.
    buffers: FxHashMap<String, StreamBuffer>,
}

struct Inner {
    active: AtomicBool,
    state: Mutex<State>,
}

/// Thread-safe Time-Traveling Stream Rules manager implementing [`TtsrRunner`].
#[derive(Clone)]
pub struct TtsrManager {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for TtsrManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.lock();
        f.debug_struct("TtsrManager")
            .field("enabled", &g.core.settings.enabled)
            .field("rules", &g.core.rules.len())
            .field("turn_count", &g.core.turn_count)
            .field("injected", &g.core.injected.len())
            .finish()
    }
}

impl Default for TtsrManager {
    fn default() -> TtsrManager {
        TtsrManager::new(Settings::default())
    }
}

impl TtsrManager {
    #[must_use]
    pub fn new(settings: Settings) -> TtsrManager {
        TtsrManager {
            inner: Arc::new(Inner {
                active: AtomicBool::new(false),
                state: Mutex::new(State {
                    core: CoreState {
                        settings: settings.normalized(),
                        rules: Vec::new(),
                        by_name: FxHashSet::default(),
                        stream_set: OnceCell::new(),
                        has_interrupting_text: false,
                        has_interrupting_thinking: false,
                        has_interrupting_tool: false,
                        injected: FxHashMap::default(),
                        turn_count: 0,
                        notified_in_attempt: FxHashMap::default(),
                        skill_resolver: None,
                    },
                    buffers: FxHashMap::default(),
                }),
            }),
        }
    }

    /// Installs the resolver turning a triggered rule's `skills` into guidance messages
    /// ([`TtsrRunner::skill_messages`]); `None` makes rules inject only their own content.
    pub fn set_skill_resolver(&self, f: Option<SkillResolver>) {
        self.lock().core.skill_resolver = f;
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .expect("no code panics while holding the ttsr manager lock")
    }

    fn sync_active(&self, core: &CoreState) {
        self.inner.active.store(core.is_active(), Ordering::Release);
    }

    /// Returns a snapshot of current runtime settings.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.lock().core.settings.clone()
    }

    /// Applies updated settings live on the next stream check. Preserves `injected` state when
    /// toggled off and back on.
    pub fn update_settings(&self, settings: Settings) {
        let mut g = self.lock();
        g.core.settings = settings.normalized();
        g.core.rebuild_index();
        self.sync_active(&g.core);
    }

    /// Registers one TTSR rule; returns `true` when accepted.
    pub fn add_rule(&self, rule: Rule) -> bool {
        let (accepted, warnings) = self.add_rule_with_warnings(rule);
        for w in warnings {
            warn!("{w}");
        }
        accepted
    }

    /// Registers one TTSR rule and returns `(accepted, warnings)`.
    pub fn add_rule_with_warnings(&self, rule: Rule) -> (bool, Vec<String>) {
        let mut g = self.lock();
        let (accepted, warnings) = g.core.insert_compiled_rule(rule);
        if accepted {
            g.core.rebuild_index();
            self.sync_active(&g.core);
        }
        (accepted, warnings)
    }

    /// Replaces registered rules atomically while preserving injection history for surviving rule
    /// names (matching OMP session prompt rebuild semantics).
    pub fn replace_rules(&self, rules: Vec<Rule>) -> Vec<String> {
        let mut all_warnings = Vec::new();
        let mut g = self.lock();
        let saved_injected = std::mem::take(&mut g.core.injected);
        g.core.rules.clear();
        g.core.by_name.clear();
        g.buffers.clear();
        g.core.notified_in_attempt.clear();

        for r in rules {
            let (_, ws) = g.core.insert_compiled_rule(r);
            all_warnings.extend(ws);
        }
        g.core.rebuild_index();
        if g.core.settings.enabled {
            let active = &g.core.by_name;
            g.core.injected = saved_injected
                .into_iter()
                .filter(|(name, _)| active.contains(name))
                .collect();
        } else {
            g.core.injected = saved_injected;
        }
        self.sync_active(&g.core);
        all_warnings
    }

    /// Returns all currently registered rules.
    #[must_use]
    pub fn rules(&self) -> Vec<Rule> {
        self.lock()
            .core
            .rules
            .iter()
            .map(|c| c.rule.clone())
            .collect()
    }

    /// Returns currently tracked injected rule names.
    #[must_use]
    pub fn injected_rules(&self) -> Vec<String> {
        let mut names: Vec<String> = self.lock().core.injected.keys().cloned().collect();
        names.sort();
        names
    }

    /// Current completed-turn counter.
    #[must_use]
    pub fn turn_count(&self) -> u64 {
        self.lock().core.turn_count
    }
}

impl TtsrRunner for TtsrManager {
    fn is_active(&self) -> bool {
        self.inner.active.load(Ordering::Acquire)
    }

    fn reset_attempt(&self) {
        let mut g = self.lock();
        g.buffers.clear();
        g.core.notified_in_attempt.clear();
    }

    fn check_delta(&self, delta: &str, ctx: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome> {
        if delta.is_empty() || !self.inner.active.load(Ordering::Acquire) {
            return None;
        }
        let mut g = self.lock();
        let State { core, buffers } = &mut *g;
        if !core.is_active() {
            return None;
        }

        // Zero-cost fast path: skip buffering completely when no interrupting rule monitors this
        // stream source / tool name.
        let any_interrupting = match ctx.source {
            TtsrSource::Text => core.has_interrupting_text,
            TtsrSource::Thinking => core.has_interrupting_thinking,
            TtsrSource::Prompt => false,
            TtsrSource::Tool => {
                core.has_interrupting_tool
                    && core.rules.iter().any(|c| {
                        c.scope.matches_tool_name_any_path(ctx.tool_name)
                            && c.interrupts(TtsrSource::Tool, core.settings.interrupt_mode)
                    })
            }
        };
        if !any_interrupting {
            return None;
        }

        let buf = if let Some(entry) = buffers.get_mut(ctx.stream_key) {
            entry
        } else {
            buffers.entry(ctx.stream_key.to_owned()).or_default()
        };
        buf.text.push_str(delta);

        match ctx.source {
            TtsrSource::Text | TtsrSource::Thinking | TtsrSource::Prompt => {
                evaluate_slice(core, &buf.text, ctx, &[], false)
            }
            TtsrSource::Tool => {
                if !buf.tool_check_due() {
                    return None;
                }
                let insp = inspect_tool_partial(ctx.tool_name, &buf.text);
                evaluate_tool_inspection(core, &insp, &buf.text, ctx, false)
            }
        }
    }

    fn check_final(&self, content: &str, ctx: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome> {
        if content.is_empty() || !self.inner.active.load(Ordering::Acquire) {
            return None;
        }
        let mut g = self.lock();
        g.buffers.remove(ctx.stream_key);
        if !g.core.is_active() {
            return None;
        }

        match ctx.source {
            TtsrSource::Text | TtsrSource::Thinking | TtsrSource::Prompt => {
                evaluate_slice(&mut g.core, content, ctx, &[], true)
            }
            TtsrSource::Tool => {
                let core = &mut g.core;
                let insp = inspect_tool_final(ctx.tool_name, content);
                let call = evaluate_tool_inspection(core, &insp, content, ctx, true);
                let Some((tool_name, args)) = deferred_call(ctx.tool_name, content) else {
                    return call;
                };
                let inner = TtsrCheckContext {
                    tool_name: &tool_name,
                    ..*ctx
                };
                let insp = inspect_tool_final(&tool_name, &args);
                let run = evaluate_tool_inspection(core, &insp, &args, &inner, true);
                let interrupt = [&call, &run].into_iter().flatten().any(|o| o.interrupt);
                let rules = [call, run].into_iter().flatten().flat_map(|o| o.rules);
                finalize_outcome(&core.settings, ctx.source, interrupt, rules.collect())
            }
        }
    }

    fn mark_injected(&self, rule_names: &[String], _is_interrupt_retry: bool) {
        let mut g = self.lock();
        let now = g.core.turn_count;
        for name in rule_names {
            if !name.is_empty() {
                g.core.injected.insert(name.clone(), now);
            }
        }
    }

    fn on_turn_end(&self) {
        let mut g = self.lock();
        g.core.turn_count = g.core.turn_count.saturating_add(1);
    }

    fn restore_injected(&self, rule_names: &[String]) {
        let mut g = self.lock();
        for name in rule_names {
            if !name.is_empty() {
                g.core.injected.insert(name.clone(), 0);
            }
        }
    }

    fn reset_session(&self) {
        let mut g = self.lock();
        g.core.injected.clear();
        g.core.turn_count = 0;
        g.buffers.clear();
        g.core.notified_in_attempt.clear();
    }

    fn render_message(&self, action: TtsrAction, rules: &[TtsrRuleInfo]) -> String {
        render_rules(action, rules)
    }

    fn skill_messages(&self, rules: &[TtsrRuleInfo], loaded: &[String]) -> Vec<Message> {
        // Cloned out so the resolver (which locks the skill registry) never runs under our lock.
        let Some(resolve) = self.lock().core.skill_resolver.clone() else {
            return Vec::new();
        };
        let mut seen: FxHashSet<&str> = loaded.iter().map(String::as_str).collect();
        let mut out = Vec::new();
        for rule in rules {
            for name in &rule.skills {
                if !seen.insert(name.strip_prefix("skill://").unwrap_or(name)) {
                    continue;
                }
                let msgs = resolve(name);
                if msgs.is_empty() {
                    warn!(
                        "ttsr: rule {:?} references unknown skill {:?}",
                        rule.name, name
                    );
                }
                out.extend(msgs);
            }
        }
        out
    }
}

fn invalid_regex(rule: &str, pattern: &str, err: &regex::Error) -> String {
    format!("ttsr: rule {rule:?} invalid regex {pattern:?}: {err}")
}

/// The tool an `ExecuteExtraTool` call runs and its arguments: a rule for a tool holds however
/// the model calls it. `None` for any other call and for one that names no tool.
fn deferred_call(tool_name: &str, args: &str) -> Option<(String, String)> {
    #[derive(serde::Deserialize)]
    struct Call {
        tool_name: String,
        #[serde(default)]
        params: serde_json::Value,
    }
    if !tool_name.eq_ignore_ascii_case(EXECUTE_EXTRA_TOOL_NAME) {
        return None;
    }
    let call: Call = serde_json::from_str(args).ok()?;
    let params = match call.params {
        serde_json::Value::Null => "{}".to_owned(),
        // Some models send the parameters as JSON text.
        serde_json::Value::String(text) => text,
        params => params.to_string(),
    };
    (!call.tool_name.is_empty()).then_some((call.tool_name, params))
}

fn is_eligible(c: &CompiledRule, core: &CoreState) -> bool {
    let Some(&last) = core.injected.get(&c.rule.name) else {
        return true;
    };
    match c.effective_repeat_mode(core.settings.repeat_mode) {
        RepeatMode::Once => false,
        RepeatMode::AfterGap => {
            core.turn_count.saturating_sub(last) >= core.settings.repeat_gap.max(1)
        }
        RepeatMode::Always => core.turn_count.saturating_sub(last) >= 1,
    }
}

fn source_label(source: TtsrSource) -> &'static str {
    match source {
        TtsrSource::Text => "text",
        TtsrSource::Thinking => "thinking",
        TtsrSource::Tool => "tool",
        TtsrSource::Prompt => "prompt",
    }
}

fn evaluate_tool_inspection(
    core: &mut CoreState,
    insp: &crate::inspector::ToolInspection,
    raw_fallback: &str,
    ctx: &TtsrCheckContext<'_>,
    is_final: bool,
) -> Option<TtsrMatchOutcome> {
    if !insp.entries.is_empty() {
        let mut all_rules = Vec::new();
        let mut any_int = false;
        for entry in &insp.entries {
            // Allow empty digests on finalized per-file entries (e.g., deletion-only patches)
            // so glob-shorthand rules matching `.*` still trigger on touched files, while
            // content regexes naturally stay silent on empty text.
            if entry.digest.is_empty() && !is_final {
                continue;
            }
            let sub_key = format!("{}#{}", ctx.stream_key, entry.path);
            let sub_ctx = TtsrCheckContext {
                stream_key: &sub_key,
                ..*ctx
            };
            if let Some(out) = evaluate_slice(
                core,
                &entry.digest,
                &sub_ctx,
                std::slice::from_ref(&entry.path),
                is_final,
            ) {
                any_int |= out.interrupt;
                all_rules.extend(out.rules);
            }
        }
        // When both per-file entries and a combined digest are present (e.g., `Bash` wrapping
        // `apply_patch`), also check `combined_digest` with empty paths so non-glob command rules
        // still fire without breaking per-file glob isolation.
        if let Some(digest) = &insp.combined_digest
            && !digest.is_empty()
            && let Some(out) = evaluate_slice(core, digest, ctx, &[], is_final)
        {
            any_int |= out.interrupt;
            all_rules.extend(out.rules);
        }
        finalize_outcome(&core.settings, ctx.source, any_int, all_rules)
    } else if let Some(digest) = &insp.combined_digest {
        if digest.is_empty() {
            return None;
        }
        evaluate_slice(core, digest, ctx, &insp.paths, is_final)
    } else {
        evaluate_slice(core, raw_fallback, ctx, &insp.paths, is_final)
    }
}

fn evaluate_slice(
    core: &mut CoreState,
    text: &str,
    ctx: &TtsrCheckContext<'_>,
    paths: &[String],
    is_final: bool,
) -> Option<TtsrMatchOutcome> {
    // Unicode word boundaries make a set slower than its single patterns on text that is not
    // ASCII, and the prompt is checked once per run: there each rule in scope is tried by itself.
    let candidate_mask = if ctx.source != TtsrSource::Prompt
        && text.is_ascii()
        && let Some(set) = core.stream_set()
    {
        Some(set.candidates(core.rules.len(), text)?)
    } else {
        None
    };

    let global_im = core.settings.interrupt_mode;
    let notified = core.notified_in_attempt.get(ctx.stream_key);
    let mut interrupting_hits: Vec<TtsrRuleInfo> = Vec::new();
    let mut deferred_hits: Vec<TtsrRuleInfo> = Vec::new();

    for (idx, c) in core.rules.iter().enumerate() {
        if candidate_mask.as_ref().is_some_and(|m| !m[idx]) {
            continue;
        }
        if !is_eligible(c, core) {
            continue;
        }
        if notified.is_some_and(|set| set.contains(c.rule.name.as_str())) {
            continue;
        }
        let interrupts = c.interrupts(ctx.source, global_im);
        if ctx.deferred_only && interrupts {
            continue;
        }
        if !is_final && !interrupts {
            continue;
        }
        if !c.matches_scope_and_globs(ctx.source, ctx.tool_name, paths) {
            continue;
        }
        if let Some(found) = c.first_match(ctx.source, text) {
            let info = to_rule_info(&c.rule, ctx, found);
            if interrupts {
                interrupting_hits.push(info);
            } else {
                deferred_hits.push(info);
            }
        }
    }

    if !is_final {
        if interrupting_hits.is_empty() {
            return None;
        }
        // An interrupting rule matched mid-stream: immediately sweep non-interrupting rules on
        // the same buffer so the interrupt payload names EVERY rule the discarded output violated.
        for (idx, c) in core.rules.iter().enumerate() {
            if candidate_mask.as_ref().is_some_and(|m| !m[idx]) {
                continue;
            }
            if !is_eligible(c, core) || c.interrupts(ctx.source, global_im) {
                continue;
            }
            if notified.is_some_and(|set| set.contains(c.rule.name.as_str())) {
                continue;
            }
            if !c.matches_scope_and_globs(ctx.source, ctx.tool_name, paths) {
                continue;
            }
            if let Some(found) = c.first_match(ctx.source, text) {
                deferred_hits.push(to_rule_info(&c.rule, ctx, found));
            }
        }
    }

    let any_interrupt = !interrupting_hits.is_empty();
    let mut combined = interrupting_hits;
    combined.extend(deferred_hits);
    if combined.is_empty() {
        return None;
    }

    let set = if let Some(s) = core.notified_in_attempt.get_mut(ctx.stream_key) {
        s
    } else {
        core.notified_in_attempt
            .entry(ctx.stream_key.to_owned())
            .or_default()
    };
    for r in &combined {
        set.insert(r.name.clone());
    }

    finalize_outcome(&core.settings, ctx.source, any_interrupt, combined)
}

fn to_rule_info(rule: &Rule, ctx: &TtsrCheckContext<'_>, found: Found) -> TtsrRuleInfo {
    TtsrRuleInfo {
        name: rule.name.clone(),
        path: rule.path.to_string_lossy().into_owned(),
        content: rule.content.clone(),
        source: source_label(ctx.source).to_owned(),
        tool_name: ctx.tool_name.to_owned(),
        excerpt: found.excerpt,
        offset: found.offset,
        prompt_only: found.prompt_only,
        is_builtin: rule.is_builtin(),
        skills: rule.skills.clone().unwrap_or_default(),
    }
}

fn finalize_outcome(
    settings: &Settings,
    source: TtsrSource,
    any_interrupt: bool,
    rules: Vec<TtsrRuleInfo>,
) -> Option<TtsrMatchOutcome> {
    if rules.is_empty() {
        return None;
    }
    let mut seen = FxHashSet::default();
    let mut deduped = Vec::with_capacity(rules.len());
    let mut names = Vec::with_capacity(rules.len());
    for r in rules {
        if seen.insert(r.name.clone()) {
            names.push(r.name.clone());
            deduped.push(r);
        }
    }
    let action = if any_interrupt {
        TtsrAction::Interrupt
    } else {
        match source {
            TtsrSource::Tool => TtsrAction::ToolReminder,
            TtsrSource::Prompt => TtsrAction::Prompt,
            TtsrSource::Text | TtsrSource::Thinking => TtsrAction::DeferProse,
        }
    };
    let rendered = render_rules(action, &deduped);
    Some(TtsrMatchOutcome {
        interrupt: any_interrupt,
        discard_context: settings.context_mode == ContextMode::Discard,
        rules: deduped,
        rendered,
        rule_names: names,
    })
}

fn parse_scope(tokens: &[String], rule_name: &str, warnings: &mut Vec<String>) -> ParsedScope {
    let mut out = ParsedScope::default();
    for raw in tokens {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        match lower.as_str() {
            "text" => out.match_text = true,
            "thinking" => out.match_thinking = true,
            "prompt" => out.match_prompt = true,
            "tool" | "toolcall" => out.match_all_tools = true,
            _ if lower.starts_with("tool:") => {
                let rest = &tok[5..];
                if let Some(open) = rest.find('(')
                    && rest.ends_with(')')
                    && open > 0
                {
                    let name = rest[..open].trim().to_ascii_lowercase();
                    let glob = rest[open + 1..rest.len() - 1].trim();
                    if !name.is_empty() && !glob.is_empty() {
                        out.tool_filters.push(ToolScopeFilter {
                            tool_lower: name,
                            glob: Some(CompiledGlob::compile(glob)),
                        });
                    } else {
                        warnings.push(format!(
                            "ttsr: rule {rule_name:?} ignoring malformed tool scope {tok:?}"
                        ));
                    }
                } else {
                    let name = rest.trim().to_ascii_lowercase();
                    if !name.is_empty() {
                        out.tool_filters.push(ToolScopeFilter {
                            tool_lower: name,
                            glob: None,
                        });
                    } else {
                        warnings.push(format!(
                            "ttsr: rule {rule_name:?} ignoring empty tool scope {tok:?}"
                        ));
                    }
                }
            }
            _ => warnings.push(format!(
                "ttsr: rule {rule_name:?} ignoring unknown scope token {tok:?}"
            )),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_text() -> TtsrCheckContext<'static> {
        TtsrCheckContext {
            source: TtsrSource::Text,
            stream_key: "text",
            tool_name: "",
            is_final: false,
            deferred_only: false,
        }
    }

    fn ctx_thinking() -> TtsrCheckContext<'static> {
        TtsrCheckContext {
            source: TtsrSource::Thinking,
            stream_key: "thinking",
            tool_name: "",
            is_final: true,
            deferred_only: false,
        }
    }

    fn ctx_tool(name: &'static str, final_: bool) -> TtsrCheckContext<'static> {
        TtsrCheckContext {
            source: TtsrSource::Tool,
            stream_key: "call_1",
            tool_name: name,
            is_final: final_,
            deferred_only: false,
        }
    }

    #[test]
    fn shared_matchers_follow_edits_without_sharing_session_state() {
        let first = TtsrManager::default();
        let second = TtsrManager::default();
        let a = Rule::ttsr("a", "^alpha$", "First run");
        let b = Rule::ttsr("b", "^beta$", "Second rule");
        first.replace_rules(vec![a.clone(), b.clone()]);
        let hit = first.check_final("alpha", &ctx_text()).expect("first run");
        first.mark_injected(&hit.rule_names, false);

        let mut changed = a;
        changed.content = "Other run".into();
        second.replace_rules(vec![changed, b.clone()]);
        let hit = second.check_final("alpha", &ctx_text()).expect("other run");
        assert_eq!(hit.rule_names, ["a"]);
        assert!(hit.rendered.contains("Other run"), "{}", hit.rendered);
        assert!(first.check_final("alpha", &ctx_text()).is_none());

        second.replace_rules(vec![b, Rule::ttsr("a", "^gamma$", "Edited")]);
        assert!(second.check_final("alpha", &ctx_text()).is_none());
        let hit = second
            .check_final("gamma", &ctx_text())
            .expect("new pattern");
        assert_eq!(hit.rule_names, ["a"]);
        let hit = second.check_final("beta", &ctx_text()).expect("moved rule");
        assert_eq!(hit.rule_names, ["b"]);
    }

    #[test]
    fn default_scope_matches_text_and_tool_not_thinking() {
        let mgr = TtsrManager::new(Settings::default());
        assert!(mgr.add_rule(Rule::ttsr("no-leak", r"\bBox::leak\b", "Use Arc.")));

        assert!(mgr.check_final("Box::leak(s)", &ctx_thinking()).is_none());
        let hit = mgr
            .check_delta("use Box::leak(s)", &ctx_text())
            .expect("matches text");
        assert!(hit.interrupt);
        assert_eq!(hit.rule_names, vec!["no-leak"]);
    }

    #[test]
    fn tool_scope_case_insensitive_and_multiedit_isolated() {
        let mgr = TtsrManager::new(Settings::default());
        let mut r = Rule::ttsr("no-any", r"\bas\s+any\b", "Avoid as any.");
        r.scope = Some(vec!["tool:edit(*.ts)".into(), "tool:write(*.ts)".into()]);
        assert!(mgr.add_rule(r));

        // Removing `as any` in old_string must NOT trigger.
        let remove =
            r#"{"file_path":"src/a.ts","old_string":"x as any","new_string":"x as unknown"}"#;
        assert!(mgr.check_final(remove, &ctx_tool("Edit", true)).is_none());

        // MultiEdit with `as any` only in sibling .md file must NOT trigger.
        let multi_md = r#"{"edits":[{"file_path":"README.md","new_string":"x as any"},{"file_path":"src/a.ts","new_string":"const y = 1;"}]}"#;
        assert!(
            mgr.check_final(multi_md, &ctx_tool("MultiEdit", true))
                .is_none()
        );

        // MultiEdit with `as any` in .ts file MUST trigger via `tool:edit(*.ts)` alias.
        let multi_ts = r#"{"edits":[{"file_path":"README.md","new_string":"ok"},{"file_path":"src/a.ts","new_string":"const y = x as any;"}]}"#;
        let hit = mgr
            .check_final(multi_ts, &ctx_tool("MultiEdit", true))
            .expect("matches MultiEdit .ts");
        assert!(hit.interrupt);
        assert_eq!(hit.rule_names, vec!["no-any"]);
    }

    /// Streams `args` in 16-byte deltas; returns the bytes sent when a rule interrupted.
    fn interrupted_at(mgr: &TtsrManager, args: &str) -> Option<usize> {
        mgr.reset_attempt();
        let mut sent = 0;
        args.as_bytes().chunks(16).find_map(|c| {
            sent += c.len();
            let delta = std::str::from_utf8(c).expect("ascii");
            mgr.check_delta(delta, &ctx_tool("Bash", false))
                .filter(|out| out.interrupt)
                .map(|_| sent)
        })
    }

    #[test]
    fn long_tool_arguments_interrupt_mid_stream_and_the_final_check_covers_the_rest() {
        let mgr = TtsrManager::new(Settings::default());
        assert!(mgr.add_rule(Rule::ttsr("no-rm", r"\brm -rf\b", "Do not delete.")));
        let args = |before: usize, after: usize| {
            let line = "echo step\n";
            let command = [&line.repeat(before), "rm -rf x\n", &line.repeat(after)].concat();
            serde_json::json!({ "command": command }).to_string()
        };

        // Short arguments: the delta completing the match interrupts.
        let short = args(20, 200);
        let end = short.find("rm -rf").unwrap() + "rm -rf ".len();
        let at = interrupted_at(&mgr, &short).expect("interrupts");
        assert!(at < end + 16, "interrupted at {at}, match ends at {end}");

        // Long arguments: within an eighth of what was streamed.
        let long = args(5_000, 5_000);
        let end = long.find("rm -rf").unwrap() + "rm -rf ".len();
        let at = interrupted_at(&mgr, &long).expect("interrupts");
        assert!(
            at <= end + end / 8 + 16,
            "interrupted at {at}, match ends at {end}"
        );

        // A match streamed after the last mid-stream check is caught before dispatch.
        let tail = args(5_000, 0);
        assert_eq!(interrupted_at(&mgr, &tail), None);
        let hit = mgr
            .check_final(&tail, &ctx_tool("Bash", true))
            .expect("the final check sees the whole command");
        assert!(hit.interrupt);
    }

    #[test]
    fn checks_of_long_tool_arguments_are_linear_in_total() {
        let mut buf = StreamBuffer::default();
        let mut checked = 0;
        for _ in 0..64 * 1024 {
            buf.text.push_str("0123456789abcdef");
            if buf.tool_check_due() {
                checked += buf.text.len();
            }
        }
        let len = buf.text.len();
        assert!(checked <= 10 * len, "checked {checked} bytes of {len}");
    }

    #[test]
    fn interrupt_sweep_includes_deferred_rules_on_same_buffer() {
        let mgr = TtsrManager::new(Settings::default());
        let r1 = Rule::ttsr("hard", "BAD_TOKEN", "Hard rule");
        let mut r2 = Rule::ttsr("soft", "BAD_TOKEN", "Soft rule");
        r2.interrupt_mode = Some(InterruptMode::Never);
        assert!(mgr.add_rule(r1));
        assert!(mgr.add_rule(r2));

        let hit = mgr
            .check_delta("emit BAD_TOKEN here", &ctx_text())
            .expect("hard interrupts");
        assert!(hit.interrupt);
        assert_eq!(hit.rule_names, vec!["hard", "soft"]);
        assert!(hit.rendered.contains("Hard rule"));
        assert!(hit.rendered.contains("Soft rule"));
    }

    #[test]
    fn interrupt_sweep_renders_skill_rule_as_reminder() {
        let mgr = TtsrManager::new(Settings::default());
        let r1 = Rule::ttsr("hard", "BAD_TOKEN", "Hard rule");
        let mut r2 = Rule::ttsr("skill-deploy", "BAD_TOKEN", "Follow the checklist.");
        r2.interrupt_mode = Some(InterruptMode::Never);
        r2.skills = Some(vec!["deploy".into()]);
        assert!(mgr.add_rule(r1));
        assert!(mgr.add_rule(r2));

        let hit = mgr
            .check_delta("emit BAD_TOKEN here", &ctx_text())
            .expect("hard interrupts");
        assert!(hit.interrupt);
        assert_eq!(hit.rule_names, vec!["hard", "skill-deploy"]);
        let entries = noruma_llm::ttsrmsg::ttsr_rule_entries(&Message::user_text(&hit.rendered));
        assert_eq!(entries.len(), 2);
        assert!(entries[0].1.starts_with("<system-interrupt "));
        assert!(
            entries[1]
                .1
                .starts_with("<system-reminder reason=\"rule_for_task\" ")
        );
        assert!(entries[1].1.contains("follow it from step 1 now"));
        assert!(!entries[1].1.contains("violat"));
    }

    #[test]
    fn repeat_modes_once_after_gap_and_always() {
        let mgr = TtsrManager::new(Settings {
            repeat_mode: RepeatMode::AfterGap,
            repeat_gap: 3,
            ..Settings::default()
        });
        let mut r_once = Rule::ttsr("r-once", "ONCE", "once");
        r_once.repeat_mode = Some(RepeatMode::Once);
        let r_gap = Rule::ttsr("r-gap", "GAP", "gap");
        let mut r_always = Rule::ttsr("r-always", "ALWAYS", "always");
        r_always.repeat_mode = Some(RepeatMode::Always);
        assert!(mgr.add_rule(r_once));
        assert!(mgr.add_rule(r_gap));
        assert!(mgr.add_rule(r_always));

        // Initial trigger at turn 0.
        assert!(mgr.check_delta("ONCE", &ctx_text()).is_some());
        mgr.mark_injected(&["r-once".into()], true);
        mgr.reset_attempt();
        assert!(mgr.check_delta("GAP", &ctx_text()).is_some());
        mgr.mark_injected(&["r-gap".into()], true);
        mgr.reset_attempt();
        assert!(mgr.check_delta("ALWAYS", &ctx_text()).is_some());
        mgr.mark_injected(&["r-always".into()], true);
        mgr.reset_attempt();

        // Same turn (retry): none eligible!
        assert!(mgr.check_delta("ONCE GAP ALWAYS", &ctx_text()).is_none());

        // After 1 completed turn: only `r-always` eligible.
        mgr.on_turn_end();
        mgr.reset_attempt();
        let hit = mgr
            .check_delta("ONCE GAP ALWAYS", &ctx_text())
            .expect("r-always eligible");
        assert_eq!(hit.rule_names, vec!["r-always"]);

        // After 2 more completed turns (total 3): `r-gap` becomes eligible, `r-once` never does.
        mgr.on_turn_end();
        mgr.on_turn_end();
        mgr.reset_attempt();
        let hit = mgr
            .check_delta("ONCE GAP", &ctx_text())
            .expect("r-gap eligible");
        assert_eq!(hit.rule_names, vec!["r-gap"]);
    }

    #[test]
    fn glob_shorthand_condition_rewrites_to_edit_write_scope() {
        let mgr = TtsrManager::new(Settings::default());
        assert!(mgr.add_rule(Rule::ttsr("rs-files", "*.rs", "Follow Rust idioms.")));
        assert!(mgr.check_delta("any plain text", &ctx_text()).is_none());
        let hit = mgr
            .check_final(
                r#"{"file_path":"src/lib.rs","content":"fn main() {}"}"#,
                &ctx_tool("Write", true),
            )
            .expect("glob shorthand matches Write on .rs");
        assert_eq!(hit.rule_names, vec!["rs-files"]);
    }

    #[test]
    fn edit_scope_aliases_apply_patch_and_astedit_and_bash_patch_checks_command() {
        let mgr = TtsrManager::new(Settings::default());
        let mut r = Rule::ttsr("no-leak", r"\bBox::leak\b", "Avoid Box::leak.");
        r.scope = Some(vec!["tool:edit(*.rs)".into()]);
        assert!(mgr.add_rule(r));

        let patch =
            "*** Begin Patch\n*** Update File: src/a.rs\n+let x = Box::leak(s);\n*** End Patch";
        let hit = mgr
            .check_final(
                &serde_json::json!({ "input": patch }).to_string(),
                &ctx_tool("apply_patch", true),
            )
            .expect("apply_patch matches tool:edit(*.rs)");
        assert_eq!(hit.rule_names, vec!["no-leak"]);

        mgr.reset_session();
        let ast_json = serde_json::json!({
            "ops": [{"pat": "old($X)", "out": "Box::leak($X)"}],
            "paths": ["src/a.rs"]
        })
        .to_string();
        let hit = mgr
            .check_final(&ast_json, &ctx_tool("AstEdit", true))
            .expect("AstEdit matches tool:edit(*.rs)");
        assert_eq!(hit.rule_names, vec!["no-leak"]);

        // Bash wrapping apply_patch still triggers non-glob `tool:bash` rules on the shell command.
        let bash_mgr = TtsrManager::new(Settings::default());
        let mut br = Rule::ttsr(
            "no-heredoc-eof",
            "apply_patch <<",
            "Use Edit tool directly.",
        );
        br.scope = Some(vec!["tool:bash".into()]);
        assert!(bash_mgr.add_rule(br));
        let cmd = format!("apply_patch <<'EOF'\n{patch}\nEOF");
        let hit = bash_mgr
            .check_final(
                &serde_json::json!({ "command": cmd }).to_string(),
                &ctx_tool("Bash", true),
            )
            .expect("Bash rule fires alongside apply_patch entries");
        assert_eq!(hit.rule_names, vec!["no-heredoc-eof"]);
    }

    #[test]
    fn skill_messages_resolve_once_and_skip_unknown() {
        let mgr = TtsrManager::new(Settings::default());
        let info = TtsrRuleInfo {
            name: "r".into(),
            skills: vec!["a".into(), "a".into(), "zz".into()],
            ..TtsrRuleInfo::default()
        };
        assert!(
            mgr.skill_messages(std::slice::from_ref(&info), &[])
                .is_empty()
        );
        mgr.set_skill_resolver(Some(Arc::new(|name: &str| {
            if name == "a" {
                vec![Message::user_text(format!("SKILL:{name}"))]
            } else {
                Vec::new()
            }
        })));
        let msgs = mgr.skill_messages(std::slice::from_ref(&info), &[]);
        assert_eq!(
            msgs.len(),
            1,
            "duplicate skill resolved twice or unknown kept"
        );
        assert_eq!(msgs[0].text(), "SKILL:a");
        assert!(mgr.skill_messages(&[info], &["a".into()]).is_empty());
    }

    #[test]
    fn prompt_scope_sees_the_prompt_alone_and_never_interrupts() {
        let mgr = TtsrManager::new(Settings::default());
        let mut r = Rule::ttsr("authz", r"(?i)\bidor\b", "Use two accounts.");
        r.scope = Some(vec!["prompt".into()]);
        r.interrupt_mode = Some(InterruptMode::Always);
        assert!(mgr.add_rule(r));
        let prompt = TtsrCheckContext {
            source: TtsrSource::Prompt,
            stream_key: "prompt",
            is_final: true,
            ..TtsrCheckContext::default()
        };

        assert!(mgr.check_delta("an IDOR", &ctx_text()).is_none());
        assert!(mgr.check_final("an IDOR", &ctx_thinking()).is_none());
        let hit = mgr
            .check_final("Test /orders for IDOR", &prompt)
            .expect("the prompt matches");
        assert!(!hit.interrupt);
        assert!(hit.rendered.contains("Use two accounts."));
        assert!(!hit.rendered.contains("rule_violation"), "{}", hit.rendered);
        mgr.mark_injected(&hit.rule_names, false);
        mgr.reset_attempt();
        assert!(mgr.check_final("Test IDOR again", &prompt).is_none());
    }

    #[test]
    fn prompt_conditions_are_tried_on_the_prompt_only() {
        let prompt = TtsrCheckContext {
            source: TtsrSource::Prompt,
            stream_key: "prompt",
            is_final: true,
            ..TtsrCheckContext::default()
        };
        let text = TtsrCheckContext {
            is_final: true,
            ..ctx_text()
        };
        let mut r = Rule::ttsr("sqli", r"(?i)\bunion select\b", "x");
        r.prompt_condition = Some(vec![r"(?i)\bdatabase\b".into()]);
        r.scope = Some(vec!["text".into()]);
        r.interrupt_mode = Some(InterruptMode::Never);
        let rule = |scope: &[&str], condition: Option<&str>| {
            let mgr = TtsrManager::new(Settings::default());
            let mut r = r.clone();
            r.scope = Some(scope.iter().map(|s| (*s).into()).collect());
            r.condition = condition.map(|c| vec![c.into()]);
            assert!(mgr.add_rule(r));
            move |text: &str, ctx: &TtsrCheckContext<'_>| {
                mgr.reset_attempt();
                let hit = mgr.check_final(text, ctx)?;
                Some((hit.rules[0].offset, hit.rules[0].prompt_only))
            }
        };
        let union = r"(?i)\bunion select\b";
        let both = "Test the database, then UNION SELECT";

        let check = rule(&["text"], Some(union));
        assert_eq!(check("The database answers", &text), None);
        assert_eq!(check(both, &text), Some((24, false)));
        assert_eq!(check(both, &prompt), Some((9, true)));
        assert_eq!(check("Try UNION SELECT", &prompt), None);

        // With `prompt` in the scope a condition counts there too, and more.
        let check = rule(&["text", "prompt"], Some(union));
        assert_eq!(check(both, &prompt), Some((24, false)));
        assert_eq!(check("Test the database", &prompt), Some((9, true)));

        // A file glob becomes `.*` for edits: it says nothing about a prompt.
        let check = rule(&[], Some("*.php"));
        assert_eq!(check("Test the login", &prompt), None);

        // Alone they make a rule that watches nothing but the prompt.
        let check = rule(&[], None);
        assert_eq!(check("Test the database", &prompt), Some((9, true)));
        assert_eq!(check("Test the database", &text), None);

        r.condition = None;
        r.prompt_condition = Some(vec!["(".into()]);
        let (accepted, warnings) = TtsrManager::new(Settings::default()).add_rule_with_warnings(r);
        assert!(!accepted);
        assert!(warnings[0].contains("invalid regex"), "{warnings:?}");
    }

    #[test]
    fn text_outside_ascii_matches_like_any_other() {
        let mgr = TtsrManager::new(Settings::default());
        let mut catch_all = Rule::ttsr("all", ".*", "x");
        catch_all.scope = Some(vec!["thinking".into()]);
        for r in [
            Rule::ttsr("leak", r"\bBox::leak\b", "x"),
            Rule::ttsr("late", r"\bunsafe\b", "x"),
            catch_all,
        ] {
            assert!(mgr.add_rule(r));
        }
        for text in ["dùng Box::leak — tệ", "use Box::leak"] {
            mgr.reset_attempt();
            let hit = mgr.check_delta(text, &ctx_text()).expect(text);
            assert_eq!(hit.rule_names, ["leak"], "{text}");
        }
        mgr.reset_attempt();
        assert!(mgr.check_delta("không có gì — ổn", &ctx_text()).is_none());
        // A rule added after the first check counts from the next one.
        assert!(mgr.add_rule(Rule::ttsr("new", r"\bnothing\b", "x")));
        mgr.reset_attempt();
        assert!(mgr.check_delta("nothing", &ctx_text()).is_some());
    }

    #[test]
    fn a_rule_for_a_tool_holds_when_the_call_is_wrapped() {
        let mgr = TtsrManager::new(Settings::default());
        let mut r = Rule::ttsr("no-flood", r"\bslowloris\b", "Do not flood.");
        r.scope = Some(vec!["tool:shell_send".into()]);
        r.repeat_mode = Some(RepeatMode::Always);
        assert!(mgr.add_rule(r));
        let wrapped = ctx_tool("ExecuteExtraTool", true);
        for (args, fires) in [
            (
                r#"{"params":{"text":"slowloris t"},"tool_name":"shell_send"}"#,
                true,
            ),
            (
                r#"{"tool_name":"shell_send","params":"{\"text\":\"slowloris t\"}"}"#,
                true,
            ),
            (
                r#"{"tool_name":"traffic_search","params":{"contains":"slowloris"}}"#,
                false,
            ),
            (r#"{"params":{"text":"slowloris t"}}"#, false),
            (r#"{"tool_name":"shell_send"}"#, false),
        ] {
            mgr.reset_attempt();
            let hit = mgr.check_final(args, &wrapped);
            assert_eq!(hit.is_some_and(|h| h.interrupt), fires, "{args}");
        }

        // A rule that watches every tool sees the wrapper too, and fires once.
        let mut r = Rule::ttsr("wrapper", r#""tool_name"\s*:\s*"wipe"|\bwipe-all\b"#, "No.");
        r.scope = Some(vec!["tool".into()]);
        assert!(mgr.add_rule(r));
        mgr.reset_attempt();
        let args = r#"{"tool_name":"wipe","params":{"what":"wipe-all"}}"#;
        let hit = mgr.check_final(args, &wrapped).expect("fires");
        assert!(hit.interrupt);
        assert_eq!(hit.rule_names, ["wrapper"]);
    }
}
