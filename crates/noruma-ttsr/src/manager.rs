//! Runtime [`TtsrManager`] implementing [`noruma_harness::TtsrRunner`]: regex compilation,
//! scope/glob filtering, incremental stream buffering, per-file tool isolation, repeat/cooldown
//! tracking, and live settings updates.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_harness::{
    TtsrAction, TtsrCheckContext, TtsrMatchOutcome, TtsrRuleInfo, TtsrRunner, TtsrSource,
};
use noruma_llm::types::Message;
use regex::Regex;
use tracing::warn;

use crate::glob::{looks_like_file_glob, match_file_glob};
use crate::inspector::{inspect_tool_final, inspect_tool_partial};
use crate::rule::{ContextMode, InterruptMode, RepeatMode, Rule, Settings};
use crate::template::{bounded_excerpt, render_rules};

/// Resolves a skill name referenced by a rule's `skills` frontmatter into the guidance messages
/// to inject; an empty vec means the skill is unknown. Called without the manager lock held.
pub type SkillResolver = Arc<dyn Fn(&str) -> Vec<Message> + Send + Sync>;

#[derive(Clone, Debug)]
struct ToolScopeFilter {
    tool_lower: String,
    glob: Option<String>,
}

impl ToolScopeFilter {
    fn matches_tool_name(&self, actual: &str) -> bool {
        let lower = actual.to_ascii_lowercase();
        self.tool_lower == lower
            || (self.tool_lower == "edit"
                && matches!(
                    lower.as_str(),
                    "multiedit" | "multi_edit" | "apply_patch" | "astedit"
                ))
    }

    fn matches(&self, actual_tool: &str, paths: &[String]) -> bool {
        if !self.matches_tool_name(actual_tool) {
            return false;
        }
        match &self.glob {
            Some(g) => paths.iter().any(|p| match_file_glob(g, p)),
            None => true,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ParsedScope {
    match_text: bool,
    match_thinking: bool,
    match_all_tools: bool,
    tool_filters: Vec<ToolScopeFilter>,
}

impl ParsedScope {
    fn default_monitored() -> ParsedScope {
        ParsedScope {
            match_text: true,
            match_thinking: false,
            match_all_tools: true,
            tool_filters: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        !self.match_text
            && !self.match_thinking
            && !self.match_all_tools
            && self.tool_filters.is_empty()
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

#[derive(Clone, Debug)]
struct CompiledRule {
    rule: Rule,
    regexes: Vec<Regex>,
    scope: ParsedScope,
    globs: Vec<String>,
}

impl CompiledRule {
    fn effective_interrupt_mode(&self, global: InterruptMode) -> InterruptMode {
        self.rule.interrupt_mode.unwrap_or(global)
    }

    fn effective_repeat_mode(&self, global: RepeatMode) -> RepeatMode {
        self.rule.repeat_mode.unwrap_or(global)
    }

    fn interrupts(&self, source: TtsrSource, global: InterruptMode) -> bool {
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
        if !self.scope.matches_source(source, tool_name, paths) {
            return false;
        }
        if !self.globs.is_empty() {
            return paths
                .iter()
                .any(|p| self.globs.iter().any(|g| match_file_glob(g, p)));
        }
        true
    }

    fn first_match_excerpt(&self, text: &str) -> Option<String> {
        for re in &self.regexes {
            if let Some(m) = re.find(text) {
                return Some(bounded_excerpt(text, m.start()..m.end()));
            }
        }
        None
    }
}

struct State {
    settings: Settings,
    rules: Vec<CompiledRule>,
    by_name: HashSet<String>,
    /// Rule name -> `turn_count` when last injected.
    injected: HashMap<String, u64>,
    /// Completed turns observed via [`TtsrManager::on_turn_end`].
    turn_count: u64,
    /// Per-attempt incremental buffers keyed by `stream_key`.
    buffers: HashMap<String, String>,
    /// Deduplication of `(stream_key, rule_name)` notifications within one attempt.
    notified_in_attempt: HashSet<(String, String)>,
    skill_resolver: Option<SkillResolver>,
}

/// Thread-safe Time-Traveling Stream Rules manager implementing [`TtsrRunner`].
#[derive(Clone)]
pub struct TtsrManager {
    inner: Arc<Mutex<State>>,
}

impl std::fmt::Debug for TtsrManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.lock();
        f.debug_struct("TtsrManager")
            .field("enabled", &g.settings.enabled)
            .field("rules", &g.rules.len())
            .field("turn_count", &g.turn_count)
            .field("injected", &g.injected.len())
            .finish()
    }
}

impl Default for TtsrManager {
    fn default() -> TtsrManager {
        TtsrManager::new(Settings::default())
    }
}

impl TtsrManager {
    pub fn new(settings: Settings) -> TtsrManager {
        TtsrManager {
            inner: Arc::new(Mutex::new(State {
                settings: settings.normalized(),
                rules: Vec::new(),
                by_name: HashSet::new(),
                injected: HashMap::new(),
                turn_count: 0,
                buffers: HashMap::new(),
                notified_in_attempt: HashSet::new(),
                skill_resolver: None,
            })),
        }
    }

    /// Installs the resolver turning a triggered rule's `skills` into guidance messages
    /// ([`TtsrRunner::skill_messages`]); `None` makes rules inject only their own content.
    pub fn set_skill_resolver(&self, f: Option<SkillResolver>) {
        self.lock().skill_resolver = f;
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner
            .lock()
            .expect("no code panics while holding the ttsr manager lock")
    }

    /// Returns a snapshot of current runtime settings.
    pub fn settings(&self) -> Settings {
        self.lock().settings.clone()
    }

    /// Applies updated settings live on the next stream check. Preserves `injected` state when
    /// toggled off and back on.
    pub fn update_settings(&self, settings: Settings) {
        self.lock().settings = settings.normalized();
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
        let mut warnings = Vec::new();
        let mut g = self.lock();
        if !g.settings.enabled {
            return (false, warnings);
        }
        if rule.name.is_empty() || g.by_name.contains(&rule.name) {
            return (false, warnings);
        }
        let Some(conds) = rule.condition.as_ref().filter(|c| !c.is_empty()) else {
            return (false, warnings);
        };

        let mut regexes = Vec::new();
        let mut glob_shorthand_filters = Vec::new();
        let mut has_glob_shorthand = false;

        for raw in conds {
            let pat = raw.trim();
            if pat.is_empty() {
                continue;
            }
            if looks_like_file_glob(pat) {
                has_glob_shorthand = true;
                for tool_lower in ["edit", "write"] {
                    glob_shorthand_filters.push(ToolScopeFilter {
                        tool_lower: tool_lower.into(),
                        glob: Some(pat.to_owned()),
                    });
                }
            } else {
                match Regex::new(pat) {
                    Ok(re) => regexes.push(re),
                    Err(e) => warnings.push(format!(
                        "ttsr: rule {:?} invalid regex {:?}: {e}",
                        rule.name, pat
                    )),
                }
            }
        }

        if has_glob_shorthand
            && !regexes.iter().any(|r| r.as_str() == ".*")
            && let Ok(re) = Regex::new(".*")
        {
            regexes.push(re);
        }

        if regexes.is_empty() {
            return (false, warnings);
        }

        let mut scope = match rule.scope.as_ref().filter(|s| !s.is_empty()) {
            Some(tokens) => parse_scope(tokens, &rule.name, &mut warnings),
            None if has_glob_shorthand => ParsedScope::default(),
            None => ParsedScope::default_monitored(),
        };
        scope.tool_filters.extend(glob_shorthand_filters);

        if scope.is_empty() {
            warnings.push(format!(
                "ttsr: rule {:?} excluded because parsed scope matches no stream",
                rule.name
            ));
            return (false, warnings);
        }

        let globs = rule.globs.clone().unwrap_or_default();
        g.by_name.insert(rule.name.clone());
        g.rules.push(CompiledRule {
            rule,
            regexes,
            scope,
            globs,
        });
        (true, warnings)
    }

    /// Replaces registered rules atomically while preserving injection history for surviving rule
    /// names (matching OMP session prompt rebuild semantics).
    pub fn replace_rules(&self, rules: Vec<Rule>) -> Vec<String> {
        let mut all_warnings = Vec::new();
        let saved_injected = {
            let mut g = self.lock();
            let prev = g.injected.clone();
            g.rules.clear();
            g.by_name.clear();
            g.buffers.clear();
            g.notified_in_attempt.clear();
            prev
        };
        for r in rules {
            let (_, ws) = self.add_rule_with_warnings(r);
            all_warnings.extend(ws);
        }
        let mut g = self.lock();
        if g.settings.enabled {
            let active = g.by_name.clone();
            g.injected = saved_injected
                .into_iter()
                .filter(|(name, _)| active.contains(name))
                .collect();
        } else {
            g.injected = saved_injected;
        }
        all_warnings
    }

    /// Returns all currently registered rules.
    pub fn rules(&self) -> Vec<Rule> {
        self.lock().rules.iter().map(|c| c.rule.clone()).collect()
    }

    /// Returns currently tracked injected rule names.
    pub fn injected_rules(&self) -> Vec<String> {
        let mut names: Vec<String> = self.lock().injected.keys().cloned().collect();
        names.sort();
        names
    }

    /// Current completed-turn counter.
    pub fn turn_count(&self) -> u64 {
        self.lock().turn_count
    }
}

impl TtsrRunner for TtsrManager {
    fn is_active(&self) -> bool {
        let g = self.lock();
        g.settings.enabled && !g.rules.is_empty()
    }

    fn reset_attempt(&self) {
        let mut g = self.lock();
        g.buffers.clear();
        g.notified_in_attempt.clear();
    }

    fn check_delta(&self, delta: &str, ctx: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome> {
        if delta.is_empty() {
            return None;
        }
        let mut g = self.lock();
        if !g.settings.enabled || g.rules.is_empty() {
            return None;
        }
        let global_im = g.settings.interrupt_mode;

        // Zero-cost fast path: skip buffering completely when no interrupting rule monitors this
        // stream source / tool name.
        let any_interrupting = match ctx.source {
            TtsrSource::Text => g
                .rules
                .iter()
                .any(|c| c.scope.match_text && c.interrupts(TtsrSource::Text, global_im)),
            TtsrSource::Thinking => g
                .rules
                .iter()
                .any(|c| c.scope.match_thinking && c.interrupts(TtsrSource::Thinking, global_im)),
            TtsrSource::Tool => g.rules.iter().any(|c| {
                c.scope.matches_tool_name_any_path(ctx.tool_name)
                    && c.interrupts(TtsrSource::Tool, global_im)
            }),
        };
        if !any_interrupting {
            return None;
        }

        let buf = {
            let entry = g.buffers.entry(ctx.stream_key.to_owned()).or_default();
            entry.push_str(delta);
            entry.clone()
        };

        match ctx.source {
            TtsrSource::Text | TtsrSource::Thinking => {
                evaluate_slice(&mut g, &buf, ctx, &[], false)
            }
            TtsrSource::Tool => {
                let insp = inspect_tool_partial(ctx.tool_name, &buf);
                evaluate_tool_inspection(&mut g, &insp, &buf, ctx, false)
            }
        }
    }

    fn check_final(&self, content: &str, ctx: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome> {
        if content.is_empty() {
            return None;
        }
        let mut g = self.lock();
        if !g.settings.enabled || g.rules.is_empty() {
            return None;
        }

        match ctx.source {
            TtsrSource::Text | TtsrSource::Thinking => {
                evaluate_slice(&mut g, content, ctx, &[], true)
            }
            TtsrSource::Tool => {
                let insp = inspect_tool_final(ctx.tool_name, content);
                evaluate_tool_inspection(&mut g, &insp, content, ctx, true)
            }
        }
    }

    fn mark_injected(&self, rule_names: &[String], _is_interrupt_retry: bool) {
        let mut g = self.lock();
        let now = g.turn_count;
        for name in rule_names {
            if !name.is_empty() {
                g.injected.insert(name.clone(), now);
            }
        }
    }

    fn on_turn_end(&self) {
        let mut g = self.lock();
        g.turn_count = g.turn_count.saturating_add(1);
    }

    fn restore_injected(&self, rule_names: &[String]) {
        let mut g = self.lock();
        for name in rule_names {
            if !name.is_empty() {
                g.injected.insert(name.clone(), 0);
            }
        }
    }

    fn reset_session(&self) {
        let mut g = self.lock();
        g.injected.clear();
        g.turn_count = 0;
        g.buffers.clear();
        g.notified_in_attempt.clear();
    }

    fn render_message(&self, action: TtsrAction, rules: &[TtsrRuleInfo]) -> String {
        render_rules(action, rules)
    }

    fn skill_messages(&self, rules: &[TtsrRuleInfo]) -> Vec<Message> {
        // Cloned out so the resolver (which locks the skill registry) never runs under our lock.
        let Some(resolve) = self.lock().skill_resolver.clone() else {
            return Vec::new();
        };
        let mut seen: HashSet<&str> = HashSet::new();
        let mut out = Vec::new();
        for rule in rules {
            for name in &rule.skills {
                if !seen.insert(name.as_str()) {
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

fn is_eligible(c: &CompiledRule, g: &State) -> bool {
    let Some(&last) = g.injected.get(&c.rule.name) else {
        return true;
    };
    match c.effective_repeat_mode(g.settings.repeat_mode) {
        RepeatMode::Once => false,
        RepeatMode::AfterGap => g.turn_count.saturating_sub(last) >= g.settings.repeat_gap.max(1),
        RepeatMode::Always => g.turn_count.saturating_sub(last) >= 1,
    }
}

fn source_label(source: TtsrSource) -> &'static str {
    match source {
        TtsrSource::Text => "text",
        TtsrSource::Thinking => "thinking",
        TtsrSource::Tool => "tool",
    }
}

fn evaluate_tool_inspection(
    g: &mut State,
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
                g,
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
            && let Some(out) = evaluate_slice(g, digest, ctx, &[], is_final)
        {
            any_int |= out.interrupt;
            all_rules.extend(out.rules);
        }
        finalize_outcome(&g.settings, ctx.source, any_int, all_rules)
    } else if let Some(digest) = &insp.combined_digest {
        if digest.is_empty() {
            return None;
        }
        evaluate_slice(g, digest, ctx, &insp.paths, is_final)
    } else {
        evaluate_slice(g, raw_fallback, ctx, &insp.paths, is_final)
    }
}

fn evaluate_slice(
    g: &mut State,
    text: &str,
    ctx: &TtsrCheckContext<'_>,
    paths: &[String],
    is_final: bool,
) -> Option<TtsrMatchOutcome> {
    let global_im = g.settings.interrupt_mode;
    let mut interrupting_hits: Vec<TtsrRuleInfo> = Vec::new();
    let mut deferred_hits: Vec<TtsrRuleInfo> = Vec::new();

    for c in &g.rules {
        if !is_eligible(c, g) {
            continue;
        }
        let pair = (ctx.stream_key.to_owned(), c.rule.name.clone());
        if g.notified_in_attempt.contains(&pair) {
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
        if let Some(excerpt) = c.first_match_excerpt(text) {
            let info = to_rule_info(&c.rule, ctx, excerpt);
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
        for c in &g.rules {
            if !is_eligible(c, g) || c.interrupts(ctx.source, global_im) {
                continue;
            }
            let pair = (ctx.stream_key.to_owned(), c.rule.name.clone());
            if g.notified_in_attempt.contains(&pair) {
                continue;
            }
            if !c.matches_scope_and_globs(ctx.source, ctx.tool_name, paths) {
                continue;
            }
            if let Some(excerpt) = c.first_match_excerpt(text) {
                deferred_hits.push(to_rule_info(&c.rule, ctx, excerpt));
            }
        }
    }

    let any_interrupt = !interrupting_hits.is_empty();
    let mut combined = interrupting_hits;
    combined.extend(deferred_hits);
    if combined.is_empty() {
        return None;
    }

    for r in &combined {
        g.notified_in_attempt
            .insert((ctx.stream_key.to_owned(), r.name.clone()));
    }

    finalize_outcome(&g.settings, ctx.source, any_interrupt, combined)
}

fn to_rule_info(rule: &Rule, ctx: &TtsrCheckContext<'_>, excerpt: String) -> TtsrRuleInfo {
    TtsrRuleInfo {
        name: rule.name.clone(),
        path: rule.path.to_string_lossy().into_owned(),
        content: rule.content.clone(),
        source: source_label(ctx.source).to_owned(),
        tool_name: ctx.tool_name.to_owned(),
        excerpt,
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
    let mut seen = HashSet::new();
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
    } else if source == TtsrSource::Tool {
        TtsrAction::ToolReminder
    } else {
        TtsrAction::DeferProse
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
                            glob: Some(glob.to_owned()),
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
        assert!(mgr.skill_messages(std::slice::from_ref(&info)).is_empty());
        mgr.set_skill_resolver(Some(Arc::new(|name: &str| {
            if name == "a" {
                vec![noruma_llm::types::user_text(format!("SKILL:{name}"))]
            } else {
                Vec::new()
            }
        })));
        let msgs = mgr.skill_messages(&[info]);
        assert_eq!(
            msgs.len(),
            1,
            "duplicate skill resolved twice or unknown kept"
        );
        assert_eq!(msgs[0].text(), "SKILL:a");
    }
}
