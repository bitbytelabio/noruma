//! Canonical rule types, provider precedence, and runtime TTSR settings.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// What to do with partial assistant output when a TTSR rule interrupts mid-stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ContextMode {
    /// Drop the partial assistant output before injecting `<system-interrupt>` and retrying.
    #[default]
    Discard,
    /// Keep the partial assistant output in history before appending `<system-interrupt>`.
    Keep,
}

/// When a matching TTSR rule interrupts mid-stream versus injecting a post-completion reminder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InterruptMode {
    /// Never interrupt mid-stream; deliver reminders after block/tool completion.
    Never,
    /// Interrupt only on assistant prose (`text`) and `thinking` streams.
    ProseOnly,
    /// Interrupt only on tool-call argument streams.
    ToolOnly,
    /// Interrupt on both prose/thinking and tool-call streams.
    #[default]
    Always,
}

/// How often a triggered TTSR rule may fire again within a session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RepeatMode {
    /// Trigger at most once per session.
    #[default]
    Once,
    /// Eligible again after `repeat_gap` completed turns.
    AfterGap,
    /// Per-rule frontmatter override only: eligible on every subsequent turn (exempt on its own
    /// retry/follow-up turn).
    Always,
}

/// Discovery provider precedence (higher numeric value wins on `rule.name` collision).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuleProviderKind {
    BuiltinDefaults = 1,
    Github = 30,
    Cline = 40,
    Windsurf = 50,
    Cursor = 51,
    Agents = 70,
    #[default]
    Native = 100,
}

/// Provenance metadata recorded for each discovered or explicitly constructed rule.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceMeta {
    pub provider: RuleProviderKind,
    /// `"project"`, `"user"`, `"builtin"`, or `"explicit"`.
    pub scope: String,
    pub path: PathBuf,
}

/// Canonical rule capability mirroring OMP's `Rule` interface.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rule {
    pub name: String,
    pub path: PathBuf,
    pub content: String,
    /// Explicit frontmatter `enabled` flag (`Some(false)` excluded before name-based dedup).
    pub enabled: Option<bool>,
    pub globs: Option<Vec<String>>,
    pub always_apply: Option<bool>,
    pub description: Option<String>,
    pub condition: Option<Vec<String>>,
    /// Patterns tried on the prompt only, next to `condition`: wording that says what a run is
    /// about, but occurs in passing in what an agent writes. They put `prompt` in the scope.
    pub prompt_condition: Option<Vec<String>>,
    /// Parsed for compatibility; not executed by the pure-Rust regex engine in v1.
    pub ast_condition: Option<Vec<String>>,
    /// Parsed for compatibility; not executed by the pure-Rust regex engine in v1.
    pub question: Option<String>,
    pub scope: Option<Vec<String>>,
    pub agents: Option<Vec<String>>,
    pub interrupt_mode: Option<InterruptMode>,
    pub repeat_mode: Option<RepeatMode>,
    /// Skills (by name) loaded alongside this rule's content each time it triggers as a TTSR rule
    /// (works for manual-only skills). Ignored for alwaysApply/rulebook rules.
    pub skills: Option<Vec<String>>,
    pub source: SourceMeta,
}

impl Rule {
    /// Convenience constructor for programmatic TTSR rules.
    pub fn ttsr(
        name: impl Into<String>,
        condition: impl Into<String>,
        content: impl Into<String>,
    ) -> Rule {
        Rule {
            name: name.into(),
            condition: Some(vec![condition.into()]),
            content: content.into(),
            source: SourceMeta {
                provider: RuleProviderKind::Native,
                scope: "explicit".into(),
                path: PathBuf::new(),
            },
            ..Rule::default()
        }
    }

    /// Whether the rule is matched against streams or the prompt (a TTSR rule).
    pub fn has_condition(&self) -> bool {
        [&self.condition, &self.prompt_condition]
            .into_iter()
            .flatten()
            .any(|patterns| !patterns.is_empty())
    }

    pub fn is_builtin(&self) -> bool {
        self.source.provider == RuleProviderKind::BuiltinDefaults
    }
}

/// Runtime settings controlling TTSR evaluation and rule bucketing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub enabled: bool,
    pub context_mode: ContextMode,
    pub interrupt_mode: InterruptMode,
    pub repeat_mode: RepeatMode,
    pub repeat_gap: u64,
    pub builtin_rules: bool,
    pub disabled_rules: Vec<String>,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            enabled: true,
            context_mode: ContextMode::Discard,
            interrupt_mode: InterruptMode::Always,
            repeat_mode: RepeatMode::Once,
            repeat_gap: 10,
            builtin_rules: true,
            disabled_rules: Vec::new(),
        }
    }
}

impl Settings {
    /// Clamps global settings to valid invariants (`RepeatMode::Always` is rule-level only).
    pub fn normalized(mut self) -> Settings {
        if self.repeat_mode == RepeatMode::Always {
            self.repeat_mode = RepeatMode::Once;
        }
        if self.repeat_gap == 0 {
            self.repeat_gap = 1;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_demotes_global_always_and_floors_gap() {
        let s = Settings {
            repeat_mode: RepeatMode::Always,
            repeat_gap: 0,
            ..Settings::default()
        }
        .normalized();
        assert_eq!(s.repeat_mode, RepeatMode::Once);
        assert_eq!(s.repeat_gap, 1);

        let gap = Settings {
            repeat_mode: RepeatMode::AfterGap,
            repeat_gap: 5,
            ..Settings::default()
        };
        assert_eq!(gap.clone().normalized(), gap);
        assert_eq!(Settings::default().normalized(), Settings::default());
    }

    #[test]
    fn settings_default_values() {
        let s = Settings::default();
        assert!(s.enabled);
        assert_eq!(s.context_mode, ContextMode::Discard);
        assert_eq!(s.interrupt_mode, InterruptMode::Always);
        assert_eq!(s.repeat_mode, RepeatMode::Once);
        assert_eq!(s.repeat_gap, 10);
        assert!(s.builtin_rules);
        assert!(s.disabled_rules.is_empty());
    }

    #[test]
    fn settings_deserialize_partial_uses_defaults() {
        let s: Settings = serde_json::from_str(r#"{"repeat_gap":3}"#).unwrap();
        assert_eq!(
            s,
            Settings {
                repeat_gap: 3,
                ..Settings::default()
            }
        );
        let s: Settings = serde_json::from_str(
            r#"{"interrupt_mode":"prose-only","repeat_mode":"after-gap","context_mode":"keep"}"#,
        )
        .unwrap();
        assert_eq!(s.interrupt_mode, InterruptMode::ProseOnly);
        assert_eq!(s.repeat_mode, RepeatMode::AfterGap);
        assert_eq!(s.context_mode, ContextMode::Keep);
        assert!(serde_json::from_str::<Settings>(r#"{"interrupt_mode":"ProseOnly"}"#).is_err());
    }

    #[test]
    fn provider_precedence_ordering() {
        use RuleProviderKind::*;
        let order = [
            Native,
            Agents,
            Cursor,
            Windsurf,
            Cline,
            Github,
            BuiltinDefaults,
        ];
        assert!(order.windows(2).all(|w| w[0] > w[1]));
        assert_eq!(RuleProviderKind::default(), Native);
        assert_eq!(Native as i32, 100);
    }

    #[test]
    fn rule_ttsr_constructor_shape() {
        let mut r = Rule::ttsr("n", "c", "body");
        assert_eq!(r.name, "n");
        assert_eq!(r.condition, Some(vec!["c".to_owned()]));
        assert_eq!(r.content, "body");
        assert_eq!(r.source.provider, RuleProviderKind::Native);
        assert_eq!(r.source.scope, "explicit");
        assert_eq!(r.path, PathBuf::new());
        assert_eq!(r.enabled, None);
        assert!(!r.is_builtin());
        r.source.provider = RuleProviderKind::BuiltinDefaults;
        assert!(r.is_builtin());
    }
}
