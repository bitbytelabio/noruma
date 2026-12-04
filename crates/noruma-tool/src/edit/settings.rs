//! Edit-tool configuration in omp's `edit:` settings shape.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Which edit tool the model gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditMode {
    /// Line-anchored `[PATH#TAG]` patches (omp hashline).
    #[default]
    Hashline,
    /// `old_string` → `new_string` replacement (Edit + MultiEdit).
    Replace,
    /// Codex `*** Begin Patch` envelopes.
    ApplyPatch,
}

/// Syntax auto-repair after an edit breaks a file that parsed before it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AutoRepairSettings {
    pub enabled: bool,
    /// Key into the host's model table for the repair model; empty uses the session provider.
    pub model: String,
}

impl Default for AutoRepairSettings {
    fn default() -> Self {
        AutoRepairSettings {
            enabled: true,
            model: String::new(),
        }
    }
}

/// Edit tool variant and behavior.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EditSettings {
    /// Mode for models no `model_variants` key matches.
    pub mode: EditMode,
    /// Case-insensitive substrings of the model selector mapped to a mode; the longest match wins.
    pub model_variants: BTreeMap<String, EditMode>,
    /// Tolerate whitespace/typography differences when locating replace and patch context.
    pub fuzzy_match: bool,
    /// Minimum character similarity (0-1) for the last-resort fuzzy window match.
    pub fuzzy_threshold: f64,
    /// Hashline: reject anchors on lines the model has not been shown.
    pub enforce_seen_lines: bool,
    pub auto_repair: AutoRepairSettings,
    /// Fallback model selector when the session has no explicit model key (set for subagents).
    #[serde(skip)]
    pub selector: String,
}

impl Default for EditSettings {
    fn default() -> Self {
        EditSettings {
            mode: EditMode::Hashline,
            model_variants: BTreeMap::from([
                ("claude".to_owned(), EditMode::Replace),
                ("codex".to_owned(), EditMode::ApplyPatch),
            ]),
            fuzzy_match: true,
            fuzzy_threshold: 0.95,
            enforce_seen_lines: true,
            auto_repair: AutoRepairSettings::default(),
            selector: String::new(),
        }
    }
}

impl EditSettings {
    /// Mode for `selector`: the longest `model_variants` key contained in it (ties go to the
    /// lexicographically first key), else [`EditSettings::mode`].
    pub fn resolve(&self, selector: &str) -> EditMode {
        let sel = selector.to_lowercase();
        let mut best: Option<(usize, EditMode)> = None;
        // BTreeMap iterates keys in order, so a strict `>` keeps the first of equal lengths.
        for (k, mode) in &self.model_variants {
            let key = k.to_lowercase();
            if key.is_empty() || !sel.contains(&key) {
                continue;
            }
            if best.is_none_or(|(len, _)| key.len() > len) {
                best = Some((key.len(), *mode));
            }
        }
        best.map_or(self.mode, |(_, m)| m)
    }

    /// [`EditSettings::fuzzy_threshold`] clamped to `[0, 1]`.
    pub fn threshold(&self) -> f64 {
        self.fuzzy_threshold.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_yaml_resolves_per_model() {
        let s: EditSettings = serde_norway::from_str(
            "modelVariants:\n  claude: replace\n  codex: apply_patch\nautoRepair:\n  enabled: true\n",
        )
        .expect("valid settings YAML");
        assert!(s.auto_repair.enabled);
        assert!(s.fuzzy_match);
        assert_eq!(s.resolve("anthropic/claude-opus-4-5"), EditMode::Replace);
        assert_eq!(s.resolve("openai-codex/gpt-5.6"), EditMode::ApplyPatch);
        assert_eq!(s.resolve("gpt-5-codex"), EditMode::ApplyPatch);
        assert_eq!(s.resolve("deepseek/deepseek-v4"), EditMode::Hashline);
        assert_eq!(s.resolve(""), EditMode::Hashline);
    }

    #[test]
    fn longest_key_wins() {
        let mut s = EditSettings::default();
        s.model_variants
            .insert("claude-codex".into(), EditMode::Hashline);
        assert_eq!(s.resolve("CLAUDE-CODEX-1"), EditMode::Hashline);
        assert_eq!(s.resolve("Claude-3"), EditMode::Replace);
    }
}
