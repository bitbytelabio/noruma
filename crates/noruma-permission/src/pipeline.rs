//! Tool-call permission evaluation pipeline: allow/deny/ask decisions, permission modes,
//! allow/deny rule lists with deny priority, and interactive approval callback.

use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, LazyLock};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::value::RawValue;

use crate::gate::{self, Call, Grants, Outcome};
use crate::rules;

/// Raw JSON payload alias (`Box<RawValue>`).
pub type RawJson = Box<RawValue>;

static EMPTY_RAW: LazyLock<RawJson> =
    LazyLock::new(|| RawValue::from_string("{}".to_owned()).expect("static JSON is valid"));

fn de_null_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Permission verdict returned by a tool or approval callback.
///
/// Defaults to [`Behavior::Deny`] (fail-closed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Behavior {
    /// Permit the tool call.
    Allow,
    /// Block the tool call.
    #[default]
    Deny,
    /// Require interactive confirmation.
    Ask,
}

impl Behavior {
    /// Wire/display string for this behavior.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Deny => "deny",
            Self::Ask => "ask",
        }
    }
}

impl fmt::Display for Behavior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing an unknown [`PermissionMode`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown permission mode {0:?}")]
pub struct ParsePermissionModeError(pub String);

/// Session permission mode controlling which tools auto-approve or prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum PermissionMode {
    /// Ask for non-read-only tools unless a rule allows.
    #[default]
    Default,
    /// Auto-allow file edits and writes.
    #[serde(alias = "accept_edits")]
    AcceptEdits,
    /// Allow everything except deny rules.
    #[serde(alias = "bypass_permissions")]
    BypassPermissions,
    /// Read-only tools only.
    Plan,
    /// Never prompt; rules and read-only only.
    #[serde(alias = "dont_ask")]
    DontAsk,
    /// Like `DontAsk`, but a tool's own allow verdict counts.
    Auto,
}

impl PermissionMode {
    /// Canonical camelCase identifier matching host/CLI configuration.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::AcceptEdits => "acceptEdits",
            Self::BypassPermissions => "bypassPermissions",
            Self::Plan => "plan",
            Self::DontAsk => "dontAsk",
            Self::Auto => "auto",
        }
    }

    /// Parses a mode string, treating empty or unknown values as [`PermissionMode::Default`].
    #[must_use]
    pub fn from_str_lossy(s: &str) -> Self {
        s.parse().unwrap_or_default()
    }
}

impl fmt::Display for PermissionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PermissionMode {
    type Err = ParsePermissionModeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "" | "default" => Ok(Self::Default),
            "acceptEdits" | "accept_edits" => Ok(Self::AcceptEdits),
            "bypassPermissions" | "bypass_permissions" => Ok(Self::BypassPermissions),
            "plan" => Ok(Self::Plan),
            "dontAsk" | "dont_ask" => Ok(Self::DontAsk),
            "auto" => Ok(Self::Auto),
            other => Err(ParsePermissionModeError(other.to_owned())),
        }
    }
}

/// A persistence suggestion ("always allow this") surfaced to the host.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Update {
    #[serde(alias = "Type")]
    pub r#type: String,
    #[serde(alias = "Rule")]
    pub rule: String,
}

/// Outcome of a permission check.
///
/// Serializes as `snake_case` and accepts legacy Go `PascalCase` field aliases on deserialize.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Decision {
    #[serde(alias = "Behavior")]
    pub behavior: Behavior,
    /// Optional rewritten input (e.g. a stripped flag).
    #[serde(alias = "UpdatedInput", skip_serializing_if = "Option::is_none")]
    pub updated_input: Option<RawJson>,
    /// Reason shown to the model on deny and to the user on ask.
    #[serde(alias = "Message", deserialize_with = "de_null_default")]
    pub message: String,
    /// Optional "always allow" suggestions.
    #[serde(
        alias = "Suggestions",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "de_null_default"
    )]
    pub suggestions: Vec<Update>,
}

impl Decision {
    /// Returns an [`Behavior::Allow`] decision.
    #[must_use]
    pub fn allow() -> Self {
        Self {
            behavior: Behavior::Allow,
            ..Self::default()
        }
    }

    /// Returns a [`Behavior::Deny`] decision with `message`.
    #[must_use]
    pub fn deny(message: impl Into<String>) -> Self {
        Self {
            behavior: Behavior::Deny,
            message: message.into(),
            ..Self::default()
        }
    }

    /// Returns an [`Behavior::Ask`] decision with prompt `message`.
    #[must_use]
    pub fn ask(message: impl Into<String>) -> Self {
        Self {
            behavior: Behavior::Ask,
            message: message.into(),
            ..Self::default()
        }
    }

    /// Returns `true` when this decision allows execution.
    #[must_use]
    pub const fn is_allow(&self) -> bool {
        matches!(self.behavior, Behavior::Allow)
    }

    /// Returns `true` when this decision denies execution.
    #[must_use]
    pub const fn is_deny(&self) -> bool {
        matches!(self.behavior, Behavior::Deny)
    }

    /// Returns `true` when this decision requires interactive confirmation.
    #[must_use]
    pub const fn is_ask(&self) -> bool {
        matches!(self.behavior, Behavior::Ask)
    }
}

impl PartialEq for Decision {
    fn eq(&self, other: &Self) -> bool {
        self.behavior == other.behavior
            && self.updated_input.as_deref().map(RawValue::get)
                == other.updated_input.as_deref().map(RawValue::get)
            && self.message == other.message
            && self.suggestions == other.suggestions
    }
}

impl Eq for Decision {}

/// Context passed to a tool's `check_permissions` and the interactive callback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Context {
    pub mode: PermissionMode,
    pub working_dir: String,
    pub allowed: Vec<String>,
    pub disallowed: Vec<String>,
}

/// Interactive approval callback, consulted only at the ask stage.
pub type CanUseTool = Arc<dyn Fn(&str, &RawValue, &Context) -> Decision + Send + Sync>;

/// Input to [`evaluate`].
#[derive(Clone, Default)]
pub struct Request {
    pub tool_name: String,
    pub input: Option<RawJson>,
    pub is_read_only: bool,
    /// Tool's own permission verdict (`None` acts like [`Behavior::Ask`]).
    pub tool_decision: Option<Decision>,
    pub ctx: Context,
    pub ask: Option<CanUseTool>,
}

/// Four-stage permission evaluation pipeline. Explicit deny rules win over every mode.
///
/// `gate` decides, and proves the order; this function matches the rules for it.
#[must_use]
pub fn evaluate(req: &Request) -> Decision {
    let name = req.tool_name.as_str();
    let input = req.input.as_deref();
    let wd = req.ctx.working_dir.as_str();
    // Denying `Edit` (or `Edit(pattern)`) covers every edit variant, so a model switch or AstEdit
    // cannot bypass it.
    let deny_alias = matches!(name, "MultiEdit" | "apply_patch" | "AstEdit").then_some("Edit");
    let call = Call {
        mode: req.ctx.mode,
        read_only: req.is_read_only,
        denied: rules::matches_any_deny(&req.ctx.disallowed, name, deny_alias, input, wd),
        tool: req.tool_decision.as_ref().map(|d| d.behavior),
    };
    let outcome = gate::before_rules(call).unwrap_or_else(|| {
        let allow_alias = matches!(name, "MultiEdit" | "apply_patch").then_some("Edit");
        let grants = Grants {
            allowed: rules::matches_any_allow(&req.ctx.allowed, name, allow_alias, input, wd),
            edits: matches!(
                name,
                "Write" | "Edit" | "MultiEdit" | "apply_patch" | "AstEdit" | "NotebookEdit"
            ),
            can_ask: req.ask.is_some(),
        };
        gate::after_rules(call, grants)
    });
    match (outcome, &req.tool_decision, &req.ask) {
        (Outcome::Allow, _, _) => Decision::allow(),
        (Outcome::AllowByTool | Outcome::DenyByTool, Some(d), _) => d.clone(),
        (Outcome::Ask, _, Some(ask)) => {
            let raw: &RawValue = input.unwrap_or(EMPTY_RAW.as_ref());
            ask(name, raw, &req.ctx)
        }
        (Outcome::DenyByRule, _, _) => {
            Decision::deny(format!("denied: tool '{name}' is disallowed by policy"))
        }
        (Outcome::DenyPlanMode, _, _) => {
            Decision::deny("denied: plan mode permits read-only tools only")
        }
        (Outcome::DenyDontAsk, _, _) => Decision::deny(format!(
            "denied: '{name}' requires approval but mode is dontAsk"
        )),
        (Outcome::DenyAuto, _, _) => Decision::deny(format!(
            "denied: '{name}' not permitted by rules in auto mode"
        )),
        // The gate asks only when there is a handler, and cites a tool verdict only when there
        // is one.
        (Outcome::DenyNoHandler | Outcome::Ask, _, _)
        | (Outcome::AllowByTool | Outcome::DenyByTool, None, _) => Decision::deny(format!(
            "denied: no approval handler configured for '{name}'"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn req(tool: &str, read_only: bool, mode: PermissionMode) -> Request {
        Request {
            tool_name: tool.to_owned(),
            is_read_only: read_only,
            ctx: Context {
                mode,
                ..Context::default()
            },
            ..Request::default()
        }
    }

    fn flag_callback(flag: &Arc<AtomicBool>, reply: Decision) -> CanUseTool {
        let flag = Arc::clone(flag);
        Arc::new(move |_: &str, _: &RawValue, _: &Context| {
            flag.store(true, Ordering::SeqCst);
            reply.clone()
        })
    }

    fn rules(rs: &[&str]) -> Vec<String> {
        rs.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn tool_hard_deny_preserves_its_message_and_beats_bypass() {
        let mut r = req("Bash", false, PermissionMode::BypassPermissions);
        r.tool_decision = Some(Decision::deny("nope"));
        assert_eq!(evaluate(&r), Decision::deny("nope"));
    }

    #[test]
    fn disallowed_message_is_policy_text() {
        let mut r = req("Bash", false, PermissionMode::Default);
        r.ctx.disallowed = rules(&["Bash"]);
        assert_eq!(
            evaluate(&r),
            Decision::deny("denied: tool 'Bash' is disallowed by policy")
        );
        let mut r = req("Anything", true, PermissionMode::BypassPermissions);
        r.ctx.disallowed = rules(&["*"]);
        assert_eq!(evaluate(&r).behavior, Behavior::Deny);
    }

    #[test]
    fn match_rule_forms() {
        let git_status =
            RawValue::from_string(r#"{"command":"git status"}"#.to_owned()).expect("valid json");
        let rm_cmd =
            RawValue::from_string(r#"{"command":"rm -rf /tmp/x"}"#.to_owned()).expect("valid json");
        assert!(rules::matches_any_allow(
            &rules(&[" Bash "]),
            "Bash",
            None,
            None,
            ""
        ));
        assert!(rules::matches_any_allow(
            &rules(&["Bash(git:*)"]),
            "Bash",
            None,
            Some(&git_status),
            ""
        ));
        assert!(!rules::matches_any_allow(
            &rules(&["Bash(git:*)"]),
            "Bash",
            None,
            Some(&rm_cmd),
            ""
        ));
        assert!(!rules::matches_any_allow(
            &rules(&["Bash(git:*)"]),
            "Bash",
            None,
            None,
            ""
        ));
        assert!(!rules::matches_any_allow(
            &rules(&["(Bash)"]),
            "Bash",
            None,
            Some(&git_status),
            ""
        ));
        assert!(!rules::matches_any_allow(
            &rules(&["BashOutput"]),
            "Bash",
            None,
            Some(&git_status),
            ""
        ));
        assert!(!rules::matches_any_allow(
            &rules(&["Bash(x"]),
            "Bash",
            None,
            Some(&git_status),
            ""
        ));
        assert!(!rules::matches_any_allow(&[], "Bash", None, None, ""));
    }

    #[test]
    fn denying_edit_denies_every_edit_variant() {
        for t in ["Edit", "MultiEdit", "apply_patch", "AstEdit"] {
            let mut r = req(t, false, PermissionMode::BypassPermissions);
            r.ctx.disallowed = rules(&["Edit"]);
            assert_eq!(
                evaluate(&r),
                Decision::deny(format!("denied: tool '{t}' is disallowed by policy")),
                "{t}"
            );
        }
        let mut r = req("Edit", false, PermissionMode::BypassPermissions);
        r.ctx.disallowed = rules(&["MultiEdit"]);
        assert_eq!(
            evaluate(&r),
            Decision::allow(),
            "denying a variant leaves Edit alone"
        );
    }

    #[test]
    fn allowing_edit_allows_edit_family_variants() {
        for t in ["Edit", "MultiEdit", "apply_patch"] {
            let mut r = req(t, false, PermissionMode::Default);
            r.ctx.allowed = rules(&["Edit"]);
            assert_eq!(evaluate(&r), Decision::allow(), "{t}");
        }
    }

    #[test]
    fn plan_mode_denial_messages() {
        let mut r = req("Bash", false, PermissionMode::Plan);
        r.tool_decision = Some(Decision::allow());
        assert_eq!(
            evaluate(&r),
            Decision::deny("denied: plan mode permits read-only tools only")
        );
        assert_eq!(
            evaluate(&req("Read", true, PermissionMode::Plan)),
            Decision::allow()
        );
    }

    #[test]
    fn unknown_mode_parses_as_error_and_lossy_defaults() {
        assert!("weird".parse::<PermissionMode>().is_err());
        assert_eq!(
            PermissionMode::from_str_lossy("weird"),
            PermissionMode::Default
        );
        assert_eq!(PermissionMode::from_str_lossy(""), PermissionMode::Default);
        assert_eq!(
            "acceptEdits".parse::<PermissionMode>(),
            Ok(PermissionMode::AcceptEdits)
        );
    }

    #[test]
    fn dont_ask_and_auto_modes_never_call_callback() {
        let called = Arc::new(AtomicBool::new(false));
        let mut r = req("X", false, PermissionMode::DontAsk);
        r.ask = Some(flag_callback(&called, Decision::allow()));
        assert_eq!(
            evaluate(&r),
            Decision::deny("denied: 'X' requires approval but mode is dontAsk")
        );
        r.ctx.mode = PermissionMode::Auto;
        assert_eq!(
            evaluate(&r),
            Decision::deny("denied: 'X' not permitted by rules in auto mode")
        );
        assert!(!called.load(Ordering::SeqCst));
    }

    #[test]
    fn tool_allow_verdict_is_honored_before_prompt() {
        for m in [
            PermissionMode::Default,
            PermissionMode::DontAsk,
            PermissionMode::Auto,
        ] {
            let called = Arc::new(AtomicBool::new(false));
            let mut r = req("Bash", false, m);
            r.tool_decision = Some(Decision::allow());
            r.ask = Some(flag_callback(&called, Decision::deny("cb")));
            assert_eq!(evaluate(&r), Decision::allow(), "mode {m}");
            assert!(!called.load(Ordering::SeqCst), "mode {m}");
        }
    }

    #[test]
    fn callback_default_is_fail_closed_and_input_defaults_to_empty_object() {
        let seen = Arc::new(Mutex::new(String::new()));
        let s = Arc::clone(&seen);
        let mut r = req("Bash", false, PermissionMode::Default);
        r.ask = Some(Arc::new(move |_: &str, raw: &RawValue, _: &Context| {
            *s.lock().expect("test lock") = raw.get().to_owned();
            Decision::default()
        }));
        assert!(evaluate(&r).is_deny());
        assert_eq!(*seen.lock().expect("test lock"), "{}");

        let flag = Arc::new(AtomicBool::new(false));
        r.ask = Some(flag_callback(&flag, Decision::ask("x")));
        assert_eq!(evaluate(&r), Decision::ask("x"));

        r.tool_decision = Some(Decision::ask("?"));
        flag.store(false, Ordering::SeqCst);
        r.ask = Some(flag_callback(&flag, Decision::allow()));
        assert_eq!(evaluate(&r), Decision::allow());
        assert!(flag.load(Ordering::SeqCst));
    }

    #[test]
    fn accept_edits_only_edit_tools() {
        for t in [
            "Write",
            "Edit",
            "MultiEdit",
            "apply_patch",
            "AstEdit",
            "NotebookEdit",
        ] {
            assert_eq!(
                evaluate(&req(t, false, PermissionMode::AcceptEdits)),
                Decision::allow()
            );
        }
        assert_eq!(
            evaluate(&req("Bash", false, PermissionMode::AcceptEdits)),
            Decision::deny("denied: no approval handler configured for 'Bash'")
        );
    }

    #[test]
    fn decision_serde_snake_case_and_legacy_pascal_alias() {
        let v: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&Decision::deny("m")).unwrap()).unwrap();
        assert_eq!(v["behavior"], "deny");
        assert_eq!(v["message"], "m");
        assert!(v.get("updated_input").is_none());
        assert!(v.get("suggestions").is_none());

        // Legacy Go PascalCase JSON still deserializes cleanly.
        let legacy: Decision = serde_json::from_str(
            r#"{"Behavior":"deny","Message":"m","UpdatedInput":null,"Suggestions":null}"#,
        )
        .unwrap();
        assert_eq!(legacy, Decision::deny("m"));

        let d: Decision = serde_json::from_str("{}").unwrap();
        assert_eq!(d, Decision::default());
        assert!(d.is_deny());
    }
}
