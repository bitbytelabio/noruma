//! Tool-call permission evaluation pipeline: allow/deny/ask decisions, permission modes,
//! allow/deny rule lists with deny priority, and interactive approval callback.

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Raw JSON payload alias (`Box<RawValue>`).
pub type RawJson = Box<RawValue>;

fn empty_raw_ref() -> &'static RawValue {
    static EMPTY: OnceLock<Box<RawValue>> = OnceLock::new();
    EMPTY
        .get_or_init(|| RawValue::from_string("{}".to_owned()).expect("static JSON is valid"))
        .as_ref()
}

/// Allow behavior constant.
pub const ALLOW: &str = "allow";
/// Deny behavior constant.
pub const DENY: &str = "deny";
/// Ask behavior constant.
pub const ASK: &str = "ask";

/// A persistence suggestion ("always allow this") surfaced to the host.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Update {
    pub r#type: String,
    pub rule: String,
}

/// Outcome of a permission check.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub struct Decision {
    pub behavior: String,
    /// Optional rewritten input (e.g. a stripped flag).
    pub updated_input: Option<RawJson>,
    /// Reason shown to the model on deny and to the user on ask.
    pub message: String,
    /// Optional "always allow" suggestions.
    pub suggestions: Option<Vec<Update>>,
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

fn decision(behavior: &str, message: &str) -> Decision {
    Decision {
        behavior: behavior.to_owned(),
        message: message.to_owned(),
        ..Decision::default()
    }
}

/// Returns an `allow` decision.
pub fn allowed() -> Decision {
    decision(ALLOW, "")
}

/// Returns a `deny` decision with reason `msg`.
pub fn denied(msg: &str) -> Decision {
    decision(DENY, msg)
}

/// Returns an `ask` decision with prompt `msg`.
pub fn ask_user(msg: &str) -> Decision {
    decision(ASK, msg)
}

/// Permission mode constants; an unknown mode acts like `default`.
pub mod mode {
    /// Ask for non-read-only tools unless a rule allows.
    pub const DEFAULT: &str = "default";
    /// Auto-allow file edits and writes.
    pub const ACCEPT_EDITS: &str = "acceptEdits";
    /// Allow everything except deny rules.
    pub const BYPASS: &str = "bypassPermissions";
    /// Read-only tools only.
    pub const PLAN: &str = "plan";
    /// Never prompt; rules and read-only only.
    pub const DONT_ASK: &str = "dontAsk";
    /// Like `dontAsk`, but a tool's own allow verdict counts.
    pub const AUTO: &str = "auto";
}

/// Context passed to a tool's `check_permissions` and the interactive callback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Context {
    pub mode: String,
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
    pub tool_decision: Decision,
    pub ctx: Context,
    pub ask: Option<CanUseTool>,
}

/// Four-stage permission evaluation pipeline. Explicit deny rules win over every mode.
pub fn evaluate(req: &Request) -> Decision {
    let (name, mode) = (&req.tool_name, req.ctx.mode.as_str());
    // Stage 1: deny rules, then a tool's hard deny.
    if match_rule(&req.ctx.disallowed, name) {
        return denied(&format!("denied: tool '{name}' is disallowed by policy"));
    }
    if req.tool_decision.behavior == DENY {
        return req.tool_decision.clone();
    }
    // Stage 2: mode short-circuits.
    if mode == mode::BYPASS || (mode == mode::PLAN && req.is_read_only) {
        return allowed();
    }
    if mode == mode::PLAN {
        return denied("denied: plan mode permits read-only tools only");
    }
    // Stage 3: allow rules and mode-based auto-allows.
    let edit_tool = matches!(name.as_str(), "Write" | "Edit" | "NotebookEdit");
    if match_rule(&req.ctx.allowed, name)
        || (mode == mode::ACCEPT_EDITS && edit_tool)
        || req.is_read_only
    {
        return allowed();
    }
    if req.tool_decision.behavior == ALLOW {
        return req.tool_decision.clone();
    }
    // Stage 4: interactive confirmation, if the mode permits prompting.
    match (mode, &req.ask) {
        (mode::DONT_ASK, _) => denied(&format!(
            "denied: '{name}' requires approval but mode is dontAsk"
        )),
        (mode::AUTO, _) => denied(&format!(
            "denied: '{name}' not permitted by rules in auto mode"
        )),
        (_, Some(ask)) => {
            let raw: &RawValue = match &req.input {
                Some(r) => r.as_ref(),
                None => empty_raw_ref(),
            };
            let d = ask(name, raw, &req.ctx);
            if d.behavior.is_empty() {
                denied("denied by approval callback")
            } else {
                d
            }
        }
        (_, None) => denied(&format!(
            "denied: no approval handler configured for '{name}'"
        )),
    }
}

fn match_rule(rules: &[String], tool_name: &str) -> bool {
    rules.iter().any(|r| {
        let r = r.trim();
        r == "*" || r == tool_name || r.find('(').is_some_and(|i| i > 0 && &r[..i] == tool_name)
    })
}
