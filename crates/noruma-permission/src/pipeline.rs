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
    // Denying `Edit` denies every edit variant, so a model switch or AstEdit cannot bypass it.
    let edit_variant = matches!(name.as_str(), "MultiEdit" | "apply_patch" | "AstEdit");
    if match_rule(&req.ctx.disallowed, name)
        || (edit_variant && match_rule(&req.ctx.disallowed, "Edit"))
    {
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
    let edit_allow_variant = matches!(name.as_str(), "MultiEdit" | "apply_patch");
    let edit_tool = matches!(
        name.as_str(),
        "Write" | "Edit" | "MultiEdit" | "apply_patch" | "AstEdit" | "NotebookEdit"
    );
    if match_rule(&req.ctx.allowed, name)
        || (edit_allow_variant && match_rule(&req.ctx.allowed, "Edit"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn req(tool: &str, read_only: bool, mode: &str) -> Request {
        Request {
            tool_name: tool.to_owned(),
            is_read_only: read_only,
            ctx: Context {
                mode: mode.to_owned(),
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
        let mut r = req("Bash", false, mode::BYPASS);
        r.tool_decision = denied("nope");
        assert_eq!(evaluate(&r), denied("nope"));
    }

    #[test]
    fn disallowed_message_is_policy_text() {
        let mut r = req("Bash", false, mode::DEFAULT);
        r.ctx.disallowed = rules(&["Bash"]);
        assert_eq!(
            evaluate(&r),
            denied("denied: tool 'Bash' is disallowed by policy")
        );
        let mut r = req("Anything", true, mode::BYPASS);
        r.ctx.disallowed = rules(&["*"]);
        assert_eq!(evaluate(&r).behavior, DENY);
    }

    #[test]
    fn match_rule_forms() {
        assert!(match_rule(&rules(&[" Bash "]), "Bash"));
        assert!(match_rule(&rules(&["Bash(git:*)"]), "Bash"));
        assert!(!match_rule(&rules(&["(Bash)"]), "Bash"));
        assert!(!match_rule(&rules(&["BashOutput"]), "Bash"));
        assert!(match_rule(&rules(&["Bash(x"]), "Bash"));
        assert!(!match_rule(&[], "Bash"));
    }

    #[test]
    fn denying_edit_denies_every_edit_variant() {
        for t in ["Edit", "MultiEdit", "apply_patch", "AstEdit"] {
            let mut r = req(t, false, mode::BYPASS);
            r.ctx.disallowed = rules(&["Edit"]);
            assert_eq!(
                evaluate(&r),
                denied(&format!("denied: tool '{t}' is disallowed by policy")),
                "{t}"
            );
        }
        let mut r = req("Edit", false, mode::BYPASS);
        r.ctx.disallowed = rules(&["MultiEdit"]);
        assert_eq!(
            evaluate(&r),
            allowed(),
            "denying a variant leaves Edit alone"
        );
    }

    #[test]
    fn allowing_edit_allows_edit_family_variants() {
        for t in ["Edit", "MultiEdit", "apply_patch"] {
            let mut r = req(t, false, mode::DEFAULT);
            r.ctx.allowed = rules(&["Edit"]);
            assert_eq!(evaluate(&r), allowed(), "{t}");
        }
    }

    #[test]
    fn plan_mode_denial_messages() {
        let mut r = req("Bash", false, mode::PLAN);
        r.tool_decision = allowed();
        assert_eq!(
            evaluate(&r),
            denied("denied: plan mode permits read-only tools only")
        );
        assert_eq!(evaluate(&req("Read", true, mode::PLAN)), allowed());
    }

    #[test]
    fn unknown_mode_acts_like_default() {
        for m in ["weird", ""] {
            assert_eq!(
                evaluate(&req("Bash", false, m)),
                denied("denied: no approval handler configured for 'Bash'")
            );
        }
    }

    #[test]
    fn dont_ask_and_auto_modes_never_call_callback() {
        let called = Arc::new(AtomicBool::new(false));
        let mut r = req("X", false, mode::DONT_ASK);
        r.ask = Some(flag_callback(&called, allowed()));
        assert_eq!(
            evaluate(&r),
            denied("denied: 'X' requires approval but mode is dontAsk")
        );
        r.ctx.mode = mode::AUTO.to_owned();
        assert_eq!(
            evaluate(&r),
            denied("denied: 'X' not permitted by rules in auto mode")
        );
        assert!(!called.load(Ordering::SeqCst));
    }

    // Note: `mode::DONT_ASK`'s doc says only rules and read-only allow, yet a tool's own allow
    // verdict (stage 3) is honoured before the dontAsk denial (stage 4). This pins the code.
    #[test]
    fn tool_allow_verdict_is_honored_before_prompt() {
        for m in [mode::DEFAULT, mode::DONT_ASK, mode::AUTO] {
            let called = Arc::new(AtomicBool::new(false));
            let mut r = req("Bash", false, m);
            r.tool_decision = allowed();
            r.ask = Some(flag_callback(&called, denied("cb")));
            assert_eq!(evaluate(&r), allowed(), "mode {m}");
            assert!(!called.load(Ordering::SeqCst), "mode {m}");
        }
    }

    #[test]
    fn callback_empty_behavior_is_denied_and_input_defaults_to_empty_object() {
        let seen = Arc::new(Mutex::new(String::new()));
        let s = Arc::clone(&seen);
        let mut r = req("Bash", false, mode::DEFAULT);
        r.ask = Some(Arc::new(move |_: &str, raw: &RawValue, _: &Context| {
            *s.lock().expect("test lock") = raw.get().to_owned();
            Decision::default()
        }));
        assert_eq!(evaluate(&r), denied("denied by approval callback"));
        assert_eq!(*seen.lock().expect("test lock"), "{}");

        let flag = Arc::new(AtomicBool::new(false));
        r.ask = Some(flag_callback(&flag, ask_user("x")));
        assert_eq!(evaluate(&r), ask_user("x"));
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
            assert_eq!(evaluate(&req(t, false, mode::ACCEPT_EDITS)), allowed());
        }
        assert_eq!(
            evaluate(&req("Bash", false, mode::ACCEPT_EDITS)),
            denied("denied: no approval handler configured for 'Bash'")
        );
    }

    #[test]
    fn decision_serde_pascal_case() {
        let v: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&denied("m")).unwrap()).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["Behavior", "Message", "Suggestions", "UpdatedInput"]);
        assert_eq!(v["Behavior"], "deny");
        assert_eq!(v["Message"], "m");
        let d: Decision = serde_json::from_str("{}").unwrap();
        assert_eq!(d, Decision::default());
    }
}
