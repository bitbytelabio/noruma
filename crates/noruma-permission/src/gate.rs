//! The order in which [`crate::pipeline::evaluate`] weighs rules, mode and verdicts, proved with
//! Verus (`cargo verus verify -p noruma-permission`).
//!
//! The gate works on facts. Matching rules against a call, and calling the approval callback,
//! stay in the pipeline.

use vstd::prelude::*;

use crate::pipeline::Behavior;
use crate::pipeline::PermissionMode;

verus! {

#[cfg(verus_only)]
#[verifier::external_type_specification]
pub struct ExBehavior(Behavior);

#[cfg(verus_only)]
#[verifier::external_type_specification]
pub struct ExPermissionMode(PermissionMode);

/// What the gate knows of a call before it looks at the allow rules.
#[derive(Clone, Copy)]
pub(crate) struct Call {
    pub mode: PermissionMode,
    pub read_only: bool,
    /// Whether a deny rule matches.
    pub denied: bool,
    /// The tool's own verdict.
    pub tool: Option<Behavior>,
}

/// What decides the calls that [`before_rules`] leaves open.
#[derive(Clone, Copy)]
pub(crate) struct Grants {
    /// Whether an allow rule matches.
    pub allowed: bool,
    /// Whether the tool edits files, which `acceptEdits` allows.
    pub edits: bool,
    /// Whether the host can ask the user.
    pub can_ask: bool,
}

/// The decision, and who made it.
#[derive(Clone, Copy)]
pub(crate) enum Outcome {
    /// Rules, mode or the tool being read-only allow the call.
    Allow,
    /// The tool's own verdict allows the call.
    AllowByTool,
    /// The user decides.
    Ask,
    DenyByRule,
    DenyByTool,
    DenyPlanMode,
    DenyDontAsk,
    DenyAuto,
    DenyNoHandler,
}

pub(crate) open spec fn allows(o: Outcome) -> bool {
    o is Allow || o is AllowByTool
}

/// Nothing overrides these: a deny rule, a tool's own deny, plan mode for a call that writes.
pub(crate) open spec fn must_deny(c: Call) -> bool {
    c.denied || c.tool == Some(Behavior::Deny) || (c.mode is Plan && !c.read_only)
}

/// The only grounds on which a call runs without the user.
pub(crate) open spec fn has_grant(c: Call, g: Grants) -> bool {
    c.mode is BypassPermissions || c.read_only || g.allowed || (c.mode is AcceptEdits && g.edits)
        || c.tool == Some(Behavior::Allow)
}

/// The whole contract of the gate.
pub(crate) open spec fn right(c: Call, g: Grants, o: Outcome) -> bool {
    &&& allows(o) <==> !must_deny(c) && has_grant(c, g)
    // The user is asked only where nothing else decides, a handler exists and the mode prompts.
    &&& o is Ask <==> !must_deny(c) && !has_grant(c, g) && g.can_ask && !(c.mode is DontAsk)
        && !(c.mode is Auto)
    // The pipeline answers these with the tool's own decision, so it must be the one named.
    &&& o is AllowByTool ==> c.tool == Some(Behavior::Allow)
    &&& o is DenyByTool ==> c.tool == Some(Behavior::Deny)
}

/// Decides `c` as far as that needs no allow rules.
pub(crate) fn before_rules(c: Call) -> (r: Option<Outcome>)
    ensures
        match r {
            Some(o) => forall|g: Grants| right(c, g, o),
            None => !must_deny(c) && !(c.mode is BypassPermissions) && !(c.mode is Plan),
        },
{
    if c.denied {
        return Some(Outcome::DenyByRule);
    }
    if let Some(Behavior::Deny) = c.tool {
        return Some(Outcome::DenyByTool);
    }
    match c.mode {
        PermissionMode::BypassPermissions => Some(Outcome::Allow),
        PermissionMode::Plan => if c.read_only {
            Some(Outcome::Allow)
        } else {
            Some(Outcome::DenyPlanMode)
        },
        _ => None,
    }
}

/// Decides a call that [`before_rules`] left open.
pub(crate) fn after_rules(c: Call, g: Grants) -> (r: Outcome)
    requires
        !must_deny(c),
        !(c.mode is BypassPermissions),
        !(c.mode is Plan),
    ensures
        right(c, g, r),
{
    let accepts_edits = matches!(c.mode, PermissionMode::AcceptEdits);
    if g.allowed || (accepts_edits && g.edits) || c.read_only {
        return Outcome::Allow;
    }
    if let Some(Behavior::Allow) = c.tool {
        return Outcome::AllowByTool;
    }
    match c.mode {
        PermissionMode::DontAsk => Outcome::DenyDontAsk,
        PermissionMode::Auto => Outcome::DenyAuto,
        _ => if g.can_ask {
            Outcome::Ask
        } else {
            Outcome::DenyNoHandler
        },
    }
}

} // verus!
