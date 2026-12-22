//! A debate of two sessions: an author who proposes and a critic who attacks. Each side is a
//! [`Session`] of its own (model, tools, sandbox, budget, context, transcript), and neither sees
//! the other's conversation: the host carries everything between them.
//!
//! The host drives the debate turn by turn with [`Debate::turn`]. A turn ends with a value of the
//! JSON Schema the host gave for it, and the host's own check of the value has passed. Between two
//! turns the host can run code of its own and write the outcome into the next message.
//!
//! ```rust,no_run
//! # use noruma_agentcore::debate::{Debate, DebateError, DebateOptions, Side};
//! # use noruma_agentcore::Options;
//! # use noruma_llm::Ctx;
//! # use serde_json::json;
//! # async fn demo(author: Options, critic: Options) -> Result<(), DebateError> {
//! let ctx = Ctx::background();
//! let mut debate = Debate::open(author, critic, DebateOptions::default()).await?;
//! let plan = json!({"type": "object", "required": ["plan"], "properties": {"plan": {"type": "string"}}});
//! let verdict = json!({"type": "object", "required": ["agree"], "properties": {"agree": {"type": "boolean"}}});
//!
//! let filled = |v: &serde_json::Value| match v["plan"].as_str() {
//!     Some("") => Err("the plan is empty".to_owned()),
//!     _ => Ok(()),
//! };
//! let first = debate.turn(&ctx, Side::Author, "plan", "Plan the change.", &plan, &filled).await?;
//! let facts = "The tests pass."; // whatever the host finds out by itself
//! let message = format!("Refute this plan: {}\n{facts}", first.value);
//! let answer = debate.turn(&ctx, Side::Critic, "verdict", &message, &verdict, &|_| Ok(())).await?;
//! assert!(answer.value["agree"].is_boolean());
//! debate.close().await;
//! # Ok(())
//! # }
//! ```
//!
//! **After a crash** the host runs the same script again. With [`Options::transcript`] and
//! [`Options::session_id`] set, [`Debate::open`] reads both transcripts: a turn whose key was
//! answered returns its value at once ([`Turn::replayed`]) without a model call, a turn that was
//! under way goes on in the conversation it was part of, and an answer the schema or the check
//! refuses is asked for again.
//!
//! **No agreement by default.** A side that fails, spends its budget, reports a blocker, ends
//! without a result or gives only unusable ones is a [`DebateError`], and the debate is over:
//! every further turn returns [`DebateError::Over`]. Only a spent budget can be raised
//! ([`Debate::set_budget`]).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use futures::StreamExt as _;
use noruma_harness::{Event, TerminalReason};
use noruma_llm::context::Ctx;
use noruma_llm::types::{ContentBlock, Message, Usage};
use noruma_subagent::{SubmitSlot, Submitted};
use noruma_tool::schema::{Schema, validate_input};
use noruma_transcript::transcript::Record;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use crate::agentcore::{Options, Session};
use crate::error::AgentError;

/// Reminders sent to a side that ends its turn without a usable result.
const MAX_REMINDERS: u32 = 3;
const SUBMIT_TOOL: &str = "SubmitResult";

/// One of the two sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Proposes and repairs.
    Author,
    /// Attacks and judges.
    Critic,
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Author => "author",
            Self::Critic => "critic",
        })
    }
}

/// What is wrong with a value that has the right shape, in words for the side that gave it.
pub type Check<'a> = dyn Fn(&Value) -> Result<(), String> + Send + Sync + 'a;

/// What both sides share. The default has no budgets and no events.
#[derive(Clone, Debug, Default)]
pub struct DebateOptions {
    /// Tokens the author may use over the whole debate, crashes and restarts included: input the
    /// provider did not read from its cache, plus output. `None` = no limit.
    pub author_budget: Option<u64>,
    /// The same for the critic.
    pub critic_budget: Option<u64>,
    /// Receives the events of both sides, in order, as they happen.
    pub events: Option<UnboundedSender<DebateEvent>>,
}

/// An event of one side's session.
#[derive(Debug)]
#[non_exhaustive]
pub struct DebateEvent {
    pub side: Side,
    /// Key of the turn it belongs to.
    pub turn: String,
    pub event: Event,
}

/// A finished turn.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Turn {
    pub side: Side,
    pub key: String,
    /// Matches the schema of the turn and has passed its check.
    pub value: Value,
    /// Taken from the transcript of an earlier run; no model was called.
    pub replayed: bool,
    /// Tokens of this turn (zero when replayed).
    pub usage: Usage,
}

/// Why a debate ended without a result.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DebateError {
    /// The side ended its turn, reminders included, without submitting.
    #[error("the {side} ended turn {turn:?} without a result")]
    Silent { side: Side, turn: String },
    /// The side's results never matched the schema or never passed the check.
    #[error("the {side}'s result for turn {turn:?} cannot be used: {reason}")]
    Malformed {
        side: Side,
        turn: String,
        reason: String,
    },
    /// The side reported that it cannot finish.
    #[error("the {side} is blocked in turn {turn:?}: {reason}")]
    Blocked {
        side: Side,
        turn: String,
        reason: String,
    },
    /// The side used up its tokens.
    #[error("the {side} used {used} tokens of {budget} by turn {turn:?}")]
    OverBudget {
        side: Side,
        turn: String,
        used: u64,
        budget: u64,
    },
    /// The side's session stopped for another reason: a provider error, a turn or time limit.
    #[error("the {side} failed in turn {turn:?} ({reason}): {message}")]
    Failed {
        side: Side,
        turn: String,
        reason: TerminalReason,
        message: String,
    },
    /// The host cancelled the context.
    #[error("cancelled in turn {turn:?} of the {side}")]
    Cancelled { side: Side, turn: String },
    /// An earlier error ended the debate.
    #[error("the debate is over: {0}")]
    Over(String),
    /// The two sides share a session id, or a turn's schema or key is unusable.
    #[error("{0}")]
    Setup(String),
    /// A transcript cannot be read.
    #[error(transparent)]
    Agent(#[from] AgentError),
}

/// One side: its session, and the turns its transcript knows.
struct Party {
    session: Session,
    slot: Arc<SubmitSlot>,
    budget: Option<u64>,
    begun: HashSet<String>,
    /// The last submission per turn that the tool took; the host may have refused it.
    answered: HashMap<String, Value>,
}

impl Party {
    async fn open(opts: Options, budget: Option<u64>) -> Result<Self, AgentError> {
        let store = opts.transcript.clone();
        let id = opts.session_id.clone().filter(|s| !s.is_empty());
        let mut session = Session::new(opts);
        let slot = SubmitSlot::per_turn();
        session.registry.add(slot.tool());
        let (mut begun, mut answered) = (HashSet::new(), HashMap::new());
        if let (Some(store), Some(id)) = (store, id) {
            let records = store.load(&id, "").await?;
            if !records.is_empty() {
                (begun, answered) = known_turns(&records);
                session.resume(&id).await?;
            }
        }
        Ok(Self {
            session,
            slot,
            budget,
            begun,
            answered,
        })
    }
}

/// Two sessions taking turns through the host. See the [module docs](self).
pub struct Debate {
    author: Party,
    critic: Party,
    events: Option<UnboundedSender<DebateEvent>>,
    over: Option<Over>,
}

/// How a debate ended.
struct Over {
    why: String,
    /// The side whose budget ended it.
    spent: Option<Side>,
}

impl Debate {
    /// Builds both sessions and, where their transcripts exist, resumes them.
    ///
    /// # Errors
    /// When both sides name the same session, or a transcript cannot be read.
    pub async fn open(
        author: Options,
        critic: Options,
        opts: DebateOptions,
    ) -> Result<Self, DebateError> {
        if author.session_id.is_some() && author.session_id == critic.session_id {
            return Err(DebateError::Setup(
                "author and critic need session ids of their own".into(),
            ));
        }
        Ok(Self {
            author: Party::open(author, opts.author_budget).await?,
            critic: Party::open(critic, opts.critic_budget).await?,
            events: opts.events,
            over: None,
        })
    }

    /// Gives `side` the word: sends `message` and runs its session until it submits a value that
    /// matches `schema` and passes `check`; what a check refuses goes back to the side with the
    /// reason. `key` names the turn; it must be unique per side and the same whenever the host runs
    /// its script again. Values of an earlier run are checked alike.
    ///
    /// # Errors
    /// Everything but a valid value; the debate is over then. A new [`Debate::open`] on the same
    /// transcripts can take the turn up again.
    pub async fn turn(
        &mut self,
        ctx: &Ctx,
        side: Side,
        key: &str,
        message: &str,
        schema: &Value,
        check: &Check<'_>,
    ) -> Result<Turn, DebateError> {
        if let Some(over) = &self.over {
            return Err(DebateError::Over(over.why.clone()));
        }
        let result = self.take_turn(ctx, side, key, message, schema, check).await;
        if let Err(e) = &result {
            self.over = Some(Over {
                why: e.to_string(),
                spent: matches!(e, DebateError::OverBudget { .. }).then_some(side),
            });
        }
        result
    }

    /// Sets the tokens `side` may use over the whole debate. A debate that ended because this side
    /// had used up its budget can go on after a raise.
    pub fn set_budget(&mut self, side: Side, budget: Option<u64>) {
        self.party(side).budget = budget;
        if self.over.as_ref().is_some_and(|o| o.spent == Some(side)) {
            self.over = None;
        }
    }

    fn party(&mut self, side: Side) -> &mut Party {
        match side {
            Side::Author => &mut self.author,
            Side::Critic => &mut self.critic,
        }
    }

    async fn take_turn(
        &mut self,
        ctx: &Ctx,
        side: Side,
        key: &str,
        message: &str,
        schema: &Value,
        check: &Check<'_>,
    ) -> Result<Turn, DebateError> {
        let Value::Object(schema) = schema else {
            return Err(DebateError::Setup("a turn's schema is an object".into()));
        };
        if key.is_empty() || key.contains(['"', '<', '>', '\n']) {
            return Err(DebateError::Setup(format!("unusable turn key {key:?}")));
        }
        let events = self.events.clone();
        let party = self.party(side);
        let ask = Ask {
            message,
            schema,
            check,
        };
        // An earlier run may have ended on a value that was refused, or the host has changed its
        // mind about what it accepts.
        let mut wrong = None;
        if let Some(value) = party.answered.get(key) {
            match ask.accept(value) {
                Ok(()) => {
                    return Ok(Turn {
                        side,
                        key: key.to_owned(),
                        value: value.clone(),
                        replayed: true,
                        usage: Usage::default(),
                    });
                }
                Err(why) => wrong = Some(why),
            }
        }
        let resumed = !party.begun.insert(key.to_owned());
        let before = party.session.usage();
        let mut speaker = Speaker {
            party,
            side,
            key,
            events,
        };
        let value = speaker.speak(ctx, &ask, resumed, wrong).await?;
        party.answered.insert(key.to_owned(), value.clone());
        Ok(Turn {
            side,
            key: key.to_owned(),
            value,
            replayed: false,
            usage: since(party.session.usage(), before),
        })
    }

    /// Tokens `side` has used so far, earlier runs included.
    #[must_use]
    pub fn usage(&self, side: Side) -> Usage {
        self.session(side).usage()
    }

    /// The session of `side`, e.g. for its messages or its id.
    #[must_use]
    pub fn session(&self, side: Side) -> &Session {
        match side {
            Side::Author => &self.author.session,
            Side::Critic => &self.critic.session,
        }
    }

    /// Closes both sessions ([`Session::close_async`]).
    pub async fn close(mut self) {
        self.author.session.close_async().await;
        self.critic.session.close_async().await;
    }
}

/// What a turn asks for.
struct Ask<'a> {
    message: &'a str,
    schema: &'a Schema,
    check: &'a Check<'a>,
}

impl Ask<'_> {
    fn accept(&self, value: &Value) -> Result<(), String> {
        validate_input(Some(self.schema), &value.to_string())?;
        (self.check)(value)
    }
}

/// How one prompt of a turn ended.
enum Said {
    Value(Value),
    /// Nothing usable yet; the reason, when the side did submit something.
    Nothing(Option<String>),
}

struct Speaker<'a> {
    party: &'a mut Party,
    side: Side,
    key: &'a str,
    events: Option<UnboundedSender<DebateEvent>>,
}

impl Speaker<'_> {
    async fn speak(
        &mut self,
        ctx: &Ctx,
        ask: &Ask<'_>,
        resumed: bool,
        mut wrong: Option<String>,
    ) -> Result<Value, DebateError> {
        let mut input = opening(self.key, ask, resumed, wrong.as_deref());
        for reminder in 0..=MAX_REMINDERS {
            if reminder > 0 {
                input = reminding(self.key, reminder, wrong.as_deref());
            }
            self.party.slot.open_turn(self.key, ask.schema.clone());
            match self.prompt(ctx, &input, ask).await? {
                Said::Value(value) => return Ok(value),
                Said::Nothing(why) => wrong = why.or(wrong),
            }
        }
        let (side, turn) = (self.side, self.key.to_owned());
        Err(match wrong {
            Some(reason) => DebateError::Malformed { side, turn, reason },
            None => DebateError::Silent { side, turn },
        })
    }

    fn over_budget(&self, used: u64, budget: u64) -> DebateError {
        DebateError::OverBudget {
            side: self.side,
            turn: self.key.to_owned(),
            used,
            budget,
        }
    }

    async fn prompt(&mut self, ctx: &Ctx, input: &str, ask: &Ask<'_>) -> Result<Said, DebateError> {
        let (side, turn) = (self.side, self.key.to_owned());
        if ctx.err().is_some() {
            return Err(DebateError::Cancelled { side, turn });
        }
        let before = spent(self.party.session.usage());
        if let Some(budget) = self.party.budget.filter(|&b| before >= b) {
            return Err(self.over_budget(before, budget));
        }
        let (run, stop) = ctx.with_cancel();
        let budget = self.party.budget;
        let mut over = None;
        let mut end = None;
        {
            let mut stream = self.party.session.prompt(&run, input).await;
            while let Some(event) = stream.next().await {
                match &event {
                    // A running total of this prompt; stops the session between two requests.
                    Event::Usage(u) => {
                        let used = before.saturating_add(spent(*u));
                        if let Some(budget) = budget.filter(|&b| used >= b) {
                            over = Some((used, budget));
                            stop.cancel();
                        }
                    }
                    Event::Result(t) => {
                        end = Some((t.reason, t.err.as_ref().map(ToString::to_string)));
                    }
                    _ => {}
                }
                if let Some(events) = &self.events {
                    // A host that stopped listening does not stop the debate.
                    let _ = events.send(DebateEvent {
                        side,
                        turn: turn.clone(),
                        event,
                    });
                }
            }
        }
        // A value given with the last tokens still counts; the next turn finds the budget gone.
        let submitted = self.party.slot.take();
        let mut refused = None;
        if let Some(Submitted::Data { data, .. }) = &submitted {
            match ask.accept(data) {
                Ok(()) => return Ok(Said::Value(data.clone())),
                Err(why) => refused = Some(why),
            }
        }
        if ctx.err().is_some() {
            return Err(DebateError::Cancelled { side, turn });
        }
        if let Some((used, budget)) = over {
            return Err(self.over_budget(used, budget));
        }
        if let Some(Submitted::Error(reason)) = submitted {
            return Err(DebateError::Blocked { side, turn, reason });
        }
        if refused.is_some() {
            return Ok(Said::Nothing(refused));
        }
        match end {
            Some((TerminalReason::Completed, None)) => Ok(Said::Nothing(None)),
            Some((reason, message)) => Err(DebateError::Failed {
                side,
                turn,
                reason,
                message: message.unwrap_or_default(),
            }),
            None => Err(DebateError::Failed {
                side,
                turn,
                reason: TerminalReason::ModelError,
                message: "the session ended without a result event".into(),
            }),
        }
    }
}

/// Tokens a budget counts: input not served from the provider's cache, and output.
#[must_use]
pub fn spent(u: Usage) -> u64 {
    u.input_tokens
        .saturating_sub(u.cache_read_tokens)
        .saturating_add(u.output_tokens)
}

fn since(now: Usage, before: Usage) -> Usage {
    Usage {
        input_tokens: now.input_tokens.saturating_sub(before.input_tokens),
        output_tokens: now.output_tokens.saturating_sub(before.output_tokens),
        cache_read_tokens: now
            .cache_read_tokens
            .saturating_sub(before.cache_read_tokens),
        cache_write_tokens: now
            .cache_write_tokens
            .saturating_sub(before.cache_write_tokens),
    }
}

const TURN_MARK: &str = "<turn key=\"";

fn opening(key: &str, ask: &Ask<'_>, resumed: bool, wrong: Option<&str>) -> String {
    let again = match wrong {
        Some(why) => format!(
            "Your result for this turn cannot be used: {why}. Hand it in again, corrected. The turn's message again:\n\n"
        ),
        None if resumed => "You were interrupted in this turn. What you did so far is above and on disk: go on from there. The turn's message again:\n\n".to_owned(),
        None => String::new(),
    };
    let message = ask.message;
    let schema = Value::Object(ask.schema.clone());
    format!(
        "{TURN_MARK}{key}\">\n{again}{message}\n</turn>\n\nEnd this turn by calling {SUBMIT_TOOL} once with `turn` = {key:?} and your result in `data`, matching this JSON Schema (never as plain text):\n```json\n{schema:#}\n```\nCall it with `error` instead only when you cannot finish at all; that ends the whole debate."
    )
}

fn reminding(key: &str, n: u32, wrong: Option<&str>) -> String {
    let why = match wrong {
        Some(reason) => format!("Your result was not accepted: {reason}."),
        None => format!("You ended your turn without calling {SUBMIT_TOOL}."),
    };
    format!(
        "<system-reminder>\n{why} (Reminder {n} of {MAX_REMINDERS}.) If the work is complete, call {SUBMIT_TOOL} with `turn` = {key:?} and a matching `data`; otherwise go on working.\n</system-reminder>"
    )
}

/// The turns a transcript has begun, and the last submission of each that the tool took. Submissions name
/// their turn, so a compaction that dropped or repeated messages does not mix them up.
fn known_turns(records: &[Record]) -> (HashSet<String>, HashMap<String, Value>) {
    #[derive(Deserialize)]
    struct Submission {
        turn: String,
        data: Option<Value>,
    }
    let mut begun = HashSet::new();
    let mut answered = HashMap::new();
    let mut calls: HashMap<&str, Submission> = HashMap::new();
    let messages = records.iter().filter_map(|r| r.message.as_ref());
    for block in messages.flat_map(Message::blocks) {
        match block {
            ContentBlock::Text { text } => {
                if let Some((key, _)) = text
                    .strip_prefix(TURN_MARK)
                    .and_then(|rest| rest.split_once('"'))
                {
                    begun.insert(key.to_owned());
                }
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } if name == SUBMIT_TOOL => {
                if let Some(call) = input
                    .as_ref()
                    .and_then(|i| serde_json::from_str::<Submission>(i.get()).ok())
                {
                    calls.insert(id, call);
                }
            }
            ContentBlock::ToolResult {
                tool_use_id,
                is_error: false,
                ..
            } => {
                if let Some(Submission {
                    turn,
                    data: Some(data),
                }) = calls.remove(tool_use_id.as_str())
                {
                    answered.insert(turn, data);
                }
            }
            _ => {}
        }
    }
    (begun, answered)
}
