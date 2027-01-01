//! [`AgentRegistry`]: every agent of a tree, its status, and the sessions kept for resuming.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use noruma_harness::{Inbox, TerminalReason};
use noruma_llm::context::CancelFn;
use noruma_llm::types::Usage;

use crate::error::{Result, SubagentError};

use super::runtime::{ChildOutcome, ChildSession};
use super::submit::SubmitSlot;

/// Lifecycle state of an agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AgentStatus {
    /// A run is in progress.
    Running,
    /// Completed and resumable with `SendMessage`.
    Idle,
    /// Completed and not resumable (isolated or evicted).
    Done,
    Failed,
    Cancelled,
}

impl AgentStatus {
    /// Lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Idle => "idle",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl fmt::Display for AgentStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Snapshot of one agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentInfo {
    pub id: String,
    /// Definition name.
    pub agent: String,
    /// Spawner: `main` or an agent id.
    pub owner: String,
    pub depth: usize,
    pub status: AgentStatus,
    pub isolated: bool,
    pub background: bool,
    /// Completed runs (the first one plus resumes).
    pub runs: u32,
    pub turns: usize,
    pub usage: Usage,
    /// Running log and final result (`None` when it could not be written).
    pub output_path: Option<PathBuf>,
    pub last_error: Option<String>,
}

impl AgentInfo {
    /// A new running agent record; the id is assigned by [`AgentRegistry::reserve`].
    #[must_use]
    pub fn new(agent: &str, owner: &str, depth: usize) -> Self {
        Self {
            id: String::new(),
            agent: agent.to_owned(),
            owner: owner.to_owned(),
            depth,
            status: AgentStatus::Running,
            isolated: false,
            background: false,
            runs: 0,
            turns: 0,
            usage: Usage::default(),
            output_path: None,
            last_error: None,
        }
    }
}

/// What [`AgentRegistry::begin_resume`] found.
pub enum Resume {
    /// An idle agent, now marked running; its session must go back through
    /// [`AgentRegistry::finish`].
    Session {
        session: Box<dyn ChildSession>,
        inbox: Arc<Inbox>,
        info: AgentInfo,
        /// The structured-output slot of an agent spawned with an output schema.
        slot: Option<Arc<SubmitSlot>>,
    },
    /// A running agent's inbox.
    Running(Arc<Inbox>),
}

struct Entry {
    info: AgentInfo,
    inbox: Arc<Inbox>,
    cancel: Option<CancelFn>,
    session: Option<Box<dyn ChildSession>>,
    slot: Option<Arc<SubmitSlot>>,
    idle_since: Option<Instant>,
}

#[derive(Default)]
struct State {
    entries: HashMap<String, Entry>,
    order: Vec<String>,
    counters: HashMap<String, u32>,
}

/// Agents of one tree, in creation order.
pub struct AgentRegistry {
    state: Mutex<State>,
    max_idle: usize,
}

impl fmt::Debug for AgentRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentRegistry")
            .field("agents", &self.lock().order)
            .finish_non_exhaustive()
    }
}

impl AgentRegistry {
    /// An empty registry keeping at most `max_idle` resumable sessions.
    #[must_use]
    pub fn new(max_idle: usize) -> Self {
        Self {
            state: Mutex::default(),
            max_idle,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .expect("no code panics while holding the agent registry lock")
    }

    /// Allocates an id and inserts a running entry. `name` is used verbatim, suffixed `-2`,
    /// `-3`, … on collision; without it the id is `{agent}-{n}` with `n` counting per agent.
    pub fn reserve(
        &self,
        name: Option<&str>,
        info: AgentInfo,
        inbox: Arc<Inbox>,
        cancel: Option<CancelFn>,
    ) -> String {
        self.reserve_free(name, info, inbox, cancel, |_| true)
    }

    /// [`AgentRegistry::reserve`], skipping ids `claim` reports as taken outside the registry.
    pub(crate) fn reserve_free(
        &self,
        name: Option<&str>,
        mut info: AgentInfo,
        inbox: Arc<Inbox>,
        cancel: Option<CancelFn>,
        claim: impl Fn(&str) -> bool,
    ) -> String {
        let mut st = self.lock();
        let id = match name {
            Some(n) => {
                let mut id = n.to_owned();
                let mut k = 2;
                while st.entries.contains_key(&id) || !claim(&id) {
                    id = format!("{n}-{k}");
                    k += 1;
                }
                id
            }
            None => loop {
                let c = st.counters.entry(info.agent.clone()).or_insert(0);
                *c += 1;
                let id = format!("{}-{c}", info.agent);
                if !st.entries.contains_key(&id) && claim(&id) {
                    break id;
                }
            },
        };
        info.id.clone_from(&id);
        info.status = AgentStatus::Running;
        st.order.push(id.clone());
        st.entries.insert(
            id.clone(),
            Entry {
                info,
                inbox,
                cancel,
                session: None,
                slot: None,
                idle_since: None,
            },
        );
        id
    }

    /// Updates a record in place.
    pub(crate) fn update(&self, id: &str, f: impl FnOnce(&mut AgentInfo)) {
        if let Some(e) = self.lock().entries.get_mut(id) {
            f(&mut e.info);
        }
    }

    /// Completed runs of `id`.
    pub(crate) fn runs(&self, id: &str) -> u32 {
        self.lock().entries.get(id).map_or(0, |e| e.info.runs)
    }

    /// Marks `id` failed when the run that began after `runs` completed ones never finished.
    pub(crate) fn fail_unreported(&self, id: &str, runs: u32) {
        let unfinished = self
            .lock()
            .entries
            .get(id)
            .is_some_and(|e| e.info.status == AgentStatus::Running && e.info.runs == runs);
        if unfinished {
            let outcome = ChildOutcome {
                reason: TerminalReason::ModelError,
                error: Some("ended without a report".into()),
                ..ChildOutcome::default()
            };
            self.finish(id, AgentStatus::Failed, &outcome, None);
        }
    }

    /// Records the agent's structured-output slot so resumed runs read it too.
    pub(crate) fn set_slot(&self, id: &str, slot: Arc<SubmitSlot>) {
        if let Some(e) = self.lock().entries.get_mut(id) {
            e.slot = Some(slot);
        }
    }

    /// Hands back a session taken by [`AgentRegistry::begin_resume`] whose run never started.
    pub(crate) fn restore(&self, id: &str, session: Box<dyn ChildSession>) {
        if let Some(e) = self.lock().entries.get_mut(id) {
            e.info.status = AgentStatus::Idle;
            e.session = Some(session);
            e.idle_since = Some(Instant::now());
        }
    }

    /// Sets the function that cancels the agent's current run.
    pub fn set_cancel(&self, id: &str, cancel: CancelFn) {
        if let Some(e) = self.lock().entries.get_mut(id) {
            e.cancel = Some(cancel);
        }
    }

    /// Records a finished run. The session is kept only for [`AgentStatus::Idle`]; the oldest
    /// idle agents beyond the limit are closed and marked [`AgentStatus::Done`].
    pub fn finish(
        &self,
        id: &str,
        status: AgentStatus,
        outcome: &ChildOutcome,
        session: Option<Box<dyn ChildSession>>,
    ) {
        let mut closing: Vec<Box<dyn ChildSession>> = Vec::new();
        {
            let mut st = self.lock();
            let Some(e) = st.entries.get_mut(id) else {
                closing.extend(session);
                drop(st);
                for mut s in closing {
                    s.close();
                }
                return;
            };
            e.info.usage += outcome.usage;
            e.info.turns = e.info.turns.saturating_add(outcome.turns);
            e.info.runs = e.info.runs.saturating_add(1);
            e.info.status = status;
            e.info.last_error.clone_from(&outcome.error);
            e.cancel = None;
            if status == AgentStatus::Idle {
                e.session = session;
                e.idle_since = Some(Instant::now());
            } else {
                closing.extend(session);
                e.idle_since = None;
            }
            let mut idle: Vec<(Instant, String)> = st
                .entries
                .iter()
                .filter(|(_, e)| e.info.status == AgentStatus::Idle)
                .filter_map(|(k, e)| e.idle_since.map(|t| (t, k.clone())))
                .collect();
            if idle.len() > self.max_idle {
                idle.sort();
                let excess = idle.len() - self.max_idle;
                for (_, k) in idle.into_iter().take(excess) {
                    if let Some(e) = st.entries.get_mut(&k) {
                        e.info.status = AgentStatus::Done;
                        e.idle_since = None;
                        closing.extend(e.session.take());
                    }
                }
            }
        }
        for mut s in closing {
            s.close();
        }
    }

    /// Takes an idle agent's session for a new run, or returns a running agent's inbox.
    pub fn begin_resume(&self, id: &str) -> Result<Resume> {
        let mut st = self.lock();
        let Some(e) = st.entries.get_mut(id) else {
            let known = if st.order.is_empty() {
                "(none)".to_owned()
            } else {
                st.order.join(", ")
            };
            return Err(SubagentError::UnknownAgent {
                id: id.to_owned(),
                known,
            });
        };
        match e.info.status {
            AgentStatus::Running => Ok(Resume::Running(Arc::clone(&e.inbox))),
            AgentStatus::Idle => match e.session.take() {
                Some(session) => {
                    e.info.status = AgentStatus::Running;
                    e.idle_since = None;
                    Ok(Resume::Session {
                        session,
                        inbox: Arc::clone(&e.inbox),
                        info: e.info.clone(),
                        slot: e.slot.clone(),
                    })
                }
                None => Err(SubagentError::AgentNotResumable {
                    id: id.to_owned(),
                    status: AgentStatus::Done,
                }),
            },
            status => Err(SubagentError::AgentNotResumable {
                id: id.to_owned(),
                status,
            }),
        }
    }

    /// Status of `id`.
    #[must_use]
    pub fn status(&self, id: &str) -> Option<AgentStatus> {
        self.lock().entries.get(id).map(|e| e.info.status)
    }

    /// Inbox of `id`.
    #[must_use]
    pub fn inbox(&self, id: &str) -> Option<Arc<Inbox>> {
        self.lock().entries.get(id).map(|e| Arc::clone(&e.inbox))
    }

    /// Snapshots in creation order.
    #[must_use]
    pub fn list(&self) -> Vec<AgentInfo> {
        let st = self.lock();
        st.order
            .iter()
            .filter_map(|id| st.entries.get(id).map(|e| e.info.clone()))
            .collect()
    }

    /// Cancels every running agent and closes every kept session.
    pub(crate) fn shutdown(&self) {
        let mut closing = Vec::new();
        {
            let mut st = self.lock();
            for e in st.entries.values_mut() {
                if let Some(c) = e.cancel.take() {
                    c.cancel();
                }
                if let Some(s) = e.session.take() {
                    closing.push(s);
                    e.info.status = AgentStatus::Done;
                }
            }
        }
        for mut s in closing {
            s.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use noruma_llm::context::{BoxFuture, Ctx};

    use super::super::runtime::ToolObserver;
    use super::*;

    struct Fake(Arc<AtomicUsize>);

    impl ChildSession for Fake {
        fn run<'a>(
            &'a mut self,
            _: &'a Ctx,
            _: String,
            _: ToolObserver,
        ) -> BoxFuture<'a, ChildOutcome> {
            Box::pin(async { ChildOutcome::default() })
        }
        fn close(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn reserve(r: &AgentRegistry, name: Option<&str>, agent: &str) -> String {
        r.reserve(name, AgentInfo::new(agent, "main", 1), Inbox::new(), None)
    }

    #[test]
    fn ids() {
        let r = AgentRegistry::new(16);
        assert_eq!(reserve(&r, None, "scout"), "scout-1");
        assert_eq!(reserve(&r, None, "scout"), "scout-2");
        assert_eq!(reserve(&r, Some("Foo"), "scout"), "Foo");
        assert_eq!(reserve(&r, Some("Foo"), "scout"), "Foo-2");
        assert_eq!(reserve(&r, Some("rev-1"), "scout"), "rev-1");
        assert_eq!(reserve(&r, None, "rev"), "rev-2");
    }

    #[test]
    fn resume_states() {
        let closed = Arc::new(AtomicUsize::new(0));
        let r = AgentRegistry::new(16);
        let a = reserve(&r, None, "scout");
        let Ok(Resume::Running(_)) = r.begin_resume(&a) else {
            panic!("a running agent must hand back its inbox");
        };
        let out = ChildOutcome::default();
        r.finish(
            &a,
            AgentStatus::Idle,
            &out,
            Some(Box::new(Fake(Arc::clone(&closed)))),
        );
        let Ok(Resume::Session {
            session: s, info, ..
        }) = r.begin_resume(&a)
        else {
            panic!("an idle agent must hand back its session");
        };
        assert_eq!((info.runs, r.status(&a)), (1, Some(AgentStatus::Running)));
        r.finish(&a, AgentStatus::Done, &out, Some(s));
        assert_eq!(closed.load(Ordering::SeqCst), 1);
        let err = r
            .begin_resume(&a)
            .err()
            .expect("done agents are not resumable");
        assert!(matches!(
            err,
            SubagentError::AgentNotResumable {
                status: AgentStatus::Done,
                ..
            }
        ));
        assert!(err.to_string().contains("is done"));
        let err = r.begin_resume("nope").err().expect("unknown");
        assert!(matches!(err, SubagentError::UnknownAgent { .. }));
        assert!(
            err.to_string()
                .starts_with("unknown agent \"nope\"; known: scout-1")
        );

        let failed = reserve(&r, None, "scout");
        r.finish(&failed, AgentStatus::Failed, &out, None);
        assert!(matches!(
            r.begin_resume(&failed),
            Err(SubagentError::AgentNotResumable {
                status: AgentStatus::Failed,
                ..
            })
        ));
    }

    #[test]
    fn evicts_oldest_idle() {
        let closed = Arc::new(AtomicUsize::new(0));
        let r = AgentRegistry::new(2);
        let ids: Vec<String> = (0..3).map(|_| reserve(&r, None, "scout")).collect();
        for id in &ids {
            r.finish(
                id,
                AgentStatus::Idle,
                &ChildOutcome::default(),
                Some(Box::new(Fake(Arc::clone(&closed)))),
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(closed.load(Ordering::SeqCst), 1);
        assert_eq!(r.status(&ids[0]), Some(AgentStatus::Done));
        assert_eq!(r.status(&ids[2]), Some(AgentStatus::Idle));
    }
}
