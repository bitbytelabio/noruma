//! The calls a running script made.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::Notify;
use tokio::task::{Id, JoinError, JoinSet};
use tokio::time::Instant;

use super::MAX_RUN;

/// How long the end of a script waits for calls that are about to end.
const SETTLE: Duration = Duration::from_millis(500);
/// Time canceled calls get to stop what they started.
const CLEANUP: Duration = Duration::from_secs(10);

/// The calls of one script, by their number.
pub(crate) struct Calls<T> {
    set: JoinSet<T>,
    ids: HashMap<Id, u64>,
}

impl<T: Send + 'static> Calls<T> {
    pub(crate) fn new() -> Self {
        Self {
            set: JoinSet::new(),
            ids: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.set.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    pub(crate) fn start(&mut self, call: u64, run: impl Future<Output = T> + Send + 'static) {
        let id = self.set.spawn(run).id();
        self.ids.insert(id, call);
    }

    /// The next call that ended; its number is gone when it was [taken](Self::take_pending).
    pub(crate) async fn next(&mut self) -> Option<(Option<u64>, Result<T, JoinError>)> {
        let ended = self.set.join_next_with_id().await?;
        let id = match &ended {
            Ok((id, _)) => *id,
            Err(error) => error.id(),
        };
        Some((self.ids.remove(&id), ended.map(|(_, value)| value)))
    }

    /// The numbers of the calls that have not ended.
    pub(crate) fn take_pending(&mut self) -> Vec<u64> {
        self.ids.drain().map(|(_, call)| call).collect()
    }

    /// What the calls returned that end now, once the caller has canceled their context. The
    /// others go on in the background: aborting them at once would drop them before they stop what
    /// they started (a `Bash` command would run on). Whatever is left after [`CLEANUP`] is aborted.
    pub(crate) async fn settle(mut self) -> Vec<T> {
        let mut returned = Vec::new();
        let all = async {
            while let Some(ended) = self.set.join_next().await {
                returned.extend(ended);
            }
        };
        if tokio::time::timeout(SETTLE, all).await.is_ok() {
            return returned;
        }
        tokio::spawn(async move {
            let _ = tokio::time::timeout(CLEANUP, async {
                while self.set.join_next().await.is_some() {}
            })
            .await;
        });
        returned
    }
}

/// When the time of a script is up. It stands still while a tool works for the script, but not
/// past [`MAX_RUN`].
#[derive(Debug)]
pub(crate) struct Clock {
    state: Mutex<State>,
    hard: Instant,
    /// Tells one waiter that the deadline moved.
    pub(crate) moved: Notify,
}

#[derive(Debug)]
struct State {
    deadline: Instant,
    running: usize,
    /// Since when a call runs.
    since: Instant,
}

impl Clock {
    pub(crate) fn new(timeout: Duration) -> Self {
        let now = Instant::now();
        Self {
            state: Mutex::new(State {
                deadline: now + timeout,
                running: 0,
                since: now,
            }),
            hard: now + timeout.max(MAX_RUN),
            moved: Notify::new(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn deadline(&self) -> Instant {
        let state = self.state();
        if state.running > 0 {
            self.hard
        } else {
            state.deadline.min(self.hard)
        }
    }

    /// Stops the clock until the guard is dropped.
    pub(crate) fn pause(self: &std::sync::Arc<Self>) -> Pause {
        let mut state = self.state();
        if state.running == 0 {
            state.since = Instant::now();
        }
        state.running += 1;
        drop(state);
        self.moved.notify_one();
        Pause(std::sync::Arc::clone(self))
    }
}

pub(crate) struct Pause(std::sync::Arc<Clock>);

impl Drop for Pause {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.running -= 1;
        if state.running == 0 {
            let paused = state.since.elapsed();
            state.deadline += paused;
        }
        drop(state);
        self.0.moved.notify_one();
    }
}
