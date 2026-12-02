//! [`Inbox`]: messages from other agents, delivered to a running loop at turn boundaries.

use std::sync::{Arc, Mutex, MutexGuard};

use tokio::sync::Notify;

/// A queue of messages from other agents. The query loop drains it at turn boundaries and, while
/// it holds its stop transition for background agents, wakes when a message arrives.
#[derive(Debug, Default)]
pub struct Inbox {
    q: Mutex<Vec<String>>,
    notify: Notify,
}

impl Inbox {
    /// An empty, shareable inbox.
    pub fn new() -> Arc<Inbox> {
        Arc::new(Inbox::default())
    }

    fn lock(&self) -> MutexGuard<'_, Vec<String>> {
        self.q
            .lock()
            .expect("no code panics while holding the inbox lock")
    }

    /// Queues `msg` and wakes waiters.
    pub fn push(&self, msg: String) {
        self.lock().push(msg);
        self.notify.notify_waiters();
    }

    /// Returns and clears the queued messages, oldest first.
    pub fn drain(&self) -> Vec<String> {
        std::mem::take(&mut *self.lock())
    }

    /// Whether no message is queued.
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// Completes once at least one message is queued.
    pub async fn wait_nonempty(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !self.is_empty() {
                return;
            }
            notified.await;
        }
    }
}
