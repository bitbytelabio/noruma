//! `AutoLearnController`: turn-level tool counting, exact 6-step significance & mode gating,
//! and serialized single-flight background capture coalescing (`in_flight` / `pending`), ported
//! directly from `packages/coding-agent/src/autolearn/controller.ts`.

use std::sync::{Arc, Mutex};

use noruma_harness::event::{REASON_ABORTED_STREAMING, REASON_ABORTED_TOOLS};
use noruma_llm::context::{BoxFuture, CancelFn, Ctx};
use tokio::sync::Notify;
use tracing::warn;

use crate::capture::{CaptureSnapshot, run_capture_turn};
use crate::config::LiveAutoLearnSettings;

/// Custom capture executor hook (defaults to [`run_capture_turn`], overridable in tests).
pub type CaptureExecutor = Arc<
    dyn for<'a> Fn(&'a Ctx, CaptureSnapshot, i64) -> BoxFuture<'a, Result<(), String>>
        + Send
        + Sync,
>;

/// End-of-turn signal handed to [`AutoLearnController::on_turn_end`].
#[derive(Clone, Debug, Default)]
pub struct TurnEndSignal {
    /// Terminal reason emitted by `noruma-harness::query`.
    pub terminal_reason: String,
    /// Whether plan mode is active at turn end.
    pub in_plan_mode: bool,
    /// Whether goal mode is active at turn end.
    pub in_goal_mode: bool,
}

impl TurnEndSignal {
    pub fn is_aborted(&self) -> bool {
        self.terminal_reason == REASON_ABORTED_STREAMING
            || self.terminal_reason == REASON_ABORTED_TOOLS
    }
}

struct State {
    tool_calls: usize,
    turn_started_in_goal_mode: bool,
    capture_in_flight: bool,
    capture_pending: Option<CaptureSnapshot>,
    cancelled: bool,
    active_cancel: Option<CancelFn>,
}

/// Manages automated post-turn knowledge capture for a top-level session.
pub struct AutoLearnController {
    settings: LiveAutoLearnSettings,
    executor: CaptureExecutor,
    state: Arc<Mutex<State>>,
    idle_notify: Arc<Notify>,
}

impl AutoLearnController {
    /// Creates a controller backed by the default prompt-cache-preserving [`run_capture_turn`].
    pub fn new(settings: LiveAutoLearnSettings) -> Arc<Self> {
        let exec: CaptureExecutor = Arc::new(|ctx, snap, max_turns| {
            Box::pin(async move { run_capture_turn(ctx, snap, max_turns).await })
        });
        Self::with_executor(settings, exec)
    }

    /// Creates a controller with a custom capture executor (for unit tests or custom runtimes).
    pub fn with_executor(settings: LiveAutoLearnSettings, executor: CaptureExecutor) -> Arc<Self> {
        Arc::new(Self {
            settings,
            executor,
            state: Arc::new(Mutex::new(State {
                tool_calls: 0,
                turn_started_in_goal_mode: false,
                capture_in_flight: false,
                capture_pending: None,
                cancelled: false,
                active_cancel: None,
            })),
            idle_notify: Arc::new(Notify::new()),
        })
    }

    pub fn settings(&self) -> &LiveAutoLearnSettings {
        &self.settings
    }

    /// Called at `agent_start` (start of a top-level `Session::prompt`), capturing goal-mode state
    /// before any tool can complete or drop the goal mid-turn.
    pub fn on_turn_start(&self, in_goal_mode: bool) {
        let mut g = self.state.lock().expect("autolearn controller lock");
        g.tool_calls = 0;
        g.turn_started_in_goal_mode = in_goal_mode;
    }

    /// Called on every `KIND_TOOL_RESULT` event during the turn.
    pub fn on_tool_result(&self) {
        let mut g = self.state.lock().expect("autolearn controller lock");
        g.tool_calls = g.tool_calls.saturating_add(1);
    }

    /// Evaluates the 6-step OMP gating pipeline on turn completion and schedules at most one
    /// serialized background capture run (coalescing newer stops into `capture_pending`).
    ///
    /// Returns `true` if a capture was started or queued.
    pub fn on_turn_end(
        self: &Arc<Self>,
        signal: &TurnEndSignal,
        build_snapshot: impl FnOnce() -> CaptureSnapshot,
    ) -> bool {
        // Snapshot & reset per-turn counters atomically regardless of gating outcome so below-threshold,
        // disabled, aborted, or plan-mode turns never accumulate into later turns.
        let (tool_calls, started_in_goal_mode) = {
            let mut g = self.state.lock().expect("autolearn controller lock");
            let tc = g.tool_calls;
            let gm = g.turn_started_in_goal_mode;
            g.tool_calls = 0;
            g.turn_started_in_goal_mode = false;
            (tc, gm)
        };

        // Gate 1: Never capture an aborted turn.
        if signal.is_aborted() {
            return false;
        }
        let cfg = self.settings.snapshot();
        // Gate 2: Honor live `autolearn.enabled` value.
        if !cfg.enabled {
            return false;
        }
        // Gate 3: Minimum completed tool calls in this turn.
        if tool_calls < cfg.min_tool_calls {
            return false;
        }
        // Gate 4: Never interrupt plan-mode review.
        if signal.in_plan_mode {
            return false;
        }
        // Gate 5: Never divert a goal loop (either started in goal mode or still in goal mode).
        if started_in_goal_mode || signal.in_goal_mode {
            return false;
        }
        // Gate 6: Passive mode (`auto_continue == false`) relies strictly on standing guidance
        // to keep provider prompt-cache prefixes intact.
        if !cfg.auto_continue {
            return false;
        }

        let snapshot = build_snapshot();
        let should_spawn = {
            let mut g = self.state.lock().expect("autolearn controller lock");
            if g.cancelled {
                return false;
            }
            if g.capture_in_flight {
                // Coalesce newer eligible stop into a single pending rerun.
                g.capture_pending = Some(snapshot);
                return true;
            }
            g.capture_in_flight = true;
            true
        };

        if should_spawn {
            if tokio::runtime::Handle::try_current().is_err() {
                warn!("autolearn capture skipped: no active tokio runtime");
                let mut g = self.state.lock().expect("autolearn controller lock");
                g.capture_in_flight = false;
                g.capture_pending = None;
                self.idle_notify.notify_waiters();
                return false;
            }
            self.spawn_capture_loop(snapshot, cfg.max_capture_turns);
        }
        true
    }

    fn spawn_capture_loop(self: &Arc<Self>, first_snapshot: CaptureSnapshot, max_turns: i64) {
        struct InFlightGuard {
            ctrl: Arc<AutoLearnController>,
            armed: bool,
        }
        impl Drop for InFlightGuard {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let mut g = self.ctrl.state.lock().unwrap_or_else(|e| e.into_inner());
                g.active_cancel = None;
                g.capture_pending = None;
                g.capture_in_flight = false;
                drop(g);
                self.ctrl.idle_notify.notify_waiters();
            }
        }

        let ctrl = Arc::clone(self);
        tokio::spawn(async move {
            let mut guard = InFlightGuard {
                ctrl: Arc::clone(&ctrl),
                armed: true,
            };
            let mut next = Some(first_snapshot);
            while let Some(snapshot) = next {
                let (ctx, cancel) = Ctx::background().with_cancel();
                {
                    let mut g = ctrl.state.lock().expect("autolearn controller lock");
                    if g.cancelled {
                        g.capture_in_flight = false;
                        g.capture_pending = None;
                        g.active_cancel = None;
                        guard.armed = false;
                        drop(g);
                        ctrl.idle_notify.notify_waiters();
                        return;
                    }
                    g.active_cancel = Some(cancel);
                }

                let turns = {
                    let cur = ctrl.settings.snapshot().max_capture_turns;
                    if cur > 0 { cur } else { max_turns }
                };
                if let Err(err) = (ctrl.executor)(&ctx, snapshot, turns).await {
                    warn!("autolearn capture failed: {err}");
                }

                let mut g = ctrl.state.lock().expect("autolearn controller lock");
                g.active_cancel = None;
                if g.cancelled {
                    g.capture_pending = None;
                    g.capture_in_flight = false;
                    guard.armed = false;
                    drop(g);
                    ctrl.idle_notify.notify_waiters();
                    return;
                }
                if let Some(pending) = g.capture_pending.take() {
                    next = Some(pending);
                } else {
                    g.capture_in_flight = false;
                    guard.armed = false;
                    drop(g);
                    ctrl.idle_notify.notify_waiters();
                    next = None;
                }
            }
        });
    }

    /// Waits until any in-flight and coalesced pending background capture turns finish.
    pub async fn flush(&self) {
        loop {
            let mut notified = std::pin::pin!(self.idle_notify.notified());
            notified.as_mut().enable();
            {
                let g = self.state.lock().expect("autolearn controller lock");
                if !g.capture_in_flight && g.capture_pending.is_none() {
                    return;
                }
            }
            notified.await;
        }
    }

    /// Cancels any active or queued background captures (called on `Session::close`).
    pub fn cancel(&self) {
        let cancel = {
            let mut g = self.state.lock().expect("autolearn controller lock");
            g.cancelled = true;
            g.capture_pending = None;
            g.active_cancel.take()
        };
        if let Some(c) = cancel {
            c.cancel();
        }
        self.idle_notify.notify_waiters();
    }

    /// Resets per-turn counters (called on `Session::reset`).
    pub fn reset_turn(&self) {
        let mut g = self.state.lock().expect("autolearn controller lock");
        g.tool_calls = 0;
        g.turn_started_in_goal_mode = false;
    }
}
