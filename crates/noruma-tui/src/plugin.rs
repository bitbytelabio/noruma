//! Tab plugin API: extra tabs beside the Agent tab.

use std::any::Any;

use crossterm::event::KeyEvent;
use ratatui::Frame;
use ratatui::layout::Rect;
use tokio::sync::mpsc;

/// A payload a plugin's feeder sent, routed back to that plugin's [`TuiTabPlugin::on_event`].
#[non_exhaustive]
pub struct PluginEvent {
    /// Tab index (0 is the Agent tab, plugin `i` is tab `i + 1`).
    pub tab: usize,
    pub payload: Box<dyn Any + Send>,
}

/// Sends payloads from background tasks to one plugin tab.
#[derive(Clone)]
pub struct PluginSender {
    tab: usize,
    tx: mpsc::UnboundedSender<PluginEvent>,
}

impl PluginSender {
    /// A sender addressing tab 0 and the receiver the UI loop reads.
    #[must_use]
    pub fn channel() -> (PluginSender, mpsc::UnboundedReceiver<PluginEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (PluginSender { tab: 0, tx }, rx)
    }

    /// The same channel, addressing `tab`.
    #[must_use]
    pub fn for_tab(&self, tab: usize) -> PluginSender {
        PluginSender {
            tab,
            tx: self.tx.clone(),
        }
    }

    /// Returns `false` once the UI is gone, so feeders can exit.
    pub fn send(&self, payload: impl Any + Send) -> bool {
        self.tx
            .send(PluginEvent {
                tab: self.tab,
                payload: Box::new(payload),
            })
            .is_ok()
    }

    /// Whether the UI is gone; lets polling feeders exit without sending.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

/// A request from a plugin to the runner.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PluginAction {
    /// Insert text at the composer cursor.
    InsertComposer(String),
    /// Focus the composer: the docked one when wide, else the Agent tab.
    FocusComposer,
    /// Queue a steering message for the agent.
    PushInbox(String),
    /// Show a short status-bar message.
    Toast(String),
    /// Switch to the tab whose [`TuiTabPlugin::title`] equals this.
    ActivateTab(String),
}

/// Collects the actions a plugin requests while handling a key.
#[derive(Debug, Default)]
pub struct PluginCtx {
    actions: Vec<PluginAction>,
}

impl PluginCtx {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_composer(&mut self, s: impl Into<String>) {
        self.actions.push(PluginAction::InsertComposer(s.into()));
    }

    pub fn focus_composer(&mut self) {
        self.actions.push(PluginAction::FocusComposer);
    }

    pub fn push_inbox(&mut self, s: impl Into<String>) {
        self.actions.push(PluginAction::PushInbox(s.into()));
    }

    pub fn toast(&mut self, s: impl Into<String>) {
        self.actions.push(PluginAction::Toast(s.into()));
    }

    pub fn activate_tab(&mut self, title: impl Into<String>) {
        self.actions.push(PluginAction::ActivateTab(title.into()));
    }

    /// Actions requested so far, in order.
    #[must_use]
    pub fn actions(&self) -> &[PluginAction] {
        &self.actions
    }

    pub(crate) fn into_actions(self) -> Vec<PluginAction> {
        self.actions
    }
}

/// One tab of the UI. Methods run on the UI task and must not block; slow work belongs in tasks
/// spawned from [`TuiTabPlugin::start`] that report through the [`PluginSender`].
pub trait TuiTabPlugin: Send {
    /// Stable tab title; [`PluginAction::ActivateTab`] matches it exactly.
    fn title(&self) -> &str;
    /// Short status-bar badge, e.g. `"HOLD:1 4s"`.
    fn badge(&self) -> Option<String> {
        None
    }
    /// Something needs the operator; reported as OSC 7501 blocked while the agent is idle or done.
    fn attention(&self) -> Option<String> {
        None
    }
    /// Called once before the loop; spawn feeders that `send` payloads.
    fn start(&mut self, events: PluginSender);
    /// A payload this plugin's feeders sent; returns whether to redraw.
    fn on_event(&mut self, payload: Box<dyn Any + Send>) -> bool;
    /// Returns whether the key was consumed (consumed keys redraw). Unconsumed keys fall back to
    /// the runner's navigation (digits switch tabs).
    fn on_key(&mut self, key: KeyEvent, ctx: &mut PluginCtx) -> bool;
    /// Bracketed paste while the tab has focus; returns whether it was consumed.
    fn on_paste(&mut self, _text: &str) -> bool {
        false
    }
    /// Draws the tab body; `wide` is the runner's ≥110-column layout flag.
    fn render(&mut self, frame: &mut Frame<'_>, area: Rect, wide: bool);
}
