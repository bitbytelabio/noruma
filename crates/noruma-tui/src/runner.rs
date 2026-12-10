//! Terminal setup, the event loop and teardown.

use std::io::{self, Write as _};
use std::time::{Duration, Instant};

use crossterm::event::{
    DisableBracketedPaste, EnableBracketedPaste, Event as TermEvent, EventStream,
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::terminal::{
    BeginSynchronizedUpdate, EndSynchronizedUpdate, supports_keyboard_enhancement,
};
use crossterm::{execute, queue};
use futures::StreamExt as _;
use noruma_agentcore::Session;
use ratatui::DefaultTerminal;
use tokio::sync::mpsc;
use tokio::time::MissedTickBehavior;

use crate::app::App;
use crate::bridge::{Bridge, BridgeEvent};
use crate::driver::{AgentMsg, spawn_driver};
use crate::osc::{self, MuxStatus};
use crate::plugin::{PluginEvent, PluginSender, TuiTabPlugin};
use crate::render;

const FRAME: Duration = Duration::from_millis(16);
const DRIVER_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// Errors ending [`TuiRunner::run`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TuiError {
    #[error("terminal I/O: {0}")]
    Io(#[from] io::Error),
}

/// Full-screen UI for one session.
pub struct TuiRunner {
    session: Session,
    bridge: Bridge,
    plugins: Vec<Box<dyn TuiTabPlugin>>,
}

impl TuiRunner {
    /// `session` must have been built with `bridge.can_use_tool()`, `bridge.ask_user()` and
    /// `bridge.inbox()` in its `Options`; otherwise approvals, questions and steering never reach
    /// the UI.
    #[must_use]
    pub fn new(session: Session, bridge: Bridge) -> Self {
        Self {
            session,
            bridge,
            plugins: Vec::new(),
        }
    }

    /// Adds a tab after the Agent tab and the tabs added before it.
    #[must_use]
    pub fn plugin(mut self, p: Box<dyn TuiTabPlugin>) -> Self {
        self.plugins.push(p);
        self
    }

    /// Takes over the terminal until the operator quits (Ctrl+Q or `/quit`), then restores it and
    /// closes the session. Fails without starting the session when the terminal cannot enter raw
    /// mode (e.g. stdout is not a TTY).
    ///
    /// # Panics
    ///
    /// Panics if the bridge's events were already taken, which only the runner does.
    pub async fn run(self) -> Result<(), TuiError> {
        let Self {
            session,
            bridge,
            mut plugins,
        } = self;
        let mut terminal = match ratatui::try_init() {
            Ok(t) => t,
            Err(e) => {
                ratatui::restore();
                return Err(e.into());
            }
        };
        let (cmds, agent_rx, driver) = spawn_driver(session);
        let bridge_rx = bridge
            .take_events()
            .expect("TuiRunner::run consumes the bridge once");
        // Kept alive for the whole loop so `plugin_rx` never reports closed.
        let (sender, plugin_rx) = PluginSender::channel();
        for (i, p) in plugins.iter_mut().enumerate() {
            p.start(sender.for_tab(i + 1));
        }
        let mut app = App::new(plugins, bridge.inbox(), cmds);

        let mut stdout = io::stdout();
        let _ = execute!(stdout, EnableBracketedPaste);
        let keyboard_flags = supports_keyboard_enhancement().unwrap_or(false)
            && execute!(
                stdout,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )
            .is_ok();

        let result = event_loop(&mut terminal, &mut app, agent_rx, bridge_rx, plugin_rx).await;

        let _ = stdout.write_all(osc::CLEAR.as_bytes());
        if keyboard_flags {
            let _ = execute!(stdout, PopKeyboardEnhancementFlags);
        }
        let _ = execute!(stdout, DisableBracketedPaste);
        ratatui::restore();
        // Dropping the command sender cancels a running turn and closes the session.
        drop(app);
        drop(sender);
        let _ = tokio::time::timeout(DRIVER_CLOSE_TIMEOUT, driver).await;
        result
    }
}

async fn event_loop(
    terminal: &mut DefaultTerminal,
    app: &mut App,
    mut agent_rx: mpsc::UnboundedReceiver<AgentMsg>,
    mut bridge_rx: mpsc::UnboundedReceiver<BridgeEvent>,
    mut plugin_rx: mpsc::UnboundedReceiver<PluginEvent>,
) -> Result<(), TuiError> {
    let mut stdout = io::stdout();
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(FRAME);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut last_status: Option<(MuxStatus, Option<String>)> = None;
    while !app.quit {
        tokio::select! {
            ev = events.next() => match ev {
                Some(Ok(TermEvent::Key(k))) => app.on_key(k),
                Some(Ok(TermEvent::Paste(s))) => app.on_paste(&s),
                Some(Ok(TermEvent::Resize(..))) => app.dirty = true,
                Some(Ok(_)) => {}
                Some(Err(_)) | None => app.quit = true,
            },
            Some(m) = agent_rx.recv() => app.on_agent(m),
            Some(ev) = bridge_rx.recv() => app.on_bridge(ev),
            Some(ev) = plugin_rx.recv() => app.on_plugin(ev),
            _ = tick.tick() => {
                app.expire_toast(Instant::now());
                if app.dirty {
                    queue!(stdout, BeginSynchronizedUpdate)?;
                    terminal.draw(|f| render::draw(f, app))?;
                    execute!(stdout, EndSynchronizedUpdate)?;
                    app.dirty = false;
                }
                let status = app.status();
                if last_status.as_ref() != Some(&status) {
                    stdout.write_all(osc::encode_status(status.0, status.1.as_deref()).as_bytes())?;
                    stdout.flush()?;
                    last_status = Some(status);
                }
            }
        }
    }
    Ok(())
}
