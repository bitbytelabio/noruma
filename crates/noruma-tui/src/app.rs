//! UI state and input handling, free of terminal I/O.

use std::collections::VecDeque;
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use noruma_harness::{Event, Inbox, TerminalReason};
use noruma_llm::types::Usage;
use noruma_tool::ask::Answer;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::{Block, BorderType, Borders};
use ratatui_textarea::TextArea;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::bridge::{AskRequest, BridgeEvent, PermissionReply, PermissionRequest};
use crate::driver::{AgentCmd, AgentMsg};
use crate::layout::is_wide;
use crate::osc::{BlockKind, MuxStatus};
use crate::plugin::{PluginAction, PluginCtx, PluginEvent, TuiTabPlugin};
use crate::theme::{ACCENT, MUTED};
use crate::transcript::Transcript;

const TOAST_FOR: Duration = Duration::from_secs(3);
const PAGE_LINES: u16 = 20;
/// A modal ignores answer keys until it has been on screen this long, so keys typed for
/// something else cannot approve a request the operator never saw.
pub(crate) const MODAL_ARM_DELAY: Duration = Duration::from_millis(400);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputMode {
    /// Keys navigate (the transcript, or the plugin tab).
    Normal,
    /// Keys edit the composer.
    Insert,
    /// A permission or question modal owns the keyboard.
    Modal,
}

pub(crate) enum Modal {
    Permission {
        req: PermissionRequest,
        scroll: u16,
        sub: PermSub,
    },
    Ask {
        req: AskRequest,
        cursor: usize,
        checked: Vec<bool>,
        /// Free-text answer editor, open after `o` (or always, for a question without options).
        other: Option<TextArea<'static>>,
    },
}

pub(crate) enum PermSub {
    Choose,
    DenyReason(TextArea<'static>),
    /// Input editor and the last JSON parse error.
    Edit(TextArea<'static>, Option<String>),
}

pub(crate) struct App {
    pub mode: InputMode,
    pub tab: usize,
    pub transcript: Transcript,
    pub composer: TextArea<'static>,
    pub pending: VecDeque<BridgeEvent>,
    pub modal: Option<Modal>,
    /// When the current modal starts taking answer keys; `None` until it is first drawn.
    pub modal_armed_at: Option<Instant>,
    pub busy: bool,
    pub usage: Usage,
    pub progress: Option<String>,
    pub last_reason: Option<TerminalReason>,
    pub had_error: bool,
    /// Message and the instant it expires.
    pub toast: Option<(String, Instant)>,
    pub show_thinking: bool,
    pub expand_tools: bool,
    pub scroll: u16,
    pub follow: bool,
    pub dock_open: bool,
    pub plugins: Vec<Box<dyn TuiTabPlugin>>,
    pub inbox: Arc<Inbox>,
    pub cmds: mpsc::UnboundedSender<AgentCmd>,
    /// Width of the last drawn frame; decides whether the dock fits.
    pub last_width: u16,
    pub dirty: bool,
    pub quit: bool,
}

pub(crate) fn composer_block(focused: bool) -> Block<'static> {
    Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(if focused { ACCENT } else { MUTED }))
        .title(" prompt ")
}

fn single_line(title: &'static str) -> TextArea<'static> {
    let mut ta = TextArea::default();
    ta.set_block(Block::new().borders(Borders::ALL).title(title));
    ta.set_cursor_line_style(Style::new());
    ta
}

fn pretty_json(raw: &str) -> String {
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| raw.to_owned())
}

impl App {
    pub(crate) fn new(
        plugins: Vec<Box<dyn TuiTabPlugin>>,
        inbox: Arc<Inbox>,
        cmds: mpsc::UnboundedSender<AgentCmd>,
    ) -> Self {
        Self {
            mode: InputMode::Insert,
            tab: 0,
            transcript: Transcript::default(),
            composer: Self::fresh_composer(),
            pending: VecDeque::new(),
            modal: None,
            modal_armed_at: None,
            busy: false,
            usage: Usage::default(),
            progress: None,
            last_reason: None,
            had_error: false,
            toast: None,
            show_thinking: false,
            expand_tools: false,
            scroll: 0,
            follow: true,
            dock_open: false,
            plugins,
            inbox,
            cmds,
            last_width: 0,
            dirty: true,
            quit: false,
        }
    }

    fn fresh_composer() -> TextArea<'static> {
        let mut ta = TextArea::default();
        ta.set_block(composer_block(true));
        ta.set_cursor_line_style(Style::new());
        ta
    }

    pub(crate) fn composer_visible(&self) -> bool {
        self.tab == 0 || (self.dock_open && self.wide())
    }

    fn wide(&self) -> bool {
        is_wide(Rect::new(0, 0, self.last_width, 1))
    }

    pub(crate) fn toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + TOAST_FOR));
        self.dirty = true;
    }

    /// Drops an expired toast; returns whether one was dropped.
    pub(crate) fn expire_toast(&mut self, now: Instant) -> bool {
        if self.toast.as_ref().is_some_and(|(_, until)| *until <= now) {
            self.toast = None;
            self.dirty = true;
            return true;
        }
        false
    }

    pub(crate) fn on_agent(&mut self, m: AgentMsg) {
        self.dirty = true;
        match m {
            AgentMsg::Event(Event::Usage(u)) => self.usage = u,
            AgentMsg::Event(Event::Progress(p)) => self.progress = Some(p),
            AgentMsg::Event(ev @ Event::ToolResult(_)) => {
                self.progress = None;
                self.transcript.apply(ev);
            }
            AgentMsg::Event(Event::Result(t)) => {
                self.last_reason = Some(t.reason);
                self.had_error = t.err.is_some();
                self.transcript.apply(Event::Result(t));
            }
            AgentMsg::Event(ev) => self.transcript.apply(ev),
            AgentMsg::TurnDone => {
                self.busy = false;
                self.progress = None;
            }
        }
    }

    pub(crate) fn on_bridge(&mut self, ev: BridgeEvent) {
        self.pending.push_back(ev);
        self.next_modal();
        self.dirty = true;
    }

    fn next_modal(&mut self) {
        if self.modal.is_none() {
            self.modal_armed_at = None;
            self.modal = self.pending.pop_front().map(|ev| match ev {
                BridgeEvent::Permission(req) => Modal::Permission {
                    req,
                    scroll: 0,
                    sub: PermSub::Choose,
                },
                BridgeEvent::Ask(req) => {
                    let n = req.question.options.len();
                    Modal::Ask {
                        req,
                        cursor: 0,
                        checked: vec![false; n],
                        other: (n == 0).then(|| single_line(" answer ")),
                    }
                }
            });
        }
        self.mode = if self.modal.is_some() {
            InputMode::Modal
        } else if self.tab == 0 {
            InputMode::Insert
        } else {
            InputMode::Normal
        };
    }

    pub(crate) fn on_plugin(&mut self, ev: PluginEvent) {
        if let Some(p) = ev.tab.checked_sub(1).and_then(|i| self.plugins.get_mut(i)) {
            self.dirty |= p.on_event(ev.payload);
        }
    }

    pub(crate) fn on_paste(&mut self, text: &str) {
        self.dirty = true;
        match self.mode {
            InputMode::Modal => match &mut self.modal {
                Some(Modal::Permission {
                    sub: PermSub::DenyReason(ta) | PermSub::Edit(ta, _),
                    ..
                })
                | Some(Modal::Ask {
                    other: Some(ta), ..
                }) => {
                    ta.insert_str(text);
                }
                _ => {}
            },
            InputMode::Insert if self.composer_visible() => {
                self.composer.insert_str(text);
            }
            _ if self.tab > 0 => {
                self.dirty = self.plugins[self.tab - 1].on_paste(text);
            }
            _ => {}
        }
    }

    pub(crate) fn on_key(&mut self, k: KeyEvent) {
        if k.kind != KeyEventKind::Press {
            return;
        }
        self.dirty = true;
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        match k.code {
            KeyCode::Char('q') if ctrl => {
                let _ = self.cmds.send(AgentCmd::Cancel);
                self.quit = true;
                return;
            }
            KeyCode::Char('c') if ctrl => {
                self.interrupt();
                return;
            }
            _ => {}
        }
        if self.mode == InputMode::Modal {
            self.modal_key(k);
            return;
        }
        if alt && let KeyCode::Char(c @ '1'..='9') = k.code {
            self.switch_tab(c as usize - '1' as usize);
            return;
        }
        if ctrl && k.code == KeyCode::Char(' ') && self.tab > 0 {
            if !self.wide() {
                self.toast("agent dock needs ≥110 columns");
            } else if self.dock_open {
                self.dock_open = false;
                self.mode = InputMode::Normal;
            } else {
                self.dock_open = true;
                self.mode = InputMode::Insert;
            }
            return;
        }
        if self.mode == InputMode::Insert && self.composer_visible() {
            self.insert_key(k, ctrl, alt);
            return;
        }
        if self.tab > 0 {
            let mut ctx = PluginCtx::new();
            if self.plugins[self.tab - 1].on_key(k, &mut ctx) {
                self.apply(ctx);
                return;
            }
        }
        self.normal_key(k);
    }

    fn insert_key(&mut self, k: KeyEvent, ctrl: bool, alt: bool) {
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);
        match k.code {
            KeyCode::Esc => self.mode = InputMode::Normal,
            KeyCode::Enter if alt || shift => self.composer.insert_newline(),
            KeyCode::Char('j') if ctrl => self.composer.insert_newline(),
            KeyCode::Enter if !ctrl => self.submit(),
            _ => {
                self.composer.input(k);
            }
        }
    }

    fn normal_key(&mut self, k: KeyEvent) {
        if let KeyCode::Char(c @ '1'..='9') = k.code {
            self.switch_tab(c as usize - '1' as usize);
            return;
        }
        if self.tab != 0 {
            self.dirty = false;
            return;
        }
        match k.code {
            KeyCode::Char('i') | KeyCode::Enter => self.mode = InputMode::Insert,
            KeyCode::Char('j') | KeyCode::Down => self.scroll_by(1),
            KeyCode::Char('k') | KeyCode::Up => self.scroll_by(-1),
            KeyCode::PageDown => self.scroll_by(i32::from(PAGE_LINES)),
            KeyCode::PageUp => self.scroll_by(-i32::from(PAGE_LINES)),
            KeyCode::Char('g') => {
                self.scroll = 0;
                self.follow = false;
            }
            KeyCode::Char('G') => self.follow = true,
            KeyCode::Char('t') => self.show_thinking = !self.show_thinking,
            KeyCode::Char('z') => self.expand_tools = !self.expand_tools,
            _ => self.dirty = false,
        }
    }

    fn scroll_by(&mut self, delta: i32) {
        self.follow = false;
        let next = i32::from(self.scroll).saturating_add(delta);
        self.scroll = u16::try_from(next.max(0)).unwrap_or(u16::MAX);
    }

    pub(crate) fn switch_tab(&mut self, n: usize) {
        if n <= self.plugins.len() {
            self.tab = n;
            self.mode = if n == 0 {
                InputMode::Insert
            } else {
                InputMode::Normal
            };
        }
    }

    /// Ctrl+C: cancel the turn, else clear the composer, else hint at Ctrl+Q.
    fn interrupt(&mut self) {
        if self.busy {
            self.cancel_turn();
        } else if self.mode == InputMode::Insert
            && self.composer_visible()
            && !self.composer.is_empty()
        {
            self.composer = Self::fresh_composer();
        } else {
            self.toast("Ctrl+Q to quit");
        }
    }

    /// Cancels the running turn; dropping queued requests denies approvals and skips questions.
    fn cancel_turn(&mut self) {
        let _ = self.cmds.send(AgentCmd::Cancel);
        self.pending.clear();
        self.modal = None;
        self.mode = if self.tab == 0 {
            InputMode::Insert
        } else {
            InputMode::Normal
        };
    }

    fn apply(&mut self, ctx: PluginCtx) {
        for action in ctx.into_actions() {
            match action {
                PluginAction::InsertComposer(s) => {
                    self.composer.insert_str(s);
                }
                PluginAction::FocusComposer => {
                    if self.wide() && self.tab > 0 {
                        self.dock_open = true;
                        self.mode = InputMode::Insert;
                    } else {
                        self.switch_tab(0);
                    }
                }
                PluginAction::PushInbox(s) => {
                    self.inbox.push(s);
                    self.toast("queued for the agent");
                }
                PluginAction::Toast(s) => self.toast(s),
                PluginAction::ActivateTab(title) => {
                    match self.plugins.iter().position(|p| p.title() == title) {
                        Some(i) => self.switch_tab(i + 1),
                        None => self.toast(format!("no tab {title}")),
                    }
                }
            }
        }
    }

    pub(crate) fn submit(&mut self) {
        let text = self.composer.lines().join("\n").trim().to_owned();
        if text.is_empty() {
            return;
        }
        // A single word like `/quit` is a command; `/etc/hosts …` is a prompt.
        let first = text.split_whitespace().next().unwrap_or_default();
        if let Some(cmd) = first.strip_prefix('/')
            && !cmd.contains('/')
        {
            match cmd {
                "quit" => {
                    let _ = self.cmds.send(AgentCmd::Cancel);
                    self.quit = true;
                }
                "cancel" if self.busy => self.cancel_turn(),
                "cancel" => self.toast("nothing to cancel"),
                _ => {
                    self.toast(format!("unknown command /{cmd}"));
                    return;
                }
            }
            self.composer = Self::fresh_composer();
            return;
        }
        if self.busy {
            self.inbox.push(text.clone());
            self.transcript.push_user(text, true);
        } else {
            self.transcript.push_user(text.clone(), false);
            let _ = self.cmds.send(AgentCmd::Prompt(text));
            self.busy = true;
            self.last_reason = None;
            self.had_error = false;
        }
        self.composer = Self::fresh_composer();
        self.follow = true;
    }

    fn modal_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let armed = self.modal_armed_at.is_some_and(|at| Instant::now() >= at);
        let scroll_key = matches!(
            k.code,
            KeyCode::Char('j' | 'k') | KeyCode::Up | KeyCode::Down
        );
        if !armed && !scroll_key {
            self.dirty = false;
            return;
        }
        let Some(modal) = &mut self.modal else {
            self.next_modal();
            return;
        };
        match modal {
            Modal::Permission { req, scroll, sub } => {
                let reply = match sub {
                    PermSub::Choose => match k.code {
                        KeyCode::Char('y') => Some(PermissionReply::AllowOnce),
                        KeyCode::Char('a') => Some(PermissionReply::AllowSession),
                        KeyCode::Char('n') => {
                            *sub = PermSub::DenyReason(single_line(
                                " reason (Enter to deny, Esc back) ",
                            ));
                            None
                        }
                        KeyCode::Char('e') => {
                            let mut ta = TextArea::from(pretty_json(&req.input).lines());
                            ta.set_block(
                                Block::new()
                                    .borders(Borders::ALL)
                                    .title(" edit input (Ctrl+S apply, Esc back) "),
                            );
                            *sub = PermSub::Edit(ta, None);
                            None
                        }
                        KeyCode::Char('j') | KeyCode::Down => {
                            *scroll = scroll.saturating_add(1);
                            None
                        }
                        KeyCode::Char('k') | KeyCode::Up => {
                            *scroll = scroll.saturating_sub(1);
                            None
                        }
                        _ => None,
                    },
                    PermSub::DenyReason(ta) => match k.code {
                        KeyCode::Enter => Some(PermissionReply::Deny(
                            ta.lines().join(" ").trim().to_owned(),
                        )),
                        KeyCode::Esc => {
                            *sub = PermSub::Choose;
                            None
                        }
                        _ => {
                            ta.input(k);
                            None
                        }
                    },
                    PermSub::Edit(ta, err) => match k.code {
                        KeyCode::Char('s') if ctrl => {
                            match serde_json::from_str::<Value>(&ta.lines().join("\n")) {
                                Ok(v) => Some(PermissionReply::Edit(v.to_string())),
                                Err(e) => {
                                    *err = Some(e.to_string());
                                    None
                                }
                            }
                        }
                        KeyCode::Esc => {
                            *sub = PermSub::Choose;
                            None
                        }
                        _ => {
                            ta.input(k);
                            None
                        }
                    },
                };
                if let Some(reply) = reply {
                    self.resolve_permission(reply);
                }
            }
            Modal::Ask {
                req,
                cursor,
                checked,
                other,
            } => {
                let options = &req.question.options;
                let answer = if let Some(ta) = other {
                    match k.code {
                        KeyCode::Enter => {
                            let text = ta.lines().join("\n").trim().to_owned();
                            Some(Answer {
                                selected: if text.is_empty() { vec![] } else { vec![text] },
                            })
                        }
                        KeyCode::Esc if !options.is_empty() => {
                            *other = None;
                            None
                        }
                        KeyCode::Esc => Some(Answer::default()),
                        _ => {
                            ta.input(k);
                            None
                        }
                    }
                } else {
                    match k.code {
                        KeyCode::Char('j') | KeyCode::Down => {
                            *cursor = (*cursor + 1).min(options.len().saturating_sub(1));
                            None
                        }
                        KeyCode::Char('k') | KeyCode::Up => {
                            *cursor = cursor.saturating_sub(1);
                            None
                        }
                        KeyCode::Char(' ') if req.question.multi_select => {
                            if let Some(c) = checked.get_mut(*cursor) {
                                *c = !*c;
                            }
                            None
                        }
                        KeyCode::Enter => {
                            let mut selected: Vec<String> = if req.question.multi_select {
                                options
                                    .iter()
                                    .zip(checked.iter())
                                    .filter(|(_, c)| **c)
                                    .map(|(o, _)| o.label.clone())
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            if selected.is_empty()
                                && let Some(o) = options.get(*cursor)
                            {
                                selected.push(o.label.clone());
                            }
                            Some(Answer { selected })
                        }
                        KeyCode::Char('o') => {
                            *other = Some(single_line(" other answer (Enter, Esc back) "));
                            None
                        }
                        KeyCode::Esc => Some(Answer::default()),
                        _ => None,
                    }
                };
                if let Some(answer) = answer
                    && let Some(Modal::Ask { req, .. }) = self.modal.take()
                {
                    let _ = req.reply.send(answer);
                    self.next_modal();
                }
            }
        }
    }

    fn resolve_permission(&mut self, reply: PermissionReply) {
        let Some(Modal::Permission { req, .. }) = self.modal.take() else {
            return;
        };
        if reply == PermissionReply::AllowSession {
            for ev in mem::take(&mut self.pending) {
                match ev {
                    BridgeEvent::Permission(p) if p.tool == req.tool => {
                        let _ = p.reply.send(PermissionReply::AllowSession);
                    }
                    other => self.pending.push_back(other),
                }
            }
        }
        let _ = req.reply.send(reply);
        self.next_modal();
    }

    pub(crate) fn status(&self) -> (MuxStatus, Option<String>) {
        match &self.modal {
            Some(Modal::Permission { req, .. }) => {
                return (
                    MuxStatus::Blocked(BlockKind::Permission),
                    Some(format!("Approve {}", req.tool)),
                );
            }
            Some(Modal::Ask { req, .. }) => {
                return (
                    MuxStatus::Blocked(BlockKind::Question),
                    Some(req.question.question.clone()),
                );
            }
            None => {}
        }
        if self.busy {
            return (MuxStatus::Working, None);
        }
        if let Some(m) = self.plugins.iter().find_map(|p| p.attention()) {
            return (MuxStatus::Blocked(BlockKind::Permission), Some(m));
        }
        match self.last_reason {
            Some(r) if r.is_aborted() => (MuxStatus::Idle, None),
            Some(r) if r != TerminalReason::Completed || self.had_error => {
                (MuxStatus::Error, Some(r.as_str().to_owned()))
            }
            Some(_) => (MuxStatus::Done, None),
            None => (MuxStatus::Idle, None),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::any::Any;

    use crossterm::event::KeyEventState;
    use noruma_permission::PermissionMode;
    use ratatui::Frame;
    use tokio::sync::oneshot;

    use super::*;

    pub(crate) fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    pub(crate) fn ctrl(c: char) -> KeyEvent {
        KeyEvent {
            code: KeyCode::Char(c),
            modifiers: KeyModifiers::CONTROL,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        }
    }

    pub(crate) fn app(
        plugins: Vec<Box<dyn TuiTabPlugin>>,
    ) -> (App, mpsc::UnboundedReceiver<AgentCmd>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (App::new(plugins, Inbox::new(), tx), rx)
    }

    pub(crate) fn type_str(app: &mut App, s: &str) {
        for c in s.chars() {
            app.on_key(key(KeyCode::Char(c)));
        }
    }

    pub(crate) fn permission(tool: &str) -> (BridgeEvent, oneshot::Receiver<PermissionReply>) {
        let (reply, rx) = oneshot::channel();
        let ev = BridgeEvent::Permission(PermissionRequest {
            tool: tool.into(),
            input: r#"{"command":"ls"}"#.into(),
            mode: PermissionMode::Default,
            reply,
        });
        (ev, rx)
    }

    /// Marks the open modal as shown long enough to take answers.
    pub(crate) fn arm(app: &mut App) {
        app.modal_armed_at = Some(Instant::now());
    }

    fn prompt_text(cmd: Option<AgentCmd>) -> Option<String> {
        match cmd {
            Some(AgentCmd::Prompt(t)) => Some(t),
            _ => None,
        }
    }

    #[test]
    fn enter_prompts_when_idle_and_steers_when_busy() {
        let (mut app, mut rx) = app(Vec::new());
        type_str(&mut app, "hi");
        app.on_key(key(KeyCode::Enter));
        assert_eq!(prompt_text(rx.try_recv().ok()), Some("hi".into()));
        assert!(app.busy);
        assert!(app.composer.is_empty());

        type_str(&mut app, "x");
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.inbox.drain(), ["x"]);
        assert!(
            rx.try_recv().is_err(),
            "a busy session gets no second prompt"
        );

        app.on_agent(AgentMsg::TurnDone);
        assert!(!app.busy);
    }

    #[test]
    fn permission_modal_blocks_and_y_allows_once() {
        let (mut app, _rx) = app(Vec::new());
        let (ev, mut reply) = permission("Bash");
        app.on_bridge(ev);
        assert_eq!(app.mode, InputMode::Modal);
        app.on_key(key(KeyCode::Char('y')));
        assert!(reply.try_recv().is_err(), "an unseen modal takes no answer");
        arm(&mut app);
        assert_eq!(
            app.status(),
            (
                MuxStatus::Blocked(BlockKind::Permission),
                Some("Approve Bash".into())
            )
        );
        app.on_key(key(KeyCode::Char('y')));
        assert_eq!(reply.try_recv(), Ok(PermissionReply::AllowOnce));
        assert_eq!(app.mode, InputMode::Insert);
        assert!(app.modal.is_none());
    }

    #[test]
    fn allow_session_resolves_queued_requests_of_the_same_tool() {
        let (mut app, _rx) = app(Vec::new());
        let (a, mut ra) = permission("Bash");
        let (b, mut rb) = permission("Bash");
        let (c, mut rc) = permission("Write");
        app.on_bridge(a);
        app.on_bridge(b);
        app.on_bridge(c);
        arm(&mut app);
        app.on_key(key(KeyCode::Char('a')));
        assert_eq!(ra.try_recv(), Ok(PermissionReply::AllowSession));
        assert_eq!(rb.try_recv(), Ok(PermissionReply::AllowSession));
        assert!(rc.try_recv().is_err(), "Write still waits");
        assert!(matches!(&app.modal, Some(Modal::Permission { req, .. }) if req.tool == "Write"));
        assert!(
            app.modal_armed_at.is_none(),
            "the next modal waits to be drawn"
        );
    }

    #[test]
    fn deny_reason_and_edit_input() {
        let (mut app, _rx) = app(Vec::new());
        let (ev, mut reply) = permission("Bash");
        app.on_bridge(ev);
        arm(&mut app);
        app.on_key(key(KeyCode::Char('n')));
        type_str(&mut app, "no");
        app.on_key(key(KeyCode::Enter));
        assert_eq!(reply.try_recv(), Ok(PermissionReply::Deny("no".into())));

        let (ev, mut reply) = permission("Bash");
        app.on_bridge(ev);
        arm(&mut app);
        app.on_key(key(KeyCode::Char('e')));
        app.on_paste("garbage");
        app.on_key(ctrl('s'));
        assert!(matches!(
            &app.modal,
            Some(Modal::Permission {
                sub: PermSub::Edit(_, Some(_)),
                ..
            })
        ));
        if let Some(Modal::Permission {
            sub: PermSub::Edit(ta, _),
            ..
        }) = &mut app.modal
        {
            *ta = TextArea::from([r#"{ "command": "pwd" }"#]);
        }
        app.on_key(ctrl('s'));
        assert_eq!(
            reply.try_recv(),
            Ok(PermissionReply::Edit(r#"{"command":"pwd"}"#.into()))
        );
    }

    #[test]
    fn ctrl_c_while_busy_cancels_and_drops_pending_replies() {
        let (mut app, mut rx) = app(Vec::new());
        type_str(&mut app, "go");
        app.on_key(key(KeyCode::Enter));
        let _ = rx.try_recv();
        let (ev, mut reply) = permission("Bash");
        app.on_bridge(ev);
        app.on_key(ctrl('c'));
        assert!(matches!(rx.try_recv(), Ok(AgentCmd::Cancel)));
        assert!(matches!(
            reply.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
        assert_eq!(app.mode, InputMode::Insert);
    }

    struct Stub;

    impl TuiTabPlugin for Stub {
        fn title(&self) -> &str {
            "Stub"
        }
        fn start(&mut self, _events: crate::PluginSender) {}
        fn on_event(&mut self, _payload: Box<dyn Any + Send>) -> bool {
            false
        }
        fn on_key(&mut self, key: KeyEvent, ctx: &mut PluginCtx) -> bool {
            if key.code == KeyCode::Char('a') {
                ctx.insert_composer("kage://flow/1 ");
                return true;
            }
            false
        }
        fn render(&mut self, _frame: &mut Frame<'_>, _area: Rect, _wide: bool) {}
    }

    #[test]
    fn plugin_actions_reach_the_composer_and_digits_fall_through() {
        let (mut app, _rx) = app(vec![Box::new(Stub)]);
        app.on_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::ALT));
        assert_eq!((app.tab, app.mode), (1, InputMode::Normal));
        app.on_key(key(KeyCode::Char('a')));
        assert_eq!(app.composer.lines(), ["kage://flow/1 "]);
        app.on_key(key(KeyCode::Char('1')));
        assert_eq!((app.tab, app.mode), (0, InputMode::Insert));
    }

    #[test]
    fn slash_commands() {
        let (mut app, mut rx) = app(Vec::new());
        type_str(&mut app, "/nope");
        app.on_key(key(KeyCode::Enter));
        assert!(app.toast.as_ref().is_some_and(|(t, _)| t.contains("/nope")));
        assert_eq!(app.composer.lines(), ["/nope"], "kept for fixing");
        app.composer = App::fresh_composer();
        type_str(&mut app, "/etc/hosts");
        app.on_key(key(KeyCode::Enter));
        assert_eq!(prompt_text(rx.try_recv().ok()), Some("/etc/hosts".into()));
        app.on_agent(AgentMsg::TurnDone);
        type_str(&mut app, "/quit");
        app.on_key(key(KeyCode::Enter));
        assert!(app.quit);
    }
}
