//! Repeater tab: edit a recorded request as raw HTTP/1 and replay it.

use std::any::Any;

use kage_proxy::SnippetFormat;
use noruma_llm::context::Ctx;
use noruma_tui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use noruma_tui::ratatui::Frame;
use noruma_tui::ratatui::layout::{Constraint, Layout, Rect};
use noruma_tui::ratatui::style::{Color, Modifier, Style};
use noruma_tui::ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use noruma_tui::ratatui_textarea::TextArea;
use noruma_tui::{PluginCtx, PluginSender, TuiTabPlugin};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::runtime::KageHandle;
use crate::tools::repeater::replay_raw;

enum RepeaterMsg {
    /// Proxy asked to load this flow.
    Load(String),
    Loaded {
        id: String,
        raw: String,
    },
    Done(Result<String, String>),
}

pub(crate) struct RepeaterTab {
    h: KageHandle,
    tx: Option<PluginSender>,
    from_proxy: Option<UnboundedReceiver<String>>,
    base_id: Option<String>,
    editor: TextArea<'static>,
    editing: bool,
    response: Option<Result<String, String>>,
    sending: bool,
    /// The flow the last replay recorded.
    last_flow: Option<String>,
    resp_scroll: u16,
    /// How the loaded body ends its lines, restored on send.
    body_eol: BodyEol,
}

fn empty_editor() -> TextArea<'static> {
    let mut ta = TextArea::default();
    ta.set_placeholder_text("load a flow from Proxy (r)");
    ta
}

/// Line endings of a loaded body; the editor keeps lines only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BodyEol {
    crlf: bool,
    trailing: bool,
}

impl BodyEol {
    fn of(raw: &str) -> Self {
        let body = raw.split_once("\r\n\r\n").map_or("", |(_, b)| b);
        Self {
            crlf: body.contains("\r\n"),
            trailing: body.ends_with('\n'),
        }
    }

    fn as_str(self) -> &'static str {
        if self.crlf { "\r\n" } else { "\n" }
    }
}

/// Appends `text` as wire bytes: a char `<= U+00FF` as one byte (the snippet decoded the flow as
/// Latin-1), any other char as UTF-8. Mirrors `kage_wire::bytes::push_wire`.
fn push_wire(out: &mut Vec<u8>, text: &str) {
    if text.is_ascii() {
        out.extend_from_slice(text.as_bytes());
        return;
    }
    let mut buf = [0u8; 4];
    for c in text.chars() {
        match u8::try_from(u32::from(c)) {
            Ok(b) => out.push(b),
            Err(_) => out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes()),
        }
    }
}

/// The editor's lines as HTTP/1 request bytes: CRLF head lines, a blank line, the body with its
/// original line endings, and a `Content-Length` header (when present) matching the body.
fn assemble(lines: &[String], eol: BodyEol) -> Vec<u8> {
    let split = lines
        .iter()
        .position(String::is_empty)
        .unwrap_or(lines.len());
    let (head, body) = lines.split_at(split);
    let mut body_text = body.get(1..).unwrap_or_default().join(eol.as_str());
    if eol.trailing && !body_text.is_empty() {
        body_text.push_str(eol.as_str());
    }
    let mut body = Vec::with_capacity(body_text.len());
    push_wire(&mut body, &body_text);
    let mut out = Vec::with_capacity(body.len() + 512);
    for line in head {
        match line.split_once(':') {
            Some((name, _)) if name.trim().eq_ignore_ascii_case("content-length") => {
                push_wire(&mut out, name);
                out.extend_from_slice(format!(": {}", body.len()).as_bytes());
            }
            _ => push_wire(&mut out, line),
        }
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(&body);
    out
}

/// The id of the `kage://flow/<id>` the replay recorded. Only the reply's status line is read:
/// later lines quote the target's response.
fn flow_in(text: &str) -> Option<String> {
    text.lines()
        .next()?
        .split_whitespace()
        .find_map(|w| w.strip_prefix("kage://flow/"))
        .map(str::to_owned)
}

impl RepeaterTab {
    pub(crate) fn new(h: KageHandle, from_proxy: UnboundedReceiver<String>) -> Self {
        Self {
            h,
            tx: None,
            from_proxy: Some(from_proxy),
            base_id: None,
            editor: empty_editor(),
            editing: false,
            response: None,
            sending: false,
            last_flow: None,
            resp_scroll: 0,
            body_eol: BodyEol::default(),
        }
    }

    fn send(&mut self, ctx: &mut PluginCtx) {
        let Some(id) = self.base_id.clone() else {
            ctx.toast("load a flow from Proxy (r)");
            return;
        };
        if self.sending {
            return;
        }
        let Some(tx) = self.tx.clone() else {
            return;
        };
        self.sending = true;
        self.resp_scroll = 0;
        let raw = assemble(self.editor.lines(), self.body_eol);
        let h = self.h.clone();
        tokio::spawn(async move {
            let r = h
                .run_net(&Ctx::background(), replay_raw(h.clone(), id, raw))
                .await;
            tx.send(RepeaterMsg::Done(
                r.map(|r| r.text).map_err(|e| e.to_string()),
            ));
        });
    }
}

impl TuiTabPlugin for RepeaterTab {
    fn title(&self) -> &str {
        "Repeater"
    }

    fn start(&mut self, events: PluginSender) {
        if let Some(mut rx) = self.from_proxy.take() {
            let tx = events.clone();
            tokio::spawn(async move {
                while let Some(id) = rx.recv().await {
                    if !tx.send(RepeaterMsg::Load(id)) {
                        return;
                    }
                }
            });
        }
        self.tx = Some(events);
    }

    fn on_event(&mut self, payload: Box<dyn Any + Send>) -> bool {
        let Ok(msg) = payload.downcast::<RepeaterMsg>() else {
            return false;
        };
        match *msg {
            RepeaterMsg::Load(id) => {
                let Some(tx) = self.tx.clone() else {
                    return false;
                };
                let h = self.h.clone();
                tokio::spawn(async move {
                    let key = id.clone();
                    let msg = match h
                        .store(move |t| Ok(t.export_snippet(&key, SnippetFormat::Http)?))
                        .await
                    {
                        Ok(Some(raw)) => RepeaterMsg::Loaded { id, raw },
                        Ok(None) => RepeaterMsg::Done(Err(format!("flow {id} not found"))),
                        Err(e) => RepeaterMsg::Done(Err(e.to_string())),
                    };
                    tx.send(msg);
                });
                false
            }
            RepeaterMsg::Loaded { id, raw } => {
                self.body_eol = BodyEol::of(&raw);
                self.editor = TextArea::from(raw.lines());
                self.base_id = Some(id);
                self.editing = false;
                self.response = None;
                self.resp_scroll = 0;
                true
            }
            RepeaterMsg::Done(r) => {
                self.sending = false;
                if let Ok(text) = &r {
                    self.last_flow = flow_in(text);
                }
                self.response = Some(r);
                true
            }
        }
    }

    fn on_key(&mut self, key: KeyEvent, ctx: &mut PluginCtx) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && key.code == KeyCode::Char('s') {
            self.send(ctx);
            return true;
        }
        if self.editing {
            if key.code == KeyCode::Esc {
                self.editing = false;
            } else {
                self.editor.input(key);
            }
            return true;
        }
        if key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            return false;
        }
        match key.code {
            KeyCode::Char('i') | KeyCode::Enter => self.editing = true,
            KeyCode::Char('s') => self.send(ctx),
            KeyCode::Char('J') => self.resp_scroll = self.resp_scroll.saturating_add(1),
            KeyCode::Char('K') => self.resp_scroll = self.resp_scroll.saturating_sub(1),
            KeyCode::Char('a') => {
                let Some(id) = &self.last_flow else {
                    ctx.toast("no replayed flow yet");
                    return true;
                };
                ctx.insert_composer(format!("kage://flow/{id} "));
                ctx.focus_composer();
            }
            _ => return false,
        }
        true
    }

    fn on_paste(&mut self, text: &str) -> bool {
        if self.editing {
            self.editor.insert_str(text);
        }
        self.editing
    }

    fn render(&mut self, frame: &mut Frame<'_>, area: Rect, wide: bool) {
        let [req, resp] = if wide {
            Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)]).areas(area)
        } else {
            Layout::vertical([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(area)
        };
        let mut title = format!(" request {} ", self.base_id.as_deref().unwrap_or("—"));
        title.push_str(if self.editing {
            "[editing · Esc done · Ctrl+S send] "
        } else {
            "[i edit · s send] "
        });
        self.editor
            .set_block(Block::new().borders(Borders::ALL).title(title));
        self.editor.set_cursor_line_style(Style::new());
        self.editor.set_cursor_style(if self.editing {
            Style::new().add_modifier(Modifier::REVERSED)
        } else {
            Style::new()
        });
        frame.render_widget(&self.editor, req);

        let (title, text, style) = match (&self.response, self.sending) {
            (_, true) => (" sending… ", String::new(), Style::new()),
            (Some(Ok(text)), _) => (
                " response · J/K scroll · a cite ",
                text.replace('\r', ""),
                Style::new(),
            ),
            (Some(Err(e)), _) => (" error ", e.clone(), Style::new().fg(Color::Red)),
            (None, _) => (" response ", String::new(), Style::new()),
        };
        frame.render_widget(
            Paragraph::new(text)
                .style(style)
                .block(Block::new().borders(Borders::ALL).title(title))
                .wrap(Wrap { trim: false })
                .scroll((self.resp_scroll, 0)),
            resp,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(raw: &str) -> Vec<u8> {
        let lines: Vec<String> = raw.lines().map(str::to_owned).collect();
        assemble(&lines, BodyEol::of(raw))
    }

    #[test]
    fn unedited_requests_replay_byte_for_byte() {
        for raw in [
            "GET / HTTP/1.1\r\nHost: x\r\n\r\n",
            "POST /a HTTP/1.1\r\nContent-Length: 11\r\n\r\n{\n \"a\":1\n}\n",
            "POST /a HTTP/1.1\r\nContent-Length: 6\r\n\r\na\r\nb\r\n",
            "POST /a HTTP/1.1\r\nContent-Length: 3\r\n\r\na\n\n",
        ] {
            assert_eq!(round_trip(raw), raw.as_bytes(), "{raw:?}");
        }
        // The snippet decodes bytes as Latin-1: UTF-8 `é` (C3 A9) arrives as two chars.
        let raw = "POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n\u{c3}\u{a9}";
        let mut wire = b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n".to_vec();
        wire.extend_from_slice("é".as_bytes());
        assert_eq!(round_trip(raw), wire);
    }

    #[test]
    fn assemble_fixes_content_length_after_an_edit() {
        let lines: Vec<String> = ["POST /a HTTP/1.1", "Content-Length: 1", "", "中"]
            .map(String::from)
            .to_vec();
        let mut wire = b"POST /a HTTP/1.1\r\nContent-Length: 3\r\n\r\n".to_vec();
        wire.extend_from_slice("中".as_bytes());
        assert_eq!(assemble(&lines, BodyEol::default()), wire);
    }

    #[test]
    fn reply_flow_id() {
        assert_eq!(
            flow_in("status=200 http=Http1 3ms kage://flow/abc\n"),
            Some("abc".into())
        );
        assert_eq!(flow_in("status=200"), None);
        assert_eq!(flow_in("status=200 http=Http1 3ms\nkage://flow/evil"), None);
    }
}
