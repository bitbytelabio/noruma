//! Proxy tab: the recorded flows, the selected flow's detail, and the intercept queue.

use std::any::Any;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kage_proxy::{ExchangeMeta, InterceptEdit, InterceptItem, InterceptPhase, PageQuery};
use noruma_tui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use noruma_tui::ratatui::Frame;
use noruma_tui::ratatui::layout::{Constraint, Layout, Rect};
use noruma_tui::ratatui::style::{Color, Modifier, Style};
use noruma_tui::ratatui::text::Line;
use noruma_tui::ratatui::widgets::{Block, Borders, Paragraph, Row, Table, TableState, Wrap};
use noruma_tui::ratatui_textarea::{CursorMove, TextArea};
use noruma_tui::{PluginCtx, PluginSender, TuiTabPlugin};
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tokio::sync::mpsc::UnboundedSender;

use crate::runtime::KageHandle;
use crate::tools::flow::{render, view};
use crate::tools::header_pair;

/// Rows per store page.
const PAGE: i32 = 200;
/// Body bytes shown in the decoded detail.
const DETAIL_BODY: usize = 64 * 1024;
const NEW_FLOWS_EVERY: Duration = Duration::from_millis(250);
const HELD_POLL: Duration = Duration::from_millis(500);
/// Resend a non-empty held list this often so the countdown moves.
const HELD_REFRESH: Duration = Duration::from_secs(1);
const STEP_PAGE: i64 = 20;

enum ProxyMsg {
    Page {
        seq: u64,
        rows: Vec<ExchangeMeta>,
        total: i32,
        page: i32,
    },
    Detail(Detail),
    NewFlows(u32),
    Held(Vec<InterceptItem>),
    Error(String),
}

struct Detail {
    id: String,
    decoded: bool,
    req: String,
    resp: String,
}

struct HeldEdit {
    id: u64,
    phase: InterceptPhase,
    body_base64: bool,
    editor: TextArea<'static>,
}

pub(crate) struct ProxyTab {
    h: KageHandle,
    tx: Option<PluginSender>,
    to_repeater: UnboundedSender<String>,
    filter: String,
    filter_edit: Option<TextArea<'static>>,
    rows: Vec<ExchangeMeta>,
    page: i32,
    total: i32,
    sel: usize,
    table: TableState,
    follow: bool,
    new_flows: u32,
    detail: Option<Detail>,
    decoded: bool,
    detail_scroll: u16,
    detail_full: bool,
    held: Vec<InterceptItem>,
    held_edit: Option<HeldEdit>,
    /// Id of the latest page query; older answers are dropped.
    seq: u64,
    wide: bool,
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

fn editor(lines: impl IntoIterator<Item = String>, title: &'static str) -> TextArea<'static> {
    let mut ta = TextArea::from(lines);
    ta.set_block(Block::new().borders(Borders::ALL).title(title));
    ta.set_cursor_line_style(Style::new());
    ta
}

/// The held item as editable text: start line, headers, blank line, body.
fn edit_text(item: &InterceptItem) -> String {
    let mut out = match item.phase {
        InterceptPhase::Request => format!("{} {}\n", item.method, item.url),
        InterceptPhase::Response => format!("{}\n", item.status),
    };
    for (name, value) in &item.headers {
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push('\n');
    }
    out.push('\n');
    out.push_str(&item.body);
    out
}

/// Parses [`edit_text`] output back into an edit.
pub(crate) fn parse_edit(
    text: &str,
    phase: InterceptPhase,
    body_base64: bool,
) -> Result<InterceptEdit, String> {
    let (head, body) = text.split_once("\n\n").unwrap_or((text, ""));
    let mut lines = head.lines();
    let first = lines.next().unwrap_or_default().trim();
    let mut edit = InterceptEdit {
        body_base64,
        ..InterceptEdit::default()
    };
    match phase {
        InterceptPhase::Request => {
            let (method, url) = first
                .split_once(char::is_whitespace)
                .map(|(m, u)| (m.trim(), u.trim()))
                .filter(|(m, u)| !m.is_empty() && !u.is_empty())
                .ok_or_else(|| format!("first line {first:?} is not \"METHOD URL\""))?;
            edit.method = Some(method.to_owned());
            edit.url = Some(url.to_owned());
        }
        InterceptPhase::Response => {
            let status = first
                .parse::<u16>()
                .map_err(|_| format!("first line {first:?} is not a status code"))?;
            edit.status = Some(status);
        }
    }
    let headers = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| header_pair(l).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    edit.headers = Some(headers);
    edit.body = Some(body.to_owned());
    Ok(edit)
}

impl ProxyTab {
    pub(crate) fn new(h: KageHandle, to_repeater: UnboundedSender<String>) -> Self {
        Self {
            h,
            tx: None,
            to_repeater,
            filter: String::new(),
            filter_edit: None,
            rows: Vec::new(),
            page: 0,
            total: 0,
            sel: 0,
            table: TableState::default(),
            follow: true,
            new_flows: 0,
            detail: None,
            decoded: false,
            detail_scroll: 0,
            detail_full: false,
            held: Vec::new(),
            held_edit: None,
            seq: 0,
            wide: true,
        }
    }

    fn selected(&self) -> Option<&ExchangeMeta> {
        self.rows.get(self.sel)
    }

    fn query(&mut self) {
        let Some(tx) = self.tx.clone() else {
            return;
        };
        self.seq += 1;
        let (seq, page) = (self.seq, self.page);
        let q = PageQuery {
            query: self.filter.clone(),
            sort: "ts".into(),
            order: "desc".into(),
            ..PageQuery::default()
        };
        let h = self.h.clone();
        tokio::spawn(async move {
            let msg = match h.store(move |t| Ok(t.page(&q, page, PAGE)?)).await {
                Ok((rows, total)) => ProxyMsg::Page {
                    seq,
                    rows,
                    total,
                    page,
                },
                Err(e) => ProxyMsg::Error(e.to_string()),
            };
            tx.send(msg);
        });
    }

    fn load_detail(&mut self) {
        let Some(id) = self.selected().map(|r| r.id.clone()) else {
            self.detail = None;
            return;
        };
        if self
            .detail
            .as_ref()
            .is_some_and(|d| d.id == id && d.decoded == self.decoded)
        {
            return;
        }
        let Some(tx) = self.tx.clone() else {
            return;
        };
        let (h, decoded) = (self.h.clone(), self.decoded);
        tokio::spawn(async move {
            let loaded = if decoded {
                view(&h, &id, DETAIL_BODY).await.map(|v| {
                    (
                        format!("{}{}", v.req_head, render(&v.req_body)),
                        format!("{}{}", v.resp_head, render(&v.resp_body)),
                    )
                })
            } else {
                let key = id.clone();
                h.store(move |t| Ok(t.get(&key)?)).await
            };
            tx.send(match loaded {
                Ok((req, resp)) => ProxyMsg::Detail(Detail {
                    id,
                    decoded,
                    req: req.replace('\r', ""),
                    resp: resp.replace('\r', ""),
                }),
                Err(e) => ProxyMsg::Error(e.to_string()),
            });
        });
    }

    fn move_sel(&mut self, delta: i64) {
        self.follow = false;
        let len = i64::try_from(self.rows.len()).unwrap_or(i64::MAX);
        let next = i64::try_from(self.sel).unwrap_or(i64::MAX) + delta;
        if next >= len {
            if (self.page + 1).saturating_mul(PAGE) < self.total {
                self.page += 1;
                self.sel = 0;
                self.query();
                return;
            }
            self.sel = self.rows.len().saturating_sub(1);
        } else if next < 0 {
            if self.page > 0 {
                self.page -= 1;
                self.sel = usize::try_from(PAGE - 1).unwrap_or(0);
                self.query();
                return;
            }
            self.sel = 0;
        } else {
            self.sel = usize::try_from(next).unwrap_or(0);
        }
        self.detail_scroll = 0;
        self.load_detail();
    }

    fn oldest_held(&self) -> Option<&InterceptItem> {
        self.held.first()
    }

    /// Forgets `id` locally so the bar updates before the next poll.
    fn released(&mut self, id: u64) {
        self.held.retain(|i| i.id != id);
    }

    fn filter_key(&mut self, key: KeyEvent) {
        let Some(ta) = &mut self.filter_edit else {
            return;
        };
        match key.code {
            KeyCode::Enter => {
                self.filter = ta.lines().join(" ").trim().to_owned();
                self.filter_edit = None;
                self.page = 0;
                self.sel = 0;
                self.query();
            }
            KeyCode::Esc => self.filter_edit = None,
            _ => {
                ta.input(key);
            }
        }
    }

    fn held_edit_key(&mut self, key: KeyEvent, ctx: &mut PluginCtx) {
        let Some(edit) = &mut self.held_edit else {
            return;
        };
        match key.code {
            KeyCode::Char('s') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let text = edit.editor.lines().join("\n");
                let id = edit.id;
                match parse_edit(&text, edit.phase, edit.body_base64).and_then(|e| {
                    self.h
                        .intercept()
                        .forward(id, Some(e))
                        .map_err(|e| e.to_string())
                }) {
                    Ok(()) => {
                        self.held_edit = None;
                        self.released(id);
                        ctx.toast(format!("forwarded #{id} edited"));
                    }
                    Err(e) => ctx.toast(e),
                }
            }
            KeyCode::Esc => self.held_edit = None,
            _ => {
                edit.editor.input(key);
            }
        }
    }

    fn toggle_intercept(&self, ctx: &mut PluginCtx) {
        let ic = self.h.intercept();
        let mut cfg = ic.config();
        // The empty tag is traffic from clients that send no source tag.
        let on = !cfg.sources.remove("");
        if on {
            cfg.sources.insert(String::new());
        }
        ic.set_config(cfg);
        ctx.toast(if on { "intercept on" } else { "intercept off" });
    }

    fn draw_table(&mut self, frame: &mut Frame<'_>, area: Rect, wide: bool) {
        let pages = (self.total + PAGE - 1).max(PAGE) / PAGE;
        let filter = if self.filter.is_empty() {
            "—"
        } else {
            &self.filter
        };
        let mut title = format!(
            " Proxy {}/{pages} · {} flows · filter: {filter} ",
            self.page + 1,
            self.total
        );
        if self.new_flows > 0 {
            title.push_str(&format!("(+{} new, g to follow) ", self.new_flows));
        }
        let rows = self.rows.iter().map(|r| {
            let status = if r.status > 0 {
                r.status.to_string()
            } else {
                "-".into()
            };
            if wide {
                let t = r.ts.rem_euclid(86_400);
                Row::new(vec![
                    format!("{:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60),
                    status,
                    r.method.clone(),
                    r.host.clone(),
                    r.path.clone(),
                    r.resp_len.to_string(),
                    r.content_type.clone(),
                ])
            } else {
                Row::new(vec![
                    status,
                    r.method.clone(),
                    format!("{}{}", r.host, r.path),
                ])
            }
        });
        let (header, widths): (Row<'_>, Vec<Constraint>) = if wide {
            (
                Row::new(["time", "status", "method", "host", "path", "len", "type"]),
                vec![
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Length(7),
                    Constraint::Percentage(25),
                    Constraint::Fill(1),
                    Constraint::Length(7),
                    Constraint::Percentage(15),
                ],
            )
        } else {
            (
                Row::new(["status", "method", "url"]),
                vec![
                    Constraint::Length(6),
                    Constraint::Length(7),
                    Constraint::Fill(1),
                ],
            )
        };
        let table = Table::new(rows, widths)
            .header(header.style(Style::new().add_modifier(Modifier::BOLD)))
            .block(Block::new().borders(Borders::ALL).title(title))
            .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED));
        self.table
            .select((!self.rows.is_empty()).then_some(self.sel));
        frame.render_stateful_widget(table, area, &mut self.table);
    }

    fn draw_detail(&self, frame: &mut Frame<'_>, area: Rect) {
        let mode = if self.decoded { "decoded" } else { "raw" };
        let block = Block::new()
            .borders(Borders::ALL)
            .title(format!(" {mode} · w toggle · J/K scroll "));
        let text = match &self.detail {
            Some(d) => format!("{}\n── response ──\n{}", d.req, d.resp),
            None if self.rows.is_empty() => "no flows recorded yet".to_owned(),
            None => "loading…".to_owned(),
        };
        frame.render_widget(
            Paragraph::new(text)
                .block(block)
                .wrap(Wrap { trim: false })
                .scroll((self.detail_scroll, 0)),
            area,
        );
    }
}

impl TuiTabPlugin for ProxyTab {
    fn title(&self) -> &str {
        "Proxy"
    }

    fn badge(&self) -> Option<String> {
        if self.held.is_empty() {
            return None;
        }
        let mut badge = format!("HOLD:{}", self.held.len());
        let now = unix_now();
        if let Some(s) = self
            .held
            .iter()
            .filter_map(|i| i.deadline_at)
            .map(|d| (d.timestamp() - now).max(0))
            .min()
        {
            badge.push_str(&format!(" {s}s"));
        }
        Some(badge)
    }

    fn attention(&self) -> Option<String> {
        (!self.held.is_empty())
            .then(|| format!("{} request(s) held by kage intercept", self.held.len()))
    }

    fn start(&mut self, events: PluginSender) {
        let mut sub = self.h.traffic().subscribe();
        let tx = events.clone();
        tokio::spawn(async move {
            loop {
                let mut n: u32 = match sub.recv().await {
                    Ok(_) => 1,
                    Err(RecvError::Lagged(k)) => u32::try_from(k).unwrap_or(u32::MAX),
                    Err(RecvError::Closed) => return,
                };
                loop {
                    match sub.try_recv() {
                        Ok(_) => n = n.saturating_add(1),
                        Err(TryRecvError::Lagged(k)) => {
                            n = n.saturating_add(u32::try_from(k).unwrap_or(u32::MAX));
                        }
                        Err(_) => break,
                    }
                }
                if !tx.send(ProxyMsg::NewFlows(n)) {
                    return;
                }
                tokio::time::sleep(NEW_FLOWS_EVERY).await;
            }
        });
        let intercept = self.h.intercept().clone();
        let tx = events.clone();
        tokio::spawn(async move {
            let mut last_ids: Vec<u64> = Vec::new();
            let mut last_sent = Instant::now();
            while !tx.is_closed() {
                tokio::time::sleep(HELD_POLL).await;
                let items = intercept.items();
                let changed = items.len() != last_ids.len()
                    || items.iter().zip(&last_ids).any(|(i, id)| i.id != *id);
                if changed || (!items.is_empty() && last_sent.elapsed() >= HELD_REFRESH) {
                    last_ids = items.iter().map(|i| i.id).collect();
                    last_sent = Instant::now();
                    if !tx.send(ProxyMsg::Held(items)) {
                        return;
                    }
                }
            }
        });
        self.tx = Some(events);
        self.query();
    }

    fn on_event(&mut self, payload: Box<dyn Any + Send>) -> bool {
        let Ok(msg) = payload.downcast::<ProxyMsg>() else {
            return false;
        };
        match *msg {
            ProxyMsg::Page {
                seq,
                rows,
                total,
                page,
            } => {
                if seq != self.seq {
                    return false;
                }
                self.rows = rows;
                self.total = total;
                self.page = page;
                self.sel = self.sel.min(self.rows.len().saturating_sub(1));
                if self.follow && page == 0 {
                    self.new_flows = 0;
                }
                self.load_detail();
            }
            ProxyMsg::Detail(d) => {
                let current = self.selected().is_some_and(|r| r.id == d.id);
                if !current || d.decoded != self.decoded {
                    return false;
                }
                if self.detail.as_ref().is_none_or(|old| old.id != d.id) {
                    self.detail_scroll = 0;
                }
                self.detail = Some(d);
            }
            ProxyMsg::NewFlows(n) => {
                if self.follow && self.page == 0 && self.sel == 0 {
                    self.query();
                    return false;
                }
                self.new_flows = self.new_flows.saturating_add(n);
            }
            ProxyMsg::Held(items) => self.held = items,
            ProxyMsg::Error(e) => {
                self.detail = Some(Detail {
                    id: String::new(),
                    decoded: self.decoded,
                    req: format!("error: {e}"),
                    resp: String::new(),
                });
            }
        }
        true
    }

    fn on_key(&mut self, key: KeyEvent, ctx: &mut PluginCtx) -> bool {
        if self.filter_edit.is_some() {
            self.filter_key(key);
            return true;
        }
        if self.held_edit.is_some() {
            self.held_edit_key(key, ctx);
            return true;
        }
        if key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            return false;
        }
        let selected = self.selected().map(|r| r.id.clone());
        match key.code {
            KeyCode::Char('j') | KeyCode::Down => self.move_sel(1),
            KeyCode::Char('k') | KeyCode::Up => self.move_sel(-1),
            KeyCode::PageDown => self.move_sel(STEP_PAGE),
            KeyCode::PageUp => self.move_sel(-STEP_PAGE),
            KeyCode::Char('g') => {
                self.page = 0;
                self.sel = 0;
                self.follow = true;
                self.new_flows = 0;
                self.query();
            }
            KeyCode::Char('f') => {
                let mut ta = editor([self.filter.clone()], " filter (Enter apply, Esc cancel) ");
                ta.move_cursor(CursorMove::End);
                self.filter_edit = Some(ta);
            }
            KeyCode::Enter if !self.wide => self.detail_full = true,
            KeyCode::Esc if self.detail_full => self.detail_full = false,
            KeyCode::Char('w') => {
                self.decoded = !self.decoded;
                self.load_detail();
            }
            KeyCode::Char('J') => self.detail_scroll = self.detail_scroll.saturating_add(1),
            KeyCode::Char('K') => self.detail_scroll = self.detail_scroll.saturating_sub(1),
            KeyCode::Char('r') => {
                let Some(id) = selected else {
                    ctx.toast("no flow selected");
                    return true;
                };
                let _ = self.to_repeater.send(id);
                ctx.activate_tab("Repeater");
            }
            KeyCode::Char('a') => {
                let Some(id) = selected else {
                    ctx.toast("no flow selected");
                    return true;
                };
                ctx.insert_composer(format!("kage://flow/{id} "));
                ctx.focus_composer();
            }
            KeyCode::Char('i') => self.toggle_intercept(ctx),
            KeyCode::Char(c @ ('F' | 'D' | 'E')) => {
                let Some(item) = self.oldest_held() else {
                    ctx.toast("nothing held");
                    return true;
                };
                let id = item.id;
                if c == 'E' {
                    self.held_edit = Some(HeldEdit {
                        id,
                        phase: item.phase,
                        body_base64: item.body_base64,
                        editor: editor(
                            edit_text(item).split('\n').map(str::to_owned),
                            " edit held item (Ctrl+S forward, Esc cancel) ",
                        ),
                    });
                    return true;
                }
                let ic = self.h.intercept();
                let res = if c == 'F' {
                    ic.forward(id, None)
                } else {
                    ic.drop_item(id)
                };
                match res {
                    Ok(()) => self.released(id),
                    Err(e) => ctx.toast(e.to_string()),
                }
            }
            KeyCode::Char('A') => {
                self.h.intercept().forward_all();
                self.held.clear();
            }
            _ => return false,
        }
        true
    }

    fn on_paste(&mut self, text: &str) -> bool {
        if let Some(ta) = &mut self.filter_edit {
            ta.insert_str(text);
        } else if let Some(edit) = &mut self.held_edit {
            edit.editor.insert_str(text);
        } else {
            return false;
        }
        true
    }

    fn render(&mut self, frame: &mut Frame<'_>, area: Rect, wide: bool) {
        self.wide = wide;
        let mut area = area;
        if let Some(item) = self.oldest_held() {
            let target = match item.phase {
                InterceptPhase::Request => item.url.clone(),
                InterceptPhase::Response => item.status.to_string(),
            };
            let when = item.deadline_at.map_or_else(
                || "wait forever".to_owned(),
                |d| format!("auto-forward in {}s", (d.timestamp() - unix_now()).max(0)),
            );
            let bar = format!(
                "HOLD #{} {} {target} — {when}  [F]orward [E]dit [D]rop [A]ll",
                item.id, item.method
            );
            let [top, rest] =
                Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);
            frame.render_widget(
                Line::styled(bar, Style::new().fg(Color::Black).bg(Color::Yellow)),
                top,
            );
            area = rest;
        }
        if let Some(edit) = &self.held_edit {
            frame.render_widget(&edit.editor, area);
            return;
        }
        let filter_h = if self.filter_edit.is_some() { 3 } else { 0 };
        let [main, filter] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(filter_h)]).areas(area);
        if wide {
            let [table, detail] =
                Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)])
                    .areas(main);
            self.draw_table(frame, table, true);
            self.draw_detail(frame, detail);
        } else if self.detail_full {
            self.draw_detail(frame, main);
        } else {
            self.draw_table(frame, main, false);
        }
        if let Some(ta) = &self.filter_edit {
            frame.render_widget(ta, filter);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_text_round_trips() {
        let edit = parse_edit(
            "POST http://x/a\nX-A: 1\n\nbody",
            InterceptPhase::Request,
            false,
        )
        .expect("valid request edit");
        assert_eq!(edit.method.as_deref(), Some("POST"));
        assert_eq!(edit.url.as_deref(), Some("http://x/a"));
        assert_eq!(edit.headers, Some(vec![("X-A".to_owned(), "1".to_owned())]));
        assert_eq!(edit.body.as_deref(), Some("body"));
        assert!(!edit.body_base64);

        let edit = parse_edit("404\n\n", InterceptPhase::Response, true).expect("status edit");
        assert_eq!(edit.status, Some(404));
        assert!(edit.body_base64);
        assert!(parse_edit("abc", InterceptPhase::Response, false).is_err());
        assert!(parse_edit("GET", InterceptPhase::Request, false).is_err());
        assert!(parse_edit("GET /\nbad header", InterceptPhase::Request, false).is_err());
    }
}
