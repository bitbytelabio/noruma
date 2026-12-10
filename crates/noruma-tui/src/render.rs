//! Draws one frame from [`App`] state.

use std::time::Instant;

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};

use crate::app::{App, InputMode, MODAL_ARM_DELAY, Modal, PermSub, composer_block};
use crate::layout::{self, is_wide};
use crate::osc::{BlockKind, MuxStatus};
use crate::theme::{ACCENT, ERR, MUTED, OK, WARN};

const PROGRESS_CHARS: usize = 40;
/// Estimated wrapped rows the Agent tab keeps; older lines scroll out of reach.
const MAX_TRANSCRIPT_ROWS: usize = 30_000;

pub(crate) fn draw(frame: &mut Frame<'_>, app: &mut App) {
    let area = frame.area();
    app.last_width = area.width;
    let wide = is_wide(area);
    let composer_lines = u16::try_from(app.composer.lines().len()).unwrap_or(u16::MAX);
    let areas = layout::split(area, app.tab == 0, app.dock_open, composer_lines);

    draw_status(frame, areas.status, app, wide);
    if app.tab == 0 {
        draw_transcript(frame, areas.body, app);
    } else {
        app.plugins[app.tab - 1].render(frame, areas.body, wide);
        if let Some(dock) = areas.dock {
            let mut lines = app.transcript.lines(app.show_thinking, app.expand_tools);
            // One row goes to the separator border.
            let tail = lines
                .len()
                .saturating_sub(usize::from(dock.height.saturating_sub(1)));
            lines.drain(..tail);
            frame.render_widget(
                Paragraph::new(lines).block(Block::new().borders(Borders::TOP).border_style(MUTED)),
                dock,
            );
        }
    }
    if let Some(c) = areas.composer {
        let focused = app.mode == InputMode::Insert;
        app.composer.set_block(composer_block(focused));
        app.composer.set_cursor_style(if focused {
            Style::new().add_modifier(Modifier::REVERSED)
        } else {
            Style::new()
        });
        frame.render_widget(&app.composer, c);
    }
    if app.modal.is_some() {
        app.modal_armed_at
            .get_or_insert_with(|| Instant::now() + MODAL_ARM_DELAY);
        draw_modal(frame, area, app, wide);
    }
}

fn tokens(n: u64) -> String {
    if n >= 1000 {
        #[expect(clippy::cast_precision_loss, reason = "display rounding")]
        let k = n as f64 / 1000.0;
        format!("{k:.1}k")
    } else {
        n.to_string()
    }
}

fn truncate(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().nth(max).is_some() {
        out.push('…');
    }
    out
}

fn draw_status(frame: &mut Frame<'_>, area: Rect, app: &App, wide: bool) {
    let mut left = Vec::new();
    let titles: Vec<&str> = std::iter::once("Agent")
        .chain(app.plugins.iter().map(|p| p.title()))
        .collect();
    if wide {
        for (i, title) in titles.iter().enumerate() {
            if i == app.tab {
                left.push(Span::styled(
                    format!("[{} {title}]", i + 1),
                    Style::new().fg(ACCENT).add_modifier(Modifier::BOLD),
                ));
            } else {
                left.push(Span::raw(format!(" {} {title} ", i + 1)));
            }
        }
    } else {
        left.push(Span::styled(
            format!("[{}/{} {}]", app.tab + 1, titles.len(), titles[app.tab]),
            Style::new().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
    }
    left.push(Span::styled(" │ ", Style::new().fg(MUTED)));
    match app
        .toast
        .as_ref()
        .filter(|(_, until)| *until > Instant::now())
    {
        Some((msg, _)) => left.push(Span::styled(msg.clone(), Style::new().fg(WARN))),
        None => left.push(state_span(app)),
    }

    let mut right = Vec::new();
    for badge in app.plugins.iter().filter_map(|p| p.badge()) {
        right.push(Span::styled(format!("[{badge}] "), Style::new().fg(WARN)));
    }
    right.push(Span::styled(
        format!(
            "↑{} ↓{}",
            tokens(app.usage.input_tokens),
            tokens(app.usage.output_tokens)
        ),
        Style::new().fg(MUTED),
    ));
    let right = Line::from(right);
    let right_w = u16::try_from(right.width()).unwrap_or(u16::MAX);
    let [l, r] = Layout::horizontal([Constraint::Min(0), Constraint::Length(right_w)]).areas(area);
    frame.render_widget(Line::from(left), l);
    frame.render_widget(right, r);
}

fn state_span(app: &App) -> Span<'static> {
    match app.status() {
        (MuxStatus::Working, _) => {
            let mut s = "● working".to_owned();
            if let Some(p) = &app.progress {
                s.push(' ');
                s.push_str(&truncate(p, PROGRESS_CHARS));
            }
            Span::styled(s, Style::new().fg(ACCENT))
        }
        (MuxStatus::Blocked(BlockKind::Question), _) => {
            Span::styled("? question", Style::new().fg(WARN))
        }
        (MuxStatus::Blocked(_), _) if app.modal.is_some() => {
            Span::styled("⚠ approval", Style::new().fg(WARN))
        }
        (MuxStatus::Blocked(_), msg) => Span::styled(
            format!("⚠ {}", truncate(&msg.unwrap_or_default(), PROGRESS_CHARS)),
            Style::new().fg(WARN),
        ),
        (MuxStatus::Done, _) => Span::styled("done", Style::new().fg(OK)),
        (MuxStatus::Error, msg) => Span::styled(
            format!("error: {}", msg.unwrap_or_default()),
            Style::new().fg(ERR),
        ),
        _ => Span::styled("idle", Style::new().fg(MUTED)),
    }
}

fn draw_transcript(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    let mut lines = app.transcript.lines(app.show_thinking, app.expand_tools);
    // `Paragraph::scroll` takes a `u16`; keep only the newest lines whose estimated wrapped height
    // fits the budget. Word wrap can need up to twice the estimate, still below `u16::MAX`.
    let width = usize::from(area.width.max(1));
    let mut rows = 0;
    let mut start = lines.len();
    while let Some(line) = start.checked_sub(1).map(|i| &lines[i]) {
        let h = line.width().div_ceil(width).max(1);
        if rows + h > MAX_TRANSCRIPT_ROWS && start < lines.len() {
            break;
        }
        rows += h;
        start -= 1;
    }
    lines.drain(..start);
    let para = Paragraph::new(lines).wrap(Wrap { trim: false });
    let total = para.line_count(area.width);
    let max = total.saturating_sub(usize::from(area.height));
    let scroll = if app.follow {
        max
    } else {
        usize::from(app.scroll).min(max)
    };
    app.scroll = u16::try_from(scroll).unwrap_or(u16::MAX);
    frame.render_widget(para.scroll((app.scroll, 0)), area);
}

/// `pw`% × `ph`% of `area`, centred.
fn centered(area: Rect, pw: u16, ph: u16) -> Rect {
    let scale = |v: u16, p: u16| u16::try_from(u32::from(v) * u32::from(p) / 100).unwrap_or(v);
    let (w, h) = (scale(area.width, pw), scale(area.height, ph));
    Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    )
}

fn draw_modal(frame: &mut Frame<'_>, area: Rect, app: &App, wide: bool) {
    let rect = if wide {
        centered(area, 80, 70)
    } else {
        centered(area, 100, 80)
    };
    frame.render_widget(Clear, rect);
    let block = Block::new()
        .borders(Borders::ALL)
        .border_style(Style::new().fg(WARN));
    match &app.modal {
        Some(Modal::Permission { req, scroll, sub }) => {
            let block = block.title(format!(" Permission: {} ", req.tool));
            let inner = block.inner(rect);
            frame.render_widget(block, rect);
            let footer = match sub {
                PermSub::Choose => format!(
                    "[y] allow once  [a] allow {} this session  [n] deny  [e] edit input  [Ctrl+C] cancel turn",
                    req.tool
                ),
                PermSub::DenyReason(_) => "[Enter] deny  [Esc] back".to_owned(),
                PermSub::Edit(..) => "[Ctrl+S] apply edited input  [Esc] back".to_owned(),
            };
            let footer = Paragraph::new(footer)
                .style(Style::new().fg(ACCENT))
                .wrap(Wrap { trim: true });
            let footer_h = u16::try_from(footer.line_count(inner.width)).unwrap_or(1);
            let err_h = u16::from(matches!(sub, PermSub::Edit(_, Some(_))));
            let editor_h = match sub {
                PermSub::Choose => 0,
                PermSub::DenyReason(_) => 3,
                // The editor takes the room; the read-only view keeps 3 rows of context.
                PermSub::Edit(..) => inner.height.saturating_sub(1 + 3 + err_h + footer_h),
            };
            let [mode, view, editor, err, foot] = Layout::vertical([
                Constraint::Length(1),
                Constraint::Min(0),
                Constraint::Length(editor_h),
                Constraint::Length(err_h),
                Constraint::Length(footer_h),
            ])
            .areas(inner);
            let input = serde_json::from_str::<serde_json::Value>(&req.input)
                .ok()
                .and_then(|v| serde_json::to_string_pretty(&v).ok())
                .unwrap_or_else(|| req.input.clone());
            let input = Paragraph::new(input).wrap(Wrap { trim: false });
            let input_rows = input.line_count(view.width);
            let mut mode_line = format!("mode: {}", req.mode);
            // Hidden rows could carry the part of the input that matters; say so.
            if input_rows > usize::from(*scroll) + usize::from(view.height) {
                mode_line.push_str(&format!(
                    " · input continues below ({input_rows} rows, j/k)"
                ));
            }
            frame.render_widget(Line::styled(mode_line, Style::new().fg(MUTED)), mode);
            frame.render_widget(input.scroll((*scroll, 0)), view);
            match sub {
                PermSub::Choose => {}
                PermSub::DenyReason(ta) => frame.render_widget(ta, editor),
                PermSub::Edit(ta, e) => {
                    frame.render_widget(ta, editor);
                    if let Some(e) = e {
                        frame.render_widget(Line::styled(e.clone(), Style::new().fg(ERR)), err);
                    }
                }
            }
            frame.render_widget(footer, foot);
        }
        Some(Modal::Ask {
            req,
            cursor,
            checked,
            other,
        }) => {
            let q = &req.question;
            let title = if q.header.is_empty() {
                "Question"
            } else {
                &q.header
            };
            let block = block.title(format!(" {title} "));
            let inner = block.inner(rect);
            frame.render_widget(block, rect);
            let mut lines = vec![Line::raw(q.question.clone()), Line::default()];
            for (i, o) in q.options.iter().enumerate() {
                let marker = if i == *cursor { "› " } else { "  " };
                let mut spans = vec![Span::styled(marker, Style::new().fg(ACCENT))];
                if q.multi_select {
                    let mark = if checked.get(i).copied().unwrap_or(false) {
                        "[x] "
                    } else {
                        "[ ] "
                    };
                    spans.push(Span::raw(mark));
                }
                let label_style = if i == *cursor {
                    Style::new().add_modifier(Modifier::BOLD)
                } else {
                    Style::new()
                };
                spans.push(Span::styled(o.label.clone(), label_style));
                if !o.description.is_empty() {
                    spans.push(Span::styled(
                        format!("  {}", o.description),
                        Style::new().fg(MUTED),
                    ));
                }
                lines.push(Line::from(spans));
            }
            let other_h = if other.is_some() { 3 } else { 0 };
            let [body, editor, foot] = Layout::vertical([
                Constraint::Min(0),
                Constraint::Length(other_h),
                Constraint::Length(1),
            ])
            .areas(inner);
            frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), body);
            if let Some(ta) = other {
                frame.render_widget(ta, editor);
            }
            frame.render_widget(
                Line::styled(
                    "[Enter] answer  [Space] toggle  [o] other  [Esc] skip",
                    Style::new().fg(ACCENT),
                ),
                foot,
            );
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::KeyCode;
    use noruma_harness::Event;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::app::tests::{app, key, permission, type_str};
    use crate::driver::AgentMsg;

    fn screen(terminal: &Terminal<TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn agent_tab_and_permission_modal_render() {
        let (mut app, _rx) = app(Vec::new());
        type_str(&mut app, "hi");
        app.on_key(key(KeyCode::Enter));
        app.on_agent(AgentMsg::Event(Event::Text("hello".into())));
        let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
        terminal.draw(|f| draw(f, &mut app)).unwrap();
        let s = screen(&terminal);
        assert!(s.contains("[1 Agent]"), "{s}");
        assert!(s.contains("› hi"), "{s}");
        assert!(s.contains("hello"), "{s}");
        assert!(s.contains("● working"), "{s}");

        let (ev, _reply) = permission("Bash");
        app.on_bridge(ev);
        terminal.draw(|f| draw(f, &mut app)).unwrap();
        let s = screen(&terminal);
        assert!(s.contains("Permission: Bash"), "{s}");
        assert!(s.contains("[y] allow once"), "{s}");
        assert!(s.contains("\"command\": \"ls\""), "{s}");
    }

    #[test]
    fn narrow_status_shows_only_the_active_tab() {
        let (mut app, _rx) = app(Vec::new());
        let mut terminal = Terminal::new(TestBackend::new(80, 20)).unwrap();
        terminal.draw(|f| draw(f, &mut app)).unwrap();
        let s = screen(&terminal);
        assert!(s.contains("[1/1 Agent]"), "{s}");
        assert!(s.contains("idle"), "{s}");
    }

    #[test]
    fn follow_mode_reaches_the_end_of_a_transcript_taller_than_u16() {
        let (mut app, _rx) = app(Vec::new());
        let text: String = (0..70_000).map(|i| format!("line{i}\n")).collect();
        app.on_agent(AgentMsg::Event(Event::Text(text)));
        app.on_agent(AgentMsg::Event(Event::Text("the end".into())));
        let mut terminal = Terminal::new(TestBackend::new(80, 12)).unwrap();
        terminal.draw(|f| draw(f, &mut app)).unwrap();
        let s = screen(&terminal);
        assert!(s.contains("the end"), "{s}");
    }

    #[test]
    fn token_counts_abbreviate() {
        assert_eq!(tokens(999), "999");
        assert_eq!(tokens(12_345), "12.3k");
    }
}
