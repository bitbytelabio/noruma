//! Screen split: status bar, body, optional agent dock and composer.

use ratatui::layout::{Constraint, Layout, Rect};

/// Narrowest terminal that gets the wide (side-by-side, docked) layout.
pub(crate) const WIDE_MIN_COLS: u16 = 110;
/// Shortest terminal whose plugin tabs show a transcript tail above the docked composer.
const DOCK_TAIL_MIN_ROWS: u16 = 30;
/// Transcript lines shown in the dock.
pub(crate) const DOCK_TAIL_ROWS: u16 = 5;

pub(crate) fn is_wide(area: Rect) -> bool {
    area.width >= WIDE_MIN_COLS
}

pub(crate) struct Areas {
    pub status: Rect,
    pub body: Rect,
    pub dock: Option<Rect>,
    pub composer: Option<Rect>,
}

/// The agent tab always has a composer; plugin tabs dock one only when wide and `dock_open`.
pub(crate) fn split(area: Rect, on_agent_tab: bool, dock_open: bool, composer_lines: u16) -> Areas {
    let [status, rest] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);
    if !on_agent_tab && !(dock_open && is_wide(area)) {
        return Areas {
            status,
            body: rest,
            dock: None,
            composer: None,
        };
    }
    let composer_h = composer_lines.clamp(1, 6) + 2;
    let tail = if !on_agent_tab && area.height >= DOCK_TAIL_MIN_ROWS {
        DOCK_TAIL_ROWS
    } else {
        0
    };
    let [body, dock, composer] = Layout::vertical([
        Constraint::Min(0),
        Constraint::Length(tail),
        Constraint::Length(composer_h),
    ])
    .areas(rest);
    Areas {
        status,
        body,
        dock: (tail > 0).then_some(dock),
        composer: Some(composer),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_breakpoint_is_110_columns() {
        assert!(!is_wide(Rect::new(0, 0, 109, 40)));
        assert!(is_wide(Rect::new(0, 0, 110, 40)));
    }

    #[test]
    fn plugin_tab_docks_the_composer_only_when_wide() {
        let wide = split(Rect::new(0, 0, 120, 40), false, true, 1);
        assert!(wide.dock.is_some() && wide.composer.is_some());
        assert_eq!(wide.composer.map(|c| c.height), Some(3));
        let narrow = split(Rect::new(0, 0, 100, 40), false, true, 1);
        assert!(narrow.dock.is_none() && narrow.composer.is_none());
        let short = split(Rect::new(0, 0, 120, 20), false, true, 9);
        assert!(short.dock.is_none());
        assert_eq!(short.composer.map(|c| c.height), Some(8));
        let agent = split(Rect::new(0, 0, 80, 24), true, false, 2);
        assert!(agent.dock.is_none());
        assert_eq!(agent.status.height, 1);
        assert_eq!(
            agent.body.height + agent.composer.map_or(0, |c| c.height),
            23
        );
    }
}
