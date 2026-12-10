//! Named ANSI colours, so the terminal's own palette applies.

use ratatui::style::Color;

pub(crate) const ACCENT: Color = Color::Cyan;
pub(crate) const MUTED: Color = Color::DarkGray;
pub(crate) const OK: Color = Color::Green;
pub(crate) const WARN: Color = Color::Yellow;
pub(crate) const ERR: Color = Color::Red;
pub(crate) const CODE: Color = Color::Magenta;
