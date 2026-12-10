//! Operator tabs for noruma-tui: Proxy (flow table, intercept) and Repeater.

mod proxy;
mod repeater;

use noruma_tui::TuiTabPlugin;
use tokio::sync::mpsc;

use crate::runtime::KageHandle;

/// The Proxy and Repeater tabs bound to `handle`, in that order; Proxy `r` sends the selected
/// flow to Repeater.
///
/// ```ignore
/// let mut runner = TuiRunner::new(session, bridge);
/// for p in noruma_kage::tui::plugins(&handle) {
///     runner = runner.plugin(p);
/// }
/// ```
#[must_use]
pub fn plugins(handle: &KageHandle) -> Vec<Box<dyn TuiTabPlugin>> {
    let (to_repeater, from_proxy) = mpsc::unbounded_channel();
    vec![
        Box::new(proxy::ProxyTab::new(handle.clone(), to_repeater)),
        Box::new(repeater::RepeaterTab::new(handle.clone(), from_proxy)),
    ]
}
