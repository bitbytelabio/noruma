//! Running recursive third-party code whose depth follows its input.

use std::thread;

use tokio::sync::oneshot;

/// Runs `f` on a thread of its own with `stack` bytes of stack, or returns `None` when the thread
/// cannot be started or `f` panics. Overflowing a stack ends the whole process, so the caller
/// must know that `stack` is enough for the input. Unused stack costs address space only.
pub(crate) async fn run<T: Send + 'static>(
    stack: usize,
    f: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (tx, rx) = oneshot::channel();
    thread::Builder::new()
        .name("noruma-big-stack".to_owned())
        .stack_size(stack)
        .spawn(move || {
            // The caller may have given up waiting.
            let _ = tx.send(f());
        })
        .ok()?;
    rx.await.ok()
}
