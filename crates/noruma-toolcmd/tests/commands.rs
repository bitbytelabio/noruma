//! Real commands under a real supervisor, answered by a host in this test. Linux only, as the
//! supervisor is.

#[cfg(target_os = "linux")]
mod linux;

fn main() {
    #[cfg(target_os = "linux")]
    linux::main();
}
