//! Tools called by the scripts of `Bash` and `Eval`, through the whole pipeline of a run and with a
//! real shell.

#[cfg(target_os = "linux")]
mod linux;

fn main() {
    #[cfg(target_os = "linux")]
    linux::main();
}
