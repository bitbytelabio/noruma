//! Tools of an agent as commands inside its shell.
//!
//! A command that may call tools runs under a [supervisor](supervise), the first process of the
//! command. It puts one link per tool in front of `PATH`; a link starts the [client](run_client),
//! which hands its arguments to the supervisor over a Unix socket and prints the answer. The
//! supervisor and the host of the agent exchange [`Frame`]s over the command's standard input
//! and standard error, so wherever a command can run, its tools can be called and nothing else
//! has to be reachable. The command itself reads no input and writes both its outputs to
//! standard output.
//!
//! Only a descendant of the supervisor may call: the kernel names the peer of a connection, and
//! its parents lead to the supervisor or they do not. So there is no secret to steal from the
//! environment or a process list, and the right to call ends with the supervisor.

mod client;
mod frame;
#[cfg(target_os = "linux")]
mod supervisor;

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;

pub use client::{is_client, run_client};
pub use frame::{Arg, BadFrame, Body, Decoder, Frame, MAX_CHUNK, Request, Start, chunks};
#[cfg(target_os = "linux")]
pub use supervisor::supervise;

/// Set for a program that should run its command under a supervisor, to a word that the
/// supervisor greets the host with. A program that does not know it runs the command as ever,
/// without tools; nothing it prints begins with that word.
pub const ENV_LINK: &str = "NORUMA_TOOL_LINK";
/// Names the directory of the running supervisor to its clients.
pub const ENV_DIR: &str = "NORUMA_TOOLS";
/// First bytes of a supervisor on the link, before the word of [`ENV_LINK`]; the last one changes
/// with the protocol. Anything else there is plain text of a program that runs the command without
/// one.
pub const MAGIC: [u8; 4] = *b"\0NT2";
/// Begins the line of a shell that should run under a supervisor, which takes it off. A shell
/// without one reads nothing by it and writes its errors to its output, as under a supervisor.
pub const ALONE: &str = "exec </dev/null 2>&1; ";
/// Bytes of an answer that may be under way to one client. It asks for more as it writes them out,
/// so a client whose reader stands still holds up only its own answer.
pub const WINDOW: usize = 1 << 20;
/// Largest input of one call: its arguments with the files and the standard input they name.
pub const MAX_INPUT: usize = 16 << 20;
/// The command that reaches every tool, `tool <name> …`.
pub const TOOL_COMMAND: &str = "tool";
/// The command that prints addresses and leaves everything else to the system's program.
pub const CAT_COMMAND: &str = "cat";

/// How the name of the directory of a supervisor begins.
const DIR_PREFIX: &str = "noruma-tools-";
/// Name of the socket in the directory of a supervisor.
const SOCKET: &str = "sock";
/// Directory of the commands in it.
const BIN: &str = "bin";
/// File with the address schemes that [`CAT_COMMAND`] takes, one per line.
const SCHEMES: &str = "schemes";
/// Exit status of a tool that failed.
const FAILED: u8 = 1;
/// Exit status of a call that could not be understood.
const USAGE: u8 = 2;

/// Whether `path` is a program that can be started.
fn is_executable(path: &Path) -> bool {
    let meta = fs::metadata(path);
    meta.is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}
