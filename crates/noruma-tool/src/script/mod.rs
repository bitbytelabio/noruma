//! What the scripts of `Bash` and `Eval` may do with the agent's tools, and the tools as commands
//! of the shell.

pub(crate) mod calls;
pub(crate) mod cli;
pub(crate) mod link;

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use noruma_llm::types::ContentBlock;
use serde_json::{Map, Value};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub use self::cli::closest;

use crate::deferred::{EXECUTE_EXTRA_TOOL_NAME, SEARCH_EXTRA_TOOLS_NAME, ToolList};
use crate::registry::Registry;
use crate::tool::ToolResult;

/// Calls one script may have running; more wait for their turn.
pub const MAX_PARALLEL: usize = 32;
/// Calls of one script, those of the scripts it starts included.
pub const MAX_CALLS: usize = 1_000;
/// How deep scripts may start scripts: `Bash` in `Eval` in `Bash`.
pub const MAX_DEPTH: usize = 3;
/// Largest answer a script gets.
pub const MAX_ANSWER: usize = 32 << 20;
/// Bytes of large answers that may wait at the same time until the scripts of a run read them.
/// Calls whose answers do not fit wait with them.
const MAX_WAITING: usize = 64 << 20;
/// Longest a script runs, the time it waits for tools included.
pub(crate) const MAX_RUN: Duration = Duration::from_secs(600);

/// Tools of this SDK that wait for a person or change how the run goes on.
const DIRECT_ONLY: [&str; 3] = ["AskUserQuestion", "EnterPlanMode", "ExitPlanMode"];

/// Names a script means something else by: what a shell has built in, and the programs that every
/// system has. A tool of such a name is reached as `tool <name>`.
const TAKEN: &str = " . : [ alias awk base64 basename bash bg bind break builtin caller case cat cd \
chgrp chmod chown clear cmp column comm command compare compgen complete continue coproc cp curl cut date \
dd declare df diff dig dirname dirs disown do done du echo elif else enable env esac eval exec exit \
expand export expr false fc fg fi file find fmt fold for free function getopts git grep groups gunzip \
gzip hash head help history host hostname id if in install jobs join jq kill let link ln local \
logout ls make man mapfile md5sum mkdir mkfifo mktemp more mount mv nc nice nl node nohup nproc od \
openssl paste patch perl pgrep php ping pip pip3 pkill popd printenv printf ps pushd pwd python \
python3 read readarray readlink readonly realpath return rev rm rmdir ruby script sed select seq set \
sh sha1sum sha256sum shift shopt shuf sleep sort source split ssh stat strings stty su sudo suspend \
sync tac tail tar tee test then time timeout times top touch tr trap true truncate tty type typeset \
ulimit umask unalias uname uniq unlink unset until unzip uptime users wait watch wc wget which while \
who whoami write xargs xxd yes zcat zip ";

/// How scripts reach the tools of an agent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScriptTools {
    /// Makes every tool a command of `Bash` (Linux only). The program is put in front of the
    /// shell and has to run it under [`noruma_toolcmd::supervise`]; it is empty when the `bash`
    /// found on `PATH` does that itself once [`noruma_toolcmd::ENV_LINK`] is set. `None`: tools
    /// are no commands.
    pub launcher: Option<Vec<String>>,
    /// More tools that no script may call, because they end the run, pause it or wait for a person.
    pub direct_only: Vec<String>,
    /// What `cat <scheme>://…` prints, besides `proc://` for background tasks and `skill://`.
    pub addresses: Vec<Address>,
    /// Shown in the description of `Bash` in place of the general ones.
    pub examples: Vec<Example>,
}

/// A line of shell that calls a tool.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Example {
    /// It is shown to agents that have this tool.
    pub tool: String,
    pub line: String,
}

/// One kind of address: a tool that shows what it names.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Address {
    /// Without `://`.
    pub scheme: String,
    pub tool: String,
    /// The parameter that gets the rest of the address.
    pub param: String,
    /// Put in front of a rest that is a bare number.
    pub number_prefix: String,
    /// The other parameters of the call.
    pub input: Map<String, Value>,
}

static INSTALLED: OnceLock<Arc<ScriptTools>> = OnceLock::new();

impl ScriptTools {
    /// Makes this the choice of every run of the process that brings none of its own. Only the
    /// first call counts.
    pub fn install(self) {
        let _ = INSTALLED.set(Arc::new(self));
    }

    /// What [`ScriptTools::install`] set.
    #[must_use]
    pub fn installed() -> Option<Arc<ScriptTools>> {
        INSTALLED.get().cloned()
    }

    /// Whether only the model itself may call `tool`.
    #[must_use]
    pub fn is_direct_only(&self, tool: &str) -> bool {
        DIRECT_ONLY.contains(&tool) || self.direct_only.iter().any(|name| name == tool)
    }
}

/// What the scripts of one run may call.
pub struct ScriptScope {
    pub tools: Arc<ScriptTools>,
    pub registry: Arc<Registry>,
    /// Tools the model does not see and reaches through `ExecuteExtraTool`.
    pub deferred: HashSet<String>,
    /// Kibibytes left of [`MAX_WAITING`].
    room: Arc<Semaphore>,
}

impl ScriptScope {
    #[must_use]
    pub fn new(
        tools: Arc<ScriptTools>,
        registry: Arc<Registry>,
        deferred: HashSet<String>,
    ) -> Self {
        Self {
            tools,
            registry,
            deferred,
            room: Arc::new(Semaphore::new(MAX_WAITING >> 10)),
        }
    }

    /// Waits for room for an answer of `size` bytes. A small one is under way at once and needs
    /// none.
    pub(crate) async fn room_for(&self, size: usize) -> Option<OwnedSemaphorePermit> {
        if size <= noruma_toolcmd::WINDOW {
            return None;
        }
        let size = size.min(MAX_WAITING).div_ceil(1 << 10);
        let size = u32::try_from(size).expect("the limit is far below 4 GiB");
        Arc::clone(&self.room).acquire_many_owned(size).await.ok()
    }

    /// Whether the tools are commands of `Bash` here.
    #[must_use]
    pub fn has_commands(&self) -> bool {
        cfg!(target_os = "linux") && self.tools.launcher.is_some()
    }

    /// The tools that a script may call, in the order they were registered.
    pub(crate) fn callable(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .registry
            .list()
            .iter()
            .map(|tool| tool.name().to_owned())
            .collect();
        names.retain(|name| {
            // Their own names do what these two are for.
            ![SEARCH_EXTRA_TOOLS_NAME, EXECUTE_EXTRA_TOOL_NAME].contains(&name.as_str())
                && !self.tools.is_direct_only(name)
        });
        names
    }

    /// The names that a script can use: the tools it may call and the two of the deferred ones,
    /// for a model that is used to them.
    pub(crate) fn names(&self) -> Vec<String> {
        let mut names = self.callable();
        for name in [SEARCH_EXTRA_TOOLS_NAME, EXECUTE_EXTRA_TOOL_NAME] {
            if self.registry.get(name).is_some() {
                names.push(name.to_owned());
            }
        }
        names
    }

    /// The names that are commands: each of [`Self::names`] as it is and with dashes.
    pub(crate) fn commands(&self) -> Vec<String> {
        let mut names = self.names();
        let dashed: Vec<String> = names
            .iter()
            .filter(|name| name.contains('_'))
            .map(|name| name.replace('_', "-"))
            .collect();
        names.extend(dashed);
        names.retain(|name| !is_taken(name));
        names
    }

    /// Every address that `cat` prints here.
    pub(crate) fn addresses(&self) -> Vec<Address> {
        let own = [
            Address {
                scheme: "proc".to_owned(),
                tool: "TaskOutput".to_owned(),
                param: "task_id".to_owned(),
                number_prefix: "task_".to_owned(),
                input: Map::from_iter([("max_bytes".to_owned(), Value::from(MAX_ANSWER))]),
            },
            Address {
                scheme: "skill".to_owned(),
                tool: "Skill".to_owned(),
                param: "skill".to_owned(),
                ..Address::default()
            },
        ];
        let mut all = self.tools.addresses.clone();
        for address in own {
            if !all.iter().any(|a| a.scheme == address.scheme) {
                all.push(address);
            }
        }
        all.retain(|address| self.registry.get(&address.tool).is_some());
        all
    }

    /// What the description of `Bash` says about the commands.
    #[must_use]
    pub fn note(&self) -> String {
        let own = [
            ("Grep", "Grep --pattern TODO --path src | sort | uniq -c"),
            (
                "Read",
                r#"for f in a.rs b.rs; do Read --file_path "$f" | head -20; done"#,
            ),
        ]
        .map(|(tool, line)| Example {
            tool: tool.to_owned(),
            line: line.to_owned(),
        });
        let examples = if self.tools.examples.is_empty() {
            &own[..]
        } else {
            &self.tools.examples
        };
        let mut note = String::from(
            "\n\nYour tools are commands here, so one call can loop, filter and use files:",
        );
        for example in examples {
            if self.registry.get(&example.tool).is_some() {
                note.push('\n');
                note.push_str(&example.line);
            }
        }
        let (taken, names): (Vec<String>, Vec<String>) = self
            .callable()
            .into_iter()
            .filter(|name| !self.deferred.contains(name))
            .partition(|name| is_taken(name));
        note.push_str("\nParameters are flags (`--name value`, repeated for a list, or `-j JSON|@file|-`); `<tool> --help` lists them. Answers go whole to stdout, errors to stderr with status 1. In python3: `import tool; tool.<name>(key=value)`. They work until the call returns, not in the background.\nCommands: ");
        note.push_str(&names.join(" "));
        for name in taken {
            note.push_str(" `tool ");
            note.push_str(&name);
            note.push('`');
        }
        if !self.deferred.is_empty() {
            note.push_str(" and every tool that ExecuteExtraTool runs");
        }
        note
    }

    /// What the description of [`EXECUTE_EXTRA_TOOL_NAME`] says about the tools of `list` that are
    /// deferred here. Empty when there is none.
    #[must_use]
    pub fn list_note(&self, list: &ToolList) -> String {
        let is_there =
            |name: &str| self.deferred.contains(name) && self.registry.get(name).is_some();
        let has_commands = self.has_commands() && self.registry.get("Bash").is_some();
        let lines = list.render(
            is_there,
            |name| self.tools.is_direct_only(name),
            |name| has_commands && is_taken(name),
        );
        if lines.is_empty() {
            return lines;
        }
        let mut ways = String::new();
        if has_commands {
            ways.push_str(
                " as Bash commands (`<name> --help` prints usage, arguments and examples),",
            );
        }
        if self.registry.get("Eval").is_some() {
            ways.push_str(" in Eval as `await tool.<name>(key=value)`,");
        }
        let here = if ways.is_empty() { " here" } else { " or here" };
        format!(
            "\n\nThese work at once, without a search:{ways}{here}. A wrong call is answered with the right one. A tool built for the job beats rebuilding it in a shell.{lines}"
        )
    }
}

/// Whether a shell command of this name is something else.
fn is_taken(name: &str) -> bool {
    TAKEN.split_ascii_whitespace().any(|taken| taken == name)
        || [noruma_toolcmd::TOOL_COMMAND, noruma_toolcmd::CAT_COMMAND].contains(&name)
}

/// Bytes of `answer` that a script gets: its texts and its images.
#[must_use]
pub fn answer_size(answer: &ToolResult) -> usize {
    let size = |block: &ContentBlock| match block {
        ContentBlock::Text { text } => text.len(),
        ContentBlock::Image { source } => source["data"].as_str().map_or(0, str::len),
        _ => 0,
    };
    answer.content.iter().map(size).sum()
}

/// Marks the context of a call that a script made; hooks find it there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptCall {
    /// The `tool_use_id` of the call whose script made this one.
    pub parent: String,
    /// The tools whose scripts are running, the outermost first.
    pub chain: Arc<[String]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_count_as_part_of_an_answer() {
        let source = serde_json::json!({"type": "base64", "data": "x".repeat(700)});
        let answer = ToolResult {
            content: vec![ContentBlock::text("four"), ContentBlock::image(source)],
            ..ToolResult::default()
        };
        assert_eq!(answer_size(&answer), 704);
    }

    #[tokio::test]
    async fn large_answers_wait_for_room() {
        let scope = ScriptScope::new(Arc::default(), Arc::default(), HashSet::new());
        assert!(scope.room_for(noruma_toolcmd::WINDOW).await.is_none());
        let first = scope.room_for(MAX_ANSWER).await;
        let second = scope.room_for(MAX_ANSWER).await;
        assert!(first.is_some() && second.is_some());
        let waits = Duration::from_millis(50);
        let third = tokio::time::timeout(waits, scope.room_for(2 << 20)).await;
        assert!(third.is_err(), "there is no room");
        drop(first);
        let third = tokio::time::timeout(Duration::from_secs(5), scope.room_for(2 << 20)).await;
        assert!(third.expect("there is room").is_some());
    }
}
