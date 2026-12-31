//! The host of the tool commands of one shell command: it reads the calls from the link, runs them
//! through the dispatcher of the agent and sends the answers.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{BuildHasher as _, RandomState};
use std::io::{self, PipeReader, PipeWriter};
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use noruma_llm::context::{CancelFn, Ctx};
use noruma_llm::types::{ContentBlock, Message};
use noruma_toolcmd::{
    ALONE, Arg, Body, CAT_COMMAND, Decoder, ENV_LINK, Frame, MAGIC, MAX_CHUNK, MAX_INPUT, Request,
    Start, TOOL_COMMAND, WINDOW, chunks,
};
use serde_json::Value;
use serde_json::value::RawValue;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::unix::pipe;
use tokio::sync::{Notify, Semaphore, mpsc, oneshot};
use tokio::task::JoinHandle;

use super::calls::{Calls, Clock};
use super::cli::{self, Parsed};
use super::{MAX_PARALLEL, ScriptScope};
use crate::deferred::fit_call;
use crate::process::ProcessCommand;
use crate::schema::{Schema, fit_input};
use crate::tool::{DispatchFn, Tool, ToolContext, ToolResult};

/// Input that calls may have sent and not finished, together.
const MAX_PENDING_INPUT: usize = 4 * MAX_INPUT;
/// Frames that wait to be written.
const QUEUE: usize = 16;
/// How long the rest of a greeting may take. It is written at once: a part of one is that of a
/// supervisor of another version, which then waits for an answer.
const GREETING: Duration = Duration::from_secs(2);
/// How long the last frames may take to be written.
const LAST_WRITES: Duration = Duration::from_secs(1);
const OTHER_VERSION: &str =
    "[the program that starts commands here is of another version than the agent: update it]\n";
/// Exit status of a tool that failed.
const FAILED: u8 = 1;
/// Exit status of a call that was written wrong.
const USAGE: u8 = 2;

/// The tools of a call as the shell command that it runs gets them.
pub(crate) struct Offer {
    scope: Arc<ScriptScope>,
    dispatch: DispatchFn,
    session_dir: Option<PathBuf>,
    /// The word its supervisor begins with. Whatever else speaks on the link does not know it.
    hello: String,
}

/// This side of the streams of a supervised command.
pub(crate) struct Pipes {
    input: PipeWriter,
    output: PipeReader,
    /// The output of the command, for what comes on the link without a supervisor.
    plain: PipeWriter,
}

impl Pipes {
    /// Connects `command`, whose output goes to `out`.
    pub(crate) fn connect(command: &mut Command, out: PipeWriter) -> io::Result<Self> {
        let (stdin, input) = io::pipe()?;
        let (output, stderr) = io::pipe()?;
        let plain = out.try_clone()?;
        command.stdin(stdin).stdout(out).stderr(stderr);
        Ok(Self {
            input,
            output,
            plain,
        })
    }
}

impl Offer {
    /// What `tc` offers its scripts, if anything.
    pub(crate) fn of(tc: &ToolContext) -> Option<Self> {
        let scope = tc.scripts.as_ref().filter(|scope| scope.has_commands())?;
        Some(Self {
            scope: Arc::clone(scope),
            dispatch: tc.dispatch.clone()?,
            session_dir: tc.working_dir.clone(),
            hello: format!("{:016x}", RandomState::new().hash_one(&tc.tool_use_id)),
        })
    }

    /// The process that runs `command` under the supervisor; `shell` makes the one of a line.
    pub(crate) fn supervised(
        &self,
        command: &str,
        shell: impl FnOnce(&str) -> ProcessCommand,
    ) -> ProcessCommand {
        let launcher = self.scope.tools.launcher.as_deref().unwrap_or_default();
        shell(&format!("{ALONE}{command}")).supervised_by(launcher, ENV_LINK, &self.hello)
    }

    /// Answers the calls of the command behind `pipes` with the rights of `ctx`.
    pub(crate) fn serve(self, ctx: &Ctx, clock: &Arc<Clock>, pipes: Pipes) -> io::Result<Link> {
        let input = pipe::Sender::from_owned_fd(OwnedFd::from(pipes.input))?;
        let output = pipe::Receiver::from_owned_fd(OwnedFd::from(pipes.output))?;
        let plain = pipes.plain;
        let aborted = ctx.clone();
        let (ctx, stop) = ctx.with_cancel();
        let end = Arc::new(Notify::new());
        let server = Server {
            scope: self.scope,
            dispatch: self.dispatch,
            session_dir: self.session_dir,
            aborted,
            ctx,
            clock: Arc::clone(clock),
            slots: Arc::new(Semaphore::new(MAX_PARALLEL)),
            live: HashMap::new(),
            pending_input: 0,
            calls: Calls::new(),
            served: Served::default(),
        };
        let hello = [&MAGIC, self.hello.as_bytes()].concat();
        let task = tokio::spawn(server.run(hello, input, output, plain, Arc::clone(&end)));
        Ok(Link { task, stop, end })
    }
}

/// The served link of a running command. Dropping it ends the right to call.
pub(crate) struct Link {
    task: JoinHandle<Served>,
    stop: CancelFn,
    end: Arc<Notify>,
}

/// What the calls of a command left for the conversation.
#[derive(Default)]
pub(crate) struct Served {
    pub(crate) extra: Vec<Message>,
    /// How many calls there were.
    pub(crate) calls: usize,
}

impl Link {
    /// Ends the right to call: calls that run are canceled, and later ones are told that the call
    /// of the command is over.
    pub(crate) async fn close(mut self) -> Served {
        self.stop.cancel();
        self.end.notify_one();
        (&mut self.task).await.unwrap_or_default()
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        self.stop.cancel();
        self.end.notify_one();
    }
}

/// A call that a client has begun.
struct Live {
    input: Vec<u8>,
    /// Bytes of input that it holds, or its run does.
    held: usize,
    /// Its input is larger than there is room for.
    is_too_large: bool,
    is_running: bool,
    cancel: CancelFn,
    ctx: Ctx,
    credit: Arc<Semaphore>,
}

struct Server {
    scope: Arc<ScriptScope>,
    dispatch: DispatchFn,
    session_dir: Option<PathBuf>,
    /// Canceled when the command is aborted.
    aborted: Ctx,
    /// Canceled when its call is over, in whatever way.
    ctx: Ctx,
    clock: Arc<Clock>,
    slots: Arc<Semaphore>,
    live: HashMap<u32, Live>,
    pending_input: usize,
    calls: Calls<Vec<Message>>,
    served: Served,
}

impl Server {
    async fn run(
        mut self,
        hello: Vec<u8>,
        input: pipe::Sender,
        mut output: pipe::Receiver,
        plain: PipeWriter,
        end: Arc<Notify>,
    ) -> Served {
        let mut head = Vec::new();
        let mut buf = vec![0; MAX_CHUNK];
        let mut has_ended = false;
        let is_linked = loop {
            let read = tokio::select! {
                read = output.read(&mut buf) => read,
                () = end.notified() => {
                    has_ended = true;
                    break false;
                }
                () = tokio::time::sleep(GREETING), if !head.is_empty() => break false,
            };
            let Ok(n @ 1..) = read else {
                break false;
            };
            head.extend_from_slice(&buf[..n]);
            if head.len() >= hello.len() || !hello.starts_with(&head) {
                break head.starts_with(&hello);
            }
        };
        if !is_linked {
            drop(input);
            if head.starts_with(&MAGIC[..MAGIC.len() - 1]) {
                head = OTHER_VERSION.as_bytes().to_vec();
            }
            // It goes on when the command does, in the background.
            let copy = tokio::spawn(copy_plain(head, output, plain));
            if !has_ended {
                end.notified().await;
            }
            let _ = tokio::time::timeout(LAST_WRITES, copy).await;
            return self.served;
        }
        drop(plain);

        let (tx, rx) = mpsc::channel(QUEUE);
        let (last, last_rx) = oneshot::channel();
        let mut writer = tokio::spawn(write_frames(input, rx, last_rx));
        let schemes = self.scope.addresses().into_iter().map(|a| a.scheme);
        let start = Start {
            commands: self.scope.commands(),
            schemes: schemes.collect(),
        };
        let _ = tx.send(Frame::new(0, Body::Start(start)).to_bytes()).await;
        let mut decoder = Decoder::default();
        decoder.push(&head[hello.len()..]);
        let mut is_open = true;
        while is_open {
            tokio::select! {
                read = output.read(&mut buf) => match read {
                    Ok(n @ 1..) => {
                        decoder.push(&buf[..n]);
                        is_open = self.take_frames(&mut decoder, &tx);
                    }
                    _ => is_open = false,
                },
                Some((call, ended)) = self.calls.next(), if !self.calls.is_empty() => {
                    let call = call.and_then(|call| u32::try_from(call).ok());
                    if let Some(call) = call {
                        self.forget(call);
                    }
                    match (ended, call) {
                        (Ok(extra), _) => self.served.extra.extend(extra),
                        (Err(_), Some(call)) => {
                            // Not from here: a full link is only read empty when this reads on.
                            let tx = tx.clone();
                            tokio::spawn(async move {
                                let why = b"the tool ended without an answer\n".to_vec();
                                for body in [Body::Err(why), Body::Exit(FAILED)] {
                                    let _ = tx.send(Frame::new(call, body).to_bytes()).await;
                                }
                            });
                        }
                        (Err(_), None) => {}
                    }
                }
                () = end.notified() => is_open = false,
            }
        }
        // Without this last word the command is aborted, with all that it started.
        let is_aborted = self.aborted.err().is_some();
        if !is_aborted {
            let why = "the call that started this command has ended; run the rest in a new one";
            let _ = last.send(Frame::new(0, Body::End(why.to_owned())).to_bytes());
        }
        for live in self.live.values() {
            live.cancel.cancel();
            live.credit.close();
        }
        drop(tx);
        if is_aborted {
            writer.abort();
        }
        let late = self.calls.settle().await;
        self.served.extra.extend(late.into_iter().flatten());
        // A slow supervisor still gets the last word, after this.
        let _ = tokio::time::timeout(LAST_WRITES, &mut writer).await;
        self.served
    }

    fn forget(&mut self, call: u32) {
        if let Some(live) = self.live.remove(&call) {
            self.pending_input -= live.held;
        }
    }

    /// Acts on what the supervisor sent. `false` when it sent something else.
    fn take_frames(&mut self, decoder: &mut Decoder, tx: &mpsc::Sender<Vec<u8>>) -> bool {
        loop {
            let frame = match decoder.next_frame() {
                Ok(Some(frame)) => frame,
                Ok(None) => return true,
                Err(_) => return false,
            };
            let call = frame.call;
            match frame.body {
                Body::Input(part) => {
                    let ctx = &self.ctx;
                    let live = self.live.entry(call).or_insert_with(|| {
                        let (ctx, cancel) = ctx.with_cancel();
                        Live {
                            input: Vec::new(),
                            held: 0,
                            is_too_large: false,
                            is_running: false,
                            cancel,
                            ctx,
                            credit: Arc::new(Semaphore::new(WINDOW)),
                        }
                    });
                    if live.is_running || live.is_too_large {
                        continue;
                    }
                    if live.held + part.len() <= MAX_INPUT
                        && self.pending_input + part.len() <= MAX_PENDING_INPUT
                    {
                        self.pending_input += part.len();
                        live.held += part.len();
                        live.input.extend_from_slice(&part);
                    } else {
                        // The call is refused once it is complete.
                        self.pending_input -= std::mem::take(&mut live.held);
                        live.input = Vec::new();
                        live.is_too_large = true;
                    }
                }
                Body::Run => self.start(call, tx),
                Body::Ack(n) => {
                    if let Some(live) = self.live.get(&call) {
                        let missing = WINDOW.saturating_sub(live.credit.available_permits());
                        live.credit.add_permits(missing.min(n as usize));
                    }
                }
                Body::Gone => {
                    let Some(live) = self.live.get(&call) else {
                        continue;
                    };
                    live.cancel.cancel();
                    live.credit.close();
                    // One that runs holds its input until it ends.
                    if !live.is_running {
                        self.forget(call);
                    }
                }
                _ => return false,
            }
        }
    }

    fn start(&mut self, call: u32, tx: &mpsc::Sender<Vec<u8>>) {
        let Some(live) = self.live.get_mut(&call).filter(|live| !live.is_running) else {
            return;
        };
        live.is_running = true;
        let input = (!live.is_too_large).then(|| std::mem::take(&mut live.input));
        self.served.calls += 1;
        let answer = Answer {
            call,
            tx: tx.clone(),
            credit: Arc::clone(&live.credit),
        };
        let run = Run {
            scope: Arc::clone(&self.scope),
            dispatch: Arc::clone(&self.dispatch),
            session_dir: self.session_dir.clone(),
            ctx: live.ctx.clone(),
        };
        let (clock, slots) = (Arc::clone(&self.clock), Arc::clone(&self.slots));
        let aborted = self.aborted.clone();
        self.calls.start(call.into(), async move {
            let request = input.map(|input| serde_json::from_slice::<Request>(&input));
            let paused = clock.pause();
            let slot = slots.acquire_owned().await;
            let mut said = match request {
                Some(Ok(request)) => run.answer(&request).await,
                Some(Err(error)) => Said::usage(format!("the call cannot be read: {error}\n")),
                None => Said::usage(format!(
                    "the input of a call is limited to {} MiB, that of all calls at a time to {} MiB\n",
                    MAX_INPUT >> 20,
                    MAX_PENDING_INPUT >> 20
                )),
            };
            drop(paused);
            let extra = std::mem::take(&mut said.extra);
            // It keeps its slot until there is room, so that few such answers wait beside the room.
            let _room = run.scope.room_for(said.size()).await;
            drop(slot);
            // An aborted command is killed. An answer would let its script go on until then.
            if aborted.err().is_none() {
                let _ = answer.send(said).await;
            }
            extra
        });
    }
}

/// Passes on what a command without a supervisor writes to its standard error.
async fn copy_plain(head: Vec<u8>, mut from: pipe::Receiver, to: PipeWriter) {
    if let Ok(mut to) = pipe::Sender::from_owned_fd(OwnedFd::from(to))
        && to.write_all(&head).await.is_ok()
    {
        let _ = tokio::io::copy(&mut from, &mut to).await;
    }
}

/// Writes `frames` until `last` comes, which goes in front of those that still wait: nobody needs
/// them any more, and it must not be lost behind them.
async fn write_frames(
    mut to: pipe::Sender,
    mut frames: mpsc::Receiver<Vec<u8>>,
    mut last: oneshot::Receiver<Vec<u8>>,
) {
    loop {
        tokio::select! {
            biased;
            last = &mut last => {
                if let Ok(last) = last {
                    let _ = to.write_all(&last).await;
                }
                return;
            }
            Some(frame) = frames.recv() => {
                if to.write_all(&frame).await.is_err() {
                    return;
                }
            }
        }
    }
}

/// The way back to one client.
struct Answer {
    call: u32,
    tx: mpsc::Sender<Vec<u8>>,
    credit: Arc<Semaphore>,
}

/// Nobody waits for the answer any more.
struct Unheard;

impl Answer {
    async fn send(&self, said: Said) -> Result<(), Unheard> {
        if let Some(at) = said.reads {
            return self.frame(Body::Read(at)).await;
        }
        self.stream(said.out.as_bytes(), Body::Out).await?;
        self.stream(said.err.as_bytes(), Body::Err).await?;
        for (image, extension) in said.images {
            self.stream(&image, Body::Image).await?;
            self.frame(Body::Save(extension.to_owned())).await?;
        }
        self.frame(Body::Exit(said.status)).await
    }

    /// Sends `bytes` as fast as the client writes them out.
    async fn stream(&self, bytes: &[u8], body: fn(Vec<u8>) -> Body) -> Result<(), Unheard> {
        for part in chunks(bytes) {
            let len = u32::try_from(part.len()).expect("a chunk is far below 4 GiB");
            let taken = self.credit.acquire_many(len).await;
            taken.map_err(|_| Unheard)?.forget();
            self.frame(body(part.to_vec())).await?;
        }
        Ok(())
    }

    async fn frame(&self, body: Body) -> Result<(), Unheard> {
        let frame = Frame::new(self.call, body).to_bytes();
        self.tx.send(frame).await.map_err(|_| Unheard)
    }
}

/// What a client prints and how it ends.
#[derive(Debug, Default)]
struct Said {
    out: String,
    err: String,
    status: u8,
    /// Images with the extension of their files.
    images: Vec<(Vec<u8>, &'static str)>,
    extra: Vec<Message>,
    /// Nothing yet: the argument with this number has to be read first.
    reads: Option<u32>,
}

impl Said {
    fn size(&self) -> usize {
        let images: usize = self.images.iter().map(|(image, _)| image.len()).sum();
        self.out.len() + self.err.len() + images
    }

    fn printed(out: String) -> Self {
        Self {
            out,
            ..Self::default()
        }
    }

    fn usage(err: String) -> Self {
        Self {
            err,
            status: USAGE,
            ..Self::default()
        }
    }

    fn of(result: ToolResult) -> Self {
        let mut said = Self {
            extra: result.extra,
            ..Self::default()
        };
        let mut text = String::new();
        for block in result.content {
            match block {
                ContentBlock::Text { text: part } => {
                    if text.is_empty() {
                        text = part;
                    } else {
                        text.push_str(&part);
                    }
                    if !text.is_empty() && !text.ends_with('\n') {
                        text.push('\n');
                    }
                }
                ContentBlock::Image { source } => match image(&source) {
                    Some(image) => said.images.push(image),
                    None => said.err.push_str(&format!("[image: {}]\n", source["url"])),
                },
                other => {
                    said.err
                        .push_str(&format!("[{} not shown]\n", other.block_type()));
                }
            }
        }
        if result.is_error {
            said.status = FAILED;
            said.err.insert_str(0, &text);
        } else {
            said.out = text;
        }
        said
    }
}

fn image(source: &Value) -> Option<(Vec<u8>, &'static str)> {
    let data = source.get("data")?.as_str()?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .ok()?;
    let extension = match source.get("media_type")?.as_str()? {
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "png",
    };
    Some((bytes, extension))
}

/// Parameters of the file tools that name a file or directory.
const PATH_PARAMS: [&str; 3] = ["file_path", "path", "paths"];
/// The tools that work on files and take a path relative to the directory of the session.
const FILE_TOOLS: [&str; 10] = [
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "LS",
    "Glob",
    "Grep",
    "Find",
    "AstGrep",
    "AstEdit",
];

/// One call on its way through the agent.
struct Run {
    scope: Arc<ScriptScope>,
    dispatch: DispatchFn,
    session_dir: Option<PathBuf>,
    ctx: Ctx,
}

impl Run {
    async fn answer(&self, request: &Request) -> Said {
        let (name, args) = match request.args.split_first() {
            _ if request.name == CAT_COMMAND => return self.show(&request.args).await,
            Some((Arg::Text(name), args)) if request.name == TOOL_COMMAND => (name, args),
            None if request.name == TOOL_COMMAND => return self.list(),
            _ => (&request.name, request.args.as_slice()),
        };
        if request.name == TOOL_COMMAND && matches!(name.as_str(), "-h" | "--help" | "--list") {
            return self.list();
        }
        let registry = &self.scope.registry;
        let found = registry
            .get(name)
            .or_else(|| registry.get(&registry.respelled(name)?));
        let Some(tool) = found else {
            let names = self.scope.callable();
            let meant = cli::closest(name, names.iter().map(String::as_str));
            let meant = meant.map_or_else(String::new, |meant| format!("; did you mean {meant}?"));
            return Said::usage(format!("no tool is named {name}{meant}\n"));
        };
        let empty = Schema::new();
        let schema = tool.input_schema().unwrap_or(&empty);
        let mut input = match cli::parse(schema, args) {
            Ok(Parsed::Help(None)) => return Said::printed(help(None, &tool, schema)),
            Ok(Parsed::Help(Some(topic))) => {
                return Said::printed(help(Some(&topic), &tool, schema));
            }
            Ok(Parsed::Call(input)) => input,
            Ok(Parsed::Reads(at)) => {
                let at = request.args.len() - args.len() + at;
                return Said {
                    reads: u32::try_from(at).ok(),
                    ..Said::default()
                };
            }
            Err(problem) => return Said::usage(cli::wrong_call(tool.name(), schema, &problem)),
        };
        if FILE_TOOLS.contains(&tool.name()) {
            self.stay_in(&request.cwd, schema, &mut input);
        }
        let input = Value::Object(input).to_string();
        let fitted = if tool.accepts_raw_input() {
            Ok(None)
        } else {
            fit_call(registry, &tool, &input)
        };
        match fitted {
            Ok(fitted) => self.call(&tool, fitted.unwrap_or(input)).await,
            Err(problem) => Said::usage(cli::wrong_call(tool.name(), schema, &problem)),
        }
    }

    async fn call(&self, tool: &Tool, input: String) -> Said {
        let input = RawValue::from_string(input).expect("JSON text");
        Said::of((self.dispatch)(self.ctx.clone(), tool.name().to_owned(), input).await)
    }

    /// Lets relative paths start at the directory of the script, as those of any program do.
    fn stay_in(&self, cwd: &str, schema: &Schema, input: &mut serde_json::Map<String, Value>) {
        let cwd = Path::new(cwd);
        if !cwd.is_absolute() || self.session_dir.as_deref() == Some(cwd) {
            return;
        }
        let from_here = |path: &mut Value| {
            if let Value::String(path) = path
                && !path.is_empty()
                && !path.starts_with('~')
                && !Path::new(path.as_str()).is_absolute()
            {
                *path = cwd.join(path.as_str()).to_string_lossy().into_owned();
            }
        };
        for name in PATH_PARAMS {
            match input.get_mut(name) {
                Some(Value::Array(all)) => all.iter_mut().for_each(from_here),
                Some(one) => from_here(one),
                None => {}
            }
        }
        let takes_path = |name| {
            let props = schema.get("properties");
            props.is_some_and(|props| props.get(name).is_some())
        };
        let has_path = PATH_PARAMS.iter().any(|name| input.contains_key(*name));
        if !has_path && takes_path("path") {
            input.insert("path".to_owned(), cwd.to_string_lossy().into());
        }
    }

    /// Every tool with what it does.
    fn list(&self) -> Said {
        let mut out = String::from("usage: tool <name> [--parameter value ...]\n");
        for name in self.scope.callable() {
            if let Some(tool) = self.scope.registry.get(&name) {
                out.push_str(&format!(
                    "  {name}  {}\n",
                    cli::sentence(tool.description())
                ));
            }
        }
        Said::printed(out)
    }

    /// What an address names.
    async fn show(&self, args: &[Arg]) -> Said {
        let Some(Arg::Text(text)) = args.first() else {
            return Said::usage("cat: no address\n".to_owned());
        };
        let known = self.scope.addresses();
        let found = text.split_once("://").and_then(|(scheme, rest)| {
            let address = known.into_iter().find(|a| a.scheme == scheme)?;
            Some((address, rest))
        });
        let Some((address, rest)) = found else {
            return Said::usage(format!("cat: {text}: unknown address\n"));
        };
        let Some(tool) = self.scope.registry.get(&address.tool) else {
            return Said::usage(format!("cat: {text}: unknown address\n"));
        };
        let is_number = !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
        let prefix = if is_number {
            address.number_prefix.as_str()
        } else {
            ""
        };
        let mut input = address.input;
        input.insert(address.param, format!("{prefix}{rest}").into());
        let input = Value::Object(input).to_string();
        match fit_input(tool.input_schema(), &input) {
            Ok(fitted) => self.call(&tool, fitted.unwrap_or(input)).await,
            Err(problem) => Said::usage(format!("cat: {text}: {problem}\n")),
        }
    }
}

fn help(topic: Option<&str>, tool: &Tool, schema: &Schema) -> String {
    let (name, prompt) = (tool.name(), tool.prompt());
    let mut description = Cow::Borrowed(tool.description());
    if !prompt.is_empty() {
        description.to_mut().push_str(&format!("\n\n{prompt}"));
    }
    match topic {
        Some(topic) => cli::help_on(topic, name, &description, schema),
        None => cli::help(name, &description, schema),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// Without it the supervisor would kill a command that goes on in the background.
    #[tokio::test]
    async fn the_last_word_gets_through_a_full_link() {
        let (reader, writer) = io::pipe().expect("a pipe");
        let to = pipe::Sender::from_owned_fd(OwnedFd::from(writer)).expect("its writer");
        let (tx, rx) = mpsc::channel(QUEUE);
        let (last, last_rx) = oneshot::channel();
        let writer = tokio::spawn(write_frames(to, rx, last_rx));
        let part = Frame::new(1, Body::Out(vec![0; MAX_CHUNK])).to_bytes();
        while let Ok(Ok(())) =
            tokio::time::timeout(Duration::from_millis(100), tx.send(part.clone())).await
        {}
        last.send(Frame::new(0, Body::End("over".to_owned())).to_bytes())
            .expect("it is awaited");
        let mut from = pipe::Receiver::from_owned_fd(OwnedFd::from(reader)).expect("its reader");
        let mut all = Vec::new();
        let read = tokio::time::timeout(Duration::from_secs(5), from.read_to_end(&mut all));
        read.await.expect("the link ends").expect("it is read");
        writer.await.expect("no panic");
        let mut decoder = Decoder::default();
        decoder.push(&all);
        let mut end = None;
        while let Some(frame) = decoder.next_frame().expect("whole frames") {
            end = Some(frame.body);
        }
        assert_eq!(end, Some(Body::End("over".to_owned())));
    }

    #[tokio::test]
    async fn an_input_that_is_too_large_is_dropped_and_its_call_refused() {
        let scope = ScriptScope::new(Arc::default(), Arc::default(), HashSet::new());
        let ctx = Ctx::background();
        let mut server = Server {
            scope: Arc::new(scope),
            dispatch: Arc::new(|_: Ctx, _: String, _: Box<RawValue>| {
                Box::pin(async { ToolResult::error("no call is complete") })
            }),
            session_dir: None,
            aborted: ctx.clone(),
            ctx,
            clock: Arc::new(Clock::new(Duration::from_secs(60))),
            slots: Arc::new(Semaphore::new(1)),
            live: HashMap::new(),
            pending_input: 0,
            calls: Calls::new(),
            served: Served::default(),
        };
        let (tx, mut rx) = mpsc::channel(QUEUE);
        let mut decoder = Decoder::default();
        let part = Frame::new(1, Body::Input(vec![b' '; MAX_CHUNK])).to_bytes();
        for _ in 0..MAX_INPUT / MAX_CHUNK {
            decoder.push(&part);
            assert!(server.take_frames(&mut decoder, &tx));
        }
        assert_eq!(server.pending_input, MAX_INPUT);
        for _ in 0..3 {
            decoder.push(&part);
            assert!(server.take_frames(&mut decoder, &tx));
        }
        assert_eq!(server.pending_input, 0);
        assert!(server.live[&1].input.is_empty());
        decoder.push(&Frame::new(1, Body::Run).to_bytes());
        assert!(server.take_frames(&mut decoder, &tx));
        let answer = tokio::time::timeout(Duration::from_secs(5), rx.recv());
        let answer = answer.await.expect("an answer in time").expect("a frame");
        let answer = String::from_utf8_lossy(&answer).into_owned();
        assert!(answer.contains("limited to 16 MiB"), "{answer}");
    }
}
