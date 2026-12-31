//! The first process of a command that may call tools: it starts the command, serves the socket of
//! its clients, and ends with the command.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, DirBuilder, File};
use std::hash::{BuildHasher as _, RandomState};
use std::io::{self, Read as _, Write as _};
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::os::unix::ffi::{OsStrExt as _, OsStringExt as _};
use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, symlink};
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use nix::errno::Errno;
use nix::fcntl::{FcntlArg, OFlag, fcntl};
use nix::poll::{PollFd, PollFlags, PollTimeout, poll};
use nix::sys::prctl::set_child_subreaper;
use nix::sys::signal::{SigSet, SigmaskHow, Signal, kill, killpg};
use nix::sys::socket::getsockopt;
use nix::sys::socket::sockopt::{PeerCredentials, PeerPidfd};
use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};
use nix::unistd::{Pid, dup2_stderr, dup2_stdin, geteuid};

use crate::frame::{Body, Decoder, Frame, MAX_CHUNK, Start};
use crate::{
    ALONE, BIN, CAT_COMMAND, DIR_PREFIX, ENV_DIR, ENV_LINK, FAILED, MAGIC, SCHEMES, SOCKET,
    TOOL_COMMAND, is_executable,
};

/// The module `tool` for Python programs of the command.
const PYTHON_MODULE: &str = include_str!("tool.py");
/// Clients served at once; more wait to be accepted.
const MAX_CLIENTS: usize = 128;
/// Bytes for the host that may wait. Above that nothing more is read from the clients.
const MAX_QUEUED: usize = 1 << 20;
/// How old a directory that no process uses is when it is removed.
const STALE: Duration = Duration::from_secs(24 * 60 * 60);
/// Exit status of a command that was given up before it started.
const NOT_STARTED: u8 = 125;
const ENDED: &str = "the call that started this command has ended; tools answer only while it runs";

/// Runs `command` with `args` to its end, with the tools that the host on the other side of
/// standard input and standard error offers it, and returns the exit status a shell would report.
/// `hello` is what [`ENV_LINK`] was set to. The command leads a process group of its own: what
/// signals its group reaches it alone, and it gets the signals that this process gets.
///
/// A host that is gone before it answers has given the command up, and the command does not start.
/// One that goes later without a word has aborted it: the command ends with all it started.
#[must_use]
pub fn supervise(
    mut command: Command,
    args: impl IntoIterator<Item = OsString>,
    hello: &OsStr,
) -> u8 {
    command.env_remove(ENV_LINK);
    command.process_group(0);
    // From here on they wait, and are passed on once there is a command.
    let signals = SigSet::from_iter([
        Signal::SIGINT,
        Signal::SIGTERM,
        Signal::SIGHUP,
        Signal::SIGQUIT,
    ]);
    if let Ok(before) = signals.thread_swap_mask(SigmaskHow::SIG_BLOCK) {
        #[expect(unsafe_code, reason = "a program inherits what is blocked")]
        // SAFETY: only the async-signal-safe sigprocmask runs between fork and exec.
        unsafe {
            command.pre_exec(move || before.thread_set_mask().map_err(io::Error::from));
        }
    }
    // What a finished process of the command leaves running stays below this one. All that can
    // fail comes before the host hears of this process: from then on standard error is the link.
    let ready = set_child_subreaper(true).map_err(io::Error::from);
    let mut dir = match ready.and_then(|()| Dir::new()) {
        Ok(dir) => dir,
        Err(error) => {
            eprintln!("[tools are no commands here: {error}]");
            command.args(args).stdin(Stdio::null());
            return spawn(&mut command).map_or_else(
                |status| status,
                |child| {
                    pass_on(signals, child);
                    wait_for(child)
                },
            );
        }
    };
    let linked = Link::open().and_then(|mut link| {
        let start = link.start(hello)?;
        Ok((link, start))
    });
    let Ok((link, start)) = linked else {
        dir.close();
        return NOT_STARTED;
    };
    dir.add(&start);
    dir.offer(&mut command);
    command.args(args.into_iter().map(|arg| {
        let line = arg.as_bytes().strip_prefix(ALONE.as_bytes());
        line.map_or_else(|| arg.clone(), |line| OsStr::from_bytes(line).to_owned())
    }));
    let child = match spawn(&mut command) {
        Ok(child) => child,
        Err(status) => {
            dir.close();
            return status;
        }
    };
    pass_on(signals, child);
    if let Some(listener) = dir.listener.take() {
        thread::spawn(move || Server::new(link, listener, child).run());
    }
    let status = wait_for(child);
    dir.close();
    status
}

/// The process of the started `command`, or the exit status of a shell that cannot start it.
fn spawn(command: &mut Command) -> Result<u32, u8> {
    command.spawn().map(|child| child.id()).map_err(|error| {
        eprintln!("{}: {error}", command.get_program().display());
        if error.kind() == io::ErrorKind::NotFound {
            127
        } else {
            126
        }
    })
}

/// Sends each of `signals` that this process gets on to the process group of `command`.
fn pass_on(signals: SigSet, command: u32) {
    thread::spawn(move || {
        while let Ok(signal) = signals.wait() {
            if let Ok(group) = i32::try_from(command) {
                let _ = killpg(Pid::from_raw(group), signal);
            }
        }
    });
}

fn send(process: u32, signal: Signal) {
    if let Ok(process) = i32::try_from(process) {
        let _ = kill(Pid::from_raw(process), signal);
    }
}

/// Ends process `command` and everything below this one, whatever session it moved to.
fn kill_all(command: u32) {
    // It starts nothing any more, and goes last: this process ends with it.
    send(command, Signal::SIGSTOP);
    for _ in 0..100 {
        let mut left = below(std::process::id());
        left.retain(|process| *process != command);
        if left.is_empty() {
            break;
        }
        for process in left {
            send(process, Signal::SIGKILL);
        }
        thread::sleep(Duration::from_millis(2));
    }
    send(command, Signal::SIGKILL);
}

/// Reaps every process that ends until `child` does; its exit status.
fn wait_for(child: u32) -> u8 {
    let is_child = |pid: Pid| u32::try_from(pid.as_raw()).is_ok_and(|p| p == child);
    loop {
        match waitpid(None, None) {
            Ok(WaitStatus::Exited(pid, code)) if is_child(pid) => {
                return u8::try_from(code).unwrap_or(FAILED);
            }
            Ok(WaitStatus::Signaled(pid, signal, _)) if is_child(pid) => {
                return u8::try_from(128 + signal as i32).unwrap_or(FAILED);
            }
            Ok(_) | Err(Errno::EINTR) => {}
            Err(_) => return FAILED,
        }
    }
}

/// The way to the host.
struct Link {
    input: File,
    output: File,
    decoder: Decoder,
    /// Bytes for the host, of which the first `sent` are written.
    out: Vec<u8>,
    sent: usize,
    /// The host still reads. It stops before it says its last word.
    is_heard: bool,
}

impl Link {
    /// Takes standard input and standard error for the link. Afterwards this process and its
    /// children read nothing and write their errors to standard output.
    fn open() -> io::Result<Self> {
        let link = Self {
            input: File::from(io::stdin().as_fd().try_clone_to_owned()?),
            output: File::from(io::stderr().as_fd().try_clone_to_owned()?),
            decoder: Decoder::default(),
            out: Vec::new(),
            sent: 0,
            is_heard: true,
        };
        dup2_stdin(File::open("/dev/null")?)?;
        dup2_stderr(io::stdout())?;
        Ok(link)
    }

    /// Tells the host that tools can be served and waits for their names.
    fn start(&mut self, hello: &OsStr) -> io::Result<Start> {
        self.output
            .write_all(&[&MAGIC, hello.as_bytes()].concat())?;
        let start = loop {
            if let Some(frame) = self.decoder.next_frame().map_err(io::Error::other)? {
                match frame.body {
                    Body::Start(start) => break start,
                    _ => return Err(io::ErrorKind::InvalidData.into()),
                }
            }
            if !self.fill()? {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        };
        fcntl(&self.output, FcntlArg::F_SETFL(OFlag::O_NONBLOCK))?;
        Ok(start)
    }

    /// Reads what there is; `false` at the end.
    fn fill(&mut self) -> io::Result<bool> {
        let mut buf = [0; MAX_CHUNK];
        loop {
            match self.input.read(&mut buf) {
                Ok(n) => {
                    self.decoder.push(&buf[..n]);
                    return Ok(n > 0);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// How many bytes wait to be written.
    fn queued(&self) -> usize {
        self.out.len() - self.sent
    }

    fn queue(&mut self, frame: &Frame) {
        if self.is_heard {
            frame.encode(&mut self.out);
        }
    }

    /// Writes what the host takes now.
    fn flush(&mut self) {
        while self.sent < self.out.len() {
            match self.output.write(&self.out[self.sent..]) {
                Ok(n) => self.sent += n,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if self.sent > MAX_CHUNK {
                        self.out.drain(..self.sent);
                        self.sent = 0;
                    }
                    return;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.is_heard = false;
                    break;
                }
            }
        }
        self.out.clear();
        self.sent = 0;
    }
}

/// The directory with the commands and the socket of one supervisor.
struct Dir {
    path: PathBuf,
    /// This program, which every command is a link to.
    this: PathBuf,
    listener: Option<UnixListener>,
}

impl Dir {
    fn new() -> io::Result<Self> {
        let this = env::current_exe()?;
        let base = env::temp_dir();
        remove_stale(&base);
        let path = loop {
            let nonce = RandomState::new().hash_one(std::process::id());
            let path = base.join(format!("{DIR_PREFIX}{nonce:016x}"));
            match DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => break path,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        };
        let mut dir = Self {
            path,
            this,
            listener: None,
        };
        match dir.fill() {
            Ok(listener) => dir.listener = Some(listener),
            Err(error) => {
                let _ = fs::remove_dir_all(&dir.path);
                return Err(error);
            }
        }
        Ok(dir)
    }

    fn fill(&self) -> io::Result<UnixListener> {
        let bin = self.path.join(BIN);
        fs::create_dir(&bin)?;
        symlink(&self.this, bin.join(TOOL_COMMAND))?;
        fs::write(self.path.join("tool.py"), PYTHON_MODULE)?;
        let listener = UnixListener::bind(self.path.join(SOCKET))?;
        listener.set_nonblocking(true)?;
        Ok(listener)
    }

    /// Adds the commands. One that cannot be made is missing; `tool <name>` reaches its tool.
    fn add(&self, start: &Start) {
        let bin = self.path.join(BIN);
        let path = env::var_os("PATH").unwrap_or_default();
        // A program that is here keeps its name.
        let is_free = |name: &str| {
            !env::split_paths(&path).any(|dir| is_executable(&dir.join(name)))
                && !name.is_empty()
                && !name.starts_with(['.', '-'])
                && !name.contains(['/', '\0'])
        };
        for name in start.commands.iter().filter(|name| is_free(name)) {
            let _ = symlink(&self.this, bin.join(name));
        }
        if !start.schemes.is_empty()
            && fs::write(self.path.join(SCHEMES), start.schemes.join("\n")).is_ok()
        {
            let _ = symlink(&self.this, bin.join(CAT_COMMAND));
        }
    }

    /// Lets `command` find the tools.
    fn offer(&self, command: &mut Command) {
        let before = |name: &str, dir: PathBuf, default: &str| {
            let rest = env::var_os(name).unwrap_or_else(|| default.into());
            let mut value = OsString::from(dir);
            if !rest.is_empty() {
                value.push(":");
                value.push(rest);
            }
            value
        };
        command
            .env(
                "PATH",
                before("PATH", self.path.join(BIN), "/usr/local/bin:/usr/bin:/bin"),
            )
            .env("PYTHONPATH", before("PYTHONPATH", self.path.clone(), ""))
            .env(ENV_DIR, &self.path);
    }

    fn close(self) {
        // The commands stay for what is left running: a script finds its `cat` there.
        let is_alone = matches!(
            waitpid(None, Some(WaitPidFlag::WNOHANG)),
            Err(Errno::ECHILD)
        );
        let _ = if is_alone {
            fs::remove_dir_all(&self.path)
        } else {
            fs::remove_file(self.path.join(SOCKET))
        };
    }
}

/// Removes the old directories of this user in `base` that no process finds its tools in.
fn remove_stale(base: &Path) {
    let Ok(entries) = fs::read_dir(base) else {
        return;
    };
    let mut used = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.as_bytes().starts_with(DIR_PREFIX.as_bytes()) {
            continue;
        }
        // That of the entry itself: a link is not followed.
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let age = meta.modified().ok().and_then(|at| at.elapsed().ok());
        let is_old = age.is_some_and(|age| age > STALE);
        if !is_old || !meta.is_dir() || meta.uid() != geteuid().as_raw() {
            continue;
        }
        let path = entry.path();
        let is_used = used.get_or_insert_with(used_dirs).contains(&path);
        if !is_used && UnixStream::connect(path.join(SOCKET)).is_err() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

/// The directories that running processes find their tools in.
fn used_dirs() -> HashSet<PathBuf> {
    let variable = format!("{ENV_DIR}=");
    let dir = |process: u32| {
        let environ = fs::read(format!("/proc/{process}/environ")).ok()?;
        let mut entries = environ.split(|&byte| byte == 0);
        let dir = entries.find_map(|entry| entry.strip_prefix(variable.as_bytes()))?;
        Some(PathBuf::from(OsString::from_vec(dir.to_vec())))
    };
    processes().filter_map(dir).collect()
}

/// Every process there is.
fn processes() -> impl Iterator<Item = u32> {
    let entries = fs::read_dir("/proc").into_iter().flatten().flatten();
    entries.filter_map(|entry| entry.file_name().to_str()?.parse().ok())
}

/// One connected client.
struct Client {
    stream: UnixStream,
    decoder: Decoder,
    /// Bytes for it, of which the first `sent` are written.
    out: Vec<u8>,
    sent: usize,
    /// Its last frame is in `out`.
    is_answered: bool,
}

impl Client {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            decoder: Decoder::default(),
            out: Vec::new(),
            sent: 0,
            is_answered: false,
        }
    }

    fn queue(&mut self, body: Body) {
        self.is_answered |= matches!(body, Body::Exit(_) | Body::Read(_));
        Frame::new(0, body).encode(&mut self.out);
    }

    fn fail(&mut self, why: &str) {
        if !self.is_answered {
            self.queue(Body::Err(format!("{why}\n").into_bytes()));
            self.queue(Body::Exit(FAILED));
        }
    }

    /// Writes what the client takes now; `false` when it is served or gone.
    fn flush(&mut self) -> bool {
        while self.sent < self.out.len() {
            match self.stream.write(&self.out[self.sent..]) {
                Ok(n) => self.sent += n,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if self.sent > MAX_CHUNK {
                        self.out.drain(..self.sent);
                        self.sent = 0;
                    }
                    return true;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return false,
            }
        }
        self.out.clear();
        self.sent = 0;
        !self.is_answered
    }

    /// Reads what the client sent for the host; `None` when it is gone or sent something else.
    fn read(&mut self) -> Option<Vec<Body>> {
        let mut buf = [0; MAX_CHUNK];
        match self.stream.read(&mut buf) {
            Ok(0) => return None,
            Ok(n) => self.decoder.push(&buf[..n]),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) => {}
            Err(_) => return None,
        }
        let mut bodies = Vec::new();
        while let Some(frame) = self.decoder.next_frame().ok()? {
            match frame.body {
                Body::Input(_) | Body::Run | Body::Ack(_) => bodies.push(frame.body),
                _ => return None,
            }
        }
        Some(bodies)
    }
}

/// Passes frames between the clients and the host. It never waits for one of them alone.
struct Server {
    link: Link,
    listener: UnixListener,
    /// The process of the command.
    command: u32,
    clients: BTreeMap<u32, Client>,
    last_call: u32,
    /// Why no call is answered any more.
    ended: Option<String>,
    is_link_open: bool,
}

impl Server {
    fn new(link: Link, listener: UnixListener, command: u32) -> Self {
        Self {
            link,
            listener,
            command,
            clients: BTreeMap::new(),
            last_call: 0,
            ended: None,
            is_link_open: true,
        }
    }

    fn run(mut self) {
        // Frames may have come with the names.
        self.take_link_frames();
        while let Ok(ready) = self.wait() {
            if ready.link {
                match self.link.fill() {
                    Ok(true) => self.take_link_frames(),
                    Ok(false) | Err(_) => self.lose_link(),
                }
            }
            if ready.listener {
                self.accept();
            }
            for (call, seen) in ready.clients {
                self.serve(call, seen);
            }
            self.link.is_heard &= !ready.is_unheard;
            self.link.flush();
        }
    }

    /// Waits until there is something to do, and says what.
    fn wait(&self) -> nix::Result<Ready> {
        let mut fds = Vec::with_capacity(3 + self.clients.len());
        let watch = |fd, is_wanted: bool, flags| {
            PollFd::new(fd, if is_wanted { flags } else { PollFlags::empty() })
        };
        let has_room = self.clients.len() < MAX_CLIENTS;
        fds.push(watch(self.listener.as_fd(), has_room, PollFlags::POLLIN));
        if self.is_link_open {
            fds.push(watch(self.link.input.as_fd(), true, PollFlags::POLLIN));
        }
        let output = self.link.is_heard.then(|| {
            let is_waiting = self.link.queued() > 0;
            let fd = self.link.output.as_fd();
            fds.push(watch(fd, is_waiting, PollFlags::POLLOUT));
            fds.len() - 1
        });
        let first = fds.len();
        let has_room = self.link.queued() < MAX_QUEUED;
        for client in self.clients.values() {
            let mut flags = PollFlags::empty();
            flags.set(PollFlags::POLLIN, has_room);
            flags.set(PollFlags::POLLOUT, client.sent < client.out.len());
            fds.push(watch(client.stream.as_fd(), true, flags));
        }
        while let Err(error) = poll(&mut fds, PollTimeout::NONE) {
            if error != Errno::EINTR {
                return Err(error);
            }
        }
        let seen = |fd: &PollFd<'_>| fd.revents().unwrap_or(PollFlags::POLLERR);
        let calls = self.clients.keys().zip(&fds[first..]);
        Ok(Ready {
            listener: !seen(&fds[0]).is_empty(),
            clients: calls
                .map(|(call, fd)| (*call, seen(fd)))
                .filter(|(_, seen)| !seen.is_empty())
                .collect(),
            link: self.is_link_open && !seen(&fds[1]).is_empty(),
            is_unheard: output.is_some_and(|at| {
                seen(&fds[at]).intersects(PollFlags::POLLERR | PollFlags::POLLHUP)
            }),
        })
    }

    fn accept(&mut self) {
        let Ok((stream, _)) = self.listener.accept() else {
            return;
        };
        if stream.set_nonblocking(true).is_err() {
            return;
        }
        let is_allowed = may_call(&stream);
        let mut client = Client::new(stream);
        if !is_allowed {
            client.fail("this tool belongs to another call of the shell");
        } else if let Some(why) = &self.ended {
            client.fail(why);
        }
        if client.flush() {
            self.last_call = self.last_call.wrapping_add(1);
            self.clients.insert(self.last_call, client);
        }
    }

    /// Passes on what client `call` sent and writes what waits for it; `seen` is what the kernel
    /// says of it.
    fn serve(&mut self, call: u32, seen: PollFlags) {
        let Some(client) = self.clients.get_mut(&call) else {
            return;
        };
        let sent = if seen.contains(PollFlags::POLLIN) {
            client.read()
        } else if seen.intersects(PollFlags::POLLHUP | PollFlags::POLLERR) {
            None
        } else {
            Some(Vec::new())
        };
        let is_gone = sent.is_none();
        let is_over = is_gone || !client.flush();
        if client.is_answered {
            if is_over {
                self.clients.remove(&call);
            }
            return;
        }
        if is_over {
            self.clients.remove(&call);
        }
        for body in sent.into_iter().flatten() {
            self.tell_host(call, body);
        }
        if is_over {
            self.tell_host(call, Body::Gone);
        }
    }

    fn tell_host(&mut self, call: u32, body: Body) {
        if self.ended.is_none() {
            self.link.queue(&Frame::new(call, body));
        }
    }

    fn take_link_frames(&mut self) {
        loop {
            let frame = match self.link.decoder.next_frame() {
                Ok(Some(frame)) => frame,
                Ok(None) => return,
                Err(_) => return self.lose_link(),
            };
            match frame.body {
                body @ (Body::Out(_)
                | Body::Err(_)
                | Body::Image(_)
                | Body::Save(_)
                | Body::Exit(_)
                | Body::Read(_)) => {
                    if let Some(client) = self.clients.get_mut(&frame.call)
                        && !client.is_answered
                    {
                        client.queue(body);
                        if !client.flush() {
                            let is_answered = client.is_answered;
                            self.clients.remove(&frame.call);
                            if !is_answered {
                                self.tell_host(frame.call, Body::Gone);
                            }
                        }
                    }
                }
                Body::End(why) => self.end(&why),
                _ => return self.lose_link(),
            }
        }
    }

    fn lose_link(&mut self) {
        self.is_link_open = false;
        if self.ended.is_none() {
            // An answer now would let the script go on.
            self.ended = Some(ENDED.to_owned());
            kill_all(self.command);
        }
    }

    fn end(&mut self, why: &str) {
        if self.ended.is_none() {
            self.ended = Some(why.to_owned());
            self.clients.retain(|_, client| {
                client.fail(why);
                client.flush()
            });
        }
    }
}

/// What there is to do.
struct Ready {
    listener: bool,
    /// Each with what the kernel says of it.
    clients: Vec<(u32, PollFlags)>,
    link: bool,
    /// The host reads no more.
    is_unheard: bool,
}

/// Whether the process that opened `stream` is below this one.
fn may_call(stream: &UnixStream) -> bool {
    let Ok(peer) = getsockopt(stream, PeerCredentials) else {
        return false;
    };
    // Its number may go to a stranger once the peer is gone, the descriptor does not. A kernel
    // before 6.5 has none.
    let process: Option<OwnedFd> = getsockopt(stream, PeerPidfd).ok();
    is_below(peer.pid(), std::process::id())
        && process.is_none_or(|process| is_alive(process.as_fd()))
}

fn is_alive(process: BorrowedFd<'_>) -> bool {
    let mut fds = [PollFd::new(process, PollFlags::POLLIN)];
    poll(&mut fds, PollTimeout::ZERO) == Ok(0)
}

/// Whether the parents of process `pid` lead to `root`.
fn is_below(pid: i32, root: u32) -> bool {
    // A parent may end between two looks; the process then has another one.
    (0..5).any(|_| {
        let mut at = u32::try_from(pid).unwrap_or(0);
        // Processes are no cycle, but the parents are read one after another.
        for _ in 0..4096 {
            if at == root {
                return true;
            }
            match parent(at) {
                Some(next) if at > 1 => at = next,
                _ => break,
            }
        }
        false
    })
}

/// The processes below `root` that have not ended.
fn below(root: u32) -> Vec<u32> {
    let all: HashMap<u32, (u8, u32)> = processes()
        .filter_map(|process| Some((process, stat(process)?)))
        .collect();
    let is_below = |process: &u32| {
        let mut at = *process;
        for _ in 0..4096 {
            match all.get(&at) {
                Some((_, parent)) if *parent == root => return true,
                Some((_, parent)) => at = *parent,
                None => return false,
            }
        }
        false
    };
    let running = all.iter().filter(|(_, (state, _))| *state != b'Z');
    running
        .map(|(process, _)| *process)
        .filter(is_below)
        .collect()
}

fn parent(process: u32) -> Option<u32> {
    stat(process).map(|(_, parent)| parent)
}

/// The state and the parent of a process.
fn stat(process: u32) -> Option<(u8, u32)> {
    let stat = fs::read(format!("/proc/{process}/stat")).ok()?;
    // The name of the program in front of it may hold anything, `)` included.
    let end = stat.iter().rposition(|&byte| byte == b')')?;
    let rest = std::str::from_utf8(&stat[end + 1..]).ok()?;
    let mut fields = rest.split_ascii_whitespace();
    let state = *fields.next()?.as_bytes().first()?;
    Some((state, fields.next()?.parse().ok()?))
}
