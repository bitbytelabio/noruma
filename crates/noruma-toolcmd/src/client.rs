//! What runs behind the name of a tool: it hands its arguments to the supervisor and prints the
//! answer.

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Read, Write as _};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::frame::{Arg, Body, Decoder, Frame, MAX_CHUNK, Request, chunks};
use crate::{
    BIN, CAT_COMMAND, DIR_PREFIX, ENV_DIR, FAILED, MAX_INPUT, SCHEMES, SOCKET, TOOL_COMMAND, USAGE,
    is_executable,
};

/// Exit status of a program that wrote to a pipe nobody reads, as a shell reports it.
const BROKEN_PIPE: u8 = 141;

/// Whether this process was started as `program`, a command of the supervisor in the environment:
/// a link to this very program in the directory that the supervisor made.
#[must_use]
pub fn is_client(program: &OsStr) -> bool {
    let (Some(dir), Some(name)) = (env::var_os(ENV_DIR), Path::new(program).file_name()) else {
        return false;
    };
    let dir = Path::new(&dir);
    let is_ours = dir
        .file_name()
        .is_some_and(|name| name.as_encoded_bytes().starts_with(DIR_PREFIX.as_bytes()));
    let is_dir = || fs::symlink_metadata(dir).is_ok_and(|meta| meta.is_dir());
    let leads_here = || {
        let target = fs::read_link(dir.join(BIN).join(name));
        matches!((target, env::current_exe()), (Ok(target), Ok(this)) if target == this)
    };
    is_ours && is_dir() && leads_here()
}

/// Runs the command `program` with `args` and returns its exit status.
#[must_use]
pub fn run_client(program: &OsStr, args: Vec<OsString>) -> u8 {
    let name = Path::new(program).file_name().unwrap_or(program);
    let name = name.to_string_lossy().into_owned();
    let dir = PathBuf::from(env::var_os(ENV_DIR).unwrap_or_default());
    let done = if name == CAT_COMMAND {
        cat(&dir, &args)
    } else {
        sources(args).and_then(|args| run(&dir, &name, args))
    };
    match done {
        Ok(status) => status,
        Err(Failure::Pipe) => BROKEN_PIPE,
        Err(Failure::Usage(why)) => {
            eprintln!("{name}: {why}");
            USAGE
        }
        Err(Failure::Lost) => {
            eprintln!(
                "{name}: the call that started this command has ended; tools answer only while it runs"
            );
            FAILED
        }
    }
}

enum Failure {
    /// Nobody reads the answer.
    Pipe,
    Usage(String),
    /// The supervisor is gone.
    Lost,
}

/// `args` with the text of what a `-j` names. One that may be the value of the option before it
/// stays as it is, and so does what follows: the host knows the parameters and asks.
fn sources(args: Vec<OsString>) -> Result<Vec<Arg>, Failure> {
    let mut out = Vec::with_capacity(args.len());
    let mut is_json = false;
    let mut may_be_value = false;
    let mut is_option = true;
    for arg in args {
        let arg = arg.into_string().map_err(|arg| {
            let arg = arg.to_string_lossy();
            Failure::Usage(format!(
                "argument {arg:?} is no UTF-8; pass such bytes as Base64"
            ))
        })?;
        let was_json = std::mem::take(&mut is_json);
        if was_json {
            out.push(source(arg)?);
            continue;
        }
        is_option &= arg != "--";
        is_json = is_option && !may_be_value && arg == "-j";
        may_be_value = arg.starts_with("--") && !arg.contains('=') || may_be_value && arg == "-j";
        out.push(Arg::Text(arg));
    }
    Ok(out)
}

/// The value of a `-j`: JSON itself, `@file` or `-` for standard input.
fn source(value: String) -> Result<Arg, Failure> {
    let read = |reader: &mut dyn Read| -> io::Result<String> {
        let mut text = String::new();
        reader
            .take(MAX_INPUT as u64 + 1)
            .read_to_string(&mut text)?;
        Ok(text)
    };
    let text = match value.strip_prefix('@') {
        Some(path) => File::open(path).and_then(|mut file| read(&mut file)),
        None if value == "-" => read(&mut io::stdin().lock()),
        None => return Ok(Arg::Text(value)),
    };
    match text {
        Ok(text) if text.len() > MAX_INPUT => Err(Failure::Usage(too_long())),
        Ok(text) => Ok(Arg::Source {
            origin: value,
            text,
        }),
        Err(error) => Err(Failure::Usage(format!("-j {value}: {error}"))),
    }
}

fn too_long() -> String {
    format!("the input of a call is limited to {} MiB", MAX_INPUT >> 20)
}

fn print(bytes: &[u8]) -> Result<(), Failure> {
    let mut stdout = io::stdout().lock();
    let written = stdout.write_all(bytes).and_then(|()| stdout.flush());
    written.map_err(|_| Failure::Pipe)
}

/// Puts an image into a new file of the working directory, or of the one for temporary files.
fn save(tool: &str, extension: &str, image: &[u8]) -> io::Result<PathBuf> {
    let here = env::current_dir().unwrap_or_else(|_| env::temp_dir());
    let mut last = io::Error::from(io::ErrorKind::NotFound);
    for dir in [here, env::temp_dir()] {
        for n in 1..10_000 {
            let path = dir.join(format!("{tool}-{n}.{extension}"));
            match File::create_new(&path) {
                Ok(mut file) => return file.write_all(image).map(|()| path),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => {
                    last = error;
                    break;
                }
            }
        }
    }
    Err(last)
}

/// How the host ended a call.
enum End {
    Status(u8),
    /// It has to know what the argument with this number names.
    Read(u32),
}

/// Makes a call, with what its `-j` name as soon as the host says which those are.
fn run(dir: &Path, name: &str, mut args: Vec<Arg>) -> Result<u8, Failure> {
    loop {
        let at = match call(dir, name.to_owned(), &mut args)? {
            End::Status(status) => return Ok(status),
            End::Read(at) => at as usize,
        };
        let Some(arg @ Arg::Text(_)) = args.get_mut(at) else {
            return Err(Failure::Lost);
        };
        if let Arg::Text(value) = arg {
            *arg = source(std::mem::take(value))?;
        }
    }
}

/// Sends one call and prints its answer.
fn call(dir: &Path, name: String, args: &mut Vec<Arg>) -> Result<End, Failure> {
    let cwd = env::current_dir().unwrap_or_default();
    let tool = match args.first() {
        Some(Arg::Text(tool)) if name == TOOL_COMMAND => tool.replace('/', "_"),
        _ => name.clone(),
    };
    let request = Request {
        name,
        args: std::mem::take(args),
        cwd: cwd.to_string_lossy().into_owned(),
    };
    let json = serde_json::to_vec(&request).expect("strings serialize");
    *args = request.args;
    let request = json;
    if request.len() > MAX_INPUT {
        return Err(Failure::Usage(too_long()));
    }
    let mut stream = UnixStream::connect(dir.join(SOCKET)).map_err(|_| Failure::Lost)?;
    let mut send = |body| stream.write_all(&Frame::new(0, body).to_bytes());
    let mut sent = Ok(());
    for part in chunks(&request) {
        sent = sent.and_then(|()| send(Body::Input(part.to_vec())));
    }
    // A supervisor that refuses the call does not read it, but says why.
    let _ = sent.and_then(|()| send(Body::Run));

    let mut decoder = Decoder::default();
    let mut buf = [0; MAX_CHUNK];
    let mut image = Vec::new();
    let mut has_text = false;
    let ack = |stream: &mut UnixStream, len: usize| {
        let len = u32::try_from(len).expect("a frame is far below 4 GiB");
        let _ = stream.write_all(&Frame::new(0, Body::Ack(len)).to_bytes());
    };
    loop {
        while let Some(frame) = decoder.next_frame().map_err(|_| Failure::Lost)? {
            match frame.body {
                Body::Out(bytes) => {
                    print(&bytes)?;
                    has_text = true;
                    ack(&mut stream, bytes.len());
                }
                Body::Image(part) => {
                    image.extend_from_slice(&part);
                    ack(&mut stream, part.len());
                }
                Body::Save(extension) => {
                    let line = match save(&tool, &extension, &std::mem::take(&mut image)) {
                        Ok(path) => format!("{}\n", path.display()),
                        Err(error) => format!("[image not saved: {error}]\n"),
                    };
                    // Next to an answer in text, which a program may read, it is a remark.
                    if has_text {
                        let _ = io::stderr().lock().write_all(line.as_bytes());
                    } else {
                        print(line.as_bytes())?;
                    }
                }
                Body::Err(bytes) => {
                    let _ = io::stderr().lock().write_all(&bytes);
                    ack(&mut stream, bytes.len());
                }
                Body::Exit(status) => return Ok(End::Status(status)),
                Body::Read(at) => return Ok(End::Read(at)),
                _ => return Err(Failure::Lost),
            }
        }
        match stream.read(&mut buf) {
            Ok(0) => return Err(Failure::Lost),
            Ok(n) => decoder.push(&buf[..n]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return Err(Failure::Lost),
        }
    }
}

/// Prints addresses, and runs the system's program for everything else.
fn cat(dir: &Path, args: &[OsString]) -> Result<u8, Failure> {
    // Behind it stand files, whatever they are called.
    let end = args.iter().position(|arg| arg == "--");
    let options = end.unwrap_or(args.len());
    let addresses: Vec<Option<&str>> = args
        .iter()
        .enumerate()
        .map(|(at, arg)| address(dir, arg).filter(|_| at < options))
        .collect();
    if addresses.iter().all(Option::is_none) {
        let error = system_cat().args(args).exec();
        return Err(Failure::Usage(error.to_string()));
    }
    if let Some(option) = args[..options]
        .iter()
        .find(|arg| arg.len() > 1 && arg.as_encoded_bytes().starts_with(b"-"))
    {
        return Err(Failure::Usage(format!(
            "{} does not go with an address; pipe it on: cat <address> | cat {0}",
            option.display()
        )));
    }
    let mut status = 0;
    for (at, (arg, address)) in args.iter().zip(addresses).enumerate() {
        if end == Some(at) {
            continue;
        }
        let one = match address {
            Some(address) => {
                let args = vec![Arg::Text(address.to_owned())];
                run(dir, CAT_COMMAND, args)?
            }
            None => {
                let ran = system_cat().arg("--").arg(arg).status();
                let ran = ran.map_err(|error| Failure::Usage(error.to_string()))?;
                ran.code()
                    .and_then(|code| u8::try_from(code).ok())
                    .unwrap_or(FAILED)
            }
        };
        status = status.max(one);
    }
    Ok(status)
}

/// `arg` when it is an address this shell knows.
fn address<'arg>(dir: &Path, arg: &'arg OsStr) -> Option<&'arg str> {
    let arg = arg.to_str()?;
    let (scheme, _) = arg.split_once("://")?;
    let schemes = fs::read_to_string(dir.join(SCHEMES)).ok()?;
    schemes.lines().any(|known| known == scheme).then_some(arg)
}

/// The `cat` that this one stands in front of: the first on `PATH` that is not this program.
fn system_cat() -> Command {
    let this = env::current_exe().ok();
    let path = env::var_os("PATH").unwrap_or_default();
    let found = env::split_paths(&path)
        .map(|dir| dir.join(CAT_COMMAND))
        .find(|program| {
            let real = fs::canonicalize(program).ok();
            real.is_some() && real != this && is_executable(program)
        });
    let mut command = Command::new(found.unwrap_or_else(|| PathBuf::from("/bin/cat")));
    command.arg0(CAT_COMMAND);
    command
}
