//! Eval: persistent Python (uv subprocess), JavaScript/TypeScript (embedded QuickJS) and Rhai
//! (embedded) kernels whose cells can call other harness tools.

mod cell;
#[cfg(any(feature = "eval-js", feature = "eval-rhai"))]
mod engine;
#[cfg(feature = "eval-js")]
pub mod js;
#[cfg(feature = "eval-js")]
pub mod js_rewrite;
mod python_port;
#[cfg(feature = "eval-rhai")]
mod rhai;
#[cfg(feature = "eval-js")]
mod ts_strip;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_permission::pipeline::{Context as PermissionContext, Decision};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Mutex;

use self::cell::{CellEnd, CellOutcome};
#[cfg(any(feature = "eval-js", feature = "eval-rhai"))]
use self::engine::EngineHandle;
use self::python_port::{KernelLines, PythonPort};
use crate::error::Result;
use crate::input::{decode, decode_lenient};
use crate::process;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::sys::{self, OsSys};
use crate::tool::{Spec, Tool, ToolContext, ToolResult, build, error_result, run_fn};

const DRIVER: &str = include_str!("driver.py");
pub(crate) const MAX_TIMEOUT: Duration = Duration::from_secs(600);
pub(crate) const INTERRUPT_GRACE: Duration = Duration::from_secs(2);
pub(crate) const MAX_STDERR_BYTES: usize = 64 * 1024;
const MARKER: &str = ".noruma-eval";

/// Execution language supported by the unified `Eval` tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvalLanguage {
    /// Persistent Python kernel (provisioned via `uv`).
    #[default]
    #[serde(alias = "py")]
    Python,
    /// Persistent JavaScript/TypeScript kernel (embedded QuickJS; feature `eval-js`).
    #[serde(alias = "javascript", alias = "ts", alias = "typescript")]
    Js,
    /// Persistent Rhai kernel (embedded; feature `eval-rhai`).
    Rhai,
}

impl EvalLanguage {
    fn parse_str(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "python" | "py" => Ok(Self::Python),
            "js" | "javascript" | "ts" | "typescript" => Ok(Self::Js),
            "rhai" => Ok(Self::Rhai),
            other => Err(format!(
                "Eval: unsupported language {other:?} (expected {})",
                one_of(&languages())
            )),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Js => "js",
            Self::Rhai => "rhai",
        }
    }
}

/// The languages this build runs, by the name the `language` parameter takes.
fn languages() -> Vec<&'static str> {
    let mut all = vec![EvalLanguage::Python.name()];
    if cfg!(feature = "eval-js") {
        all.push(EvalLanguage::Js.name());
    }
    if cfg!(feature = "eval-rhai") {
        all.push(EvalLanguage::Rhai.name());
    }
    all
}

/// What a person calls [`languages`].
fn language_titles() -> Vec<&'static str> {
    let mut all = vec!["Python"];
    if cfg!(feature = "eval-js") {
        all.push("JavaScript/TypeScript");
    }
    if cfg!(feature = "eval-rhai") {
        all.push("Rhai");
    }
    all
}

/// `words` as a list in a sentence: `a, b or c`.
fn one_of(words: &[&str]) -> String {
    match words {
        [] => String::new(),
        [only] => (*only).to_owned(),
        [first @ .., last] => format!("{} or {last}", first.join(", ")),
    }
}

/// Eval configuration for the Python, JavaScript/TypeScript and Rhai kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalOptions {
    /// Explicit Python interpreter; empty resolves one (virtualenv, conda, project venv, managed venv).
    pub python: String,
    /// Managed Python venv location; empty uses the user cache dir (`noruma/eval/venv`).
    pub venv_dir: PathBuf,
    /// Python packages preinstalled into the managed venv.
    pub packages: Vec<String>,
    /// Makes the managed venv with the `python3` on PATH and lets it import that Python's packages
    /// too, so that code runs in Eval as it does in a shell. Without it, uv picks the Python and
    /// the venv has only what is installed into it.
    pub system_packages: bool,
    /// Per-call timeout (every language) when the call sets none.
    pub default_timeout: Duration,
    /// Default language when `Eval` is called without an explicit `language` parameter.
    pub default_language: EvalLanguage,
    /// Heap limit for the embedded JS engine (bytes; 0 = unlimited).
    pub js_memory_limit: usize,
    /// Command prefix for every Python/uv process and every subprocess started by the embedded
    /// JS/Rhai kernels, which then read and write files through such a subprocess too.
    pub launcher: Vec<String>,
}

impl Default for EvalOptions {
    fn default() -> Self {
        EvalOptions {
            python: String::new(),
            venv_dir: PathBuf::new(),
            packages: Vec::new(),
            system_packages: false,
            default_timeout: Duration::from_secs(30),
            default_language: EvalLanguage::Python,
            js_memory_limit: 512 << 20,
            launcher: Vec::new(),
        }
    }
}

impl EvalOptions {
    /// Creates `EvalOptions` defaulting to JavaScript/TypeScript.
    #[must_use]
    pub fn js_default() -> Self {
        Self {
            default_language: EvalLanguage::Js,
            ..Self::default()
        }
    }
}

struct Kernel {
    child: Child,
    stdin: ChildStdin,
    stdout: KernelLines,
    stderr: Arc<std::sync::Mutex<Vec<u8>>>,
    live_pid: Arc<AtomicU32>,
    python: PathBuf,
    next_id: u64,
}

impl Kernel {
    fn take_stderr(&self) -> String {
        let bytes = std::mem::take(
            &mut *self
                .stderr
                .lock()
                .expect("no code panics holding the stderr lock"),
        );
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        self.live_pid.store(0, Ordering::Release);
        if let Some(pid) = self.child.id() {
            process::tree_kill(pid);
        }
    }
}

/// Slot holding one embedded engine.
#[cfg(any(feature = "eval-js", feature = "eval-rhai"))]
type EngineSlot = Arc<Mutex<Option<EngineHandle>>>;

/// Lifecycle handle for the persistent kernels backing `Eval`.
#[derive(Clone)]
pub struct EvalHandle {
    kernel: Arc<Mutex<Option<Kernel>>>,
    live_pid: Arc<AtomicU32>,
    #[cfg(feature = "eval-js")]
    js: EngineSlot,
    #[cfg(feature = "eval-rhai")]
    rhai: EngineSlot,
}

impl EvalHandle {
    /// Terminates the Python kernel process group and stops the embedded engines immediately.
    /// Safe to call repeatedly.
    pub fn shutdown(&self) {
        let pid = self.live_pid.swap(0, Ordering::AcqRel);
        if pid != 0 {
            process::tree_kill(pid);
        }
        if let Ok(mut g) = self.kernel.try_lock() {
            *g = None;
        }
        #[cfg(feature = "eval-js")]
        stop_engine(&self.js);
        #[cfg(feature = "eval-rhai")]
        stop_engine(&self.rhai);
    }
}

/// Interrupts and drops an idle engine. A busy slot belongs to a running cell, which ends with
/// its call's context.
#[cfg(any(feature = "eval-js", feature = "eval-rhai"))]
fn stop_engine(slot: &EngineSlot) {
    if let Ok(mut g) = slot.try_lock()
        && let Some(h) = g.take()
    {
        h.kill();
    }
}

/// What the model is told about the tool: only what this build and `opts` can do.
fn description(opts: &EvalOptions) -> String {
    let (js, rhai) = (cfg!(feature = "eval-js"), cfg!(feature = "eval-rhai"));
    let mut text = format!(
        "Run {} in persistent per-language kernels (state survives across calls; default language: {}). Call other tools from code and print only what matters: ",
        one_of(&language_titles()),
        opts.default_language.name()
    );
    text.push_str("`await tool.<Name>({...})` (Python also `key=value`) returns the whole answer as text, `await tool.json(\"<Name>\", {...})` reads it as JSON, `await tool.all([[\"<Name>\", {...}], ...])` makes several calls at once");
    if rhai {
        text.push_str(" (Rhai: no `await`, `#{...}`)");
    }
    text.push_str(". A failed call raises `ToolError`. Calls pass the normal permission checks, and their time does not count toward `timeout`; Eval cannot call itself.");
    text.push_str(if opts.system_packages {
        " Python (the shell's `python3` with its packages, in a venv of its own)"
    } else {
        " Python (uv subprocess)"
    });
    text.push_str(": top-level await, last expression returned, `%pip install <pkgs>`, `!cmd` lines, `display_image(bytes | base64 | matplotlib figure, mime)`.");
    if js {
        text.push_str(" JS/TS (embedded QuickJS, no npm/node: modules): top-level await, last expression returned, ");
        if opts.launcher.is_empty() {
            text.push_str("`%load <path>`, ");
        }
        text.push_str("`!cmd` lines, `sh(cmd)`, `readFile`/`writeFile`, `sleep`/`setTimeout`, `displayImage(bytes, mime)`.");
    }
    if rhai {
        text.push_str(" Rhai (embedded): variables and `fn` definitions persist, `print`/`debug`, `sh(cmd)`, `read_file`/`write_file`.");
    }
    text
}

/// Runs Python, JavaScript/TypeScript, or Rhai in persistent per-language kernels.
#[must_use]
pub fn eval_tool(opts: EvalOptions) -> Tool {
    eval_tool_with_handle(opts).0
}

/// Builds the `Eval` tool together with an [`EvalHandle`] for explicit session shutdown.
#[must_use]
pub fn eval_tool_with_handle(opts: EvalOptions) -> (Tool, EvalHandle) {
    let handle = EvalHandle {
        kernel: Arc::new(Mutex::new(None)),
        live_pid: Arc::new(AtomicU32::new(0)),
        #[cfg(feature = "eval-js")]
        js: Arc::new(Mutex::new(None)),
        #[cfg(feature = "eval-rhai")]
        rhai: Arc::new(Mutex::new(None)),
    };
    let kernels = handle.clone();
    let tool = build(Spec {
        name: "Eval".into(),
        description: description(&opts),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "code",
                        prop(
                            "string",
                            &format!("The {} code to run.", one_of(&language_titles())),
                        ),
                    ),
                    (
                        "language",
                        Value::Object(map([
                            ("type", s("string")),
                            ("enum", any_strings(&languages())),
                            (
                                "description",
                                s(&format!(
                                    "Which kernel runs it; {} when left out.",
                                    opts.default_language.name()
                                )),
                            ),
                        ])),
                    ),
                    (
                        "timeout",
                        prop(
                            "integer",
                            "Seconds before the cell is interrupted (max 600); time spent waiting on tool calls from the cell is not counted.",
                        ),
                    ),
                    (
                        "reset",
                        prop(
                            "boolean",
                            "Restart the selected language's kernel first, dropping its state.",
                        ),
                    ),
                ])),
            ),
            ("required", any_strings(&["code"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: {
            let opts = opts.clone();
            Some(Arc::new(
                move |_: &Ctx, raw: &RawValue, pc: &PermissionContext| -> Decision {
                    let parsed: EvalIn = decode_lenient(raw);
                    let lang = if parsed.language.trim().is_empty() {
                        opts.default_language
                    } else {
                        EvalLanguage::parse_str(&parsed.language).unwrap_or(opts.default_language)
                    };
                    match lang {
                        EvalLanguage::Python => {
                            let wd = (!pc.working_dir.is_empty())
                                .then(|| PathBuf::from(&pc.working_dir));
                            let python = local_python(&opts, None, wd).map_or_else(
                                || "the managed uv venv".to_owned(),
                                |p| p.display().to_string(),
                            );
                            Decision::ask(format!("run Python code with {python}"))
                        }
                        EvalLanguage::Js => Decision::ask(
                            "run JavaScript/TypeScript code in the embedded QuickJS engine",
                        ),
                        EvalLanguage::Rhai => Decision::ask("run Rhai code in the embedded engine"),
                    }
                },
            ))
        },
        run: run_fn(move |ctx, input, tc| {
            let kernels = kernels.clone();
            let opts = opts.clone();
            Box::pin(async move { run_eval(&opts, &kernels, ctx, input, tc).await })
        }),
        raw_input: false,
    });
    (tool, handle)
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EvalIn {
    code: String,
    language: String,
    timeout: i64,
    reset: bool,
}

fn env_var(tc: Option<&ToolContext>, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    tc.and_then(|tc| {
        tc.env
            .iter()
            .rev()
            .find_map(|kv| kv.strip_prefix(&prefix).map(str::to_owned))
    })
    .or_else(|| std::env::var(key).ok())
    .filter(|v| !v.is_empty())
}

pub(crate) fn working_dir(tc: Option<&ToolContext>) -> PathBuf {
    tc.and_then(|t| t.working_dir.as_deref())
        .filter(|d| !d.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

/// Makes a venv that can import what the Python running this can import; what is installed into
/// the venv comes first.
const MAKE_VENV: &str = r#"
import pathlib, sys, venv
root = sys.argv[1]
venv.create(root, clear=True, symlinks=True)
[packages] = pathlib.Path(root).glob("[Ll]ib/**/site-packages")
shared = [p for p in sys.path if p.endswith(("site-packages", "dist-packages"))]
(packages / "shared.pth").write_text("\n".join(shared) + "\n")
"#;

fn venv_python(dir: &Path) -> PathBuf {
    dir.join("bin").join("python")
}

fn uv_path() -> Option<PathBuf> {
    sys::look_path(&OsSys, "uv").ok()
}

/// Builds the command running `program`, through `launcher` (`launcher[0] launcher[1..] program`)
/// when it is not empty.
pub(crate) fn eval_command(launcher: &[String], program: impl AsRef<OsStr>) -> Command {
    match launcher.split_first() {
        None => Command::new(program),
        Some((head, rest)) => {
            let mut cmd = Command::new(head);
            cmd.args(rest).arg(program);
            cmd
        }
    }
}

pub(crate) async fn run_cmd(ctx: &Ctx, cmd: &mut Command) -> std::result::Result<String, String> {
    if let Some(e) = ctx.err() {
        return Err(e.to_string());
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    let child = cmd
        .spawn()
        .map_err(|e| format!("cannot run {:?}: {e}", cmd.as_std()))?;
    let pid = child.id();
    let out = tokio::select! {
        r = child.wait_with_output() => r.map_err(|e| format!("cannot run {:?}: {e}", cmd.as_std()))?,
        () = ctx.done() => {
            if let Some(pid) = pid {
                process::tree_kill(pid);
            }
            return Err(ctx
                .err()
                .map_or_else(|| "context canceled".to_owned(), |e| e.to_string()));
        }
    };
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    if out.status.success() {
        Ok(text)
    } else {
        Err(format!(
            "{:?} failed ({}): {}",
            cmd.as_std(),
            out.status,
            text.trim()
        ))
    }
}

/// Removes the creation lock when dropped.
pub(crate) struct LockFile(PathBuf);

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A lock older than this was left by a process that died mid-creation.
const STALE_LOCK: Duration = Duration::from_secs(600);

pub(crate) async fn lock(ctx: &Ctx, path: PathBuf) -> std::result::Result<LockFile, String> {
    for _ in 0..600 {
        if let Some(e) = ctx.err() {
            return Err(e.to_string());
        }
        match std::fs::File::create_new(&path) {
            Ok(_) => return Ok(LockFile(path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let meta = std::fs::symlink_metadata(&path).ok();
                if meta.as_ref().is_some_and(|m| m.file_type().is_symlink()) {
                    return Err(format!("refusing symlink lock file {}", path.display()));
                }
                let stale = meta
                    .filter(std::fs::Metadata::is_file)
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.elapsed().ok())
                    .is_some_and(|age| age > STALE_LOCK);
                if stale {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                tokio::select! {
                    () = tokio::time::sleep(Duration::from_secs(1)) => {}
                    () = ctx.done() => {
                        return Err(ctx
                            .err()
                            .map_or_else(|| "context canceled".to_owned(), |e| e.to_string()));
                    }
                }
            }
            Err(e) => return Err(sys::path_error("create", &path, &e)),
        }
    }
    Err(format!("timed out waiting for {}", path.display()))
}

/// Reads a small regular file without following a final symlink component.
fn read_marker_nofollow(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        use std::io::Read as _;
        let fd = rustix::fs::open(
            path,
            rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .ok()?;
        let file = std::fs::File::from(fd);
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.len() > 64 * 1024 {
            return None;
        }
        let mut s = String::new();
        file.take(64 * 1024 + 1).read_to_string(&mut s).ok()?;
        Some(s)
    }
    #[cfg(not(unix))]
    {
        let meta = std::fs::symlink_metadata(path).ok()?;
        if !meta.is_file() || meta.len() > 64 * 1024 {
            return None;
        }
        std::fs::read_to_string(path).ok()
    }
}

async fn managed_venv(ctx: &Ctx, opts: &EvalOptions) -> std::result::Result<PathBuf, String> {
    static LAUNCHED_VENV_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
        std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

    let uv = uv_path();
    if uv.is_none() && !opts.system_packages {
        return Err(
            "Eval needs uv on PATH (https://docs.astral.sh/uv/) or a project virtualenv (.venv)"
                .into(),
        );
    }
    let dir = if opts.venv_dir.as_os_str().is_empty() {
        dirs::cache_dir()
            .ok_or("no user cache directory for the Eval venv")?
            .join("noruma")
            .join("eval")
            .join("venv")
    } else {
        sys::clean(&opts.venv_dir)
    };
    let python = venv_python(&dir);
    let mut want = opts.packages.join("\n");
    if opts.system_packages {
        want.push_str("\n+ the packages of python3");
    }
    let has_launcher = !opts.launcher.is_empty();
    let ready = |d: &Path| {
        venv_python(d).exists() && read_marker_nofollow(&d.join(MARKER)).is_some_and(|m| m == want)
    };
    if ready(&dir) {
        return Ok(python);
    }
    // Under a sandbox launcher (`opts.launcher`), `dir` lives inside an unprivileged user's cache:
    // serialize in-process instead of placing a root-created lockfile inside that untrusted dir,
    // and never call root `mkdir_all` or `std::fs::write` into `dir`.
    let _inproc_guard = if has_launcher {
        Some(tokio::select! {
            g = LAUNCHED_VENV_LOCK.lock() => g,
            () = ctx.done() => {
                return Err(ctx
                    .err()
                    .map_or_else(|| "context canceled".to_owned(), |e| e.to_string()));
            }
        })
    } else {
        None
    };
    let _file_guard = if has_launcher {
        None
    } else {
        if let Some(parent) = dir.parent() {
            sys::mkdir_all(parent, 0o755).map_err(|e| sys::path_error("mkdir", parent, &e))?;
        }
        let mut lock_path = dir.clone().into_os_string();
        lock_path.push(".lock");
        Some(lock(ctx, PathBuf::from(lock_path)).await?)
    };
    if ready(&dir) {
        return Ok(python);
    }
    if opts.system_packages {
        // `-I`: what lies in the working directory must not stand in for a module.
        run_cmd(
            ctx,
            eval_command(&opts.launcher, "python3")
                .args(["-I", "-c", MAKE_VENV])
                .arg(&dir),
        )
        .await?;
    } else if let Some(uv) = &uv {
        run_cmd(
            ctx,
            eval_command(&opts.launcher, uv)
                .args(["venv", "--quiet", "--clear", "--python", ">=3.10"])
                .arg(&dir),
        )
        .await?;
    }
    if !opts.packages.is_empty() {
        install(ctx, &opts.launcher, &python, &opts.packages).await?;
    }
    if has_launcher {
        run_cmd(
            ctx,
            eval_command(&opts.launcher, &python)
                .args([
                    "-c",
                    "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8')",
                ])
                .arg(dir.join(MARKER))
                .arg(&want),
        )
        .await?;
    } else {
        std::fs::write(dir.join(MARKER), &want).map_err(|e| sys::path_error("write", &dir, &e))?;
    }
    Ok(python)
}

/// The explicit, activated, or project interpreter, when one exists.
fn local_python(
    opts: &EvalOptions,
    tc: Option<&ToolContext>,
    wd: Option<PathBuf>,
) -> Option<PathBuf> {
    if !opts.python.is_empty() {
        return Some(PathBuf::from(&opts.python));
    }
    let wd = wd.unwrap_or_else(|| working_dir(tc));
    let candidates = [
        env_var(tc, "VIRTUAL_ENV").map(|v| venv_python(Path::new(&v))),
        env_var(tc, "CONDA_PREFIX").map(|v| venv_python(Path::new(&v))),
        Some(venv_python(&wd.join(".venv"))),
        Some(venv_python(&wd.join("venv"))),
    ];
    candidates.into_iter().flatten().find(|p| p.exists())
}

async fn resolve_python(
    ctx: &Ctx,
    opts: &EvalOptions,
    tc: Option<&ToolContext>,
) -> std::result::Result<PathBuf, String> {
    match local_python(opts, tc, None) {
        Some(p) => Ok(p),
        None => managed_venv(ctx, opts).await,
    }
}

async fn spawn(
    launcher: &[String],
    python: PathBuf,
    live_pid: Arc<AtomicU32>,
    tc: Option<&ToolContext>,
) -> std::result::Result<Kernel, String> {
    let mut cmd = eval_command(launcher, &python);
    cmd.args(["-u", "-c", DRIVER])
        .current_dir(working_dir(tc))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    for kv in tc.map(|tc| tc.env.as_slice()).unwrap_or_default() {
        if let Some((k, v)) = kv.split_once('=') {
            cmd.env(k, v);
        }
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", python.display()))?;
    live_pid.store(child.id().unwrap_or(0), Ordering::Release);
    let (Some(stdin), Some(stdout), Some(mut stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        return Err("kernel pipes unavailable".into());
    };
    let buf = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let sink = Arc::clone(&buf);
    tokio::spawn(async move {
        let mut chunk = [0u8; 4096];
        while let Ok(n) = stderr.read(&mut chunk).await {
            if n == 0 {
                break;
            }
            let mut g = sink.lock().expect("no code panics holding the stderr lock");
            let room = MAX_STDERR_BYTES.saturating_sub(g.len());
            if room > 0 {
                g.extend_from_slice(&chunk[..n.min(room)]);
            }
        }
    });
    Ok(Kernel {
        child,
        stdin,
        stdout: KernelLines::new(stdout),
        stderr: buf,
        live_pid,
        python,
        next_id: 0,
    })
}

static PIP_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*%pip\s+install\s+(.+)$").expect("fixed pattern compiles"));
static SHELL_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\s*)!([^=].*)$").expect("fixed pattern compiles"));

/// Advances Python string-literal state across one physical line so triple-quoted multiline
/// string bodies are not mistaken for `%pip` or `!shell` magics.
fn update_triple_quote_state(line: &str, mut in_triple: Option<u8>) -> Option<u8> {
    let b = line.as_bytes();
    let mut i = 0;
    let mut in_single: Option<u8> = None;
    while i < b.len() {
        if let Some(q) = in_triple {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if i + 2 < b.len() && b[i] == q && b[i + 1] == q && b[i + 2] == q {
                in_triple = None;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_single {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if b[i] == q {
                in_single = None;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'#' => break,
            q @ (b'\'' | b'"') => {
                if i + 2 < b.len() && b[i + 1] == q && b[i + 2] == q {
                    in_triple = Some(q);
                    i += 3;
                } else {
                    in_single = Some(q);
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    in_triple
}

/// Splits `%pip install` lines out of a cell and rewrites `!cmd` lines to shell calls.
fn preprocess(code: &str) -> (String, Vec<String>) {
    let mut pip = Vec::new();
    let mut out = Vec::new();
    let mut in_triple: Option<u8> = None;
    for line in code.split('\n') {
        if in_triple.is_some() {
            in_triple = update_triple_quote_state(line, in_triple);
            out.push(line.to_owned());
            continue;
        }
        if let Some(c) = PIP_LINE.captures(line) {
            pip.push(c[1].trim().to_owned());
        } else if let Some(c) = SHELL_LINE.captures(line) {
            let cmd = serde_json::to_string(&c[2]).unwrap_or_default();
            out.push(format!("{}__noruma_sh({cmd})", &c[1]));
        } else {
            in_triple = update_triple_quote_state(line, in_triple);
            out.push(line.to_owned());
        }
    }
    (out.join("\n"), pip)
}

async fn pip_install(
    ctx: &Ctx,
    launcher: &[String],
    python: &Path,
    args: &str,
) -> std::result::Result<String, String> {
    let args: Vec<&str> = args.split_whitespace().collect();
    install(ctx, launcher, python, &args).await
}

async fn install(
    ctx: &Ctx,
    launcher: &[String],
    python: &Path,
    args: &[impl AsRef<OsStr>],
) -> std::result::Result<String, String> {
    match uv_path() {
        Some(uv) => {
            run_cmd(
                ctx,
                eval_command(launcher, uv)
                    .args(["pip", "install", "--quiet", "--python"])
                    .arg(python)
                    .args(args),
            )
            .await
        }
        None => {
            run_cmd(
                ctx,
                eval_command(launcher, python)
                    .args(["-m", "pip", "install", "--quiet"])
                    .args(args),
            )
            .await
        }
    }
}

async fn run_eval(
    opts: &EvalOptions,
    kernels: &EvalHandle,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    if ctx.err().is_some() {
        return Ok(error_result(cell::canceled(ctx)));
    }
    let r#in: EvalIn = decode(input)?;
    let language = if r#in.language.trim().is_empty() {
        opts.default_language
    } else {
        match EvalLanguage::parse_str(&r#in.language) {
            Ok(l) => l,
            Err(e) => return Ok(error_result(e)),
        }
    };
    let timeout = if r#in.timeout > 0 {
        Duration::from_secs(u64::try_from(r#in.timeout).unwrap_or(600)).min(MAX_TIMEOUT)
    } else {
        opts.default_timeout
    };
    match language {
        EvalLanguage::Python => {
            run_python(opts, kernels, &r#in.code, timeout, r#in.reset, ctx, tc).await
        }
        #[cfg(feature = "eval-js")]
        EvalLanguage::Js => {
            Ok(js::run_js_eval(opts, &kernels.js, &r#in.code, timeout, r#in.reset, ctx, tc).await)
        }
        #[cfg(feature = "eval-rhai")]
        EvalLanguage::Rhai => Ok(self::rhai::run_rhai_eval(
            opts,
            &kernels.rhai,
            &r#in.code,
            timeout,
            r#in.reset,
            ctx,
            tc,
        )
        .await),
        #[allow(unreachable_patterns)]
        other => Ok(error_result(format!(
            "Eval: {} is not available here; use {}",
            other.name(),
            one_of(&languages())
        ))),
    }
}

async fn run_python(
    opts: &EvalOptions,
    kernels: &EvalHandle,
    code: &str,
    timeout: Duration,
    reset: bool,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let mut guard = tokio::select! {
        g = kernels.kernel.lock() => g,
        () = ctx.done() => return Ok(error_result(cell::canceled(ctx))),
    };
    if reset {
        *guard = None;
    }
    if guard.is_none() {
        let python = match resolve_python(ctx, opts, tc).await {
            Ok(p) => p,
            Err(e) => return Ok(error_result(e)),
        };
        match spawn(&opts.launcher, python, Arc::clone(&kernels.live_pid), tc).await {
            Ok(k) => *guard = Some(k),
            Err(e) => return Ok(error_result(format!("Eval: {e}"))),
        }
    }
    let Some(k) = guard.as_mut() else {
        return Ok(error_result("Eval: kernel unavailable"));
    };
    let (code, pip) = preprocess(code);
    let mut out = String::new();
    for args in pip {
        match pip_install(ctx, &opts.launcher, &k.python, &args).await {
            Ok(text) => out.push_str(&text),
            Err(e) => {
                return Ok(error_result(format!(
                    "{out}%pip install {args} failed: {e}"
                )));
            }
        }
    }
    k.next_id += 1;
    let id = k.next_id;
    let mut req = serde_json::json!({ "type": "run", "id": id, "code": code }).to_string();
    req.push('\n');
    let sent = tokio::time::timeout(cell::REPLY_LIMIT, k.stdin.write_all(req.as_bytes())).await;
    let run = if matches!(sent, Ok(Ok(()))) {
        let mut port = PythonPort {
            child: &k.child,
            stdin: &mut k.stdin,
            stdout: &mut k.stdout,
            id,
        };
        Some(cell::run_cell(&mut port, timeout, ctx, tc).await)
    } else {
        None
    };
    let Some(run) = run else {
        return Ok(kernel_died(&mut guard).await);
    };
    let lost = |guard: &mut Option<Kernel>, text: String| {
        if let Some(k) = guard.as_mut() {
            let _ = k.child.start_kill();
        }
        *guard = None;
        error_result(text)
    };
    Ok(match run.outcome {
        CellOutcome::Reply(_, CellEnd::Canceled) => {
            // Stray output of the canceled cell must not surface in the next one.
            drop(k_stderr(&guard));
            error_result(cell::canceled(ctx))
        }
        CellOutcome::Reply(r, _) => {
            let mut stderr = r.stderr;
            stderr.push_str(&k_stderr(&guard));
            let text = cell::render(
                out,
                &r.stdout,
                &stderr,
                r.value.as_deref(),
                r.error.as_deref(),
                tc,
            );
            cell::finish(text, r.error.is_some(), r.images, run.nested)
        }
        CellOutcome::Died => kernel_died(&mut guard).await,
        CellOutcome::Unresponsive(CellEnd::Canceled) => lost(
            &mut guard,
            format!("{}; kernel restarted, state lost", cell::canceled(ctx)),
        ),
        CellOutcome::Unresponsive(_) => lost(
            &mut guard,
            format!(
                "Eval timed out after {}s; kernel restarted, state lost",
                timeout.as_secs()
            ),
        ),
    })
}

fn k_stderr(guard: &Option<Kernel>) -> String {
    guard.as_ref().map(Kernel::take_stderr).unwrap_or_default()
}

/// Drops a kernel that is dead or does not follow its protocol, and reports its stderr.
async fn kernel_died(guard: &mut Option<Kernel>) -> ToolResult {
    let stderr = match guard.as_mut() {
        Some(k) => {
            // It may well live, and never end by itself.
            if let Some(pid) = k.child.id() {
                process::tree_kill(pid);
            }
            let _ = tokio::time::timeout(INTERRUPT_GRACE, k.child.wait()).await;
            k.take_stderr()
        }
        None => String::new(),
    };
    *guard = None;
    error_result(format!(
        "Eval: kernel exited unexpectedly; restarting on the next call\n{stderr}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use noruma_llm::types::ContentBlock;

    use super::cell::test_support::{call_tc, fake_dispatch};
    use crate::edit::test_support::{TestDir, call};

    fn test_opts() -> Option<EvalOptions> {
        if uv_path().is_none() {
            eprintln!("skip: uv not found");
            return None;
        }
        Some(EvalOptions {
            venv_dir: std::env::temp_dir().join(format!("noruma-eval-venv-{}", std::process::id())),
            ..EvalOptions::default()
        })
    }

    #[test]
    fn the_model_hears_only_of_what_runs() {
        let tool = eval_tool(EvalOptions {
            launcher: vec!["sandbox".into()],
            ..EvalOptions::default()
        });
        let schema = serde_json::to_value(tool.input_schema()).expect("the schema is JSON");
        let offered = &schema["properties"]["language"]["enum"];
        assert_eq!(*offered, serde_json::json!(languages()));
        assert_eq!(
            tool.description().contains("Rhai"),
            cfg!(feature = "eval-rhai")
        );
        assert_eq!(
            tool.description().contains("QuickJS"),
            cfg!(feature = "eval-js")
        );
        assert!(!tool.description().contains("%load"));
        assert_eq!(one_of(&["a"]), "a");
        assert_eq!(one_of(&["a", "b", "c"]), "a, b or c");
    }

    #[test]
    fn eval_command_prefixes_launcher() {
        let cmd = eval_command(&["/usr/bin/env".into()], "python3");
        assert_eq!(cmd.as_std().get_program(), "/usr/bin/env");
        assert_eq!(cmd.as_std().get_args().collect::<Vec<_>>(), ["python3"]);

        let cmd = eval_command(&["sandbox".into(), "--ro".into()], "bun");
        assert_eq!(cmd.as_std().get_program(), "sandbox");
        assert_eq!(cmd.as_std().get_args().collect::<Vec<_>>(), ["--ro", "bun"]);

        let cmd = eval_command(&[], "python3");
        assert_eq!(cmd.as_std().get_program(), "python3");
        assert_eq!(cmd.as_std().get_args().count(), 0);
    }

    #[test]
    fn preprocess_rewrites_magics() {
        let (code, pip) = preprocess("%pip install six  \nx = 1\n  !echo \"hi\"\n");
        assert_eq!(pip, ["six"]);
        assert_eq!(code, "x = 1\n  __noruma_sh(\"echo \\\"hi\\\"\")\n");

        // Triple-quoted strings and `!=` must not be rewritten as magics.
        let src =
            "s = \"\"\"\n!not_shell\n%pip install nope\n\"\"\"\nif (\n  x\n  != 1\n):\n  pass\n";
        let (code, pip) = preprocess(src);
        assert!(pip.is_empty(), "{pip:?}");
        assert_eq!(code, src);
    }

    #[tokio::test]
    async fn kernel_state_await_print_errors() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval");
        let tool = eval_tool(opts);
        let out = call(&tool, &d, serde_json::json!({"code":"x = 41"})).await;
        assert_eq!(out.flatten(), "", "{out:?}");
        let out = call(&tool, &d, serde_json::json!({"code":"x + 1"})).await;
        assert_eq!(out.flatten(), "→ 42");
        let out = call(
            &tool,
            &d,
            serde_json::json!({"code":"import asyncio\nawait asyncio.sleep(0)\n7"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 7");
        let out = call(&tool, &d, serde_json::json!({"code":"print(\"hi\")"})).await;
        assert_eq!(out.flatten(), "hi\n");
        let out = call(&tool, &d, serde_json::json!({"code":"1/0"})).await;
        assert!(out.is_error);
        assert!(
            out.flatten().contains("ZeroDivisionError"),
            "{}",
            out.flatten()
        );
        let out = call(&tool, &d, serde_json::json!({"code":"!echo shell"})).await;
        assert_eq!(out.flatten(), "shell\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_venv_can_import_the_packages_of_python3() {
        let d = TestDir::new("eval-system-packages");
        let system = d.path("system");
        let made = std::process::Command::new("python3")
            .args(["-m", "venv", "--without-pip"])
            .arg(&system)
            .status();
        if !made.is_ok_and(|status| status.success()) {
            eprintln!("skip: python3 with the venv module not found");
            return;
        }
        let lib = std::fs::read_dir(system.join("lib"))
            .expect("the venv has a lib directory")
            .next()
            .expect("with a Python in it")
            .expect("which is readable");
        std::fs::write(lib.path().join("site-packages/in_the_image.py"), "x = 41\n")
            .expect("write the module");
        // The directory exists, and only its content is ours to replace.
        let venv = d.path("venv");
        std::fs::create_dir(&venv).expect("make the directory");
        std::fs::write(venv.join("left-over"), "").expect("write into it");
        // Code of the working directory does not stand in for the modules that make the venv.
        std::fs::write(d.path("venv.py"), "raise SystemExit(9)\n").expect("write it");
        let path = format!("PATH={}:/usr/bin:/bin", system.join("bin").display());
        let tool = eval_tool(EvalOptions {
            venv_dir: venv.clone(),
            system_packages: true,
            launcher: vec!["/usr/bin/env".into(), path],
            ..EvalOptions::default()
        });
        let code = "import sys, in_the_image\n(in_the_image.x + 1, sys.prefix)";
        let out = call(&tool, &d, serde_json::json!({ "code": code })).await;
        assert_eq!(
            out.flatten(),
            format!(
                "→ (42, '{}')",
                venv.canonicalize().expect("the venv exists").display()
            ),
            "{out:?}"
        );
        assert!(!venv.join("left-over").exists());
    }

    #[tokio::test]
    async fn timeout_interrupts_and_keeps_state() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-timeout");
        let tool = eval_tool(opts);
        call(&tool, &d, serde_json::json!({"code":"x = 5"})).await;
        let out = call(
            &tool,
            &d,
            serde_json::json!({"code":"import time\ntime.sleep(5)","timeout":1}),
        )
        .await;
        assert!(out.is_error);
        assert_eq!(out.flatten(), "KeyboardInterrupt");
        let out = call(&tool, &d, serde_json::json!({"code":"x"})).await;
        assert_eq!(out.flatten(), "→ 5");
    }

    #[tokio::test]
    async fn pip_dry_run() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-pip");
        let tool = eval_tool(opts);
        let out = call(
            &tool,
            &d,
            serde_json::json!({"code":"%pip install --dry-run six\n1"}),
        )
        .await;
        assert!(!out.is_error, "{}", out.flatten());
        assert!(out.flatten().ends_with("→ 1"), "{}", out.flatten());
    }

    #[cfg(feature = "eval-js")]
    #[tokio::test]
    async fn unified_eval_runs_js_alongside_python_independently() {
        let opts = test_opts().unwrap_or_default();
        let d = TestDir::new("eval-unified");
        let (tool, handle) = eval_tool_with_handle(opts);

        let out = call(
            &tool,
            &d,
            serde_json::json!({"language": "js", "code": "const v = 123; v"}),
        )
        .await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "→ 123");

        if uv_path().is_some() {
            let py = call(&tool, &d, serde_json::json!({"code": "v = 999\nv"})).await;
            assert!(!py.is_error, "{py:?}");
            assert_eq!(py.flatten(), "→ 999");

            // Resetting JS does not disturb Python state.
            let js_reset = call(
                &tool,
                &d,
                serde_json::json!({"language": "js", "reset": true, "code": "typeof v"}),
            )
            .await;
            assert_eq!(js_reset.flatten(), "→ 'undefined'");

            let py_still = call(&tool, &d, serde_json::json!({"code": "v"})).await;
            assert_eq!(py_still.flatten(), "→ 999");
        }
        handle.shutdown();
    }

    fn loopback_tc(d: &TestDir) -> ToolContext {
        ToolContext {
            dispatch: Some(fake_dispatch()),
            ..d.tc()
        }
    }

    #[tokio::test]
    async fn python_awaits_a_tool_call_as_the_last_expression() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-tail");
        let tool = eval_tool(opts);
        let out = call_tc(
            &tool,
            &loopback_tc(&d),
            &Ctx::background(),
            serde_json::json!({"code": "tool.Echo(file_path='a')"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 'echo:{\"file_path\":\"a\"}'", "{out:?}");
        let task = "import asyncio\nt = asyncio.ensure_future(asyncio.sleep(60))\nt";
        let input = serde_json::json!({"code": task, "timeout": 20});
        let out = call_tc(&tool, &loopback_tc(&d), &Ctx::background(), input).await;
        assert!(out.flatten().contains("<Task pending"), "{out:?}");
    }

    /// Rules and hooks match the text of the arguments.
    #[tokio::test]
    async fn python_arguments_are_not_escaped() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-unicode");
        let tool = eval_tool(opts);
        for (code, want) in [
            (
                "await tool.Echo(q='đăng 😀')",
                "→ 'echo:{\"q\":\"đăng 😀\"}'",
            ),
            ("print('\\udcff')", "?\n"),
            (
                "try:\n    await tool.Echo(q='\\udcff')\nexcept UnicodeEncodeError:\n    print('refused')",
                "refused\n",
            ),
        ] {
            let input = serde_json::json!({"code": code, "timeout": 20});
            let out = call_tc(&tool, &loopback_tc(&d), &Ctx::background(), input).await;
            assert_eq!(out.flatten(), want, "{code}");
        }
    }

    #[tokio::test]
    async fn python_tool_loopback() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-tools");
        let tool = eval_tool(opts);
        let tc = loopback_tc(&d);
        let bg = Ctx::background();
        let echo = "→ 'echo:{\"a\":1}'";
        for code in [
            "await tool.Echo({\"a\": 1})",
            "await tool.Echo(a=1)",
            "await tool(\"Echo\", {\"a\": 1})",
        ] {
            let out = call_tc(&tool, &tc, &bg, serde_json::json!({ "code": code })).await;
            assert_eq!(out.flatten(), echo, "{code}: {out:?}");
        }
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            serde_json::json!({"code": "import asyncio\nrs = await asyncio.gather(tool.Echo({\"i\": 1}), tool.Echo({\"i\": 2}))\nlen(rs)"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 2", "{out:?}");
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            serde_json::json!({"code": "try:\n    await tool.Fail({})\nexcept ToolError as e:\n    print(\"caught\", e)"}),
        )
        .await;
        assert_eq!(out.flatten(), "caught nope\n", "{out:?}");
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            serde_json::json!({"code": "await tool.Eval({\"code\": \"1\"})"}),
        )
        .await;
        assert!(out.is_error, "{out:?}");
        assert!(
            out.flatten()
                .contains("Eval cannot be called from inside an Eval cell"),
            "{}",
            out.flatten()
        );
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            serde_json::json!({"code": "display_image(b\"\\x89PNG\")\n1"}),
        )
        .await;
        assert_eq!(out.content.len(), 2, "{out:?}");
        assert!(matches!(out.content[1], ContentBlock::Image { .. }));
    }

    #[tokio::test]
    async fn python_tool_time_pauses_timeout() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-slow");
        let tool = eval_tool(opts);
        let out = call_tc(
            &tool,
            &loopback_tc(&d),
            &Ctx::background(),
            serde_json::json!({"code": "await tool.Slow({})", "timeout": 1}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 'slow-done'", "{out:?}");
    }

    #[tokio::test]
    async fn python_tool_loopback_without_dispatch() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-nodispatch");
        let tool = eval_tool(opts);
        let out = call(
            &tool,
            &d,
            serde_json::json!({"code": "await tool.Echo({})"}),
        )
        .await;
        assert!(out.is_error, "{out:?}");
        assert!(
            out.flatten().contains("tool calls are unavailable"),
            "{}",
            out.flatten()
        );
    }

    #[tokio::test]
    async fn python_cancel_during_tool_call_keeps_state() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-cancel");
        let tool = eval_tool(opts);
        let tc = loopback_tc(&d);
        let out = call_tc(
            &tool,
            &tc,
            &Ctx::background(),
            serde_json::json!({"code": "x = 5"}),
        )
        .await;
        assert!(!out.is_error, "{out:?}");
        let (ctx, cancel) = Ctx::background().with_cancel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            cancel.cancel();
        });
        let out = call_tc(
            &tool,
            &tc,
            &ctx,
            serde_json::json!({"code": "await tool.Hang({})"}),
        )
        .await;
        assert!(out.is_error, "{out:?}");
        assert!(
            out.flatten().starts_with("Eval canceled"),
            "{}",
            out.flatten()
        );
        let out = call_tc(
            &tool,
            &tc,
            &Ctx::background(),
            serde_json::json!({"code": "x"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 5", "{out:?}");
    }

    /// A kernel that lives but does not follow its protocol was waited for, for ever.
    #[tokio::test]
    async fn a_silent_python_kernel_is_killed() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-silent");
        let tool = eval_tool(opts);
        let tc = loopback_tc(&d);
        let run = async |ctx: &Ctx, code: &str| {
            let cell = call_tc(&tool, &tc, ctx, serde_json::json!({ "code": code }));
            // The first one may make the environment.
            tokio::time::timeout(Duration::from_secs(90), cell)
                .await
                .expect("the cell ends")
        };
        run(&Ctx::background(), "0").await;
        // The answer is larger than its pipe, and comes when nobody reads any more.
        let (ctx, cancel) = Ctx::background().with_cancel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(2_500)).await;
            cancel.cancel();
        });
        let stops = "import os, signal, threading\nthreading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGSTOP)).start()\nawait tool.Large({})";
        let out = run(&ctx, stops).await;
        assert!(
            out.flatten().contains("kernel restarted, state lost"),
            "{}",
            out.flatten()
        );
        let endless = "import os, time\nwith os.fdopen(3, 'wb', closefd=False) as f: f.write(b'x' * (65 << 20))\ntime.sleep(60)";
        let out = run(&Ctx::background(), endless).await;
        assert!(
            out.flatten().contains("kernel exited unexpectedly"),
            "{}",
            out.flatten()
        );
        let out = run(&Ctx::background(), "1 + 1").await;
        assert_eq!(out.flatten(), "→ 2");
    }

    #[tokio::test]
    async fn python_stdout_streams_progress() {
        let Some(opts) = test_opts() else { return };
        let d = TestDir::new("eval-py-progress");
        let tool = eval_tool(opts);
        let seen: Arc<std::sync::Mutex<Vec<String>>> = Arc::default();
        let sink = Arc::clone(&seen);
        let tc = ToolContext {
            emit: Some(Arc::new(move |p: crate::tool::ProgressInfo| {
                sink.lock().expect("progress sink").push(p.message);
            })),
            ..d.tc()
        };
        let out = call_tc(
            &tool,
            &tc,
            &Ctx::background(),
            serde_json::json!({"code": "import time\nfor i in range(3):\n    print(i)\n    time.sleep(0.25)"}),
        )
        .await;
        assert_eq!(out.flatten(), "0\n1\n2\n", "{out:?}");
        let seen = seen.lock().expect("progress sink").concat();
        assert!(seen.contains('0'), "progress: {seen:?}");
    }
}
