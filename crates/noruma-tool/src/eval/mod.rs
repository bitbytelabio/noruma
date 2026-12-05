//! Eval: persistent Python (via uv) and JavaScript/TypeScript (via Bun/Node) kernels.

pub mod js;
pub mod js_rewrite;

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_llm::types::ContentBlock;
use noruma_permission::pipeline::{Context as PermissionContext, Decision};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

pub use js::{
    EvalJsHandle, EvalJsOptions, JsRuntime, JsRuntimeKind, detect_runtime, eval_js_tool,
    eval_js_tool_with_handle,
};
pub use js_rewrite::JsEnvMode;

use crate::error::Result;
use crate::helpers::capture;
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
    /// Persistent JavaScript/TypeScript kernel (Bun preferred, Node >= 20 fallback).
    #[serde(alias = "javascript", alias = "ts", alias = "typescript")]
    Js,
}

impl EvalLanguage {
    fn parse_str(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "python" | "py" => Ok(Self::Python),
            "js" | "javascript" | "ts" | "typescript" => Ok(Self::Js),
            other => Err(format!(
                "Eval: unsupported language {other:?} (expected \"python\" or \"js\")"
            )),
        }
    }
}

/// Eval configuration (covers both Python and JavaScript/TypeScript persistent kernels).
#[derive(Clone, Debug, PartialEq)]
pub struct EvalOptions {
    /// Explicit Python interpreter; empty resolves one (virtualenv, conda, project venv, managed venv).
    pub python: String,
    /// Managed Python venv location; empty uses the user cache dir (`noruma/eval/venv`).
    pub venv_dir: PathBuf,
    /// Python packages preinstalled into the managed venv.
    pub packages: Vec<String>,
    /// Per-call timeout when the call sets none.
    pub default_timeout: Duration,
    /// Default language when `Eval` is called without an explicit `language` parameter.
    pub default_language: EvalLanguage,
    /// Configuration for the persistent JavaScript/TypeScript kernel (`language: "js"`).
    pub js: EvalJsOptions,
    /// Command prefix every Python/JS/package-manager process is started through (e.g. a sandbox
    /// wrapper); empty runs the program directly.
    pub launcher: Vec<String>,
}

impl Default for EvalOptions {
    fn default() -> Self {
        EvalOptions {
            python: String::new(),
            venv_dir: PathBuf::new(),
            packages: Vec::new(),
            default_timeout: Duration::from_secs(30),
            default_language: EvalLanguage::Python,
            js: EvalJsOptions::default(),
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
    stdout: Lines<BufReader<ChildStdout>>,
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

/// Lifecycle handle for the persistent Python and JavaScript/TypeScript kernels backing `Eval`.
#[derive(Clone)]
pub struct EvalHandle {
    kernel: Arc<Mutex<Option<Kernel>>>,
    live_pid: Arc<AtomicU32>,
    js: EvalJsHandle,
}

impl EvalHandle {
    /// Terminates any running Python and JS/TS kernel process groups immediately. Safe to call repeatedly.
    pub fn shutdown(&self) {
        let pid = self.live_pid.swap(0, Ordering::AcqRel);
        if pid != 0 {
            process::tree_kill(pid);
        }
        if let Ok(mut g) = self.kernel.try_lock() {
            *g = None;
        }
        self.js.shutdown();
    }
}

/// Runs Python or JavaScript/TypeScript in persistent per-language kernels.
#[must_use]
pub fn eval_tool(opts: EvalOptions) -> Tool {
    eval_tool_with_handle(opts).0
}

/// Builds the `Eval` tool together with an [`EvalHandle`] for explicit session shutdown.
#[must_use]
pub fn eval_tool_with_handle(opts: EvalOptions) -> (Tool, EvalHandle) {
    let kernel: Arc<Mutex<Option<Kernel>>> = Arc::new(Mutex::new(None));
    let live_pid = Arc::new(AtomicU32::new(0));
    let js_handle = EvalJsHandle::new(opts.js.environment, &opts.launcher);
    let handle = EvalHandle {
        kernel: Arc::clone(&kernel),
        live_pid: Arc::clone(&live_pid),
        js: js_handle.clone(),
    };
    let default_lang_name = match opts.default_language {
        EvalLanguage::Python => "python",
        EvalLanguage::Js => "js",
    };
    let tool = build(Spec {
        name: "Eval".into(),
        description: format!(
            "Run Python or JavaScript/TypeScript in persistent per-language kernels (state survives across calls; default language: {default_lang_name}). Top-level await works in both languages and the last expression's value is returned. Python: `%pip install <pkgs>` via uv, `!cmd` shell lines. JS/TS (Bun preferred, Node fallback): `%bun add <pkgs>` (--ignore-scripts), `%load <path>`, `%environment managed|project`, `!cmd` shell lines, `displayImage(buf, mime)`."
        ),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "code",
                        prop("string", "Python or JavaScript/TypeScript code to run."),
                    ),
                    (
                        "language",
                        Value::Object(map([
                            ("type", s("string")),
                            ("enum", any_strings(&["python", "js"])),
                            (
                                "description",
                                s(&format!(
                                    "Target kernel: \"python\" (aliases: py) or \"js\" (aliases: javascript, ts, typescript). Defaults to \"{default_lang_name}\"."
                                )),
                            ),
                        ])),
                    ),
                    (
                        "timeout",
                        prop(
                            "integer",
                            "Seconds before the cell is interrupted (max 600).",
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
                        EvalLanguage::Js => {
                            let rt = detect_runtime(&opts.js).map_or_else(
                                || "bun/node".to_owned(),
                                |r| r.path.display().to_string(),
                            );
                            Decision::ask(format!("run JavaScript/TypeScript code with {rt}"))
                        }
                    }
                },
            ))
        },
        run: run_fn(move |ctx, input, tc| {
            let kernel = Arc::clone(&kernel);
            let live_pid = Arc::clone(&live_pid);
            let js_handle = js_handle.clone();
            let opts = opts.clone();
            Box::pin(async move {
                run_eval(&opts, &kernel, &live_pid, &js_handle, ctx, input, tc).await
            })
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
                let stale = std::fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .ok()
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

async fn managed_venv(ctx: &Ctx, opts: &EvalOptions) -> std::result::Result<PathBuf, String> {
    let Some(uv) = uv_path() else {
        return Err(
            "Eval needs uv on PATH (https://docs.astral.sh/uv/) or a project virtualenv (.venv)"
                .into(),
        );
    };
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
    let want = opts.packages.join("\n");
    let ready = |d: &Path| {
        venv_python(d).exists() && std::fs::read_to_string(d.join(MARKER)).is_ok_and(|m| m == want)
    };
    if ready(&dir) {
        return Ok(python);
    }
    if let Some(parent) = dir.parent() {
        sys::mkdir_all(parent, 0o755).map_err(|e| sys::path_error("mkdir", parent, &e))?;
    }
    let mut lock_path = dir.clone().into_os_string();
    lock_path.push(".lock");
    let _guard = lock(ctx, PathBuf::from(lock_path)).await?;
    if ready(&dir) {
        return Ok(python);
    }
    run_cmd(
        ctx,
        eval_command(&opts.launcher, &uv)
            .args(["venv", "--quiet", "--clear", "--python", ">=3.10"])
            .arg(&dir),
    )
    .await?;
    if !opts.packages.is_empty() {
        run_cmd(
            ctx,
            eval_command(&opts.launcher, &uv)
                .args(["pip", "install", "--quiet", "--python"])
                .arg(&python)
                .args(&opts.packages),
        )
        .await?;
    }
    std::fs::write(dir.join(MARKER), &want).map_err(|e| sys::path_error("write", &dir, &e))?;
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
        stdout: BufReader::new(stdout).lines(),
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
    match uv_path() {
        Some(uv) => {
            run_cmd(
                ctx,
                eval_command(launcher, uv)
                    .args(["pip", "install", "--quiet", "--python"])
                    .arg(python)
                    .args(&args),
            )
            .await
        }
        None => {
            run_cmd(
                ctx,
                eval_command(launcher, python)
                    .args(["-m", "pip", "install", "--quiet"])
                    .args(&args),
            )
            .await
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Reply {
    id: u64,
    stdout: String,
    stderr: String,
    value: Option<String>,
    error: Option<String>,
}

enum Outcome {
    Reply(Reply),
    /// The kernel died; carries its stderr.
    Died(String),
}

async fn read_reply(k: &mut Kernel, id: u64) -> Outcome {
    loop {
        match k.stdout.next_line().await {
            Ok(Some(line)) => {
                if let Ok(r) = serde_json::from_str::<Reply>(&line)
                    && r.id == id
                {
                    return Outcome::Reply(r);
                }
            }
            _ => {
                let _ = k.child.wait().await;
                return Outcome::Died(k.take_stderr());
            }
        }
    }
}

fn interrupt(k: &Kernel) {
    if let Some(pid) = k
        .child
        .id()
        .and_then(|p| i32::try_from(p).ok())
        .and_then(rustix::process::Pid::from_raw)
        && rustix::process::kill_process_group(pid, rustix::process::Signal::INT).is_err()
    {
        let _ = rustix::process::kill_process(pid, rustix::process::Signal::INT);
    }
}

async fn run_eval(
    opts: &EvalOptions,
    kernel: &Mutex<Option<Kernel>>,
    live_pid: &Arc<AtomicU32>,
    js_handle: &EvalJsHandle,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    if let Some(e) = ctx.err() {
        return Ok(error_result(format!("Eval canceled: {e}")));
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
    if language == EvalLanguage::Js {
        let mut js_opts = opts.js.clone();
        if js_opts.default_timeout == EvalJsOptions::default().default_timeout
            && opts.default_timeout != EvalOptions::default().default_timeout
        {
            js_opts.default_timeout = opts.default_timeout;
        }
        return js::run_js_eval(
            &js_opts,
            js_handle,
            &r#in.code,
            r#in.timeout,
            r#in.reset,
            ctx,
            tc,
        )
        .await;
    }
    let timeout = if r#in.timeout > 0 {
        Duration::from_secs(u64::try_from(r#in.timeout).unwrap_or(600)).min(MAX_TIMEOUT)
    } else {
        opts.default_timeout
    };
    let mut guard = tokio::select! {
        g = kernel.lock() => g,
        () = ctx.done() => {
            return Ok(error_result(format!(
                "Eval canceled: {}",
                ctx.err()
                    .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
            )));
        }
    };
    if r#in.reset {
        *guard = None;
    }
    if guard.is_none() {
        let python = match resolve_python(ctx, opts, tc).await {
            Ok(p) => p,
            Err(e) => return Ok(error_result(e)),
        };
        match spawn(&opts.launcher, python, Arc::clone(live_pid), tc).await {
            Ok(k) => *guard = Some(k),
            Err(e) => return Ok(error_result(format!("Eval: {e}"))),
        }
    }
    let Some(k) = guard.as_mut() else {
        return Ok(error_result("Eval: kernel unavailable"));
    };
    let (code, pip) = preprocess(&r#in.code);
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
    let mut req = serde_json::json!({ "id": id, "code": code }).to_string();
    req.push('\n');
    if let Err(e) = k.stdin.write_all(req.as_bytes()).await {
        let stderr = k.take_stderr();
        *guard = None;
        return Ok(error_result(format!(
            "Eval: kernel exited ({e}); restarting on the next call\n{stderr}"
        )));
    }
    enum WaitResult {
        Done(Outcome),
        TimedOut,
        Canceled,
    }
    let wait = tokio::select! {
        o = read_reply(k, id) => WaitResult::Done(o),
        () = tokio::time::sleep(timeout) => WaitResult::TimedOut,
        () = ctx.done() => WaitResult::Canceled,
    };
    let outcome = match wait {
        WaitResult::Done(o) => o,
        WaitResult::Canceled => {
            interrupt(k);
            let _ = k.child.start_kill();
            *guard = None;
            return Ok(error_result(format!(
                "Eval canceled: {}",
                ctx.err()
                    .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
            )));
        }
        WaitResult::TimedOut => {
            interrupt(k);
            tokio::select! {
                o = read_reply(k, id) => o,
                () = tokio::time::sleep(INTERRUPT_GRACE) => {
                    let _ = k.child.start_kill();
                    *guard = None;
                    return Ok(error_result(format!(
                        "Eval timed out after {}s; kernel restarted, state lost",
                        timeout.as_secs()
                    )));
                }
                () = ctx.done() => {
                    let _ = k.child.start_kill();
                    *guard = None;
                    return Ok(error_result(format!(
                        "Eval canceled: {}",
                        ctx.err()
                            .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
                    )));
                }
            }
        }
    };
    let reply = match outcome {
        Outcome::Reply(r) => r,
        Outcome::Died(stderr) => {
            *guard = None;
            return Ok(error_result(format!(
                "Eval: kernel exited unexpectedly; restarting on the next call\n{stderr}"
            )));
        }
    };
    out.push_str(&reply.stdout);
    let mut stderr = reply.stderr;
    stderr.push_str(&k.take_stderr());
    if !stderr.is_empty() {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("[stderr]\n");
        out.push_str(&stderr);
    }
    if let Some(v) = &reply.value {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        let _ = write!(out, "→ {v}");
    }
    let body = |mut s: String, extra: &str| {
        if !extra.is_empty() {
            if !s.is_empty() && !s.ends_with('\n') {
                s.push('\n');
            }
            s.push_str(extra);
        }
        capture(tc, &s)
    };
    Ok(match reply.error {
        Some(e) => error_result(body(out, &e)),
        None => ToolResult {
            content: vec![ContentBlock::text(body(out, ""))],
            ..ToolResult::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[tokio::test]
    async fn unified_eval_runs_js_alongside_python_independently() {
        let Some(rt) = detect_runtime(&EvalJsOptions::default()) else {
            eprintln!("skip: neither bun nor node found");
            return;
        };
        let mut opts = test_opts().unwrap_or_default();
        opts.js = EvalJsOptions {
            runtime: rt.path.display().to_string(),
            env_dir: std::env::temp_dir()
                .join(format!("noruma-eval-unified-js-{}", std::process::id())),
            ..EvalJsOptions::default()
        };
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
}
