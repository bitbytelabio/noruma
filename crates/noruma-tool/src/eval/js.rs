//! Persistent JavaScript/TypeScript kernel for `Eval`, preferring Bun with Node.js >= 20 fallback.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noruma_llm::context::Ctx;
use noruma_llm::types::ContentBlock;
use noruma_permission::pipeline::{Context as PermissionContext, Decision};
use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::Mutex;
use xxhash_rust::xxh64::xxh64;

use super::js_rewrite::{JsEnvMode, preprocess_js, rewrite_js_cell};
use super::{
    INTERRUPT_GRACE, MAX_STDERR_BYTES, MAX_TIMEOUT, eval_command, lock, run_cmd, working_dir,
};
use crate::error::Result;
use crate::helpers::capture;
use crate::input::decode;
use crate::process;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::sys::{self, OsSys};
use crate::tool::{Spec, Tool, ToolContext, ToolResult, build, error_result, run_fn};

const DRIVER_MJS: &str = include_str!("driver.mjs");
const JS_MARKER: &str = ".noruma-eval-js";

static TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

/// Detected JavaScript/TypeScript runtime kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsRuntimeKind {
    Bun,
    Node,
}

/// Resolved JS runtime executable and kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsRuntime {
    pub path: PathBuf,
    pub kind: JsRuntimeKind,
}

/// Configuration for the persistent JavaScript/TypeScript `Eval` kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalJsOptions {
    /// Explicit runtime binary (`bun` or `node`); empty auto-detects `bun` then `node`.
    pub runtime: String,
    /// Managed package environment directory; empty uses `<cache_dir>/noruma/eval-js/environments/<hash>`.
    pub env_dir: PathBuf,
    /// Initial package-install scope (`Managed` or `Project`).
    pub environment: JsEnvMode,
    /// Packages preinstalled into the managed environment (`--ignore-scripts`).
    pub packages: Vec<String>,
    /// Per-call timeout when the call sets none.
    pub default_timeout: Duration,
}

impl Default for EvalJsOptions {
    fn default() -> Self {
        Self {
            runtime: String::new(),
            env_dir: PathBuf::new(),
            environment: JsEnvMode::Managed,
            packages: Vec::new(),
            default_timeout: Duration::from_secs(30),
        }
    }
}

pub(crate) struct JsKernel {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    stderr: Arc<std::sync::Mutex<Vec<u8>>>,
    live_pid: Arc<AtomicU32>,
    runtime: JsRuntime,
    proto_token: String,
    package_root: PathBuf,
    env_mode: JsEnvMode,
    next_id: u64,
}

impl JsKernel {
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

impl Drop for JsKernel {
    fn drop(&mut self) {
        self.live_pid.store(0, Ordering::Release);
        if let Some(pid) = self.child.id() {
            process::tree_kill(pid);
        }
    }
}

/// Lifecycle handle for the persistent JS/TS kernel.
#[derive(Clone)]
pub struct EvalJsHandle {
    pub(crate) kernel: Arc<Mutex<Option<JsKernel>>>,
    pub(crate) live_pid: Arc<AtomicU32>,
    pub(crate) env_mode: Arc<std::sync::Mutex<JsEnvMode>>,
    /// Command prefix the worker and package installs are started through (see `EvalOptions::launcher`).
    pub(crate) launcher: Arc<[String]>,
}

impl EvalJsHandle {
    pub(crate) fn new(initial_mode: JsEnvMode, launcher: &[String]) -> Self {
        Self {
            kernel: Arc::new(Mutex::new(None)),
            live_pid: Arc::new(AtomicU32::new(0)),
            env_mode: Arc::new(std::sync::Mutex::new(initial_mode)),
            launcher: launcher.into(),
        }
    }

    /// Terminates any running JS/TS worker process group immediately. Safe to call repeatedly.
    pub fn shutdown(&self) {
        let pid = self.live_pid.swap(0, Ordering::AcqRel);
        if pid != 0 {
            process::tree_kill(pid);
        }
        if let Ok(mut g) = self.kernel.try_lock() {
            *g = None;
        }
    }
}

/// Builds a standalone `EvalJs` tool (for hosts that want JS separate from Python `Eval`).
#[must_use]
pub fn eval_js_tool(opts: EvalJsOptions) -> Tool {
    eval_js_tool_with_handle(opts).0
}

/// Builds a standalone `EvalJs` tool together with its [`EvalJsHandle`].
#[must_use]
pub fn eval_js_tool_with_handle(opts: EvalJsOptions) -> (Tool, EvalJsHandle) {
    let handle = EvalJsHandle::new(opts.environment, &[]);
    let h_run = handle.clone();
    let opts_perm = opts.clone();
    let tool = build(Spec {
        name: "EvalJs".into(),
        description: "Run JavaScript/TypeScript in a persistent worker (Bun preferred, Node >= 20 fallback; state survives across calls). Top-level await and ES imports work. The last expression's value is returned. `%bun add <pkgs>` installs npm packages into an isolated environment (--ignore-scripts); `%load <path>` runs a local script; `%environment managed|project` selects package scope; lines starting with `!` run shell commands; `displayImage(buf, mimeType)` attaches an image.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("code", prop("string", "JavaScript or TypeScript code to run.")),
                    (
                        "timeout",
                        prop("integer", "Seconds before the cell is interrupted (max 600)."),
                    ),
                    (
                        "reset",
                        prop("boolean", "Restart the JS worker first, dropping all state."),
                    ),
                ])),
            ),
            ("required", any_strings(&["code"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: Some(Arc::new(
            move |_: &Ctx, _: &RawValue, _: &PermissionContext| -> Decision {
                let rt = detect_runtime(&opts_perm)
                    .map_or_else(|| "bun/node".to_owned(), |r| r.path.display().to_string());
                Decision::ask(format!("run JavaScript/TypeScript code with {rt}"))
            },
        )),
        run: run_fn(move |ctx, input, tc| {
            let h = h_run.clone();
            let opts = opts.clone();
            Box::pin(async move {
                let r#in: JsEvalIn = decode(input)?;
                run_js_eval(&opts, &h, &r#in.code, r#in.timeout, r#in.reset, ctx, tc).await
            })
        }),
        raw_input: false,
    });
    (tool, handle)
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct JsEvalIn {
    code: String,
    timeout: i64,
    reset: bool,
}

fn classify_runtime(path: &Path) -> JsRuntimeKind {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("bun") {
        JsRuntimeKind::Bun
    } else {
        JsRuntimeKind::Node
    }
}

/// Detects the configured or installed JS runtime (`bun` preferred over `node`).
#[must_use]
pub fn detect_runtime(opts: &EvalJsOptions) -> Option<JsRuntime> {
    if !opts.runtime.is_empty() {
        let p = PathBuf::from(&opts.runtime);
        let resolved = if p.is_absolute() || opts.runtime.contains('/') {
            p
        } else {
            sys::look_path(&OsSys, &opts.runtime).ok()?
        };
        return Some(JsRuntime {
            kind: classify_runtime(&resolved),
            path: resolved,
        });
    }
    if let Ok(bun) = sys::look_path(&OsSys, "bun") {
        return Some(JsRuntime {
            path: bun,
            kind: JsRuntimeKind::Bun,
        });
    }
    if let Ok(node) = sys::look_path(&OsSys, "node") {
        return Some(JsRuntime {
            path: node,
            kind: JsRuntimeKind::Node,
        });
    }
    None
}

fn resolve_runtime(opts: &EvalJsOptions) -> std::result::Result<JsRuntime, String> {
    detect_runtime(opts)
        .ok_or_else(|| "Eval (js) needs bun (https://bun.sh) or node (>= 20) on PATH".to_owned())
}

fn cache_base_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("noruma")
        .join("eval-js")
}

fn ensure_driver_script() -> std::result::Result<PathBuf, String> {
    let dir = cache_base_dir();
    sys::mkdir_all(&dir, 0o755).map_err(|e| sys::path_error("mkdir", &dir, &e))?;
    let hash = xxh64(DRIVER_MJS.as_bytes(), 0x4e4f_5255_4d41_4a53);
    let path = dir.join(format!("driver-{hash:016x}.mjs"));
    if !path.exists() {
        let tmp = dir.join(format!(
            "driver-{hash:016x}.{}.{}.tmp",
            std::process::id(),
            TOKEN_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&tmp, DRIVER_MJS).map_err(|e| sys::path_error("write", &tmp, &e))?;
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            if !path.exists() {
                std::fs::write(&path, DRIVER_MJS)
                    .map_err(|e| sys::path_error("write", &path, &e))?;
            }
        }
    }
    Ok(path)
}

fn package_root_for(opts: &EvalJsOptions, mode: JsEnvMode, cwd: &Path) -> PathBuf {
    if mode == JsEnvMode::Project {
        return std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    }
    if !opts.env_dir.as_os_str().is_empty() {
        return sys::clean(&opts.env_dir);
    }
    let canonical = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let key = xxh64(canonical.to_string_lossy().as_bytes(), 0);
    cache_base_dir()
        .join("environments")
        .join(format!("{key:016x}"))
}

async fn ensure_managed_env(
    ctx: &Ctx,
    opts: &EvalJsOptions,
    launcher: &[String],
    runtime: &JsRuntime,
    mode: JsEnvMode,
    cwd: &Path,
) -> std::result::Result<PathBuf, String> {
    let root = package_root_for(opts, mode, cwd);
    if mode == JsEnvMode::Project {
        return Ok(root);
    }
    let want = opts.packages.join("\n");
    let pkg_json = root.join("package.json");
    let marker = root.join(JS_MARKER);
    let ready = pkg_json.exists()
        && (opts.packages.is_empty() || std::fs::read_to_string(&marker).is_ok_and(|m| m == want));
    if ready {
        return Ok(root);
    }
    if let Some(parent) = root.parent() {
        sys::mkdir_all(parent, 0o755).map_err(|e| sys::path_error("mkdir", parent, &e))?;
    }
    let mut lock_os = root.clone().into_os_string();
    lock_os.push(".lock");
    let _guard = lock(ctx, PathBuf::from(lock_os)).await?;

    sys::mkdir_all(&root, 0o755).map_err(|e| sys::path_error("mkdir", &root, &e))?;
    if !pkg_json.exists() {
        std::fs::write(&pkg_json, "{\n  \"dependencies\": {}\n}\n")
            .map_err(|e| sys::path_error("write", &pkg_json, &e))?;
    }
    if !opts.packages.is_empty() && !std::fs::read_to_string(&marker).is_ok_and(|m| m == want) {
        install_packages(ctx, launcher, runtime, &root, &opts.packages).await?;
        std::fs::write(&marker, &want).map_err(|e| sys::path_error("write", &marker, &e))?;
    }
    Ok(root)
}

async fn install_packages(
    ctx: &Ctx,
    launcher: &[String],
    runtime: &JsRuntime,
    env_root: &Path,
    packages: &[String],
) -> std::result::Result<String, String> {
    if packages.is_empty() {
        return Ok(String::new());
    }
    sys::mkdir_all(env_root, 0o755).map_err(|e| sys::path_error("mkdir", env_root, &e))?;
    let pkg_json = env_root.join("package.json");
    if !pkg_json.exists() {
        std::fs::write(&pkg_json, "{\n  \"dependencies\": {}\n}\n")
            .map_err(|e| sys::path_error("write", &pkg_json, &e))?;
    }
    if runtime.kind == JsRuntimeKind::Bun {
        let mut cmd = eval_command(launcher, &runtime.path);
        cmd.env("BUN_BE_BUN", "1")
            .args(["add", "--cwd"])
            .arg(env_root)
            .arg("--ignore-scripts")
            .args(packages);
        run_cmd(ctx, &mut cmd).await
    } else if let Ok(bun) = sys::look_path(&OsSys, "bun") {
        let mut cmd = eval_command(launcher, bun);
        cmd.env("BUN_BE_BUN", "1")
            .args(["add", "--cwd"])
            .arg(env_root)
            .arg("--ignore-scripts")
            .args(packages);
        run_cmd(ctx, &mut cmd).await
    } else if let Ok(npm) = sys::look_path(&OsSys, "npm") {
        let mut cmd = eval_command(launcher, npm);
        cmd.args([
            "install",
            "--no-audit",
            "--no-fund",
            "--ignore-scripts",
            "--prefix",
        ])
        .arg(env_root)
        .args(packages);
        run_cmd(ctx, &mut cmd).await
    } else {
        Err("cannot install JS packages: neither bun nor npm found on PATH".to_owned())
    }
}

fn fresh_proto_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = u64::from(std::process::id());
    let mut seed = [0u8; 32];
    seed[..16].copy_from_slice(&nanos.to_le_bytes());
    seed[16..24].copy_from_slice(&seq.to_le_bytes());
    seed[24..32].copy_from_slice(&pid.to_le_bytes());
    let a = xxh64(&seed, 0x1111_2222_3333_4444);
    let b = xxh64(&seed, 0x9999_aaaa_bbbb_cccc);
    format!("__NORUMA_JS_PROTO_{a:016x}{b:016x}__:")
}

async fn spawn_js(
    launcher: &[String],
    runtime: JsRuntime,
    package_root: PathBuf,
    env_mode: JsEnvMode,
    live_pid: Arc<AtomicU32>,
    tc: Option<&ToolContext>,
) -> std::result::Result<JsKernel, String> {
    let driver = ensure_driver_script()?;
    let proto_token = fresh_proto_token();
    let mut cmd = eval_command(launcher, &runtime.path);
    if runtime.kind == JsRuntimeKind::Bun {
        cmd.env("BUN_BE_BUN", "1").arg("run");
    }
    cmd.arg(&driver)
        .current_dir(working_dir(tc))
        .env("NORUMA_EVAL_PROTO_TOKEN", &proto_token)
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
        .map_err(|e| format!("cannot start {}: {e}", runtime.path.display()))?;
    live_pid.store(child.id().unwrap_or(0), Ordering::Release);
    let (Some(stdin), Some(stdout), Some(mut stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        return Err("JS worker pipes unavailable".to_owned());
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
    Ok(JsKernel {
        child,
        stdin,
        stdout: BufReader::new(stdout).lines(),
        stderr: buf,
        live_pid,
        runtime,
        proto_token,
        package_root,
        env_mode,
        next_id: 0,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct JsImage {
    data: String,
    media_type: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct JsReply {
    id: u64,
    stdout: String,
    stderr: String,
    value: Option<String>,
    error: Option<String>,
    images: Vec<JsImage>,
}

enum JsOutcome {
    Reply(JsReply, String),
    Died(String),
}

async fn read_js_reply(k: &mut JsKernel, id: u64) -> JsOutcome {
    let mut stray_stdout = String::new();
    loop {
        match k.stdout.next_line().await {
            Ok(Some(line)) => {
                if let Some(payload) = line.strip_prefix(&k.proto_token)
                    && let Ok(r) = serde_json::from_str::<JsReply>(payload)
                    && r.id == id
                {
                    return JsOutcome::Reply(r, stray_stdout);
                }
                stray_stdout.push_str(&line);
                stray_stdout.push('\n');
            }
            _ => {
                let _ = k.child.wait().await;
                return JsOutcome::Died(k.take_stderr());
            }
        }
    }
}

fn interrupt_js(k: &JsKernel) {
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

/// Executes a single JS/TS cell against the persistent worker managed by `handle`.
pub(crate) async fn run_js_eval(
    opts: &EvalJsOptions,
    handle: &EvalJsHandle,
    raw_code: &str,
    timeout_secs: i64,
    reset: bool,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    if let Some(e) = ctx.err() {
        return Ok(error_result(format!("Eval canceled: {e}")));
    }
    let timeout = if timeout_secs > 0 {
        Duration::from_secs(u64::try_from(timeout_secs).unwrap_or(600)).min(MAX_TIMEOUT)
    } else {
        opts.default_timeout
    };
    let launcher: &[String] = &handle.launcher;
    let wd = working_dir(tc);
    let prep = match preprocess_js(raw_code, &wd) {
        Ok(p) => p,
        Err(e) => return Ok(error_result(e)),
    };

    let mut guard = tokio::select! {
        g = handle.kernel.lock() => g,
        () = ctx.done() => {
            return Ok(error_result(format!(
                "Eval canceled: {}",
                ctx.err()
                    .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
            )));
        }
    };

    if let Some(new_mode) = prep.environment {
        let mut mode_g = handle
            .env_mode
            .lock()
            .expect("no code panics holding env_mode lock");
        let changed = *mode_g != new_mode;
        *mode_g = new_mode;
        drop(mode_g);
        if changed {
            *guard = None;
        }
        let label = match new_mode {
            JsEnvMode::Managed => "managed",
            JsEnvMode::Project => "project",
        };
        return Ok(ToolResult {
            content: vec![ContentBlock::text(format!(
                "JS package environment set to {label} ({}).",
                package_root_for(opts, new_mode, &wd).display()
            ))],
            ..ToolResult::default()
        });
    }

    let current_mode = *handle
        .env_mode
        .lock()
        .expect("no code panics holding env_mode lock");

    let mut out = String::new();
    let runtime = match resolve_runtime(opts) {
        Ok(r) => r,
        Err(e) => return Ok(error_result(e)),
    };

    let pkg_root = match ensure_managed_env(ctx, opts, launcher, &runtime, current_mode, &wd).await
    {
        Ok(r) => r,
        Err(e) => return Ok(error_result(format!("Eval (js): {e}"))),
    };

    let mut restarted_for_pkgs = false;
    if !prep.packages.is_empty() {
        let mut lock_os = pkg_root.clone().into_os_string();
        lock_os.push(".install.lock");
        if let Some(parent) = pkg_root.parent() {
            let _ = sys::mkdir_all(parent, 0o755);
        }
        let _install_lock = match lock(ctx, PathBuf::from(lock_os)).await {
            Ok(g) => g,
            Err(e) => return Ok(error_result(format!("Eval (js): {e}"))),
        };
        match install_packages(ctx, launcher, &runtime, &pkg_root, &prep.packages).await {
            Ok(txt) => {
                if !txt.trim().is_empty() {
                    out.push_str(&txt);
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
            }
            Err(e) => {
                return Ok(error_result(format!(
                    "{out}%bun add {} failed: {e}",
                    prep.packages.join(" ")
                )));
            }
        }
        if guard.is_some() && !reset {
            *guard = None;
            restarted_for_pkgs = true;
            out.push_str("[JS worker restarted for new packages; globals cleared]\n");
        }
    }

    if prep.code.trim().is_empty() {
        if reset {
            *guard = None;
        }
        if out.is_empty() && !prep.packages.is_empty() {
            let _ = writeln!(out, "Installed JS packages: {}", prep.packages.join(", "));
        }
        return Ok(ToolResult {
            content: vec![ContentBlock::text(capture(tc, &out))],
            ..ToolResult::default()
        });
    }

    if reset || restarted_for_pkgs {
        *guard = None;
    }
    if guard
        .as_ref()
        .is_some_and(|k| k.package_root != pkg_root || k.env_mode != current_mode)
    {
        *guard = None;
    }
    if guard.is_none() {
        match spawn_js(
            launcher,
            runtime.clone(),
            pkg_root.clone(),
            current_mode,
            Arc::clone(&handle.live_pid),
            tc,
        )
        .await
        {
            Ok(k) => *guard = Some(k),
            Err(e) => return Ok(error_result(format!("Eval (js): {e}"))),
        }
    }
    let Some(k) = guard.as_mut() else {
        return Ok(error_result("Eval (js): worker unavailable"));
    };

    let use_ts = k.runtime.kind == JsRuntimeKind::Bun
        || prep
            .loaded_file
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e, "ts" | "tsx" | "mts"));
    let wrapped = rewrite_js_cell(&prep.code, true);

    k.next_id += 1;
    let id = k.next_id;
    let mut req = json!({
        "id": id,
        "code": wrapped,
        "ts": use_ts,
        "cwd": wd.display().to_string(),
        "packageRoot": k.package_root.display().to_string(),
    })
    .to_string();
    req.push('\n');
    if let Err(e) = k.stdin.write_all(req.as_bytes()).await {
        let stderr = k.take_stderr();
        *guard = None;
        return Ok(error_result(format!(
            "Eval (js): worker exited ({e}); restarting on the next call\n{stderr}"
        )));
    }

    enum WaitResult {
        Done(JsOutcome),
        TimedOut,
        Canceled,
    }
    let wait = tokio::select! {
        o = read_js_reply(k, id) => WaitResult::Done(o),
        () = tokio::time::sleep(timeout) => WaitResult::TimedOut,
        () = ctx.done() => WaitResult::Canceled,
    };
    let outcome = match wait {
        WaitResult::Done(o) => o,
        WaitResult::Canceled => {
            interrupt_js(k);
            let _ = k.child.start_kill();
            *guard = None;
            return Ok(error_result(format!(
                "Eval canceled: {}",
                ctx.err()
                    .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
            )));
        }
        WaitResult::TimedOut => {
            interrupt_js(k);
            let grace = tokio::select! {
                o = read_js_reply(k, id) => Some(o),
                () = tokio::time::sleep(INTERRUPT_GRACE) => None,
                () = ctx.done() => {
                    let _ = k.child.start_kill();
                    *guard = None;
                    return Ok(error_result(format!(
                        "Eval canceled: {}",
                        ctx.err()
                            .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
                    )));
                }
            };
            match grace {
                Some(JsOutcome::Reply(mut r, stray)) => {
                    if r.error.is_none() || r.error.as_deref() == Some("Interrupted") {
                        r.error = Some(format!("Eval (js) timed out after {}s", timeout.as_secs()));
                    }
                    JsOutcome::Reply(r, stray)
                }
                Some(JsOutcome::Died(_)) | None => {
                    let _ = k.child.start_kill();
                    *guard = None;
                    return Ok(error_result(format!(
                        "Eval (js) timed out after {}s; worker restarted, state lost",
                        timeout.as_secs()
                    )));
                }
            }
        }
    };
    let (reply, stray_stdout) = match outcome {
        JsOutcome::Reply(r, stray) => (r, stray),
        JsOutcome::Died(stderr) => {
            *guard = None;
            return Ok(error_result(format!(
                "Eval (js): worker exited unexpectedly; restarting on the next call\n{stderr}"
            )));
        }
    };

    out.push_str(&stray_stdout);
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
    if let Some(err) = reply.error {
        return Ok(error_result(body(out, &err)));
    }
    let mut content = vec![ContentBlock::text(body(out, ""))];
    for img in reply.images {
        if !img.data.is_empty() {
            content.push(ContentBlock::image(json!({
                "type": "base64",
                "media_type": if img.media_type.is_empty() { "image/png" } else { &img.media_type },
                "data": img.data,
            })));
        }
    }
    Ok(ToolResult {
        content,
        ..ToolResult::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::test_support::{TestDir, call};

    fn js_opts() -> Option<EvalJsOptions> {
        let rt = detect_runtime(&EvalJsOptions::default())?;
        Some(EvalJsOptions {
            runtime: rt.path.display().to_string(),
            env_dir: std::env::temp_dir()
                .join(format!("noruma-eval-js-test-{}", std::process::id())),
            ..EvalJsOptions::default()
        })
    }

    #[tokio::test]
    async fn js_kernel_state_ts_await_console_image_errors_and_reset() {
        let Some(opts) = js_opts() else {
            eprintln!("skip: neither bun nor node found");
            return;
        };
        let is_bun = detect_runtime(&opts).is_some_and(|r| r.kind == JsRuntimeKind::Bun);
        let d = TestDir::new("eval-js");
        let (tool, handle) = eval_js_tool_with_handle(opts);

        // 1. Persistent const + redeclaration + expression return
        let out = call(&tool, &d, json!({"code": "const x = 41;"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "");

        let out = call(&tool, &d, json!({"code": "x + 1"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "→ 42");

        let out = call(&tool, &d, json!({"code": "const x = 100; x"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "→ 100");

        // 2. Top-level await + destructuring persistence
        let out = call(
            &tool,
            &d,
            json!({"code": "const { a, b } = await Promise.resolve({ a: 3, b: 4 }); a + b"}),
        )
        .await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "→ 7");
        let out = call(&tool, &d, json!({"code": "a * b"})).await;
        assert_eq!(out.flatten(), "→ 12");

        // 3. TypeScript support on Bun
        if is_bun {
            let out = call(
                &tool,
                &d,
                json!({"code": "const add = (p: number, q: number): number => p + q;\nadd(10, 20)"}),
            )
            .await;
            assert!(!out.is_error, "{out:?}");
            assert_eq!(out.flatten(), "→ 30");
        }

        // 4. console.log + shell `!` + displayImage
        let out = call(&tool, &d, json!({"code": "console.log('hello');"})).await;
        assert_eq!(out.flatten(), "hello\n");

        let out = call(&tool, &d, json!({"code": "!echo js_shell"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "js_shell\n");

        let out = call(
            &tool,
            &d,
            json!({"code": "displayImage(new Uint8Array([137, 80, 78, 71]), 'image/png'); 'ok'"}),
        )
        .await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.content.len(), 2);
        assert!(matches!(out.content[1], ContentBlock::Image { .. }));

        // 5. Runtime error surfaces cleanly without killing state
        let out = call(&tool, &d, json!({"code": "throw new Error('boom')"})).await;
        assert!(out.is_error);
        assert!(out.flatten().contains("boom"), "{}", out.flatten());
        let out = call(&tool, &d, json!({"code": "x"})).await;
        assert_eq!(out.flatten(), "→ 100");

        // 6. Reset clears globals
        let out = call(&tool, &d, json!({"code": "typeof x", "reset": true})).await;
        assert_eq!(out.flatten(), "→ 'undefined'");

        handle.shutdown();
    }

    #[tokio::test]
    async fn js_timeout_kills_and_recovers() {
        let Some(opts) = js_opts() else { return };
        let d = TestDir::new("eval-js-timeout");
        let (tool, handle) = eval_js_tool_with_handle(opts);
        // Warm up the worker so `timeout: 1` measures loop interruption rather than cold startup.
        let warm = call(&tool, &d, json!({"code": "const before = 1; before"})).await;
        assert!(!warm.is_error, "{warm:?}");
        assert_eq!(warm.flatten(), "→ 1");

        let out = call(&tool, &d, json!({"code": "while (true) {}", "timeout": 1})).await;
        assert!(out.is_error);
        assert!(out.flatten().contains("timed out"), "{}", out.flatten());
        let out = call(&tool, &d, json!({"code": "2 + 2"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "→ 4");
        handle.shutdown();
    }

    #[tokio::test]
    async fn js_node_fallback_works_when_node_present() {
        let Ok(node) = sys::look_path(&OsSys, "node") else {
            eprintln!("skip: node not found");
            return;
        };
        let opts = EvalJsOptions {
            runtime: node.display().to_string(),
            env_dir: std::env::temp_dir()
                .join(format!("noruma-eval-node-test-{}", std::process::id())),
            ..EvalJsOptions::default()
        };
        let d = TestDir::new("eval-node");
        let (tool, handle) = eval_js_tool_with_handle(opts);
        let out = call(
            &tool,
            &d,
            json!({"code": "const n = 20; console.log('hi'); n + 22"}),
        )
        .await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "hi\n→ 42");
        let out = call(&tool, &d, json!({"code": "n"})).await;
        assert_eq!(out.flatten(), "→ 20");
        handle.shutdown();
    }
}
