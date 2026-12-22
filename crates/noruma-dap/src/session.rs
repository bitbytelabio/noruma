//! Debug sessions: lifecycle, breakpoints, stepping, inspection, and IDA symbol coordination.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::mem::DropGuard;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use noruma_llm::context::Ctx;
use noruma_tool::sys::{OsSys, Sys as _};
use noruma_tool::tool::{Tool, ToolContext};
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tokio::task::JoinError;
use tokio::time::{Instant, sleep_until, timeout};

use crate::adapters::{self, AdapterSpec, AttachParams, ResolvedAdapter};
use crate::client::{self, Client, EventFn, OutputBuffer, lock};
use crate::error::{DapError, Result};
use crate::ida;
use crate::symbols::{
    SymbolMap, SymbolStore, describe_runtime, first_hex, fmt_slide, parse_num, runtime_of,
};
use crate::tool::{DebugIn, READ_ACTIONS, debug_tool};

const SHORT: Duration = Duration::from_secs(5);
const PREMATURE_STOP: Duration = Duration::from_secs(1);

/// Configuration for the `Debug` tool.
#[derive(Clone, Debug, Default)]
pub struct DebugOptions {
    /// Adapter overrides merged over built-ins and `dap.json` files (per field).
    pub adapters: BTreeMap<String, AdapterSpec>,
    /// Command prefix every adapter and `runInTerminal` process starts through, e.g. a
    /// privilege-drop shim; empty = direct. A session with a sandbox needs one that confines the
    /// adapters alike: without it `Debug` refuses to run.
    pub launcher: Vec<String>,
    /// Skip every `dap.json`: built-ins and `adapters` only.
    pub ignore_config_files: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Status {
    #[default]
    Launching,
    Configuring,
    Running,
    Stopped,
    Terminated,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Status::Launching => "launching",
            Status::Configuring => "configuring",
            Status::Running => "running",
            Status::Stopped => "stopped",
            Status::Terminated => "terminated",
        }
    }
}

#[derive(Clone, Debug, Default)]
struct StopInfo {
    thread_id: Option<i64>,
    reason: String,
    description: String,
    text: String,
}

#[derive(Clone, Debug, Default)]
struct FrameInfo {
    id: i64,
    name: String,
    path: Option<String>,
    line: i64,
    column: i64,
    ip: Option<String>,
}

/// Adapter-reported state of one breakpoint.
#[derive(Clone, Debug, Default)]
struct BpState {
    verified: bool,
    message: Option<String>,
}

#[derive(Clone, Debug)]
struct SourceBp {
    line: i64,
    condition: Option<String>,
    st: BpState,
}

#[derive(Clone, Debug)]
struct FnBp {
    name: String,
    condition: Option<String>,
    st: BpState,
}

#[derive(Clone, Debug)]
struct InsnBp {
    reference: String,
    offset: Option<i64>,
    condition: Option<String>,
    hit_condition: Option<String>,
    label: Option<String>,
    st: BpState,
}

#[derive(Clone, Debug)]
struct DataBp {
    data_id: String,
    access_type: Option<String>,
    condition: Option<String>,
    hit_condition: Option<String>,
    st: BpState,
}

#[derive(Debug, Default)]
struct State {
    status: Status,
    initialized_seen: bool,
    configuration_done_sent: bool,
    stop_gen: u64,
    stop: Option<StopInfo>,
    frame: Option<FrameInfo>,
    exit_code: Option<i64>,
    threads_cache: Vec<(i64, String)>,
    source: BTreeMap<PathBuf, Vec<SourceBp>>,
    function: Vec<FnBp>,
    instruction: Vec<InsnBp>,
    data: Vec<DataBp>,
    slides: HashMap<String, i128>,
}

/// State the event callback writes and actions wait on.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Notify,
}

fn vstr<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

fn vint(v: &Value, k: &str) -> Option<i64> {
    v.get(k).and_then(Value::as_i64)
}

/// `threadId` of an event; lldb-dap reports `0` before an attached process's threads are known.
fn thread_id(body: &Value) -> Option<i64> {
    vint(body, "threadId").filter(|t| *t > 0)
}

fn nonempty(s: Option<&str>) -> Option<&str> {
    s.filter(|s| !s.is_empty())
}

impl Shared {
    fn on_event(&self, event: &str, body: &Value) {
        {
            let mut st = lock(&self.state);
            match event {
                "initialized" => {
                    st.initialized_seen = true;
                    if st.status == Status::Launching {
                        st.status = Status::Configuring;
                    }
                }
                "stopped" => {
                    st.status = Status::Stopped;
                    st.stop = Some(StopInfo {
                        thread_id: thread_id(body),
                        reason: vstr(body, "reason").to_owned(),
                        description: vstr(body, "description").to_owned(),
                        text: vstr(body, "text").to_owned(),
                    });
                    st.frame = None;
                    st.stop_gen += 1;
                }
                "continued" => {
                    st.status = Status::Running;
                    st.stop = Some(StopInfo {
                        thread_id: thread_id(body),
                        ..StopInfo::default()
                    });
                    st.frame = None;
                }
                "exited" => {
                    st.exit_code = vint(body, "exitCode");
                    st.status = Status::Terminated;
                    st.stop_gen += 1;
                }
                "terminated" | "_closed" => {
                    st.status = Status::Terminated;
                    st.stop_gen += 1;
                }
                _ => return,
            }
        }
        self.changed.notify_waiters();
    }

    /// Waits until `pred` holds, `deadline` passes, or `ctx` cancels; returns whether `pred` held.
    async fn wait_until(
        &self,
        ctx: &Ctx,
        deadline: Instant,
        pred: impl Fn(&State) -> bool,
    ) -> bool {
        loop {
            let mut n = pin!(self.changed.notified());
            n.as_mut().enable();
            if pred(&lock(&self.state)) {
                return true;
            }
            tokio::select! {
                biased;
                () = ctx.done() => return false,
                () = n => {}
                () = sleep_until(deadline) => return pred(&lock(&self.state)),
            }
        }
    }

    /// Waits for a stop or termination newer than generation `after`. A stop already superseded
    /// by a `continued` event (a stale stop processed late) does not count.
    async fn wait_gen(&self, ctx: &Ctx, after: u64, limit: Duration) -> bool {
        self.wait_until(ctx, Instant::now() + limit, |s| {
            s.stop_gen > after && matches!(s.status, Status::Stopped | Status::Terminated)
        })
        .await
    }
}

/// One adapter connection and its debuggee.
pub(crate) struct DebugSession {
    id: String,
    adapter_id: String,
    program: Option<PathBuf>,
    cwd: PathBuf,
    client: Arc<Client>,
    capabilities: Value,
    shared: Arc<Shared>,
}

impl DebugSession {
    fn st(&self) -> MutexGuard<'_, State> {
        lock(&self.shared.state)
    }

    fn status(&self) -> Status {
        self.st().status
    }

    fn cap(&self, name: &str) -> bool {
        self.capabilities.get(name).and_then(Value::as_bool) == Some(true)
    }

    fn mark_terminated(&self) {
        self.st().status = Status::Terminated;
        self.shared.changed.notify_waiters();
    }

    fn mark_configured(&self) {
        let mut st = self.st();
        st.configuration_done_sent = true;
        if matches!(st.status, Status::Launching | Status::Configuring) {
            st.status = Status::Running;
        }
    }

    fn alive(&self) -> bool {
        self.client.is_closed().is_none() && self.status() != Status::Terminated
    }
}

#[cfg(test)]
type Connector = Box<dyn FnMut() -> (client::Reader, client::Writer) + Send>;

/// Owns the single debug session of an agent session and the loaded IDA symbol maps.
pub struct DebugManager {
    opts: DebugOptions,
    working_dir: PathBuf,
    next_id: AtomicU64,
    session: tokio::sync::Mutex<Option<Arc<DebugSession>>>,
    live_client: Mutex<Option<Arc<Client>>>,
    symbols: Mutex<SymbolStore>,
    #[cfg(test)]
    connector: Mutex<Option<Connector>>,
}

fn absolutize(base: &Path, p: &str) -> PathBuf {
    let p = Path::new(p);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

fn joined(r: std::result::Result<Result<Value>, JoinError>) -> Result<Value> {
    r.unwrap_or_else(|e| Err(DapError::Transport(format!("request task failed: {e}"))))
}

fn spawn_env(tc: Option<&ToolContext>) -> Vec<(String, String)> {
    let mut env = OsSys.environ();
    for e in tc.map(|t| t.env.as_slice()).unwrap_or_default() {
        if let Some((k, v)) = e.split_once('=') {
            env.push((k.to_owned(), v.to_owned()));
        }
    }
    let fixed = [
        ("PAGER", "cat"),
        ("TERM", "dumb"),
        ("NO_COLOR", "1"),
        ("PYTHONUNBUFFERED", "1"),
        ("CI", "true"),
        ("AGENT", "1"),
        ("GIT_TERMINAL_PROMPT", "0"),
        ("EDITOR", "true"),
    ];
    env.extend(
        fixed
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
    );
    env
}

fn launch_error(cmd: &str, e: DapError) -> DapError {
    let msg = e.to_string();
    // `python3 -m debugpy.adapter` reports `No module named 'debugpy'`.
    if msg.contains("No module named") && msg.contains("debugpy") {
        DapError::Adapter(
            "adapter 'debugpy' is not available: install with 'pip install debugpy'".into(),
        )
    } else {
        DapError::command(cmd, e)
    }
}

fn frame_info(f: &Value) -> FrameInfo {
    FrameInfo {
        id: vint(f, "id").unwrap_or(0),
        name: vstr(f, "name").to_owned(),
        path: f
            .pointer("/source/path")
            .and_then(Value::as_str)
            .map(str::to_owned),
        line: vint(f, "line").unwrap_or(0),
        column: vint(f, "column").unwrap_or(0),
        ip: f
            .get("instructionPointerReference")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn line_col(path: &str, line: i64, col: i64) -> String {
    if col > 0 {
        format!("{path}:{line}:{col}")
    } else {
        format!("{path}:{line}")
    }
}

fn bp_status(st: &BpState) -> &'static str {
    if st.verified { "verified" } else { "pending" }
}

fn bp_tail(condition: Option<&str>, hit: Option<&str>, st: &BpState) -> String {
    let mut s = String::new();
    if let Some(c) = nonempty(condition) {
        let _ = write!(s, " if {c}");
    }
    if let Some(h) = nonempty(hit) {
        let _ = write!(s, " after {h}");
    }
    if let Some(m) = nonempty(st.message.as_deref()) {
        let _ = write!(s, " ({m})");
    }
    s
}

/// Copies `verified`/`message` from a set*Breakpoints response, by index.
fn merge_states<'a>(states: impl Iterator<Item = &'a mut BpState>, body: &Value) {
    let empty = Vec::new();
    let resp = body
        .get("breakpoints")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    for (st, r) in states.zip(resp) {
        st.verified = r.get("verified").and_then(Value::as_bool) == Some(true);
        st.message = r.get("message").and_then(Value::as_str).map(str::to_owned);
    }
}

fn opt_insert(m: &mut Map<String, Value>, k: &str, v: Option<Value>) {
    if let Some(v) = v {
        m.insert(k.to_owned(), v);
    }
}

fn opt_str(v: Option<&str>) -> Option<Value> {
    nonempty(v).map(|s| Value::String(s.to_owned()))
}

impl DebugManager {
    /// Creates a manager; an empty `working_dir` means the process cwd at use time.
    pub fn new(opts: DebugOptions, working_dir: impl AsRef<Path>) -> Arc<DebugManager> {
        Arc::new(DebugManager {
            opts,
            working_dir: working_dir.as_ref().to_path_buf(),
            next_id: AtomicU64::new(0),
            session: tokio::sync::Mutex::new(None),
            live_client: Mutex::new(None),
            symbols: Mutex::new(SymbolStore::default()),
            #[cfg(test)]
            connector: Mutex::new(None),
        })
    }

    /// The `Debug` tool bound to this manager.
    pub fn tool(self: &Arc<Self>) -> Tool {
        debug_tool(Arc::clone(self))
    }

    /// Kills the live adapter without waiting.
    pub fn shutdown(&self) {
        if let Some(c) = lock(&self.live_client).take() {
            c.kill();
        }
    }

    /// ` via <id>: <command> <args>[ (configured in <sources>)]` for a launch/attach approval
    /// prompt, so a project `dap.json` cannot hide which command runs.
    pub(crate) fn adapter_note(&self, working_dir: &str, p: &DebugIn) -> String {
        let base = if working_dir.is_empty() {
            self.base_dir(None)
        } else {
            PathBuf::from(working_dir)
        };
        let cwd = nonempty(p.cwd.as_deref()).map_or_else(|| base.clone(), |c| absolutize(&base, c));
        let loaded = adapters::load(&cwd, &self.opts.adapters, !self.opts.ignore_config_files);
        let explicit = p.adapter.as_deref();
        let selected = if p.action == "attach" {
            adapters::select_attach(&loaded.adapters, explicit, &cwd)
        } else {
            let Some(prog) = nonempty(p.program.as_deref()) else {
                return String::new();
            };
            adapters::select_launch(&loaded.adapters, explicit, &absolutize(&cwd, prog), &cwd)
        };
        let Ok(a) = selected else {
            return String::new();
        };
        let mut note = format!(" via {}: {}", a.id, a.path.display());
        for arg in &a.spec.args {
            let _ = write!(note, " {arg}");
        }
        if let Some(src) = loaded.sources.get(&a.id) {
            let _ = write!(note, " (configured in {})", src.join(", "));
        }
        note
    }

    fn base_dir(&self, tc: Option<&ToolContext>) -> PathBuf {
        if let Some(wd) = tc
            .and_then(|t| t.working_dir.as_deref())
            .filter(|w| !w.as_os_str().is_empty())
        {
            return wd.to_path_buf();
        }
        if !self.working_dir.as_os_str().is_empty() {
            return self.working_dir.clone();
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    pub(crate) async fn call(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        p: DebugIn,
    ) -> Result<String> {
        if self.opts.launcher.is_empty() && noruma_tool::sandbox::sandboxed(tc) {
            return Err(DapError::Unsupported(
                "debug adapters run outside this session's sandbox; the host must set a launcher that confines them".to_owned(),
            ));
        }
        let limit = Duration::from_secs(p.timeout.unwrap_or(30).clamp(5, 300).unsigned_abs());
        if p.action == "ida_setup" {
            let path = ida::install()?;
            return Ok(ida::setup_text(
                &path,
                &ida::dap_dir(&noruma_llm::credentials::noruma_home()),
            ));
        }
        let mut slot = tokio::select! {
            biased;
            () = ctx.done() => return Err(DapError::Canceled),
            guard = self.session.lock() => guard,
        };
        if let Some(s) = slot.as_ref()
            && s.client.is_closed().is_some()
            && s.status() != Status::Terminated
        {
            s.mark_terminated();
        }
        match p.action.as_str() {
            "launch" | "attach" => self.start(&mut slot, ctx, tc, &p, limit).await,
            "terminate" => Ok(self.terminate(slot.clone(), ctx, limit).await),
            "sessions" => Ok(self.sessions(slot.as_deref(), ctx, limit).await),
            "load_symbols" => self.load_symbols(slot.as_deref(), ctx, tc, &p, limit).await,
            "rebase" => self.rebase(slot.as_deref(), ctx, &p, limit).await,
            "output" => slot
                .as_ref()
                .map(|s| s.client.output().snapshot())
                .ok_or(DapError::NoSession),
            _ => {
                let s = slot.clone().ok_or(DapError::NoSession)?;
                self.act(&s, ctx, &p, limit).await
            }
        }
    }

    async fn connect(
        &self,
        a: &ResolvedAdapter,
        cwd: &Path,
        env: Vec<(String, String)>,
        on_event: EventFn,
        output: Arc<OutputBuffer>,
    ) -> Result<Arc<Client>> {
        #[cfg(test)]
        {
            let streams = lock(&self.connector).as_mut().map(|c| c());
            if let Some((r, w)) = streams {
                return Ok(Client::from_streams(
                    r,
                    w,
                    None,
                    on_event,
                    output,
                    client::SpawnCfg {
                        env,
                        cwd: cwd.to_path_buf(),
                        launcher: Vec::new(),
                    },
                ));
            }
        }
        client::spawn(a, cwd, env, &self.opts.launcher, on_event, output).await
    }

    async fn start(
        &self,
        slot: &mut Option<Arc<DebugSession>>,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        if let Some(s) = slot.as_ref()
            && s.status() != Status::Terminated
        {
            return Err(DapError::InvalidInput(format!(
                "Debug session {} is still active. Terminate it before launching another.",
                s.id
            )));
        }
        let attach = p.action == "attach";
        let base = self.base_dir(tc);
        let cwd = nonempty(p.cwd.as_deref()).map_or_else(|| base.clone(), |c| absolutize(&base, c));
        let program = nonempty(p.program.as_deref()).map(|x| absolutize(&cwd, x));
        let adapters::Loaded {
            adapters: table,
            warnings,
            ..
        } = adapters::load(&cwd, &self.opts.adapters, !self.opts.ignore_config_files);
        let warned = |e: DapError| {
            if warnings.is_empty() {
                return e;
            }
            let mut out = e.to_string();
            for w in &warnings {
                let _ = write!(out, "\nWarning: {w}");
            }
            DapError::Message(out)
        };
        let (adapter, arguments) = if attach {
            let port = p
                .port
                .map(|v| {
                    u16::try_from(v)
                        .map_err(|_| DapError::InvalidInput(format!("invalid port {v}")))
                })
                .transpose()?;
            if p.pid.is_none() && port.is_none() && nonempty(p.adapter.as_deref()).is_none() {
                return Err(DapError::InvalidInput("attach requires pid or port".into()));
            }
            let a = adapters::select_attach(&table, p.adapter.as_deref(), &cwd).map_err(warned)?;
            let params = AttachParams {
                pid: p.pid,
                host: p.host.clone().unwrap_or_default(),
                port,
                program: program.clone(),
                cwd: cwd.clone(),
            };
            let args = adapters::attach_arguments(&a, &params);
            (a, args)
        } else {
            let prog = program
                .as_deref()
                .ok_or_else(|| DapError::InvalidInput("launch requires program".into()))?;
            let a = adapters::select_launch(&table, p.adapter.as_deref(), prog, &cwd)
                .map_err(warned)?;
            let args = adapters::launch_arguments(&a, prog, &cwd, p.args.as_deref());
            (a, args)
        };
        if let Some(old) = slot.take() {
            old.client.kill();
        }
        let shared = Arc::new(Shared::default());
        let sh = Arc::clone(&shared);
        let on_event: EventFn = Arc::new(move |e, b| sh.on_event(e, b));
        let output = Arc::new(OutputBuffer::default());
        let client = tokio::select! {
            biased;
            () = ctx.done() => return Err(warned(DapError::Canceled)),
            res = self.connect(&adapter, &cwd, spawn_env(tc), on_event, output) => {
                res.map_err(warned)?
            }
        };
        *lock(&self.live_client) = Some(Arc::clone(&client));
        let start_guard = DropGuard::new(Arc::clone(&client), |c| {
            c.kill();
            let mut g = lock(&self.live_client);
            if g.as_ref().is_some_and(|live| Arc::ptr_eq(live, &c)) {
                *g = None;
            }
        });
        let cmd = p.action.as_str();
        let init = json!({
            "clientID": "noruma", "clientName": "noruma", "adapterID": adapter.id, "locale": "en-US",
            "linesStartAt1": true, "columnsStartAt1": true, "pathFormat": "path",
            "supportsRunInTerminalRequest": true, "supportsStartDebuggingRequest": false,
            "supportsMemoryReferences": true, "supportsVariableType": true, "supportsInvalidatedEvent": true,
        });
        let capabilities = match client.request(ctx, "initialize", init, limit).await {
            Ok(c) => c,
            Err(e) => return Err(warned(launch_error("initialize", e))),
        };
        let sess = Arc::new(DebugSession {
            id: format!("debug-{}", self.next_id.fetch_add(1, Ordering::SeqCst) + 1),
            adapter_id: adapter.id.clone(),
            program,
            cwd,
            client: Arc::clone(&client),
            capabilities,
            shared,
        });
        let gen0 = sess.st().stop_gen;
        client.allow_run_in_terminal(true);
        let mut handle = client.send_no_wait(ctx.clone(), cmd, arguments, limit);
        let mut early: Option<Result<Value>> = None;
        let mut config_err = None;
        if sess.cap("supportsConfigurationDoneRequest") {
            let deadline = Instant::now() + limit;
            loop {
                let mut n = pin!(sess.shared.changed.notified());
                n.as_mut().enable();
                {
                    let st = sess.st();
                    if st.initialized_seen || st.status == Status::Terminated {
                        break;
                    }
                }
                tokio::select! {
                    biased;
                    () = ctx.done() => break,
                    () = n => {}
                    r = &mut handle, if early.is_none() => {
                        let r = joined(r);
                        let failed = r.is_err();
                        early = Some(r);
                        if failed {
                            break;
                        }
                    }
                    () = sleep_until(deadline) => break,
                }
            }
            if ctx.err().is_some() {
                handle.abort();
                client.allow_run_in_terminal(false);
                return Err(warned(DapError::Canceled));
            }
            let ready = {
                let st = sess.st();
                st.initialized_seen && st.status != Status::Terminated
            };
            if ready && !matches!(early, Some(Err(_))) {
                match client
                    .request(ctx, "configurationDone", json!({}), limit)
                    .await
                {
                    Ok(_) => sess.mark_configured(),
                    Err(e) => config_err = Some(e),
                }
            }
        } else {
            sess.mark_configured();
        }
        let launched = match (early, &config_err) {
            (Some(r), _) => r,
            (None, Some(_)) => match timeout(Duration::from_millis(50), &mut handle).await {
                Ok(r) => joined(r),
                Err(_) => {
                    handle.abort();
                    Ok(Value::Null)
                }
            },
            (None, None) => tokio::select! {
                biased;
                () = ctx.done() => {
                    handle.abort();
                    Err(DapError::Canceled)
                }
                r = &mut handle => joined(r),
            },
        };
        client.allow_run_in_terminal(false);
        let err = match (launched, config_err) {
            (Err(e1), Some(e2)) => Some(DapError::Message(format!(
                "DAP {cmd} failed: {e1}\nDAP configurationDone also failed: {e2}"
            ))),
            (Err(e1), None) => Some(launch_error(cmd, e1)),
            (Ok(_), Some(e2)) => Some(DapError::command("configurationDone", e2)),
            (Ok(_), None) => None,
        };
        if let Some(e) = err {
            return Err(warned(e));
        }
        let _ = DropGuard::dismiss(start_guard);
        *slot = Some(Arc::clone(&sess));
        // A stop with an empty stack (lldb-dap attaching over gdb-remote) is premature; give the
        // real one a moment.
        let mut seen = gen0;
        let mut wait = limit.min(SHORT);
        while sess.shared.wait_gen(ctx, seen, wait).await && sess.status() == Status::Stopped {
            seen = sess.st().stop_gen;
            self.capture_frame(&sess, ctx).await;
            if sess.st().frame.is_some() || wait == PREMATURE_STOP {
                break;
            }
            wait = PREMATURE_STOP;
        }
        self.warm_slides(Some(&sess), ctx, limit.min(SHORT)).await;
        let mut out = String::new();
        for w in &warnings {
            let _ = writeln!(out, "Warning: {w}");
        }
        out.push_str(&self.snapshot(&sess));
        Ok(out)
    }

    async fn ensure_config(&self, s: &DebugSession, ctx: &Ctx, limit: Duration) -> Result<()> {
        if s.st().configuration_done_sent {
            return Ok(());
        }
        if !s.cap("supportsConfigurationDoneRequest") {
            s.mark_configured();
            return Ok(());
        }
        let seen = s
            .shared
            .wait_until(ctx, Instant::now() + limit, |st| {
                st.initialized_seen || st.status == Status::Terminated
            })
            .await;
        if !seen && ctx.err().is_some() {
            return Err(DapError::Canceled);
        }
        if !seen || s.status() == Status::Terminated {
            return Ok(());
        }
        s.client
            .request(ctx, "configurationDone", json!({}), limit)
            .await
            .map_err(|e| DapError::command("configurationDone", e))?;
        s.mark_configured();
        Ok(())
    }

    async fn thread_id(&self, s: &DebugSession, ctx: &Ctx, limit: Duration) -> Result<i64> {
        let known = {
            let st = s.st();
            st.stop
                .as_ref()
                .and_then(|x| x.thread_id)
                .or_else(|| st.threads_cache.first().map(|t| t.0))
        };
        if let Some(t) = known {
            return Ok(t);
        }
        self.refresh_threads(s, ctx, limit)
            .await?
            .first()
            .map(|t| t.0)
            .ok_or_else(|| DapError::Message("Debugger reported no threads.".into()))
    }

    async fn refresh_threads(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
    ) -> Result<Vec<(i64, String)>> {
        let body = s
            .client
            .request(ctx, "threads", json!({}), limit)
            .await
            .map_err(|e| DapError::command("threads", e))?;
        let threads: Vec<(i64, String)> = body
            .get("threads")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|t| Some((vint(t, "id")?, vstr(t, "name").to_owned())))
                    .collect()
            })
            .unwrap_or_default();
        s.st().threads_cache.clone_from(&threads);
        Ok(threads)
    }

    async fn capture_frame(&self, s: &DebugSession, ctx: &Ctx) {
        let Ok(tid) = self.thread_id(s, ctx, SHORT).await else {
            return;
        };
        let args = json!({"threadId": tid, "levels": 1});
        let Ok(body) = s.client.request(ctx, "stackTrace", args, SHORT).await else {
            return;
        };
        if let Some(f) = body.pointer("/stackFrames/0") {
            s.st().frame = Some(frame_info(f));
        }
    }

    // ---------------------------------------------------------------- symbols

    /// Slide (`runtime - static`) of the map `key`.
    async fn slide(
        &self,
        s: Option<&DebugSession>,
        ctx: &Ctx,
        limit: Duration,
        key: &str,
    ) -> Result<i128> {
        let (module, imagebase, base) = {
            let store = lock(&self.symbols);
            let m = store.maps.get(key).ok_or_else(|| {
                DapError::Symbol(format!("no symbol map loaded for module '{key}'"))
            })?;
            (m.module.clone(), m.imagebase, m.base_override)
        };
        if let Some(b) = base {
            return Ok(i128::from(b) - i128::from(imagebase));
        }
        let s = s.filter(|s| s.alive()).ok_or(DapError::NoActiveSession)?;
        if let Some(sl) = s.st().slides.get(key) {
            return Ok(*sl);
        }
        if !s.cap("supportsModulesRequest") {
            return Err(DapError::Unsupported(format!(
                "cannot determine runtime base for module '{module}': adapter does not support modules"
            )));
        }
        let body = s
            .client
            .request(ctx, "modules", json!({}), limit)
            .await
            .map_err(|e| DapError::command("modules", e))?;
        let empty = Vec::new();
        let mods = body
            .get("modules")
            .and_then(Value::as_array)
            .unwrap_or(&empty);
        let matches = |m: &Value| {
            let base_name = Path::new(vstr(m, "path"))
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase());
            vstr(m, "name").eq_ignore_ascii_case(&module) || base_name.as_deref() == Some(key)
        };
        let Some(found) = mods.iter().find(|m| matches(m)) else {
            let names: Vec<&str> = mods.iter().take(10).map(|m| vstr(m, "name")).collect();
            return Err(DapError::Symbol(format!(
                "module '{module}' not among loaded modules ({})",
                names.join(", ")
            )));
        };
        let runtime = found
            .get("addressRange")
            .and_then(Value::as_str)
            .and_then(first_hex)
            .ok_or_else(|| {
                DapError::Symbol(format!("module '{module}' reports no addressRange"))
            })?;
        let sl = i128::from(runtime) - i128::from(imagebase);
        s.st().slides.insert(key.to_owned(), sl);
        Ok(sl)
    }

    async fn warm_slides(&self, s: Option<&DebugSession>, ctx: &Ctx, limit: Duration) {
        let keys: Vec<String> = lock(&self.symbols).maps.keys().cloned().collect();
        for k in keys {
            let _ = self.slide(s, ctx, limit, &k).await;
        }
    }

    /// Resolves `ida:` references to runtime addresses; other text passes through.
    async fn resolve_ref(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        text: &str,
    ) -> Result<(String, Option<String>)> {
        let parsed = lock(&self.symbols).parse_ref(text)?;
        let Some(r) = parsed else {
            return Ok((text.to_owned(), None));
        };
        let sl = self.slide(Some(s), ctx, limit, &r.module).await?;
        Ok((runtime_of(r.address, sl)?, Some(text.trim().to_owned())))
    }

    fn slides(&self, s: Option<&DebugSession>) -> HashMap<String, i128> {
        s.map(|s| s.st().slides.clone()).unwrap_or_default()
    }

    fn describe(&self, slides: &HashMap<String, i128>, addr: &str) -> Option<String> {
        let a = first_hex(addr).or_else(|| parse_num(addr))?;
        describe_runtime(&lock(&self.symbols), slides, a)
    }

    fn label(&self, slides: &HashMap<String, i128>, addr: &str) -> Option<String> {
        let a = first_hex(addr).or_else(|| parse_num(addr))?;
        lock(&self.symbols).locate(slides, a).map(|l| l.label)
    }

    async fn load_symbols(
        &self,
        s: Option<&DebugSession>,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let raw = nonempty(p.path.as_deref())
            .ok_or_else(|| DapError::InvalidInput("load_symbols requires path".into()))?;
        let base_dir = s.map_or_else(|| self.base_dir(tc), |s| s.cwd.clone());
        let path = absolutize(&base_dir, raw);
        if !path.is_file() {
            return Err(DapError::InvalidInput(format!(
                "{}: not a regular file",
                path.display()
            )));
        }
        let text = fs::read_to_string(&path).map_err(|source| DapError::PathIo {
            path: path.clone(),
            source,
        })?;
        let mut map = SymbolMap::parse(&text, p.module.as_deref())
            .map_err(|e| DapError::Symbol(format!("{}: {e}", path.display())))?;
        if let Some(b) = nonempty(p.base.as_deref()) {
            map.base_override = Some(
                parse_num(b)
                    .ok_or_else(|| DapError::InvalidInput(format!("invalid base '{b}'")))?,
            );
        }
        let head = format!(
            "Loaded {} functions, {} names for module '{}' (imagebase 0x{:x}).",
            map.functions.len(),
            map.name_count,
            map.module,
            map.imagebase
        );
        let imagebase = map.imagebase;
        let key = lock(&self.symbols).insert(map);
        if let Some(s) = s {
            s.st().slides.remove(&key);
        }
        let tail = match self.slide(s, ctx, limit, &key).await {
            Ok(sl) => match runtime_of(imagebase, sl) {
                Ok(rt) => format!("Runtime base: {rt} (slide {})", fmt_slide(sl)),
                Err(e) => format!("Runtime base: unresolved ({e}); pass base to load_symbols"),
            },
            Err(DapError::NoActiveSession) => "Runtime base: unresolved (no active session)".into(),
            Err(e) => format!("Runtime base: unresolved ({e}); pass base to load_symbols"),
        };
        Ok(format!("{head}\n{tail}"))
    }

    async fn rebase(
        &self,
        s: Option<&DebugSession>,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let addr = nonempty(p.address.as_deref())
            .ok_or_else(|| DapError::InvalidInput("rebase requires address".into()))?
            .trim();
        let parsed = lock(&self.symbols).parse_ref(addr)?;
        if let Some(r) = parsed {
            let sl = self.slide(s, ctx, limit, &r.module).await?;
            let module = lock(&self.symbols).maps[&r.module].module.clone();
            return Ok(format!(
                "Static: 0x{:x} ({addr})\nRuntime: {}\nModule: {module} (slide {})",
                r.address,
                runtime_of(r.address, sl)?,
                fmt_slide(sl)
            ));
        }
        let rt = parse_num(addr)
            .ok_or_else(|| DapError::InvalidInput(format!("invalid address '{addr}'")))?;
        self.warm_slides(s, ctx, limit).await;
        let slides = self.slides(s);
        let store = lock(&self.symbols);
        let (key, st, sl) = store.to_static(&slides, rt).ok_or_else(|| {
            DapError::Symbol(format!(
                "address 0x{rt:x} is not inside any loaded symbol map"
            ))
        })?;
        let ida = describe_runtime(&store, &slides, rt).unwrap_or_else(|| "(no function)".into());
        Ok(format!(
            "Runtime: 0x{rt:x}\nStatic: 0x{st:x}\nIDA: {ida}\nModule: {} (slide {})",
            store.maps[&key].module,
            fmt_slide(sl)
        ))
    }

    // ---------------------------------------------------------------- formatting

    fn location(&self, s: &DebugSession) -> Option<String> {
        let slides = self.slides(Some(s));
        let f = s.st().frame.clone()?;
        let mut out = f.name.clone();
        let place = match (&f.path, &f.ip) {
            (Some(path), _) => Some(format!("({})", line_col(path, f.line, f.column))),
            (None, Some(ip)) => Some(format!("@ {ip}")),
            _ => None,
        };
        if let Some(pl) = place {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&pl);
        }
        if let Some(l) = f.ip.as_deref().and_then(|ip| self.label(&slides, ip)) {
            let _ = write!(out, " [{l}]");
        }
        (!out.is_empty()).then_some(out)
    }

    fn snapshot(&self, s: &DebugSession) -> String {
        let slides = self.slides(Some(s));
        let ip = s.st().frame.as_ref().and_then(|f| f.ip.clone());
        let ida = ip.and_then(|ip| self.describe(&slides, &ip));
        let st = s.st();
        let mut out = format!(
            "Session {}\nAdapter: {}\nStatus: {}\nCWD: {}",
            s.id,
            s.adapter_id,
            st.status.as_str(),
            s.cwd.display()
        );
        if let Some(p) = &s.program {
            let _ = write!(out, "\nProgram: {}", p.display());
        }
        if st.status == Status::Stopped
            && let Some(stop) = &st.stop
            && !stop.reason.is_empty()
        {
            let _ = write!(out, "\nStop reason: {}", stop.reason);
            let detail = if stop.text.is_empty() {
                &stop.description
            } else {
                &stop.text
            };
            if !detail.is_empty() && *detail != stop.reason {
                let _ = write!(out, " ({detail})");
            }
        }
        if let Some(f) = &st.frame {
            if !f.name.is_empty() {
                let _ = write!(out, "\nFrame: {}", f.name);
            }
            if let Some(ip) = &f.ip {
                let _ = write!(out, "\nInstruction pointer: {ip}");
            }
            if let Some(d) = &ida {
                let _ = write!(out, "\nIDA: {d}");
            }
            if let Some(path) = &f.path {
                let _ = write!(out, "\nLocation: {}", line_col(path, f.line, f.column));
            }
        }
        if st.initialized_seen && !st.configuration_done_sent {
            out.push_str(
                "\nConfiguration: pending configurationDone; set breakpoints, then continue.",
            );
        }
        if let Some(c) = st.exit_code {
            let _ = write!(out, "\nExit code: {c}");
        }
        out
    }

    async fn sessions(&self, s: Option<&DebugSession>, ctx: &Ctx, limit: Duration) -> String {
        self.warm_slides(s, ctx, limit.min(SHORT)).await;
        let mut out = String::new();
        match s {
            None => out.push_str("No debug sessions."),
            Some(s) => {
                let loc = self.location(s);
                let slides = self.slides(Some(s));
                let st = s.st();
                let _ = write!(
                    out,
                    "{}: {}\n  adapter={}\n  cwd={}",
                    s.id,
                    st.status.as_str(),
                    s.adapter_id,
                    s.cwd.display()
                );
                if let Some(p) = &s.program {
                    let _ = write!(out, "\n  program={}", p.display());
                }
                if let Some(l) = loc {
                    let _ = write!(out, "\n  location={l}");
                }
                if let Some(stop) = st
                    .stop
                    .as_ref()
                    .filter(|x| !x.reason.is_empty() && st.status == Status::Stopped)
                {
                    let _ = write!(out, "\n  reason={}", stop.reason);
                }
                if let Some(ip) = st.frame.as_ref().and_then(|f| f.ip.clone()) {
                    let _ = write!(out, "\n  ip={ip}");
                    drop(st);
                    if let Some(d) = self.describe(&slides, &ip) {
                        let _ = write!(out, "\n  ida={d}");
                    }
                }
            }
        }
        let store = lock(&self.symbols);
        if !store.maps.is_empty() {
            out.push_str("\nSymbol maps:");
            for m in store.maps.values() {
                let _ = write!(
                    out,
                    "\n- {} imagebase=0x{:x} functions={}",
                    m.module,
                    m.imagebase,
                    m.functions.len()
                );
                if let Some(b) = m.base_override {
                    let _ = write!(out, " base=0x{b:x}");
                }
            }
        }
        out
    }

    // ---------------------------------------------------------------- lifecycle

    async fn terminate(&self, s: Option<Arc<DebugSession>>, ctx: &Ctx, limit: Duration) -> String {
        let Some(s) = s else {
            return "No debug session to terminate.".into();
        };
        let snap = self.snapshot(&s);
        let short = limit.min(SHORT);
        if s.cap("supportsTerminateRequest") {
            let _ = s.client.request(ctx, "terminate", json!({}), short).await;
        }
        let _ = s
            .client
            .request(ctx, "disconnect", json!({"terminateDebuggee": true}), short)
            .await;
        s.client.kill();
        s.mark_terminated();
        *lock(&self.live_client) = None;
        format!("{snap}\nDebug session terminated.")
    }

    async fn resume(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        command: &str,
        verb: &str,
    ) -> Result<String> {
        self.ensure_config(s, ctx, limit).await?;
        let tid = self.thread_id(s, ctx, limit).await?;
        // Mark running before sending: a fast `stopped` event may beat the response.
        let (gen0, before) = {
            let mut st = s.st();
            let before = (st.status, st.stop.take(), st.frame.take());
            st.status = Status::Running;
            (st.stop_gen, before)
        };
        if let Err(e) = s
            .client
            .request(ctx, command, json!({"threadId": tid}), limit)
            .await
        {
            let mut st = s.st();
            if st.stop_gen == gen0 && st.status == Status::Running {
                (st.status, st.stop, st.frame) = before;
            }
            return Err(DapError::command(command, e));
        }
        let stopped = s.shared.wait_gen(ctx, gen0, limit).await;
        self.after_wait(s, ctx, limit, stopped, |me, s| {
            let loc = me.location(s).unwrap_or_else(|| "unknown location".into());
            let mut out = format!("{verb} stopped at {loc}.");
            if let Some(r) = s
                .st()
                .stop
                .as_ref()
                .map(|x| x.reason.clone())
                .filter(|r| !r.is_empty())
            {
                let _ = write!(out, "\nStop reason: {r}");
            }
            out
        })
        .await
    }

    async fn after_wait(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        stopped: bool,
        on_stop: impl FnOnce(&Self, &DebugSession) -> String,
    ) -> Result<String> {
        match s.status() {
            Status::Stopped if stopped => {
                self.capture_frame(s, ctx).await;
                self.warm_slides(Some(s), ctx, limit.min(SHORT)).await;
                Ok(on_stop(self, s))
            }
            Status::Terminated => Ok(match s.st().exit_code {
                Some(c) => format!("Program terminated with exit code {c}."),
                None => "Program terminated.".into(),
            }),
            _ if ctx.err().is_some() => Err(DapError::Canceled),
            _ => Ok(format!(
                "Program is still running after {}s. Use pause to interrupt and inspect state.",
                limit.as_secs()
            )),
        }
    }

    async fn pause(&self, s: &DebugSession, ctx: &Ctx, limit: Duration) -> Result<String> {
        self.ensure_config(s, ctx, limit).await?;
        if s.status() == Status::Stopped {
            self.warm_slides(Some(s), ctx, limit.min(SHORT)).await;
            return Ok(format!("{}\nProgram paused.", self.snapshot(s)));
        }
        let tid = self.thread_id(s, ctx, limit).await?;
        let gen0 = s.st().stop_gen;
        match s
            .client
            .request(ctx, "pause", json!({"threadId": tid}), limit)
            .await
        {
            Ok(_) => {}
            Err(e) if e.to_string().contains("notStopped") => {
                return Err(DapError::Message(
                    "The debug adapter refused to pause (notStopped): the target is still running."
                        .into(),
                ));
            }
            Err(e) => return Err(DapError::command("pause", e)),
        }
        let stopped = s.shared.wait_gen(ctx, gen0, limit).await;
        self.after_wait(s, ctx, limit, stopped, |me, s| {
            format!("{}\nProgram paused.", me.snapshot(s))
        })
        .await
    }

    // ---------------------------------------------------------------- breakpoints

    async fn sync_source(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        path: &Path,
        mut next: Vec<SourceBp>,
    ) -> Result<String> {
        let bps: Vec<Value> = next
            .iter()
            .map(|b| {
                let mut m = Map::new();
                m.insert("line".into(), json!(b.line));
                opt_insert(&mut m, "condition", opt_str(b.condition.as_deref()));
                Value::Object(m)
            })
            .collect();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let args =
            json!({"source": {"path": path.to_string_lossy(), "name": name}, "breakpoints": bps});
        let body = s
            .client
            .request(ctx, "setBreakpoints", args, limit)
            .await
            .map_err(|e| DapError::command("setBreakpoints", e))?;
        merge_states(next.iter_mut().map(|b| &mut b.st), &body);
        let mut st = s.st();
        if next.is_empty() {
            st.source.remove(path);
        } else {
            st.source.insert(path.to_path_buf(), next);
        }
        let mut out = format!("Breakpoints for {}:", path.display());
        match st.source.get(path) {
            None => out.push_str("\n(none)"),
            Some(v) => {
                for b in v {
                    let _ = write!(
                        out,
                        "\n- line {}: {}{}",
                        b.line,
                        bp_status(&b.st),
                        bp_tail(b.condition.as_deref(), None, &b.st)
                    );
                }
            }
        }
        Ok(out)
    }

    async fn sync_functions(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        mut next: Vec<FnBp>,
    ) -> Result<String> {
        let bps: Vec<Value> = next
            .iter()
            .map(|b| {
                let mut m = Map::new();
                m.insert("name".into(), json!(b.name));
                opt_insert(&mut m, "condition", opt_str(b.condition.as_deref()));
                Value::Object(m)
            })
            .collect();
        let body = s
            .client
            .request(
                ctx,
                "setFunctionBreakpoints",
                json!({"breakpoints": bps}),
                limit,
            )
            .await
            .map_err(|e| DapError::command("setFunctionBreakpoints", e))?;
        merge_states(next.iter_mut().map(|b| &mut b.st), &body);
        let mut st = s.st();
        st.function = next;
        let mut out = "Function breakpoints:".to_owned();
        if st.function.is_empty() {
            out.push_str("\n(none)");
        }
        for b in &st.function {
            let _ = write!(
                out,
                "\n- {}: {}{}",
                b.name,
                bp_status(&b.st),
                bp_tail(b.condition.as_deref(), None, &b.st)
            );
        }
        Ok(out)
    }

    async fn sync_instructions(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        mut next: Vec<InsnBp>,
    ) -> Result<String> {
        let bps: Vec<Value> = next
            .iter()
            .map(|b| {
                let mut m = Map::new();
                m.insert("instructionReference".into(), json!(b.reference));
                opt_insert(&mut m, "offset", b.offset.map(|o| json!(o)));
                opt_insert(&mut m, "condition", opt_str(b.condition.as_deref()));
                opt_insert(&mut m, "hitCondition", opt_str(b.hit_condition.as_deref()));
                Value::Object(m)
            })
            .collect();
        let body = s
            .client
            .request(
                ctx,
                "setInstructionBreakpoints",
                json!({"breakpoints": bps}),
                limit,
            )
            .await
            .map_err(|e| DapError::command("setInstructionBreakpoints", e))?;
        merge_states(next.iter_mut().map(|b| &mut b.st), &body);
        let mut st = s.st();
        st.instruction = next;
        let mut out = "Instruction breakpoints:".to_owned();
        if st.instruction.is_empty() {
            out.push_str("\n(none)");
        }
        for b in &st.instruction {
            let off = b
                .offset
                .map(|o| {
                    if o < 0 {
                        format!("{o}")
                    } else {
                        format!("+{o}")
                    }
                })
                .unwrap_or_default();
            let label = b
                .label
                .as_deref()
                .map(|l| format!(" ({l})"))
                .unwrap_or_default();
            let tail = bp_tail(b.condition.as_deref(), b.hit_condition.as_deref(), &b.st);
            let _ = write!(
                out,
                "\n- {}{off}{label}: {}{tail}",
                b.reference,
                bp_status(&b.st)
            );
        }
        Ok(out)
    }

    async fn sync_data(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        limit: Duration,
        mut next: Vec<DataBp>,
    ) -> Result<String> {
        let bps: Vec<Value> = next
            .iter()
            .map(|b| {
                let mut m = Map::new();
                m.insert("dataId".into(), json!(b.data_id));
                opt_insert(&mut m, "accessType", opt_str(b.access_type.as_deref()));
                opt_insert(&mut m, "condition", opt_str(b.condition.as_deref()));
                opt_insert(&mut m, "hitCondition", opt_str(b.hit_condition.as_deref()));
                Value::Object(m)
            })
            .collect();
        let body = s
            .client
            .request(
                ctx,
                "setDataBreakpoints",
                json!({"breakpoints": bps}),
                limit,
            )
            .await
            .map_err(|e| DapError::command("setDataBreakpoints", e))?;
        merge_states(next.iter_mut().map(|b| &mut b.st), &body);
        let mut st = s.st();
        st.data = next;
        let mut out = "Data breakpoints:".to_owned();
        if st.data.is_empty() {
            out.push_str("\n(none)");
        }
        for b in &st.data {
            let access = nonempty(b.access_type.as_deref())
                .map(|a| format!(" ({a})"))
                .unwrap_or_default();
            let tail = bp_tail(b.condition.as_deref(), b.hit_condition.as_deref(), &b.st);
            let _ = write!(out, "\n- {}: {}{access}{tail}", b.data_id, bp_status(&b.st));
        }
        Ok(out)
    }

    async fn breakpoint(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
        set: bool,
    ) -> Result<String> {
        let verb = if set {
            "set_breakpoint"
        } else {
            "remove_breakpoint"
        };
        if let (Some(file), Some(line)) = (nonempty(p.file.as_deref()), p.line) {
            let path = absolutize(&s.cwd, file);
            let mut next = s.st().source.get(&path).cloned().unwrap_or_default();
            next.retain(|b| b.line != line);
            if set {
                next.push(SourceBp {
                    line,
                    condition: p.condition.clone(),
                    st: BpState::default(),
                });
            }
            next.sort_by_key(|b| b.line);
            for b in &mut next {
                b.st = BpState::default();
            }
            return self.sync_source(s, ctx, limit, &path, next).await;
        }
        if let Some(name) = nonempty(p.function.as_deref()) {
            let mut next = s.st().function.clone();
            next.retain(|b| b.name != name);
            if set {
                next.push(FnBp {
                    name: name.to_owned(),
                    condition: p.condition.clone(),
                    st: BpState::default(),
                });
            }
            next.sort_by(|a, b| a.name.cmp(&b.name));
            for b in &mut next {
                b.st = BpState::default();
            }
            return self.sync_functions(s, ctx, limit, next).await;
        }
        Err(DapError::InvalidInput(format!(
            "{verb} requires file+line or function"
        )))
    }

    async fn instruction_breakpoint(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
        set: bool,
    ) -> Result<String> {
        if !s.cap("supportsInstructionBreakpoints") {
            return Err(DapError::Unsupported(
                "Current adapter does not support instruction breakpoints".into(),
            ));
        }
        let raw = nonempty(p.instruction_reference.as_deref()).ok_or_else(|| {
            DapError::InvalidInput(format!("{} requires instruction_reference", p.action))
        })?;
        let (reference, label) = self.resolve_ref(s, ctx, limit, raw).await?;
        let mut next = s.st().instruction.clone();
        if set {
            next.retain(|b| !(b.reference == reference && b.offset == p.offset));
            next.push(InsnBp {
                reference,
                offset: p.offset,
                condition: p.condition.clone(),
                hit_condition: p.hit_condition.clone(),
                label,
                st: BpState::default(),
            });
        } else {
            next.retain(|b| {
                !(b.reference == reference && (p.offset.is_none() || b.offset == p.offset))
            });
        }
        next.sort_by(|a, b| {
            let key = |x: &InsnBp| (first_hex(&x.reference), x.reference.clone(), x.offset);
            key(a).cmp(&key(b))
        });
        for b in &mut next {
            b.st = BpState::default();
        }
        self.sync_instructions(s, ctx, limit, next).await
    }

    async fn data_breakpoint(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
        set: bool,
    ) -> Result<String> {
        if !s.cap("supportsDataBreakpoints") {
            return Err(DapError::Unsupported(
                "Current adapter does not support data breakpoints".into(),
            ));
        }
        let id = nonempty(p.data_id.as_deref())
            .ok_or_else(|| DapError::InvalidInput(format!("{} requires data_id", p.action)))?;
        let mut next = s.st().data.clone();
        next.retain(|b| b.data_id != id);
        if set {
            next.push(DataBp {
                data_id: id.to_owned(),
                access_type: p.access_type.clone(),
                condition: p.condition.clone(),
                hit_condition: p.hit_condition.clone(),
                st: BpState::default(),
            });
        }
        next.sort_by(|a, b| a.data_id.cmp(&b.data_id));
        for b in &mut next {
            b.st = BpState::default();
        }
        self.sync_data(s, ctx, limit, next).await
    }

    // ---------------------------------------------------------------- inspection

    fn frame_id(s: &DebugSession, p: &DebugIn) -> Option<i64> {
        p.frame_id.or_else(|| s.st().frame.as_ref().map(|f| f.id))
    }

    async fn request(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        command: &str,
        args: Value,
        limit: Duration,
    ) -> Result<Value> {
        s.client
            .request(ctx, command, args, limit)
            .await
            .map_err(|e| DapError::command(command, e))
    }

    async fn act(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        match p.action.as_str() {
            "set_breakpoint" => return self.breakpoint(s, ctx, p, limit, true).await,
            "remove_breakpoint" => return self.breakpoint(s, ctx, p, limit, false).await,
            "set_instruction_breakpoint" => {
                return self.instruction_breakpoint(s, ctx, p, limit, true).await;
            }
            "remove_instruction_breakpoint" => {
                return self.instruction_breakpoint(s, ctx, p, limit, false).await;
            }
            "set_data_breakpoint" => return self.data_breakpoint(s, ctx, p, limit, true).await,
            "remove_data_breakpoint" => return self.data_breakpoint(s, ctx, p, limit, false).await,
            _ => {}
        }
        // Reads must not send configurationDone: that would run the target past breakpoints
        // the user has yet to set.
        if !READ_ACTIONS.contains(&p.action.as_str()) {
            self.ensure_config(s, ctx, limit).await?;
        }
        match p.action.as_str() {
            "continue" => self.resume(s, ctx, limit, "continue", "Continue").await,
            "step_over" => self.resume(s, ctx, limit, "next", "Step over").await,
            "step_in" => self.resume(s, ctx, limit, "stepIn", "Step in").await,
            "step_out" => self.resume(s, ctx, limit, "stepOut", "Step out").await,
            "pause" => self.pause(s, ctx, limit).await,
            "data_breakpoint_info" => self.data_breakpoint_info(s, ctx, p, limit).await,
            "evaluate" => self.evaluate(s, ctx, p, limit).await,
            "stack_trace" => self.stack_trace(s, ctx, p, limit).await,
            "threads" => {
                let threads = self.refresh_threads(s, ctx, limit).await?;
                let mut out = "Threads:".to_owned();
                if threads.is_empty() {
                    out.push_str("\n(none)");
                }
                for (id, name) in threads {
                    let _ = write!(out, "\n- {id}: {name}");
                }
                Ok(out)
            }
            "scopes" => {
                let fid = Self::frame_id(s, p).ok_or_else(|| {
                    DapError::InvalidInput(
                        "No active stack frame. Run stack_trace first or supply frame_id.".into(),
                    )
                })?;
                let body = self
                    .request(s, ctx, "scopes", json!({"frameId": fid}), limit)
                    .await?;
                let mut out = "Scopes:".to_owned();
                for sc in body
                    .get("scopes")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let exp = if sc.get("expensive").and_then(Value::as_bool) == Some(true) {
                        "yes"
                    } else {
                        "no"
                    };
                    let r = vint(sc, "variablesReference").unwrap_or(0);
                    let _ = write!(out, "\n- {}: ref={r}, expensive={exp}", vstr(sc, "name"));
                }
                Ok(out)
            }
            "variables" => {
                let r = p.variable_ref.or(p.scope_id).ok_or_else(|| {
                    DapError::InvalidInput("variables requires variable_ref or scope_id".into())
                })?;
                let body = self
                    .request(s, ctx, "variables", json!({"variablesReference": r}), limit)
                    .await?;
                let mut out = "Variables:".to_owned();
                for v in body
                    .get("variables")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let _ = write!(out, "\n- {} = {}", vstr(v, "name"), vstr(v, "value"));
                    if let Some(t) = nonempty(v.get("type").and_then(Value::as_str)) {
                        let _ = write!(out, " ({t})");
                    }
                    if let Some(r) = vint(v, "variablesReference").filter(|r| *r > 0) {
                        let _ = write!(out, " [ref={r}]");
                    }
                }
                Ok(out)
            }
            "disassemble" => self.disassemble(s, ctx, p, limit).await,
            "read_memory" => self.read_memory(s, ctx, p, limit).await,
            "write_memory" => {
                let raw = nonempty(p.memory_reference.as_deref()).ok_or_else(|| {
                    DapError::InvalidInput("write_memory requires memory_reference".into())
                })?;
                let data = nonempty(p.data.as_deref())
                    .ok_or_else(|| DapError::InvalidInput("write_memory requires data".into()))?;
                let (reference, _) = self.resolve_ref(s, ctx, limit, raw).await?;
                let mut args = Map::new();
                args.insert("memoryReference".into(), json!(reference));
                opt_insert(&mut args, "offset", p.offset.map(|o| json!(o)));
                opt_insert(&mut args, "allowPartial", p.allow_partial.map(Value::Bool));
                args.insert("data".into(), json!(data));
                let body = self
                    .request(s, ctx, "writeMemory", Value::Object(args), limit)
                    .await?;
                let mut out = "Memory write completed.".to_owned();
                if let Some(n) = vint(&body, "bytesWritten") {
                    let _ = write!(out, "\nBytes written: {n}");
                }
                if let Some(o) = vint(&body, "offset") {
                    let _ = write!(out, "\nOffset: {o}");
                }
                Ok(out)
            }
            "modules" => {
                let mut args = Map::new();
                opt_insert(&mut args, "startModule", p.start_module.map(|v| json!(v)));
                opt_insert(&mut args, "moduleCount", p.module_count.map(|v| json!(v)));
                let body = self
                    .request(s, ctx, "modules", Value::Object(args), limit)
                    .await?;
                Ok(modules_table(&body))
            }
            "loaded_sources" => {
                let body = self
                    .request(s, ctx, "loadedSources", json!({}), limit)
                    .await?;
                let mut out = "Loaded sources:".to_owned();
                for src in body
                    .get("sources")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let shown = nonempty(src.get("path").and_then(Value::as_str))
                        .unwrap_or(vstr(src, "name"));
                    let _ = write!(out, "\n- {shown}");
                    if let Some(r) = vint(src, "sourceReference").filter(|r| *r > 0) {
                        let _ = write!(out, " [ref={r}]");
                    }
                }
                Ok(out)
            }
            "custom_request" => {
                let command = nonempty(p.command.as_deref()).ok_or_else(|| {
                    DapError::InvalidInput("custom_request requires command".into())
                })?;
                let args = match nonempty(p.expression.as_deref()) {
                    None => json!({}),
                    Some(e) => match serde_json::from_str::<Value>(e) {
                        Ok(v @ Value::Object(_)) => v,
                        _ => {
                            return Err(DapError::InvalidInput(
                                "custom_request expression must be a JSON object".into(),
                            ));
                        }
                    },
                };
                let body = self.request(s, ctx, command, args, limit).await?;
                let pretty = serde_json::to_string_pretty(&body).unwrap_or_default();
                Ok(format!("{command} response:\n{pretty}"))
            }
            other => Err(DapError::InvalidInput(format!("unknown action '{other}'"))),
        }
    }

    async fn data_breakpoint_info(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let name = nonempty(p.name.as_deref())
            .ok_or_else(|| DapError::InvalidInput("data_breakpoint_info requires name".into()))?;
        let mut args = Map::new();
        args.insert("name".into(), json!(name));
        opt_insert(
            &mut args,
            "variablesReference",
            p.variable_ref.or(p.scope_id).map(|v| json!(v)),
        );
        opt_insert(&mut args, "frameId", p.frame_id.map(|v| json!(v)));
        let body = self
            .request(s, ctx, "dataBreakpointInfo", Value::Object(args), limit)
            .await?;
        let id = body
            .get("dataId")
            .and_then(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .or_else(|| (!v.is_null()).then(|| v.to_string()))
            })
            .unwrap_or_else(|| "(not available)".into());
        let mut out = format!(
            "Data breakpoint info: {}\nData ID: {id}",
            vstr(&body, "description")
        );
        let access: Vec<&str> = body
            .get("accessTypes")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if !access.is_empty() {
            let _ = write!(out, "\nAccess types: {}", access.join(", "));
        }
        if let Some(b) = body.get("canPersist").and_then(Value::as_bool) {
            let _ = write!(out, "\nPersistent: {}", if b { "yes" } else { "no" });
        }
        Ok(out)
    }

    async fn evaluate(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let expr = nonempty(p.expression.as_deref())
            .ok_or_else(|| DapError::InvalidInput("evaluate requires expression".into()))?;
        let mut args = Map::new();
        args.insert("expression".into(), json!(expr));
        args.insert(
            "context".into(),
            json!(nonempty(p.context.as_deref()).unwrap_or("repl")),
        );
        opt_insert(&mut args, "frameId", Self::frame_id(s, p).map(|v| json!(v)));
        let body = self
            .request(s, ctx, "evaluate", Value::Object(args), limit)
            .await?;
        let mut out = format!("Result: {}", vstr(&body, "result"));
        if let Some(t) = nonempty(body.get("type").and_then(Value::as_str)) {
            let _ = write!(out, "\nType: {t}");
        }
        if let Some(r) = vint(&body, "variablesReference").filter(|r| *r > 0) {
            let _ = write!(out, "\nVariables ref: {r}");
        }
        Ok(out)
    }

    async fn stack_trace(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let tid = self.thread_id(s, ctx, limit).await?;
        let mut args = Map::new();
        args.insert("threadId".into(), json!(tid));
        opt_insert(&mut args, "levels", p.levels.map(|v| json!(v)));
        let body = self
            .request(s, ctx, "stackTrace", Value::Object(args), limit)
            .await?;
        self.warm_slides(Some(s), ctx, limit.min(SHORT)).await;
        let slides = self.slides(Some(s));
        let frames = body
            .get("stackFrames")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out = "Stack trace:".to_owned();
        if frames.is_empty() {
            out.push_str("\n(empty)");
        }
        for f in &frames {
            let path =
                nonempty(f.pointer("/source/path").and_then(Value::as_str)).unwrap_or("<unknown>");
            let _ = write!(
                out,
                "\n- #{} {} @ {path}:{}:{}",
                vint(f, "id").unwrap_or(0),
                vstr(f, "name"),
                vint(f, "line").unwrap_or(0),
                vint(f, "column").unwrap_or(0)
            );
            if let Some(d) = f
                .get("instructionPointerReference")
                .and_then(Value::as_str)
                .and_then(|ip| self.describe(&slides, ip))
            {
                let _ = write!(out, " [{d}]");
            }
        }
        Ok(out)
    }

    async fn disassemble(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let count = p.instruction_count.ok_or_else(|| {
            DapError::InvalidInput("disassemble requires instruction_count".into())
        })?;
        let reference = match nonempty(p.memory_reference.as_deref()) {
            Some(r) => self.resolve_ref(s, ctx, limit, r).await?.0,
            None => s
                .st()
                .frame
                .as_ref()
                .and_then(|f| f.ip.clone())
                .ok_or_else(|| {
                    DapError::InvalidInput(
                        "disassemble requires memory_reference (no stop location cached)".into(),
                    )
                })?,
        };
        let mut args = Map::new();
        args.insert("memoryReference".into(), json!(reference));
        opt_insert(&mut args, "offset", p.offset.map(|v| json!(v)));
        opt_insert(
            &mut args,
            "instructionOffset",
            p.instruction_offset.map(|v| json!(v)),
        );
        args.insert("instructionCount".into(), json!(count));
        opt_insert(
            &mut args,
            "resolveSymbols",
            p.resolve_symbols.map(Value::Bool),
        );
        let body = self
            .request(s, ctx, "disassemble", Value::Object(args), limit)
            .await?;
        self.warm_slides(Some(s), ctx, limit.min(SHORT)).await;
        let slides = self.slides(Some(s));
        let insns = body
            .get("instructions")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let aw = insns
            .iter()
            .map(|i| vstr(i, "address").len())
            .max()
            .unwrap_or(0);
        let raw_bw = insns
            .iter()
            .map(|i| vstr(i, "instructionBytes").len())
            .max()
            .unwrap_or(0);
        let bw = raw_bw.max(2);
        let mut out = "Disassembly:".to_owned();
        for i in &insns {
            let addr = vstr(i, "address");
            let mut cols = vec![format!("{addr:<aw$}")];
            if raw_bw > 0 {
                cols.push(format!("{:<bw$}", vstr(i, "instructionBytes")));
            }
            cols.push(vstr(i, "instruction").to_owned());
            if let Some(sym) = nonempty(i.get("symbol").and_then(Value::as_str)) {
                cols.push(format!("[{sym}]"));
            }
            if let Some(l) = self.label(&slides, addr) {
                cols.push(format!("[{l}]"));
            }
            if let Some(path) = nonempty(i.pointer("/location/path").and_then(Value::as_str)) {
                cols.push(format!(
                    "[{}]",
                    line_col(
                        path,
                        vint(i, "line").unwrap_or(0),
                        vint(i, "column").unwrap_or(0)
                    )
                ));
            }
            cols.retain(|c| !c.trim().is_empty());
            let _ = write!(out, "\n{}", cols.join("  ").trim_end());
        }
        Ok(out)
    }

    async fn read_memory(
        &self,
        s: &DebugSession,
        ctx: &Ctx,
        p: &DebugIn,
        limit: Duration,
    ) -> Result<String> {
        let raw = nonempty(p.memory_reference.as_deref()).ok_or_else(|| {
            DapError::InvalidInput("read_memory requires memory_reference".into())
        })?;
        let count = p
            .count
            .ok_or_else(|| DapError::InvalidInput("read_memory requires count".into()))?;
        let (reference, _) = self.resolve_ref(s, ctx, limit, raw).await?;
        let mut args = Map::new();
        args.insert("memoryReference".into(), json!(reference));
        opt_insert(&mut args, "offset", p.offset.map(|v| json!(v)));
        args.insert("count".into(), json!(count));
        let body = self
            .request(s, ctx, "readMemory", Value::Object(args), limit)
            .await?;
        let bytes = STANDARD.decode(vstr(&body, "data"))?;
        Ok(hex_dump(
            nonempty(body.get("address").and_then(Value::as_str)).unwrap_or(&reference),
            &bytes,
            vint(&body, "unreadableBytes"),
        ))
    }
}

fn hex_dump(address: &str, bytes: &[u8], unreadable: Option<i64>) -> String {
    let mut out = format!("Memory at {address}:");
    if bytes.is_empty() {
        out.push_str("\n(no readable bytes)");
    }
    for (i, row) in bytes.chunks(16).enumerate() {
        let label = if i == 0 {
            address.to_owned()
        } else {
            format!("+0x{:x}", i * 16)
        };
        let hex: Vec<String> = row.iter().map(|b| format!("{b:02x}")).collect();
        let ascii: String = row
            .iter()
            .map(|b| {
                if b.is_ascii_graphic() || *b == b' ' {
                    char::from(*b)
                } else {
                    '.'
                }
            })
            .collect();
        let _ = write!(out, "\n{label:<18} {:<47} |{ascii}|", hex.join(" "));
    }
    if let Some(n) = unreadable.filter(|n| *n > 0) {
        let _ = write!(out, "\nUnreadable bytes: {n}");
    }
    out
}

fn modules_table(body: &Value) -> String {
    let mut rows: Vec<[String; 5]> =
        vec![["ID", "Name", "Path", "Symbols", "Range"].map(str::to_owned)];
    for m in body
        .get("modules")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let id = m
            .get("id")
            .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
            .unwrap_or_default();
        rows.push([
            id,
            vstr(m, "name").to_owned(),
            vstr(m, "path").to_owned(),
            vstr(m, "symbolStatus").to_owned(),
            vstr(m, "addressRange").to_owned(),
        ]);
    }
    let widths: Vec<usize> = (0..5)
        .map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0))
        .collect();
    let fmt_row = |r: &[String; 5]| -> String {
        let cells: Vec<String> = r
            .iter()
            .zip(&widths)
            .map(|(c, w)| format!("{c:<w$}"))
            .collect();
        cells.join("  ").trim_end().to_owned()
    };
    let mut out = "Modules:".to_owned();
    let _ = write!(out, "\n{}", fmt_row(&rows[0]));
    let dashes: Vec<String> = widths.iter().map(|w| "-".repeat(*w)).collect();
    let _ = write!(out, "\n{}", dashes.join("  "));
    for r in &rows[1..] {
        let _ = write!(out, "\n{}", fmt_row(r));
    }
    out
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
