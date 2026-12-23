//! Multi-profile browser session manager built on `shardx` + [`CdpClient`] + [`MotionClient`].

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use noruma_llm::context::Ctx;
use noruma_llm::types::ContentBlock;
use noruma_shardx::{BrowserSession, GeoInfo, LaunchOptions, ScreenStrategy, WebRtcMode};
use noruma_tool::tool::{Tool, ToolContext, ToolResult};
use serde::Serialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::cdp::{CdpClient, CdpEvent, EventHook};
use crate::error::{BrowserError, Result};
use crate::motion::MotionClient;
use crate::profiles::{
    ProfileStore, ProfileSummary, normalize_import_cookies, read_cookies_file, write_secret_json,
};
use crate::snapshot::{DEFAULT_SNAPSHOT_MAX_CHARS, build_snapshot};
use crate::tls::{ResolvedTrustedCa, TrustedCaConfig};
use crate::tool::{BrowserIn, browser_tool};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_MAX_LOG_ENTRIES: usize = 500;
const MIN_TIMEOUT_SECS: u64 = 1;
const MAX_TIMEOUT_SECS: u64 = 300;
const DEFAULT_POINTER_ORIGIN: (f64, f64) = (20.0, 20.0);

/// Configuration for [`BrowserManager`] and the `Browser` tool.
#[derive(Clone, Debug)]
pub struct BrowserOptions {
    /// ShardX engine/library cache directory (`None` uses ShardX's shared default cache dir).
    pub cache_dir: Option<PathBuf>,
    /// Persistent profile root directory (`None` uses `$NORUMA_HOME/browser/profiles`).
    pub profiles_dir: Option<PathBuf>,
    /// Default headless setting when `launch` omits `headless` (default: `true`).
    pub headless: bool,
    /// Optional default proxy URL applied when `launch` omits `proxy`.
    pub default_proxy: Option<String>,
    /// Default trusted CA / MITM proxy TLS settings applied to every launched or connected session.
    pub trusted_ca: TrustedCaConfig,
    /// Optional origin allowlist (e.g. `https://example.com`, `*.example.com`, `localhost:3000`).
    pub allowed_origins: Vec<String>,
    /// Optional origin blocklist (takes precedence over `allowed_origins`).
    pub blocked_origins: Vec<String>,
    /// Default per-action timeout (default: 30s).
    pub default_timeout: Duration,
    /// Maximum console and network log entries retained per tab (default: 500).
    pub max_log_entries: usize,
    /// Use ShardX engine-native `Motion.*` input by default when available (default: `true`).
    pub human_motion: bool,
    /// Chromium arguments added to every `launch`, before the per-call `extra_args` (default: empty).
    pub extra_args: Vec<String>,
    /// Launch ShardX with CDP over a pipe instead of a TCP port (Unix; default: `false`).
    pub cdp_pipe: bool,
    /// Run the ShardX engine as this user (Unix, needs root; default: `None`).
    pub run_as: Option<noruma_shardx::RunAs>,
    /// Extra environment for the engine process (default: empty).
    pub engine_env: Vec<(String, String)>,
    /// Clear the inherited environment before applying `engine_env` (default: `false`).
    pub engine_env_clear: bool,
}

impl Default for BrowserOptions {
    fn default() -> Self {
        Self {
            cache_dir: None,
            profiles_dir: None,
            headless: true,
            default_proxy: None,
            trusted_ca: TrustedCaConfig::default(),
            allowed_origins: Vec::new(),
            blocked_origins: Vec::new(),
            default_timeout: DEFAULT_TIMEOUT,
            max_log_entries: DEFAULT_MAX_LOG_ENTRIES,
            human_motion: true,
            extra_args: Vec::new(),
            cdp_pipe: false,
            run_as: None,
            engine_env: Vec::new(),
            engine_env_clear: false,
        }
    }
}

/// One attached page tab of a running session, as returned by [`BrowserManager::session_tabs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TabRef {
    /// CDP target ID of the page.
    pub target_id: String,
    /// Flattened CDP session ID attached to the page (empty when not attached).
    pub session_id: String,
    /// Whether this is the session's active tab.
    pub active: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ConsoleEntry {
    pub level: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct NetworkEntry {
    pub request_id: String,
    pub method: String,
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoded_data_length: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_text: Option<String>,
}

impl NetworkEntry {
    fn record_response(&mut self, resp: &Value) {
        let text = |key: &str| resp.get(key).and_then(Value::as_str).map(str::to_owned);
        self.status = resp.get("status").and_then(Value::as_i64);
        self.status_text = text("statusText");
        self.mime_type = text("mimeType");
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DialogState {
    pub dialog_type: String,
    pub message: String,
    pub default_prompt: String,
    pub url: String,
}

#[derive(Clone, Debug)]
struct TabState {
    target_id: String,
    session_id: String,
    url: String,
    title: String,
    refs: HashMap<String, i64>,
    pointer_active: bool,
    pointer_pos: (f64, f64),
    motion_supported: bool,
    console: VecDeque<ConsoleEntry>,
    network: VecDeque<NetworkEntry>,
    pending_dialog: Option<DialogState>,
    /// Requests of the document that are not answered yet: id to URL.
    in_flight: HashMap<String, String>,
    /// Counts the documents the tab has shown; `refs` belong to one of them.
    document: u64,
    /// The renderer is gone: only a navigation brings the page back.
    crashed: bool,
}

impl TabState {
    fn new(
        target_id: String,
        session_id: String,
        url: String,
        title: String,
        motion_supported: bool,
    ) -> Self {
        Self {
            target_id,
            session_id,
            url,
            title,
            refs: HashMap::new(),
            pointer_active: false,
            pointer_pos: DEFAULT_POINTER_ORIGIN,
            motion_supported,
            console: VecDeque::new(),
            network: VecDeque::new(),
            pending_dialog: None,
            in_flight: HashMap::new(),
            document: 0,
            crashed: false,
        }
    }

    fn cdp_session(&self) -> Option<&str> {
        (!self.session_id.is_empty()).then_some(self.session_id.as_str())
    }
}

#[derive(Default)]
struct SessionRuntimeState {
    tabs: BTreeMap<String, TabState>,
    active_tab: Option<String>,
    max_log_entries: usize,
}

impl SessionRuntimeState {
    /// The tab an event belongs to. Events of other sessions on the connection (a host's own, a
    /// tab not registered yet) belong to none.
    fn tab_for_event_mut(&mut self, session_id: Option<&str>) -> Option<&mut TabState> {
        let sid = session_id.unwrap_or_default();
        self.tabs.values_mut().find(|t| t.session_id == sid)
    }

    fn remove_tab(&mut self, target_id: &str) {
        self.tabs.remove(target_id);
        if self.active_tab.as_deref() == Some(target_id) {
            self.active_tab = self.tabs.keys().next().cloned();
        }
    }

    fn active_tab(&self) -> Option<&TabState> {
        self.active_tab
            .as_deref()
            .and_then(|id| self.tabs.get(id))
            .or_else(|| self.tabs.values().next())
    }

    fn active_tab_mut(&mut self) -> Option<&mut TabState> {
        if let Some(id) = self.active_tab.clone()
            && self.tabs.contains_key(&id)
        {
            return self.tabs.get_mut(&id);
        }
        let first = self.tabs.keys().next()?.clone();
        self.active_tab = Some(first.clone());
        self.tabs.get_mut(&first)
    }
}

/// Longest side of a screenshot shown to the model, in pixels. Providers refuse larger images
/// in requests with many of them, and with one such image every later request of the session.
const MAX_IMAGE_SIDE: f64 = 3000.0;

/// Longest base64 of a screenshot shown to the model: the lowest limit of the providers.
const MAX_IMAGE_BASE64: usize = 5_000_000;

/// A rectangle of the document, in CSS pixels.
#[derive(Clone, Copy, Debug)]
struct Region {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

impl Region {
    fn viewport(metrics: &Value) -> Self {
        Self::read(
            &metrics["cssVisualViewport"],
            ["pageX", "pageY", "clientWidth", "clientHeight"],
        )
    }

    fn content(metrics: &Value) -> Self {
        Self::read(&metrics["cssContentSize"], ["x", "y", "width", "height"])
    }

    fn read(from: &Value, keys: [&str; 4]) -> Self {
        let [x, y, width, height] = keys.map(|k| from[k].as_f64().unwrap_or(0.0));
        Self {
            x,
            y,
            width: width.max(1.0),
            height: height.max(1.0),
        }
    }
}

/// Width and height of a base64 PNG, JPEG or WebP image, from its header.
fn image_size(data: &str) -> Option<(u32, u32)> {
    // Chromium writes the size near the start in all three formats.
    let head = &data.as_bytes()[..data.len().min(16 << 10) / 4 * 4];
    let head = BASE64.decode(head).ok()?;
    let bytes = |at: usize| head.get(at..at + 4)?.try_into().ok();
    let be16 = |at: usize| {
        Some(u32::from(u16::from_be_bytes([
            *head.get(at)?,
            *head.get(at + 1)?,
        ])))
    };
    let le14 = |at: usize| Some(u32::from_le_bytes(bytes(at)?) & 0x3fff);
    match head.get(..16)? {
        [0x89, b'P', b'N', b'G', ..] => Some((
            u32::from_be_bytes(bytes(16)?),
            u32::from_be_bytes(bytes(20)?),
        )),
        [.., b'W', b'E', b'B', b'P', b'V', b'P', b'8', b' '] => Some((le14(26)?, le14(28)?)),
        [.., b'W', b'E', b'B', b'P', b'V', b'P', b'8', b'L'] => {
            let bits = u32::from_le_bytes(bytes(21)?);
            Some(((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1))
        }
        [.., b'W', b'E', b'B', b'P', b'V', b'P', b'8', b'X'] => {
            let le24 = |at| Some((u32::from_le_bytes(bytes(at)?) & 0xff_ffff) + 1);
            Some((le24(24)?, le24(27)?))
        }
        [0xff, 0xd8, ..] => {
            let mut at = 2;
            loop {
                let marker = be16(at)?;
                if matches!(marker, 0xffc0..=0xffc3) {
                    return Some((be16(at + 7)?, be16(at + 5)?));
                }
                at += 2 + be16(at + 2)? as usize;
            }
        }
        _ => None,
    }
}

struct ProfileSession {
    key: String,
    alias: Option<String>,
    is_shardx: bool,
    claims_mobile: bool,
    platform: String,
    user_data_dir: Option<PathBuf>,
    proxy: Option<String>,
    proxy_udp_ms: Option<u128>,
    quic_enabled: Option<bool>,
    webrtc_mode: Option<String>,
    geo: Option<GeoInfo>,
    cdp: Arc<CdpClient>,
    engine: Mutex<Option<BrowserSession>>,
    runtime: Arc<Mutex<SessionRuntimeState>>,
}

struct ActiveTabInfo {
    target_id: String,
    session_id: Option<String>,
    pointer_pos: (f64, f64),
    motion_supported: bool,
}

impl ProfileSession {
    fn lock_runtime(&self) -> MutexGuard<'_, SessionRuntimeState> {
        self.runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn active_tab_snapshot(&self) -> Result<ActiveTabInfo> {
        let rt = self.lock_runtime();
        let tab = rt
            .active_tab()
            .ok_or_else(|| BrowserError::Transport("no attached page tab in session".into()))?;
        Ok(ActiveTabInfo {
            target_id: tab.target_id.clone(),
            session_id: tab.cdp_session().map(str::to_owned),
            pointer_pos: tab.pointer_pos,
            motion_supported: tab.motion_supported,
        })
    }

    fn pending_dialog(&self, target_id: &str) -> Option<DialogState> {
        self.lock_runtime()
            .tabs
            .get(target_id)
            .and_then(|t| t.pending_dialog.clone())
    }
}

fn dialog_error(d: DialogState) -> BrowserError {
    BrowserError::DialogOpen {
        dialog_type: d.dialog_type,
        message: d.message,
    }
}

#[derive(Default)]
struct ManagerRegistry {
    sessions: BTreeMap<String, Arc<ProfileSession>>,
    active_profile: Option<String>,
    remote_seq: u64,
    /// Keys of sessions being started: a profile runs once.
    starting: HashSet<String>,
}

/// Holds a session key in [`ManagerRegistry::starting`].
struct Starting {
    registry: Arc<Mutex<ManagerRegistry>>,
    key: String,
}

impl Drop for Starting {
    fn drop(&mut self) {
        self.registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .starting
            .remove(&self.key);
    }
}

/// Manages concurrent isolated ShardX / remote CDP browser sessions and exposes the `Browser` tool.
pub struct BrowserManager {
    opts: BrowserOptions,
    profiles: ProfileStore,
    registry: Arc<Mutex<ManagerRegistry>>,
}

impl std::fmt::Debug for BrowserManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrowserManager")
            .field("opts", &self.opts)
            .field("profiles", &self.profiles)
            .finish()
    }
}

impl BrowserManager {
    /// Creates a new browser manager (infallible; ShardX runtime initializes lazily on first use).
    #[must_use]
    pub fn new(opts: BrowserOptions) -> Arc<Self> {
        let profiles = ProfileStore::new(opts.cache_dir.clone(), opts.profiles_dir.clone());
        Arc::new(Self {
            opts,
            profiles,
            registry: Arc::default(),
        })
    }

    /// Returns a reference to the underlying [`ProfileStore`].
    #[must_use]
    pub fn profiles(&self) -> &ProfileStore {
        &self.profiles
    }

    /// Returns the configured [`BrowserOptions`].
    #[must_use]
    pub fn options(&self) -> &BrowserOptions {
        &self.opts
    }

    /// Builds the `Browser` [`Tool`] backed by this manager.
    #[must_use]
    pub fn tool(self: &Arc<Self>) -> Tool {
        browser_tool(Arc::clone(self))
    }

    /// Synchronously closes all open CDP connections and terminates managed ShardX processes.
    /// Safe to invoke from `Session::close(&mut self)` or `Drop`.
    pub fn shutdown(&self) {
        let drained: Vec<Arc<ProfileSession>> = {
            let mut reg = self.lock_registry();
            reg.active_profile = None;
            std::mem::take(&mut reg.sessions).into_values().collect()
        };
        for session in drained {
            if session.is_shardx {
                session.cdp.try_send_browser_close();
            }
            session.cdp.close();
            // Dropping `BrowserSession` kills the managed engine process if still alive.
            let _ = session
                .engine
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
        }
    }

    /// Gracefully stops all managed browser sessions asynchronously, allowing Chromium to flush
    /// cookies and storage to each profile's `user_data_dir` before exiting.
    pub async fn shutdown_async(&self) {
        let drained: Vec<Arc<ProfileSession>> = {
            let mut reg = self.lock_registry();
            reg.active_profile = None;
            std::mem::take(&mut reg.sessions).into_values().collect()
        };
        for session in drained {
            Self::stop_profile_session(&session).await;
        }
    }

    async fn stop_profile_session(session: &ProfileSession) {
        let engine = session
            .engine
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(mut eng) = engine {
            // `eng.stop()` sends `Browser.close` over the WebSocket endpoint; a pipe session has
            // none, so ask here first to let the profile be written out before the signal.
            if session.is_shardx && session.cdp.ws_url().is_empty() {
                let _ = session
                    .cdp
                    .call(
                        &Ctx::background(),
                        None,
                        "Browser.close",
                        json!({}),
                        Duration::from_secs(2),
                    )
                    .await;
                // As `stop` does after a WebSocket `Browser.close`: up to 5 s for the engine to
                // write the profile out and exit, which closes its end of the pipe. A signal
                // sooner cuts that short.
                let until = Instant::now() + Duration::from_secs(5);
                while !session.cdp.is_closed() && Instant::now() < until {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
            session.cdp.close();
            let _ = eng.stop().await;
        } else {
            session.cdp.close();
        }
    }

    fn lock_registry(&self) -> MutexGuard<'_, ManagerRegistry> {
        self.registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn effective_timeout(&self, override_secs: Option<u64>) -> Duration {
        match override_secs {
            Some(secs) => Duration::from_secs(secs.clamp(MIN_TIMEOUT_SECS, MAX_TIMEOUT_SECS)),
            None => self.opts.default_timeout,
        }
    }

    /// Validates a navigation URL against `blocked_origins` and `allowed_origins`.
    pub fn check_origin(&self, raw_url: &str) -> Result<()> {
        check_origin_policy(
            raw_url,
            &self.opts.allowed_origins,
            &self.opts.blocked_origins,
        )
    }

    /// Claims `key` for a session about to start, removing a dead session that still has it.
    ///
    /// # Errors
    /// [`BrowserError::ProfileAlreadyRunning`] (with `name`) when it runs or is being started.
    async fn claim_session(&self, key: &str, name: &str) -> Result<Starting> {
        let dead = {
            let mut reg = self.lock_registry();
            let running = reg.sessions.get(key).is_some_and(|s| !s.cdp.is_closed());
            if running || !reg.starting.insert(key.to_owned()) {
                return Err(BrowserError::ProfileAlreadyRunning(name.to_owned()));
            }
            reg.sessions.remove(key)
        };
        let claim = Starting {
            registry: Arc::clone(&self.registry),
            key: key.to_owned(),
        };
        if let Some(dead) = dead {
            Self::stop_profile_session(&dead).await;
        }
        Ok(claim)
    }

    /// Resolves a running [`ProfileSession`] by alias, profile ID, or active default.
    fn resolve_running_session(&self, profile: Option<&str>) -> Result<Arc<ProfileSession>> {
        let reg = self.lock_registry();
        if let Some(requested) = profile.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(s) = reg.sessions.get(requested) {
                return Ok(Arc::clone(s));
            }
            for s in reg.sessions.values() {
                if s.alias.as_deref() == Some(requested) {
                    return Ok(Arc::clone(s));
                }
            }
            if let Ok((id, _)) = self.profiles.resolve_name_or_id(requested)
                && let Some(s) = reg.sessions.get(&id)
            {
                return Ok(Arc::clone(s));
            }
            return Err(BrowserError::ProfileNotRunning(requested.to_owned()));
        }
        if let Some(active) = reg.active_profile.as_deref()
            && let Some(s) = reg.sessions.get(active)
        {
            return Ok(Arc::clone(s));
        }
        reg.sessions
            .values()
            .next()
            .cloned()
            .ok_or(BrowserError::NotConnected)
    }

    /// Returns the CDP client of a running session (by alias, profile ID, or the active default).
    ///
    /// # Errors
    /// [`BrowserError::NotConnected`] when no session is running, or
    /// [`BrowserError::ProfileNotRunning`] when `profile` names a session that is not running.
    pub fn session_cdp(&self, profile: Option<&str>) -> Result<Arc<CdpClient>> {
        Ok(Arc::clone(&self.resolve_running_session(profile)?.cdp))
    }

    /// Lists the attached page tabs of a running session (by alias, profile ID, or the active default).
    ///
    /// # Errors
    /// Same as [`BrowserManager::session_cdp`].
    pub fn session_tabs(&self, profile: Option<&str>) -> Result<Vec<TabRef>> {
        let session = self.resolve_running_session(profile)?;
        let rt = session.lock_runtime();
        Ok(rt
            .tabs
            .values()
            .map(|t| TabRef {
                target_id: t.target_id.clone(),
                session_id: t.session_id.clone(),
                active: rt.active_tab.as_deref() == Some(t.target_id.as_str()),
            })
            .collect())
    }

    /// Actions that need the active page's renderer, which an open JavaScript dialog blocks.
    const DIALOG_GUARDED_ACTIONS: [&str; 19] = [
        "navigate",
        "back",
        "forward",
        "reload",
        "wait_for",
        "snapshot",
        "screenshot",
        "get_text",
        "get_html",
        "click",
        "fill",
        "type",
        "press",
        "drag",
        "select",
        "scroll",
        "touch",
        "evaluate",
        "storage",
    ];

    /// Page actions that replace the document, and so work on a crashed page.
    const NAVIGATING_ACTIONS: [&str; 4] = ["navigate", "back", "forward", "reload"];

    /// Dispatches one decoded `Browser` tool invocation.
    ///
    /// Page actions fail fast while the active tab has an open JavaScript dialog, and are
    /// aborted as soon as one opens mid-action; the dialog stays open for `handle_dialog`.
    ///
    /// # Errors
    /// [`BrowserError::DialogOpen`] when a dialog blocks the page, otherwise any
    /// [`BrowserError`] raised by the requested action.
    pub async fn dispatch(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: BrowserIn,
    ) -> Result<ToolResult> {
        match self.dispatch_guarded(ctx, tc, &input).await {
            Err(e) => Err(self.with_new_refs(ctx, &input, e).await),
            res => res,
        }
    }

    /// `err`; when it is about a ref the page no longer has, with a snapshot of what it has.
    async fn with_new_refs(&self, ctx: &Ctx, input: &BrowserIn, err: BrowserError) -> BrowserError {
        let Some(tag) = input.ref_id.as_ref().or(input.to_ref.as_ref()) else {
            return err;
        };
        let why = match &err {
            BrowserError::CdpProtocol { message, .. }
                if message.contains("with given id") || message.contains("Could not find node") =>
            {
                format!("the page changed and element {tag} is gone")
            }
            BrowserError::Transport(m) if m.contains("was removed from the page") => {
                format!("the page changed and element {tag} is gone")
            }
            BrowserError::InvalidInput(m) if m.starts_with(UNKNOWN_REF) => {
                let number = tag.trim().trim_start_matches('@').strip_prefix('e');
                if number.is_none_or(|n| n.parse::<u32>().is_err()) {
                    return BrowserError::InvalidInput(format!(
                        "{tag:?} is not a ref of a snapshot (@e1, @e2, ...); pass a CSS selector \
                         as `selector`"
                    ));
                }
                m.split(';').next().unwrap_or(m).to_owned()
            }
            _ => return err,
        };
        let look = BrowserIn {
            profile: input.profile.clone(),
            interactive_only: Some(true),
            max_chars: Some(6000),
            ..BrowserIn::default()
        };
        match self.act_snapshot(ctx, &look, Duration::from_secs(5)).await {
            Ok(page) => BrowserError::InvalidInput(format!(
                "{why}. The page now, with its new refs:\n{}",
                page.flatten()
            )),
            Err(_) => BrowserError::InvalidInput(format!("{why}; run `snapshot` for its new refs")),
        }
    }

    async fn dispatch_guarded(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
    ) -> Result<ToolResult> {
        let timeout = self.effective_timeout(input.timeout);
        if !Self::DIALOG_GUARDED_ACTIONS.contains(&input.action.as_str()) {
            return self.run_action(ctx, tc, input, timeout).await;
        }
        // Without a running session or tab the action reports its own error.
        let Some((session, target_id)) = self
            .resolve_running_session(input.profile.as_deref())
            .ok()
            .and_then(|s| {
                let tid = s.active_tab_snapshot().ok()?.target_id;
                Some((s, tid))
            })
        else {
            return self.run_action(ctx, tc, input, timeout).await;
        };
        if let Some(d) = session.pending_dialog(&target_id) {
            return Err(dialog_error(d));
        }
        if session.cdp.is_closed() {
            return Err(BrowserError::Transport(
                "the browser exited or its connection broke; `launch` starts it again".into(),
            ));
        }
        let crashed = |t: &TabState| t.crashed;
        if !Self::NAVIGATING_ACTIONS.contains(&input.action.as_str())
            && session
                .lock_runtime()
                .tabs
                .get(&target_id)
                .is_some_and(crashed)
        {
            return Err(BrowserError::Transport(
                "the page crashed; `reload` or `navigate` brings the tab back".into(),
            ));
        }

        let mut events = session.cdp.subscribe();
        let (action_ctx, cancel) = ctx.with_cancel();
        let action = self.run_action(&action_ctx, tc, input, timeout);
        tokio::pin!(action);
        let res = tokio::select! {
            res = &mut action => res,
            () = dialog_opened(&session, &mut events, &target_id) => {
                // Cancelling makes the in-flight CDP call return `Cancelled`, so the action unwinds.
                cancel.cancel();
                action.await
            }
        };
        match (res, session.pending_dialog(&target_id)) {
            (Err(BrowserError::Cancelled | BrowserError::Timeout { .. }), Some(d))
                if ctx.err().is_none() =>
            {
                Err(dialog_error(d))
            }
            // The action took effect (e.g. a click that opened an alert): attach a notice.
            (Ok(mut out), Some(d)) => {
                out.content
                    .push(ContentBlock::text(format!("\n\n[{}]", dialog_error(d))));
                Ok(out)
            }
            (res, _) => res,
        }
    }

    async fn run_action(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        match input.action.as_str() {
            // ---- Profiles & Proxy ----
            "list_templates" => self.act_list_templates(input).await,
            "create_profile" => self.act_create_profile(tc, input).await,
            "list_profiles" => self.act_list_profiles(),
            "update_profile" => self.act_update_profile(tc, input),
            "delete_profile" => self.act_delete_profile(input),
            "check_proxy" => self.act_check_proxy(input).await,

            // ---- Session & Tabs ----
            "launch" => self.act_launch(ctx, tc, input, timeout).await,
            "connect" => self.act_connect(ctx, tc, input, timeout).await,
            "close" => self.act_close(input).await,
            "tabs" => self.act_tabs(ctx, input, timeout).await,
            "new_tab" => self.act_new_tab(ctx, input, timeout).await,
            "switch_tab" => self.act_switch_tab(ctx, input, timeout).await,
            "close_tab" => self.act_close_tab(ctx, input, timeout).await,

            // ---- Navigation & Wait ----
            "navigate" => self.act_navigate(ctx, input, timeout).await,
            "back" => self.act_history(ctx, input, timeout, -1).await,
            "forward" => self.act_history(ctx, input, timeout, 1).await,
            "reload" => self.act_reload(ctx, input, timeout).await,
            "wait_for" => self.act_wait_for(ctx, input, timeout).await,

            // ---- Inspection ----
            "snapshot" => self.act_snapshot(ctx, input, timeout).await,
            "screenshot" => self.act_screenshot(ctx, tc, input, timeout).await,
            "get_text" => self.act_get_text(ctx, input, timeout).await,
            "get_html" => self.act_get_html(ctx, input, timeout).await,
            "console" => self.act_console(input),
            "network" => self.act_network(ctx, input, timeout).await,

            // ---- Interaction ----
            "click" => self.act_click(ctx, input, timeout).await,
            "fill" => self.act_fill(ctx, input, timeout).await,
            "type" => self.act_type(ctx, input, timeout).await,
            "press" => self.act_press(ctx, input, timeout).await,
            "drag" => self.act_drag(ctx, input, timeout).await,
            "select" => self.act_select(ctx, input, timeout).await,
            "scroll" => self.act_scroll(ctx, input, timeout).await,
            "touch" => self.act_touch(ctx, input, timeout).await,
            "handle_dialog" => self.act_handle_dialog(ctx, input, timeout).await,

            // ---- State & Advanced ----
            "evaluate" => self.act_evaluate(ctx, input, timeout).await,
            "cookies" => self.act_cookies(ctx, tc, input, timeout).await,
            "storage" => self.act_storage(ctx, input, timeout).await,
            "set_headers" => self.act_set_headers(ctx, input, timeout).await,
            "set_viewport" => self.act_set_viewport(ctx, input, timeout).await,
            "cdp" => self.act_cdp(ctx, input, timeout).await,

            other => Err(BrowserError::InvalidInput(format!(
                "unknown Browser action {other:?}"
            ))),
        }
    }

    // ---------------------------------------------------------------- Profiles & Proxy

    async fn act_list_templates(&self, input: &BrowserIn) -> Result<ToolResult> {
        let templates = self
            .profiles
            .list_templates(input.platform.as_deref())
            .await?;
        let total = templates.len();
        let limit = input.limit.unwrap_or(50).min(500);
        let shown: Vec<&str> = templates.iter().take(limit).map(String::as_str).collect();
        let body = json!({
            "total": total,
            "shown": shown.len(),
            "platform_filter": input.platform,
            "templates": shown,
        });
        Ok(ToolResult::text(serde_json::to_string_pretty(&body)?))
    }

    async fn act_create_profile(
        &self,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
    ) -> Result<ToolResult> {
        let working_dir = tc.and_then(|c| c.working_dir.as_deref());
        let profile_ca = trusted_ca_from_input(input);
        if let Some(ref ca) = profile_ca {
            // Fail fast on bad CA paths, PEMs, or SPKI hashes before creating a profile.
            ca.resolve(working_dir)?;
        }
        let (profile, alias) = self
            .profiles
            .create_profile(
                input.name.as_deref(),
                input.template.as_deref(),
                input.platform.as_deref(),
                input.refresh_rate,
                input.noise.as_deref(),
                input.overrides.clone(),
            )
            .await?;
        let saved_ca = if let Some(ca) = profile_ca {
            self.profiles.save_profile_trusted_ca(&profile.id, &ca)?;
            (!ca.is_empty()).then_some(ca)
        } else {
            None
        };
        let summary = ProfileSummary {
            id: profile.id.clone(),
            name: alias,
            platform: profile.platform(),
            mobile: profile.claims_mobile(),
            user_data_dir: self.profiles.profile_dir(&profile.id),
            running: false,
            active: false,
            proxy: None,
            proxy_udp_ms: None,
            quic_enabled: None,
            webrtc_mode: None,
            geo: None,
            trusted_ca: saved_ca,
        };
        Ok(ToolResult::text(serde_json::to_string_pretty(&summary)?))
    }

    fn act_list_profiles(&self) -> Result<ToolResult> {
        let saved = self.profiles.list_saved()?;
        let reg = self.lock_registry();
        let mut summaries: Vec<ProfileSummary> = Vec::new();
        let mut seen = std::collections::HashSet::new();

        for (profile, alias) in saved {
            seen.insert(profile.id.clone());
            let running_sess = reg.sessions.get(&profile.id);
            let active = reg.active_profile.as_deref() == Some(profile.id.as_str());
            let saved_ca = self
                .profiles
                .load_profile_trusted_ca(&profile.id)
                .ok()
                .filter(|c| !c.is_empty());
            summaries.push(ProfileSummary {
                id: profile.id.clone(),
                name: alias,
                platform: profile.platform(),
                mobile: profile.claims_mobile(),
                user_data_dir: self.profiles.profile_dir(&profile.id),
                running: running_sess.is_some(),
                active,
                proxy: running_sess.and_then(|s| s.proxy.clone()),
                proxy_udp_ms: running_sess.and_then(|s| s.proxy_udp_ms),
                quic_enabled: running_sess.and_then(|s| s.quic_enabled),
                webrtc_mode: running_sess.and_then(|s| s.webrtc_mode.clone()),
                geo: running_sess.and_then(|s| s.geo.clone()),
                trusted_ca: saved_ca,
            });
        }

        // Also include live remote `connect` sessions that aren't backed by saved ShardX profiles.
        for (key, sess) in &reg.sessions {
            if !seen.contains(key) {
                summaries.push(ProfileSummary {
                    id: sess.key.clone(),
                    name: sess.alias.clone(),
                    platform: sess.platform.clone(),
                    mobile: sess.claims_mobile,
                    user_data_dir: sess.user_data_dir.clone().unwrap_or_default(),
                    running: true,
                    active: reg.active_profile.as_deref() == Some(key.as_str()),
                    proxy: sess.proxy.clone(),
                    proxy_udp_ms: sess.proxy_udp_ms,
                    quic_enabled: sess.quic_enabled,
                    webrtc_mode: sess.webrtc_mode.clone(),
                    geo: sess.geo.clone(),
                    trusted_ca: None,
                });
            }
        }

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "profiles_dir": self.profiles.profiles_dir(),
            "active_profile": reg.active_profile,
            "count": summaries.len(),
            "profiles": summaries,
        }))?))
    }

    fn act_update_profile(
        &self,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
    ) -> Result<ToolResult> {
        let target = input.profile.as_deref().ok_or_else(|| {
            BrowserError::InvalidInput("update_profile requires `profile`".into())
        })?;
        let working_dir = tc.and_then(|c| c.working_dir.as_deref());
        let new_ca = trusted_ca_from_input(input);
        if let Some(ref ca) = new_ca {
            ca.resolve(working_dir)?;
        }
        let (profile, alias) = self.profiles.update_profile(
            target,
            input.noise.as_deref(),
            input.overrides.clone(),
            input.name.as_deref(),
        )?;
        let saved_ca = if let Some(ca) = new_ca {
            self.profiles.save_profile_trusted_ca(&profile.id, &ca)?;
            (!ca.is_empty()).then_some(ca)
        } else {
            self.profiles
                .load_profile_trusted_ca(&profile.id)
                .ok()
                .filter(|c| !c.is_empty())
        };
        let running = self.lock_registry().sessions.contains_key(&profile.id);
        let summary = ProfileSummary {
            id: profile.id.clone(),
            name: alias,
            platform: profile.platform(),
            mobile: profile.claims_mobile(),
            user_data_dir: self.profiles.profile_dir(&profile.id),
            running,
            active: self.lock_registry().active_profile.as_deref() == Some(profile.id.as_str()),
            proxy: None,
            proxy_udp_ms: None,
            quic_enabled: None,
            webrtc_mode: None,
            geo: None,
            trusted_ca: saved_ca,
        };
        let mut val = serde_json::to_value(&summary)?;
        if running && let Some(obj) = val.as_object_mut() {
            obj.insert(
                "note".into(),
                json!("profile is currently running; close and relaunch for fingerprint or trusted_ca changes to take effect"),
            );
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&val)?))
    }

    fn act_delete_profile(&self, input: &BrowserIn) -> Result<ToolResult> {
        let target = input.profile.as_deref().ok_or_else(|| {
            BrowserError::InvalidInput("delete_profile requires `profile`".into())
        })?;
        let (resolved_id, _) = self.profiles.resolve_name_or_id(target)?;
        let busy = {
            let reg = self.lock_registry();
            reg.sessions.contains_key(&resolved_id) || reg.starting.contains(&resolved_id)
        };
        if busy {
            return Err(BrowserError::ProfileAlreadyRunning(format!(
                "{target} ({resolved_id}); call `close` first"
            )));
        }
        let deleted_id = self.profiles.delete_profile(target)?;
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "deleted": deleted_id,
        }))?))
    }

    async fn act_check_proxy(&self, input: &BrowserIn) -> Result<ToolResult> {
        let proxy_url = input
            .proxy
            .as_deref()
            .or(self.opts.default_proxy.as_deref())
            .ok_or_else(|| BrowserError::InvalidInput("check_proxy requires `proxy` URL".into()))?;
        let res = self.profiles.check_proxy(proxy_url).await?;
        let body = json!({
            "proxy": redact_proxy_url(proxy_url),
            "udp_ms": res.udp_ms,
            "would_enable_quic": res.would_enable_quic,
            "would_set_webrtc": format_webrtc(res.would_set_webrtc),
            "geo": res.geo,
        });
        Ok(ToolResult::text(serde_json::to_string_pretty(&body)?))
    }

    // ---------------------------------------------------------------- Session & Tabs

    async fn act_launch(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        if let Some(ref initial_url) = input.url {
            self.check_origin(initial_url)?;
        }

        let working_dir = tc.and_then(|c| c.working_dir.as_deref());

        // Resolve existing saved profile or auto-create a persistent `"default"` profile.
        let (profile, alias) = if let Some(req_profile) = input
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.profiles.open_profile(req_profile)?
        } else if let Ok(found) = self.profiles.open_profile("default") {
            found
        } else {
            self.profiles
                .create_profile(
                    Some("default"),
                    input.template.as_deref(),
                    input.platform.as_deref(),
                    input.refresh_rate,
                    input.noise.as_deref(),
                    input.overrides.clone(),
                )
                .await?
        };

        let starting = self
            .claim_session(&profile.id, alias.as_deref().unwrap_or(&profile.id))
            .await?;

        // Merge trusted CA config: BrowserOptions -> per-profile sidecar -> per-launch override.
        let mut saved_ca = self.profiles.load_profile_trusted_ca(&profile.id)?;
        if self.opts.run_as.is_some() {
            // The sidecar sits in a folder the engine's user owns: its paths would be read as us.
            saved_ca.cert_paths.clear();
        }
        let mut merged_ca = self.opts.trusted_ca.merge(&saved_ca);
        if let Some(call_ca) = trusted_ca_from_input(input) {
            merged_ca = merged_ca.merge(&call_ca);
        }
        if let Some(explicit_ignore) = input.ignore_cert_errors {
            merged_ca.ignore_cert_errors = explicit_ignore;
        }
        let resolved_tls = merged_ca.resolve(working_dir)?;

        let proxy = input
            .proxy
            .clone()
            .or_else(|| self.opts.default_proxy.clone());
        let webrtc = match input.webrtc.as_deref() {
            None => None,
            Some(s) => Some(parse_webrtc(s)?),
        };
        let screen_mode = match input.screen_mode.as_deref() {
            None => None,
            Some(s) => Some(parse_screen_mode(s)?),
        };

        let extra_args = launch_args(&self.opts, input, &resolved_tls);

        let mut env: Vec<(String, String)> = self.opts.engine_env.clone();
        let bundle_path = resolved_tls.write_pem_bundle(
            &self
                .profiles
                .profile_dir(&profile.id)
                .join("noruma-trusted-ca.pem"),
        )?;
        if let Some(ref path) = bundle_path {
            env.push((
                "NORUMA_TRUSTED_CA_FILE".to_owned(),
                path.display().to_string(),
            ));
        }

        let launch_opts = LaunchOptions {
            proxy: proxy.clone(),
            cdp: true,
            cdp_pipe: self.opts.cdp_pipe,
            run_as: self.opts.run_as,
            headless: input.headless.unwrap_or(self.opts.headless),
            light: false,
            lean: false,
            proxy_tls: None,
            extra_args,
            env_clear: self.opts.engine_env_clear,
            env,
            webrtc,
            webrtc_public_ip: None,
            quic: input.quic,
            screen_mode,
            probe_timeout_ms: None,
            user_data_dir: None,
            platform: input.platform.clone(),
            randomize: input.randomize.unwrap_or(false),
            android_media: input.android_media.unwrap_or(false),
            hide_profile_name: input.hide_profile_name.unwrap_or(false),
        };

        let platform = profile.platform();
        let claims_mobile = profile.claims_mobile();
        let profile_id = profile.id.clone();

        let sdk = self.profiles.sdk()?;
        // A task of its own: a launch may install the engine first, which must not be cut short.
        // Given up on, it ends the engine it started and only then lets the profile go.
        let launch = tokio::spawn(async move {
            let engine = sdk.launch_cdp(profile, launch_opts).await;
            (engine, starting)
        });
        let (engine, _starting) = tokio::select! {
            launched = launch => launched
                .map_err(|e| BrowserError::ShardX(format!("the launch failed: {e}")))?,
            () = ctx.done() => return Err(BrowserError::Cancelled),
        };
        let mut engine = engine.map_err(|e| BrowserError::ShardX(e.to_string()))?;

        let runtime = Arc::new(Mutex::new(SessionRuntimeState {
            max_log_entries: self.opts.max_log_entries,
            ..SessionRuntimeState::default()
        }));
        let hook = build_event_hook(Arc::clone(&runtime));
        let tls_ref = (!resolved_tls.is_empty()).then_some(&resolved_tls);

        let cdp_url = engine.cdp_url.clone();
        #[cfg(unix)]
        let pipe = engine.take_cdp_pipe();
        #[cfg(not(unix))]
        let pipe: Option<std::convert::Infallible> = None;
        let connected = match (pipe, &cdp_url) {
            #[cfg(unix)]
            (Some(p), _) => CdpClient::from_pipe(p.to_browser, p.from_browser, Some(hook)),
            (None, Some(url)) => {
                CdpClient::connect_with_tls(url, timeout, Some(hook), tls_ref).await
            }
            (None, None) => Err(BrowserError::ShardX(
                "ShardX launched without a CDP WebSocket URL".into(),
            )),
        };
        let cdp = match connected {
            Ok(c) => Arc::new(c),
            Err(err) => {
                let _ = engine.stop().await;
                return Err(err);
            }
        };

        if let Err(err) = attach_initial_page(ctx, &cdp, &runtime, timeout, true).await {
            cdp.close();
            let _ = engine.stop().await;
            return Err(err);
        }

        if resolved_tls.ignore_cert_errors {
            apply_cdp_ignore_cert_errors(ctx, &cdp, &runtime, timeout).await;
        }

        let pid = engine.pid;
        let user_data_dir = engine.user_data_dir.clone();
        let proxy_udp_ms = engine.proxy_udp_ms;
        let quic_enabled = engine.quic_enabled;
        let webrtc_mode = format_webrtc(engine.webrtc_mode).to_owned();
        let geo = engine.geo.clone();

        let session = Arc::new(ProfileSession {
            key: profile_id.clone(),
            alias: alias.clone(),
            is_shardx: true,
            claims_mobile,
            platform: platform.clone(),
            user_data_dir: Some(user_data_dir.clone()),
            proxy: proxy.as_deref().map(redact_proxy_url),
            proxy_udp_ms,
            quic_enabled: Some(quic_enabled),
            webrtc_mode: Some(webrtc_mode.clone()),
            geo: geo.clone(),
            cdp,
            engine: Mutex::new(Some(engine)),
            runtime,
        });

        {
            let mut reg = self.lock_registry();
            reg.sessions
                .insert(profile_id.clone(), Arc::clone(&session));
            reg.active_profile = Some(profile_id.clone());
        }

        let mut navigation_error = None;
        if let Some(ref initial_url) = input.url {
            let nav_in = BrowserIn {
                action: "navigate".into(),
                profile: Some(profile_id.clone()),
                url: Some(initial_url.clone()),
                wait_until: input.wait_until.clone(),
                ..BrowserIn::default()
            };
            // The browser runs now whether its first page loads or not.
            navigation_error = self
                .act_navigate(ctx, &nav_in, timeout)
                .await
                .err()
                .map(|e| e.to_string());
        }

        let trusted_ca_info = (!resolved_tls.is_empty()).then(|| {
            json!({
                "spki_hashes": resolved_tls.spki_hashes,
                "cert_count": resolved_tls.cert_ders.len(),
                "ignore_cert_errors": resolved_tls.ignore_cert_errors,
                "bundle_path": bundle_path,
            })
        });

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "profile_id": profile_id,
            "name": alias,
            "pid": pid,
            "cdp_url": cdp_url,
            "user_data_dir": user_data_dir,
            "platform": platform,
            "mobile": claims_mobile,
            "proxy": session.proxy,
            "proxy_udp_ms": proxy_udp_ms,
            "quic_enabled": quic_enabled,
            "webrtc_mode": webrtc_mode,
            "geo": geo,
            "trusted_ca": trusted_ca_info,
            "navigation_error": navigation_error,
        }))?))
    }

    async fn act_connect(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let endpoint = input.url.as_deref().ok_or_else(|| {
            BrowserError::InvalidInput("connect requires `url` (ws:// or http://host:port)".into())
        })?;
        let working_dir = tc.and_then(|c| c.working_dir.as_deref());
        let mut merged_ca = self.opts.trusted_ca.clone();
        if let Some(call_ca) = trusted_ca_from_input(input) {
            merged_ca = merged_ca.merge(&call_ca);
        }
        if let Some(explicit_ignore) = input.ignore_cert_errors {
            merged_ca.ignore_cert_errors = explicit_ignore;
        }
        let resolved_tls = merged_ca.resolve(working_dir)?;

        let named = input.profile.as_deref().map(str::trim);
        let key = match named.filter(|s| !s.is_empty()) {
            Some(name) => name.to_owned(),
            None => {
                let mut reg = self.lock_registry();
                reg.remote_seq += 1;
                format!("remote-{}", reg.remote_seq)
            }
        };
        let _starting = self.claim_session(&key, &key).await?;

        let runtime = Arc::new(Mutex::new(SessionRuntimeState {
            max_log_entries: self.opts.max_log_entries,
            ..SessionRuntimeState::default()
        }));
        let hook = build_event_hook(Arc::clone(&runtime));
        let tls_ref = (!resolved_tls.is_empty()).then_some(&resolved_tls);
        let cdp =
            Arc::new(CdpClient::connect_with_tls(endpoint, timeout, Some(hook), tls_ref).await?);

        // Remote Chrome may or may not support ShardX's `Motion.*` domain; default to `false`
        // unless caller explicitly overrides `human: true` on an action.
        attach_initial_page(ctx, &cdp, &runtime, timeout, false).await?;

        if resolved_tls.ignore_cert_errors {
            apply_cdp_ignore_cert_errors(ctx, &cdp, &runtime, timeout).await;
        }

        let ws_url = cdp.ws_url().to_owned();
        let active_tab = runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_tab()
            .map(|t| json!({ "target_id": t.target_id, "url": t.url, "title": t.title }));

        let session = Arc::new(ProfileSession {
            key: key.clone(),
            alias: Some(key.clone()),
            is_shardx: false,
            claims_mobile: false,
            platform: "remote".into(),
            user_data_dir: None,
            proxy: None,
            proxy_udp_ms: None,
            quic_enabled: None,
            webrtc_mode: None,
            geo: None,
            cdp,
            engine: Mutex::new(None),
            runtime,
        });

        {
            let mut reg = self.lock_registry();
            reg.sessions.insert(key.clone(), session);
            reg.active_profile = Some(key.clone());
        }

        let trusted_ca_info = (!resolved_tls.is_empty()).then(|| {
            json!({
                "spki_hashes": resolved_tls.spki_hashes,
                "cert_count": resolved_tls.cert_ders.len(),
                "ignore_cert_errors": resolved_tls.ignore_cert_errors,
            })
        });

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "profile_id": key,
            "cdp_url": ws_url,
            "active_tab": active_tab,
            "trusted_ca": trusted_ca_info,
        }))?))
    }

    async fn act_close(&self, input: &BrowserIn) -> Result<ToolResult> {
        if input.all == Some(true) {
            let keys: Vec<String> = self.lock_registry().sessions.keys().cloned().collect();
            self.shutdown_async().await;
            return Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                "closed": keys,
            }))?));
        }

        let target = self.resolve_running_session(input.profile.as_deref())?;
        let key = target.key.clone();
        {
            let mut reg = self.lock_registry();
            reg.sessions.remove(&key);
            if reg.active_profile.as_deref() == Some(key.as_str()) {
                reg.active_profile = reg.sessions.keys().next().cloned();
            }
        }
        Self::stop_profile_session(&target).await;
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "closed": key,
            "name": target.alias,
        }))?))
    }

    async fn act_tabs(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        // Tabs the page opened itself (pop-ups, links with a target): `switch_tab` attaches them.
        let mut unattached = Vec::new();
        // Refresh metadata from `Target.getTargets` when available.
        if let Ok(res) = session
            .cdp
            .call(ctx, None, "Target.getTargets", json!({}), timeout)
            .await
            && let Some(infos) = res.get("targetInfos").and_then(Value::as_array)
        {
            let mut rt = session.lock_runtime();
            for info in infos {
                if info.get("type").and_then(Value::as_str) != Some("page") {
                    continue;
                }
                let Some(tid) = info.get("targetId").and_then(Value::as_str) else {
                    continue;
                };
                if let Some(tab) = rt.tabs.get_mut(tid) {
                    if let Some(u) = info.get("url").and_then(Value::as_str) {
                        tab.url = u.to_owned();
                    }
                    if let Some(t) = info.get("title").and_then(Value::as_str) {
                        tab.title = t.to_owned();
                    }
                } else {
                    unattached.push(json!({
                        "target_id": tid,
                        "url": info.get("url"),
                        "title": info.get("title"),
                        "active": false,
                        "attached": false,
                    }));
                }
            }
        }

        let rt = session.lock_runtime();
        let tabs: Vec<Value> = rt
            .tabs
            .values()
            .map(|t| {
                json!({
                    "target_id": t.target_id,
                    "session_id": t.session_id,
                    "url": t.url,
                    "title": t.title,
                    "active": rt.active_tab.as_deref() == Some(t.target_id.as_str()),
                    "refs": t.refs.len(),
                    "has_dialog": t.pending_dialog.is_some(),
                })
            })
            .chain(unattached)
            .collect();
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "profile": session.alias.as_deref().unwrap_or(&session.key),
            "tabs": tabs,
        }))?))
    }

    async fn act_new_tab(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let url = input.url.as_deref().unwrap_or("about:blank");
        if url != "about:blank" {
            self.check_origin(url)?;
        }
        let created = session
            .cdp
            .call(
                ctx,
                None,
                "Target.createTarget",
                json!({ "url": "about:blank" }),
                timeout,
            )
            .await?;
        let tid = created
            .get("targetId")
            .and_then(Value::as_str)
            .ok_or_else(|| BrowserError::Transport("Target.createTarget missing targetId".into()))?
            .to_owned();
        let tab = TabState::new(
            tid.clone(),
            String::new(),
            url.to_owned(),
            String::new(),
            session.is_shardx,
        );
        let mut dialogs = session.cdp.subscribe();
        let sid = attach_page_target(ctx, &session.cdp, &session.runtime, tab, timeout).await?;
        session.lock_runtime().active_tab = Some(tid.clone());
        let mut out = json!({ "target_id": tid, "session_id": sid, "url": url });
        if url != "about:blank" {
            // Only now, so that the tab's console, network and dialogs are recorded from the start.
            let opened = tokio::select! {
                opened = open_in_blank_tab(ctx, &session.cdp, &sid, url, input, timeout) => opened,
                // The page waits for an answer to its dialog, and so would its loading.
                () = dialog_opened(&session, &mut dialogs, &tid) => Ok(false),
            };
            match opened {
                Ok(loaded) => out["loaded"] = json!(loaded),
                Err(BrowserError::Cancelled) => return Err(BrowserError::Cancelled),
                Err(e) => out["navigation_error"] = json!(e.to_string()),
            }
        }
        let mut res = ToolResult::text(serde_json::to_string_pretty(&out)?);
        if let Some(d) = session.pending_dialog(&tid) {
            res.content
                .push(ContentBlock::text(format!("\n\n[{}]", dialog_error(d))));
        }
        Ok(res)
    }

    async fn act_switch_tab(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let tid = input
            .target_id
            .as_deref()
            .ok_or_else(|| BrowserError::InvalidInput("switch_tab requires `target_id`".into()))?;

        let exists = session.lock_runtime().tabs.contains_key(tid);
        if !exists {
            // Try attaching to an untracked page target ID reported by Target.getTargets.
            let tab = TabState::new(
                tid.to_owned(),
                String::new(),
                String::new(),
                String::new(),
                session.is_shardx,
            );
            attach_page_target(ctx, &session.cdp, &session.runtime, tab, timeout).await?;
        }
        let _ = session
            .cdp
            .call(
                ctx,
                None,
                "Target.activateTarget",
                json!({ "targetId": tid }),
                timeout,
            )
            .await;
        session.lock_runtime().active_tab = Some(tid.to_owned());
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "active_tab": tid,
        }))?))
    }

    async fn act_close_tab(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let tid = match input.target_id.clone() {
            Some(t) => t,
            None => session
                .lock_runtime()
                .active_tab
                .clone()
                .ok_or_else(|| BrowserError::InvalidInput("no active tab to close".into()))?,
        };
        let _ = session
            .cdp
            .call(
                ctx,
                None,
                "Target.closeTarget",
                json!({ "targetId": tid }),
                timeout,
            )
            .await?;
        let next_active = {
            let mut rt = session.lock_runtime();
            rt.remove_tab(&tid);
            rt.active_tab.clone()
        };
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "closed_tab": tid,
            "active_tab": next_active,
        }))?))
    }

    // ---------------------------------------------------------------- Navigation & Wait

    async fn act_navigate(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let url = input
            .url
            .as_deref()
            .ok_or_else(|| BrowserError::InvalidInput("navigate requires `url`".into()))?;
        self.check_origin(url)?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let wait_until = WaitUntil::parse(input.wait_until.as_deref());
        let mut events = session.cdp.subscribe();
        let nav = session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Page.navigate",
                json!({ "url": url }),
                timeout,
            )
            .await?;
        if let Some(err_text) = nav.get("errorText").and_then(Value::as_str)
            && !err_text.is_empty()
        {
            return Err(BrowserError::Transport(format!(
                "navigation to {url} failed: {err_text}"
            )));
        }

        // Without a loader the URL led elsewhere in the same document, and nothing loads.
        let same_document = nav.get("loaderId").is_none();
        let loaded = same_document
            || wait_for_document(
                ctx,
                &session.cdp,
                &mut events,
                sid.as_deref(),
                wait_until,
                timeout,
            )
            .await;

        // Capture live URL/title.
        let (live_url, title) = read_location_title(ctx, &session.cdp, sid.as_deref(), timeout)
            .await
            .unwrap_or_else(|| (url.to_owned(), String::new()));
        {
            let mut rt = session.lock_runtime();
            if let Some(tab) = rt.tabs.get_mut(&tid) {
                tab.url = live_url.clone();
                tab.title = title.clone();
                if !same_document {
                    tab.refs.clear();
                }
            }
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "url": live_url,
            "title": title,
            "frame_id": nav.get("frameId"),
            "loaded": loaded,
        }))?))
    }

    async fn act_history(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
        delta: i64,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let hist = session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Page.getNavigationHistory",
                json!({}),
                timeout,
            )
            .await?;
        let current = hist
            .get("currentIndex")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let entries = hist
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| BrowserError::Transport("missing navigation history entries".into()))?;
        let next_idx = current + delta;
        if next_idx < 0 || next_idx as usize >= entries.len() {
            return Err(BrowserError::InvalidInput(format!(
                "cannot navigate {} from history index {current} (len {})",
                if delta < 0 { "back" } else { "forward" },
                entries.len()
            )));
        }
        let entry = &entries[next_idx as usize];
        let entry_id = entry
            .get("id")
            .and_then(Value::as_i64)
            .ok_or_else(|| BrowserError::Transport("history entry missing id".into()))?;
        if let Some(url) = entry.get("url").and_then(Value::as_str) {
            self.check_origin(url)?;
        }
        let mut events = session.cdp.subscribe();
        session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Page.navigateToHistoryEntry",
                json!({ "entryId": entry_id }),
                timeout,
            )
            .await?;
        let loaded = wait_for_commit(
            ctx,
            &session.cdp,
            &mut events,
            sid.as_deref(),
            WaitUntil::parse(input.wait_until.as_deref()),
            timeout,
        )
        .await;
        if let Some(tab) = session.lock_runtime().tabs.get_mut(&tid) {
            tab.refs.clear();
            if let Some(u) = entry.get("url").and_then(Value::as_str) {
                tab.url = u.to_owned();
            }
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "url": entry.get("url"),
            "title": entry.get("title"),
            "index": next_idx,
            "loaded": loaded,
        }))?))
    }

    async fn act_reload(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let mut events = session.cdp.subscribe();
        session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Page.reload",
                json!({ "ignoreCache": input.ignore_cache.unwrap_or(false) }),
                timeout,
            )
            .await?;
        let loaded = wait_for_commit(
            ctx,
            &session.cdp,
            &mut events,
            sid.as_deref(),
            WaitUntil::parse(input.wait_until.as_deref()),
            timeout,
        )
        .await;
        if let Some(tab) = session.lock_runtime().tabs.get_mut(&tid) {
            tab.refs.clear();
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(
            &json!({ "reloaded": true, "loaded": loaded }),
        )?))
    }

    async fn act_wait_for(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            session_id: sid, ..
        } = session.active_tab_snapshot()?;

        let predicate_js = if let Some(ref expr) = input.expression {
            format!("(async () => Boolean(await ({expr})))()")
        } else if let Some(ref sel) = input.selector {
            let sel_json = serde_json::to_string(sel)?;
            // Any match counts: a page often holds a hidden copy of what it shows.
            let shown =
                format!("[...document.querySelectorAll({sel_json})].some({ELEMENT_SHOWN_JS})");
            match input.state.as_deref().unwrap_or("visible") {
                "attached" => format!("Boolean(document.querySelector({sel_json}))"),
                "hidden" => format!("!{shown}"),
                _ => shown,
            }
        } else if let Some(ref text) = input.text {
            let needle = serde_json::to_string(text)?;
            format!("({TEXT_SHOWN_JS})({needle})")
        } else {
            return self.wait_until_settled(ctx, &session, timeout).await;
        };

        let deadline = Instant::now() + timeout;
        loop {
            if ctx.err().is_some() {
                return Err(BrowserError::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(BrowserError::WaitTimeout {
                    secs: timeout.as_secs().max(1),
                    page: page_now(ctx, &session.cdp, sid.as_deref(), input).await,
                });
            }
            let eval = match eval_js_value(
                ctx,
                &session.cdp,
                sid.as_deref(),
                &predicate_js,
                true,
                remaining.min(Duration::from_secs(5)),
            )
            .await
            {
                Ok(v) => v,
                // The page is busy, or went to another document under the question: ask again.
                Err(BrowserError::Timeout { .. }) => continue,
                Err(BrowserError::CdpProtocol { code: -32000, .. }) => Value::Null,
                Err(e) => return Err(e),
            };
            if eval.as_bool() == Some(true) {
                return Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                    "matched": true,
                }))?));
            }
            let step = Duration::from_millis(120).min(remaining);
            tokio::select! {
                () = tokio::time::sleep(step) => {}
                () = ctx.done() => return Err(BrowserError::Cancelled),
            }
        }
    }

    // ---------------------------------------------------------------- Inspection

    /// Waits until the page is loaded and has requested nothing for a moment. A page that never
    /// comes to rest is no error: the result says what it is busy with.
    async fn wait_until_settled(
        &self,
        ctx: &Ctx,
        session: &ProfileSession,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let deadline = Instant::now() + timeout;
        let mut quiet_since = None;
        let mut state = Value::Null;
        let settled = loop {
            if ctx.err().is_some() {
                return Err(BrowserError::Cancelled);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break false;
            }
            let ask = "document.readyState";
            let limit = left.min(Duration::from_secs(5));
            state = match eval_js_value(ctx, &session.cdp, sid.as_deref(), ask, false, limit).await
            {
                Ok(state) => state,
                Err(
                    BrowserError::Timeout { .. } | BrowserError::CdpProtocol { code: -32000, .. },
                ) => Value::Null,
                Err(e) => return Err(e),
            };
            let idle = {
                let rt = session.lock_runtime();
                rt.tabs.get(&tid).is_none_or(|t| t.in_flight.is_empty())
            };
            if state != "complete" || !idle {
                quiet_since = None;
            } else if quiet_since.get_or_insert_with(Instant::now).elapsed() >= SETTLED_AFTER {
                break true;
            }
            tokio::select! {
                () = tokio::time::sleep(Duration::from_millis(100).min(left)) => {}
                () = ctx.done() => return Err(BrowserError::Cancelled),
            }
        };
        let live =
            read_location_title(ctx, &session.cdp, sid.as_deref(), Duration::from_secs(2)).await;
        let (url, title, busy) = {
            let rt = session.lock_runtime();
            let tab = rt.tabs.get(&tid);
            let (url, title) = live
                .or_else(|| tab.map(|t| (t.url.clone(), t.title.clone())))
                .unwrap_or_default();
            let busy: Vec<String> = tab
                .map(|t| t.in_flight.values().take(5).cloned().collect())
                .unwrap_or_default();
            (url, title, busy)
        };
        let mut out = json!({ "settled": settled, "url": url, "title": title });
        if !settled {
            out["load_state"] = state;
            out["busy_with"] = json!(busy);
            out["note"] = json!(format!(
                "still busy after {}s; the page may be usable all the same",
                timeout.as_secs()
            ));
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&out)?))
    }

    async fn act_snapshot(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let document = |session: &ProfileSession| {
            let rt = session.lock_runtime();
            rt.tabs.get(&tid).map(|t| t.document)
        };
        let mut attempts = 0;
        let (ax, taken_of) = loop {
            let before = document(&session);
            let ax = session
                .cdp
                .call(
                    ctx,
                    sid.as_deref(),
                    "Accessibility.getFullAXTree",
                    json!({}),
                    timeout,
                )
                .await?;
            // The refs of a document that is gone by now would name elements of the next one.
            attempts += 1;
            if document(&session) == before || attempts == 3 {
                break (ax, before);
            }
        };
        let snap = build_snapshot(
            &ax,
            input.interactive_only.unwrap_or(false),
            input.max_chars.unwrap_or(DEFAULT_SNAPSHOT_MAX_CHARS),
        );
        let (url, title) = read_location_title(ctx, &session.cdp, sid.as_deref(), timeout)
            .await
            .unwrap_or_else(|| {
                let rt = session.lock_runtime();
                rt.tabs
                    .get(&tid)
                    .map(|t| (t.url.clone(), t.title.clone()))
                    .unwrap_or_default()
            });
        {
            let mut rt = session.lock_runtime();
            if let Some(tab) = rt.tabs.get_mut(&tid) {
                if Some(tab.document) == taken_of {
                    tab.refs = snap.refs;
                }
                tab.url = url.clone();
                tab.title = title.clone();
            }
        }
        let mut header = String::new();
        let _ = writeln!(
            header,
            "Page: {} ({}) — {} interactive/addressable refs",
            if title.is_empty() {
                "(untitled)"
            } else {
                &title
            },
            if url.is_empty() { "about:blank" } else { &url },
            snap.total_refs
        );
        if snap.text.is_empty() {
            header.push_str("(empty accessibility tree)\n");
        } else {
            header.push_str(&snap.text);
        }
        Ok(ToolResult::text(header))
    }

    async fn act_screenshot(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let format = match input.format.as_deref().unwrap_or("png") {
            "jpeg" | "jpg" => "jpeg",
            "webp" => "webp",
            _ => "png",
        };
        let element = if input.ref_id.is_some() || input.selector.is_some() {
            Some(
                self.resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                    .await?,
            )
        } else {
            None
        };
        // In CSS pixels of the document, which is what a clip is measured in.
        let measure = async || -> Result<Region> {
            let metrics = session
                .cdp
                .call(
                    ctx,
                    sid.as_deref(),
                    "Page.getLayoutMetrics",
                    json!({}),
                    timeout,
                )
                .await?;
            Ok(match &element {
                Some(target) => {
                    let view = Region::viewport(&metrics);
                    Region {
                        x: view.x + target.left,
                        y: view.y + target.top,
                        width: target.width.max(1.0),
                        height: target.height.max(1.0),
                    }
                }
                None if input.full_page == Some(true) => Region::content(&metrics),
                None => Region::viewport(&metrics),
            })
        };
        let beyond_viewport = input.full_page == Some(true) || element.is_some();
        let quality = input.quality.unwrap_or(85);
        let shoot = async |format: &str, quality, clip: Option<(Region, f64)>| -> Result<String> {
            let mut params = Map::new();
            params.insert("format".into(), json!(format));
            params.insert("fromSurface".into(), json!(true));
            if format != "png" {
                params.insert("quality".into(), json!(quality));
            }
            if beyond_viewport {
                params.insert("captureBeyondViewport".into(), json!(true));
            }
            if let Some((r, scale)) = clip {
                params.insert(
                    "clip".into(),
                    json!({
                        "x": r.x,
                        "y": r.y,
                        "width": r.width,
                        "height": r.height,
                        "scale": scale,
                    }),
                );
            }
            let mut res = session
                .cdp
                .call(
                    ctx,
                    sid.as_deref(),
                    "Page.captureScreenshot",
                    Value::Object(params),
                    timeout,
                )
                .await?;
            match res.get_mut("data").map(Value::take) {
                Some(Value::String(data)) => Ok(data),
                _ => Err(BrowserError::Transport(
                    "Page.captureScreenshot missing `data`".into(),
                )),
            }
        };

        // The file gets the whole region; the inline image has to stay one a model accepts.
        // A plain screenshot is measured only when it has to be scaled: a page with a navigation
        // pending gives its picture, but not its metrics.
        let mut whole = None;
        let mut clip = None;
        if beyond_viewport {
            let all = measure().await?;
            let mut first = all;
            if input.path.is_none() {
                first.height = first.height.min(MAX_IMAGE_SIDE);
            }
            whole = Some(all);
            clip = Some((first, 1.0));
        }
        let shot = shoot(format, quality, clip).await?;
        let (width, height) = image_size(&shot).unwrap_or_default();
        let mut data = None;
        if f64::from(width.max(height)) > MAX_IMAGE_SIDE {
            let (region, fit) = if let Some(whole) = whole {
                // Keep the text readable: the width decides the scale, and the rest is cut off.
                let fit = MAX_IMAGE_SIDE / f64::from(width).max(MAX_IMAGE_SIDE);
                let css_height = MAX_IMAGE_SIDE / (f64::from(width) / whole.width * fit);
                let height = whole.height.min(css_height);
                (Region { height, ..whole }, fit)
            } else {
                let fit = MAX_IMAGE_SIDE / f64::from(width.max(height));
                (measure().await?, fit)
            };
            clip = Some((region, fit));
            data = Some(shoot(format, quality, clip).await?);
        }
        let mut shown_format = format;
        // At a quarter of the pixels even noise fits.
        for (most, scale) in [(85, 1.0), (50, 1.0), (50, 0.5)] {
            if data.as_ref().unwrap_or(&shot).len() <= MAX_IMAGE_BASE64 {
                break;
            }
            if scale < 1.0 {
                let (region, fit) = match clip {
                    Some(clip) => clip,
                    None => (measure().await?, 1.0),
                };
                clip = Some((region, fit * scale));
            }
            shown_format = "jpeg";
            data = Some(shoot(shown_format, quality.min(most), clip).await?);
        }

        let saved_path = if let Some(ref raw_path) = input.path {
            let resolved = resolve_fs_path(tc, raw_path);
            let bytes = BASE64
                .decode(&shot)
                .map_err(|e| BrowserError::Transport(format!("invalid screenshot base64: {e}")))?;
            if let Some(parent) = resolved.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&resolved, &bytes)?;
            Some(resolved)
        } else {
            None
        };

        let approx_bytes = shot.len() * 3 / 4;
        let mut summary = match saved_path {
            Some(p) => format!(
                "Captured {format} screenshot (~{approx_bytes} bytes), saved to {}",
                p.display()
            ),
            None => format!("Captured {format} screenshot (~{approx_bytes} bytes)"),
        };
        if shown_format != format {
            let _ = write!(
                summary,
                "; shown as JPEG, the {format} being too large to show (`path` saves it)"
            );
        }
        if let (Some(whole), Some((shown, _))) = (whole, clip)
            && shown.height < whole.height
        {
            let _ = write!(
                summary,
                "; the image shows the first {:.0} of {:.0} CSS pixels of its height: scroll, or \
                 name an element, for the rest",
                shown.height, whole.height
            );
        }
        let data = data.unwrap_or(shot);

        Ok(ToolResult {
            content: vec![
                ContentBlock::text(summary),
                ContentBlock::image(json!({
                    "type": "base64",
                    "media_type": format!("image/{shown_format}"),
                    "data": data,
                })),
            ],
            ..ToolResult::default()
        })
    }

    async fn act_get_text(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let val = if let Some(ref ref_id) = input.ref_id {
            let backend_id = lookup_ref(&session, &tid, ref_id)?;
            call_on_backend_node(
                ctx,
                &session.cdp,
                sid.as_deref(),
                backend_id,
                "function() { return this.innerText ?? this.textContent ?? ''; }",
                timeout,
            )
            .await?
        } else if let Some(ref sel) = input.selector {
            let sel_json = serde_json::to_string(sel)?;
            eval_js_value(
                ctx,
                &session.cdp,
                sid.as_deref(),
                &format!(
                    "(() => {{ const e = document.querySelector({sel_json}); if (!e) throw new Error('selector not found'); return e.innerText ?? e.textContent ?? ''; }})()"
                ),
                true,
                timeout,
            )
            .await?
        } else {
            eval_js_value(
                ctx,
                &session.cdp,
                sid.as_deref(),
                "document.body ? (document.body.innerText ?? '') : ''",
                true,
                timeout,
            )
            .await?
        };
        Ok(ToolResult::text(
            val.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| val.to_string()),
        ))
    }

    async fn act_get_html(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let outer = input.outer.unwrap_or(true);
        let prop = if outer { "outerHTML" } else { "innerHTML" };
        let val = if let Some(ref ref_id) = input.ref_id {
            let backend_id = lookup_ref(&session, &tid, ref_id)?;
            call_on_backend_node(
                ctx,
                &session.cdp,
                sid.as_deref(),
                backend_id,
                &format!("function() {{ return this.{prop} ?? ''; }}"),
                timeout,
            )
            .await?
        } else if let Some(ref sel) = input.selector {
            let sel_json = serde_json::to_string(sel)?;
            eval_js_value(
                ctx,
                &session.cdp,
                sid.as_deref(),
                &format!(
                    "(() => {{ const e = document.querySelector({sel_json}); if (!e) throw new Error('selector not found'); return e.{prop} ?? ''; }})()"
                ),
                true,
                timeout,
            )
            .await?
        } else {
            eval_js_value(
                ctx,
                &session.cdp,
                sid.as_deref(),
                &format!("document.documentElement ? document.documentElement.{prop} : ''"),
                true,
                timeout,
            )
            .await?
        };
        Ok(ToolResult::text(
            val.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| val.to_string()),
        ))
    }

    fn act_console(&self, input: &BrowserIn) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let limit = input.limit.unwrap_or(50);
        let level_filter = input.level.as_deref().map(str::to_ascii_lowercase);
        let mut rt = session.lock_runtime();
        let tab = rt
            .active_tab_mut()
            .ok_or_else(|| BrowserError::Transport("no active tab".into()))?;
        let entries: Vec<ConsoleEntry> = tab
            .console
            .iter()
            .filter(|e| {
                level_filter
                    .as_deref()
                    .is_none_or(|lvl| e.level.eq_ignore_ascii_case(lvl))
            })
            .rev()
            .take(limit)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let total = tab.console.len();
        if input.clear == Some(true) {
            tab.console.clear();
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "total": total,
            "returned": entries.len(),
            "entries": entries,
        }))?))
    }

    async fn act_network(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        if let Some(ref req_id) = input.request_id {
            let ActiveTabInfo {
                session_id: sid, ..
            } = session.active_tab_snapshot()?;
            let body = session
                .cdp
                .call(
                    ctx,
                    sid.as_deref(),
                    "Network.getResponseBody",
                    json!({ "requestId": req_id }),
                    timeout,
                )
                .await
                .map_err(|e| match e {
                    BrowserError::CdpProtocol { message, .. }
                        if message.contains("No resource with given identifier") =>
                    {
                        BrowserError::InvalidInput(format!(
                            "the browser no longer has the body of request {req_id:?}: the page \
                             went on to another document, or the body was dropped; load the page \
                             again and read it before leaving"
                        ))
                    }
                    e => e,
                })?;
            return Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                "request_id": req_id,
                "base64_encoded": body.get("base64Encoded").and_then(Value::as_bool).unwrap_or(false),
                "body": body.get("body"),
            }))?));
        }

        let limit = input.limit.unwrap_or(50);
        let filter = input.filter.as_deref();
        let mut rt = session.lock_runtime();
        let tab = rt
            .active_tab_mut()
            .ok_or_else(|| BrowserError::Transport("no active tab".into()))?;
        let entries: Vec<NetworkEntry> = tab
            .network
            .iter()
            .filter(|e| filter.is_none_or(|f| e.url.contains(f)))
            .rev()
            .take(limit)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let total = tab.network.len();
        if input.clear == Some(true) {
            tab.network.clear();
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "total": total,
            "returned": entries.len(),
            "entries": entries,
        }))?))
    }

    // ---------------------------------------------------------------- Interaction

    async fn act_click(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            motion_supported,
            ..
        } = session.active_tab_snapshot()?;
        let target = self
            .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
            .await?;
        let button = input.button.as_deref().unwrap_or("left");
        let click_count = input.click_count.unwrap_or(1).max(1);
        let want_human = input.human.unwrap_or(self.opts.human_motion);

        let used_motion = self
            .perform_click(
                ctx,
                &session,
                &tid,
                sid.as_deref(),
                target.center_x,
                target.center_y,
                target.target_width,
                button,
                click_count,
                want_human && (motion_supported || input.human == Some(true)),
                timeout,
            )
            .await?;

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "clicked": { "x": target.center_x, "y": target.center_y },
            "button": button,
            "click_count": click_count,
            "motion": used_motion,
        }))?))
    }

    async fn act_fill(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let value = input
            .value
            .as_deref()
            .or(input.text.as_deref())
            .ok_or_else(|| {
                BrowserError::InvalidInput("fill requires `value` (or `text`)".into())
            })?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            motion_supported,
            ..
        } = session.active_tab_snapshot()?;
        let want_human = input.human.unwrap_or(self.opts.human_motion);
        let allow_typos = input.allow_typos.unwrap_or(false);

        // Focus target if addressed.
        if input.ref_id.is_some()
            || input.selector.is_some()
            || (input.x.is_some() && input.y.is_some())
        {
            let target = self
                .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                .await?;
            let _ = self
                .perform_click(
                    ctx,
                    &session,
                    &tid,
                    sid.as_deref(),
                    target.center_x,
                    target.center_y,
                    target.target_width,
                    "left",
                    1,
                    want_human && (motion_supported || input.human == Some(true)),
                    timeout,
                )
                .await?;

            // Clear existing input/textarea content before typing.
            if let Some(backend_id) = target.backend_node_id {
                let _ = call_on_backend_node(
                    ctx,
                    &session.cdp,
                    sid.as_deref(),
                    backend_id,
                    "function() { this.focus(); if ('value' in this) { this.value = ''; this.dispatchEvent(new Event('input', { bubbles: true })); } else if (this.isContentEditable) { this.textContent = ''; } }",
                    timeout,
                )
                .await;
            } else if let Some(ref sel) = input.selector {
                let sel_json = serde_json::to_string(sel)?;
                let _ = eval_js_value(
                    ctx,
                    &session.cdp,
                    sid.as_deref(),
                    &format!(
                        "(() => {{ const e = document.querySelector({sel_json}); if (!e) return; e.focus(); if ('value' in e) {{ e.value = ''; e.dispatchEvent(new Event('input', {{ bubbles: true }})); }} else if (e.isContentEditable) {{ e.textContent = ''; }} }})()"
                    ),
                    true,
                    timeout,
                )
                .await;
            }
        }

        let used_motion = self
            .perform_type(
                ctx,
                &session,
                &tid,
                sid.as_deref(),
                value,
                allow_typos,
                want_human && (motion_supported || input.human == Some(true)),
                timeout,
            )
            .await?;

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "filled_chars": value.chars().count(),
            "motion": used_motion,
        }))?))
    }

    async fn act_type(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let text = input
            .text
            .as_deref()
            .or(input.value.as_deref())
            .ok_or_else(|| BrowserError::InvalidInput("type requires `text`".into()))?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            motion_supported,
            ..
        } = session.active_tab_snapshot()?;
        let want_human = input.human.unwrap_or(self.opts.human_motion);
        let allow_typos = input.allow_typos.unwrap_or(false);

        if input.ref_id.is_some()
            || input.selector.is_some()
            || (input.x.is_some() && input.y.is_some())
        {
            let target = self
                .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                .await?;
            let _ = self
                .perform_click(
                    ctx,
                    &session,
                    &tid,
                    sid.as_deref(),
                    target.center_x,
                    target.center_y,
                    target.target_width,
                    "left",
                    1,
                    want_human && (motion_supported || input.human == Some(true)),
                    timeout,
                )
                .await?;
        }

        let used_motion = self
            .perform_type(
                ctx,
                &session,
                &tid,
                sid.as_deref(),
                text,
                allow_typos,
                want_human && (motion_supported || input.human == Some(true)),
                timeout,
            )
            .await?;

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "typed_chars": text.chars().count(),
            "motion": used_motion,
        }))?))
    }

    async fn act_press(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let key = input
            .key
            .as_deref()
            .ok_or_else(|| BrowserError::InvalidInput("press requires `key`".into()))?;
        let modifiers = input.modifiers.clone().unwrap_or_default();
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            motion_supported,
            ..
        } = session.active_tab_snapshot()?;
        let sid_str = sid.as_deref().unwrap_or("");
        let motion = MotionClient::new(&session.cdp, ctx, sid_str, timeout);
        let want_human = input.human.unwrap_or(self.opts.human_motion);

        let used_motion = if want_human && (motion_supported || input.human == Some(true)) {
            match motion.press_key(key, &modifiers).await {
                Ok(_) => true,
                Err(e) if e.is_motion_unavailable() => {
                    mark_motion_unsupported(&session, &tid);
                    motion.fallback_press_key(key, &modifiers).await?;
                    false
                }
                Err(e) => return Err(e),
            }
        } else {
            motion.fallback_press_key(key, &modifiers).await?;
            false
        };

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "key": key,
            "modifiers": modifiers,
            "motion": used_motion,
        }))?))
    }

    async fn act_drag(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            motion_supported,
            ..
        } = session.active_tab_snapshot()?;
        let from = self
            .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
            .await?;

        let dest_input = BrowserIn {
            ref_id: input.to_ref.clone(),
            selector: input.to_selector.clone(),
            x: input.to_x,
            y: input.to_y,
            ..BrowserIn::default()
        };
        let to = self
            .resolve_element_box(ctx, &session, &tid, sid.as_deref(), &dest_input, timeout)
            .await?;

        let button = input.button.as_deref().unwrap_or("left");
        let want_human = input.human.unwrap_or(self.opts.human_motion);
        let sid_str = sid.as_deref().unwrap_or("");
        let motion = MotionClient::new(&session.cdp, ctx, sid_str, timeout);

        let used_motion = if want_human && (motion_supported || input.human == Some(true)) {
            let attempt = if session.claims_mobile {
                motion
                    .touch_drag(
                        (from.center_x, from.center_y),
                        (to.center_x, to.center_y),
                        input.hold_ms,
                    )
                    .await
                    .map(|_| ())
            } else {
                async {
                    self.ensure_pointer(&session, &tid, &motion, from.center_x, from.center_y)
                        .await?;
                    motion
                        .glide_to(from.center_x, from.center_y, from.target_width)
                        .await?;
                    motion
                        .drag_to(to.center_x, to.center_y, to.target_width, button)
                        .await?;
                    Ok(())
                }
                .await
            };
            match attempt {
                Ok(()) => {
                    update_pointer_pos(&session, &tid, (to.center_x, to.center_y));
                    true
                }
                Err(e) if e.is_motion_unavailable() => {
                    mark_motion_unsupported(&session, &tid);
                    motion
                        .fallback_drag(
                            (from.center_x, from.center_y),
                            (to.center_x, to.center_y),
                            button,
                        )
                        .await?;
                    false
                }
                Err(e) => return Err(e),
            }
        } else {
            motion
                .fallback_drag(
                    (from.center_x, from.center_y),
                    (to.center_x, to.center_y),
                    button,
                )
                .await?;
            false
        };

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "from": { "x": from.center_x, "y": from.center_y },
            "to": { "x": to.center_x, "y": to.center_y },
            "motion": used_motion,
        }))?))
    }

    async fn act_select(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let wanted: Vec<String> = if let Some(ref vs) = input.values {
            vs.clone()
        } else if let Some(ref v) = input.value {
            vec![v.clone()]
        } else {
            return Err(BrowserError::InvalidInput(
                "select requires `value` or `values`".into(),
            ));
        };
        let wanted_json = serde_json::to_string(&wanted)?;
        let fn_body = format!(
            "function() {{ const want = new Set({wanted_json}); const selected = []; for (const opt of Array.from(this.options || [])) {{ const match = want.has(opt.value) || want.has(opt.textContent.trim()); opt.selected = match; if (match) selected.push(opt.value); }} this.dispatchEvent(new Event('input', {{ bubbles: true }})); this.dispatchEvent(new Event('change', {{ bubbles: true }})); return selected; }}"
        );

        let res = if let Some(ref ref_id) = input.ref_id {
            let backend_id = lookup_ref(&session, &tid, ref_id)?;
            call_on_backend_node(
                ctx,
                &session.cdp,
                sid.as_deref(),
                backend_id,
                &fn_body,
                timeout,
            )
            .await?
        } else if let Some(ref sel) = input.selector {
            let sel_json = serde_json::to_string(sel)?;
            eval_js_value(
                ctx,
                &session.cdp,
                sid.as_deref(),
                &format!(
                    "(() => {{ const el = document.querySelector({sel_json}); if (!el) throw new Error('select element not found'); return ({fn_body}).call(el); }})()"
                ),
                true,
                timeout,
            )
            .await?
        } else {
            return Err(BrowserError::InvalidInput(
                "select requires `ref` or `selector`".into(),
            ));
        };

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "selected": res,
        }))?))
    }

    async fn act_scroll(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            pointer_pos: pos,
            motion_supported,
        } = session.active_tab_snapshot()?;
        let delta_x = input.delta_x.unwrap_or(0.0);
        let delta_y = input.delta_y.unwrap_or(400.0);
        let (anchor_x, anchor_y) = if input.ref_id.is_some()
            || input.selector.is_some()
            || (input.x.is_some() && input.y.is_some())
        {
            let b = self
                .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                .await?;
            (b.center_x, b.center_y)
        } else {
            (pos.0.max(100.0), pos.1.max(100.0))
        };

        let want_human = input.human.unwrap_or(self.opts.human_motion);
        let sid_str = sid.as_deref().unwrap_or("");
        let motion = MotionClient::new(&session.cdp, ctx, sid_str, timeout);

        let used_motion = if want_human && (motion_supported || input.human == Some(true)) {
            let attempt = if session.claims_mobile {
                let from = (anchor_x, anchor_y);
                let to = (anchor_x - delta_x, anchor_y - delta_y);
                motion.touch_swipe(from, to, input.flick).await.map(|_| ())
            } else {
                async {
                    self.ensure_pointer(&session, &tid, &motion, anchor_x, anchor_y)
                        .await?;
                    if input.ref_id.is_some() || input.selector.is_some() || input.x.is_some() {
                        motion.glide_to(anchor_x, anchor_y, None).await?;
                    }
                    motion.wheel(delta_y, Some(delta_x)).await?;
                    Ok(())
                }
                .await
            };
            match attempt {
                Ok(()) => true,
                Err(e) if e.is_motion_unavailable() => {
                    mark_motion_unsupported(&session, &tid);
                    motion
                        .fallback_wheel(anchor_x, anchor_y, delta_x, delta_y)
                        .await?;
                    false
                }
                Err(e) => return Err(e),
            }
        } else {
            motion
                .fallback_wheel(anchor_x, anchor_y, delta_x, delta_y)
                .await?;
            false
        };

        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "scrolled": { "delta_x": delta_x, "delta_y": delta_y },
            "motion": used_motion,
        }))?))
    }

    async fn act_touch(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let sid_str = sid.as_deref().unwrap_or("");
        let motion = MotionClient::new(&session.cdp, ctx, sid_str, timeout);
        let gesture = input.gesture.as_deref().unwrap_or("tap");

        let reply = match gesture {
            "tap" => {
                let pt = self
                    .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                    .await?;
                let count = input.click_count.unwrap_or(1).max(1);
                match motion
                    .touch_tap(pt.center_x, pt.center_y, pt.target_width, count)
                    .await
                {
                    Ok(ms) => json!({ "gesture": "tap", "duration_ms": ms, "motion": true }),
                    Err(e) if e.is_motion_unavailable() => {
                        motion.fallback_touch_tap(pt.center_x, pt.center_y).await?;
                        json!({ "gesture": "tap", "motion": false })
                    }
                    Err(e) => return Err(e),
                }
            }
            "long_press" => {
                let pt = self
                    .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                    .await?;
                let ms = motion
                    .touch_long_press(pt.center_x, pt.center_y, input.hold_ms)
                    .await?;
                json!({ "gesture": "long_press", "duration_ms": ms })
            }
            "swipe" => {
                let from = self
                    .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                    .await?;
                let to_x = input.to_x.ok_or_else(|| {
                    BrowserError::InvalidInput("touch swipe requires `to_x` and `to_y`".into())
                })?;
                let to_y = input.to_y.ok_or_else(|| {
                    BrowserError::InvalidInput("touch swipe requires `to_x` and `to_y`".into())
                })?;
                let ms = motion
                    .touch_swipe((from.center_x, from.center_y), (to_x, to_y), input.flick)
                    .await?;
                json!({ "gesture": "swipe", "duration_ms": ms })
            }
            "drag" => {
                let from = self
                    .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                    .await?;
                let to_x = input.to_x.ok_or_else(|| {
                    BrowserError::InvalidInput("touch drag requires `to_x` and `to_y`".into())
                })?;
                let to_y = input.to_y.ok_or_else(|| {
                    BrowserError::InvalidInput("touch drag requires `to_x` and `to_y`".into())
                })?;
                let ms = motion
                    .touch_drag((from.center_x, from.center_y), (to_x, to_y), input.hold_ms)
                    .await?;
                json!({ "gesture": "drag", "duration_ms": ms })
            }
            "pinch" => {
                let pt = self
                    .resolve_element_box(ctx, &session, &tid, sid.as_deref(), input, timeout)
                    .await?;
                let scale = input.scale.ok_or_else(|| {
                    BrowserError::InvalidInput("touch pinch requires `scale`".into())
                })?;
                let ms = motion
                    .pinch(pt.center_x, pt.center_y, scale, input.rotation)
                    .await?;
                json!({ "gesture": "pinch", "scale": scale, "duration_ms": ms })
            }
            "orientation" => {
                let angle = input.angle.ok_or_else(|| {
                    BrowserError::InvalidInput(
                        "touch orientation requires `angle` (0, 90, 180, or 270)".into(),
                    )
                })?;
                if !matches!(angle, 0 | 90 | 180 | 270) {
                    return Err(BrowserError::InvalidInput(format!(
                        "orientation angle must be 0, 90, 180, or 270; got {angle}"
                    )));
                }
                motion.set_orientation(angle, input.turn_ms).await?
            }
            other => {
                return Err(BrowserError::InvalidInput(format!(
                    "unknown touch gesture {other:?}; expected tap, long_press, swipe, drag, pinch, or orientation"
                )));
            }
        };

        Ok(ToolResult::text(serde_json::to_string_pretty(&reply)?))
    }

    async fn act_handle_dialog(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            target_id: tid,
            session_id: sid,
            ..
        } = session.active_tab_snapshot()?;
        let accept = input.accept.unwrap_or(true);
        let mut params = json!({ "accept": accept });
        if let Some(ref prompt) = input.text {
            params["promptText"] = json!(prompt);
        }
        // Chrome emits `Page.javascriptDialogClosed` (which clears the state) before replying.
        let handled = session.pending_dialog(&tid);
        session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Page.handleJavaScriptDialog",
                params,
                timeout,
            )
            .await?;
        if let Some(tab) = session.lock_runtime().tabs.get_mut(&tid) {
            tab.pending_dialog = None;
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "accept": accept,
            "handled": handled,
        }))?))
    }

    // ---------------------------------------------------------------- State & Advanced

    async fn act_evaluate(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let expr = input
            .expression
            .as_deref()
            .ok_or_else(|| BrowserError::InvalidInput("evaluate requires `expression`".into()))?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            session_id: sid, ..
        } = session.active_tab_snapshot()?;
        let mut script = Script {
            expression: expr,
            await_promise: input.await_promise.unwrap_or(true),
            like_the_console: false,
        };
        let mut val = eval_script(ctx, &session.cdp, sid.as_deref(), &script, timeout).await;
        // Nothing of a script with a syntax error ran. The same error out of an `eval` in one that
        // did comes with its stack.
        let is_unread = |e: &str| e.contains(TOP_LEVEL_AWAIT) && !e.contains("\n    at ");
        if matches!(&val, Err(BrowserError::Transport(e)) if is_unread(e)) {
            script.like_the_console = true;
            val = eval_script(ctx, &session.cdp, sid.as_deref(), &script, timeout).await;
        }
        Ok(ToolResult::text(serde_json::to_string_pretty(&val?)?))
    }

    async fn act_cookies(
        &self,
        ctx: &Ctx,
        tc: Option<&ToolContext>,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            session_id: sid, ..
        } = session.active_tab_snapshot()?;
        let op = input.op.as_deref().unwrap_or("get");

        match op {
            "get" => {
                let cookies =
                    fetch_cookies(ctx, &session.cdp, sid.as_deref(), input, timeout).await?;
                Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                    "count": cookies.len(),
                    "cookies": cookies,
                }))?))
            }
            "set" => {
                let list = if let Some(ref raw) = input.cookies {
                    match raw {
                        Value::Array(_) => normalize_import_cookies(raw)?,
                        Value::Object(m) if m.contains_key("cookies") => {
                            normalize_import_cookies(raw)?
                        }
                        Value::Object(_) => {
                            normalize_import_cookies(&Value::Array(vec![raw.clone()]))?
                        }
                        _ => {
                            return Err(BrowserError::InvalidInput(
                                "cookies `set` expects a cookie object or array".into(),
                            ));
                        }
                    }
                } else {
                    let name = input.name.as_deref().ok_or_else(|| {
                        BrowserError::InvalidInput(
                            "cookies `set` requires `cookies` or (`name` and `value`)".into(),
                        )
                    })?;
                    let value = input.value.as_deref().ok_or_else(|| {
                        BrowserError::InvalidInput(
                            "cookies `set` requires `cookies` or (`name` and `value`)".into(),
                        )
                    })?;
                    let mut single = Map::new();
                    single.insert("name".into(), json!(name));
                    single.insert("value".into(), json!(value));
                    if let Some(ref u) = input.url {
                        single.insert("url".into(), json!(u));
                    }
                    if let Some(ref d) = input.domain {
                        single.insert("domain".into(), json!(d));
                    }
                    if let Some(ref p) = input.cookie_path {
                        single.insert("path".into(), json!(p));
                    }
                    if let Some(sec) = input.secure {
                        single.insert("secure".into(), json!(sec));
                    }
                    if let Some(ho) = input.http_only {
                        single.insert("httpOnly".into(), json!(ho));
                    }
                    if let Some(ref ss) = input.same_site {
                        single.insert("sameSite".into(), json!(ss));
                    }
                    if let Some(exp) = input.expires {
                        single.insert("expires".into(), json!(exp));
                    }
                    normalize_import_cookies(&Value::Array(vec![Value::Object(single)]))?
                };
                set_cookies(ctx, &session.cdp, sid.as_deref(), &list, timeout).await?;
                Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                    "set": list.len(),
                }))?))
            }
            "delete" => {
                let name = input.name.as_deref().ok_or_else(|| {
                    BrowserError::InvalidInput("cookies `delete` requires `name`".into())
                })?;
                let mut params = Map::new();
                params.insert("name".into(), json!(name));
                if let Some(ref u) = input.url {
                    params.insert("url".into(), json!(u));
                }
                if let Some(ref d) = input.domain {
                    params.insert("domain".into(), json!(d));
                }
                if let Some(ref p) = input.cookie_path {
                    params.insert("path".into(), json!(p));
                }
                session
                    .cdp
                    .call(
                        ctx,
                        sid.as_deref(),
                        "Network.deleteCookies",
                        Value::Object(params),
                        timeout,
                    )
                    .await?;
                Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                    "deleted": name,
                }))?))
            }
            "clear" => {
                if session
                    .cdp
                    .call(
                        ctx,
                        sid.as_deref(),
                        "Network.clearBrowserCookies",
                        json!({}),
                        timeout,
                    )
                    .await
                    .is_err()
                {
                    session
                        .cdp
                        .call(
                            ctx,
                            sid.as_deref(),
                            "Storage.clearCookies",
                            json!({}),
                            timeout,
                        )
                        .await?;
                }
                Ok(ToolResult::text(serde_json::to_string_pretty(
                    &json!({ "cleared": true }),
                )?))
            }
            "export" => {
                let cookies =
                    fetch_cookies(ctx, &session.cdp, sid.as_deref(), input, timeout).await?;
                let payload = Value::Array(cookies.clone());
                if let Some(ref raw_path) = input.path {
                    let resolved = resolve_fs_path(tc, raw_path);
                    write_secret_json(&resolved, &payload)?;
                    Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                        "exported": cookies.len(),
                        "path": resolved,
                    }))?))
                } else {
                    Ok(ToolResult::text(serde_json::to_string_pretty(&payload)?))
                }
            }
            "import" => {
                let list = if let Some(ref raw_path) = input.path {
                    let resolved = resolve_fs_path(tc, raw_path);
                    read_cookies_file(&resolved)?
                } else if let Some(ref raw) = input.cookies {
                    normalize_import_cookies(raw)?
                } else {
                    return Err(BrowserError::InvalidInput(
                        "cookies `import` requires `path` or `cookies`".into(),
                    ));
                };
                set_cookies(ctx, &session.cdp, sid.as_deref(), &list, timeout).await?;
                Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
                    "imported": list.len(),
                }))?))
            }
            other => Err(BrowserError::InvalidInput(format!(
                "unknown cookies op {other:?}; expected get, set, delete, clear, export, or import"
            ))),
        }
    }

    async fn act_storage(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            session_id: sid, ..
        } = session.active_tab_snapshot()?;
        let store_obj = match input.storage_type.as_deref().unwrap_or("local") {
            "session" => "window.sessionStorage",
            _ => "window.localStorage",
        };
        let op = input.op.as_deref().unwrap_or("list");
        let expr = match op {
            "list" => format!(
                "(() => {{ const s = {store_obj}; const out = {{}}; for (let i = 0; i < s.length; i++) {{ const k = s.key(i); out[k] = s.getItem(k); }} return out; }})()"
            ),
            "get" => {
                let key = input
                    .key
                    .as_deref()
                    .or(input.name.as_deref())
                    .ok_or_else(|| {
                        BrowserError::InvalidInput("storage `get` requires `key`".into())
                    })?;
                let k = serde_json::to_string(key)?;
                format!("{store_obj}.getItem({k})")
            }
            "set" => {
                let key = input
                    .key
                    .as_deref()
                    .or(input.name.as_deref())
                    .ok_or_else(|| {
                        BrowserError::InvalidInput("storage `set` requires `key`".into())
                    })?;
                let val = input.value.as_deref().ok_or_else(|| {
                    BrowserError::InvalidInput("storage `set` requires `value`".into())
                })?;
                let k = serde_json::to_string(key)?;
                let v = serde_json::to_string(val)?;
                format!("(() => {{ {store_obj}.setItem({k}, {v}); return true; }})()")
            }
            "remove" => {
                let key = input
                    .key
                    .as_deref()
                    .or(input.name.as_deref())
                    .ok_or_else(|| {
                        BrowserError::InvalidInput("storage `remove` requires `key`".into())
                    })?;
                let k = serde_json::to_string(key)?;
                format!("(() => {{ {store_obj}.removeItem({k}); return true; }})()")
            }
            "clear" => format!("(() => {{ {store_obj}.clear(); return true; }})()"),
            other => {
                return Err(BrowserError::InvalidInput(format!(
                    "unknown storage op {other:?}; expected list, get, set, remove, or clear"
                )));
            }
        };
        let res = eval_js_value(ctx, &session.cdp, sid.as_deref(), &expr, true, timeout).await?;
        Ok(ToolResult::text(serde_json::to_string_pretty(&res)?))
    }

    async fn act_set_headers(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let headers = input.headers.as_ref().ok_or_else(|| {
            BrowserError::InvalidInput("set_headers requires `headers` object".into())
        })?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            session_id: sid, ..
        } = session.active_tab_snapshot()?;
        session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Network.setExtraHTTPHeaders",
                json!({ "headers": headers }),
                timeout,
            )
            .await?;
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "headers_set": headers.len(),
        }))?))
    }

    async fn act_set_viewport(
        &self,
        ctx: &Ctx,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ToolResult> {
        let width = input
            .width
            .ok_or_else(|| BrowserError::InvalidInput("set_viewport requires `width`".into()))?;
        let height = input
            .height
            .ok_or_else(|| BrowserError::InvalidInput("set_viewport requires `height`".into()))?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let ActiveTabInfo {
            session_id: sid, ..
        } = session.active_tab_snapshot()?;
        session
            .cdp
            .call(
                ctx,
                sid.as_deref(),
                "Emulation.setDeviceMetricsOverride",
                json!({
                    "width": width,
                    "height": height,
                    "deviceScaleFactor": input.device_scale_factor.unwrap_or(1.0),
                    "mobile": input.mobile.unwrap_or(session.claims_mobile),
                }),
                timeout,
            )
            .await?;
        Ok(ToolResult::text(serde_json::to_string_pretty(&json!({
            "width": width,
            "height": height,
            "device_scale_factor": input.device_scale_factor.unwrap_or(1.0),
            "mobile": input.mobile.unwrap_or(session.claims_mobile),
        }))?))
    }

    async fn act_cdp(&self, ctx: &Ctx, input: &BrowserIn, timeout: Duration) -> Result<ToolResult> {
        let method = input
            .method
            .as_deref()
            .ok_or_else(|| BrowserError::InvalidInput("cdp requires `method`".into()))?;
        let session = self.resolve_running_session(input.profile.as_deref())?;
        let sid = if input.browser_target == Some(true) {
            None
        } else {
            session.active_tab_snapshot()?.session_id
        };
        let params = input.params.clone().unwrap_or_else(|| json!({}));
        let res = session
            .cdp
            .call(ctx, sid.as_deref(), method, params, timeout)
            .await?;
        Ok(ToolResult::text(serde_json::to_string_pretty(&res)?))
    }

    // ---------------------------------------------------------------- Internal motion / resolution helpers

    async fn ensure_pointer(
        &self,
        session: &ProfileSession,
        tid: &str,
        motion: &MotionClient<'_>,
        hint_x: f64,
        hint_y: f64,
    ) -> Result<()> {
        let already = session
            .lock_runtime()
            .tabs
            .get(tid)
            .is_some_and(|t| t.pointer_active);
        if already {
            return Ok(());
        }
        // Start slightly offset from the target so the first glide has a natural curve.
        let origin_x = if (hint_x - DEFAULT_POINTER_ORIGIN.0).abs() > 10.0 {
            DEFAULT_POINTER_ORIGIN.0
        } else {
            (hint_x + 40.0).max(20.0)
        };
        let origin_y = if (hint_y - DEFAULT_POINTER_ORIGIN.1).abs() > 10.0 {
            DEFAULT_POINTER_ORIGIN.1
        } else {
            (hint_y + 40.0).max(20.0)
        };
        motion
            .create_pointer(origin_x, origin_y, None, None)
            .await?;
        if let Some(tab) = session.lock_runtime().tabs.get_mut(tid) {
            tab.pointer_active = true;
            tab.pointer_pos = (origin_x, origin_y);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn perform_click(
        &self,
        ctx: &Ctx,
        session: &ProfileSession,
        tid: &str,
        sid: Option<&str>,
        x: f64,
        y: f64,
        target_width: Option<f64>,
        button: &str,
        click_count: u8,
        use_motion: bool,
        timeout: Duration,
    ) -> Result<bool> {
        let motion = MotionClient::new(&session.cdp, ctx, sid.unwrap_or(""), timeout);
        if use_motion {
            let attempt = if session.claims_mobile {
                motion
                    .touch_tap(x, y, target_width, click_count)
                    .await
                    .map(|_| ())
            } else {
                async {
                    self.ensure_pointer(session, tid, &motion, x, y).await?;
                    motion.glide_to(x, y, target_width).await?;
                    motion.tap(button, click_count).await?;
                    Ok(())
                }
                .await
            };
            match attempt {
                Ok(()) => {
                    update_pointer_pos(session, tid, (x, y));
                    return Ok(true);
                }
                Err(e) if e.is_motion_unavailable() => {
                    mark_motion_unsupported(session, tid);
                }
                Err(e) => return Err(e),
            }
        }
        motion.fallback_click(x, y, button, click_count).await?;
        update_pointer_pos(session, tid, (x, y));
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    async fn perform_type(
        &self,
        ctx: &Ctx,
        session: &ProfileSession,
        tid: &str,
        sid: Option<&str>,
        text: &str,
        allow_typos: bool,
        use_motion: bool,
        timeout: Duration,
    ) -> Result<bool> {
        let motion = MotionClient::new(&session.cdp, ctx, sid.unwrap_or(""), timeout);
        if use_motion {
            match motion.enter_text(text, allow_typos).await {
                Ok(_) => return Ok(true),
                Err(e) if e.is_motion_unavailable() => {
                    mark_motion_unsupported(session, tid);
                }
                Err(e) => return Err(e),
            }
        }
        motion.fallback_type_text(text).await?;
        Ok(false)
    }

    async fn resolve_element_box(
        &self,
        ctx: &Ctx,
        session: &ProfileSession,
        tid: &str,
        sid: Option<&str>,
        input: &BrowserIn,
        timeout: Duration,
    ) -> Result<ResolvedBox> {
        if let (Some(x), Some(y)) = (input.x, input.y) {
            return Ok(ResolvedBox {
                left: x,
                top: y,
                width: 1.0,
                height: 1.0,
                center_x: x,
                center_y: y,
                target_width: None,
                backend_node_id: None,
            });
        }

        if let Some(ref ref_id) = input.ref_id {
            let backend_id = lookup_ref(session, tid, ref_id)?;
            let _ = session
                .cdp
                .call(
                    ctx,
                    sid,
                    "DOM.scrollIntoViewIfNeeded",
                    json!({ "backendNodeId": backend_id }),
                    timeout,
                )
                .await;

            if let Ok(box_model) = session
                .cdp
                .call(
                    ctx,
                    sid,
                    "DOM.getBoxModel",
                    json!({ "backendNodeId": backend_id }),
                    timeout,
                )
                .await
                && let Some(b) = box_from_model(&box_model, Some(backend_id))
            {
                return Ok(b);
            }

            // Fallback via DOM.resolveNode + getBoundingClientRect()
            let rect = call_on_backend_node(
                ctx,
                &session.cdp,
                sid,
                backend_id,
                &format!("function() {{ return ({ELEMENT_RECT_JS})(this); }}"),
                timeout,
            )
            .await?;
            return box_from_rect(&rect, Some(backend_id));
        }

        if let Some(ref sel) = input.selector {
            let sel_json = serde_json::to_string(sel)?;
            let rect = eval_js_value(
                ctx,
                &session.cdp,
                sid,
                &format!(
                    "(() => {{ const e = document.querySelector({sel_json}); if (!e) throw new Error('element not found: ' + {sel_json}); e.scrollIntoView({{ block: 'center', inline: 'center' }}); return ({ELEMENT_RECT_JS})(e); }})()"
                ),
                true,
                timeout,
            )
            .await?;
            return box_from_rect(&rect, None);
        }

        Err(BrowserError::InvalidInput(
            "element target requires `ref`, `selector`, or (`x` and `y`)".into(),
        ))
    }
}

/// The box of an element in the viewport. A hidden element, or one no longer in the page, has
/// none: its all-zero rectangle would send a click to the corner of the page.
/// Whether an element is shown.
const ELEMENT_SHOWN_JS: &str = "e => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return s.visibility !== 'hidden' && s.display !== 'none' && (r.width > 0 || r.height > 0) }";

/// Whether the page shows a text; case and spacing do not count, for styles change both.
const TEXT_SHOWN_JS: &str = "t => { const n = s => s.toLowerCase().replace(/\\s+/g, ' ').trim(); return Boolean(document.body) && n(document.body.innerText).includes(n(t)) }";

/// Most requests followed at once to tell whether a page has settled.
const MAX_IN_FLIGHT: usize = 1000;

/// How long nothing may be loading for a page to count as settled.
const SETTLED_AFTER: Duration = Duration::from_millis(500);

const ELEMENT_RECT_JS: &str = "e => { if (!e.isConnected) throw new Error('the element was removed from the page'); if (!e.getClientRects().length) throw new Error('the element is not shown (hidden, or removed from the page)'); const r = e.getBoundingClientRect(); return { left: r.left, top: r.top, width: r.width, height: r.height }; }";

struct ResolvedBox {
    left: f64,
    top: f64,
    width: f64,
    height: f64,
    center_x: f64,
    center_y: f64,
    target_width: Option<f64>,
    backend_node_id: Option<i64>,
}

fn box_from_model(val: &Value, backend_node_id: Option<i64>) -> Option<ResolvedBox> {
    let model = val.get("model")?;
    let quad = model
        .get("border")
        .or_else(|| model.get("content"))
        .and_then(Value::as_array)?;
    if quad.len() < 8 {
        return None;
    }
    let xs: [f64; 4] = [
        quad[0].as_f64()?,
        quad[2].as_f64()?,
        quad[4].as_f64()?,
        quad[6].as_f64()?,
    ];
    let ys: [f64; 4] = [
        quad[1].as_f64()?,
        quad[3].as_f64()?,
        quad[5].as_f64()?,
        quad[7].as_f64()?,
    ];
    let min_x = xs.into_iter().fold(f64::INFINITY, f64::min);
    let max_x = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let min_y = ys.into_iter().fold(f64::INFINITY, f64::min);
    let max_y = ys.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let width = (max_x - min_x).max(0.0);
    let height = (max_y - min_y).max(0.0);
    Some(ResolvedBox {
        left: min_x,
        top: min_y,
        width,
        height,
        center_x: min_x + width / 2.0,
        center_y: min_y + height / 2.0,
        target_width: (width > 0.0).then_some(width),
        backend_node_id,
    })
}

fn box_from_rect(rect: &Value, backend_node_id: Option<i64>) -> Result<ResolvedBox> {
    let left = rect
        .get("left")
        .and_then(Value::as_f64)
        .ok_or_else(|| BrowserError::Transport("element rect missing `left`".into()))?;
    let top = rect
        .get("top")
        .and_then(Value::as_f64)
        .ok_or_else(|| BrowserError::Transport("element rect missing `top`".into()))?;
    let width = rect.get("width").and_then(Value::as_f64).unwrap_or(0.0);
    let height = rect.get("height").and_then(Value::as_f64).unwrap_or(0.0);
    Ok(ResolvedBox {
        left,
        top,
        width,
        height,
        center_x: left + width / 2.0,
        center_y: top + height / 2.0,
        target_width: (width > 0.0).then_some(width),
        backend_node_id,
    })
}

/// How the error about a ref the last snapshot did not give starts.
const UNKNOWN_REF: &str = "unknown element ref";

fn lookup_ref(session: &ProfileSession, tid: &str, raw_ref: &str) -> Result<i64> {
    let trimmed = raw_ref.trim();
    let normalized = if trimmed.starts_with('@') {
        trimmed.to_owned()
    } else {
        format!("@{trimmed}")
    };
    session
        .lock_runtime()
        .tabs
        .get(tid)
        .and_then(|t| t.refs.get(&normalized).copied())
        .ok_or_else(|| {
            BrowserError::InvalidInput(format!(
                "{UNKNOWN_REF} {raw_ref:?}; run `snapshot` first to refresh @eN refs"
            ))
        })
}

fn update_pointer_pos(session: &ProfileSession, tid: &str, pos: (f64, f64)) {
    if let Some(tab) = session.lock_runtime().tabs.get_mut(tid) {
        tab.pointer_pos = pos;
    }
}

fn mark_motion_unsupported(session: &ProfileSession, tid: &str) {
    if let Some(tab) = session.lock_runtime().tabs.get_mut(tid) {
        tab.motion_supported = false;
        tab.pointer_active = false;
    }
}

// ---------------------------------------------------------------- CDP helpers & event hook

async fn attach_initial_page(
    ctx: &Ctx,
    cdp: &CdpClient,
    runtime: &Arc<Mutex<SessionRuntimeState>>,
    timeout: Duration,
    motion_supported: bool,
) -> Result<()> {
    let targets = cdp
        .call(ctx, None, "Target.getTargets", json!({}), timeout)
        .await;
    let mut page_target: Option<(String, String, String)> = None;
    if let Ok(res) = targets {
        if let Some(arr) = res.get("targetInfos").and_then(Value::as_array) {
            for info in arr {
                if info.get("type").and_then(Value::as_str) == Some("page")
                    && let Some(tid) = info.get("targetId").and_then(Value::as_str)
                {
                    let url = info
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let title = info
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    page_target = Some((tid.to_owned(), url, title));
                    break;
                }
            }
        }
        if page_target.is_none() {
            let created = cdp
                .call(
                    ctx,
                    None,
                    "Target.createTarget",
                    json!({ "url": "about:blank" }),
                    timeout,
                )
                .await?;
            if let Some(tid) = created.get("targetId").and_then(Value::as_str) {
                page_target = Some((tid.to_owned(), "about:blank".into(), String::new()));
            }
        }
    }

    if let Some((tid, url, title)) = page_target {
        let tab = TabState::new(tid.clone(), String::new(), url, title, motion_supported);
        attach_page_target(ctx, cdp, runtime, tab, timeout).await?;
        runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_tab = Some(tid);
    } else {
        // Direct page-level WebSocket endpoint (no Target domain).
        enable_page_domains(ctx, cdp, None, timeout).await;
        let mut rt = runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        rt.tabs.insert(
            "page".into(),
            TabState::new(
                "page".into(),
                String::new(),
                String::new(),
                String::new(),
                motion_supported,
            ),
        );
        rt.active_tab = Some("page".into());
    }
    Ok(())
}

/// Attaches to the target of `tab` and registers it, before its first event; returns the session.
async fn attach_page_target(
    ctx: &Ctx,
    cdp: &CdpClient,
    runtime: &Mutex<SessionRuntimeState>,
    mut tab: TabState,
    timeout: Duration,
) -> Result<String> {
    let attached = cdp
        .call(
            ctx,
            None,
            "Target.attachToTarget",
            json!({ "targetId": tab.target_id, "flatten": true }),
            timeout,
        )
        .await?;
    let sid = attached
        .get("sessionId")
        .and_then(Value::as_str)
        .ok_or_else(|| BrowserError::Transport("Target.attachToTarget missing `sessionId`".into()))?
        .to_owned();
    tab.session_id.clone_from(&sid);
    runtime
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .tabs
        .insert(tab.target_id.clone(), tab);
    enable_page_domains(ctx, cdp, Some(&sid), timeout).await;
    Ok(sid)
}

async fn enable_page_domains(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    timeout: Duration,
) {
    let short = timeout.min(Duration::from_secs(5));
    let enable = [
        "Page.enable",
        "Runtime.enable",
        "Network.enable",
        "DOM.enable",
        "Accessibility.enable",
        "Log.enable",
    ]
    .map(|method| cdp.call(ctx, session_id, method, json!({}), short));
    futures::future::join_all(enable).await;
}

fn build_event_hook(runtime: Arc<Mutex<SessionRuntimeState>>) -> EventHook {
    Arc::new(move |ev: &CdpEvent| {
        let mut rt = runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cap = rt.max_log_entries.max(1);

        if ev.method == "Target.targetDestroyed"
            && let Some(tid) = ev.params.get("targetId").and_then(Value::as_str)
        {
            rt.remove_tab(tid);
            return;
        }
        // Without target discovery this is all that tells of a tab closed by its page or user.
        if ev.method == "Target.detachedFromTarget"
            && let Some(sid) = ev.params.get("sessionId").and_then(Value::as_str)
        {
            let gone = rt.tabs.values().find(|t| t.session_id == sid);
            if let Some(tid) = gone.map(|t| t.target_id.clone()) {
                rt.remove_tab(&tid);
            }
            return;
        }

        let Some(tab) = rt.tab_for_event_mut(ev.session_id.as_deref()) else {
            return;
        };

        match ev.method.as_str() {
            "Runtime.consoleAPICalled" => {
                let level = ev
                    .params
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("log")
                    .to_owned();
                let text = ev
                    .params
                    .get("args")
                    .and_then(Value::as_array)
                    .map(|args| {
                        args.iter()
                            .map(format_remote_arg)
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default();
                let timestamp = ev.params.get("timestamp").and_then(Value::as_f64);
                push_bounded(
                    &mut tab.console,
                    ConsoleEntry {
                        level,
                        text,
                        url: None,
                        line: None,
                        timestamp,
                    },
                    cap,
                );
            }
            "Runtime.exceptionThrown" => {
                let details = &ev.params["exceptionDetails"];
                let desc = details
                    .pointer("/exception/description")
                    .and_then(Value::as_str)
                    .or_else(|| details.get("text").and_then(Value::as_str))
                    .unwrap_or("uncaught exception")
                    .to_owned();
                push_bounded(
                    &mut tab.console,
                    ConsoleEntry {
                        level: "exception".into(),
                        text: desc,
                        url: details
                            .get("url")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        line: details.get("lineNumber").and_then(Value::as_i64),
                        timestamp: ev.params.get("timestamp").and_then(Value::as_f64),
                    },
                    cap,
                );
            }
            "Log.entryAdded" => {
                let entry = &ev.params["entry"];
                push_bounded(
                    &mut tab.console,
                    ConsoleEntry {
                        level: entry
                            .get("level")
                            .and_then(Value::as_str)
                            .unwrap_or("info")
                            .to_owned(),
                        text: entry
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        url: entry.get("url").and_then(Value::as_str).map(str::to_owned),
                        line: entry.get("lineNumber").and_then(Value::as_i64),
                        timestamp: entry.get("timestamp").and_then(Value::as_f64),
                    },
                    cap,
                );
            }
            "Network.requestWillBeSent" => {
                let req_id = ev
                    .params
                    .get("requestId")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                // A redirect goes on under the same id; its response comes only here.
                if let Some(resp) = ev.params.get("redirectResponse")
                    && let Some(entry) = last_request(&mut tab.network, &req_id)
                {
                    entry.record_response(resp);
                }
                let url = ev
                    .params
                    .pointer("/request/url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let method = ev
                    .params
                    .pointer("/request/method")
                    .and_then(Value::as_str)
                    .unwrap_or("GET")
                    .to_owned();
                let resource_type = ev
                    .params
                    .get("type")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                // These stay open, or nothing on the page waits for them.
                let aside = ["EventSource", "WebSocket", "Ping", "Media", "Prefetch"];
                if tab.in_flight.len() < MAX_IN_FLIGHT
                    && resource_type.as_deref().is_none_or(|t| !aside.contains(&t))
                {
                    tab.in_flight.insert(req_id.clone(), url.clone());
                }
                push_bounded(
                    &mut tab.network,
                    NetworkEntry {
                        request_id: req_id,
                        method,
                        url,
                        resource_type,
                        status: None,
                        status_text: None,
                        mime_type: None,
                        encoded_data_length: None,
                        error_text: None,
                    },
                    cap,
                );
            }
            "Network.responseReceived" => {
                let id = ev.params.get("requestId").and_then(Value::as_str);
                // Not at its end, which never comes for a body the page does not read.
                tab.in_flight.remove(id.unwrap_or_default());
                if let Some(req_id) = id
                    && let Some(entry) = last_request(&mut tab.network, req_id)
                {
                    entry.record_response(&ev.params["response"]);
                }
            }
            "Network.loadingFinished" => {
                let id = ev.params.get("requestId").and_then(Value::as_str);
                tab.in_flight.remove(id.unwrap_or_default());
                if let Some(req_id) = id
                    && let Some(entry) = last_request(&mut tab.network, req_id)
                {
                    entry.encoded_data_length =
                        ev.params.get("encodedDataLength").and_then(Value::as_f64);
                }
            }
            "Network.loadingFailed" => {
                let id = ev.params.get("requestId").and_then(Value::as_str);
                tab.in_flight.remove(id.unwrap_or_default());
                if let Some(req_id) = id
                    && let Some(entry) = last_request(&mut tab.network, req_id)
                {
                    entry.error_text = ev
                        .params
                        .get("errorText")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
            }
            "Page.javascriptDialogOpening" => {
                tab.pending_dialog = Some(DialogState {
                    dialog_type: ev
                        .params
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("alert")
                        .to_owned(),
                    message: ev
                        .params
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    default_prompt: ev
                        .params
                        .get("defaultPrompt")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    url: ev
                        .params
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                });
            }
            "Page.javascriptDialogClosed" => {
                tab.pending_dialog = None;
            }
            "Page.frameNavigated" => {
                let is_top = ev
                    .params
                    .pointer("/frame/parentId")
                    .and_then(Value::as_str)
                    .is_none();
                if is_top {
                    if let Some(url) = ev.params.pointer("/frame/url").and_then(Value::as_str) {
                        tab.url = url.to_owned();
                    }
                    // Node ids start over in a new document: an old ref would name another element.
                    tab.refs.clear();
                    // Of the requests before it only its own goes on.
                    let own = ev.params.pointer("/frame/loaderId").and_then(Value::as_str);
                    tab.in_flight.retain(|id, _| Some(id.as_str()) == own);
                    tab.document += 1;
                    tab.crashed = false;
                    // A dialog goes with its page.
                    tab.pending_dialog = None;
                }
            }
            "Inspector.targetCrashed" => {
                tab.crashed = true;
                tab.pending_dialog = None;
            }
            _ => {}
        }
    })
}

/// The latest entry of request `id`.
fn last_request<'a>(
    network: &'a mut VecDeque<NetworkEntry>,
    id: &str,
) -> Option<&'a mut NetworkEntry> {
    network.iter_mut().rev().find(|e| e.request_id == id)
}

fn push_bounded<T>(buf: &mut VecDeque<T>, item: T, cap: usize) {
    while buf.len() >= cap {
        buf.pop_front();
    }
    buf.push_back(item);
}

fn format_remote_arg(v: &Value) -> String {
    if let Some(val) = v.get("value") {
        return match val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
    }
    if let Some(desc) = v.get("description").and_then(Value::as_str) {
        return desc.to_owned();
    }
    v.get("type")
        .and_then(Value::as_str)
        .unwrap_or("undefined")
        .to_owned()
}

/// Resolves once a JavaScript dialog is open on `target_id`; never resolves after the event stream closes.
async fn dialog_opened(
    session: &ProfileSession,
    events: &mut tokio::sync::broadcast::Receiver<CdpEvent>,
    target_id: &str,
) {
    loop {
        match events.recv().await {
            Ok(ev) if ev.method != "Page.javascriptDialogOpening" => {}
            Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                if session.pending_dialog(target_id).is_some() {
                    return;
                }
            }
            Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                std::future::pending::<()>().await;
            }
        }
    }
}

/// How far a document has to load before a navigation counts as done.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WaitUntil {
    None,
    DomContentLoaded,
    Load,
}

impl WaitUntil {
    fn parse(raw: Option<&str>) -> Self {
        match raw {
            Some("none") => Self::None,
            Some("domcontentloaded") => Self::DomContentLoaded,
            _ => Self::Load,
        }
    }
}

/// What a page is, for the caller of a wait that failed: its address, state and first text, and
/// what it has of what was waited for.
async fn page_now(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    input: &BrowserIn,
) -> String {
    let (selector, text) = (json!(input.selector), json!(input.text));
    let ask = format!(
        "(() => {{ const sel = {selector}, text = {text}, body = document.body;\
         const found = sel ? [...document.querySelectorAll(sel)] : [];\
         const label = e => ['placeholder', 'aria-label', 'value', 'title']\
         .some(a => (e.getAttribute(a) || '').toLowerCase().includes(text.toLowerCase()));\
         return {{ url: location.href, title: document.title, state: document.readyState,\
         found: found.length, shown: found.filter({ELEMENT_SHOWN_JS}).length,\
         labels: text ? [...document.querySelectorAll('[placeholder],[aria-label],[value],[title]')].filter(label).length : 0,\
         frames: document.querySelectorAll('iframe').length,\
         text: body ? body.innerText.replace(/\\s+/g, ' ').trim().slice(0, 300) : '' }} }})()"
    );
    let limit = Duration::from_secs(2);
    let Ok(page) = eval_js_value(ctx, cdp, session_id, &ask, false, limit).await else {
        return "The page does not answer: its scripts are busy or another page is loading".into();
    };
    let get = |key: &str| page[key].as_str().unwrap_or_default().to_owned();
    let count = |key: &str| page[key].as_u64().unwrap_or_default();
    let mut out = format!(
        "Page now: {} {:?}, {}",
        get("url"),
        get("title"),
        get("state")
    );
    if input.selector.is_some() && input.expression.is_none() {
        let _ = match (count("found"), count("shown")) {
            (0, _) => write!(out, "; no element matches the selector"),
            (1, 0) => write!(out, "; 1 element matches, none visible"),
            (n, 0) => write!(out, "; {n} elements match, none visible"),
            (n, shown) => write!(out, "; {n} match, {shown} visible"),
        };
    }
    if count("labels") > 0 {
        let _ = write!(
            out,
            "; the text is only in the placeholder, label or value of {} element(s): wait for a selector",
            count("labels")
        );
    }
    if count("frames") > 0 {
        let _ = write!(out, "; {} iframe(s), not searched", count("frames"));
    }
    let _ = match get("text") {
        text if text.is_empty() => write!(out, "; no visible text"),
        text => write!(out, "; its text starts: {text:?}"),
    };
    out
}

/// Opens `url` in a new tab that shows `about:blank`, which leaves the tab's history; whether
/// the page loaded as far as asked.
async fn open_in_blank_tab(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: &str,
    url: &str,
    input: &BrowserIn,
    timeout: Duration,
) -> Result<bool> {
    let sid = Some(session_id);
    let until = WaitUntil::parse(input.wait_until.as_deref());
    let mut events = cdp.subscribe();
    let nav = cdp
        .call(ctx, sid, "Page.navigate", json!({ "url": url }), timeout)
        .await?;
    if let Some(e) = nav.get("errorText").and_then(Value::as_str)
        && !e.is_empty()
    {
        return Err(BrowserError::Transport(e.to_owned()));
    }
    let start = Instant::now();
    // Without a loader the URL led elsewhere in the blank document.
    if let Some(loader) = nav.get("loaderId") {
        // The reply comes a moment before the page is there, and the blank one may still come.
        let shown = page_event(&mut events, sid, |ev| {
            ev.method == "Page.frameNavigated"
                && ev.params.pointer("/frame/loaderId") == Some(loader)
        });
        tokio::select! {
            _ = tokio::time::timeout(timeout, shown) => {}
            () = ctx.done() => return Err(BrowserError::Cancelled),
        }
        // Refused while the page still takes the place of the blank one, a few milliseconds.
        for _ in 0..50 {
            let reset = cdp.call(ctx, sid, "Page.resetNavigationHistory", json!({}), timeout);
            match reset.await {
                Err(BrowserError::CdpProtocol { code: -32000, .. }) => {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                _ => break,
            }
        }
    }
    let left = timeout.saturating_sub(start.elapsed());
    Ok(wait_for_document(ctx, cdp, &mut events, sid, until, left).await)
}

/// Waits until the committed document of a page has loaded as far as `until`; `false` when it had
/// not within `timeout`, or the page went away.
///
/// It asks the document itself: a load event may be the one of the previous document, or have
/// come before anyone listened.
async fn wait_for_document(
    ctx: &Ctx,
    cdp: &CdpClient,
    events: &mut tokio::sync::broadcast::Receiver<CdpEvent>,
    session_id: Option<&str>,
    until: WaitUntil,
    timeout: Duration,
) -> bool {
    if until == WaitUntil::None {
        return true;
    }
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || ctx.err().is_some() {
            return false;
        }
        match eval_js_value(ctx, cdp, session_id, "document.readyState", false, left).await {
            Ok(state) => match state.as_str() {
                Some("loading") => {}
                Some("interactive") if until == WaitUntil::Load => {}
                _ => return true,
            },
            // The document is being replaced.
            Err(BrowserError::CdpProtocol { code: -32000, .. }) => {}
            Err(_) => return false,
        }
        let progress = page_event(events, session_id, |ev| {
            matches!(
                ev.method.as_str(),
                "Page.loadEventFired" | "Page.domContentEventFired"
            )
        });
        // The events are a hint to ask at once; without them ask from time to time.
        let _ = tokio::time::timeout(left.min(Duration::from_millis(500)), progress).await;
    }
}

/// [`wait_for_document`] after a command that only starts a navigation: first waits until the
/// page shows the other document.
async fn wait_for_commit(
    ctx: &Ctx,
    cdp: &CdpClient,
    events: &mut tokio::sync::broadcast::Receiver<CdpEvent>,
    session_id: Option<&str>,
    until: WaitUntil,
    timeout: Duration,
) -> bool {
    if until == WaitUntil::None {
        return true;
    }
    let start = Instant::now();
    let committed = page_event(events, session_id, |ev| match ev.method.as_str() {
        "Page.frameNavigated" => ev.params.pointer("/frame/parentId").is_none(),
        "Page.navigatedWithinDocument" => true,
        _ => false,
    });
    let committed = tokio::select! {
        res = tokio::time::timeout(timeout, committed) => res == Ok(true),
        () = ctx.done() => false,
    };
    committed
        && wait_for_document(
            ctx,
            cdp,
            events,
            session_id,
            until,
            timeout.saturating_sub(start.elapsed()),
        )
        .await
}

/// Waits for an event of `session_id` that `wanted` accepts, or for events having been missed;
/// `false` when the connection closed.
async fn page_event(
    events: &mut tokio::sync::broadcast::Receiver<CdpEvent>,
    session_id: Option<&str>,
    wanted: impl Fn(&CdpEvent) -> bool,
) -> bool {
    use tokio::sync::broadcast::error::RecvError;
    loop {
        match events.recv().await {
            Ok(ev) if ev.session_id.as_deref() == session_id && wanted(&ev) => return true,
            Ok(_) => {}
            Err(RecvError::Lagged(_)) => return true,
            Err(RecvError::Closed) => return false,
        }
    }
}

async fn eval_js_value(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    expression: &str,
    await_promise: bool,
    timeout: Duration,
) -> Result<Value> {
    let script = Script {
        expression,
        await_promise,
        like_the_console: false,
    };
    eval_script(ctx, cdp, session_id, &script, timeout).await
}

/// What Chrome says of a script with an `await` outside any function.
const TOP_LEVEL_AWAIT: &str = "await is only valid in async functions";

struct Script<'a> {
    expression: &'a str,
    await_promise: bool,
    /// As in the console of the developer tools: with top-level `await`.
    like_the_console: bool,
}

async fn eval_script(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    script: &Script<'_>,
    timeout: Duration,
) -> Result<Value> {
    let res = cdp
        .call(
            ctx,
            session_id,
            "Runtime.evaluate",
            json!({
                "expression": script.expression,
                "returnByValue": true,
                "awaitPromise": script.await_promise || script.like_the_console,
                "replMode": script.like_the_console,
                // An endless loop would hang the page for every later action too.
                "timeout": u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            }),
            timeout,
        )
        .await?;
    extract_eval_result(&res)
}

async fn call_on_backend_node(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    backend_node_id: i64,
    function_declaration: &str,
    timeout: Duration,
) -> Result<Value> {
    let resolved = cdp
        .call(
            ctx,
            session_id,
            "DOM.resolveNode",
            json!({ "backendNodeId": backend_node_id }),
            timeout,
        )
        .await?;
    let object_id = resolved
        .pointer("/object/objectId")
        .and_then(Value::as_str)
        .ok_or_else(|| BrowserError::Transport("DOM.resolveNode missing objectId".into()))?;
    let res = cdp
        .call(
            ctx,
            session_id,
            "Runtime.callFunctionOn",
            json!({
                "objectId": object_id,
                "functionDeclaration": function_declaration,
                "returnByValue": true,
                "awaitPromise": true,
            }),
            timeout,
        )
        .await?;
    extract_eval_result(&res)
}

fn extract_eval_result(res: &Value) -> Result<Value> {
    if let Some(ex) = res.get("exceptionDetails") {
        let msg = ex
            .pointer("/exception/description")
            .and_then(Value::as_str)
            .or_else(|| ex.get("text").and_then(Value::as_str))
            .unwrap_or("JavaScript exception");
        return Err(BrowserError::Transport(format!("JS exception: {msg}")));
    }
    let result = &res["result"];
    if let Some(val) = result.get("value") {
        return Ok(val.clone());
    }
    if let Some(unserializable) = result.get("unserializableValue") {
        return Ok(unserializable.clone());
    }
    if let Some(desc) = result.get("description") {
        return Ok(desc.clone());
    }
    Ok(Value::Null)
}

async fn read_location_title(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    timeout: Duration,
) -> Option<(String, String)> {
    let val = eval_js_value(
        ctx,
        cdp,
        session_id,
        "({ url: location.href, title: document.title })",
        false,
        timeout.min(Duration::from_secs(3)),
    )
    .await
    .ok()?;
    let url = val.get("url").and_then(Value::as_str)?.to_owned();
    let title = val
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    Some((url, title))
}

async fn fetch_cookies(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    input: &BrowserIn,
    timeout: Duration,
) -> Result<Vec<Value>> {
    let raw = if let Some(ref urls) = input.urls {
        cdp.call(
            ctx,
            session_id,
            "Network.getCookies",
            json!({ "urls": urls }),
            timeout,
        )
        .await?
    } else {
        match cdp
            .call(ctx, session_id, "Storage.getCookies", json!({}), timeout)
            .await
        {
            Ok(v) => v,
            Err(_) => {
                cdp.call(ctx, session_id, "Network.getCookies", json!({}), timeout)
                    .await?
            }
        }
    };
    let mut cookies = raw
        .get("cookies")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(ref domain) = input.domain {
        let needle = domain.trim().trim_start_matches('.').to_ascii_lowercase();
        cookies.retain(|c| {
            c.get("domain")
                .and_then(Value::as_str)
                .map(|d| d.trim_start_matches('.').to_ascii_lowercase())
                .is_some_and(|d| d == needle || d.ends_with(&format!(".{needle}")))
        });
    }
    Ok(cookies)
}

async fn set_cookies(
    ctx: &Ctx,
    cdp: &CdpClient,
    session_id: Option<&str>,
    cookies: &[Value],
    timeout: Duration,
) -> Result<()> {
    let params = json!({ "cookies": cookies });
    if cdp
        .call(
            ctx,
            session_id,
            "Storage.setCookies",
            params.clone(),
            timeout,
        )
        .await
        .is_err()
    {
        cdp.call(ctx, session_id, "Network.setCookies", params, timeout)
            .await?;
    }
    Ok(())
}

fn resolve_fs_path(tc: Option<&ToolContext>, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(wd) = tc.and_then(|c| c.working_dir.as_deref()) {
        wd.join(p)
    } else {
        p.to_path_buf()
    }
}

fn parse_webrtc(raw: &str) -> Result<WebRtcMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(WebRtcMode::Auto),
        "block" => Ok(WebRtcMode::Block),
        "tcp_only" | "tcponly" | "tcp-only" => Ok(WebRtcMode::TcpOnly),
        other => Err(BrowserError::InvalidInput(format!(
            "invalid webrtc mode {other:?}; expected auto, block, or tcp_only"
        ))),
    }
}

fn format_webrtc(mode: WebRtcMode) -> &'static str {
    match mode {
        WebRtcMode::Auto => "auto",
        WebRtcMode::Block => "block",
        WebRtcMode::TcpOnly => "tcp_only",
    }
}

fn parse_screen_mode(raw: &str) -> Result<ScreenStrategy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "profile" => Ok(ScreenStrategy::Profile),
        "cap_to_host" | "captohost" | "cap-to-host" => Ok(ScreenStrategy::CapToHost),
        "use_host" | "usehost" | "use-host" => Ok(ScreenStrategy::UseHost),
        other => Err(BrowserError::InvalidInput(format!(
            "invalid screen_mode {other:?}; expected profile, cap_to_host, or use_host"
        ))),
    }
}

fn redact_proxy_url(raw: &str) -> String {
    let Ok(mut u) = Url::parse(raw) else {
        return raw.to_owned();
    };
    if !u.username().is_empty() || u.password().is_some() {
        let _ = u.set_username("***");
        let _ = u.set_password(Some("***"));
    }
    u.to_string()
}

/// Chromium launch args: `BrowserOptions.extra_args`, then the per-call `extra_args`, then the
/// trusted-CA flags.
fn launch_args(opts: &BrowserOptions, input: &BrowserIn, tls: &ResolvedTrustedCa) -> Vec<String> {
    let call_args = input.extra_args.as_deref().unwrap_or_default();
    let mut args = Vec::with_capacity(opts.extra_args.len() + call_args.len() + 2);
    args.extend_from_slice(&opts.extra_args);
    args.extend_from_slice(call_args);
    tls.apply_to_launch_args(&mut args);
    args
}

/// Checks `raw_url` against `allowed_origins` and `blocked_origins`.
pub fn check_origin_policy(
    raw_url: &str,
    allowed_origins: &[String],
    blocked_origins: &[String],
) -> Result<()> {
    let trimmed = raw_url.trim();
    if trimmed.eq_ignore_ascii_case("about:blank") {
        return Ok(());
    }
    let parsed = Url::parse(trimmed)?;
    if blocked_origins
        .iter()
        .any(|pat| origin_matches(pat, &parsed))
    {
        return Err(BrowserError::OriginBlocked {
            url: trimmed.to_owned(),
            reason: "matched blocked_origins policy".into(),
        });
    }
    if !allowed_origins.is_empty()
        && !allowed_origins
            .iter()
            .any(|pat| origin_matches(pat, &parsed))
    {
        return Err(BrowserError::OriginBlocked {
            url: trimmed.to_owned(),
            reason: "did not match allowed_origins policy".into(),
        });
    }
    Ok(())
}

fn origin_matches(pattern: &str, url: &Url) -> bool {
    let pat = pattern.trim();
    if pat == "*" {
        return true;
    }
    let Some(host) = url.host_str() else {
        return pat.eq_ignore_ascii_case(url.scheme());
    };
    let host_lc = host.to_ascii_lowercase();

    let (want_scheme, rest) = match pat.split_once("://") {
        Some((scheme, after)) => (Some(scheme.to_ascii_lowercase()), after),
        None => (None, pat),
    };
    if let Some(ref s) = want_scheme
        && !s.eq_ignore_ascii_case(url.scheme())
    {
        return false;
    }

    let authority = rest.split('/').next().unwrap_or(rest);
    let (want_host, want_port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.contains(']') && p.chars().all(|c| c.is_ascii_digit()) => {
            (h.to_ascii_lowercase(), p.parse::<u16>().ok())
        }
        _ => (authority.to_ascii_lowercase(), None),
    };

    if let Some(wp) = want_port
        && url.port_or_known_default() != Some(wp)
    {
        return false;
    }

    if let Some(suffix) = want_host.strip_prefix("*.") {
        host_lc == suffix || host_lc.ends_with(&format!(".{suffix}"))
    } else {
        host_lc == want_host
    }
}

fn trusted_ca_from_input(input: &BrowserIn) -> Option<TrustedCaConfig> {
    if input.trusted_ca.is_none()
        && input.trusted_ca_pem.is_none()
        && input.trusted_ca_spki.is_none()
        && input.ignore_cert_errors.is_none()
    {
        return None;
    }
    let mut cfg = TrustedCaConfig {
        ignore_cert_errors: input.ignore_cert_errors.unwrap_or(false),
        ..TrustedCaConfig::default()
    };
    if let Some(ref items) = input.trusted_ca {
        for item in &items.0 {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.contains("-----BEGIN ") {
                cfg.cert_pems.push(item.clone());
            } else {
                cfg.cert_paths.push(PathBuf::from(trimmed));
            }
        }
    }
    if let Some(ref pem) = input.trusted_ca_pem
        && !pem.trim().is_empty()
    {
        cfg.cert_pems.push(pem.clone());
    }
    if let Some(ref pins) = input.trusted_ca_spki {
        for pin in pins {
            let trimmed = pin.trim();
            if !trimmed.is_empty() {
                cfg.spki_hashes.push(trimmed.to_owned());
            }
        }
    }
    Some(cfg)
}

async fn apply_cdp_ignore_cert_errors(
    ctx: &Ctx,
    cdp: &CdpClient,
    runtime: &Arc<Mutex<SessionRuntimeState>>,
    timeout: Duration,
) {
    let short = timeout.min(Duration::from_secs(5));
    // Prefer browser-level target (applies to every tab/subframe/worker); fallback to active page.
    if cdp
        .call(
            ctx,
            None,
            "Security.setIgnoreCertificateErrors",
            json!({ "ignore": true }),
            short,
        )
        .await
        .is_err()
    {
        let sid = runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_tab()
            .and_then(|t| t.cdp_session().map(str::to_owned));
        let _ = cdp
            .call(
                ctx,
                sid.as_deref(),
                "Security.setIgnoreCertificateErrors",
                json!({ "ignore": true }),
                short,
            )
            .await;
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn options_extra_args_come_first_in_launch_args() {
        let opts = BrowserOptions {
            extra_args: vec!["--opt-a".into(), "--opt-b".into()],
            ..BrowserOptions::default()
        };
        let input = BrowserIn {
            extra_args: Some(vec!["--call-a".into()]),
            ..BrowserIn::default()
        };
        let tls = ResolvedTrustedCa {
            ignore_cert_errors: true,
            ..ResolvedTrustedCa::default()
        };
        let args = launch_args(&opts, &input, &tls);
        assert_eq!(&args[..3], ["--opt-a", "--opt-b", "--call-a"]);
        assert_eq!(args.len(), 4, "{args:?}");
    }

    #[test]
    fn launch_args_without_options_keep_call_args() {
        let input = BrowserIn {
            extra_args: Some(vec!["--call-a".into()]),
            ..BrowserIn::default()
        };
        let args = launch_args(
            &BrowserOptions::default(),
            &input,
            &ResolvedTrustedCa::default(),
        );
        assert_eq!(args, ["--call-a"]);
    }

    #[test]
    fn session_cdp_without_running_session_is_not_connected() {
        let mgr = BrowserManager::new(BrowserOptions::default());
        assert_matches!(mgr.session_cdp(None), Err(BrowserError::NotConnected));
        assert_matches!(mgr.session_tabs(None), Err(BrowserError::NotConnected));
        assert_matches!(
            mgr.session_cdp(Some("work")),
            Err(BrowserError::ProfileNotRunning(p)) if p == "work"
        );
    }
}
