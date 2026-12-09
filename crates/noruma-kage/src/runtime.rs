//! The in-process kage runtime: its own network runtime, the recording proxy, and the state
//! tools share.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use kage_proxy::{Intercept, Traffic, TrafficOptions};
use kage_scan::Scanner;
use noruma_llm::context::Ctx;
use tokio_util::sync::CancellationToken;

use crate::error::{KageError, Result};
use crate::guard::{GateMode, Guard, ScopePolicy};
use crate::tools::api_recover::Artifact;
use crate::tools::hook_reload::HookSlots;
use crate::tools::intruder::Job;
use crate::tools::oast::OastState;

/// Receives short notices for the user (OAST hits); the host typically pushes them to its inbox.
/// Notices never carry data received from the network.
pub type AlertSink = Arc<dyn Fn(String) + Send + Sync>;

/// Interactsh server the `kage_oast_poll` tool registers with.
#[derive(Debug, Clone)]
pub struct OastConfig {
    /// Host (`oast.example.com`) or `http(s)://host[:port]` URL.
    pub server: String,
    /// Sent as the `Authorization` header when set.
    pub token: Option<String>,
    /// Allows the well-known public servers (`oast.pro`, `interact.sh`, ...), which share every
    /// probe with a third party.
    pub allow_public_server: bool,
}

/// Settings of [`KageRuntime::start`].
#[derive(Clone)]
pub struct KageConfig {
    /// Data directory: kage keeps `_index/`, `_blobs/` and `_ca/` here; operator scan rules live
    /// in `_scan_rules/`.
    pub data_dir: PathBuf,
    /// Listen address of the recording proxy (`host:port`; port 0 is refused). On a
    /// non-loopback address the proxy's own upstream connections are address-checked like the
    /// tools' (no private targets outside [`ScopePolicy::allow_private_cidrs`]).
    pub proxy_addr: String,
    /// Worker threads of the kage network runtime.
    pub net_worker_threads: usize,
    /// Hosts tools may target and private networks they may reach; empty refuses everything
    /// but approved public hosts.
    pub scope: ScopePolicy,
    /// Interactsh server; `None` disables `kage_oast_poll`.
    pub oast: Option<OastConfig>,
    /// Receiver of OAST hit notices; `None` leaves hits to `kage_oast_poll`.
    pub alerts: Option<AlertSink>,
    /// Rhai operation budget of each intruder script evaluation.
    pub intruder_max_operations: u64,
}

impl KageConfig {
    /// Defaults: proxy on `127.0.0.1:8080`, 4 network threads, empty scope, no OAST.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            proxy_addr: "127.0.0.1:8080".to_owned(),
            net_worker_threads: 4,
            scope: ScopePolicy::default(),
            oast: None,
            alerts: None,
            intruder_max_operations: 2_000_000,
        }
    }
}

impl fmt::Debug for KageConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KageConfig")
            .field("data_dir", &self.data_dir)
            .field("proxy_addr", &self.proxy_addr)
            .field("net_worker_threads", &self.net_worker_threads)
            .field("scope", &self.scope)
            .field("oast", &self.oast)
            .field("alerts", &self.alerts.is_some())
            .field("intruder_max_operations", &self.intruder_max_operations)
            .finish()
    }
}

/// Flow hosts remembered for permission checks; the cache restarts when full.
const MAX_FLOW_HOSTS: usize = 8192;

/// State every tool reads; owned by [`KageHandle`]s.
pub(crate) struct Shared {
    pub(crate) traffic: Arc<Traffic>,
    pub(crate) net: tokio::runtime::Handle,
    pub(crate) guard: Arc<Guard>,
    pub(crate) proxy_addr: SocketAddr,
    pub(crate) data_dir: PathBuf,
    pub(crate) trace_key: [u8; 32],
    /// Cancelled on shutdown: stops the proxy task, intruder runs and the OAST poller.
    pub(crate) cancel: CancellationToken,
    pub(crate) hooks: Mutex<HookSlots>,
    pub(crate) scanner: RwLock<Arc<Scanner>>,
    pub(crate) jobs: Mutex<BTreeMap<u64, Arc<Mutex<Job>>>>,
    pub(crate) schemas: Mutex<BTreeMap<u64, Artifact>>,
    /// Host of each flow a tool has seen, so permission checks need no store read.
    flow_hosts: Mutex<HashMap<String, String>>,
    /// Ids of jobs, schemas and hooks.
    next_id: AtomicU64,
    pub(crate) oast_cfg: Option<OastConfig>,
    pub(crate) oast: tokio::sync::Mutex<OastState>,
    pub(crate) alerts: Option<AlertSink>,
    pub(crate) intruder_max_operations: u64,
}

impl Shared {
    pub(crate) fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn scanner(&self) -> Arc<Scanner> {
        Arc::clone(&self.scanner.read().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn set_scanner(&self, scanner: Scanner) {
        *self.scanner.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(scanner);
    }

    /// Records the host of flow `id`, whose URL is `url`.
    pub(crate) fn remember_flow(&self, id: &str, url: &str) {
        let Some(host) = crate::tools::flow::host_of(url) else {
            return;
        };
        let mut hosts = lock(&self.flow_hosts);
        if hosts.len() >= MAX_FLOW_HOSTS {
            hosts.clear();
        }
        hosts.insert(id.to_owned(), host);
    }

    /// The host of flow `id`, if a tool has seen the flow.
    pub(crate) fn flow_host(&self, id: &str) -> Option<String> {
        lock(&self.flow_hosts).get(id).cloned()
    }

    pub(crate) fn scan_rules_dir(&self) -> PathBuf {
        self.data_dir.join("_scan_rules")
    }
}

/// Locks `m`; tool state stays usable after a panicking holder, as every update is one
/// assignment or push.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A running kage instance. Dropping it shuts it down like [`Self::shutdown`].
pub struct KageRuntime {
    rt: Option<tokio::runtime::Runtime>,
    handle: KageHandle,
}

/// Cheap clone of a running kage instance, given to tools and to the host.
#[derive(Clone)]
pub struct KageHandle {
    pub(crate) inner: Arc<Shared>,
}

impl fmt::Debug for KageHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KageHandle")
            .field("proxy_addr", &self.inner.proxy_addr)
            .field("data_dir", &self.inner.data_dir)
            .finish_non_exhaustive()
    }
}

impl KageRuntime {
    /// Opens the store in `cfg.data_dir`, binds the proxy and serves it on a dedicated
    /// multi-threaded runtime. Safe to call from inside another tokio runtime.
    pub fn start(cfg: KageConfig) -> Result<Self> {
        let addr = cfg
            .proxy_addr
            .parse::<SocketAddr>()
            .ok()
            .filter(|a| a.port() != 0)
            .ok_or_else(|| {
                KageError::Config("proxy_addr needs host:port with an explicit port".into())
            })?;
        let guard = Guard::new(&cfg.scope)?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(cfg.net_worker_threads.max(1))
            .thread_name("kage-net")
            .enable_all()
            .build()?;
        match init(&rt, cfg, addr, guard) {
            Ok(shared) => Ok(Self {
                rt: Some(rt),
                handle: KageHandle {
                    inner: Arc::new(shared),
                },
            }),
            Err(e) => {
                // Dropping a runtime inside an async context panics.
                rt.shutdown_background();
                Err(e)
            }
        }
    }

    /// A handle for tools and host wiring.
    #[must_use]
    pub fn handle(&self) -> KageHandle {
        self.handle.clone()
    }

    /// Stops the proxy, flushes and closes the store, and stops the network runtime. Blocks
    /// while the store closes: from async code call it in `spawn_blocking`.
    pub fn shutdown(mut self) {
        self.close();
    }

    fn close(&mut self) {
        let Some(rt) = self.rt.take() else { return };
        let s = &self.handle.inner;
        s.cancel.cancel();
        if let Err(e) = s.traffic.close() {
            tracing::warn!(err = %e, "[kage] closing the traffic store failed");
        }
        rt.shutdown_background();
    }
}

impl Drop for KageRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

fn init(
    rt: &tokio::runtime::Runtime,
    cfg: KageConfig,
    addr: SocketAddr,
    guard: Arc<Guard>,
) -> Result<Shared> {
    let _enter = rt.enter();
    let std_listener = std::net::TcpListener::bind(addr)?;
    std_listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(std_listener)?;
    let proxy_addr = listener.local_addr()?;
    guard.deny_listener(proxy_addr);
    let mut opts = TrafficOptions::new(cfg.proxy_addr.clone());
    // A loopback proxy forwards client traffic as sent; one reachable from the network is an
    // open relay, so its upstream connections get the address checks (any host).
    if !proxy_addr.ip().is_loopback() {
        opts.scope_gate = Some(guard.gate(GateMode::Approved));
    }
    let traffic = Traffic::open(&cfg.data_dir, opts)?;
    let mut trace_key = [0u8; 32];
    if let Err(e) = getrandom::fill(&mut trace_key) {
        let _ = traffic.close();
        return Err(KageError::Config(format!(
            "no randomness for the trace key: {e}"
        )));
    }
    let scanner = load_scanner(&cfg.data_dir.join("_scan_rules"));
    let cancel = CancellationToken::new();
    let serve = Arc::clone(&traffic);
    let stop = cancel.clone();
    rt.spawn(async move {
        tokio::select! {
            r = serve.serve_listener(listener) => {
                if let Err(e) = r {
                    tracing::error!(err = %e, "[kage] proxy listener stopped");
                }
            }
            () = stop.cancelled() => {}
        }
    });
    Ok(Shared {
        traffic,
        net: rt.handle().clone(),
        guard,
        proxy_addr,
        data_dir: cfg.data_dir,
        trace_key,
        cancel,
        hooks: Mutex::new(HookSlots::default()),
        scanner: RwLock::new(Arc::new(scanner)),
        jobs: Mutex::new(BTreeMap::new()),
        schemas: Mutex::new(BTreeMap::new()),
        flow_hosts: Mutex::new(HashMap::new()),
        next_id: AtomicU64::new(0),
        oast_cfg: cfg.oast,
        oast: tokio::sync::Mutex::new(OastState::default()),
        alerts: cfg.alerts,
        intruder_max_operations: cfg.intruder_max_operations,
    })
}

/// Built-in scan rules plus the operator's in `dir`; bad operator scripts are logged and skipped.
pub(crate) fn load_scanner(dir: &Path) -> Scanner {
    let (scanner, warnings) = Scanner::with_dir(dir);
    for w in warnings {
        tracing::warn!(warning = %w, "[kage] scan rule skipped");
    }
    scanner
}

impl KageHandle {
    /// The traffic store and proxy.
    #[must_use]
    pub fn traffic(&self) -> &Arc<Traffic> {
        &self.inner.traffic
    }

    /// The proxy's intercept queue.
    #[must_use]
    pub fn intercept(&self) -> &Arc<Intercept> {
        self.inner.traffic.intercept()
    }

    /// The scope guard; [`Guard::set_policy`] changes the scope at run time.
    #[must_use]
    pub fn guard(&self) -> &Arc<Guard> {
        &self.inner.guard
    }

    /// The kage network runtime; start extra listeners (SOCKS5, WireGuard) on it.
    #[must_use]
    pub fn net(&self) -> &tokio::runtime::Handle {
        &self.inner.net
    }

    /// Bound address of the recording proxy.
    #[must_use]
    pub fn proxy_addr(&self) -> SocketAddr {
        self.inner.proxy_addr
    }

    /// PEM certificate of the MITM CA clients must trust.
    #[must_use]
    pub fn ca_cert_path(&self) -> PathBuf {
        self.inner.traffic.ca_cert_path()
    }

    /// Runs `fut` on the kage network runtime, isolated from the caller's runtime; cancelling
    /// `ctx` aborts it.
    pub(crate) async fn run_net<T: Send + 'static>(
        &self,
        ctx: &Ctx,
        fut: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        let mut task = self.inner.net.spawn(fut);
        tokio::select! {
            r = &mut task => r.map_err(|e| KageError::Task(e.to_string()))?,
            () = ctx.done() => {
                task.abort();
                Err(KageError::Cancelled)
            }
        }
    }

    /// Runs a blocking store call off the async workers.
    pub(crate) async fn store<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Traffic) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let traffic = Arc::clone(&self.inner.traffic);
        tokio::task::spawn_blocking(move || f(&traffic))
            .await
            .map_err(|e| KageError::Task(e.to_string()))?
    }
}
