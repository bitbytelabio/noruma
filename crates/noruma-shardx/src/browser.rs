//! Browser launch + lifecycle. Spawns the ShardX engine with the same
//! spoofing flags the desktop launcher uses, plus pre-launch auto-resolve,
//! screen strategy, UDP probe, and the Widevine CDM from Google put into the
//! profile before the engine starts.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;

use crate::auto_resolve::{has_auto_fields, resolve_auto_fields};
use crate::geo::{GeoInfo, geo_check_via};
use crate::profile::{Profile, user_data_dir};
use crate::proxy::{
    ParsedProxy, UdpReach, parse_proxy, probe_proxy, proxy_tls_args, proxy_to_arg_tls,
};
use crate::runtime::Runtime;
use crate::screen::{ScreenStrategy, apply_screen_strategy, default_screen_mode_for};

/// Deterministic non-zero 32-bit FNV-1a of `<id>::<slot>`.
fn noise_seed(id: &str, slot: &str) -> u32 {
    let mut h: u32 = 2166136261;
    for b in format!("{id}::{slot}").bytes() {
        h = (h ^ b as u32).wrapping_mul(16777619);
    }
    if h == 0 { 1 } else { h }
}

/// Add the default noise block when absent, then fill any seed-0 vector with a
/// stable per-profile value — without it every profile shares seed 0 and gets
/// an identical canvas/audio/WebGL fingerprint.
fn apply_noise_seeds(config: &mut serde_json::Value, id: &str) {
    let Some(obj) = config.as_object_mut() else {
        return;
    };
    obj.entry("noise").or_insert_with(|| {
        serde_json::json!({
            "canvas":       { "enabled": false, "seed": 0 },
            "webgl":        { "enabled": false, "seed": 0, "intensity": 0 },
            "audio":        { "enabled": false, "seed": 0 },
            "client_rects": { "enabled": false, "seed": 0, "max_offset": 0 },
            "sensors":      { "enabled": false, "seed": 0 },
            "fonts":        { "enabled": false, "seed": 0 }
        })
    });
    if let Some(noise) = obj.get_mut("noise").and_then(|n| n.as_object_mut()) {
        for (slot, block) in noise.iter_mut() {
            if let Some(b) = block.as_object_mut() {
                let needs = b
                    .get("seed")
                    .and_then(|v| v.as_u64())
                    .map(|n| n == 0)
                    .unwrap_or(true);
                if needs {
                    b.insert("seed".into(), serde_json::Value::from(noise_seed(id, slot)));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WebRtcMode {
    #[default]
    Auto,
    Block,
    TcpOnly,
}

/// Run the engine as another user (Unix, caller must be root). The profile folder is handed to it
/// before the start; nothing may run as this uid while `launch` prepares the profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunAs {
    pub uid: u32,
    pub gid: u32,
}

/// CDP over `--remote-debugging-pipe`: NUL-terminated JSON, the engine reads fd 3 and writes fd 4.
#[cfg(unix)]
pub struct CdpPipe {
    pub to_browser: std::os::fd::OwnedFd,
    pub from_browser: std::os::fd::OwnedFd,
}

#[derive(Default)]
pub struct LaunchOptions {
    pub proxy: Option<String>,
    pub cdp: bool,
    /// With `cdp`: CDP over `--remote-debugging-pipe` instead of a TCP port no other local user can
    /// then reach. Unix only; `cdp_url` stays None, take the ends with
    /// [`BrowserSession::take_cdp_pipe`].
    pub cdp_pipe: bool,
    /// The engine's user; None keeps ours.
    pub run_as: Option<RunAs>,
    pub headless: bool,
    /// With `headless`: one process, about half the memory (a page crash closes the browser).
    pub light: bool,
    /// A window without the browser's idle pages (spare tab process, Gemini, preloaded popups).
    pub lean: bool,
    pub extra_args: Vec<String>,
    /// When `true`, clear the inherited parent environment before applying `env`.
    pub env_clear: bool,
    pub env: Vec<(String, String)>,
    pub webrtc: Option<WebRtcMode>,
    pub webrtc_public_ip: Option<String>,
    /// Override the UDP-probe auto-decision for QUIC.
    pub quic: Option<bool>,
    /// TLS to an HTTP proxy (same port, `https://` to the engine): None = when the TLS check
    /// passes, `Some(true)` = always (the engine refuses a bad certificate itself), `Some(false)` =
    /// never. An engine without the ShardX proxy roots (158.0.8127.36) gets no TLS either way: a
    /// warning for `Some(true)`. An `https://` proxy is always TLS.
    pub proxy_tls: Option<bool>,
    /// Defaults to `CapToHost` on macOS, `UseHost` on Win/Linux. A phone always keeps its own screen.
    pub screen_mode: Option<ScreenStrategy>,
    pub probe_timeout_ms: Option<u64>,
    /// Custom user-data-dir root. Defaults to `<profiles_root>/<id>/`.
    pub user_data_dir: Option<PathBuf>,
    /// When picking a random profile, filter by `navigator.platform` substring.
    pub platform: Option<String>,
    /// Re-pick hardware_concurrency / device_memory / platform_version.
    pub randomize: bool,
    /// Claim the protected-video support a phone has. Mobile profiles only.
    pub android_media: bool,
    /// No profile name in the address bar and the window title.
    pub hide_profile_name: bool,
}

/// A running engine process + the decisions made at launch.
pub struct BrowserSession {
    pub pid: u32,
    pub user_data_dir: PathBuf,
    pub cdp_url: Option<String>,
    pub proxy_udp_ms: Option<u128>,
    /// TLS to the proxy: the engine got `https://`.
    pub proxy_tls: bool,
    pub quic_enabled: bool,
    pub webrtc_mode: WebRtcMode,
    pub geo: Option<GeoInfo>,
    child: Option<Child>,
    stopped: bool,
    #[cfg(unix)]
    cdp_pipe: Option<CdpPipe>,
}

impl BrowserSession {
    /// The CDP pipe ends of a `cdp_pipe` launch; None once taken.
    #[cfg(unix)]
    pub fn take_cdp_pipe(&mut self) -> Option<CdpPipe> {
        self.cdp_pipe.take()
    }

    /// Whether the pipe ends of a `cdp_pipe` launch are still here to take.
    pub fn has_cdp_pipe(&self) -> bool {
        #[cfg(unix)]
        {
            self.cdp_pipe.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Close the engine and return once it has let go of the profile. Idempotent. A session with
    /// CDP is closed the way the launcher closes it, with `Browser.close`; then SIGTERM on Unix;
    /// a kill is the last resort.
    pub async fn stop(&mut self) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        let mut gone = false;
        if let Some(ws) = &self.cdp_url {
            gone =
                close_over_cdp(ws).await && exits_within(&mut child, Duration::from_secs(5)).await;
        }
        #[cfg(unix)]
        if !gone {
            // SAFETY: a plain signal to our own child's pid.
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) };
            gone = exits_within(&mut child, Duration::from_secs(5)).await;
        }
        if !gone {
            let _ = child.kill();
            // Reap so we don't leave a zombie.
            exits_within(&mut child, Duration::from_secs(5)).await;
        }
        // Chromium started elevated on Windows restarts itself without admin rights, so the
        // browser holding the profile is not always our process (as the launcher's watch_lock).
        crate::runtime::wait_profile_released_async(&self.user_data_dir, Duration::from_secs(5))
            .await;
        Ok(())
    }
}

/// Asks the browser to quit with CDP `Browser.close`: it writes out what pages saved and
/// exits, where a kill can lose the last of it (#130). One masked text frame over a plain
/// socket. True when the request went out.
pub(crate) async fn close_over_cdp(ws_url: &str) -> bool {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let Some(rest) = ws_url.strip_prefix("ws://") else {
        return false;
    };
    let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let talk = async {
        let mut sock = tokio::net::TcpStream::connect(host).await.ok()?;
        let hello = format!(
            "GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
             Sec-WebSocket-Key: c2hhcmR4LXNkay1jbG9zZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        sock.write_all(hello.as_bytes()).await.ok()?;
        let mut buf = [0u8; 1024];
        let n = sock.read(&mut buf).await.ok()?;
        if !buf[..n].starts_with(b"HTTP/1.1 101") {
            return None;
        }
        let payload = br#"{"id":1,"method":"Browser.close"}"#;
        let mask = [0x5a, 0x17, 0xc3, 0x8e];
        let mut frame = vec![0x81, 0x80 | payload.len() as u8];
        frame.extend_from_slice(&mask);
        frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        sock.write_all(&frame).await.ok()
    };
    matches!(
        tokio::time::timeout(Duration::from_secs(2), talk).await,
        Ok(Some(()))
    )
}

/// Whether `child` exits within `limit`, polled rather than waited on, so it is still ours.
async fn exits_within(child: &mut Child, limit: Duration) -> bool {
    let until = std::time::Instant::now() + limit;
    loop {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return true;
        }
        if std::time::Instant::now() >= until {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

impl Drop for BrowserSession {
    fn drop(&mut self) {
        if !self.stopped
            && let Some(mut child) = self.child.take()
        {
            let _ = child.kill();
            // Reaped aside: a dead child nobody waits for stays in the process table. Here when
            // the system has no thread left; after the kill that is a short wait.
            let child = Arc::new(std::sync::Mutex::new(child));
            let reap = |child: &std::sync::Mutex<Child>| {
                if let Ok(mut child) = child.lock() {
                    let _ = child.wait();
                }
            };
            let aside = Arc::clone(&child);
            if std::thread::Builder::new()
                .spawn(move || reap(&aside))
                .is_err()
            {
                reap(&child);
            }
        }
    }
}

pub struct Browser {
    runtime: Arc<Runtime>,
}

impl Browser {
    pub fn new(runtime: Arc<Runtime>) -> Self {
        Self { runtime }
    }

    pub async fn launch(
        &self,
        mut profile: Profile,
        opts: LaunchOptions,
    ) -> Result<BrowserSession> {
        self.runtime.install(false).await?;

        let parsed: Option<ParsedProxy> = match &opts.proxy {
            Some(u) => Some(parse_proxy(u)?),
            None => None,
        };

        // ---- pre-launch: UDP probe + TLS choice, auto-resolve, screen strategy ----
        // QUIC takes a relay of either family; WebRTC through it needs IPv4 (#179).
        // SOCKS5 relays UDP by UDP_ASSOCIATE, an HTTP proxy by bound UDP, in TLS or not.
        let mut reach = UdpReach::default();
        let mut use_tls = false;
        let mut route: Option<ParsedProxy> = parsed.clone();
        if let Some(p) = &parsed {
            let ms = opts.probe_timeout_ms.unwrap_or(6000);
            let sticky = self.runtime.proxy_tls_sticky_path();
            // An engine without the ShardX proxy roots refuses https:// to our proxy: plain for it.
            let engine_tls = crate::engine_caps::checks_proxy_roots(&self.runtime.binary_path());
            let probe = probe_proxy(p, opts.proxy_tls, ms, false, Some(&sticky), engine_tls).await;
            if let Some(e) = &probe.tls_error
                && (probe.tls || opts.proxy_tls == Some(true))
            {
                eprintln!("[shardx] TLS to proxy {}: {e}", p.host);
            }
            if let Some(e) = probe
                .udp_error
                .as_ref()
                .filter(|e| Some(*e) != probe.tls_error.as_ref())
            {
                eprintln!("[shardx] UDP probe failed for proxy {}: {e}", p.host);
            }
            reach = probe.udp;
            use_tls = probe.tls;
            // With TLS the SDK's own requests (geo, Widevine) go to the proxy over TLS too.
            if use_tls {
                route = Some(p.via_tls(&sticky));
            }
        }

        let mut geo: Option<GeoInfo> = None;
        if has_auto_fields(&profile.config) {
            geo = resolve_auto_fields(&mut profile.config, route.as_ref()).await;
        }

        // A phone keeps its own screen whatever the option says, as in the launcher (#131).
        let mode = if profile.claims_mobile() {
            ScreenStrategy::Profile
        } else {
            opts.screen_mode
                .unwrap_or_else(|| default_screen_mode_for(&profile.platform()))
        };
        apply_screen_strategy(&mut profile.config, mode);

        let proxy_udp_ms = reach.ms();
        let quic_enabled = opts.quic.unwrap_or(parsed.is_some() && reach.quic());
        let mut webrtc_mode = opts.webrtc.unwrap_or(WebRtcMode::Auto);
        if webrtc_mode == WebRtcMode::Auto && parsed.is_some() && !reach.webrtc() {
            webrtc_mode = WebRtcMode::TcpOnly;
        }

        // ---- profile + udd ----
        let udd = user_data_dir(&self.runtime, &profile.id, opts.user_data_dir.as_deref())?;
        eprintln!("[shardx] profile '{}' → {}", profile.id, udd.display());
        // Keep the spoofed Chrome version coherent with the installed engine,
        // regardless of where the profile config came from (library / file / value).
        let (grease_brand, grease_version) = self.runtime.grease();
        let android = self
            .runtime
            .claimed_chromium_version(&profile.platform(), profile.claims_mobile());
        crate::profile::apply_engine_version(
            &mut profile.config,
            &self.runtime.chromium_version(),
            grease_brand.as_deref(),
            grease_version.as_deref(),
            self.runtime.tls().as_ref(),
            android.as_deref(),
        );
        crate::profile::adopt_library_fields(&mut profile.config, &self.runtime.fingerprints_dir());
        crate::profile::apply_apple_webgpu_features(&mut profile.config);
        crate::randomize::settle_platform_version(&mut profile.config);
        if profile.claims_mobile() {
            crate::profile::apply_chrome_brand(&mut profile.config);
        }
        apply_noise_seeds(&mut profile.config, &profile.id);
        let fp_file = udd.join("fingerprint.json");
        clear_for_write(&fp_file)?;
        std::fs::write(&fp_file, serde_json::to_string(&profile.config)?)?;

        // Widevine from Google before the first start, through this profile's proxy:
        // Chrome ships with its CDM and this engine does not.
        let cdm = self.runtime.widevine_cache_dir();
        crate::widevine::ensure_widevine(&cdm, &self.runtime.chromium_version(), route.as_ref())
            .await;
        if opts.run_as.is_some() {
            // The profile belongs to another user: nothing is copied out of it (the copy follows
            // links), and its CDM is put back from scratch.
            match std::fs::remove_dir_all(udd.join("WidevineCdm")) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        } else if let Err(e) = crate::widevine::harvest_widevine(&cdm, &udd) {
            // Keep a newer CDM the engine fetched for itself, then hand the cached one to this profile.
            eprintln!("[shardx] Widevine harvest skipped: {e:#}");
        }
        if let Err(e) = crate::widevine::install_widevine(&cdm, &udd) {
            eprintln!("[shardx] Widevine not put in place: {e:#}");
        }

        let mut argv: Vec<String> = vec![
            format!("--fingerprint-profile={}", fp_file.display()),
            format!("--user-data-dir={}", udd.display()),
            "--no-first-run".into(),
        ];
        // A profile claiming desktop Linux keeps navigator.gpu and answers the
        // adapter request with nothing, which is what Chrome on Linux does;
        // disabling the feature would remove the object as well.
        if !profile.has_webgpu() && !profile.claims_linux_desktop() {
            argv.push("--disable-features=WebGPU".into());
        }
        if opts.android_media && profile.claims_mobile() {
            argv.push("--shardx-android-media".into());
        }
        if opts.hide_profile_name {
            argv.push("--shardx-hide-profile-name".into());
        }
        if !opts.headless && !opts.cdp {
            argv.push("--restore-last-session".into());
            argv.push("--hide-crash-restore-bubble".into());
        }
        if mode == ScreenStrategy::UseHost {
            argv.push("--shardx-real-screen".into());
        }
        if let Some(p) = &route {
            argv.push(format!("--proxy-server={}", proxy_to_arg_tls(p, use_tls)));
            if use_tls {
                // The floor of the irreversible switch, and the stand's roots when set.
                argv.extend(proxy_tls_args(&self.runtime.proxy_tls_sticky_path())?);
            }
            argv.push(
                if quic_enabled {
                    "--enable-quic"
                } else {
                    "--disable-quic"
                }
                .into(),
            );
        }
        match webrtc_mode {
            WebRtcMode::Block => {
                argv.push("--force-webrtc-ip-handling-policy=disable_non_proxied_udp".into());
                argv.push("--shardx-webrtc-policy=block".into());
            }
            WebRtcMode::TcpOnly => {
                argv.push("--force-webrtc-ip-handling-policy=disable_non_proxied_udp".into());
                argv.push("--shardx-webrtc-policy=tcp_only".into());
                // Engine spoofs the public side of ICE candidates with this IP.
                let mut ip = opts
                    .webrtc_public_ip
                    .clone()
                    .or_else(|| geo.as_ref().map(|g| g.ip.clone()).filter(|s| !s.is_empty()));
                if ip.is_none()
                    && let Some(p) = &route
                    && let Ok(g) = geo_check_via(Some(p), "ip-api.com").await
                    && !g.ip.is_empty()
                {
                    ip = Some(g.ip);
                }
                if let Some(ip) = ip {
                    argv.push(format!("--shardx-webrtc-public-ip={ip}"));
                }
            }
            WebRtcMode::Auto => {}
        }
        if opts.cdp {
            let marker = udd.join("DevToolsActivePort");
            let _ = std::fs::remove_file(&marker);
            if opts.cdp_pipe {
                if cfg!(not(unix)) {
                    anyhow::bail!("cdp_pipe needs Unix");
                }
                argv.push("--remote-debugging-pipe".into());
            } else {
                argv.push("--remote-debugging-port=0".into());
                argv.push("--remote-allow-origins=*".into());
            }
            // Gates the Motion domain, which every synthesised click and
            // keystroke goes through. Without it `Motion.createPointer` comes
            // back as "wasn't found": the domain is absent from
            // Schema.getDomains and /json/protocol rather than merely
            // disabled, which is what keeps it free when nobody uses it. The
            // launcher passes the same flag.
            argv.push("--shardx-automation".into());
        }
        if opts.headless {
            argv.push("--headless=new".into());
            if opts.light {
                argv.push("--shardx-light".into());
            }
        } else if opts.lean {
            argv.push("--shardx-lean".into());
        }
        argv.extend(opts.extra_args.iter().cloned());
        merge_disable_features(&mut argv);

        let mut cmd = Command::new(self.runtime.binary_path());
        cmd.args(&argv)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if opts.env_clear {
            cmd.env_clear();
        }
        for (k, v) in &opts.env {
            cmd.env(k, v);
        }
        #[cfg(unix)]
        if let Some(who) = opts.run_as {
            use std::os::unix::process::CommandExt;
            hand_over(&udd, who)?;
            // std drops the supplementary groups too when we are root and set none.
            cmd.uid(who.uid).gid(who.gid);
            #[cfg(target_os = "linux")]
            unsafe {
                cmd.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        #[cfg(not(unix))]
        if opts.run_as.is_some() {
            anyhow::bail!("run_as needs Unix");
        }
        #[cfg(unix)]
        let (cdp_pipe, child_ends) = if opts.cdp && opts.cdp_pipe {
            let (ours, theirs) = attach_cdp_pipe(&mut cmd)?;
            (Some(ours), Some(theirs))
        } else {
            (None, None)
        };
        let child = cmd.spawn()?;
        // Ours closed, the engine holds the only write end: its exit reads as EOF here.
        #[cfg(unix)]
        drop(child_ends);
        // A session from here on: a launch given up while it waits below ends the engine.
        let mut session = BrowserSession {
            pid: child.id(),
            user_data_dir: udd,
            cdp_url: None,
            proxy_udp_ms,
            proxy_tls: use_tls,
            quic_enabled,
            webrtc_mode,
            geo,
            child: Some(child),
            stopped: false,
            #[cfg(unix)]
            cdp_pipe,
        };
        if opts.cdp && !opts.cdp_pipe {
            session.cdp_url = read_cdp_endpoint(&session.user_data_dir, 15_000).await;
        }
        Ok(session)
    }
}

/// Wire a fresh pipe pair to the child's fd 3 (it reads) and fd 4 (it writes). Returns our ends
/// and the child's, which the caller drops once the child is spawned.
#[cfg(unix)]
fn attach_cdp_pipe(cmd: &mut Command) -> std::io::Result<(CdpPipe, [std::os::fd::OwnedFd; 2])> {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;
    // Both pairs are close-on-exec; only the dup2'd copies reach the engine.
    let (in_r, in_w) = std::io::pipe()?;
    let (out_r, out_w) = std::io::pipe()?;
    let (r, w) = (in_r.as_raw_fd(), out_w.as_raw_fd());
    // SAFETY: the closure runs between fork and exec and only makes async-signal-safe syscalls
    // (fcntl, dup2, close) on fds that stay open in the parent until spawn returns; it allocates
    // nothing. Moving both ends above 4 first keeps one dup2 from closing the other's source.
    unsafe {
        cmd.pre_exec(move || {
            let r2 = libc::fcntl(r, libc::F_DUPFD, 5);
            if r2 < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let w2 = libc::fcntl(w, libc::F_DUPFD, 5);
            if w2 < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::dup2(r2, 3) < 0 || libc::dup2(w2, 4) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            libc::close(r2);
            libc::close(w2);
            Ok(())
        });
    }
    Ok((
        CdpPipe {
            to_browser: in_w.into(),
            from_browser: out_r.into(),
        },
        [in_r.into(), out_w.into()],
    ))
}

/// Remove a symlink or a hard-linked file at `path` so the write that follows creates a file of
/// its own instead of writing through the link. A missing path is fine.
pub(crate) fn clear_for_write(path: &std::path::Path) -> std::io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    #[cfg(unix)]
    let shared = {
        use std::os::unix::fs::MetadataExt;
        meta.is_file() && meta.nlink() > 1
    };
    #[cfg(not(unix))]
    let shared = false;
    if meta.file_type().is_symlink() || shared {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

/// Largest profile metadata file [`read_profile_file`] reads.
const PROFILE_FILE_MAX: u64 = 8 << 20;

/// Read a file in a profile folder, which may belong to the engine's user (`run_as`): a symlink,
/// a hard link, anything but a regular file, or more than 8 MiB is refused rather than followed,
/// blocked on, or read without end.
pub(crate) fn read_profile_file(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut open = std::fs::OpenOptions::new();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = open.open(path)?;
    let meta = file.metadata()?;
    #[cfg(unix)]
    let shared = {
        use std::os::unix::fs::MetadataExt;
        meta.nlink() > 1
    };
    #[cfg(not(unix))]
    let shared = false;
    if !meta.is_file() || shared || meta.len() > PROFILE_FILE_MAX {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{} is not a plain file of at most 8 MiB", path.display()),
        ));
    }
    let mut text = String::new();
    file.take(PROFILE_FILE_MAX + 1).read_to_string(&mut text)?;
    if text.len() as u64 > PROFILE_FILE_MAX {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{} grew past 8 MiB while read", path.display()),
        ));
    }
    Ok(text)
}

/// Give the profile folder to `who` (owner, mode 0700) and everything in it, without following
/// symlinks; hard-linked files are removed instead, since chowning one would hand over the file
/// it shares an inode with.
#[cfg(unix)]
fn hand_over(dir: &std::path::Path, who: RunAs) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::symlink_metadata(dir)?;
    if !meta.is_dir() {
        anyhow::bail!("{} is not a folder", dir.display());
    }
    chown_to(dir, &meta, who)?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    hand_over_inside(dir, who)
}

#[cfg(unix)]
fn hand_over_inside(dir: &std::path::Path, who: RunAs) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        let meta = std::fs::symlink_metadata(&p)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            chown_to(&p, &meta, who)?;
            hand_over_inside(&p, who)?;
        } else if meta.nlink() > 1 {
            std::fs::remove_file(&p)?;
            eprintln!(
                "[shardx] removed a hard link from {} before handing it over",
                p.display()
            );
        } else {
            chown_to(&p, &meta, who)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn chown_to(p: &std::path::Path, meta: &std::fs::Metadata, who: RunAs) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    if meta.uid() != who.uid || meta.gid() != who.gid {
        std::os::unix::fs::lchown(p, Some(who.uid), Some(who.gid))?;
    }
    Ok(())
}

async fn read_cdp_endpoint(udd: &std::path::Path, timeout_ms: u64) -> Option<String> {
    let limit = Duration::from_millis(timeout_ms);
    // Over the requests too: an engine that hangs takes connections and answers none.
    tokio::time::timeout(limit, poll_cdp_endpoint(udd))
        .await
        .ok()
}

async fn poll_cdp_endpoint(udd: &std::path::Path) -> String {
    let marker = udd.join("DevToolsActivePort");
    let client = reqwest::Client::new();
    loop {
        if let Ok(text) = std::fs::read_to_string(&marker)
            && let Some(first) = text.lines().next()
            && let Ok(port) = first.trim().parse::<u16>()
            && let Ok(resp) = client
                .get(format!("http://127.0.0.1:{port}/json/version"))
                .send()
                .await
            && resp.status().is_success()
            && let Ok(v) = resp.json::<serde_json::Value>().await
            && let Some(ws) = v.get("webSocketDebuggerUrl").and_then(|x| x.as_str())
        {
            return ws.to_string();
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Folds every `--disable-features=` switch of `argv` into one at the end: Chromium reads only
/// the last occurrence, so a caller's switch would otherwise re-enable the launcher's features.
fn merge_disable_features(argv: &mut Vec<String>) {
    const SWITCH: &str = "--disable-features=";
    let mut names: Vec<String> = Vec::new();
    argv.retain(|arg| {
        let Some(list) = arg.strip_prefix(SWITCH) else {
            return true;
        };
        for name in list.split(',').filter(|n| !n.is_empty()) {
            if !names.iter().any(|n| n == name) {
                names.push(name.to_owned());
            }
        }
        false
    });
    if !names.is_empty() {
        argv.push(format!("{SWITCH}{}", names.join(",")));
    }
}

#[cfg(test)]
mod disable_features_tests {
    use super::merge_disable_features;

    #[test]
    fn caller_switch_keeps_the_launcher_features_disabled() {
        let mut argv: Vec<String> = [
            "--a",
            "--disable-features=WebGPU",
            "--b",
            "--disable-features=X,WebGPU",
        ]
        .map(String::from)
        .to_vec();
        merge_disable_features(&mut argv);
        assert_eq!(argv, ["--a", "--b", "--disable-features=WebGPU,X"]);
    }
}

#[cfg(test)]
mod close_over_cdp_tests {
    use super::close_over_cdp;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// #130: a CDP session is stopped with Browser.close, the way the launcher closes a profile.
    #[tokio::test]
    async fn browser_close_goes_out_as_one_masked_frame_after_the_upgrade() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut c, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let n = c.read(&mut buf).await.unwrap();
            assert!(buf[..n].starts_with(b"GET /devtools/browser/x HTTP/1.1\r\n"));
            c.write_all(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n").await.unwrap();
            let n = c.read(&mut buf).await.unwrap();
            let (len, mask) = ((buf[1] & 0x7f) as usize, [buf[2], buf[3], buf[4], buf[5]]);
            assert_eq!(n, 6 + len);
            buf[6..6 + len]
                .iter()
                .enumerate()
                .map(|(i, b)| b ^ mask[i % 4])
                .collect::<Vec<u8>>()
        });
        assert!(close_over_cdp(&format!("ws://127.0.0.1:{port}/devtools/browser/x")).await);
        let payload: serde_json::Value = serde_json::from_slice(&server.await.unwrap()).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({ "id": 1, "method": "Browser.close" })
        );
    }

    #[tokio::test]
    async fn nothing_listening_is_a_no() {
        assert!(!close_over_cdp("ws://127.0.0.1:1/devtools/browser/x").await);
    }
}

#[cfg(all(test, unix))]
mod stop_tests {
    use super::*;
    use crate::runtime::profile_dir_tests::{lock, profile, sleeper, this_host, tmp};
    use crate::runtime::profile_in_use;

    fn session(child: Child, user_data_dir: PathBuf) -> BrowserSession {
        BrowserSession {
            pid: child.id(),
            user_data_dir,
            cdp_url: None,
            proxy_udp_ms: None,
            proxy_tls: false,
            quic_enabled: false,
            webrtc_mode: WebRtcMode::Auto,
            geo: None,
            child: Some(child),
            stopped: false,
            cdp_pipe: None,
        }
    }

    /// The limit holds for the whole process, so the scenario runs in one of its own. (Root is
    /// not bound by it.)
    #[test]
    fn the_engine_is_ended_and_reaped_when_no_thread_can_be_started() {
        const NAME: &str =
            "browser::stop_tests::the_engine_is_ended_and_reaped_when_no_thread_can_be_started";
        if std::env::var_os("NO_THREADS").is_none() {
            let status = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME])
                .env("NO_THREADS", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let t = tmp();
        let sleep = || Command::new("sleep").arg("30").spawn().unwrap();
        let (dropped, mut stopped) = (session(sleep(), t.0.clone()), session(sleep(), t.0.clone()));
        let pids = [dropped.pid, stopped.pid];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        // SAFETY: plain data, for this process's own limit.
        unsafe {
            let mut now: libc::rlimit = std::mem::zeroed();
            libc::getrlimit(libc::RLIMIT_NPROC, &mut now);
            now.rlim_cur = 0;
            assert_eq!(libc::setrlimit(libc::RLIMIT_NPROC, &now), 0);
        }
        drop(dropped);
        runtime.block_on(stopped.stop()).unwrap();
        for pid in pids {
            // SAFETY: signal 0 only asks whether the process is there, dead or alive.
            assert_ne!(unsafe { libc::kill(pid as libc::pid_t, 0) }, 0, "{pid}");
        }
    }

    /// #176: our process exits at once; the browser it handed over to (Windows run elevated)
    /// holds the profile longer, and stop returns only once it is gone.
    #[tokio::test]
    async fn stop_returns_once_the_browser_holding_the_profile_is_gone() {
        let t = tmp();
        let d = profile(&t.0);
        let ours = Command::new("sleep").arg("30").spawn().unwrap();
        lock(&d, &this_host(), sleeper(0.8));
        let mut sess = session(ours, d.clone());
        let at = std::time::Instant::now();
        sess.stop().await.unwrap();
        assert!(!profile_in_use(&d));
        assert!(at.elapsed() > Duration::from_millis(400));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod abandoned_launch_tests {
    use super::*;
    use crate::runtime::profile_dir_tests::tmp;
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn a_launch_given_up_leaves_no_engine_behind() {
        let t = tmp();
        let cache = t.0.join("cache");
        let Ok(rt) = Runtime::new(Some(cache.clone()), None, None) else {
            return;
        };
        let rt = Arc::new(rt.into_checked());
        // An engine that starts and never opens its CDP port, and a CDM so none is fetched.
        let engine = rt.binary_path();
        std::fs::create_dir_all(engine.parent().unwrap()).unwrap();
        std::fs::write(
            &engine,
            "#!/bin/sh\necho $$ > \"$PID_FILE\"\nexec sleep 60\n",
        )
        .unwrap();
        std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::create_dir_all(rt.widevine_cache_dir()).unwrap();
        let cdm = rt.widevine_cache_dir().join("manifest.json");
        std::fs::write(cdm, r#"{"version":"1.0"}"#).unwrap();
        std::fs::write(cache.join("widevine-cdm.checked"), "").unwrap();

        let pid_file = t.0.join("pid");
        let opts = LaunchOptions {
            cdp: true,
            headless: true,
            env: vec![("PID_FILE".into(), pid_file.display().to_string())],
            ..LaunchOptions::default()
        };
        let profile = Profile::new(
            serde_json::json!({ "navigator": { "platform": "Linux x86_64" } }),
            Some("given-up".into()),
        );
        let browser = Browser::new(rt);
        let started = async {
            loop {
                let text = std::fs::read_to_string(&pid_file).unwrap_or_default();
                if let Some(pid) = text.strip_suffix('\n') {
                    break pid.to_owned();
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let pid = tokio::select! {
            pid = started => pid,
            res = browser.launch(profile, opts) => panic!("ended early: {:?}", res.err()),
        };
        let entry = std::path::Path::new("/proc").join(&pid);
        for _ in 0..100 {
            if !entry.exists() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let state = std::fs::read_to_string(entry.join("stat")).unwrap_or_default();
        let _ = Command::new("kill").arg(&pid).status();
        panic!("the engine is still there: {state}");
    }
}

#[cfg(all(test, unix))]
mod cdp_endpoint_tests {
    use super::*;
    use crate::runtime::profile_dir_tests::tmp;

    #[tokio::test]
    async fn an_engine_that_answers_nothing_is_given_up() {
        let t = tmp();
        let hung = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = hung.local_addr().unwrap().port();
        std::fs::write(t.0.join("DevToolsActivePort"), format!("{port}\n/x")).unwrap();
        let wait = Duration::from_secs(5);
        let got = tokio::time::timeout(wait, read_cdp_endpoint(&t.0, 300)).await;
        assert_eq!(got, Ok(None));
    }
}

#[cfg(all(test, unix))]
mod cdp_pipe_tests {
    use super::*;
    use std::io::{Read, Write};

    /// The child reads what we write on its fd 3 and answers on fd 4; its exit closes the pipe.
    #[test]
    fn child_talks_on_fd_3_and_4() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "head -c 5 <&3 >&4"]);
        let (ours, theirs) = attach_cdp_pipe(&mut cmd).unwrap();
        let mut child = cmd.spawn().unwrap();
        drop(theirs);
        let mut to = std::fs::File::from(ours.to_browser);
        to.write_all(b"hello").unwrap();
        drop(to);
        let mut got = Vec::new();
        std::fs::File::from(ours.from_browser)
            .read_to_end(&mut got)
            .unwrap();
        assert_eq!(got, b"hello");
        assert!(child.wait().unwrap().success());
    }
}

#[cfg(all(test, unix))]
mod hand_over_tests {
    use super::*;
    use crate::runtime::profile_dir_tests::tmp;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    fn me() -> RunAs {
        // SAFETY: plain getters with no preconditions.
        unsafe {
            RunAs {
                uid: libc::geteuid(),
                gid: libc::getegid(),
            }
        }
    }

    #[test]
    fn hard_links_go_symlinks_stay_and_the_outside_is_untouched() {
        let t = tmp();
        let outside = t.0.join("outside.txt");
        std::fs::write(&outside, "secret").unwrap();
        let udd = t.0.join("profile");
        std::fs::create_dir_all(udd.join("Default")).unwrap();
        std::fs::write(udd.join("Default/Cookies"), "c").unwrap();
        std::os::unix::fs::symlink(&outside, udd.join("Default/link")).unwrap();
        std::fs::hard_link(&outside, udd.join("Default/hard")).unwrap();
        std::fs::set_permissions(&udd, std::fs::Permissions::from_mode(0o755)).unwrap();

        hand_over(&udd, me()).unwrap();

        assert!(
            std::fs::symlink_metadata(udd.join("Default/hard")).is_err(),
            "the hard link is gone"
        );
        assert!(
            std::fs::symlink_metadata(udd.join("Default/link"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "secret");
        assert_eq!(std::fs::metadata(&outside).unwrap().nlink(), 1);
        assert_eq!(
            std::fs::read_to_string(udd.join("Default/Cookies")).unwrap(),
            "c"
        );
        assert_eq!(std::fs::metadata(&udd).unwrap().mode() & 0o777, 0o700);
    }

    #[test]
    fn a_symlinked_profile_is_refused() {
        let t = tmp();
        let real = t.0.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let link = t.0.join("profile");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert!(hand_over(&link, me()).is_err());
    }
}

#[cfg(all(test, unix))]
mod clear_for_write_tests {
    use super::clear_for_write;
    use crate::runtime::profile_dir_tests::tmp;

    #[test]
    fn a_write_does_not_go_through_a_link() {
        let t = tmp();
        let outside = t.0.join("outside.txt");
        std::fs::write(&outside, "keep").unwrap();
        let sym = t.0.join("fingerprint.json");
        std::os::unix::fs::symlink(&outside, &sym).unwrap();
        let hard = t.0.join("profile.json");
        std::fs::hard_link(&outside, &hard).unwrap();
        for p in [&sym, &hard] {
            clear_for_write(p).unwrap();
            std::fs::write(p, "new").unwrap();
        }
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep");
        assert_eq!(std::fs::read_to_string(&sym).unwrap(), "new");
        clear_for_write(&t.0.join("missing")).unwrap();
    }
}

#[cfg(all(test, unix))]
mod read_profile_file_tests {
    use super::read_profile_file;
    use crate::runtime::profile_dir_tests::tmp;

    #[test]
    fn links_and_special_files_are_refused() {
        let t = tmp();
        let outside = t.0.join("outside.json");
        std::fs::write(&outside, "{}").unwrap();
        let sym = t.0.join("profile.json");
        std::os::unix::fs::symlink(&outside, &sym).unwrap();
        assert!(read_profile_file(&sym).is_err());
        let hard = t.0.join("hard.json");
        std::fs::hard_link(&outside, &hard).unwrap();
        assert!(read_profile_file(&hard).is_err());
        assert!(read_profile_file(std::path::Path::new("/dev/zero")).is_err());
        std::fs::remove_file(&hard).unwrap();
        assert_eq!(read_profile_file(&outside).unwrap(), "{}");
    }
}
