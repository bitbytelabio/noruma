//! The `Browser` tool: schema, input decoding, permissions, and dispatch to [`BrowserManager`].

use std::collections::BTreeMap;
use std::sync::Arc;

use noruma_permission::Decision;
use noruma_tool::schema::{Schema, Value, any_strings, map, prop, s};
use noruma_tool::tool::{Spec, Tool, ToolResult, build, constant, run_fn};
use serde::Deserialize;
use serde_json::value::RawValue;
use url::Url;

use crate::session::BrowserManager;
use crate::tls::StringOrVec;

const DESCRIPTION: &str = "Browser automation via Chrome DevTools Protocol (CDP) and ShardX anti-detect engine: manage persistent isolated profiles (220+ fingerprints, per-vector noise, proxies, cookies/storage), run multiple profiles and tabs concurrently, inspect pages via compact @eN accessibility snapshots and screenshots, interact with human-like Motion.* desktop/mobile gestures (with Input.dispatch* fallback), inspect console/network/dialogs, evaluate JS, and send raw CDP commands. An open JavaScript dialog (alert/confirm/prompt/beforeunload) blocks its page: page actions fail immediately with an error naming the dialog until handle_dialog closes it.";

const ACTIONS: [&str; 39] = [
    // Profiles & Proxy
    "list_templates",
    "create_profile",
    "list_profiles",
    "update_profile",
    "delete_profile",
    "check_proxy",
    // Session & Tabs
    "launch",
    "connect",
    "close",
    "tabs",
    "new_tab",
    "switch_tab",
    "close_tab",
    // Navigation & Wait
    "navigate",
    "back",
    "forward",
    "reload",
    "wait_for",
    // Inspection
    "snapshot",
    "screenshot",
    "get_text",
    "get_html",
    "console",
    "network",
    // Interaction
    "click",
    "fill",
    "type",
    "press",
    "drag",
    "select",
    "scroll",
    "touch",
    "handle_dialog",
    // State & Advanced
    "evaluate",
    "cookies",
    "storage",
    "set_headers",
    "set_viewport",
    "cdp",
];

/// Read-only inspection actions that do not mutate browser/filesystem state; auto-allowed.
/// (`screenshot` is also auto-allowed when `path` is omitted.)
pub(crate) const READ_ACTIONS: [&str; 9] = [
    "list_templates",
    "list_profiles",
    "tabs",
    "snapshot",
    "get_text",
    "get_html",
    "console",
    "network",
    "wait_for",
];

/// Decoded `Browser` tool input (also usable directly with [`BrowserManager::dispatch`]).
#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub struct BrowserIn {
    pub action: String,
    pub profile: Option<String>,
    pub timeout: Option<u64>,

    // Profile & Proxy
    pub name: Option<String>,
    pub template: Option<String>,
    pub platform: Option<String>,
    pub refresh_rate: Option<u32>,
    pub noise: Option<Vec<String>>,
    pub overrides: Option<Value>,
    pub proxy: Option<String>,

    // Launch / Connect / Close
    pub headless: Option<bool>,
    pub webrtc: Option<String>,
    pub quic: Option<bool>,
    pub screen_mode: Option<String>,
    pub randomize: Option<bool>,
    pub android_media: Option<bool>,
    pub hide_profile_name: Option<bool>,
    pub extra_args: Option<Vec<String>>,
    pub trusted_ca: Option<StringOrVec>,
    pub trusted_ca_pem: Option<String>,
    pub trusted_ca_spki: Option<Vec<String>>,
    pub ignore_cert_errors: Option<bool>,
    pub url: Option<String>,
    pub all: Option<bool>,

    // Tabs
    pub target_id: Option<String>,

    // Navigation & Wait
    pub wait_until: Option<String>,
    pub ignore_cache: Option<bool>,
    pub selector: Option<String>,
    pub state: Option<String>,
    pub text: Option<String>,
    pub expression: Option<String>,
    pub await_promise: Option<bool>,

    // Inspection
    pub interactive_only: Option<bool>,
    pub max_chars: Option<usize>,
    pub full_page: Option<bool>,
    pub format: Option<String>,
    pub quality: Option<u8>,
    pub path: Option<String>,
    pub outer: Option<bool>,
    pub clear: Option<bool>,
    pub limit: Option<usize>,
    pub level: Option<String>,
    pub filter: Option<String>,
    pub request_id: Option<String>,

    // Interaction
    #[serde(rename = "ref")]
    pub ref_id: Option<String>,
    pub to_ref: Option<String>,
    pub to_selector: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub to_x: Option<f64>,
    pub to_y: Option<f64>,
    pub button: Option<String>,
    pub click_count: Option<u8>,
    pub value: Option<String>,
    pub values: Option<Vec<String>>,
    pub key: Option<String>,
    pub modifiers: Option<Vec<String>>,
    pub delta_x: Option<f64>,
    pub delta_y: Option<f64>,
    pub human: Option<bool>,
    pub allow_typos: Option<bool>,
    pub gesture: Option<String>,
    pub hold_ms: Option<f64>,
    pub flick: Option<bool>,
    pub scale: Option<f64>,
    pub rotation: Option<f64>,
    pub angle: Option<i32>,
    pub turn_ms: Option<f64>,
    pub accept: Option<bool>,

    // State & Advanced
    pub op: Option<String>,
    pub storage_type: Option<String>,
    pub cookies: Option<Value>,
    pub domain: Option<String>,
    pub cookie_path: Option<String>,
    pub urls: Option<Vec<String>>,
    pub secure: Option<bool>,
    pub http_only: Option<bool>,
    pub same_site: Option<String>,
    pub expires: Option<f64>,
    pub headers: Option<BTreeMap<String, String>>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub device_scale_factor: Option<f64>,
    pub mobile: Option<bool>,
    pub method: Option<String>,
    pub params: Option<Value>,
    pub browser_target: Option<bool>,
}

fn lenient(input: &RawValue) -> BrowserIn {
    serde_json::from_str(input.get()).unwrap_or_default()
}

fn redact_url(raw: &str) -> String {
    let Ok(mut u) = Url::parse(raw) else {
        return raw.to_owned();
    };
    if !u.username().is_empty() || u.password().is_some() {
        let _ = u.set_username("***");
        let _ = u.set_password(Some("***"));
    }
    u.to_string()
}

fn permission_detail(p: &BrowserIn) -> String {
    let opt = |v: Option<&str>| v.map(|s| format!(" {s}")).unwrap_or_default();
    match p.action.as_str() {
        "create_profile" => opt(p.name.as_deref().or(p.template.as_deref())),
        "update_profile" | "delete_profile" => opt(p.profile.as_deref()),
        "check_proxy" => p
            .proxy
            .as_deref()
            .map(|u| format!(" {}", redact_url(u)))
            .unwrap_or_default(),
        "launch" => {
            let mut s = opt(p.profile.as_deref());
            if let Some(ref u) = p.url {
                s.push(' ');
                s.push_str(u);
            }
            s
        }
        "connect" | "navigate" | "new_tab" => opt(p.url.as_deref()),
        "screenshot" => opt(p.path.as_deref()),
        "click" | "fill" | "type" | "select" => opt(p.ref_id.as_deref().or(p.selector.as_deref())),
        "press" => opt(p.key.as_deref()),
        "touch" => opt(p.gesture.as_deref()),
        "cookies" | "storage" => {
            let mut s = opt(p.op.as_deref());
            if let Some(ref path) = p.path {
                s.push(' ');
                s.push_str(path);
            }
            s
        }
        "evaluate" => p
            .expression
            .as_deref()
            .map(|e| {
                let preview: String = e.chars().take(60).collect();
                format!(" {preview}")
            })
            .unwrap_or_default(),
        "cdp" => opt(p.method.as_deref()),
        _ => String::new(),
    }
}

fn is_read_only(p: &BrowserIn) -> bool {
    READ_ACTIONS.contains(&p.action.as_str()) || (p.action == "screenshot" && p.path.is_none())
}

fn str_array(desc: &str) -> Value {
    Value::Object(map([
        ("type", s("array")),
        ("items", Value::Object(map([("type", s("string"))]))),
        ("description", s(desc)),
    ]))
}

fn schema() -> Schema {
    let strings: [(&str, &str); 33] = [
        (
            "profile",
            "profile alias or id (defaults to active profile)",
        ),
        (
            "name",
            "profile alias (create_profile/update_profile), cookie name, or storage key",
        ),
        (
            "template",
            "create_profile/launch: bundled ShardX fingerprint template id",
        ),
        (
            "platform",
            "list_templates/create_profile/launch: navigator.platform filter (Win32, MacIntel, Linux, Android)",
        ),
        (
            "proxy",
            "check_proxy/launch: proxy URL (socks5://user:pass@host:port, http://, https://)",
        ),
        ("webrtc", "launch: WebRTC policy (auto, block, tcp_only)"),
        (
            "screen_mode",
            "launch: screen strategy (profile, cap_to_host, use_host)",
        ),
        (
            "url",
            "connect (ws:// or http://host:port), launch initial URL, navigate, new_tab, or cookies URL",
        ),
        ("target_id", "switch_tab/close_tab: CDP targetId"),
        (
            "wait_until",
            "navigate/new_tab/back/forward/reload: load (default), domcontentloaded, or none",
        ),
        (
            "selector",
            "CSS selector for click/fill/type/drag/select/scroll/wait_for/get_text/get_html/screenshot",
        ),
        (
            "state",
            "wait_for with `selector`: visible (default), attached, or hidden. wait_for without selector, text or expression waits until the page has loaded and its requests are answered",
        ),
        (
            "text",
            "wait_for text on the page (any case), type text, fill fallback text, or handle_dialog promptText",
        ),
        (
            "expression",
            "evaluate/wait_for: JavaScript expression evaluated in the page",
        ),
        ("format", "screenshot: png (default), jpeg, or webp"),
        (
            "path",
            "screenshot output file path, or cookies export/import JSON file path",
        ),
        (
            "level",
            "console: filter by level (log, warning, error, exception)",
        ),
        ("filter", "network: URL substring filter"),
        (
            "request_id",
            "network: requestId to fetch response body via Network.getResponseBody",
        ),
        (
            "ref",
            "accessibility snapshot element ref (@e1, @e2, ...) for click/fill/type/drag/select/scroll/get_text/get_html/screenshot",
        ),
        ("to_ref", "drag: destination @eN ref"),
        ("to_selector", "drag: destination CSS selector"),
        ("button", "click/drag: left (default), right, or middle"),
        (
            "value",
            "fill input value, select option, cookie value, or storage value",
        ),
        (
            "key",
            "press key name (Enter, Tab, ArrowDown, a, ...) or storage key",
        ),
        (
            "gesture",
            "touch: tap (default), long_press, swipe, drag, pinch, or orientation",
        ),
        (
            "op",
            "cookies (get, set, delete, clear, export, import) or storage (list, get, set, remove, clear)",
        ),
        ("storage_type", "storage: local (default) or session"),
        ("domain", "cookies: domain filter or domain attribute"),
        ("cookie_path", "cookies: cookie path attribute"),
        ("same_site", "cookies set: Strict, Lax, or None"),
        ("method", "cdp: raw CDP method name (e.g. Page.printToPDF)"),
        (
            "trusted_ca_pem",
            "create_profile/update_profile/launch/connect: inline PEM CA certificate or bundle for MITM proxy TLS",
        ),
    ];

    let ints: [(&str, &str); 9] = [
        (
            "timeout",
            "per-action timeout in seconds (1-300, default 30)",
        ),
        (
            "refresh_rate",
            "create_profile: claimed display refresh rate in Hz (24-480)",
        ),
        (
            "max_chars",
            "snapshot: max output characters (default 24000)",
        ),
        ("quality", "screenshot: JPEG/WebP quality 0-100"),
        (
            "limit",
            "list_templates/console/network: max items returned",
        ),
        (
            "click_count",
            "click/touch: number of clicks/taps (default 1)",
        ),
        ("angle", "touch orientation: 0, 90, 180, or 270"),
        ("width", "set_viewport: viewport width in CSS pixels"),
        ("height", "set_viewport: viewport height in CSS pixels"),
    ];

    let numbers: [(&str, &str); 12] = [
        ("x", "click/scroll/drag/touch: X coordinate"),
        ("y", "click/scroll/drag/touch: Y coordinate"),
        ("to_x", "drag/touch swipe/drag: destination X coordinate"),
        ("to_y", "drag/touch swipe/drag: destination Y coordinate"),
        ("delta_x", "scroll: horizontal wheel delta (default 0)"),
        ("delta_y", "scroll: vertical wheel delta (default 400)"),
        ("hold_ms", "touch long_press/drag: hold duration in ms"),
        (
            "scale",
            "touch pinch: scale factor (>1 zoom in, <1 zoom out)",
        ),
        ("rotation", "touch pinch: rotation angle in degrees"),
        ("turn_ms", "touch orientation: turn duration in ms"),
        (
            "expires",
            "cookies set: Unix expiration timestamp in seconds",
        ),
        (
            "device_scale_factor",
            "set_viewport: device pixel ratio (default 1.0)",
        ),
    ];

    let bools: [(&str, &str); 22] = [
        (
            "headless",
            "launch: run headless (default from BrowserOptions)",
        ),
        ("quic", "launch: override QUIC auto-enable decision"),
        (
            "randomize",
            "launch: re-roll hardware/OS version (default false for saved profiles)",
        ),
        (
            "android_media",
            "launch: enable mobile protected-video support",
        ),
        (
            "hide_profile_name",
            "launch: hide profile name from window title/bar",
        ),
        ("all", "close: close all running profiles when true"),
        ("ignore_cache", "reload: bypass browser cache"),
        (
            "await_promise",
            "evaluate: await Promise results (default true)",
        ),
        (
            "interactive_only",
            "snapshot: include only interactive roles",
        ),
        (
            "full_page",
            "screenshot: capture the full scrollable page (of a long one the image shows the first 3000 pixels; `path` saves all of it)",
        ),
        (
            "outer",
            "get_html: outerHTML (true, default) or innerHTML (false)",
        ),
        (
            "clear",
            "console/network: clear buffered entries after reading",
        ),
        (
            "human",
            "interaction: use ShardX Motion.* human input when available",
        ),
        (
            "allow_typos",
            "type/fill: allow realistic typo correction in Motion.enterText",
        ),
        ("flick", "touch swipe: fling momentum"),
        (
            "accept",
            "handle_dialog: accept (true, default) or dismiss (false)",
        ),
        ("secure", "cookies set: Secure flag"),
        ("http_only", "cookies set: HttpOnly flag"),
        ("mobile", "set_viewport: emulate mobile device"),
        (
            "browser_target",
            "cdp: send to browser target instead of active page session",
        ),
        (
            "ignore_cert_errors",
            "create_profile/update_profile/launch/connect: pass --ignore-certificate-errors + CDP Security.setIgnoreCertificateErrors (fallback when MITM proxy omits root CA from handshake chain)",
        ),
        ("reset", "unused reserved flag"),
    ];

    let mut props = map([(
        "action",
        Value::Object(map([
            ("type", s("string")),
            ("enum", any_strings(&ACTIONS)),
            ("description", s("Browser operation to perform")),
        ])),
    )]);

    for (k, d) in strings {
        props.insert(k.to_owned(), prop("string", d));
    }
    for (k, d) in ints {
        props.insert(k.to_owned(), prop("integer", d));
    }
    for (k, d) in numbers {
        props.insert(k.to_owned(), prop("number", d));
    }
    for (k, d) in bools {
        if k != "reset" {
            props.insert(k.to_owned(), prop("boolean", d));
        }
    }

    props.insert(
        "noise".into(),
        str_array("create_profile/update_profile: declarative noise vectors (canvas, webgl, audio, client_rects, sensors, fonts)"),
    );
    props.insert(
        "extra_args".into(),
        str_array("launch: additional Chromium CLI flags"),
    );
    props.insert(
        "trusted_ca".into(),
        Value::Object(map([(
            "description",
            s("create_profile/update_profile/launch/connect: path or array of paths (or inline PEMs) to trusted CA cert files (.pem/.crt/.der) for MITM proxies (mapped to Chromium --ignore-certificate-errors-spki-list + rustls roots)"),
        )])),
    );
    props.insert(
        "trusted_ca_spki".into(),
        str_array("create_profile/update_profile/launch/connect: pre-computed Base64 SHA-256 SPKI pins for Chromium --ignore-certificate-errors-spki-list"),
    );
    props.insert(
        "values".into(),
        str_array("select: option values or labels for multi-select"),
    );
    props.insert(
        "modifiers".into(),
        str_array("press: modifier keys (Alt, Control, Meta, Shift)"),
    );
    props.insert(
        "urls".into(),
        str_array("cookies get/export: restrict to matching URLs"),
    );
    props.insert(
        "overrides".into(),
        prop(
            "object",
            "create_profile/update_profile: JSON fingerprint overrides merged into profile config",
        ),
    );
    props.insert(
        "cookies".into(),
        Value::Object(map([(
            "description",
            s("cookies set/import: cookie object, JSON array, or {cookies:[...]}"),
        )])),
    );
    props.insert(
        "headers".into(),
        prop("object", "set_headers: map of HTTP header names to values"),
    );
    props.insert(
        "params".into(),
        prop("object", "cdp: JSON params object for raw CDP command"),
    );

    map([
        ("type", s("object")),
        ("properties", Value::Object(props)),
        ("required", any_strings(&["action"])),
    ])
}

/// Builds the `Browser` [`Tool`] backed by `mgr`.
#[must_use]
pub fn browser_tool(mgr: Arc<BrowserManager>) -> Tool {
    build(Spec {
        name: "Browser".into(),
        description: DESCRIPTION.into(),
        prompt: String::new(),
        schema: Some(schema()),
        read_only: Some(Arc::new(|input: &RawValue| is_read_only(&lenient(input)))),
        concurrent: constant(false),
        permissions: Some(Arc::new(|_, input, _| {
            let p = lenient(input);
            if is_read_only(&p) {
                return Decision::allow();
            }
            let detail = permission_detail(&p);
            Decision::ask(format!("Browser {}{detail}", p.action))
        })),
        run: run_fn(move |ctx, input, tc| {
            let mgr = Arc::clone(&mgr);
            Box::pin(async move {
                let decoded: BrowserIn = match serde_json::from_str(input.get()) {
                    Ok(v) => v,
                    Err(e) => return Ok(ToolResult::error(format!("invalid Browser input: {e}"))),
                };
                match mgr.dispatch(ctx, tc, decoded).await {
                    Ok(res) => Ok(res),
                    Err(e) => Ok(ToolResult::error(e.to_string())),
                }
            })
        }),
        raw_input: false,
    })
}
