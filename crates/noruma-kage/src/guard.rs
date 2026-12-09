//! Scope and address guard for every connection a kage tool opens.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, PoisonError, RwLock};

use kage_scope::{BoxFuture, GateError, Route, ScopeGate};

use crate::error::{KageError, Result};

/// Largest tool output, in bytes, including the truncation note.
pub(crate) const MAX_OUTPUT_BYTES: usize = 4096;

/// The hosts tools may target and the non-public networks they may reach.
#[derive(Debug, Clone, Default)]
pub struct ScopePolicy {
    /// Host names: exact, or `*.suffix` (matches subdomains, not the suffix itself);
    /// case-insensitive.
    pub hosts: Vec<String>,
    /// Non-public networks tools may connect to, as CIDR (`10.66.0.0/24`) or a bare IP (one
    /// address). Every other loopback, private, link-local or reserved address is refused.
    pub allow_private_cidrs: Vec<String>,
}

/// How [`Guard::gate`] treats the host name.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum GateMode {
    /// The user approved the target: any host, still address-checked.
    Approved,
    /// Only in-scope hosts, plus `extra_host` (the run's own endpoint).
    Strict {
        /// One more host allowed besides the scope.
        extra_host: Option<String>,
    },
}

#[derive(Debug, Clone, Copy)]
struct Cidr {
    net: IpAddr,
    prefix: u8,
}

impl Cidr {
    fn parse(s: &str) -> Result<Self> {
        let bad = || KageError::Config(format!("invalid CIDR {s:?}"));
        let (ip, prefix) = match s.trim().split_once('/') {
            Some((ip, p)) => (ip, Some(p.parse::<u8>().map_err(|_| bad())?)),
            None => (s.trim(), None),
        };
        let net: IpAddr = ip.parse().map_err(|_| bad())?;
        let max = if net.is_ipv4() { 32 } else { 128 };
        let prefix = prefix.unwrap_or(max);
        if prefix > max {
            return Err(bad());
        }
        Ok(Self { net, prefix })
    }

    fn contains(self, ip: IpAddr) -> bool {
        match (self.net, canonical(ip)) {
            (IpAddr::V4(n), IpAddr::V4(a)) => prefix_eq(
                u128::from(n.to_bits()),
                u128::from(a.to_bits()),
                32,
                self.prefix,
            ),
            (IpAddr::V6(n), IpAddr::V6(a)) => prefix_eq(n.to_bits(), a.to_bits(), 128, self.prefix),
            _ => false,
        }
    }
}

fn prefix_eq(a: u128, b: u128, width: u8, prefix: u8) -> bool {
    let shift = u32::from(width - prefix);
    shift >= 128 || (a >> shift) == (b >> shift)
}

#[derive(Debug, Default)]
struct Compiled {
    exact: Vec<String>,
    suffixes: Vec<String>,
    cidrs: Vec<Cidr>,
}

impl Compiled {
    fn new(policy: &ScopePolicy) -> Result<Self> {
        let mut out = Self::default();
        for h in &policy.hosts {
            let h = normalize_host(h);
            match h.strip_prefix("*.") {
                Some(suffix) if !suffix.is_empty() => out.suffixes.push(format!(".{suffix}")),
                Some(_) => return Err(KageError::Config(format!("invalid scope host {h:?}"))),
                None if h.is_empty() => {}
                None => out.exact.push(h),
            }
        }
        out.cidrs = policy
            .allow_private_cidrs
            .iter()
            .map(|c| Cidr::parse(c))
            .collect::<Result<_>>()?;
        Ok(out)
    }

    fn in_scope(&self, host: &str) -> bool {
        let host = normalize_host(host);
        self.exact.contains(&host) || self.suffixes.iter().any(|s| host.ends_with(s.as_str()))
    }
}

fn normalize_host(h: &str) -> String {
    let h = h.trim().trim_end_matches('.');
    let h = h
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(h);
    h.to_ascii_lowercase()
}

/// The live scope policy; tools and the gates they hand to kage read it at connect time.
#[derive(Debug)]
pub struct Guard {
    policy: RwLock<Arc<Compiled>>,
    /// kage's own listeners: a tool connecting to one would be forwarded ungated.
    listeners: RwLock<Arc<Vec<SocketAddr>>>,
}

impl Guard {
    /// Compiles `policy`; a malformed CIDR or host pattern is a [`KageError::Config`].
    pub fn new(policy: &ScopePolicy) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            policy: RwLock::new(Arc::new(Compiled::new(policy)?)),
            listeners: RwLock::default(),
        }))
    }

    /// Refuses tool connections to `addr`, a listener of this kage instance. The proxy is
    /// registered at start; register SOCKS5 or WireGuard listeners the host starts. An
    /// unspecified address also covers loopback and unspecified targets on its port.
    pub fn deny_listener(&self, addr: SocketAddr) {
        let mut listeners = self
            .listeners
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let mut next = Vec::clone(&listeners);
        next.push(addr);
        *listeners = Arc::new(next);
    }

    /// Replaces the policy; gates already handed out see it on their next connection.
    pub fn set_policy(&self, policy: &ScopePolicy) -> Result<()> {
        let compiled = Arc::new(Compiled::new(policy)?);
        *self.policy.write().unwrap_or_else(PoisonError::into_inner) = compiled;
        Ok(())
    }

    fn current(&self) -> Arc<Compiled> {
        Arc::clone(&self.policy.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Whether `host` (any case, trailing dot ignored) is in the scope's `hosts`.
    #[must_use]
    pub fn in_scope(&self, host: &str) -> bool {
        self.current().in_scope(host)
    }

    /// A kage scope gate enforcing this guard: connections go only to the vetted addresses.
    #[must_use]
    pub fn gate(self: &Arc<Self>, mode: GateMode) -> Arc<dyn ScopeGate> {
        Arc::new(Gate {
            guard: Arc::clone(self),
            mode,
        })
    }

    /// [`Self::gate`] as the resolver kage's clients take.
    #[must_use]
    pub fn resolver(self: &Arc<Self>, mode: GateMode) -> kage_proxy::Resolve {
        kage_intruder::gated_resolve(self.gate(mode))
    }
}

struct Gate {
    guard: Arc<Guard>,
    mode: GateMode,
}

/// Kage clients surface only a refusal's message, so it starts with the code.
fn blocked(code: &str, message: &str) -> GateError {
    GateError::Blocked {
        code: code.to_owned(),
        message: format!("{code}: {message}"),
    }
}

impl ScopeGate for Gate {
    fn route(&self, network: String, addr: String) -> BoxFuture<'static, Result<Route, GateError>> {
        let policy = self.guard.current();
        let listeners = Arc::clone(
            &self
                .guard
                .listeners
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let mode = self.mode.clone();
        Box::pin(async move {
            let (host, port) = kage_scope::split_host_port(&addr)
                .map_err(|e| blocked("bad_address", &e.to_string()))?;
            let port: u16 = port
                .parse()
                .map_err(|_| blocked("bad_address", &format!("invalid port in {addr}")))?;
            if let GateMode::Strict { extra_host } = &mode {
                let extra = extra_host
                    .as_deref()
                    .is_some_and(|e| normalize_host(e) == normalize_host(host));
                if !extra && !policy.in_scope(host) {
                    return Err(blocked(
                        "out_of_scope",
                        &format!("host {host} is outside the kage scope"),
                    ));
                }
            }
            let ips: Vec<IpAddr> = match normalize_host(host).parse::<IpAddr>() {
                Ok(ip) => vec![ip],
                Err(_) => tokio::net::lookup_host((host, port))
                    .await
                    .map_err(|e| GateError::Other(Box::new(e)))?
                    .map(|sa| sa.ip())
                    .collect(),
            };
            let ips: Vec<IpAddr> = ips
                .into_iter()
                .filter(|ip| match network.as_str() {
                    "tcp4" | "udp4" => ip.is_ipv4(),
                    "tcp6" | "udp6" => ip.is_ipv6(),
                    _ => true,
                })
                .collect();
            if ips.is_empty() {
                return Err(blocked(
                    "no_address",
                    &format!("{host} has no {network} address"),
                ));
            }
            if let Some(ip) = ips.iter().copied().find(|&ip| is_metadata(ip)) {
                return Err(blocked(
                    "metadata_address",
                    &format!("{host} resolves to instance-metadata address {ip}"),
                ));
            }
            if ips.iter().any(|&ip| is_listener(&listeners, ip, port)) {
                return Err(blocked(
                    "self_proxy",
                    &format!("{host}:{port} is a kage listener"),
                ));
            }
            // Any non-public answer refuses the host: a mixed answer is how DNS rebinding starts.
            if let Some(ip) = ips.iter().find(|&&ip| {
                kage_scope::is_non_public_addr(Some(ip))
                    && !policy.cidrs.iter().any(|c| c.contains(ip))
            }) {
                return Err(blocked(
                    "reserved_address",
                    &format!("{host} resolves to non-public address {ip}"),
                ));
            }
            Ok(Route::Pinned(ips))
        })
    }
}

/// Cloud instance-metadata endpoints, refused even inside an allowed private network.
const METADATA_ADDRS: [IpAddr; 4] = [
    IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
    IpAddr::V4(Ipv4Addr::new(169, 254, 170, 2)),
    IpAddr::V4(Ipv4Addr::new(100, 100, 100, 200)),
    IpAddr::V6(Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254)),
];

/// `ip` with an IPv4-mapped IPv6 address turned back into IPv4.
fn canonical(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        v4 @ IpAddr::V4(_) => v4,
    }
}

fn is_metadata(ip: IpAddr) -> bool {
    METADATA_ADDRS.contains(&canonical(ip))
}

fn is_listener(listeners: &[SocketAddr], ip: IpAddr, port: u16) -> bool {
    let ip = canonical(ip);
    listeners.iter().any(|l| {
        l.port() == port
            && (canonical(l.ip()) == ip
                || (l.ip().is_unspecified() && (ip.is_loopback() || ip.is_unspecified())))
    })
}

/// Cuts `text` to [`MAX_OUTPUT_BYTES`], ending with a note naming the full size and `hint`.
pub(crate) fn cap(text: String, hint: &str) -> String {
    let total = text.len();
    if total <= MAX_OUTPUT_BYTES {
        return text;
    }
    let note = format!("\n[truncated: {total} bytes total; {hint}]");
    let keep = text.floor_char_boundary(MAX_OUTPUT_BYTES.saturating_sub(note.len()));
    let mut out = text;
    out.truncate(keep);
    out.push_str(&note);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(guard: &Arc<Guard>, mode: GateMode, addr: &str) -> Result<Route, GateError> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        rt.block_on(guard.gate(mode).route("tcp".into(), addr.into()))
    }

    fn code(r: Result<Route, GateError>) -> String {
        match r {
            Err(GateError::Blocked { code, .. }) => code,
            other => panic!("expected Blocked, got {other:?}"),
        }
    }

    #[test]
    fn loopback_needs_an_allowed_cidr() {
        let g = Guard::new(&ScopePolicy::default()).expect("guard");
        assert_eq!(
            code(route(&g, GateMode::Approved, "127.0.0.1:80")),
            "reserved_address"
        );
        let g = Guard::new(&ScopePolicy {
            hosts: Vec::new(),
            allow_private_cidrs: vec!["127.0.0.0/8".into()],
        })
        .expect("guard");
        assert_eq!(
            route(&g, GateMode::Approved, "127.0.0.1:80").expect("allowed"),
            Route::Pinned(vec!["127.0.0.1".parse().expect("ip")])
        );
    }

    #[test]
    fn strict_mode_refuses_out_of_scope_hosts() {
        let g = Guard::new(&ScopePolicy {
            hosts: vec!["*.example.com".into()],
            allow_private_cidrs: vec!["127.0.0.1".into()],
        })
        .expect("guard");
        assert_eq!(
            code(route(
                &g,
                GateMode::Strict { extra_host: None },
                "127.0.0.1:80"
            )),
            "out_of_scope"
        );
        assert!(
            route(
                &g,
                GateMode::Strict {
                    extra_host: Some("127.0.0.1".into())
                },
                "127.0.0.1:80"
            )
            .is_ok()
        );
        assert!(g.in_scope("a.example.com"));
        assert!(g.in_scope("A.Example.com."));
        assert!(!g.in_scope("example.com"));
        assert!(!g.in_scope("badexample.com"));
    }

    #[test]
    fn metadata_and_own_listeners_stay_refused() {
        let g = Guard::new(&ScopePolicy {
            hosts: Vec::new(),
            allow_private_cidrs: vec!["0.0.0.0/0".into(), "::/0".into()],
        })
        .expect("guard");
        for addr in [
            "169.254.169.254:80",
            "[fd00:ec2::254]:80",
            "[::ffff:100.100.100.200]:80",
        ] {
            assert_eq!(
                code(route(&g, GateMode::Approved, addr)),
                "metadata_address",
                "{addr}"
            );
        }
        g.deny_listener("0.0.0.0:8080".parse().expect("addr"));
        g.deny_listener("10.0.0.5:9090".parse().expect("addr"));
        assert_eq!(
            code(route(&g, GateMode::Approved, "127.0.0.1:8080")),
            "self_proxy"
        );
        assert_eq!(
            code(route(&g, GateMode::Approved, "10.0.0.5:9090")),
            "self_proxy"
        );
        assert!(route(&g, GateMode::Approved, "127.0.0.1:8081").is_ok());
        assert!(route(&g, GateMode::Approved, "10.0.0.6:9090").is_ok());
    }

    #[test]
    fn cidr_matching() {
        let c = Cidr::parse("10.66.0.0/24").expect("cidr");
        assert!(c.contains("10.66.0.7".parse().expect("ip")));
        assert!(!c.contains("10.66.1.7".parse().expect("ip")));
        assert!(c.contains("::ffff:10.66.0.9".parse().expect("ip")));
        let all = Cidr::parse("::/0").expect("cidr");
        assert!(all.contains("fd00::1".parse().expect("ip")));
        assert!(Cidr::parse("10.0.0.0/33").is_err());
        assert!(
            Guard::new(&ScopePolicy {
                hosts: Vec::new(),
                allow_private_cidrs: vec!["nope".into()],
            })
            .is_err()
        );
    }

    #[test]
    fn cap_truncates_to_limit() {
        let out = cap("é".repeat(5000), "use offset");
        assert!(out.len() <= MAX_OUTPUT_BYTES);
        assert!(out.contains("[truncated: 10000 bytes total; use offset]"));
        assert_eq!(cap("short".into(), "x"), "short");
    }
}
