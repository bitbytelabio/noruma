//! The dial guard of the Streamable HTTP client. A guarded MCP server may not be reached on
//! loopback (unless allowed), link-local, unspecified, multicast or cloud metadata addresses;
//! private LAN addresses stay allowed, where self-hosted MCP servers live. Hostnames are checked
//! as they resolve (`GuardResolver`); IP-literal hosts never reach a resolver, so
//! `check_url_host` checks them before connecting and on each redirect.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use noruma_llm::LlmError;
use noruma_llm::context::HttpClient;
use noruma_llm::provider::ReqwestTransport;
use noruma_permission::dial;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;
use url::{Host, Url};

use crate::error::{McpError, Result};
use crate::http::HttpConfig;

/// The most redirects one request follows.
const MAX_REDIRECTS: usize = 10;

/// Restricts which addresses the HTTP client may connect to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DialGuard {
    /// Lets loopback (and only loopback) through, for a local MCP server.
    pub allow_loopback: bool,
}

/// The guard refused to connect to `ip`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("mcp: refusing to dial loopback/link-local/metadata address {ip}")]
pub struct BlockedDial {
    /// The refused address (an IPv4-mapped IPv6 address as IPv4).
    pub ip: IpAddr,
}

/// Whether the guard refuses `ip`: metadata, loopback, link-local, unspecified and multicast
/// addresses. An address that carries an IPv4 address (IPv4-mapped, IPv4-compatible, SIIT,
/// NAT64, 6to4, Teredo) is judged by it, and the RFC 8215 local-use NAT64 prefix
/// (`64:ff9b:1::/48`) as a whole.
pub fn is_blocked_dial_ip(ip: IpAddr) -> bool {
    dial::is_blocked(ip)
}

/// Whether the guard lets `ip` through; with `allow_loopback`, loopback (and only loopback)
/// passes.
pub fn dial_allowed(ip: IpAddr, allow_loopback: bool) -> bool {
    (allow_loopback && dial::is_loopback(ip)) || !dial::is_blocked(ip)
}

fn guard(ip: IpAddr, g: DialGuard) -> std::result::Result<(), BlockedDial> {
    if dial_allowed(ip, g.allow_loopback) {
        Ok(())
    } else {
        Err(BlockedDial {
            ip: ip.to_canonical(),
        })
    }
}

/// The guard on the host of `url` when it is an IP literal; hostnames are left to
/// [`GuardResolver`].
pub(crate) fn check_url_host(url: &Url, g: DialGuard) -> std::result::Result<(), BlockedDial> {
    match url.host() {
        Some(Host::Ipv4(v4)) => guard(v4.into(), g),
        Some(Host::Ipv6(v6)) => guard(v6.into(), g),
        Some(Host::Domain(_)) | None => Ok(()),
    }
}

/// The system resolver, refusing a name when any of its addresses fails the guard.
struct GuardResolver(DialGuard);

impl Resolve for GuardResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let g = self.0;
        Box::pin(async move {
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((name.as_str(), 0)).await?.collect();
            for addr in &addrs {
                guard(addr.ip(), g)?;
            }
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

/// Why the client refused a redirect.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub(crate) enum RedirectError {
    #[error("mcp: stopped after {max} redirects", max = MAX_REDIRECTS)]
    TooMany,
    /// The target leaves the configured origin; its password is redacted.
    #[error("mcp: refusing a redirect to another origin: {0}")]
    OffOrigin(String),
    /// The dial guard refused the target's IP-literal host.
    #[error(transparent)]
    Blocked(#[from] BlockedDial),
}

/// Whether `u` is an http(s) URL with a host.
fn is_http_with_host(u: &Url) -> bool {
    matches!(u.scheme(), "http" | "https") && u.host_str().is_some_and(|h| !h.is_empty())
}

/// Whether `u` has the scheme, host and effective port that `base` has, an http(s) URL.
fn same_origin(base: &Url, u: &Url) -> bool {
    is_http_with_host(base) && base.origin() == u.origin()
}

/// `u` with its password, if any, replaced by `xxxxx`.
fn redacted(u: &Url) -> String {
    if u.password().is_none() {
        return u.as_str().to_owned();
    }
    let mut u = u.clone();
    // A URL with a password has a host, so it takes a new one.
    let _ = u.set_password(Some("xxxxx"));
    u.into()
}

/// Follows at most [`MAX_REDIRECTS`] redirects, each on the origin of `base` and past the dial
/// guard (reqwest skips the resolver for IP-literal hosts).
fn redirect_policy(base: Url, g: DialGuard) -> Policy {
    Policy::custom(move |attempt| {
        if attempt.previous().len() > MAX_REDIRECTS {
            return attempt.error(RedirectError::TooMany);
        }
        if !same_origin(&base, attempt.url()) {
            let to = redacted(attempt.url());
            return attempt.error(RedirectError::OffOrigin(to));
        }
        if let Err(e) = check_url_host(attempt.url(), g) {
            return attempt.error(RedirectError::Blocked(e));
        }
        attempt.follow()
    })
}

/// The HTTP client for `cfg.dial_guard`, `cfg.insecure` and `cfg.timeout`. With a dial guard
/// the client uses no proxy (the guard must see the MCP host, not a proxy's), the guarded
/// resolver and the same-origin redirect policy for `endpoint`.
pub(crate) fn build_http_client(endpoint: &Url, cfg: &HttpConfig) -> Result<HttpClient> {
    let mut b = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .tcp_keepalive(Duration::from_secs(30))
        .tls_danger_accept_invalid_certs(cfg.insecure);
    if let Some(t) = cfg.timeout {
        b = b.timeout(t);
    }
    let proxy = cfg.proxy.as_deref().filter(|p| !p.is_empty());
    if let Some(g) = cfg.dial_guard {
        if proxy.is_some() {
            return Err(McpError::Http(
                "mcp http: proxy cannot be combined with dial_guard".into(),
            ));
        }
        b = b
            .no_proxy()
            .dns_resolver(Arc::new(GuardResolver(g)))
            .redirect(redirect_policy(endpoint.clone(), g));
    } else if let Some(proxy_str) = proxy {
        let u = Url::parse(proxy_str).map_err(|e| LlmError::InvalidProxy {
            proxy: proxy_str.to_owned(),
            source: Box::new(e),
        })?;
        match u.scheme() {
            "http" | "https" | "socks5" => {}
            s => return Err(LlmError::UnsupportedProxyScheme(s.to_owned()).into()),
        }
        let p = reqwest::Proxy::all(u.as_str()).map_err(|e| LlmError::InvalidProxy {
            proxy: proxy_str.to_owned(),
            source: Box::new(e),
        })?;
        b = b.proxy(p);
    }
    let client = b.build().map_err(LlmError::from)?;
    Ok(HttpClient::new(Arc::new(ReqwestTransport::new(client))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    #[test]
    fn allow_loopback_exempts_only_loopback() {
        let cases = [
            ("127.0.0.1", false, true),
            ("127.10.20.30", false, true),
            ("::1", false, true),
            ("::ffff:127.0.0.1", false, true),
            ("169.254.169.254", false, false),
            ("::ffff:169.254.169.254", false, false),
            ("169.254.10.1", false, false),
            ("fe80::1", false, false),
            ("fd00:ec2::254", false, false),
            ("fd00:ec2::23", false, false),
            ("fd20:ce::254", false, false),
            ("fd20:ce::253", true, true),
            ("100.100.100.200", false, false),
            ("168.63.129.16", false, false),
            ("192.0.0.192", false, false),
            ("64:ff9b::192.0.0.192", false, false),
            ("64:ff9b::169.254.169.254", false, false),
            ("64:ff9b::127.0.0.1", false, false),
            ("64:ff9b:1::1", false, false),
            ("::169.254.169.254", false, false),
            ("::ffff:0:169.254.169.254", false, false),
            ("2002:a9fe:a9fe::1", false, false),
            ("2002:7f00:1::", false, false),
            // Teredo: 169.254.169.254 as the server, then inverted as the client.
            ("2001:0:a9fe:a9fe::1", false, false),
            ("2001:0:4136:e378:8000:63bf:5601:5601", false, false),
            ("2001:0:4136:e378:8000:63bf:3fff:fdd2", true, true),
            ("2002:808:808::1", true, true),
            ("::ffff:0:10.0.0.5", true, true),
            ("0.0.0.0", false, false),
            ("::", false, false),
            ("224.0.0.1", false, false),
            ("ff02::1", false, false),
            ("10.0.0.5", true, true),
            ("192.168.1.10", true, true),
            ("8.8.8.8", true, true),
            ("64:ff9b::8.8.8.8", true, true),
        ];
        for (s, allowed, allowed_on) in cases {
            assert_eq!(dial_allowed(ip(s), false), allowed, "{s}");
            assert_eq!(dial_allowed(ip(s), true), allowed_on, "{s}");
        }
        let url = Url::parse("http://[::ffff:127.0.0.1]:1/").expect("valid url");
        assert_eq!(
            check_url_host(&url, DialGuard::default()).map_err(|e| e.to_string()),
            Err("mcp: refusing to dial loopback/link-local/metadata address 127.0.0.1".to_owned())
        );
        assert_eq!(
            check_url_host(
                &url,
                DialGuard {
                    allow_loopback: true
                }
            ),
            Ok(())
        );
    }

    #[test]
    fn redaction_hides_only_the_password() {
        let u = |s: &str| Url::parse(s).expect("valid url");
        assert_eq!(
            redacted(&u("http://u:secret@h.example:8080/x")),
            "http://u:xxxxx@h.example:8080/x"
        );
        assert_eq!(redacted(&u("http://u@h.example/")), "http://u@h.example/");
    }
}
