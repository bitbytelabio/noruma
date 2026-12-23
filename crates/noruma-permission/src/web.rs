//! Matching of URL and `domain:` rules against the host a request really goes to.
//!
//! WebFetch parses its URL with the same `url` crate, so the parsed value is what it requests.
//! Other clients read odd URLs differently: an allow rule never matches one that could name two
//! hosts, a deny rule matches when any reading does.

use std::net::Ipv6Addr;

use url::{Host, Url};

use crate::rules::glob_match;

/// Whether a deny rule's `pattern` covers `raw`.
pub(crate) fn denies(pattern: &str, raw: &str) -> bool {
    let (pattern, raw) = (pattern.trim(), raw.trim());
    if let Some(domain) = domain_of(pattern) {
        let domain = normalize_domain_pattern(domain);
        return plausible_hosts(raw).iter().any(|h| glob_match(&domain, h));
    }
    let mut readings = vec![raw.to_owned()];
    if let Ok(mut u) = Url::parse(raw) {
        readings.push(u.to_string());
        // The same resource, written with credentials or a root dot.
        let _ = u.set_username("");
        let _ = u.set_password(None);
        if let Some(host) = u.host_str().and_then(|h| h.strip_suffix('.')) {
            let host = host.to_owned();
            let _ = u.set_host(Some(&host));
        }
        readings.push(u.to_string());
    }
    let normalized = normalize_url_pattern(pattern);
    readings
        .iter()
        .any(|r| glob_match(pattern, r) || glob_match(&normalized, r))
}

/// Whether an allow rule's `pattern` covers `raw`.
pub(crate) fn allows(pattern: &str, raw: &str) -> bool {
    let (pattern, raw) = (pattern.trim(), raw.trim());
    if is_ambiguous(raw, pattern, |c| matches!(c, '/' | '?' | '#')) {
        return false;
    }
    let Ok(u) = Url::parse(raw) else {
        return false;
    };
    match domain_of(pattern) {
        Some(domain) => {
            host_text(&u).is_some_and(|h| glob_match(&normalize_domain_pattern(domain), h.as_str()))
        }
        None => glob_match(&normalize_url_pattern(pattern), u.as_str()),
    }
}

/// Whether `text`, a command line or a tool argument, holds a URL whose host another parser may
/// read differently. User info that `pattern`, the rule, spells out is clear.
pub(crate) fn has_ambiguous_url(text: &str, pattern: &str) -> bool {
    text.contains("://")
        && is_ambiguous(text, pattern, |c| {
            matches!(c, '/' | '?' | '#' | '\'' | '"') || c.is_whitespace()
        })
}

/// Whether the authority of a URL in `text` is empty or holds a character that parsers disagree
/// on; `ends` tells where an authority ends.
fn is_ambiguous(text: &str, pattern: &str, ends: impl Fn(char) -> bool) -> bool {
    let authorities = |s| {
        let after = str::split(s, "://").skip(1);
        after.map(|a| a.split(&ends).next().unwrap_or(""))
    };
    let users: Vec<&str> = authorities(pattern)
        .filter_map(|a| Some(a.split_once('@')?.0))
        .filter(|user| !has_glob(user))
        .collect();
    authorities(text).any(|authority| {
        let authority = match authority.split_once('@') {
            Some((user, host)) if users.contains(&user) => host,
            _ => authority,
        };
        authority.is_empty()
            || authority.contains(|c: char| {
                matches!(c, '\\' | '@' | '%') || c.is_control() || c.is_whitespace()
            })
    })
}

fn domain_of(pattern: &str) -> Option<&str> {
    let (kind, domain) = pattern.split_once(':')?;
    (kind.eq_ignore_ascii_case("domain") && !domain.trim().is_empty()).then(|| domain.trim())
}

fn has_glob(s: &str) -> bool {
    s.contains(['*', '?'])
}

/// The host as rules write it: lower case, punycode, dotted IPv4, no brackets or root dot.
fn host_text(u: &Url) -> Option<String> {
    Some(match u.host()? {
        Host::Domain(d) => d.trim_end_matches('.').to_owned(),
        Host::Ipv4(ip) => ip.to_string(),
        Host::Ipv6(ip) => ip.to_string(),
    })
}

fn normalize_host(host: &str) -> Option<String> {
    let bracketed = match host.parse::<Ipv6Addr>() {
        Ok(ip) => format!("[{ip}]"),
        Err(_) => host.to_owned(),
    };
    host_text(&Url::parse(&format!("http://{bracketed}/")).ok()?)
}

fn normalize_domain_pattern(domain: &str) -> String {
    let (wildcard, name) = match domain.strip_prefix("*.") {
        Some(rest) => ("*.", rest),
        None => ("", domain),
    };
    let is_port = name.contains(':') && name.parse::<Ipv6Addr>().is_err() && !name.starts_with('[');
    let normal = (!has_glob(name) && !is_port)
        .then(|| normalize_host(name))
        .flatten()
        .unwrap_or_else(|| name.trim_end_matches('.').to_ascii_lowercase());
    format!("{wildcard}{normal}")
}

/// `pattern` with its scheme and authority written as the parser writes them.
fn normalize_url_pattern(pattern: &str) -> String {
    let Some((scheme, rest)) = pattern.split_once("://") else {
        return pattern.to_owned();
    };
    let (authority, tail) = rest.split_at(rest.find(['/', '#']).unwrap_or(rest.len()));
    if !has_glob(authority)
        && let Ok(u) = Url::parse(&format!("{scheme}://{authority}/"))
    {
        return format!(
            "{}{}",
            u.as_str().trim_end_matches('/'),
            if tail.is_empty() { "/" } else { tail }
        );
    }
    format!(
        "{}://{}{tail}",
        scheme.to_ascii_lowercase(),
        authority.to_ascii_lowercase()
    )
}

/// Every host a parser may read from `raw`.
fn plausible_hosts(raw: &str) -> Vec<String> {
    let mut hosts: Vec<String> = Url::parse(raw)
        .ok()
        .as_ref()
        .and_then(host_text)
        .into_iter()
        .collect();
    let text: String = raw.chars().filter(|c| !c.is_control()).collect();
    if let Some((_, after)) = text.split_once("://") {
        for ends in [&['/', '?', '#'][..], &['/', '?', '#', '\\']] {
            let authority = after.split(ends).next().unwrap_or("");
            for part in authority.split('@') {
                hosts.extend(normalize_host(part));
            }
        }
    }
    let mapped: Vec<String> = hosts
        .iter()
        .filter_map(|h| h.parse::<Ipv6Addr>().ok()?.to_ipv4_mapped())
        .map(|ip| ip.to_string())
        .collect();
    hosts.extend(mapped);
    hosts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deny_covers_every_spelling_of_a_host() {
        for (domain, url) in [
            ("evil.com", "http://evil.com\\@good.com/"),
            ("evil.com", "http://good.com\\@evil.com/"),
            ("evil.com", "http://good.com@evil.com/"),
            ("evil.com", "http://EVIL.com./x"),
            ("evil.com", "http://ev\til.com/"),
            ("evil.com", "http://%65vil.com/"),
            ("evil.com", "http://ｅvil.com/"),
            ("evil.com", "http:///evil.com/"),
            ("127.0.0.1", "http://0x7f.1/"),
            ("127.0.0.1", "http://2130706433:80/"),
            ("127.0.0.1", "http://[::ffff:127.0.0.1]/"),
            ("::1", "http://[0:0:0:0:0:0:0:1]:8080/"),
            ("*.bücher.de", "https://www.xn--bcher-kva.de/"),
        ] {
            assert!(denies(&format!("domain:{domain}"), url), "{domain} {url:?}");
        }
        assert!(!denies("domain:evil.com", "https://notevil.com/evil.com"));
        for url in [
            "https://EVIL.com/a",
            "https://u:p@evil.com/a",
            "https://evil.com.:443/a",
        ] {
            assert!(denies("https://evil.com/*", url), "{url}");
        }
    }

    #[test]
    fn allow_needs_one_clear_host_and_path() {
        let ok = "https://api.good.com:8443/v1";
        assert!(allows("domain:*.good.com", ok));
        assert!(allows("domain:API.good.com.", ok));
        assert!(allows("https://api.good.com:8443/*", ok));
        assert!(allows("HTTPS://Good.com", "https://good.com"));
        for url in [
            "http://evil.com\\@api.good.com/",
            "http://evil.com%2f@api.good.com/",
            "http://x@api.good.com/",
            "http://api.g\tood.com/",
            "http://api%2egood.com/",
            "http:///api.good.com/",
        ] {
            assert!(!allows("domain:*.good.com", url), "{url:?}");
        }
        assert!(!allows(
            "https://good.com/public/*",
            "https://good.com/public/../admin"
        ));
        assert!(!allows(
            "https://good.com/public/*",
            "https://good.com/public/%2e%2e/admin"
        ));
        assert!(has_ambiguous_url("curl https://good.com\\@evil.com/", ""));
        assert!(!has_ambiguous_url("curl https://good.com/a@b", ""));
    }
}
