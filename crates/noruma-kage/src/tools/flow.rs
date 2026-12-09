//! Reading recorded flows into the shapes the kage engines take.

use std::fmt::Write as _;

use kage_proxy::{ScanView, SnippetFormat};
use kage_rewrite::{Header, Input, Request, Response};

use crate::error::{KageError, Result};
use crate::runtime::KageHandle;
use crate::uri::KageUri;

/// The exchange id of a `kage://flow/<id>` URI.
pub(crate) fn flow_id(uri: &str) -> Result<String> {
    match uri.parse::<KageUri>()? {
        KageUri::Flow(id) => Ok(id),
        other => Err(KageError::Input(format!("{other} is not a flow URI"))),
    }
}

/// Flow `id` with bodies cut at `max_body`; the response body is content-decoded.
pub(crate) async fn view(h: &KageHandle, id: &str, max_body: usize) -> Result<ScanView> {
    let key = id.to_owned();
    let v = h
        .store(move |t| Ok(t.scan_view(&key, max_body)?))
        .await?
        .ok_or_else(|| KageError::NotFound(format!("flow {id}")))?;
    h.inner.remember_flow(id, &v.url);
    Ok(v)
}

/// The start line and `Name: value` header lines of a stored message head.
pub(crate) fn parse_head(head: &str) -> (String, Vec<(String, String)>) {
    let mut lines = head.lines();
    let first = lines.next().unwrap_or_default().trim_end().to_owned();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .filter(|(n, _)| !n.trim().is_empty())
        .map(|(n, v)| (n.trim().to_owned(), v.trim().to_owned()))
        .collect();
    (first, headers)
}

/// `headers` keyed by canonical name, values in order.
pub(crate) fn header_map(headers: &[(String, String)]) -> Header {
    let mut map = Header::new();
    for (n, v) in headers {
        map.entry(kage_http::canonical_key(n))
            .or_default()
            .push(v.as_bytes().to_vec());
    }
    map
}

/// The request and response of `v` as rewrite-engine input.
pub(crate) fn rewrite_input(v: &ScanView) -> Result<Input<'static>> {
    let url = v
        .url
        .parse::<http::Uri>()
        .map_err(|e| KageError::Input(format!("flow URL {}: {e}", v.url)))?;
    Ok(Input {
        request: Request {
            method: v.method.clone(),
            url,
            header: header_map(&parse_head(&v.req_head).1),
            body: v.req_body.clone(),
        },
        response: Response {
            status: i64::from(v.status),
            header: header_map(&parse_head(&v.resp_head).1),
            body: v.resp_body.clone(),
        },
        stream: false,
        is_binary: None,
    })
}

/// Flow `id`'s request as raw HTTP/1 bytes.
pub(crate) async fn raw_h1(h: &KageHandle, id: &str) -> Result<Vec<u8>> {
    let key = id.to_owned();
    let text = h
        .store(move |t| Ok(t.export_snippet(&key, SnippetFormat::Http)?))
        .await?
        .ok_or_else(|| KageError::NotFound(format!("flow {id}")))?;
    // The snippet is Latin-1 text: one char per byte.
    Ok(text
        .chars()
        .map(|c| u8::try_from(u32::from(c)).unwrap_or(b'?'))
        .collect())
}

/// `scheme://host:port` and the host of `url`.
pub(crate) fn endpoint(url: &str) -> Result<(String, String)> {
    let u = url::Url::parse(url).map_err(|e| KageError::Input(format!("URL {url}: {e}")))?;
    let host = u
        .host_str()
        .ok_or_else(|| KageError::Input(format!("URL {url} has no host")))?
        .to_owned();
    let port = u
        .port_or_known_default()
        .ok_or_else(|| KageError::Input(format!("URL {url} has no port")))?;
    Ok((format!("{}://{host}:{port}", u.scheme()), host))
}

/// The host of `url` without brackets, when it has one.
pub(crate) fn host_of(url: &str) -> Option<String> {
    let u = url::Url::parse(url).ok()?;
    Some(match u.host()? {
        url::Host::Ipv6(ip) => ip.to_string(),
        h => h.to_string(),
    })
}

/// Lowercase hex of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Decodes lowercase or uppercase hex.
pub(crate) fn unhex(s: &str) -> Result<Vec<u8>> {
    let s: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !s.len().is_multiple_of(2) {
        return Err(KageError::Input(
            "hex needs an even number of digits".into(),
        ));
    }
    s.chunks(2)
        .map(|p| {
            std::str::from_utf8(p)
                .ok()
                .and_then(|d| u8::from_str_radix(d, 16).ok())
                .ok_or_else(|| KageError::Input("invalid hex digit".into()))
        })
        .collect()
}

/// `bytes` as text when it is UTF-8 without NUL, else as hex.
pub(crate) fn render(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) if !s.contains('\0') => s.to_owned(),
        _ => format!("hex:{}", hex(bytes)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_parsing() {
        let (first, h) = parse_head("GET /a HTTP/1.1\r\nHost: x\r\nX-A: 1: 2\r\n\r\n");
        assert_eq!(first, "GET /a HTTP/1.1");
        assert_eq!(
            h,
            vec![
                ("Host".to_owned(), "x".to_owned()),
                ("X-A".to_owned(), "1: 2".to_owned())
            ]
        );
    }

    #[test]
    fn hex_round_trip_and_render() {
        assert_eq!(unhex(&hex(&[0, 255, 16])).expect("hex"), vec![0, 255, 16]);
        assert!(unhex("abc").is_err());
        assert_eq!(render(b"ok"), "ok");
        assert_eq!(render(b"a\0"), "hex:6100");
    }

    #[test]
    fn endpoint_defaults_port() {
        assert_eq!(
            endpoint("https://Example.com/x").expect("url"),
            (
                "https://example.com:443".to_owned(),
                "example.com".to_owned()
            )
        );
        assert_eq!(host_of("http://[::1]:8/").as_deref(), Some("::1"));
    }
}
