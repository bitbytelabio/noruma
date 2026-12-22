//! WebFetch transport tests: proxy fallback, CheckRedirect, custom DNS resolver, and TLS CA/insecure options.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use noruma_llm::context::Ctx;
use noruma_tool::ToolError;
use noruma_tool::http::CheckRedirect;
use noruma_tool::webfetch::{WebFetchConfig, web_fetch_tool};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use rustls::pki_types::pem::PemObject as _;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use serde_json::value::RawValue;
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _};
use tokio::net::TcpListener;
use url::Url;

const TLS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tls");
const DEAD_PROXY: &str = "http://127.0.0.1:1";

type Seen = Arc<Mutex<Vec<String>>>;

async fn read_head<S: AsyncRead + Unpin>(s: &mut S) -> Option<String> {
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if s.read(&mut b).await.ok()? == 0 {
            return None;
        }
        head.push(b[0]);
    }
    let text = String::from_utf8_lossy(&head).into_owned();
    text.lines().next().map(str::to_owned)
}

async fn serve<F>(answer: F) -> (SocketAddr, Seen)
where
    F: Fn(&str) -> String + Send + Sync + 'static,
{
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let seen: Seen = Arc::default();
    let (answer, log) = (Arc::new(answer), Arc::clone(&seen));
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else {
                return;
            };
            let (answer, log) = (Arc::clone(&answer), Arc::clone(&log));
            tokio::spawn(async move {
                if let Some(line) = read_head(&mut s).await {
                    log.lock().unwrap().push(line.clone());
                    let _ = s.write_all(answer(&line).as_bytes()).await;
                    let _ = s.shutdown().await;
                }
            });
        }
    });
    (addr, seen)
}

fn html(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn redirect(to: &str) -> String {
    format!(
        "HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
}

async fn fetch(cfg: &WebFetchConfig, url: &str) -> (bool, String) {
    let tool = web_fetch_tool(cfg);
    let input = RawValue::from_string(format!("{{\"url\":\"{url}\"}}")).unwrap();
    let res = tool
        .call(&Ctx::background(), &input, None)
        .await
        .expect("WebFetch returns a result");
    (res.is_error, res.flatten())
}

async fn cross_chain() -> ([SocketAddr; 3], [Seen; 3]) {
    let (c, cs) = serve(|_| html("<html><body><h1>final page</h1></body></html>")).await;
    let (b, bs) = serve(move |_| redirect(&format!("http://{c}/c"))).await;
    let (a, as_) = serve(move |_| redirect(&format!("http://{b}/b"))).await;
    ([a, b, c], [as_, bs, cs])
}

fn hop_recorder() -> (CheckRedirect, Arc<Mutex<Vec<String>>>) {
    let hops: Arc<Mutex<Vec<String>>> = Arc::default();
    let log = Arc::clone(&hops);
    let f: CheckRedirect = Arc::new(move |url: &Url, _: &[Url]| {
        log.lock().unwrap().push(url.to_string());
        Ok(())
    });
    (f, hops)
}

struct RecordingResolver {
    target: Option<SocketAddr>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Resolve for RecordingResolver {
    fn resolve(&self, name: Name) -> Resolving {
        self.seen.lock().unwrap().push(name.as_str().to_owned());
        let target = self.target;
        Box::pin(async move {
            match target {
                Some(addr) => {
                    let addrs: Addrs = Box::new(std::iter::once(addr));
                    Ok(addrs)
                }
                None => Err(Box::new(std::io::Error::other("resolve blocked by policy"))
                    as Box<dyn std::error::Error + Send + Sync>),
            }
        })
    }
}

#[tokio::test]
async fn dead_proxy_falls_back_to_the_direct_client() {
    let (origin, seen) = serve(|_| html("<html><body><h1>Direct OK</h1></body></html>")).await;
    let cfg = WebFetchConfig {
        proxy: DEAD_PROXY.into(),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &format!("http://{origin}/")).await;
    assert!(!is_err && out.contains("Direct OK"), "{out}");
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn disable_direct_retry_reports_the_proxy_error() {
    let (origin, seen) = serve(|_| html("<p>unreached</p>")).await;
    let cfg = WebFetchConfig {
        proxy: DEAD_PROXY.into(),
        disable_direct_retry: true,
        ..WebFetchConfig::default()
    };
    let url = format!("http://{origin}/x");
    let (is_err, out) = fetch(&cfg, &url).await;
    assert!(is_err, "{out}");
    assert!(out.starts_with("Error fetching URL:"), "{out}");
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_live_proxy_carries_every_hop_and_check_redirect_sees_them() {
    let ([a, b, c], hits) = cross_chain().await;
    let (proxy, proxied) = serve(move |line| {
        let target = line.split(' ').nth(1).unwrap_or_default().to_owned();
        if target.ends_with("/a") {
            redirect(&format!("http://{b}/b"))
        } else if target.ends_with("/b") {
            redirect(&format!("http://{c}/c"))
        } else {
            html("<html><body><h1>final page</h1></body></html>")
        }
    })
    .await;
    let (check, hops) = hop_recorder();
    let cfg = WebFetchConfig {
        proxy: format!("http://{proxy}"),
        check_redirect: Some(check),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &format!("http://{a}/a")).await;
    assert!(!is_err && out.contains("final page"), "{out}");
    assert_eq!(
        *hops.lock().unwrap(),
        vec![format!("http://{b}/b"), format!("http://{c}/c")]
    );
    assert_eq!(
        *proxied.lock().unwrap(),
        vec![
            format!("GET http://{a}/a HTTP/1.1"),
            format!("GET http://{b}/b HTTP/1.1"),
            format!("GET http://{c}/c HTTP/1.1"),
        ]
    );
    assert!(
        hits.iter().all(|h| h.lock().unwrap().is_empty()),
        "the origins were reached directly"
    );

    let (check, hops) = hop_recorder();
    let cfg = WebFetchConfig {
        proxy: DEAD_PROXY.into(),
        check_redirect: Some(check),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &format!("http://{a}/a")).await;
    assert!(!is_err && out.contains("final page"), "{out}");
    assert_eq!(
        *hops.lock().unwrap(),
        vec![format!("http://{b}/b"), format!("http://{c}/c")]
    );
    assert!(hits.iter().all(|h| h.lock().unwrap().len() == 1));
}

#[tokio::test]
async fn check_redirect_refusal_ends_the_fetch() {
    let ([a, _, _], _) = cross_chain().await;
    let refuse: CheckRedirect =
        Arc::new(|_: &Url, _: &[Url]| Err(ToolError::Http("redirect blocked".into())));
    let cfg = WebFetchConfig {
        check_redirect: Some(refuse),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &format!("http://{a}/a")).await;
    assert!(is_err, "{out}");
    assert!(out.contains("redirect blocked"), "{out}");
}

#[tokio::test]
async fn allowed_hosts_bind_the_first_url_and_every_redirect() {
    let (origin, hits) = serve(|line| {
        if line.contains("/away") {
            return "HTTP/1.1 302 Found\r\nLocation: http://elsewhere.test/page\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_owned();
        }
        html("<html><body><h1>a paper</h1></body></html>")
    })
    .await;
    let cfg = WebFetchConfig {
        resolver: Some(Arc::new(RecordingResolver {
            target: Some(origin),
            seen: Arc::default(),
        })),
        allowed_hosts: Some(vec!["papers.test".into()]),
        ..WebFetchConfig::default()
    };
    let port = origin.port();
    for host in ["papers.test", "api.papers.test", "API.Papers.test"] {
        let (is_err, out) = fetch(&cfg, &format!("http://{host}:{port}/x")).await;
        assert!(!is_err && out.contains("a paper"), "{host}: {out}");
    }
    let served = hits.lock().unwrap().len();
    for host in ["elsewhere.test", "notpapers.test", "papers.test.evil.test"] {
        let (is_err, out) = fetch(&cfg, &format!("http://{host}:{port}/x")).await;
        assert!(
            is_err && out.contains("not among the hosts"),
            "{host}: {out}"
        );
    }
    assert_eq!(hits.lock().unwrap().len(), served, "no request was made");
    let (is_err, out) = fetch(&cfg, &format!("http://papers.test:{port}/away")).await;
    assert!(is_err && out.contains("not among the hosts"), "{out}");
}

#[tokio::test]
async fn custom_resolver_is_called_for_host() {
    let (origin, _) = serve(|_| html("<html><body><h1>resolved ok</h1></body></html>")).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let resolver = Arc::new(RecordingResolver {
        target: Some(origin),
        seen: Arc::clone(&seen),
    });
    let cfg = WebFetchConfig {
        resolver: Some(resolver),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &format!("http://fetch.test:{}/x", origin.port())).await;
    assert!(!is_err && out.contains("resolved ok"), "{out}");
    assert_eq!(*seen.lock().unwrap(), vec!["fetch.test".to_owned()]);
}

#[tokio::test]
async fn a_failing_resolver_fails_the_fetch() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let resolver = Arc::new(RecordingResolver {
        target: None,
        seen: Arc::clone(&seen),
    });
    let cfg = WebFetchConfig {
        resolver: Some(resolver),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, "http://fetch.test/x").await;
    assert!(is_err, "{out}");
    assert!(out.contains("resolve blocked by policy"), "{out}");
    assert_eq!(*seen.lock().unwrap(), vec!["fetch.test".to_owned()]);
}

async fn serve_tls() -> SocketAddr {
    let pem = std::fs::read(format!("{TLS_DIR}/srv.pem")).unwrap();
    let key = std::fs::read(format!("{TLS_DIR}/srv.key")).unwrap();
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&pem)
        .collect::<Result<_, _>>()
        .unwrap();
    let key = PrivateKeyDer::from_pem_slice(&key).unwrap();
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .unwrap();
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(cfg));
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((s, _)) = l.accept().await else {
                return;
            };
            let acc = acceptor.clone();
            tokio::spawn(async move {
                let Ok(mut tls) = acc.accept(s).await else {
                    return;
                };
                answer_tls(&mut tls).await;
            });
        }
    });
    addr
}

async fn answer_tls<S: AsyncRead + AsyncWrite + Unpin>(s: &mut S) {
    if read_head(s).await.is_some() {
        let _ = s
            .write_all(html("<html><body><h1>secure page</h1></body></html>").as_bytes())
            .await;
        let _ = s.shutdown().await;
    }
}

#[tokio::test]
async fn ca_cert_trusts_the_proxy_ca_and_insecure_tls_skips_verification() {
    let addr = serve_tls().await;
    let url = format!("https://secure.test:{}/page", addr.port());
    let make_resolver = || {
        Arc::new(RecordingResolver {
            target: Some(addr),
            seen: Arc::default(),
        }) as Arc<dyn Resolve>
    };

    let cfg = WebFetchConfig {
        resolver: Some(make_resolver()),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &url).await;
    assert!(is_err, "untrusted CA must fail: {out}");

    let cfg = WebFetchConfig {
        ca_cert: format!("{TLS_DIR}/ca.pem"),
        resolver: Some(make_resolver()),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &url).await;
    assert!(!is_err && out.contains("secure page"), "{out}");

    for ca in [
        "/nonexistent/ca.pem".to_owned(),
        format!("{TLS_DIR}/srv.key"),
    ] {
        let cfg = WebFetchConfig {
            ca_cert: ca,
            resolver: Some(make_resolver()),
            ..WebFetchConfig::default()
        };
        let (is_err, out) = fetch(&cfg, &url).await;
        assert!(is_err, "bad CA file must fail: {out}");
    }

    let cfg = WebFetchConfig {
        insecure_tls: true,
        resolver: Some(make_resolver()),
        ..WebFetchConfig::default()
    };
    let (is_err, out) = fetch(&cfg, &url).await;
    assert!(!is_err && out.contains("secure page"), "{out}");
}
