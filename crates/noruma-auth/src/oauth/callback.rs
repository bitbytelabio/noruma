//! Local HTTP OAuth callback server racing with manual stdin URL/code paste.

use std::collections::HashMap;
use std::net::{Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::extract::Query;
use axum::http::StatusCode;
use axum::response::Html;
use axum::routing::get;
use tokio::io::{AsyncBufReadExt as _, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use url::Url;

const CALLBACK_TIMEOUT: Duration = Duration::from_secs(5 * 60);
const SUCCESS_HTML: &str = "<!doctype html><html><body><h1>Login complete</h1><p>You can close this tab.</p></body></html>";
const ERROR_HTML: &str =
    "<!doctype html><html><body><h1>Login failed</h1><p>You can close this tab.</p></body></html>";
const INVALID_HTML: &str = "<!doctype html><html><body><h1>Invalid callback</h1><p>Missing or mismatched OAuth parameters.</p></body></html>";

/// Result received from the OAuth redirect callback or stdin paste.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallbackCode {
    pub code: String,
    pub state: Option<String>,
}

/// Bound local callback listener(s) ready to serve one redirect (IPv4 + best-effort IPv6).
pub struct CallbackServer {
    listeners: Vec<TcpListener>,
    pub port: u16,
    path: String,
}

impl CallbackServer {
    /// Binds `127.0.0.1:<port>` (and best-effort `[::1]:<actual_port>`).
    /// If `allow_fallback` is true and `port` is busy, binds an ephemeral port.
    pub async fn bind(
        port: u16,
        path: &str,
        allow_fallback: bool,
        busy_error: &str,
    ) -> Result<CallbackServer, String> {
        let v4 = match TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], port))).await {
            Ok(l) => l,
            Err(_) if allow_fallback => TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
                .await
                .map_err(|e| format!("bind callback port: {e}"))?,
            Err(_) => return Err(busy_error.to_owned()),
        };
        let actual_port = v4
            .local_addr()
            .map_err(|e| format!("local_addr: {e}"))?
            .port();
        let mut listeners = vec![v4];
        if let Ok(v6) =
            TcpListener::bind(SocketAddr::from((Ipv6Addr::LOCALHOST, actual_port))).await
        {
            listeners.push(v6);
        }
        Ok(CallbackServer {
            listeners,
            port: actual_port,
            path: path.to_owned(),
        })
    }

    /// Waits for either an HTTP callback (matching `expected_state`) or a pasted redirect URL /
    /// `code#state` on stdin.
    pub async fn wait(self, expected_state: &str) -> Result<CallbackCode, String> {
        let (tx, rx) = oneshot::channel::<Result<CallbackCode, String>>();
        let tx = Arc::new(Mutex::new(Some(tx)));
        let expected = Arc::new(expected_state.to_owned());

        let tx_http = Arc::clone(&tx);
        let expected_http = Arc::clone(&expected);
        let app = Router::new().route(
            &self.path,
            get(move |Query(q): Query<HashMap<String, String>>| {
                let tx_http = Arc::clone(&tx_http);
                let expected_http = Arc::clone(&expected_http);
                async move {
                    let state_matches =
                        q.get("state").map(String::as_str) == Some(expected_http.as_str());
                    if let Some(err) = q.get("error") {
                        if !state_matches {
                            return (StatusCode::BAD_REQUEST, Html(INVALID_HTML));
                        }
                        let desc = q.get("error_description").cloned().unwrap_or_default();
                        if let Ok(mut slot) = tx_http.lock()
                            && let Some(sender) = slot.take()
                        {
                            let _ = sender
                                .send(Err(format!("oauth error: {err} {desc}").trim().to_owned()));
                        }
                        return (StatusCode::OK, Html(ERROR_HTML));
                    }
                    if let Some(code) = q.get("code").filter(|c| !c.is_empty()) {
                        if !state_matches {
                            return (StatusCode::BAD_REQUEST, Html(INVALID_HTML));
                        }
                        let res = CallbackCode {
                            code: code.clone(),
                            state: q.get("state").cloned(),
                        };
                        if let Ok(mut slot) = tx_http.lock()
                            && let Some(sender) = slot.take()
                        {
                            let _ = sender.send(Ok(res));
                        }
                        return (StatusCode::OK, Html(SUCCESS_HTML));
                    }
                    (StatusCode::BAD_REQUEST, Html(INVALID_HTML))
                }
            }),
        );

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut server_tasks = Vec::with_capacity(self.listeners.len());
        for listener in self.listeners {
            let app_clone = app.clone();
            let mut rx_clone = shutdown_rx.clone();
            server_tasks.push(tokio::spawn(async move {
                let _ = axum::serve(listener, app_clone)
                    .with_graceful_shutdown(async move {
                        let _ = rx_clone.wait_for(|&stopped| stopped).await;
                    })
                    .await;
            }));
        }

        let stdin_fut = async {
            let mut reader = BufReader::new(tokio::io::stdin());
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => {
                        std::future::pending::<()>().await;
                    }
                    Ok(_) => {
                        if let Some(parsed) = parse_pasted_code(&line) {
                            return parsed;
                        }
                    }
                }
            }
        };

        let result = tokio::select! {
            res = rx => res.map_err(|_| "callback channel closed".to_owned())?,
            res = stdin_fut => res,
            () = tokio::time::sleep(CALLBACK_TIMEOUT) => Err("OAuth login timed out after 5 minutes".to_owned()),
        };

        let _ = shutdown_tx.send(true);
        for task in server_tasks {
            let _ = task.await;
        }
        result
    }
}

/// Parses a pasted redirect URL (`http://...?code=...&state=...`), query string
/// (`code=...&state=...`), `code#state`, or bare code. Returns `Some(Err(..))` for an OAuth
/// error redirect URL instead of treating the URL as an authorization code.
pub fn parse_pasted_code(raw: &str) -> Option<Result<CallbackCode, String>> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(u) = Url::parse(s) {
        let mut code = None;
        let mut state = None;
        let mut err = None;
        let mut err_desc = None;
        for (k, v) in u.query_pairs() {
            match k.as_ref() {
                "code" if !v.is_empty() => code = Some(v.into_owned()),
                "state" if !v.is_empty() => state = Some(v.into_owned()),
                "error" if !v.is_empty() => err = Some(v.into_owned()),
                "error_description" if !v.is_empty() => err_desc = Some(v.into_owned()),
                _ => {}
            }
        }
        if let Some(e) = err {
            let msg = match err_desc {
                Some(d) => format!("oauth error: {e} {d}"),
                None => format!("oauth error: {e}"),
            };
            return Some(Err(msg));
        }
        return code.map(|c| Ok(CallbackCode { code: c, state }));
    }
    if s.contains("code=") || s.contains("error=") {
        let query = s.trim_start_matches('?');
        let mut code = None;
        let mut state = None;
        let mut err = None;
        for (k, v) in url::form_urlencoded::parse(query.as_bytes()) {
            match k.as_ref() {
                "code" if !v.is_empty() => code = Some(v.into_owned()),
                "state" if !v.is_empty() => state = Some(v.into_owned()),
                "error" if !v.is_empty() => err = Some(v.into_owned()),
                _ => {}
            }
        }
        if let Some(e) = err {
            return Some(Err(format!("oauth error: {e}")));
        }
        if let Some(c) = code {
            return Some(Ok(CallbackCode { code: c, state }));
        }
    }
    if let Some((c, st)) = s.split_once('#')
        && !c.is_empty()
    {
        return Some(Ok(CallbackCode {
            code: c.to_owned(),
            state: (!st.is_empty()).then(|| st.to_owned()),
        }));
    }
    Some(Ok(CallbackCode {
        code: s.to_owned(),
        state: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pasted_error_url_returns_err_not_code() {
        let res = parse_pasted_code("http://localhost:1455/auth/callback?error=access_denied")
            .expect("parsed");
        assert!(res.is_err());
    }

    #[test]
    fn pasted_query_and_hash_forms_parse() {
        let q = parse_pasted_code("code=abc&state=xyz").unwrap().unwrap();
        assert_eq!(q.code, "abc");
        assert_eq!(q.state.as_deref(), Some("xyz"));

        let h = parse_pasted_code("abc#xyz").unwrap().unwrap();
        assert_eq!(h.code, "abc");
        assert_eq!(h.state.as_deref(), Some("xyz"));
    }
}
