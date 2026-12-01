//! Local HTTP OAuth callback server racing with manual stdin URL/code paste.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::extract::Query;
use axum::response::Html;
use axum::routing::get;
use tokio::io::{AsyncBufReadExt as _, BufReader};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use url::Url;

const CALLBACK_TIMEOUT: Duration = Duration::from_secs(5 * 60);
const SUCCESS_HTML: &str = "<!doctype html><html><body><h1>Login complete</h1><p>You can close this tab.</p></body></html>";

/// Result received from the OAuth redirect callback or stdin paste.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallbackCode {
    pub code: String,
    pub state: Option<String>,
}

/// Bound local callback listener ready to serve one redirect.
pub struct CallbackServer {
    listener: TcpListener,
    pub port: u16,
    path: String,
}

impl CallbackServer {
    /// Binds `127.0.0.1:<port>`. If `allow_fallback` is true and `port` is busy, binds port 0.
    pub async fn bind(
        port: u16,
        path: &str,
        allow_fallback: bool,
        busy_error: &str,
    ) -> Result<CallbackServer, String> {
        let listener = match TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], port))).await {
            Ok(l) => l,
            Err(_) if allow_fallback => TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
                .await
                .map_err(|e| format!("bind callback port: {e}"))?,
            Err(_) => return Err(busy_error.to_owned()),
        };
        let actual_port = listener
            .local_addr()
            .map_err(|e| format!("local_addr: {e}"))?
            .port();
        Ok(CallbackServer {
            listener,
            port: actual_port,
            path: path.to_owned(),
        })
    }

    /// Waits for either an HTTP callback or a pasted redirect URL / `code#state` on stdin.
    pub async fn wait(self) -> Result<CallbackCode, String> {
        let (tx, rx) = oneshot::channel::<Result<CallbackCode, String>>();
        let tx = Arc::new(Mutex::new(Some(tx)));
        let tx_http = Arc::clone(&tx);

        let app = Router::new().route(
            &self.path,
            get(move |Query(q): Query<HashMap<String, String>>| {
                let tx_http = Arc::clone(&tx_http);
                async move {
                    if let Some(err) = q.get("error") {
                        let desc = q.get("error_description").cloned().unwrap_or_default();
                        if let Some(sender) = tx_http.lock().unwrap().take() {
                            let _ = sender.send(Err(format!("oauth error: {err} {desc}")));
                        }
                        return Html("<html><body><h1>Login failed</h1><p>You can close this tab.</p></body></html>");
                    }
                    if let Some(code) = q.get("code") {
                        let res = CallbackCode {
                            code: code.clone(),
                            state: q.get("state").cloned(),
                        };
                        if let Some(sender) = tx_http.lock().unwrap().take() {
                            let _ = sender.send(Ok(res));
                        }
                    }
                    Html(SUCCESS_HTML)
                }
            }),
        );

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(self.listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        let stdin_fut = async {
            let mut reader = BufReader::new(tokio::io::stdin());
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) => {
                        std::future::pending::<()>().await;
                    }
                    Ok(_) => {
                        if let Some(parsed) = parse_pasted_code(&line) {
                            return Ok(parsed);
                        }
                    }
                    Err(_) => {
                        std::future::pending::<()>().await;
                    }
                }
            }
        };

        let result = tokio::select! {
            res = rx => res.map_err(|_| "callback channel closed".to_owned())?,
            res = stdin_fut => res,
            () = tokio::time::sleep(CALLBACK_TIMEOUT) => Err("OAuth login timed out after 5 minutes".to_owned()),
        };

        let _ = shutdown_tx.send(());
        let _ = server_task.await;
        result
    }
}

/// Parses a pasted redirect URL (`http://...?code=...&state=...`) or `code#state` or bare code.
pub fn parse_pasted_code(raw: &str) -> Option<CallbackCode> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(u) = Url::parse(s) {
        let mut code = None;
        let mut state = None;
        for (k, v) in u.query_pairs() {
            if k == "code" {
                code = Some(v.into_owned());
            } else if k == "state" {
                state = Some(v.into_owned());
            }
        }
        if let Some(code) = code {
            return Some(CallbackCode { code, state });
        }
    }
    if let Some((c, st)) = s.split_once('#')
        && !c.is_empty()
    {
        return Some(CallbackCode {
            code: c.to_owned(),
            state: (!st.is_empty()).then(|| st.to_owned()),
        });
    }
    Some(CallbackCode {
        code: s.to_owned(),
        state: None,
    })
}
