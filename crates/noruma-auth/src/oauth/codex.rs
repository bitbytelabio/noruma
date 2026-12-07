//! OpenAI Codex (ChatGPT Plus/Pro) browser OAuth, device flow, JWT identity, and token refresh.

use std::time::Duration;

use base64::Engine as _;
use noruma_llm::openai_codex::CODEX_ORIGINATOR;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use url::Url;

use super::callback::{CallbackCode, CallbackServer, parse_pasted_code};
use super::pkce::{Pkce, random_hex};
use super::{LoginChallenge, LoginMode, PendingLogin, login_expiry_ms};
use crate::error::{AuthError, Result};
use crate::store::{AuthProvider, OAuthCredential, now_ms};

pub const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
pub const DEFAULT_AUTH_BASE: &str = "https://auth.openai.com";
const SCOPES: &str =
    "openid profile email offline_access api.connectors.read api.connectors.invoke";
const CALLBACK_PORT: u16 = 1455;
const CALLBACK_PATH: &str = "/auth/callback";
const REDIRECT_URI: &str = "http://localhost:1455/auth/callback";
const DEVICE_REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";

/// How long [`finish_device`] polls before answering [`AuthError::LoginPending`].
const DEVICE_FINISH_BUDGET: Duration = Duration::from_secs(120);
/// How long the CLI device login ([`login_device`]) polls in total.
const DEVICE_LOGIN_BUDGET: Duration = Duration::from_mins(16);

const JWT_AUTH_CLAIM: &str = "https://api.openai.com/auth";
const JWT_PROFILE_CLAIM: &str = "https://api.openai.com/profile";

fn de_opt_u64_or_string<'de, D>(d: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(d)?;
    Ok(match val {
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok(),
        _ => None,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TokenResponse {
    access_token: String,
    refresh_token: Option<String>,
    id_token: Option<String>,
    expires_in: Option<i64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DeviceCodeResponse {
    device_auth_id: String,
    user_code: String,
    #[serde(deserialize_with = "de_opt_u64_or_string")]
    interval: Option<u64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DevicePollResponse {
    authorization_code: String,
    code_verifier: String,
}

#[derive(Debug, Default)]
pub struct CodexJwtIdentity {
    pub account_id: Option<String>,
    pub plan_type: Option<String>,
    pub email: Option<String>,
}

/// Decodes a JWT payload and extracts Codex account id, lowercased plan type, and lowercased email.
pub fn parse_jwt_identity(token: &str) -> CodexJwtIdentity {
    let mut out = CodexJwtIdentity::default();
    let mut parts = token.split('.');
    let _hdr = parts.next();
    let Some(payload_b64) = parts.next() else {
        return out;
    };
    if parts.next().is_none() || parts.next().is_some() {
        return out;
    }
    let Ok(decoded) = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload_b64)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(payload_b64))
        .or_else(|_| base64::engine::general_purpose::STANDARD.decode(payload_b64))
    else {
        return out;
    };
    let Ok(v) = serde_json::from_slice::<Value>(&decoded) else {
        return out;
    };
    if let Some(auth) = v.get(JWT_AUTH_CLAIM) {
        out.account_id = auth
            .get("chatgpt_account_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        out.plan_type = auth
            .get("chatgpt_plan_type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
    }
    if let Some(profile) = v.get(JWT_PROFILE_CLAIM) {
        out.email = profile
            .get("email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
    }
    if out.email.is_none() {
        out.email = v
            .get("email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
    }
    out
}

fn merge_identity(access: &str, id_token: Option<&str>) -> CodexJwtIdentity {
    let mut id = parse_jwt_identity(access);
    if let Some(idt) = id_token {
        let from_id = parse_jwt_identity(idt);
        if id.account_id.is_none() {
            id.account_id = from_id.account_id;
        }
        if id.plan_type.is_none() {
            id.plan_type = from_id.plan_type;
        }
        if id.email.is_none() {
            id.email = from_id.email;
        }
    }
    id
}

async fn exchange_code(
    http: &reqwest::Client,
    auth_base: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<OAuthCredential> {
    let url = format!("{}/oauth/token", auth_base.trim_end_matches('/'));
    let resp = http
        .post(&url)
        .timeout(Duration::from_secs(15))
        .form(&[
            ("grant_type", "authorization_code"),
            ("client_id", CLIENT_ID),
            ("code", code),
            ("code_verifier", verifier),
            ("redirect_uri", redirect_uri),
        ])
        .send()
        .await?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(AuthError::oauth(format!(
            "codex token exchange HTTP {status}: {body}"
        )));
    }
    let tr: TokenResponse = serde_json::from_str(&body)?;
    if tr.access_token.is_empty() {
        return Err(AuthError::oauth(
            "codex token exchange returned empty access_token",
        ));
    }
    let refresh = tr
        .refresh_token
        .filter(|r| !r.trim().is_empty())
        .ok_or_else(|| AuthError::oauth("codex token exchange returned empty refresh_token"))?;
    let expires_in = tr
        .expires_in
        .filter(|&v| v > 0)
        .ok_or_else(|| AuthError::oauth("codex token exchange missing positive expires_in"))?;

    let id = merge_identity(&tr.access_token, tr.id_token.as_deref());
    if id.account_id.is_none() && id.email.is_none() {
        return Err(AuthError::oauth(
            "codex token JWT missing both chatgpt_account_id and email",
        ));
    }
    let expires = now_ms() + expires_in * 1000;
    Ok(OAuthCredential {
        access: tr.access_token,
        refresh,
        expires,
        email: id.email,
        org_id: id.account_id.clone(),
        org_name: id.plan_type,
        account_id: id.account_id,
    })
}

/// Interactive browser OAuth login for OpenAI Codex (fixed port 1455): [`start_browser`], then
/// the local callback (or a pasted redirect URL on stdin), then the token exchange.
pub async fn login_browser(http: &reqwest::Client, auth_base: &str) -> Result<OAuthCredential> {
    let server = CallbackServer::bind(
        CALLBACK_PORT,
        CALLBACK_PATH,
        false,
        "port 1455 busy; use --device",
    )
    .await?;
    let (challenge, pending) = start_browser(auth_base)?;

    eprintln!("Open this URL in your browser to sign in to OpenAI Codex:\n");
    eprintln!("  {}\n", challenge.url);
    eprintln!("Waiting for callback on {REDIRECT_URI} (or paste redirect URL)...");

    let cb = server.wait(&pending.state).await?;
    exchange_callback(http, auth_base, &pending, cb).await
}

/// Starts a browser login without binding a listener: the user opens the challenge URL and
/// pastes the redirect URL back into [`finish_browser`].
pub fn start_browser(auth_base: &str) -> Result<(LoginChallenge, PendingLogin)> {
    let pkce = Pkce::generate()?;
    let mut auth_url = Url::parse(&format!(
        "{}/oauth/authorize",
        auth_base.trim_end_matches('/')
    ))?;
    auth_url
        .query_pairs_mut()
        .append_pair("client_id", CLIENT_ID)
        .append_pair("response_type", "code")
        .append_pair("redirect_uri", REDIRECT_URI)
        .append_pair("scope", SCOPES)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", &pkce.state)
        .append_pair("id_token_add_organizations", "true")
        .append_pair("codex_cli_simplified_flow", "true")
        .append_pair("originator", CODEX_ORIGINATOR);
    let expires_at_ms = login_expiry_ms();
    let challenge = LoginChallenge {
        id: random_hex::<16>()?,
        provider: AuthProvider::OpenAiCodex,
        mode: LoginMode::Browser,
        url: auth_url.into(),
        user_code: None,
        expires_at_ms,
    };
    let pending = PendingLogin {
        provider: AuthProvider::OpenAiCodex,
        mode: LoginMode::Browser,
        verifier: pkce.verifier,
        state: pkce.state,
        redirect_uri: REDIRECT_URI.to_owned(),
        device_auth_id: None,
        user_code: None,
        poll_interval_secs: 0,
        expires_at_ms,
    };
    Ok((challenge, pending))
}

/// Finishes a login from [`start_browser`] with the pasted redirect URL, query string, or
/// `code#state`.
pub async fn finish_browser(
    http: &reqwest::Client,
    auth_base: &str,
    pending: &PendingLogin,
    pasted: &str,
) -> Result<OAuthCredential> {
    let cb =
        parse_pasted_code(pasted).ok_or_else(|| AuthError::oauth("paste the redirect URL"))??;
    exchange_callback(http, auth_base, pending, cb).await
}

/// Checks the callback's state and exchanges its code for tokens.
async fn exchange_callback(
    http: &reqwest::Client,
    auth_base: &str,
    pending: &PendingLogin,
    cb: CallbackCode,
) -> Result<OAuthCredential> {
    if let Some(st) = cb.state
        && st != pending.state
    {
        return Err(AuthError::oauth("OAuth state mismatch"));
    }
    exchange_code(
        http,
        auth_base,
        &cb.code,
        &pending.verifier,
        &pending.redirect_uri,
    )
    .await
}

/// Headless device-code OAuth login for OpenAI Codex: [`start_device`], then polling until the
/// user approves the code (about 16 minutes at most).
pub async fn login_device(http: &reqwest::Client, auth_base: &str) -> Result<OAuthCredential> {
    let (challenge, pending) = start_device(http, auth_base).await?;
    eprintln!("Open {} and enter code:\n", challenge.url);
    eprintln!("  {}\n", challenge.user_code.as_deref().unwrap_or_default());
    match poll_device(http, auth_base, &pending, DEVICE_LOGIN_BUDGET).await {
        Err(AuthError::LoginPending) => Err(AuthError::oauth(
            "codex device flow timed out; run the login again",
        )),
        res => res,
    }
}

/// Starts a device login: the user opens the challenge URL and enters its `user_code`, then
/// [`finish_device`] polls for the approval.
pub async fn start_device(
    http: &reqwest::Client,
    auth_base: &str,
) -> Result<(LoginChallenge, PendingLogin)> {
    let base = auth_base.trim_end_matches('/');
    let resp = http
        .post(format!("{base}/api/accounts/deviceauth/usercode"))
        .timeout(Duration::from_secs(15))
        .json(&json!({ "client_id": CLIENT_ID }))
        .send()
        .await?;
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(AuthError::oauth(format!(
            "codex device usercode HTTP {status}: {body}"
        )));
    }
    let dc: DeviceCodeResponse = serde_json::from_str(&body)?;
    if dc.device_auth_id.trim().is_empty() || dc.user_code.trim().is_empty() {
        return Err(AuthError::oauth(
            "codex device usercode response missing device_auth_id or user_code",
        ));
    }

    let expires_at_ms = login_expiry_ms();
    let challenge = LoginChallenge {
        id: random_hex::<16>()?,
        provider: AuthProvider::OpenAiCodex,
        mode: LoginMode::Device,
        url: format!("{base}/codex/device"),
        user_code: Some(dc.user_code.clone()),
        expires_at_ms,
    };
    let pending = PendingLogin {
        provider: AuthProvider::OpenAiCodex,
        mode: LoginMode::Device,
        verifier: String::new(),
        state: String::new(),
        redirect_uri: DEVICE_REDIRECT_URI.to_owned(),
        device_auth_id: Some(dc.device_auth_id),
        user_code: Some(dc.user_code),
        poll_interval_secs: dc.interval.unwrap_or(5),
        expires_at_ms,
    };
    Ok((challenge, pending))
}

/// Finishes a login from [`start_device`]: polls for up to 120 s, answering
/// [`AuthError::LoginPending`] while the user has not approved the code yet.
pub async fn finish_device(
    http: &reqwest::Client,
    auth_base: &str,
    pending: &PendingLogin,
) -> Result<OAuthCredential> {
    poll_device(http, auth_base, pending, DEVICE_FINISH_BUDGET).await
}

/// Polls the device-token endpoint until approval, a failure, or `budget` runs out
/// ([`AuthError::LoginPending`]).
async fn poll_device(
    http: &reqwest::Client,
    auth_base: &str,
    pending: &PendingLogin,
    budget: Duration,
) -> Result<OAuthCredential> {
    let (Some(device_auth_id), Some(user_code)) = (
        pending.device_auth_id.as_deref(),
        pending.user_code.as_deref(),
    ) else {
        return Err(AuthError::oauth("not a device login"));
    };
    let base = auth_base.trim_end_matches('/');
    let poll_interval = Duration::from_secs(pending.poll_interval_secs.saturating_add(3));
    let poll_url = format!("{base}/api/accounts/deviceauth/token");
    let deadline = tokio::time::Instant::now() + budget;
    let mut wait = poll_interval.min(Duration::from_secs(5));
    loop {
        if tokio::time::Instant::now() + wait > deadline {
            return Err(AuthError::LoginPending);
        }
        tokio::time::sleep(wait).await;
        wait = poll_interval;
        let resp = http
            .post(&poll_url)
            .timeout(Duration::from_secs(15))
            .json(&json!({
                "device_auth_id": device_auth_id,
                "user_code": user_code,
            }))
            .send()
            .await?;
        let status = resp.status().as_u16();
        if status == 403 || status == 404 {
            continue;
        }
        let body = resp.text().await.unwrap_or_default();
        if !(200..300).contains(&status) {
            return Err(AuthError::oauth(format!(
                "codex device poll HTTP {status}: {body}"
            )));
        }
        let polled: DevicePollResponse = serde_json::from_str(&body)?;
        if polled.authorization_code.trim().is_empty() || polled.code_verifier.trim().is_empty() {
            return Err(AuthError::oauth(
                "codex device poll response missing authorization_code or code_verifier",
            ));
        }
        return exchange_code(
            http,
            auth_base,
            &polled.authorization_code,
            &polled.code_verifier,
            &pending.redirect_uri,
        )
        .await;
    }
}

/// Refreshes an OpenAI Codex OAuth credential.
pub async fn refresh(
    http: &reqwest::Client,
    auth_base: &str,
    existing: &OAuthCredential,
) -> Result<OAuthCredential> {
    if existing.refresh.is_empty() {
        return Err(AuthError::oauth("invalid_grant: no refresh token stored"));
    }
    let url = format!("{}/oauth/token", auth_base.trim_end_matches('/'));
    let resp = http
        .post(&url)
        .timeout(Duration::from_secs(15))
        .form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", existing.refresh.as_str()),
            ("client_id", CLIENT_ID),
        ])
        .send()
        .await?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(AuthError::oauth(format!(
            "HTTP {}: {}",
            status.as_u16(),
            body.trim()
        )));
    }

    let tr: TokenResponse = serde_json::from_str(&body)?;
    if tr.access_token.is_empty() {
        return Err(AuthError::oauth(
            "codex refresh returned empty access_token",
        ));
    }

    let id = merge_identity(&tr.access_token, tr.id_token.as_deref());
    let expires = now_ms() + tr.expires_in.unwrap_or(3600) * 1000;
    Ok(OAuthCredential {
        access: tr.access_token,
        refresh: tr
            .refresh_token
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| existing.refresh.clone()),
        expires,
        email: id.email.or_else(|| existing.email.clone()),
        account_id: id.account_id.or_else(|| existing.account_id.clone()),
        org_id: existing.org_id.clone(),
        org_name: existing.org_name.clone().or(id.plan_type),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_code_interval_accepts_string_and_number() {
        let s: DeviceCodeResponse =
            serde_json::from_str(r#"{"device_auth_id":"d1","user_code":"ABC","interval":"5"}"#)
                .unwrap();
        assert_eq!(s.interval, Some(5));
        let n: DeviceCodeResponse =
            serde_json::from_str(r#"{"device_auth_id":"d1","user_code":"ABC","interval":7}"#)
                .unwrap();
        assert_eq!(n.interval, Some(7));
    }
}
