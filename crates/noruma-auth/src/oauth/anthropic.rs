//! Anthropic (Claude Code Max) OAuth login, identity bootstrap, and token refresh.

use std::time::Duration;

use noruma_llm::anthropic::{CLAUDE_CODE_SDK_VERSION, claude_code_version};
use serde::Deserialize;
use serde_json::json;
use url::Url;

use super::callback::{CallbackCode, CallbackServer, parse_pasted_code};
use super::pkce::{Pkce, random_hex};
use super::{LoginChallenge, LoginMode, PendingLogin, login_expiry_ms};
use crate::error::{AuthError, Result};
use crate::store::{AuthProvider, OAuthCredential, now_ms};

pub const CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
pub const AUTHORIZE_URL: &str = "https://claude.ai/oauth/authorize";
pub const DEFAULT_API_BASE: &str = "https://api.anthropic.com";
pub const DEFAULT_OAUTH_BASE: &str = "https://api.anthropic.com";
const SCOPES: &str = "org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload";
const CALLBACK_PORT: u16 = 54545;
const CALLBACK_PATH: &str = "/callback";

#[derive(Deserialize, Default)]
#[serde(default)]
struct TokenResponse {
    access_token: String,
    refresh_token: Option<String>,
    expires_in: Option<i64>,
    account: Option<AccountPayload>,
    organization: Option<OrgPayload>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct AccountPayload {
    uuid: Option<String>,
    email_address: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OrgPayload {
    uuid: Option<String>,
    name: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BootstrapResponse {
    oauth_account: Option<BootstrapAccount>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BootstrapAccount {
    account_uuid: Option<String>,
    #[serde(alias = "email_address")]
    account_email: Option<String>,
    organization_uuid: Option<String>,
    organization_name: Option<String>,
}

fn non_empty(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

/// Interactive browser OAuth login for Anthropic: [`start`], then the local callback (or a
/// pasted redirect URL on stdin), then [`finish`]'s token exchange.
pub async fn login(
    http: &reqwest::Client,
    api_base: &str,
    oauth_base: &str,
) -> Result<OAuthCredential> {
    let server =
        CallbackServer::bind(CALLBACK_PORT, CALLBACK_PATH, true, "callback port busy").await?;
    let redirect_uri = format!("http://localhost:{}{CALLBACK_PATH}", server.port);
    let (challenge, pending) = authorize(redirect_uri)?;

    eprintln!("Open this URL in your browser to sign in to Anthropic (Claude Pro/Max):\n");
    eprintln!("  {}\n", challenge.url);
    eprintln!(
        "Waiting for callback on {} (or paste redirect URL / code#state)...",
        pending.redirect_uri
    );

    let cb = server.wait(&pending.state).await?;
    exchange(http, api_base, oauth_base, &pending, cb).await
}

/// Starts a browser login without binding a listener: the user opens the challenge URL and
/// pastes the redirect URL (or `code#state`) back into [`finish`].
pub fn start() -> Result<(LoginChallenge, PendingLogin)> {
    authorize(format!("http://localhost:{CALLBACK_PORT}{CALLBACK_PATH}"))
}

/// Finishes a login from [`start`] with the pasted redirect URL, query string, or `code#state`.
pub async fn finish(
    http: &reqwest::Client,
    api_base: &str,
    oauth_base: &str,
    pending: &PendingLogin,
    pasted: &str,
) -> Result<OAuthCredential> {
    let cb =
        parse_pasted_code(pasted).ok_or_else(|| AuthError::oauth("paste the redirect URL"))??;
    exchange(http, api_base, oauth_base, pending, cb).await
}

/// Builds the PKCE authorize URL redirecting to `redirect_uri`.
fn authorize(redirect_uri: String) -> Result<(LoginChallenge, PendingLogin)> {
    let pkce = Pkce::generate()?;
    let mut auth_url = Url::parse(AUTHORIZE_URL)?;
    auth_url
        .query_pairs_mut()
        .append_pair("client_id", CLIENT_ID)
        .append_pair("response_type", "code")
        .append_pair("redirect_uri", &redirect_uri)
        .append_pair("scope", SCOPES)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", &pkce.state)
        .append_pair("code", "true");
    let expires_at_ms = login_expiry_ms();
    let challenge = LoginChallenge {
        id: random_hex::<16>()?,
        provider: AuthProvider::Anthropic,
        mode: LoginMode::Browser,
        url: auth_url.into(),
        user_code: None,
        expires_at_ms,
    };
    let pending = PendingLogin {
        provider: AuthProvider::Anthropic,
        mode: LoginMode::Browser,
        verifier: pkce.verifier,
        state: pkce.state,
        redirect_uri,
        device_auth_id: None,
        user_code: None,
        poll_interval_secs: 0,
        expires_at_ms,
    };
    Ok((challenge, pending))
}

/// Checks the callback's state and exchanges its code for tokens.
async fn exchange(
    http: &reqwest::Client,
    api_base: &str,
    oauth_base: &str,
    pending: &PendingLogin,
    cb: CallbackCode,
) -> Result<OAuthCredential> {
    if let Some(ref st) = cb.state
        && st != &pending.state
    {
        return Err(AuthError::oauth("OAuth state mismatch"));
    }
    let state = cb.state.unwrap_or_else(|| pending.state.clone());

    let token_url = format!("{}/v1/oauth/token", oauth_base.trim_end_matches('/'));
    let ua = format!("claude-code/{}", claude_code_version());
    let resp = http
        .post(&token_url)
        .timeout(Duration::from_secs(30))
        .header("accept", "application/json, text/plain, */*")
        .header("user-agent", ua)
        .json(&json!({
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": cb.code,
            "redirect_uri": pending.redirect_uri,
            "code_verifier": pending.verifier,
            "state": state,
        }))
        .send()
        .await?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(AuthError::oauth(format!(
            "anthropic token exchange HTTP {status}: {body}"
        )));
    }

    let tr: TokenResponse = serde_json::from_str(&body)?;
    if tr.access_token.is_empty() {
        return Err(AuthError::oauth(
            "anthropic token exchange returned empty access_token",
        ));
    }
    let refresh = non_empty(tr.refresh_token)
        .ok_or_else(|| AuthError::oauth("anthropic token exchange returned empty refresh_token"))?;

    let expires = now_ms() + tr.expires_in.unwrap_or(3600) * 1000 - 300_000;
    let mut cred = OAuthCredential {
        access: tr.access_token,
        refresh,
        expires,
        email: non_empty(tr.account.as_ref().and_then(|a| a.email_address.clone())),
        account_id: non_empty(tr.account.as_ref().and_then(|a| a.uuid.clone())),
        org_id: non_empty(tr.organization.as_ref().and_then(|o| o.uuid.clone())),
        org_name: non_empty(tr.organization.as_ref().and_then(|o| o.name.clone())),
    };

    if cred.email.is_none() || cred.account_id.is_none() || cred.org_id.is_none() {
        bootstrap_identity(http, api_base, &mut cred, true).await;
    }
    Ok(cred)
}

async fn bootstrap_identity(
    http: &reqwest::Client,
    api_base: &str,
    cred: &mut OAuthCredential,
    fill_org: bool,
) {
    let url = format!(
        "{}/api/claude_cli/bootstrap?entrypoint=cli&model=claude-opus-4-8",
        api_base.trim_end_matches('/')
    );
    let ua = format!("claude-code/{}", claude_code_version());
    let Ok(resp) = http
        .get(&url)
        .timeout(Duration::from_secs(30))
        .header("authorization", format!("Bearer {}", cred.access))
        .header("anthropic-beta", "oauth-2025-04-20")
        .header("accept", "application/json, text/plain, */*")
        .header("content-type", "application/json")
        .header("user-agent", ua)
        .send()
        .await
    else {
        return;
    };
    if !resp.status().is_success() {
        return;
    }
    let Ok(parsed) = resp.json::<BootstrapResponse>().await else {
        return;
    };
    if let Some(acct) = parsed.oauth_account {
        if cred.account_id.is_none() {
            cred.account_id = non_empty(acct.account_uuid);
        }
        if cred.email.is_none() {
            cred.email = non_empty(acct.account_email);
        }
        if fill_org {
            if cred.org_id.is_none() {
                cred.org_id = non_empty(acct.organization_uuid);
            }
            if cred.org_name.is_none() {
                cred.org_name = non_empty(acct.organization_name);
            }
        }
    }
}

/// Refreshes an Anthropic OAuth credential, preserving org fields and fallback refresh token.
pub async fn refresh(
    http: &reqwest::Client,
    api_base: &str,
    oauth_base: &str,
    existing: &OAuthCredential,
) -> Result<OAuthCredential> {
    if existing.refresh.is_empty() {
        return Err(AuthError::oauth("invalid_grant: no refresh token stored"));
    }
    let url = format!("{}/v1/oauth/token", oauth_base.trim_end_matches('/'));
    let ua = format!("anthropic-sdk-typescript/{CLAUDE_CODE_SDK_VERSION} userOAuthProvider");
    let resp = http
        .post(&url)
        .timeout(Duration::from_secs(30))
        .header("anthropic-beta", "oauth-2025-04-20")
        .header("accept", "application/json, text/plain, */*")
        .header("user-agent", ua)
        .json(&json!({
            "grant_type": "refresh_token",
            "client_id": CLIENT_ID,
            "refresh_token": existing.refresh,
        }))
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
            "anthropic refresh returned empty access_token",
        ));
    }

    let expires = now_ms() + tr.expires_in.unwrap_or(3600) * 1000 - 300_000;
    let mut updated = OAuthCredential {
        access: tr.access_token,
        refresh: non_empty(tr.refresh_token).unwrap_or_else(|| existing.refresh.clone()),
        expires,
        email: non_empty(tr.account.as_ref().and_then(|a| a.email_address.clone()))
            .or_else(|| existing.email.clone()),
        account_id: non_empty(tr.account.as_ref().and_then(|a| a.uuid.clone()))
            .or_else(|| existing.account_id.clone()),
        // Org fields are fixed at login and never rewritten on refresh.
        org_id: existing.org_id.clone(),
        org_name: existing.org_name.clone(),
    };
    if updated.email.is_none() || updated.account_id.is_none() {
        bootstrap_identity(http, api_base, &mut updated, false).await;
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_empty_trims_and_filters() {
        assert_eq!(non_empty(Some("  a ".to_owned())), Some("a".to_owned()));
        assert_eq!(non_empty(Some("  ".to_owned())), None);
        assert_eq!(non_empty(None), None);
    }

    #[test]
    fn token_response_tolerates_partial_payloads() {
        let t: TokenResponse = serde_json::from_str(r#"{"access_token":"a"}"#).unwrap();
        assert_eq!(t.access_token, "a");
        assert_eq!(t.refresh_token, None);
        assert_eq!(t.expires_in, None);
        assert!(t.account.is_none());
        assert!(t.organization.is_none());

        let t: TokenResponse = serde_json::from_str(
            r#"{"account":{"email_address":"e","uuid":"u"},"organization":{"uuid":"o","name":"n"}}"#,
        )
        .unwrap();
        assert_eq!(t.access_token, "");
        let account = t.account.unwrap();
        assert_eq!(account.email_address.as_deref(), Some("e"));
        assert_eq!(account.uuid.as_deref(), Some("u"));
        let org = t.organization.unwrap();
        assert_eq!(org.uuid.as_deref(), Some("o"));
        assert_eq!(org.name.as_deref(), Some("n"));
    }

    #[test]
    fn bootstrap_email_alias() {
        let b: BootstrapResponse =
            serde_json::from_str(r#"{"oauth_account":{"email_address":"x"}}"#).unwrap();
        let account = b.oauth_account.unwrap();
        assert_eq!(account.account_email.as_deref(), Some("x"));
        assert_eq!(account.account_uuid, None);

        let b: BootstrapResponse =
            serde_json::from_str(r#"{"oauth_account":{"account_email":"y"}}"#).unwrap();
        assert_eq!(b.oauth_account.unwrap().account_email.as_deref(), Some("y"));
    }
}
