//! Anthropic (Claude Code Max) OAuth login, identity bootstrap, and token refresh.

use std::time::Duration;

use noruma_llm::anthropic::{CLAUDE_CODE_SDK_VERSION, claude_code_version};
use serde::Deserialize;
use serde_json::json;
use url::Url;

use super::callback::CallbackServer;
use super::pkce::Pkce;
use crate::store::{OAuthCredential, now_ms};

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

/// Interactive browser OAuth login for Anthropic.
pub async fn login(
    http: &reqwest::Client,
    api_base: &str,
    oauth_base: &str,
) -> Result<OAuthCredential, String> {
    let pkce = Pkce::generate()?;
    let server =
        CallbackServer::bind(CALLBACK_PORT, CALLBACK_PATH, true, "callback port busy").await?;
    let redirect_uri = format!("http://localhost:{}{CALLBACK_PATH}", server.port);

    let mut auth_url = Url::parse(AUTHORIZE_URL).map_err(|e| e.to_string())?;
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

    eprintln!("Open this URL in your browser to sign in to Anthropic (Claude Pro/Max):\n");
    eprintln!("  {auth_url}\n");
    eprintln!("Waiting for callback on {redirect_uri} (or paste redirect URL / code#state)...");

    let cb = server.wait(&pkce.state).await?;
    if let Some(ref st) = cb.state
        && st != &pkce.state
    {
        return Err("OAuth state mismatch".to_owned());
    }
    let state = cb.state.unwrap_or_else(|| pkce.state.clone());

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
            "redirect_uri": redirect_uri,
            "code_verifier": pkce.verifier,
            "state": state,
        }))
        .send()
        .await
        .map_err(|e| format!("anthropic token exchange: {e}"))?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("anthropic token exchange HTTP {status}: {body}"));
    }

    let tr: TokenResponse =
        serde_json::from_str(&body).map_err(|e| format!("parse anthropic token: {e}"))?;
    if tr.access_token.is_empty() {
        return Err("anthropic token exchange returned empty access_token".to_owned());
    }
    let refresh = non_empty(tr.refresh_token)
        .ok_or_else(|| "anthropic token exchange returned empty refresh_token".to_owned())?;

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
) -> Result<OAuthCredential, String> {
    if existing.refresh.is_empty() {
        return Err("invalid_grant: no refresh token stored".to_owned());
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
        .await
        .map_err(|e| format!("anthropic refresh network error: {e}"))?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("HTTP {}: {}", status.as_u16(), body.trim()));
    }

    let tr: TokenResponse =
        serde_json::from_str(&body).map_err(|e| format!("parse anthropic refresh: {e}"))?;
    if tr.access_token.is_empty() {
        return Err("anthropic refresh returned empty access_token".to_owned());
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
