//! [`CredentialResolver`] implementation backed by the pool.

use std::borrow::Cow;

use futures::future::BoxFuture;
use http::HeaderMap;
use noruma_llm::{CredentialResolver, Ctx, KeyAttempt, LlmError, ResolvedKey};

use crate::refresh::Refresher;
use crate::store::{AuthProvider, now_ms};
use crate::usage::{cache, claude, codex};
use crate::{Pool, contains_ascii_ignore_case};

impl CredentialResolver for Pool {
    fn resolve<'a>(
        &'a self,
        _ctx: &'a Ctx,
        provider: &'a str,
        model: &'a str,
        session_id: &'a str,
        attempt: KeyAttempt<'a>,
    ) -> BoxFuture<'a, noruma_llm::Result<Option<ResolvedKey>>> {
        Box::pin(async move {
            let Ok(provider) = provider.parse::<AuthProvider>() else {
                return Ok(None);
            };
            match attempt {
                KeyAttempt::Initial => Ok(self.resolve(provider, model, session_id, false).await),
                KeyAttempt::AfterFailure {
                    error,
                    status,
                    failed_token,
                    credential_id,
                    last_chance: false,
                    ..
                } => {
                    let body = extract_body(error);
                    if !should_refresh_on_failure(status, &body) {
                        return Ok(None);
                    }
                    Ok(self
                        .refresh_failed_credential(
                            provider,
                            session_id,
                            failed_token,
                            credential_id,
                        )
                        .await)
                }
                KeyAttempt::AfterFailure {
                    error,
                    status,
                    headers,
                    failed_token,
                    last_chance: true,
                    ..
                } => {
                    let body = extract_body(error);
                    Ok(self
                        .rotate(
                            provider,
                            session_id,
                            model,
                            failed_token,
                            status,
                            &body,
                            headers,
                        )
                        .await)
                }
            }
        })
    }

    fn observe_headers(&self, provider: &str, credential_id: Option<i64>, headers: &HeaderMap) {
        let Some(id) = credential_id else { return };
        let Ok(provider) = provider.parse::<AuthProvider>() else {
            return;
        };
        let limits = match provider {
            AuthProvider::Anthropic => claude::ingest_headers(headers),
            AuthProvider::OpenAiCodex => codex::ingest_headers(headers, Some(200)),
        };
        if let Some(limits) = limits
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let store = self.0.store.clone();
            let now = now_ms();
            handle.spawn(async move {
                cache::ingest_headers(&store, provider, id, &limits, now).await;
            });
        }
    }
}

fn extract_body(error: &LlmError) -> Cow<'_, str> {
    match error.as_http_status() {
        Some(h) => Cow::Borrowed(h.body.as_str()),
        None => Cow::Owned(error.to_string()),
    }
}

fn should_refresh_on_failure(status: Option<u16>, body: &str) -> bool {
    match status {
        Some(401) => true,
        Some(403) => {
            contains_ascii_ignore_case(body, "revoked")
                || contains_ascii_ignore_case(body, "token_expired")
                || contains_ascii_ignore_case(body, "invalid_token")
        }
        _ => false,
    }
}

impl Pool {
    /// Force-refreshes the failing credential; returns `None` when the token did not change.
    async fn refresh_failed_credential(
        &self,
        provider: AuthProvider,
        session_id: &str,
        failed_token: &str,
        credential_id: Option<i64>,
    ) -> Option<ResolvedKey> {
        let inner = &self.0;
        let store = &inner.store;
        let mut row = None;
        if let Some(id) = credential_id {
            row = store.get(id).await.ok().flatten();
        }
        if row.is_none() && !failed_token.is_empty() {
            row = store
                .list(provider)
                .await
                .ok()
                .and_then(|rows| rows.into_iter().find(|r| r.cred.access == failed_token));
        }
        if row.is_none()
            && let Some(id) = inner
                .affinity
                .pinned(store, provider, session_id, now_ms())
                .await
        {
            row = store.get(id).await.ok().flatten();
        }
        let row = row?;

        if row.disabled_cause.is_some() {
            inner.affinity.clear_pin(store, provider, session_id).await;
            return None;
        }
        // If a peer already rotated this credential since `failed_token` was issued, adopt the
        // newer token directly instead of burning another single-use refresh token.
        if !failed_token.is_empty()
            && row.cred.access != failed_token
            && !Refresher::needs_refresh(&row.cred, now_ms())
        {
            return Some(ResolvedKey {
                token: row.cred.access,
                credential_id: Some(row.id),
                account_id: row.cred.account_id,
                oauth: true,
            });
        }
        let fresh = inner
            .refresher
            .ensure_fresh(
                &inner.store,
                &inner.blocks,
                &inner.http,
                &inner.opts.anthropic_api_base,
                &inner.opts.anthropic_oauth_base,
                &inner.opts.codex_auth_base,
                &row,
                true,
            )
            .await
            .ok()?;
        if fresh.cred.access == row.cred.access
            || (!failed_token.is_empty() && fresh.cred.access == failed_token)
        {
            return None;
        }
        Some(ResolvedKey {
            token: fresh.cred.access,
            credential_id: Some(fresh.id),
            account_id: fresh.cred.account_id,
            oauth: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noruma_llm::HttpStatusError;

    #[test]
    fn refresh_on_401_always() {
        assert!(should_refresh_on_failure(Some(401), ""));
        assert!(should_refresh_on_failure(Some(401), "anything"));
    }

    #[test]
    fn refresh_on_403_only_for_token_bodies() {
        assert!(should_refresh_on_failure(Some(403), "Token REVOKED"));
        assert!(should_refresh_on_failure(Some(403), "token_expired"));
        assert!(should_refresh_on_failure(Some(403), "invalid_token"));
        assert!(!should_refresh_on_failure(Some(403), "forbidden model"));
    }

    #[test]
    fn no_refresh_for_429_500_none() {
        assert!(!should_refresh_on_failure(Some(429), "token_expired"));
        assert!(!should_refresh_on_failure(Some(500), "invalid_token"));
        assert!(!should_refresh_on_failure(None, "revoked"));
    }

    #[test]
    fn extract_body_borrows_http_status_and_falls_back_to_display() {
        let http_err = LlmError::HttpStatus(Box::new(HttpStatusError {
            status: 403,
            body: "token_expired".to_owned(),
            headers: HeaderMap::new(),
            message: "HTTP 403".to_owned(),
        }));
        let borrowed = extract_body(&http_err);
        assert!(matches!(borrowed, Cow::Borrowed("token_expired")));

        let msg_err = LlmError::message("plain failure");
        let owned = extract_body(&msg_err);
        assert_eq!(owned.as_ref(), "plain failure");
    }
}
