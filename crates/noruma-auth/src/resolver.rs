//! [`CredentialResolver`] implementation backed by the pool.

use futures::future::BoxFuture;
use http::HeaderMap;
use noruma_llm::context::{Ctx, Error, HttpStatusError, find_in_chain};
use noruma_llm::{CredentialResolver, KeyAttempt, ResolvedKey};

use crate::Pool;
use crate::refresh::Refresher;
use crate::store::{PROVIDER_ANTHROPIC, now_ms};
use crate::usage::{cache, claude, codex};

impl CredentialResolver for Pool {
    fn resolve<'a>(
        &'a self,
        _ctx: &'a Ctx,
        provider: &'a str,
        model: &'a str,
        session_id: &'a str,
        attempt: KeyAttempt<'a>,
    ) -> BoxFuture<'a, Result<Option<ResolvedKey>, Error>> {
        Box::pin(async move {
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
        let limits = if provider == PROVIDER_ANTHROPIC {
            claude::ingest_headers(headers)
        } else {
            codex::ingest_headers(headers, Some(200))
        };
        if let Some(limits) = limits
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let store = self.0.store.clone();
            let provider = provider.to_owned();
            let now = now_ms();
            handle.spawn(async move {
                cache::ingest_headers(&store, &provider, id, &limits, now).await;
            });
        }
    }
}

fn extract_body(error: &Error) -> String {
    find_in_chain::<HttpStatusError>(error.as_ref())
        .map(|h| h.body.clone())
        .unwrap_or_else(|| error.to_string())
}

fn should_refresh_on_failure(status: Option<u16>, body: &str) -> bool {
    match status {
        Some(401) => true,
        Some(403) => {
            let lower = body.to_ascii_lowercase();
            lower.contains("revoked")
                || lower.contains("token_expired")
                || lower.contains("invalid_token")
        }
        _ => false,
    }
}

impl Pool {
    /// Force-refreshes the failing credential; returns `None` when the token did not change.
    async fn refresh_failed_credential(
        &self,
        provider: &str,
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
}
