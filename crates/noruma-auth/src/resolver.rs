//! [`CredentialResolver`] implementation backed by the pool.

use std::sync::Arc;

use futures::future::BoxFuture;
use http::HeaderMap;
use noruma_llm::context::{Ctx, Error};
use noruma_llm::{CredentialResolver, KeyAttempt, ResolvedKey};

use crate::store::now_ms;
use crate::usage::{cache, claude, codex};
use crate::{Pool, PROVIDER_ANTHROPIC};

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
                KeyAttempt::AfterFailure { last_chance: false, .. } => {
                    Ok(self.refresh_pinned(provider, session_id).await)
                }
                KeyAttempt::AfterFailure {
                    status,
                    headers,
                    last_chance: true,
                    ..
                } => Ok(self
                    .rotate(provider, model, session_id, status, headers)
                    .await),
            }
        })
    }

    fn observe_headers(&self, provider: &str, credential_id: Option<i64>, headers: &HeaderMap) {
        let Some(id) = credential_id else { return };
        let session = Arc::clone(&self.0);
        let limits = if provider == PROVIDER_ANTHROPIC {
            claude::ingest_headers(headers)
        } else {
            codex::ingest_headers(headers)
        };
        if let Some(limits) = limits {
            cache::ingest_headers(&session.store, provider, id, &limits, now_ms());
            cache::invalidate(&session.store, provider, id);
        }
    }
}

impl Pool {
    /// Force-refreshes the pinned credential for `session_id`; `None` when it did not change.
    async fn refresh_pinned(&self, provider: &str, session_id: &str) -> Option<ResolvedKey> {
        let inner = &self.0;
        let store = &inner.store;
        let pinned = inner
            .affinity
            .pinned(store, provider, session_id, now_ms())?;
        let row = store.get(pinned).ok().flatten()?;
        if row.disabled_cause.is_some() {
            inner
                .affinity
                .clear_pin(store, provider, session_id, now_ms());
            return None;
        }
        let fresh = inner
            .refresher
            .ensure_fresh(
                &inner.store,
                &inner.blocks,
                &inner.http,
                &inner.opts.anthropic_oauth_base,
                &inner.opts.codex_auth_base,
                &row,
                true,
            )
            .await
            .ok()?;
        if fresh.cred.access == row.cred.access {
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
