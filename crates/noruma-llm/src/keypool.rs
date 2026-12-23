//! [`StaticKeyPool`]: a [`CredentialResolver`] over a fixed list of API keys that rotates
//! round-robin and parks keys the upstream rejected.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use http::HeaderMap;

use crate::context::{BoxFuture, Ctx};
use crate::credentials::{CredentialResolver, KeyAttempt, ResolvedKey};
use crate::error::Result;
use crate::retry::parse_retry_after;

/// Cooldown after a rate or spend limit without a usable `Retry-After`.
const DEFAULT_RATE_LIMIT_COOLDOWN: Duration = Duration::from_secs(60);
/// Upper bound on a `Retry-After`-driven cooldown.
const MAX_RATE_LIMIT_COOLDOWN: Duration = Duration::from_secs(3600);
/// Cooldown after a 401/403 (a rejected key rarely recovers within minutes).
const AUTH_COOLDOWN: Duration = Duration::from_secs(600);

/// The clock a [`StaticKeyPool`] reads cooldowns against.
pub type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

struct Key {
    id: String,
    token: String,
}

/// Round-robin API-key pool with per-key cooldowns.
///
/// A new request gets a key even while all of them cool: the one that recovers first.
///
/// [`ResolvedKey::credential_id`] is the key's position in the list given to
/// [`StaticKeyPool::new`]; [`StaticKeyPool::key_id`] maps it back to the caller's id.
pub struct StaticKeyPool {
    keys: Vec<Key>,
    next: AtomicUsize,
    // Per key: when its cooldown ends (`None`: usable).
    cooling: Mutex<Vec<Option<Instant>>>,
    now: Clock,
}

impl fmt::Debug for StaticKeyPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Tokens are secrets: only ids are shown.
        f.debug_struct("StaticKeyPool")
            .field("keys", &self.keys.iter().map(|k| &k.id).collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl StaticKeyPool {
    /// A pool over `keys` as `(credential_id, token)` pairs, in rotation order.
    #[must_use]
    pub fn new(keys: Vec<(String, String)>) -> Arc<Self> {
        Self::with_clock(keys, Arc::new(Instant::now))
    }

    /// Like [`StaticKeyPool::new`], reading cooldowns against `now` instead of [`Instant::now`].
    #[must_use]
    pub fn with_clock(keys: Vec<(String, String)>, now: Clock) -> Arc<Self> {
        let keys: Vec<Key> = keys
            .into_iter()
            .map(|(id, token)| Key { id, token })
            .collect();
        let cooling = Mutex::new(vec![None; keys.len()]);
        Arc::new(Self {
            keys,
            next: AtomicUsize::new(0),
            cooling,
            now,
        })
    }

    /// The caller's id of the key a [`ResolvedKey::credential_id`] points at.
    #[must_use]
    pub fn key_id(&self, credential_id: i64) -> Option<&str> {
        let i = usize::try_from(credential_id).ok()?;
        self.keys.get(i).map(|k| k.id.as_str())
    }

    fn lock_cooling(&self) -> MutexGuard<'_, Vec<Option<Instant>>> {
        self.cooling
            .lock()
            .expect("no code panics holding the key-pool cooldown lock")
    }

    fn resolved(&self, i: usize) -> ResolvedKey {
        ResolvedKey {
            token: self.keys[i].token.clone(),
            credential_id: i64::try_from(i).ok(),
            account_id: None,
            oauth: false,
        }
    }

    /// The first key not cooling at `now`, scanning `count` keys from `start` (wrapping).
    fn first_available(
        &self,
        cooling: &[Option<Instant>],
        now: Instant,
        start: usize,
        count: usize,
    ) -> Option<usize> {
        let n = self.keys.len();
        (0..count)
            .map(|k| (start + k) % n)
            .find(|&i| cooling[i].is_none_or(|until| until <= now))
    }

    fn first(&self) -> Option<ResolvedKey> {
        let n = self.keys.len();
        if n == 0 {
            return None;
        }
        let start = self.next.fetch_add(1, Ordering::Relaxed) % n;
        let now = (self.now)();
        let cooling = self.lock_cooling();
        // With every key cooling, the one that recovers first is still worth a request: a refusal
        // tells the caller why and how long to wait, no key at all fails every caller at once.
        let i = self
            .first_available(&cooling, now, start, n)
            .or_else(|| (0..n).min_by_key(|&i| cooling[i]))?;
        drop(cooling);
        Some(self.resolved(i))
    }

    fn after_failure(
        &self,
        status: Option<u16>,
        headers: &HeaderMap,
        failed_token: &str,
        credential_id: Option<i64>,
    ) -> Option<ResolvedKey> {
        let n = self.keys.len();
        let failed = credential_id
            .and_then(|id| usize::try_from(id).ok())
            .filter(|&i| i < n && self.keys[i].token == failed_token)
            .or_else(|| self.keys.iter().position(|k| k.token == failed_token));
        let now = (self.now)();
        let mut cooling = self.lock_cooling();
        let Some(failed) = failed else {
            // Not one of ours: hand out any usable key.
            let i = self.first_available(&cooling, now, 0, n)?;
            drop(cooling);
            return Some(self.resolved(i));
        };
        if let Some(cool) = cooldown_for(status, headers) {
            cooling[failed] = Some(now + cool);
        }
        let i = self.first_available(&cooling, now, failed + 1, n - 1)?;
        drop(cooling);
        Some(self.resolved(i))
    }
}

/// How long a key rejected with `status` sits out; `None` leaves it usable.
fn cooldown_for(status: Option<u16>, headers: &HeaderMap) -> Option<Duration> {
    match status? {
        // A 400 gets here only when its text is about the account.
        429 | 402 | 400 => Some(
            parse_retry_after(headers, MAX_RATE_LIMIT_COOLDOWN)
                .unwrap_or(DEFAULT_RATE_LIMIT_COOLDOWN),
        ),
        401 | 403 => Some(AUTH_COOLDOWN),
        _ => None,
    }
}

impl CredentialResolver for StaticKeyPool {
    fn resolve<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _provider: &'a str,
        _model: &'a str,
        _session_id: &'a str,
        attempt: KeyAttempt<'a>,
    ) -> BoxFuture<'a, Result<Option<ResolvedKey>>> {
        let key = match attempt {
            KeyAttempt::Initial => self.first(),
            KeyAttempt::AfterFailure {
                status,
                headers,
                failed_token,
                credential_id,
                ..
            } => self.after_failure(status, headers, failed_token, credential_id),
        };
        Box::pin(async move { Ok(key) })
    }

    fn observe_headers(&self, _provider: &str, _credential_id: Option<i64>, _headers: &HeaderMap) {}
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;

    use http::HeaderValue;

    use super::*;
    use crate::error::LlmError;

    /// A pool whose clock is advanced by hand.
    fn pool(keys: &[(&str, &str)]) -> (Arc<StaticKeyPool>, Arc<StdMutex<Instant>>) {
        let t = Arc::new(StdMutex::new(Instant::now()));
        let clock = Arc::clone(&t);
        let p = StaticKeyPool::with_clock(
            keys.iter()
                .map(|(id, tok)| ((*id).to_owned(), (*tok).to_owned()))
                .collect(),
            Arc::new(move || *clock.lock().unwrap()),
        );
        (p, t)
    }

    fn advance(t: &StdMutex<Instant>, d: Duration) {
        let mut g = t.lock().unwrap();
        *g += d;
    }

    async fn first(p: &StaticKeyPool) -> Option<String> {
        let ctx = Ctx::background();
        p.resolve(&ctx, "openai", "m", "", KeyAttempt::Initial)
            .await
            .unwrap()
            .map(|k| k.token)
    }

    async fn fail(
        p: &StaticKeyPool,
        token: &str,
        status: u16,
        headers: &HeaderMap,
    ) -> Option<ResolvedKey> {
        let ctx = Ctx::background();
        let err = LlmError::message("rejected");
        let credential_id = p
            .keys
            .iter()
            .position(|k| k.token == token)
            .and_then(|i| i64::try_from(i).ok());
        p.resolve(
            &ctx,
            "openai",
            "m",
            "",
            KeyAttempt::AfterFailure {
                error: &err,
                status: Some(status),
                headers,
                failed_token: token,
                credential_id,
                last_chance: true,
            },
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn initial_rotates_round_robin() {
        let (p, _) = pool(&[("a", "ta"), ("b", "tb")]);
        let got = [first(&p).await, first(&p).await, first(&p).await];
        assert_eq!(got.map(Option::unwrap), ["ta", "tb", "ta"]);
    }

    #[tokio::test]
    async fn rate_limited_key_hands_over_to_the_next() {
        let (p, _) = pool(&[("a", "ta"), ("b", "tb")]);
        let next = fail(&p, "ta", 429, &HeaderMap::new()).await.unwrap();
        assert_eq!(next.token, "tb");
        assert_eq!(p.key_id(next.credential_id.unwrap()), Some("b"));
        for _ in 0..3 {
            assert_eq!(first(&p).await.as_deref(), Some("tb"), "A is cooling");
        }
    }

    /// Whether `token` is handed out in one round over the keys of `p`.
    async fn in_rotation(p: &StaticKeyPool, token: &str) -> bool {
        let mut found = false;
        for _ in 0..p.keys.len() {
            found |= first(p).await.as_deref() == Some(token);
        }
        found
    }

    #[tokio::test]
    async fn with_every_key_cooling_the_first_to_recover_is_tried() {
        let (p, _) = pool(&[("a", "ta"), ("b", "tb")]);
        assert!(fail(&p, "tb", 401, &HeaderMap::new()).await.is_some());
        assert!(fail(&p, "ta", 429, &HeaderMap::new()).await.is_none());
        for _ in 0..3 {
            assert_eq!(first(&p).await.as_deref(), Some("ta"), "back before B");
        }
    }

    #[tokio::test]
    async fn cooldown_expires() {
        for (status, secs) in [(429, 60), (402, 60), (400, 60), (401, 600), (403, 600)] {
            let (p, t) = pool(&[("a", "ta"), ("b", "tb")]);
            fail(&p, "ta", status, &HeaderMap::new()).await;
            advance(&t, Duration::from_secs(secs - 1));
            assert!(!in_rotation(&p, "ta").await, "{status} cools {secs}s");
            advance(&t, Duration::from_secs(1));
            assert!(in_rotation(&p, "ta").await, "{status} cools {secs}s");
        }
    }

    #[tokio::test]
    async fn retry_after_sets_cooldown_capped_at_an_hour() {
        for (retry_after, secs) in [("120", 120), ("86400", 3600), ("1e300", 3600)] {
            let (p, t) = pool(&[("a", "ta"), ("b", "tb")]);
            let mut h = HeaderMap::new();
            h.insert("retry-after", HeaderValue::from_static(retry_after));
            fail(&p, "ta", 429, &h).await;
            advance(&t, Duration::from_secs(secs - 1));
            assert!(!in_rotation(&p, "ta").await, "{retry_after}");
            advance(&t, Duration::from_secs(1));
            assert!(in_rotation(&p, "ta").await, "{retry_after}");
        }
    }

    #[tokio::test]
    async fn empty_pool_resolves_nothing() {
        let (p, _) = pool(&[]);
        assert_eq!(first(&p).await, None);
        assert!(fail(&p, "x", 429, &HeaderMap::new()).await.is_none());
    }
}
