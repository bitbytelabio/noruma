//! Session pinning (30-day TTL, 256 LRU per provider) and provider-scoped allowlist restrictions.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, RwLock};

use lru::LruCache;
use serde::{Deserialize, Serialize};

use crate::store::{AuthProvider, Store};

const LRU_CAP: usize = 256;
const PIN_TTL_MS: i64 = 30 * 86_400_000;
const PIN_REWRITE_MS: i64 = 60_000;

/// Persisted and cached sticky session pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Pin {
    pub credential_id: i64,
    #[serde(default)]
    pub last_used_ms: i64,
}

#[derive(Clone)]
struct RestrictionEntry {
    provider: AuthProvider,
    session_prefix: String,
    keys: Arc<HashSet<String>>,
}

type ProviderLru<V> = HashMap<AuthProvider, LruCache<String, V>>;

/// Per-provider in-memory session pin LRU (256/provider) plus persisted pins and restrictions.
pub struct Affinity {
    pins: Mutex<ProviderLru<Pin>>,
    written: Mutex<ProviderLru<(i64, i64)>>, // (credential_id, last_written_ms)
    restrictions: RwLock<HashMap<String, RestrictionEntry>>,
    seq: Mutex<u64>,
}

impl Default for Affinity {
    fn default() -> Self {
        Affinity::new()
    }
}

impl Affinity {
    /// Creates empty affinity state.
    pub fn new() -> Affinity {
        Affinity {
            pins: Mutex::new(HashMap::new()),
            written: Mutex::new(HashMap::new()),
            restrictions: RwLock::new(HashMap::new()),
            seq: Mutex::new(0),
        }
    }

    fn pin_key(provider: AuthProvider, session_id: &str) -> String {
        format!("session:sticky:{provider}:{session_id}")
    }

    fn lru_cap() -> NonZeroUsize {
        NonZeroUsize::new(LRU_CAP).unwrap_or(NonZeroUsize::MIN)
    }

    /// Clears in-memory pin caches (called when external DB changes are detected).
    pub fn clear_memory(&self) {
        if let Ok(mut map) = self.pins.lock() {
            map.clear();
        }
        if let Ok(mut map) = self.written.lock() {
            map.clear();
        }
    }

    /// Returns the pinned `(credential_id, last_used_ms)` for `(provider, session_id)`, if any.
    pub async fn pinned_info(
        &self,
        store: &Store,
        provider: AuthProvider,
        session_id: &str,
        now: i64,
    ) -> Option<Pin> {
        if session_id.is_empty() {
            return None;
        }
        {
            if let Ok(mut map) = self.pins.lock()
                && let Some(lru) = map.get_mut(&provider)
                && let Some(&pin) = lru.get(session_id)
            {
                return Some(pin);
            }
        }
        let key = Self::pin_key(provider, session_id);
        let raw = store.cache_get(&key, now).await?;
        let pin: Pin = serde_json::from_str(&raw).ok()?;
        {
            if let Ok(mut map) = self.pins.lock() {
                map.entry(provider)
                    .or_insert_with(|| LruCache::new(Self::lru_cap()))
                    .put(session_id.to_owned(), pin);
            }
        }
        Some(pin)
    }

    /// Returns the pinned credential id for `(provider, session_id)`, if any.
    pub async fn pinned(
        &self,
        store: &Store,
        provider: AuthProvider,
        session_id: &str,
        now: i64,
    ) -> Option<i64> {
        self.pinned_info(store, provider, session_id, now)
            .await
            .map(|p| p.credential_id)
    }

    /// Pins a session to a credential. Persists immediately when the credential id changed,
    /// otherwise throttles DB rewrites to at most once per minute.
    pub async fn set_pin(
        &self,
        store: &Store,
        provider: AuthProvider,
        session_id: &str,
        credential_id: i64,
        now: i64,
    ) {
        if session_id.is_empty() {
            return;
        }
        let pin = Pin {
            credential_id,
            last_used_ms: now,
        };
        {
            if let Ok(mut map) = self.pins.lock() {
                map.entry(provider)
                    .or_insert_with(|| LruCache::new(Self::lru_cap()))
                    .put(session_id.to_owned(), pin);
            }
        }

        let same_recently_written = {
            self.written
                .lock()
                .ok()
                .and_then(|mut map| {
                    map.get_mut(&provider)
                        .and_then(|lru| lru.get(session_id).copied())
                })
                .is_some_and(|(written_id, at)| {
                    written_id == credential_id && now - at < PIN_REWRITE_MS
                })
        };
        if same_recently_written {
            return;
        }
        let key = Self::pin_key(provider, session_id);
        if let Ok(json) = serde_json::to_string(&pin) {
            store.cache_set(&key, &json, now + PIN_TTL_MS).await;
        }
        {
            if let Ok(mut map) = self.written.lock() {
                map.entry(provider)
                    .or_insert_with(|| LruCache::new(Self::lru_cap()))
                    .put(session_id.to_owned(), (credential_id, now));
            }
        }
    }

    /// Drops a session pin from memory and store.
    pub async fn clear_pin(&self, store: &Store, provider: AuthProvider, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        {
            if let Ok(mut map) = self.pins.lock()
                && let Some(lru) = map.get_mut(&provider)
            {
                lru.pop(session_id);
            }
            if let Ok(mut map) = self.written.lock()
                && let Some(lru) = map.get_mut(&provider)
            {
                lru.pop(session_id);
            }
        }
        store
            .cache_delete(&Self::pin_key(provider, session_id))
            .await;
    }

    /// Restricts credential resolution for `provider` on sessions starting with `session_id`
    /// to `identity_keys`. Dropping the returned [`Lease`] lifts the restriction.
    pub fn restrict(
        self: &Arc<Self>,
        provider: AuthProvider,
        session_id: &str,
        identity_keys: Vec<String>,
    ) -> Lease {
        let token = match self.seq.lock() {
            Ok(mut seq) => {
                *seq += 1;
                format!("{}:{seq}", std::process::id())
            }
            Err(_) => format!("{}:0", std::process::id()),
        };
        if let Ok(mut map) = self.restrictions.write() {
            map.insert(
                token.clone(),
                RestrictionEntry {
                    provider,
                    session_prefix: session_id.to_owned(),
                    keys: Arc::new(identity_keys.into_iter().collect()),
                },
            );
        }
        Lease {
            token,
            affinity: Arc::clone(self),
        }
    }

    /// Returns the allowlist of identity keys applying to `(provider, session_id)`, if any.
    #[must_use]
    pub fn allowed(
        &self,
        provider: AuthProvider,
        session_id: &str,
    ) -> Option<Arc<HashSet<String>>> {
        // Recover from lock poisoning rather than failing open and dropping client restrictions.
        let map = self
            .restrictions
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.values()
            .filter(|e| e.provider == provider && session_id.starts_with(e.session_prefix.as_str()))
            .max_by_key(|e| e.session_prefix.len())
            .map(|e| Arc::clone(&e.keys))
    }
}

/// Keeps a provider/session restriction alive for as long as a client version or request holds it.
pub struct Lease {
    token: String,
    affinity: Arc<Affinity>,
}

impl Lease {
    /// Releases the restriction immediately.
    pub fn release(self) {}
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Ok(mut map) = self.affinity.restrictions.write() {
            map.remove(&self.token);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const T: i64 = 1_700_000_000_000;

    async fn temp_store(name: &str) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "noruma-auth-affinity-{name}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let store = Store::open(&dir).await.expect("open store");
        (store, dir)
    }

    fn keys(set: Option<Arc<HashSet<String>>>) -> Option<Vec<String>> {
        set.map(|s| {
            let mut v: Vec<String> = s.iter().cloned().collect();
            v.sort();
            v
        })
    }

    const P: AuthProvider = AuthProvider::Anthropic;
    const Q: AuthProvider = AuthProvider::OpenAiCodex;

    async fn stored_pin(store: &Store, provider: AuthProvider, session: &str) -> Option<Pin> {
        let raw = store
            .cache_get(&format!("session:sticky:{provider}:{session}"), T)
            .await?;
        serde_json::from_str(&raw).ok()
    }

    #[test]
    fn allowed_longest_prefix_wins_and_provider_scoped() {
        let aff = Arc::new(Affinity::new());
        let _short = aff.restrict(P, "s", vec!["short".to_owned()]);
        let _long = aff.restrict(P, "sess-1", vec!["long".to_owned()]);
        assert_eq!(
            keys(aff.allowed(P, "sess-1x")),
            Some(vec!["long".to_owned()])
        );
        assert_eq!(keys(aff.allowed(P, "sx")), Some(vec!["short".to_owned()]));
        assert_eq!(keys(aff.allowed(Q, "sess-1x")), None);
        assert_eq!(keys(aff.allowed(P, "other")), None);
    }

    #[test]
    fn lease_drop_and_release_lift_restriction() {
        let aff = Arc::new(Affinity::new());
        let lease = aff.restrict(P, "s", vec!["k".to_owned()]);
        assert!(aff.allowed(P, "s").is_some());
        drop(lease);
        assert!(aff.allowed(P, "s").is_none());

        let lease = aff.restrict(P, "s", vec!["k".to_owned()]);
        assert!(aff.allowed(P, "s").is_some());
        lease.release();
        assert!(aff.allowed(P, "s").is_none());
    }

    #[test]
    fn empty_prefix_matches_every_session() {
        let aff = Arc::new(Affinity::new());
        let _lease = aff.restrict(P, "", vec!["k".to_owned()]);
        assert_eq!(
            keys(aff.allowed(P, "anything")),
            Some(vec!["k".to_owned()])
        );
        assert_eq!(keys(aff.allowed(P, "")), Some(vec!["k".to_owned()]));
    }

    #[tokio::test]
    async fn set_pin_empty_session_is_noop() {
        let (store, dir) = temp_store("empty").await;
        let aff = Affinity::new();
        aff.set_pin(&store, P, "", 7, T).await;
        assert_eq!(aff.pinned_info(&store, P, "", T).await, None);
        assert_eq!(stored_pin(&store, P, "").await, None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn set_pin_throttles_same_credential_rewrites() {
        let (store, dir) = temp_store("throttle").await;
        let aff = Affinity::new();
        aff.set_pin(&store, P, "s", 7, T).await;
        aff.set_pin(&store, P, "s", 7, T + 30_000).await;
        assert_eq!(stored_pin(&store, P, "s").await.unwrap().last_used_ms, T);
        assert_eq!(
            aff.pinned_info(&store, P, "s", T).await,
            Some(Pin {
                credential_id: 7,
                last_used_ms: T + 30_000
            })
        );

        aff.set_pin(&store, P, "s", 7, T + 61_000).await;
        assert_eq!(
            stored_pin(&store, P, "s").await.unwrap().last_used_ms,
            T + 61_000
        );

        aff.set_pin(&store, P, "s", 8, T + 62_000).await;
        assert_eq!(
            stored_pin(&store, P, "s").await,
            Some(Pin {
                credential_id: 8,
                last_used_ms: T + 62_000
            })
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn clear_memory_falls_back_to_store() {
        let (store, dir) = temp_store("memory").await;
        let aff = Affinity::new();
        aff.set_pin(&store, P, "s", 7, T).await;
        aff.set_pin(&store, P, "s", 7, T + 1_000).await;
        aff.clear_memory();
        assert_eq!(
            aff.pinned_info(&store, P, "s", T + 2_000).await,
            Some(Pin {
                credential_id: 7,
                last_used_ms: T
            })
        );
        assert_eq!(aff.pinned(&store, P, "s", T + 2_000).await, Some(7));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn clear_pin_removes_both() {
        let (store, dir) = temp_store("clear").await;
        let aff = Affinity::new();
        aff.set_pin(&store, P, "s", 7, T).await;
        aff.clear_pin(&store, P, "s").await;
        assert_eq!(aff.pinned_info(&store, P, "s", T).await, None);
        assert_eq!(stored_pin(&store, P, "s").await, None);

        // The written-throttle entry is gone too, so re-pinning persists immediately.
        aff.set_pin(&store, P, "s", 7, T + 1_000).await;
        assert_eq!(
            stored_pin(&store, P, "s").await.unwrap().last_used_ms,
            T + 1_000
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
