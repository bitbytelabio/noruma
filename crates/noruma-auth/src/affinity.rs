//! Session pinning (30-day TTL, 256 LRU per provider) and provider-scoped allowlist restrictions.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, RwLock};

use lru::LruCache;
use serde::{Deserialize, Serialize};

use crate::store::Store;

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
    provider: String,
    session_prefix: String,
    keys: Arc<HashSet<String>>,
}

type ProviderLru<V> = HashMap<String, LruCache<String, V>>;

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

    fn pin_key(provider: &str, session_id: &str) -> String {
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
        provider: &str,
        session_id: &str,
        now: i64,
    ) -> Option<Pin> {
        if session_id.is_empty() {
            return None;
        }
        {
            if let Ok(mut map) = self.pins.lock()
                && let Some(lru) = map.get_mut(provider)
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
                map.entry(provider.to_owned())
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
        provider: &str,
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
        provider: &str,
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
                map.entry(provider.to_owned())
                    .or_insert_with(|| LruCache::new(Self::lru_cap()))
                    .put(session_id.to_owned(), pin);
            }
        }

        let same_recently_written = {
            self.written
                .lock()
                .ok()
                .and_then(|mut map| {
                    map.get_mut(provider)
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
                map.entry(provider.to_owned())
                    .or_insert_with(|| LruCache::new(Self::lru_cap()))
                    .put(session_id.to_owned(), (credential_id, now));
            }
        }
    }

    /// Drops a session pin from memory and store.
    pub async fn clear_pin(&self, store: &Store, provider: &str, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        {
            if let Ok(mut map) = self.pins.lock()
                && let Some(lru) = map.get_mut(provider)
            {
                lru.pop(session_id);
            }
            if let Ok(mut map) = self.written.lock()
                && let Some(lru) = map.get_mut(provider)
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
        provider: &str,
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
                    provider: provider.to_owned(),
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
    pub fn allowed(&self, provider: &str, session_id: &str) -> Option<Arc<HashSet<String>>> {
        let map = self.restrictions.read().ok()?;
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
