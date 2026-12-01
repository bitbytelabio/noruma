//! Session pinning, rotation order, and client-version allowlists.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, RwLock};

use lru::LruCache;
use serde::{Deserialize, Serialize};

use crate::store::Store;

const LRU_CAP: usize = 256;
const PIN_TTL_MS: i64 = 30 * 86_400_000;
const PIN_REWRITE_MS: i64 = 60_000;

#[derive(Serialize, Deserialize)]
struct Pin {
    #[serde(rename = "credentialId")]
    credential_id: i64,
}

type Restrictions = HashMap<String, (String, Arc<HashSet<String>>)>;

/// In-memory session pin LRU plus persisted pins and version restrictions.
pub struct Affinity {
    pins: Mutex<LruCache<String, i64>>,
    written: Mutex<LruCache<String, i64>>,
    restrictions: RwLock<Restrictions>,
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
        let cap = NonZeroUsize::new(LRU_CAP).unwrap_or(NonZeroUsize::MIN);
        Affinity {
            pins: Mutex::new(LruCache::new(cap)),
            written: Mutex::new(LruCache::new(cap)),
            restrictions: RwLock::new(HashMap::new()),
            seq: Mutex::new(0),
        }
    }

    fn pin_key(provider: &str, session_id: &str) -> String {
        format!("session:sticky:{provider}:{session_id}")
    }

    /// Returns the pinned credential id for a session, if any.
    pub fn pinned(&self, store: &Store, provider: &str, session_id: &str, now: i64) -> Option<i64> {
        let key = Self::pin_key(provider, session_id);
        if let Some(id) = self.pins.lock().ok().and_then(|mut lru| lru.get(&key).copied()) {
            return Some(id);
        }
        let raw = store.cache_get(&key, now)?;
        let pin: Pin = serde_json::from_str(&raw).ok()?;
        if let Ok(mut lru) = self.pins.lock() {
            lru.put(key, pin.credential_id);
        }
        Some(pin.credential_id)
    }

    /// Pins a session to a credential, rewriting the store at most once per minute.
    pub fn set_pin(
        &self,
        store: &Store,
        provider: &str,
        session_id: &str,
        credential_id: i64,
        now: i64,
    ) {
        let key = Self::pin_key(provider, session_id);
        if let Ok(mut lru) = self.pins.lock() {
            lru.put(key.clone(), credential_id);
        }
        let recently_written = self
            .written
            .lock()
            .ok()
            .and_then(|mut lru| lru.get(&key).copied())
            .is_some_and(|at| now - at < PIN_REWRITE_MS);
        if recently_written {
            return;
        }
        if let Ok(json) = serde_json::to_string(&Pin { credential_id }) {
            store.cache_set(&key, &json, now + PIN_TTL_MS);
        }
        if let Ok(mut lru) = self.written.lock() {
            lru.put(key, now);
        }
    }

    /// Drops a session pin.
    pub fn clear_pin(&self, store: &Store, provider: &str, session_id: &str, _now: i64) {
        let key = Self::pin_key(provider, session_id);
        if let Ok(mut lru) = self.pins.lock() {
            lru.pop(&key);
        }
        if let Ok(mut lru) = self.written.lock() {
            lru.pop(&key);
        }
        store.cache_delete(&key);
    }

    /// Restricts resolution to `keys` for sessions starting with `prefix`.
    pub fn restrict(self: &Arc<Self>, prefix: &str, keys: Vec<String>) -> Lease {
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
                (prefix.to_owned(), Arc::new(keys.into_iter().collect())),
            );
        }
        Lease {
            token,
            affinity: Arc::clone(self),
        }
    }

    /// Returns the allowlist of identity keys applying to `session_id`, if any.
    pub fn allowed(&self, session_id: &str) -> Option<Arc<HashSet<String>>> {
        let map = self.restrictions.read().ok()?;
        map.values()
            .filter(|(prefix, _)| session_id.starts_with(prefix.as_str()))
            .max_by_key(|(prefix, _)| prefix.len())
            .map(|(_, keys)| Arc::clone(keys))
    }
}

/// Keeps a version restriction alive for as long as a request is in flight.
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
