//! Per-session snapshot store binding hashline section tags to the exact file
//! content that minted them (port of omp hashline `snapshots.ts`).
//!
//! A tag is a content hash of the whole file ([`compute_file_hash`]). Producers
//! (Read, Grep, Write, the hashline Edit) record the full LF-normalized text they
//! showed; recovery and the patcher resolve a stale tag back to that text.

use std::collections::{BTreeSet, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Mutex, MutexGuard};
use std::time::SystemTime;

use lru::LruCache;

use super::format::compute_file_hash;

/// One full-file version observed at a point in time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// Canonical path this version belongs to.
    pub path: String,
    /// Full normalized (LF, no BOM) file text as observed.
    pub text: String,
    /// Content-derived tag for `text`.
    pub hash: String,
    pub recorded_at: SystemTime,
    /// 1-indexed lines a producer displayed under this tag; `None` means no provenance
    /// was recorded, so the seen-line check is skipped.
    pub seen_lines: Option<BTreeSet<usize>>,
}

fn merge_seen(s: &mut Snapshot, lines: Option<&mut dyn Iterator<Item = usize>>) {
    if let Some(lines) = lines {
        s.seen_lines.get_or_insert_with(BTreeSet::new).extend(lines);
    }
}

const DEFAULT_MAX_PATHS: usize = 256;
const DEFAULT_MAX_VERSIONS_PER_PATH: usize = 4;
const DEFAULT_MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024;

struct Inner {
    versions: LruCache<String, Vec<Snapshot>>,
    total: usize,
}

fn history_size(h: &[Snapshot]) -> usize {
    1 + h.iter().map(|v| v.text.len()).sum::<usize>()
}

impl Inner {
    /// Stores `history` (the caller already took any previous one out). Like the TS LRU, a
    /// history larger than the whole byte cap is not stored; otherwise least-recently-used
    /// paths are evicted until it fits.
    fn put(&mut self, path: String, history: Vec<Snapshot>, max_total: usize) {
        let size = history_size(&history);
        if size > max_total {
            return;
        }
        while self.total + size > max_total {
            match self.versions.pop_lru() {
                Some((_, old)) => self.total -= history_size(&old),
                None => break,
            }
        }
        self.total += size;
        if let Some((_, old)) = self.versions.push(path, history) {
            self.total -= history_size(&old);
        }
    }

    fn take(&mut self, path: &str) -> Option<Vec<Snapshot>> {
        let h = self.versions.pop(path)?;
        self.total -= history_size(&h);
        Some(h)
    }
}

/// In-memory store: LRU over paths, a short ring of versions per path, and a global size cap.
pub struct InMemorySnapshotStore {
    inner: Mutex<Inner>,
    max_versions: usize,
    max_total: usize,
}

impl Default for InMemorySnapshotStore {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_PATHS,
            DEFAULT_MAX_VERSIONS_PER_PATH,
            DEFAULT_MAX_TOTAL_BYTES,
        )
    }
}

impl InMemorySnapshotStore {
    /// Store bounded to `max_paths` paths, `max_versions` per path and `max_total` bytes of text.
    pub fn new(max_paths: usize, max_versions: usize, max_total: usize) -> Self {
        let cap = NonZeroUsize::new(max_paths.max(1)).unwrap_or(NonZeroUsize::MIN);
        InMemorySnapshotStore {
            inner: Mutex::new(Inner {
                versions: LruCache::new(cap),
                total: 0,
            }),
            max_versions: max_versions.max(1),
            max_total,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .expect("no code panics while holding the snapshot lock")
    }

    /// An independent copy, for speculative applies that must not leak into this store.
    pub fn fork(&self) -> Self {
        let g = self.lock();
        InMemorySnapshotStore {
            inner: Mutex::new(Inner {
                versions: g.versions.clone(),
                total: g.total,
            }),
            max_versions: self.max_versions,
            max_total: self.max_total,
        }
    }

    /// Unions `other`'s seen lines into the versions this store also holds (same path and text);
    /// keeps provenance a speculative apply revealed without adopting its other changes.
    pub fn merge_seen_lines_from(&self, other: &InMemorySnapshotStore) {
        let theirs: Vec<Snapshot> = other
            .lock()
            .versions
            .iter()
            .flat_map(|(_, h)| h.iter().filter(|v| v.seen_lines.is_some()).cloned())
            .collect();
        let mut g = self.lock();
        for v in theirs {
            let Some(mine) = g
                .versions
                .peek_mut(&v.path)
                .and_then(|h| h.iter_mut().find(|m| m.hash == v.hash && m.text == v.text))
            else {
                continue;
            };
            if let Some(seen) = v.seen_lines {
                mine.seen_lines
                    .get_or_insert_with(BTreeSet::new)
                    .extend(seen);
            }
        }
    }

    /// Most recently recorded version for `path`.
    pub fn head(&self, path: &str) -> Option<Snapshot> {
        self.lock().versions.get(path)?.first().cloned()
    }

    /// Recorded version for `path` whose tag is `hash` (most recent on collision).
    pub fn by_hash(&self, path: &str, hash: &str) -> Option<Snapshot> {
        self.lock()
            .versions
            .get(path)?
            .iter()
            .find(|v| v.hash == hash)
            .cloned()
    }

    /// Recorded version for `path` whose text equals `full_text`.
    pub fn by_content(&self, path: &str, full_text: &str) -> Option<Snapshot> {
        self.lock()
            .versions
            .get(path)?
            .iter()
            .find(|v| v.text == full_text)
            .cloned()
    }

    /// Every retained version tagged `hash`, across all paths.
    pub fn find_by_hash(&self, hash: &str) -> Vec<Snapshot> {
        self.lock()
            .versions
            .iter()
            .flat_map(|(_, h)| h.iter().filter(|v| v.hash == hash).cloned())
            .collect()
    }

    /// Records the full normalized text of `path` and returns its tag. `seen_lines` are the
    /// 1-indexed lines displayed; they union across reads of identical text.
    pub fn record(
        &self,
        path: &str,
        full_text: &str,
        seen_lines: Option<&mut dyn Iterator<Item = usize>>,
    ) -> String {
        let hash = compute_file_hash(full_text);
        let mut g = self.lock();
        let mut history = g.take(path).unwrap_or_default();
        if let Some(i) = history
            .iter()
            .position(|v| v.hash == hash && v.text == full_text)
        {
            let mut existing = history.remove(i);
            existing.recorded_at = SystemTime::now();
            merge_seen(&mut existing, seen_lines);
            history.insert(0, existing);
        } else {
            let mut snap = Snapshot {
                path: path.to_owned(),
                text: full_text.to_owned(),
                hash: hash.clone(),
                recorded_at: SystemTime::now(),
                seen_lines: None,
            };
            merge_seen(&mut snap, seen_lines);
            history.insert(0, snap);
            history.truncate(self.max_versions);
        }
        g.put(path.to_owned(), history, self.max_total);
        hash
    }

    /// Merges `lines` into the seen lines of the version of `path` tagged `hash`, if retained.
    pub fn record_seen_lines(
        &self,
        path: &str,
        hash: &str,
        lines: &mut dyn Iterator<Item = usize>,
    ) {
        let mut g = self.lock();
        if let Some(v) = g
            .versions
            .get_mut(path)
            .and_then(|h| h.iter_mut().find(|v| v.hash == hash))
        {
            merge_seen(v, Some(lines));
        }
    }

    /// Drops the history of `path`.
    pub fn invalidate(&self, path: &str) {
        self.lock().take(path);
    }

    /// Moves `from`'s history (and read provenance) onto `to`, deduplicating by tag.
    pub fn relocate(&self, from: &str, to: &str) {
        let mut g = self.lock();
        let Some(source) = g.take(from).filter(|h| !h.is_empty()) else {
            return;
        };
        let moved = source.into_iter().map(|mut v| {
            v.path = to.to_owned();
            v
        });
        let dest = g.take(to).unwrap_or_default();
        let mut seen = HashSet::new();
        let mut merged: Vec<Snapshot> = moved
            .chain(dest)
            .filter(|v| seen.insert(v.hash.clone()))
            .collect();
        merged.truncate(self.max_versions);
        g.put(to.to_owned(), merged, self.max_total);
    }

    /// Drops every history.
    pub fn clear(&self) {
        let mut g = self.lock();
        g.versions.clear();
        g.total = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_fuses_and_relocates() {
        let s = InMemorySnapshotStore::default();
        let t1 = s.record("/a", "x\ny\n", Some(&mut [1usize].into_iter()));
        let t2 = s.record("/a", "x\ny\n", Some(&mut [2usize].into_iter()));
        assert_eq!(t1, t2);
        let head = s.head("/a").expect("recorded");
        assert_eq!(head.seen_lines, Some(BTreeSet::from([1, 2])));
        s.record("/a", "z\n", None);
        assert_eq!(s.head("/a").expect("recorded").text, "z\n");
        assert!(s.by_hash("/a", &t1).is_some());
        s.relocate("/a", "/b");
        assert!(s.head("/a").is_none());
        assert_eq!(s.find_by_hash(&t1).len(), 1);
        assert_eq!(s.find_by_hash(&t1)[0].path, "/b");
    }

    #[test]
    fn versions_and_size_bounded() {
        let s = InMemorySnapshotStore::new(8, 2, 20);
        for t in ["a", "b", "c"] {
            s.record("/p", t, None);
        }
        assert!(
            s.by_content("/p", "a").is_none(),
            "only 2 versions per path"
        );
        s.record("/q", &"x".repeat(18), None);
        assert!(s.head("/p").is_none(), "LRU path evicted over the byte cap");
        assert!(s.head("/q").is_some());
        s.record("/r", &"x".repeat(30), None);
        assert!(
            s.head("/r").is_none(),
            "a history over the whole cap is not stored"
        );
        assert!(s.head("/q").is_some(), "an oversize record evicts nothing");
    }
}
