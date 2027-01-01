//! TTL and `cacheScope`-aware cache for MCP 2.0 [`CacheableResult`](crate::protocol::CacheScope)
//! endpoints (`server/discover`, `tools/list`, `resources/list`, `resources/templates/list`,
//! `resources/read`, and `prompts/list`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::protocol::{
    CacheScope, DiscoverResult, Prompt, ReadResourceResult, Resource, ResourceTemplate, ToolDef,
};

#[derive(Clone)]
struct Entry<T> {
    value: T,
    expires_at: Instant,
    #[allow(dead_code)]
    scope: CacheScope,
}

impl<T> Entry<T> {
    fn is_fresh(&self, now: Instant) -> bool {
        now < self.expires_at
    }
}

#[derive(Default)]
struct CacheInner {
    /// Counts invalidations.
    epoch: u64,
    discover: Option<Entry<DiscoverResult>>,
    tools: Option<Entry<Vec<ToolDef>>>,
    /// Latest validated `x-mcp-header` mappings per tool name, retained across calls even when
    /// `ttlMs == 0` so `call_tool` can project `Mcp-Param-*` headers.
    tool_header_params: HashMap<String, BTreeMap<String, String>>,
    resources: Option<Entry<Vec<Resource>>>,
    resource_templates: Option<Entry<Vec<ResourceTemplate>>>,
    resource_reads: HashMap<String, Entry<ReadResourceResult>>,
    prompts: Option<Entry<Vec<Prompt>>>,
}

/// Thread-safe per-client response cache respecting `ttlMs` and notification invalidations.
pub(crate) struct ResponseCache {
    enabled: bool,
    inner: Mutex<CacheInner>,
}

impl ResponseCache {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            inner: Mutex::new(CacheInner::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, CacheInner> {
        self.inner
            .lock()
            .expect("mcp cache lock: no code panics while holding it")
    }

    fn make_entry<T>(&self, value: T, ttl_ms: u64, scope: CacheScope) -> Option<Entry<T>> {
        if !self.enabled || ttl_ms == 0 {
            return None;
        }
        let expires_at = Instant::now().checked_add(Duration::from_millis(ttl_ms))?;
        Some(Entry {
            value,
            expires_at,
            scope,
        })
    }

    pub(crate) fn get_discover(&self) -> Option<DiscoverResult> {
        if !self.enabled {
            return None;
        }
        let mut g = self.lock();
        let now = Instant::now();
        if let Some(entry) = &g.discover {
            if entry.is_fresh(now) {
                return Some(entry.value.clone());
            }
            g.discover = None;
        }
        None
    }

    pub(crate) fn put_discover(&self, value: DiscoverResult, ttl_ms: u64, scope: CacheScope) {
        let mut g = self.lock();
        g.discover = self.make_entry(value, ttl_ms, scope);
    }

    pub(crate) fn get_tools(&self) -> Option<Vec<ToolDef>> {
        if !self.enabled {
            return None;
        }
        let mut g = self.lock();
        let now = Instant::now();
        if let Some(entry) = &g.tools {
            if entry.is_fresh(now) {
                return Some(entry.value.clone());
            }
            g.tools = None;
        }
        None
    }

    pub(crate) fn put_tools(&self, value: Vec<ToolDef>, ttl_ms: u64, scope: CacheScope) {
        let mut g = self.lock();
        record_header_params_locked(&mut g.tool_header_params, &value);
        g.tools = self.make_entry(value, ttl_ms, scope);
    }

    pub(crate) fn record_tool_header_params(&self, tools: &[ToolDef]) {
        let mut g = self.lock();
        record_header_params_locked(&mut g.tool_header_params, tools);
    }

    /// Sets the mappings of tool `name` unless this client listed the tool itself.
    pub(crate) fn default_tool_header_params(&self, name: &str, params: &BTreeMap<String, String>) {
        let known = &mut self.lock().tool_header_params;
        if !params.is_empty() && !known.contains_key(name) {
            known.insert(name.to_owned(), params.clone());
        }
    }

    pub(crate) fn tool_header_params(&self, name: &str) -> Option<BTreeMap<String, String>> {
        self.lock().tool_header_params.get(name).cloned()
    }

    pub(crate) fn get_resources(&self) -> Option<Vec<Resource>> {
        if !self.enabled {
            return None;
        }
        let mut g = self.lock();
        let now = Instant::now();
        if let Some(entry) = &g.resources {
            if entry.is_fresh(now) {
                return Some(entry.value.clone());
            }
            g.resources = None;
        }
        None
    }

    pub(crate) fn put_resources(&self, value: Vec<Resource>, ttl_ms: u64, scope: CacheScope) {
        let mut g = self.lock();
        g.resources = self.make_entry(value, ttl_ms, scope);
    }

    pub(crate) fn get_resource_templates(&self) -> Option<Vec<ResourceTemplate>> {
        if !self.enabled {
            return None;
        }
        let mut g = self.lock();
        let now = Instant::now();
        if let Some(entry) = &g.resource_templates {
            if entry.is_fresh(now) {
                return Some(entry.value.clone());
            }
            g.resource_templates = None;
        }
        None
    }

    pub(crate) fn put_resource_templates(
        &self,
        value: Vec<ResourceTemplate>,
        ttl_ms: u64,
        scope: CacheScope,
    ) {
        let mut g = self.lock();
        g.resource_templates = self.make_entry(value, ttl_ms, scope);
    }

    pub(crate) fn get_resource_read(&self, uri: &str) -> Option<ReadResourceResult> {
        if !self.enabled {
            return None;
        }
        let mut g = self.lock();
        let now = Instant::now();
        if let Some(entry) = g.resource_reads.get(uri) {
            if entry.is_fresh(now) {
                return Some(entry.value.clone());
            }
            g.resource_reads.remove(uri);
        }
        None
    }

    pub(crate) fn put_resource_read(
        &self,
        uri: &str,
        value: ReadResourceResult,
        ttl_ms: u64,
        scope: CacheScope,
    ) {
        let mut g = self.lock();
        match self.make_entry(value, ttl_ms, scope) {
            Some(e) => {
                g.resource_reads.insert(uri.to_owned(), e);
            }
            None => {
                g.resource_reads.remove(uri);
            }
        }
    }

    pub(crate) fn get_prompts(&self) -> Option<Vec<Prompt>> {
        if !self.enabled {
            return None;
        }
        let mut g = self.lock();
        let now = Instant::now();
        if let Some(entry) = &g.prompts {
            if entry.is_fresh(now) {
                return Some(entry.value.clone());
            }
            g.prompts = None;
        }
        None
    }

    pub(crate) fn put_prompts(&self, value: Vec<Prompt>, ttl_ms: u64, scope: CacheScope) {
        let mut g = self.lock();
        g.prompts = self.make_entry(value, ttl_ms, scope);
    }

    /// Changes with every invalidation: a response requested under an older epoch may be out of
    /// date and must not be stored.
    pub(crate) fn epoch(&self) -> u64 {
        self.lock().epoch
    }

    pub(crate) fn invalidate_tools(&self) {
        let mut g = self.lock();
        g.epoch += 1;
        g.tools = None;
    }

    pub(crate) fn invalidate_prompts(&self) {
        let mut g = self.lock();
        g.epoch += 1;
        g.prompts = None;
    }

    pub(crate) fn invalidate_resources(&self) {
        let mut g = self.lock();
        g.epoch += 1;
        g.resources = None;
        g.resource_templates = None;
    }

    pub(crate) fn invalidate_resource_uri(&self, uri: &str) {
        let mut g = self.lock();
        g.epoch += 1;
        g.resource_reads.remove(uri);
    }

    pub(crate) fn clear_all(&self) {
        let mut g = self.lock();
        g.epoch += 1;
        g.discover = None;
        g.tools = None;
        g.resources = None;
        g.resource_templates = None;
        g.resource_reads.clear();
        g.prompts = None;
    }
}

fn record_header_params_locked(
    map: &mut HashMap<String, BTreeMap<String, String>>,
    tools: &[ToolDef],
) {
    for tool in tools {
        if let Ok(params) = tool.header_param_mappings() {
            if params.is_empty() {
                map.remove(&tool.name);
            } else {
                map.insert(tool.name.clone(), params);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttl_zero_is_immediately_stale_and_positive_ttl_expires() {
        let cache = ResponseCache::new(true);
        cache.put_tools(
            vec![ToolDef {
                name: "t0".into(),
                ..Default::default()
            }],
            0,
            CacheScope::Public,
        );
        assert!(cache.get_tools().is_none(), "ttlMs == 0 must not cache");

        let before = Instant::now();
        cache.put_tools(
            vec![ToolDef {
                name: "t1".into(),
                ..Default::default()
            }],
            60_000,
            CacheScope::Private,
        );
        assert_eq!(cache.get_tools().unwrap()[0].name, "t1");
        {
            let mut state = cache.lock();
            let entry = state.tools.as_mut().expect("positive TTL was cached");
            let ttl = Duration::from_secs(60);
            assert!((before + ttl..=Instant::now() + ttl).contains(&entry.expires_at));
            assert!(entry.is_fresh(entry.expires_at - Duration::from_nanos(1)));
            assert!(!entry.is_fresh(entry.expires_at));
            entry.expires_at = Instant::now();
        }
        assert!(cache.get_tools().is_none(), "entry must expire after ttlMs");
    }

    #[test]
    fn targeted_invalidation_and_clear_all() {
        let cache = ResponseCache::new(true);
        cache.put_tools(
            vec![ToolDef {
                name: "echo".into(),
                ..Default::default()
            }],
            60_000,
            CacheScope::Public,
        );
        cache.put_prompts(
            vec![Prompt {
                name: "p1".into(),
                ..Default::default()
            }],
            60_000,
            CacheScope::Public,
        );
        cache.put_resource_read(
            "file:///a",
            ReadResourceResult::default(),
            60_000,
            CacheScope::Private,
        );
        cache.put_resource_read(
            "file:///b",
            ReadResourceResult::default(),
            60_000,
            CacheScope::Private,
        );

        cache.invalidate_tools();
        assert!(cache.get_tools().is_none());
        assert!(cache.get_prompts().is_some());

        cache.invalidate_resource_uri("file:///a");
        assert!(cache.get_resource_read("file:///a").is_none());
        assert!(cache.get_resource_read("file:///b").is_some());

        cache.clear_all();
        assert!(cache.get_prompts().is_none());
        assert!(cache.get_resource_read("file:///b").is_none());
    }
}
