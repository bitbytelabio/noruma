//! `BeamMemory`: low-level working & episodic memory engine managing background extraction/embedding
//! tasks, `flush_extractions()`, model reconciliation, CRUD, recall, consolidation, scratchpad, and
//! JSON snapshots.

use std::collections::HashSet;
use std::sync::Arc;

use noruma_llm::context::Ctx;
use noruma_llm::provider::Provider;
use noruma_memory::redact_memory_secrets;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::config::NemoConfig;
use crate::consolidate::consolidate_bank;
use crate::embeddings::{
    EmbedInputKind, Embedder, default_embedder_from_config, embed_query_cached,
};
use crate::extraction::{LlmCallback, LlmClient, extract_structured};
use crate::graph;
use crate::polyphonic::run_polyphonic_recall;
use crate::recall::{EnhancedRecallCache, RecallCacheKey, run_standard_recall};
use crate::store::{NemoStore, now_ms};
use crate::types::{
    AnnotationRow, BankSnapshot, BankStats, DiagnoseReport, EditOp, EditRequest, EditResult,
    EditStatus, EmbeddingRow, MemoryDocument, RecallHit, RecallOptions, RememberOptions,
    ScratchpadEntry, SleepReport, StoreKind, Veracity, WorkingMemoryRow,
};

/// Core engine backing [`crate::nemo::Nemo`].
pub struct BeamMemory {
    store: NemoStore,
    cfg: NemoConfig,
    embedder: Option<Arc<dyn Embedder>>,
    llm: LlmClient,
    cache: EnhancedRecallCache,
    pending_extractions: AsyncMutex<Vec<JoinHandle<()>>>,
}

impl BeamMemory {
    /// Opens a `BeamMemory` from `cfg` with optional custom `embedder`, host `provider`, or `llm_cb`.
    pub async fn open(
        cfg: NemoConfig,
        embedder: Option<Arc<dyn Embedder>>,
        provider: Option<Arc<dyn Provider>>,
        llm_cb: Option<LlmCallback>,
    ) -> Result<Self, String> {
        let home = cfg.resolved_home();
        let resolved = cfg.database.resolve(&home, cfg.read_env)?;
        let store = NemoStore::open(&resolved).await?;
        Self::from_store(store, cfg, embedder, provider, llm_cb)
    }

    /// Constructs a `BeamMemory` over an already-connected [`NemoStore`] (e.g. shared `PgPool`).
    pub fn from_store(
        store: NemoStore,
        cfg: NemoConfig,
        embedder: Option<Arc<dyn Embedder>>,
        provider: Option<Arc<dyn Provider>>,
        llm_cb: Option<LlmCallback>,
    ) -> Result<Self, String> {
        let resolved_embedder = match embedder {
            Some(e) if !cfg.no_embeddings => Some(e),
            Some(_) => None,
            None => default_embedder_from_config(&cfg)?,
        };
        let llm = LlmClient::from_config(&cfg, provider, llm_cb);
        Ok(Self {
            store,
            cfg,
            embedder: resolved_embedder,
            llm,
            cache: EnhancedRecallCache::default(),
            pending_extractions: AsyncMutex::new(Vec::new()),
        })
    }

    pub fn store(&self) -> &NemoStore {
        &self.store
    }

    pub fn config(&self) -> &NemoConfig {
        &self.cfg
    }

    pub fn llm(&self) -> &LlmClient {
        &self.llm
    }

    pub fn embedder(&self) -> Option<&Arc<dyn Embedder>> {
        self.embedder.as_ref()
    }

    pub fn active_embedding_model(&self) -> String {
        if self.cfg.no_embeddings {
            return "none".to_owned();
        }
        self.embedder
            .as_ref()
            .map(|e| e.model_name().to_owned())
            .unwrap_or_else(|| self.cfg.resolved_embedding_model())
    }

    fn resolve_bank<'a>(&'a self, bank: Option<&'a str>) -> &'a str {
        bank.map(str::trim)
            .filter(|b| !b.is_empty())
            .unwrap_or(&self.cfg.bank)
    }

    /// Stores a new working memory row, redacting secrets, invalidating bank recall cache,
    /// and scheduling async fact extraction, embedding generation, and optional proactive graph
    /// linking on `pending_extractions`.
    pub async fn remember(
        &self,
        ctx: &Ctx,
        content: &str,
        opts: RememberOptions,
    ) -> Result<String, String> {
        let cleaned = redact_memory_secrets(content);
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            return Err("memory content is empty after sanitization".to_owned());
        }
        let bank = self.resolve_bank(opts.bank.as_deref()).to_owned();
        let ts = opts.created_at_ms.unwrap_or_else(now_ms);
        let id = format!("wm_{}", Uuid::new_v4().simple());

        let row = WorkingMemoryRow {
            id: id.clone(),
            bank: bank.clone(),
            content: trimmed.to_owned(),
            source: opts.source,
            channel: opts.channel,
            memory_type: opts.memory_type,
            importance: opts.importance.clamp(0.0, 1.0),
            veracity: opts.veracity,
            metadata: opts.metadata,
            created_at: ts,
            updated_at: ts,
            consolidated_at: None,
            valid_until: None,
            superseded_by: None,
        };
        self.store.insert_working(&row).await?;
        self.cache.invalidate_bank(&bank);

        // Schedule background extraction + embedding + optional proactive graph linking.
        let proactive = self.cfg.effective_proactive_linking();
        if opts.extract_facts || self.embedder.is_some() || proactive {
            let store = self.store.clone();
            let llm = self.llm.clone();
            let embedder = self.embedder.clone();
            let ext_prompt = self.cfg.extraction_prompt.clone();
            let bg_ctx = ctx.clone();
            let bg_id = id.clone();
            let bg_bank = bank;
            let bg_content = trimmed.to_owned();
            let extract_facts = opts.extract_facts;

            let handle = tokio::spawn(async move {
                let mut vec_opt: Option<Vec<f32>> = None;
                if let Some(emb) = &embedder
                    && let Ok(mut vecs) = emb
                        .embed_batch(
                            &bg_ctx,
                            std::slice::from_ref(&bg_content),
                            EmbedInputKind::Passage,
                        )
                        .await
                    && let Some(v) = vecs.pop()
                {
                    let dims = i32::try_from(v.len()).unwrap_or(0);
                    let _ = store
                        .upsert_embedding(&EmbeddingRow {
                            bank: bg_bank.clone(),
                            memory_id: bg_id.clone(),
                            store_kind: StoreKind::Working,
                            model: emb.model_name().to_owned(),
                            dims,
                            vector: v.clone(),
                            updated_at: now_ms(),
                        })
                        .await;
                    vec_opt = Some(v);
                }

                let mut entities = Vec::new();
                let mut locations = Vec::new();
                let mut time_scope = String::new();
                if extract_facts {
                    let bundle = extract_structured(
                        &bg_ctx,
                        &llm,
                        ext_prompt.as_deref(),
                        &bg_bank,
                        &bg_id,
                        &bg_content,
                        now_ms(),
                    )
                    .await;
                    entities = bundle.entities.clone();
                    locations = bundle.locations.clone();
                    time_scope = bundle.time_scope.clone();
                    let _ = store.insert_extracted_bundle(&bg_bank, &bundle).await;
                }

                if proactive {
                    let _ = graph::ingest_memory(
                        &store,
                        &bg_bank,
                        &bg_id,
                        StoreKind::Working,
                        &bg_content,
                        &entities,
                        &locations,
                        &time_scope,
                        vec_opt.as_deref(),
                    )
                    .await;
                }
            });

            self.push_bg_task(handle).await;
        }

        Ok(id)
    }

    /// Stores a batch of memories, returning created IDs in order.
    pub async fn remember_batch(
        &self,
        ctx: &Ctx,
        items: Vec<(String, RememberOptions)>,
    ) -> Result<Vec<String>, String> {
        let mut ids = Vec::with_capacity(items.len());
        for (content, opts) in items {
            ids.push(self.remember(ctx, &content, opts).await?);
        }
        Ok(ids)
    }

    async fn push_bg_task(&self, handle: JoinHandle<()>) {
        let mut g = self.pending_extractions.lock().await;
        g.retain(|h| !h.is_finished());
        g.push(handle);
    }

    /// Waits for all in-flight background extraction, embedding, and graph-linking tasks to settle.
    pub async fn flush_extractions(&self) {
        let handles: Vec<JoinHandle<()>> = {
            let mut g = self.pending_extractions.lock().await;
            std::mem::take(&mut *g)
        };
        for h in handles {
            let _ = h.await;
        }
    }

    /// Rebuilds embeddings in `bank` whose stored `model` no longer matches the active embedder.
    pub async fn reconcile_embedding_model(
        &self,
        ctx: &Ctx,
        bank: Option<&str>,
    ) -> Result<usize, String> {
        let Some(emb) = &self.embedder else {
            return Ok(0);
        };
        let bank = self.resolve_bank(bank);
        let expected = emb.model_name();
        let stale = self
            .store
            .list_embeddings_mismatched_model(bank, expected)
            .await?;

        // Also ensure active working/episodic memories missing an embedding get embedded.
        let existing: HashSet<(StoreKind, String)> = self
            .store
            .list_embeddings(bank)
            .await?
            .into_iter()
            .filter(|e| e.model == expected)
            .map(|e| (e.store_kind, e.memory_id))
            .collect();

        let mut to_embed: Vec<(String, StoreKind, String)> = Vec::new();
        let mut seen = HashSet::new();

        for (id, kind) in stale {
            if !seen.insert((kind, id.clone())) {
                continue;
            }
            match kind {
                StoreKind::Working => {
                    if let Some(w) = self.store.get_working(bank, &id).await? {
                        to_embed.push((w.id, StoreKind::Working, w.content));
                    }
                }
                StoreKind::Episodic => {
                    if let Some(ep) = self.store.get_episodic(bank, &id).await? {
                        let txt = if ep.summary.is_empty() {
                            ep.content
                        } else {
                            ep.summary
                        };
                        to_embed.push((ep.id, StoreKind::Episodic, txt));
                    }
                }
                StoreKind::Fact => {}
            }
        }

        for w in self.store.list_working(bank, false, None).await? {
            if !existing.contains(&(StoreKind::Working, w.id.clone()))
                && seen.insert((StoreKind::Working, w.id.clone()))
            {
                to_embed.push((w.id, StoreKind::Working, w.content));
            }
        }
        for ep in self.store.list_episodic(bank, false, None).await? {
            if !existing.contains(&(StoreKind::Episodic, ep.id.clone()))
                && seen.insert((StoreKind::Episodic, ep.id.clone()))
            {
                let txt = if ep.summary.is_empty() {
                    ep.content
                } else {
                    ep.summary
                };
                to_embed.push((ep.id, StoreKind::Episodic, txt));
            }
        }

        if to_embed.is_empty() {
            return Ok(0);
        }

        let texts: Vec<String> = to_embed.iter().map(|(_, _, t)| t.clone()).collect();
        let vecs = emb
            .embed_batch(ctx, &texts, EmbedInputKind::Passage)
            .await?;
        let ts = now_ms();
        let mut updated = 0usize;
        for ((id, kind, _), vec) in to_embed.into_iter().zip(vecs) {
            let dims = i32::try_from(vec.len()).unwrap_or(0);
            self.store
                .upsert_embedding(&EmbeddingRow {
                    bank: bank.to_owned(),
                    memory_id: id,
                    store_kind: kind,
                    model: expected.to_owned(),
                    dims,
                    vector: vec,
                    updated_at: ts,
                })
                .await?;
            updated += 1;
        }
        if updated > 0 {
            self.cache.invalidate_bank(bank);
        }
        Ok(updated)
    }

    /// Async recall (standard hybrid or 5-voice Polyphonic RRF) with optional auto-embedding and
    /// 5-minute Enhanced Recall Cache.
    pub async fn recall(
        &self,
        ctx: &Ctx,
        query: &str,
        opts: RecallOptions,
    ) -> Result<Vec<RecallHit>, String> {
        let bank = self.resolve_bank(opts.bank.as_deref()).to_owned();
        let polyphonic = opts
            .polyphonic
            .unwrap_or_else(|| self.cfg.effective_polyphonic_recall());
        let use_cache = self.cfg.effective_enhanced_recall();
        let preview_chars = opts
            .content_preview_chars
            .unwrap_or(self.cfg.content_preview_chars);
        let now = opts.now_ms.unwrap_or_else(now_ms);
        let cache_key = RecallCacheKey {
            bank: bank.clone(),
            query: query.to_owned(),
            limit: opts.limit,
            channel: opts.channel.clone(),
            include_facts: opts.include_facts,
            include_invalidated: opts.include_invalidated,
            polyphonic,
            content_preview_chars: preview_chars,
            // 5-minute time bucket so cache entries key on query time window too.
            time_bucket: now / 300_000,
        };

        if use_cache
            && opts.query_embedding.is_none()
            && let Some(cached) = self.cache.get(&cache_key)
        {
            return Ok(cached);
        }

        // Resolve query embedding: Some(None) forces FTS-only; None auto-embeds if available.
        let query_vec: Option<Vec<f32>> = match &opts.query_embedding {
            Some(explicit) => explicit.clone(),
            None => {
                if let Some(emb) = &self.embedder
                    && !query.trim().is_empty()
                {
                    embed_query_cached(ctx, emb.as_ref(), query).await.ok()
                } else {
                    None
                }
            }
        };

        let hits = if polyphonic {
            run_polyphonic_recall(
                &self.store,
                &self.cfg,
                &bank,
                query,
                query_vec.as_deref(),
                &opts,
            )
            .await?
        } else {
            run_standard_recall(
                &self.store,
                &self.cfg,
                &bank,
                query,
                query_vec.as_deref(),
                &opts,
            )
            .await?
        };

        if use_cache && opts.query_embedding.is_none() {
            self.cache.put(cache_key, hits.clone());
        }
        Ok(hits)
    }

    /// Alias emphasizing Polyphonic/Enhanced recall path (honors `opts.polyphonic` or config).
    pub async fn recall_enhanced(
        &self,
        ctx: &Ctx,
        query: &str,
        mut opts: RecallOptions,
    ) -> Result<Vec<RecallHit>, String> {
        if opts.polyphonic.is_none() {
            opts.polyphonic = Some(true);
        }
        self.recall(ctx, query, opts).await
    }

    /// Executes `update`, `forget`, or `invalidate` on a memory ID within the allowed `banks`.
    ///
    /// Matches OMP `memory_edit` semantics:
    /// - Fact IDs return `EditStatus::NotEditable`.
    /// - `update` and `forget` apply only to `working_memory` (episodic returns `NotFound`).
    /// - `invalidate` applies to both `working_memory` and `episodic_memory`.
    pub async fn edit_in_banks(
        &self,
        ctx: &Ctx,
        banks: &[String],
        req: EditRequest,
    ) -> Result<EditResult, String> {
        let id = req.id.trim().to_owned();
        if id.is_empty() {
            return Err("memory_edit: id is required".to_owned());
        }
        if req.op == EditOp::Update && req.content.is_none() && req.importance.is_none() {
            return Err(
                "memory_edit: update requires at least one of \"content\" or \"importance\""
                    .to_owned(),
            );
        }

        // Locate the ID across allowed banks.
        for bank in banks {
            if self.store.get_working(bank, &id).await?.is_some() {
                match req.op {
                    EditOp::Update => {
                        let cleaned = req.content.as_deref().map(redact_memory_secrets);
                        if let Some(c) = &cleaned
                            && c.trim().is_empty()
                        {
                            return Err("memory_edit: content is empty after redaction".to_owned());
                        }
                        let clamped_imp = req.importance.map(|v| v.clamp(0.0, 1.0));
                        let ts = now_ms();
                        self.store
                            .update_working(bank, &id, cleaned.as_deref(), clamped_imp, ts)
                            .await?;
                        self.cache.invalidate_bank(bank);
                        if let Some(new_body) = cleaned
                            && let Some(emb) = self.embedder.clone()
                        {
                            let store = self.store.clone();
                            let bg_bank = bank.clone();
                            let bg_id = id.clone();
                            let bg_ctx = ctx.clone();
                            let h = tokio::spawn(async move {
                                if let Ok(mut vecs) = emb
                                    .embed_batch(
                                        &bg_ctx,
                                        std::slice::from_ref(&new_body),
                                        EmbedInputKind::Passage,
                                    )
                                    .await
                                    && let Some(v) = vecs.pop()
                                {
                                    let dims = i32::try_from(v.len()).unwrap_or(0);
                                    let _ = store
                                        .upsert_embedding(&EmbeddingRow {
                                            bank: bg_bank,
                                            memory_id: bg_id,
                                            store_kind: StoreKind::Working,
                                            model: emb.model_name().to_owned(),
                                            dims,
                                            vector: v,
                                            updated_at: now_ms(),
                                        })
                                        .await;
                                }
                            });
                            self.push_bg_task(h).await;
                        }
                        return Ok(EditResult {
                            status: EditStatus::Updated,
                            id,
                            bank: Some(bank.clone()),
                            store_kind: Some(StoreKind::Working),
                            message: format!("Updated working memory in bank {bank}."),
                        });
                    }
                    EditOp::Forget => {
                        self.store.forget_working_cascade(bank, &id).await?;
                        self.cache.invalidate_bank(bank);
                        return Ok(EditResult {
                            status: EditStatus::Forgotten,
                            id,
                            bank: Some(bank.clone()),
                            store_kind: Some(StoreKind::Working),
                            message: format!("Forgot working memory in bank {bank}."),
                        });
                    }
                    EditOp::Invalidate => {
                        let ts = now_ms();
                        self.store
                            .invalidate_working(bank, &id, ts, req.replacement_id.as_deref())
                            .await?;
                        self.cache.invalidate_bank(bank);
                        return Ok(EditResult {
                            status: EditStatus::Invalidated,
                            id,
                            bank: Some(bank.clone()),
                            store_kind: Some(StoreKind::Working),
                            message: format!("Invalidated working memory in bank {bank}."),
                        });
                    }
                }
            }

            if self.store.get_episodic(bank, &id).await?.is_some() {
                return match req.op {
                    EditOp::Invalidate => {
                        let ts = now_ms();
                        self.store
                            .invalidate_episodic(bank, &id, ts, req.replacement_id.as_deref())
                            .await?;
                        self.cache.invalidate_bank(bank);
                        Ok(EditResult {
                            status: EditStatus::Invalidated,
                            id,
                            bank: Some(bank.clone()),
                            store_kind: Some(StoreKind::Episodic),
                            message: format!("Invalidated episodic memory in bank {bank}."),
                        })
                    }
                    EditOp::Update | EditOp::Forget => Ok(EditResult {
                        status: EditStatus::NotFound,
                        id,
                        bank: Some(bank.clone()),
                        store_kind: Some(StoreKind::Episodic),
                        message: format!(
                            "Episodic memory in bank {bank} (store: episodic) only supports invalidate, not {:?}.",
                            req.op
                        ),
                    }),
                };
            }

            if self.store.get_fact(bank, &id).await?.is_some() {
                return Ok(EditResult {
                    status: EditStatus::NotEditable,
                    id,
                    bank: Some(bank.clone()),
                    store_kind: Some(StoreKind::Fact),
                    message: format!(
                        "Fact rows in bank {bank} are read-only; edit or invalidate the source working memory instead."
                    ),
                });
            }
        }

        Ok(EditResult {
            status: EditStatus::NotFound,
            id: id.clone(),
            bank: None,
            store_kind: None,
            message: format!("Nemo memory {id} not found in scoped banks."),
        })
    }

    /// Reads an unclipped [`MemoryDocument`] for `memory://<id>` or
    /// `memory://<bank>/<store>/<id>`, restricted strictly to `allowed_banks`.
    pub async fn read_uri(
        &self,
        uri_or_id: &str,
        allowed_banks: &[String],
    ) -> Result<MemoryDocument, String> {
        let trimmed = uri_or_id.trim();
        let path = trimmed.strip_prefix("memory://").unwrap_or(trimmed).trim();
        if path.is_empty() {
            return Err("memory URI is empty".to_owned());
        }

        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        match parts.as_slice() {
            [bank, store_s, id] => {
                if !allowed_banks.iter().any(|b| b == bank) {
                    return Err(format!(
                        "Nemo memory {id} not found in the calling session's scoped bank"
                    ));
                }
                let kind = StoreKind::parse(store_s).ok_or_else(|| {
                    format!(
                        "unknown memory store {store_s:?} (expected working, episodic, or fact)"
                    )
                })?;
                self.fetch_document(bank, kind, id).await?.ok_or_else(|| {
                    format!("Nemo memory {id} not found in the calling session's scoped bank")
                })
            }
            [id] => {
                for bank in allowed_banks {
                    for kind in [StoreKind::Working, StoreKind::Episodic, StoreKind::Fact] {
                        if let Some(doc) = self.fetch_document(bank, kind, id).await? {
                            return Ok(doc);
                        }
                    }
                }
                Err(format!(
                    "Nemo memory {id} not found in the calling session's scoped bank"
                ))
            }
            _ => Err(format!(
                "invalid memory URI {trimmed:?} (expected memory://<id> or memory://<bank>/<store>/<id>)"
            )),
        }
    }

    async fn fetch_document(
        &self,
        bank: &str,
        kind: StoreKind,
        id: &str,
    ) -> Result<Option<MemoryDocument>, String> {
        match kind {
            StoreKind::Working => {
                Ok(self
                    .store
                    .get_working(bank, id)
                    .await?
                    .map(|w| MemoryDocument {
                        id: w.id,
                        bank: w.bank,
                        store_kind: StoreKind::Working,
                        content: w.content,
                        source: w.source,
                        channel: w.channel,
                        veracity: w.veracity,
                        importance: w.importance,
                        tier: None,
                        created_at: w.created_at,
                        updated_at: w.updated_at,
                        valid_until: w.valid_until,
                        superseded_by: w.superseded_by,
                        metadata: w.metadata,
                    }))
            }
            StoreKind::Episodic => {
                Ok(self
                    .store
                    .get_episodic(bank, id)
                    .await?
                    .map(|e| MemoryDocument {
                        id: e.id,
                        bank: e.bank,
                        store_kind: StoreKind::Episodic,
                        content: if e.summary.is_empty() {
                            e.content
                        } else {
                            format!("{}\n\n---\nSource details:\n{}", e.summary, e.content)
                        },
                        source: e.source,
                        channel: e.channel,
                        veracity: e.veracity,
                        importance: e.importance,
                        tier: Some(e.tier),
                        created_at: e.created_at,
                        updated_at: e.updated_at,
                        valid_until: e.valid_until,
                        superseded_by: e.superseded_by,
                        metadata: e.metadata,
                    }))
            }
            StoreKind::Fact => Ok(self
                .store
                .get_fact(bank, id)
                .await?
                .map(|f| MemoryDocument {
                    id: f.id,
                    bank: f.bank,
                    store_kind: StoreKind::Fact,
                    content: f.content,
                    source: format!("fact:{}", f.source_memory_id),
                    channel: f.category,
                    veracity: Veracity::Inferred,
                    importance: f.confidence,
                    tier: None,
                    created_at: f.created_at,
                    updated_at: f.created_at,
                    valid_until: None,
                    superseded_by: None,
                    metadata: serde_json::json!({
                        "source_memory_id": f.source_memory_id,
                        "subject": f.subject,
                        "predicate": f.predicate,
                        "object": f.object,
                    }),
                })),
        }
    }

    /// Runs consolidation (`sleep`) for a single bank.
    pub async fn sleep_bank(
        &self,
        ctx: &Ctx,
        bank: Option<&str>,
        force: bool,
        reference_now_ms: Option<i64>,
    ) -> Result<SleepReport, String> {
        self.flush_extractions().await;
        let bank = self.resolve_bank(bank);
        let report = consolidate_bank(
            ctx,
            &self.store,
            &self.cfg,
            &self.llm,
            self.embedder.as_ref(),
            bank,
            force,
            reference_now_ms,
        )
        .await?;
        self.cache.invalidate_bank(bank);
        Ok(report)
    }

    /// Runs consolidation across every bank currently stored in the database.
    pub async fn sleep_all_banks(
        &self,
        ctx: &Ctx,
        force: bool,
        reference_now_ms: Option<i64>,
    ) -> Result<Vec<SleepReport>, String> {
        self.flush_extractions().await;
        let banks = self.store.list_banks().await?;
        let mut reports = Vec::with_capacity(banks.len());
        for bank in banks {
            let r = consolidate_bank(
                ctx,
                &self.store,
                &self.cfg,
                &self.llm,
                self.embedder.as_ref(),
                &bank,
                force,
                reference_now_ms,
            )
            .await?;
            self.cache.invalidate_bank(&bank);
            reports.push(r);
        }
        Ok(reports)
    }

    pub async fn annotate(
        &self,
        bank: Option<&str>,
        memory_id: &str,
        key: &str,
        value: &str,
    ) -> Result<String, String> {
        let bank = self.resolve_bank(bank);
        let id = format!("ann_{}", Uuid::new_v4().simple());
        self.store
            .insert_annotation(&AnnotationRow {
                id: id.clone(),
                bank: bank.to_owned(),
                memory_id: memory_id.to_owned(),
                key: key.to_owned(),
                value: redact_memory_secrets(value),
                created_at: now_ms(),
            })
            .await?;
        Ok(id)
    }

    pub async fn scratchpad_read(
        &self,
        bank: Option<&str>,
        key: &str,
    ) -> Result<Option<ScratchpadEntry>, String> {
        self.store
            .scratchpad_read(self.resolve_bank(bank), key)
            .await
    }

    pub async fn scratchpad_write(
        &self,
        bank: Option<&str>,
        key: &str,
        value: &str,
    ) -> Result<(), String> {
        self.store
            .scratchpad_write(&ScratchpadEntry {
                bank: self.resolve_bank(bank).to_owned(),
                key: key.to_owned(),
                value: redact_memory_secrets(value),
                updated_at: now_ms(),
            })
            .await
    }

    pub async fn scratchpad_clear(
        &self,
        bank: Option<&str>,
        key: Option<&str>,
    ) -> Result<usize, String> {
        self.store
            .scratchpad_clear(self.resolve_bank(bank), key)
            .await
    }

    pub async fn stats(&self, bank: Option<&str>) -> Result<BankStats, String> {
        self.store
            .stats(self.resolve_bank(bank), &self.active_embedding_model())
            .await
    }

    pub async fn diagnose(&self) -> Result<DiagnoseReport, String> {
        let expected = (!self.cfg.no_embeddings).then(|| self.active_embedding_model());
        self.store.diagnose(expected.as_deref()).await
    }

    pub async fn clear_bank(&self, bank: Option<&str>) -> Result<(), String> {
        self.flush_extractions().await;
        let bank = self.resolve_bank(bank);
        self.store.clear_bank(bank).await?;
        self.cache.invalidate_bank(bank);
        Ok(())
    }

    pub async fn clear_cache(&self) {
        self.cache.clear_all();
    }

    /// Exports all working/episodic/scratchpad/annotation rows in `bank` as a portable snapshot.
    pub async fn export_snapshot(&self, bank: Option<&str>) -> Result<BankSnapshot, String> {
        self.flush_extractions().await;
        let bank = self.resolve_bank(bank);
        let working_memory = self.store.list_working(bank, true, None).await?;
        let episodic_memory = self.store.list_episodic(bank, true, None).await?;
        let annotations = self.store.list_annotations(bank).await?;
        Ok(BankSnapshot {
            version: 1,
            bank: bank.to_owned(),
            exported_at_ms: now_ms(),
            working_memory,
            episodic_memory,
            scratchpad: Vec::new(),
            annotations,
        })
    }

    /// Imports a [`BankSnapshot`] into `bank`, stamping `veracity = Veracity::Imported` and
    /// `consolidated_at` on imported working rows so TTL trim preserves them (OMP #4819).
    pub async fn import_snapshot(
        &self,
        bank: Option<&str>,
        snapshot: BankSnapshot,
        force: bool,
    ) -> Result<usize, String> {
        let target_bank = self.resolve_bank(bank);
        let ts = now_ms();
        let mut count = 0usize;

        for mut w in snapshot.working_memory {
            w.bank = target_bank.to_owned();
            w.veracity = Veracity::Imported;
            if w.consolidated_at.is_none() {
                w.consolidated_at = Some(ts);
            }
            if force {
                let _ = self
                    .store
                    .forget_working_cascade(target_bank, &w.id)
                    .await?;
            }
            self.store.insert_working(&w).await?;
            count += 1;
        }
        for mut ep in snapshot.episodic_memory {
            ep.bank = target_bank.to_owned();
            self.store.insert_episodic(&ep).await?;
            count += 1;
        }
        for mut sp in snapshot.scratchpad {
            sp.bank = target_bank.to_owned();
            self.store.scratchpad_write(&sp).await?;
        }
        for mut ann in snapshot.annotations {
            ann.bank = target_bank.to_owned();
            self.store.insert_annotation(&ann).await?;
        }

        self.cache.invalidate_bank(target_bank);
        Ok(count)
    }
}
