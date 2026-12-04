//! High-level ergonomic [`Nemo`] facade wrapping [`BeamMemory`].

use std::sync::Arc;

use noruma_llm::context::Ctx;
use noruma_llm::provider::Provider;

use crate::beam::BeamMemory;
use crate::config::NemoConfig;
use crate::embeddings::Embedder;
use crate::error::Result;
use crate::extraction::LlmCallback;
use crate::store::NemoStore;
use crate::types::{
    BankSnapshot, BankStats, DiagnoseReport, EditRequest, EditResult, MemoryDocument, RecallHit,
    RecallOptions, RememberOptions, ScratchpadEntry, SleepReport,
};

/// High-level facade for Nemo long-term memory workflows.
#[derive(Clone)]
pub struct Nemo {
    beam: Arc<BeamMemory>,
}

impl Nemo {
    /// Opens a `Nemo` instance from `cfg`.
    pub async fn open(cfg: NemoConfig) -> Result<Self> {
        Self::open_with(cfg, None, None, None).await
    }

    /// Opens a `Nemo` instance with custom embedder, host `Provider`, and/or LLM callback.
    pub async fn open_with(
        cfg: NemoConfig,
        embedder: Option<Arc<dyn Embedder>>,
        provider: Option<Arc<dyn Provider>>,
        llm_cb: Option<LlmCallback>,
    ) -> Result<Self> {
        let beam = BeamMemory::open(cfg, embedder, provider, llm_cb).await?;
        Ok(Self {
            beam: Arc::new(beam),
        })
    }

    /// Builds a `Nemo` facade over an existing [`NemoStore`] (e.g. a host-owned `PgPool`).
    pub fn from_store(
        store: NemoStore,
        cfg: NemoConfig,
        embedder: Option<Arc<dyn Embedder>>,
        provider: Option<Arc<dyn Provider>>,
        llm_cb: Option<LlmCallback>,
    ) -> Result<Self> {
        let beam = BeamMemory::from_store(store, cfg, embedder, provider, llm_cb)?;
        Ok(Self {
            beam: Arc::new(beam),
        })
    }

    #[must_use]
    pub fn beam(&self) -> &Arc<BeamMemory> {
        &self.beam
    }

    pub async fn remember(
        &self,
        ctx: &Ctx,
        content: &str,
        opts: RememberOptions,
    ) -> Result<String> {
        self.beam.remember(ctx, content, opts).await
    }

    pub async fn recall(
        &self,
        ctx: &Ctx,
        query: &str,
        opts: RecallOptions,
    ) -> Result<Vec<RecallHit>> {
        self.beam.recall(ctx, query, opts).await
    }

    pub async fn recall_enhanced(
        &self,
        ctx: &Ctx,
        query: &str,
        opts: RecallOptions,
    ) -> Result<Vec<RecallHit>> {
        self.beam.recall_enhanced(ctx, query, opts).await
    }

    pub async fn edit(
        &self,
        ctx: &Ctx,
        bank: Option<&str>,
        req: EditRequest,
    ) -> Result<EditResult> {
        let target = bank.unwrap_or(&self.beam.config().bank).to_owned();
        self.beam.edit_in_banks(ctx, &[target], req).await
    }

    pub async fn read_uri(
        &self,
        uri_or_id: &str,
        allowed_banks: &[String],
    ) -> Result<MemoryDocument> {
        self.beam.read_uri(uri_or_id, allowed_banks).await
    }

    pub async fn sleep(&self, ctx: &Ctx, bank: Option<&str>, force: bool) -> Result<SleepReport> {
        self.beam.sleep_bank(ctx, bank, force, None).await
    }

    pub async fn sleep_all(&self, ctx: &Ctx, force: bool) -> Result<Vec<SleepReport>> {
        self.beam.sleep_all_banks(ctx, force, None).await
    }

    pub async fn reconcile_embeddings(&self, ctx: &Ctx, bank: Option<&str>) -> Result<usize> {
        self.beam.reconcile_embedding_model(ctx, bank).await
    }

    pub async fn stats(&self, bank: Option<&str>) -> Result<BankStats> {
        self.beam.stats(bank).await
    }

    pub async fn diagnose(&self) -> Result<DiagnoseReport> {
        self.beam.diagnose().await
    }

    pub async fn clear(&self, bank: Option<&str>) -> Result<()> {
        self.beam.clear_bank(bank).await
    }

    pub async fn flush_extractions(&self) {
        self.beam.flush_extractions().await;
    }

    pub async fn scratchpad_read(
        &self,
        bank: Option<&str>,
        key: &str,
    ) -> Result<Option<ScratchpadEntry>> {
        self.beam.scratchpad_read(bank, key).await
    }

    pub async fn scratchpad_write(&self, bank: Option<&str>, key: &str, value: &str) -> Result<()> {
        self.beam.scratchpad_write(bank, key, value).await
    }

    pub async fn scratchpad_clear(&self, bank: Option<&str>, key: Option<&str>) -> Result<usize> {
        self.beam.scratchpad_clear(bank, key).await
    }

    pub async fn export_snapshot(&self, bank: Option<&str>) -> Result<BankSnapshot> {
        self.beam.export_snapshot(bank).await
    }

    pub async fn import_snapshot(
        &self,
        bank: Option<&str>,
        snapshot: BankSnapshot,
        force: bool,
    ) -> Result<usize> {
        self.beam.import_snapshot(bank, snapshot, force).await
    }
}
