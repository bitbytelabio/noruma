//! Shared fixtures for in-crate unit tests (hermetic in-memory SQLite, mock embedder, mock LLM).

use std::sync::{Arc, Mutex};

use noruma_llm::context::{BoxFuture, Ctx};

use crate::config::{DatabaseConfig, LlmMode, NemoConfig, Scoping};
use crate::embeddings::{EmbedInputKind, Embedder};
use crate::error::{NemoError, Result};
use crate::extraction::LlmCallback;
use crate::nemo::Nemo;
use crate::store::NemoStore;
use crate::types::{EpisodicMemoryRow, Veracity, WorkingMemoryRow};

/// Hermetic config: in-memory SQLite, no env, no LLM, no embeddings, global scoping.
pub(crate) fn mem_cfg() -> NemoConfig {
    NemoConfig {
        database: DatabaseConfig::sqlite_memory(),
        bank: "default".into(),
        scoping: Scoping::Global,
        llm_mode: LlmMode::None,
        no_embeddings: true,
        read_env: false,
        ..NemoConfig::default()
    }
}

pub(crate) async fn mem_nemo(cfg: NemoConfig) -> Nemo {
    Nemo::open(cfg).await.expect("open in-memory nemo")
}

pub(crate) async fn mem_store() -> NemoStore {
    mem_nemo(mem_cfg()).await.beam().store().clone()
}

pub(crate) fn wm(id: &str, bank: &str, content: &str, created_at: i64) -> WorkingMemoryRow {
    WorkingMemoryRow {
        id: id.to_owned(),
        bank: bank.to_owned(),
        content: content.to_owned(),
        source: "test".to_owned(),
        channel: "default".to_owned(),
        memory_type: "note".to_owned(),
        importance: 0.5,
        veracity: Veracity::Stated,
        metadata: serde_json::json!({}),
        created_at,
        updated_at: created_at,
        ..WorkingMemoryRow::default()
    }
}

pub(crate) fn ep(
    id: &str,
    bank: &str,
    content: &str,
    tier: i32,
    created_at: i64,
) -> EpisodicMemoryRow {
    EpisodicMemoryRow {
        id: id.to_owned(),
        bank: bank.to_owned(),
        content: content.to_owned(),
        source: "test".to_owned(),
        channel: "default".to_owned(),
        tier,
        importance: 0.5,
        veracity: Veracity::Stated,
        metadata: serde_json::json!({}),
        created_at,
        updated_at: created_at,
        ..EpisodicMemoryRow::default()
    }
}

/// Scripted reply mode for [`MockEmbedder`].
#[derive(Clone, Copy)]
pub(crate) enum EmbedMode {
    /// One `[text.len()]` vector per input.
    Len,
    /// Always returns a single vector regardless of input count.
    WrongLength,
    /// Always errors.
    Fail,
}

/// Embedder recording every batch it receives.
pub(crate) struct MockEmbedder {
    pub mode: EmbedMode,
    pub batches: Mutex<Vec<Vec<String>>>,
}

impl MockEmbedder {
    pub(crate) fn new(mode: EmbedMode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            batches: Mutex::new(Vec::new()),
        })
    }
}

impl Embedder for MockEmbedder {
    fn provider_id(&self) -> String {
        "mock:test".to_owned()
    }

    fn model_name(&self) -> &str {
        "mock-model"
    }

    fn embed_batch<'a>(
        &'a self,
        _ctx: &'a Ctx,
        texts: &'a [String],
        _kind: EmbedInputKind,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>>> {
        self.batches.lock().unwrap().push(texts.to_vec());
        let out = match self.mode {
            EmbedMode::Len => Ok(texts.iter().map(|t| vec![t.len() as f32]).collect()),
            EmbedMode::WrongLength => Ok(vec![vec![1.0]]),
            EmbedMode::Fail => Err(NemoError::message("embed failed")),
        };
        Box::pin(async move { out })
    }
}

fn as_callback<F>(f: F) -> F
where
    F: for<'a> Fn(&'a Ctx, String, u32, f64) -> BoxFuture<'a, Result<String>>
        + Send
        + Sync
        + 'static,
{
    f
}

/// Builds an [`LlmCallback`] answering every prompt with `reply(prompt)`.
pub(crate) fn llm_cb(
    reply: impl Fn(&str) -> Result<String> + Send + Sync + 'static,
) -> LlmCallback {
    Arc::new(as_callback(move |_ctx, prompt, _max, _temp| {
        let out = reply(&prompt);
        Box::pin(async move { out })
    }))
}

/// Builds an [`LlmCallback`] that records prompts and answers with a fixed reply.
pub(crate) fn capturing_cb(reply: Result<String>) -> (LlmCallback, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let reply_str = reply.map_err(|e| e.to_string());
    let cb = llm_cb(move |p| {
        sink.lock().unwrap().push(p.to_owned());
        reply_str.clone().map_err(NemoError::message)
    });
    (cb, seen)
}
