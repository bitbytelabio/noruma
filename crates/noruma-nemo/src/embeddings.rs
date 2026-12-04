//! Embedding providers (`Embedder` trait, OpenAI-compatible HTTP with `query_prefix` and
//! `input_type`, deterministic SHA-256 BoW fallback, optional local ONNX `fastembed`),
//! process-wide provider-keyed query cache, and NaN/zero-pad-safe cosine similarity.

use std::num::NonZeroUsize;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use lru::LruCache;
use noruma_llm::context::{BoxFuture, Ctx};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::config::NemoConfig;
use crate::lexical::tokenize;

const QUERY_CACHE_CAP: usize = 512;
const BOW_DIMS: usize = 256;

/// Whether the text being embedded is a recall query or a stored passage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmbedInputKind {
    Query,
    Passage,
}

/// Pluggable dense vector embedding provider.
pub trait Embedder: Send + Sync {
    /// Stable provider identity included in query cache keys to prevent cross-instance collisions.
    fn provider_id(&self) -> String;

    /// Resolved model identifier stored alongside vectors in `nemo_memory_embeddings.model`.
    fn model_name(&self) -> &str;

    /// Embeds a batch of texts as `Query` or `Passage` vectors.
    fn embed_batch<'a>(
        &'a self,
        ctx: &'a Ctx,
        texts: &'a [String],
        kind: EmbedInputKind,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>>;
}

type QueryEmbedCacheKey = (String, String, String);
type QueryEmbedCache = Mutex<LruCache<QueryEmbedCacheKey, Vec<f32>>>;

/// Process-wide query embedding cache keyed by `(provider_id, model, query)`.
static QUERY_EMBED_CACHE: LazyLock<QueryEmbedCache> = LazyLock::new(|| {
    Mutex::new(LruCache::new(
        NonZeroUsize::new(QUERY_CACHE_CAP).expect("non-zero cache capacity"),
    ))
});

/// Embeds a single recall query through `embedder`, consulting the process-wide provider-keyed
/// query cache.
pub async fn embed_query_cached(
    ctx: &Ctx,
    embedder: &dyn Embedder,
    query: &str,
) -> Result<Vec<f32>, String> {
    let key = (
        embedder.provider_id(),
        embedder.model_name().to_owned(),
        query.to_owned(),
    );
    if let Ok(mut cache) = QUERY_EMBED_CACHE.lock()
        && let Some(hit) = cache.get(&key)
    {
        return Ok(hit.clone());
    }
    let inputs = vec![query.to_owned()];
    let mut vecs = embedder
        .embed_batch(ctx, &inputs, EmbedInputKind::Query)
        .await?;
    let vec = vecs
        .pop()
        .ok_or_else(|| "embedder returned empty batch for query".to_owned())?;
    if let Ok(mut cache) = QUERY_EMBED_CACHE.lock() {
        cache.put(key, vec.clone());
    }
    Ok(vec)
}

/// Computes cosine similarity consistently handling mismatched vector lengths as zero-padded and
/// ignoring non-finite values (`NaN`/`Inf`), matching OMP v15.7.3.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len().max(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for i in 0..len {
        let va = a.get(i).copied().filter(|x| x.is_finite()).unwrap_or(0.0) as f64;
        let vb = b.get(i).copied().filter(|x| x.is_finite()).unwrap_or(0.0) as f64;
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
    }
    if norm_a <= 0.0 || norm_b <= 0.0 {
        return 0.0;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
}

/// Deterministic SHA-256 hashed bag-of-words embedder (256-dim, L2-normalized) used as a pure-Rust
/// fallback for SHMR clustering when no dense provider is configured or an embedding call fails.
#[derive(Clone, Debug, Default)]
pub struct HashedBowEmbedder;

impl HashedBowEmbedder {
    pub fn embed_text(text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; BOW_DIMS];
        let tokens = tokenize(text);
        if tokens.is_empty() {
            return vec;
        }
        for tok in tokens {
            let digest = Sha256::digest(tok.as_bytes());
            let idx = (u16::from_le_bytes([digest[0], digest[1]]) as usize) % BOW_DIMS;
            let sign = if digest[2] & 1 == 0 { 1.0f32 } else { -1.0f32 };
            vec[idx] += sign;
        }
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        vec
    }
}

impl Embedder for HashedBowEmbedder {
    fn provider_id(&self) -> String {
        "builtin:hashed-bow-256".to_owned()
    }

    fn model_name(&self) -> &str {
        "hashed-bow-256"
    }

    fn embed_batch<'a>(
        &'a self,
        _ctx: &'a Ctx,
        texts: &'a [String],
        _kind: EmbedInputKind,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>> {
        let out: Vec<Vec<f32>> = texts.iter().map(|t| Self::embed_text(t)).collect();
        Box::pin(async move { Ok(out) })
    }
}

/// OpenAI-compatible HTTP embeddings client supporting `query_prefix` (Qwen3/E5) and `input_type`
/// (`"query"` / `"passage"`, NVIDIA NIM / NeMo Retriever).
#[derive(Clone)]
pub struct HttpEmbedder {
    client: Client,
    api_url: String,
    api_key: Option<String>,
    model: String,
    query_prefix: Option<String>,
    send_input_type: bool,
}

#[derive(Serialize)]
struct OpenAiEmbedReq<'a> {
    model: &'a str,
    input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_type: Option<&'static str>,
}

#[derive(Deserialize)]
struct OpenAiEmbedResp {
    data: Vec<OpenAiEmbedDatum>,
}

#[derive(Deserialize)]
struct OpenAiEmbedDatum {
    #[serde(default)]
    index: usize,
    embedding: Vec<f32>,
}

impl HttpEmbedder {
    pub fn new(
        api_url: impl Into<String>,
        api_key: Option<String>,
        model: impl Into<String>,
        query_prefix: Option<String>,
        send_input_type: bool,
    ) -> Self {
        let raw_url = api_url.into();
        let trimmed = raw_url.trim_end_matches('/');
        let endpoint = if trimmed.ends_with("/embeddings") {
            trimmed.to_owned()
        } else {
            format!("{trimmed}/embeddings")
        };
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
            api_url: endpoint,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            model: model.into(),
            query_prefix: query_prefix.filter(|p| !p.is_empty()),
            send_input_type,
        }
    }
}

impl Embedder for HttpEmbedder {
    fn provider_id(&self) -> String {
        format!(
            "http:{}|prefix={}|it={}",
            self.api_url,
            self.query_prefix.as_deref().unwrap_or(""),
            self.send_input_type
        )
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn embed_batch<'a>(
        &'a self,
        ctx: &'a Ctx,
        texts: &'a [String],
        kind: EmbedInputKind,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>> {
        let inputs: Vec<String> = texts
            .iter()
            .map(|t| match (kind, &self.query_prefix) {
                (EmbedInputKind::Query, Some(prefix)) => format!("{prefix}{t}"),
                _ => t.clone(),
            })
            .collect();
        let input_type = self.send_input_type.then_some(match kind {
            EmbedInputKind::Query => "query",
            EmbedInputKind::Passage => "passage",
        });
        Box::pin(async move {
            if inputs.is_empty() {
                return Ok(Vec::new());
            }
            if let Some(err) = ctx.err() {
                return Err(format!("http embeddings cancelled: {err}"));
            }
            let body = OpenAiEmbedReq {
                model: &self.model,
                input: inputs,
                input_type,
            };
            let mut req = self.client.post(&self.api_url).json(&body);
            if let Some(key) = &self.api_key {
                req = req.bearer_auth(key);
            }
            let resp = tokio::select! {
                biased;
                () = ctx.done() => {
                    let msg = ctx.err().map_or_else(|| "context canceled".to_owned(), |e| e.to_string());
                    return Err(format!("http embeddings cancelled: {msg}"));
                }
                res = req.send() => res.map_err(|e| format!("http embeddings request failed: {e}"))?,
            };
            let status = resp.status();
            if !status.is_success() {
                let msg = tokio::select! {
                    biased;
                    () = ctx.done() => String::new(),
                    res = resp.text() => res.unwrap_or_default(),
                };
                return Err(format!("http embeddings returned {status}: {msg}"));
            }
            let mut parsed: OpenAiEmbedResp = tokio::select! {
                biased;
                () = ctx.done() => {
                    let msg = ctx.err().map_or_else(|| "context canceled".to_owned(), |e| e.to_string());
                    return Err(format!("http embeddings cancelled: {msg}"));
                }
                res = resp.json() => res.map_err(|e| format!("decode http embeddings response: {e}"))?,
            };
            parsed.data.sort_by_key(|d| d.index);
            Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
        })
    }
}

/// Local ONNX embedding provider powered by `fastembed` (`local-embeddings` feature).
#[cfg(feature = "local-embeddings")]
pub struct FastembedEmbedder {
    model_name: String,
    cache_dir: std::path::PathBuf,
    query_prefix: Option<String>,
    passage_prefix: Option<String>,
    inner: Arc<Mutex<Option<fastembed::TextEmbedding>>>,
}

#[cfg(feature = "local-embeddings")]
impl FastembedEmbedder {
    pub fn new(
        model_name: impl Into<String>,
        cache_dir: std::path::PathBuf,
        query_prefix: Option<String>,
    ) -> Result<Self, String> {
        let name = model_name.into();
        let _ = resolve_fastembed_model(&name)?;
        let is_e5 = name.to_ascii_lowercase().contains("e5");
        let q_prefix = query_prefix.or_else(|| is_e5.then(|| "query: ".to_owned()));
        let p_prefix = is_e5.then(|| "passage: ".to_owned());
        Ok(Self {
            model_name: name,
            cache_dir,
            query_prefix: q_prefix,
            passage_prefix: p_prefix,
            inner: Arc::new(Mutex::new(None)),
        })
    }
}

#[cfg(feature = "local-embeddings")]
fn resolve_fastembed_model(name: &str) -> Result<fastembed::EmbeddingModel, String> {
    use fastembed::EmbeddingModel;
    match name.trim().to_ascii_lowercase().as_str() {
        "baai/bge-base-en-v1.5" | "fast-bge-base-en-v1.5" | "bge-base-en-v1.5" | "en" => {
            Ok(EmbeddingModel::BGEBaseENV15)
        }
        "baai/bge-base-en-v1.5-q" | "bge-base-en-v1.5-q" => Ok(EmbeddingModel::BGEBaseENV15Q),
        "baai/bge-small-en-v1.5" | "fast-bge-small-en-v1.5" | "bge-small-en-v1.5" => {
            Ok(EmbeddingModel::BGESmallENV15)
        }
        "baai/bge-small-en-v1.5-q" | "bge-small-en-v1.5-q" => Ok(EmbeddingModel::BGESmallENV15Q),
        "intfloat/multilingual-e5-large"
        | "fast-multilingual-e5-large"
        | "multilingual-e5-large"
        | "multilingual" => Ok(EmbeddingModel::MultilingualE5Large),
        "sentence-transformers/all-minilm-l6-v2" | "fast-all-minilm-l6-v2" | "all-minilm-l6-v2" => {
            Ok(EmbeddingModel::AllMiniLML6V2)
        }
        other => Err(format!("unsupported local fastembed model {other:?}")),
    }
}

#[cfg(feature = "local-embeddings")]
impl Embedder for FastembedEmbedder {
    fn provider_id(&self) -> String {
        format!(
            "fastembed:{}|cache={}",
            self.model_name,
            self.cache_dir.display()
        )
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn embed_batch<'a>(
        &'a self,
        _ctx: &'a Ctx,
        texts: &'a [String],
        kind: EmbedInputKind,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>> {
        let prepared: Vec<String> = texts
            .iter()
            .map(|t| match kind {
                EmbedInputKind::Query => match &self.query_prefix {
                    Some(p) => format!("{p}{t}"),
                    None => t.clone(),
                },
                EmbedInputKind::Passage => match &self.passage_prefix {
                    Some(p) => format!("{p}{t}"),
                    None => t.clone(),
                },
            })
            .collect();
        let inner = Arc::clone(&self.inner);
        let model_name = self.model_name.clone();
        let cache_dir = self.cache_dir.clone();
        Box::pin(async move {
            if prepared.is_empty() {
                return Ok(Vec::new());
            }
            tokio::task::spawn_blocking(move || {
                let mut guard = inner
                    .lock()
                    .map_err(|_| "fastembed mutex poisoned".to_owned())?;
                if guard.is_none() {
                    let model = resolve_fastembed_model(&model_name)?;
                    let opts = fastembed::InitOptions::new(model)
                        .with_cache_dir(cache_dir)
                        .with_show_download_progress(false);
                    let te = fastembed::TextEmbedding::try_new(opts)
                        .map_err(|e| format!("init fastembed {model_name}: {e}"))?;
                    *guard = Some(te);
                }
                guard
                    .as_mut()
                    .expect("initialized above")
                    .embed(prepared, None)
                    .map_err(|e| format!("fastembed embed: {e}"))
            })
            .await
            .map_err(|e| format!("fastembed task join: {e}"))?
        })
    }
}

/// Builds the default [`Embedder`] from [`NemoConfig`] (returns `None` when `no_embeddings` is
/// set or neither remote HTTP URL nor local ONNX feature is available).
pub fn default_embedder_from_config(cfg: &NemoConfig) -> Result<Option<Arc<dyn Embedder>>, String> {
    if cfg.no_embeddings {
        return Ok(None);
    }
    let model = cfg.resolved_embedding_model();
    let query_prefix = cfg.resolved_embedding_query_prefix();
    let api_url = cfg.embedding_api_url.clone().or_else(|| {
        cfg.read_env
            .then(|| {
                crate::config::env_opt("NEMO_EMBEDDING_API_URL", Some("MNEMOPI_EMBEDDING_API_URL"))
            })
            .flatten()
    });
    if let Some(url) = api_url {
        let api_key = cfg.embedding_api_key.clone().or_else(|| {
            cfg.read_env
                .then(|| {
                    crate::config::env_opt(
                        "NEMO_EMBEDDING_API_KEY",
                        Some("MNEMOPI_EMBEDDING_API_KEY"),
                    )
                })
                .flatten()
        });
        return Ok(Some(Arc::new(HttpEmbedder::new(
            url,
            api_key,
            model,
            query_prefix,
            cfg.embedding_input_type,
        ))));
    }
    #[cfg(feature = "local-embeddings")]
    {
        let cache_dir = cfg.resolved_fastembed_cache_dir();
        if let Ok(fe) = FastembedEmbedder::new(model, cache_dir, query_prefix) {
            return Ok(Some(Arc::new(fe)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_handles_mismatched_lengths_and_non_finite() {
        let a = vec![1.0f32, 0.0, f32::NAN];
        let b = vec![1.0f32, 0.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);

        let c = vec![f32::INFINITY, 2.0];
        let d = vec![0.0, 2.0];
        assert!((cosine_similarity(&c, &d) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bow_fallback_is_deterministic_and_semantic_overlap_scores_higher() {
        let v1 = HashedBowEmbedder::embed_text("rust sqlite wal mode");
        let v2 = HashedBowEmbedder::embed_text("rust sqlite wal configuration");
        let v3 = HashedBowEmbedder::embed_text("banana recipe dessert");
        assert!(cosine_similarity(&v1, &v2) > cosine_similarity(&v1, &v3));
    }
}
