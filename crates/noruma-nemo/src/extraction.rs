//! Structured fact, preference, instruction, timeline, and KG extraction plus optional
//! recall-relevance judging (LLM-backed with deterministic heuristic fallback).

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::provider::Provider;
use noruma_llm::types::{CompletionRequest, user_text};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::{LlmMode, NemoConfig};
use crate::lexical::{extract_entities, is_stopword};
use crate::types::{
    ExtractedBundle, FactRow, InstructionRow, KgRow, PreferenceRow, TimelineRow, TripleRow,
};

const DEFAULT_EXTRACTION_PROMPT: &str = r#"Extract durable structured knowledge from the text below into strict JSON with keys:
{
  "facts": [{"subject": "", "predicate": "", "object": "", "content": "", "category": "fact", "confidence": 0.8}],
  "triples": [{"subject": "", "predicate": "", "object": "", "confidence": 0.8}],
  "preferences": [{"key": "", "value": "", "confidence": 0.8}],
  "instructions": [{"rule": "", "scope": "project", "confidence": 0.8}],
  "timelines": [{"event_time": "", "description": ""}],
  "kg": [{"entity": "", "entity_type": "entity", "relation": "related_to", "target": ""}],
  "entities": [""],
  "locations": [""],
  "time_scope": ""
}
Preserve each category in its own array; return empty arrays when absent. Output ONLY JSON.
Language: {lang}
Text:
{text}"#;

static DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:20\d{2}-\d{2}-\d{2}|20\d{2}-\d{2}|20\d{2})\b").expect("date regex")
});

static PREF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:prefer|prefers|always use|likes? to use|favorite|ưu tiên|thích dùng)\s+([^.;\n]{3,120})")
        .expect("preference regex")
});

static INST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:always|never|must|do not|don't|luôn|không bao giờ|phải)\s+([^.;\n]{4,160})",
    )
    .expect("instruction regex")
});

/// Optional custom async text-generation callback (`prompt, max_tokens, temperature -> text`).
pub type LlmCallback = Arc<
    dyn for<'a> Fn(&'a Ctx, String, i64, f64) -> BoxFuture<'a, Result<String, String>>
        + Send
        + Sync,
>;

/// Unified text-generation invoker for extraction, consolidation, and relevance judging.
#[derive(Clone, Default)]
pub struct LlmClient {
    mode: LlmMode,
    provider: Option<Arc<dyn Provider>>,
    callback: Option<LlmCallback>,
    remote_base_url: Option<String>,
    remote_api_key: Option<String>,
    remote_model: Option<String>,
    http: Client,
}

impl LlmClient {
    pub fn from_config(
        cfg: &NemoConfig,
        provider: Option<Arc<dyn Provider>>,
        callback: Option<LlmCallback>,
    ) -> Self {
        Self {
            mode: cfg.llm_mode,
            provider,
            callback,
            remote_base_url: cfg.llm_base_url.clone(),
            remote_api_key: cfg.llm_api_key.clone(),
            remote_model: cfg.llm_model.clone(),
            http: Client::new(),
        }
    }

    pub fn is_available(&self) -> bool {
        match self.mode {
            LlmMode::None => false,
            LlmMode::Host => self.callback.is_some() || self.provider.is_some(),
            LlmMode::Remote => self.remote_base_url.is_some() && self.remote_model.is_some(),
        }
    }

    pub async fn complete(
        &self,
        ctx: &Ctx,
        prompt: String,
        max_tokens: i64,
        temperature: f64,
    ) -> Result<String, String> {
        match self.mode {
            LlmMode::None => Err("nemo llm_mode is none".to_owned()),
            LlmMode::Host => {
                if let Some(cb) = &self.callback {
                    return cb(ctx, prompt, max_tokens, temperature).await;
                }
                let Some(provider) = &self.provider else {
                    return Err("no host LLM provider configured".to_owned());
                };
                let req = CompletionRequest {
                    messages: vec![user_text(prompt)],
                    max_tokens,
                    temperature: Some(temperature),
                    ..CompletionRequest::default()
                };
                let resp = provider
                    .complete(ctx, req)
                    .await
                    .map_err(|e| format!("host llm complete: {e}"))?;
                Ok(resp.message.text())
            }
            LlmMode::Remote => self.call_remote(prompt, max_tokens, temperature).await,
        }
    }

    async fn call_remote(
        &self,
        prompt: String,
        max_tokens: i64,
        temperature: f64,
    ) -> Result<String, String> {
        let base = self
            .remote_base_url
            .as_deref()
            .ok_or_else(|| "remote llm requires llm_base_url".to_owned())?;
        let model = self
            .remote_model
            .as_deref()
            .ok_or_else(|| "remote llm requires llm_model".to_owned())?;
        let trimmed = base.trim_end_matches('/');
        let endpoint = if trimmed.ends_with("/chat/completions") {
            trimmed.to_owned()
        } else {
            format!("{trimmed}/chat/completions")
        };

        #[derive(Serialize)]
        struct Req<'a> {
            model: &'a str,
            messages: Vec<Msg>,
            max_tokens: i64,
            temperature: f64,
        }
        #[derive(Serialize)]
        struct Msg {
            role: &'static str,
            content: String,
        }
        #[derive(Deserialize)]
        struct Resp {
            choices: Vec<Choice>,
        }
        #[derive(Deserialize)]
        struct Choice {
            message: ChoiceMsg,
        }
        #[derive(Deserialize)]
        struct ChoiceMsg {
            content: Option<String>,
        }

        let mut req = self.http.post(&endpoint).json(&Req {
            model,
            messages: vec![Msg {
                role: "user",
                content: prompt,
            }],
            max_tokens,
            temperature,
        });
        if let Some(key) = &self.remote_api_key
            && !key.trim().is_empty()
        {
            req = req.bearer_auth(key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("remote llm request: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            return Err(format!("remote llm returned {status}: {txt}"));
        }
        let parsed: Resp = resp
            .json()
            .await
            .map_err(|e| format!("decode remote llm response: {e}"))?;
        Ok(parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default())
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawExtraction {
    facts: Vec<RawFact>,
    triples: Vec<RawTriple>,
    preferences: Vec<RawPref>,
    instructions: Vec<RawInst>,
    timelines: Vec<RawTimeline>,
    kg: Vec<RawKg>,
    entities: Vec<String>,
    locations: Vec<String>,
    time_scope: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawFact {
    subject: String,
    predicate: String,
    object: String,
    content: String,
    category: String,
    confidence: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawTriple {
    subject: String,
    predicate: String,
    object: String,
    confidence: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawPref {
    key: String,
    value: String,
    confidence: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawInst {
    rule: String,
    scope: String,
    confidence: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawTimeline {
    event_time: String,
    description: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawKg {
    entity: String,
    entity_type: String,
    relation: String,
    target: String,
}

/// Extracts structured knowledge from `content`, preferring `llm` when available and falling back
/// deterministically to [`extract_heuristic`].
pub async fn extract_structured(
    ctx: &Ctx,
    llm: &LlmClient,
    custom_prompt: Option<&str>,
    bank: &str,
    source_memory_id: &str,
    content: &str,
    now_ms: i64,
) -> ExtractedBundle {
    if llm.is_available() {
        let template = custom_prompt.unwrap_or(DEFAULT_EXTRACTION_PROMPT);
        let prompt = template
            .replace("{text}", content)
            .replace("{lang}", "auto");
        if let Ok(raw) = llm.complete(ctx, prompt, 1024, 0.0).await
            && let Some(bundle) = parse_llm_extraction(&raw, bank, source_memory_id, now_ms)
        {
            return bundle;
        }
    }
    extract_heuristic(bank, source_memory_id, content, now_ms)
}

fn parse_llm_extraction(
    raw: &str,
    bank: &str,
    source_memory_id: &str,
    now_ms: i64,
) -> Option<ExtractedBundle> {
    let trimmed = raw.trim();
    let json_slice = extract_json_object(trimmed)?;
    let parsed: RawExtraction = serde_json::from_str(json_slice).ok()?;
    let mut bundle = ExtractedBundle {
        time_scope: parsed.time_scope.trim().to_owned(),
        ..ExtractedBundle::default()
    };

    for f in parsed.facts {
        let body = if f.content.trim().is_empty() {
            format!("{} {} {}", f.subject, f.predicate, f.object)
                .trim()
                .to_owned()
        } else {
            f.content.trim().to_owned()
        };
        if body.is_empty() {
            continue;
        }
        bundle.facts.push(FactRow {
            id: format!("fact_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            subject: f.subject.trim().to_owned(),
            predicate: f.predicate.trim().to_owned(),
            object: f.object.trim().to_owned(),
            content: body,
            category: if f.category.trim().is_empty() {
                "fact".to_owned()
            } else {
                f.category.trim().to_owned()
            },
            confidence: f.confidence.unwrap_or(0.8).clamp(0.0, 1.0),
            created_at: now_ms,
        });
    }
    for t in parsed.triples {
        if t.subject.trim().is_empty() || t.object.trim().is_empty() {
            continue;
        }
        bundle.triples.push(TripleRow {
            id: format!("trp_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            subject: t.subject.trim().to_owned(),
            predicate: t.predicate.trim().to_owned(),
            object: t.object.trim().to_owned(),
            confidence: t.confidence.unwrap_or(0.75).clamp(0.0, 1.0),
            created_at: now_ms,
        });
    }
    for p in parsed.preferences {
        if p.key.trim().is_empty() || p.value.trim().is_empty() {
            continue;
        }
        bundle.preferences.push(PreferenceRow {
            id: format!("pref_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            key: p.key.trim().to_owned(),
            value: p.value.trim().to_owned(),
            confidence: p.confidence.unwrap_or(0.8).clamp(0.0, 1.0),
            created_at: now_ms,
        });
    }
    for inst in parsed.instructions {
        if inst.rule.trim().is_empty() {
            continue;
        }
        bundle.instructions.push(InstructionRow {
            id: format!("inst_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            rule: inst.rule.trim().to_owned(),
            scope: if inst.scope.trim().is_empty() {
                "project".to_owned()
            } else {
                inst.scope.trim().to_owned()
            },
            confidence: inst.confidence.unwrap_or(0.8).clamp(0.0, 1.0),
            created_at: now_ms,
        });
    }
    for tl in parsed.timelines {
        if tl.description.trim().is_empty() {
            continue;
        }
        bundle.timelines.push(TimelineRow {
            id: format!("tl_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            event_time: tl.event_time.trim().to_owned(),
            description: tl.description.trim().to_owned(),
            created_at: now_ms,
        });
    }
    for k in parsed.kg {
        if k.entity.trim().is_empty() {
            continue;
        }
        bundle.kg.push(KgRow {
            id: format!("kg_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            entity: k.entity.trim().to_owned(),
            entity_type: if k.entity_type.trim().is_empty() {
                "entity".to_owned()
            } else {
                k.entity_type.trim().to_owned()
            },
            relation: if k.relation.trim().is_empty() {
                "related_to".to_owned()
            } else {
                k.relation.trim().to_owned()
            },
            target: k.target.trim().to_owned(),
            created_at: now_ms,
        });
    }
    bundle.entities = parsed
        .entities
        .into_iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && !is_stopword(s))
        .collect();
    bundle.locations = parsed
        .locations
        .into_iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    Some(bundle)
}

fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    (end >= start).then_some(&s[start..=end])
}

/// Deterministic heuristic extraction (zero LLM dependency) that populates facts, preferences,
/// instructions, timelines, triples/KG, and Unicode-aware entities.
pub fn extract_heuristic(
    bank: &str,
    source_memory_id: &str,
    content: &str,
    now_ms: i64,
) -> ExtractedBundle {
    let mut bundle = ExtractedBundle::default();
    let entities = extract_entities(content);
    bundle.entities = entities.clone();

    let sentences: Vec<&str> = content
        .split(['\n', '.', ';'])
        .map(str::trim)
        .filter(|s| s.chars().count() >= 12)
        .take(8)
        .collect();

    for sent in &sentences {
        let subject = entities
            .first()
            .cloned()
            .unwrap_or_else(|| "project".to_owned());
        bundle.facts.push(FactRow {
            id: format!("fact_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            subject: subject.clone(),
            predicate: "notes".to_owned(),
            object: (*sent).to_owned(),
            content: (*sent).to_owned(),
            category: "fact".to_owned(),
            confidence: 0.7,
            created_at: now_ms,
        });
    }

    if let Some(cap) = PREF_RE.captures(content)
        && let Some(m) = cap.get(1)
    {
        bundle.preferences.push(PreferenceRow {
            id: format!("pref_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            key: "preference".to_owned(),
            value: m.as_str().trim().to_owned(),
            confidence: 0.75,
            created_at: now_ms,
        });
    }

    if let Some(cap) = INST_RE.captures(content)
        && let Some(m) = cap.get(0)
    {
        bundle.instructions.push(InstructionRow {
            id: format!("inst_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            rule: m.as_str().trim().to_owned(),
            scope: "project".to_owned(),
            confidence: 0.75,
            created_at: now_ms,
        });
    }

    if let Some(m) = DATE_RE.find(content) {
        let ev_time = m.as_str().to_owned();
        bundle.time_scope = ev_time.clone();
        let desc = sentences
            .iter()
            .find(|s| s.contains(&ev_time))
            .copied()
            .unwrap_or(content.trim());
        bundle.timelines.push(TimelineRow {
            id: format!("tl_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: source_memory_id.to_owned(),
            event_time: ev_time,
            description: desc.chars().take(240).collect(),
            created_at: now_ms,
        });
    }

    // Link pairs of co-occurring entities as lightweight KG/triple relations.
    if entities.len() >= 2 {
        let primary = &entities[0];
        for other in entities.iter().skip(1).take(4) {
            bundle.triples.push(TripleRow {
                id: format!("trp_{}", Uuid::new_v4().simple()),
                bank: bank.to_owned(),
                source_memory_id: source_memory_id.to_owned(),
                subject: primary.clone(),
                predicate: "co_occurs_with".to_owned(),
                object: other.clone(),
                confidence: 0.65,
                created_at: now_ms,
            });
            bundle.kg.push(KgRow {
                id: format!("kg_{}", Uuid::new_v4().simple()),
                bank: bank.to_owned(),
                source_memory_id: source_memory_id.to_owned(),
                entity: primary.clone(),
                entity_type: "entity".to_owned(),
                relation: "related_to".to_owned(),
                target: other.clone(),
                created_at: now_ms,
            });
        }
    }

    bundle
}

/// Optional judge invoked when `recall_relevance` is `on` or `auto` (10s timeout budget per OMP).
/// Drops any candidate not explicitly answered `"relevant"`; errors conservatively return `false`.
pub async fn judge_candidate_relevance(
    ctx: &Ctx,
    llm: &LlmClient,
    query: &str,
    candidate_content: &str,
) -> bool {
    if !llm.is_available() {
        return false;
    }
    let prompt = format!(
        "Decide whether the candidate memory is directly helpful for answering the user query.\n\
         Respond with exactly one word: relevant, irrelevant, or uncertain.\n\n\
         Query:\n{query}\n\nCandidate memory:\n{candidate_content}"
    );
    let fut = llm.complete(ctx, prompt, 16, 0.0);
    match tokio::time::timeout(Duration::from_secs(10), fut).await {
        Ok(Ok(reply)) => reply.split_whitespace().next().is_some_and(|w| {
            w.trim_matches(|c: char| !c.is_alphabetic())
                .eq_ignore_ascii_case("relevant")
        }),
        _ => false,
    }
}
