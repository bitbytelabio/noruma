//! Structured fact, preference, instruction, timeline, and KG extraction plus optional
//! recall-relevance judging (LLM-backed with deterministic heuristic fallback).

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::provider::Provider;
use noruma_llm::types::{CompletionRequest, Message};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::{LlmMode, NemoConfig};
use crate::error::{NemoError, Result, ResultExt as _};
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
pub type LlmCallback =
    Arc<dyn for<'a> Fn(&'a Ctx, String, u32, f64) -> BoxFuture<'a, Result<String>> + Send + Sync>;

fn default_llm_http_client() -> Client {
    Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Unified text-generation invoker for extraction, consolidation, and relevance judging.
#[derive(Clone)]
pub struct LlmClient {
    mode: LlmMode,
    provider: Option<Arc<dyn Provider>>,
    callback: Option<LlmCallback>,
    remote_base_url: Option<String>,
    remote_api_key: Option<String>,
    remote_model: Option<String>,
    http: Client,
}

impl Default for LlmClient {
    fn default() -> Self {
        Self {
            mode: LlmMode::default(),
            provider: None,
            callback: None,
            remote_base_url: None,
            remote_api_key: None,
            remote_model: None,
            http: default_llm_http_client(),
        }
    }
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
            http: default_llm_http_client(),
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
        max_tokens: u32,
        temperature: f64,
    ) -> Result<String> {
        match self.mode {
            LlmMode::None => Err(NemoError::invalid_config("nemo llm_mode is none")),
            LlmMode::Host => {
                if let Some(cb) = &self.callback {
                    return cb(ctx, prompt, max_tokens, temperature).await;
                }
                let Some(provider) = &self.provider else {
                    return Err(NemoError::invalid_config("no host LLM provider configured"));
                };
                let req = CompletionRequest {
                    messages: vec![Message::user_text(prompt)],
                    max_tokens: (max_tokens > 0).then_some(max_tokens),
                    temperature: Some(temperature),
                    ..CompletionRequest::default()
                };
                let resp = provider
                    .complete(ctx, req)
                    .await
                    .with_ctx("host llm complete")?;
                Ok(resp.message.text())
            }
            LlmMode::Remote => self.call_remote(ctx, prompt, max_tokens, temperature).await,
        }
    }

    async fn call_remote(
        &self,
        ctx: &Ctx,
        prompt: String,
        max_tokens: u32,
        temperature: f64,
    ) -> Result<String> {
        if let Some(err) = ctx.err() {
            return Err(NemoError::Ctx(err).with_context("remote llm cancelled"));
        }
        let base = self
            .remote_base_url
            .as_deref()
            .ok_or_else(|| NemoError::invalid_config("remote llm requires llm_base_url"))?;
        let model = self
            .remote_model
            .as_deref()
            .ok_or_else(|| NemoError::invalid_config("remote llm requires llm_model"))?;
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
            max_tokens: u32,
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
        let resp = tokio::select! {
            biased;
            () = ctx.done() => {
                let err = ctx.err().unwrap_or(noruma_llm::CtxError::Canceled);
                return Err(NemoError::Ctx(err).with_context("remote llm cancelled"));
            }
            res = req.send() => res.with_ctx("remote llm request")?,
        };
        let status = resp.status();
        if !status.is_success() {
            let txt = tokio::select! {
                biased;
                () = ctx.done() => String::new(),
                res = resp.text() => res.unwrap_or_default(),
            };
            return Err(NemoError::message(format!(
                "remote llm returned {status}: {txt}"
            )));
        }
        let parsed: Resp = tokio::select! {
            biased;
            () = ctx.done() => {
                let err = ctx.err().unwrap_or(noruma_llm::CtxError::Canceled);
                return Err(NemoError::Ctx(err).with_context("remote llm cancelled"));
            }
            res = resp.json() => res.with_ctx("decode remote llm response")?,
        };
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
    (end >= start).then(|| &s[start..=end])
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{capturing_cb, llm_cb, mem_cfg};

    fn parse(raw: &str) -> Option<ExtractedBundle> {
        parse_llm_extraction(raw, "bank", "wm_src", 42)
    }

    fn host_client(cb: LlmCallback) -> LlmClient {
        let cfg = NemoConfig {
            llm_mode: LlmMode::Host,
            ..mem_cfg()
        };
        LlmClient::from_config(&cfg, None, Some(cb))
    }

    #[test]
    fn json_slice_extraction() {
        assert_eq!(
            extract_json_object("```json\n{\"a\":1}\n```"),
            Some("{\"a\":1}")
        );
        assert_eq!(
            extract_json_object("Here you go: {\"a\":{\"b\":2}} done."),
            Some("{\"a\":{\"b\":2}}")
        );
        assert_eq!(extract_json_object("} {"), None);
        assert_eq!(extract_json_object("no braces"), None);
        assert_eq!(extract_json_object("{bad"), None);
        assert!(parse("```json\n{\"facts\":[{\"content\":\"x\"}]}\n```").is_some());
        assert!(parse("Sure! {\"facts\":[]} hope it helps").is_some());
    }

    #[test]
    fn llm_bundle_defaults_and_clamps() {
        let b = parse(
            r#"{
              "facts": [{"content": "c"}, {"content": "hi", "confidence": 1.7}, {"content": "lo", "confidence": -0.2}],
              "triples": [{"subject": "A", "object": "B"}],
              "preferences": [{"key": "k", "value": "v"}],
              "instructions": [{"rule": "r"}],
              "kg": [{"entity": "E"}]
            }"#,
        )
        .expect("bundle");
        let f = &b.facts[0];
        assert_eq!(f.content, "c");
        assert_eq!(f.category, "fact");
        assert!((f.confidence - 0.8).abs() < 1e-9);
        assert_eq!(f.bank, "bank");
        assert_eq!(f.source_memory_id, "wm_src");
        assert_eq!(f.created_at, 42);
        assert!(f.id.starts_with("fact_"));
        assert!((b.facts[1].confidence - 1.0).abs() < 1e-9);
        assert!(b.facts[2].confidence.abs() < 1e-9);
        assert!((b.triples[0].confidence - 0.75).abs() < 1e-9);
        assert!((b.preferences[0].confidence - 0.8).abs() < 1e-9);
        assert!((b.instructions[0].confidence - 0.8).abs() < 1e-9);
        assert_eq!(b.instructions[0].scope, "project");
        assert_eq!(b.kg[0].entity_type, "entity");
        assert_eq!(b.kg[0].relation, "related_to");
    }

    #[test]
    fn llm_bundle_skips_blank_rows() {
        let b = parse(
            r#"{
              "facts": [{"subject": "Bob", "predicate": "likes"}, {}, {"content": "  "}],
              "triples": [{"subject": "A"}, {"object": "B"}],
              "preferences": [{"key": "k"}, {"value": "v"}],
              "instructions": [{"rule": " "}],
              "timelines": [{"event_time": "2025"}],
              "kg": [{"entity": " ", "target": "x"}]
            }"#,
        )
        .expect("bundle");
        assert_eq!(b.facts.len(), 1);
        assert_eq!(b.facts[0].content, "Bob likes");
        assert!(b.triples.is_empty());
        assert!(b.preferences.is_empty());
        assert!(b.instructions.is_empty());
        assert!(b.timelines.is_empty());
        assert!(b.kg.is_empty());
    }

    #[test]
    fn llm_entities_filtered() {
        let b = parse(
            r#"{"entities": ["The", " ", "Tôi", "Redis"], "locations": [" ", " Hanoi "], "time_scope": " 2025 "}"#,
        )
        .expect("bundle");
        assert_eq!(b.entities, vec!["Redis".to_owned()]);
        assert_eq!(b.locations, vec!["Hanoi".to_owned()]);
        assert_eq!(b.time_scope, "2025");
    }

    #[test]
    fn llm_wrong_shape_is_none() {
        assert!(parse(r#"{"facts":"oops"}"#).is_none());
        assert_eq!(parse("{}"), Some(ExtractedBundle::default()));
    }

    #[test]
    fn heuristic_pref_date_triples() {
        let b = extract_heuristic(
            "bank",
            "wm_1",
            "I prefer tabs over spaces for Rust code. Deploy happens on 2025-03-14 in Hanoi.",
            7,
        );
        assert_eq!(b.entities, vec!["Rust", "Deploy", "Hanoi"]);
        assert_eq!(b.facts.len(), 2);
        for f in &b.facts {
            assert_eq!(f.subject, "Rust");
            assert_eq!(f.predicate, "notes");
            assert!((f.confidence - 0.7).abs() < 1e-9);
            assert_eq!(f.created_at, 7);
        }
        assert_eq!(b.preferences.len(), 1);
        assert_eq!(b.preferences[0].value, "tabs over spaces for Rust code");
        assert!((b.preferences[0].confidence - 0.75).abs() < 1e-9);
        assert_eq!(b.time_scope, "2025-03-14");
        assert_eq!(b.timelines.len(), 1);
        assert_eq!(
            b.timelines[0].description,
            "Deploy happens on 2025-03-14 in Hanoi"
        );
        assert_eq!(b.triples.len(), 2);
        assert!(
            b.triples
                .iter()
                .all(|t| t.subject == "Rust" && t.predicate == "co_occurs_with")
        );
        assert_eq!(b.kg.len(), 2);
        assert!(b.instructions.is_empty());
    }

    #[test]
    fn heuristic_instruction_keeps_keyword() {
        let b = extract_heuristic("bank", "wm_1", "Always use cargo fmt", 0);
        assert_eq!(b.instructions.len(), 1);
        assert_eq!(b.instructions[0].rule, "Always use cargo fmt");
        assert_eq!(b.instructions[0].scope, "project");
        assert_eq!(b.preferences.len(), 1);
        assert_eq!(b.preferences[0].value, "cargo fmt");
    }

    #[test]
    fn heuristic_edges() {
        for input in ["", "short"] {
            let b = extract_heuristic("bank", "wm", input, 0);
            assert!(b.facts.is_empty(), "{input:?}");
            assert!(b.triples.is_empty(), "{input:?}");
        }
        let many = (0..10)
            .map(|i| format!("sentence number {i} is long enough"))
            .collect::<Vec<_>>()
            .join(". ");
        assert_eq!(extract_heuristic("bank", "wm", &many, 0).facts.len(), 8);
        let b = extract_heuristic("bank", "wm", "all lowercase words here only", 0);
        assert!(b.entities.is_empty());
        assert_eq!(b.facts[0].subject, "project");
    }

    #[tokio::test]
    async fn extract_structured_prompt_and_fallback() {
        let ctx = Ctx::background();
        let (cb, seen) = capturing_cb(Ok(
            r#"{"facts":[{"content":"from llm","predicate":"p"}]}"#.to_owned()
        ));
        let llm = host_client(cb);
        let b = extract_structured(
            &ctx,
            &llm,
            Some("X {text} Y {lang}"),
            "bank",
            "wm",
            "body",
            0,
        )
        .await;
        assert_eq!(seen.lock().unwrap().as_slice(), ["X body Y auto"]);
        assert_eq!(b.facts[0].content, "from llm");

        let content = "Redis cache tuning notes for later";
        for reply in [Err("down"), Ok("not json")] {
            let llm = host_client(llm_cb(move |_| {
                reply.map(str::to_owned).map_err(NemoError::message)
            }));
            let b = extract_structured(&ctx, &llm, None, "bank", "wm", content, 0).await;
            assert_eq!(b.facts.len(), 1);
            assert!(b.facts[0].id.starts_with("fact_"));
            assert_eq!(b.facts[0].predicate, "notes");
        }
    }

    #[tokio::test]
    async fn judge_first_word() {
        let ctx = Ctx::background();
        for (reply, want) in [
            (Ok("relevant"), true),
            (Ok("Relevant."), true),
            (Ok("relevant, because it matches"), true),
            (Ok("irrelevant"), false),
            (Ok("uncertain"), false),
            (Ok("not relevant"), false),
            (Ok(""), false),
            (Err("boom"), false),
        ] {
            let label = format!("{reply:?}");
            let llm = host_client(llm_cb(move |_| {
                reply.map(str::to_owned).map_err(NemoError::message)
            }));
            assert_eq!(
                judge_candidate_relevance(&ctx, &llm, "q", "c").await,
                want,
                "{label}"
            );
        }
        let none =
            LlmClient::from_config(&mem_cfg(), None, Some(llm_cb(|_| Ok("relevant".into()))));
        assert!(!judge_candidate_relevance(&ctx, &none, "q", "c").await);
    }

    #[tokio::test]
    async fn llm_client_availability_and_errors() {
        let ctx = Ctx::background();
        assert!(!LlmClient::default().is_available());

        let none = LlmClient::from_config(&mem_cfg(), None, None);
        assert!(!none.is_available());
        assert_eq!(
            none.complete(&ctx, "p".into(), 1, 0.0)
                .await
                .unwrap_err()
                .to_string(),
            "nemo llm_mode is none"
        );

        let host_cfg = NemoConfig {
            llm_mode: LlmMode::Host,
            ..mem_cfg()
        };
        let host = LlmClient::from_config(&host_cfg, None, None);
        assert!(!host.is_available());
        assert_eq!(
            host.complete(&ctx, "p".into(), 1, 0.0)
                .await
                .unwrap_err()
                .to_string(),
            "no host LLM provider configured"
        );

        let remote = |base: Option<&str>, model: Option<&str>| {
            let cfg = NemoConfig {
                llm_mode: LlmMode::Remote,
                llm_base_url: base.map(str::to_owned),
                llm_model: model.map(str::to_owned),
                ..mem_cfg()
            };
            LlmClient::from_config(&cfg, None, None)
        };
        assert!(remote(Some("http://x"), Some("m")).is_available());
        assert!(!remote(Some("http://x"), None).is_available());
        assert!(!remote(None, Some("m")).is_available());
        assert_eq!(
            remote(None, Some("m"))
                .complete(&ctx, "p".into(), 1, 0.0)
                .await
                .unwrap_err()
                .to_string(),
            "remote llm requires llm_base_url"
        );
        assert_eq!(
            remote(Some("http://x"), None)
                .complete(&ctx, "p".into(), 1, 0.0)
                .await
                .unwrap_err()
                .to_string(),
            "remote llm requires llm_model"
        );
    }
}
