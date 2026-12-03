//! Core domain structs and enums for `noruma-nemo`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::WeightsConfig;

/// Provenance confidence label attached to every memory row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Veracity {
    True,
    LikelyTrue,
    False,
    Stated,
    #[default]
    Unknown,
    Inferred,
    Imported,
    Tool,
}

impl Veracity {
    pub fn as_str(self) -> &'static str {
        match self {
            Veracity::True => "true",
            Veracity::LikelyTrue => "likely_true",
            Veracity::False => "false",
            Veracity::Stated => "stated",
            Veracity::Unknown => "unknown",
            Veracity::Inferred => "inferred",
            Veracity::Imported => "imported",
            Veracity::Tool => "tool",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "true" => Veracity::True,
            "likely_true" => Veracity::LikelyTrue,
            "false" => Veracity::False,
            "stated" => Veracity::Stated,
            "inferred" => Veracity::Inferred,
            "imported" => Veracity::Imported,
            "tool" => Veracity::Tool,
            _ => Veracity::Unknown,
        }
    }

    pub fn weight(self, weights: &WeightsConfig) -> f64 {
        match self {
            Veracity::True | Veracity::LikelyTrue => 1.0,
            Veracity::False => 0.0,
            Veracity::Stated => weights.stated,
            Veracity::Unknown => weights.unknown,
            Veracity::Inferred => weights.inferred,
            Veracity::Imported => weights.imported,
            Veracity::Tool => weights.tool,
        }
    }
}

/// Which table/tier holds an addressable memory item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoreKind {
    #[default]
    Working,
    Episodic,
    Fact,
}

impl StoreKind {
    pub fn as_str(self) -> &'static str {
        match self {
            StoreKind::Working => "working",
            StoreKind::Episodic => "episodic",
            StoreKind::Fact => "fact",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "working" => Some(StoreKind::Working),
            "episodic" => Some(StoreKind::Episodic),
            "fact" | "facts" => Some(StoreKind::Fact),
            _ => None,
        }
    }
}

/// Row in `nemo_working_memory`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkingMemoryRow {
    pub id: String,
    pub bank: String,
    pub content: String,
    pub source: String,
    pub channel: String,
    pub memory_type: String,
    pub importance: f64,
    pub veracity: Veracity,
    pub metadata: Value,
    pub created_at: i64,
    pub updated_at: i64,
    pub consolidated_at: Option<i64>,
    pub valid_until: Option<i64>,
    pub superseded_by: Option<String>,
}

/// Row in `nemo_episodic_memory`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EpisodicMemoryRow {
    pub id: String,
    pub bank: String,
    pub content: String,
    pub summary: String,
    pub source: String,
    pub channel: String,
    pub tier: i32,
    pub importance: f64,
    pub veracity: Veracity,
    pub source_ids: Vec<String>,
    pub metadata: Value,
    pub created_at: i64,
    pub updated_at: i64,
    pub valid_until: Option<i64>,
    pub superseded_by: Option<String>,
}

/// Row in `nemo_memory_embeddings`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingRow {
    pub bank: String,
    pub memory_id: String,
    pub store_kind: StoreKind,
    pub model: String,
    pub dims: i32,
    pub vector: Vec<f32>,
    pub updated_at: i64,
}

/// Row in `nemo_facts`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FactRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub content: String,
    pub category: String,
    pub confidence: f64,
    pub created_at: i64,
}

/// Row in `nemo_consolidated_facts`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsolidatedFactRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub content: String,
    pub confidence: f64,
    pub support_count: i64,
    pub updated_at: i64,
}

/// Row in `nemo_triples`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TripleRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub confidence: f64,
    pub created_at: i64,
}

/// Row in `nemo_preferences`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PreferenceRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub key: String,
    pub value: String,
    pub confidence: f64,
    pub created_at: i64,
}

/// Row in `nemo_instructions`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InstructionRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub rule: String,
    pub scope: String,
    pub confidence: f64,
    pub created_at: i64,
}

/// Row in `nemo_timelines`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimelineRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub event_time: String,
    pub description: String,
    pub created_at: i64,
}

/// Row in `nemo_kg`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KgRow {
    pub id: String,
    pub bank: String,
    pub source_memory_id: String,
    pub entity: String,
    pub entity_type: String,
    pub relation: String,
    pub target: String,
    pub created_at: i64,
}

/// Row in `nemo_gists`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GistRow {
    pub id: String,
    pub bank: String,
    pub memory_id: String,
    pub store_kind: StoreKind,
    pub participants: Vec<String>,
    pub locations: Vec<String>,
    pub time_scope: String,
    pub summary: String,
    pub created_at: i64,
}

/// Row in `nemo_graph_edges`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphEdgeRow {
    pub id: String,
    pub bank: String,
    pub src_id: String,
    pub src_kind: String,
    pub dst_id: String,
    pub dst_kind: String,
    pub edge_type: String,
    pub weight: f64,
    pub metadata: Value,
    pub created_at: i64,
}

/// Row in `nemo_annotations`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AnnotationRow {
    pub id: String,
    pub bank: String,
    pub memory_id: String,
    pub key: String,
    pub value: String,
    pub created_at: i64,
}

/// Row in `nemo_scratchpad`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScratchpadEntry {
    pub bank: String,
    pub key: String,
    pub value: String,
    pub updated_at: i64,
}

/// Structured output returned by fact/entity extraction.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtractedBundle {
    pub facts: Vec<FactRow>,
    pub triples: Vec<TripleRow>,
    pub preferences: Vec<PreferenceRow>,
    pub instructions: Vec<InstructionRow>,
    pub timelines: Vec<TimelineRow>,
    pub kg: Vec<KgRow>,
    pub entities: Vec<String>,
    pub locations: Vec<String>,
    pub time_scope: String,
}

/// Options passed to `BeamMemory::remember` / `Nemo::remember`.
#[derive(Clone, Debug)]
pub struct RememberOptions {
    pub bank: Option<String>,
    pub source: String,
    pub channel: String,
    pub memory_type: String,
    pub importance: f64,
    pub veracity: Veracity,
    pub metadata: Value,
    pub extract_facts: bool,
    pub created_at_ms: Option<i64>,
}

impl Default for RememberOptions {
    fn default() -> Self {
        Self {
            bank: None,
            source: "session".to_owned(),
            channel: "default".to_owned(),
            memory_type: "note".to_owned(),
            importance: 0.5,
            veracity: Veracity::Unknown,
            metadata: Value::Object(Default::default()),
            extract_facts: true,
            created_at_ms: None,
        }
    }
}

/// Options passed to `recall` / `recall_enhanced`.
#[derive(Clone, Debug)]
pub struct RecallOptions {
    pub bank: Option<String>,
    pub limit: usize,
    pub channel: Option<String>,
    pub include_facts: bool,
    pub include_invalidated: bool,
    /// Preview clip length (`0` disables clipping; `None` uses `NemoConfig::content_preview_chars`).
    pub content_preview_chars: Option<usize>,
    /// Override dense query embedding: `Some(Some(vec))` supplies vector, `Some(None)` forces
    /// FTS/lexical-only, `None` auto-embeds when an embedder is configured.
    pub query_embedding: Option<Option<Vec<f32>>>,
    /// Override polyphonic recall for this call.
    pub polyphonic: Option<bool>,
    /// Optional reference timestamp for deterministic recency/temporal tests.
    pub now_ms: Option<i64>,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            bank: None,
            limit: 8,
            channel: None,
            include_facts: true,
            include_invalidated: false,
            content_preview_chars: None,
            query_embedding: None,
            polyphonic: None,
            now_ms: None,
        }
    }
}

/// Ranked memory hit returned by `recall`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RecallHit {
    pub id: String,
    pub bank: String,
    pub store_kind: StoreKind,
    /// Preview-clipped (or full) content.
    pub content: String,
    pub truncated: bool,
    pub full_length: usize,
    pub score: f64,
    pub source: String,
    pub veracity: Veracity,
    pub tier: Option<i32>,
    pub fact_id: Option<String>,
    pub created_at: i64,
}

/// Unclipped full document resolved for `memory://<id>` or `memory://<bank>/<store>/<id>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryDocument {
    pub id: String,
    pub bank: String,
    pub store_kind: StoreKind,
    pub content: String,
    pub source: String,
    pub channel: String,
    pub veracity: Veracity,
    pub importance: f64,
    pub tier: Option<i32>,
    pub created_at: i64,
    pub updated_at: i64,
    pub valid_until: Option<i64>,
    pub superseded_by: Option<String>,
    pub metadata: Value,
}

impl MemoryDocument {
    /// Renders YAML frontmatter + full unclipped content matching `omp`'s `memory://` output.
    pub fn render_markdown(&self) -> String {
        let mut out = format!(
            "---\nid: {}\nbank: {}\nstore: {}\nsource: {}\nveracity: {}\nimportance: {:.2}\n",
            self.id,
            self.bank,
            self.store_kind.as_str(),
            self.source,
            self.veracity.as_str(),
            self.importance
        );
        if let Some(t) = self.tier {
            out.push_str(&format!("tier: {t}\n"));
        }
        if let Some(vu) = self.valid_until {
            out.push_str(&format!("valid_until: {vu}\n"));
        }
        if let Some(sup) = &self.superseded_by {
            out.push_str(&format!("superseded_by: {sup}\n"));
        }
        out.push_str("---\n\n");
        out.push_str(&self.content);
        out
    }
}

/// Mutation verb for `memory_edit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EditOp {
    Update,
    Forget,
    Invalidate,
}

/// Result status for `memory_edit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditStatus {
    Updated,
    Forgotten,
    Invalidated,
    NotFound,
    NotEditable,
}

/// Request for `memory_edit`.
#[derive(Clone, Debug)]
pub struct EditRequest {
    pub op: EditOp,
    pub id: String,
    pub content: Option<String>,
    pub importance: Option<f64>,
    pub replacement_id: Option<String>,
}

/// Outcome of `memory_edit`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditResult {
    pub status: EditStatus,
    pub id: String,
    pub bank: Option<String>,
    pub store_kind: Option<StoreKind>,
    pub message: String,
}

/// Summary of a sleep/consolidation run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepReport {
    pub bank: String,
    pub promoted_working: usize,
    pub created_episodic: usize,
    pub aged_episodic: usize,
    pub consolidated_facts: usize,
    pub trimmed_working: usize,
    pub graph_ingested: usize,
}

/// Row counts & metadata for a bank (or whole database).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankStats {
    pub bank: String,
    pub backend: String,
    pub embedding_model: String,
    pub working_count: i64,
    pub episodic_count: i64,
    pub facts_count: i64,
    pub consolidated_facts_count: i64,
    pub triples_count: i64,
    pub gists_count: i64,
    pub graph_edges_count: i64,
    pub embeddings_count: i64,
    pub annotations_count: i64,
    pub scratchpad_count: i64,
}

/// Single diagnostic audit line produced by `diagnose()`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnoseCheck {
    pub category: String,
    pub name: String,
    pub status: String,
    pub detail: String,
}

/// Full SQLite/PostgreSQL diagnostic report.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnoseReport {
    pub backend: String,
    pub ok: bool,
    pub checks: Vec<DiagnoseCheck>,
}

/// Portable JSON snapshot for `export_snapshot` / `import_snapshot`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BankSnapshot {
    pub version: u32,
    pub bank: String,
    pub exported_at_ms: i64,
    pub working_memory: Vec<WorkingMemoryRow>,
    pub episodic_memory: Vec<EpisodicMemoryRow>,
    pub scratchpad: Vec<ScratchpadEntry>,
    pub annotations: Vec<AnnotationRow>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_VERACITY: [Veracity; 8] = [
        Veracity::True,
        Veracity::LikelyTrue,
        Veracity::False,
        Veracity::Stated,
        Veracity::Unknown,
        Veracity::Inferred,
        Veracity::Imported,
        Veracity::Tool,
    ];

    fn doc() -> MemoryDocument {
        MemoryDocument {
            id: "wm_1".into(),
            bank: "b".into(),
            store_kind: StoreKind::Working,
            content: "body".into(),
            source: "user".into(),
            channel: "default".into(),
            veracity: Veracity::Stated,
            importance: 0.9,
            tier: None,
            created_at: 1,
            updated_at: 2,
            valid_until: None,
            superseded_by: None,
            metadata: serde_json::json!({}),
        }
    }

    #[test]
    fn veracity_parse_round_trip() {
        for v in ALL_VERACITY {
            assert_eq!(Veracity::parse(v.as_str()), v);
        }
        assert_eq!(Veracity::parse(" STATED "), Veracity::Stated);
        assert_eq!(Veracity::parse("garbage"), Veracity::Unknown);
    }

    #[test]
    fn veracity_weights() {
        let w = WeightsConfig {
            stated: 0.11,
            unknown: 0.22,
            inferred: 0.33,
            imported: 0.44,
            tool: 0.55,
            tier1: 0.0,
            tier2: 0.0,
            tier3: 0.0,
        };
        assert_eq!(Veracity::True.weight(&w), 1.0);
        assert_eq!(Veracity::LikelyTrue.weight(&w), 1.0);
        assert_eq!(Veracity::False.weight(&w), 0.0);
        assert_eq!(Veracity::Stated.weight(&w), 0.11);
        assert_eq!(Veracity::Unknown.weight(&w), 0.22);
        assert_eq!(Veracity::Inferred.weight(&w), 0.33);
        assert_eq!(Veracity::Imported.weight(&w), 0.44);
        assert_eq!(Veracity::Tool.weight(&w), 0.55);
    }

    #[test]
    fn store_kind_parse() {
        assert_eq!(StoreKind::parse("facts"), Some(StoreKind::Fact));
        assert_eq!(StoreKind::parse("fact"), Some(StoreKind::Fact));
        assert_eq!(StoreKind::parse("Working"), Some(StoreKind::Working));
        assert_eq!(StoreKind::parse(" episodic "), Some(StoreKind::Episodic));
        assert_eq!(StoreKind::parse("bogus"), None);
        for k in [StoreKind::Working, StoreKind::Episodic, StoreKind::Fact] {
            assert_eq!(StoreKind::parse(k.as_str()), Some(k));
        }
    }

    #[test]
    fn render_markdown_exact() {
        assert_eq!(
            doc().render_markdown(),
            "---\nid: wm_1\nbank: b\nstore: working\nsource: user\nveracity: stated\nimportance: 0.90\n---\n\nbody"
        );
        let full = MemoryDocument {
            tier: Some(2),
            valid_until: Some(5),
            superseded_by: Some("wm_2".into()),
            ..doc()
        };
        assert_eq!(
            full.render_markdown(),
            "---\nid: wm_1\nbank: b\nstore: working\nsource: user\nveracity: stated\nimportance: 0.90\ntier: 2\nvalid_until: 5\nsuperseded_by: wm_2\n---\n\nbody"
        );
    }

    #[test]
    fn serde_names() {
        let s = |v: serde_json::Value| v.to_string();
        assert_eq!(s(serde_json::json!(EditOp::Forget)), "\"forget\"");
        assert_eq!(
            s(serde_json::json!(EditStatus::NotEditable)),
            "\"not_editable\""
        );
        assert_eq!(
            s(serde_json::json!(Veracity::LikelyTrue)),
            "\"likely_true\""
        );
        assert_eq!(s(serde_json::json!(StoreKind::Episodic)), "\"episodic\"");
    }

    #[test]
    fn defaults() {
        let r = RememberOptions::default();
        assert_eq!(r.source, "session");
        assert_eq!(r.channel, "default");
        assert_eq!(r.memory_type, "note");
        assert!((r.importance - 0.5).abs() < 1e-9);
        assert_eq!(r.veracity, Veracity::Unknown);
        assert!(r.extract_facts);
        assert_eq!(r.bank, None);
        let q = RecallOptions::default();
        assert_eq!(q.limit, 8);
        assert!(q.include_facts);
        assert!(!q.include_invalidated);
        assert_eq!(q.query_embedding, None);
    }
}
