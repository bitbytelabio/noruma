//! Comprehensive integration tests for `noruma-nemo` (SQLite + optional PostgreSQL via
//! `NORUMA_TEST_PG_DSN`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::Message;
use noruma_memory::{LearnedLessonRequest, MemoryBackend as _, MemoryScope};
use noruma_nemo::{
    DatabaseConfig, EditOp, EditRequest, EditStatus, EmbedInputKind, Embedder, HashedBowEmbedder,
    LlmMode, Nemo, NemoBackend, NemoConfig, RecallOptions, RecallRelevanceMode, RememberOptions,
    Scoping, Veracity, WeightsConfig, nemo_tools,
};
use noruma_permission::Behavior;
use noruma_permission::pipeline::Context as PermCtx;
use serde_json::value::RawValue;

struct MockEmbedder {
    model: String,
    calls: Arc<AtomicUsize>,
}

impl MockEmbedder {
    fn new(model: &str) -> Self {
        Self {
            model: model.to_owned(),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Embedder for MockEmbedder {
    fn provider_id(&self) -> String {
        format!("mock:{}", self.model)
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn embed_batch<'a>(
        &'a self,
        _ctx: &'a Ctx,
        texts: &'a [String],
        _kind: EmbedInputKind,
    ) -> BoxFuture<'a, noruma_nemo::Result<Vec<Vec<f32>>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let out = texts
            .iter()
            .map(|t| HashedBowEmbedder::embed_text(t))
            .collect();
        Box::pin(async move { Ok(out) })
    }
}

fn memory_cfg() -> NemoConfig {
    NemoConfig {
        database: DatabaseConfig::sqlite_memory(),
        bank: "default".into(),
        scoping: Scoping::Global,
        llm_mode: LlmMode::None,
        read_env: false,
        ..NemoConfig::default()
    }
}

#[tokio::test]
async fn diagnose_stats_scratchpad_and_snapshot_round_trip() {
    let ctx = Ctx::background();
    let nemo = Nemo::open(memory_cfg()).await.expect("open nemo sqlite");

    let diag = nemo.diagnose().await.expect("diagnose");
    assert!(diag.ok, "diagnose failed: {diag:?}");
    assert_eq!(diag.backend, "sqlite");

    nemo.scratchpad_write(
        None,
        "plan",
        "Use WAL mode with secret sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456",
    )
    .await
    .expect("scratchpad write");
    let sp = nemo
        .scratchpad_read(None, "plan")
        .await
        .expect("scratchpad read")
        .expect("entry present");
    assert!(!sp.value.contains("sk-ant-api03"));
    assert!(sp.value.contains("[REDACTED]"));
    assert_eq!(nemo.scratchpad_clear(None, Some("plan")).await.unwrap(), 1);

    let id = nemo
        .remember(
            &ctx,
            "Deploy pipeline uses cargo release with LTO enabled.",
            RememberOptions {
                source: "user".into(),
                veracity: Veracity::Stated,
                importance: 0.9,
                ..Default::default()
            },
        )
        .await
        .expect("remember");
    nemo.flush_extractions().await;

    let stats = nemo.stats(None).await.expect("stats");
    assert_eq!(stats.working_count, 1);
    assert!(stats.facts_count >= 1);

    let snap = nemo.export_snapshot(None).await.expect("export");
    assert_eq!(snap.working_memory.len(), 1);
    assert_eq!(snap.working_memory[0].id, id);

    // Import into a fresh bank stamps veracity=imported & consolidated_at so TTL preserves it.
    let imported = nemo
        .import_snapshot(Some("restored"), snap, false)
        .await
        .expect("import");
    assert_eq!(imported, 1);
    let doc = nemo
        .read_uri(
            &format!("memory://restored/working/{id}"),
            &["restored".into()],
        )
        .await
        .expect("read restored");
    assert_eq!(doc.veracity, Veracity::Imported);
}

#[tokio::test]
async fn veracity_and_tier_weights_rank_correctly() {
    let ctx = Ctx::background();
    let mut cfg = memory_cfg();
    cfg.no_embeddings = true;
    cfg.weights = WeightsConfig::default();
    let nemo = Nemo::open(cfg).await.expect("open");

    let now = 1_700_000_000_000i64;
    let body = "PostgreSQL connection pool uses schema noruma_nemo";
    let id_tool = nemo
        .remember(
            &ctx,
            body,
            RememberOptions {
                veracity: Veracity::Tool,
                importance: 0.7,
                created_at_ms: Some(now),
                extract_facts: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let id_stated = nemo
        .remember(
            &ctx,
            body,
            RememberOptions {
                veracity: Veracity::Stated,
                importance: 0.7,
                created_at_ms: Some(now),
                extract_facts: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let id_false = nemo
        .remember(
            &ctx,
            body,
            RememberOptions {
                veracity: Veracity::False,
                importance: 1.0,
                created_at_ms: Some(now),
                extract_facts: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();

    let hits = nemo
        .recall(
            &ctx,
            "PostgreSQL schema noruma_nemo",
            RecallOptions {
                now_ms: Some(now),
                ..Default::default()
            },
        )
        .await
        .expect("recall");

    assert_eq!(hits.len(), 2, "false veracity must be excluded: {hits:?}");
    assert_eq!(hits[0].id, id_stated);
    assert_eq!(hits[1].id, id_tool);
    assert!(hits[0].score > hits[1].score);
    assert!(!hits.iter().any(|h| h.id == id_false));
}

#[tokio::test]
async fn edited_memory_and_channels_survive_ttl() {
    edited_memory_and_channels_survive_ttl_in(memory_cfg()).await;
    #[cfg(feature = "postgres")]
    if let Ok(dsn) = std::env::var("NORUMA_TEST_PG_DSN") {
        let mut cfg = memory_cfg();
        cfg.database = DatabaseConfig::postgres_url(
            dsn,
            Some(format!("regression_207_{}", std::process::id())),
        );
        edited_memory_and_channels_survive_ttl_in(cfg).await;
    }
}
async fn edited_memory_and_channels_survive_ttl_in(mut cfg: NemoConfig) {
    let ctx = Ctx::background();

    cfg.working_memory_ttl_hours = 24;
    let nemo = Nemo::open(cfg).await.unwrap();
    let beam = nemo.beam();
    let t = 1_700_000_000_000;
    let hour = 3600000;
    let id = nemo
        .remember(
            &ctx,
            "Redis deployment",
            RememberOptions {
                created_at_ms: Some(t),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    nemo.flush_extractions().await;
    beam.sleep_bank(&ctx, None, false, Some(t + 13 * hour))
        .await
        .unwrap();
    beam.edit_in_banks(
        &ctx,
        &["default".into()],
        EditRequest {
            op: EditOp::Update,
            id,
            content: Some("Valkey migration".into()),
            importance: None,
            replacement_id: None,
        },
    )
    .await
    .unwrap();
    for (i, channel) in ["retain", "learned"].into_iter().enumerate() {
        nemo.remember(
            &ctx,
            "Redis cache tuning",
            RememberOptions {
                channel: channel.into(),
                created_at_ms: Some(t + i as i64 * 1000),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    }
    nemo.flush_extractions().await;
    beam.sleep_bank(&ctx, None, false, Some(t + 25 * hour))
        .await
        .unwrap();
    for (q, channel) in [
        ("Valkey", None),
        ("Redis", Some("retain")),
        ("Redis", Some("learned")),
    ] {
        let hits = beam
            .recall(
                &ctx,
                q,
                RecallOptions {
                    channel: channel.map(String::from),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(
            hits.iter().any(|h| h.content.contains(q)),
            "{q} {channel:?} {hits:?}"
        );
    }
}
#[tokio::test]
async fn rejected_claims_stay_rejected() {
    rejected_claims_stay_rejected_in(memory_cfg()).await;
    #[cfg(feature = "postgres")]
    if let Ok(dsn) = std::env::var("NORUMA_TEST_PG_DSN") {
        let mut cfg = memory_cfg();
        cfg.database = DatabaseConfig::postgres_url(
            dsn,
            Some(format!("regression_283_{}", std::process::id())),
        );
        rejected_claims_stay_rejected_in(cfg).await;
    }
}
async fn rejected_claims_stay_rejected_in(cfg: NemoConfig) {
    let ctx = Ctx::background();
    let nemo = Nemo::open(cfg).await.unwrap();
    let beam = nemo.beam();
    let id = nemo
        .remember(
            &ctx,
            "Redis is our production database",
            RememberOptions {
                veracity: Veracity::False,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    nemo.flush_extractions().await;
    for force in [false, true] {
        if force {
            beam.sleep_bank(&ctx, None, true, None).await.unwrap();
        }
        assert!(
            beam.recall(&ctx, "Redis", Default::default())
                .await
                .unwrap()
                .is_empty()
        );
    }
    let report = beam
        .sleep_bank(&ctx, None, false, Some(2_000_000_000_000))
        .await
        .unwrap();
    assert_eq!(report.trimmed_working, 1);
    assert!(nemo.read_uri(&id, &["default".into()]).await.is_err());
}
#[tokio::test]
async fn edit_invalidates_old_facts() {
    edit_invalidates_old_facts_in(memory_cfg()).await;
    #[cfg(feature = "postgres")]
    if let Ok(dsn) = std::env::var("NORUMA_TEST_PG_DSN") {
        let mut cfg = memory_cfg();
        cfg.database = DatabaseConfig::postgres_url(
            dsn,
            Some(format!("regression_311_{}", std::process::id())),
        );
        edit_invalidates_old_facts_in(cfg).await;
    }
}
async fn edit_invalidates_old_facts_in(cfg: NemoConfig) {
    let ctx = Ctx::background();
    let nemo = Nemo::open(cfg).await.unwrap();
    let beam = nemo.beam();
    let id = nemo
        .remember(
            &ctx,
            "Redis cache tuning",
            RememberOptions {
                extract_facts: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    nemo.flush_extractions().await;
    beam.edit_in_banks(
        &ctx,
        &["default".into()],
        EditRequest {
            op: EditOp::Update,
            id: id.clone(),
            content: Some("Banana bread recipe".into()),
            importance: None,
            replacement_id: None,
        },
    )
    .await
    .unwrap();
    nemo.flush_extractions().await;
    for (q, want) in [("Redis", false), ("Banana", true)] {
        let hits = beam
            .recall_enhanced(
                &ctx,
                q,
                RecallOptions {
                    include_facts: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(hits.iter().any(|h| h.id == id), want, "{hits:?}");
    }
}
#[tokio::test]
async fn sleep_consolidates_populates_graph_preserves_imported_and_polyphonic_recalls() {
    let ctx = Ctx::background();
    let mut cfg = memory_cfg();
    cfg.polyphonic_recall = true;
    cfg.enhanced_recall = true;
    cfg.proactive_linking = false; // Graph MUST still populate during consolidation (OMP #2435)
    let emb = Arc::new(MockEmbedder::new("mock-v1"));
    let nemo = Nemo::open_with(cfg, Some(emb), None, None)
        .await
        .expect("open");

    let old_ts = 1_700_000_000_000i64;
    let now = old_ts + 36 * 3_600_000; // 36h later (> 24h TTL and > 12h age gate)

    // Store two aged memories mentioning Vietnamese multi-word entity "Hà Nội"
    nemo.remember(
        &ctx,
        "Dự án Noruma tại Hà Nội sử dụng SQLite WAL và PostgreSQL 16.",
        RememberOptions {
            veracity: Veracity::Stated,
            importance: 0.9,
            created_at_ms: Some(old_ts),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    nemo.remember(
        &ctx,
        "Đội kỹ thuật ở Hà Nội luôn chạy cargo clippy trước khi merge.",
        RememberOptions {
            veracity: Veracity::Unknown,
            importance: 0.8,
            created_at_ms: Some(old_ts + 60_000),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    // Store an imported memory that is ALSO old: TTL trim must skip it!
    let imported_id = nemo
        .remember(
            &ctx,
            "Imported rule: never delete imported memories on TTL trim.",
            RememberOptions {
                veracity: Veracity::Imported,
                importance: 0.8,
                created_at_ms: Some(old_ts),
                ..Default::default()
            },
        )
        .await
        .unwrap();

    // Fresh memory (only 1 hour old) must NOT be promoted under age gate (12h)
    let fresh_id = nemo
        .remember(
            &ctx,
            "Fresh transient note written an hour ago.",
            RememberOptions {
                veracity: Veracity::Unknown,
                created_at_ms: Some(now - 3_600_000),
                ..Default::default()
            },
        )
        .await
        .unwrap();

    nemo.flush_extractions().await;

    let report = nemo
        .beam()
        .sleep_bank(&ctx, None, false, Some(now))
        .await
        .expect("sleep");
    assert!(report.promoted_working >= 2, "report={report:?}");
    assert!(report.created_episodic >= 1, "report={report:?}");
    assert!(report.graph_ingested >= 1, "graph must populate in sleep");
    assert!(report.trimmed_working >= 2, "non-imported old rows trimmed");

    // Imported row and fresh row must still exist in working_memory
    assert!(
        nemo.read_uri(&imported_id, &["default".into()])
            .await
            .is_ok(),
        "imported row must survive TTL trim"
    );
    assert!(
        nemo.read_uri(&fresh_id, &["default".into()]).await.is_ok(),
        "fresh row must stay in working memory"
    );

    let stats = nemo.stats(None).await.unwrap();
    assert!(stats.gists_count >= 1);
    assert!(stats.graph_edges_count >= 1);
    assert!(stats.episodic_count >= 1);

    // Polyphonic recall finds consolidated episodic memory via Vietnamese entity "Hà Nội"
    let hits = nemo
        .recall(
            &ctx,
            "Hà Nội PostgreSQL",
            RecallOptions {
                now_ms: Some(now),
                ..Default::default()
            },
        )
        .await
        .expect("polyphonic recall");
    assert!(
        hits.iter().any(|h| h.content.contains("Hà Nội")),
        "expected Hà Nội hit in polyphonic recall: {hits:?}"
    );
}

#[tokio::test]
async fn reconcile_embedding_model_rebuilds_stale_vectors() {
    let ctx = Ctx::background();
    let cfg = memory_cfg();
    let emb1 = Arc::new(MockEmbedder::new("model-v1"));
    let nemo1 = Nemo::open_with(cfg.clone(), Some(emb1), None, None)
        .await
        .unwrap();
    nemo1
        .remember(
            &ctx,
            "Cache embeddings per model",
            RememberOptions::default(),
        )
        .await
        .unwrap();
    nemo1.flush_extractions().await;

    // Reopen over the same underlying store with a new model name
    let emb2 = Arc::new(MockEmbedder::new("model-v2"));
    let nemo2 =
        Nemo::from_store(nemo1.beam().store().clone(), cfg, Some(emb2), None, None).unwrap();
    let rebuilt = nemo2
        .reconcile_embeddings(&ctx, None)
        .await
        .expect("reconcile");
    assert_eq!(rebuilt, 1);

    let diag = nemo2.diagnose().await.unwrap();
    let drift = diag
        .checks
        .iter()
        .find(|c| c.name == "model_drift")
        .expect("drift check");
    assert_eq!(drift.status, "OK");
}

#[tokio::test]
async fn scoped_tools_edit_read_uri_and_backend_lifecycle() {
    let ctx = Ctx::background();
    let mut cfg = memory_cfg();
    cfg.scoping = Scoping::PerProjectTagged;
    cfg.bank = "shared-global".into();
    cfg.retain_every_n_turns = 2;
    cfg.content_preview_chars = 40;
    cfg.no_embeddings = true;

    let nemo = Nemo::open(cfg).await.expect("open");
    let backend = NemoBackend::new(nemo.clone(), Some(PathBuf::from("/tmp/noruma-proj-a")));
    assert!(backend.supports_global_scope());
    assert!(!backend.requires_write_approval_for_learn(MemoryScope::Project));
    assert!(backend.requires_write_approval_for_learn(MemoryScope::Global));

    let tools: HashMap<String, _> = nemo_tools(Arc::clone(backend.state()))
        .into_iter()
        .map(|t| (t.name().to_owned(), t))
        .collect();

    // Dynamic permission on retain: project = allowed, global = ask
    let retain = &tools["retain"];
    let proj_raw = RawValue::from_string(
        r#"{"items":[{"content":"A very long project specific architectural note explaining SQLite WAL and FTS5 tokenization details in full."}]}"#.into(),
    )
    .unwrap();
    let glob_raw = RawValue::from_string(
        r#"{"items":[{"content":"Cross-project rule: always format Rust code with cargo fmt.","scope":"global"}]}"#.into(),
    )
    .unwrap();
    assert!(retain.is_read_only(&proj_raw));
    assert!(!retain.is_read_only(&glob_raw));
    assert_eq!(
        retain
            .check_permissions(&ctx, &proj_raw, &PermCtx::default())
            .behavior,
        Behavior::Allow
    );
    assert_eq!(
        retain
            .check_permissions(&ctx, &glob_raw, &PermCtx::default())
            .behavior,
        Behavior::Ask
    );

    let r1 = retain.call(&ctx, &proj_raw, None).await.unwrap();
    assert!(!r1.is_error, "{}", r1.flatten());
    let r2 = retain.call(&ctx, &glob_raw, None).await.unwrap();
    assert!(!r2.is_error, "{}", r2.flatten());
    backend.flush().await.unwrap();

    // Recall clips at 40 chars and includes both project and global hits
    let recall = &tools["recall"];
    let q_raw = RawValue::from_string(r#"{"query":"SQLite WAL cargo fmt"}"#.into()).unwrap();
    let rec_res = recall.call(&ctx, &q_raw, None).await.unwrap();
    let rec_text = rec_res.flatten();
    assert!(
        rec_text.contains('…'),
        "expected clipped preview: {rec_text}"
    );
    assert!(
        rec_text.contains("(id: wm_"),
        "expected ID in recall: {rec_text}"
    );

    // Extract first working memory ID and read unclipped via read_memory
    let hits = backend
        .state()
        .recall_results_scoped(&ctx, "SQLite WAL", 5, Some(40))
        .await
        .unwrap();
    assert!(hits[0].truncated);
    let wm_id = hits[0].id.clone();

    let read_mem = &tools["read_memory"];
    let uri_raw = RawValue::from_string(format!(r#"{{"uri":"memory://{wm_id}"}}"#)).unwrap();
    let full = read_mem.call(&ctx, &uri_raw, None).await.unwrap();
    assert!(!full.is_error, "{}", full.flatten());
    assert!(full.flatten().contains("tokenization details in full."));

    // Cross-bank isolation: another project's session cannot read proj-a's memory!
    let other_backend = NemoBackend::new(nemo.clone(), Some(PathBuf::from("/tmp/noruma-proj-b")));
    assert!(other_backend.state().read_scoped_uri(&wm_id).await.is_err());

    // Fact IDs are read-only via memory_edit
    let facts = nemo
        .beam()
        .store()
        .list_facts(&backend.state().banks().project_bank)
        .await
        .unwrap();
    if let Some(f) = facts.first() {
        let edit_fact = backend
            .state()
            .edit_scoped_memory(
                &ctx,
                EditRequest {
                    op: EditOp::Forget,
                    id: f.id.clone(),
                    content: None,
                    importance: None,
                    replacement_id: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(edit_fact.status, EditStatus::NotEditable);
    }

    // Reflect formats recalled context without synthesis LLM
    let reflect = &tools["reflect"];
    let ref_raw = RawValue::from_string(
        r#"{"query":"SQLite WAL","context":"checking storage design"}"#.into(),
    )
    .unwrap();
    let ref_out = reflect.call(&ctx, &ref_raw, None).await.unwrap().flatten();
    assert!(ref_out.starts_with("Based on recalled memories:"));

    // memory_edit update + forget cascades cleanly
    let edit_tool = &tools["memory_edit"];
    let upd_raw = RawValue::from_string(format!(
        r#"{{"op":"update","id":"{wm_id}","content":"Updated architectural note.","importance":0.95}}"#
    ))
    .unwrap();
    assert!(!edit_tool.call(&ctx, &upd_raw, None).await.unwrap().is_error);

    let forget_raw = RawValue::from_string(format!(r#"{{"op":"forget","id":"{wm_id}"}}"#)).unwrap();
    assert!(
        !edit_tool
            .call(&ctx, &forget_raw, None)
            .await
            .unwrap()
            .is_error
    );
    assert!(backend.state().read_scoped_uri(&wm_id).await.is_err());

    // save_learned_lesson + first-turn <memories> injection + throttled auto-retain
    let learned = backend
        .save_learned_lesson(
            &ctx,
            LearnedLessonRequest {
                memory: "Run cargo clippy with -D warnings before shipping.".into(),
                context: Some("CI policy".into()),
                scope: MemoryScope::Project,
                ..Default::default()
            },
        )
        .await
        .expect("save lesson");
    assert!(learned.id.is_some());

    let first_inj = backend
        .before_agent_start(&ctx, &[], "what is our CI clippy policy?", true)
        .await
        .expect("first turn")
        .expect("injected <memories>");
    assert!(first_inj.contains("<memories>"));
    assert!(first_inj.contains("clippy"));

    // Second turn must not re-inject (preserves prompt cache)
    assert!(
        backend
            .before_agent_start(&ctx, &[], "clippy", false)
            .await
            .unwrap()
            .is_none()
    );

    // Relevance judge mode `On` with unavailable LLM conservatively injects nothing
    let mut judge_cfg = memory_cfg();
    judge_cfg.recall_relevance = RecallRelevanceMode::On;
    let judge_nemo = Nemo::open(judge_cfg).await.unwrap();
    judge_nemo
        .remember(&ctx, "Judge test memory", RememberOptions::default())
        .await
        .unwrap();
    let judge_backend = NemoBackend::new(judge_nemo, None);
    assert!(
        judge_backend
            .before_agent_start(&ctx, &[], "Judge test memory", true)
            .await
            .unwrap()
            .is_none()
    );

    // Throttled auto-retain (threshold = 2 user turns)
    let before_count = nemo
        .stats(Some(&backend.state().banks().project_bank))
        .await
        .unwrap()
        .working_count;
    backend
        .on_turn_complete(&ctx, vec![Message::user_text("turn 1")])
        .await
        .unwrap();
    assert_eq!(
        nemo.stats(Some(&backend.state().banks().project_bank))
            .await
            .unwrap()
            .working_count,
        before_count
    );
    backend
        .on_turn_complete(&ctx, vec![Message::user_text("turn 2")])
        .await
        .unwrap();
    assert_eq!(
        nemo.stats(Some(&backend.state().banks().project_bank))
            .await
            .unwrap()
            .working_count,
        before_count + 1
    );
}

#[cfg(feature = "postgres")]
#[tokio::test]
async fn postgres_end_to_end_when_dsn_configured() {
    let Ok(dsn) = std::env::var("NORUMA_TEST_PG_DSN") else {
        return;
    };
    let schema = format!("noruma_nemo_test_{}", std::process::id());
    let cfg = NemoConfig {
        database: DatabaseConfig::postgres_url(dsn.clone(), Some(schema.clone())),
        bank: "pg-test".into(),
        scoping: Scoping::Global,
        polyphonic_recall: true,
        enhanced_recall: true,
        llm_mode: LlmMode::None,
        read_env: false,
        ..NemoConfig::default()
    };
    let ctx = Ctx::background();
    let emb = Arc::new(MockEmbedder::new("pg-mock-v1"));
    let nemo = Nemo::open_with(cfg.clone(), Some(emb), None, None)
        .await
        .expect("open nemo postgres");

    // 1. Diagnose verifies connectivity, schema, all 15 tables, required columns, and counts.
    let diag = nemo.diagnose().await.expect("pg diagnose");
    assert!(diag.ok, "pg diagnose failed: {diag:?}");
    assert_eq!(diag.backend, "postgres");

    // 2. Remember + background extraction + embeddings + TSVECTOR + Vietnamese/snake_case recall.
    let old_ts = 1_700_000_000_000i64;
    let now = old_ts + 36 * 3_600_000;
    let id1 = nemo
        .remember(
            &ctx,
            "PostgreSQL TSVECTOR simple index preserves snake_case and Hà Nội.",
            RememberOptions {
                veracity: Veracity::Stated,
                importance: 0.9,
                created_at_ms: Some(old_ts),
                ..Default::default()
            },
        )
        .await
        .expect("pg remember 1");
    let id2 = nemo
        .remember(
            &ctx,
            "Đội phát triển ở Hà Nội kiểm thử SQLx PostgreSQL bằng Docker.",
            RememberOptions {
                veracity: Veracity::Unknown,
                importance: 0.8,
                created_at_ms: Some(old_ts + 60_000),
                ..Default::default()
            },
        )
        .await
        .expect("pg remember 2");
    let id_imp = nemo
        .remember(
            &ctx,
            "Imported PostgreSQL note must survive TTL trim.",
            RememberOptions {
                veracity: Veracity::Imported,
                importance: 0.7,
                created_at_ms: Some(old_ts),
                ..Default::default()
            },
        )
        .await
        .expect("pg remember imported");
    let id_edit = nemo
        .remember(
            &ctx,
            "Editable working memory row on Postgres.",
            RememberOptions {
                veracity: Veracity::Tool,
                importance: 0.6,
                created_at_ms: Some(now - 60_000),
                ..Default::default()
            },
        )
        .await
        .expect("pg remember editable");
    nemo.flush_extractions().await;

    let hits = nemo
        .recall(
            &ctx,
            "snake_case Hà Nội",
            RecallOptions {
                now_ms: Some(now),
                ..Default::default()
            },
        )
        .await
        .expect("pg recall");
    assert!(hits.iter().any(|h| h.id == id1), "hits={hits:?}");

    // 3. Edit: update + invalidate + forget cascade.
    let upd = nemo
        .edit(
            &ctx,
            None,
            EditRequest {
                op: EditOp::Update,
                id: id_edit.clone(),
                content: Some("Updated editable row on Postgres.".into()),
                importance: Some(0.95),
                replacement_id: None,
            },
        )
        .await
        .expect("pg update");
    assert_eq!(upd.status, EditStatus::Updated);

    let inv = nemo
        .edit(
            &ctx,
            None,
            EditRequest {
                op: EditOp::Invalidate,
                id: id_edit.clone(),
                content: None,
                importance: None,
                replacement_id: Some(id1.clone()),
            },
        )
        .await
        .expect("pg invalidate");
    assert_eq!(inv.status, EditStatus::Invalidated);

    let fgt = nemo
        .edit(
            &ctx,
            None,
            EditRequest {
                op: EditOp::Forget,
                id: id_edit.clone(),
                content: None,
                importance: None,
                replacement_id: None,
            },
        )
        .await
        .expect("pg forget");
    assert_eq!(fgt.status, EditStatus::Forgotten);
    assert!(nemo.read_uri(&id_edit, &["pg-test".into()]).await.is_err());

    // 4. Sleep consolidation + SHMR + EpisodicGraph + TTL trim skipping `imported`.
    let report = nemo
        .beam()
        .sleep_bank(&ctx, None, false, Some(now))
        .await
        .expect("pg sleep");
    assert!(report.promoted_working >= 2, "report={report:?}");
    assert!(report.created_episodic >= 1, "report={report:?}");
    assert!(report.graph_ingested >= 1, "report={report:?}");
    assert!(report.trimmed_working >= 2, "report={report:?}");
    assert!(
        nemo.read_uri(&id_imp, &["pg-test".into()]).await.is_ok(),
        "imported row must survive postgres TTL trim"
    );
    let _ = id2;

    // 5. Polyphonic recall after consolidation hits episodic/graph/fact voices.
    let poly_hits = nemo
        .recall(
            &ctx,
            "Hà Nội SQLx Docker",
            RecallOptions {
                now_ms: Some(now),
                ..Default::default()
            },
        )
        .await
        .expect("pg polyphonic recall");
    assert!(
        poly_hits.iter().any(|h| h.content.contains("Hà Nội")),
        "expected polyphonic hit after sleep: {poly_hits:?}"
    );

    // 6. Scratchpad + snapshot export/import + shared PgPool (`from_pg_pool`) embedding.
    nemo.scratchpad_write(None, "pg_key", "pg_val")
        .await
        .expect("pg scratchpad write");
    assert_eq!(
        nemo.scratchpad_read(None, "pg_key")
            .await
            .unwrap()
            .unwrap()
            .value,
        "pg_val"
    );
    assert_eq!(
        nemo.scratchpad_clear(None, Some("pg_key")).await.unwrap(),
        1
    );

    let snap = nemo.export_snapshot(None).await.expect("pg export");
    let imported = nemo
        .import_snapshot(Some("pg-imported"), snap, false)
        .await
        .expect("pg import");
    assert!(imported >= 1);

    // Verify embedding model reconciliation on Postgres.
    let emb2 = Arc::new(MockEmbedder::new("pg-mock-v2"));
    let nemo2 = Nemo::from_store(nemo.beam().store().clone(), cfg, Some(emb2), None, None).unwrap();
    let rebuilt = nemo2
        .reconcile_embeddings(&ctx, None)
        .await
        .expect("pg reconcile");
    assert!(rebuilt >= 1);

    let stats = nemo2.stats(None).await.expect("pg stats");
    assert_eq!(stats.backend, "postgres");
    assert!(stats.episodic_count >= 1);
    assert!(stats.gists_count >= 1);
    assert!(stats.graph_edges_count >= 1);

    nemo2.clear(None).await.expect("pg clear");
    nemo2
        .clear(Some("pg-imported"))
        .await
        .expect("pg clear imported");
}
