//! Compression execution, durable archive rendering, and state replay from message logs.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::boundaries::{
    BoundaryKind, BoundaryNotFoundKind, ResolveContext, ResolvedRange,
    apply_pair_boundary_adjustments, decide_tier, is_terminal_rewrite, nested_active_blocks,
    range_message_ids, resolve_indexed, withdraw_in,
};
use super::error::{NoaError, Result};
use super::panel::panel_block_count;
use super::parse::parse_compress_args;
use super::pipeline::{ProcessTurnInput, process_turn};
use super::recommend::compute_protected_refs;
use super::refs::{
    active_blocks, block_id_from_summary_id, collect_protected_tool_call_ids, covered_set,
    ensure_maps, find_block, find_block_mut, highest_used_index, index_to_ref,
    is_message_protected_with_pairing, ref_to_index,
};
use super::tokenize::{count_message_tokens, counter};
use super::types::{
    BLOCKED_REF, COMPRESS_TOOL_NAME, CompressionBlock, CompressionState, Config, CoreMessage,
    MAX_REF_INDEX, MessageRefMap, NoaContentType, Tier, TokenCountFn, de_null_default,
};

/// Host-provided durable storage for a block's original content.
pub trait Archiver {
    /// Stores `content` atomically; returns `(absolute_path, relative_path)`.
    fn write(
        &self,
        tier: Tier,
        block_id: &str,
        start_ref: &str,
        end_ref: &str,
        content: &[u8],
    ) -> Result<(String, String)>;

    /// Deletes an archive (rollback of a failed batch).
    fn remove(&self, abs: &str) -> Result<()>;
}

/// One entry inside an [`ArchiveRenderInput`] (either a consumed child block or a raw message).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchiveEntry {
    #[serde(alias = "Block")]
    pub block: Option<Box<CompressionBlock>>,
    #[serde(alias = "Message")]
    pub message: Option<Box<CoreMessage>>,
    #[serde(alias = "Ref", deserialize_with = "de_null_default")]
    pub r#ref: String,
}

/// Parameters for [`render_archive`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchiveRenderInput {
    #[serde(alias = "BlockID", deserialize_with = "de_null_default")]
    pub block_id: String,
    #[serde(alias = "Tier", deserialize_with = "de_null_default")]
    pub tier: Tier,
    #[serde(alias = "SessionID", deserialize_with = "de_null_default")]
    pub session_id: String,
    #[serde(alias = "CreatedAt", deserialize_with = "de_null_default")]
    pub created_at: String,
    #[serde(alias = "StartRef", deserialize_with = "de_null_default")]
    pub start_ref: String,
    #[serde(alias = "EndRef", deserialize_with = "de_null_default")]
    pub end_ref: String,
    #[serde(alias = "Topic", deserialize_with = "de_null_default")]
    pub topic: String,
    #[serde(alias = "Summary", deserialize_with = "de_null_default")]
    pub summary: String,
    #[serde(alias = "Entries", deserialize_with = "de_null_default")]
    pub entries: Vec<ArchiveEntry>,
    #[serde(alias = "OriginalTokens", deserialize_with = "de_null_default")]
    pub original_tokens: u64,
}

enum BorrowedArchiveEntry<'a> {
    Block(&'a CompressionBlock),
    Message(&'a CoreMessage, &'a str),
}

struct ArchiveRenderParts<'a> {
    block_id: &'a str,
    tier: Tier,
    session_id: &'a str,
    created_at: &'a str,
    start_ref: &'a str,
    end_ref: &'a str,
    topic: &'a str,
    summary: &'a str,
    entries: &'a [BorrowedArchiveEntry<'a>],
    original_tokens: u64,
}

/// Renders the markdown of one archive file with verbatim original content.
#[must_use]
pub fn render_archive(input: &ArchiveRenderInput) -> String {
    let entries: Vec<BorrowedArchiveEntry<'_>> = input
        .entries
        .iter()
        .filter_map(|e| {
            if let Some(blk) = &e.block {
                Some(BorrowedArchiveEntry::Block(blk))
            } else {
                e.message
                    .as_deref()
                    .map(|m| BorrowedArchiveEntry::Message(m, e.r#ref.as_str()))
            }
        })
        .collect();
    render_archive_parts(&ArchiveRenderParts {
        block_id: &input.block_id,
        tier: input.tier,
        session_id: &input.session_id,
        created_at: &input.created_at,
        start_ref: &input.start_ref,
        end_ref: &input.end_ref,
        topic: &input.topic,
        summary: &input.summary,
        entries: &entries,
        original_tokens: input.original_tokens,
    })
}

fn render_archive_parts(input: &ArchiveRenderParts<'_>) -> String {
    let mut b = String::new();
    b.push_str("---\n");
    let _ = writeln!(b, "block: {}", input.block_id);
    let _ = writeln!(b, "tier: {}", input.tier);
    if !input.session_id.is_empty() {
        let _ = writeln!(b, "session: {}", input.session_id);
    }
    if !input.created_at.is_empty() {
        let _ = writeln!(b, "created: {}", input.created_at);
    }
    let _ = writeln!(b, "range: {}-{}", input.start_ref, input.end_ref);
    let mut msg_count = 0usize;
    let mut consumed = Vec::new();
    for e in input.entries {
        match e {
            BorrowedArchiveEntry::Block(blk) => consumed.push(blk.block_id.as_str()),
            BorrowedArchiveEntry::Message(_, _) => msg_count += 1,
        }
    }
    if !consumed.is_empty() {
        let _ = writeln!(b, "consumed_blocks: [{}]", consumed.join(", "));
        let _ = writeln!(b, "loose_messages: {msg_count}");
    } else {
        let _ = writeln!(b, "message_count: {msg_count}");
    }
    let _ = writeln!(b, "original_tokens: {}", input.original_tokens);
    if !input.topic.is_empty() {
        let _ = writeln!(b, "topic: {}", input.topic);
    }
    b.push_str("---\n\n");
    let _ = write!(
        b,
        "# Archive {} · Tier {} · {}–{}\n\n",
        input.block_id, input.tier, input.start_ref, input.end_ref
    );
    let s = input.summary.trim();
    if !s.is_empty() {
        b.push_str("**Summary** (the version currently in effect in the context):\n\n");
        for line in s.split('\n') {
            b.push_str("> ");
            b.push_str(line);
            b.push('\n');
        }
        b.push('\n');
    }
    b.push_str("---\n\n");
    let level = if consumed.is_empty() { "##" } else { "###" };
    for e in input.entries {
        match e {
            BorrowedArchiveEntry::Block(blk) => write_block_entry(&mut b, blk),
            BorrowedArchiveEntry::Message(m, r) => write_message_entry(&mut b, m, r, level),
        }
    }
    b
}

fn write_block_entry(b: &mut String, blk: &CompressionBlock) {
    let _ = write!(
        b,
        "## {} · Tier {} · {}–{}\n\n",
        blk.block_id, blk.tier, blk.start_ref, blk.end_ref
    );
    if !blk.topic.is_empty() {
        let _ = write!(b, "**{}**\n\n", blk.topic);
    }
    let s = blk.summary.trim();
    if !s.is_empty() {
        b.push_str(s);
        b.push_str("\n\n");
    }
    if !blk.archive_rel.is_empty() {
        let prefix = if blk.archive_rel.contains('/') {
            "../"
        } else {
            ""
        };
        let _ = writeln!(
            b,
            "> Child archive: [`{}`]({prefix}{})",
            blk.archive_rel, blk.archive_rel
        );
    }
    if !blk.archive_path.is_empty() {
        let _ = writeln!(b, "> Absolute path: `{}`", blk.archive_path);
    }
    b.push('\n');
}

fn write_message_entry(b: &mut String, m: &CoreMessage, r: &str, level: &str) {
    let label = if r.is_empty() { "(unaddressed)" } else { r };
    match m.content_type {
        NoaContentType::Reasoning => {
            let _ = write!(b, "{level} {label} · {} · thinking\n\n", m.role);
            b.push_str(&m.text);
            b.push_str("\n\n");
        }
        NoaContentType::ToolCall => {
            let _ = write!(
                b,
                "{level} {label} · {} · tool_use · {}\n\n",
                m.role, m.tool_name
            );
            write_fenced(b, &m.text, "json");
        }
        NoaContentType::ToolResult => {
            let name = if m.tool_name.is_empty() {
                "tool"
            } else {
                &m.tool_name
            };
            let _ = write!(b, "{level} {label} · tool_result · {name}\n\n");
            write_fenced(b, &m.text, "");
        }
        NoaContentType::Text => {
            let _ = write!(b, "{level} {label} · {}\n\n", m.role);
            b.push_str(&m.text);
            b.push_str("\n\n");
        }
    }
}

fn write_fenced(b: &mut String, body: &str, lang: &str) {
    let mut fence = String::from("```");
    while body.contains(&fence) {
        fence.push('`');
    }
    b.push_str(&fence);
    b.push_str(lang);
    b.push('\n');
    b.push_str(body);
    if !body.ends_with('\n') {
        b.push('\n');
    }
    b.push_str(&fence);
    b.push_str("\n\n");
}

/// Formats the markdown filename for an archived compression block.
#[must_use]
pub fn archive_file_name(block_id: &str, start_ref: &str, end_ref: &str) -> String {
    format!("{block_id}_{start_ref}-{end_ref}.md")
}

/// Formats the subdirectory name for a given compression tier (`tier1`, `tier2`, `tier3`).
#[must_use]
pub fn archive_tier_dir(t: Tier) -> String {
    format!("tier{t}")
}

/// One requested compression range parsed from a Compress tool call.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressRange {
    #[serde(alias = "StartRef", deserialize_with = "de_null_default")]
    pub start_ref: String,
    #[serde(alias = "EndRef", deserialize_with = "de_null_default")]
    pub end_ref: String,
    #[serde(alias = "Summary", deserialize_with = "de_null_default")]
    pub summary: String,
    #[serde(alias = "Topic", deserialize_with = "de_null_default")]
    pub topic: String,
    #[serde(alias = "SummaryMaxChars")]
    pub summary_max_chars: Option<i64>,
}

/// Input to [`apply_compression`].
#[derive(Clone, Default)]
pub struct ApplyInput {
    pub ranges: Vec<CompressRange>,
    pub messages: Vec<CoreMessage>,
    pub state: CompressionState,
    pub config: Config,
    pub call_id: String,
    pub archiver: Option<Arc<dyn Archiver + Send + Sync>>,
    pub created_at: String,
    pub now: i64,
    pub count_tokens: Option<TokenCountFn>,
}

/// Outcome of [`apply_compression`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApplyResult {
    #[serde(alias = "State", deserialize_with = "de_null_default")]
    pub state: CompressionState,
    #[serde(alias = "BlocksCreated", deserialize_with = "de_null_default")]
    pub blocks_created: Vec<CompressionBlock>,
    #[serde(alias = "TokensCompressed", deserialize_with = "de_null_default")]
    pub tokens_compressed: u64,
    #[serde(alias = "Errors", deserialize_with = "de_null_default")]
    pub errors: Vec<String>,
    #[serde(alias = "Warnings", deserialize_with = "de_null_default")]
    pub warnings: Vec<String>,
    #[serde(alias = "SurvivingBlockIDs", deserialize_with = "de_null_default")]
    pub surviving_block_ids: Vec<String>,
}

struct RangeEntry<'a> {
    req: &'a CompressRange,
    resolved: Result<ResolvedRange>,
    skipped: bool,
}

/// Executes a Compress batch atomically: resolve, overlap check, size gate, in-memory block
/// assembly, durable archive persistence (with rollback on error), and state commit.
#[must_use]
pub fn apply_compression(mut input: ApplyInput) -> ApplyResult {
    ensure_maps(&mut input.state);
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut surviving = Vec::new();
    let finish = |state, errors, warnings, surviving| ApplyResult {
        state,
        errors,
        warnings,
        surviving_block_ids: surviving,
        ..ApplyResult::default()
    };
    if input.ranges.is_empty() {
        return finish(input.state, errors, warnings, surviving);
    }
    let Some(archiver) = input.archiver.take() else {
        errors.push("internal: no archiver configured; refusing to compress without a durable copy of the originals".to_owned());
        return finish(input.state, errors, warnings, surviving);
    };

    // One snapshot index for resolution, coverage, protection, and accounting.
    let rc = ResolveContext::new(&input.messages, &input.state);
    let pinned = input
        .messages
        .iter()
        .find(|m| {
            m.role == crate::types::NoaRole::User && !crate::prune::is_rendered_summary_message(m)
        })
        .map(|m| m.id.as_str());
    let mut pending = HashMap::new();
    let mut partners = HashMap::new();
    for m in &input.messages {
        if m.tool_call_id.is_empty() {
            continue;
        }
        match m.content_type {
            NoaContentType::ToolCall => {
                pending.insert(&m.tool_call_id, &m.id);
            }
            NoaContentType::ToolResult => {
                if let Some(call) = pending.remove(&m.tool_call_id) {
                    partners.insert(call, &m.id);
                    partners.insert(&m.id, call);
                }
            }
            _ => {}
        }
    }
    let (mut unknown, mut consumed, mut resolvable) = (0usize, 0usize, 0usize);
    let mut entries: Vec<RangeEntry<'_>> = Vec::with_capacity(input.ranges.len());
    for r in &input.ranges {
        let mut rr = resolve_indexed(&r.start_ref, &r.end_ref, &input.messages, &rc);
        match &mut rr {
            Ok(ok) => {
                if ok.kind == BoundaryKind::Message {
                    let (start, end) = apply_pair_boundary_adjustments(
                        ok.start_index,
                        ok.end_index,
                        &input.messages,
                    );
                    if (start, end) != (ok.start_index, ok.end_index) {
                        ok.start_index = start;
                        ok.end_index = end;
                        ok.message_ids = range_message_ids(&input.messages, start, end);
                        ok.nested_block_ids = nested_active_blocks(&rc, start, end);
                    }
                    // A parallel exchange may have non-adjacent partners. Include only
                    // the matching half, never intervening sibling calls.
                    let mut ids: HashSet<_> = ok.message_ids.iter().collect();
                    let extra: Vec<_> = ok
                        .message_ids
                        .iter()
                        .filter_map(|id| partners.get(id).copied())
                        .filter(|id| ids.insert(*id))
                        .cloned()
                        .collect();
                    ok.message_ids.extend(extra);
                }
                ok.message_ids.retain(|id| Some(id.as_str()) != pinned);
                resolvable += 1;
                warnings.append(&mut ok.warnings);
            }
            Err(NoaError::BoundaryNotFound {
                kind: BoundaryNotFoundKind::Unknown | BoundaryNotFoundKind::Invalid,
                ..
            }) => unknown += 1,
            Err(NoaError::BoundaryNotFound {
                kind: BoundaryNotFoundKind::Consumed,
                ..
            }) => consumed += 1,
            Err(_) => {}
        }
        entries.push(RangeEntry {
            req: r,
            resolved: rr,
            skipped: false,
        });
    }

    // Stage B: in-batch overlap, first come first served.
    let mut order: Vec<usize> = (0..entries.len())
        .filter(|&i| entries[i].resolved.is_ok())
        .collect();
    order.sort_by_key(|&i| entries[i].resolved.as_ref().map_or(0, |r| r.start_index));
    let mut accepted = HashSet::new();
    for i in order {
        let Ok(r) = &entries[i].resolved else {
            continue;
        };
        if r.message_ids
            .iter()
            .chain(&r.nested_block_ids)
            .any(|id| accepted.contains(id))
        {
            entries[i].skipped = true;
            warnings.push(format!(
                "Skipped range ({}..{}) — overlaps an earlier range in the batch; the earlier range takes precedence. Keep ranges disjoint.",
                entries[i].req.start_ref, entries[i].req.end_ref
            ));
            continue;
        }
        accepted.extend(r.message_ids.iter().chain(&r.nested_block_ids).cloned());
    }

    // Stage C: the atomic size gate.
    if let Some(msg) = check_size_gate(&entries, &input, &rc, unknown, consumed, resolvable) {
        errors.push(msg);
        return finish(input.state, errors, warnings, surviving);
    }

    // Stage D: build every block in memory.
    let mut working = input.state.clone();
    let pre_existing = covered_set(&input.state);
    let protection = Protection::new(&input.messages, &input.state, &input.config);
    let mut built: Vec<(CompressionBlock, String)> = Vec::new();
    for e in entries {
        let resolved = match e.resolved {
            Err(err) => {
                errors.push(err.to_string());
                continue;
            }
            Ok(_) if e.skipped => continue,
            Ok(r) => r,
        };
        let out = build_block(
            e.req,
            &resolved,
            &mut working,
            &input,
            &rc,
            &pre_existing,
            &protection,
        );
        warnings.extend(out.warnings);
        for id in out.surviving {
            if !surviving.contains(&id) {
                surviving.push(id);
            }
        }
        match out.result {
            Ok(b) => built.push(b),
            Err(err) => errors.push(err.to_string()),
        }
    }
    drop(pre_existing);
    if built.is_empty() {
        return finish(input.state, errors, warnings, surviving);
    }

    // Stage E: persist; any failure rolls the batch back.
    for idx in 0..built.len() {
        let (b, content) = &mut built[idx];
        match archiver.write(
            b.tier,
            &b.block_id,
            &b.start_ref,
            &b.end_ref,
            content.as_bytes(),
        ) {
            Ok((abs, rel)) => {
                b.archive_path = abs;
                b.archive_rel = rel;
            }
            Err(err) => {
                let failed_id = b.block_id.clone();
                for (prev, _) in &built[..idx] {
                    let _ = archiver.remove(&prev.archive_path);
                }
                errors.push(format!(
                    "Failed to archive {failed_id}: {err}. No blocks were created — the originals must be on disk before they leave the context."
                ));
                return ApplyResult {
                    state: input.state,
                    errors,
                    warnings,
                    ..ApplyResult::default()
                };
            }
        }
    }

    // Stage F: commit.
    let mut created = Vec::with_capacity(built.len());
    let mut tokens = 0u64;
    for (b, _) in built {
        working.blocks.push(b.clone());
        tokens = tokens.saturating_add(b.compressed_tokens);
        for id in &b.direct_block_ids {
            if let Some(cb) = find_block_mut(&mut working, id) {
                cb.active = false;
            }
        }
        created.push(b);
    }
    working.stats.compression_count = working
        .stats
        .compression_count
        .saturating_add(created.len() as u64);
    working.stats.tokens_compressed = working.stats.tokens_compressed.saturating_add(tokens);
    working.nudge.last_per_message_nudge_tokens = 0;
    working.nudge.last_nudge_shown_tokens = 0;
    working.nudge.last_shown_by_tier.clear();
    ApplyResult {
        state: working,
        blocks_created: created,
        tokens_compressed: tokens,
        errors,
        warnings,
        surviving_block_ids: surviving,
    }
}

/// Returns `Some(message)` when the batch fails the atomic size gate.
fn check_size_gate(
    entries: &[RangeEntry<'_>],
    input: &ApplyInput,
    rc: &ResolveContext<'_>,
    unknown: usize,
    consumed: usize,
    resolvable: usize,
) -> Option<String> {
    let min_chars = input.config.compress.min_compress_range;
    if min_chars == 0 {
        return None;
    }
    let mut total = 0usize;
    let mut has_block = false;
    for e in entries.iter().filter(|e| !e.skipped) {
        let Ok(r) = &e.resolved else {
            continue;
        };
        if r.kind == BoundaryKind::Block {
            has_block = true;
            continue;
        }
        for id in &r.message_ids {
            if let Some(m) = rc.position(id).map(|i| &input.messages[i]) {
                total = total.saturating_add(m.text.chars().count());
            }
        }
    }
    if has_block || total >= min_chars {
        return None;
    }
    let n_ranges = input.ranges.len();
    if resolvable == 0 && consumed == 0 && unknown > 0 {
        return Some(format!(
            "None of the {n_ranges} requested range(s) resolved — every ref is unknown to this session. Refs are per-session snapshots, assigned once when a message is first rendered; no compression reassigns them, so an unknown ref cannot have come from an earlier compression here. Use the refs shown in the <noa-ref> tags of the current context. {}",
            ref_gate_diagnostics(&input.state, n_ranges, unknown)
        ));
    }
    if consumed > 0 {
        return Some(format!(
            "Every requested range is already compressed — its content is covered by an active block. {} {}",
            live_hint(&input.state),
            ref_gate_diagnostics(&input.state, n_ranges, unknown)
        ));
    }
    let n = entries
        .iter()
        .filter(|e| e.resolved.is_ok() && !e.skipped)
        .count();
    Some(format!(
        "Total compressible content too small ({total} chars across {n} range(s), min {min_chars}). Combine more messages into fewer, larger ranges."
    ))
}

fn ref_gate_diagnostics(state: &CompressionState, requested: usize, unknown: usize) -> String {
    let highest = highest_used_index(&state.message_refs);
    format!(
        "[diagnostics: session highest ref={}, unknown ranges in request={unknown}/{requested}, session history={} compression(s), {} block(s)]",
        index_to_ref(highest.max(1)),
        state.stats.compression_count,
        state.blocks.len()
    )
}

fn live_hint(state: &CompressionState) -> String {
    let active = active_blocks(state);
    match (active.first(), active.last()) {
        (Some(a), Some(z)) => format!("Active blocks: {}..{}.", a.block_id, z.block_id),
        _ => String::new(),
    }
}

struct Built {
    result: Result<(CompressionBlock, String)>,
    warnings: Vec<String>,
    surviving: Vec<String>,
}

/// What no range of a batch may take out of the context.
struct Protection<'a> {
    /// Tool calls with a hard-protected message.
    calls: HashSet<&'a str>,
    /// Refs in the soft protected zone.
    recent_refs: BTreeSet<String>,
    /// Tool calls with a message in the soft protected zone.
    recent_calls: HashSet<&'a str>,
}

impl<'a> Protection<'a> {
    fn new(msgs: &'a [CoreMessage], state: &CompressionState, cfg: &Config) -> Self {
        let recent_refs = compute_protected_refs(msgs, state, cfg);
        let recent_calls = msgs
            .iter()
            .filter(|m| {
                !m.tool_call_id.is_empty()
                    && state
                        .message_refs
                        .by_raw
                        .get(&m.id)
                        .is_some_and(|r| recent_refs.contains(r))
            })
            .map(|m| m.tool_call_id.as_str())
            .collect();
        Self {
            calls: collect_protected_tool_call_ids(msgs, cfg),
            recent_refs,
            recent_calls,
        }
    }
}

/// Turns one resolved range into a compression block and its rendered archive markdown in memory.
fn build_block(
    req: &CompressRange,
    r: &ResolvedRange,
    state: &mut CompressionState,
    input: &ApplyInput,
    rc: &ResolveContext<'_>,
    pre_existing: &HashSet<&str>,
    protection: &Protection<'_>,
) -> Built {
    let msgs = &input.messages;
    let cfg = &input.config;
    let mut warnings = Vec::new();

    let count = input.count_tokens.as_ref();
    let lookup = |id: &str| rc.position(id).map(|i| &msgs[i]);

    // (2) The tier.
    let mut tier = decide_tier(r, state, cfg);
    let surviving = std::mem::take(&mut tier.surviving_block_ids);

    // (3) Effective coverage.
    let mut effective: HashSet<&str> = r.message_ids.iter().map(String::as_str).collect();
    let mut consumed_blocks: Vec<&CompressionBlock> =
        Vec::with_capacity(tier.consumed_block_ids.len());
    for id in &tier.consumed_block_ids {
        if let Some(b) = find_block(state, id) {
            effective.extend(b.effective_message_ids.iter().map(String::as_str));
            consumed_blocks.push(b);
        }
    }
    let mut direct: HashSet<&str> = effective
        .iter()
        .copied()
        .filter(|id| !pre_existing.contains(*id))
        .collect();

    // (4) Hard protection and the other half of protected exchanges.
    let hard: Vec<&str> = direct
        .iter()
        .copied()
        .filter(|id| {
            lookup(id).is_some_and(|m| is_message_protected_with_pairing(m, cfg, &protection.calls))
        })
        .collect();
    for id in hard {
        direct.remove(id);
        effective.remove(id);
    }

    // (5) The soft protected zone.
    let mut hit: Vec<&str> = Vec::new();
    let soft: Vec<&str> = direct
        .iter()
        .copied()
        .filter(|id| {
            lookup(id).is_some_and(|m| protection.recent_calls.contains(m.tool_call_id.as_str()))
                || state
                    .message_refs
                    .by_raw
                    .get(*id)
                    .is_some_and(|ref_str| protection.recent_refs.contains(ref_str.as_str()))
        })
        .collect();
    for id in soft {
        hit.push(state.message_refs.by_raw[id].as_str());
        direct.remove(id);
        effective.remove(id);
    }
    if !hit.is_empty() {
        hit.sort_unstable();
        if direct.is_empty() && consumed_blocks.is_empty() {
            let msg = format!(
                "Range is entirely within the protected zone (the last {} messages and/or the most recent user message): {}. Adjust startId/endId to older messages.",
                cfg.preserve_recent_messages,
                hit.join(", ")
            );
            return Built {
                result: Err(NoaError::invalid_input(msg)),
                warnings,
                surviving,
            };
        }
        warnings.push(format!(
            "Excluded {} protected message(s) {} from compression range (recent/last-user zone).",
            hit.len(),
            hit.join(", ")
        ));
    }

    // (6) Turn integrity.
    let withdrawn = withdraw_in(msgs, &mut direct);
    if !withdrawn.is_empty() {
        for id in &withdrawn {
            effective.remove(id.as_str());
        }
        if direct.is_empty() && consumed_blocks.is_empty() {
            return Built {
                result: Err(NoaError::invalid_input(
                    "Range would split a turn at the protected-zone boundary: a visible tool-call must keep its reasoning run (strict-echo providers reject a rebuilt request that lost it). Shrink the range to end before the turn starts, or wait until the whole turn ages out of the protected zone.",
                )),
                warnings,
                surviving,
            };
        }
        warnings.push(format!(
            "Withdrew {} message(s) to keep turn(s) intact (a visible tool-call would have lost its reasoning run).",
            withdrawn.len()
        ));
    }

    if direct.is_empty() && consumed_blocks.is_empty() {
        return Built {
            result: Err(NoaError::invalid_input("Range has no removable messages")),
            warnings,
            surviving,
        };
    }
    // (7) Nothing new.
    if r.kind != BoundaryKind::Block && direct.is_empty() && !consumed_blocks.is_empty() {
        let msg = format!(
            "Range contains no new content — it is already covered by blocks {}..{}. To consolidate them, pass their block ids as startId/endId instead.",
            consumed_blocks[0].block_id,
            consumed_blocks[consumed_blocks.len() - 1].block_id
        );
        return Built {
            result: Err(NoaError::invalid_input(msg)),
            warnings,
            surviving,
        };
    }

    // (8) The terminal-tier guard.
    if is_terminal_rewrite(&tier, direct.len(), cfg) {
        let m = cfg.tiers.max_tier;
        return Built {
            result: Err(NoaError::invalid_input(format!(
                "Tier {m} is the terminal layer — re-summarizing T{m} blocks into another T{m} block reclaims nothing. Compress a lower tier, or include new uncompressed messages in the range."
            ))),
            warnings,
            surviving,
        };
    }

    // (9) Summary validation.
    if let Err(err) = validate_summary(req, cfg, direct.len(), consumed_blocks.len()) {
        return Built {
            result: Err(err),
            warnings,
            surviving,
        };
    }

    // (10) Assemble.
    let count_fn = counter(count);
    let mut compressed = 0u64;
    for id in &direct {
        if let Some(m) = lookup(id) {
            compressed = compressed.saturating_add(count_message_tokens(m, count));
        }
    }
    for b in &consumed_blocks {
        compressed = compressed.saturating_add(count_fn(&b.summary));
    }
    let eff_ids = sorted_by_ref(&effective, &state.message_refs);
    let direct_ids = sorted_by_ref(&direct, &state.message_refs);
    let (start_ref, end_ref) = match ref_span(&eff_ids, &state.message_refs) {
        (lo, hi) if !lo.is_empty() => (lo.to_owned(), hi.to_owned()),
        _ => (req.start_ref.clone(), req.end_ref.clone()),
    };
    let next_id = state.next_block_id.max(1);
    let block_id = format!("b{next_id}");
    let entries = archive_entries_borrowed(
        msgs,
        0,
        msgs.len().saturating_sub(1),
        &direct,
        &consumed_blocks,
        state,
    );
    let content = render_archive_parts(&ArchiveRenderParts {
        block_id: &block_id,
        tier: tier.output_tier,
        session_id: &state.session_id,
        created_at: &input.created_at,
        start_ref: &start_ref,
        end_ref: &end_ref,
        topic: &req.topic,
        summary: &req.summary,
        entries: &entries,
        original_tokens: compressed,
    });
    drop(entries);
    drop(consumed_blocks);
    drop(direct);
    drop(effective);
    state.next_block_id = next_id.wrapping_add(1);

    let blk = CompressionBlock {
        block_id,
        tier: tier.output_tier,
        topic: req.topic.clone(),
        summary: req.summary.clone(),
        direct_message_ids: direct_ids,
        effective_message_ids: eff_ids,
        direct_block_ids: tier.consumed_block_ids,
        compressed_tokens: compressed,
        start_ref,
        end_ref,
        created_at: input.now,
        active: true,
        compress_call_id: input.call_id.clone(),
        ..CompressionBlock::default()
    };
    Built {
        result: Ok((blk, content)),
        warnings,
        surviving,
    }
}

fn validate_summary(
    req: &CompressRange,
    cfg: &Config,
    direct: usize,
    consumed: usize,
) -> Result<()> {
    let s = req.summary.trim();
    if s.is_empty() {
        return Err(NoaError::invalid_input(
            "Summary is empty — provide a meaningful summary of the compressed range.",
        ));
    }
    let n = s.chars().count();
    if n < cfg.compress.min_summary_length {
        return Err(NoaError::invalid_input(format!(
            "Summary too short ({n} chars, min {}). A summary this brief cannot stand in for the content it replaces.",
            cfg.compress.min_summary_length
        )));
    }
    let max_chars = req
        .summary_max_chars
        .and_then(|m| usize::try_from(m).ok())
        .filter(|&m| m > 0)
        .unwrap_or(cfg.compress.max_summary_length);
    if n > max_chars {
        return Err(NoaError::invalid_input(format!(
            "Summary too long ({n} chars, max {max_chars}). Strip noise — keep critical paths, decisions, errors, and code references. Or pass summaryMaxChars to increase the limit — don't lose critical info just to fit."
        )));
    }
    if direct == 0 && consumed == 0 {
        return Err(NoaError::invalid_input(
            "Range contains no compressible messages — all are already covered by active blocks or protected.",
        ));
    }
    Ok(())
}

fn archive_entries_borrowed<'a>(
    msgs: &'a [CoreMessage],
    start: usize,
    end: usize,
    direct: &HashSet<&str>,
    consumed: &[&'a CompressionBlock],
    state: &'a CompressionState,
) -> Vec<BorrowedArchiveEntry<'a>> {
    let by_id: HashMap<&str, &'a CompressionBlock> =
        consumed.iter().map(|&b| (b.block_id.as_str(), b)).collect();
    let end = end.min(msgs.len().saturating_sub(1));
    if start > end || msgs.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for m in &msgs[start..=end] {
        if let Some(bid) = block_id_from_summary_id(&m.id) {
            if let Some(&b) = by_id.get(bid) {
                out.push(BorrowedArchiveEntry::Block(b));
            }
            continue;
        }
        if !direct.contains(m.id.as_str()) {
            continue;
        }
        let r = state
            .message_refs
            .by_raw
            .get(&m.id)
            .map_or("", String::as_str);
        out.push(BorrowedArchiveEntry::Message(m, r));
    }
    out
}

fn sorted_by_ref(set: &HashSet<&str>, refs: &MessageRefMap) -> Vec<String> {
    let mut out: Vec<&str> = set.iter().copied().collect();
    out.sort_unstable();
    out.sort_by_key(|id| ref_index_of(id, refs));
    out.into_iter().map(str::to_owned).collect()
}

fn ref_index_of(id: &str, refs: &MessageRefMap) -> usize {
    match refs.by_raw.get(id) {
        Some(r) if r != BLOCKED_REF => ref_to_index(r).unwrap_or(MAX_REF_INDEX + 1),
        _ => MAX_REF_INDEX + 1,
    }
}

fn ref_span<'a>(ids: &[String], refs: &'a MessageRefMap) -> (&'a str, &'a str) {
    let (mut lo, mut hi) = ("", "");
    let (mut lo_n, mut hi_n) = (usize::MAX, 0usize);
    for id in ids {
        let Some(r) = refs.by_raw.get(id).filter(|r| *r != BLOCKED_REF) else {
            continue;
        };
        let Some(n) = ref_to_index(r) else {
            continue;
        };
        if n < lo_n {
            (lo_n, lo) = (n, r.as_str());
        }
        if n >= hi_n {
            (hi_n, hi) = (n, r.as_str());
        }
    }
    (lo, hi)
}

/// Input to [`rebuild_state_from_log`].
#[derive(Clone, Default)]
pub struct RebuildInput {
    pub messages: Vec<CoreMessage>,
    pub config: Config,
    pub archiver: Option<Arc<dyn Archiver + Send + Sync>>,
    pub session_id: String,
    pub archive_root: String,
    pub count_tokens: Option<TokenCountFn>,
    pub created_at: String,
    pub now: i64,
}

/// Output of [`rebuild_state_from_log`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RebuildResult {
    #[serde(alias = "State", deserialize_with = "de_null_default")]
    pub state: CompressionState,
    #[serde(alias = "Replayed", deserialize_with = "de_null_default")]
    pub replayed: usize,
    #[serde(alias = "Skipped", deserialize_with = "de_null_default")]
    pub skipped: usize,
    #[serde(alias = "Warnings", deserialize_with = "de_null_default")]
    pub warnings: Vec<String>,
}

/// Replays each successful Compress tool call in `input.messages` against the view at that point.
#[must_use]
pub fn rebuild_state_from_log(input: &RebuildInput) -> RebuildResult {
    let mut state = CompressionState::new(&input.session_id, &input.archive_root);
    let (mut replayed, mut skipped) = (0usize, 0usize);
    let mut warnings = Vec::new();
    let is_compress = |m: &CoreMessage, ct: NoaContentType| {
        m.content_type == ct && m.tool_name == COMPRESS_TOOL_NAME && !m.tool_call_id.is_empty()
    };
    let mut succeeded: HashMap<&str, bool> = HashMap::new();
    for m in input
        .messages
        .iter()
        .filter(|m| is_compress(m, NoaContentType::ToolResult))
    {
        succeeded.insert(&m.tool_call_id, panel_block_count(&m.text) > 0);
    }
    for (i, m) in input.messages.iter().enumerate() {
        if !is_compress(m, NoaContentType::ToolCall) {
            continue;
        }
        if !succeeded
            .get(m.tool_call_id.as_str())
            .copied()
            .unwrap_or(false)
        {
            skipped += 1;
            continue;
        }
        let parsed = parse_compress_args(&m.text);
        if parsed.ranges.is_empty() {
            skipped += 1;
            continue;
        }
        let turn = process_turn(ProcessTurnInput {
            messages: input.messages[..=i].to_vec(),
            state: state.clone(),
            config: input.config.clone(),
            token_count: 0,
            count_tokens: input.count_tokens.clone(),
        });
        let applied = apply_compression(ApplyInput {
            ranges: parsed.ranges,
            messages: turn.messages,
            state: turn.state,
            config: input.config.clone(),
            call_id: m.tool_call_id.clone(),
            archiver: input.archiver.clone(),
            created_at: input.created_at.clone(),
            now: input.now,
            count_tokens: input.count_tokens.clone(),
        });
        if !applied.errors.is_empty() || applied.blocks_created.is_empty() {
            skipped += 1;
            warnings.extend(applied.errors);
            continue;
        }
        state = applied.state;
        replayed += 1;
    }
    RebuildResult {
        state,
        replayed,
        skipped,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::prune::render_summary_message;
    use crate::test_support::{
        MemArchiver, asst, block, call, m, reasoning, refs_for, result, user,
    };
    use crate::types::NoaRole;

    fn cfg() -> Config {
        let mut c = Config::new(200_000);
        c.preserve_recent_messages = 0;
        c.preserve_recent_tokens = 0;
        c
    }

    fn view(
        msgs: &[CoreMessage],
        state: CompressionState,
        cfg: &Config,
    ) -> (Vec<CoreMessage>, CompressionState) {
        let t = process_turn(ProcessTurnInput {
            messages: msgs.to_vec(),
            state,
            config: cfg.clone(),
            token_count: 0,
            count_tokens: None,
        });
        (t.messages, t.state)
    }

    fn summary() -> String {
        "s".repeat(60)
    }

    fn rng(start: &str, end: &str) -> CompressRange {
        CompressRange {
            start_ref: start.into(),
            end_ref: end.into(),
            summary: summary(),
            ..CompressRange::default()
        }
    }

    fn apply(
        ranges: Vec<CompressRange>,
        messages: Vec<CoreMessage>,
        state: CompressionState,
        config: Config,
        archiver: &Arc<MemArchiver>,
    ) -> ApplyResult {
        let archiver: Arc<dyn Archiver + Send + Sync> = archiver.clone();
        apply_compression(ApplyInput {
            ranges,
            messages,
            state,
            config,
            call_id: "call-1".into(),
            archiver: Some(archiver),
            now: 42,
            ..ApplyInput::default()
        })
    }

    fn first_error(r: &ApplyResult) -> &str {
        r.errors.first().map_or("", String::as_str)
    }

    fn bulk(n: usize, chars: usize) -> Vec<CoreMessage> {
        (1..=n)
            .map(|i| asst(&format!("a{i}"), &"x".repeat(chars)))
            .collect()
    }

    #[test]
    fn archive_names() {
        assert_eq!(
            archive_file_name("b1", "m00001", "m00009"),
            "b1_m00001-m00009.md"
        );
        assert_eq!(archive_tier_dir(Tier::T2), "tier2");
    }

    #[test]
    fn render_archive_front_matter() {
        let base = ArchiveRenderInput {
            block_id: "b3".into(),
            tier: Tier::T2,
            start_ref: "m00001".into(),
            end_ref: "m00009".into(),
            summary: "line1\nline2".into(),
            original_tokens: 7,
            ..ArchiveRenderInput::default()
        };
        let out = render_archive(&base);
        assert!(out.starts_with("---\nblock: b3\ntier: 2\nrange: m00001-m00009\nmessage_count: 0\noriginal_tokens: 7\n---\n\n"), "{out}");
        assert!(!out.contains("session:") && !out.contains("created:") && !out.contains("topic:"));
        assert!(out.contains("# Archive b3 · Tier 2 · m00001–m00009\n\n"));
        assert!(out.contains("> line1\n> line2\n"));

        let with_meta = ArchiveRenderInput {
            session_id: "s".into(),
            created_at: "now".into(),
            topic: "T".into(),
            summary: "   ".into(),
            ..base.clone()
        };
        let out = render_archive(&with_meta);
        assert!(out.contains("session: s\ncreated: now\n"));
        assert!(out.contains("topic: T\n"));
        assert!(!out.contains("**Summary**"));

        let child = |rel: &str, id: &str| CompressionBlock {
            archive_rel: rel.into(),
            archive_path: "/abs".into(),
            start_ref: "m00001".into(),
            end_ref: "m00002".into(),
            ..block(id, Tier::T1, false, &[])
        };
        let with_blocks = ArchiveRenderInput {
            entries: vec![
                ArchiveEntry {
                    block: Some(Box::new(child("tier1/b1.md", "b1"))),
                    ..ArchiveEntry::default()
                },
                ArchiveEntry {
                    block: Some(Box::new(child("b2.md", "b2"))),
                    ..ArchiveEntry::default()
                },
                ArchiveEntry {
                    message: Some(Box::new(user("u", "hello"))),
                    r#ref: "m00003".into(),
                    ..ArchiveEntry::default()
                },
            ],
            ..base
        };
        let out = render_archive(&with_blocks);
        assert!(out.contains("consumed_blocks: [b1, b2]\nloose_messages: 1\n"));
        assert!(!out.contains("message_count:"));
        assert!(out.contains("## b1 · Tier 1 · m00001–m00002\n\n"));
        assert!(out.contains("> Child archive: [`tier1/b1.md`](../tier1/b1.md)\n"));
        assert!(out.contains("> Child archive: [`b2.md`](b2.md)\n"));
        assert!(out.contains("> Absolute path: `/abs`\n"));
        assert!(out.contains("### m00003 · user\n\nhello\n\n"));
    }

    #[test]
    fn render_archive_message_kinds() {
        let entry = |msg: CoreMessage, r: &str| ArchiveEntry {
            message: Some(Box::new(msg)),
            r#ref: r.into(),
            ..ArchiveEntry::default()
        };
        let out = render_archive(&ArchiveRenderInput {
            entries: vec![
                entry(user("u", "hi"), ""),
                entry(reasoning("r"), "m00001"),
                entry(call("c", "X", "Bash", "{\"cmd\":\"ls\"}"), "m00002"),
                entry(result("t", "X", "", "out\n"), "m00003"),
            ],
            ..ArchiveRenderInput::default()
        });
        assert!(out.contains("## (unaddressed) · user\n\nhi\n\n"));
        assert!(out.contains("## m00001 · assistant · thinking\n\nthinking\n\n"));
        assert!(out.contains(
            "## m00002 · assistant · tool_use · Bash\n\n```json\n{\"cmd\":\"ls\"}\n```\n\n"
        ));
        assert!(out.contains("## m00003 · tool_result · tool\n\n```\nout\n```\n\n"));
    }

    #[test]
    fn fence_escalation() {
        let mut b = String::new();
        write_fenced(&mut b, "a ``` b", "");
        assert_eq!(b, "````\na ``` b\n````\n\n");
        let mut b = String::new();
        write_fenced(&mut b, "x\n", "json");
        assert_eq!(b, "```json\nx\n```\n\n");
    }

    #[test]
    fn validate_summary_rules() {
        let c = Config::new(200_000);
        let req = |s: &str, max: Option<i64>| CompressRange {
            summary: s.into(),
            summary_max_chars: max,
            ..CompressRange::default()
        };
        let err = validate_summary(&req("  ", None), &c, 1, 0).unwrap_err();
        assert_matches!(err, NoaError::InvalidInput(_));
        assert_eq!(err.boundary_not_found_kind(), None);
        assert_eq!(
            err.to_string(),
            "Summary is empty — provide a meaningful summary of the compressed range."
        );
        assert_eq!(
            validate_summary(&req(&"s".repeat(49), None), &c, 1, 0)
                .unwrap_err()
                .to_string(),
            "Summary too short (49 chars, min 50). A summary this brief cannot stand in for the content it replaces."
        );
        assert!(validate_summary(&req(&"s".repeat(50), None), &c, 1, 0).is_ok());
        assert!(validate_summary(&req(&"é".repeat(50), None), &c, 1, 0).is_ok());
        assert!(
            validate_summary(&req(&"s".repeat(20_001), None), &c, 1, 0)
                .unwrap_err()
                .to_string()
                .starts_with("Summary too long (20001 chars, max 20000). ")
        );
        assert!(
            validate_summary(&req(&"s".repeat(101), Some(100)), &c, 1, 0)
                .unwrap_err()
                .to_string()
                .starts_with("Summary too long (101 chars, max 100). ")
        );
        for fallback in [Some(0), Some(-5)] {
            assert!(validate_summary(&req(&"s".repeat(20_000), fallback), &c, 1, 0).is_ok());
            assert!(validate_summary(&req(&"s".repeat(20_001), fallback), &c, 1, 0).is_err());
        }
        assert_eq!(
            validate_summary(&req(&"s".repeat(50), None), &c, 0, 0)
                .unwrap_err()
                .to_string(),
            "Range contains no compressible messages — all are already covered by active blocks or protected."
        );
        assert!(validate_summary(&req(&"s".repeat(50), None), &c, 0, 1).is_ok());
    }

    #[test]
    fn sorted_by_ref_and_span() {
        let mut refs = MessageRefMap::default();
        refs.by_raw.insert("b".into(), "m00002".into());
        refs.by_raw.insert("a".into(), "m00005".into());
        refs.by_raw.insert("p".into(), BLOCKED_REF.into());
        let set: HashSet<&str> = ["x", "b", "a", "p", "c"].into_iter().collect();
        let sorted = sorted_by_ref(&set, &refs);
        assert_eq!(sorted, ["b", "a", "c", "p", "x"]);
        assert_eq!(ref_span(&sorted, &refs), ("m00002", "m00005"));
        assert_eq!(ref_span(&["p".to_owned()], &refs), ("", ""));
    }

    #[test]
    fn apply_no_ranges_and_requires_archiver() {
        let (msgs, st) = view(&bulk(2, 10), CompressionState::default(), &cfg());
        let r = apply(vec![], msgs.clone(), st.clone(), cfg(), &Arc::default());
        assert_eq!(r.state, st);
        assert!(r.blocks_created.is_empty());
        assert!(r.errors.is_empty());

        let r = apply_compression(ApplyInput {
            ranges: vec![rng("m00001", "m00002")],
            messages: msgs,
            state: st.clone(),
            config: cfg(),
            ..ApplyInput::default()
        });
        assert!(first_error(&r).starts_with("internal: no archiver configured"));
        assert_eq!(r.state, st);
    }

    #[test]
    fn size_gate_unknown_refs() {
        let (msgs, st) = view(&[user("a", "hi")], CompressionState::default(), &cfg());
        let r = apply(
            vec![rng("m00099", "m00099")],
            msgs.clone(),
            st.clone(),
            cfg(),
            &Arc::default(),
        );
        let e = first_error(&r);
        assert!(
            e.starts_with("None of the 1 requested range(s) resolved — every ref is unknown"),
            "{e}"
        );
        assert!(e.contains("[diagnostics: session highest ref=m00001, unknown ranges in request=1/1, session history=0 compression(s), 0 block(s)]"));

        let mut no_gate = cfg();
        no_gate.compress.min_compress_range = 0;
        let r = apply(
            vec![rng("m00099", "m00099")],
            msgs,
            st,
            no_gate,
            &Arc::default(),
        );
        assert_eq!(r.errors, vec!["m00099 does not exist in this session"]);
        assert!(r.blocks_created.is_empty());
    }

    #[test]
    fn size_gate_too_small() {
        let (msgs, st) = view(&bulk(2, 100), CompressionState::default(), &cfg());
        let r = apply(
            vec![rng("m00001", "m00002")],
            msgs,
            st,
            cfg(),
            &Arc::default(),
        );
        assert_eq!(
            first_error(&r),
            "Total compressible content too small (200 chars across 1 range(s), min 5000). Combine more messages into fewer, larger ranges."
        );
    }

    #[test]
    fn size_gate_consumed() {
        let mut no_gate = cfg();
        no_gate.compress.min_compress_range = 0;
        let orig = vec![
            user("u", "q"),
            asst("a", "x"),
            asst("b", "y"),
            asst("c", "z"),
        ];
        let (msgs, st) = view(&orig, CompressionState::default(), &no_gate);
        let arch = Arc::new(MemArchiver::default());
        let first = apply(vec![rng("m00002", "m00003")], msgs, st, no_gate, &arch);
        assert!(first.errors.is_empty());

        let (msgs, st) = view(&orig, first.state, &cfg());
        let r = apply(vec![rng("m00002", "m00002")], msgs, st, cfg(), &arch);
        assert!(first_error(&r).starts_with(
            "Every requested range is already compressed — its content is covered by an active block. Active blocks: b1..b1. [diagnostics: session highest ref=m00004, unknown ranges in request=0/1, session history=1 compression(s), 1 block(s)]"
        ), "{}", first_error(&r));
    }

    #[test]
    fn apply_happy_path() {
        let orig = vec![
            user("u", "q"),
            asst("a1", &"x".repeat(3000)),
            asst("a2", &"y".repeat(3000)),
            user("u2", "z"),
        ];
        let (msgs, mut st) = view(&orig, CompressionState::default(), &cfg());
        st.nudge.last_per_message_nudge_tokens = 9;
        st.nudge.last_nudge_shown_tokens = 9;
        st.nudge.last_shown_by_tier.insert(Tier::T2, 9);
        let arch = Arc::new(MemArchiver::default());
        let r = apply(vec![rng("m00002", "m00003")], msgs, st, cfg(), &arch);
        assert!(r.errors.is_empty());
        assert_eq!(r.blocks_created.len(), 1);
        let b = &r.blocks_created[0];
        assert_eq!((b.block_id.as_str(), b.tier), ("b1", Tier::T1));
        assert_eq!(
            (b.start_ref.as_str(), b.end_ref.as_str()),
            ("m00002", "m00003")
        );
        let want_ids = vec!["a1".to_owned(), "a2".to_owned()];
        assert_eq!(b.direct_message_ids, want_ids);
        assert_eq!(b.effective_message_ids, want_ids);
        assert_eq!(b.compressed_tokens, 1500);
        assert_eq!(r.tokens_compressed, 1500);
        assert_eq!(
            (b.created_at, b.compress_call_id.as_str(), b.active),
            (42, "call-1", true)
        );
        assert_eq!(b.archive_path, "/mem/b1_m00002-m00003.md");
        assert_eq!(b.archive_rel, "tier1/b1_m00002-m00003.md");

        let s = &r.state;
        assert_eq!(s.stats.compression_count, 1);
        assert_eq!(s.stats.tokens_compressed, 1500);
        assert_eq!(s.next_block_id, 2);
        assert_eq!(s.nudge.last_per_message_nudge_tokens, 0);
        assert_eq!(s.nudge.last_nudge_shown_tokens, 0);
        assert!(s.nudge.last_shown_by_tier.is_empty());
        assert_eq!(s.blocks, r.blocks_created);

        let writes = arch.writes.lock().unwrap();
        assert_eq!(writes.len(), 1);
        let (tier, id, start, end, content) = &writes[0];
        assert_eq!(
            (*tier, id.as_str(), start.as_str(), end.as_str()),
            (Tier::T1, "b1", "m00002", "m00003")
        );
        assert!(String::from_utf8_lossy(content).contains("# Archive b1 · Tier 1 · m00002–m00003"));
    }

    #[test]
    fn batch_pairs_are_atomic_and_disjoint() {
        let original = vec![
            user("u", "task"),
            call("a", "A", "Bash", "unique-A"),
            call("b", "B", "Bash", "unique-B"),
            result("ra", "A", "Bash", &"x".repeat(6100)),
            result("rb", "B", "Bash", "body-B"),
        ];
        let (msgs, st) = view(&original, CompressionState::default(), &cfg());
        for ranges in [
            vec![rng("m00004", "m00004")],
            vec![rng("m00002", "m00002"), rng("m00004", "m00004")],
            vec![rng("m00004", "m00004"), rng("m00002", "m00002")],
        ] {
            let arch = Arc::new(MemArchiver::default());
            let r = apply(ranges, msgs.clone(), st.clone(), cfg(), &arch);
            assert_eq!(r.blocks_created.len(), 1, "{:?}", r.errors);
            assert_eq!(r.blocks_created[0].direct_message_ids, ["a", "ra"]);
            assert!(
                String::from_utf8_lossy(&arch.writes.lock().unwrap()[0].4).contains("unique-A")
            );
            let (after, _) = view(&original, r.state, &cfg());
            assert!(after.iter().any(|m| m.id == "b") && after.iter().any(|m| m.id == "rb"));
        }
    }

    #[test]
    fn indexed_ranges_scale_with_coverage() {
        use crate::boundaries::LOOKUPS;
        for n in [64, 128, 256] {
            for start in [1, n - 7] {
                let (msgs, state) = view(&bulk(n, 800), CompressionState::default(), &cfg());
                LOOKUPS.set(0);
                let r = apply(
                    vec![rng(&format!("m{start:05}"), &format!("m{n:05}"))],
                    msgs,
                    state,
                    cfg(),
                    &Arc::default(),
                );
                let covered = n - start + 1;
                assert_eq!(r.blocks_created[0].direct_message_ids.len(), covered);
                eprintln!("N={n} D={covered} indexed lookups={}", LOOKUPS.get());
                assert!(LOOKUPS.get() <= 4 * covered);
            }
        }
    }

    #[test]
    fn pinned_prompt_is_not_compressible() {
        let (msgs, st) = view(
            &[
                user("p", &"x".repeat(12000)),
                asst("a", "ok"),
                user("u", "next"),
            ],
            CompressionState::default(),
            &cfg(),
        );
        let r = apply(
            vec![rng("m00001", "m00001")],
            msgs,
            st,
            cfg(),
            &Arc::default(),
        );
        assert!(r.blocks_created.is_empty());
    }

    #[test]
    fn overlap_first_by_start_order() {
        let mut c = cfg();
        c.compress.min_compress_range = 0;
        let (msgs, st) = view(&bulk(7, 100), CompressionState::default(), &c);
        let r = apply(
            vec![rng("m00003", "m00006"), rng("m00001", "m00004")],
            msgs,
            st,
            c,
            &Arc::default(),
        );
        assert_eq!(r.blocks_created.len(), 1);
        assert_eq!(
            (
                r.blocks_created[0].start_ref.as_str(),
                r.blocks_created[0].end_ref.as_str()
            ),
            ("m00001", "m00004")
        );
        assert_eq!(
            r.warnings,
            vec![
                "Skipped range (m00003..m00006) — overlaps an earlier range in the batch; the earlier range takes precedence. Keep ranges disjoint."
            ]
        );
    }

    #[test]
    fn archive_failure_rolls_back() {
        let mut c = cfg();
        c.compress.min_compress_range = 0;
        let (msgs, st) = view(&bulk(4, 100), CompressionState::default(), &c);
        let arch = Arc::new(MemArchiver {
            fail_on: Some(1),
            ..MemArchiver::default()
        });
        let r = apply(
            vec![rng("m00001", "m00002"), rng("m00003", "m00004")],
            msgs,
            st.clone(),
            c,
            &arch,
        );
        assert_eq!(*arch.removed.lock().unwrap(), ["/mem/b1_m00001-m00002.md"]);
        assert!(r.blocks_created.is_empty());
        assert_eq!(r.state, st);
        let e = first_error(&r);
        assert!(e.starts_with("Failed to archive b2: "), "{e}");
        assert!(e.contains(
            "No blocks were created — the originals must be on disk before they leave the context."
        ));
    }

    #[test]
    fn preserve_result_keeps_call() {
        let mut c = cfg();
        c.compress.min_compress_range = 0;
        c.preserve_recent_messages = 1;
        let (msgs, st) = view(
            &[
                user("u", "q"),
                call("a", "X", "Report", "{}"),
                result("r", "X", "Report", &"x".repeat(5200)),
            ],
            CompressionState::default(),
            &c,
        );
        let r = apply(
            vec![rng("m00003", "m00003")],
            msgs.clone(),
            st,
            c.clone(),
            &Arc::default(),
        );
        assert!(first_error(&r).contains("protected zone"));
        assert!(r.blocks_created.is_empty());
        let (after, _) = view(&msgs, r.state, &c);
        assert_eq!(after, msgs);
    }
    #[test]
    fn protected_zone() {
        let mut c = cfg();
        c.compress.min_compress_range = 0;
        c.preserve_recent_messages = 2;
        let (msgs, st) = view(&bulk(6, 100), CompressionState::default(), &c);
        let r = apply(
            vec![rng("m00005", "m00006")],
            msgs.clone(),
            st.clone(),
            c.clone(),
            &Arc::default(),
        );
        assert_eq!(
            first_error(&r),
            "Range is entirely within the protected zone (the last 2 messages and/or the most recent user message): m00005, m00006. Adjust startId/endId to older messages."
        );

        let r = apply(vec![rng("m00003", "m00006")], msgs, st, c, &Arc::default());
        assert_eq!(
            r.warnings,
            vec![
                "Excluded 2 protected message(s) m00005, m00006 from compression range (recent/last-user zone)."
            ]
        );
        let b = &r.blocks_created[0];
        assert_eq!(b.direct_message_ids, vec!["a3", "a4"]);
        assert_eq!(
            (b.start_ref.as_str(), b.end_ref.as_str()),
            ("m00003", "m00004")
        );
    }

    #[test]
    fn hard_protected_messages_excluded() {
        let mut c = cfg();
        c.compress.min_compress_range = 0;
        let orig = vec![
            asst("a1", "x"),
            call("cc", "C", COMPRESS_TOOL_NAME, "{}"),
            result("cr", "C", "", "ok"),
            asst("a2", "y"),
        ];
        let (msgs, st) = view(&orig, CompressionState::default(), &c);
        assert_eq!(st.message_refs.by_raw["cc"], BLOCKED_REF);
        let r = apply(vec![rng("m00001", "m00003")], msgs, st, c, &Arc::default());
        let b = &r.blocks_created[0];
        assert_eq!(b.direct_message_ids, vec!["a1", "a2"]);
    }

    #[test]
    fn tier2_consolidation() {
        let mut no_gate = cfg();
        no_gate.compress.min_compress_range = 0;
        let mut orig = vec![user("u", "q")];
        orig.extend(bulk(4, 1000));
        orig.push(asst("end", "fin"));
        let (msgs, st) = view(&orig, CompressionState::default(), &no_gate);
        let arch = Arc::new(MemArchiver::default());
        let first = apply(
            vec![rng("m00002", "m00003"), rng("m00004", "m00005")],
            msgs,
            st,
            no_gate,
            &arch,
        );
        assert_eq!(first.blocks_created.len(), 2);

        let (msgs, st) = view(&orig, first.state, &cfg());
        let r = apply(vec![rng("b1", "b2")], msgs, st, cfg(), &arch);
        assert!(r.errors.is_empty());
        let b = &r.blocks_created[0];
        assert_eq!((b.block_id.as_str(), b.tier), ("b3", Tier::T2));
        assert_eq!(b.direct_block_ids, vec!["b1", "b2"]);
        assert_eq!(
            b.compressed_tokens,
            2 * crate::tokenize::default_count_tokens(&summary())
        );
        assert_eq!(b.effective_message_ids.len(), 4);
        let active: Vec<(&str, bool)> = r
            .state
            .blocks
            .iter()
            .map(|b| (b.block_id.as_str(), b.active))
            .collect();
        assert_eq!(active, [("b1", false), ("b2", false), ("b3", true)]);
    }

    #[test]
    fn terminal_guard() {
        let t3 = CompressionBlock {
            summary: summary(),
            ..block("b1", Tier::T3, true, &["a1"])
        };
        let mut st = refs_for(&[user("u", "q"), asst("a1", "x"), asst("a2", "y")]);
        st.blocks = vec![t3.clone()];
        let msgs = vec![user("u", "q"), render_summary_message(&t3), asst("a2", "y")];
        let r = apply(vec![rng("b1", "b1")], msgs, st, cfg(), &Arc::default());
        assert_eq!(
            first_error(&r),
            "Tier 3 is the terminal layer — re-summarizing T3 blocks into another T3 block reclaims nothing. Compress a lower tier, or include new uncompressed messages in the range."
        );
    }

    fn log(args: &str, result_text: Option<&str>) -> Vec<CoreMessage> {
        let mut msgs = vec![
            user("u", "q"),
            asst("a1", &"x".repeat(1000)),
            asst("a2", &"y".repeat(1000)),
            call("call", "c1", COMPRESS_TOOL_NAME, args),
        ];
        if let Some(t) = result_text {
            msgs.push(result("res", "c1", COMPRESS_TOOL_NAME, t));
        }
        msgs.push(m("after", NoaRole::User, NoaContentType::Text, "next"));
        msgs
    }

    fn rebuild(msgs: Vec<CoreMessage>) -> RebuildResult {
        let mut c = cfg();
        c.compress.min_compress_range = 0;
        let archiver: Arc<dyn Archiver + Send + Sync> = Arc::new(MemArchiver::default());
        rebuild_state_from_log(&RebuildInput {
            messages: msgs,
            config: c,
            archiver: Some(archiver),
            session_id: "s".into(),
            archive_root: "/a".into(),
            ..RebuildInput::default()
        })
    }

    #[test]
    fn rebuild_state_from_log_cases() {
        let args = serde_json::json!({
            "content": [{"startId": "m00002", "endId": "m00003", "summary": summary()}]
        })
        .to_string();
        let ok = "▣ noa | 1 block created\nb1(T1)=m00002–m00003";

        let r = rebuild(log(&args, Some(ok)));
        assert_eq!((r.replayed, r.skipped), (1, 0));
        assert_eq!(r.state.blocks.len(), 1);
        assert_eq!(r.state.blocks[0].compress_call_id, "c1");
        assert_eq!(r.state.session_id, "s");
        assert!(r.warnings.is_empty());

        let r = rebuild(log(&args, None));
        assert_eq!((r.replayed, r.skipped), (0, 1));
        let r = rebuild(log(&args, Some("▣ noa | 0 blocks created")));
        assert_eq!((r.replayed, r.skipped), (0, 1));
        let r = rebuild(log("not json", Some(ok)));
        assert_eq!((r.replayed, r.skipped), (0, 1));

        let bad = serde_json::json!({
            "content": [{"startId": "m00099", "endId": "m00099", "summary": summary()}]
        })
        .to_string();
        let r = rebuild(log(&bad, Some(ok)));
        assert_eq!((r.replayed, r.skipped), (0, 1));
        assert_eq!(r.warnings, vec!["m00099 does not exist in this session"]);
        assert!(r.state.blocks.is_empty());
    }

    #[test]
    fn compress_structs_serde_snake_and_legacy() {
        let entry = ArchiveEntry {
            block: None,
            message: Some(Box::new(user("u1", "hello"))),
            r#ref: "m00001".into(),
        };
        let snake = serde_json::to_string(&entry).unwrap();
        assert!(snake.contains("\"ref\":\"m00001\""), "{snake}");
        assert_eq!(serde_json::from_str::<ArchiveEntry>(&snake).unwrap(), entry);

        let legacy_entry = r#"{"Block":null,"Message":{"ID":"u1","Role":"user","ContentType":"text","Text":"hello"},"Ref":"m00001"}"#;
        assert_eq!(
            serde_json::from_str::<ArchiveEntry>(legacy_entry).unwrap(),
            entry
        );

        let legacy_apply = r#"{"State":null,"BlocksCreated":null,"TokensCompressed":42,"Errors":["oops"],"Warnings":null,"SurvivingBlockIDs":["b2"]}"#;
        let ar: ApplyResult = serde_json::from_str(legacy_apply).unwrap();
        assert_eq!(ar.tokens_compressed, 42);
        assert_eq!(ar.errors, vec!["oops"]);
        assert!(ar.warnings.is_empty());
        assert_eq!(ar.surviving_block_ids, vec!["b2"]);

        let legacy_rebuild = r#"{"State":null,"Replayed":2,"Skipped":1,"Warnings":null}"#;
        let rr: RebuildResult = serde_json::from_str(legacy_rebuild).unwrap();
        assert_eq!((rr.replayed, rr.skipped), (2, 1));
        assert!(rr.warnings.is_empty());
    }
}
