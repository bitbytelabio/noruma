//! Ports `compress.go`, `archive.go` and `RebuildStateFromLog` (`rebuild.go`): turning a
//! Compress call into blocks and archives, and replaying the calls from the log.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fmt::Write as _;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::boundaries::{
    BOUNDARY_BLOCK, BOUNDARY_MESSAGE, BoundaryNotFoundError, NOT_FOUND_CONSUMED, NOT_FOUND_INVALID,
    NOT_FOUND_UNKNOWN, ResolveContext, ResolvedRange, apply_pair_boundary_adjustments, decide_tier,
    is_terminal_rewrite, nested_active_blocks, range_message_ids, resolve_boundaries, withdraw_in,
};
use super::panel::panel_block_count;
use super::parse::parse_compress_args;
use super::pipeline::{ProcessTurnInput, process_turn};
use super::recommend::compute_protected_refs;
use super::refs::{
    active_blocks, allocate_block_id, block_id_from_summary_id, clone_state,
    collect_protected_tool_call_ids, covered_set, ensure_maps, find_block, find_block_mut,
    highest_used_index, index_to_ref, is_message_protected_with_pairing, ref_to_index,
};
use super::tokenize::{count_message_tokens, counter};
use super::types::{
    BLOCKED_REF, COMPRESS_TOOL_NAME, CT_REASONING, CT_TOOL_CALL, CT_TOOL_RESULT, CompressionBlock,
    CompressionState, Config, CoreMessage, MAX_REF_INDEX, MessageRefMap, Tier, TokenCountFn,
    create_initial_state, nil_if_empty, rune_len, sl,
};

/// The error an [`Archiver`] returns.
pub type ArchiveError = Box<dyn Error + Send + Sync>;

/// Mirrors `Archiver`: the host's durable storage for a block's originals.
pub trait Archiver {
    /// Stores `content` atomically; returns the absolute path and the path relative to the
    /// archive root.
    fn write(
        &self,
        tier: Tier,
        block_id: &str,
        start_ref: &str,
        end_ref: &str,
        content: &[u8],
    ) -> Result<(String, String), ArchiveError>;
    /// Deletes an archive (rollback of a failed batch).
    fn remove(&self, abs: &str) -> Result<(), ArchiveError>;
}

/// Mirrors `ArchiveEntry`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchiveEntry {
    #[serde(rename = "Block")]
    pub block: Option<Box<CompressionBlock>>,
    #[serde(rename = "Message")]
    pub message: Option<Box<CoreMessage>>,
    #[serde(rename = "Ref")]
    pub r#ref: String,
}

/// Mirrors `ArchiveRenderInput`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchiveRenderInput {
    #[serde(rename = "BlockID")]
    pub block_id: String,
    #[serde(rename = "Tier")]
    pub tier: Tier,
    #[serde(rename = "SessionID")]
    pub session_id: String,
    #[serde(rename = "CreatedAt")]
    pub created_at: String,
    #[serde(rename = "StartRef")]
    pub start_ref: String,
    #[serde(rename = "EndRef")]
    pub end_ref: String,
    #[serde(rename = "Topic")]
    pub topic: String,
    #[serde(rename = "Summary")]
    pub summary: String,
    #[serde(rename = "Entries")]
    pub entries: Option<Vec<ArchiveEntry>>,
    #[serde(rename = "OriginalTokens")]
    pub original_tokens: i64,
}

/// Renders the markdown of one archive file, content verbatim.
pub fn render_archive(input: &ArchiveRenderInput) -> String {
    let mut b = String::new();
    let entries = sl(&input.entries);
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
    let mut msg_count = 0;
    let mut consumed = Vec::new();
    for e in entries {
        if let Some(blk) = &e.block {
            consumed.push(blk.block_id.as_str());
        } else if e.message.is_some() {
            msg_count += 1;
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
    for e in entries {
        if let Some(blk) = &e.block {
            write_block_entry(&mut b, blk);
        } else if let Some(m) = &e.message {
            write_message_entry(&mut b, m, &e.r#ref, level);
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
        let link = if blk.archive_rel.contains('/') {
            format!("../{}", blk.archive_rel)
        } else {
            blk.archive_rel.clone()
        };
        let _ = writeln!(b, "> Child archive: [`{}`]({link})", blk.archive_rel);
    }
    if !blk.archive_path.is_empty() {
        let _ = writeln!(b, "> Absolute path: `{}`", blk.archive_path);
    }
    b.push('\n');
}

fn write_message_entry(b: &mut String, m: &CoreMessage, r: &str, level: &str) {
    let label = if r.is_empty() { "(unaddressed)" } else { r };
    match m.content_type.as_str() {
        CT_REASONING => {
            let _ = write!(b, "{level} {label} · {} · thinking\n\n", m.role);
            b.push_str(&m.text);
            b.push_str("\n\n");
        }
        CT_TOOL_CALL => {
            let _ = write!(
                b,
                "{level} {label} · {} · tool_use · {}\n\n",
                m.role, m.tool_name
            );
            write_fenced(b, &m.text, "json");
        }
        CT_TOOL_RESULT => {
            let name = if m.tool_name.is_empty() {
                "tool"
            } else {
                &m.tool_name
            };
            let _ = write!(b, "{level} {label} · tool_result · {name}\n\n");
            write_fenced(b, &m.text, "");
        }
        _ => {
            let _ = write!(b, "{level} {label} · {}\n\n", m.role);
            b.push_str(&m.text);
            b.push_str("\n\n");
        }
    }
}

fn write_fenced(b: &mut String, body: &str, lang: &str) {
    let mut fence = "```".to_owned();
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

/// Mirrors `ArchiveFileName`.
pub fn archive_file_name(block_id: &str, start_ref: &str, end_ref: &str) -> String {
    format!("{block_id}_{start_ref}-{end_ref}.md")
}

/// Mirrors `ArchiveTierDir`.
pub fn archive_tier_dir(t: Tier) -> String {
    format!("tier{t}")
}

/// Mirrors `CompressRange`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressRange {
    #[serde(rename = "StartRef")]
    pub start_ref: String,
    #[serde(rename = "EndRef")]
    pub end_ref: String,
    #[serde(rename = "Summary")]
    pub summary: String,
    #[serde(rename = "Topic")]
    pub topic: String,
    #[serde(rename = "SummaryMaxChars")]
    pub summary_max_chars: Option<i64>,
}

/// Mirrors `ApplyInput`.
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

/// Mirrors `ApplyResult`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApplyResult {
    #[serde(rename = "State")]
    pub state: CompressionState,
    #[serde(rename = "BlocksCreated")]
    pub blocks_created: Option<Vec<CompressionBlock>>,
    #[serde(rename = "TokensCompressed")]
    pub tokens_compressed: i64,
    #[serde(rename = "Errors")]
    pub errors: Option<Vec<String>>,
    #[serde(rename = "Warnings")]
    pub warnings: Option<Vec<String>>,
    #[serde(rename = "SurvivingBlockIDs")]
    pub surviving_block_ids: Option<Vec<String>>,
}

struct RangeEntry<'a> {
    req: &'a CompressRange,
    resolved: Result<ResolvedRange, BoundaryNotFoundError>,
    skipped: bool,
}

/// Mirrors `ApplyCompression`: resolve, overlap check, atomic size gate, build in memory,
/// write every archive, then commit.
pub fn apply_compression(mut input: ApplyInput) -> ApplyResult {
    ensure_maps(&mut input.state);
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut surviving = Vec::new();
    let finish = |state, errors, warnings, surviving| ApplyResult {
        state,
        errors: nil_if_empty(errors),
        warnings: nil_if_empty(warnings),
        surviving_block_ids: nil_if_empty(surviving),
        ..ApplyResult::default()
    };
    if input.ranges.is_empty() {
        return finish(input.state, errors, warnings, surviving);
    }
    let Some(archiver) = input.archiver.clone() else {
        errors.push("internal: no archiver configured; refusing to compress without a durable copy of the originals".to_owned());
        return finish(input.state, errors, warnings, surviving);
    };
    let count = input.count_tokens.clone();

    // Stage A: resolve.
    let (mut unknown, mut consumed, mut resolvable) = (0i64, 0i64, 0i64);
    let mut entries: Vec<RangeEntry<'_>> = Vec::with_capacity(input.ranges.len());
    for r in &input.ranges {
        let rr = resolve_boundaries(&r.start_ref, &r.end_ref, &input.messages, &input.state);
        match &rr {
            Ok(ok) => {
                resolvable += 1;
                warnings.extend(sl(&ok.warnings).iter().cloned());
            }
            Err(e) if e.kind == NOT_FOUND_UNKNOWN || e.kind == NOT_FOUND_INVALID => unknown += 1,
            Err(e) if e.kind == NOT_FOUND_CONSUMED => consumed += 1,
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
    let start_of = |e: &RangeEntry<'_>| e.resolved.as_ref().map(|r| r.start_index).unwrap_or(0);
    order.sort_by_key(|&i| start_of(&entries[i]));
    let mut accepted_max = -1i64;
    for i in order {
        let (si, ei) = match &entries[i].resolved {
            Ok(r) => (r.start_index, r.end_index),
            Err(_) => continue,
        };
        if si <= accepted_max {
            entries[i].skipped = true;
            warnings.push(format!(
                "Skipped range ({}..{}) — overlaps an earlier range in the batch; the earlier range takes precedence. Keep ranges disjoint.",
                entries[i].req.start_ref, entries[i].req.end_ref
            ));
            continue;
        }
        if ei > accepted_max {
            accepted_max = ei;
        }
    }

    // Stage C: the atomic size gate.
    if let Some(msg) = check_size_gate(&entries, &input, unknown, consumed, resolvable) {
        errors.push(msg);
        return finish(input.state, errors, warnings, surviving);
    }

    // Stage D: build every block in memory.
    let mut working = clone_state(&input.state);
    let pre_existing: HashSet<String> = covered_set(&input.state)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut built: Vec<(CompressionBlock, String)> = Vec::new();
    for e in &entries {
        let resolved = match &e.resolved {
            Err(err) => {
                errors.push(err.msg.clone());
                continue;
            }
            Ok(_) if e.skipped => continue,
            Ok(r) => r,
        };
        let out = build_block(
            e.req,
            resolved,
            &mut working,
            &input,
            count.as_ref(),
            &pre_existing,
        );
        warnings.extend(out.warnings);
        for id in sl(&out.surviving) {
            if !surviving.contains(id) {
                surviving.push(id.clone());
            }
        }
        match out.result {
            Ok(b) => built.push(b),
            Err(msg) => errors.push(msg),
        }
    }
    if built.is_empty() {
        return finish(input.state, errors, warnings, surviving);
    }

    // Stage E: persist; any failure rolls the batch back.
    let mut written: Vec<String> = Vec::new();
    for (b, content) in &mut built {
        match archiver.write(
            b.tier,
            &b.block_id,
            &b.start_ref,
            &b.end_ref,
            content.as_bytes(),
        ) {
            Ok((abs, rel)) => {
                b.archive_path = abs.clone();
                b.archive_rel = rel;
                written.push(abs);
            }
            Err(err) => {
                for p in &written {
                    let _ = archiver.remove(p);
                }
                errors.push(format!(
                    "Failed to archive {}: {err}. No blocks were created — the originals must be on disk before they leave the context.",
                    b.block_id
                ));
                return ApplyResult {
                    state: input.state,
                    errors: nil_if_empty(errors),
                    warnings: nil_if_empty(warnings),
                    ..ApplyResult::default()
                };
            }
        }
    }

    // Stage F: commit.
    let mut created = Vec::with_capacity(built.len());
    let mut tokens = 0i64;
    for (b, _) in built {
        working.blocks.get_or_insert_with(Vec::new).push(b.clone());
        tokens = tokens.wrapping_add(b.compressed_tokens);
        for id in b.direct_blocks() {
            if let Some(cb) = find_block_mut(&mut working, id) {
                cb.active = false;
            }
        }
        created.push(b);
    }
    working.stats.compression_count = working
        .stats
        .compression_count
        .wrapping_add(created.len() as i64);
    working.stats.tokens_compressed = working.stats.tokens_compressed.wrapping_add(tokens);
    working.nudge.last_per_message_nudge_tokens = 0;
    working.nudge.last_nudge_shown_tokens = 0;
    working.nudge.last_shown_by_tier = BTreeMap::new();
    ApplyResult {
        state: working,
        blocks_created: Some(created),
        tokens_compressed: tokens,
        errors: nil_if_empty(errors),
        warnings: nil_if_empty(warnings),
        surviving_block_ids: nil_if_empty(surviving),
    }
}

/// Mirrors `checkSizeGate`: `Some(message)` when the batch is rejected.
fn check_size_gate(
    entries: &[RangeEntry<'_>],
    input: &ApplyInput,
    unknown: i64,
    consumed: i64,
    resolvable: i64,
) -> Option<String> {
    let min_chars = input.config.compress.min_compress_range;
    if min_chars <= 0 {
        return None;
    }
    let mut total = 0i64;
    let mut has_block = false;
    for e in entries.iter().filter(|e| !e.skipped) {
        let Ok(r) = &e.resolved else {
            continue;
        };
        if r.kind == BOUNDARY_BLOCK {
            has_block = true;
            continue;
        }
        for id in sl(&r.message_ids) {
            if let Some(m) = find_message(&input.messages, id) {
                total = total.wrapping_add(rune_len(&m.text));
            }
        }
    }
    if has_block || total >= min_chars {
        return None;
    }
    let n_ranges = input.ranges.len() as i64;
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

fn ref_gate_diagnostics(state: &CompressionState, requested: i64, unknown: i64) -> String {
    let highest = highest_used_index(&state.message_refs);
    format!(
        "[diagnostics: session highest ref={}, unknown ranges in request={unknown}/{requested}, session history={} compression(s), {} block(s)]",
        index_to_ref(highest.max(1)),
        state.stats.compression_count,
        state.blocks().len()
    )
}

fn live_hint(state: &CompressionState) -> String {
    let active = active_blocks(state);
    match (active.first(), active.last()) {
        (Some(a), Some(z)) => format!("Active blocks: {}..{}.", a.block_id, z.block_id),
        _ => String::new(),
    }
}

pub(crate) fn find_message<'a>(msgs: &'a [CoreMessage], id: &str) -> Option<&'a CoreMessage> {
    msgs.iter().find(|m| m.id == id)
}

struct Built {
    result: Result<(CompressionBlock, String), String>,
    warnings: Vec<String>,
    surviving: Option<Vec<String>>,
}

/// Mirrors `buildBlock`: one resolved range into a block and its archive, in memory.
fn build_block(
    req: &CompressRange,
    r: &ResolvedRange,
    state: &mut CompressionState,
    input: &ApplyInput,
    count: Option<&TokenCountFn>,
    pre_existing: &HashSet<String>,
) -> Built {
    let msgs = &input.messages;
    let cfg = &input.config;
    let mut warnings = Vec::new();

    // (1) Pair widening for message ranges.
    let (mut start, mut end) = (r.start_index, r.end_index);
    let mut message_ids = r.message_ids.clone();
    let mut nested = r.nested_block_ids.clone();
    if r.kind == BOUNDARY_MESSAGE {
        let (ns, ne) = apply_pair_boundary_adjustments(start, end, msgs);
        if ns != start || ne != end {
            (start, end) = (ns, ne);
            message_ids = range_message_ids(msgs, start, end);
            let rc = ResolveContext::new(msgs, state);
            nested = nested_active_blocks(&rc, start, end);
        }
    }
    let adjusted = ResolvedRange {
        start_index: start,
        end_index: end,
        kind: r.kind.clone(),
        message_ids: message_ids.clone(),
        nested_block_ids: nested,
        warnings: None,
    };

    // (2) The tier.
    let tier = decide_tier(&adjusted, state, cfg);
    let surviving = tier.surviving_block_ids.clone();
    let fail = |warnings, msg: String| Built {
        result: Err(msg),
        warnings,
        surviving: surviving.clone(),
    };

    // (3) Effective coverage.
    let mut effective: HashSet<String> = sl(&message_ids).iter().cloned().collect();
    let mut consumed_blocks = Vec::new();
    for id in sl(&tier.consumed_block_ids) {
        if let Some(b) = find_block(state, id) {
            effective.extend(b.effective().iter().cloned());
            consumed_blocks.push(b.clone());
        }
    }
    let mut direct: HashSet<String> = effective
        .iter()
        .filter(|id| !pre_existing.contains(*id))
        .cloned()
        .collect();

    // (4) Hard protection and the other half of protected exchanges.
    let protected_calls = collect_protected_tool_call_ids(msgs, cfg);
    let hard: Vec<String> = direct
        .iter()
        .filter(|id| {
            find_message(msgs, id)
                .is_some_and(|m| is_message_protected_with_pairing(m, cfg, &protected_calls))
        })
        .cloned()
        .collect();
    for id in &hard {
        direct.remove(id);
        effective.remove(id);
    }

    // (5) The soft protected zone.
    let protected_refs = compute_protected_refs(msgs, state, cfg);
    let mut hit = Vec::new();
    let soft: Vec<String> = direct
        .iter()
        .filter(|id| {
            state
                .message_refs
                .by_raw
                .get(*id)
                .is_some_and(|r| protected_refs.get(r).copied().unwrap_or(false))
        })
        .cloned()
        .collect();
    for id in soft {
        hit.push(state.message_refs.by_raw[&id].clone());
        direct.remove(&id);
        effective.remove(&id);
    }
    if !hit.is_empty() {
        hit.sort();
        if direct.is_empty() && consumed_blocks.is_empty() {
            return fail(
                warnings,
                format!(
                    "Range is entirely within the protected zone (the last {} messages and/or the most recent user message): {}. Adjust startId/endId to older messages.",
                    cfg.preserve_recent_messages,
                    hit.join(", ")
                ),
            );
        }
        warnings.push(format!(
            "Excluded {} protected message(s) {} from compression range (recent/last-user zone).",
            hit.len(),
            hit.join(", ")
        ));
    }

    // (6) Turn integrity.
    if let Some(withdrawn) = withdraw_in(msgs, &mut direct) {
        for id in &withdrawn {
            effective.remove(id);
        }
        if direct.is_empty() && consumed_blocks.is_empty() {
            return fail(warnings, "Range would split a turn at the protected-zone boundary: a visible tool-call must keep its reasoning run (strict-echo providers reject a rebuilt request that lost it). Shrink the range to end before the turn starts, or wait until the whole turn ages out of the protected zone.".to_owned());
        }
        warnings.push(format!(
            "Withdrew {} message(s) to keep turn(s) intact (a visible tool-call would have lost its reasoning run).",
            withdrawn.len()
        ));
    }

    // (7) Nothing new.
    if r.kind != BOUNDARY_BLOCK && direct.is_empty() && !consumed_blocks.is_empty() {
        return fail(
            warnings,
            format!(
                "Range contains no new content — it is already covered by blocks {}..{}. To consolidate them, pass their block ids as startId/endId instead.",
                consumed_blocks[0].block_id,
                consumed_blocks[consumed_blocks.len() - 1].block_id
            ),
        );
    }

    // (8) The terminal-tier guard.
    if is_terminal_rewrite(&tier, direct.len() as i64, cfg) {
        let m = cfg.tiers.max_tier;
        return fail(
            warnings,
            format!(
                "Tier {m} is the terminal layer — re-summarizing T{m} blocks into another T{m} block reclaims nothing. Compress a lower tier, or include new uncompressed messages in the range."
            ),
        );
    }

    // (9) Summary validation.
    if let Err(msg) = validate_summary(req, cfg, direct.len(), consumed_blocks.len()) {
        return fail(warnings, msg);
    }

    // (10) Assemble.
    let count_fn = counter(count);
    let mut compressed = 0i64;
    for id in &direct {
        if let Some(m) = find_message(msgs, id) {
            compressed = compressed.wrapping_add(count_message_tokens(m, count));
        }
    }
    for b in &consumed_blocks {
        compressed = compressed.wrapping_add(count_fn(&b.summary));
    }
    let eff_ids = sorted_by_ref(&effective, &state.message_refs);
    let direct_ids = sorted_by_ref(&direct, &state.message_refs);
    let (mut start_ref, mut end_ref) = ref_span(&eff_ids, &state.message_refs);
    if start_ref.is_empty() {
        (start_ref, end_ref) = (req.start_ref.clone(), req.end_ref.clone());
    }
    let block_id = allocate_block_id(state);
    let content = super::compress::render_archive(&ArchiveRenderInput {
        block_id: block_id.clone(),
        tier: tier.output_tier,
        session_id: state.session_id.clone(),
        created_at: input.created_at.clone(),
        start_ref: start_ref.clone(),
        end_ref: end_ref.clone(),
        topic: req.topic.clone(),
        summary: req.summary.clone(),
        entries: archive_entries(msgs, start, end, &direct, &consumed_blocks, state),
        original_tokens: compressed,
    });
    let blk = CompressionBlock {
        block_id,
        tier: tier.output_tier,
        topic: req.topic.clone(),
        summary: req.summary.clone(),
        direct_message_ids: Some(direct_ids),
        effective_message_ids: Some(eff_ids),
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

/// Mirrors `validateSummary`.
fn validate_summary(
    req: &CompressRange,
    cfg: &Config,
    direct: usize,
    consumed: usize,
) -> Result<(), String> {
    let s = req.summary.trim();
    if s.is_empty() {
        return Err(
            "Summary is empty — provide a meaningful summary of the compressed range.".to_owned(),
        );
    }
    let n = rune_len(s);
    if n < cfg.compress.min_summary_length {
        return Err(format!(
            "Summary too short ({n} chars, min {}). A summary this brief cannot stand in for the content it replaces.",
            cfg.compress.min_summary_length
        ));
    }
    let max_chars = match req.summary_max_chars {
        Some(m) if m > 0 => m,
        _ => cfg.compress.max_summary_length,
    };
    if n > max_chars {
        return Err(format!(
            "Summary too long ({n} chars, max {max_chars}). Strip noise — keep critical paths, decisions, errors, and code references. Or pass summaryMaxChars to increase the limit — don't lose critical info just to fit."
        ));
    }
    if direct == 0 && consumed == 0 {
        return Err("Range contains no compressible messages — all are already covered by active blocks or protected.".to_owned());
    }
    Ok(())
}

/// Mirrors `archiveEntries`: the range in view order.
fn archive_entries(
    msgs: &[CoreMessage],
    start: i64,
    end: i64,
    direct: &HashSet<String>,
    consumed: &[CompressionBlock],
    state: &CompressionState,
) -> Option<Vec<ArchiveEntry>> {
    let by_id: HashMap<&str, &CompressionBlock> =
        consumed.iter().map(|b| (b.block_id.as_str(), b)).collect();
    let mut out = Vec::new();
    let mut i = start;
    while i <= end && i < msgs.len() as i64 {
        let m = &msgs[i as usize];
        i += 1;
        if let Some(bid) = block_id_from_summary_id(&m.id) {
            if let Some(b) = by_id.get(bid) {
                out.push(ArchiveEntry {
                    block: Some(Box::new((*b).clone())),
                    ..ArchiveEntry::default()
                });
            }
            continue;
        }
        if !direct.contains(&m.id) {
            continue;
        }
        out.push(ArchiveEntry {
            message: Some(Box::new(m.clone())),
            r#ref: state
                .message_refs
                .by_raw
                .get(&m.id)
                .cloned()
                .unwrap_or_default(),
            ..ArchiveEntry::default()
        });
    }
    nil_if_empty(out)
}

/// Mirrors `sortedByRef`. Go starts from a map's random order, so ids of equal rank (no ref)
/// would come out in any order; the port puts them in id order (ADR-024).
fn sorted_by_ref(set: &HashSet<String>, refs: &MessageRefMap) -> Vec<String> {
    let mut out: Vec<String> = set.iter().cloned().collect();
    out.sort();
    out.sort_by_key(|id| ref_index_of(id, refs));
    out
}

fn ref_index_of(id: &str, refs: &MessageRefMap) -> i64 {
    match refs.by_raw.get(id) {
        Some(r) if r != BLOCKED_REF => ref_to_index(r).unwrap_or(MAX_REF_INDEX + 1),
        _ => MAX_REF_INDEX + 1,
    }
}

/// Mirrors `refSpan`: the block's actual coverage.
fn ref_span(ids: &[String], refs: &MessageRefMap) -> (String, String) {
    let (mut lo, mut hi) = (String::new(), String::new());
    let (mut lo_n, mut hi_n) = (MAX_REF_INDEX + 1, -1);
    for id in ids {
        let Some(r) = refs.by_raw.get(id).filter(|r| *r != BLOCKED_REF) else {
            continue;
        };
        let Some(n) = ref_to_index(r) else {
            continue;
        };
        if n < lo_n {
            (lo_n, lo) = (n, r.clone());
        }
        if n > hi_n {
            (hi_n, hi) = (n, r.clone());
        }
    }
    (lo, hi)
}

/// Mirrors `RebuildInput`.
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

/// Mirrors `RebuildResult`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RebuildResult {
    #[serde(rename = "State")]
    pub state: CompressionState,
    #[serde(rename = "Replayed")]
    pub replayed: i64,
    #[serde(rename = "Skipped")]
    pub skipped: i64,
    #[serde(rename = "Warnings")]
    pub warnings: Option<Vec<String>>,
}

/// Mirrors `RebuildStateFromLog`: replays each successful Compress call against the view as it
/// was at that point.
pub fn rebuild_state_from_log(input: &RebuildInput) -> RebuildResult {
    let mut state = create_initial_state(&input.session_id, &input.archive_root);
    let (mut replayed, mut skipped) = (0, 0);
    let mut warnings = Vec::new();
    let is_compress = |m: &CoreMessage, ct: &str| {
        m.content_type == ct && m.tool_name == COMPRESS_TOOL_NAME && !m.tool_call_id.is_empty()
    };
    let mut succeeded: HashMap<&str, bool> = HashMap::new();
    for m in input
        .messages
        .iter()
        .filter(|m| is_compress(m, CT_TOOL_RESULT))
    {
        succeeded.insert(&m.tool_call_id, panel_block_count(&m.text) > 0);
    }
    for (i, m) in input.messages.iter().enumerate() {
        if !is_compress(m, CT_TOOL_CALL) {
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
        let ranges = parsed.ranges.unwrap_or_default();
        if ranges.is_empty() {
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
            ranges,
            messages: turn.messages.unwrap_or_default(),
            state: turn.state,
            config: input.config.clone(),
            call_id: m.tool_call_id.clone(),
            archiver: input.archiver.clone(),
            created_at: input.created_at.clone(),
            now: input.now,
            count_tokens: input.count_tokens.clone(),
        });
        if applied.errors.is_some() || applied.blocks_created.is_none() {
            skipped += 1;
            warnings.extend(applied.errors.unwrap_or_default());
            continue;
        }
        state = applied.state;
        replayed += 1;
    }
    RebuildResult {
        state,
        replayed,
        skipped,
        warnings: nil_if_empty(warnings),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prune::render_summary_message;
    use crate::test_support::{
        MemArchiver, asst, block, call, m, reasoning, refs_for, result, user,
    };
    use crate::types::{CT_TEXT, ROLE_USER, default_config};

    fn cfg() -> Config {
        let mut c = default_config(200_000);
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
        (t.messages.unwrap_or_default(), t.state)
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
        r.errors
            .as_deref()
            .and_then(<[String]>::first)
            .map_or("", String::as_str)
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
        assert_eq!(archive_tier_dir(2), "tier2");
    }

    #[test]
    fn render_archive_front_matter() {
        let base = ArchiveRenderInput {
            block_id: "b3".into(),
            tier: 2,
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
            ..block(id, 1, false, &[])
        };
        let with_blocks = ArchiveRenderInput {
            entries: Some(vec![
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
            ]),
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
            entries: Some(vec![
                entry(user("u", "hi"), ""),
                entry(reasoning("r"), "m00001"),
                entry(call("c", "X", "Bash", "{\"cmd\":\"ls\"}"), "m00002"),
                entry(result("t", "X", "", "out\n"), "m00003"),
            ]),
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
        let c = default_config(200_000);
        let req = |s: &str, max: Option<i64>| CompressRange {
            summary: s.into(),
            summary_max_chars: max,
            ..CompressRange::default()
        };
        assert_eq!(
            validate_summary(&req("  ", None), &c, 1, 0).unwrap_err(),
            "Summary is empty — provide a meaningful summary of the compressed range."
        );
        assert_eq!(
            validate_summary(&req(&"s".repeat(49), None), &c, 1, 0).unwrap_err(),
            "Summary too short (49 chars, min 50). A summary this brief cannot stand in for the content it replaces."
        );
        assert!(validate_summary(&req(&"s".repeat(50), None), &c, 1, 0).is_ok());
        assert!(validate_summary(&req(&"é".repeat(50), None), &c, 1, 0).is_ok());
        assert!(
            validate_summary(&req(&"s".repeat(20_001), None), &c, 1, 0)
                .unwrap_err()
                .starts_with("Summary too long (20001 chars, max 20000). ")
        );
        assert!(
            validate_summary(&req(&"s".repeat(101), Some(100)), &c, 1, 0)
                .unwrap_err()
                .starts_with("Summary too long (101 chars, max 100). ")
        );
        for fallback in [Some(0), Some(-5)] {
            assert!(validate_summary(&req(&"s".repeat(20_000), fallback), &c, 1, 0).is_ok());
            assert!(validate_summary(&req(&"s".repeat(20_001), fallback), &c, 1, 0).is_err());
        }
        assert_eq!(
            validate_summary(&req(&"s".repeat(50), None), &c, 0, 0).unwrap_err(),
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
        let set: HashSet<String> = ["x", "b", "a", "p", "c"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let sorted = sorted_by_ref(&set, &refs);
        assert_eq!(sorted, ["b", "a", "c", "p", "x"]);
        assert_eq!(
            ref_span(&sorted, &refs),
            ("m00002".to_owned(), "m00005".to_owned())
        );
        assert_eq!(
            ref_span(&["p".to_owned()], &refs),
            (String::new(), String::new())
        );
    }

    #[test]
    fn apply_no_ranges_and_requires_archiver() {
        let (msgs, st) = view(&bulk(2, 10), CompressionState::default(), &cfg());
        let r = apply(vec![], msgs.clone(), st.clone(), cfg(), &Arc::default());
        assert_eq!(r.state, st);
        assert_eq!((r.blocks_created, r.errors), (None, None));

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
        assert_eq!(
            r.errors,
            Some(vec!["m00099 does not exist in this session".to_owned()])
        );
        assert_eq!(r.blocks_created, None);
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
        assert_eq!(first.errors, None);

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
        st.nudge.last_shown_by_tier.insert(2, 9);
        let arch = Arc::new(MemArchiver::default());
        let r = apply(vec![rng("m00002", "m00003")], msgs, st, cfg(), &arch);
        assert_eq!(r.errors, None);
        let created = r.blocks_created.unwrap();
        assert_eq!(created.len(), 1);
        let b = &created[0];
        assert_eq!((b.block_id.as_str(), b.tier), ("b1", 1));
        assert_eq!(
            (b.start_ref.as_str(), b.end_ref.as_str()),
            ("m00002", "m00003")
        );
        let want_ids = Some(vec!["a1".to_owned(), "a2".to_owned()]);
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
        assert_eq!(s.blocks(), &created[..]);

        let writes = arch.writes.lock().unwrap();
        assert_eq!(writes.len(), 1);
        let (tier, id, start, end, content) = &writes[0];
        assert_eq!(
            (*tier, id.as_str(), start.as_str(), end.as_str()),
            (1, "b1", "m00002", "m00003")
        );
        assert!(String::from_utf8_lossy(content).contains("# Archive b1 · Tier 1 · m00002–m00003"));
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
        let created = r.blocks_created.unwrap();
        assert_eq!(created.len(), 1);
        assert_eq!(
            (created[0].start_ref.as_str(), created[0].end_ref.as_str()),
            ("m00001", "m00004")
        );
        assert_eq!(
            r.warnings,
            Some(vec!["Skipped range (m00003..m00006) — overlaps an earlier range in the batch; the earlier range takes precedence. Keep ranges disjoint.".to_owned()])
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
        assert_eq!(r.blocks_created, None);
        assert_eq!(r.state, st);
        let e = first_error(&r);
        assert!(e.starts_with("Failed to archive b2: "), "{e}");
        assert!(e.contains(
            "No blocks were created — the originals must be on disk before they leave the context."
        ));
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
            Some(vec!["Excluded 2 protected message(s) m00005, m00006 from compression range (recent/last-user zone).".to_owned()])
        );
        let b = &r.blocks_created.unwrap()[0];
        assert_eq!(
            b.direct_message_ids,
            Some(vec!["a3".to_owned(), "a4".to_owned()])
        );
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
        let b = &r.blocks_created.unwrap()[0];
        assert_eq!(
            b.direct_message_ids,
            Some(vec!["a1".to_owned(), "a2".to_owned()])
        );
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
        assert_eq!(first.blocks_created.as_ref().map(Vec::len), Some(2));

        let (msgs, st) = view(&orig, first.state, &cfg());
        let r = apply(vec![rng("b1", "b2")], msgs, st, cfg(), &arch);
        assert_eq!(r.errors, None);
        let b = &r.blocks_created.unwrap()[0];
        assert_eq!((b.block_id.as_str(), b.tier), ("b3", 2));
        assert_eq!(
            b.direct_block_ids,
            Some(vec!["b1".to_owned(), "b2".to_owned()])
        );
        assert_eq!(
            b.compressed_tokens,
            2 * crate::tokenize::default_count_tokens(&summary())
        );
        assert_eq!(b.effective_message_ids.as_ref().map(Vec::len), Some(4));
        let active: Vec<(&str, bool)> = r
            .state
            .blocks()
            .iter()
            .map(|b| (b.block_id.as_str(), b.active))
            .collect();
        assert_eq!(active, [("b1", false), ("b2", false), ("b3", true)]);
    }

    #[test]
    fn terminal_guard() {
        let t3 = CompressionBlock {
            summary: summary(),
            ..block("b1", 3, true, &["a1"])
        };
        let mut st = refs_for(&[user("u", "q"), asst("a1", "x"), asst("a2", "y")]);
        st.blocks = Some(vec![t3.clone()]);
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
        msgs.push(m("after", ROLE_USER, CT_TEXT, "next"));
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
        assert_eq!(r.state.blocks().len(), 1);
        assert_eq!(r.state.blocks()[0].compress_call_id, "c1");
        assert_eq!(r.state.session_id, "s");
        assert_eq!(r.warnings, None);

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
        assert_eq!(
            r.warnings,
            Some(vec!["m00099 does not exist in this session".to_owned()])
        );
        assert!(r.state.blocks().is_empty());
    }
}
