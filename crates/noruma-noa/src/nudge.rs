//! Ports `nudge.go` and `nudgetext.go`: whether to ask the model to compress, and the text it
//! reads.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::panel::format_tokens;
use super::prompts::{
    COMPRESS_PHILOSOPHY, DEFAULT_EFFICIENCY_NOTE, DEFAULT_EMERGENCY_HEADER, DEFAULT_T2_GUIDANCE,
    DEFAULT_T3_GUIDANCE, HOW_TO_COMPRESS_RULES, SECTION_COMPRESS_TOOL, SECTION_MULTI_TIER,
    SECTION_WHEN_NOT_TO_COMPRESS, SECTION_WHEN_TO_COMPRESS, SectionOverride, TIER2_RULES,
    TIER3_RULES,
};
use super::recommend::{Recommendation, active_block_spans, build_recommendation};
use super::refs::{clone_state, ref_to_index};
use super::tokenize::{counter, default_count_tokens};
use super::types::{
    BlockSpan, CT_TOOL_CALL, CT_TOOL_RESULT, CompressionBlock, CompressionState, Config,
    CoreMessage, NodeFunc, NudgeBreakdown, NudgeConfig, NudgeDecision, PipelineNode,
    ProtectedRange, RangeInfo, SUMMARY_HEADER, TRUNCATION_MARKER, Tier, TokenCountFn, nil_if_empty,
    round_half_up, sl,
};

fn resolve_adaptive_growth(limit: i64, n: &NudgeConfig) -> i64 {
    if limit <= 0 {
        return n.growth_floor;
    }
    n.growth_cap.min(
        n.growth_floor
            .max(round_half_up(limit as f64 * n.growth_ratio)),
    )
}

fn growth_floor_of(adaptive: i64, n: &NudgeConfig) -> i64 {
    n.min_growth_floor
        .max((n.min_growth_ratio * adaptive as f64) as i64)
}

/// Mirrors `NudgeGrowthFloor`.
pub fn nudge_growth_floor(cfg: &Config) -> i64 {
    growth_floor_of(
        resolve_adaptive_growth(cfg.model_context_limit, &cfg.nudge),
        &cfg.nudge,
    )
}

/// Mirrors `DecideNudgeInput`.
#[derive(Clone, Default)]
pub struct DecideNudgeInput {
    pub messages: Vec<CoreMessage>,
    pub state: CompressionState,
    pub config: Config,
    pub token_count: i64,
    pub recommendation: Recommendation,
    pub count_tokens: Option<TokenCountFn>,
    pub truncated_count: i64,
}

#[derive(Clone, Default)]
struct TierPending {
    pending: i64,
    count: i64,
    blocks: Vec<CompressionBlock>,
}

/// Index 1..=3 by tier; 0 is unused.
type Tiers = [TierPending; 4];

/// Mirrors `DecideNudge`: two bands, pressure (no growth gate) and efficiency (cadence-gated).
pub fn decide_nudge(input: &DecideNudgeInput) -> NudgeDecision {
    let cfg = &input.config;
    let count = input.count_tokens.as_ref();
    let limit = cfg.model_context_limit;
    let usage = if limit > 0 {
        input.token_count as f64 / limit as f64
    } else {
        0.0
    };
    let adaptive = resolve_adaptive_growth(limit, &cfg.nudge);
    let floor = growth_floor_of(adaptive, &cfg.nudge);
    let min_ben = cfg.min_pressure_benefit();
    let over_limit = usage >= cfg.nudge.max_context_limit_pct;
    let emergency = usage >= cfg.nudge.emergency_threshold_pct;

    let baseline = input.state.nudge.last_per_message_nudge_tokens;
    let mut growth_ref = input.state.nudge.last_nudge_shown_tokens;
    if growth_ref == 0 {
        growth_ref = if baseline > 0 {
            baseline
        } else {
            input.token_count
        };
    }
    let growth_since = input.token_count.wrapping_sub(growth_ref);
    let tiers = compute_tier_pending(input, count);

    let mut d = NudgeDecision {
        context_usage: usage,
        compressible_ranges: input.recommendation.compressible_ranges.clone(),
        protected_ranges: input.recommendation.protected_ranges.clone(),
        active_block_spans: Some(active_block_spans(&input.state)),
        context_breakdown: Some(compute_context_breakdown(&input.messages, count)),
        truncated_count: input.truncated_count,
        breakdown: NudgeBreakdown {
            usage,
            growth: growth_since,
            growth_reference: growth_ref,
            growth_floor: floor,
            adaptive_growth: adaptive,
            over_limit,
            emergency,
            min_pressure_benefit: min_ben,
            pending_t1: tiers[1].pending,
            pending_t2: tiers[2].pending,
            pending_t3: tiers[3].pending,
            count_t1: tiers[2].count,
            count_t2: tiers[3].count,
        },
        ..NudgeDecision::default()
    };
    if over_limit || emergency {
        decide_pressure(&mut d, &tiers, cfg, min_ben);
        return d;
    }
    let first_sight = input.state.nudge.last_nudge_shown_tokens == 0
        && baseline == 0
        && usage >= cfg.nudge.min_context_limit_pct
        && tiers[1].pending.max(tiers[2].pending.max(tiers[3].pending)) >= adaptive;
    if !(first_sight || growth_since >= floor) {
        d.reason = format!(
            "below cadence: grew {growth_since} of {floor} since last nudge; {}",
            pending_summary(&tiers)
        );
        return d;
    }
    decide_growth(&mut d, input, &tiers, cfg, adaptive, floor);
    d
}

fn decide_pressure(d: &mut NudgeDecision, tiers: &Tiers, cfg: &Config, min_ben: i64) {
    let candidates: &[usize] = if cfg.tiers.enabled { &[1, 2, 3] } else { &[1] };
    let (mut best, mut best_pending) = (0usize, -1i64);
    for &t in candidates {
        if tiers[t].pending > best_pending {
            (best, best_pending) = (t, tiers[t].pending);
        }
    }
    let pct = format!("{:.0}", d.context_usage * 100.0);
    if best_pending < min_ben {
        d.reason = format!(
            "pressure at {pct}% but best tier reclaims only {} (< {min_ben} minimum benefit); {}",
            best_pending.max(0),
            pending_summary(tiers)
        );
        return;
    }
    d.should_inject = true;
    d.tier = best as Tier;
    if best >= 2 {
        d.tier_target_blocks = nil_if_empty(tiers[best].blocks.clone());
    }
    d.reason = format!(
        "pressure at {pct}%: tier {best} reclaims {best_pending}; {}",
        pending_summary(tiers)
    );
}

fn decide_growth(
    d: &mut NudgeDecision,
    input: &DecideNudgeInput,
    tiers: &Tiers,
    cfg: &Config,
    adaptive: i64,
    floor: i64,
) {
    let tier2_threshold = round_half_up(adaptive as f64 * cfg.nudge.tier2_growth_multiplier);
    let usage_floor = cfg.nudge.min_context_limit_pct;
    let t2_count_ready =
        tiers[2].count >= cfg.tiers.tier2_trigger && d.context_usage >= usage_floor;
    let t3_count_ready =
        tiers[3].count >= cfg.tiers.tier3_trigger && d.context_usage >= usage_floor;
    let summary = pending_summary(tiers);
    if tiers[1].pending >= adaptive {
        d.should_inject = true;
        d.tier = 1;
        d.reason = format!(
            "growth: tier 1 has {} pending (>= {adaptive}); {summary}",
            tiers[1].pending
        );
        return;
    }
    if cfg.tiers.enabled {
        let t2 = t2_count_ready
            || (tiers[2].pending >= tier2_threshold && tiers[2].pending > tiers[1].pending);
        let t3 = t3_count_ready
            || (tiers[3].pending >= tier2_threshold
                && tiers[3].pending > tiers[2].pending
                && tiers[3].pending > tiers[1].pending);
        for (t, ready) in [(2usize, t2), (3, t3)] {
            if !ready {
                continue;
            }
            if tier_cadence_ready(&input.state, t as Tier, input.token_count, floor) {
                d.should_inject = true;
                d.tier = t as Tier;
                d.tier_target_blocks = nil_if_empty(tiers[t].blocks.clone());
                d.reason = format!(
                    "growth: tier {t} ready ({} block(s), {} pending); {summary}",
                    tiers[t].count, tiers[t].pending
                );
            } else {
                d.reason = format!("blocked: T{t} (cadence); {summary}");
            }
            return;
        }
    }
    d.reason = format!("growth ready but no tier qualifies; {summary}");
}

fn tier_cadence_ready(state: &CompressionState, tier: Tier, token_count: i64, floor: i64) -> bool {
    let last = state
        .nudge
        .last_shown_by_tier
        .get(&tier)
        .copied()
        .unwrap_or(0);
    last == 0 || token_count.wrapping_sub(last) >= floor
}

fn compute_tier_pending(input: &DecideNudgeInput, count: Option<&TokenCountFn>) -> Tiers {
    let count = counter(count);
    let mut out: Tiers = Default::default();
    for r in sl(&input.recommendation.compressible_ranges) {
        if r.chars >= input.config.compress.min_compress_range {
            out[1].pending = out[1].pending.wrapping_add(r.tokens);
        }
    }
    for (tier, of) in [(2usize, 1), (3, 2)] {
        for b in input
            .state
            .blocks()
            .iter()
            .filter(|b| b.active && b.tier == of)
        {
            out[tier].pending = out[tier].pending.wrapping_add(count(&b.summary));
            out[tier].count += 1;
            out[tier].blocks.push(b.clone());
        }
    }
    out
}

fn pending_summary(tiers: &Tiers) -> String {
    format!(
        "ready: T1({})/T2({})/T3({})",
        format_tokens(tiers[1].pending),
        format_tokens(tiers[2].pending),
        format_tokens(tiers[3].pending)
    )
}

/// Mirrors `ComputeContextBreakdown`: every message adds to one bucket (created even at 0).
pub fn compute_context_breakdown(
    msgs: &[CoreMessage],
    count: Option<&TokenCountFn>,
) -> BTreeMap<String, i64> {
    let count = counter(count);
    let mut out = BTreeMap::new();
    for m in msgs {
        let n = count(&m.text);
        let key = if m.text.starts_with(SUMMARY_HEADER) {
            "summaries"
        } else if m.content_type == CT_TOOL_CALL || m.content_type == CT_TOOL_RESULT {
            "tool"
        } else if m.text.contains("```") {
            "code"
        } else {
            "text"
        };
        let v: &mut i64 = out.entry(key.to_owned()).or_default();
        *v = v.wrapping_add(n);
    }
    out
}

/// Mirrors `nudgeInjectNode`.
pub(crate) fn nudge_inject_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "nudge-inject",
        enabled: None,
        run: |mut io, ctx| {
            let msgs = sl(&io.messages);
            let rec = build_recommendation(msgs, &io.state, &ctx.config, ctx.count_tokens.as_ref());
            let d = decide_nudge(&DecideNudgeInput {
                messages: msgs.to_vec(),
                state: io.state.clone(),
                config: ctx.config.clone(),
                token_count: ctx.token_count,
                recommendation: rec,
                count_tokens: ctx.count_tokens.clone(),
                truncated_count: io.truncated_count,
            });
            let mut state = clone_state(&io.state);
            stamp_nudge(&mut state, &ctx.config, ctx.token_count, &d);
            io.state = state;
            if d.should_inject {
                io.nudge = Some(d);
            }
            io
        },
    })
}

fn stamp_nudge(state: &mut CompressionState, cfg: &Config, token_count: i64, d: &NudgeDecision) {
    let baseline = state.nudge.last_per_message_nudge_tokens;
    let g = resolve_adaptive_growth(cfg.model_context_limit, &cfg.nudge);
    if baseline > 0 && token_count < baseline.wrapping_sub(g) {
        state.nudge.last_per_message_nudge_tokens = token_count;
        state.nudge.last_nudge_shown_tokens = 0;
        state.nudge.last_shown_by_tier = BTreeMap::new();
    }
    if state.nudge.last_per_message_nudge_tokens == 0 {
        state.nudge.last_per_message_nudge_tokens = token_count;
    }
    if d.should_inject {
        state.nudge.last_nudge_shown_tokens = token_count;
        if d.tier != 0 {
            state.nudge.last_shown_by_tier.insert(d.tier, token_count);
        }
    }
}

/// Mirrors `NudgeVoice`.
pub type NudgeVoice = String;
/// Mirrors `VoiceGentle`.
pub const VOICE_GENTLE: &str = "gentle";
/// Mirrors `VoiceEmergency`.
pub const VOICE_EMERGENCY: &str = "emergency";

/// Mirrors `NudgeSections`: tone and framing a host may replace.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeSections {
    #[serde(rename = "EfficiencyNote")]
    pub efficiency_note: SectionOverride,
    #[serde(rename = "EmergencyHeader")]
    pub emergency_header: SectionOverride,
    #[serde(rename = "T2Guidance")]
    pub t2_guidance: SectionOverride,
    #[serde(rename = "T3Guidance")]
    pub t3_guidance: SectionOverride,
}

fn truncation_notice(n: i64) -> String {
    format!(
        "{n} tool result(s) were mechanically truncated to keep this request valid — look for\n\"{TRUNCATION_MARKER}\". Do NOT re-run those tools: that re-inflates the\ncontext you are about to overflow. Compress instead. The truncation is applied only\nto what is sent, never to the stored history, so it is undone automatically once\nusage drops back below the threshold."
    )
}

fn section_or<'a>(o: &'a SectionOverride, def: &'a str) -> &'a str {
    o.as_deref().unwrap_or(def)
}

/// Mirrors `RenderNudgeText`: the voice and the message the model reads.
pub fn render_nudge_text(d: &NudgeDecision, s: &NudgeSections) -> (NudgeVoice, String) {
    let breakdown = format_breakdown(d);
    let block_map = format_block_map(sl(&d.active_block_spans));
    let is_emergency = d.breakdown.emergency || d.breakdown.over_limit;
    if d.tier >= 2 {
        return render_tier_nudge(d, s, &breakdown, is_emergency);
    }
    if is_emergency {
        return (
            VOICE_EMERGENCY.into(),
            render_emergency_nudge(d, s, &breakdown, &block_map),
        );
    }
    (
        VOICE_GENTLE.into(),
        render_gentle_nudge(d, s, &breakdown, &block_map),
    )
}

fn render_tier_nudge(
    d: &NudgeDecision,
    s: &NudgeSections,
    breakdown: &str,
    is_emergency: bool,
) -> (NudgeVoice, String) {
    let is_t2 = d.tier == 2;
    let word = if is_t2 {
        "DISTILLATION"
    } else {
        "CONDENSATION"
    };
    let (voice, trigger) = if is_emergency {
        (
            VOICE_EMERGENCY,
            format!(
                "[EMERGENCY — TIER {} {word}] Context limit reached — distill NOW into a denser summary to reclaim tokens.",
                d.tier
            ),
        )
    } else {
        (VOICE_GENTLE, format!("[TIER {} {word} TRIGGER]", d.tier))
    };
    let (guidance, rules) = if is_t2 {
        (section_or(&s.t2_guidance, DEFAULT_T2_GUIDANCE), TIER2_RULES)
    } else {
        (section_or(&s.t3_guidance, DEFAULT_T3_GUIDANCE), TIER3_RULES)
    };
    let targets = sl(&d.tier_target_blocks);
    let (start_id, end_id) = match (targets.first(), targets.last()) {
        (Some(a), Some(z)) => (a.block_id.as_str(), z.block_id.as_str()),
        _ => ("b1", "b5"),
    };
    let example = format!(
        "Example: Compress({{ content: [{{ startId: {start_id:?}, endId: {end_id:?}, summary: \"...\" }}] }})"
    );
    let target_blocks = format_tier_target_blocks(targets);
    let notice = truncation_notice(d.truncated_count);
    let mut parts: Vec<&str> = Vec::new();
    if d.truncated_count > 0 {
        parts.extend([notice.as_str(), ""]);
    }
    parts.extend([
        section_or(&s.efficiency_note, DEFAULT_EFFICIENCY_NOTE),
        "",
        COMPRESS_PHILOSOPHY,
        "",
        breakdown,
        "",
        &trigger,
        guidance,
        "",
        SECTION_MULTI_TIER,
        "",
        &target_blocks,
        "",
        SECTION_COMPRESS_TOOL,
        &example,
        "",
        HOW_TO_COMPRESS_RULES,
        "",
        rules,
    ]);
    (voice.into(), compact(&parts).join("\n"))
}

fn render_emergency_nudge(
    d: &NudgeDecision,
    s: &NudgeSections,
    breakdown: &str,
    block_map: &str,
) -> String {
    let notice = truncation_notice(d.truncated_count);
    let ranges = format_ranges(sl(&d.compressible_ranges), sl(&d.protected_ranges));
    let mut parts = vec![
        section_or(&s.emergency_header, DEFAULT_EMERGENCY_HEADER),
        "",
    ];
    if d.truncated_count > 0 {
        parts.extend([notice.as_str(), ""]);
    }
    parts.extend([
        COMPRESS_PHILOSOPHY,
        "",
        breakdown,
        "",
        SECTION_WHEN_NOT_TO_COMPRESS,
        "",
        SECTION_COMPRESS_TOOL,
        r#"{ "topic": "...", "content": [{ "startId": "<ID>", "endId": "<ID>", "summary": "..." }] }"#,
        "Only use IDs from visible messages above. Compress older work first.",
        "",
        HOW_TO_COMPRESS_RULES,
        "",
        &ranges,
    ]);
    if !block_map.is_empty() {
        parts.extend(["", block_map]);
    }
    compact(&parts).join("\n")
}

fn render_gentle_nudge(
    d: &NudgeDecision,
    s: &NudgeSections,
    breakdown: &str,
    block_map: &str,
) -> String {
    let ranges = format_ranges(sl(&d.compressible_ranges), sl(&d.protected_ranges));
    let mut parts = vec![
        section_or(&s.efficiency_note, DEFAULT_EFFICIENCY_NOTE),
        "",
        COMPRESS_PHILOSOPHY,
        "",
        breakdown,
        "",
        SECTION_WHEN_TO_COMPRESS,
        "",
        SECTION_WHEN_NOT_TO_COMPRESS,
        "",
        SECTION_COMPRESS_TOOL,
        "",
        HOW_TO_COMPRESS_RULES,
        "",
        &ranges,
    ];
    if !block_map.is_empty() {
        parts.extend(["", block_map]);
    }
    parts.extend([
        "",
        "💡 Compress all ranges in one call (pass multiple content entries: `content: [{...}, {...}]`).",
    ]);
    compact(&parts).join("\n")
}

/// Mirrors `compact`: drops leading blank parts.
fn compact<'a>(parts: &'a [&'a str]) -> &'a [&'a str] {
    let start = parts
        .iter()
        .position(|p| !p.is_empty())
        .unwrap_or(parts.len());
    &parts[start..]
}

/// Mirrors `FormatBreakdown`.
pub fn format_breakdown(d: &NudgeDecision) -> String {
    let empty = BTreeMap::new();
    let bd = d.context_breakdown.as_ref().unwrap_or(&empty);
    let parts: Vec<String> = ["system", "tool", "summaries", "code", "text"]
        .iter()
        .filter_map(|k| {
            bd.get(*k)
                .filter(|n| **n > 0)
                .map(|n| format!("{} {k}", format_tokens(*n)))
        })
        .collect();
    if parts.is_empty() {
        return String::new();
    }
    let mut out = format!("Context breakdown: {}", parts.join(" | "));
    if d.breakdown.growth > 0 {
        out.push_str(&format!(
            "\n+{} since last nudge",
            format_tokens(d.breakdown.growth)
        ));
    }
    out
}

#[derive(Clone, Default)]
struct MergedRange {
    start_ref: String,
    end_ref: String,
    start_num: i64,
    end_num: i64,
    count: i64,
    tokens: i64,
    user_msgs: i64,
    compressible_tokens: i64,
    protected_tokens: i64,
    protected_count: i64,
    protected_tools: Vec<String>,
    tool_pct: i64,
    text_pct: i64,
    dangerous: bool,
}

/// Mirrors `FormatRanges`: compressible and protected spans merged into one ordered list.
pub fn format_ranges(compressible: &[RangeInfo], protected: &[ProtectedRange]) -> String {
    if compressible.is_empty() && protected.is_empty() {
        return "[No specific ranges detected — compress any consumed content.]".to_owned();
    }
    let num = |r: &str| ref_to_index(r).unwrap_or(0);
    let mut entries = Vec::with_capacity(compressible.len() + protected.len());
    for r in compressible {
        entries.push(MergedRange {
            start_ref: r.start_ref.clone(),
            end_ref: r.end_ref.clone(),
            start_num: num(&r.start_ref),
            end_num: num(&r.end_ref),
            count: r.count,
            tokens: r.tokens,
            user_msgs: r.user_msgs,
            compressible_tokens: r.tokens,
            tool_pct: r.tool_pct,
            text_pct: r.text_pct,
            dangerous: r.dangerous,
            ..MergedRange::default()
        });
    }
    for r in protected {
        entries.push(MergedRange {
            start_ref: r.start_ref.clone(),
            end_ref: r.end_ref.clone(),
            start_num: num(&r.start_ref),
            end_num: num(&r.end_ref),
            count: r.count,
            tokens: r.tokens,
            protected_tokens: r.tokens,
            protected_count: r.count,
            protected_tools: sl(&r.tools).to_vec(),
            ..MergedRange::default()
        });
    }
    entries.sort_by_key(|e| e.start_num);
    let mut merged: Vec<MergedRange> = Vec::new();
    for e in entries {
        if let Some(last) = merged.last_mut()
            && e.start_num <= last.end_num + 1
        {
            last.end_ref = e.end_ref;
            last.end_num = last.end_num.max(e.end_num);
            last.count = last.count.wrapping_add(e.count);
            last.tokens = last.tokens.wrapping_add(e.tokens);
            last.user_msgs = last.user_msgs.wrapping_add(e.user_msgs);
            last.compressible_tokens = last.compressible_tokens.wrapping_add(e.compressible_tokens);
            last.protected_tokens = last.protected_tokens.wrapping_add(e.protected_tokens);
            last.protected_count = last.protected_count.wrapping_add(e.protected_count);
            last.dangerous = last.dangerous || e.dangerous;
            for t in e.protected_tools {
                if !last.protected_tools.contains(&t) {
                    last.protected_tools.push(t);
                }
            }
            continue;
        }
        merged.push(e);
    }
    let lines: Vec<String> = merged.iter().map(format_range_line).collect();
    format!(
        "Compressible ranges ({}, oldest first):\n{}",
        merged.len(),
        lines.join("\n")
    )
}

fn format_range_line(e: &MergedRange) -> String {
    let suffix = if e.dangerous && e.compressible_tokens > 0 {
        "  \u{26a0}\u{fe0f} NOT recommended unless you are certain."
    } else {
        ""
    };
    let user_note = if e.user_msgs > 0 {
        format!(
            " · {} user msg{}",
            e.user_msgs,
            if e.user_msgs > 1 { "s" } else { "" }
        )
    } else {
        String::new()
    };
    let tools = e.protected_tools.join(", ");
    let (sr, er, n, tk) = (&e.start_ref, &e.end_ref, e.count, format_tokens(e.tokens));
    if e.protected_tokens > 0 && e.compressible_tokens == 0 {
        format!("  {sr}–{er}  {n} msgs  {tk} [PROTECTED: {tools} — not compressible]{suffix}")
    } else if e.protected_tokens > 0 && e.compressible_tokens > 0 {
        let (c, p) = (
            format_tokens(e.compressible_tokens),
            format_tokens(e.protected_tokens),
        );
        format!(
            "  {sr}–{er}  {n} msgs  {tk} [{c} compressible | {p} protected: {tools}]{user_note}{suffix}"
        )
    } else {
        let (tp, xp) = (e.tool_pct, e.text_pct);
        format!("  {sr}–{er}  {n} msgs  {tk} [tool {tp}% | text {xp}%]{user_note}{suffix}")
    }
}

const BLOCK_MAP_MAX_SHOWN: usize = 8;

/// Mirrors `FormatBlockMap`: the newest eight active blocks.
pub fn format_block_map(spans: &[BlockSpan]) -> String {
    if spans.is_empty() {
        return String::new();
    }
    let hidden = spans.len().saturating_sub(BLOCK_MAP_MAX_SHOWN);
    let items: Vec<String> = spans[hidden..]
        .iter()
        .map(|s| format!("{}(T{})={}–{}", s.block_id, s.tier, s.start_ref, s.end_ref))
        .collect();
    let prefix = if hidden > 0 {
        format!("…+{hidden} older · ")
    } else {
        String::new()
    };
    format!(
        "Active blocks ({}): {prefix}{}",
        spans.len(),
        items.join(" · ")
    )
}

/// Mirrors `FormatTierTargetBlocks`.
pub fn format_tier_target_blocks(blocks: &[CompressionBlock]) -> String {
    let Some(first) = blocks.first() else {
        return "Target blocks: (none — no tier blocks found)".to_owned();
    };
    let lines: Vec<String> = blocks
        .iter()
        .map(|b| {
            let topic = if b.topic.is_empty() {
                String::new()
            } else {
                format!("  {:?}", b.topic)
            };
            format!(
                "  {}  {} msgs  {}→{}{topic}",
                b.block_id,
                b.effective().len(),
                format_tokens(b.compressed_tokens),
                format_tokens(default_count_tokens(&b.summary))
            )
        })
        .collect();
    format!(
        "Target tier-{} blocks to distill ({}):\n{}",
        first.tier,
        blocks.len(),
        lines.join("\n")
    )
}
