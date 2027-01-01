//! Nudge gate decision logic and nudge message rendering.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::ops::{Index, IndexMut};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::error::NoaError;
use super::panel::format_tokens;
use super::prompts::{
    COMPRESS_PHILOSOPHY, DEFAULT_EFFICIENCY_NOTE, DEFAULT_EMERGENCY_HEADER, DEFAULT_T2_GUIDANCE,
    DEFAULT_T3_GUIDANCE, HOW_TO_COMPRESS_RULES, SECTION_COMPRESS_TOOL, SECTION_MULTI_TIER,
    SECTION_WHEN_NOT_TO_COMPRESS, SECTION_WHEN_TO_COMPRESS, SectionOverride, TIER2_RULES,
    TIER3_RULES,
};
use super::recommend::{Recommendation, active_block_spans, build_recommendation};
use super::refs::ref_to_index;
use super::tokenize::{counter, default_count_tokens};
use super::types::{
    BlockSpan, CompressionBlock, CompressionState, Config, CoreMessage, NodeFunc, NudgeBreakdown,
    NudgeConfig, NudgeDecision, PipelineNode, ProtectedRange, RangeInfo, SUMMARY_HEADER,
    TRUNCATION_MARKER, Tier, TokenCountFn, round_half_up_u64,
};

fn resolve_adaptive_growth(limit: u64, n: &NudgeConfig) -> u64 {
    if limit == 0 {
        return n.growth_floor;
    }
    n.growth_cap.min(
        n.growth_floor
            .max(round_half_up_u64(limit as f64 * n.growth_ratio)),
    )
}

fn growth_floor_of(adaptive: u64, n: &NudgeConfig) -> u64 {
    n.min_growth_floor
        .max((n.min_growth_ratio * adaptive as f64).max(0.0) as u64)
}

/// Computes the minimum token growth required between efficiency nudges.
#[must_use]
pub fn nudge_growth_floor(cfg: &Config) -> u64 {
    growth_floor_of(
        resolve_adaptive_growth(cfg.model_context_limit, &cfg.nudge),
        &cfg.nudge,
    )
}

/// Input to [`decide_nudge`].
#[derive(Clone, Default)]
pub struct DecideNudgeInput {
    pub messages: Vec<CoreMessage>,
    pub state: CompressionState,
    pub config: Config,
    pub token_count: u64,
    pub recommendation: Recommendation,
    pub count_tokens: Option<TokenCountFn>,
    pub truncated_count: usize,
}

#[derive(Clone, Default)]
struct TierPending<'a> {
    pending: u64,
    count: usize,
    blocks: Vec<&'a CompressionBlock>,
}

impl TierPending<'_> {
    fn target_blocks(&self) -> Vec<CompressionBlock> {
        self.blocks.iter().copied().cloned().collect()
    }
}

/// Three buckets indexed directly by [`Tier`] (`T1`, `T2`, `T3`).
#[derive(Clone, Default)]
struct TierBuckets<'a>([TierPending<'a>; 3]);

impl<'a> Index<Tier> for TierBuckets<'a> {
    type Output = TierPending<'a>;

    fn index(&self, tier: Tier) -> &Self::Output {
        &self.0[tier.index()]
    }
}

impl IndexMut<Tier> for TierBuckets<'_> {
    fn index_mut(&mut self, tier: Tier) -> &mut Self::Output {
        &mut self.0[tier.index()]
    }
}

fn signed_diff(a: u64, b: u64) -> i64 {
    (i128::from(a) - i128::from(b)).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Decides whether to inject a compression nudge (pressure band or cadence-gated efficiency band).
#[must_use]
pub fn decide_nudge(input: &DecideNudgeInput) -> NudgeDecision {
    decide_nudge_parts(
        &input.messages,
        &input.state,
        &input.config,
        input.token_count,
        input.recommendation.clone(),
        input.count_tokens.as_ref(),
        input.truncated_count,
    )
}

fn decide_nudge_parts(
    messages: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    token_count: u64,
    recommendation: Recommendation,
    count: Option<&TokenCountFn>,
    truncated_count: usize,
) -> NudgeDecision {
    let limit = cfg.model_context_limit;
    let usage = if limit > 0 {
        token_count as f64 / limit as f64
    } else {
        0.0
    };
    let adaptive = resolve_adaptive_growth(limit, &cfg.nudge);
    let floor = growth_floor_of(adaptive, &cfg.nudge);
    let min_ben = cfg.min_pressure_benefit();
    let over_limit = usage >= cfg.nudge.max_context_limit_pct;
    let emergency = usage >= cfg.nudge.emergency_threshold_pct;

    let baseline = state.nudge.last_per_message_nudge_tokens;
    let mut growth_ref = state.nudge.last_nudge_shown_tokens;
    if growth_ref == 0 {
        growth_ref = if baseline > 0 { baseline } else { token_count };
    }
    let growth_since = signed_diff(token_count, growth_ref);
    let tiers = compute_tier_pending(&recommendation, state, cfg, count);

    let mut d = NudgeDecision {
        context_usage: usage,
        compressible_ranges: recommendation.compressible_ranges,
        protected_ranges: recommendation.protected_ranges,
        active_block_spans: active_block_spans(state),
        context_breakdown: compute_context_breakdown(messages, count),
        truncated_count,
        breakdown: NudgeBreakdown {
            usage,
            growth: growth_since,
            growth_reference: growth_ref,
            growth_floor: floor,
            adaptive_growth: adaptive,
            over_limit,
            emergency,
            min_pressure_benefit: min_ben,
            pending_t1: tiers[Tier::T1].pending,
            pending_t2: tiers[Tier::T2].pending,
            pending_t3: tiers[Tier::T3].pending,
            count_t1: tiers[Tier::T2].count,
            count_t2: tiers[Tier::T3].count,
        },
        ..NudgeDecision::default()
    };
    if over_limit || emergency {
        decide_pressure(&mut d, &tiers, cfg, min_ben);
        return d;
    }
    let max_pending = tiers[Tier::T1]
        .pending
        .max(tiers[Tier::T2].pending)
        .max(tiers[Tier::T3].pending);
    let first_sight = state.nudge.last_nudge_shown_tokens == 0
        && baseline == 0
        && usage >= cfg.nudge.min_context_limit_pct
        && max_pending >= adaptive;
    if !(first_sight || i128::from(growth_since) >= i128::from(floor)) {
        d.reason = format!(
            "below cadence: grew {growth_since} of {floor} since last nudge; {}",
            pending_summary(&tiers)
        );
        return d;
    }
    decide_growth(&mut d, state, token_count, &tiers, cfg, adaptive, floor);
    d
}

fn decide_pressure(d: &mut NudgeDecision, tiers: &TierBuckets<'_>, cfg: &Config, min_ben: u64) {
    let candidates: &[Tier] = if cfg.tiers.enabled {
        &Tier::ALL
    } else {
        &[Tier::T1]
    };
    let mut best: Option<(Tier, u64)> = None;
    for &t in candidates {
        let p = tiers[t].pending;
        if best.is_none_or(|(_, bp)| p > bp) {
            best = Some((t, p));
        }
    }
    let (best_tier, best_pending) = best.unwrap_or((Tier::T1, 0));
    let pct = format!("{:.0}", d.context_usage * 100.0);
    if best_pending < min_ben {
        d.reason = format!(
            "pressure at {pct}% but best tier reclaims only {best_pending} (< {min_ben} minimum benefit); {}",
            pending_summary(tiers)
        );
        return;
    }
    d.should_inject = true;
    d.tier = Some(best_tier);
    if best_tier >= Tier::T2 {
        d.tier_target_blocks = tiers[best_tier].target_blocks();
    }
    d.reason = format!(
        "pressure at {pct}%: tier {best_tier} reclaims {best_pending}; {}",
        pending_summary(tiers)
    );
}

fn decide_growth(
    d: &mut NudgeDecision,
    state: &CompressionState,
    token_count: u64,
    tiers: &TierBuckets<'_>,
    cfg: &Config,
    adaptive: u64,
    floor: u64,
) {
    let tier2_threshold = round_half_up_u64(adaptive as f64 * cfg.nudge.tier2_growth_multiplier);
    let usage_floor = cfg.nudge.min_context_limit_pct;
    let t2_count_ready =
        tiers[Tier::T2].count >= cfg.tiers.tier2_trigger && d.context_usage >= usage_floor;
    let t3_count_ready =
        tiers[Tier::T3].count >= cfg.tiers.tier3_trigger && d.context_usage >= usage_floor;
    let summary = pending_summary(tiers);
    if tiers[Tier::T1].pending >= adaptive {
        d.should_inject = true;
        d.tier = Some(Tier::T1);
        d.reason = format!(
            "growth: tier 1 has {} pending (>= {adaptive}); {summary}",
            tiers[Tier::T1].pending
        );
        return;
    }
    if cfg.tiers.enabled {
        let t2 = t2_count_ready
            || (tiers[Tier::T2].pending >= tier2_threshold
                && tiers[Tier::T2].pending > tiers[Tier::T1].pending);
        let t3 = t3_count_ready
            || (tiers[Tier::T3].pending >= tier2_threshold
                && tiers[Tier::T3].pending > tiers[Tier::T2].pending
                && tiers[Tier::T3].pending > tiers[Tier::T1].pending);
        for (t, ready) in [(Tier::T2, t2), (Tier::T3, t3)] {
            if !ready {
                continue;
            }
            if tier_cadence_ready(state, t, token_count, floor) {
                d.should_inject = true;
                d.tier = Some(t);
                d.tier_target_blocks = tiers[t].target_blocks();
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

fn tier_cadence_ready(state: &CompressionState, tier: Tier, token_count: u64, floor: u64) -> bool {
    let last = state
        .nudge
        .last_shown_by_tier
        .get(&tier)
        .copied()
        .unwrap_or(0);
    last == 0 || token_count.checked_sub(last).is_some_and(|g| g >= floor)
}

fn compute_tier_pending<'a>(
    recommendation: &Recommendation,
    state: &'a CompressionState,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> TierBuckets<'a> {
    let count = counter(count);
    let mut out = TierBuckets::default();
    for r in &recommendation.compressible_ranges {
        if r.chars >= cfg.compress.min_compress_range {
            out[Tier::T1].pending = out[Tier::T1].pending.saturating_add(r.tokens);
        }
    }
    for (tier, of) in [(Tier::T2, Tier::T1), (Tier::T3, Tier::T2)] {
        for b in state.blocks.iter().filter(|b| b.active && b.tier == of) {
            out[tier].pending = out[tier].pending.saturating_add(count(&b.summary));
            out[tier].count += 1;
            out[tier].blocks.push(b);
        }
    }
    out
}

fn pending_summary(tiers: &TierBuckets<'_>) -> String {
    format!(
        "ready: T1({})/T2({})/T3({})",
        format_tokens(tiers[Tier::T1].pending),
        format_tokens(tiers[Tier::T2].pending),
        format_tokens(tiers[Tier::T3].pending)
    )
}

/// Buckets every message's token count into `summaries`, `tool`, `code`, or `text`.
#[must_use]
pub fn compute_context_breakdown(
    msgs: &[CoreMessage],
    count: Option<&TokenCountFn>,
) -> BTreeMap<String, u64> {
    let count = counter(count);
    let mut out: BTreeMap<String, u64> = BTreeMap::new();
    for m in msgs {
        let n = count(&m.text);
        let key = if m.text.starts_with(SUMMARY_HEADER) {
            "summaries"
        } else if m.content_type.is_tool() {
            "tool"
        } else if m.text.contains("```") {
            "code"
        } else {
            "text"
        };
        if let Some(v) = out.get_mut(key) {
            *v = v.saturating_add(n);
        } else {
            out.insert(key.to_owned(), n);
        }
    }
    out
}

pub(crate) fn nudge_inject_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "nudge-inject",
        enabled: None,
        run: |mut io, ctx| {
            let rec = build_recommendation(
                &io.messages,
                &io.state,
                &ctx.config,
                ctx.count_tokens.as_ref(),
            );
            let d = decide_nudge_parts(
                &io.messages,
                &io.state,
                &ctx.config,
                ctx.token_count,
                rec,
                ctx.count_tokens.as_ref(),
                io.truncated_count,
            );
            stamp_nudge(&mut io.state, &ctx.config, ctx.token_count, &d);
            if d.should_inject {
                io.nudge = Some(d);
            }
            io
        },
    })
}

fn stamp_nudge(state: &mut CompressionState, cfg: &Config, token_count: u64, d: &NudgeDecision) {
    let baseline = state.nudge.last_per_message_nudge_tokens;
    let g = resolve_adaptive_growth(cfg.model_context_limit, &cfg.nudge);
    if baseline > 0 && token_count < baseline.saturating_sub(g) {
        state.nudge.last_per_message_nudge_tokens = token_count;
        state.nudge.last_nudge_shown_tokens = 0;
        state.nudge.last_shown_by_tier.clear();
    }
    if state.nudge.last_per_message_nudge_tokens == 0 {
        state.nudge.last_per_message_nudge_tokens = token_count;
    }
    if d.should_inject {
        state.nudge.last_nudge_shown_tokens = token_count;
        if let Some(tier) = d.tier {
            state.nudge.last_shown_by_tier.insert(tier, token_count);
        }
    }
}

/// Urgency tone of a rendered nudge message.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NudgeVoice {
    #[default]
    Gentle,
    Emergency,
}

impl NudgeVoice {
    /// Wire string representation (`"gentle"` or `"emergency"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gentle => "gentle",
            Self::Emergency => "emergency",
        }
    }
}

impl fmt::Display for NudgeVoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NudgeVoice {
    type Err = NoaError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "gentle" => Ok(Self::Gentle),
            "emergency" => Ok(Self::Emergency),
            other => Err(NoaError::parse(format!(
                "unknown nudge voice {other:?}: expected \"gentle\" or \"emergency\""
            ))),
        }
    }
}

/// Tone and framing sections a host may replace (`None` = default, `Some("")` = omit).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeSections {
    #[serde(alias = "EfficiencyNote")]
    pub efficiency_note: SectionOverride,
    #[serde(alias = "EmergencyHeader")]
    pub emergency_header: SectionOverride,
    #[serde(alias = "T2Guidance")]
    pub t2_guidance: SectionOverride,
    #[serde(alias = "T3Guidance")]
    pub t3_guidance: SectionOverride,
}

fn truncation_notice(n: usize) -> String {
    format!(
        "{n} tool result(s) were mechanically truncated to keep this request valid — look for\n\"{TRUNCATION_MARKER}\". Do NOT re-run those tools: that re-inflates the\ncontext you are about to overflow. Compress instead. The truncation is applied only\nto what is sent, never to the stored history, so it is undone automatically once\nusage drops back below the threshold."
    )
}

fn section_or<'a>(o: &'a SectionOverride, def: &'a str) -> &'a str {
    o.as_deref().unwrap_or(def)
}

/// Renders the nudge voice and the message text read by the model.
#[must_use]
pub fn render_nudge_text(d: &NudgeDecision, s: &NudgeSections) -> (NudgeVoice, String) {
    let breakdown = format_breakdown(d);
    let block_map = format_block_map(&d.active_block_spans);
    let is_emergency = d.breakdown.emergency || d.breakdown.over_limit;
    if let Some(tier) = d.tier
        && tier >= Tier::T2
    {
        return render_tier_nudge(d, tier, s, &breakdown, is_emergency);
    }
    if is_emergency {
        return (
            NudgeVoice::Emergency,
            render_emergency_nudge(d, s, &breakdown, &block_map),
        );
    }
    (
        NudgeVoice::Gentle,
        render_gentle_nudge(d, s, &breakdown, &block_map),
    )
}

fn render_tier_nudge(
    d: &NudgeDecision,
    tier: Tier,
    s: &NudgeSections,
    breakdown: &str,
    is_emergency: bool,
) -> (NudgeVoice, String) {
    let is_t2 = tier == Tier::T2;
    let word = if is_t2 {
        "DISTILLATION"
    } else {
        "CONDENSATION"
    };
    let (voice, trigger) = if is_emergency {
        (
            NudgeVoice::Emergency,
            format!(
                "[EMERGENCY — TIER {tier} {word}] Context limit reached — distill NOW into a denser summary to reclaim tokens."
            ),
        )
    } else {
        (NudgeVoice::Gentle, format!("[TIER {tier} {word} TRIGGER]"))
    };
    let (guidance, rules) = if is_t2 {
        (section_or(&s.t2_guidance, DEFAULT_T2_GUIDANCE), TIER2_RULES)
    } else {
        (section_or(&s.t3_guidance, DEFAULT_T3_GUIDANCE), TIER3_RULES)
    };
    let targets = &d.tier_target_blocks;
    let (start_id, end_id) = match (targets.first(), targets.last()) {
        (Some(a), Some(z)) => (a.block_id.as_str(), z.block_id.as_str()),
        _ => ("b1", "b5"),
    };
    let example = format!(
        "Example: Compress({{ content: [{{ startId: {start_id:?}, endId: {end_id:?}, summary: \"...\" }}] }})"
    );
    let target_blocks = format_tier_target_blocks(targets);
    let notice = (d.truncated_count > 0).then(|| truncation_notice(d.truncated_count));
    let mut parts: Vec<&str> = Vec::with_capacity(22);
    if let Some(notice) = &notice {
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
    (voice, compact(&parts).join("\n"))
}

fn render_emergency_nudge(
    d: &NudgeDecision,
    s: &NudgeSections,
    breakdown: &str,
    block_map: &str,
) -> String {
    let notice = (d.truncated_count > 0).then(|| truncation_notice(d.truncated_count));
    let ranges = format_ranges(&d.compressible_ranges, &d.protected_ranges);
    let mut parts = vec![
        section_or(&s.emergency_header, DEFAULT_EMERGENCY_HEADER),
        "",
    ];
    if let Some(notice) = &notice {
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
    let ranges = format_ranges(&d.compressible_ranges, &d.protected_ranges);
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

fn compact<'a>(parts: &'a [&'a str]) -> &'a [&'a str] {
    let start = parts
        .iter()
        .position(|p| !p.is_empty())
        .unwrap_or(parts.len());
    &parts[start..]
}

/// Formats the context breakdown line (and optional growth delta).
#[must_use]
pub fn format_breakdown(d: &NudgeDecision) -> String {
    let mut out = String::new();
    let mut first = true;
    for k in ["system", "tool", "summaries", "code", "text"] {
        if let Some(&n) = d.context_breakdown.get(k)
            && n > 0
        {
            if first {
                out.push_str("Context breakdown: ");
                first = false;
            } else {
                out.push_str(" | ");
            }
            let _ = write!(out, "{} {k}", format_tokens(n));
        }
    }
    if first {
        return String::new();
    }
    if d.breakdown.growth > 0 {
        let _ = write!(
            out,
            "\n+{} since last nudge",
            format_tokens(d.breakdown.growth as u64)
        );
    }
    out
}

#[derive(Default)]
struct MergedRange<'a> {
    start_ref: &'a str,
    end_ref: &'a str,
    start_num: usize,
    end_num: usize,
    count: usize,
    tokens: u64,
    user_msgs: usize,
    compressible_tokens: u64,
    protected_tokens: u64,
    protected_count: usize,
    protected_tools: Vec<&'a str>,
    tool_pct: u8,
    text_pct: u8,
    dangerous: bool,
}

/// Formats compressible and hard-protected spans merged into one ordered list.
#[must_use]
pub fn format_ranges(compressible: &[RangeInfo], protected: &[ProtectedRange]) -> String {
    if compressible.is_empty() && protected.is_empty() {
        return "[No specific ranges detected — compress any consumed content.]".to_owned();
    }
    let num = |r: &str| ref_to_index(r).unwrap_or(0);
    let mut entries = Vec::with_capacity(compressible.len() + protected.len());
    for r in compressible {
        entries.push(MergedRange {
            start_ref: r.start_ref.as_str(),
            end_ref: r.end_ref.as_str(),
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
            start_ref: r.start_ref.as_str(),
            end_ref: r.end_ref.as_str(),
            start_num: num(&r.start_ref),
            end_num: num(&r.end_ref),
            count: r.count,
            tokens: r.tokens,
            protected_tokens: r.tokens,
            protected_count: r.count,
            protected_tools: r.tools.iter().map(String::as_str).collect(),
            ..MergedRange::default()
        });
    }
    entries.sort_by_key(|e| e.start_num);
    let mut merged: Vec<MergedRange<'_>> = Vec::with_capacity(entries.len());
    for e in entries {
        if let Some(last) = merged.last_mut()
            && e.start_num <= last.end_num.saturating_add(1)
        {
            last.end_ref = e.end_ref;
            last.end_num = last.end_num.max(e.end_num);
            last.count = last.count.saturating_add(e.count);
            last.tokens = last.tokens.saturating_add(e.tokens);
            last.user_msgs = last.user_msgs.saturating_add(e.user_msgs);
            last.compressible_tokens = last
                .compressible_tokens
                .saturating_add(e.compressible_tokens);
            last.protected_tokens = last.protected_tokens.saturating_add(e.protected_tokens);
            last.protected_count = last.protected_count.saturating_add(e.protected_count);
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
    let mut out = format!("Compressible ranges ({}, oldest first):", merged.len());
    for e in &merged {
        out.push('\n');
        write_range_line(&mut out, e);
    }
    out
}

fn write_range_line(out: &mut String, e: &MergedRange<'_>) {
    let (sr, er, n, tk) = (e.start_ref, e.end_ref, e.count, format_tokens(e.tokens));
    let _ = write!(out, "  {sr}–{er}  {n} msgs  {tk} ");
    if e.protected_tokens > 0 && e.compressible_tokens == 0 {
        out.push_str("[PROTECTED: ");
        write_joined(out, &e.protected_tools, ", ");
        out.push_str(" — not compressible]");
    } else if e.protected_tokens > 0 && e.compressible_tokens > 0 {
        let _ = write!(
            out,
            "[{} compressible | {} protected: ",
            format_tokens(e.compressible_tokens),
            format_tokens(e.protected_tokens)
        );
        write_joined(out, &e.protected_tools, ", ");
        out.push(']');
        write_user_note(out, e.user_msgs);
    } else {
        let _ = write!(out, "[tool {}% | text {}%]", e.tool_pct, e.text_pct);
        write_user_note(out, e.user_msgs);
    }
    if e.dangerous && e.compressible_tokens > 0 {
        out.push_str("  \u{26a0}\u{fe0f} NOT recommended unless you are certain.");
    }
}

fn write_joined(out: &mut String, items: &[&str], sep: &str) {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(sep);
        }
        out.push_str(item);
    }
}

fn write_user_note(out: &mut String, user_msgs: usize) {
    if user_msgs > 0 {
        let plural = if user_msgs > 1 { "s" } else { "" };
        let _ = write!(out, " · {user_msgs} user msg{plural}");
    }
}

const BLOCK_MAP_MAX_SHOWN: usize = 8;

/// Formats the newest eight active blocks into a single-line map.
#[must_use]
pub fn format_block_map(spans: &[BlockSpan]) -> String {
    if spans.is_empty() {
        return String::new();
    }
    let hidden = spans.len().saturating_sub(BLOCK_MAP_MAX_SHOWN);
    let mut out = format!("Active blocks ({}): ", spans.len());
    if hidden > 0 {
        let _ = write!(out, "…+{hidden} older · ");
    }
    for (i, s) in spans[hidden..].iter().enumerate() {
        if i > 0 {
            out.push_str(" · ");
        }
        let _ = write!(
            out,
            "{}(T{})={}–{}",
            s.block_id, s.tier, s.start_ref, s.end_ref
        );
    }
    out
}

/// Formats target lower-tier blocks for a tier-2 or tier-3 distillation nudge.
#[must_use]
pub fn format_tier_target_blocks(blocks: &[CompressionBlock]) -> String {
    let Some(first) = blocks.first() else {
        return "Target blocks: (none — no tier blocks found)".to_owned();
    };
    let mut out = format!(
        "Target tier-{} blocks to distill ({}):",
        first.tier,
        blocks.len()
    );
    for b in blocks {
        let _ = write!(
            out,
            "\n  {}  {} msgs  {}→{}",
            b.block_id,
            b.effective_message_ids.len(),
            format_tokens(b.compressed_tokens),
            format_tokens(default_count_tokens(&b.summary))
        );
        if !b.topic.is_empty() {
            let _ = write!(out, "  {:?}", b.topic);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{asst, block, call, result, user};
    use crate::types::SUMMARY_HEADER;

    fn input(token_count: u64) -> DecideNudgeInput {
        DecideNudgeInput {
            config: Config::new(100_000),
            token_count,
            ..DecideNudgeInput::default()
        }
    }

    fn range(chars: usize, tokens: u64) -> RangeInfo {
        RangeInfo {
            start_ref: "m00001".into(),
            end_ref: "m00002".into(),
            chars,
            tokens,
            ..RangeInfo::default()
        }
    }

    fn with_ranges(mut i: DecideNudgeInput, ranges: Vec<RangeInfo>) -> DecideNudgeInput {
        i.recommendation.compressible_ranges = ranges;
        i
    }

    fn t1_blocks(n: usize, summary_chars: usize) -> Vec<CompressionBlock> {
        (1..=n)
            .map(|i| CompressionBlock {
                summary: "s".repeat(summary_chars),
                ..block(&format!("b{i}"), Tier::T1, true, &[])
            })
            .collect()
    }

    #[test]
    fn growth_floor_math() {
        assert_eq!(nudge_growth_floor(&Config::new(200_000)), 22_500);
        let mut c = Config::new(2_000_000);
        c.nudge.growth_cap = 200_000;
        c.nudge.growth_floor = 10_000;
        assert_eq!(
            resolve_adaptive_growth(c.model_context_limit, &c.nudge),
            100_000
        );
        assert_eq!(nudge_growth_floor(&c), 45_000);
        c.model_context_limit = 0;
        assert_eq!(resolve_adaptive_growth(0, &c.nudge), 10_000);
        assert_eq!(nudge_growth_floor(&c), 20_000);
    }

    #[test]
    fn pressure_below_benefit() {
        let d = decide_nudge(&input(80_000));
        assert!(!d.should_inject);
        assert_eq!(
            d.reason,
            "pressure at 80% but best tier reclaims only 0 (< 5000 minimum benefit); ready: T1(0)/T2(0)/T3(0)"
        );
        assert!(d.breakdown.over_limit);
        assert!(!d.breakdown.emergency);
        assert_eq!(d.breakdown.min_pressure_benefit, 5000);
    }

    #[test]
    fn pressure_tier1() {
        let d = decide_nudge(&with_ranges(input(80_000), vec![range(6000, 8000)]));
        assert!(d.should_inject);
        assert_eq!(d.tier, Some(Tier::T1));
        assert_eq!(
            d.reason,
            "pressure at 80%: tier 1 reclaims 8000; ready: T1(8.0K)/T2(0)/T3(0)"
        );
        assert!(d.tier_target_blocks.is_empty());
        assert_eq!(d.breakdown.pending_t1, 8000);

        let d = decide_nudge(&with_ranges(input(80_000), vec![range(4999, 8000)]));
        assert!(!d.should_inject);
        assert_eq!(d.breakdown.pending_t1, 0);
    }

    #[test]
    fn pressure_prefers_higher_tier_only_if_strictly_larger() {
        let mut i = with_ranges(input(80_000), vec![range(6000, 6000)]);
        i.state.blocks = t1_blocks(2, 28_000);
        let d = decide_nudge(&i);
        assert!(d.should_inject);
        assert_eq!(d.tier, Some(Tier::T2));
        assert_eq!(d.breakdown.pending_t2, 14_000);
        let targets: Vec<&str> = d
            .tier_target_blocks
            .iter()
            .map(|b| b.block_id.as_str())
            .collect();
        assert_eq!(targets, ["b1", "b2"]);

        let mut tie = with_ranges(input(80_000), vec![range(6000, 7000)]);
        tie.state.blocks = t1_blocks(1, 28_000);
        assert_eq!(decide_nudge(&tie).tier, Some(Tier::T1));

        i.config.tiers.enabled = false;
        let d = decide_nudge(&i);
        assert_eq!(d.tier, Some(Tier::T1));

        i.token_count = 95_000;
        let d = decide_nudge(&i);
        assert!(d.breakdown.emergency);
        assert!(d.should_inject);
    }

    #[test]
    fn below_cadence() {
        let d = decide_nudge(&input(50_000));
        assert!(!d.should_inject);
        assert_eq!(
            d.reason,
            "below cadence: grew 0 of 22500 since last nudge; ready: T1(0)/T2(0)/T3(0)"
        );
    }

    #[test]
    fn growth_tier1() {
        let mut i = with_ranges(input(60_000), vec![range(200_000, 50_000)]);
        i.state.nudge.last_nudge_shown_tokens = 30_000;
        let d = decide_nudge(&i);
        assert!(d.should_inject);
        assert_eq!(d.tier, Some(Tier::T1));
        assert_eq!(
            d.reason,
            "growth: tier 1 has 50000 pending (>= 50000); ready: T1(50K)/T2(0)/T3(0)"
        );
        assert_eq!(d.breakdown.growth, 30_000);
    }

    #[test]
    fn growth_tier2_count_and_cadence() {
        let mut i = input(50_000);
        i.state.nudge.last_nudge_shown_tokens = 20_000;
        i.state.blocks = t1_blocks(5, 0);
        let d = decide_nudge(&i);
        assert!(d.should_inject);
        assert_eq!(d.tier, Some(Tier::T2));
        assert!(
            d.reason.starts_with("growth: tier 2 ready (5 block(s), "),
            "{}",
            d.reason
        );
        assert_eq!(d.tier_target_blocks.len(), 5);

        i.state
            .nudge
            .last_shown_by_tier
            .insert(Tier::T2, 50_000 - 100);
        let d = decide_nudge(&i);
        assert!(!d.should_inject);
        assert!(
            d.reason.starts_with("blocked: T2 (cadence); "),
            "{}",
            d.reason
        );

        i.state.blocks.clear();
        let d = decide_nudge(&i);
        assert!(!d.should_inject);
        assert!(
            d.reason.starts_with("growth ready but no tier qualifies; "),
            "{}",
            d.reason
        );
    }

    #[test]
    fn growth_reference() {
        let mut i = input(50_000);
        i.state.nudge.last_per_message_nudge_tokens = 10_000;
        let d = decide_nudge(&i);
        assert_eq!(d.breakdown.growth_reference, 10_000);
        assert_eq!(d.breakdown.growth, 40_000);
    }

    #[test]
    fn stamp_nudge_rules() {
        let cfg = Config::new(100_000);
        let none = NudgeDecision::default();

        let mut st = CompressionState::default();
        stamp_nudge(&mut st, &cfg, 1234, &none);
        assert_eq!(st.nudge.last_per_message_nudge_tokens, 1234);
        assert_eq!(st.nudge.last_nudge_shown_tokens, 0);

        let mut st = CompressionState::default();
        st.nudge.last_per_message_nudge_tokens = 100_000;
        st.nudge.last_nudge_shown_tokens = 90_000;
        st.nudge.last_shown_by_tier.insert(Tier::T2, 1);
        stamp_nudge(&mut st, &cfg, 40_000, &none);
        assert_eq!(st.nudge.last_per_message_nudge_tokens, 40_000);
        assert_eq!(st.nudge.last_nudge_shown_tokens, 0);
        assert!(st.nudge.last_shown_by_tier.is_empty());

        let inject = |tier| NudgeDecision {
            should_inject: true,
            tier,
            ..NudgeDecision::default()
        };
        stamp_nudge(&mut st, &cfg, 45_000, &inject(Some(Tier::T2)));
        assert_eq!(st.nudge.last_per_message_nudge_tokens, 40_000);
        assert_eq!(st.nudge.last_nudge_shown_tokens, 45_000);
        assert_eq!(st.nudge.last_shown_by_tier.get(&Tier::T2), Some(&45_000));

        let mut st = CompressionState::default();
        stamp_nudge(&mut st, &cfg, 7, &inject(None));
        assert_eq!(st.nudge.last_nudge_shown_tokens, 7);
        assert!(st.nudge.last_shown_by_tier.is_empty());
    }

    #[test]
    fn context_breakdown_buckets() {
        let msgs = vec![
            result("s", "X", "Bash", &format!("{SUMMARY_HEADER} abcd")),
            call("c", "Y", "Bash", "abcdefgh"),
            asst("k", "```rs```"),
            user("t", "abcd"),
            user("e", ""),
        ];
        let bd = compute_context_breakdown(&msgs, None);
        assert_eq!(
            bd.get("summaries"),
            Some(&default_count_tokens(&msgs[0].text))
        );
        assert_eq!(bd.get("tool"), Some(&2));
        assert_eq!(bd.get("code"), Some(&2));
        assert_eq!(bd.get("text"), Some(&1));

        let bd = compute_context_breakdown(&[user("e", "")], None);
        assert_eq!(bd.get("text"), Some(&0));

        let fixed: TokenCountFn = std::sync::Arc::new(|_| 10);
        let bd = compute_context_breakdown(&msgs[3..], Some(&fixed));
        assert_eq!(bd.get("text"), Some(&20));
    }

    #[test]
    fn format_breakdown_cases() {
        let mut d = NudgeDecision {
            context_breakdown: [
                ("text".to_owned(), 500),
                ("tool".to_owned(), 2000),
                ("code".to_owned(), 0),
            ]
            .into(),
            ..NudgeDecision::default()
        };
        d.breakdown.growth = 1500;
        assert_eq!(
            format_breakdown(&d),
            "Context breakdown: 2.0K tool | 500 text\n+1.5K since last nudge"
        );
        d.breakdown.growth = 0;
        assert_eq!(
            format_breakdown(&d),
            "Context breakdown: 2.0K tool | 500 text"
        );
        d.context_breakdown = [("text".to_owned(), 0)].into();
        assert_eq!(format_breakdown(&d), "");
        d.context_breakdown.clear();
        assert_eq!(format_breakdown(&d), "");
    }

    fn cr(start: &str, end: &str, count: usize, tokens: u64) -> RangeInfo {
        RangeInfo {
            start_ref: start.into(),
            end_ref: end.into(),
            count,
            tokens,
            tool_pct: 60,
            text_pct: 40,
            ..RangeInfo::default()
        }
    }

    fn pr(start: &str, end: &str, count: usize, tokens: u64) -> ProtectedRange {
        ProtectedRange {
            start_ref: start.into(),
            end_ref: end.into(),
            count,
            tokens,
            tools: vec!["Compress".into()],
        }
    }

    #[test]
    fn format_ranges_cases() {
        assert_eq!(
            format_ranges(&[], &[]),
            "[No specific ranges detected — compress any consumed content.]"
        );
        let c = cr("m00001", "m00010", 10, 2500);
        assert_eq!(
            format_ranges(std::slice::from_ref(&c), &[]),
            "Compressible ranges (1, oldest first):\n  m00001–m00010  10 msgs  2.5K [tool 60% | text 40%]"
        );
        assert_eq!(
            format_ranges(std::slice::from_ref(&c), &[pr("m00011", "m00012", 2, 800)]),
            "Compressible ranges (1, oldest first):\n  m00001–m00012  12 msgs  3.3K [2.5K compressible | 800 protected: Compress]"
        );
        assert!(
            format_ranges(std::slice::from_ref(&c), &[pr("m00013", "m00014", 2, 800)])
                .starts_with("Compressible ranges (2,")
        );
        assert_eq!(
            format_ranges(&[], &[pr("m00011", "m00012", 2, 800)]),
            "Compressible ranges (1, oldest first):\n  m00011–m00012  2 msgs  800 [PROTECTED: Compress — not compressible]"
        );

        let one_user = RangeInfo {
            user_msgs: 1,
            ..c.clone()
        };
        assert!(format_ranges(&[one_user], &[]).ends_with("[tool 60% | text 40%] · 1 user msg"));
        let two_users = RangeInfo {
            user_msgs: 2,
            ..c.clone()
        };
        assert!(format_ranges(&[two_users], &[]).ends_with(" · 2 user msgs"));
        let dangerous = RangeInfo {
            dangerous: true,
            ..c.clone()
        };
        assert!(
            format_ranges(&[dangerous], &[])
                .ends_with("  \u{26a0}\u{fe0f} NOT recommended unless you are certain.")
        );

        let out = format_ranges(
            &[cr("m00020", "m00021", 2, 10), cr("m00001", "m00002", 2, 10)],
            &[],
        );
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines[1].starts_with("  m00001–m00002"));
        assert!(lines[2].starts_with("  m00020–m00021"));
    }

    fn spans(n: usize) -> Vec<BlockSpan> {
        (1..=n)
            .map(|i| BlockSpan {
                block_id: format!("b{i}"),
                tier: Tier::T1,
                start_ref: "m00001".into(),
                end_ref: "m00005".into(),
            })
            .collect()
    }

    #[test]
    fn format_block_map_cases() {
        assert_eq!(format_block_map(&[]), "");
        assert_eq!(
            format_block_map(&spans(3)),
            "Active blocks (3): b1(T1)=m00001–m00005 · b2(T1)=m00001–m00005 · b3(T1)=m00001–m00005"
        );
        let ten = format_block_map(&spans(10));
        assert!(
            ten.starts_with("Active blocks (10): …+2 older · b3(T1)=m00001–m00005 · "),
            "{ten}"
        );
        assert!(ten.ends_with("b10(T1)=m00001–m00005"));
    }

    #[test]
    fn format_tier_target_blocks_cases() {
        assert_eq!(
            format_tier_target_blocks(&[]),
            "Target blocks: (none — no tier blocks found)"
        );
        let eff: Vec<String> = (0..12).map(|i| format!("id{i}")).collect();
        let b = CompressionBlock {
            topic: "auth".into(),
            compressed_tokens: 2500,
            summary: "s".repeat(400),
            effective_message_ids: eff,
            ..block("b1", Tier::T1, true, &[])
        };
        assert_eq!(
            format_tier_target_blocks(&[b]),
            "Target tier-1 blocks to distill (1):\n  b1  12 msgs  2.5K→100  \"auth\""
        );
    }

    #[test]
    fn render_gentle() {
        let d = NudgeDecision::default();
        let (voice, t) = render_nudge_text(&d, &NudgeSections::default());
        assert_eq!(voice, NudgeVoice::Gentle);
        assert!(t.starts_with(DEFAULT_EFFICIENCY_NOTE));
        assert!(t.ends_with(
            "💡 Compress all ranges in one call (pass multiple content entries: `content: [{...}, {...}]`)."
        ));
        assert!(!t.contains("Active blocks ("));

        let custom = NudgeSections {
            efficiency_note: Some("CUSTOM".into()),
            ..NudgeSections::default()
        };
        assert!(render_nudge_text(&d, &custom).1.starts_with("CUSTOM\n"));
        let removed = NudgeSections {
            efficiency_note: Some(String::new()),
            ..NudgeSections::default()
        };
        assert!(
            render_nudge_text(&d, &removed)
                .1
                .starts_with(COMPRESS_PHILOSOPHY)
        );

        let with_map = NudgeDecision {
            active_block_spans: spans(1),
            ..NudgeDecision::default()
        };
        let (_, t) = render_nudge_text(&with_map, &NudgeSections::default());
        assert!(t.contains("\n\nActive blocks (1): b1(T1)=m00001–m00005\n"));
    }

    #[test]
    fn render_emergency() {
        let mut d = NudgeDecision::default();
        d.breakdown.over_limit = true;
        d.truncated_count = 3;
        let (voice, t) = render_nudge_text(&d, &NudgeSections::default());
        assert_eq!(voice, NudgeVoice::Emergency);
        assert!(t.starts_with(DEFAULT_EMERGENCY_HEADER));
        assert!(t.contains("3 tool result(s) were mechanically truncated"));

        let mut d = NudgeDecision::default();
        d.breakdown.emergency = true;
        let (voice, t) = render_nudge_text(&d, &NudgeSections::default());
        assert_eq!(voice, NudgeVoice::Emergency);
        assert!(!t.contains("mechanically truncated"));
    }

    #[test]
    fn render_tier_nudges() {
        let d = NudgeDecision {
            tier: Some(Tier::T2),
            ..NudgeDecision::default()
        };
        let (voice, t) = render_nudge_text(&d, &NudgeSections::default());
        assert_eq!(voice, NudgeVoice::Gentle);
        assert!(t.contains("[TIER 2 DISTILLATION TRIGGER]"));
        assert!(t.contains(r#"startId: "b1", endId: "b5""#));
        assert!(t.contains("Target blocks: (none — no tier blocks found)"));

        let targeted = NudgeDecision {
            tier: Some(Tier::T2),
            tier_target_blocks: vec![
                block("b2", Tier::T1, true, &[]),
                block("b3", Tier::T1, true, &[]),
                block("b4", Tier::T1, true, &[]),
            ],
            ..NudgeDecision::default()
        };
        let (_, t) = render_nudge_text(&targeted, &NudgeSections::default());
        assert!(t.contains(r#"startId: "b2", endId: "b4""#));

        let mut t3 = NudgeDecision {
            tier: Some(Tier::T3),
            ..NudgeDecision::default()
        };
        t3.breakdown.emergency = true;
        let (voice, t) = render_nudge_text(&t3, &NudgeSections::default());
        assert_eq!(voice, NudgeVoice::Emergency);
        assert!(t.contains("[EMERGENCY — TIER 3 CONDENSATION]"));
    }

    #[test]
    fn nudge_voice_and_sections_serde() {
        assert_eq!(NudgeVoice::Gentle.as_str(), "gentle");
        assert_eq!(NudgeVoice::Emergency.as_str(), "emergency");
        assert_eq!("gentle".parse::<NudgeVoice>().unwrap(), NudgeVoice::Gentle);
        assert_eq!(
            serde_json::to_string(&NudgeVoice::Emergency).unwrap(),
            "\"emergency\""
        );

        let s = NudgeSections {
            efficiency_note: Some("note".into()),
            emergency_header: Some("hdr".into()),
            t2_guidance: None,
            t3_guidance: Some(String::new()),
        };
        let snake = serde_json::to_string(&s).unwrap();
        assert!(snake.contains("\"efficiency_note\":\"note\""), "{snake}");
        assert_eq!(serde_json::from_str::<NudgeSections>(&snake).unwrap(), s);

        let legacy = r#"{"EfficiencyNote":"note","EmergencyHeader":"hdr","T2Guidance":null,"T3Guidance":""}"#;
        assert_eq!(serde_json::from_str::<NudgeSections>(legacy).unwrap(), s);
    }
}
