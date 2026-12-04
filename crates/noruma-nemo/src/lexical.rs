//! Unicode-aware lexical tokenization, stopword filtering (English + Vietnamese), identifier
//! splitting, declared synonym expansion, morphological variants (len >= 4), pre-compiled lexical
//! queries, and coverage scoring.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use rustc_hash::FxHashSet;

/// Returns `true` when an already-lowercased `token` is an English or Vietnamese stopword.
#[inline]
#[must_use]
pub fn is_stopword_lower(lower: &str) -> bool {
    if lower.len() > 8 {
        return false;
    }
    matches!(
        lower,
        // English common stopwords (including "that" per OMP #15512)
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "been"
            | "being"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "done"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "him"
            | "his"
            | "how"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "just"
            | "me"
            | "more"
            | "my"
            | "no"
            | "not"
            | "of"
            | "on"
            | "or"
            | "our"
            | "out"
            | "she"
            | "should"
            | "so"
            | "some"
            | "such"
            | "than"
            | "that"
            | "the"
            | "their"
            | "them"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "to"
            | "too"
            | "up"
            | "us"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
            // Vietnamese common stopwords / pronouns (fixes OMP #16723 "tôi" -> participant "i")
            | "tôi"
            | "mình"
            | "bạn"
            | "anh"
            | "chị"
            | "em"
            | "nó"
            | "họ"
            | "chúng"
            | "ta"
            | "là"
            | "và"
            | "của"
            | "cho"
            | "trong"
            | "với"
            | "từ"
            | "được"
            | "có"
            | "không"
            | "một"
            | "các"
            | "những"
            | "này"
            | "đó"
            | "kia"
            | "khi"
            | "thì"
            | "mà"
            | "như"
            | "để"
            | "về"
            | "ở"
            | "tại"
            | "hay"
            | "hoặc"
            | "đã"
            | "đang"
            | "sẽ"
            | "rất"
            | "cũng"
            | "vẫn"
            | "đều"
            | "chỉ"
            | "nếu"
            | "vì"
            | "nên"
    )
}

/// Returns `true` when `token` is a stopword (case-insensitive, Unicode-aware).
#[inline]
#[must_use]
pub fn is_stopword(token: &str) -> bool {
    if token.len() > 12 {
        return false;
    }
    if token.is_ascii() {
        if token.len() > 6 {
            return false;
        }
        if !token.bytes().any(|b| b.is_ascii_uppercase()) {
            return is_stopword_lower(token);
        }
        let mut buf = [0u8; 6];
        for (dst, &src) in buf[..token.len()].iter_mut().zip(token.as_bytes()) {
            *dst = src.to_ascii_lowercase();
        }
        return std::str::from_utf8(&buf[..token.len()]).is_ok_and(is_stopword_lower);
    }
    if !token.chars().any(char::is_uppercase) {
        return is_stopword_lower(token);
    }
    let lower = token.to_lowercase();
    is_stopword_lower(&lower)
}

/// Streams normalized (lowercased, `char_len >= 2`) whole tokens and underscore-separated
/// identifier parts from `text` with zero heap allocations on the common path.
#[inline]
fn visit_tokens<F>(text: &str, mut visit: F)
where
    F: FnMut(&str) -> ControlFlow<()>,
{
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut stack_buf = [0u8; 64];
    let mut overflow = String::new();

    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if !(b.is_ascii_alphanumeric() || b == b'_') {
                i += 1;
                continue;
            }
        } else {
            let Some(ch) = text[i..].chars().next() else {
                break;
            };
            if !ch.is_alphanumeric() {
                i += ch.len_utf8();
                continue;
            }
        }

        let start = i;
        let mut is_ascii = true;
        let mut has_upper = false;
        let mut has_underscore = false;

        while i < len {
            let b = bytes[i];
            if b < 0x80 {
                if b.is_ascii_alphanumeric() {
                    has_upper |= b.is_ascii_uppercase();
                    i += 1;
                } else if b == b'_' {
                    has_underscore = true;
                    i += 1;
                } else {
                    break;
                }
            } else {
                let Some(ch) = text[i..].chars().next() else {
                    break;
                };
                if ch.is_alphanumeric() {
                    is_ascii = false;
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        }

        let span = &text[start..i];
        if is_ascii {
            if span.len() < 2 {
                continue;
            }
            let lower: &str = if !has_upper {
                span
            } else if span.len() <= stack_buf.len() {
                for (dst, &src) in stack_buf[..span.len()].iter_mut().zip(span.as_bytes()) {
                    *dst = src.to_ascii_lowercase();
                }
                std::str::from_utf8(&stack_buf[..span.len()]).expect("ascii is valid utf-8")
            } else {
                overflow.clear();
                overflow.push_str(span);
                overflow.make_ascii_lowercase();
                &overflow
            };

            if visit(lower).is_break() {
                return;
            }
            if has_underscore {
                for part in lower.split('_') {
                    if part.len() >= 2 && visit(part).is_break() {
                        return;
                    }
                }
            }
        } else {
            let mut pos = 0usize;
            let mut char_count = 0usize;
            let mut fits_stack = true;
            for ch in span.chars() {
                for lc in ch.to_lowercase() {
                    char_count += 1;
                    let clen = lc.len_utf8();
                    if fits_stack && pos + clen <= stack_buf.len() {
                        lc.encode_utf8(&mut stack_buf[pos..pos + clen]);
                        pos += clen;
                    } else {
                        if fits_stack {
                            overflow.clear();
                            if let Ok(prefix) = std::str::from_utf8(&stack_buf[..pos]) {
                                overflow.push_str(prefix);
                            }
                            fits_stack = false;
                        }
                        overflow.push(lc);
                    }
                }
            }
            if char_count < 2 {
                continue;
            }
            let lower: &str = if fits_stack {
                std::str::from_utf8(&stack_buf[..pos]).expect("encoded utf-8 is valid")
            } else {
                &overflow
            };
            if visit(lower).is_break() {
                return;
            }
            if has_underscore {
                for part in lower.split('_') {
                    if part.chars().count() >= 2 && visit(part).is_break() {
                        return;
                    }
                }
            }
        }
    }
}

/// Tokenizes text into normalized search tokens:
/// - Keeps whole Unicode words (including Vietnamese diacritics like `hà`, `nội`)
/// - Splits underscore-separated identifiers (`snake_case` -> `snake`, `case`, plus full token)
/// - Keeps alphanumeric tokens starting with digits intact (e.g. `1password` does NOT split into
///   `pass` / `word`, matching OMP lexical guarantees)
/// - Drops tokens shorter than 2 chars and stopwords.
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    const HASH_THRESHOLD: usize = 24;
    let mut out: Vec<String> = Vec::with_capacity((text.len() / 8).clamp(8, 64));
    let mut seen: Option<FxHashSet<String>> = None;

    visit_tokens(text, |tok| {
        if is_stopword_lower(tok) {
            return ControlFlow::Continue(());
        }
        if let Some(set) = &mut seen {
            if !set.contains(tok) {
                let owned = tok.to_owned();
                set.insert(owned.clone());
                out.push(owned);
            }
        } else if !out.iter().any(|existing| existing == tok) {
            out.push(tok.to_owned());
            if out.len() >= HASH_THRESHOLD {
                let mut set =
                    FxHashSet::with_capacity_and_hasher(out.len() * 2, Default::default());
                for s in &out {
                    set.insert(s.clone());
                }
                seen = Some(set);
            }
        }
        ControlFlow::Continue(())
    });
    out
}

/// Generates morphological variants for a word of length >= 4 characters, matching OMP's
/// lexical rules:
/// - word + `s`, `es`, `d`, `ed`, `ing`, `er`, `ers`, `ment`, `ments`
/// - final `e` -> `ing`, `ion`, `ions`
/// - final `y` -> `ies`, `ied`
///
/// Also generates reverse stems for matching inflected queries against base forms (`backups` -> `backup`,
/// `caching` -> `cache`, `facts` -> `fact`).
#[must_use]
pub fn morphological_variants(word: &str) -> HashSet<String> {
    let lower = word.to_lowercase();
    let mut set = HashSet::new();
    set.insert(lower.clone());

    // Only apply English morphological suffixes to pure ASCII alphabetic words >= 4 chars.
    if !lower.is_ascii() || !lower.bytes().all(|b| b.is_ascii_alphabetic()) {
        return set;
    }

    let len = lower.len();
    if len >= 4 {
        for suf in ["s", "es", "d", "ed", "ing", "er", "ers", "ment", "ments"] {
            set.insert(format!("{lower}{suf}"));
        }
        if let Some(stem) = lower.strip_suffix('e')
            && stem.len() >= 3
        {
            for suf in ["ing", "ion", "ions"] {
                set.insert(format!("{stem}{suf}"));
            }
        }
        if let Some(stem) = lower.strip_suffix('y')
            && stem.len() >= 3
        {
            for suf in ["ies", "ied"] {
                set.insert(format!("{stem}{suf}"));
            }
        }
    }

    // Reverse stems so inflected queries match base words (e.g. `caching` -> `cache`, `facts` -> `fact`).
    for (suf, restore) in [
        ("ments", ""),
        ("ment", ""),
        ("ions", "e"),
        ("ion", "e"),
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("ing", "e"),
        ("ers", ""),
        ("er", ""),
        ("es", ""),
        ("ed", ""),
        ("d", ""),
        ("s", ""),
    ] {
        if let Some(stem) = lower.strip_suffix(suf)
            && stem.len() >= 4 - restore.len()
        {
            let candidate = format!("{stem}{restore}");
            if candidate.len() >= 4 {
                set.insert(candidate);
            }
        }
    }
    set
}

#[inline]
fn is_ascii_alpha(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic())
}

#[inline]
fn prefix2_u16(s: &str) -> u16 {
    let b = s.as_bytes();
    u16::from_ne_bytes([b[0], b[1]])
}

/// Zero-allocation equivalence predicate for whether `derived` is a forward morphological variant
/// of `base` (assuming both are lowercased and `base` is ASCII alphabetic).
#[inline]
fn is_forward_morph(base: &str, derived: &str) -> bool {
    let blen = base.len();
    let dlen = derived.len();
    if blen < 4 || dlen <= blen || dlen > blen + 5 {
        return false;
    }
    let bb = base.as_bytes();
    let db = derived.as_bytes();
    if bb[..blen - 1] != db[..blen - 1] {
        return false;
    }
    let last = bb[blen - 1];
    if db[blen - 1] == last {
        matches!(
            &db[blen..],
            b"s" | b"es" | b"d" | b"ed" | b"ing" | b"er" | b"ers" | b"ment" | b"ments"
        )
    } else {
        let tail = &db[blen - 1..];
        match last {
            b'e' => matches!(tail, b"ing" | b"ion" | b"ions"),
            b'y' => matches!(tail, b"ies" | b"ied"),
            _ => false,
        }
    }
}

/// Zero-allocation equivalence check matching `morphological_variants(root).contains(doc_tok)`
/// for already-lowercased strings.
#[inline]
fn is_morphological_match(root: &str, root_ascii_alpha: bool, doc_tok: &str) -> bool {
    if root == doc_tok {
        return true;
    }
    if !root_ascii_alpha {
        return false;
    }
    is_forward_morph(root, doc_tok) || is_forward_morph(doc_tok, root)
}

/// Expands a query token into its matching equivalence set (morphological variants + declared synonyms).
#[must_use]
pub fn expand_token(token: &str, synonyms: &HashMap<String, Vec<String>>) -> HashSet<String> {
    let mut expanded = morphological_variants(token);
    let lower = token.to_lowercase();
    if let Some(syns) = synonyms.get(&lower) {
        for s in syns {
            let sl = s.trim().to_lowercase();
            if !sl.is_empty() {
                expanded.extend(morphological_variants(&sl));
            }
        }
    }
    for (k, vals) in synonyms {
        if vals.iter().any(|v| v.eq_ignore_ascii_case(&lower)) {
            expanded.extend(morphological_variants(k));
        }
    }
    expanded
}

#[derive(Clone, Debug)]
struct CompiledRoot {
    root: String,
    token_idx: usize,
    prefix2: u16,
    ascii_alpha: bool,
}

/// Pre-compiled lexical query that tokenizes and resolves synonyms ONCE per recall call so
/// per-document [`CompiledLexicalQuery::coverage`] executes with zero heap allocations.
#[derive(Clone, Debug)]
pub struct CompiledLexicalQuery {
    token_count: usize,
    roots: Vec<CompiledRoot>,
    first_byte_mask: u64,
}

impl CompiledLexicalQuery {
    /// Compiles `query` with declared `synonyms` once for repeated evaluation across documents.
    #[must_use]
    pub fn new(query: &str, synonyms: &HashMap<String, Vec<String>>) -> Self {
        let q_tokens = tokenize(query);
        let token_count = q_tokens.len();
        if token_count == 0 {
            return Self {
                token_count: 0,
                roots: Vec::new(),
                first_byte_mask: 0,
            };
        }

        let mut roots = Vec::with_capacity(token_count * 2);
        let mut first_byte_mask = 0u64;

        let mut push_root = |root: String, token_idx: usize| {
            if root.chars().count() < 2 {
                return;
            }
            let b0 = root.as_bytes()[0];
            let prefix2 = prefix2_u16(&root);
            let ascii_alpha = is_ascii_alpha(&root);
            first_byte_mask |= 1u64 << (b0 & 63);
            roots.push(CompiledRoot {
                root,
                token_idx,
                prefix2,
                ascii_alpha,
            });
        };

        for (token_idx, qt) in q_tokens.into_iter().enumerate() {
            if !synonyms.is_empty() {
                if let Some(syns) = synonyms.get(&qt) {
                    for s in syns {
                        let sl = s.trim().to_lowercase();
                        if !sl.is_empty() {
                            push_root(sl, token_idx);
                        }
                    }
                }
                for (k, vals) in synonyms {
                    if vals.iter().any(|v| v.eq_ignore_ascii_case(&qt)) {
                        push_root(k.to_lowercase(), token_idx);
                    }
                }
            }
            push_root(qt, token_idx);
        }

        Self {
            token_count,
            roots,
            first_byte_mask,
        }
    }

    /// Returns `true` when the compiled query contains no searchable tokens.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.token_count == 0
    }

    /// Returns the number of unique non-stopword query tokens.
    #[inline]
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_count
    }

    /// Computes normalized lexical coverage in `[0.0, 1.0]` of this compiled query against
    /// `document` with zero per-document heap allocations.
    #[must_use]
    pub fn coverage(&self, document: &str) -> f64 {
        if self.token_count == 0 {
            return 0.0;
        }
        if self.token_count <= 64 {
            let all_mask = if self.token_count == 64 {
                u64::MAX
            } else {
                (1u64 << self.token_count) - 1
            };
            let mut matched_mask = 0u64;
            let fb_mask = self.first_byte_mask;

            visit_tokens(document, |tok| {
                let bytes = tok.as_bytes();
                if (fb_mask & (1u64 << (bytes[0] & 63))) == 0 {
                    return ControlFlow::Continue(());
                }
                let p2 = u16::from_ne_bytes([bytes[0], bytes[1]]);
                let mut stopword_checked = false;
                for r in &self.roots {
                    let bit = 1u64 << r.token_idx;
                    if (matched_mask & bit) != 0 || r.prefix2 != p2 {
                        continue;
                    }
                    if is_morphological_match(&r.root, r.ascii_alpha, tok) {
                        if !stopword_checked {
                            if is_stopword_lower(tok) {
                                break;
                            }
                            stopword_checked = true;
                        }
                        matched_mask |= bit;
                        if matched_mask == all_mask {
                            return ControlFlow::Break(());
                        }
                    }
                }
                ControlFlow::Continue(())
            });
            return f64::from(matched_mask.count_ones()) / (self.token_count as f64);
        }

        // Fallback for queries with > 64 unique tokens.
        let mut matched = vec![false; self.token_count];
        let mut matched_count = 0usize;
        let fb_mask = self.first_byte_mask;
        visit_tokens(document, |tok| {
            let bytes = tok.as_bytes();
            if (fb_mask & (1u64 << (bytes[0] & 63))) == 0 {
                return ControlFlow::Continue(());
            }
            let p2 = u16::from_ne_bytes([bytes[0], bytes[1]]);
            let mut stopword_checked = false;
            for r in &self.roots {
                if matched[r.token_idx] || r.prefix2 != p2 {
                    continue;
                }
                if is_morphological_match(&r.root, r.ascii_alpha, tok) {
                    if !stopword_checked {
                        if is_stopword_lower(tok) {
                            break;
                        }
                        stopword_checked = true;
                    }
                    matched[r.token_idx] = true;
                    matched_count += 1;
                    if matched_count == self.token_count {
                        return ControlFlow::Break(());
                    }
                }
            }
            ControlFlow::Continue(())
        });
        matched_count as f64 / self.token_count as f64
    }
}

/// Zero-allocation stack fast path for one-shot [`lexical_coverage`] on lowercase ASCII queries.
#[inline]
fn lexical_coverage_stack_fast<'a>(
    query: &'a str,
    document: &str,
    synonyms: &'a HashMap<String, Vec<String>>,
) -> Option<f64> {
    if !query.is_ascii() || query.bytes().any(|b| b.is_ascii_uppercase()) {
        return None;
    }

    const MAX_Q_TOKENS: usize = 16;
    const MAX_ROOTS: usize = 32;
    let mut q_tokens = [""; MAX_Q_TOKENS];
    let mut q_len = 0usize;
    let mut roots: [(&str, u8, u16, bool); MAX_ROOTS] = [("", 0, 0, false); MAX_ROOTS];
    let mut r_len = 0usize;
    let mut first_byte_mask = 0u64;
    let mut overflowed = false;

    let bytes = query.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let mut add_query_token = |qt: &'a str| -> bool {
        if qt.len() < 2 || is_stopword_lower(qt) {
            return true;
        }
        if q_tokens[..q_len].contains(&qt) {
            return true;
        }
        if q_len >= MAX_Q_TOKENS {
            return false;
        }
        let tidx = q_len as u8;
        q_tokens[q_len] = qt;
        q_len += 1;

        if r_len >= MAX_ROOTS {
            return false;
        }
        first_byte_mask |= 1u64 << (qt.as_bytes()[0] & 63);
        roots[r_len] = (qt, tidx, prefix2_u16(qt), is_ascii_alpha(qt));
        r_len += 1;

        if !synonyms.is_empty() {
            if let Some(syns) = synonyms.get(qt) {
                for s in syns {
                    let st = s.trim();
                    if st.is_empty() {
                        continue;
                    }
                    if !st.is_ascii() || st.bytes().any(|b| b.is_ascii_uppercase()) {
                        return false;
                    }
                    if st.len() >= 2 {
                        if r_len >= MAX_ROOTS {
                            return false;
                        }
                        first_byte_mask |= 1u64 << (st.as_bytes()[0] & 63);
                        roots[r_len] = (st, tidx, prefix2_u16(st), is_ascii_alpha(st));
                        r_len += 1;
                    }
                }
            }
            for (k, vals) in synonyms {
                if vals.iter().any(|v| v.eq_ignore_ascii_case(qt)) {
                    if !k.is_ascii() || k.bytes().any(|b| b.is_ascii_uppercase()) {
                        return false;
                    }
                    if k.len() >= 2 {
                        if r_len >= MAX_ROOTS {
                            return false;
                        }
                        first_byte_mask |= 1u64 << (k.as_bytes()[0] & 63);
                        roots[r_len] = (k.as_str(), tidx, prefix2_u16(k), is_ascii_alpha(k));
                        r_len += 1;
                    }
                }
            }
        }
        true
    };

    while i < len {
        let b = bytes[i];
        if !(b.is_ascii_alphanumeric() || b == b'_') {
            i += 1;
            continue;
        }
        let start = i;
        let mut has_underscore = false;
        while i < len {
            let b = bytes[i];
            if b.is_ascii_alphanumeric() {
                i += 1;
            } else if b == b'_' {
                has_underscore = true;
                i += 1;
            } else {
                break;
            }
        }
        let span = &query[start..i];
        if !add_query_token(span) {
            overflowed = true;
            break;
        }
        if has_underscore {
            for part in span.split('_') {
                if !add_query_token(part) {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
        }
    }

    if overflowed {
        return None;
    }
    if q_len == 0 {
        return Some(0.0);
    }

    let all_mask = (1u64 << q_len) - 1;
    let mut matched_mask = 0u64;
    let active_roots = &roots[..r_len];

    visit_tokens(document, |tok| {
        let tb = tok.as_bytes();
        if (first_byte_mask & (1u64 << (tb[0] & 63))) == 0 {
            return ControlFlow::Continue(());
        }
        let p2 = u16::from_ne_bytes([tb[0], tb[1]]);
        let mut stopword_checked = false;
        for &(root, tidx, rp2, ascii_alpha) in active_roots {
            let bit = 1u64 << tidx;
            if (matched_mask & bit) != 0 || rp2 != p2 {
                continue;
            }
            if is_morphological_match(root, ascii_alpha, tok) {
                if !stopword_checked {
                    if is_stopword_lower(tok) {
                        break;
                    }
                    stopword_checked = true;
                }
                matched_mask |= bit;
                if matched_mask == all_mask {
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    });

    Some(f64::from(matched_mask.count_ones()) / (q_len as f64))
}

/// Computes normalized lexical coverage in `[0.0, 1.0]` of `query` tokens against `document` tokens
/// using whole-token, identifier-part, synonym, and morphological matching.
///
/// Guarantees `redis` does NOT match `redistribution` and `1Password` does NOT match `pass`/`word`.
/// When scoring many documents against the same query, prefer [`CompiledLexicalQuery`].
#[must_use]
pub fn lexical_coverage(
    query: &str,
    document: &str,
    synonyms: &HashMap<String, Vec<String>>,
) -> f64 {
    if let Some(score) = lexical_coverage_stack_fast(query, document, synonyms) {
        return score;
    }
    CompiledLexicalQuery::new(query, synonyms).coverage(document)
}

/// Builds a safe SQLite FTS5 `OR` query string from tokenized query terms (each quoted to prevent
/// FTS5 syntax errors on punctuation or reserved keywords like `NOT`/`AND`/`OR`).
#[must_use]
pub fn build_sqlite_fts_query(
    query: &str,
    synonyms: &HashMap<String, Vec<String>>,
) -> Option<String> {
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return None;
    }
    let mut terms = Vec::new();
    let mut seen = FxHashSet::default();
    for t in &tokens {
        for variant in expand_token(t, synonyms) {
            let escaped = variant.replace('"', "");
            if !escaped.is_empty() && seen.insert(escaped.clone()) {
                terms.push(format!("\"{escaped}\""));
            }
            if terms.len() >= 48 {
                break;
            }
        }
        if terms.len() >= 48 {
            break;
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

/// Builds a safe PostgreSQL `to_tsquery('simple', ...)` OR expression from expanded tokens.
#[must_use]
pub fn build_pg_tsquery(query: &str, synonyms: &HashMap<String, Vec<String>>) -> Option<String> {
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return None;
    }
    let mut terms = Vec::new();
    let mut seen = FxHashSet::default();
    for t in &tokens {
        for variant in expand_token(t, synonyms) {
            let clean: String = variant
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !clean.is_empty() && seen.insert(clean.clone()) {
                terms.push(clean);
            }
            if terms.len() >= 48 {
                break;
            }
        }
        if terms.len() >= 48 {
            break;
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" | "))
    }
}

/// Extracts candidate multi-word Unicode entities / participants (proper phrases, capitalized spans,
/// snake_case symbols, and non-ASCII capitalized names such as `Hà Nội`, `Nguyễn Văn A`),
/// skipping English & Vietnamese stopwords like `Tôi`.
#[must_use]
pub fn extract_entities(text: &str) -> Vec<String> {
    let mut entities = Vec::new();
    let mut seen = FxHashSet::default();

    let mut phrase: Vec<&str> = Vec::new();
    let flush_phrase =
        |phrase: &mut Vec<&str>, entities: &mut Vec<String>, seen: &mut FxHashSet<String>| {
            if phrase.is_empty() {
                return;
            }
            let joined = phrase.join(" ");
            phrase.clear();
            let lower = joined.to_lowercase();
            if !is_stopword_lower(&lower) && lower.chars().count() >= 2 && seen.insert(lower) {
                entities.push(joined);
            }
        };

    for raw_word in text.split_whitespace() {
        let trimmed = raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if trimmed.is_empty() {
            flush_phrase(&mut phrase, &mut entities, &mut seen);
            continue;
        }
        let ends_sentence = raw_word.ends_with(['.', ',', ';', ':', '!', '?', ')']);
        let first_upper = trimmed.chars().next().is_some_and(char::is_uppercase);
        let is_stop = is_stopword(trimmed);

        if first_upper && (!is_stop || !phrase.is_empty()) {
            phrase.push(trimmed);
            if ends_sentence {
                flush_phrase(&mut phrase, &mut entities, &mut seen);
            }
        } else {
            flush_phrase(&mut phrase, &mut entities, &mut seen);
            // Also keep snake_case technical identifiers as entities.
            if trimmed.contains('_') && trimmed.len() >= 4 {
                let lower = trimmed.to_lowercase();
                if seen.insert(lower.clone()) {
                    entities.push(lower);
                }
            }
        }
    }
    flush_phrase(&mut phrase, &mut entities, &mut seen);
    entities
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_matches_morphology_identifiers_and_blocks_false_substrings() {
        let empty = HashMap::new();
        assert!(lexical_coverage("backup", "nightly backups succeeded", &empty) > 0.99);
        assert!(lexical_coverage("facts", "stored durable fact", &empty) > 0.99);
        assert!(lexical_coverage("caching", "enable response cache", &empty) > 0.99);
        assert!(lexical_coverage("memory", "working_memory table", &empty) > 0.99);
        // Must NOT match substrings across word boundaries
        assert_eq!(
            lexical_coverage("redis", "wealth redistribution plan", &empty),
            0.0
        );
        assert_eq!(
            lexical_coverage("pass word", "stored in 1Password vault", &empty),
            0.0
        );
    }

    #[test]
    fn compiled_query_matches_reference_lexical_coverage() {
        let mut synonyms: HashMap<String, Vec<String>> = HashMap::new();
        synonyms.insert("cache".into(), vec!["memoize".into(), "buffer".into()]);
        synonyms.insert("backup".into(), vec!["snapshot".into(), "archive".into()]);
        synonyms.insert("database".into(), vec!["postgres".into(), "sqlite".into()]);

        let queries = [
            "caching database backups working_memory",
            "Memoize Snapshot",
            "Hà Nội PostgreSQL",
            "having been copying created",
            "the of and",
            "",
        ];
        let docs = [
            "nightly backups of postgres database caching layer with working_memory table and Hà Nội notes",
            "memoizing snapshots and archive in sqlite",
            "we have nothing here",
            "copied copies creation creating",
            "wealth redistribution 1Password",
            "",
        ];

        for q in queries {
            let compiled = CompiledLexicalQuery::new(q, &synonyms);
            for d in docs {
                let fast = lexical_coverage(q, d, &synonyms);
                let comp = compiled.coverage(d);
                // Reference calculation using expand_token + tokenize directly
                let q_tokens = tokenize(q);
                let expected = if q_tokens.is_empty() {
                    0.0
                } else {
                    let doc_set: HashSet<String> = tokenize(d).into_iter().collect();
                    let matched = q_tokens
                        .iter()
                        .filter(|qt| {
                            expand_token(qt, &synonyms)
                                .iter()
                                .any(|f| doc_set.contains(f))
                        })
                        .count();
                    matched as f64 / q_tokens.len() as f64
                };
                assert!(
                    (fast - expected).abs() < 1e-12,
                    "fast mismatch for q={q:?} d={d:?}: got {fast}, want {expected}"
                );
                assert!(
                    (comp - expected).abs() < 1e-12,
                    "compiled mismatch for q={q:?} d={d:?}: got {comp}, want {expected}"
                );
            }
        }
    }

    #[test]
    fn morphological_predicate_matches_variant_set() {
        let words = [
            "cat",
            "cats",
            "use",
            "used",
            "fact",
            "facts",
            "cache",
            "caches",
            "cached",
            "caching",
            "copy",
            "copies",
            "copied",
            "create",
            "creating",
            "creation",
            "creations",
            "deploy",
            "deployment",
            "deployments",
            "backup",
            "backups",
            "working_memory",
            "hà",
            "1password",
            "fly",
            "flies",
            "flie",
        ];
        for a in words {
            let variants = morphological_variants(a);
            let alpha = is_ascii_alpha(a);
            for b in words {
                assert_eq!(
                    is_morphological_match(a, alpha, b),
                    variants.contains(b),
                    "mismatch for a={a:?}, b={b:?}"
                );
            }
        }
    }

    #[test]
    fn unicode_vietnamese_entities_and_stopwords() {
        let ents =
            extract_entities("Tôi đi công tác ở Hà Nội và Nguyễn Văn A dùng working_memory.");
        assert!(ents.iter().any(|e| e == "Hà Nội"), "got {ents:?}");
        assert!(ents.iter().any(|e| e == "Nguyễn Văn A"), "got {ents:?}");
        assert!(ents.iter().any(|e| e == "working_memory"), "got {ents:?}");
        assert!(
            !ents.iter().any(|e| e.eq_ignore_ascii_case("tôi")),
            "got {ents:?}"
        );
        assert!(is_stopword("TÔI"));
        assert!(is_stopword("ĐƯỢC"));
        assert!(is_stopword("SHOULD"));
        assert!(!is_stopword("postgresql"));
    }
}
