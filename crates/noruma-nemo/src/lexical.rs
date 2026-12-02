//! Unicode-aware lexical tokenization, stopword filtering (English + Vietnamese), identifier
//! splitting, declared synonym expansion, morphological variants (len >= 4), and coverage scoring.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

static STOPWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        // English common stopwords (including "that" per OMP #15512)
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
        "did", "do", "does", "done", "for", "from", "had", "has", "have", "he", "her", "here",
        "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me",
        "more", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
        "those", "to", "too", "up", "us", "very", "was", "we", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "would", "you", "your",
        // Vietnamese common stopwords / pronouns (fixes OMP #16723 "tôi" -> participant "i")
        "tôi", "mình", "bạn", "anh", "chị", "em", "nó", "họ", "chúng", "ta", "là", "và", "của",
        "cho", "trong", "với", "từ", "được", "có", "không", "một", "các", "những", "này", "đó",
        "kia", "khi", "thì", "mà", "như", "để", "về", "ở", "tại", "hay", "hoặc", "đã", "đang",
        "sẽ", "rất", "cũng", "vẫn", "đều", "chỉ", "nếu", "vì", "nên",
    ]
    .into_iter()
    .collect()
});

/// Returns `true` when `token` is a stopword (case-insensitive, Unicode-aware).
pub fn is_stopword(token: &str) -> bool {
    let lower = token.to_lowercase();
    STOPWORDS.contains(lower.as_str())
}

/// Tokenizes text into normalized search tokens:
/// - Keeps whole Unicode words (including Vietnamese diacritics like `hà`, `nội`)
/// - Splits underscore-separated identifiers (`snake_case` -> `snake`, `case`, plus full token)
/// - Keeps alphanumeric tokens starting with digits intact (e.g. `1password` does NOT split into
///   `pass` / `word`, matching OMP lexical guarantees)
/// - Drops tokens shorter than 2 chars and stopwords.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut current = String::new();

    let flush = |buf: &mut String, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if buf.is_empty() {
            return;
        }
        let raw = std::mem::take(buf);
        let lower = raw.to_lowercase();
        let char_len = lower.chars().count();
        if char_len >= 2 && !is_stopword(&lower) && seen.insert(lower.clone()) {
            out.push(lower.clone());
        }
        // Underscore-separated identifier parts (e.g. `working_memory` -> `working`, `memory`).
        if lower.contains('_') {
            for part in lower.split('_') {
                if part.chars().count() >= 2 && !is_stopword(part) && seen.insert(part.to_owned()) {
                    out.push(part.to_owned());
                }
            }
        }
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else {
            flush(&mut current, &mut out, &mut seen);
        }
    }
    flush(&mut current, &mut out, &mut seen);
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

/// Expands a query token into its matching equivalence set (morphological variants + declared synonyms).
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

/// Computes normalized lexical coverage in `[0.0, 1.0]` of `query` tokens against `document` tokens
/// using whole-token, identifier-part, synonym, and morphological matching.
///
/// Guarantees `redis` does NOT match `redistribution` and `1Password` does NOT match `pass`/`word`.
pub fn lexical_coverage(
    query: &str,
    document: &str,
    synonyms: &HashMap<String, Vec<String>>,
) -> f64 {
    let q_tokens = tokenize(query);
    if q_tokens.is_empty() {
        return 0.0;
    }
    let doc_tokens: HashSet<String> = tokenize(document).into_iter().collect();
    if doc_tokens.is_empty() {
        return 0.0;
    }
    let mut matched = 0usize;
    for qt in &q_tokens {
        let forms = expand_token(qt, synonyms);
        if forms.iter().any(|f| doc_tokens.contains(f)) {
            matched += 1;
        }
    }
    matched as f64 / q_tokens.len() as f64
}

/// Builds a safe SQLite FTS5 `OR` query string from tokenized query terms (each quoted to prevent
/// FTS5 syntax errors on punctuation or reserved keywords like `NOT`/`AND`/`OR`).
pub fn build_sqlite_fts_query(
    query: &str,
    synonyms: &HashMap<String, Vec<String>>,
) -> Option<String> {
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return None;
    }
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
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
pub fn build_pg_tsquery(query: &str, synonyms: &HashMap<String, Vec<String>>) -> Option<String> {
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return None;
    }
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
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
pub fn extract_entities(text: &str) -> Vec<String> {
    let mut entities = Vec::new();
    let mut seen = HashSet::new();

    let mut phrase: Vec<String> = Vec::new();
    let flush_phrase =
        |phrase: &mut Vec<String>, entities: &mut Vec<String>, seen: &mut HashSet<String>| {
            if phrase.is_empty() {
                return;
            }
            let joined = phrase.join(" ");
            phrase.clear();
            let lower = joined.to_lowercase();
            if !is_stopword(&lower) && lower.chars().count() >= 2 && seen.insert(lower) {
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
            phrase.push(trimmed.to_owned());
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
    }
}
