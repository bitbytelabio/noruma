//! Tree-sitter syntax probes for candidate edit results, plus the host block resolver
//! (port of omp hashline `syntax.ts`).
//!
//! Parsing is the semantic filter of replacement-boundary repair. An unrecognized language
//! yields no structural evidence, so callers treat empty/`false` as "cannot prove", never as
//! evidence about the edit.

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use lru::LruCache;
use noruma_syntax::NodeSpan;
use xxhash_rust::xxh64::xxh64;

use super::types::{BlockResolverRequest, BlockSpan};

/// Entries per probe cache.
const PARSE_CACHE_MAX: usize = 256;

type Cache<V> = LazyLock<Mutex<LruCache<String, V>>>;

fn new_cache<V>() -> Mutex<LruCache<String, V>> {
    Mutex::new(LruCache::new(
        NonZeroUsize::new(PARSE_CACHE_MAX).unwrap_or(NonZeroUsize::MIN),
    ))
}

static PARSE_CACHE: Cache<bool> = LazyLock::new(new_cache);
static BOUNDARY_CACHE: Cache<Vec<usize>> = LazyLock::new(new_cache);
static CHAIN_CACHE: Cache<Vec<NodeSpan>> = LazyLock::new(new_cache);

fn cache_key(text: &str, path: &str, suffix: &str) -> String {
    format!(
        "{:x}:{}:{path}{suffix}",
        xxh64(text.as_bytes(), 0),
        text.len()
    )
}

fn cached<V: Clone>(cache: &Cache<V>, key: String, compute: impl FnOnce() -> V) -> V {
    if let Some(v) = cache.lock().ok().and_then(|mut c| c.get(&key).cloned()) {
        return v;
    }
    let v = compute();
    if let Ok(mut c) = cache.lock() {
        c.put(key, v.clone());
    }
    v
}

/// Named-node chain (innermost first, root excluded) containing `line`: single-line nodes
/// beginning on the line first, then every enclosing construct. Empty when the language is
/// unknown, the line is blank, or the source cannot parse.
pub fn node_chain<S: AsRef<str>>(lines: &[S], path: &str, line: usize) -> Vec<NodeSpan> {
    let text = join_lines(lines);
    let key = cache_key(&text, path, &format!(":{line}"));
    cached(&CHAIN_CACHE, key, || {
        noruma_syntax::node_chain_at(Path::new(path), &text, line).unwrap_or_default()
    })
}

/// Syntactic node boundaries outside the visible range `start_line..=end_line`.
pub fn enclosing_boundaries<S: AsRef<str>>(
    lines: &[S],
    path: &str,
    start_line: usize,
    end_line: usize,
) -> Vec<usize> {
    let text = join_lines(lines);
    let key = cache_key(&text, path, &format!(":{start_line}:{end_line}"));
    cached(&BOUNDARY_CACHE, key, || {
        noruma_syntax::enclosing_block_boundaries(Path::new(path), &text, &[(start_line, end_line)])
            .unwrap_or_default()
    })
}

/// `true` when `text` parses without a syntax error under the language inferred from
/// `path`. `false` conflates "does not parse" with "cannot tell" (no path, unknown language).
pub fn parses_cleanly(path: Option<&str>, text: &str) -> bool {
    let Some(path) = path else {
        return false;
    };
    let key = cache_key(text, path, "");
    cached(&PARSE_CACHE, key, || {
        noruma_syntax::parses_cleanly(Path::new(path), text) == Some(true)
    })
}

fn join_lines<S: AsRef<str>>(lines: &[S]) -> String {
    let mut out = String::with_capacity(lines.iter().map(|l| l.as_ref().len() + 1).sum());
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(l.as_ref());
    }
    out
}

/// The host block resolver: Markdown headings resolve lexically to their section; every
/// other language resolves to the outermost syntax node beginning on the line.
pub fn resolve_block(req: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    if is_markdown(req.path) {
        return markdown_section(req.text, req.line);
    }
    noruma_syntax::block_at(Path::new(req.path), req.text, req.line).map(|n| BlockSpan {
        start: n.start_line,
        end: n.end_line,
    })
}

fn is_markdown(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("markdown"))
}

/// ATX heading level of `line` (`^#{1,6}\s`).
fn heading_level(line: &str) -> Option<usize> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    let rest = &line[hashes..];
    ((1..=6).contains(&hashes) && rest.starts_with(|c: char| c.is_whitespace())).then_some(hashes)
}

/// Opening (or closing) code fence: up to three spaces, then three or more backticks or
/// tildes. Returns the fence char and run length.
fn fence(line: &str) -> Option<(u8, usize)> {
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    if indent > 3 {
        return None;
    }
    let rest = &line.as_bytes()[indent..];
    let c = *rest.first()?;
    if c != b'`' && c != b'~' {
        return None;
    }
    let run = rest.iter().take_while(|&&b| b == c).count();
    (run >= 3).then_some((c, run))
}

/// Section of the ATX heading on `line`: through the last non-blank line before the next
/// heading of the same or higher level (or EOF). Headings inside fenced code are ignored.
fn markdown_section(text: &str, line: usize) -> Option<BlockSpan> {
    let lines: Vec<&str> = text.split('\n').collect();
    if line == 0 || line > lines.len() {
        return None;
    }
    let mut open_fence: Option<(u8, usize)> = None;
    let mut level = None;
    let mut last_content = line;
    for (i, raw) in lines.iter().enumerate() {
        let n = i + 1;
        let fenced_line = match (open_fence, fence(raw)) {
            (Some((c, len)), Some((fc, flen)))
                if fc == c && flen >= len && raw.trim().len() == flen =>
            {
                open_fence = None;
                true
            }
            (Some(_), _) => true,
            (None, Some(f)) => {
                open_fence = Some(f);
                true
            }
            (None, None) => false,
        };
        if n < line {
            continue;
        }
        if n == line {
            if fenced_line {
                return None;
            }
            level = Some(heading_level(raw)?);
            continue;
        }
        if !fenced_line
            && let Some(l) = heading_level(raw)
            && level.is_some_and(|own| l <= own)
        {
            break;
        }
        if !raw.trim().is_empty() {
            last_content = n;
        }
    }
    level.map(|_| BlockSpan {
        start: line,
        end: last_content,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req<'a>(path: &'a str, text: &'a str, line: usize) -> BlockResolverRequest<'a> {
        BlockResolverRequest { path, text, line }
    }

    #[test]
    fn markdown_sections() {
        let doc =
            "# T\n\n## A\n\ntext\n\n```\n## not a heading\n```\n\n### A1\n\nmore\n\n## B\nb\n";
        assert_eq!(
            resolve_block(&req("d.md", doc, 3)),
            Some(BlockSpan { start: 3, end: 13 })
        );
        assert_eq!(
            resolve_block(&req("d.md", doc, 1)),
            Some(BlockSpan { start: 1, end: 16 })
        );
        assert_eq!(resolve_block(&req("d.md", doc, 5)), None);
        assert_eq!(resolve_block(&req("d.md", doc, 8)), None);
    }

    #[test]
    fn code_blocks_resolve_by_syntax() {
        let py = "def greet(name):\n    msg = name\n    print(msg)\ngreet(1)\n";
        assert_eq!(
            resolve_block(&req("g.py", py, 1)),
            Some(BlockSpan { start: 1, end: 3 })
        );
        assert!(parses_cleanly(Some("g.py"), py));
        assert!(!parses_cleanly(Some("a.rs"), "fn x( {"));
        assert!(!parses_cleanly(None, py));
    }
}
