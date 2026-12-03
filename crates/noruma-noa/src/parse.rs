//! Lenient decoder for Compress tool call arguments.

use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value};

use super::compress::CompressRange;
use super::types::nil_if_empty;

pub type CompressParseKind = String;
pub const PARSE_OK: &str = "ok";
pub const PARSE_EMPTY_INPUT: &str = "empty-input";
pub const PARSE_NOT_OBJECT: &str = "not-object";
pub const PARSE_MISSING_CONTENT: &str = "missing-content";
pub const PARSE_CONTENT_NOT_LIST: &str = "content-not-array";
pub const PARSE_NO_VALID_RANGES: &str = "no-valid-ranges";
pub const PARSE_TRUNCATED: &str = "truncated";
pub const PARSE_MALFORMED_JSON: &str = "malformed-json";

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CompressParseDiagnostics {
    #[serde(rename = "Ok")]
    pub ok: bool,
    #[serde(rename = "Kind")]
    pub kind: CompressParseKind,
    #[serde(rename = "InvalidItems")]
    pub invalid_items: i64,
    #[serde(rename = "InvalidReasons")]
    pub invalid_reasons: Option<Vec<String>>,
    #[serde(rename = "RawPrefix")]
    pub raw_prefix: String,
    #[serde(rename = "Length")]
    pub length: i64,
    #[serde(rename = "Keys")]
    pub keys: Option<Vec<String>>,
    #[serde(rename = "Salvaged")]
    pub salvaged: bool,
    #[serde(rename = "TailRepaired")]
    pub tail_repaired: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CompressParseResult {
    #[serde(rename = "Ranges")]
    pub ranges: Option<Vec<CompressRange>>,
    #[serde(rename = "TopLevelTopic")]
    pub top_level_topic: String,
    #[serde(rename = "SummaryMaxChars")]
    pub summary_max_chars: Option<i64>,
    #[serde(rename = "Diagnostics")]
    pub diagnostics: CompressParseDiagnostics,
}

const RAW_PREFIX_LEN: usize = 800;

type Obj = Map<String, Value>;

static FENCE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)^\s*```[a-zA-Z0-9]*\s*\n(.*?)\n?\s*```\s*$").expect("static pattern")
});
static CONTENT_KEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""content"\s*:\s*\["#).expect("static pattern"));

fn cut_prefix(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_owned();
    }
    let cut = s
        .char_indices()
        .take_while(|(i, c)| *i + c.len_utf8() <= max)
        .last()
        .map_or(0, |(i, c)| i + c.len_utf8());
    s[..cut].to_owned()
}

/// Decodes Compress arguments as leniently as safely possible.
pub fn parse_compress_args(raw: &str) -> CompressParseResult {
    let mut res = CompressParseResult::default();
    let d = &mut res.diagnostics;
    d.length = raw.len() as i64;
    d.raw_prefix = cut_prefix(raw, RAW_PREFIX_LEN);

    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" {
        d.kind = PARSE_EMPTY_INPUT.into();
        return res;
    }
    let mut body = trimmed.to_owned();
    if let Ok(s) = serde_json::from_str::<String>(&body) {
        body = s.trim().to_owned();
    }
    let body = strip_fence(&body);

    let Some(obj) = try_parse_lenient(&body) else {
        if let Some(entries) = salvage_content_entries(&body) {
            d.salvaged = true;
            d.kind = PARSE_TRUNCATED.into();
            res.ranges = entries_to_ranges(&entries, "", None, d);
            d.ok = res.ranges.is_some();
            return res;
        }
        d.kind = PARSE_MALFORMED_JSON.into();
        return res;
    };
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    keys.sort();
    d.keys = nil_if_empty(keys);
    res.top_level_topic = string_field(&obj, "topic");
    res.summary_max_chars = int_field(&obj, "summaryMaxChars");
    let Some(raw_content) = obj.get("content") else {
        d.kind = PARSE_MISSING_CONTENT.into();
        return res;
    };
    let entries = match decode_content(raw_content, d) {
        Ok(e) => e,
        Err(kind) => {
            d.kind = kind.into();
            return res;
        }
    };
    res.ranges = entries_to_ranges(&entries, &res.top_level_topic, res.summary_max_chars, d);
    if res.ranges.is_none() && d.invalid_items > 0 {
        d.kind = PARSE_NO_VALID_RANGES.into();
        return res;
    }
    d.kind = PARSE_OK.into();
    d.ok = true;
    res
}

fn decode_content(raw: &Value, d: &mut CompressParseDiagnostics) -> Result<Vec<Obj>, &'static str> {
    match raw {
        Value::Array(v) => Ok(to_entry_maps(v)),
        Value::String(v) => {
            let s = strip_fence(v.trim());
            if let Some(arr) = try_parse_lenient_array(&s) {
                return Ok(to_entry_maps(&arr));
            }
            if let Some(arr) = tail_repair(&s) {
                d.tail_repaired = true;
                return Ok(to_entry_maps(&arr));
            }
            if let Some(entries) = salvage_content_entries(&s) {
                d.salvaged = true;
                return Ok(entries);
            }
            Err(PARSE_CONTENT_NOT_LIST)
        }
        _ => Err(PARSE_CONTENT_NOT_LIST),
    }
}

fn to_entry_maps(arr: &[Value]) -> Vec<Obj> {
    arr.iter()
        .filter_map(|it| match it {
            Value::Object(m) => Some(m.clone()),
            _ => None,
        })
        .collect()
}

fn entries_to_ranges(
    entries: &[Obj],
    top_topic: &str,
    top_max: Option<i64>,
    d: &mut CompressParseDiagnostics,
) -> Option<Vec<CompressRange>> {
    let mut out = Vec::new();
    let mut reasons = d.invalid_reasons.take().unwrap_or_default();
    for e in entries {
        let start = first_string(e, &["startId", "startRef", "messageId"]);
        let end = first_string(e, &["endId", "endRef", "messageId"]);
        let summary = string_field(e, "summary");
        let mut why = Vec::new();
        if start.is_empty() {
            why.push("missing startId");
        }
        if end.is_empty() {
            why.push("missing endId");
        }
        if summary.is_empty() {
            why.push("missing summary");
        }
        if !why.is_empty() {
            d.invalid_items += 1;
            reasons.push(why.join(", "));
            continue;
        }
        let mut topic = string_field(e, "topic");
        if topic.is_empty() {
            topic = top_topic.to_owned();
        }
        let summary_max_chars = int_field(e, "summaryMaxChars").or(top_max);
        out.push(CompressRange {
            start_ref: start,
            end_ref: end,
            summary,
            topic,
            summary_max_chars,
        });
    }
    d.invalid_reasons = nil_if_empty(reasons);
    nil_if_empty(out)
}

fn strip_fence(s: &str) -> String {
    match FENCE_RE.captures(s) {
        Some(c) => c.get(1).map_or("", |m| m.as_str()).trim().to_owned(),
        None => s.to_owned(),
    }
}

fn unmarshal_obj(s: &str) -> Option<Obj> {
    match serde_json::from_str::<Value>(s) {
        Ok(Value::Object(m)) => Some(m),
        Ok(Value::Null) => Some(Obj::new()),
        _ => None,
    }
}

fn unmarshal_arr(s: &str) -> Option<Vec<Value>> {
    match serde_json::from_str::<Value>(s) {
        Ok(Value::Array(a)) => Some(a),
        Ok(Value::Null) => Some(Vec::new()),
        _ => None,
    }
}

fn try_parse_lenient(s: &str) -> Option<Obj> {
    unmarshal_obj(s)
        .or_else(|| unmarshal_obj(&strip_trailing_commas(s)))
        .or_else(|| unmarshal_obj(&escape_raw_newlines_in_strings(s)))
        .or_else(|| unmarshal_obj(&escape_raw_newlines_in_strings(&strip_trailing_commas(s))))
}

fn try_parse_lenient_array(s: &str) -> Option<Vec<Value>> {
    unmarshal_arr(s)
        .or_else(|| unmarshal_arr(&strip_trailing_commas(s)))
        .or_else(|| unmarshal_arr(&escape_raw_newlines_in_strings(s)))
}

fn tail_repair(s: &str) -> Option<Vec<Value>> {
    let t = s.trim();
    let without = t.strip_suffix(']')?.trim();
    if !without.ends_with('"') {
        return None;
    }
    let fixed = format!("{without}}}]");
    unmarshal_arr(&fixed)
}

fn salvage_content_entries(s: &str) -> Option<Vec<Obj>> {
    let start = match CONTENT_KEY_RE.find(s) {
        Some(m) => m.end(),
        None => s.find('[')? + 1,
    };
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let (mut depth, mut obj_start) = (0i64, None);
    let (mut in_str, mut esc) = (false, false);
    for i in start..bytes.len() {
        let c = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    obj_start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0
                    && let Some(st) = obj_start.take()
                    && let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&s[st..=i])
                {
                    out.push(m);
                }
            }
            b']' if depth == 0 => {
                return (!out.is_empty()).then_some(out);
            }
            _ => {}
        }
    }
    (!out.is_empty()).then_some(out)
}

fn strip_trailing_commas(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut b = Vec::with_capacity(bytes.len());
    let (mut in_str, mut esc) = (false, false);
    for (i, &c) in bytes.iter().enumerate() {
        if in_str {
            b.push(c);
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        if c == b'"' {
            in_str = true;
            b.push(c);
            continue;
        }
        if c == b',' {
            let next = bytes[i + 1..]
                .iter()
                .find(|&&x| !matches!(x, b' ' | b'\n' | b'\r' | b'\t'));
            if matches!(next, Some(b'}' | b']')) {
                continue;
            }
        }
        b.push(c);
    }
    String::from_utf8(b).unwrap_or_else(|_| s.to_owned())
}

fn escape_raw_newlines_in_strings(s: &str) -> String {
    let mut b = String::with_capacity(s.len() + 16);
    let (mut in_str, mut esc) = (false, false);
    for c in s.chars() {
        if in_str {
            if esc {
                esc = false;
                b.push(c);
            } else {
                match c {
                    '\\' => {
                        esc = true;
                        b.push(c);
                    }
                    '"' => {
                        in_str = false;
                        b.push(c);
                    }
                    '\n' => b.push_str("\\n"),
                    '\r' => b.push_str("\\r"),
                    '\t' => b.push_str("\\t"),
                    _ => b.push(c),
                }
            }
            continue;
        }
        if c == '"' {
            in_str = true;
        }
        b.push(c);
    }
    b
}

fn string_field(m: &Obj, key: &str) -> String {
    match m.get(key) {
        Some(Value::String(v)) => v.trim().to_owned(),
        _ => String::new(),
    }
}

fn first_string(m: &Obj, keys: &[&str]) -> String {
    keys.iter()
        .map(|k| string_field(m, k))
        .find(|s| !s.is_empty())
        .unwrap_or_default()
}

fn int_field(m: &Obj, key: &str) -> Option<i64> {
    match m.get(key) {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|v| v as i64)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranges(r: &CompressParseResult) -> &[CompressRange] {
        r.ranges.as_deref().unwrap_or(&[])
    }

    #[test]
    fn empty_and_null() {
        for raw in ["", "  ", "null"] {
            let r = parse_compress_args(raw);
            assert_eq!(r.diagnostics.kind, PARSE_EMPTY_INPUT, "{raw:?}");
            assert!(!r.diagnostics.ok);
            assert_eq!(r.ranges, None);
            assert_eq!(r.diagnostics.length, raw.len() as i64);
        }
    }

    #[test]
    fn valid_inherits_top_level() {
        let raw = r#"{"topic":"T","summaryMaxChars":500,"content":[{"startId":"m00001","endId":"m00005","summary":"S"},{"startId":"a","endId":"b","summary":"S2","topic":"own","summaryMaxChars":7.9}]}"#;
        let r = parse_compress_args(raw);
        let d = &r.diagnostics;
        assert_eq!(d.kind, PARSE_OK);
        assert!(d.ok);
        assert_eq!(
            d.keys,
            Some(vec![
                "content".to_owned(),
                "summaryMaxChars".to_owned(),
                "topic".to_owned()
            ])
        );
        assert_eq!(r.top_level_topic, "T");
        assert_eq!(r.summary_max_chars, Some(500));
        let rs = ranges(&r);
        assert_eq!(rs.len(), 2);
        assert_eq!(rs[0].start_ref, "m00001");
        assert_eq!(rs[0].end_ref, "m00005");
        assert_eq!(rs[0].summary, "S");
        assert_eq!(rs[0].topic, "T");
        assert_eq!(rs[0].summary_max_chars, Some(500));
        assert_eq!(rs[1].topic, "own");
        assert_eq!(rs[1].summary_max_chars, Some(7));
    }

    #[test]
    fn aliases() {
        let r = parse_compress_args(r#"{"content":[{"messageId":" m00003 ","summary":" x "}]}"#);
        let rs = ranges(&r);
        assert_eq!(rs.len(), 1);
        assert_eq!(rs[0].start_ref, "m00003");
        assert_eq!(rs[0].end_ref, "m00003");
        assert_eq!(rs[0].summary, "x");

        let r = parse_compress_args(
            r#"{"content":[{"startRef":"m00001","endRef":"m00002","summary":"s"}]}"#,
        );
        let rs = ranges(&r);
        assert_eq!(
            (rs[0].start_ref.as_str(), rs[0].end_ref.as_str()),
            ("m00001", "m00002")
        );
    }

    #[test]
    fn fence_and_double_encoded() {
        let obj = r#"{"content":[{"startId":"a","endId":"b","summary":"s"}]}"#;
        let fenced = format!("```json\n{obj}\n```");
        let r = parse_compress_args(&fenced);
        assert!(r.diagnostics.ok, "{:?}", r.diagnostics);
        assert_eq!(ranges(&r).len(), 1);

        let encoded = serde_json::to_string(obj).unwrap();
        let r = parse_compress_args(&encoded);
        assert!(r.diagnostics.ok, "{:?}", r.diagnostics);
        assert_eq!(ranges(&r)[0].summary, "s");
    }

    #[test]
    fn trailing_commas_keep_string_commas() {
        let r =
            parse_compress_args(r#"{"content":[{"startId":"a","endId":"b","summary":"x, ]",},],}"#);
        assert!(r.diagnostics.ok, "{:?}", r.diagnostics);
        assert_eq!(ranges(&r)[0].summary, "x, ]");

        let r = parse_compress_args(
            "{\"content\":[{\"startId\":\"a\",\"endId\":\"b\",\"summary\":\"line1\nline2\"}]}",
        );
        assert!(r.diagnostics.ok, "{:?}", r.diagnostics);
        assert_eq!(ranges(&r)[0].summary, "line1\nline2");
    }

    #[test]
    fn content_as_string() {
        let inner = r#"[{"startId":"a","endId":"b","summary":"s"}]"#;
        let raw = serde_json::json!({ "content": inner }).to_string();
        let r = parse_compress_args(&raw);
        assert!(r.diagnostics.ok);
        assert!(!r.diagnostics.tail_repaired && !r.diagnostics.salvaged);
        assert_eq!(ranges(&r).len(), 1);

        let inner = r#"[{"startId":"a","endId":"b","summary":"s"]"#;
        let raw = serde_json::json!({ "content": inner }).to_string();
        let r = parse_compress_args(&raw);
        assert!(r.diagnostics.ok);
        assert!(r.diagnostics.tail_repaired);
        assert_eq!(ranges(&r).len(), 1);

        let inner = r#"[{"startId":"a","endId":"b","summary":"s"}, {"startId":"#;
        let raw = serde_json::json!({ "content": inner }).to_string();
        let r = parse_compress_args(&raw);
        assert!(r.diagnostics.ok);
        assert!(r.diagnostics.salvaged);
        assert_eq!(ranges(&r).len(), 1);
    }

    #[test]
    fn content_errors() {
        let r = parse_compress_args(r#"{"topic":"x"}"#);
        assert_eq!(r.diagnostics.kind, PARSE_MISSING_CONTENT);
        assert_eq!(r.diagnostics.keys, Some(vec!["topic".to_owned()]));
        assert!(!r.diagnostics.ok);

        for raw in [r#"{"content":5}"#, r#"{"content":"garbage"}"#] {
            let r = parse_compress_args(raw);
            assert_eq!(r.diagnostics.kind, PARSE_CONTENT_NOT_LIST, "{raw}");
            assert!(!r.diagnostics.ok);
        }

        let r = parse_compress_args(r#"{"content":[]}"#);
        assert_eq!(r.diagnostics.kind, PARSE_OK);
        assert!(r.diagnostics.ok);
        assert_eq!(r.ranges, None);
        assert_eq!(r.diagnostics.invalid_items, 0);
    }

    #[test]
    fn invalid_entries() {
        let r = parse_compress_args(r#"{"content":[{"startId":"a"}]}"#);
        assert_eq!(r.diagnostics.kind, PARSE_NO_VALID_RANGES);
        assert_eq!(r.diagnostics.invalid_items, 1);
        assert_eq!(
            r.diagnostics.invalid_reasons,
            Some(vec!["missing endId, missing summary".to_owned()])
        );
        assert!(!r.diagnostics.ok);

        let r = parse_compress_args(
            r#"{"content":[{"startId":"a"},{"startId":"a","endId":"b","summary":"s"},7]}"#,
        );
        assert!(r.diagnostics.ok);
        assert_eq!(r.diagnostics.kind, PARSE_OK);
        assert_eq!(ranges(&r).len(), 1);
        assert_eq!(r.diagnostics.invalid_items, 1);
    }

    #[test]
    fn truncated_salvage() {
        let raw = r#"{"content":[{"startId":"m00001","endId":"m00002","summary":"done {x}"},{"startId":"m00003","endId":"m00004","summ"#;
        let r = parse_compress_args(raw);
        assert_eq!(r.diagnostics.kind, PARSE_TRUNCATED);
        assert!(r.diagnostics.salvaged);
        assert!(r.diagnostics.ok);
        assert_eq!(ranges(&r).len(), 1);
        assert_eq!(ranges(&r)[0].summary, "done {x}");

        for raw in [r#"{"content":[{"startId":"#, "[1,2]"] {
            let r = parse_compress_args(raw);
            assert_eq!(r.diagnostics.kind, PARSE_MALFORMED_JSON, "{raw}");
            assert!(!r.diagnostics.ok);
        }
    }

    #[test]
    fn raw_prefix_is_char_boundary() {
        let raw = "日".repeat(300);
        let r = parse_compress_args(&raw);
        assert_eq!(r.diagnostics.raw_prefix.len(), 798);
        assert_eq!(r.diagnostics.length, 900);
        assert_eq!(cut_prefix("abc", 800), "abc");
    }

    #[test]
    fn lenient_helpers() {
        assert_eq!(strip_trailing_commas(r#"[1, 2 , ]"#), "[1, 2  ]");
        assert_eq!(strip_trailing_commas(r#"{"a":",}"}"#), r#"{"a":",}"}"#);
        assert_eq!(
            escape_raw_newlines_in_strings("{\"a\":\"x\ny\t\"}\n"),
            "{\"a\":\"x\\ny\\t\"}\n"
        );
        assert_eq!(strip_fence("```\nabc\n```"), "abc");
        assert_eq!(strip_fence("abc"), "abc");
        assert_eq!(tail_repair("[1]"), None);
    }
}
