//! Minimal JSON-Schema subset for validating tool inputs.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::Map;
pub use serde_json::Value;
use serde_json::value::RawValue;

/// Tool input JSON Schema object (`serde_json::Map<String, Value>`).
pub type Schema = Map<String, Value>;

/// Builds a [`Schema`] map from key-value pairs.
pub fn map<'a>(entries: impl IntoIterator<Item = (&'a str, Value)>) -> Schema {
    entries
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect()
}

/// Builds a JSON string value.
pub fn s(v: &str) -> Value {
    Value::String(v.to_owned())
}

/// Builds `{"type": typ, "description": desc}`.
pub fn prop(typ: &str, desc: &str) -> Value {
    Value::Object(map([("type", s(typ)), ("description", s(desc))]))
}

/// Builds a JSON array of strings.
pub fn any_strings(items: &[&str]) -> Value {
    Value::Array(items.iter().map(|i| s(i)).collect())
}

/// Validates raw JSON bytes against `schema` (object type, required properties, primitive types,
/// array items). `None` schema accepts anything; empty input is treated as `{}`.
pub fn validate_input(schema: Option<&Schema>, raw: &str) -> Result<(), String> {
    let Some(schema) = schema else {
        return Ok(());
    };
    let v = if raw.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        serde_json::from_str::<Value>(raw).map_err(|e| format!("input is not valid JSON: {e}"))?
    };
    validate_value(schema, &v, "")
}

/// `raw` as `schema` takes it: `None` when it is valid as it is, else with every field once and the
/// values in it that only have the wrong JSON type written as asked (`7` as `"7"`, `"7"` as `7`,
/// `"[1]"` or `1` as `[1]`). A value that fits keeps its text, so no long id or `1.10` loses a
/// digit. The error is that of [`validate_input`] on `raw`.
pub fn fit_input(schema: Option<&Schema>, raw: &str) -> Result<Option<String>, String> {
    let once = each_field_once(raw, MAX_DEPTH);
    let text = once.as_deref().unwrap_or(raw);
    let Err(err) = validate_input(schema, text) else {
        return Ok(once);
    };
    schema
        .and_then(|schema| refit(schema, text.trim()))
        .filter(|fitted| validate_input(schema, fitted).is_ok())
        .map(Some)
        .ok_or(err)
}

/// How deep input may nest: `serde_json` reads no deeper either.
const MAX_DEPTH: usize = 128;

/// The JSON text `raw` with the last of several fields of one name, which is the one that most
/// readers take, while a derived `Deserialize` takes none. `None` when no object repeats a name.
fn each_field_once(raw: &str, depth: usize) -> Option<String> {
    let depth = depth.checked_sub(1)?;
    let mut is_changed = false;
    let mut once = |value: &'_ RawValue| match each_field_once(value.get(), depth) {
        Some(text) => {
            is_changed = true;
            text
        }
        None => value.get().to_owned(),
    };
    let text = match raw.trim_start().as_bytes().first()? {
        b'{' => {
            let Fields { by_name, repeats } = serde_json::from_str(raw).ok()?;
            let fields: Vec<String> = by_name
                .into_iter()
                .map(|(name, value)| format!("{}:{}", Value::from(name), once(value)))
                .collect();
            is_changed |= repeats;
            format!("{{{}}}", fields.join(","))
        }
        b'[' => {
            let items: Vec<&RawValue> = serde_json::from_str(raw).ok()?;
            let items: Vec<String> = items.into_iter().map(once).collect();
            format!("[{}]", items.join(","))
        }
        _ => return None,
    };
    is_changed.then_some(text)
}

/// The fields of a JSON object, the last of each name.
struct Fields<'raw> {
    by_name: BTreeMap<String, &'raw RawValue>,
    /// Whether a name came more than once.
    repeats: bool,
}

impl<'de> Deserialize<'de> for Fields<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldsVisitor;

        impl<'de> Visitor<'de> for FieldsVisitor {
            type Value = Fields<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Fields<'de>, A::Error> {
                let mut fields = Fields {
                    by_name: BTreeMap::new(),
                    repeats: false,
                };
                while let Some((name, value)) = map.next_entry::<String, _>()? {
                    fields.repeats |= fields.by_name.insert(name, value).is_some();
                }
                Ok(fields)
            }
        }

        deserializer.deserialize_map(FieldsVisitor)
    }
}

/// The JSON text `raw` with every value in it that has the wrong type written as `schema` asks;
/// `None` when nothing in it can be.
fn refit(schema: &Schema, raw: &str) -> Option<String> {
    let typ = schema.get("type").and_then(Value::as_str).unwrap_or("");
    let own = match (typ, raw.as_bytes().first()?) {
        ("string", b'0'..=b'9' | b'-' | b't' | b'f') => Some(format!("\"{raw}\"")),
        ("integer" | "number", b'"') => text_in(raw, Value::is_number),
        ("boolean", b'"') => text_in(raw, Value::is_boolean),
        ("object", b'"') => text_in(raw, Value::is_object),
        ("array", b'"') => text_in(raw, Value::is_array).or_else(|| {
            // A blank stands for a parameter the model has nothing to put in.
            let is_blank = serde_json::from_str::<String>(raw).is_ok_and(|s| s.trim().is_empty());
            Some(if is_blank {
                "[]".to_owned()
            } else {
                format!("[{raw}]")
            })
        }),
        ("array", b'0'..=b'9' | b'-' | b'{') => Some(format!("[{raw}]")),
        _ => None,
    };
    refit_parts(schema, own.as_deref().unwrap_or(raw)).or(own)
}

/// [`refit`] on the fields of an object or the items of an array.
fn refit_parts(schema: &Schema, raw: &str) -> Option<String> {
    let mut is_refitted = false;
    let mut part = |schema: Option<&Value>, value: &RawValue| {
        let fitted = schema
            .and_then(Value::as_object)
            .and_then(|schema| refit(schema, value.get()));
        is_refitted |= fitted.is_some();
        fitted.unwrap_or_else(|| value.get().to_owned())
    };
    let text = match raw.as_bytes().first()? {
        b'{' => {
            let props = schema.get("properties")?;
            let fields: BTreeMap<String, &RawValue> = serde_json::from_str(raw).ok()?;
            let fields: Vec<String> = fields
                .into_iter()
                .map(|(name, value)| {
                    let value = part(props.get(&name), value);
                    format!("{}:{value}", Value::String(name))
                })
                .collect();
            format!("{{{}}}", fields.join(","))
        }
        b'[' => {
            let items: Vec<&RawValue> = serde_json::from_str(raw).ok()?;
            let items: Vec<String> = items
                .into_iter()
                .map(|item| part(schema.get("items"), item))
                .collect();
            format!("[{}]", items.join(","))
        }
        _ => return None,
    };
    is_refitted.then_some(text)
}

/// The JSON text that the string `raw` holds, when it is a value `is_wanted` takes.
fn text_in(raw: &str, is_wanted: fn(&Value) -> bool) -> Option<String> {
    let text: String = serde_json::from_str(raw).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    is_wanted(&value).then(|| text.trim().to_owned())
}

/// Longest text that [`correct_input`] repeats, and longest input it writes.
const REPEATED: usize = 80;
const CORRECTED: usize = 1_200;

/// The input `raw` the way `schema` takes it, to show to a model that wrote it wrong: misspelled
/// names are put right, unknown ones left out, and `<…>` stands for what is missing or of the wrong
/// type. Long texts are cut. `None` when there is nothing to show.
#[must_use]
pub fn correct_input(schema: &Schema, raw: &str) -> Option<String> {
    let given: Value = serde_json::from_str(raw).unwrap_or_else(|_| Value::Object(Map::new()));
    let right = corrected(schema, given).to_string();
    (right.len() <= CORRECTED && right != "{}").then_some(right)
}

fn corrected(schema: &Schema, value: Value) -> Value {
    let fields = schema.get("properties").and_then(Value::as_object);
    let field = |name: &str| fields?.get(name)?.as_object();
    match value {
        Value::Object(given) if matches!(type_of(schema), "object" | "") => {
            let closed = matches!(schema.get("additionalProperties"), Some(Value::Bool(false)));
            let names = || fields.into_iter().flat_map(Map::keys).map(String::as_str);
            let mut right = Map::new();
            for (name, value) in &given {
                let known = field(name).is_some();
                let name = if known || !closed {
                    name.as_str()
                } else {
                    let free = names().filter(|name| !given.contains_key(*name));
                    match crate::script::closest(name, free) {
                        Some(meant) => meant,
                        None => continue,
                    }
                };
                let value = match field(name) {
                    Some(schema) => corrected(schema, value.clone()),
                    None => shortened(value.clone()),
                };
                right.insert(name.to_owned(), value);
            }
            for name in to_strings(schema.get("required")) {
                if !right.contains_key(name) {
                    let value = field(name).map_or_else(|| s("<value>"), placeholder);
                    right.insert(name.to_owned(), value);
                }
            }
            Value::Object(right)
        }
        Value::Array(items) if type_of(schema) == "array" => {
            let schema = schema.get("items").and_then(Value::as_object);
            let item = |item| match schema {
                Some(schema) => corrected(schema, item),
                None => shortened(item),
            };
            Value::Array(items.into_iter().map(item).collect())
        }
        value => {
            let text = value.to_string();
            match fit_input(Some(schema), &text) {
                Ok(fitted) => {
                    let fitted = fitted.and_then(|text| serde_json::from_str(&text).ok());
                    shortened(fitted.unwrap_or(value))
                }
                Err(_) => placeholder(schema),
            }
        }
    }
}

fn type_of(schema: &Schema) -> &str {
    schema.get("type").and_then(Value::as_str).unwrap_or("")
}

/// Stands for a value of `schema`.
fn placeholder(schema: &Schema) -> Value {
    let choices = to_strings(schema.get("enum"));
    let typ = match type_of(schema) {
        "" => "value",
        typ => typ,
    };
    let what = if choices.is_empty() {
        typ.to_owned()
    } else {
        choices.join("|")
    };
    s(&format!("<{what}>"))
}

fn shortened(value: Value) -> Value {
    match value {
        Value::String(text) if text.len() > REPEATED => {
            let head = &text[..text.floor_char_boundary(REPEATED)];
            s(&format!("{head}…"))
        }
        other => other,
    }
}

fn validate_value(schema: &Schema, v: &Value, path: &str) -> Result<(), String> {
    let typ = match schema.get("type") {
        Some(Value::String(t)) => t.as_str(),
        _ => "",
    };
    match typ {
        "object" | "" => {
            let Value::Object(m) = v else {
                if typ.is_empty() {
                    return Ok(());
                }
                return Err(format!("{}: expected object", at(path)));
            };
            for req in to_strings(schema.get("required")) {
                if !m.contains_key(req) {
                    return Err(format!("{}: missing required property {req:?}", at(path)));
                }
            }
            let props = match schema.get("properties") {
                Some(Value::Object(p)) => Some(p),
                _ => None,
            };
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let closed = matches!(schema.get("additionalProperties"), Some(Value::Bool(false)));
            for key in keys {
                if closed && !props.is_some_and(|p| p.contains_key(key)) && !says_nothing(&m[key]) {
                    let mut known: Vec<&str> = props
                        .map(|p| p.keys().map(String::as_str).collect())
                        .unwrap_or_default();
                    known.sort_unstable();
                    return Err(format!(
                        "{}: unknown property {key:?}; valid properties: {}",
                        at(path),
                        known.join(", ")
                    ));
                }
                let Some(Value::Object(ps)) = props.and_then(|p| p.get(key)) else {
                    continue;
                };
                if let Some(val) = m.get(key) {
                    validate_value(ps, val, &join(path, key))?;
                }
            }
        }
        "string" => {
            if !matches!(v, Value::String(_)) {
                return Err(format!("{}: expected string", at(path)));
            }
        }
        "integer" => match v {
            Value::Number(n) if n.is_i64() || n.is_u64() => {}
            Value::Number(n) if n.as_f64().is_some_and(|f| (f as i64) as f64 == f) => {}
            _ => return Err(format!("{}: expected integer", at(path))),
        },
        "number" => {
            if !matches!(v, Value::Number(_)) {
                return Err(format!("{}: expected number", at(path)));
            }
        }
        "boolean" => {
            if !matches!(v, Value::Bool(_)) {
                return Err(format!("{}: expected boolean", at(path)));
            }
        }
        "array" => {
            let Value::Array(arr) = v else {
                return Err(format!("{}: expected array", at(path)));
            };
            if let Some(Value::Object(items)) = schema.get("items") {
                for (i, el) in arr.iter().enumerate() {
                    validate_value(items, el, &format!("{path}[{i}]"))?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Whether a value is what a model fills a parameter with that it has nothing to put in. Under a
/// name the tool does not have, it asks for nothing the call would leave out.
fn says_nothing(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(fields) => fields.is_empty(),
        Value::Bool(_) | Value::Number(_) => false,
    }
}

fn to_strings(v: Option<&Value>) -> Vec<&str> {
    match v {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|e| match e {
                Value::String(s) => Some(s.as_str()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

fn at(path: &str) -> &str {
    if path.is_empty() {
        "input"
    } else {
        path.strip_prefix('.').unwrap_or(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(js: &str) -> Schema {
        match serde_json::from_str::<Value>(js).unwrap() {
            Value::Object(m) => m,
            other => panic!("not an object: {other:?}"),
        }
    }

    /// Regression: a call was refused for `"task_id": 1`, and the model spent a turn on the quotes.
    #[test]
    fn a_value_of_the_wrong_json_type_is_written_as_asked() {
        let schema = schema(
            r#"{"type":"object","required":["id"],"properties":{
                "id":{"type":"string"},"limit":{"type":"integer"},"ratio":{"type":"number"},
                "all":{"type":"boolean"},"hosts":{"type":"array","items":{"type":"string"}},
                "group":{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"}}}},
                "opts":{"type":"object","properties":{"n":{"type":"integer"}}},"any":{}}}"#,
        );
        let fit = |raw: &str| fit_input(Some(&schema), raw);
        let whole = r#"{"id":"1","limit":5,"hosts":["a"],"any":"7"}"#;
        assert_eq!(fit(whole), Ok(None));
        for (raw, want) in [
            (r#"{"id":1}"#, r#"{"id":"1"}"#),
            (
                r#"{"id":"a","limit":"5","ratio":"0.5","all":"true"}"#,
                r#"{"id":"a","limit":5,"ratio":0.5,"all":true}"#,
            ),
            (
                r#"{"id":"a","hosts":"x.test"}"#,
                r#"{"id":"a","hosts":["x.test"]}"#,
            ),
            (
                r#"{"id":"a","hosts":"[\"x.test\", 1]"}"#,
                r#"{"id":"a","hosts":["x.test","1"]}"#,
            ),
            (
                r#"{"id":"a","group":{"n":"2"}}"#,
                r#"{"id":"a","group":[{"n":2}]}"#,
            ),
            (
                r#"{"id":"a","opts":"{\"n\":\"2\"}"}"#,
                r#"{"id":"a","opts":{"n":2}}"#,
            ),
            // No digit is lost, neither in the value nor next to it.
            (
                r#"{"id":1.10,"any":[123456789012345678901234567890, 0.10]}"#,
                r#"{"id":"1.10","any":[123456789012345678901234567890, 0.10]}"#,
            ),
            (
                r#"{"id": -123456789012345678901234567890 }"#,
                r#"{"id":"-123456789012345678901234567890"}"#,
            ),
            // `""` is what a model fills a parameter with that it does not use.
            (r#"{"id":"a","hosts":" "}"#, r#"{"id":"a","hosts":[]}"#),
        ] {
            let fitted = fit(raw).expect("fits").expect("another text");
            let mut want: BTreeMap<String, Box<RawValue>> =
                serde_json::from_str(want).expect("json");
            for (name, value) in
                serde_json::from_str::<BTreeMap<String, Box<RawValue>>>(&fitted).expect("json")
            {
                let want = want.remove(&name).expect("a field of the input");
                assert_eq!(
                    value.get().replace(' ', ""),
                    want.get().replace(' ', ""),
                    "{raw}"
                );
            }
            assert!(want.is_empty(), "{raw}: {fitted}");
        }
        for (raw, says) in [
            (r#"{"limit":"5"}"#, "missing required property \"id\""),
            (r#"{"id":"a","limit":"five"}"#, "limit: expected integer"),
            (r#"{"id":["a"]}"#, "id: expected string"),
            (r#"{"id":"a","all":"yes"}"#, "all: expected boolean"),
            (r#"{"id":"a""#, "not valid JSON"),
        ] {
            let err = fit(raw).expect_err(raw);
            assert!(err.contains(says), "{raw}: {err}");
        }
    }

    /// Regression: a model that ended a report of 8 KB with the `finding_id` it had begun it with
    /// was told "duplicate field", and wrote all of it again.
    #[test]
    fn a_field_given_twice_counts_once() {
        let schema = schema(
            r#"{"type":"object","properties":{"id":{"type":"integer"},"note":{"type":"string"}}}"#,
        );
        let fit = |raw: &str| fit_input(Some(&schema), raw);
        for (raw, want) in [
            (r#"{"id":1,"note":"a","id":1}"#, r#"{"id":1,"note":"a"}"#),
            (r#"{"id":1,"id":"2"}"#, r#"{"id":2}"#),
            (r#"{"id":"x","\u0069d":2}"#, r#"{"id":2}"#),
            (
                r#" {"a":[{"b":1.10,"c":" \u00e9\n","b":[2]}],"note":"{\"a\":1,\"a\":2}"}"#,
                r#"{"a":[{"b":[2],"c":" \u00e9\n"}],"note":"{\"a\":1,\"a\":2}"}"#,
            ),
        ] {
            assert_eq!(fit(raw), Ok(Some(want.to_owned())), "{raw}");
            assert_eq!(fit(want), Ok(None), "{want}");
        }
        assert_eq!(
            fit_input(None, r#"{"a":1,"a":2}"#),
            Ok(Some(r#"{"a":2}"#.to_owned()))
        );
        // Input that is no JSON, or too deep to be read, is left to the check.
        // A duplicate below the depth limit must not be rewritten.
        let deep = format!(
            r#"{}{{"id":1,"id":2}}{}"#,
            "[".repeat(MAX_DEPTH + 1),
            "]".repeat(MAX_DEPTH + 1)
        );
        for raw in ["", "{", r#"{"id":1,"id":}"#, &deep] {
            assert_eq!(fit_input(None, raw), Ok(None));
        }
        assert!(fit(&deep).is_err());
    }

    #[test]
    fn closed_objects_reject_unknown_properties_and_name_the_valid_ones() {
        let s = schema(
            r#"{"type":"object","properties":{"summary":{"type":"string"}},"additionalProperties":false}"#,
        );
        assert!(validate_input(Some(&s), r#"{"summary":"x"}"#).is_ok());
        let err = validate_input(Some(&s), r#"{"sumary":"x"}"#).unwrap_err();
        assert!(
            err.contains("\"sumary\"") && err.contains("summary"),
            "{err}"
        );
        // `report_finding` was refused, evidence and all, for `"cve": ""`.
        for empty in ["\"\"", "\" \"", "null", "[]", "{}"] {
            let input = format!(r#"{{"summary":"x","cve":{empty}}}"#);
            assert_eq!(validate_input(Some(&s), &input), Ok(()), "{input}");
        }
        for given in ["\"CVE-2026-1\"", "0", "false", "[1]"] {
            let input = format!(r#"{{"summary":"x","cve":{given}}}"#);
            assert!(validate_input(Some(&s), &input).is_err(), "{input}");
        }
        let open = schema(r#"{"type":"object","properties":{"summary":{"type":"string"}}}"#);
        assert!(
            validate_input(Some(&open), r#"{"extra":1}"#).is_ok(),
            "open objects keep extras"
        );
    }

    #[test]
    fn validates_schema() {
        let s = schema(
            r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array","items":{"type":"string"}}},"required":["a"]}"#,
        );
        assert_eq!(
            validate_input(Some(&s), "{}"),
            Err("input: missing required property \"a\"".into())
        );
        assert_eq!(
            validate_input(Some(&s), "{\"a\":1.5}"),
            Err("a: expected integer".into())
        );
        assert_eq!(
            validate_input(Some(&s), "{\"a\":1,\"b\":[\"x\",2]}"),
            Err("b[1]: expected string".into())
        );
        assert_eq!(
            validate_input(Some(&s), "[]"),
            Err("input: expected object".into())
        );
        assert_eq!(
            validate_input(Some(&s), ""),
            Err("input: missing required property \"a\"".into())
        );
        assert!(validate_input(Some(&s), "{\"a\":2,\"c\":true}").is_ok());
        assert!(
            validate_input(Some(&s), "{")
                .unwrap_err()
                .starts_with("input is not valid JSON:")
        );
        assert!(validate_input(None, "garbage").is_ok());
    }
}
