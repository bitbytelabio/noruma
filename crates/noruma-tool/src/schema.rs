//! Minimal JSON-Schema subset for validating tool inputs.

use serde_json::Map;
pub use serde_json::Value;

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
                if closed && !props.is_some_and(|p| p.contains_key(key)) {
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
