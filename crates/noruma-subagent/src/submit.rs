//! Structured output: the `SubmitResult` tool and the [`SubmitSlot`] it fills.

use std::sync::{Arc, Mutex, MutexGuard};

use noruma_llm::context::Ctx;
use noruma_tool::input::decode_lenient;
use noruma_tool::schema::{Schema, Value, map, prop, s, validate_input};
use noruma_tool::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, constant, run_fn,
};
use serde::Deserialize;
use serde_json::value::RawValue;

/// Invalid `data` submissions accepted before the result is taken despite schema errors.
const MAX_ATTEMPTS: u32 = 3;

/// What a child submitted.
#[derive(Clone, Debug, PartialEq)]
pub enum Submitted {
    /// A result; `schema_overridden` when it was accepted after the retry budget ran out.
    Data {
        data: Value,
        schema_overridden: bool,
    },
    /// The child's blocker report.
    Error(String),
}

#[derive(Debug, Default)]
struct SlotState {
    submitted: Option<Submitted>,
    failed_attempts: u32,
}

/// Holds one child's structured result.
#[derive(Debug)]
pub struct SubmitSlot {
    schema: Schema,
    state: Mutex<SlotState>,
}

impl SubmitSlot {
    /// A slot validating `data` against `schema`.
    #[must_use]
    pub fn new(schema: Schema) -> Arc<Self> {
        Arc::new(Self {
            schema,
            state: Mutex::default(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, SlotState> {
        self.state
            .lock()
            .expect("no code panics while holding the submit slot lock")
    }

    /// Removes and returns the submission, resetting the retry counter when one was taken.
    #[must_use]
    pub fn take(&self) -> Option<Submitted> {
        let mut st = self.lock();
        let out = st.submitted.take();
        if out.is_some() {
            st.failed_attempts = 0;
        }
        out
    }

    /// Whether a submission is waiting.
    pub(crate) fn is_filled(&self) -> bool {
        self.lock().submitted.is_some()
    }

    /// The `SubmitResult` tool writing into this slot.
    #[must_use]
    pub fn tool(self: &Arc<Self>) -> Tool {
        let slot = Arc::clone(self);
        build(Spec {
            name: "SubmitResult".into(),
            description: "Submits your final structured result to the agent that spawned you. Call it once, when the work is done.".into(),
            prompt: String::new(),
            schema: Some(map([
                ("type", s("object")),
                (
                    "properties",
                    Value::Object(map([
                        ("data", Value::Object(self.schema.clone())),
                        (
                            "error",
                            prop("string", "Exact blocker, only if you cannot finish."),
                        ),
                    ])),
                ),
            ])),
            read_only: always(),
            concurrent: constant(false),
            permissions: allow_read_only(),
            run: run_fn(move |_: &Ctx, input: &RawValue, _: Option<&ToolContext>| {
                let r = slot.submit(input);
                Box::pin(async move { Ok(r) })
            }),
            // SubmitSlot owns validation and charges each schema failure to its retry budget.
raw_input: true,
        })
    }

    fn submit(&self, input: &RawValue) -> ToolResult {
        let r#in: SubmitIn = decode_lenient(input);
        let data = r#in.data.filter(|d| !d.is_null());
        let error = r#in.error.filter(|e| !e.trim().is_empty());
        match (data, error) {
            (Some(_), Some(_)) | (None, None) => {
                ToolResult::error("Error: pass exactly one of `data` or `error`.")
            }
            (None, Some(e)) => {
                self.lock().submitted = Some(Submitted::Error(e));
                ToolResult::text("Error recorded. End your turn now.")
            }
            (Some(data), None) => match validate_input(Some(&self.schema), &data.to_string()) {
                Ok(()) => {
                    self.lock().submitted = Some(Submitted::Data {
                        data,
                        schema_overridden: false,
                    });
                    ToolResult::text("Result recorded. End your turn now.")
                }
                Err(e) => {
                    let mut st = self.lock();
                    st.failed_attempts += 1;
                    if st.failed_attempts >= MAX_ATTEMPTS {
                        st.submitted = Some(Submitted::Data {
                            data,
                            schema_overridden: true,
                        });
                        return ToolResult::text(
                            "Result recorded despite schema errors (retry budget exhausted). End your turn now.",
                        );
                    }
                    ToolResult::error(format!(
                        "Error: data does not match the output schema: {e}. Fix it and call SubmitResult again ({} of {MAX_ATTEMPTS} attempts used).",
                        st.failed_attempts
                    ))
                }
            },
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct SubmitIn {
    data: Option<Value>,
    error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot() -> Arc<SubmitSlot> {
        let Value::Object(schema) = serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"]
        }) else {
            unreachable!("literal object");
        };
        SubmitSlot::new(schema)
    }

    async fn call(t: &Tool, input: &str) -> ToolResult {
        let raw = RawValue::from_string(input.to_owned()).expect("valid JSON");
        t.call(&Ctx::background(), &raw, None).await.expect("ok")
    }

    #[tokio::test]
    async fn valid_data() {
        let s = slot();
        let t = s.tool();
        let r = call(&t, r#"{"data":{"ok":true}}"#).await;
        assert!(!r.is_error, "{r:?}");
        assert_eq!(
            s.take(),
            Some(Submitted::Data {
                data: serde_json::json!({"ok": true}),
                schema_overridden: false
            })
        );
    }

    #[tokio::test]
    async fn retry_budget_and_errors() {
        let s = slot();
        let t = s.tool();
        assert!(call(&t, r#"{"data":{"ok":1},"error":"x"}"#).await.is_error);
        assert!(call(&t, "{}").await.is_error);
        let r = call(&t, r#"{"data":{"ok":1}}"#).await;
        assert!(r.flatten().contains("(1 of 3 attempts used)"), "{r:?}");
        assert!(call(&t, r#"{"data":{}}"#).await.is_error);
        assert!(s.take().is_none());
        assert!(!call(&t, r#"{"data":{"ok":"no"}}"#).await.is_error);
        assert_eq!(
            s.take(),
            Some(Submitted::Data {
                data: serde_json::json!({"ok": "no"}),
                schema_overridden: true
            })
        );
        call(&t, r#"{"error":"blocked"}"#).await;
        assert_eq!(s.take(), Some(Submitted::Error("blocked".into())));
    }
}
