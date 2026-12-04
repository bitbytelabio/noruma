//! Context-cancellable sleep tool for pairing with background execution.

use std::time::Duration;

use noruma_llm::context::Ctx;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::error::Result;
use crate::input::decode_lenient;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::tool::{Spec, Tool, ToolResult, allow_read_only, always, build, run_fn, text};

/// Waits N seconds (1–3600), returning early once `ctx` is done.
#[must_use]
pub fn sleep_tool() -> Tool {
    build(Spec {
        name: "sleep".into(),
        description: "Waits for N seconds, then returns. Use to let a backgrounded command make progress before reading its partial output with TaskOutput. Interrupted immediately if the run is paused or stopped.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "seconds",
                    prop("integer", "Seconds to wait, 1-3600."),
                )])),
            ),
            ("required", any_strings(&["seconds"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|ctx, input, _| Box::pin(run_sleep(ctx, input))),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct SleepIn {
    seconds: i64,
}

async fn run_sleep(ctx: &Ctx, input: &RawValue) -> Result<ToolResult> {
    let mut a: SleepIn = decode_lenient(input);
    a.seconds = a.seconds.clamp(1, 3600);
    let secs = u64::try_from(a.seconds).unwrap_or(1);
    tokio::select! {
        () = tokio::time::sleep(Duration::from_secs(secs)) => Ok(text(format!("slept {}s", a.seconds))),
        () = ctx.done() => Ok(text("sleep interrupted")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sleep_cancelled_returns_interrupted() {
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let input = RawValue::from_string(r#"{"seconds":0}"#.into()).unwrap();
        let r = sleep_tool().call(&ctx, &input, None).await.unwrap();
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "sleep interrupted");
    }
}
