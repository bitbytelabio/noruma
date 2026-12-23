//! Limits and cancellation of `Eval` cells, through the embedded JS kernel.
#![cfg(feature = "eval-js")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine as _;
use noruma_llm::context::Ctx;
use noruma_llm::types::ContentBlock;
use noruma_tool::ToolResult;
use noruma_tool::eval::{EvalOptions, eval_tool_with_handle};
use noruma_tool::tool::{DispatchFn, ToolContext, text};
use serde_json::json;
use serde_json::value::RawValue;

const MIB: usize = 1 << 20;

/// Runs one JS cell with an output cap far above what the cell may keep.
async fn cell(code: &str, timeout: u64, dispatch: Option<DispatchFn>) -> ToolResult {
    let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());
    let tc = ToolContext {
        max_output_chars: Some(1 << 30),
        dispatch,
        ..ToolContext::default()
    };
    let input = RawValue::from_string(json!({"code": code, "timeout": timeout}).to_string())
        .expect("JSON input");
    let res = tool
        .call(&Ctx::background(), &input, Some(&tc))
        .await
        .expect("Eval returns a result");
    handle.shutdown();
    res
}

fn images(res: &ToolResult) -> usize {
    res.content
        .iter()
        .filter(|b| matches!(b, ContentBlock::Image { .. }))
        .count()
}

fn png(width: u32, height: u32) -> String {
    let mut data = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    data.extend_from_slice(&width.to_be_bytes());
    data.extend_from_slice(&height.to_be_bytes());
    base64::engine::general_purpose::STANDARD.encode(data)
}

#[tokio::test]
async fn a_printing_loop_does_not_grow_the_host_without_bound() {
    let code = "const s = 'é'.repeat(1 << 19); for (let i = 0; i < 40; i++) console.log(s); 'done'";
    let out = cell(code, 60, None).await.flatten();
    assert!(out.len() < 9 * MIB, "kept {} bytes", out.len());
    assert!(out.contains("more bytes dropped"), "the cut is reported");
    assert!(out.ends_with("→ 'done'"));
}

#[tokio::test]
async fn shell_output_of_a_cell_is_bounded() {
    let code = "const r = await sh(\"head -c 40000000 /dev/zero | tr '\\\\0' x\"); \
                [r.stdout.length < 9 << 20, r.stdout.includes('more bytes dropped'), r.exitCode]";
    let res = cell(code, 60, None).await;
    assert_eq!(res.flatten(), "→ [ true, true, 0 ]");
}

#[tokio::test]
async fn images_a_provider_refuses_are_not_sent() {
    let good = png(3, 2);
    let tall = png(1280, 20_000);
    let code = format!(
        "displayImage('aGVsbG8='); displayImage('{tall}'); displayImage('???'); displayImage('{good}', 'image/jpeg'); 1"
    );
    let res = cell(&code, 30, None).await;
    assert!(!res.is_error, "{}", res.flatten());
    assert_eq!(images(&res), 1, "only the usable image is sent");
    let shown = serde_json::to_value(&res.content[1]).expect("serializable");
    assert_eq!(
        shown["source"]["media_type"], "image/png",
        "the type follows the bytes"
    );
    let text = res.flatten();
    for note in ["image 1 not shown", "1280x20000", "image 3 not shown"] {
        assert!(text.contains(note), "{note}: {text}");
    }
}

/// A dispatcher whose `Job` runs until its context is canceled and then needs a moment to stop
/// what it started, like a Bash command killing its processes.
fn job_dispatch(cleaned: &Arc<AtomicUsize>) -> DispatchFn {
    let cleaned = Arc::clone(cleaned);
    Arc::new(move |ctx: Ctx, _name, _input| {
        let cleaned = Arc::clone(&cleaned);
        Box::pin(async move {
            ctx.done().await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            cleaned.fetch_add(1, Ordering::SeqCst);
            text("stopped")
        })
    })
}

#[tokio::test]
async fn canceled_nested_calls_get_to_clean_up() {
    for (code, timeout, what) in [
        ("await tool.Job({})", 600, "a call the cell waits for"),
        ("tool.Job({}); 1", 30, "a call the cell left behind"),
    ] {
        let cleaned = Arc::new(AtomicUsize::new(0));
        let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());
        let tc = ToolContext {
            dispatch: Some(job_dispatch(&cleaned)),
            ..ToolContext::default()
        };
        let input = RawValue::from_string(json!({"code": code, "timeout": timeout}).to_string())
            .expect("JSON input");
        let (ctx, cancel) = Ctx::background().with_cancel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            cancel.cancel();
        });
        tool.call(&ctx, &input, Some(&tc))
            .await
            .expect("Eval returns a result");
        for _ in 0..50 {
            if cleaned.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(cleaned.load(Ordering::SeqCst), 1, "{what}");
        handle.shutdown();
    }
}

#[tokio::test]
async fn eval_refuses_itself_through_the_deferred_runner() {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let dispatch: DispatchFn = Arc::new(move |_, _, _| {
        seen.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { text("ran") })
    });
    let code = "await tool.ExecuteExtraTool({tool_name: 'Eval', params: {code: '1'}})";
    let res = cell(code, 30, Some(dispatch)).await;
    assert!(res.is_error, "{}", res.flatten());
    assert!(
        res.flatten().contains("cannot be called from inside"),
        "{}",
        res.flatten()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}
