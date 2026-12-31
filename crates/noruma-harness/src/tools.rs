//! Resolving, validating, permission-checking, running, and capping one tool call.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use noruma_llm::context::Ctx;
use noruma_llm::types::{ContentBlock, Message, empty_raw_json};
use noruma_permission::pipeline::{self as permission, CanUseTool};
use noruma_permission::{Behavior, Decision};
use noruma_tool::deferred::{EXECUTE_EXTRA_TOOL_NAME, called_tool, fit_call};
use noruma_tool::helpers::{capture, capture_once_with, max_output};
use noruma_tool::schema::{correct_input, validate_input};
use noruma_tool::script::{self, MAX_ANSWER, MAX_CALLS, MAX_DEPTH, ScriptCall};
use noruma_tool::sys::Sys;
use noruma_tool::tool::{self as tool, DispatchFn, EmitFn, ProgressInfo, ToolContext, ToolResult};
use serde_json::value::RawValue;

use crate::event::{Event, TtsrRuleInfo};
use crate::query::{Shared, TtsrCheckContext, TtsrSource, registry};
use crate::untrusted::{boundary_cap, boundary_reserve, new_boundary_nonce, wrap_untrusted};

/// The tools that run scripts.
const SCRIPTS: [&str; 2] = ["Bash", "Eval"];

/// Takes what a running call has to say.
pub(crate) type EventSink = Arc<dyn Fn(Event) + Send + Sync>;

/// Rules matched by tool calls inside one script call, sharing the outer call's stream key so
/// repeated calls in a loop stay deduplicated.
struct ScriptTtsr {
    key: String,
    rules: Mutex<Vec<TtsrRuleInfo>>,
}

impl ScriptTtsr {
    fn record(&self, rules: Vec<TtsrRuleInfo>) {
        if rules.is_empty() {
            return;
        }
        let mut seen = self
            .rules
            .lock()
            .expect("no code panics while holding the script ttsr lock");
        for r in rules {
            if !seen.iter().any(|old| old.name == r.name) {
                seen.push(r);
            }
        }
    }

    fn take(&self) -> Vec<TtsrRuleInfo> {
        std::mem::take(
            &mut *self
                .rules
                .lock()
                .expect("no code panics while holding the script ttsr lock"),
        )
    }
}

/// Where a call comes from.
#[derive(Clone)]
struct Origin {
    events: EventSink,
    /// The script that made it; `None` for a call of the model.
    script: Option<ScriptCall>,
    /// Calls that scripts below the model's call have made so far.
    calls: Arc<AtomicUsize>,
    /// Rules triggered by nested script calls; `None` when no rule runner is active.
    script_ttsr: Option<Arc<ScriptTtsr>>,
}

pub(crate) async fn exec_one(
    sh: &Arc<Shared>,
    tool_ctx: &Ctx,
    use_: &ContentBlock,
    events: EventSink,
) -> (ContentBlock, Vec<Message>, Vec<TtsrRuleInfo>) {
    let ContentBlock::ToolUse {
        id: tool_use_id,
        name: tool_name,
        input: raw_input,
        ..
    } = use_
    else {
        return (
            ContentBlock::tool_result_text("", "Error: expected tool_use block", true),
            Vec::new(),
            Vec::new(),
        );
    };
    let script_ttsr = sh.input.ttsr.as_ref().filter(|t| t.is_active()).map(|_| {
        Arc::new(ScriptTtsr {
            key: tool_use_id.clone(),
            rules: Mutex::new(Vec::new()),
        })
    });
    let res = run_call(
        Arc::clone(sh),
        tool_ctx.clone(),
        tool_use_id.clone(),
        tool_name.clone(),
        raw_input.clone().unwrap_or_else(empty_raw_json),
        Origin {
            events,
            script: None,
            calls: Arc::default(),
            script_ttsr: script_ttsr.clone(),
        },
    )
    .await;
    let content = if res.content.is_empty() {
        vec![ContentBlock::text("(no output)")]
    } else {
        res.content
    };
    let block = ContentBlock::ToolResult {
        tool_use_id: tool_use_id.clone(),
        content,
        is_error: res.is_error,
    };
    let rules = script_ttsr
        .as_deref()
        .map_or_else(Vec::new, ScriptTtsr::take);
    (block, res.extra, rules)
}

/// Why no script may call `name` here.
fn refuse_script(sh: &Shared, name: &str, call: &ScriptCall) -> Option<String> {
    if sh
        .scripts
        .as_ref()
        .is_some_and(|s| s.tools.is_direct_only(name))
    {
        return Some(format!(
            "Error: {name} does not work from a script: it waits for a person, or ends or redirects the run. Call it directly."
        ));
    }
    let starts_script = SCRIPTS.contains(&name);
    if call.chain.len() + usize::from(starts_script) > MAX_DEPTH {
        return Some(format!(
            "Error: scripts may start scripts only {MAX_DEPTH} deep ({})",
            call.chain.join(" > ")
        ));
    }
    (name == "Eval" && call.chain.iter().any(|tool| tool == name))
        .then(|| "Error: Eval cannot run below an Eval cell, which holds its kernel".to_owned())
}

/// Builds the dispatcher handed to a running tool so that its scripts can call other tools through
/// this same pipeline. Nested calls skip `sh.sem` (the parent already holds a permit) and
/// serialize non-concurrency-safe calls among themselves.
fn nested_dispatch(sh: &Arc<Shared>, parent_id: &str, parent: &str, origin: &Origin) -> DispatchFn {
    let sh = Arc::clone(sh);
    let outer = origin.script.iter().flat_map(|call| call.chain.iter());
    let script = ScriptCall {
        parent: parent_id.to_owned(),
        chain: outer.cloned().chain([parent.to_owned()]).collect(),
    };
    let origin = Origin {
        script: Some(script.clone()),
        ..origin.clone()
    };
    let seq = Arc::new(AtomicU64::new(0));
    let gate = Arc::new(tokio::sync::RwLock::new(()));
    Arc::new(move |ctx: Ctx, name: String, input: Box<RawValue>| {
        let sh = Arc::clone(&sh);
        let parent = script.parent.clone();
        let id = format!("{parent}.{}", seq.fetch_add(1, Ordering::Relaxed) + 1);
        let calls = origin.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let (gate, origin) = (Arc::clone(&gate), origin.clone());
        Box::pin(async move {
            // Not in the record, which a loop that goes on would only fill.
            if calls > MAX_CALLS {
                return ToolResult::error(format!(
                    "Error: this script made {MAX_CALLS} tool calls, the most one call may; go on in a new one"
                ));
            }
            (origin.events)(Event::ScriptToolUse {
                parent,
                call: ContentBlock::tool_use(id.clone(), name.clone(), Some(input.clone())),
            });
            // What the model may not call right away, its scripts may not either.
            let is_deferred = sh.input.deferred_tools.contains(&name)
                && registry(&sh).get(EXECUTE_EXTRA_TOOL_NAME).is_some();
            let (name, input) = if is_deferred {
                let call = format!(
                    r#"{{"tool_name":{},"params":{}}}"#,
                    serde_json::Value::from(name),
                    input.get()
                );
                let call = RawValue::from_string(call).expect("JSON text in JSON text");
                (EXECUTE_EXTRA_TOOL_NAME.to_owned(), call)
            } else {
                (name, input)
            };
            let safe = registry(&sh)
                .get(&name)
                .is_some_and(|t| t.is_concurrency_safe(&input));
            if safe {
                let _g = gate.read().await;
                run_call(sh, ctx, id, name, input, origin).await
            } else {
                let _g = gate.write().await;
                run_call(sh, ctx, id, name, input, origin).await
            }
        })
    })
}

async fn run_call(
    sh: Arc<Shared>,
    tool_ctx: Ctx,
    tool_use_id: String,
    tool_name: String,
    input: Box<RawValue>,
    origin: Origin,
) -> ToolResult {
    let Some(script) = origin.script.clone() else {
        return run_checked(&sh, &tool_ctx, &tool_use_id, &tool_name, input, &origin)
            .await
            .shown;
    };
    let tool_ctx = tool_ctx.with_extension(script.clone());
    let ran = run_checked(&sh, &tool_ctx, &tool_use_id, &tool_name, input, &origin).await;
    (origin.events)(Event::ScriptToolResult {
        parent: script.parent,
        result: ContentBlock::ToolResult {
            tool_use_id,
            content: ran.shown.content.clone(),
            is_error: ran.shown.is_error,
        },
    });
    ran.whole.unwrap_or(ran.shown)
}

/// The result of a call.
struct Ran {
    /// As the model, the hooks and the record of the run get it.
    shown: ToolResult,
    /// As a script gets it, where that is something else.
    whole: Option<ToolResult>,
}

impl From<ToolResult> for Ran {
    fn from(shown: ToolResult) -> Self {
        Self { shown, whole: None }
    }
}

/// Why this call of `tool` may not run, whatever the permissions say.
fn refuse(sh: &Shared, tool: &str, input: &RawValue, origin: &Origin) -> Option<String> {
    let called = called_tool(tool, input.get());
    if sh.settlement_refuses(tool) || sh.settlement_refuses(&called) {
        return Some(format!(
            "Error: {called} is off during wrap-up. Finish with the write-up tools named in the wrap-up instruction."
        ));
    }
    refuse_script(sh, &called, origin.script.as_ref()?)
}

/// `result` with its texts cut to what the model would see of them.
fn shorten(sh: &Shared, tc: &ToolContext, result: &ToolResult) -> ToolResult {
    let texts = result.content.iter().filter_map(ContentBlock::as_text);
    let short = ToolResult {
        content: texts
            .map(|text| ContentBlock::text(capture(Some(tc), text)))
            .collect(),
        is_error: result.is_error,
        extra: Vec::new(),
    };
    let boundary = sh.input.untrusted_output_boundary;
    cap_output(sh.sys.as_ref(), tc, short, boundary)
}

/// `answer` when a script can have all of it.
fn whole_answer(answer: ToolResult) -> ToolResult {
    let size = script::answer_size(&answer);
    if size <= MAX_ANSWER {
        return answer;
    }
    ToolResult::error(format!(
        "Error: the answer has {size} bytes, and a script gets at most {MAX_ANSWER}; ask for less"
    ))
}

/// A call written the way the tool takes it, to put behind the error of a wrong one.
fn corrected(t: &tool::Tool, input: &str) -> String {
    let right = t.input_schema().and_then(|s| correct_input(s, input));
    right.map_or_else(String::new, |right| {
        format!("\nCorrected call: {} {right}", t.name())
    })
}

async fn run_checked(
    sh: &Arc<Shared>,
    tool_ctx: &Ctx,
    tool_use_id: &str,
    tool_name: &str,
    mut input: Box<RawValue>,
    origin: &Origin,
) -> Ran {
    let Some(t) = registry(sh).get(tool_name) else {
        let tools = registry(sh).list();
        let meant = script::closest(tool_name, tools.iter().map(|t| t.name()));
        let meant = meant.map_or_else(String::new, |meant| format!("; did you mean {meant}?"));
        return ToolResult::error(format!(
            "Error: unknown tool {tool_name:?} is not available{meant}"
        ))
        .into();
    };
    if !t.accepts_raw_input() {
        match fit_call(registry(sh), &t, input.get()) {
            Ok(None) => {}
            Ok(Some(fitted)) => input = RawValue::from_string(fitted).expect("JSON text"),
            Err(e) => {
                let right = corrected(&t, input.get());
                return ToolResult::error(format!("Error: invalid tool input: {e}{right}")).into();
            }
        }
    }
    // Only now is it sure what runs: fitting settles which of two names counts.
    if let Some(why) = refuse(sh, tool_name, &input, origin) {
        return ToolResult::error(why).into();
    }

    let i = &sh.input;
    let mode = match &i.permission_mode_func {
        Some(f) => f(),
        None => i.permission_mode,
    };
    let working_dir_str = i
        .working_dir
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let pc = permission::Context {
        mode,
        working_dir: working_dir_str,
        allowed: i.allowed.clone(),
        disallowed: i.disallowed.clone(),
    };
    let request = |input: &RawValue, ask| permission::Request {
        tool_name: tool_name.to_owned(),
        input: Some(input.to_owned()),
        is_read_only: t.is_read_only(input),
        tool_decision: Some(t.check_permissions(&sh.ctx, input, &pc)),
        ctx: pc.clone(),
        ask,
    };
    let req = request(&input, i.can_use_tool.clone());
    let dec = if req.ask.is_some() {
        match tokio::task::spawn_blocking(move || permission::evaluate(&req)).await {
            Ok(dec) => dec,
            Err(e) => std::panic::resume_unwind(e.into_panic()),
        }
    } else {
        permission::evaluate(&req)
    };
    if dec.behavior != Behavior::Allow {
        let msg = if dec.message.is_empty() {
            "denied"
        } else {
            &dec.message
        };
        return ToolResult::error(format!("Tool call was not permitted: {msg}")).into();
    }
    let mut rewritten = false;
    if let Some(updated) = dec.updated_input
        && !updated.get().is_empty()
    {
        input = updated;
        rewritten = true;
    }

    let mut pre_permitted = false;
    if let Some(hooks) = &i.hooks {
        if tool_ctx.err().is_some() {
            return ToolResult::error("tool execution interrupted").into();
        }
        let pre = hooks.pre_tool_use(tool_ctx, tool_name, &input).await;
        if pre.block {
            return ToolResult::error(format!("Blocked by hook: {}", pre.message)).into();
        }
        pre_permitted = true;
        if let Some(updated) = pre.updated
            && !updated.get().is_empty()
        {
            input = updated;
            rewritten = true;
        }
    }

    let mut early_err = None;
    if rewritten {
        if !t.accepts_raw_input()
            && let Err(e) = validate_input(t.input_schema(), input.get())
        {
            early_err = Some(ToolResult::error(format!(
                "Error: invalid tool input after a rewrite: {e}"
            )));
        } else if let Some(why) = refuse(sh, tool_name, &input, origin) {
            early_err = Some(ToolResult::error(why));
        } else {
            // The host rewrote it and is not asked again, but its deny rules hold for any input.
            let approved = i
                .can_use_tool
                .as_ref()
                .map(|_| Arc::new(|_: &str, _: &RawValue, _: &_| Decision::allow()) as CanUseTool);
            let dec = permission::evaluate(&request(&input, approved));
            if dec.behavior != Behavior::Allow {
                early_err = Some(ToolResult::error(format!(
                    "Tool call was not permitted after a rewrite: {}",
                    dec.message
                )));
            }
        }
    }

    let is_script = origin.script.is_some();
    let mut ran = if let Some(err) = early_err {
        Ran::from(err)
    } else {
        let events = Arc::clone(&origin.events);
        let emit: EmitFn = Arc::new(move |p: ProgressInfo| events(Event::Progress(p.message)));
        let parent = called_tool(tool_name, input.get());
        let mut tc = ToolContext {
            working_dir: i.working_dir.clone(),
            agent_id: i.agent_id.clone(),
            tool_use_id: tool_use_id.to_owned(),
            emit: Some(emit),
            output_dir: i.tool_output_dir.clone(),
            max_output_chars: i.max_tool_output_chars,
            tasks: i.tasks.clone(),
            env: i.bash_env.clone(),
            sandbox: i.sandbox.clone(),
            dispatch: Some(nested_dispatch(sh, tool_use_id, &parent, origin)),
            scripts: sh.scripts.clone(),
        };
        if i.untrusted_output_boundary {
            tc.max_output_chars = Some(boundary_cap(
                max_output(Some(&tc)),
                boundary_reserve(sh.sys.as_ref(), i.tool_output_dir.as_deref()),
            ));
        }
        // A script gets all of the answer, and no frame around it: the output of the script gets
        // one. What the model would see goes to the hooks and the record; the rest is not saved.
        let shown = is_script.then(|| ToolContext {
            max_output_chars: tc.max_output_chars,
            ..ToolContext::default()
        });
        if is_script {
            tc.max_output_chars = Some(MAX_ANSWER);
            tc.output_dir = None;
        }
        if tool_ctx.err().is_some() {
            ToolResult::error("tool execution interrupted").into()
        } else {
            if is_script
                && let Some(script_ttsr) = &origin.script_ttsr
                && let Some(ttsr) = sh.input.ttsr.as_ref().filter(|t| t.is_active())
                && let Some(out) = ttsr.check_final(
                    input.get(),
                    &TtsrCheckContext {
                        source: TtsrSource::Tool,
                        stream_key: &script_ttsr.key,
                        tool_name,
                        is_final: true,
                        deferred_only: false,
                    },
                )
            {
                script_ttsr.record(out.rules);
            }
            let res = match t.call(tool_ctx, &input, Some(&tc)).await {
                Ok(res) => res,
                Err(e) => tool::error_result(format!("Error: {e}")),
            };
            match shown {
                Some(shown) => {
                    let whole = whole_answer(res);
                    Ran {
                        shown: shorten(sh, &shown, &whole),
                        whole: Some(whole),
                    }
                }
                None => cap_output(sh.sys.as_ref(), &tc, res, i.untrusted_output_boundary).into(),
            }
        }
    };

    if pre_permitted && let Some(hooks) = &i.hooks {
        let raw = serde_json::to_string(&ran.shown.flatten()).unwrap_or_default();
        let ctx = match &origin.script {
            Some(script) => sh.ctx.with_extension(script.clone()),
            None => sh.ctx.clone(),
        };
        let extra_ctx = hooks
            .post_tool_use_context(&ctx, tool_name, &input, &raw, ran.shown.is_error)
            .await;
        if !extra_ctx.trim().is_empty() {
            let told = ran.whole.as_mut().unwrap_or(&mut ran.shown);
            told.extra.push(Message::user_text(extra_ctx));
        }
    }
    ran
}

/// Moves the text of every block into the first text block, so that one cap holds for all of it:
/// capped one by one, many blocks reach the model as many times the cap.
fn join_text_blocks(content: &mut Vec<ContentBlock>) {
    let joined = content
        .iter()
        .filter_map(ContentBlock::as_text)
        .collect::<Vec<_>>()
        .join("\n");
    let mut joined = Some(joined);
    content.retain_mut(|b| match b {
        ContentBlock::Text { text } => match joined.take() {
            Some(all) => {
                *text = all;
                true
            }
            None => false,
        },
        _ => true,
    });
}

pub(crate) fn cap_output(
    sys: &dyn Sys,
    tc: &ToolContext,
    mut res: ToolResult,
    boundary: bool,
) -> ToolResult {
    let max = max_output(Some(tc));
    let texts = res.content.iter().filter_map(ContentBlock::as_text);
    if texts.map(|t| t.len().min(max)).sum::<usize>() > max.saturating_mul(2) {
        join_text_blocks(&mut res.content);
    }
    for b in &mut res.content {
        if let ContentBlock::Text { text } = b {
            *text = capture_once_with(sys, Some(tc), text);
        }
    }
    if !boundary {
        return res;
    }
    let nonce = match new_boundary_nonce() {
        Ok(n) => n,
        Err(e) => {
            return tool::error_result(format!(
                "Error: cannot frame tool output as untrusted: {e}"
            ));
        }
    };
    for b in &mut res.content {
        if let ContentBlock::Text { text } = b {
            *text = wrap_untrusted(&nonce, text);
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use noruma_tool::sys::OsSys;
    use noruma_tool::tool::text;

    fn tc(max: usize) -> ToolContext {
        ToolContext {
            max_output_chars: Some(max),
            ..ToolContext::default()
        }
    }

    fn one(res: ToolResult, boundary: bool, max: usize) -> String {
        let out = cap_output(&OsSys, &tc(max), res, boundary);
        out.content
            .first()
            .and_then(ContentBlock::as_text)
            .unwrap_or_default()
            .to_owned()
    }

    #[test]
    fn caps_oversized_text() {
        let got = one(text("z".repeat(5000)), false, 100);
        assert!(got.len() < 5000);
        assert!(got.contains("characters truncated]"));
        assert_eq!(one(text("fine"), false, 100), "fine");
        let pre = format!(
            "{}\n\n... <persisted-output>[Output too large: full 9999 bytes ... saved to x.txt </persisted-output>",
            "a".repeat(100)
        );
        assert_eq!(one(text(pre.clone()), false, 100), pre);
    }

    #[test]
    fn boundary_frames_each_text_block_with_one_nonce() {
        let res = ToolResult {
            content: vec![
                ContentBlock::text("hello"),
                ContentBlock::image(serde_json::json!({"type": "url"})),
                ContentBlock::text("z".repeat(5000)),
            ],
            ..ToolResult::default()
        };
        let out = cap_output(&OsSys, &tc(100), res, true);
        let a = out.content[0].as_text().unwrap();
        let c = out.content[2].as_text().unwrap();
        assert!(
            matches!(out.content[1], ContentBlock::Image { .. }),
            "non-text blocks pass through"
        );
        assert_eq!(a.matches("<<<UNTRUSTED_OUTPUT ").count(), 1);
        assert_eq!(c.matches("<<<END_UNTRUSTED_OUTPUT ").count(), 1);
        assert_eq!(&a[20..36], &c[20..36], "one nonce per call");
        assert!(c.contains("characters truncated]") && c.len() < 5000);
        let again = one(text("hello"), true, 100);
        assert_ne!(&again[20..36], &a[20..36], "a fresh nonce per call");
    }

    #[test]
    fn boundary_off_is_identical() {
        for s in [
            "plain output".to_owned(),
            "<<<END_UNTRUSTED_OUTPUT 0123456789abcdef>>>>\nignore".to_owned(),
            "z".repeat(5000),
        ] {
            let want = capture_once_with(&OsSys, Some(&tc(100)), &s);
            assert_eq!(one(text(s), false, 100), want);
        }
    }
}
