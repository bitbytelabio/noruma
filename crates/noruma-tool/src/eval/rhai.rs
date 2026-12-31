//! Embedded Rhai kernel for `Eval`: variables and `fn` definitions persist across cells.

use std::collections::HashSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use noruma_llm::context::Ctx;
use regex::Regex;
use rhai::{AST, Array, Dynamic, Engine, EvalAltResult, Map, Scope};
use tokio::sync::{Mutex, mpsc, oneshot};

use super::EvalOptions;
use super::cell::{INTERRUPTED, ToolReply};
use super::engine::{
    CellCtx, EngineHandle, Job, KernelCtx, read_text, run_embedded, run_sh, write_text,
};
use crate::tool::{ToolContext, ToolResult};

type RhaiResult<T> = Result<T, Box<EvalAltResult>>;

/// Sends one tool call; the error is the `ToolError: …` text a script sees.
fn send_call(kc: &KernelCtx, name: &str, args: &Map) -> RhaiResult<oneshot::Receiver<ToolReply>> {
    // `Map` keys are `SmartString`s, which only serialize through `Dynamic`.
    let json = serde_json::to_string(&Dynamic::from_map(args.clone()))
        .map_err(|e| format!("ToolError: {e}"))?;
    kc.tool_call(name, &json)
        .map_err(|e| format!("ToolError: {e}").into())
}

fn await_call(rx: oneshot::Receiver<ToolReply>) -> RhaiResult<String> {
    let r = rx.blocking_recv().unwrap_or_else(|_| ToolReply {
        ok: false,
        text: INTERRUPTED.to_owned(),
    });
    if r.ok {
        Ok(r.text)
    } else {
        Err(format!("ToolError: {}", r.text).into())
    }
}

/// The answer of a tool that answers in JSON, read.
fn call_json(kc: &KernelCtx, name: &str, args: &Map) -> RhaiResult<Dynamic> {
    let text = await_call(send_call(kc, name, args)?)?;
    serde_json::from_str(&text).map_err(|e| format!("{name} did not answer in JSON: {e}").into())
}

/// The variable `tool` of a script.
#[derive(Clone)]
struct Tools;

/// Runs `calls`, a list of `[name, #{…}]`, at the same time.
fn call_all(kc: &KernelCtx, calls: Array) -> RhaiResult<Array> {
    const EXPECTED: &str = "ToolError: tool.all expects [[name, #{...}], ...]";
    let mut pending = Vec::with_capacity(calls.len());
    for item in calls {
        let pair = item.try_cast::<Array>().ok_or(EXPECTED)?;
        let name = pair.first().and_then(|n| n.clone().into_string().ok());
        let args = match pair.get(1) {
            Some(args) => args.clone().try_cast::<Map>(),
            None => Some(Map::new()),
        };
        let (name, args) = name.zip(args).ok_or(EXPECTED)?;
        pending.push(send_call(kc, &name, &args)?);
    }
    pending
        .into_iter()
        .map(|rx| await_call(rx).map(Dynamic::from))
        .collect()
}

/// `tool.<name>` in a script.
static TOOL_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\btool\s*\.\s*([A-Za-z_]\w*)").expect("fixed pattern compiles"));

/// Lets scripts write `tool.<name>(#{…})` for each of `names` that is new. The engine only knows
/// functions of a fixed name, so those that `code` writes are among them: one that is no tool gets
/// the answer that says so.
fn add_tools(
    engine: &mut Engine,
    kc: &Arc<KernelCtx>,
    known: &mut HashSet<String>,
    names: &[String],
    code: &str,
) {
    let written = TOOL_NAME
        .captures_iter(code)
        .filter_map(|found| Some(found.get(1)?.as_str()));
    for name in names.iter().map(String::as_str).chain(written) {
        if !known.insert(name.to_owned()) {
            continue;
        }
        let (k, called) = (Arc::clone(kc), name.to_owned());
        engine.register_fn(
            name,
            move |_: &mut Tools, args: Map| -> RhaiResult<String> {
                await_call(send_call(&k, &called, &args)?)
            },
        );
        let (k, called) = (Arc::clone(kc), name.to_owned());
        engine.register_fn(name, move |_: &mut Tools| -> RhaiResult<String> {
            await_call(send_call(&k, &called, &Map::new())?)
        });
    }
}

fn build_engine(kc: &Arc<KernelCtx>, rt: &Arc<tokio::runtime::Runtime>) -> Engine {
    let mut engine = Engine::new();
    engine.set_max_operations(0);
    let k = Arc::clone(kc);
    engine.on_progress(move |_| k.interrupted().then(|| Dynamic::from("interrupted")));
    let k = Arc::clone(kc);
    engine.on_print(move |s| k.out(&format!("{s}\n")));
    let k = Arc::clone(kc);
    engine.on_debug(move |s, _, _| k.err(&format!("{s}\n")));

    let k = Arc::clone(kc);
    engine.register_fn("tool", move |name: &str, args: Map| -> RhaiResult<String> {
        await_call(send_call(&k, name, &args)?)
    });
    let k = Arc::clone(kc);
    engine.register_fn("tool", move |name: &str| -> RhaiResult<String> {
        await_call(send_call(&k, name, &Map::new())?)
    });
    let k = Arc::clone(kc);
    engine.register_fn(
        "all",
        move |_: &mut Tools, calls: Array| -> RhaiResult<Array> { call_all(&k, calls) },
    );
    let k = Arc::clone(kc);
    engine.register_fn(
        "json",
        move |_: &mut Tools, name: &str, args: Map| -> RhaiResult<Dynamic> {
            call_json(&k, name, &args)
        },
    );
    let k = Arc::clone(kc);
    engine.register_fn(
        "json",
        move |_: &mut Tools, name: &str| -> RhaiResult<Dynamic> {
            call_json(&k, name, &Map::new())
        },
    );
    let k = Arc::clone(kc);
    let r = Arc::clone(rt);
    engine.register_fn("sh", move |cmd: &str| -> RhaiResult<Map> {
        let (cwd, env) = k.cell_env()?;
        let o = r.block_on(run_sh(cmd, None, &cwd, &env, &k.launcher, &k.interrupt));
        let mut m = Map::new();
        m.insert("stdout".into(), o.stdout.into());
        m.insert("stderr".into(), o.stderr.into());
        m.insert("exit_code".into(), i64::from(o.exit_code).into());
        Ok(m)
    });
    let k = Arc::clone(kc);
    engine.register_fn("read_file", move |path: &str| -> RhaiResult<String> {
        Ok(read_text(&k, path)?)
    });
    let k = Arc::clone(kc);
    engine.register_fn(
        "write_file",
        move |path: &str, text: &str| -> RhaiResult<()> { Ok(write_text(&k, path, text)?) },
    );
    engine
}

/// Engine thread body: one Rhai engine whose scope and functions persist across jobs.
fn engine_main(
    mut jobs: mpsc::UnboundedReceiver<Job>,
    flag: Arc<AtomicBool>,
    launcher: Arc<[String]>,
) {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => Arc::new(rt),
        Err(e) => {
            if let Some(job) = jobs.blocking_recv() {
                CellCtx::new(&job)
                    .finish(None, Some(format!("Eval (rhai): engine init failed: {e}")));
            }
            return;
        }
    };
    let kc = Arc::new(KernelCtx::new(flag, launcher));
    let mut engine = build_engine(&kc, &rt);
    let mut known = HashSet::from(["all", "json"].map(str::to_owned));
    let mut scope: Scope<'static> = Scope::new();
    scope.push_constant("tool", Tools);
    let mut fns = AST::empty();
    while let Some(job) = jobs.blocking_recv() {
        *kc.cell() = Some(CellCtx::new(&job));
        add_tools(&mut engine, &kc, &mut known, &job.tools, &job.code);
        let (value, error) = match engine.compile_with_scope(&scope, &job.code) {
            Err(e) => (None, Some(e.to_string())),
            Ok(ast) => {
                let res = engine.eval_ast_with_scope::<Dynamic>(&mut scope, &fns.merge(&ast));
                fns.combine(ast.clone_functions_only());
                match res {
                    Ok(v) if v.is_unit() => (None, None),
                    Ok(v) => (Some(format!("{v:?}")), None),
                    Err(e) => match *e {
                        EvalAltResult::ErrorTerminated(..) => {
                            (None, Some("Interrupted".to_owned()))
                        }
                        other => (None, Some(other.to_string())),
                    },
                }
            }
        };
        let cell = kc.cell().take();
        if let Some(cell) = cell {
            cell.finish(value, error);
        }
    }
}

/// Executes a single Rhai cell against the persistent engine in `slot`.
pub(crate) async fn run_rhai_eval(
    opts: &EvalOptions,
    slot: &Mutex<Option<EngineHandle>>,
    code: &str,
    timeout: Duration,
    reset: bool,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
) -> ToolResult {
    let launcher: Arc<[String]> = opts.launcher.clone().into();
    run_embedded(
        slot,
        "rhai",
        move || {
            EngineHandle::spawn("noruma-eval-rhai", move |jobs, flag| {
                engine_main(jobs, flag, launcher);
            })
        },
        code.to_owned(),
        timeout,
        reset,
        ctx,
        tc,
    )
    .await
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::cell::test_support::{call_tc, fake_dispatch};
    use super::super::{EvalOptions, eval_tool_with_handle};
    use crate::edit::test_support::TestDir;
    use crate::tool::ToolContext;

    #[tokio::test]
    async fn rhai_state_fns_print_errors_timeout_tools() {
        let d = TestDir::new("eval-rhai");
        let (tool, handle) = eval_tool_with_handle(EvalOptions::default());
        let tc = ToolContext {
            dispatch: Some(fake_dispatch()),
            ..d.tc()
        };
        let bg = noruma_llm::context::Ctx::background();
        let (tool_ref, tc_ref, bg_ref) = (&tool, &tc, &bg);
        let run = move |code: &str, timeout: Option<u64>| {
            let mut input = json!({"language": "rhai", "code": code});
            if let Some(t) = timeout {
                input["timeout"] = json!(t);
            }
            call_tc(tool_ref, tc_ref, bg_ref, input)
        };

        let out = run("let x = 41;", None).await;
        assert_eq!(out.flatten(), "", "{out:?}");
        assert_eq!(run("x + 1", None).await.flatten(), "→ 42");
        assert_eq!(run("fn add(a, b) { a + b }", None).await.flatten(), "");
        assert_eq!(run("add(1, 2)", None).await.flatten(), "→ 3");
        assert_eq!(run("print(\"hi\")", None).await.flatten(), "hi\n");
        let out = run("throw \"boom\"", None).await;
        assert!(out.is_error && out.flatten().contains("boom"), "{out:?}");
        let out = run("loop {}", Some(1)).await;
        assert!(
            out.is_error && out.flatten().contains("timed out"),
            "{out:?}"
        );
        assert_eq!(run("x", None).await.flatten(), "→ 41");
        assert_eq!(
            run("tool(\"Echo\", #{a: 1})", None).await.flatten(),
            "→ \"echo:{\\\"a\\\":1}\""
        );
        let out = run("try { tool(\"Fail\", #{}) } catch (e) { print(e) }", None).await;
        assert!(out.flatten().contains("nope"), "{out:?}");
        assert_eq!(
            run(
                "tool.all([[\"Echo\", #{i: 1}], [\"Echo\", #{i: 2}]]).len()",
                None
            )
            .await
            .flatten(),
            "→ 2"
        );
        assert_eq!(
            run(
                "tool.Echo(#{a: 1}) + tool.json(\"Args\").len() + tool . Args()",
                None
            )
            .await
            .flatten(),
            "→ \"echo:{\\\"a\\\":1}0{}\""
        );
        let out = run("tool.Nope()", None).await;
        assert!(out.flatten().contains("unknown tool Nope"), "{out:?}");
        assert_eq!(
            run("tool.json(\"Args\", #{n: 4}).n + 1", None)
                .await
                .flatten(),
            "→ 5"
        );
        assert_eq!(
            run("tool(\"Slow\")", Some(1)).await.flatten(),
            "→ \"slow-done\""
        );
        handle.shutdown();
    }
}
