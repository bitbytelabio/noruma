//! Embedded JavaScript/TypeScript kernel for `Eval` (QuickJS via rquickjs, types stripped by oxc).

use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use base64::Engine as _;
use noruma_llm::context::Ctx;
use rquickjs::convert::List;
use rquickjs::function::Async;
use rquickjs::loader::{ImportAttributes, Resolver, ScriptLoader};
use rquickjs::{AsyncContext, AsyncRuntime, Exception, Function, Promise};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{Mutex, mpsc};

use super::cell::{INTERRUPTED, ToolReply};
use super::engine::{
    CellCtx, EngineHandle, Job, KernelCtx, read_text, run_embedded, run_sh, write_text,
};
use super::js_rewrite::{preprocess_js_with, rewrite_js_cell};
use super::ts_strip::strip_types;
use super::{EvalOptions, working_dir};
use crate::big_stack;
use crate::tool::{ToolContext, ToolResult, error_result};

const PRELUDE: &str = include_str!("prelude.js");
/// Time a cell gets to settle after its interrupt before the engine gives up its state; below
/// the host's `INTERRUPT_GRACE`.
const SETTLE: Duration = Duration::from_secs(1);
/// How often a pending `sleep` checks the interrupt flag.
const INTERRUPT_POLL: Duration = Duration::from_millis(50);

/// Resolves module specifiers to absolute, lexically normalized paths.
struct PathResolver;

impl Resolver for PathResolver {
    fn resolve<'js>(
        &mut self,
        _ctx: &rquickjs::Ctx<'js>,
        base: &str,
        name: &str,
        _attributes: Option<ImportAttributes<'js>>,
    ) -> rquickjs::Result<String> {
        let joined = if Path::new(name).is_absolute() {
            PathBuf::from(name)
        } else {
            Path::new(base)
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .join(name)
        };
        let mut out = PathBuf::new();
        for c in joined.components() {
            match c {
                Component::ParentDir => {
                    out.pop();
                }
                Component::CurDir => {}
                other => out.push(other),
            }
        }
        Ok(out.to_string_lossy().into_owned())
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RunResult {
    ok: bool,
    value: Option<String>,
    error: Option<String>,
}

/// Text of a JS exception (`Name: message` plus stack) or of an engine error.
fn describe(ctx: &rquickjs::Ctx<'_>, e: &rquickjs::Error) -> String {
    if !matches!(e, rquickjs::Error::Exception) {
        return e.to_string();
    }
    let v = ctx.catch();
    let Some(ex) = v.as_object().cloned().and_then(Exception::from_object) else {
        return format!("Uncaught {v:?}");
    };
    let name: String = ex
        .as_object()
        .get("name")
        .unwrap_or_else(|_| "Error".to_owned());
    let mut s = format!("{name}: {}", ex.message().unwrap_or_default());
    if let Some(stack) = ex.stack().filter(|s| !s.trim().is_empty()) {
        s.push('\n');
        s.push_str(stack.trim_end());
    }
    s
}

fn image_b64(data: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(data)
}

/// Removes a `data:<mime>;base64,` prefix.
fn strip_data_url(s: &str) -> &str {
    match s.strip_prefix("data:").and_then(|r| r.split_once(',')) {
        Some((_, data)) => data,
        None => s,
    }
}

fn register(ctx: &rquickjs::Ctx<'_>, kc: &Rc<KernelCtx>) -> rquickjs::Result<()> {
    let g = ctx.globals();
    let k = Rc::clone(kc);
    g.set(
        "__n_out",
        Function::new(ctx.clone(), move |s: String| k.out(&s))?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_err",
        Function::new(ctx.clone(), move |s: String| k.err(&s))?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_tool",
        Function::new(
            ctx.clone(),
            Async(move |name: String, args: String| {
                let k = Rc::clone(&k);
                async move {
                    let r = match k.tool_call(&name, args) {
                        Ok(rx) => rx.await.unwrap_or_else(|_| ToolReply {
                            ok: false,
                            text: INTERRUPTED.to_owned(),
                        }),
                        Err(text) => ToolReply { ok: false, text },
                    };
                    List((r.ok, r.text))
                }
            }),
        )?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_image_b64",
        Function::new(ctx.clone(), move |data: String, mime: String| {
            k.image(strip_data_url(&data).to_owned(), mime);
        })?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_image_bytes",
        Function::new(ctx.clone(), move |data: Vec<u8>, mime: String| {
            k.image(image_b64(&data), mime);
        })?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_sh",
        Function::new(
            ctx.clone(),
            Async(move |cmd: String| {
                let k = Rc::clone(&k);
                async move {
                    let (cwd, env) = match k.cell_env() {
                        Ok(v) => v,
                        Err(e) => {
                            return json!({"stdout": "", "stderr": e, "exitCode": -1}).to_string();
                        }
                    };
                    let o = run_sh(&cmd, None, &cwd, &env, &k.launcher, &k.interrupt).await;
                    json!({"stdout": o.stdout, "stderr": o.stderr, "exitCode": o.exit_code})
                        .to_string()
                }
            }),
        )?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_sh_print",
        Function::new(
            ctx.clone(),
            Async(move |cmd: String| {
                let k = Rc::clone(&k);
                async move {
                    let Ok((cwd, env)) = k.cell_env() else { return };
                    let o = run_sh(&cmd, None, &cwd, &env, &k.launcher, &k.interrupt).await;
                    k.out(&o.stdout);
                    k.err(&o.stderr);
                }
            }),
        )?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_read",
        Function::new(ctx.clone(), move |path: String| {
            match read_text(&k, &path) {
                Ok(text) => List((true, text)),
                Err(e) => List((false, e)),
            }
        })?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_write",
        Function::new(
            ctx.clone(),
            move |path: String, text: String| match write_text(&k, &path, &text) {
                Ok(()) => List((true, String::new())),
                Err(e) => List((false, e)),
            },
        )?,
    )?;
    let k = Rc::clone(kc);
    g.set(
        "__n_sleep",
        Function::new(
            ctx.clone(),
            // Resolves `true` once `ms` elapsed, `false` as soon as the cell is interrupted, so an
            // interrupted cell's timers never wake inside a later cell.
            Async(move |ms: f64| {
                let k = Rc::clone(&k);
                async move {
                    let ms = if ms.is_finite() { ms.max(0.0) } else { 0.0 };
                    let end = Duration::try_from_secs_f64(ms / 1000.0)
                        .ok()
                        .and_then(|d| tokio::time::Instant::now().checked_add(d));
                    loop {
                        if k.interrupted() {
                            return false;
                        }
                        let left = end.map_or(INTERRUPT_POLL, |e| {
                            e.saturating_duration_since(tokio::time::Instant::now())
                        });
                        if left.is_zero() {
                            return true;
                        }
                        tokio::time::sleep(left.min(INTERRUPT_POLL)).await;
                    }
                }
            }),
        )?,
    )?;
    ctx.eval::<(), _>(PRELUDE)
}

/// Engine thread body: one QuickJS runtime whose globals persist across jobs.
fn engine_main(
    jobs: mpsc::UnboundedReceiver<Job>,
    flag: Arc<AtomicBool>,
    memory_limit: usize,
    launcher: Arc<[String]>,
) {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            let mut jobs = jobs;
            if let Some(job) = jobs.blocking_recv() {
                CellCtx::new(&job)
                    .finish(None, Some(format!("Eval (js): engine init failed: {e}")));
            }
            return;
        }
    };
    rt.block_on(serve(jobs, flag, memory_limit, launcher));
}

async fn init(
    flag: &Arc<AtomicBool>,
    memory_limit: usize,
    kc: &Rc<KernelCtx>,
) -> Result<(AsyncRuntime, AsyncContext), String> {
    let rt = AsyncRuntime::new().map_err(|e| e.to_string())?;
    rt.set_memory_limit(memory_limit).await;
    let f = Arc::clone(flag);
    rt.set_interrupt_handler(Some(Box::new(move || f.load(Ordering::Acquire))))
        .await;
    if kc.launcher.is_empty() {
        rt.set_loader(PathResolver, ScriptLoader::default().with_extension("mjs"))
            .await;
    }
    let ctx = AsyncContext::full(&rt).await.map_err(|e| e.to_string())?;
    let kc = Rc::clone(kc);
    ctx.with(move |ctx| register(&ctx, &kc).map_err(|e| describe(&ctx, &e)))
        .await?;
    Ok((rt, ctx))
}

async fn serve(
    mut jobs: mpsc::UnboundedReceiver<Job>,
    flag: Arc<AtomicBool>,
    memory_limit: usize,
    launcher: Arc<[String]>,
) {
    let kc = Rc::new(KernelCtx::new(Arc::clone(&flag), launcher));
    // The runtime must outlive the context; keep both for the thread's lifetime.
    let (_rt, ctx) = match init(&flag, memory_limit, &kc).await {
        Ok(v) => v,
        Err(e) => {
            if let Some(job) = jobs.recv().await {
                CellCtx::new(&job)
                    .finish(None, Some(format!("Eval (js): engine init failed: {e}")));
            }
            return;
        }
    };
    while let Some(job) = jobs.recv().await {
        *kc.cell() = Some(CellCtx::new(&job));
        let cwd = job.cwd.display().to_string();
        let src = job.code;
        let fut = ctx.async_with(async move |ctx| -> Result<String, String> {
            ctx.globals()
                .set("__noruma_cwd", cwd)
                .map_err(|e| describe(&ctx, &e))?;
            let p: Promise = ctx.eval(src).map_err(|e| describe(&ctx, &e))?;
            p.into_future::<String>()
                .await
                .map_err(|e| describe(&ctx, &e))
        });
        tokio::pin!(fut);
        let res = tokio::select! {
            r = &mut fut => r,
            () = job.cancel.notified() => match tokio::time::timeout(SETTLE, &mut fut).await {
                Ok(r) => r,
                // The cell awaits something that ignores the interrupt; its pending work would
                // resume inside later cells, so give up the engine and its state.
                Err(_) => return,
            },
        };
        let res: Result<String, String> = res.map_err(|e| e.to_string()).and_then(|r| r);
        let (value, error) = match res {
            Ok(json) => {
                let r: RunResult = serde_json::from_str(&json).unwrap_or_default();
                if r.ok {
                    (r.value, None)
                } else {
                    (None, Some(r.error.unwrap_or_default()))
                }
            }
            Err(_) if kc.interrupted() => (None, Some("Interrupted".to_owned())),
            Err(e) => (None, Some(e)),
        };
        let cell = kc.cell().take();
        if let Some(cell) = cell {
            cell.finish(value, error);
        }
    }
}

/// How much larger stack frames are taken to be in an unoptimized build. With full debug info the
/// deepest nesting there takes 4 to 6 KiB per token.
const FRAME_SCALE: usize = if cfg!(debug_assertions) { 4 } else { 1 };
/// Stack per token of the cell for parsing it and walking its tree.
const STACK_PER_TOKEN: usize = FRAME_SCALE * 4 * 1024;
/// Largest stack given to one cell; the same number of tokens in every build.
const MAX_COMPILE_STACK: usize = FRAME_SCALE * (512 << 20);

/// Upper bound of the number of tokens of `code`, and so of the depth of its syntax tree.
fn max_tokens(code: &str) -> usize {
    let mut in_word = false;
    code.bytes()
        .filter(|&b| {
            let word = b.is_ascii_alphanumeric() || b == b'_' || !b.is_ascii();
            let starts = !b.is_ascii_whitespace() && !(word && in_word);
            in_word = word;
            starts
        })
        .count()
}

/// The source the engine evaluates for a cell: types stripped, top-level bindings kept global.
/// The compiler recurses along the syntax tree (obfuscated code nests or chains thousands of
/// expressions), so it runs on a stack sized for the cell.
async fn compile_cell(code: String) -> Result<String, String> {
    const MIN_STACK: usize = 2 << 20;
    let stack = max_tokens(&code).saturating_mul(STACK_PER_TOKEN) + MIN_STACK;
    if stack > MAX_COMPILE_STACK {
        return Err(
            "Eval (js): the cell is too large; read big data from a file or tool instead"
                .to_owned(),
        );
    }
    big_stack::run(stack, move || {
        format!(
            "__noruma_run(() => ({}))",
            rewrite_js_cell(&strip_types(&code), false)
        )
    })
    .await
    .ok_or_else(|| "Eval (js): cannot compile the cell".to_owned())
}

/// Executes a single JS/TS cell against the persistent engine in `slot`.
pub(crate) async fn run_js_eval(
    opts: &EvalOptions,
    slot: &Mutex<Option<EngineHandle>>,
    code: &str,
    timeout: Duration,
    reset: bool,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
) -> ToolResult {
    let wd = working_dir(tc);
    let prep = match preprocess_js_with(code, &wd, opts.launcher.is_empty()) {
        Ok(p) => p,
        Err(e) => return error_result(e),
    };
    let src = match compile_cell(prep.code).await {
        Ok(c) => c,
        Err(e) => return error_result(e),
    };
    let memory_limit = opts.js_memory_limit;
    let launcher: Arc<[String]> = opts.launcher.clone().into();
    run_embedded(
        slot,
        "js",
        move || {
            EngineHandle::spawn("noruma-eval-js", move |jobs, flag| {
                engine_main(jobs, flag, memory_limit, launcher);
            })
        },
        src,
        timeout,
        reset,
        ctx,
        tc,
    )
    .await
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use noruma_llm::types::ContentBlock;
    use serde_json::json;

    use super::super::cell::test_support::{call_tc, fake_dispatch};
    use super::super::{EvalOptions, eval_tool_with_handle};
    use crate::edit::test_support::{TestDir, call};
    use crate::tool::{ToolContext, error_result, text};

    #[tokio::test]
    async fn js_kernel_state_ts_console_image_errors_reset() {
        let d = TestDir::new("eval-js");
        let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());

        let out = call(&tool, &d, json!({"code": "const x = 41;"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "");
        let out = call(&tool, &d, json!({"code": "x + 1"})).await;
        assert_eq!(out.flatten(), "→ 42", "{out:?}");
        let out = call(&tool, &d, json!({"code": "const x = 100; x"})).await;
        assert_eq!(out.flatten(), "→ 100", "{out:?}");

        let out = call(
            &tool,
            &d,
            json!({"code": "const { a, b } = await Promise.resolve({ a: 3, b: 4 }); a + b"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 7", "{out:?}");
        let out = call(&tool, &d, json!({"code": "a * b"})).await;
        assert_eq!(out.flatten(), "→ 12");

        let out = call(
            &tool,
            &d,
            json!({"code": "const add = (p: number, q: number): number => p + q;\nadd(10, 20)"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 30", "{out:?}");

        let out = call(&tool, &d, json!({"code": "console.log('hello');"})).await;
        assert_eq!(out.flatten(), "hello\n");

        let out = call(&tool, &d, json!({"code": "!echo js_shell"})).await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.flatten(), "js_shell\n");

        let out = call(
            &tool,
            &d,
            json!({"code": "displayImage(new Uint8Array([137, 80, 78, 71]), 'image/png'); 'ok'"}),
        )
        .await;
        assert!(!out.is_error, "{out:?}");
        assert_eq!(out.content.len(), 2);
        assert!(matches!(out.content[1], ContentBlock::Image { .. }));

        let out = call(&tool, &d, json!({"code": "throw new Error('boom')"})).await;
        assert!(out.is_error);
        assert!(out.flatten().contains("boom"), "{}", out.flatten());
        let out = call(&tool, &d, json!({"code": "x"})).await;
        assert_eq!(out.flatten(), "→ 100");

        let out = call(&tool, &d, json!({"code": "typeof x", "reset": true})).await;
        assert_eq!(out.flatten(), "→ 'undefined'");
        handle.shutdown();
    }

    /// Such cells overflowed the stack of the calling thread, which ends the whole process.
    #[tokio::test]
    async fn deeply_nested_cells_do_not_overflow_the_stack() {
        let d = TestDir::new("eval-js-deep");
        let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());
        for (open, mid, close) in [
            ("(", "1", ")"),
            ("[", "", ""),
            ("[]+", "[]", ""),
            ("- ", "1", ""),
            ("f(", "", ")"),
            ("()=>", "1", ""),
        ] {
            let n = 30_000;
            let code = format!("{}{mid}{}", open.repeat(n), close.repeat(n));
            // Either answer will do: a value, or the engine's own error.
            call(&tool, &d, json!({ "code": code })).await;
            let out = call(&tool, &d, json!({"code": "1 + 1"})).await;
            assert_eq!(out.flatten(), "→ 2", "after {open}");
        }
        let huge = "1,".repeat(200_000) + "1";
        let out = call(&tool, &d, json!({ "code": huge })).await;
        assert!(out.is_error && out.flatten().contains("too large"));
        handle.shutdown();
    }

    #[tokio::test]
    async fn js_timeout_interrupts_and_keeps_state() {
        let d = TestDir::new("eval-js-timeout");
        let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());
        let out = call(&tool, &d, json!({"code": "const before = 1; before"})).await;
        assert_eq!(out.flatten(), "→ 1", "{out:?}");
        let out = call(&tool, &d, json!({"code": "while (true) {}", "timeout": 1})).await;
        assert!(out.is_error);
        assert!(out.flatten().contains("timed out"), "{}", out.flatten());
        let out = call(&tool, &d, json!({"code": "before"})).await;
        assert_eq!(out.flatten(), "→ 1", "{out:?}");

        // Timers of an interrupted cell must not fire inside a later cell.
        let out = call(
            &tool,
            &d,
            json!({"code": "setTimeout(() => console.log('late'), 1100); await sleep(5000)", "timeout": 1}),
        )
        .await;
        assert!(out.flatten().contains("timed out"), "{}", out.flatten());
        let out = call(&tool, &d, json!({"code": "await sleep(300); before"})).await;
        assert_eq!(out.flatten(), "→ 1", "{out:?}");
        handle.shutdown();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn files_are_read_and_written_through_the_launcher() {
        let d = TestDir::new("eval-js-launcher");
        let seen = d.path("seen");
        let launcher = d.path("launcher");
        std::fs::write(
            &launcher,
            format!("#!/bin/sh\necho run >> '{}'\nexec \"$@\"\n", seen.display()),
        )
        .expect("write the launcher");
        let mode = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755);
        std::fs::set_permissions(&launcher, mode).expect("make it executable");
        let (tool, handle) = eval_tool_with_handle(EvalOptions {
            launcher: vec![launcher.display().to_string()],
            ..EvalOptions::js_default()
        });

        let code = "writeFile(\"it's a $HOME.txt\", \"a 'b'\\n\\\\n €\\n\"); readFile(\"it's a $HOME.txt\")";
        let out = call(&tool, &d, json!({ "code": code })).await;
        assert_eq!(out.flatten(), "→ 'a \\'b\\'\n\\\\n €\n'", "{out:?}");
        let written = std::fs::read_to_string(d.path("it's a $HOME.txt"));
        assert_eq!(written.expect("the file is there"), "a 'b'\n\\n €\n");
        let runs = std::fs::read_to_string(&seen).expect("the launcher ran");
        assert_eq!(runs.lines().count(), 2, "one run per file");

        let out = call(&tool, &d, json!({"code": "readFile('missing.txt')"})).await;
        assert!(out.is_error, "{out:?}");
        assert!(out.flatten().contains("No such file"), "{}", out.flatten());
        let out = call(&tool, &d, json!({"code": "%load missing.js"})).await;
        assert!(
            out.is_error && out.flatten().contains("readFile"),
            "{out:?}"
        );

        // A file that never ends does not outlive its cell.
        let out = call(
            &tool,
            &d,
            json!({"code": "readFile('/dev/zero')", "timeout": 1}),
        )
        .await;
        assert!(out.is_error, "{out:?}");
        let out = call(&tool, &d, json!({"code": "1 + 1"})).await;
        assert_eq!(out.flatten(), "→ 2", "{out:?}");
        handle.shutdown();
    }

    #[tokio::test]
    async fn js_preserves_large_tool_answers_and_tool_errors() {
        const SPECIAL: &str = "\"'\n\0\u{2028}\u{1f600}\n";
        let d = TestDir::new("eval-js-replies");
        let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());
        let tc = ToolContext {
            dispatch: Some(Arc::new(|_, name, _| {
                Box::pin(async move {
                    match name.as_str() {
                        "Large" => text("x".repeat(2 << 20) + SPECIAL),
                        "Fail" => error_result(SPECIAL),
                        _ => error_result("unknown tool"),
                    }
                })
            })),
            ..d.tc()
        };
        let bg = noruma_llm::context::Ctx::background();
        let code = r#"
            const special = "\"'\n\0\u2028\u{1f600}\n";
            const answer = await tool.Large();
            if (answer !== "x".repeat(2 << 20) + special) throw new Error("answer changed");
            let caught = false;
            try { await tool.Fail(); }
            catch (e) { caught = e instanceof ToolError && e.message === special; }
            caught
        "#;
        let out = call_tc(&tool, &tc, &bg, json!({ "code": code })).await;
        assert_eq!(out.flatten(), "→ true", "{out:?}");
        handle.shutdown();
    }

    #[tokio::test]
    async fn js_tool_loopback() {
        let d = TestDir::new("eval-js-tools");
        let (tool, handle) = eval_tool_with_handle(EvalOptions::js_default());
        let tc = ToolContext {
            dispatch: Some(fake_dispatch()),
            ..d.tc()
        };
        let bg = noruma_llm::context::Ctx::background();

        let out = call_tc(&tool, &tc, &bg, json!({"code": "await tool.Echo({a: 1})"})).await;
        let by_name = json!({"code": "await tool(\"Echo\", {a: 1})"});
        let same = call_tc(&tool, &tc, &bg, by_name).await;
        assert_eq!(same.flatten(), out.flatten(), "{same:?}");
        assert_eq!(out.flatten(), "→ 'echo:{\"a\":1}'", "{out:?}");
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            json!({"code": "(await Promise.all([tool.Echo({i: 1}), tool.Echo({i: 2})])).length"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 2", "{out:?}");
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            json!({"code": "let m; try { await tool.Fail({}) } catch (e) { m = e instanceof ToolError ? e.message : 'wrong' }; m"}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 'nope'", "{out:?}");
        let out = call_tc(
            &tool,
            &tc,
            &bg,
            json!({"code": "await tool.Slow({})", "timeout": 1}),
        )
        .await;
        assert_eq!(out.flatten(), "→ 'slow-done'", "{out:?}");
        let out = call_tc(&tool, &tc, &bg, json!({"code": "%bun add zod"})).await;
        assert!(out.is_error);
        assert!(out.flatten().contains("not supported"), "{}", out.flatten());
        handle.shutdown();
    }
}
