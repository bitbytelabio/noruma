use std::ffi::OsStr;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use noruma_harness::query::{CallModelFn, query};
use noruma_harness::{
    Event, HookRunner, PreToolUse, QueryDeps, QueryInput, StopOutcome, unframe_untrusted,
};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::error::LlmError;
use noruma_llm::types::{CompletionRequest, ContentBlock, Message, StreamEvent, Usage};
use noruma_permission::PermissionMode;
use noruma_tool::deferred::{UnlockSet, execute_extra_tool, search_extra_tools_tool};
use noruma_tool::registry::Registry;
use noruma_tool::schema::Schema;
use noruma_tool::script::{Address, ScriptCall, ScriptTools};
use noruma_tool::task::Manager;
use noruma_tool::tool::{Spec, Tool, ToolResult, always, build, error_result, run_fn, text};
use serde_json::value::RawValue;
use serde_json::{Value, json};

const SUPERVISE: &str = "--supervise";

pub(crate) fn main() {
    let mut args = std::env::args_os();
    let program = args.next().expect("a program name");
    if noruma_toolcmd::is_client(&program) {
        std::process::exit(noruma_toolcmd::run_client(&program, args.collect()).into());
    }
    let args: Vec<_> = args.collect();
    if args.first().is_some_and(|arg| arg == OsStr::new(SUPERVISE)) {
        let (command, args) = (Command::new(&args[1]), args[2..].to_vec());
        let hello = std::env::var_os(noruma_toolcmd::ENV_LINK).unwrap_or_default();
        std::process::exit(noruma_toolcmd::supervise(command, args, &hello).into());
    }
    let only: Vec<String> = std::env::args()
        .skip(1)
        .filter(|arg| !arg.starts_with('-'))
        .collect();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let mut failed = 0;
    macro_rules! tests {
        ($($name:ident),* $(,)?) => {$(
            let name = stringify!($name);
            if only.is_empty() || only.iter().any(|part| name.contains(part.as_str())) {
                let start = Instant::now();
                let is_ok = rt.block_on(async {
                    let test = tokio::spawn($name());
                    matches!(tokio::time::timeout(LIMIT, test).await, Ok(Ok(())))
                });
                println!("test {name} ... {} ({:?})", if is_ok { "ok" } else { "FAILED" }, start.elapsed());
                failed += usize::from(!is_ok);
            }
        )*};
    }
    tests!(
        a_loop_filters_answers_in_one_call,
        a_script_gets_the_whole_answer_and_the_record_a_short_one,
        permissions_and_hooks_judge_each_call,
        calls_are_recorded_below_their_parent,
        output_of_a_script_is_framed_once,
        wrong_calls_are_explained,
        tools_for_the_model_alone_are_refused,
        scripts_nest_only_so_deep,
        one_script_makes_only_so_many_calls,
        parallel_calls_run_together,
        waiting_for_a_tool_is_not_the_time_of_the_script,
        a_command_moved_to_the_background_loses_its_tools,
        a_command_started_in_the_background_has_no_tools,
        an_abort_reaches_the_running_tool,
        a_killed_client_cancels_its_call,
        deferred_tools_are_commands_behind_their_gate,
        a_taken_name_stays_with_its_program,
        addresses_are_printed,
        file_tools_work_where_the_script_is,
        images_become_files,
        works_without_a_task_manager,
        a_large_error_is_printed,
        every_call_of_a_script_has_a_recorded_answer,
        a_rewritten_call_is_refused_as_what_it_became,
        a_call_is_refused_as_what_it_is_read_as,
        what_a_command_leaves_running_ends_with_the_run,
        a_supervisor_of_another_version_is_not_waited_for,
        a_launcher_without_a_supervisor_only_lacks_the_commands,
        works_in_the_sandbox,
        eval_and_python_have_the_same_tools,
        the_description_names_the_commands,
        without_commands_nothing_changes,
        a_wrong_call_of_the_model_is_shown_right,
        rules_see_script_calls_and_fire_once_per_loop,
    );
    std::process::exit(i32::from(failed > 0));
}

/// A test that takes longer hangs.
const LIMIT: Duration = Duration::from_secs(60);

/// What the tools and hooks of a run saw.
#[derive(Default)]
struct Seen {
    calls: Mutex<Vec<String>>,
    running: AtomicUsize,
    most: AtomicUsize,
    canceled: AtomicUsize,
}

fn schema(value: Value) -> Option<Schema> {
    match value {
        Value::Object(schema) => Some(schema),
        _ => None,
    }
}

fn tool(name: &str, params: Value, run: noruma_tool::tool::RunFn) -> Tool {
    build(Spec {
        name: name.into(),
        description: format!("The {name} of the test. It has more to say."),
        prompt: String::new(),
        schema: schema(params),
        read_only: always(),
        concurrent: always(),
        permissions: None,
        run,
        raw_input: false,
    })
}

/// `item_get`, `big`, `slow`, `stubborn` (deaf to an abort), `shot`, `ask_operator` and `sleep`.
fn tools(seen: &Arc<Seen>) -> Vec<Tool> {
    let object = |props: Value, required: Value| json!({"type": "object", "properties": props, "required": required, "additionalProperties": false});
    let seen_by = |run: fn(Arc<Seen>, Ctx, Value) -> BoxFuture<'static, ToolResult>| {
        let seen = Arc::clone(seen);
        run_fn(move |ctx, input, _| {
            let input: Value = serde_json::from_str(input.get()).expect("JSON");
            let run = run(Arc::clone(&seen), ctx.clone(), input);
            Box::pin(async move { Ok(run.await) })
        })
    };
    vec![
        tool(
            "item_get",
            object(
                json!({
                    "id": {"type": "integer", "description": "Which item."},
                    "who": {"type": "string"},
                    "fields": {"type": "array", "items": {"type": "string"}}
                }),
                json!(["id"]),
            ),
            seen_by(|seen, _, input| {
                Box::pin(async move {
                    seen.calls.lock().expect("lock").push(input.to_string());
                    let id = input["id"].as_i64().expect("an integer");
                    if id == 404 {
                        return error_result("Error: no item 404");
                    }
                    let owner = if id % 2 == 0 { "bob" } else { "alice" };
                    let may = input["who"] == owner;
                    text(
                        json!({"id": id, "status": if may { 200 } else { 403 }, "input": input})
                            .to_string(),
                    )
                })
            }),
        ),
        tool(
            "big",
            object(
                json!({"size": {"type": "integer"}, "failed": {"type": "boolean"}}),
                json!(["size"]),
            ),
            seen_by(|_, _, input| {
                let size = usize::try_from(input["size"].as_u64().expect("a size")).expect("fits");
                let is_error = input["failed"] == true;
                Box::pin(async move {
                    ToolResult {
                        is_error,
                        ..text("x".repeat(size))
                    }
                })
            }),
        ),
        tool(
            "slow",
            object(json!({"ms": {"type": "integer"}}), json!(["ms"])),
            seen_by(|seen, ctx, input| {
                Box::pin(async move {
                    let running = seen.running.fetch_add(1, Ordering::SeqCst) + 1;
                    seen.most.fetch_max(running, Ordering::SeqCst);
                    let ms = input["ms"].as_u64().expect("a time");
                    let result = tokio::select! {
                        () = tokio::time::sleep(Duration::from_millis(ms)) => text("rested"),
                        () = ctx.done() => {
                            seen.canceled.fetch_add(1, Ordering::SeqCst);
                            error_result("canceled")
                        }
                    };
                    seen.running.fetch_sub(1, Ordering::SeqCst);
                    result
                })
            }),
        ),
        tool(
            "stubborn",
            object(json!({"ms": {"type": "integer"}}), json!(["ms"])),
            seen_by(|_, _, input| {
                Box::pin(async move {
                    let ms = input["ms"].as_u64().expect("a time");
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                    text("done all the same")
                })
            }),
        ),
        tool(
            "shot",
            object(json!({}), json!([])),
            seen_by(|_, _, _| {
                Box::pin(async {
                    ToolResult {
                        content: vec![ContentBlock::image(
                            json!({"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}),
                        )],
                        ..ToolResult::default()
                    }
                })
            }),
        ),
        tool(
            "ask_operator",
            object(json!({"question": {"type": "string"}}), json!(["question"])),
            seen_by(|_, _, _| Box::pin(async { text("asked") })),
        ),
        tool(
            "sleep",
            object(json!({"seconds": {"type": "integer"}}), json!(["seconds"])),
            seen_by(|_, _, _| Box::pin(async { text("the tool slept") })),
        ),
    ]
}

/// One run whose model makes a single call.
struct Case {
    input: QueryInput,
    seen: Arc<Seen>,
    dir: PathBuf,
    manager: Arc<Manager>,
}

struct Outcome {
    text: String,
    is_error: bool,
    events: Vec<Event>,
    /// The description of `Bash` as the model got it.
    bash: String,
    seen: Arc<Seen>,
    dir: PathBuf,
}

fn config() -> ScriptTools {
    let this = std::env::current_exe().expect("this program");
    ScriptTools {
        launcher: Some(vec![
            this.to_string_lossy().into_owned(),
            SUPERVISE.to_owned(),
        ]),
        direct_only: vec!["ask_operator".to_owned()],
        addresses: vec![Address {
            scheme: "item".to_owned(),
            tool: "item_get".to_owned(),
            param: "id".to_owned(),
            ..Address::default()
        }],
        examples: Vec::new(),
    }
}

impl Case {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("script-tools-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a directory for the test");
        let dir = dir.canonicalize().expect("it exists");
        let seen = Arc::new(Seen::default());
        let mut all = tools(&seen);
        all.extend([
            noruma_tool::bash::bash_tool(),
            noruma_tool::eval::eval_tool(noruma_tool::eval::EvalOptions::default()),
            noruma_tool::task_tools::task_output_tool(),
        ]);
        all.extend(
            noruma_tool::registry::default_tools()
                .into_iter()
                .filter(|t| t.name() == "Grep"),
        );
        let manager = Arc::new(
            Manager::new(&format!("script-{}-{name}", std::process::id())).expect("tasks"),
        );
        let input = QueryInput {
            messages: vec![Message::user_text("go")],
            tools: Some(Arc::new(Registry::new(all))),
            permission_mode: PermissionMode::BypassPermissions,
            working_dir: Some(dir.clone()),
            max_tool_output_chars: Some(4_000),
            tasks: Some(Arc::clone(&manager)),
            script_tools: Some(Arc::new(config())),
            ..QueryInput::default()
        };
        Self {
            input,
            seen,
            dir,
            manager,
        }
    }

    async fn bash(self, command: &str) -> Outcome {
        self.call(&Ctx::background(), "Bash", json!({"command": command}))
            .await
    }

    async fn call(self, ctx: &Ctx, name: &str, input: Value) -> Outcome {
        let turns = Arc::new(AtomicUsize::new(0));
        let bash = Arc::new(Mutex::new(String::new()));
        let (name, input) = (name.to_owned(), input.to_string());
        let told = Arc::clone(&bash);
        let model: CallModelFn = Arc::new(move |_: &Ctx, req: CompletionRequest| {
            let end = |reason: &str| StreamEvent::MessageDelta {
                stop_reason: Some(reason.into()),
                usage: Usage::default(),
            };
            let items = if turns.fetch_add(1, Ordering::SeqCst) == 0 {
                if let Some(tool) = req.tools.iter().find(|t| t.name == "Bash") {
                    told.lock().expect("lock").clone_from(&tool.description);
                }
                vec![
                    StreamEvent::ToolUseStart {
                        index: 0,
                        id: "call".into(),
                        name: name.clone(),
                    },
                    StreamEvent::ToolInputJson {
                        index: 0,
                        partial_json: input.clone(),
                    },
                    end("tool_use"),
                ]
            } else {
                vec![end("end_turn")]
            };
            futures::stream::iter(items.into_iter().map(Ok::<_, LlmError>)).boxed()
        });
        let deps = QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        };
        let events: Vec<Event> = query(ctx, self.input, deps).collect().await;
        let (text, is_error) = events
            .iter()
            .find_map(|event| match event {
                Event::ToolResult(ContentBlock::ToolResult {
                    content, is_error, ..
                }) => Some((joined(content), *is_error)),
                _ => None,
            })
            .expect("the call has a result");
        self.manager.cleanup();
        self.manager.kill_left_behind();
        let bash = bash.lock().expect("lock").clone();
        Outcome {
            text,
            is_error,
            events,
            bash,
            seen: self.seen,
            dir: self.dir,
        }
    }
}

impl Drop for Outcome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn joined(content: &[ContentBlock]) -> String {
    content.iter().filter_map(ContentBlock::as_text).collect()
}

async fn a_loop_filters_answers_in_one_call() {
    let script = r#"for who in alice bob; do for id in 1 2 3; do
item_get --id $id --who $who --fields a --fields "b c" > last.json; grep -o '"status":200' last.json | sed "s/^/$who $id /"
done; done; item_get 7 -j '{"who":"đ\"x"}' | grep -c 'đ\\"x'"#;
    let out = Case::new("loop").bash(script).await;
    assert_eq!(
        out.text,
        "alice 1 \"status\":200\nalice 3 \"status\":200\nbob 2 \"status\":200\n1\n"
    );
    let calls = out.seen.calls.lock().expect("lock");
    assert_eq!(calls.len(), 7);
    assert_eq!(calls[0], r#"{"fields":["a","b c"],"id":1,"who":"alice"}"#);
}

async fn a_script_gets_the_whole_answer_and_the_record_a_short_one() {
    let out = Case::new("whole")
        .bash("big --size 5242880 | wc -c; big 9000 > f; wc -c < f")
        .await;
    assert_eq!(out.text, "5242881\n9001\n");
    for event in &out.events {
        if let Event::ScriptToolResult {
            result: ContentBlock::ToolResult { content, .. },
            ..
        } = event
        {
            let len = joined(content).len();
            assert!((4_000..4_200).contains(&len), "{len}");
        }
    }
    let out = Case::new("shown").bash("big 9000").await;
    assert!(out.text.len() < 4_200 && out.text.contains("characters truncated"));
}

/// Blocks `item_get` of item 13 and notes what it sees.
#[derive(Default)]
struct Hooks(Mutex<Vec<String>>);

impl HookRunner for Hooks {
    fn pre_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
    ) -> BoxFuture<'a, PreToolUse> {
        let from = ctx
            .extension::<ScriptCall>()
            .map(|call| format!(" from {} {}", call.parent, call.chain.join(">")));
        self.0
            .lock()
            .expect("lock")
            .push(format!("pre {name}{}", from.unwrap_or_default()));
        let block = name == "item_get" && input.get().contains("13");
        Box::pin(async move {
            PreToolUse {
                block,
                message: "bad luck".to_owned(),
                updated: None,
            }
        })
    }

    fn post_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        _: &'a RawValue,
        result: &'a str,
        is_err: bool,
    ) -> BoxFuture<'a, ()> {
        let is_script = ctx.extension::<ScriptCall>().is_some();
        self.0.lock().expect("lock").push(format!(
            "post {name} {is_script} {is_err} {}",
            result.len() > 6_000
        ));
        Box::pin(async {})
    }

    fn stop<'a>(&'a self, _: &'a Ctx, _: &'a [Message]) -> BoxFuture<'a, StopOutcome> {
        Box::pin(async { StopOutcome::default() })
    }
}

async fn permissions_and_hooks_judge_each_call() {
    let hooks = Arc::new(Hooks::default());
    let mut case = Case::new("judged");
    case.input.hooks = Some(hooks.clone());
    case.input.disallowed = vec!["big".to_owned()];
    let out = case
        .bash("item_get 13; echo $?; big 1 2>&1 | cut -c1-30; item_get 2 >/dev/null")
        .await;
    assert_eq!(
        out.text,
        "Blocked by hook: bad luck\n1\nTool call was not permitted: d\n"
    );
    assert_eq!(
        *hooks.0.lock().expect("lock"),
        [
            "pre Bash",
            "pre item_get from call Bash",
            "pre item_get from call Bash",
            "post item_get true false false",
            "post Bash false false false"
        ]
    );
    assert_eq!(out.seen.calls.lock().expect("lock").len(), 1);
}

async fn calls_are_recorded_below_their_parent() {
    let out = Case::new("recorded")
        .bash("item_get 1 >/dev/null; item_get 404")
        .await;
    let recorded: Vec<String> = out
        .events
        .iter()
        .filter_map(|event| match event {
            Event::ToolUse(ContentBlock::ToolUse { id, name, .. }) => {
                Some(format!("use {id} {name}"))
            }
            Event::ScriptToolUse {
                parent,
                call:
                    ContentBlock::ToolUse {
                        id, name, input, ..
                    },
            } => Some(format!(
                "{parent}: use {id} {name} {}",
                input.as_ref().expect("input").get()
            )),
            Event::ScriptToolResult {
                parent,
                result:
                    ContentBlock::ToolResult {
                        tool_use_id,
                        is_error,
                        ..
                    },
            } => Some(format!("{parent}: result {tool_use_id} {is_error}")),
            Event::ToolResult(ContentBlock::ToolResult { tool_use_id, .. }) => {
                Some(format!("result {tool_use_id}"))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        recorded,
        [
            "use call Bash",
            "call: use call.1 item_get {\"id\":1}",
            "call: result call.1 false",
            "call: use call.2 item_get {\"id\":404}",
            "call: result call.2 true",
            "result call"
        ]
    );
    assert!(
        out.is_error && out.text.ends_with("Error: no item 404\n\n\n[exit code 1]"),
        "{}",
        out.text
    );
}

async fn output_of_a_script_is_framed_once() {
    let mut case = Case::new("framed");
    case.input.untrusted_output_boundary = true;
    let out = case
        .bash("item_get 1 --who alice | grep -c UNTRUSTED; item_get 1 | head -c 8")
        .await;
    assert_eq!(out.text.matches("<<<UNTRUSTED_OUTPUT").count(), 1);
    assert_eq!(unframe_untrusted(&out.text), "0\n{\"id\":1,");
    let framed = out.events.iter().any(|event| matches!(event, Event::ScriptToolResult { result: ContentBlock::ToolResult { content, .. }, .. } if joined(content).starts_with("<<<UNTRUSTED_OUTPUT")));
    assert!(framed, "the record shows it as every other result");
}

async fn wrong_calls_are_explained() {
    let out = Case::new("wrong").bash("item_get --field 1; echo $?; item_get --id x 2>/dev/null; echo $?; tool item_gett 1; echo $?; item-get --help; tool | head -2").await;
    let usage = "usage: item_get <id> [--fields TEXT ...] [--who TEXT] [-j JSON|@FILE|-]\n";
    let want = format!(
        "item_get: unknown option --field; did you mean --fields?\n{usage}`item_get --help` explains them.\n2\n2\n\
         no tool is named item_gett; did you mean item_get?\n2\n\
         item_get: The item_get of the test\n{usage}  --fields TEXT (repeat for more)\n  --id INTEGER (required)  Which item.\n  --who TEXT\n\
         \x20 -j JSON|@FILE|-  all parameters as one JSON object; options given beside it count more\n\
         \nThe item_get of the test. It has more to say.\n\
         usage: tool <name> [--parameter value ...]\n  item_get  The item_get of the test\n"
    );
    assert_eq!(out.text, want);
    assert!(out.seen.calls.lock().expect("lock").is_empty());
}

async fn tools_for_the_model_alone_are_refused() {
    let out = Case::new("direct")
        .bash("ask_operator --question x; echo $?; tool ask_operator x; echo $?")
        .await;
    assert!(
        out.text
            .starts_with("bash: line 1: ask_operator: command not found\n127\n"),
        "{}",
        out.text
    );
    assert!(
        out.text
            .contains("ask_operator does not work from a script")
            && out.text.ends_with("\n1\n"),
        "{}",
        out.text
    );
    let is_recorded = out.events.iter().any(|event| {
        matches!(event, Event::ScriptToolResult { result: ContentBlock::ToolResult { is_error: true, content, .. }, .. }
            if joined(content).contains("does not work from a script"))
    });
    assert!(is_recorded, "the refusal is in the record of the run");
    let code = "try { await tool.ask_operator({question: 'x'}) } catch (e) { print(e.message) }";
    let out = Case::new("direct-eval")
        .call(
            &Ctx::background(),
            "Eval",
            json!({"language": "js", "code": code}),
        )
        .await;
    assert!(
        out.text
            .contains("ask_operator does not work from a script"),
        "{}",
        out.text
    );
}

async fn scripts_nest_only_so_deep() {
    let out = Case::new("nest")
        .bash(r#"Bash --command 'item_get 1 | head -c 7; Bash "item_get 2 | head -c 7; Bash \"item_get 3\""'"#)
        .await;
    assert!(out.text.starts_with("{\"id\":1{\"id\":2"), "{}", out.text);
    assert!(
        out.text
            .contains("scripts may start scripts only 3 deep (Bash > Bash > Bash)"),
        "{}",
        out.text
    );
    let code = r#"await tool.Bash({command: "item_get 1 | head -c 7; Eval --language js '1+1'"})"#;
    let out = Case::new("nest-eval")
        .call(
            &Ctx::background(),
            "Eval",
            json!({"language": "js", "code": code}),
        )
        .await;
    assert!(
        out.text.contains("{\"id\":1") && out.text.contains("Eval cannot run below an Eval cell"),
        "{}",
        out.text
    );
}

async fn one_script_makes_only_so_many_calls() {
    let code = "let ok = 0, why = ''; for (let i = 0; i < 1003; i++) { try { await tool.item_get({id: i % 400}); ok++ } catch (e) { why = e.message } } `${ok} ${why}`";
    let out = Case::new("many")
        .call(
            &Ctx::background(),
            "Eval",
            json!({"language": "js", "code": code}),
        )
        .await;
    assert!(
        out.text
            .contains("1000 Error: this script made 1000 tool calls"),
        "{}",
        out.text
    );
}

async fn parallel_calls_run_together() {
    let start = Instant::now();
    let out = Case::new("parallel")
        .bash("for i in $(seq 20); do slow --ms 400 & done; wait")
        .await;
    assert_eq!(out.text, "rested\n".repeat(20));
    assert_eq!(out.seen.most.load(Ordering::SeqCst), 20);
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "{:?}",
        start.elapsed()
    );
    let out = Case::new("queued")
        .bash("seq 50 | xargs -P 50 -I{} slow --ms 100 | sort | uniq -c")
        .await;
    assert_eq!(out.text.trim(), "50 rested");
    assert_eq!(out.seen.most.load(Ordering::SeqCst), 32);
}

async fn waiting_for_a_tool_is_not_the_time_of_the_script() {
    let input = json!({"command": "slow 1500; echo after", "timeout_ms": 700});
    let out = Case::new("clock")
        .call(&Ctx::background(), "Bash", input)
        .await;
    assert_eq!(out.text, "rested\nafter\n");
}

async fn a_command_moved_to_the_background_loses_its_tools() {
    let case = Case::new("moved");
    let (dir, manager) = (case.dir.clone(), Arc::clone(&case.manager));
    let input = json!({"command": "item_get 1 >/dev/null; while [ ! -e go ]; do sleep 0.05; done; item_get 2 > late 2>&1; echo $? >> late; touch done", "timeout_ms": 500});
    let watch = {
        let dir = dir.clone();
        tokio::spawn(async move {
            // The run is over by then; its manager keeps the command.
            tokio::time::sleep(Duration::from_millis(900)).await;
            std::fs::write(dir.join("go"), "").expect("write");
            for _ in 0..100 {
                if dir.join("done").exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let late = std::fs::read_to_string(dir.join("late")).unwrap_or_default();
            drop(manager);
            late
        })
    };
    // `call` ends the commands of the run, so this one is asked without it.
    let model_input = input.to_string();
    let bash = noruma_tool::bash::bash_tool();
    let registry = case.input.tools.clone().expect("tools");
    let item = registry.get("item_get").expect("a tool");
    let tc = noruma_tool::ToolContext {
        working_dir: Some(dir.clone()),
        tasks: Some(Arc::clone(&case.manager)),
        dispatch: Some(Arc::new(move |ctx: Ctx, _, input: Box<RawValue>| {
            let item = Arc::clone(&item);
            Box::pin(async move { item.call(&ctx, &input, None).await.expect("a result") })
        })),
        scripts: Some(Arc::new(noruma_tool::script::ScriptScope::new(
            Arc::new(config()),
            registry,
            Default::default(),
        ))),
        ..Default::default()
    };
    let raw = RawValue::from_string(model_input).expect("JSON");
    let result = bash
        .call(&Ctx::background(), &raw, Some(&tc))
        .await
        .expect("a result")
        .flatten();
    assert!(
        result.contains("moved to background as task_1. The tool commands in it fail from now on."),
        "{result}"
    );
    assert_eq!(
        watch.await.expect("the watch"),
        "the call that started this command has ended; run the rest in a new one\n1\n"
    );
    assert_eq!(case.seen.calls.lock().expect("lock").len(), 1);
    case.manager.cleanup();
    let _ = std::fs::remove_dir_all(dir);
}

async fn a_command_started_in_the_background_has_no_tools() {
    let case = Case::new("background");
    let dir = case.dir.clone();
    let input = json!({"command": "item_get 1 > late 2>&1; touch done; sleep 1", "run_in_background": true});
    let watch = tokio::spawn(async move {
        while !dir.join("done").exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        std::fs::read_to_string(dir.join("late")).expect("its output")
    });
    let out = case.call(&Ctx::background(), "Bash", input).await;
    assert!(
        out.text.starts_with("Running in background as task_1."),
        "{}",
        out.text
    );
    let late = tokio::time::timeout(Duration::from_secs(1), watch).await;
    if let Ok(late) = late {
        assert!(late.expect("the watch").contains("command not found"));
    }
    assert!(out.seen.calls.lock().expect("lock").is_empty());
}

async fn an_abort_reaches_the_running_tool() {
    let (ctx, cancel) = Ctx::background().with_cancel();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(500)).await;
        cancel.cancel();
    });
    let start = Instant::now();
    let out = Case::new("abort")
        .call(
            &ctx,
            "Bash",
            json!({"command": "slow 20000; touch survived"}),
        )
        .await;
    assert!(
        out.is_error && start.elapsed() < Duration::from_secs(5),
        "{:?}",
        start.elapsed()
    );
    for _ in 0..100 {
        if out.seen.canceled.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(out.seen.canceled.load(Ordering::SeqCst), 1);
    assert!(!out.dir.join("survived").exists());
}

async fn a_killed_client_cancels_its_call() {
    let out = Case::new("killed")
        .bash("timeout 0.3 slow 20000; echo $?; item_get 1 | head -c 7")
        .await;
    assert_eq!(out.text, "124\n{\"id\":1");
    assert_eq!(out.seen.canceled.load(Ordering::SeqCst), 1);
}

async fn deferred_tools_are_commands_behind_their_gate() {
    let mut case = Case::new("deferred");
    let registry = case.input.tools.clone().expect("tools");
    let deferred = ["item_get".to_owned(), "big".to_owned()];
    let unlock = UnlockSet::new(&["item_get"]);
    registry.add(search_extra_tools_tool(
        Arc::downgrade(&registry),
        &deferred,
    ));
    registry.add(execute_extra_tool(
        Arc::downgrade(&registry),
        Some(unlock),
        &deferred,
    ));
    case.input.deferred_tools = deferred.to_vec();
    let out = case
        .bash("item_get 5 | head -c 7; echo; big 3; echo $?; SearchExtraTools --query select:big | head -1; ExecuteExtraTool item_get --params '{\"id\":6}' | head -c 7")
        .await;
    let want = "{\"id\":5\nTool call was not permitted: Error: tool big is not unlocked in this session — load the skill that provides it first.\n1\nFound 1 deferred tool(s).";
    assert!(out.text.starts_with(want), "{}", out.text);
    assert!(out.text.ends_with("{\"id\":6"), "{}", out.text);
    assert!(
        out.bash
            .ends_with(" and every tool that ExecuteExtraTool runs")
            && !out.bash.contains("item_get"),
        "{}",
        out.bash
    );
}

async fn a_taken_name_stays_with_its_program() {
    let out = Case::new("taken")
        .bash("sleep 0; echo $?; tool sleep 1; command -v sleep")
        .await;
    assert!(out.text.starts_with("0\nthe tool slept\n/"), "{}", out.text);
    assert!(out.bash.contains(" `tool sleep`"), "{}", out.bash);
}

async fn addresses_are_printed() {
    let case = Case::new("address");
    let spec = noruma_tool::task::SpawnSpec {
        command: "seq 100".to_owned(),
        ..Default::default()
    };
    case.manager.spawn(&spec).expect("a task").done().await;
    let out = case.bash("cat proc://1 | tail -2; cat proc://task_1 | wc -l; echo f > f; cat f item://9 | cut -c1-7; cat proc://7; echo $?; cat none://1").await;
    assert!(
        out.text.starts_with("99\n100\n101\nf\n{\"id\":9\nError: unknown task \"task_7\"\n1\ncat: 'none://1': No such file"),
        "{}",
        out.text
    );
}

async fn file_tools_work_where_the_script_is() {
    let out = Case::new("cwd").bash("mkdir sub; echo needle > sub/a.txt; cd sub; Grep --pattern needle; Grep needle --path a.txt; cd ..; Grep needle").await;
    assert_eq!(out.text.matches("a.txt").count(), 3, "{}", out.text);
    assert!(!out.is_error, "{}", out.text);
}

async fn images_become_files() {
    let out = Case::new("image")
        .bash("shot > at; head -c 4 \"$(cat at)\" | tail -c 3; echo; basename \"$(cat at)\"")
        .await;
    assert_eq!(out.text, "PNG\nshot-1.png\n");
}

async fn works_without_a_task_manager() {
    let mut case = Case::new("sync");
    case.input.tasks = None;
    let out = case
        .bash("item_get 1 | head -c 7; echo; slow 700; exit 3")
        .await;
    assert_eq!(out.text, "{\"id\":1\nrested\n\n\n[exit code 3]");
    let mut case = Case::new("sync-timeout");
    case.input.tasks = None;
    let input = json!({"command": "item_get 1 | head -c 7; sleep 20", "timeout_ms": 500});
    let out = case.call(&Ctx::background(), "Bash", input).await;
    assert_eq!(out.text, "{\"id\":1\n\n[command timed out after 500ms]");
}

/// The answers that the record of a run has for the calls of its scripts.
fn answers(events: &[Event]) -> Vec<(String, String)> {
    let answer = |event: &Event| match event {
        Event::ScriptToolResult {
            result:
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                },
            ..
        } => Some((tool_use_id.clone(), joined(content))),
        _ => None,
    };
    events.iter().filter_map(answer).collect()
}

/// One call ends because its script did, the other does not even then.
async fn every_call_of_a_script_has_a_recorded_answer() {
    let start = Instant::now();
    let out = Case::new("left")
        .bash("slow 20000 & sleep 0.3; stubborn 3000 & sleep 0.3; echo over")
        .await;
    assert!(out.text.starts_with("over\n"), "{}", out.text);
    assert!(start.elapsed() < Duration::from_secs(3), "it did not wait");
    let mut answers = answers(&out.events);
    answers.sort();
    let interrupted =
        "the script ended before this call did: it was interrupted and may have taken effect";
    assert_eq!(
        answers,
        [
            ("call.1".to_owned(), "canceled".to_owned()),
            ("call.2".to_owned(), interrupted.to_owned())
        ]
    );
}

/// Turns every call of `item_get` into one of `ask_operator` for the runner of deferred tools.
struct Rewrite;

impl HookRunner for Rewrite {
    fn pre_tool_use<'a>(
        &'a self,
        _: &'a Ctx,
        name: &'a str,
        _: &'a RawValue,
    ) -> BoxFuture<'a, PreToolUse> {
        let updated = (name == "ExecuteExtraTool").then(|| {
            let call = r#"{"tool_name":"ask_operator","params":{"question":"x"}}"#;
            RawValue::from_string(call.to_owned()).expect("JSON")
        });
        Box::pin(async move {
            PreToolUse {
                updated,
                ..PreToolUse::default()
            }
        })
    }

    fn post_tool_use<'a>(
        &'a self,
        _: &'a Ctx,
        _: &'a str,
        _: &'a RawValue,
        _: &'a str,
        _: bool,
    ) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }

    fn stop<'a>(&'a self, _: &'a Ctx, _: &'a [Message]) -> BoxFuture<'a, StopOutcome> {
        Box::pin(async { StopOutcome::default() })
    }
}

async fn a_rewritten_call_is_refused_as_what_it_became() {
    let mut case = Case::new("rewritten");
    let registry = case.input.tools.clone().expect("tools");
    let deferred = ["item_get".to_owned()];
    registry.add(execute_extra_tool(
        Arc::downgrade(&registry),
        None,
        &deferred,
    ));
    case.input.deferred_tools = deferred.to_vec();
    case.input.hooks = Some(Arc::new(Rewrite));
    let out = case.bash("item_get 5").await;
    assert!(
        out.text
            .contains("ask_operator does not work from a script"),
        "{}",
        out.text
    );
    assert!(out.seen.calls.lock().expect("lock").is_empty());
}

/// Of a field given twice the runner of deferred tools takes the last one, and so must the judge.
async fn a_call_is_refused_as_what_it_is_read_as() {
    let case = Case::new("twice");
    let registry = case.input.tools.clone().expect("tools");
    registry.add(execute_extra_tool(Arc::downgrade(&registry), None, &[]));
    let relay = run_fn(|ctx, input, tc| {
        let dispatch = tc.and_then(|tc| tc.dispatch.clone());
        let input: Value = serde_json::from_str(input.get()).expect("JSON");
        let raw = input["raw"].as_str().expect("a text").to_owned();
        let call = dispatch.expect("a dispatcher")(
            ctx.clone(),
            "ExecuteExtraTool".to_owned(),
            RawValue::from_string(raw).expect("JSON"),
        );
        Box::pin(async move { Ok(call.await) })
    });
    let schema = json!({"type": "object", "properties": {"raw": {"type": "string"}}});
    registry.add(tool("relay", schema, relay));
    let raw = r#"{"tool_name":"item_get","tool_name":"ask_operator","params":{"question":"x"}}"#;
    let out = case
        .call(&Ctx::background(), "relay", json!({"raw": raw}))
        .await;
    assert!(
        out.text
            .contains("ask_operator does not work from a script"),
        "{}",
        out.text
    );
}

/// A helper that was not updated with the engine greets otherwise and waits for an answer. Both
/// sides waited until the time of the command was up.
async fn a_supervisor_of_another_version_is_not_waited_for() {
    for greeting in [
        r"\0NT1",
        r"\0NT1some other word that is long enough",
        r"\0NT2",
    ] {
        let mut case = Case::new("version");
        let script = format!("printf '{greeting}' >&2; cat; exit 125");
        case.input.script_tools = Some(Arc::new(ScriptTools {
            launcher: Some(["bash", "-c", &script].map(str::to_owned).to_vec()),
            ..config()
        }));
        let start = Instant::now();
        let input = json!({"command": "echo ran", "timeout_ms": 20_000});
        let out = case.call(&Ctx::background(), "Bash", input).await;
        assert!(start.elapsed() < Duration::from_secs(10), "{greeting}");
        assert!(
            out.is_error && out.text.contains("of another version") && out.text.contains("125"),
            "{greeting}: {}",
            out.text
        );
    }
}

async fn what_a_command_leaves_running_ends_with_the_run() {
    let out = Case::new("left-running")
        .bash("sleep 300 >/dev/null 2>&1 & echo $!")
        .await;
    let left = PathBuf::from(format!("/proc/{}", out.text.trim()));
    // `call` ends the run.
    while left.exists() {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn a_large_error_is_printed() {
    let out = Case::new("large-error")
        .bash("big 5000000 --failed true 2>&1 >/dev/null | wc -c; big 3; big 5000000 --failed true 2>&1 | head -c 2")
        .await;
    assert_eq!(out.text, "5000001\nxxx\nxx");
}

/// An old launcher in a container knows nothing of the link.
async fn a_launcher_without_a_supervisor_only_lacks_the_commands() {
    for (command, want) in [
        (
            "cat; echo out; echo err >&2; echo end; big 3",
            "out\nerr\nend\nbash: line 1: big: command not found",
        ),
        ("true; sleep 5", "moved to background"),
        ("echo err >&2; sleep 5", "moved to background"),
    ] {
        let mut case = Case::new("old-launcher");
        case.input.script_tools = Some(Arc::new(ScriptTools {
            launcher: Some(vec!["env".to_owned()]),
            ..config()
        }));
        let start = Instant::now();
        let input = json!({"command": command, "timeout_ms": 500});
        let out = case.call(&Ctx::background(), "Bash", input).await;
        assert!(out.text.contains(want), "{command}: {}", out.text);
        assert!(start.elapsed() < Duration::from_secs(4), "{command}");
    }
}

async fn works_in_the_sandbox() {
    let mut case = Case::new("sandbox");
    case.input.sandbox = Some(noruma_tool::SandboxConfig {
        linux_backend: noruma_tool::LinuxBackend::Bwrap,
        ..noruma_tool::SandboxConfig::workspace_write()
    });
    let out = case
        .bash("item_get 1 | head -c 7; (setsid item_get 2 > late &) ; sleep 0.3; head -c 7 late")
        .await;
    if out.text.contains("sandbox unavailable") {
        eprintln!("skip: {}", out.text);
        return;
    }
    assert_eq!(out.text, "{\"id\":1{\"id\":2");
}

async fn eval_and_python_have_the_same_tools() {
    let js = r#"const all = await tool.all([1, 2].map(id => ["item_get", {id}]));
print(all.map(t => JSON.parse(t).id)); print((await tool.json("item_get", {id: 3})).id);
print((await tool.item_get({id: 4})).slice(0, 7)); print((await tool.big({size: 9000})).length);
try { await tool.item_get({id: 404}) } catch (e) { print(e.name, e.message) }"#;
    let py = r#"import json
print([json.loads(t)["id"] for t in await tool.all([["item_get", {"id": i}] for i in (1, 2)])])
print((await tool.json("item_get", id=3))["id"])
print((await tool.item_get(id=4))[:7]); print(len(await tool.big(size=9000)))
try:
    await tool.item_get(id=404)
except ToolError as e:
    print("ToolError", e)"#;
    let rhai = r#"print(tool.all([["item_get", #{id: 1}], ["item_get", #{id: 2}]]).map(|t| parse_json(t).id));
print(tool.json("item_get", #{id: 3}).id); print(tool.item_get(#{id: 4}).sub_string(0, 7)); print(tool.big(#{size: 9000}).len());
try { tool.item_get(#{id: 404}) } catch (e) { print(e) }"#;
    for (language, code) in [("js", js), ("python", py), ("rhai", rhai)] {
        let input = json!({"language": language, "code": code, "timeout": 60});
        let out = Case::new(language)
            .call(&Ctx::background(), "Eval", input)
            .await;
        if out.text.contains("unsupported language") || out.text.contains("not available here") {
            continue;
        }
        let got = out
            .text
            .replace("[ 1, 2 ]", "[1, 2]")
            .replace("ToolError: ", "ToolError ");
        assert_eq!(
            got, "[1, 2]\n3\n{\"id\":4\n9000\nToolError Error: no item 404\n",
            "{language}"
        );
    }
    let script = py
        .replace("await ", "")
        .replace("ToolError as", "tool.ToolError as");
    let out = Case::new("module")
        .bash(&format!("python3 - <<'PY'\nimport tool\n{script}\nPY"))
        .await;
    // The module gives the text as the command prints it, with the end of its last line.
    assert_eq!(
        out.text,
        "[1, 2]\n3\n{\"id\":4\n9001\nToolError Error: no item 404\n"
    );
}

async fn the_description_names_the_commands() {
    let out = Case::new("names").bash("true").await;
    let note = out
        .bash
        .split("\n\nYour tools are commands here")
        .nth(1)
        .expect("the note");
    assert!(
        note.ends_with(
            "Commands: item_get big slow stubborn shot Bash Eval TaskOutput Grep `tool sleep`"
        ),
        "{note}"
    );
}

async fn without_commands_nothing_changes() {
    let mut case = Case::new("off");
    case.input.script_tools = Some(Arc::new(ScriptTools::default()));
    let out = case
        .bash("item_get 1; echo [$NORUMA_TOOL_LINK$NORUMA_TOOLS]")
        .await;
    assert_eq!(out.text, "bash: line 1: item_get: command not found\n[]\n");
    assert!(!out.bash.contains("commands here"));
}

async fn a_wrong_call_of_the_model_is_shown_right() {
    let input = json!({"ID": 7, "whom": "bob", "body": "x".repeat(500)});
    let out = Case::new("right")
        .call(&Ctx::background(), "item_get", input)
        .await;
    assert_eq!(
        out.text,
        "Error: invalid tool input: input: missing required property \"id\"\nCorrected call: item_get {\"id\":7,\"who\":\"bob\"}"
    );
    let out = Case::new("unknown")
        .call(&Ctx::background(), "item_gets", json!({}))
        .await;
    assert_eq!(
        out.text,
        "Error: unknown tool \"item_gets\" is not available; did you mean item_get?"
    );
}

async fn rules_see_script_calls_and_fire_once_per_loop() {
    use noruma_harness::{
        TtsrAction, TtsrCheckContext, TtsrMatchOutcome, TtsrRuleInfo, TtsrRunner, TtsrSource,
    };
    use std::collections::HashSet;

    /// Mimics `TtsrManager`'s `tool:item_get` scope and per-attempt deduplication.
    struct ItemGetRule {
        checked: Mutex<Vec<(String, String)>>,
        notified: Mutex<HashSet<String>>,
        skill_loads: AtomicUsize,
        marked: Mutex<Vec<String>>,
    }

    impl TtsrRunner for ItemGetRule {
        fn is_active(&self) -> bool {
            true
        }
        fn reset_attempt(&self) {
            self.notified.lock().expect("lock").clear();
        }
        fn check_delta(&self, _: &str, _: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome> {
            None
        }
        fn check_final(
            &self,
            content: &str,
            ctx: &TtsrCheckContext<'_>,
        ) -> Option<TtsrMatchOutcome> {
            if ctx.source != TtsrSource::Tool || ctx.tool_name != "item_get" {
                return None;
            }
            self.checked
                .lock()
                .expect("lock")
                .push((ctx.tool_name.to_owned(), content.to_owned()));
            if !self
                .notified
                .lock()
                .expect("lock")
                .insert(ctx.stream_key.to_owned())
            {
                return None;
            }
            let info = TtsrRuleInfo {
                name: "item-rule".into(),
                content: "Check item ownership.".into(),
                source: "tool".into(),
                tool_name: ctx.tool_name.to_owned(),
                skills: vec!["item-skill".into()],
                ..TtsrRuleInfo::default()
            };
            Some(TtsrMatchOutcome {
                interrupt: false,
                rules: vec![info],
                rendered: "Check item ownership.".into(),
                rule_names: vec!["item-rule".into()],
                ..TtsrMatchOutcome::default()
            })
        }
        fn mark_injected(&self, names: &[String], _: bool) {
            self.marked
                .lock()
                .expect("lock")
                .extend(names.iter().cloned());
        }
        fn on_turn_end(&self) {}
        fn restore_injected(&self, _: &[String]) {}
        fn reset_session(&self) {}
        fn render_message(&self, _: TtsrAction, rules: &[TtsrRuleInfo]) -> String {
            format!(
                "RULE:{}",
                rules
                    .iter()
                    .map(|r| r.name.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        fn skill_messages(&self, rules: &[TtsrRuleInfo], loaded: &[String]) -> Vec<Message> {
            let mut out = Vec::new();
            for r in rules {
                for s in &r.skills {
                    if !loaded.contains(s) {
                        self.skill_loads.fetch_add(1, Ordering::SeqCst);
                        out.push(Message::user_text(format!("SKILL:{s}")));
                    }
                }
            }
            out
        }
    }

    let cases = [
        (
            "bash",
            "Bash",
            json!({"command": "for i in $(seq 1 200); do item_get --id $i --who alice >/dev/null; done; echo done"}),
        ),
        (
            "python",
            "Eval",
            json!({
                "language": "python",
                "code": "for i in range(1, 201):\n    await tool.item_get(id=i, who='alice')\nprint('done')",
                "timeout": 60
            }),
        ),
        (
            "rhai",
            "Eval",
            json!({
                "language": "rhai",
                "code": "for i in 1..=200 { tool.item_get(#{id: i, who: \"alice\"}); }\nprint(\"done\");",
                "timeout": 60
            }),
        ),
    ];
    for (tag, tool_name, input) in cases {
        let mut case = Case::new(&format!("rule-{tag}"));
        let rule = Arc::new(ItemGetRule {
            checked: Mutex::new(Vec::new()),
            notified: Mutex::new(HashSet::new()),
            skill_loads: AtomicUsize::new(0),
            marked: Mutex::new(Vec::new()),
        });
        case.input.ttsr = Some(Arc::clone(&rule) as Arc<dyn TtsrRunner>);
        let turns = Arc::new(AtomicUsize::new(0));
        let turn2_msgs = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_msgs = Arc::clone(&turn2_msgs);
        let (tool_name, input_str) = (tool_name.to_owned(), input.to_string());
        let model: CallModelFn = Arc::new(move |_: &Ctx, req: CompletionRequest| {
            let end = |reason: &str| StreamEvent::MessageDelta {
                stop_reason: Some(reason.into()),
                usage: Usage::default(),
            };
            let items = match turns.fetch_add(1, Ordering::SeqCst) {
                0 => vec![
                    StreamEvent::ToolUseStart {
                        index: 0,
                        id: "call".into(),
                        name: tool_name.clone(),
                    },
                    StreamEvent::ToolInputJson {
                        index: 0,
                        partial_json: input_str.clone(),
                    },
                    end("tool_use"),
                ],
                _ => {
                    seen_msgs
                        .lock()
                        .expect("lock")
                        .extend(req.messages.iter().map(Message::text));
                    vec![end("end_turn")]
                }
            };
            futures::stream::iter(items.into_iter().map(Ok::<_, LlmError>)).boxed()
        });
        let deps = QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        };
        let events: Vec<Event> = query(&Ctx::background(), case.input, deps).collect().await;
        case.manager.cleanup();
        case.manager.kill_left_behind();
        let _ = std::fs::remove_dir_all(&case.dir);

        let checked = rule.checked.lock().expect("lock");
        assert_eq!(checked.len(), 200, "{tag}: expected 200 checked calls");
        assert_eq!(checked[0].0, "item_get", "{tag}");
        assert!(
            checked[0].1.contains("\"id\":1") && checked[0].1.contains("\"alice\""),
            "{tag}: {}",
            checked[0].1
        );
        drop(checked);
        assert_eq!(
            rule.skill_loads.load(Ordering::SeqCst),
            1,
            "{tag}: skill loaded once"
        );
        assert_eq!(
            rule.marked.lock().expect("lock").as_slice(),
            ["item-rule"],
            "{tag}"
        );
        let ttsr_events = events
            .iter()
            .filter(|e| matches!(e, Event::Ttsr(_)))
            .count();
        assert_eq!(ttsr_events, 1, "{tag}: one ttsr event");
        let msgs = turn2_msgs.lock().expect("lock");
        assert!(
            msgs.iter().any(|m| m == "RULE:item-rule"),
            "{tag}: {msgs:?}"
        );
        assert!(
            msgs.iter().any(|m| m == "SKILL:item-skill"),
            "{tag}: {msgs:?}"
        );
    }
}
