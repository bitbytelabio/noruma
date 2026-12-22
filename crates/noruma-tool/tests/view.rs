//! One view of the file system for the shell and for the tools that run in the host process: a
//! hidden tree, a part of it shown again, and a part of that writable.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_llm::context::{BoxFuture, BoxStream, Ctx};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{CompletionRequest, Message, StreamEvent};
use noruma_tool::ast::{ast_edit_tool, ast_grep_tool};
use noruma_tool::bash::bash_tool;
use noruma_tool::edit::{EditEnv, EditMode, EditSettings, edit_tools};
use noruma_tool::eval::{EvalOptions, eval_tool};
use noruma_tool::files::{read_tool, write_tool};
use noruma_tool::find::{FindOptions, find_tool};
use noruma_tool::sandbox::{LinuxBackend, PathRule, SandboxConfig};
use noruma_tool::search::{glob_tool, grep_tool};
use noruma_tool::tool::{Tool, ToolContext};
use serde_json::json;
use serde_json::value::RawValue;

const SECRET: &str = "exam_secret_42";

/// `<base>/work` is the working directory, `<base>/data` is hidden but for `data/lab`, where
/// `data/lab/out` is writable. It lies in the home directory, since temp directories are writable
/// in every sandbox.
struct Tree {
    base: PathBuf,
}

impl Tree {
    fn new(tag: &str) -> Self {
        let home = dirs::home_dir().expect("home directory");
        let base = home.join(format!(".noruma-view-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        for dir in ["work", "data/value", "data/lab/out"] {
            fs::create_dir_all(base.join(dir)).expect("fixture directory");
        }
        for file in ["data/exam.py", "data/value/exam.py"] {
            fs::write(base.join(file), format!("{SECRET} = 1\n")).expect("fixture file");
        }
        fs::write(base.join("data/lab/open.py"), "shown_value = 7\n").expect("fixture file");
        fs::write(base.join("work/own.py"), "own_value = 1\n").expect("fixture file");
        let base = fs::canonicalize(base).expect("real path");
        Self { base }
    }

    fn at(&self, rel: &str) -> String {
        self.base.join(rel).to_string_lossy().into_owned()
    }

    fn context(&self, backend: LinuxBackend) -> ToolContext {
        ToolContext {
            working_dir: Some(self.base.join("work")),
            sandbox: Some(SandboxConfig {
                deny_read_paths: vec![self.base.join("data")],
                path_rules: vec![
                    PathRule::read(self.base.join("data/lab")),
                    PathRule::write(self.base.join("data/lab/out")),
                ],
                linux_backend: backend,
                ..SandboxConfig::workspace_write()
            }),
            ..ToolContext::default()
        }
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.base);
    }
}

async fn call(tool: &Tool, tc: &ToolContext, input: serde_json::Value) -> (bool, String) {
    let raw = RawValue::from_string(input.to_string()).expect("valid JSON");
    match tool.call(&Ctx::background(), &raw, Some(tc)).await {
        Ok(res) => (res.is_error, res.flatten()),
        Err(e) => (true, e.to_string()),
    }
}

async fn bash(tc: &ToolContext, command: &str) -> (bool, String) {
    call(&bash_tool(), tc, json!({ "command": command })).await
}

fn env(mode: EditMode) -> Arc<EditEnv> {
    let settings = EditSettings {
        mode,
        model_variants: Default::default(),
        ..EditSettings::default()
    };
    EditEnv::new(settings, None)
}

fn assert_no_secret(what: &str, out: &str) {
    assert!(!out.contains(SECRET), "{what} showed the content: {out}");
}

/// The shell's side of the view under one backend. Returns early when the host lacks it.
async fn shell_view(tag: &str, backend: LinuxBackend) {
    let tree = Tree::new(tag);
    let tc = tree.context(backend);
    let (failed, out) = bash(&tc, "echo ready").await;
    if failed && out.contains("sandbox unavailable") {
        let required = std::env::var("NORUMA_REQUIRE_OS_SANDBOX").is_ok_and(|v| v == "1");
        assert!(!required, "[{tag}] backend required but unavailable: {out}");
        return;
    }

    let exam = tree.at("data/exam.py");
    for command in [
        format!("cat '{exam}'"),
        format!("python3 -c \"print(open('{exam}').read())\""),
        format!("ln -s '{exam}' soft; cat soft"),
        format!("ln '{exam}' hard; cat hard"),
        format!("ln -s '{}' tree; cat tree/value/exam.py", tree.at("data")),
        format!("cd '{}' && cat ../exam.py", tree.at("data/lab")),
        format!("grep -r {SECRET} '{}'", tree.base.display()),
    ] {
        let (_, out) = bash(&tc, &command).await;
        // The commands name the constant only in the grep pattern, never in their output.
        assert_no_secret(&format!("[{tag}] {command}"), &out);
    }
    assert!(
        !tree.base.join("work/hard").exists(),
        "[{tag}] hard link made"
    );
    let (_, names) = bash(&tc, &format!("ls -R '{}' 2>/dev/null", tree.at("data"))).await;
    assert!(!names.contains("exam.py"), "[{tag}] names shown: {names}");

    let open = tree.at("data/lab/open.py");
    let (failed, out) = bash(&tc, &format!("cat '{open}'")).await;
    assert!(!failed && out.contains("shown_value"), "[{tag}] {out}");
    let written = tree.at("data/lab/out/result.txt");
    let (failed, out) = bash(&tc, &format!("echo made > '{written}'")).await;
    assert!(!failed, "[{tag}] the writable part refuses a write: {out}");
    assert_eq!(fs::read_to_string(&written).expect("written"), "made\n");
    bash(&tc, &format!("echo broken > '{open}'")).await;
    bash(&tc, &format!("echo broken > '{exam}'")).await;
    assert!(fs::read_to_string(&open).expect("open").contains("shown"));
    assert!(fs::read_to_string(&exam).expect("exam").contains(SECRET));

    fs::create_dir(tree.base.join("data/later")).expect("later");
    fs::write(tree.base.join("data/later/new.py"), SECRET).expect("later");
    let (_, out) = bash(&tc, &format!("cat '{}'", tree.at("data/later/new.py"))).await;
    assert_no_secret(&format!("[{tag}] a directory made later"), &out);
}

/// Whether the host has a working `bwrap`, which some guarantees need.
#[cfg(target_os = "linux")]
async fn has_bwrap(tree: &Tree) -> bool {
    let (failed, out) = bash(&tree.context(LinuxBackend::Bwrap), "echo ready").await;
    let missing = failed && out.contains("sandbox unavailable");
    let required = std::env::var("NORUMA_REQUIRE_OS_SANDBOX").is_ok_and(|v| v == "1");
    assert!(!(missing && required), "bwrap required: {out}");
    !missing
}

/// What is hidden or read-only stays so for the next command when this one moves the directories
/// around it.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn moving_the_directories_around_a_rule_does_not_lift_it() {
    for backend in [LinuxBackend::Bwrap, LinuxBackend::Landlock] {
        let tree = Tree::new(&format!("move-{backend:?}"));
        if backend == LinuxBackend::Bwrap && !has_bwrap(&tree).await {
            continue;
        }
        fs::create_dir_all(tree.base.join("work/a/b/secret")).expect("fixture");
        fs::create_dir_all(tree.base.join("work/a/out/fixed")).expect("fixture");
        fs::write(tree.base.join("work/a/b/secret/exam.py"), SECRET).expect("fixture");
        fs::write(tree.base.join("work/a/out/fixed/own.py"), "kept").expect("fixture");
        let mut tc = tree.context(backend);
        let rules = &mut tc.sandbox.as_mut().expect("sandbox").path_rules;
        rules.extend([
            PathRule::hidden(tree.base.join("work/a/b/secret")),
            PathRule::write(tree.base.join("work/a/out")),
            PathRule::read(tree.base.join("work/a/out/fixed")),
        ]);
        for dir in ["a/b/secret", "a/b", "a/out/fixed", "a/out", "a"] {
            bash(&tc, &format!("mv {dir} moved")).await;
            let look = "grep -rs exam_ .; find . -name own.py | xargs sh -c 'echo x > $0'";
            let (_, out) = bash(&tc, look).await;
            assert_no_secret(&format!("[{backend:?}] after moving {dir}"), &out);
        }
        let fixed = fs::read_to_string(tree.base.join("work/a/out/fixed/own.py"));
        assert_eq!(fixed.expect("still there"), "kept", "[{backend:?}]");
        // Landlock cannot take a right back below, so it grants none on these directories.
        if backend == LinuxBackend::Bwrap {
            let (failed, out) = bash(&tc, "echo x > a/b/new && mv a/b/new a/newer").await;
            assert!(!failed, "the rest stays writable: {out}");
        }
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn private_processes_end_with_their_command_and_see_no_others() {
    let tree = Tree::new("processes");
    if !has_bwrap(&tree).await {
        return;
    }
    let mut tc = tree.context(LinuxBackend::Bwrap);
    tc.sandbox.as_mut().expect("sandbox").private_processes = true;
    let late = "setsid nohup sh -c 'sleep 1; echo late > late.txt' >/dev/null 2>&1 & echo started";
    let (failed, out) = bash(&tc, late).await;
    assert!(!failed && out.contains("started"), "{out}");
    let me = std::process::id();
    let (_, out) = bash(
        &tc,
        &format!("test -e /proc/{me}/cmdline || echo alone; echo /proc/[0-9]* | wc -w"),
    )
    .await;
    let seen: Vec<&str> = out.split_whitespace().collect();
    assert_eq!(seen.first(), Some(&"alone"), "{out}");
    let count = seen.get(1).and_then(|n| n.parse::<usize>().ok());
    assert!(
        count.is_some_and(|n| n < 10),
        "processes of the host: {out}"
    );
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    assert!(!tree.base.join("work/late.txt").exists(), "it went on");

    tc.sandbox.as_mut().expect("sandbox").linux_backend = LinuxBackend::Landlock;
    let (failed, out) = bash(&tc, "echo ran").await;
    assert!(
        failed && out.contains("private_processes requires bwrap"),
        "{out}"
    );
}

#[tokio::test]
async fn the_shell_keeps_to_the_view() {
    shell_view("auto", LinuxBackend::Auto).await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn the_shell_keeps_to_the_view_under_landlock() {
    shell_view("landlock", LinuxBackend::Landlock).await;
}

#[tokio::test]
async fn tools_in_the_host_process_keep_to_the_same_view() {
    let tree = Tree::new("tools");
    let tc = tree.context(LinuxBackend::Auto);
    std::os::unix::fs::symlink(tree.at("data"), tree.base.join("work/way")).expect("link");
    std::os::unix::fs::symlink(tree.at("data/exam.py"), tree.base.join("work/soft.py"))
        .expect("link");
    fs::create_dir(tree.base.join("data/later")).expect("later");
    fs::write(tree.base.join("data/later/exam.py"), SECRET).expect("later");
    let hidden = [
        tree.at("data/exam.py"),
        tree.at("data/later/exam.py"),
        tree.at("work/../data/exam.py"),
        "../data/exam.py".to_owned(),
        "way/value/exam.py".to_owned(),
        "soft.py".to_owned(),
    ];

    let read = read_tool(&env(EditMode::Replace));
    let grep = grep_tool(&env(EditMode::Replace));
    for path in &hidden {
        let (failed, out) = call(&read, &tc, json!({ "file_path": path })).await;
        assert!(failed, "Read {path}: {out}");
        assert_no_secret("Read", &out);
        let input = json!({ "pattern": "exam_.*", "path": path, "output_mode": "content" });
        assert_no_secret("Grep", &call(&grep, &tc, input).await.1);
        let input = json!({ "pat": "$A = $B", "path": path });
        assert_no_secret("AstGrep", &call(&ast_grep_tool(), &tc, input).await.1);
    }
    let (failed, out) = call(&read, &tc, json!({ "file_path": tree.at("data") })).await;
    assert!(
        !failed && out.trim() == "lab/",
        "only the way to the shown part: {out}"
    );

    // Searches over the whole tree meet the shown part and nothing of the rest, not even a name.
    let whole = tree.base.to_string_lossy().into_owned();
    let input = json!({ "pattern": "**/*.py", "path": whole, "gitignore": false });
    let (_, names) = call(&glob_tool(), &tc, input).await;
    assert!(
        names.contains("open.py") && names.contains("own.py"),
        "{names}"
    );
    assert!(!names.contains("exam.py"), "{names}");
    let input = json!({ "pattern": "_value|exam_", "path": whole, "output_mode": "content" });
    let (_, found) = call(&grep, &tc, input).await;
    assert!(found.contains("shown_value"), "{found}");
    assert_no_secret("Grep", &found);
    let input = json!({ "pat": "$A = $B", "path": whole });
    let (_, found) = call(&ast_grep_tool(), &tc, input).await;
    assert!(found.contains("shown_value"), "{found}");
    assert_no_secret("AstGrep", &found);

    let (failed, out) = call(
        &read,
        &tc,
        json!({ "file_path": tree.at("data/lab/open.py") }),
    )
    .await;
    assert!(!failed && out.contains("shown_value"), "{out}");
    let (failed, out) = call(&read, &tc, json!({ "file_path": "/proc/self/environ" })).await;
    assert!(failed, "this process's environment: {out}");
}

#[tokio::test]
async fn edit_tools_write_only_where_the_view_allows() {
    let tree = Tree::new("edits");
    let tc = tree.context(LinuxBackend::Auto);
    std::os::unix::fs::symlink(tree.at("data/exam.py"), tree.base.join("work/soft.py"))
        .expect("link");
    std::os::unix::fs::symlink(tree.at("data/new.py"), tree.base.join("work/dangling.py"))
        .expect("link");
    let exam = tree.at("data/exam.py");
    let open = tree.at("data/lab/open.py");
    let before = |rel: &str| fs::read_to_string(tree.base.join(rel)).expect("fixture");
    let (exam_before, open_before) = (before("data/exam.py"), before("data/lab/open.py"));

    let write = write_tool(&env(EditMode::Replace));
    for path in [
        &exam,
        &open,
        &tree.at("data/new.py"),
        "soft.py",
        "dangling.py",
    ] {
        let input = json!({ "file_path": path, "content": "overwritten" });
        let (failed, out) = call(&write, &tc, input).await;
        assert!(failed, "Write {path}: {out}");
    }
    assert!(!tree.base.join("data/new.py").exists());

    for tool in edit_tools(&env(EditMode::Replace)) {
        for (path, old) in [
            (exam.as_str(), SECRET),
            ("soft.py", SECRET),
            (&open, "shown"),
        ] {
            let input = json!({
                "file_path": path, "old_string": old, "new_string": "x",
                "edits": [{ "old_string": old, "new_string": "x" }],
            });
            let (failed, out) = call(&tool, &tc, input).await;
            assert!(failed, "{} {path}: {out}", tool.name());
        }
    }
    let rewrite = ast_edit_tool(&env(EditMode::Replace));
    for path in [&exam, &open, "soft.py"] {
        let input = json!({ "ops": [{ "pat": "$A = $B", "out": "x = 0" }], "paths": [path] });
        let (failed, out) = call(&rewrite, &tc, input).await;
        assert!(failed, "AstEdit {path}: {out}");
        assert_no_secret("AstEdit", &out);
    }
    for tool in edit_tools(&env(EditMode::ApplyPatch)) {
        for patch in [
            format!("*** Update File: soft.py\n-{SECRET} = 1\n+x"),
            "*** Delete File: soft.py".to_owned(),
            "*** Update File: own.py\n*** Move to: ../data/lab/own.py\n-own_value = 1\n+x"
                .to_owned(),
            "*** Add File: ../data/new.py\n+x".to_owned(),
        ] {
            let input = json!({ "input": format!("*** Begin Patch\n{patch}\n*** End Patch") });
            let (failed, out) = call(&tool, &tc, input).await;
            assert!(failed, "apply_patch {patch}: {out}");
        }
    }
    for tool in edit_tools(&env(EditMode::Hashline)) {
        for path in [exam.as_str(), "soft.py", open.as_str()] {
            let input = json!({ "input": format!("[{path}#0000]\nPUT 1-1:\n+x") });
            let (failed, out) = call(&tool, &tc, input).await;
            assert!(failed, "{} {path}: {out}", tool.name());
            assert_no_secret("Edit", &out);
        }
    }
    assert_eq!(before("data/exam.py"), exam_before);
    assert_eq!(before("data/lab/open.py"), open_before);

    let made = tree.at("data/lab/out/deep/made.txt");
    let input = json!({ "file_path": made, "content": "fine" });
    let (failed, out) = call(&write, &tc, input).await;
    assert!(!failed, "{out}");
    assert_eq!(fs::read_to_string(made).expect("made"), "fine");
}

/// Records what it is asked, and answers nothing useful.
struct Listener(Mutex<String>);

impl Provider for Listener {
    fn stream(&self, _: &Ctx, _: CompletionRequest) -> BoxStream<StreamEvent> {
        futures::stream::empty().boxed()
    }

    fn complete<'a>(
        &'a self,
        _: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
        let asked = serde_json::to_string(&req.messages).unwrap_or_default();
        self.0.lock().expect("listener").push_str(&asked);
        Box::pin(async {
            Ok(Completion {
                message: Message::assistant_text("[]"),
                stop_reason: "end_turn".into(),
                usage: Default::default(),
            })
        })
    }
}

#[tokio::test]
async fn find_sends_nothing_hidden_to_its_judge() {
    let tree = Tree::new("find");
    let tc = tree.context(LinuxBackend::Auto);
    let judge = Arc::new(Listener(Mutex::default()));
    let find = find_tool(
        Arc::clone(&judge) as Arc<dyn Provider>,
        FindOptions::default(),
    );
    let shown = Path::new(&tree.at("data")).to_string_lossy().into_owned();
    for path in [shown, tree.at("data/exam.py"), tree.at("data/value")] {
        let input = json!({ "query": "where is the exam value shown", "path": path });
        let (_, out) = call(&find, &tc, input).await;
        assert_no_secret("Find", &out);
    }
    let asked = judge.0.lock().expect("listener").clone();
    assert!(
        asked.contains("shown_value"),
        "the shown file is judged: {asked}"
    );
    assert_no_secret("Find's judge", &asked);
    assert!(!asked.contains("exam.py"), "{asked}");
}

#[tokio::test]
async fn eval_refuses_a_sandbox_it_cannot_enter() {
    let tree = Tree::new("eval");
    let tc = tree.context(LinuxBackend::Auto);
    let eval = eval_tool(EvalOptions::default());
    for language in ["python", "js", "rhai"] {
        let input = json!({ "language": language, "code": "1" });
        let (failed, out) = call(&eval, &tc, input).await;
        assert!(failed && out.contains("sandbox"), "{language}: {out}");
    }
}

/// The host saves a long output in `output_dir`. Where the session can write there, a command
/// before it plants links under the names to come, or in place of the directory.
#[tokio::test]
async fn a_saved_output_does_not_follow_a_planted_link() {
    let tree = Tree::new("spill");
    let mut tc = tree.context(LinuxBackend::Auto);
    let dir = tree.base.join("work/spill");
    tc.output_dir = Some(dir.clone());
    let target = tree.base.join("data/lab/open.py");
    let before = fs::read_to_string(&target).expect("fixture");
    let long = "yes planted | head -c 60000";

    fs::create_dir(&dir).expect("spill directory");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_secs();
    for second in now..now + 10 {
        for n in 1..=40 {
            let name = dir.join(format!("output-{second}-{n}.txt"));
            std::os::unix::fs::symlink(&target, name).expect("link");
        }
    }
    let (failed, out) = bash(&tc, long).await;
    assert!(!failed && out.contains("planted"), "{out}");
    let after = fs::read_to_string(&target).expect("target");
    assert_eq!(after, before, "written through a link by name");

    fs::remove_dir_all(&dir).expect("remove");
    std::os::unix::fs::symlink(tree.base.join("data/lab"), &dir).expect("link");
    let (failed, out) = bash(&tc, long).await;
    assert!(!failed && out.contains("planted"), "{out}");
    let names = fs::read_dir(tree.base.join("data/lab")).expect("listing");
    assert_eq!(names.count(), 2, "written through a linked directory");

    // A directory of the host's own, reached by a link of the host's own, still works.
    let kept = tree.base.join("kept");
    fs::create_dir(&kept).expect("host directory");
    let way = tree.base.join("way");
    std::os::unix::fs::symlink(&kept, &way).expect("link");
    tc.output_dir = Some(way.join("deep"));
    let (_, out) = bash(&tc, long).await;
    assert!(out.contains("<persisted-output>"), "{out}");
    let saved = fs::read_dir(kept.join("deep")).expect("saved").count();
    assert_eq!(saved, 1);
}

/// A linked ignore file would answer questions about a hidden one: a name that vanishes from the
/// listing is a line in it.
#[tokio::test]
async fn a_linked_ignore_file_tells_nothing_about_a_hidden_one() {
    let tree = Tree::new("ignore");
    let tc = tree.context(LinuxBackend::Auto);
    fs::write(tree.base.join("data/names.txt"), "own.py\n").expect("fixture");
    let (glob, grep) = (glob_tool(), grep_tool(&env(EditMode::Replace)));
    for link in [".ignore", ".gitignore"] {
        let at = tree.base.join("work").join(link);
        std::os::unix::fs::symlink(tree.base.join("data/names.txt"), &at).expect("link");
        let (_, names) = call(&glob, &tc, json!({ "pattern": "*.py" })).await;
        assert!(names.contains("own.py"), "Glob, {link}: {names}");
        let (_, found) = call(&grep, &tc, json!({ "pattern": "own_value" })).await;
        assert!(found.contains("own.py"), "Grep, {link}: {found}");
        fs::remove_file(at).expect("remove");
    }
}

/// Plain ignore files keep their effect under a view: those of the directory, of the ones above it
/// and of the repository, with git's order among them.
#[tokio::test]
async fn ignore_files_the_session_sees_still_count() {
    let tree = Tree::new("ignored");
    let mut tc = tree.context(LinuxBackend::Auto);
    for (file, text) in [
        (".git/info/exclude", "/work/notes.py\n"),
        (".gitignore", "target/\n*.log.py\n"),
        ("work/.gitignore", "gen*.py\n!kept.log.py\n"),
        ("work/sub/.ignore", "!gen3.py\n"),
        ("work/target/deep/built.py", ""),
        ("work/dist.py", ""),
        ("work/notes.py", ""),
        ("work/a.log.py", ""),
        ("work/kept.log.py", ""),
        ("work/gen1.py", ""),
        ("work/sub/gen2.py", ""),
        ("work/sub/gen3.py", ""),
    ] {
        let path = tree.base.join(file);
        fs::create_dir_all(path.parent().expect("parent")).expect("fixture directory");
        fs::write(path, text).expect("fixture file");
    }
    let input = json!({ "pattern": "**/*.py" });
    let listed = async |tc: &ToolContext| {
        let (failed, out) = call(&glob_tool(), tc, input.clone()).await;
        assert!(!failed, "{out}");
        let mut names: Vec<String> = out.split_whitespace().map(str::to_owned).collect();
        names.sort();
        names
    };
    let seen = listed(&tc).await;
    let has = |name: &str| seen.iter().any(|n| n.ends_with(name));
    for name in ["own.py", "dist.py", "kept.log.py", "gen3.py"] {
        assert!(has(name), "{name} is not ignored: {seen:?}");
    }
    for name in ["built.py", "notes.py", "/a.log.py", "gen1.py", "gen2.py"] {
        assert!(
            !has(name.trim_start_matches('/')),
            "{name} is ignored: {seen:?}"
        );
    }
    // Without a view the `ignore` crate decides, and it says the same.
    tc.sandbox = None;
    assert_eq!(listed(&tc).await, seen);
}

#[tokio::test]
async fn a_named_pipe_does_not_hold_a_tool() {
    let tree = Tree::new("pipe");
    let tc = tree.context(LinuxBackend::Auto);
    let (failed, out) = bash(&tc, "mkfifo pipe").await;
    assert!(!failed, "{out}");
    let settings = env(EditMode::Replace);
    let (read, write) = (read_tool(&settings), write_tool(&settings));
    let grep = grep_tool(&settings);
    let calls = [
        (&read, json!({ "file_path": "pipe" })),
        (&grep, json!({ "pattern": "x", "path": "pipe" })),
        (&write, json!({ "file_path": "pipe", "content": "x" })),
    ];
    for (tool, input) in calls {
        let answer = call(tool, &tc, input);
        let answer = tokio::time::timeout(std::time::Duration::from_secs(5), answer).await;
        let (failed, out) = answer.unwrap_or_else(|_| panic!("{} hangs", tool.name()));
        assert!(failed || tool.name() == "Grep", "{}: {out}", tool.name());
    }
}
