use std::fs;
use std::io::{Read as _, Write as _};
use std::os::unix::fs::symlink;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::thread;
use std::time::{Duration, Instant};

use noruma_toolcmd::{
    ALONE, Arg, Body, Decoder, ENV_DIR, ENV_LINK, Frame, MAGIC, Request, Start, WINDOW, chunks,
};

/// The program under test is this one, started again: as the supervisor by [`run`], as a client by
/// the links of the supervisor.
pub fn main() {
    let mut args = std::env::args_os();
    let program = args.next().expect("a program name");
    if noruma_toolcmd::is_client(&program) {
        std::process::exit(noruma_toolcmd::run_client(&program, args.collect()).into());
    }
    if let Some(hello) = std::env::var_os(ENV_LINK) {
        let status = noruma_toolcmd::supervise(Command::new("bash"), args, &hello);
        std::process::exit(status.into());
    }
    let only: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let tests: &[(&str, fn())] = &[
        (
            "arguments_arrive_as_they_were_written",
            arguments_arrive_as_they_were_written,
        ),
        ("standard_input_is_left_alone", standard_input_is_left_alone),
        (
            "json_comes_from_a_file_or_a_pipe",
            json_comes_from_a_file_or_a_pipe,
        ),
        (
            "a_large_answer_goes_through_a_pipe",
            a_large_answer_goes_through_a_pipe,
        ),
        (
            "a_reader_that_leaves_early_cancels_the_call",
            a_reader_that_leaves_early_cancels_the_call,
        ),
        (
            "a_pipe_nobody_reads_holds_up_only_its_own_call",
            a_pipe_nobody_reads_holds_up_only_its_own_call,
        ),
        (
            "many_calls_run_at_the_same_time",
            many_calls_run_at_the_same_time,
        ),
        (
            "a_failed_tool_fails_its_command",
            a_failed_tool_fails_its_command,
        ),
        ("an_image_becomes_a_file", an_image_becomes_a_file),
        ("strangers_may_not_call", strangers_may_not_call),
        (
            "a_broken_link_ends_the_command_and_what_it_started",
            a_broken_link_ends_the_command_and_what_it_started,
        ),
        (
            "a_full_link_stops_neither_side",
            a_full_link_stops_neither_side,
        ),
        (
            "a_signal_to_the_supervisor_alone_reaches_the_command",
            a_signal_to_the_supervisor_alone_reaches_the_command,
        ),
        (
            "a_command_leads_its_own_group",
            a_command_leads_its_own_group,
        ),
        (
            "a_command_is_run_as_it_was_given",
            a_command_is_run_as_it_was_given,
        ),
        (
            "a_file_is_read_only_for_the_option",
            a_file_is_read_only_for_the_option,
        ),
        (
            "a_command_runs_plainly_where_no_commands_can_be_made",
            a_command_runs_plainly_where_no_commands_can_be_made,
        ),
        (
            "only_links_of_a_supervisor_are_clients",
            only_links_of_a_supervisor_are_clients,
        ),
        (
            "programs_of_the_system_keep_their_names",
            programs_of_the_system_keep_their_names,
        ),
        (
            "only_unused_old_directories_are_removed",
            only_unused_old_directories_are_removed,
        ),
        (
            "detached_processes_may_call_while_the_command_runs",
            detached_processes_may_call_while_the_command_runs,
        ),
        (
            "what_outlives_the_command_may_not_call",
            what_outlives_the_command_may_not_call,
        ),
        (
            "an_ended_link_answers_with_its_reason",
            an_ended_link_answers_with_its_reason,
        ),
        (
            "cat_prints_addresses_and_files",
            cat_prints_addresses_and_files,
        ),
        ("python_calls_tools", python_calls_tools),
        (
            "python_reads_a_large_answer_whole",
            python_reads_a_large_answer_whole,
        ),
        (
            "an_image_for_python_becomes_a_file",
            an_image_for_python_becomes_a_file,
        ),
        (
            "python_that_outlives_the_command_may_not_call",
            python_that_outlives_the_command_may_not_call,
        ),
        (
            "python_makes_many_calls_without_the_command",
            python_makes_many_calls_without_the_command,
        ),
        (
            "the_status_of_the_command_is_kept",
            the_status_of_the_command_is_kept,
        ),
        (
            "a_command_that_was_given_up_does_not_start",
            a_command_that_was_given_up_does_not_start,
        ),
        (
            "a_signal_to_the_command_ends_it",
            a_signal_to_the_command_ends_it,
        ),
        ("nothing_is_left_behind", nothing_is_left_behind),
    ];
    let mut failed = 0;
    for (name, test) in tests {
        if !only.is_empty() && !only.iter().any(|o| name.contains(o.as_str())) {
            continue;
        }
        let start = Instant::now();
        let (test, (done, end)) = (*test, channel());
        thread::spawn(move || {
            test();
            let _ = done.send(());
        });
        let ok = end.recv_timeout(LIMIT).is_ok();
        println!(
            "test {name} ... {} ({:?})",
            if ok { "ok" } else { "FAILED" },
            start.elapsed()
        );
        failed += usize::from(!ok);
    }
    std::process::exit(i32::from(failed > 0));
}

/// What a supervisor of a test begins with.
const HELLO: &str = "hello";
/// A test that takes longer hangs.
const LIMIT: Duration = Duration::from_secs(30);

struct Host {
    child: Child,
    input: ChildStdin,
    frames: Receiver<Frame>,
    stdout: thread::JoinHandle<Vec<u8>>,
    tmp: PathBuf,
}

/// The directory of the running test.
fn tmp() -> PathBuf {
    std::env::temp_dir().join(format!(
        "toolcmd-test-{}-{:?}",
        std::process::id(),
        thread::current().id()
    ))
}

/// Starts `script` with the commands `names` after `prepare`, and hands out its streams: the link
/// in both directions and its output.
fn launch(
    script: &str,
    names: &[&str],
    prepare: impl FnOnce(&Path),
) -> (Child, ChildStdin, ChildStderr, ChildStdout, PathBuf) {
    let tmp = tmp();
    fs::create_dir_all(&tmp).expect("a directory for the test");
    prepare(&tmp);
    let mut child = Command::new(std::env::current_exe().expect("this program"))
        .args(["-c", &format!("{ALONE}{script}")])
        .env(ENV_LINK, HELLO)
        .env("TMPDIR", &tmp)
        .current_dir(&tmp)
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the supervisor");
    let mut input = child.stdin.take().expect("piped");
    let mut link = child.stderr.take().expect("piped");
    let out = child.stdout.take().expect("piped");
    let mut hello = vec![0; MAGIC.len() + HELLO.len()];
    link.read_exact(&mut hello).expect("a hello");
    assert_eq!(hello, [&MAGIC, HELLO.as_bytes()].concat());
    let start = Start {
        commands: names.iter().map(|n| (*n).to_owned()).collect(),
        schemes: vec!["proc".to_owned()],
    };
    input
        .write_all(&Frame::new(0, Body::Start(start)).to_bytes())
        .expect("send the names");
    (child, input, link, out, tmp)
}

/// The frames that come over `link`.
fn listen(mut link: ChildStderr) -> Receiver<Frame> {
    let (tx, frames) = channel();
    thread::spawn(move || {
        let mut decoder = Decoder::default();
        let mut buf = [0; 8192];
        while let Ok(n @ 1..) = link.read(&mut buf) {
            decoder.push(&buf[..n]);
            while let Some(frame) = decoder.next_frame().expect("only frames on the link") {
                let _ = tx.send(frame);
            }
        }
    });
    frames
}

fn collect(mut out: ChildStdout) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut all = Vec::new();
        out.read_to_end(&mut all).expect("read the output");
        all
    })
}

/// Starts `script` with the commands `names`.
fn start(script: &str, names: &[&str]) -> Host {
    let (child, input, link, out, tmp) = launch(script, names, |_| {});
    Host {
        child,
        input,
        frames: listen(link),
        stdout: collect(out),
        tmp,
    }
}

impl Host {
    fn send(&mut self, call: u32, body: Body) {
        self.input
            .write_all(&Frame::new(call, body).to_bytes())
            .expect("the supervisor reads its link");
    }

    fn next(&self) -> Option<Frame> {
        self.frames.recv_timeout(Duration::from_secs(10)).ok()
    }

    /// The next complete call.
    fn request(&self) -> (u32, Request) {
        let mut json = std::collections::HashMap::<u32, Vec<u8>>::new();
        loop {
            let frame = self.next().expect("a call");
            match frame.body {
                Body::Input(part) => json.entry(frame.call).or_default().extend(part),
                Body::Run => {
                    let json = &json[&frame.call];
                    return (frame.call, serde_json::from_slice(json).expect("a request"));
                }
                _ => {}
            }
        }
    }

    /// Answers every call with what `answer` makes of it until the command ends.
    fn serve(mut self, answer: impl Fn(&Request) -> (String, String, u8)) -> (Vec<u8>, i32) {
        let mut json = std::collections::HashMap::<u32, Vec<u8>>::new();
        while let Ok(frame) = self.frames.recv() {
            match frame.body {
                Body::Input(part) => json.entry(frame.call).or_default().extend(part),
                Body::Run => {
                    let request: Request =
                        serde_json::from_slice(&json.remove(&frame.call).expect("input"))
                            .expect("a request");
                    let (out, err, code) = answer(&request);
                    assert!(out.len() <= WINDOW, "small answers only");
                    for (text, body) in [(out, Body::Out as fn(_) -> _), (err, Body::Err)] {
                        for part in chunks(text.as_bytes()) {
                            self.send(frame.call, body(part.to_vec()));
                        }
                    }
                    self.send(frame.call, Body::Exit(code));
                }
                _ => {}
            }
        }
        self.finish()
    }

    fn finish(mut self) -> (Vec<u8>, i32) {
        let status = self.child.wait().expect("the supervisor ends");
        drop(self.input);
        let out = self.stdout.join().expect("the output ends");
        let _ = fs::remove_dir_all(&self.tmp);
        (out, status.code().unwrap_or(-1))
    }
}

fn text(arg: &Arg) -> &str {
    match arg {
        Arg::Text(text) | Arg::Source { text, .. } => text,
    }
}

/// Its arguments, one per line, in quotes.
fn echo(request: &Request) -> (String, String, u8) {
    let args: Vec<String> = request
        .args
        .iter()
        .map(|a| format!("{:?}", text(a)))
        .collect();
    (
        format!("{} {}\n", request.name, args.join(" ")),
        String::new(),
        0,
    )
}

fn run(script: &str, names: &[&str]) -> (String, i32) {
    let (out, code) = start(script, names).serve(echo);
    (String::from_utf8(out).expect("UTF-8"), code)
}

fn arguments_arrive_as_they_were_written() {
    let (out, code) = run(
        r#"say --body 'a "b" $c' --x "đường phố" "" -- -j '{"k":1}' "$(printf 'two\nlines')"; tool say @x -"#,
        &["say"],
    );
    assert_eq!(
        out,
        "say \"--body\" \"a \\\"b\\\" $c\" \"--x\" \"đường phố\" \"\" \"--\" \"-j\" \"{\\\"k\\\":1}\" \"two\\nlines\"\n\
         tool \"say\" \"@x\" \"-\"\n"
    );
    assert_eq!(code, 0);
    let (out, _) = run(r"say $'\xff'; echo $?", &["say"]);
    assert_eq!(
        out,
        "say: argument \"\u{fffd}\" is no UTF-8; pass such bytes as Base64\n2\n"
    );
}

fn standard_input_is_left_alone() {
    let (out, _) = run(
        "printf '1\\n2\\n3\\n' | while read id; do say $id; done",
        &["say"],
    );
    assert_eq!(out, "say \"1\"\nsay \"2\"\nsay \"3\"\n");
}

fn json_comes_from_a_file_or_a_pipe() {
    let (out, _) = run(
        "echo '{\"a\":1}' > f; say -j @f; echo '{}' | say -j -; say -j @none; echo $?",
        &["say"],
    );
    assert_eq!(
        out,
        "say \"-j\" \"{\\\"a\\\":1}\\n\"\nsay \"-j\" \"{}\\n\"\n\
         say: -j @none: No such file or directory (os error 2)\n2\n"
    );
}

/// Streams `len` bytes to call `call`, as the client asks for them.
fn stream(host: &mut Host, call: u32, len: usize) {
    let mut credit = WINDOW;
    let mut left = len;
    while left > 0 {
        while credit < left.min(65_536) {
            match host.next().expect("the client reads on") {
                Frame {
                    call: c,
                    body: Body::Ack(n),
                } if c == call => credit += n as usize,
                other => panic!("unexpected {other:?}"),
            }
        }
        let part = left.min(65_536);
        host.send(call, Body::Out(vec![b'x'; part]));
        credit -= part;
        left -= part;
    }
    host.send(call, Body::Exit(0));
}

fn a_large_answer_goes_through_a_pipe() {
    let mut host = start("big | wc -c", &["big"]);
    let (call, _) = host.request();
    stream(&mut host, call, 5 << 20);
    let (out, _) = host.finish();
    assert_eq!(String::from_utf8_lossy(&out).trim(), "5242880");
}

fn a_reader_that_leaves_early_cancels_the_call() {
    let mut host = start("set -o pipefail; big | head -c 10; echo; echo $?", &["big"]);
    let (call, _) = host.request();
    host.send(call, Body::Out(vec![b'x'; 65_536]));
    host.send(call, Body::Out(vec![b'x'; 65_536]));
    host.send(call, Body::Out(vec![b'x'; 65_536]));
    loop {
        match host.next().expect("the end of the call").body {
            Body::Gone => break,
            Body::Ack(_) => {}
            other => panic!("unexpected {other:?}"),
        }
    }
    let (out, _) = host.finish();
    assert_eq!(String::from_utf8_lossy(&out), "xxxxxxxxxx\n0\n");
}

fn a_pipe_nobody_reads_holds_up_only_its_own_call() {
    let mut host = start(
        "big | sleep 3 & sleep 0.3; small; kill %1; wait",
        &["big", "small"],
    );
    let (big, _) = host.request();
    for part in chunks(&vec![b'x'; WINDOW]) {
        host.send(big, Body::Out(part.to_vec()));
    }
    let asked = Instant::now();
    let (small, request) = host.request();
    assert_eq!(request.name, "small");
    host.send(small, Body::Out(b"done\n".to_vec()));
    host.send(small, Body::Exit(0));
    let (out, _) = host.finish();
    assert!(String::from_utf8_lossy(&out).starts_with("done\n"));
    assert!(
        asked.elapsed() < Duration::from_secs(2),
        "{:?}",
        asked.elapsed()
    );
}

fn many_calls_run_at_the_same_time() {
    let mut host = start("for i in $(seq 20); do say $i & done; wait", &["say"]);
    // All of them are asked before one is answered.
    let mut json = std::collections::HashMap::<u32, Vec<u8>>::new();
    let mut ready = Vec::new();
    while ready.len() < 20 {
        let frame = host.next().expect("twenty calls");
        match frame.body {
            Body::Input(part) => json.entry(frame.call).or_default().extend(part),
            Body::Run => ready.push(frame.call),
            other => panic!("unexpected {other:?}"),
        }
    }
    for call in ready {
        let request: Request = serde_json::from_slice(&json[&call]).expect("a request");
        host.send(call, Body::Out(echo(&request).0.into_bytes()));
        host.send(call, Body::Exit(0));
    }
    let (out, _) = host.finish();
    let out = String::from_utf8(out).expect("UTF-8");
    let mut lines: Vec<&str> = out.lines().collect();
    lines.sort_unstable();
    lines.dedup();
    assert_eq!(lines.len(), 20, "{out}");
}

fn a_failed_tool_fails_its_command() {
    let (out, code) = start("bad 2>err; echo $?; cat err; bad || exit 7", &["bad"])
        .serve(|_| (String::new(), "Error: no such id\n".to_owned(), 1));
    assert_eq!(
        String::from_utf8_lossy(&out),
        "1\nError: no such id\nError: no such id\n"
    );
    assert_eq!(code, 7);
}

fn an_image_becomes_a_file() {
    let mut host = start(
        "shot > at; wc -c < \"$(cat at)\"; basename \"$(cat at)\"; shot | cat",
        &["shot"],
    );
    let image = vec![7; 100_000];
    for text in [None, Some("done\n")] {
        let (call, _) = host.request();
        if let Some(text) = text {
            host.send(call, Body::Out(text.into()));
        }
        for part in chunks(&image) {
            host.send(call, Body::Image(part.to_vec()));
        }
        host.send(call, Body::Save("png".to_owned()));
        host.send(call, Body::Exit(0));
    }
    let tmp = host.tmp.display().to_string();
    let (out, _) = host.finish();
    let out = String::from_utf8(out).expect("UTF-8");
    let (first, second) = out.split_at(out.find("shot-1.png\n").expect("its name") + 11);
    assert_eq!(first, "100000\nshot-1.png\n");
    assert!(
        second.contains("done\n") && second.contains(&format!("{tmp}/shot-2.png\n")),
        "{second}"
    );
}

fn strangers_may_not_call() {
    // The stranger has the same user, the same files and the whole environment of the command.
    let mut host = start(
        "env -0 > env; touch ready; while [ ! -e over ]; do sleep 0.05; done",
        &["say"],
    );
    while !host.tmp.join("ready").exists() {
        thread::sleep(Duration::from_millis(10));
    }
    let env = fs::read(host.tmp.join("env")).expect("the environment");
    let env = env
        .split(|&b| b == 0)
        .filter_map(|kv| std::str::from_utf8(kv).ok()?.split_once('='));
    let stranger = Command::new("bash")
        .args(["-c", "say hello"])
        .envs(env)
        .current_dir(&host.tmp)
        .output()
        .expect("run the stranger");
    assert_eq!(stranger.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&stranger.stderr),
        "this tool belongs to another call of the shell\n"
    );
    fs::write(host.tmp.join("over"), "").expect("end the command");
    assert_eq!(host.child.wait().expect("ends").code(), Some(0));
    assert!(host.frames.recv().is_err(), "the host heard nothing of it");
    host.finish();
}

fn detached_processes_may_call_while_the_command_runs() {
    let (out, _) = run(
        "(setsid nohup bash -c 'sleep 0.3; say late' > late 2>&1 &); sleep 1; cat late",
        &["say"],
    );
    assert_eq!(out, "say \"late\"\n");
}

/// Runs `script`, which leaves a process behind: that one makes the file `up`, waits for `over`,
/// which comes after the end of the command, and makes `done`. What it wrote into `late`.
fn outlive(script: &str) -> String {
    let script = format!("{script} while [ ! -e up ]; do sleep 0.01; done");
    let mut host = start(&script, &["say"]);
    assert_eq!(host.child.wait().expect("ends").code(), Some(0));
    fs::write(host.tmp.join("over"), "").expect("let it go on");
    while !host.tmp.join("done").exists() {
        thread::sleep(Duration::from_millis(5));
    }
    let late = fs::read_to_string(host.tmp.join("late")).expect("its output");
    host.finish();
    late
}

fn what_outlives_the_command_may_not_call() {
    let late = outlive(
        "setsid bash -c 'hash cat say; touch up; while [ ! -e over ]; do sleep 0.01; done
say late; echo $?; echo kept | cat; touch done' > late 2>&1 &",
    );
    assert_eq!(
        late,
        "say: the call that started this command has ended; tools answer only while it runs\n1\nkept\n"
    );
}

fn an_ended_link_answers_with_its_reason() {
    let mut host = start("say 1; say 2; echo end", &["say"]);
    host.request();
    host.send(0, Body::End("the call was stopped".to_owned()));
    let (out, _) = host.finish();
    assert_eq!(
        String::from_utf8_lossy(&out),
        "the call was stopped\nthe call was stopped\nend\n"
    );
}

/// The host is gone, or has aborted the command: it ends with everything that it started.
fn a_broken_link_ends_the_command_and_what_it_started() {
    let host = start(
        "setsid sleep 300 & echo $! > pid; say 1; touch survived; say 2",
        &["say"],
    );
    host.request();
    let Host {
        mut child,
        input,
        tmp,
        ..
    } = host;
    let detached = fs::read_to_string(tmp.join("pid")).expect("its number");
    let is_there = || Path::new("/proc").join(detached.trim()).exists();
    assert!(is_there());
    drop(input);
    assert_eq!(child.wait().expect("ends").code(), Some(137));
    assert!(!tmp.join("survived").exists(), "the script went on");
    while is_there() {
        thread::sleep(Duration::from_millis(5));
    }
    let _ = fs::remove_dir_all(tmp);
}

/// The commands ask more than the host reads, while the host answers more than a pipe holds.
fn a_full_link_stops_neither_side() {
    let (mut child, mut input, link, out, tmp) = launch(
        "big | wc -c & for i in 1 2 3 4; do say -j @f & done; wait",
        &["big", "say"],
        |tmp| fs::write(tmp.join("f"), "x".repeat(1 << 20)).expect("a large input"),
    );
    // By now it holds what the pipe does not take.
    thread::sleep(Duration::from_secs(1));
    // Every call may be `big`: each gets the answer.
    for call in 1..=5 {
        for part in chunks(&vec![b'x'; 200_000]) {
            let frame = Frame::new(call, Body::Out(part.to_vec()));
            input.write_all(&frame.to_bytes()).expect("it is read");
        }
        let frame = Frame::new(call, Body::Exit(0));
        input.write_all(&frame.to_bytes()).expect("it is read");
    }
    let frames = listen(link);
    let stdout = collect(out);
    while frames.recv().is_ok() {}
    assert_eq!(child.wait().expect("ends").code(), Some(0));
    let out = stdout.join().expect("the output ends");
    let out = String::from_utf8(out).expect("UTF-8");
    assert!(out.contains("200000\n"), "{} bytes", out.len());
    drop(input);
    let _ = fs::remove_dir_all(tmp);
}

fn a_signal_to_the_supervisor_alone_reaches_the_command() {
    let handled = "trap 'echo bye; exit 4' TERM; touch ready; while :; do sleep 0.05; done";
    for (script, code, said) in [
        ("touch ready; exec sleep 300", 143, ""),
        (handled, 4, "bye"),
    ] {
        let mut host = start(script, &[]);
        while !host.tmp.join("ready").exists() {
            thread::sleep(Duration::from_millis(10));
        }
        let killed = Command::new("kill")
            .args(["-TERM", &host.child.id().to_string()])
            .status();
        assert!(killed.expect("kill runs").success());
        assert_eq!(host.child.wait().expect("ends").code(), Some(code));
        let (out, _) = host.finish();
        let out = String::from_utf8_lossy(&out);
        assert_eq!(out.matches("bye").collect::<String>(), said, "{out}");
    }
}

/// `kill 0` in a trap would otherwise come back from the supervisor, for ever.
fn a_command_leads_its_own_group() {
    let (out, _) = run(
        "trap 'echo caught' TERM; kill 0; sleep 0.3; [ $(ps -o pgid= $$) = $$ ]; echo $?",
        &[],
    );
    assert_eq!(out, "caught\n0\n");
}

fn a_command_is_run_as_it_was_given() {
    let (out, _) = run("echo $0; tr '\\0' ' ' < /proc/$$/cmdline", &[]);
    assert_eq!(
        out,
        "bash\nbash -c echo $0; tr '\\0' ' ' < /proc/$$/cmdline "
    );
}

/// Only the host knows whether a `-j` is the value of the option before it.
fn a_file_is_read_only_for_the_option() {
    let mut host = start(
        "echo '{}' > f; echo left | { say --url -j -; cat; }; say --url -j @none; say --dry -j @f",
        &["say"],
    );
    for want in ["-", "@none"] {
        let (call, request) = host.request();
        let args: Vec<&str> = request.args.iter().map(text).collect();
        assert_eq!(args, ["--url", "-j", want]);
        host.send(call, Body::Exit(0));
    }
    let (call, _) = host.request();
    host.send(call, Body::Read(2));
    let (call, request) = host.request();
    let read = Arg::Source {
        origin: "@f".to_owned(),
        text: "{}\n".to_owned(),
    };
    assert_eq!(request.args[2], read);
    host.send(call, Body::Exit(5));
    let (out, code) = host.finish();
    assert_eq!(
        (String::from_utf8_lossy(&out).as_ref(), code),
        ("left\n", 5)
    );
}

fn a_command_runs_plainly_where_no_commands_can_be_made() {
    let mut child = Command::new(std::env::current_exe().expect("this program"))
        .args(["-c", "echo ran; cat; echo err >&2; exit 3"])
        .env(ENV_LINK, HELLO)
        .env("TMPDIR", "/proc/none")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the supervisor");
    // The host leaves it open until something comes.
    let input = child.stdin.take();
    let done = child.wait_with_output().expect("it ends");
    drop(input);
    assert_eq!(done.status.code(), Some(3));
    assert_eq!(done.stdout, b"ran\n");
    let err = String::from_utf8_lossy(&done.stderr);
    assert!(
        err.starts_with("[tools are no commands here: ") && err.ends_with("]\nerr\n"),
        "{err}"
    );
}

/// Else a variable left in the environment turns other programs into clients.
fn only_links_of_a_supervisor_are_clients() {
    let tmp = tmp();
    let this = std::env::current_exe().expect("this program");
    for (dir, target, is_client) in [
        ("noruma-tools-1", this.as_path(), true),
        ("noruma-tools-2", Path::new("/bin/true"), false),
        ("elsewhere", this.as_path(), false),
    ] {
        let dir = tmp.join(dir);
        fs::create_dir_all(dir.join("bin")).expect("a directory");
        symlink(target, dir.join("bin/say")).expect("a link");
        // Without a client this runs the tests of that name: none.
        let done = Command::new(&this)
            .arg0("say")
            .arg("no such test")
            .env(ENV_DIR, &dir)
            .output()
            .expect("run it");
        assert_eq!(!done.status.success(), is_client, "{}", dir.display());
    }
    let _ = fs::remove_dir_all(tmp);
}

fn programs_of_the_system_keep_their_names() {
    let (out, _) = run(
        "type -P ls say | grep -c noruma-tools; ls -d .",
        &["say", "ls"],
    );
    assert_eq!(out, "1\n.\n");
}

fn only_unused_old_directories_are_removed() {
    let script = r#"mkdir noruma-tools-old noruma-tools-used kept; ln -s kept noruma-tools-link; touch kept/file
NORUMA_TOOLS=$PWD/noruma-tools-used sleep 300 & used=$!; sleep 0.1
touch -d '3 days ago' noruma-tools-old noruma-tools-used kept; touch -h -d '3 days ago' noruma-tools-link
env -u NORUMA_TOOLS NORUMA_TOOL_LINK=x "$(readlink "$NORUMA_TOOLS/bin/tool")" -c true </dev/null 2>/dev/null; echo $?
ls -d noruma-tools-[a-z]* kept/file | grep -v '[0-9]'; kill $used"#;
    let (out, _) = run(script, &[]);
    assert_eq!(
        out,
        "125\nkept/file\nnoruma-tools-link\nnoruma-tools-used\n"
    );
}

fn cat_prints_addresses_and_files() {
    let (out, _) = run(
        "echo file > f; cat f; cat < f; cat f proc://12 f | tail -2; cat other://1; echo $?; cat -n proc://1; echo $?; cat -n f
mkdir proc:; echo named > proc:/12; cat -- proc://12; cat proc://12 -- proc://12",
        &["say"],
    );
    // Only some versions of `cat` put the name in quotes.
    assert_eq!(
        out.replace('\'', ""),
        "file\nfile\ncat \"proc://12\"\nfile\ncat: other://1: No such file or directory\n1\n\
         cat: -n does not go with an address; pipe it on: cat <address> | cat -n\n2\n     1\tfile\n\
         named\ncat \"proc://12\"\nnamed\n"
    );
}

fn python_calls_tools() {
    let script = r#"python3 - <<'PY'
import tool
print(tool.say(a="ü", n=[1]), end="")
print(tool.say({"b": 2}), end="")
print(tool("say"), end="")
print(tool.json("num", {"n": 4})["n"] + 1)
print(len(tool.all([["say", {"i": i}] for i in range(5)])))
print(len(tool.say(x="y" * 200_000)))
for call in [tool.bad, lambda: tool.say(x="y" * (16 << 20))]:
    try:
        call()
    except tool.ToolError as e:
        print("caught", e)
PY"#;
    let (out, code) = start(script, &["say"]).serve(|request| {
        assert_eq!(request.name, "tool");
        let name = text(&request.args[0]);
        assert_eq!(text(&request.args[1]), "-j");
        assert!(matches!(&request.args[2], Arg::Source { origin, .. } if origin == "-"));
        match name {
            "bad" => (String::new(), "nope\n".to_owned(), 1),
            "num" => (text(&request.args[2]).to_owned(), String::new(), 0),
            _ => (
                format!("{name} {}\n", text(&request.args[2])),
                String::new(),
                0,
            ),
        }
    });
    assert_eq!(
        String::from_utf8_lossy(&out),
        "say {\"a\": \"\\u00fc\", \"n\": [1]}\nsay {\"b\": 2}\nsay {}\n5\n5\n200014\ncaught nope\n\
         caught tool: the input of a call is limited to 16 MiB\n"
    );
    assert_eq!(code, 0);
}

fn python_reads_a_large_answer_whole() {
    let mut host = start("python3 -c 'import tool; print(len(tool.big()))'", &[]);
    let (call, _) = host.request();
    stream(&mut host, call, 5 * WINDOW);
    let (out, _) = host.finish();
    assert_eq!(String::from_utf8_lossy(&out), "5242880\n");
}

fn an_image_for_python_becomes_a_file() {
    let script = r#"python3 - 2>remark <<'PY'
import os, tool
at = tool.shot()
print(os.path.getsize(at.strip()), os.path.basename(at), end="")
print(tool("a/shot"), end="")
PY
cat remark"#;
    let mut host = start(script, &[]);
    for text in [None, Some("done\n")] {
        let (call, request) = host.request();
        assert_eq!(Path::new(&request.cwd), host.tmp);
        if let Some(text) = text {
            host.send(call, Body::Out(text.into()));
        }
        for part in chunks(&vec![7; 100_000]) {
            host.send(call, Body::Image(part.to_vec()));
        }
        host.send(call, Body::Save("png".to_owned()));
        host.send(call, Body::Exit(0));
    }
    let remark = host.tmp.join("a_shot-1.png");
    let (out, _) = host.finish();
    assert_eq!(
        String::from_utf8_lossy(&out),
        format!("100000 shot-1.png\ndone\n{}\n", remark.display())
    );
}

fn python_that_outlives_the_command_may_not_call() {
    let late = outlive(
        r#"setsid python3 -c '
import os, time, tool
open("up", "w").close()
while not os.path.exists("over"):
    time.sleep(0.01)
try:
    tool.say()
except tool.ToolError as e:
    print(e, flush=True)
open("done", "w").close()' > late 2>&1 &"#,
    );
    assert_eq!(
        late,
        "tool: the call that started this command has ended; tools answer only while it runs\n"
    );
}

/// A process for each call makes a loop over hundreds of them slow.
fn python_makes_many_calls_without_the_command() {
    let script = r#"rm "$NORUMA_TOOLS/bin/tool"; python3 - <<'PY'
import json, tool
texts = tool.all([["say", {"i": i}] for i in range(200)])
print([json.loads(text)["i"] for text in texts] == list(range(200)))
PY"#;
    let (out, _) =
        start(script, &[]).serve(|request| (text(&request.args[2]).to_owned(), String::new(), 0));
    assert_eq!(String::from_utf8_lossy(&out), "True\n");
}

fn the_status_of_the_command_is_kept() {
    assert_eq!(run("exit 3", &[]).1, 3);
    assert_eq!(run("kill -9 $$", &[]).1, 137);
    assert_eq!(run("echo err >&2; echo out", &[]).0, "err\nout\n");
    assert_eq!(run("cat; echo after", &[]).0, "after\n");
}

fn a_command_that_was_given_up_does_not_start() {
    let done = Command::new(std::env::current_exe().expect("this program"))
        .args(["-c", "echo ran"])
        .env(ENV_LINK, HELLO)
        .stdin(Stdio::null())
        .output()
        .expect("run it");
    assert_eq!(done.status.code(), Some(125));
    assert_eq!(done.stdout, b"");
    assert_eq!(done.stderr, [&MAGIC, HELLO.as_bytes()].concat());
}

fn a_signal_to_the_command_ends_it() {
    let mut host = start(
        "trap 'echo bye; exit 4' TERM; touch ready; while :; do sleep 0.05; done",
        &[],
    );
    while !host.tmp.join("ready").exists() {
        thread::sleep(Duration::from_millis(10));
    }
    let group = format!("-{}", host.child.id());
    let killed = Command::new("kill").args(["-TERM", "--", &group]).status();
    assert!(killed.expect("kill runs").success());
    assert_eq!(host.child.wait().expect("ends").code(), Some(4));
    let (out, _) = host.finish();
    assert_eq!(String::from_utf8_lossy(&out).matches("bye").count(), 1);
}

fn nothing_is_left_behind() {
    let mut host = start("say 1", &["say"]);
    let (call, _) = host.request();
    let entries = |host: &Host| fs::read_dir(&host.tmp).expect("the directory").count();
    assert_eq!(entries(&host), 1);
    host.send(call, Body::Exit(0));
    host.child.wait().expect("ends");
    assert_eq!(entries(&host), 0);
    host.finish();
}
