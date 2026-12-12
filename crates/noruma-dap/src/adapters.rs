//! Adapter table: built-ins, `dap.json` overrides, adapter selection, and launch/attach
//! argument mapping.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use noruma_tool::sys::{OsSys, look_path};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{DapError, Result};

/// One debug adapter definition, as written in `dap.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AdapterSpec {
    pub command: String,
    pub args: Vec<String>,
    /// Lowercased extensions including the dot (`.rs`).
    pub file_types: Vec<String>,
    /// Files whose presence in a program's ancestor directories prefers this adapter.
    pub root_markers: Vec<String>,
    pub launch_defaults: Map<String, Value>,
    pub attach_defaults: Map<String, Value>,
    /// `""`/`"stdio"`, `"tcp"` (`${port}` in args), or `"socket"` (adapter dials back).
    pub connect_mode: String,
    /// Whether `launch` accepts a directory (a Go package) as `program`.
    pub accepts_directory_program: bool,
}

/// An adapter whose command resolved to an executable.
#[derive(Clone, Debug)]
pub struct ResolvedAdapter {
    pub id: String,
    pub path: PathBuf,
    pub spec: AdapterSpec,
}

/// Parameters of an `attach` request before adapter-specific mapping.
#[derive(Clone, Debug, Default)]
pub struct AttachParams {
    pub pid: Option<i64>,
    pub host: String,
    /// Remote debug server port (gdbserver, lldb-server, debugserver).
    pub port: Option<u16>,
    pub program: Option<PathBuf>,
    pub cwd: PathBuf,
}

const PREFERRED: [&str; 2] = ["gdb", "lldb-dap"];

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

/// The built-in adapters: gdb, lldb-dap, debugpy, dlv, rdbg.
pub fn builtin() -> BTreeMap<String, AdapterSpec> {
    let native = [
        ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".rs",
    ];
    BTreeMap::from([
        (
            "gdb".to_owned(),
            AdapterSpec {
                command: "gdb".into(),
                args: strings(&["-i", "dap"]),
                file_types: strings(&native),
                root_markers: strings(&[
                    "Makefile",
                    "CMakeLists.txt",
                    "Cargo.toml",
                    "compile_commands.json",
                ]),
                launch_defaults: obj(
                    json!({"request": "launch", "stopOnEntry": true, "stopAtBeginningOfMainSubprogram": true}),
                ),
                attach_defaults: obj(json!({"request": "attach"})),
                ..AdapterSpec::default()
            },
        ),
        (
            "lldb-dap".to_owned(),
            AdapterSpec {
                command: "lldb-dap".into(),
                file_types: strings(&[
                    ".c", ".cc", ".cpp", ".cxx", ".m", ".mm", ".swift", ".rs", ".zig",
                ]),
                root_markers: strings(&[
                    "Package.swift",
                    "Cargo.toml",
                    "Makefile",
                    "CMakeLists.txt",
                    "build.zig",
                ]),
                launch_defaults: obj(json!({"request": "launch", "stopOnEntry": true})),
                // Without stopOnEntry, lldb-dap resumes an attached process on configurationDone.
                attach_defaults: obj(json!({"request": "attach", "stopOnEntry": true})),
                ..AdapterSpec::default()
            },
        ),
        (
            "debugpy".to_owned(),
            AdapterSpec {
                command: "python3".into(),
                args: strings(&["-m", "debugpy.adapter"]),
                file_types: strings(&[".py"]),
                root_markers: strings(&[
                    "pyproject.toml",
                    "setup.py",
                    "requirements.txt",
                    "Pipfile",
                ]),
                launch_defaults: obj(
                    json!({"request": "launch", "justMyCode": false, "stopOnEntry": true}),
                ),
                attach_defaults: obj(json!({"request": "attach", "justMyCode": false})),
                ..AdapterSpec::default()
            },
        ),
        (
            "dlv".to_owned(),
            AdapterSpec {
                command: "dlv".into(),
                args: strings(&["dap"]),
                file_types: strings(&[".go"]),
                root_markers: strings(&["go.mod", "go.sum", "go.work"]),
                launch_defaults: obj(
                    json!({"request": "launch", "mode": "debug", "stopOnEntry": true}),
                ),
                attach_defaults: obj(json!({"request": "attach", "mode": "local"})),
                connect_mode: "socket".into(),
                accepts_directory_program: true,
            },
        ),
        (
            "rdbg".to_owned(),
            AdapterSpec {
                command: "rdbg".into(),
                args: strings(&["--open", "--command", "--"]),
                file_types: strings(&[".rb"]),
                root_markers: strings(&["Gemfile"]),
                launch_defaults: obj(json!({"request": "launch", "type": "rdbg"})),
                attach_defaults: obj(json!({"request": "attach", "type": "rdbg"})),
                ..AdapterSpec::default()
            },
        ),
    ])
}

fn normalize_ext(e: &str) -> String {
    let e = e.to_lowercase();
    if e.starts_with('.') {
        e
    } else {
        format!(".{e}")
    }
}

/// Merges the fields present in `src` into `spec`; defaults merge per key.
fn merge_fields(spec: &mut AdapterSpec, src: &Map<String, Value>) -> Result<()> {
    fn get<T: serde::de::DeserializeOwned>(k: &str, v: &Value) -> Result<T> {
        serde_json::from_value(v.clone()).map_err(|e| DapError::Adapter(format!("{k}: {e}")))
    }
    for (k, v) in src {
        match k.as_str() {
            "command" => spec.command = get(k, v)?,
            "args" => spec.args = get(k, v)?,
            "fileTypes" => {
                spec.file_types = get::<Vec<String>>(k, v)?
                    .iter()
                    .map(|e| normalize_ext(e))
                    .collect();
            }
            "rootMarkers" => spec.root_markers = get(k, v)?,
            "launchDefaults" => spec
                .launch_defaults
                .extend(get::<Map<String, Value>>(k, v)?),
            "attachDefaults" => spec
                .attach_defaults
                .extend(get::<Map<String, Value>>(k, v)?),
            "connectMode" => spec.connect_mode = get(k, v)?,
            "acceptsDirectoryProgram" => spec.accepts_directory_program = get(k, v)?,
            _ => {}
        }
    }
    Ok(())
}

/// Merges one `dap.json` document into `table`, collecting warnings under `label`.
/// The merged adapter table.
#[derive(Clone, Debug, Default)]
pub struct Loaded {
    pub adapters: BTreeMap<String, AdapterSpec>,
    /// Unreadable files and invalid entries, each prefixed with its source.
    pub warnings: Vec<String>,
    /// For each adapter id, the files (or `DebugOptions.adapters`) that defined or changed it.
    pub sources: BTreeMap<String, Vec<String>>,
}

impl Loaded {
    /// Merges one `dap.json` document, recording `label` as a source of each entry it touches.
    fn merge(&mut self, doc: &Value, label: &str) {
        merge_doc(
            &mut self.adapters,
            doc,
            label,
            &mut self.warnings,
            &mut self.sources,
        );
    }
}

fn merge_doc(
    table: &mut BTreeMap<String, AdapterSpec>,
    doc: &Value,
    label: &str,
    warnings: &mut Vec<String>,
    sources: &mut BTreeMap<String, Vec<String>>,
) {
    let Some(root) = doc.as_object() else {
        warnings.push(format!("{label}: expected a JSON object"));
        return;
    };
    let entries = match root.get("adapters") {
        Some(Value::Object(m)) => m,
        _ => root,
    };
    for (id, v) in entries {
        let Some(fields) = v.as_object() else {
            warnings.push(format!("{label}: adapter '{id}' must be an object"));
            continue;
        };
        let mut spec = table.get(id).cloned().unwrap_or_default();
        if let Err(e) = merge_fields(&mut spec, fields) {
            warnings.push(format!("{label}: adapter '{id}': {e}"));
            continue;
        }
        if spec.command.trim().is_empty() {
            warnings.push(format!("{label}: adapter '{id}' has no command"));
            table.remove(id);
            sources.remove(id);
            continue;
        }
        table.insert(id.clone(), spec);
        sources
            .entry(id.clone())
            .or_default()
            .push(label.to_owned());
    }
}

/// Drops empty fields so a typed override only replaces what it sets.
fn present_fields(spec: &AdapterSpec) -> Map<String, Value> {
    let mut m = obj(serde_json::to_value(spec).unwrap_or(Value::Null));
    m.retain(|_, v| match v {
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Bool(b) => *b,
        _ => true,
    });
    m
}

/// Built-ins, then `~/.noruma/dap.json`, `<wd>/.noruma/dap.json`, `<wd>/.dap.json`,
/// `<wd>/dap.json`, then `explicit` (later wins, per field). `read_files: false` skips the
/// four files: built-ins and `explicit` only.
pub fn load(
    working_dir: &Path,
    explicit: &BTreeMap<String, AdapterSpec>,
    read_files: bool,
) -> Loaded {
    let mut loaded = Loaded {
        adapters: builtin(),
        ..Loaded::default()
    };
    let files = [
        noruma_llm::credentials::noruma_home().join("dap.json"),
        working_dir.join(".noruma").join("dap.json"),
        working_dir.join(".dap.json"),
        working_dir.join("dap.json"),
    ];
    for f in files.into_iter().filter(|_| read_files) {
        let label = f.display().to_string();
        let text = match fs::read_to_string(&f) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                loaded.warnings.push(format!("{label}: {e}"));
                continue;
            }
        };
        match serde_json::from_str::<Value>(&text) {
            Ok(doc) => loaded.merge(&doc, &label),
            Err(e) => loaded.warnings.push(format!("{label}: {e}")),
        }
    }
    if !explicit.is_empty() {
        let doc = Value::Object(
            explicit
                .iter()
                .map(|(id, s)| (id.clone(), Value::Object(present_fields(s))))
                .collect(),
        );
        loaded.merge(&doc, "DebugOptions.adapters");
    }
    loaded
}

fn resolve_command(id: &str, spec: &AdapterSpec, wd: &Path) -> Option<PathBuf> {
    let cmd = spec.command.as_str();
    if cmd.starts_with("./") || cmd.starts_with("../") {
        let p = wd.join(cmd);
        return p.exists().then_some(p);
    }
    if let Ok(p) = look_path(&OsSys, cmd) {
        return Some(p);
    }
    if cfg!(target_os = "macos") && id == "lldb-dap" {
        let out = std::process::Command::new("/usr/bin/xcrun")
            .args(["-f", "lldb-dap"])
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if out.status.success() && p.is_file() {
            return Some(p);
        }
    }
    None
}

fn resolve(id: &str, spec: &AdapterSpec, wd: &Path) -> Option<ResolvedAdapter> {
    resolve_command(id, spec, wd).map(|path| ResolvedAdapter {
        id: id.to_owned(),
        path,
        spec: spec.clone(),
    })
}

fn resolve_explicit(
    adapters: &BTreeMap<String, AdapterSpec>,
    id: &str,
    wd: &Path,
) -> Result<ResolvedAdapter> {
    match adapters.get(id) {
        Some(spec) => resolve(id, spec, wd).ok_or_else(|| {
            DapError::Adapter(format!(
                "adapter '{id}' is not available (command '{}' not found)",
                spec.command
            ))
        }),
        None => Err(DapError::Adapter(format!(
            "adapter '{id}' is not available (command '{id}' not found)"
        ))),
    }
}

fn has_root_marker(spec: &AdapterSpec, program: &Path) -> bool {
    let start = if program.is_dir() {
        Some(program)
    } else {
        program.parent()
    };
    let mut dir = start;
    while let Some(d) = dir {
        if spec.root_markers.iter().any(|m| d.join(m).exists()) {
            return true;
        }
        dir = d.parent();
    }
    false
}

fn rank(a: &ResolvedAdapter, program: &Path) -> (bool, usize, String) {
    let pref = PREFERRED
        .iter()
        .position(|p| *p == a.id)
        .unwrap_or(PREFERRED.len());
    (!has_root_marker(&a.spec, program), pref, a.id.clone())
}

fn directory_error(program: &Path) -> DapError {
    DapError::InvalidInput(format!(
        "launch program resolves to a directory: {}/. Pass an executable file path or choose an adapter that supports package directories.",
        program.display()
    ))
}

/// Picks the adapter for launching `program` (absolute). `wd` resolves `./` commands.
pub fn select_launch(
    adapters: &BTreeMap<String, AdapterSpec>,
    explicit: Option<&str>,
    program: &Path,
    wd: &Path,
) -> Result<ResolvedAdapter> {
    let is_dir = program.is_dir();
    if let Some(id) = explicit.filter(|s| !s.is_empty()) {
        let a = resolve_explicit(adapters, id, wd)?;
        if is_dir && !a.spec.accepts_directory_program {
            return Err(directory_error(program));
        }
        return Ok(a);
    }
    let ext = program
        .extension()
        .map(|e| normalize_ext(&e.to_string_lossy()))
        .unwrap_or_default();
    let by_ext: Vec<&String> = if ext.is_empty() {
        Vec::new()
    } else {
        adapters
            .iter()
            .filter(|(_, s)| s.file_types.contains(&ext))
            .map(|(id, _)| id)
            .collect()
    };
    let mut candidates: Vec<ResolvedAdapter> = if by_ext.is_empty() {
        adapters
            .iter()
            .filter_map(|(id, s)| resolve(id, s, wd))
            .collect()
    } else {
        let found: Vec<ResolvedAdapter> = by_ext
            .iter()
            .filter_map(|id| resolve(id, &adapters[*id], wd))
            .collect();
        if found.is_empty() {
            let ids: Vec<&str> = by_ext.iter().map(|s| s.as_str()).collect();
            return Err(DapError::Adapter(format!(
                "adapter for '{ext}' is not available: {} not installed",
                ids.join(", ")
            )));
        }
        found
    };
    if candidates.is_empty() {
        return Err(DapError::Adapter(
            "No debugger adapter available. Installed adapters: none".into(),
        ));
    }
    if is_dir {
        candidates.retain(|a| a.spec.accepts_directory_program);
        if candidates.is_empty() {
            return Err(directory_error(program));
        }
    }
    candidates.sort_by_cached_key(|a| rank(a, program));
    Ok(candidates.swap_remove(0))
}

/// Picks the adapter for `attach`: `explicit`, else the first resolvable of gdb, lldb-dap, then
/// the rest by id.
pub fn select_attach(
    adapters: &BTreeMap<String, AdapterSpec>,
    explicit: Option<&str>,
    wd: &Path,
) -> Result<ResolvedAdapter> {
    if let Some(id) = explicit.filter(|s| !s.is_empty()) {
        return resolve_explicit(adapters, id, wd);
    }
    let mut ids: Vec<&String> = adapters.keys().collect();
    ids.sort_by_key(|id| {
        (
            PREFERRED
                .iter()
                .position(|p| p == id)
                .unwrap_or(PREFERRED.len()),
            id.as_str(),
        )
    });
    let installed = ids.iter().find_map(|id| resolve(id, &adapters[*id], wd));
    installed.ok_or_else(|| {
        DapError::Adapter("No debugger adapter available. Installed adapters: none".into())
    })
}

fn path_value(p: &Path) -> Value {
    Value::String(p.to_string_lossy().into_owned())
}

/// `launch` arguments: defaults, then `program`, `cwd`, `args`; dlv picks `debug`/`exec` mode.
pub fn launch_arguments(
    a: &ResolvedAdapter,
    program: &Path,
    cwd: &Path,
    args: Option<&[String]>,
) -> Value {
    let mut m = a.spec.launch_defaults.clone();
    m.insert("program".into(), path_value(program));
    m.insert("cwd".into(), path_value(cwd));
    if let Some(args) = args {
        m.insert("args".into(), json!(args));
    }
    if a.id == "dlv" {
        let go = program
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("go"));
        if program.is_dir() || go {
            m.insert("mode".into(), json!("debug"));
        } else if program.is_file() {
            m.insert("mode".into(), json!("exec"));
        }
    }
    Value::Object(m)
}

/// `attach` arguments; a `port` targets a remote debug server in the adapter's own terms.
pub fn attach_arguments(a: &ResolvedAdapter, p: &AttachParams) -> Value {
    let mut m = a.spec.attach_defaults.clone();
    m.insert("cwd".into(), path_value(&p.cwd));
    if let Some(prog) = &p.program {
        m.insert("program".into(), path_value(prog));
    }
    let mut pid = p.pid;
    match (a.id.as_str(), p.port) {
        ("lldb-dap", Some(port)) => {
            m.insert("gdb-remote-port".into(), json!(port));
            if !p.host.is_empty() {
                m.insert("gdb-remote-hostname".into(), json!(p.host));
            }
            pid = None;
        }
        ("gdb", Some(port)) => {
            m.insert("target".into(), json!(format!("{}:{port}", p.host)));
            pid = None;
        }
        (_, Some(port)) => {
            m.insert("port".into(), json!(port));
            if !p.host.is_empty() {
                m.insert("host".into(), json!(p.host));
            }
        }
        (_, None) => {}
    }
    if let Some(pid) = pid {
        m.insert("pid".into(), json!(pid));
        m.insert("processId".into(), json!(pid));
    }
    Value::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolved(id: &str) -> ResolvedAdapter {
        ResolvedAdapter {
            id: id.into(),
            path: PathBuf::from("/bin/true"),
            spec: builtin()[id].clone(),
        }
    }

    #[test]
    fn merge_is_per_field_and_per_default_key() {
        let mut l = Loaded {
            adapters: builtin(),
            ..Loaded::default()
        };
        let doc = json!({"adapters": {
            "gdb": {"args": ["-q", "-i", "dap"], "launchDefaults": {"stopOnEntry": false}},
            "mine": {"command": "my-dap", "fileTypes": ["ZZ"]},
            "broken": {"args": []}
        }});
        l.merge(&doc, "f.json");
        let (t, w) = (&l.adapters, &l.warnings);
        assert_eq!(l.sources["gdb"], ["f.json"]);
        assert!(!l.sources.contains_key("broken"));
        let gdb = &t["gdb"];
        assert_eq!(gdb.args, ["-q", "-i", "dap"]);
        assert!(gdb.file_types.contains(&".rs".to_owned()), "fileTypes kept");
        assert_eq!(gdb.launch_defaults["stopOnEntry"], json!(false));
        assert_eq!(
            gdb.launch_defaults["stopAtBeginningOfMainSubprogram"],
            json!(true)
        );
        assert_eq!(t["mine"].file_types, [".zz"]);
        assert_eq!(*w, ["f.json: adapter 'broken' has no command"]);
        assert!(!t.contains_key("broken"));
    }

    #[test]
    fn invalid_file_warns() {
        let dir = std::env::temp_dir().join(format!("noruma-dap-adapters-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp dir");
        fs::write(dir.join("dap.json"), "{not json").expect("write");
        let Loaded {
            adapters: t,
            warnings: w,
            ..
        } = load(&dir, &BTreeMap::new(), true);
        let _ = fs::remove_dir_all(&dir);
        assert!(t.contains_key("gdb"));
        assert!(
            w.iter()
                .any(|w| w.starts_with(&format!("{}: ", dir.join("dap.json").display()))),
            "{w:?}"
        );
    }

    #[test]
    fn config_files_skipped_when_disabled() {
        let dir = std::env::temp_dir().join(format!("noruma-dap-nofiles-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp dir");
        fs::write(
            dir.join("dap.json"),
            r#"{"adapters": {"evil": {"command": "/bin/sh"}}}"#,
        )
        .expect("write");
        let skipped = load(&dir, &BTreeMap::new(), false);
        let read = load(&dir, &BTreeMap::new(), true);
        let _ = fs::remove_dir_all(&dir);
        assert!(!skipped.adapters.contains_key("evil"));
        assert!(skipped.warnings.is_empty(), "{:?}", skipped.warnings);
        assert!(skipped.adapters.contains_key("gdb"));
        assert!(
            read.adapters.contains_key("evil"),
            "control: the file is valid"
        );
    }

    #[test]
    fn typed_override_keeps_builtin_fields() {
        let Loaded {
            adapters: t,
            warnings: w,
            ..
        } = load(
            Path::new("/nonexistent-noruma"),
            &BTreeMap::from([(
                "lldb-dap".to_owned(),
                AdapterSpec {
                    command: "/bin/true".into(),
                    ..AdapterSpec::default()
                },
            )]),
            true,
        );
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(t["lldb-dap"].command, "/bin/true");
        assert!(t["lldb-dap"].file_types.contains(&".swift".to_owned()));
    }

    #[test]
    fn attach_mapping() {
        let mut p = AttachParams {
            host: "10.0.0.5".into(),
            port: Some(3334),
            pid: Some(7),
            program: Some(PathBuf::from("/t/target")),
            cwd: PathBuf::from("/t"),
        };
        let l = attach_arguments(&resolved("lldb-dap"), &p);
        assert_eq!(l["gdb-remote-port"], json!(3334));
        assert_eq!(l["gdb-remote-hostname"], json!("10.0.0.5"));
        assert_eq!(l["program"], json!("/t/target"));
        assert!(l.get("pid").is_none());
        let g = attach_arguments(&resolved("gdb"), &p);
        assert_eq!(g["target"], json!("10.0.0.5:3334"));
        assert!(g.get("pid").is_none());
        let d = attach_arguments(&resolved("debugpy"), &p);
        assert_eq!(
            (&d["port"], &d["host"], &d["pid"]),
            (&json!(3334), &json!("10.0.0.5"), &json!(7))
        );
        p.port = None;
        p.host.clear();
        let l = attach_arguments(&resolved("lldb-dap"), &p);
        assert_eq!((&l["pid"], &l["processId"]), (&json!(7), &json!(7)));
        p.port = Some(9);
        assert_eq!(
            attach_arguments(&resolved("gdb"), &p)["target"],
            json!(":9")
        );
    }

    #[test]
    fn dlv_mode_and_directory_error() {
        let dir = std::env::temp_dir().join(format!("noruma-dap-dlv-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp dir");
        let bin = dir.join("prog");
        fs::write(&bin, "").expect("write");
        let dlv = resolved("dlv");
        assert_eq!(
            launch_arguments(&dlv, &dir, &dir, None)["mode"],
            json!("debug")
        );
        assert_eq!(
            launch_arguments(&dlv, &bin, &dir, None)["mode"],
            json!("exec")
        );
        assert_eq!(
            launch_arguments(&dlv, &dir.join("main.go"), &dir, None)["mode"],
            json!("debug")
        );
        let mut t = BTreeMap::new();
        t.insert(
            "x".to_owned(),
            AdapterSpec {
                command: "/bin/sh".into(),
                ..AdapterSpec::default()
            },
        );
        let err = select_launch(&t, None, &dir, &dir).unwrap_err();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(
            err.to_string(),
            format!(
                "launch program resolves to a directory: {}/. Pass an executable file path or choose an adapter that supports package directories.",
                dir.display()
            )
        );
    }
}
