//! The `Debug` tool: schema, input decoding, permissions, and dispatch to [`DebugManager`].

use std::sync::Arc;

use noruma_llm::context::errorf as ctx_errorf;
use noruma_permission::pipeline as permission;
use noruma_tool::schema::{Schema, Value, any_strings, map, prop, s};
use noruma_tool::tool::{Spec, Tool, build, constant, errorf, run_fn, text};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::session::DebugManager;

const DESCRIPTION: &str = "Debugger via the Debug Adapter Protocol (lldb-dap, gdb, debugpy, dlv, rdbg, or dap.json adapters): launch or attach (local pid, or remote gdbserver/lldb-server/debugserver host:port), breakpoints, stepping, stack, variables, memory, disassembly. Coordinates with IDA: ida_setup, load_symbols, then ida:<name> references. One session at a time.";

const ACTIONS: [&str; 31] = [
    "launch",
    "attach",
    "set_breakpoint",
    "remove_breakpoint",
    "set_instruction_breakpoint",
    "remove_instruction_breakpoint",
    "data_breakpoint_info",
    "set_data_breakpoint",
    "remove_data_breakpoint",
    "continue",
    "step_over",
    "step_in",
    "step_out",
    "pause",
    "evaluate",
    "stack_trace",
    "threads",
    "scopes",
    "variables",
    "disassemble",
    "read_memory",
    "write_memory",
    "modules",
    "loaded_sources",
    "custom_request",
    "output",
    "terminate",
    "sessions",
    "load_symbols",
    "rebase",
    "ida_setup",
];

/// Actions that never change debuggee or filesystem state; auto-allowed.
pub(crate) const READ_ACTIONS: [&str; 12] = [
    "output",
    "threads",
    "stack_trace",
    "scopes",
    "variables",
    "disassemble",
    "read_memory",
    "loaded_sources",
    "modules",
    "sessions",
    "load_symbols",
    "rebase",
];

const IDA_REF: &str = "accepts ida:<name>[+off] / ida:<module>!<name> after load_symbols";

/// Decoded `Debug` input.
#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub(crate) struct DebugIn {
    pub action: String,
    pub program: Option<String>,
    pub adapter: Option<String>,
    pub cwd: Option<String>,
    pub file: Option<String>,
    pub function: Option<String>,
    pub name: Option<String>,
    pub condition: Option<String>,
    pub hit_condition: Option<String>,
    pub expression: Option<String>,
    pub context: Option<String>,
    pub memory_reference: Option<String>,
    pub instruction_reference: Option<String>,
    pub data: Option<String>,
    pub data_id: Option<String>,
    pub access_type: Option<String>,
    pub command: Option<String>,
    pub host: Option<String>,
    pub path: Option<String>,
    pub module: Option<String>,
    pub base: Option<String>,
    pub address: Option<String>,
    pub args: Option<Vec<String>>,
    pub line: Option<i64>,
    pub frame_id: Option<i64>,
    pub scope_id: Option<i64>,
    pub variable_ref: Option<i64>,
    pub pid: Option<i64>,
    pub port: Option<i64>,
    pub levels: Option<i64>,
    pub instruction_count: Option<i64>,
    pub instruction_offset: Option<i64>,
    pub count: Option<i64>,
    pub offset: Option<i64>,
    pub start_module: Option<i64>,
    pub module_count: Option<i64>,
    pub timeout: Option<i64>,
    pub resolve_symbols: Option<bool>,
    pub allow_partial: Option<bool>,
}

fn lenient(input: &RawValue) -> DebugIn {
    serde_json::from_str(input.get()).unwrap_or_default()
}

fn permission_detail(p: &DebugIn) -> String {
    let opt = |v: Option<&str>| v.map(|s| format!(" {s}")).unwrap_or_default();
    match p.action.as_str() {
        "launch" => opt(p.program.as_deref()),
        "attach" => match (p.pid, p.port) {
            (Some(pid), _) => format!(" pid {pid}"),
            (None, Some(port)) => format!(" {}:{port}", p.host.as_deref().unwrap_or("")),
            (None, None) => String::new(),
        },
        "evaluate" => opt(p.expression.as_deref()),
        "write_memory" => opt(p.memory_reference.as_deref()),
        "custom_request" => opt(p.command.as_deref()),
        _ => String::new(),
    }
}

fn schema() -> Schema {
    let ida_ref = |d: &str| format!("{d}; {IDA_REF}");
    let strings: [(&str, String); 21] = [
        (
            "program",
            "launch: executable, script, or package directory".into(),
        ),
        (
            "adapter",
            "adapter id (gdb, lldb-dap, debugpy, dlv, rdbg, or from dap.json)".into(),
        ),
        ("cwd", "working directory for launch/attach".into()),
        (
            "file",
            "source file for set_breakpoint/remove_breakpoint".into(),
        ),
        (
            "function",
            "function name for set_breakpoint/remove_breakpoint".into(),
        ),
        (
            "name",
            "variable or expression name for data_breakpoint_info".into(),
        ),
        ("condition", "breakpoint condition expression".into()),
        ("hit_condition", "breakpoint hit-count condition".into()),
        (
            "expression",
            "evaluate: expression; custom_request: JSON object of arguments".into(),
        ),
        (
            "context",
            "evaluate context: repl (default), watch, hover, clipboard".into(),
        ),
        (
            "memory_reference",
            ida_ref("memory address for disassemble/read_memory/write_memory"),
        ),
        (
            "instruction_reference",
            ida_ref("instruction address for instruction breakpoints"),
        ),
        ("data", "write_memory: base64 bytes".into()),
        (
            "data_id",
            "data breakpoint id from data_breakpoint_info".into(),
        ),
        ("access_type", "data breakpoint access type".into()),
        ("command", "custom_request: DAP command name".into()),
        ("host", "attach: remote debug server host".into()),
        ("path", "load_symbols: IDA symbol map JSON path".into()),
        ("module", "load_symbols: module name override".into()),
        (
            "base",
            "load_symbols: runtime base address (hex), bypassing module lookup".into(),
        ),
        (
            "address",
            ida_ref("rebase: runtime hex address or IDA reference"),
        ),
    ];
    let ints: [(&str, &str); 14] = [
        ("line", "1-based source line"),
        ("frame_id", "stack frame id (default: current stop frame)"),
        ("scope_id", "scope variablesReference from scopes"),
        ("variable_ref", "variablesReference to expand"),
        ("pid", "attach: local process id"),
        (
            "port",
            "remote debug server port (gdbserver/lldb-server/debugserver)",
        ),
        ("levels", "stack_trace: max frames"),
        ("instruction_count", "disassemble: instructions to return"),
        (
            "instruction_offset",
            "disassemble: instruction offset from the reference",
        ),
        ("count", "read_memory: bytes to read"),
        (
            "offset",
            "byte offset from the memory/instruction reference",
        ),
        ("start_module", "modules: first module index"),
        ("module_count", "modules: number of modules"),
        ("timeout", "seconds to wait (5-300, default 30)"),
    ];
    let mut props = map([(
        "action",
        Value::Object(map([
            ("type", s("string")),
            ("enum", any_strings(&ACTIONS)),
            ("description", s("debugger operation")),
        ])),
    )]);
    for (k, d) in strings {
        props.insert(k.to_owned(), prop("string", &d));
    }
    if let Some(Value::Object(a)) = props.get_mut("access_type") {
        a.insert("enum".into(), any_strings(&["read", "write", "readWrite"]));
    }
    props.insert(
        "args".into(),
        Value::Object(map([
            ("type", s("array")),
            ("items", Value::Object(map([("type", s("string"))]))),
            ("description", s("launch: program arguments")),
        ])),
    );
    for (k, d) in ints {
        props.insert(k.to_owned(), prop("integer", d));
    }
    props.insert(
        "resolve_symbols".into(),
        prop("boolean", "disassemble: ask the adapter to resolve symbols"),
    );
    props.insert(
        "allow_partial".into(),
        prop("boolean", "write_memory: allow a partial write"),
    );
    map([
        ("type", s("object")),
        ("properties", Value::Object(props)),
        ("required", any_strings(&["action"])),
    ])
}

/// Builds the `Debug` tool bound to `m`.
pub(crate) fn new_debug_tool(m: Arc<DebugManager>) -> Tool {
    let checker = Arc::clone(&m);
    build(Spec {
        name: "Debug".into(),
        description: DESCRIPTION.into(),
        prompt: String::new(),
        schema: Some(schema()),
        read_only: Some(Arc::new(|input: &RawValue| {
            READ_ACTIONS.contains(&lenient(input).action.as_str())
        })),
        concurrent: constant(false),
        permissions: Some(Arc::new(move |_, input, pc| {
            let p = lenient(input);
            if READ_ACTIONS.contains(&p.action.as_str()) {
                return permission::allowed();
            }
            let note = if matches!(p.action.as_str(), "launch" | "attach") {
                checker.adapter_note(&pc.working_dir, &p)
            } else {
                String::new()
            };
            permission::ask_user(&format!(
                "debug {}{}{note}",
                p.action,
                permission_detail(&p)
            ))
        })),
        run: run_fn(move |ctx, input, tc| {
            let m = Arc::clone(&m);
            Box::pin(async move {
                let p: DebugIn =
                    serde_json::from_str(input.get()).map_err(|e| ctx_errorf(e.to_string()))?;
                Ok(match m.call(ctx, tc, p).await {
                    Ok(out) => text(out),
                    Err(e) => errorf(format!("Error: {e}")),
                })
            })
        }),
        raw_input: false,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use noruma_tool::schema::validate_input;

    use super::*;

    fn input(js: &str) -> DebugIn {
        serde_json::from_str(js).unwrap()
    }

    #[test]
    fn permission_detail_variants() {
        let cases = [
            (r#"{"action":"launch","program":"/bin/ls"}"#, " /bin/ls"),
            (r#"{"action":"launch"}"#, ""),
            (r#"{"action":"attach","pid":42,"port":1}"#, " pid 42"),
            (r#"{"action":"attach","host":"h","port":1234}"#, " h:1234"),
            (r#"{"action":"attach","port":1234}"#, " :1234"),
            (r#"{"action":"attach"}"#, ""),
            (r#"{"action":"evaluate","expression":"1+1"}"#, " 1+1"),
            (
                r#"{"action":"write_memory","memory_reference":"0x10"}"#,
                " 0x10",
            ),
            (r#"{"action":"custom_request","command":"foo"}"#, " foo"),
            (r#"{"action":"continue","program":"/bin/ls"}"#, ""),
            (r#"{"action":"launch","program":""}"#, " "),
        ];
        for (js, want) in cases {
            assert_eq!(permission_detail(&input(js)), want, "{js}");
        }
    }

    #[test]
    fn lenient_type_error_fails_closed() {
        let raw = RawValue::from_string(r#"{"action":"stack_trace","levels":"3"}"#.into()).unwrap();
        let p = lenient(&raw);
        assert_eq!(
            p.action, "",
            "a type error must decode to the default input"
        );
        assert!(!READ_ACTIONS.contains(&p.action.as_str()));
    }

    #[test]
    fn action_tables_consistent() {
        let all: BTreeSet<&str> = ACTIONS.into_iter().collect();
        assert_eq!(all.len(), ACTIONS.len(), "ACTIONS has duplicates");
        let read: BTreeSet<&str> = READ_ACTIONS.into_iter().collect();
        assert_eq!(
            read.len(),
            READ_ACTIONS.len(),
            "READ_ACTIONS has duplicates"
        );
        assert!(read.is_subset(&all), "READ_ACTIONS must be valid actions");
        let mutating: BTreeSet<&str> = all.difference(&read).copied().collect();
        let want: BTreeSet<&str> = [
            "launch",
            "attach",
            "set_breakpoint",
            "remove_breakpoint",
            "set_instruction_breakpoint",
            "remove_instruction_breakpoint",
            "data_breakpoint_info",
            "set_data_breakpoint",
            "remove_data_breakpoint",
            "continue",
            "step_over",
            "step_in",
            "step_out",
            "pause",
            "evaluate",
            "write_memory",
            "custom_request",
            "terminate",
            "ida_setup",
        ]
        .into_iter()
        .collect();
        assert_eq!(mutating, want);
    }

    #[test]
    fn schema_matches_input_fields() {
        let sc = schema();
        let Some(Value::Object(props)) = sc.get("properties") else {
            panic!("schema has no properties");
        };
        assert_eq!(props.len(), 39);
        for (key, p) in props {
            if key == "action" {
                continue;
            }
            let sample = match p["type"].as_str() {
                Some("string") => Value::from("x"),
                Some("integer") => Value::from(1),
                Some("boolean") => Value::Bool(true),
                Some("array") => Value::Array(Vec::new()),
                other => panic!("{key}: unexpected type {other:?}"),
            };
            let mut obj = serde_json::Map::new();
            obj.insert(key.clone(), sample);
            let d: DebugIn = serde_json::from_value(Value::Object(obj)).unwrap();
            let dbg = format!("{d:?}");
            assert!(
                dbg.contains(&format!("{key}: Some(")),
                "schema property {key} does not map to a DebugIn field: {dbg}"
            );
        }
    }

    #[test]
    fn schema_validation() {
        let sc = schema();
        assert_eq!(
            validate_input(Some(&sc), r#"{"action":"launch","line":"x"}"#),
            Err("line: expected integer".into())
        );
        assert_eq!(
            validate_input(Some(&sc), "{}"),
            Err("input: missing required property \"action\"".into())
        );
        assert_eq!(
            sc["properties"]["access_type"]["enum"],
            serde_json::json!(["read", "write", "readWrite"])
        );
    }
}
