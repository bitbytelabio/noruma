//! Host-supplied closures, pipeline nodes, and truncation tests.

use std::sync::{Arc, Mutex};

use noruma_noa::{
    Config, CoreMessage, NoaContentType, NodeIO, PipelineContext, PipelineNode,
    is_message_protected, run_pipeline, truncate_large_tool_outputs,
};

#[test]
fn host_predicate_protects_tools() {
    let mut cfg = Config::new(200_000);
    cfg.is_tool_protected = Some(Arc::new(|n| n == "Custom"));
    let m = |tool: &str| CoreMessage {
        tool_name: tool.into(),
        ..CoreMessage::default()
    };
    assert!(is_message_protected(&m("Custom"), &cfg));
    assert!(!is_message_protected(&m("Other"), &cfg));
    assert!(is_message_protected(&m("Compress"), &cfg));
}

struct Node {
    name: &'static str,
    on: bool,
    trace: Arc<Mutex<Vec<&'static str>>>,
}

impl PipelineNode for Node {
    fn name(&self) -> &str {
        self.name
    }
    fn enabled(&self, _: &NodeIO, _: &PipelineContext) -> bool {
        self.on
    }
    fn run(&self, mut io: NodeIO, _: &PipelineContext) -> NodeIO {
        self.trace.lock().expect("trace").push(self.name);
        io.messages.push(CoreMessage {
            id: self.name.into(),
            content_type: NoaContentType::Text,
            ..CoreMessage::default()
        });
        io
    }
}

#[test]
fn pipeline_runs_enabled_nodes_in_order() {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let node = |name, on| {
        Box::new(Node {
            name,
            on,
            trace: trace.clone(),
        }) as Box<dyn PipelineNode>
    };
    let nodes = [node("a", true), node("b", false), node("c", true)];
    let io = run_pipeline(&nodes, NodeIO::default(), &PipelineContext::default());
    assert_eq!(*trace.lock().expect("trace"), ["a", "c"]);
    let ids: Vec<_> = io.messages.into_iter().map(|m| m.id).collect();
    assert_eq!(ids, ["a", "c"]);
}

#[test]
fn truncation_preserves_head_and_tail_chars() {
    let mut text = "a".repeat(5000);
    text.push_str(&"é".repeat(5000));
    let msgs = [CoreMessage {
        id: "t".into(),
        content_type: NoaContentType::ToolResult,
        text,
        ..CoreMessage::default()
    }];
    let mut cfg = Config::new(10_000);
    cfg.preserve_recent_messages = 0;
    let res = truncate_large_tool_outputs(&msgs, 10_000, &cfg, None);
    assert_eq!(res.truncated_count, 1);
    let out = &res.messages[0].text;
    assert!(out.starts_with(&"a".repeat(2000)));
    assert!(out.ends_with(&"é".repeat(2000)));
}
