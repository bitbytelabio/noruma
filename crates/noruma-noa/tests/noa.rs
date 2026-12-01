//! Host-supplied closures, pipeline nodes, archive rendering, and truncation tests.

use std::sync::{Arc, Mutex};

use noruma_noa::types::{CT_TEXT, CT_TOOL_RESULT};
use noruma_noa::{
    ArchiveEntry, ArchiveRenderInput, CoreMessage, NodeIO, PipelineContext, PipelineNode,
    TokenCountFn, count_message_tokens, default_config, default_count_tokens, estimate_tokens_fast,
    is_message_protected, render_archive, run_pipeline, truncate_large_tool_outputs,
};

#[test]
fn injected_counter_is_used() {
    let m = CoreMessage {
        text: "hello world".into(),
        ..CoreMessage::default()
    };
    let count: TokenCountFn = Arc::new(|_| 99);
    assert_eq!(count_message_tokens(&m, Some(&count)), 99);
    assert_eq!(count_message_tokens(&m, None), 3);
}

#[test]
fn host_predicate_protects_tools() {
    let mut cfg = default_config(200_000);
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
        io.messages.get_or_insert_with(Vec::new).push(CoreMessage {
            id: self.name.into(),
            content_type: CT_TEXT.into(),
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
    let ids: Vec<_> = io
        .messages
        .unwrap_or_default()
        .into_iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, ["a", "c"]);
}

#[test]
fn archive_renders_tool_output_verbatim() {
    let body = "a".repeat(400);
    assert_eq!(default_count_tokens(&body), 100);
    assert_eq!(estimate_tokens_fast(&body), 100);
    let m = CoreMessage {
        content_type: CT_TOOL_RESULT.into(),
        tool_name: "Bash".into(),
        text: body.clone(),
        ..CoreMessage::default()
    };
    let archive = render_archive(&ArchiveRenderInput {
        block_id: "b1".into(),
        entries: Some(vec![ArchiveEntry {
            message: Some(Box::new(m)),
            r#ref: "m00001".into(),
            ..ArchiveEntry::default()
        }]),
        ..ArchiveRenderInput::default()
    });
    assert!(archive.contains(&body));
}

#[test]
fn truncation_preserves_head_and_tail_chars() {
    let mut text = "a".repeat(5000);
    text.push_str(&"é".repeat(5000));
    let msgs = [CoreMessage {
        id: "t".into(),
        content_type: CT_TOOL_RESULT.into(),
        text,
        ..CoreMessage::default()
    }];
    let mut cfg = default_config(10_000);
    cfg.preserve_recent_messages = 0;
    let res = truncate_large_tool_outputs(Some(&msgs), 10_000, &cfg, None);
    assert_eq!(res.truncated_count, 1);
    let out = &res.messages.expect("truncated")[0].text;
    assert!(out.starts_with(&"a".repeat(2000)));
    assert!(out.ends_with(&"é".repeat(2000)));
}
