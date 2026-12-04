//! Test helpers: a scratch working directory, a tool-call shim, and a scripted provider.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::StreamExt as _;
use futures::future::BoxFuture;
use noruma_llm::context::{BoxStream, Ctx, Error, errorf};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{CompletionRequest, Message, ROLE_ASSISTANT, StreamEvent, text_block};
use serde_json::value::RawValue;

use crate::tool::{Tool, ToolContext, ToolResult};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// A fresh directory under the system temp dir, removed on drop.
pub struct TestDir {
    pub root: PathBuf,
}

impl TestDir {
    pub fn new(name: &str) -> TestDir {
        let root = std::env::temp_dir().join(format!(
            "noruma-tool-{name}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("create test dir");
        TestDir { root }
    }

    pub fn path(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    pub fn write(&self, rel: &str, body: impl AsRef<[u8]>) {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(p, body).expect("write fixture");
    }

    pub fn read(&self, rel: &str) -> String {
        std::fs::read_to_string(self.path(rel)).expect("read fixture")
    }

    pub fn exists(&self, rel: &str) -> bool {
        self.path(rel).exists()
    }

    pub fn tc(&self) -> ToolContext {
        ToolContext {
            working_dir: self.root.to_string_lossy().into_owned(),
            ..ToolContext::default()
        }
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Calls `tool` with `input` in `dir`.
pub async fn call(tool: &Tool, dir: &TestDir, input: serde_json::Value) -> ToolResult {
    let raw = RawValue::from_string(input.to_string()).expect("json input");
    let tc = dir.tc();
    tool.call(&Ctx::background(), &raw, Some(&tc))
        .await
        .expect("tool call")
}

type Reply = dyn Fn(&CompletionRequest) -> Result<String, String> + Send + Sync;

/// Provider whose replies come from a closure over the request.
pub struct FakeProvider {
    reply: Box<Reply>,
    pub requests: Mutex<Vec<CompletionRequest>>,
}

impl FakeProvider {
    pub fn new(
        reply: impl Fn(&CompletionRequest) -> Result<String, String> + Send + Sync + 'static,
    ) -> FakeProvider {
        FakeProvider {
            reply: Box::new(reply),
            requests: Mutex::new(Vec::new()),
        }
    }
}

impl Provider for FakeProvider {
    fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
        futures::stream::iter(vec![Err(errorf("FakeProvider does not stream"))]).boxed()
    }

    fn complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, Error>> {
        let out = (self.reply)(&req);
        self.requests.lock().expect("requests lock").push(req);
        Box::pin(async move {
            let text = out.map_err(errorf)?;
            Ok(Completion {
                message: Message::new(ROLE_ASSISTANT, vec![text_block(text)]),
                stop_reason: "end_turn".into(),
                ..Completion::default()
            })
        })
    }
}
