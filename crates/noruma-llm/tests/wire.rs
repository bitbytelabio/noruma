//! What the providers send and read, against a transport that answers from a script.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use futures::StreamExt as _;
use http::HeaderMap;
use noruma_llm::context::{BoxFuture, Ctx, HttpClient, Request, Response, RoundTripper};
use noruma_llm::types::raw_json_or_empty;
use noruma_llm::{
    Accumulator, Completion, CompletionRequest, ContentBlock, LlmError, Message, Provider,
    ProviderConfig, ProviderFormat, Result, RetryPolicy, Role, StaticKeyPool, ThinkingLevel, Usage,
};
use serde_json::{Value, json};

type Answer = Box<dyn Fn(&Value) -> (u16, String) + Send + Sync>;

/// Answers each request with what `answer` makes of its body, and keeps the requests.
struct Script {
    answer: Answer,
    seen: Mutex<Vec<(String, Value)>>,
}

impl Script {
    fn new(answer: impl Fn(&Value) -> (u16, String) + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            answer: Box::new(answer),
            seen: Mutex::default(),
        })
    }

    /// Always answers 200 with `body`.
    fn ok(body: &str) -> Arc<Self> {
        let body = body.to_owned();
        Self::new(move |_| (200, body.clone()))
    }

    fn bodies(&self) -> Vec<Value> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|r| r.1.clone())
            .collect()
    }
}

impl RoundTripper for Script {
    fn round_trip<'a>(&'a self, _ctx: &'a Ctx, req: Request) -> BoxFuture<'a, Result<Response>> {
        let body: Value = serde_json::from_slice(&req.body).expect("a JSON body");
        let (status, text) = (self.answer)(&body);
        self.seen.lock().unwrap().push((req.url.to_string(), body));
        Box::pin(async move {
            Ok(Response {
                status,
                header: HeaderMap::new(),
                body: futures::stream::once(async move { Ok(Bytes::from(text)) }).boxed(),
            })
        })
    }
}

fn config(format: ProviderFormat, model: &str, transport: Arc<dyn RoundTripper>) -> ProviderConfig {
    ProviderConfig {
        base_url: Some("http://127.0.0.1".into()),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(transport)),
        retries: RetryPolicy::Disabled,
        empty_response_retries: RetryPolicy::Disabled,
        ..ProviderConfig::new(format, model)
    }
}

fn provider(format: ProviderFormat, model: &str, script: &Arc<Script>) -> Arc<dyn Provider> {
    config(format, model, Arc::clone(script) as _)
        .build()
        .expect("provider builds")
}

fn ask(messages: Vec<Message>) -> CompletionRequest {
    CompletionRequest {
        messages,
        ..Default::default()
    }
}

fn hi() -> CompletionRequest {
    ask(vec![Message::user_text("hi")])
}

async fn stream(p: &Arc<dyn Provider>, req: CompletionRequest) -> Result<Completion> {
    let mut events = p.stream(&Ctx::background(), req);
    let mut acc = Accumulator::new();
    while let Some(ev) = events.next().await {
        acc.add_owned(ev?);
    }
    let (message, stop_reason, usage) = acc.finish();
    Ok(Completion {
        message,
        stop_reason,
        usage,
    })
}

const ANTHROPIC_OK: &str =
    r#"{"type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}"#;

// ---------------------------------------------------------------- usage

/// The Messages API declares the input counts of a `message_delta` and every cache count
/// nullable; proxies send `null` for what they do not know.
#[tokio::test]
async fn null_token_counts_lose_neither_the_answer_nor_the_other_counts() {
    let anthropic = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"cache_read_input_tokens\":3,\"cache_creation_input_tokens\":null,\"output_tokens\":1}}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":null,\"cache_read_input_tokens\":null,\"output_tokens\":9}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let openai = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":null}}}\n\n",
        "data: [DONE]\n\n",
    );
    let responses = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"input_tokens_details\":{\"cached_tokens\":null},\"output_tokens\":9}}}\n\n",
    );
    let gemini = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":9,\"thoughtsTokenCount\":null}}\n\n";
    for (format, sse, cached) in [
        (ProviderFormat::Anthropic, anthropic, 3),
        (ProviderFormat::OpenAi, openai, 0),
        (ProviderFormat::OpenAiResponses, responses, 0),
        (ProviderFormat::Gemini, gemini, 0),
    ] {
        let got = stream(&provider(format, "m", &Script::ok(sse)), hi()).await;
        let got = got.unwrap_or_else(|e| panic!("{format}: {e}"));
        assert_eq!(got.message.text(), "ok", "{format}");
        assert_eq!(got.stop_reason, "end_turn", "{format}");
        let want = Usage {
            input_tokens: 10,
            output_tokens: 9,
            cache_read_tokens: cached,
            cache_write_tokens: 0,
        };
        assert_eq!(got.usage, want, "{format}");
    }

    let whole = r#"{"type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":7,"cache_creation_input_tokens":null,"output_tokens":9}}"#;
    let p = provider(ProviderFormat::Anthropic, "m", &Script::ok(whole));
    let got = p.complete(&Ctx::background(), hi()).await.unwrap();
    assert_eq!((got.usage.input_tokens, got.usage.output_tokens), (7, 9));
}

/// Kimi reports what a request wrote to the cache next to what it read.
#[tokio::test]
async fn openai_cache_writes_are_counted() {
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":373,\"completion_tokens\":93,\"prompt_tokens_details\":{\"cached_tokens\":100,\"cache_write_tokens\":256}}}\n\n",
        "data: [DONE]\n\n",
    );
    let p = provider(ProviderFormat::OpenAi, "m", &Script::ok(sse));
    let want = Usage {
        input_tokens: 373,
        output_tokens: 93,
        cache_read_tokens: 100,
        cache_write_tokens: 256,
    };
    assert_eq!(stream(&p, hi()).await.unwrap().usage, want);
}

/// "One or more `message_delta` events" carry the output count so far, not an increment.
#[tokio::test]
async fn the_running_output_count_of_several_message_deltas_is_not_summed() {
    let sse = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":40}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":45}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let p = provider(ProviderFormat::Anthropic, "m", &Script::ok(sse));
    assert_eq!(stream(&p, hi()).await.unwrap().usage.output_tokens, 45);
}

// ---------------------------------------------------------------- reading

/// Some OpenAI-compatible endpoints send every parallel call under index 0.
#[tokio::test]
async fn parallel_calls_under_one_index_stay_apart() {
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"Read\",\"arguments\":\"{\\\"p\\\":\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"arguments\":\"1}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c2\",\"function\":{\"name\":\"Glob\",\"arguments\":\"{\\\"q\\\":2}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n",
    );
    let got = stream(
        &provider(ProviderFormat::OpenAi, "m", &Script::ok(sse)),
        hi(),
    )
    .await;
    let want = [("c1", "Read", r#"{"p":1}"#), ("c2", "Glob", r#"{"q":2}"#)]
        .map(|(id, name, args)| ContentBlock::tool_use(id, name, Some(raw_json_or_empty(args))));
    assert_eq!(got.unwrap().message.blocks(), want);
}

/// DeepSeek: the request "was interrupted"; the answer so far is not the answer.
#[tokio::test]
async fn an_interrupted_generation_is_an_error() {
    for reason in ["insufficient_system_resource", "aborted", "error"] {
        let sse = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"half an\"}},\"finish_reason\":\"{reason}\"}}]}}\n\ndata: [DONE]\n\n"
        );
        let p = provider(ProviderFormat::OpenAi, "m", &Script::ok(&sse));
        let err = stream(&p, hi()).await.expect_err(reason);
        assert!(err.to_string().contains(reason), "{err}");

        let whole = format!(
            r#"{{"choices":[{{"message":{{"content":"half an"}},"finish_reason":"{reason}"}}]}}"#
        );
        let p = provider(ProviderFormat::OpenAi, "m", &Script::ok(&whole));
        p.complete(&Ctx::background(), hi())
            .await
            .expect_err(reason);
    }
}

/// Accepts the request, sends `first` if any, then nothing, and never closes.
struct Silent {
    first: Option<&'static str>,
}

impl RoundTripper for Silent {
    fn round_trip<'a>(&'a self, _ctx: &'a Ctx, _req: Request) -> BoxFuture<'a, Result<Response>> {
        Box::pin(async move {
            let Some(first) = self.first else {
                return std::future::pending().await;
            };
            let sent = futures::stream::iter([Ok(Bytes::from_static(first.as_bytes()))]);
            Ok(Response {
                status: 200,
                header: HeaderMap::new(),
                body: sent.chain(futures::stream::pending()).boxed(),
            })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn an_endpoint_that_goes_silent_is_given_up_on() {
    let delta = "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n";
    for first in [None, Some(delta)] {
        let transport = Arc::new(Silent { first });
        let p = config(ProviderFormat::Anthropic, "m", transport)
            .build()
            .unwrap();
        for complete in [false, true] {
            let call = async {
                if complete {
                    p.complete(&Ctx::background(), hi()).await
                } else {
                    stream(&p, hi()).await
                }
            };
            let err = tokio::time::timeout(Duration::from_secs(3600), call)
                .await
                .expect("the call ends by itself")
                .unwrap_err();
            assert!(err.to_string().contains("no data"), "{err}");
        }
    }
}

/// A slow self-hosted model gets the time it was configured to need.
#[tokio::test(start_paused = true)]
async fn a_longer_idle_timeout_is_waited_for() {
    let p = ProviderConfig {
        idle_timeout: Some(Duration::from_secs(7200)),
        ..config(
            ProviderFormat::OpenAi,
            "m",
            Arc::new(Silent { first: None }),
        )
    }
    .build()
    .unwrap();
    let start = tokio::time::Instant::now();
    let err = stream(&p, hi()).await.unwrap_err();
    assert!(
        err.to_string().contains("no data received for 7200 s"),
        "{err}"
    );
    assert_eq!(start.elapsed().as_secs(), 7200);
}

/// One rate-limited key must not lock every other caller out while it cools.
#[tokio::test]
async fn a_rate_limited_key_stays_usable_for_the_next_call() {
    let calls = AtomicUsize::new(0);
    let script = Script::new(move |_| match calls.fetch_add(1, Ordering::SeqCst) {
        0 => (429, "slow down".into()),
        _ => (200, ANTHROPIC_OK.into()),
    });
    let mut cfg = config(ProviderFormat::Anthropic, "m", Arc::clone(&script) as _);
    cfg.credentials = Some(StaticKeyPool::new(vec![("1".into(), "k".into())]));
    let p = cfg.build().unwrap();
    let err = p.complete(&Ctx::background(), hi()).await.unwrap_err();
    assert_eq!(err.as_http_status().map(|h| h.status), Some(429));
    let next = p.complete(&Ctx::background(), hi()).await;
    assert_eq!(next.expect("the limit is over").message.text(), "ok");
}

// ---------------------------------------------------------------- request

#[tokio::test]
async fn the_requests_own_model_is_asked() {
    for format in [
        ProviderFormat::Anthropic,
        ProviderFormat::OpenAi,
        ProviderFormat::OpenAiResponses,
        ProviderFormat::OpenAiCodex,
        ProviderFormat::Gemini,
    ] {
        let script = Script::ok("{}");
        let mut req = hi();
        req.model = Some("other".into());
        // The empty answer may be an error; only what was sent matters.
        let _ = provider(format, "configured", &script)
            .complete(&Ctx::background(), req)
            .await;
        let seen = script.seen.lock().unwrap();
        let (url, body) = &seen[0];
        if format == ProviderFormat::Gemini {
            assert!(url.contains("/models/other:"), "{url}");
        } else {
            assert_eq!(body["model"], "other", "{format}");
        }
    }
}

async fn sent_to_claude(
    model: &str,
    level: Option<ThinkingLevel>,
    req: CompletionRequest,
) -> Value {
    let script = Script::ok(ANTHROPIC_OK);
    let mut cfg = config(ProviderFormat::Anthropic, model, Arc::clone(&script) as _);
    cfg.thinking_level = level;
    let p = cfg.build().unwrap();
    p.complete(&Ctx::background(), req).await.unwrap();
    script.bodies().remove(0)
}

/// Only some models take `disabled`: Claude Sonnet 5.5 has `between_tools` instead, and Fable,
/// Mythos, Opus 5.5+ and Sonnet 5.6+ always think and answer it with a 400.
#[tokio::test]
async fn thinking_is_turned_off_the_way_the_model_accepts() {
    let raw = || CompletionRequest {
        thinking: Some("disabled".into()),
        max_tokens: Some(1500),
        ..hi()
    };
    let unified = || CompletionRequest {
        thinking_level: Some(ThinkingLevel::Off),
        max_tokens: Some(1500),
        ..hi()
    };
    for (model, want) in [
        ("claude-opus-4-8", "disabled"),
        ("claude-sonnet-5", "disabled"),
        ("claude-haiku-5-5", "disabled"),
        ("claude-sonnet-5-5", "between_tools"),
        ("claude-sonnet-5-6", "adaptive"),
        ("claude-opus-5-5", "adaptive"),
        ("claude-opus-5-6", "adaptive"),
        ("claude-fable-5-2", "adaptive"),
        ("claude-mythos-5-2", "adaptive"),
        ("claude-mythos-preview", "adaptive"),
    ] {
        for req in [raw(), unified()] {
            let body = sent_to_claude(model, None, req).await;
            assert_eq!(body["thinking"]["type"], want, "{model}");
            if want == "adaptive" {
                assert_eq!(body["output_config"]["effort"], "low", "{model}");
                let cap = body["max_tokens"].as_u64().unwrap();
                assert!(cap > 1500, "{model}: thinking would take the whole answer");
            } else {
                assert!(body.get("output_config").is_none(), "{model}");
                assert_eq!(body["max_tokens"], 1500, "{model}");
            }
        }
    }
    // The request's own word counts more than the provider's default level.
    let body = sent_to_claude("claude-opus-4-8", Some(ThinkingLevel::High), raw()).await;
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
    assert_eq!(body["max_tokens"], 1500);
}

/// Claude 4.7 and later answer any other temperature than 1 with a 400, thinking or not.
#[tokio::test]
async fn sampling_parameters_are_sent_only_to_models_that_take_them() {
    for (model, takes) in [
        ("claude-sonnet-4-6", true),
        ("claude-haiku-4-5", true),
        ("glm-5", true),
        ("claude-opus-4-7", false),
        ("claude-opus-4-8", false),
        ("claude-haiku-5-5", false),
        ("claude-mythos-preview", false),
    ] {
        let req = CompletionRequest {
            temperature: Some(0.0),
            top_k: Some(5),
            thinking: Some("disabled".into()),
            ..hi()
        };
        let body = sent_to_claude(model, None, req).await;
        for field in ["temperature", "top_k"] {
            assert_eq!(body.get(field).is_some(), takes, "{model} {field}");
        }
    }
}

fn blocks_of(body: &Value, message: usize) -> &Vec<Value> {
    body["messages"][message]["content"].as_array().unwrap()
}

/// The turn of a tool loop: a call with thinking around its text, and the result.
fn tool_turn(sig: &str) -> Vec<Message> {
    vec![
        Message::user_text("go"),
        Message::new(
            Role::Assistant,
            vec![
                ContentBlock::thinking("a", format!("{sig}A")),
                ContentBlock::text("first"),
                ContentBlock::thinking("", format!("{sig}B")),
                ContentBlock::tool_use("t1", "Read", None),
            ],
        ),
        Message::new(
            Role::User,
            vec![ContentBlock::tool_result_text("t1", "ok", false)],
        ),
    ]
}

/// "Edits, reorders, or drops some blocks of a run: 400 error."
#[tokio::test]
async fn thinking_goes_back_in_its_original_order() {
    let mut req = ask(tool_turn("sig"));
    req.thinking_level = Some(ThinkingLevel::High);
    for model in ["claude-opus-4-8", "claude-haiku-4-5"] {
        let body = sent_to_claude(model, None, req.clone()).await;
        let kinds: Vec<&str> = blocks_of(&body, 1)
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            ["thinking", "text", "thinking", "tool_use"],
            "{model}"
        );
    }
}

/// Claude 5 thinks unless told otherwise, so its reasoning belongs in the next request.
#[tokio::test]
async fn a_model_that_thinks_by_default_gets_its_thinking_back() {
    for (model, thinks) in [
        ("claude-opus-5-6", true),
        ("claude-sonnet-5", true),
        ("claude-opus-4-8", false),
    ] {
        let body = sent_to_claude(model, None, ask(tool_turn("sig"))).await;
        assert!(body.get("thinking").is_none(), "{model}");
        let kept = blocks_of(&body, 1)
            .iter()
            .filter(|b| b["type"] == "thinking")
            .count();
        assert_eq!(kept, if thinks { 2 } else { 0 }, "{model}");
    }
}

/// With `display: omitted` consecutive thinking blocks are nothing but a signature each.
#[tokio::test]
async fn consecutive_thinking_blocks_keep_their_own_signatures() {
    let start = |i: usize| {
        format!(
            "data: {{\"type\":\"content_block_start\",\"index\":{i},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n"
        )
    };
    let delta = |i: usize, kind: &str, field: &str, text: &str| {
        format!(
            "data: {{\"type\":\"content_block_delta\",\"index\":{i},\"delta\":{{\"type\":\"{kind}\",\"{field}\":\"{text}\"}}}}\n\n"
        )
    };
    let sig = |i, s| delta(i, "signature_delta", "signature", s);
    let sse = [
        start(0),
        delta(0, "thinking_delta", "thinking", "one"),
        sig(0, "s1"),
        start(1),
        delta(1, "thinking_delta", "thinking", "two"),
        sig(1, "s2"),
        start(2),
        sig(2, "s3"),
        start(3),
        sig(3, "s4"),
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n".into(),
    ]
    .concat();
    let p = provider(
        ProviderFormat::Anthropic,
        "claude-opus-5-6",
        &Script::ok(&sse),
    );
    let got = stream(&p, hi()).await.unwrap();
    let want = [("one", "s1"), ("two", "s2"), ("", "s3"), ("", "s4")]
        .map(|(text, sig)| ContentBlock::thinking(text, sig));
    assert_eq!(got.message.blocks(), want);
}

// ---------------------------------------------------------------- refused thinking

/// The signatures in a request body, wherever they are.
fn signatures(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(map) => {
            for (k, v) in map {
                match v.as_str() {
                    Some(s) if k == "signature" || k == "thoughtSignature" => out.push(s.into()),
                    _ => signatures(v, out),
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|v| signatures(v, out)),
        _ => {}
    }
}

fn signatures_in(body: &Value) -> Vec<String> {
    let mut out = Vec::new();
    signatures(body, &mut out);
    out
}

/// After a failover or a compaction the history holds thinking the endpoint refuses. The call
/// goes through without it, the next call does not try it again, and newer thinking is kept.
#[tokio::test]
async fn thinking_the_endpoint_refuses_is_left_out_and_not_sent_again() {
    let claude = r#"{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation."}}"#;
    let gemini = r#"{"error":{"code":400,"message":"Corrupted thought signature.","status":"INVALID_ARGUMENT"}}"#;
    let gemini_ok =
        r#"{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#;
    for (format, model, refusal, ok) in [
        (
            ProviderFormat::Anthropic,
            "claude-opus-5-6",
            claude,
            ANTHROPIC_OK,
        ),
        (ProviderFormat::Gemini, "gemini-2.5-pro", gemini, gemini_ok),
    ] {
        let (refusal, ok) = (refusal.to_owned(), ok.to_owned());
        let script = Script::new(move |body| {
            if signatures_in(body).iter().any(|s| s.starts_with("old")) {
                (400, refusal.clone())
            } else {
                (200, ok.clone())
            }
        });
        let p = provider(format, model, &script);
        let mut history = tool_turn("old");
        let mut req = ask(history.clone());
        req.session_id = Some("s".into());
        req.thinking_level = Some(ThinkingLevel::High);
        let got = p.complete(&Ctx::background(), req.clone()).await;
        assert_eq!(got.unwrap().message.text(), "ok", "{format}");
        assert_eq!(
            script.bodies().len(),
            2,
            "{format}: refused, then sent again"
        );

        history.extend(tool_turn("new"));
        req.messages = history;
        p.complete(&Ctx::background(), req).await.unwrap();
        let bodies = script.bodies();
        assert_eq!(
            bodies.len(),
            3,
            "{format}: the refused thinking was sent again"
        );
        assert_eq!(signatures_in(&bodies[2]), ["newA", "newB"], "{format}");
    }
}

const BOUND: &str = r#"{"error":{"type":"invalid_request_error","message":"messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation."}}"#;

/// Thinking is judged by all that comes before it: refused in a part of the history that a side
/// request or another session sends, it is still good in the conversation it came from.
#[tokio::test]
async fn thinking_refused_elsewhere_stays_in_its_own_conversation() {
    for side in [None, Some("other")] {
        let script = Script::new(|body| {
            let part = body["messages"].as_array().unwrap().len() < 4;
            if part && !signatures_in(body).is_empty() {
                (400, BOUND.into())
            } else {
                (200, ANTHROPIC_OK.into())
            }
        });
        let p = provider(ProviderFormat::Anthropic, "claude-opus-5-6", &script);
        let mut req = ask(tool_turn("sig"));
        req.session_id = side.map(str::to_owned);
        p.complete(&Ctx::background(), req).await.unwrap();

        let mut main = ask([
            vec![
                Message::user_text("a"),
                Message::new(Role::Assistant, vec![ContentBlock::text("b")]),
            ],
            tool_turn("sig"),
        ]
        .concat());
        main.session_id = Some("main".into());
        p.complete(&Ctx::background(), main).await.unwrap();
        let bodies = script.bodies();
        assert_eq!(bodies.len(), 3, "{side:?}");
        assert_eq!(signatures_in(&bodies[2]), ["sigA", "sigB"], "{side:?}");
    }
}

/// Holds the first two requests until both are there.
struct Together {
    script: Arc<Script>,
    calls: AtomicUsize,
    both: tokio::sync::Barrier,
}

impl RoundTripper for Together {
    fn round_trip<'a>(&'a self, ctx: &'a Ctx, req: Request) -> BoxFuture<'a, Result<Response>> {
        Box::pin(async move {
            if self.calls.fetch_add(1, Ordering::SeqCst) < 2 {
                self.both.wait().await;
            }
            self.script.round_trip(ctx, req).await
        })
    }
}

/// Of two requests under way with the same refused thinking, both are sent again without it.
#[tokio::test]
async fn simultaneous_requests_both_recover_from_refused_thinking() {
    let gemini = r#"{"error":{"code":400,"message":"Corrupted thought signature."}}"#;
    let gemini_ok =
        r#"{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#;
    for (format, model, refusal, ok) in [
        (
            ProviderFormat::Anthropic,
            "claude-opus-5-6",
            BOUND,
            ANTHROPIC_OK,
        ),
        (ProviderFormat::Gemini, "gemini-2.5-pro", gemini, gemini_ok),
    ] {
        let script = Script::new(move |body| {
            if signatures_in(body).is_empty() {
                (200, ok.into())
            } else {
                (400, refusal.into())
            }
        });
        let transport = Together {
            script: Arc::clone(&script),
            calls: AtomicUsize::new(0),
            both: tokio::sync::Barrier::new(2),
        };
        let p = config(format, model, Arc::new(transport)).build().unwrap();
        let mut req = ask(tool_turn("sig"));
        req.session_id = Some("s".into());
        let ctx = Ctx::background();
        let (a, b) = tokio::join!(p.complete(&ctx, req.clone()), p.complete(&ctx, req));
        a.unwrap_or_else(|e| panic!("{format}: {e}"));
        b.unwrap_or_else(|e| panic!("{format}: {e}"));
        assert_eq!(script.bodies().len(), 4, "{format}");
    }
}

/// Another 400 is not the thinking's fault and is not sent twice.
#[tokio::test]
async fn an_ordinary_bad_request_is_sent_once() {
    let script = Script::new(|_| {
        (
            400,
            r#"{"error":{"message":"max_tokens: too large"}}"#.into(),
        )
    });
    let mut req = ask(tool_turn("sig"));
    req.thinking_level = Some(ThinkingLevel::High);
    let p = provider(ProviderFormat::Anthropic, "claude-opus-4-8", &script);
    let err = p.complete(&Ctx::background(), req).await.unwrap_err();
    assert_eq!(err.as_http_status().map(|h| h.status), Some(400));
    assert_eq!(script.bodies().len(), 1);
}

#[test]
fn a_rejected_proxy_url_does_not_show_its_password() {
    for proxy in [
        "http://user:hunter2@",
        "http://user:hunter2@host:port",
        "user:hunter2@host",
    ] {
        let err = noruma_llm::provider::default_http_client(Some(proxy)).unwrap_err();
        assert!(matches!(
            err,
            LlmError::InvalidProxy { .. } | LlmError::UnsupportedProxyScheme(_)
        ));
        for shown in [err.to_string(), format!("{err:?}")] {
            assert!(!shown.contains("hunter2"), "{shown}");
        }
    }
}
