use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::StreamExt as _;
use http::HeaderMap;
use noruma_llm::context::{BoxFuture, Ctx, HttpClient, Request, Response, RoundTripper};
use noruma_llm::error::Result;
use noruma_llm::{
    Accumulator, CompletionRequest, ContentBlock, Message, ProviderConfig, ProviderFormat,
    ThinkingBudgets, ThinkingLevel,
};
use serde_json::{Value, json};

struct CaptureTransport {
    seen: Arc<Mutex<Vec<Request>>>,
    reply_body: Vec<u8>,
}

impl CaptureTransport {
    fn new(reply_body: impl Into<Vec<u8>>) -> (Arc<Self>, Arc<Mutex<Vec<Request>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let t = Arc::new(Self {
            seen: Arc::clone(&seen),
            reply_body: reply_body.into(),
        });
        (t, seen)
    }
}

impl RoundTripper for CaptureTransport {
    fn round_trip<'a>(&'a self, _ctx: &'a Ctx, req: Request) -> BoxFuture<'a, Result<Response>> {
        let seen = Arc::clone(&self.seen);
        let body = self.reply_body.clone();
        Box::pin(async move {
            seen.lock().unwrap().push(req);
            Ok(Response {
                status: 200,
                header: HeaderMap::new(),
                body: futures::stream::iter(vec![Ok(Bytes::from(body))]).boxed(),
            })
        })
    }
}

fn anth_ok() -> &'static [u8] {
    br#"{"type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}"#
}

fn gemini_ok() -> &'static [u8] {
    br#"{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#
}

fn oa_ok() -> &'static [u8] {
    br#"{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#
}

fn responses_ok() -> &'static [u8] {
    br#"{"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}"#
}

#[tokio::test]
async fn codex_persistent_keeps_summaries_and_is_distinct_from_off() {
    let (tr, seen) = CaptureTransport::new(
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );
    let provider = ProviderConfig {
        format: ProviderFormat::OpenAiCodex,
        model: "gpt-6.3-astra".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(tr)),
        reasoning_effort: Some("persistent".into()),
        ..Default::default()
    }
    .build()
    .unwrap();
    for (level, hide) in [
        (None, false),
        (Some(ThinkingLevel::Off), false),
        (Some(ThinkingLevel::Persistent), true),
        (Some(ThinkingLevel::High), false),
    ] {
        provider
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    messages: vec![Message::user_text("hi")],
                    thinking_level: level,
                    hide_thinking_summary: hide,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
    }
    let requests = seen.lock().unwrap();
    let body = |i: usize| serde_json::from_slice::<Value>(&requests[i].body).unwrap();
    assert_eq!(
        body(0)["reasoning"],
        json!({"effort": "disabled", "summary": "auto"})
    );
    assert_eq!(body(0)["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(body(1)["reasoning"], json!({"effort": "none"}));
    assert_eq!(body(2)["reasoning"], json!({"effort": "disabled"}));
    assert_eq!(body(3)["reasoning"]["effort"], "high");
}

#[tokio::test]
async fn persistent_requires_a_supported_codex_profile_before_sending() {
    for (format, model) in [
        (ProviderFormat::OpenAiCodex, "gpt-6.2-astra"),
        (ProviderFormat::OpenAiResponses, "gpt-6.3-astra"),
        (ProviderFormat::OpenAi, "gpt-6.3-astra"),
        (ProviderFormat::Anthropic, "claude-sonnet-4-6"),
        (ProviderFormat::Gemini, "gemini-3-pro"),
    ] {
        let (tr, seen) = CaptureTransport::new("");
        let provider = ProviderConfig {
            api_key: Some("k".into()),
            http_client: Some(HttpClient::new(tr)),
            ..ProviderConfig::new(format, model)
        }
        .build()
        .unwrap();
        let err = provider
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    thinking_level: Some(ThinkingLevel::Persistent),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("persistent"), "{err}");
        assert!(seen.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn anthropic_adaptive_budget_display_and_off_variants() {
    // 1. Claude Sonnet 4.6: adaptive, Minimal clamps to low, Max clamps to high, adds headroom.
    let (tr, seen) = CaptureTransport::new(anth_ok());
    let p = ProviderConfig {
        format: ProviderFormat::Anthropic,
        model: "claude-sonnet-4-6".into(),
        api_key: Some("sk-ant-test".into()),
        http_client: Some(HttpClient::new(tr)),
        ..Default::default()
    }
    .build()
    .unwrap();

    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                max_tokens: Some(2000),
                temperature: Some(0.7),
                thinking_level: Some(ThinkingLevel::Minimal),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                max_tokens: Some(2000),
                thinking_level: Some(ThinkingLevel::Max),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();

    {
        let reqs = seen.lock().unwrap();
        let b0: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(b0["thinking"], json!({"type": "adaptive"}));
        assert_eq!(b0["output_config"], json!({"effort": "low"}));
        assert_eq!(b0["max_tokens"], 2000 + 4096);
        assert!(b0.get("temperature").is_none());
        assert!(
            reqs[0]
                .header
                .get("anthropic-beta")
                .unwrap()
                .to_str()
                .unwrap()
                .contains("effort-2025-11-24")
        );

        let b1: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(b1["output_config"], json!({"effort": "high"}));
        assert_eq!(b1["max_tokens"], 2000 + 16_384);

        let b2: Value = serde_json::from_slice(&reqs[2].body).unwrap();
        assert_eq!(b2["thinking"], json!({"type": "disabled"}));
        assert!(b2.get("output_config").is_none());
    }

    // 2. Claude Opus 4.7: supports `display` + `xhigh` + `hide_thinking_summary`.
    let (tr2, seen2) = CaptureTransport::new(anth_ok());
    let p47 = ProviderConfig {
        format: ProviderFormat::Anthropic,
        model: "claude-opus-4-7".into(),
        api_key: Some("sk-ant-test".into()),
        http_client: Some(HttpClient::new(tr2)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p47
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::XHigh),
                hide_thinking_summary: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let b47: Value = serde_json::from_slice(&seen2.lock().unwrap()[0].body).unwrap();
    assert_eq!(
        b47["thinking"],
        json!({"type": "adaptive", "display": "omitted"})
    );
    assert_eq!(b47["output_config"], json!({"effort": "xhigh"}));

    // 3. Claude 3.7 Sonnet: budget mode, no output_config.
    let (tr3, seen3) = CaptureTransport::new(anth_ok());
    let p37 = ProviderConfig {
        format: ProviderFormat::Anthropic,
        model: "claude-3-7-sonnet-20250219".into(),
        api_key: Some("sk-ant-test".into()),
        http_client: Some(HttpClient::new(tr3)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p37
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                max_tokens: Some(4096),
                thinking_level: Some(ThinkingLevel::Medium),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let b37: Value = serde_json::from_slice(&seen3.lock().unwrap()[0].body).unwrap();
    assert_eq!(
        b37["thinking"],
        json!({"type": "enabled", "budget_tokens": 8192})
    );
    assert!(b37.get("output_config").is_none());
    assert_eq!(b37["max_tokens"], 4096 + 8192);

    // 4. Claude Sonnet 5.5 Off -> between_tools.
    let (tr4, seen4) = CaptureTransport::new(anth_ok());
    let p55 = ProviderConfig {
        format: ProviderFormat::Anthropic,
        model: "claude-sonnet-5-5".into(),
        api_key: Some("sk-ant-test".into()),
        http_client: Some(HttpClient::new(tr4)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p55
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let b55: Value = serde_json::from_slice(&seen4.lock().unwrap()[0].body).unwrap();
    assert_eq!(b55["thinking"], json!({"type": "between_tools"}));
}

#[tokio::test]
async fn gemini_budget_vs_level_and_off_variants() {
    // Gemini 2.5 Pro: budget mode, Off clamps to Minimal (128) with includeThoughts=false.
    let (tr, seen) = CaptureTransport::new(gemini_ok());
    let p25 = ProviderConfig {
        format: ProviderFormat::Gemini,
        model: "gemini-2.5-pro".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(tr)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p25
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                max_tokens: Some(4096),
                thinking_level: Some(ThinkingLevel::Medium),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let _ = p25
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    {
        let reqs = seen.lock().unwrap();
        let b0: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(
            b0["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts": true, "thinkingBudget": 8192})
        );
        assert_eq!(b0["generationConfig"]["maxOutputTokens"], 4096 + 8192);
        let b1: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(
            b1["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts": false, "thinkingBudget": 128})
        );
    }

    // Gemini 2.5 Flash: Off emits thinkingBudget: 0.
    let (trf, seenf) = CaptureTransport::new(gemini_ok());
    let p25f = ProviderConfig {
        format: ProviderFormat::Gemini,
        model: "gemini-2.5-flash".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(trf)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p25f
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let bf: Value = serde_json::from_slice(&seenf.lock().unwrap()[0].body).unwrap();
    assert_eq!(
        bf["generationConfig"]["thinkingConfig"],
        json!({"includeThoughts": false, "thinkingBudget": 0})
    );

    // Gemini 4 Neon: XHigh -> lowercase "xhigh", Off -> LOW + includeThoughts=false.
    let (trn, seenn) = CaptureTransport::new(gemini_ok());
    let p4 = ProviderConfig {
        format: ProviderFormat::Gemini,
        model: "gemini-4-neon".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(trn)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p4
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::XHigh),
                thinking_budgets: Some(ThinkingBudgets {
                    xhigh: Some(12_000),
                    ..Default::default()
                }),
                max_tokens: Some(4096),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let _ = p4
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let reqsn = seenn.lock().unwrap();
    let bn0: Value = serde_json::from_slice(&reqsn[0].body).unwrap();
    assert_eq!(
        bn0["generationConfig"]["thinkingConfig"],
        json!({"includeThoughts": true, "thinkingLevel": "xhigh"})
    );
    assert_eq!(bn0["generationConfig"]["maxOutputTokens"], 4096 + 12_000);
    let bn1: Value = serde_json::from_slice(&reqsn[1].body).unwrap();
    assert_eq!(
        bn1["generationConfig"]["thinkingConfig"],
        json!({"includeThoughts": false, "thinkingLevel": "LOW"})
    );
}

#[tokio::test]
async fn openai_chat_dialects_and_inband_tag_splitting() {
    // 1. GLM 5.2 (ZaiEffort): thinking.type + reasoning_effort
    let (tr, seen) = CaptureTransport::new(oa_ok());
    let p = ProviderConfig {
        format: ProviderFormat::OpenAi,
        model: "glm-5.2".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(tr)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Max),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let b: Value = serde_json::from_slice(&seen.lock().unwrap()[0].body).unwrap();
    assert_eq!(b["thinking"], json!({"type": "enabled"}));
    assert_eq!(b["reasoning_effort"], "high");

    // 2. Qwen3: enable_thinking true/false
    let (trq, seenq) = CaptureTransport::new(oa_ok());
    let pq = ProviderConfig {
        format: ProviderFormat::OpenAi,
        model: "qwen3-32b".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(trq)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = pq
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let bq: Value = serde_json::from_slice(&seenq.lock().unwrap()[0].body).unwrap();
    assert_eq!(bq["enable_thinking"], false);

    // 3. In-band `<think>` recovery during streaming
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"nk>plan</think>answer\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (trs, _) = CaptureTransport::new(sse.as_bytes());
    let ps = ProviderConfig {
        format: ProviderFormat::OpenAi,
        model: "deepseek-r1".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(trs)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let mut acc = Accumulator::new();
    let mut s = ps.stream(
        &Ctx::background(),
        CompletionRequest {
            messages: vec![Message::user_text("hi")],
            thinking_level: Some(ThinkingLevel::High),
            ..Default::default()
        },
    );
    while let Some(ev) = s.next().await {
        acc.add_owned(ev.unwrap());
    }
    let (msg, _, _) = acc.finish();
    assert_eq!(
        msg.blocks(),
        &[
            ContentBlock::thinking("plan", ""),
            ContentBlock::text("answer"),
        ]
    );
}

#[tokio::test]
async fn openai_responses_and_codex_unified_thinking() {
    // Responses API: GPT-5.2 clamps Max -> xhigh, adds summary + encrypted_content, drops temperature.
    let (tr, seen) = CaptureTransport::new(responses_ok());
    let p = ProviderConfig {
        format: ProviderFormat::OpenAiResponses,
        model: "gpt-5.2".into(),
        api_key: Some("k".into()),
        http_client: Some(HttpClient::new(tr)),
        ..Default::default()
    }
    .build()
    .unwrap();
    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                temperature: Some(0.5),
                thinking_level: Some(ThinkingLevel::Max),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::High),
                hide_thinking_summary: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let _ = p
        .complete(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                thinking_level: Some(ThinkingLevel::Off),
                ..Default::default()
            },
        )
        .await
        .unwrap();

    let reqs = seen.lock().unwrap();
    let b0: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(
        b0["reasoning"],
        json!({"effort": "xhigh", "summary": "auto"})
    );
    assert_eq!(b0["include"], json!(["reasoning.encrypted_content"]));
    assert!(b0.get("temperature").is_none());

    let b1: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(b1["reasoning"], json!({"effort": "high"}));

    let b2: Value = serde_json::from_slice(&reqs[2].body).unwrap();
    assert_eq!(b2["reasoning"], json!({"effort": "none"}));
}
