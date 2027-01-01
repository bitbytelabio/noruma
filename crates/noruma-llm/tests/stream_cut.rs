//! Every provider's stream, cut or split at every byte: a cut answer must end in an error, never
//! look complete, and how the bytes are split into chunks must not change what is read.

use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt as _;
use http::HeaderMap;
use noruma_llm::context::{BoxFuture, Ctx, HttpClient, Request, Response, RoundTripper};
use noruma_llm::provider::ReqwestTransport;
use noruma_llm::{
    Accumulator, CompletionRequest, LlmError, Message, Provider, ProviderConfig, ProviderFormat,
    RetryPolicy, StreamEvent,
};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};

const ANTHROPIC: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n\n",
    ": keep-alive\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"nghĩ\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"c2ln\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"đọc 𝄞\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Read\",\"input\":{}}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"é\\\"}\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

const OPENAI: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
    ": keep-alive\n\n",
    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"nghĩ\"}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\"đọc 𝄞\"}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"Read\",\"arguments\":\"\"}}]}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"é\\\"}\"}}]}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n",
    "data: [DONE]\n\n",
);

const RESPONSES: &str = concat!(
    "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n",
    "event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"delta\":\"nghĩ\"}\n\n",
    "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"đọc 𝄞\"}\n\n",
    "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"Read\"}}\n\n",
    "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"delta\":\"{\\\"path\\\":\"}\n\n",
    "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"delta\":\"\\\"é\\\"}\"}\n\n",
    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":7,\"output_tokens\":9}}}\n\n",
);

const GEMINI: &str = concat!(
    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"nghĩ\",\"thought\":true}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"đọc 𝄞\"}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"c1\",\"name\":\"Read\",\"args\":{\"path\":\"é\"}}}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":9}}\n\n",
);

const STREAMS: [(ProviderFormat, &str); 5] = [
    (ProviderFormat::Anthropic, ANTHROPIC),
    (ProviderFormat::OpenAi, OPENAI),
    (ProviderFormat::OpenAiResponses, RESPONSES),
    (ProviderFormat::OpenAiCodex, RESPONSES),
    (ProviderFormat::Gemini, GEMINI),
];

fn provider(format: ProviderFormat, base: &str, client: HttpClient) -> Arc<dyn Provider> {
    ProviderConfig {
        base_url: Some(base.to_owned()),
        api_key: Some("k".into()),
        http_client: Some(client),
        retries: RetryPolicy::Disabled,
        empty_response_retries: RetryPolicy::Disabled,
        ..ProviderConfig::new(format, "m")
    }
    .build()
    .expect("provider builds")
}

async fn read(p: &Arc<dyn Provider>) -> (Vec<StreamEvent>, Option<LlmError>) {
    let req = CompletionRequest {
        messages: vec![Message::user_text("hi")],
        ..Default::default()
    };
    let mut stream = p.stream(&Ctx::background(), req);
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(ev) => events.push(ev),
            Err(e) => return (events, Some(e)),
        }
    }
    (events, None)
}

/// The assembled answer and its stop reason.
fn answer(events: Vec<StreamEvent>) -> (Message, String) {
    let mut acc = Accumulator::new();
    for ev in events {
        acc.add_owned(ev);
    }
    let (message, stop, _) = acc.finish();
    (message, stop)
}

/// Answers one HTTP request with `body` and closes the connection: without a content length the
/// client takes the close as the end of the body.
async fn answer_and_close(mut conn: TcpStream, body: &[u8]) {
    let mut seen = Vec::new();
    let mut buf = [0; 4096];
    let head = loop {
        let n = conn.read(&mut buf).await.expect("request arrives");
        assert!(n > 0, "the client hung up");
        seen.extend_from_slice(&buf[..n]);
        if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
    };
    let headers = String::from_utf8_lossy(&seen[..head]).to_ascii_lowercase();
    let length: usize = headers
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .map_or(0, |v| v.trim().parse().expect("a length"));
    while seen.len() < head + length {
        let n = conn.read(&mut buf).await.expect("request body arrives");
        seen.extend_from_slice(&buf[..n]);
    }
    let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
    conn.write_all(head.as_bytes()).await.expect("head is sent");
    conn.write_all(body).await.expect("body is sent");
    conn.shutdown().await.expect("closes");
}

#[tokio::test]
async fn a_stream_cut_at_any_byte_is_an_error_or_the_whole_answer() {
    for (format, sse) in STREAMS {
        let bytes = Bytes::from_static(sse.as_bytes());
        let cut = sse.find('𝄞').expect("multibyte text in every format") + 1;
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("binds");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        let server = tokio::spawn(async move {
            for end in [sse.len(), cut] {
                let (conn, _) = listener.accept().await.expect("accepts");
                answer_and_close(conn, &sse.as_bytes()[..end]).await;
            }
        });
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");
        let client = HttpClient::new(Arc::new(ReqwestTransport::new(http)));
        let p = provider(format, &base, client);

        let (events, err) = read(&p).await;
        assert!(err.is_none(), "{format}: {err:?}");
        assert_eq!(events.last(), Some(&StreamEvent::MessageStop), "{format}");
        let whole = answer(events);
        assert_eq!(whole.0.text(), "đọc 𝄞", "{format}");
        assert_eq!(whole.1, "tool_use", "{format}");
        let (_, err) = read(&p).await;
        assert!(
            err.is_some(),
            "{format} accepted a TCP cut inside a character"
        );
        server.await.expect("both connections closed");

        for end in 0..sse.len() {
            let (events, err) = read(&through(format, vec![bytes.slice(..end)])).await;
            if err.is_none() {
                assert_eq!(
                    answer(events),
                    whole,
                    "{format} cut at byte {end} looks complete"
                );
            }
        }
    }
}

/// Answers with `chunks`, one body chunk each.
struct Chunks(Vec<Bytes>);

fn through(format: ProviderFormat, chunks: Vec<Bytes>) -> Arc<dyn Provider> {
    let client = HttpClient::new(Arc::new(Chunks(chunks)));
    provider(format, "http://127.0.0.1", client)
}

impl RoundTripper for Chunks {
    fn round_trip<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _req: Request,
    ) -> BoxFuture<'a, noruma_llm::Result<Response>> {
        let body = futures::stream::iter(self.0.clone().into_iter().map(Ok)).boxed();
        Box::pin(async move {
            Ok(Response {
                status: 200,
                header: HeaderMap::new(),
                body,
            })
        })
    }
}

#[tokio::test]
async fn chunk_borders_and_line_ends_do_not_change_what_is_read() {
    for (format, sse) in STREAMS {
        let bytes = Bytes::from_static(sse.as_bytes());
        let (whole, err) = read(&through(format, vec![bytes])).await;
        assert!(err.is_none(), "{format}: {err:?}");
        for text in [sse.to_owned(), sse.replace('\n', "\r\n")] {
            let bytes = Bytes::from(text);
            for at in 0..=bytes.len() {
                let chunks = vec![bytes.slice(..at), bytes.slice(at..)];
                let (events, err) = read(&through(format, chunks)).await;
                assert!(err.is_none(), "{format} split at byte {at}: {err:?}");
                assert_eq!(events, whole, "{format} split at byte {at}");
            }
        }
    }
}
