use std::sync::{Arc, Mutex};

use noruma_llm::context::Ctx;
use serde_json::value::RawValue;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

use super::super::{SearchSource, WebSearchConfig, web_search_probe, web_search_tool};
use super::*;

const ID: &str = "0123.access";
const SECRET: &str = "cfast_do-not-tell";
const RESULTS: &str = r#"{"query":"q","results":[
    {"title":"One","url":"https://one.example/","content":"first <b>hit</b>","engine":"x"},
    {"title":"No address","url":null,"content":"x"},
    {"title":"Two","url":"https://two.example/","content":null}],"unresponsive_engines":[]}"#;
const FLASK_403: &str = "<!doctype html><title>403 Forbidden</title><h1>Forbidden</h1><p>You don&#39;t have the permission to access the requested resource. It is either read-protected or not readable by the server.</p>";

/// An answer: status, headers, body.
type Answer = (u16, Vec<(&'static str, String)>, String);

/// A server on loopback that answers each request with `answer` of its head and body.
struct Fake {
    url: String,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Fake {
    async fn spawn(answer: impl Fn(&str) -> Answer + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("address"));
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let log = Arc::clone(&seen);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut request = Vec::new();
                let mut chunk = [0; 4096];
                while let Ok(n) = socket.read(&mut chunk).await {
                    request.extend_from_slice(&chunk[..n]);
                    if n == 0 || is_complete(&request) {
                        break;
                    }
                }
                let request = String::from_utf8(request).expect("text");
                let (status, headers, body) = answer(&request);
                log.lock().expect("log").push(request);
                let mut head = format!(
                    "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n",
                    body.len()
                );
                for (name, value) in headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                let _ = socket
                    .write_all(format!("{head}\r\n{body}").as_bytes())
                    .await;
            }
        });
        Self { url, seen }
    }

    /// SearXNG behind Access: `refuse` answers a request without the right token.
    async fn searxng(refuse: impl Fn() -> Answer + Send + Sync + 'static) -> Self {
        Self::spawn(move |request| {
            if has_token(request) {
                json_answer(RESULTS)
            } else {
                refuse()
            }
        })
        .await
    }

    fn seen(&self) -> Vec<String> {
        self.seen.lock().expect("log").clone()
    }
}

fn is_complete(request: &[u8]) -> bool {
    let text = String::from_utf8_lossy(request);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let length = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("content-length")
            .then(|| value.trim().parse().expect("length"))
    });
    body.len() >= length.unwrap_or(0)
}

fn has_token(request: &str) -> bool {
    request.contains(&format!("cf-access-client-id: {ID}\r\n"))
        && request.contains(&format!("cf-access-client-secret: {SECRET}\r\n"))
}

fn json_answer(body: &str) -> Answer {
    let kind = ("content-type", "application/json".to_owned());
    (200, vec![kind], body.to_owned())
}

fn page(status: u16, body: &str) -> Answer {
    let kind = ("content-type", "text/html; charset=utf-8".to_owned());
    (status, vec![kind], body.to_owned())
}

fn access_login() -> Answer {
    let login = "https://team.cloudflareaccess.com/cdn-cgi/access/login/s.example?kid=1&meta=2";
    (302, vec![("location", login.to_owned())], String::new())
}

fn token(secret: &str) -> [(&str, &str); 2] {
    [
        ("CF-Access-Client-Id", ID),
        ("CF-Access-Client-Secret", secret),
    ]
}

fn searxng(address: &str, headers: &[(&str, &str)]) -> CustomSource {
    let api = CustomApi::Searxng(SearxngOptions::default());
    CustomSource::new("Home", address, headers.iter().copied(), api).expect("source")
}

fn config(sources: impl IntoIterator<Item = CustomSource>) -> WebSearchConfig {
    WebSearchConfig {
        sources: sources
            .into_iter()
            .map(|s| SearchSource::Custom(Box::new(s)))
            .collect(),
        ..WebSearchConfig::default()
    }
}

async fn probe(source: CustomSource) -> Result<Vec<SearchResult>, String> {
    web_search_probe(&Ctx::background(), &config([source]), "a b&c", 5)
        .await
        .map_err(|e| e.0)
}

#[tokio::test]
async fn searxng_is_asked_with_the_headers() {
    let fake = Fake::searxng(access_login).await;
    let options = SearxngOptions {
        categories: "general,it".into(),
        language: "en".into(),
        safesearch: Some(SafeSearch::Off),
        time_range: Some(TimeRange::Year),
        ..SearxngOptions::default()
    };
    for path in ["", "/", "/search", "/sub/"] {
        let address = format!("{}{path}", fake.url);
        let api = CustomApi::Searxng(options.clone());
        let source = CustomSource::new("Home", &address, token(SECRET), api).expect("source");
        let found = probe(source).await.expect("results");
        let hits: Vec<_> = found.iter().map(|r| (&*r.title, r.position)).collect();
        assert_eq!(hits, [("One", 1), ("Two", 2)]);
        assert_eq!(found[0].description, "first <b>hit</b>");
    }
    let lines: Vec<String> = fake
        .seen()
        .iter()
        .map(|r| r.lines().next().expect("request line").to_owned())
        .collect();
    let query = "q=a+b%26c&format=json&categories=general%2Cit&language=en&safesearch=0&time_range=year HTTP/1.1";
    assert_eq!(lines[0], format!("GET /search?{query}"));
    assert_eq!(lines[1], lines[0]);
    assert_eq!(lines[2], lines[0]);
    assert_eq!(lines[3], format!("GET /sub/search?{query}"));
}

#[tokio::test]
async fn a_refused_token_is_named_whatever_access_answers() {
    let refusals: [fn() -> Answer; 6] = [
        access_login,
        || {
            let own = "/cdn-cgi/access/login/s.example".to_owned();
            (302, vec![("location", own)], String::new())
        },
        || page(403, "<title>Error · Cloudflare Access</title>Forbidden"),
        || (403, vec![("cf-access-aud", "x".to_owned())], String::new()),
        || (403, Vec::new(), String::new()),
        || (401, Vec::new(), "{}".to_owned()),
    ];
    for refuse in refusals {
        let fake = Fake::searxng(refuse).await;
        let error = probe(searxng(&fake.url, &token("wrong"))).await;
        assert_eq!(error.expect_err("refused"), ACCESS_REFUSED);
        assert_eq!(fake.seen().len(), 1, "a refusal is not tried again");
    }
    let fake = Fake::searxng(access_login).await;
    let error = probe(searxng(&fake.url, &[])).await;
    assert_eq!(error.expect_err("refused"), ACCESS_WITHOUT_TOKEN);
}

#[tokio::test]
async fn html_and_the_403_of_searxng_say_that_json_is_off() {
    for (status, body) in [
        (200, "<!DOCTYPE html><p>cloudflare access"),
        (403, FLASK_403),
    ] {
        let fake = Fake::spawn(move |_| page(status, body)).await;
        for headers in [&token(SECRET)[..], &[]] {
            let error = probe(searxng(&fake.url, headers)).await;
            assert_eq!(error.expect_err("no JSON"), JSON_OFF, "{status}");
        }
    }
    let fake = Fake::spawn(|_| {
        let mut answer = page(403, "<title>Just a moment...</title>");
        answer.1.push(("cf-mitigated", "challenge".to_owned()));
        answer
    })
    .await;
    let error = probe(searxng(&fake.url, &token(SECRET))).await;
    assert_eq!(error.expect_err("challenge"), BROWSER_CHECK);
}

#[tokio::test]
async fn a_redirect_carries_the_headers_on_the_own_origin_only() {
    let other = Fake::spawn(|_| json_answer(RESULTS)).await;
    let elsewhere = format!("{}/search", other.url);
    let fake =
        Fake::spawn(move |_| (302, vec![("location", elsewhere.clone())], String::new())).await;
    let error = probe(searxng(&fake.url, &token(SECRET))).await;
    assert_eq!(error.expect_err("other origin"), ELSEWHERE);
    assert_eq!(other.seen(), [""; 0], "the other origin is not asked");

    let fake = Fake::spawn(|request| {
        if request.starts_with("GET /search?") {
            (
                308,
                vec![("location", "/new?q=1".to_owned())],
                String::new(),
            )
        } else {
            json_answer(RESULTS)
        }
    })
    .await;
    probe(searxng(&fake.url, &token(SECRET)))
        .await
        .expect("results");
    let seen = fake.seen();
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|request| has_token(request)));

    let fake = Fake::spawn(|_| (302, vec![("location", "/".to_owned())], String::new())).await;
    let error = probe(searxng(&fake.url, &[])).await;
    assert_eq!(
        error.expect_err("circle"),
        "the source redirects in a circle"
    );
}

#[tokio::test]
async fn the_next_source_is_asked_when_one_fails_or_finds_nothing() {
    let refused = Fake::searxng(access_login).await;
    let empty = Fake::spawn(|_| json_answer(r#"{"results":[]}"#)).await;
    let good = Fake::searxng(access_login).await;
    let name = |name: &str, mut source: CustomSource| {
        source.name = name.to_owned();
        source
    };
    let cfg = config([
        name("Refused", searxng(&refused.url, &token("wrong"))),
        name("Empty", searxng(&empty.url, &[])),
        name("Good", searxng(&good.url, &token(SECRET))),
        name("Unasked", searxng(&refused.url, &[])),
    ]);
    let input = RawValue::from_string(r#"{"query":"rust"}"#.into()).expect("input");
    let run = async |cfg: &WebSearchConfig| {
        let tool = web_search_tool(cfg).expect("tool");
        tool.call(&Ctx::background(), &input, None)
            .await
            .expect("result")
    };
    let result = run(&cfg).await;
    assert!(!result.is_error, "{}", result.flatten());
    let out: Value = serde_json::from_str(&result.flatten()).expect("JSON");
    assert_eq!(out["backend"], "Good");
    assert_eq!(out["results"][0]["url"], "https://one.example/");
    assert_eq!(refused.seen().len(), 1);

    // All fail: what the model reads names neither the address nor a secret.
    let dead = {
        let gone = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        format!("http://{}", gone.local_addr().expect("address"))
    };
    let cfg = config([
        name("Refused", searxng(&refused.url, &token("wrong"))),
        name("Dead", searxng(&dead, &token(SECRET))),
    ]);
    let result = run(&cfg).await;
    assert!(result.is_error);
    let text = result.flatten();
    assert!(
        text.starts_with(&format!(
            "Error searching web via Refused: {ACCESS_REFUSED}; Dead: the source cannot be reached: "
        )),
        "{text}"
    );
    for hidden in ["127.0.0.1", "http", ID, SECRET, "wrong"] {
        assert!(!text.contains(hidden), "{hidden} in {text}");
    }
    // Nor does a configuration in a log.
    let shown = format!("{cfg:?}");
    assert!(!shown.contains(SECRET) && !shown.contains(ID), "{shown}");
}

#[tokio::test]
async fn an_unusable_builtin_is_left_out() {
    let good = Fake::spawn(|_| json_answer(RESULTS)).await;
    let mut cfg = config([searxng(&good.url, &[])]);
    cfg.sources
        .insert(0, SearchSource::Builtin("tavily".to_owned()));
    let found = web_search_probe(&Ctx::background(), &cfg, "q", 1).await;
    assert_eq!(found.expect("results").len(), 1);
    cfg.sources.truncate(1);
    let error = web_search_probe(&Ctx::background(), &cfg, "q", 1).await;
    assert!(
        error
            .expect_err("no key")
            .0
            .contains("requires a Tavily API key")
    );
}

#[tokio::test]
async fn a_passing_failure_is_tried_once_more() {
    let calls = Arc::new(Mutex::new(0));
    let count = Arc::clone(&calls);
    let fake = Fake::spawn(move |_| {
        let mut calls = count.lock().expect("calls");
        *calls += 1;
        match *calls {
            1 => page(502, "<h1>Bad gateway</h1>"),
            2 => json_answer(RESULTS),
            _ => page(503, "<h1>Unavailable</h1>"),
        }
    })
    .await;
    let source = searxng(&fake.url, &[]);
    assert_eq!(probe(source.clone()).await.expect("second").len(), 2);
    assert_eq!(probe(source).await.expect_err("both"), "HTTP 503");
    assert_eq!(*calls.lock().expect("calls"), 4);
}

#[tokio::test]
async fn answers_of_searxng_without_results_say_why() {
    for (answer, want) in [
        (
            json_answer(
                r#"{"results":[],"unresponsive_engines":[["google","Suspended: CAPTCHA"],["bing","timeout"]]}"#,
            ),
            "no results; engines that did not answer: google (Suspended: CAPTCHA), bing (timeout)",
        ),
        (
            (
                400,
                Vec::new(),
                r#"{"error":"Invalid value \"xx\" for parameter language"}"#.to_owned(),
            ),
            "HTTP 400: Invalid value \"xx\" for parameter language",
        ),
        (
            json_answer(r#"{"items":[]}"#),
            "the answer has no list at \"/results\"",
        ),
        (
            json_answer(&"[".repeat(MAX_FETCH_BYTES + 1)),
            "the answer is larger than 2 MiB",
        ),
    ] {
        let fake = Fake::spawn(move |_| answer.clone()).await;
        assert_eq!(
            probe(searxng(&fake.url, &[])).await.expect_err("nothing"),
            want
        );
    }
}

#[tokio::test]
async fn a_generic_api_is_asked_and_read_by_its_paths() {
    let fake = Fake::spawn(|_| {
        json_answer(
            r#"{"data":{"items":[{"name":"One","link":{"href":"https://one.example/"},"text":["a","b"],"n":7}]}}"#,
        )
    })
    .await;
    let api = JsonApi {
        method: JsonMethod::Post,
        body: r#"{"q": "{query}", "n": {count}}"#.into(),
        results_path: "data.items".into(),
        title_path: "$.name".into(),
        url_path: "/link/href".into(),
        snippet_path: "text".into(),
    };
    let address = format!("{}/v1/{{query}}?n={{count}}", fake.url);
    let source = CustomSource::new(
        "Api",
        &address,
        [("Authorization", "Bearer k")],
        CustomApi::Json(api.clone()),
    )
    .expect("source");
    let found = web_search_probe(
        &Ctx::background(),
        &config([source]),
        "a \"b\"/{count}\\",
        5,
    )
    .await
    .expect("results");
    assert_eq!(
        found,
        [SearchResult {
            title: "One".into(),
            url: "https://one.example/".into(),
            description: "a … b".into(),
            position: 1,
        }]
    );
    let seen = fake.seen();
    let (head, body) = seen[0].split_once("\r\n\r\n").expect("body");
    assert!(
        head.starts_with("POST /v1/a%20%22b%22%2F%7Bcount%7D%5C?n=5 HTTP/1.1\r\n"),
        "{head}"
    );
    assert!(head.contains("authorization: Bearer k"), "{head}");
    let body: Value = serde_json::from_str(body).expect("JSON body");
    assert_eq!(body, serde_json::json!({"q": "a \"b\"/{count}\\", "n": 5}));

    let html = Fake::spawn(|_| page(200, "<p>hi")).await;
    let get = JsonApi {
        method: JsonMethod::Get,
        ..api
    };
    let address = format!("{}/?q={{query}}", html.url);
    let source = CustomSource::new("Api", &address, [], CustomApi::Json(get)).expect("source");
    assert_eq!(probe(source).await.expect_err("page"), NOT_JSON);
}

#[tokio::test]
async fn a_credential_the_other_side_repeats_is_taken_out_of_the_error() {
    // The value starts before the place where a long text is cut.
    let long = "x".repeat(MAX_SAID_BYTES / 2 - 5);
    for body in [
        format!(r#"{{"error":"bad token {SECRET}"}}"#),
        format!(r#"{{"message":"{long}{SECRET}{long}{long}"}}"#),
        format!(r#"{{"error":{{"message":"no user {ID} with {SECRET}"}}}}"#),
    ] {
        let fake = Fake::spawn(move |_| (400, Vec::new(), body.clone())).await;
        let authorization = format!("Bearer {SECRET}");
        for headers in [
            &token(SECRET)[..],
            &[("Authorization", &authorization), ("X-Id", ID)],
        ] {
            let error = probe(searxng(&fake.url, headers)).await.expect_err("400");
            assert!(
                error.starts_with("HTTP 400: ") && error.contains("***"),
                "{error}"
            );
            for part in [ID, SECRET, &SECRET[..8], &SECRET[SECRET.len() - 8..]] {
                assert!(!error.contains(part), "{part} in {error}");
            }
        }
    }
    let engines = format!(r#"{{"results":[],"unresponsive_engines":[["x","key {SECRET}"]]}}"#);
    let fake = Fake::spawn(move |_| json_answer(&engines)).await;
    let error = probe(searxng(&fake.url, &token(SECRET))).await;
    assert_eq!(
        error.expect_err("nothing"),
        "no results; engines that did not answer: x (key ***)"
    );
}

#[tokio::test]
async fn only_a_service_token_is_said_to_be_refused() {
    let single = format!(r#"{{"cf-access-client-id":"{ID}","cf-access-client-secret":"wrong"}}"#);
    for (headers, want) in [
        ([("X-Custom", "value")], ACCESS_WITHOUT_TOKEN),
        ([("Authorization", &*single)], ACCESS_REFUSED),
    ] {
        let fake = Fake::searxng(access_login).await;
        let error = probe(searxng(&fake.url, &headers)).await;
        assert_eq!(error.expect_err("refused"), want);
    }
}

#[tokio::test]
async fn long_answers_are_bounded_and_stay_json() {
    let row = |title: Value, url: &str| serde_json::json!({"title": title, "url": url, "content": "\"é".repeat(9000)});
    let numbers = Value::from(vec![7; 200_000]);
    let far = format!("https://long.example/{}", "a".repeat(MAX_URL_BYTES));
    let mut rows = vec![
        row("é".repeat(100_000).into(), "https://one.example/"),
        row("too far".into(), &far),
        row(numbers, "https://two.example/"),
    ];
    rows.extend((0..20).map(|i| row("t".into(), &format!("https://more.example/{i}"))));
    let answer = serde_json::json!({"results": rows}).to_string();
    let fake = Fake::spawn(move |_| json_answer(&answer)).await;
    let source = searxng(&fake.url, &[]);
    let found = probe(source.clone()).await.expect("results");
    assert_eq!(found[0].title.len(), MAX_TITLE_BYTES);
    assert_eq!(found[1].url, "https://two.example/");
    assert!(found[1].title.starts_with("7 … 7") && found[1].title.len() < MAX_TITLE_BYTES + 8);
    assert!(
        found
            .iter()
            .all(|r| r.description.len() <= MAX_SNIPPET_BYTES)
    );

    let tool = web_search_tool(&config([source])).expect("tool");
    let input = RawValue::from_string(r#"{"query":"q","limit":20}"#.into()).expect("input");
    let result = tool.call(&Ctx::background(), &input, None).await;
    let text = result.expect("result").flatten();
    let out: Value = serde_json::from_str(&text).expect("whole JSON");
    let kept = out["results"].as_array().expect("results").len();
    assert!(
        (10..20).contains(&kept),
        "{kept} results in {} bytes",
        text.len()
    );
}

#[tokio::test]
async fn no_proxy_reads_the_headers() {
    let proxy = Fake::spawn(|_| json_answer(RESULTS)).await;
    let ask = async |address: &str, headers: &[(&str, &str)]| {
        let cfg = WebSearchConfig {
            proxy: proxy.url.clone(),
            ..config([searxng(address, headers)])
        };
        web_search_probe(&Ctx::background(), &cfg, "q", 5).await
    };
    let error = ask("http://s.example", &token(SECRET)).await;
    assert_eq!(error.expect_err("readable").0, READABLE_BY_PROXY);
    assert_eq!(proxy.seen(), [""; 0]);
    assert_eq!(
        ask("http://s.example", &[]).await.expect("results").len(),
        2
    );
    assert!(proxy.seen()[0].starts_with("GET http://s.example/search?q=q"));

    // For https:// it is asked for a tunnel only.
    ask("https://s.example", &token(SECRET))
        .await
        .expect_err("the fake opens no tunnel");
    let asked = proxy.seen().split_off(1);
    assert!(!asked.is_empty());
    for request in asked {
        assert!(request.starts_with("CONNECT s.example:443 "), "{request}");
        assert!(
            !request.contains(SECRET) && !request.contains(ID),
            "{request}"
        );
    }
}

#[test]
fn a_wrong_source_is_refused_without_its_values() {
    let searxng = |address: &str, headers: &[(&str, &str)]| {
        let api = CustomApi::Searxng(SearxngOptions::default());
        CustomSource::new("Home", address, headers.iter().copied(), api)
            .expect_err("wrong")
            .0
    };
    for address in [
        "s.example",
        "ftp://s.example",
        "https://{query}.example",
        "https://me:pass@s.example",
        "https://s.example/#a",
        "https://s.example/?a=b",
    ] {
        let error = searxng(address, &[]);
        assert!(
            !error.contains("s.example") && !error.contains("pass@"),
            "{error}"
        );
    }
    for headers in [
        &[("X-A", "line\nbreak")][..],
        &[("X A", "secret")],
        &[("Content-Length", "secret")],
        &[("X-A", "secret"), ("x-a", "secret")],
    ] {
        let error = searxng("https://s.example", headers);
        assert!(
            !error.contains("secret") && !error.contains("break"),
            "{error}"
        );
    }
    let json = |address: &str, body: &str, url_path: &str| {
        let api = JsonApi {
            method: JsonMethod::Post,
            body: body.into(),
            url_path: url_path.into(),
            ..JsonApi::default()
        };
        CustomSource::new("Api", address, [], CustomApi::Json(api)).is_ok()
    };
    assert!(json("https://s.example/?q={query}", "", "url"));
    assert!(json("https://s.example/", r#"{"q":"{query}"}"#, "url"));
    assert!(!json("https://s.example/", r#"{"q":"x"}"#, "url"));
    assert!(!json("https://s.example/", r#"{"q":{query}}"#, "url"));
    assert!(!json("https://s.example/?q={query}", "", ""));
}

#[test]
fn paths_become_pointers() {
    for (path, want) in [
        ("", ""),
        ("$", ""),
        ("results", "/results"),
        ("$.data.items[0].name", "/data/items/0/name"),
        ("data['a/b']", "/data/a~1b"),
        ("/data/x.y", "/data/x.y"),
    ] {
        assert_eq!(pointer(path), want, "{path}");
    }
}
