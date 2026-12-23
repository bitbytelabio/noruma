//! `Content-Length` framing for Debug Adapter Protocol messages.

use serde_json::Value;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt as _, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _,
};

use crate::error::{DapError, Result};

const MAX_HEADER: usize = 16 * 1024;
const MAX_BODY: usize = 256 * 1024 * 1024;

/// Writes one framed message and flushes.
pub async fn write_message<W: AsyncWrite + Unpin>(w: &mut W, body: &Value) -> Result<()> {
    let json = serde_json::to_vec(body)?;
    let mut buf = format!("Content-Length: {}\r\n\r\n", json.len()).into_bytes();
    buf.extend_from_slice(&json);
    w.write_all(&buf).await?;
    w.flush().await?;
    Ok(())
}

/// Reads one framed message; `Ok(None)` on a clean EOF before a header. Header blocks without
/// `Content-Length` are dropped (resync).
pub async fn read_message<R: AsyncBufRead + Unpin>(r: &mut R) -> Result<Option<Value>> {
    loop {
        let mut header_len = 0usize;
        let mut started = false;
        let mut content_length: Option<usize> = None;
        loop {
            let mut line = Vec::new();
            let limit = (MAX_HEADER + 1 - header_len) as u64;
            let n = (&mut *r).take(limit).read_until(b'\n', &mut line).await?;
            header_len += n;
            if header_len > MAX_HEADER {
                return Err(DapError::Framing("DAP header exceeds 16 KiB".into()));
            }
            if n == 0 {
                return if started {
                    Err(DapError::Framing("DAP stream ended mid-message".into()))
                } else {
                    Ok(None)
                };
            }
            started = true;
            if !line.ends_with(b"\n") {
                return Err(DapError::Framing("DAP stream ended mid-message".into()));
            }
            let text = String::from_utf8_lossy(&line);
            let text = text.trim_end_matches(['\r', '\n']);
            if text.is_empty() {
                break;
            }
            if let Some((name, value)) = text.split_once(':')
                && name.trim().eq_ignore_ascii_case("content-length")
            {
                let trimmed = value.trim();
                let parsed: usize = trimmed.parse().map_err(|_| {
                    DapError::Framing(format!("invalid DAP Content-Length: {trimmed:?}"))
                })?;
                if let Some(prev) = content_length
                    && prev != parsed
                {
                    return Err(DapError::Framing(format!(
                        "conflicting DAP Content-Length headers: {prev} vs {parsed}"
                    )));
                }
                content_length = Some(parsed);
            }
        }
        let Some(len) = content_length else {
            continue;
        };
        if len > MAX_BODY {
            return Err(DapError::Framing("DAP body exceeds 256 MiB".into()));
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body)
            .await
            .map_err(|_| DapError::Framing("DAP stream ended mid-message".into()))?;
        // The frame is whole whatever is in it: one bad message does not end the session.
        if let Some(msg) = parse_body(&body) {
            return Ok(Some(msg));
        }
    }
}

/// Parses a message. debugpy passes on what the debuggee prints with every byte that is no UTF-8
/// as an unpaired surrogate (`\udcff`), which `serde_json` refuses: those become U+FFFD.
fn parse_body(body: &[u8]) -> Option<Value> {
    serde_json::from_slice(body)
        .or_else(|_| serde_json::from_str(&repair_surrogates(&String::from_utf8_lossy(body))))
        .ok()
}

/// `text` with every `\uXXXX` escape of an unpaired surrogate replaced by U+FFFD.
fn repair_surrogates(text: &str) -> String {
    /// The code unit of the `\uXXXX` escape at the start of `s`.
    fn unit(s: &str) -> Option<u32> {
        let hex = s.strip_prefix("\\u")?.get(..4)?;
        u32::from_str_radix(hex, 16).ok()
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let len = match unit(rest) {
            Some(0xd800..=0xdbff) if matches!(unit(&rest[6..]), Some(0xdc00..=0xdfff)) => 12,
            Some(0xd800..=0xdfff) => {
                out.push('\u{fffd}');
                rest = &rest[6..];
                continue;
            }
            Some(_) => 6,
            // The backslash and what it escapes.
            None => 1 + rest[1..].chars().next().map_or(0, char::len_utf8),
        };
        out.push_str(&rest[..len]);
        rest = &rest[len..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{BufReader, duplex};

    #[tokio::test]
    async fn round_trip_and_two_in_one_buffer() {
        let (mut a, b) = duplex(4096);
        write_message(&mut a, &json!({"seq":1})).await.unwrap();
        write_message(&mut a, &json!({"seq":2,"x":"é"}))
            .await
            .unwrap();
        drop(a);
        let mut r = BufReader::new(b);
        assert_eq!(read_message(&mut r).await.unwrap(), Some(json!({"seq":1})));
        assert_eq!(
            read_message(&mut r).await.unwrap(),
            Some(json!({"seq":2,"x":"é"}))
        );
        assert_eq!(read_message(&mut r).await.unwrap(), None);
    }

    #[tokio::test]
    async fn output_that_is_not_utf8_does_not_end_the_stream() {
        let (mut a, b) = duplex(4096);
        // The first body is what debugpy 1.8.22 sends for the bytes `a\xffb\xc3\n`.
        for body in [
            &br#"{"output":"a\udcffb\udcc3\n\ud83d\ude00 \\udcff"}"#[..],
            b"{\"output\":\"raw \xff\"}",
            b"{ not json",
            b"{\"seq\":9}",
        ] {
            let head = format!("Content-Length: {}\r\n\r\n", body.len());
            a.write_all(head.as_bytes()).await.unwrap();
            a.write_all(body).await.unwrap();
        }
        drop(a);
        let mut r = BufReader::new(b);
        let mut next = async || read_message(&mut r).await.unwrap();
        assert_eq!(
            next().await,
            Some(json!({"output": "a\u{fffd}b\u{fffd}\n\u{1f600} \\udcff"}))
        );
        assert_eq!(next().await, Some(json!({"output": "raw \u{fffd}"})));
        assert_eq!(next().await, Some(json!({"seq": 9})));
        assert_eq!(next().await, None);
    }

    #[tokio::test]
    async fn block_without_length_is_skipped() {
        let (mut a, b) = duplex(4096);
        a.write_all(b"X-Junk: 1\r\n\r\ncontent-length: 2\r\n\r\n{}")
            .await
            .unwrap();
        drop(a);
        let mut r = BufReader::new(b);
        assert_eq!(read_message(&mut r).await.unwrap(), Some(json!({})));
    }

    #[tokio::test]
    async fn oversize_header_and_mid_message_eof() {
        let (mut a, b) = duplex(64 * 1024);
        a.write_all(&vec![b'a'; 17 * 1024]).await.unwrap();
        drop(a);
        let mut r = BufReader::new(b);
        assert_eq!(
            read_message(&mut r).await.unwrap_err().to_string(),
            "DAP header exceeds 16 KiB"
        );

        let (mut a, b) = duplex(4096);
        a.write_all(b"Content-Length: 10\r\n\r\n{}").await.unwrap();
        drop(a);
        let mut r = BufReader::new(b);
        assert_eq!(
            read_message(&mut r).await.unwrap_err().to_string(),
            "DAP stream ended mid-message"
        );

        let (mut a, b) = duplex(4096);
        a.write_all(b"Content-Length: nope\r\n\r\n{}")
            .await
            .unwrap();
        drop(a);
        let mut r = BufReader::new(b);
        assert!(
            read_message(&mut r)
                .await
                .unwrap_err()
                .to_string()
                .contains("invalid DAP Content-Length")
        );
    }
}
