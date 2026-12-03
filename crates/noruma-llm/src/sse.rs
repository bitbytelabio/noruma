//! Server-Sent Events scanner: lines end at `\n`, trailing `\r`/`\n` trimmed, `data:` strips one
//! leading space, other fields ignored, partial last line at EOF discarded.

use futures::StreamExt as _;

use super::context::{Body, Error};

/// Streaming SSE frame scanner over a response body.
pub struct SseScanner {
    body: Body,
    buf: Vec<u8>,
    eof: bool,
}

/// One SSE frame: trimmed `event:` name and newline-joined `data:` lines.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Frame {
    /// Event name (empty when omitted).
    pub event: String,
    /// Data payload, lines joined by `\n`.
    pub data: String,
}

impl SseScanner {
    /// Creates a scanner over `body`.
    pub fn new(body: Body) -> SseScanner {
        SseScanner {
            body,
            buf: Vec::new(),
            eof: false,
        }
    }

    async fn read_line(&mut self) -> Result<Option<Vec<u8>>, Error> {
        loop {
            if let Some(i) = self.buf.iter().position(|&c| c == b'\n') {
                let rest = self.buf.split_off(i + 1);
                return Ok(Some(std::mem::replace(&mut self.buf, rest)));
            }
            if self.eof {
                return Ok(None);
            }
            match self.body.next().await {
                Some(Ok(chunk)) => self.buf.extend_from_slice(&chunk),
                Some(Err(e)) => return Err(e),
                None => self.eof = true,
            }
        }
    }

    /// Reads the next frame, or `Ok(None)` at EOF.
    pub async fn next(&mut self) -> Result<Option<Frame>, Error> {
        let mut event = Vec::new();
        let mut buf = Vec::new();
        loop {
            let Some(mut line) = self.read_line().await? else {
                if !buf.is_empty() || !event.is_empty() {
                    return Ok(Some(finish(event, buf)));
                }
                return Ok(None);
            };
            while matches!(line.last(), Some(b'\r' | b'\n')) {
                line.pop();
            }
            if line.is_empty() {
                if !buf.is_empty() || !event.is_empty() {
                    return Ok(Some(finish(event, buf)));
                }
                continue;
            }
            if let Some(v) = line.strip_prefix(b"event:") {
                event = v.to_vec();
            } else if let Some(d) = line.strip_prefix(b"data:") {
                buf.extend_from_slice(d.strip_prefix(b" ").unwrap_or(d));
                buf.push(b'\n');
            }
        }
    }
}

fn finish(event: Vec<u8>, mut data: Vec<u8>) -> Frame {
    while data.last() == Some(&b'\n') {
        data.pop();
    }
    Frame {
        event: String::from_utf8_lossy(&event).trim().to_owned(),
        data: String::from_utf8_lossy(&data).into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use futures::stream;

    fn body(parts: &[&'static str]) -> Body {
        let chunks: Vec<Result<Bytes, Error>> = parts
            .iter()
            .map(|p| Ok(Bytes::from_static(p.as_bytes())))
            .collect();
        stream::iter(chunks).boxed()
    }

    async fn frames(parts: &[&'static str]) -> Vec<(String, String)> {
        let mut s = SseScanner::new(body(parts));
        let mut out = Vec::new();
        while let Ok(Some(f)) = s.next().await {
            out.push((f.event, f.data));
        }
        out
    }

    #[tokio::test]
    async fn scanner_handles_chunks_and_eof() {
        let got = frames(&[
            "event:  a \r\ndata: x\r\nda",
            "ta:y\nid: 1\n: c\n\n\n",
            "data: last\n",
            "data: dropped",
        ])
        .await;
        assert_eq!(
            got,
            vec![("a".into(), "x\ny".into()), (String::new(), "last".into())],
            "partial final line is dropped at EOF"
        );
    }

    fn body_bytes(parts: &[&'static [u8]]) -> Body {
        let chunks: Vec<Result<Bytes, Error>> =
            parts.iter().map(|p| Ok(Bytes::from_static(p))).collect();
        stream::iter(chunks).boxed()
    }

    fn pair(event: &str, data: &str) -> (String, String) {
        (event.to_owned(), data.to_owned())
    }

    #[tokio::test]
    async fn crlf_blank_separator() {
        assert_eq!(
            frames(&["data: a\r\n\r\ndata: b\r\n\r\n"]).await,
            vec![pair("", "a"), pair("", "b")]
        );
    }

    #[tokio::test]
    async fn space_stripping() {
        assert_eq!(frames(&["data:x\n\n"]).await, vec![pair("", "x")]);
        assert_eq!(frames(&["data:  two\n\n"]).await, vec![pair("", " two")]);
    }

    #[tokio::test]
    async fn event_only_and_empty_data_frames() {
        assert_eq!(frames(&["event: ping\n\n"]).await, vec![pair("ping", "")]);
        assert_eq!(frames(&["data:\n\n"]).await, vec![pair("", "")]);
    }

    #[tokio::test]
    async fn event_does_not_leak_between_frames() {
        assert_eq!(
            frames(&["event: a\ndata: 1\n\ndata: 2\n\n"]).await,
            vec![pair("a", "1"), pair("", "2")]
        );
    }

    #[tokio::test]
    async fn utf8_split_across_chunks() {
        let mut s = SseScanner::new(body_bytes(&[b"data: \xC3", b"\xA9\n\n"]));
        let f = s.next().await.unwrap().unwrap();
        assert_eq!(f.data, "\u{e9}");
        assert!(s.next().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn stream_error_propagates() {
        let chunks: Vec<Result<Bytes, Error>> = vec![
            Ok(Bytes::from_static(b"data: a\n")),
            Err(crate::context::errorf("boom")),
        ];
        let mut s = SseScanner::new(stream::iter(chunks).boxed());
        let err = s.next().await.unwrap_err();
        assert!(err.to_string().contains("boom"), "{err}");
    }
}
