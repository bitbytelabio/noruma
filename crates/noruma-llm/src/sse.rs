//! High-throughput Server-Sent Events scanner backed by [`BytesMut`] and [`memchr`].
//!
//! Lines end at `\n`, trailing `\r`/`\n` trimmed, `data:` strips one leading space, other fields
//! ignored, and a partial last line at EOF is discarded.

use bytes::BytesMut;
use futures::StreamExt as _;

use crate::context::Body;
use crate::error::Result;

/// Streaming SSE frame scanner over a response body.
pub struct SseScanner {
    body: Body,
    buf: BytesMut,
    event_buf: Vec<u8>,
    data_buf: Vec<u8>,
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
    #[must_use]
    pub fn new(body: Body) -> Self {
        Self {
            body,
            buf: BytesMut::with_capacity(8192),
            event_buf: Vec::with_capacity(64),
            data_buf: Vec::with_capacity(1024),
            eof: false,
        }
    }

    /// Reads the next frame, or `Ok(None)` at EOF.
    pub async fn next(&mut self) -> Result<Option<Frame>> {
        self.event_buf.clear();
        self.data_buf.clear();
        loop {
            if let Some(nl) = memchr::memchr(b'\n', &self.buf) {
                let raw_line = self.buf.split_to(nl + 1);
                let mut line = &raw_line[..nl];
                while let Some(&b'\r' | &b'\n') = line.last() {
                    line = &line[..line.len() - 1];
                }
                if line.is_empty() {
                    if !self.data_buf.is_empty() || !self.event_buf.is_empty() {
                        return Ok(Some(self.finish_frame()));
                    }
                    continue;
                }
                if let Some(v) = line.strip_prefix(b"event:") {
                    self.event_buf.clear();
                    self.event_buf.extend_from_slice(v);
                } else if let Some(d) = line.strip_prefix(b"data:") {
                    let payload = d.strip_prefix(b" ").unwrap_or(d);
                    self.data_buf.extend_from_slice(payload);
                    self.data_buf.push(b'\n');
                }
                continue;
            }

            if self.eof {
                if !self.data_buf.is_empty() || !self.event_buf.is_empty() {
                    return Ok(Some(self.finish_frame()));
                }
                return Ok(None);
            }

            match self.body.next().await {
                Some(Ok(chunk)) => self.buf.extend_from_slice(&chunk),
                Some(Err(e)) => return Err(e),
                None => self.eof = true,
            }
        }
    }

    fn finish_frame(&mut self) -> Frame {
        while self.data_buf.last() == Some(&b'\n') {
            self.data_buf.pop();
        }
        let event = if self.event_buf.is_empty() {
            String::new()
        } else {
            match std::str::from_utf8(&self.event_buf) {
                Ok(s) => s.trim().to_owned(),
                Err(_) => String::from_utf8_lossy(&self.event_buf).trim().to_owned(),
            }
        };
        let data = if self.data_buf.is_empty() {
            String::new()
        } else {
            match std::str::from_utf8(&self.data_buf) {
                Ok(s) => s.to_owned(),
                Err(_) => String::from_utf8_lossy(&self.data_buf).into_owned(),
            }
        };
        self.event_buf.clear();
        self.data_buf.clear();
        Frame { event, data }
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use futures::stream;

    use super::*;
    use crate::error::LlmError;

    fn body(parts: &[&'static str]) -> Body {
        let chunks: Vec<Result<Bytes>> = parts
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
        let chunks: Vec<Result<Bytes>> = parts.iter().map(|p| Ok(Bytes::from_static(p))).collect();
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
        let chunks: Vec<Result<Bytes>> = vec![
            Ok(Bytes::from_static(b"data: a\n")),
            Err(LlmError::message("boom")),
        ];
        let mut s = SseScanner::new(stream::iter(chunks).boxed());
        let err = s.next().await.unwrap_err();
        assert_eq!(err.to_string(), "boom");
    }
}
