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
}
