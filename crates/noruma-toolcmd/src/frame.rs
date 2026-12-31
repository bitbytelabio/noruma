//! The messages of the link, on the wire `u32 BE payload length | u8 kind | u32 BE call | payload`.
//! The supervisor speaks them with the host, a client with the supervisor; between those two the
//! call number means nothing.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Largest payload of a frame that carries a part of an input or an answer.
pub const MAX_CHUNK: usize = 64 * 1024;
/// Largest payload of any frame.
const MAX_PAYLOAD: usize = 4 << 20;
const HEADER: usize = 9;

/// One message about call `call`; 0 where it is about none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub call: u32,
    pub body: Body,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Body {
    /// To the host: a part of the [`Request`] of a call, as JSON.
    Input(Vec<u8>),
    /// To the host: the request is complete.
    Run,
    /// To the host: the client wrote out this many bytes of its answer.
    Ack(u32),
    /// To the host: the client is gone.
    Gone,
    /// To the supervisor, first of all: what the command may call.
    Start(Start),
    /// To the client: bytes for its standard output.
    Out(Vec<u8>),
    /// To the client: bytes for its standard error.
    Err(Vec<u8>),
    /// To the client: a part of an image. It counts toward the answer like [`Body::Out`].
    Image(Vec<u8>),
    /// To the client: the image is complete; put it into a file with this extension.
    Save(String),
    /// To the client, last: its exit status.
    Exit(u8),
    /// To the client, last: the argument with this number, from 0, is what a `-j` names. It calls
    /// again with what that holds.
    Read(u32),
    /// To the supervisor: no call is answered any more, and why.
    End(String),
}

/// What a command may call.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Start {
    /// Names that become commands.
    pub commands: Vec<String>,
    /// Address schemes, without `://`.
    pub schemes: Vec<String>,
}

/// One call as the client got it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    /// The name it was started by.
    pub name: String,
    pub args: Vec<Arg>,
    /// Its working directory.
    pub cwd: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Arg {
    Text(String),
    /// The text of what `origin`, an `@file` or `-` behind a `-j`, names.
    Source {
        origin: String,
        text: String,
    },
}

/// Bytes that are no frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadFrame;

impl fmt::Display for BadFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the tool link carries something that is no message")
    }
}

impl std::error::Error for BadFrame {}

/// `bytes` in parts that fit a frame.
pub fn chunks(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    bytes.chunks(MAX_CHUNK)
}

impl Frame {
    #[must_use]
    pub fn new(call: u32, body: Body) -> Self {
        Self { call, body }
    }

    /// Appends the bytes of the frame to `out`.
    pub fn encode(&self, out: &mut Vec<u8>) {
        let number;
        let json;
        let (kind, payload): (u8, &[u8]) = match &self.body {
            Body::Input(b) => (1, b),
            Body::Run => (2, &[]),
            Body::Ack(n) => {
                number = n.to_be_bytes();
                (3, &number)
            }
            Body::Gone => (4, &[]),
            Body::Start(start) => {
                json = serde_json::to_vec(start).expect("strings serialize");
                (16, &json)
            }
            Body::Out(b) => (17, b),
            Body::Err(b) => (18, b),
            Body::Exit(code) => (19, std::slice::from_ref(code)),
            Body::End(why) => (20, why.as_bytes()),
            Body::Image(b) => (21, b),
            Body::Save(extension) => (22, extension.as_bytes()),
            Body::Read(at) => {
                number = at.to_be_bytes();
                (23, &number)
            }
        };
        let len = u32::try_from(payload.len()).expect("a payload is far below 4 GiB");
        out.reserve(HEADER + payload.len());
        out.extend_from_slice(&len.to_be_bytes());
        out.push(kind);
        out.extend_from_slice(&self.call.to_be_bytes());
        out.extend_from_slice(payload);
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode(&mut out);
        out
    }
}

fn body(kind: u8, payload: &[u8]) -> Result<Body, BadFrame> {
    let text = || {
        std::str::from_utf8(payload)
            .map(str::to_owned)
            .map_err(|_| BadFrame)
    };
    Ok(match (kind, payload) {
        (1, _) => Body::Input(payload.to_vec()),
        (2, []) => Body::Run,
        (3, &[a, b, c, d]) => Body::Ack(u32::from_be_bytes([a, b, c, d])),
        (4, []) => Body::Gone,
        (16, _) => Body::Start(serde_json::from_slice(payload).map_err(|_| BadFrame)?),
        (17, _) => Body::Out(payload.to_vec()),
        (18, _) => Body::Err(payload.to_vec()),
        (19, &[code]) => Body::Exit(code),
        (20, _) => Body::End(text()?),
        (21, _) => Body::Image(payload.to_vec()),
        (22, _) => Body::Save(text()?),
        (23, &[a, b, c, d]) => Body::Read(u32::from_be_bytes([a, b, c, d])),
        _ => return Err(BadFrame),
    })
}

/// Cuts the bytes of a stream into frames.
#[derive(Debug, Default)]
pub struct Decoder {
    buf: Vec<u8>,
    /// Bytes at the start of `buf` that were handed out already.
    done: usize,
}

impl Decoder {
    pub fn push(&mut self, bytes: &[u8]) {
        if self.done > 0 {
            self.buf.drain(..self.done);
            self.done = 0;
        }
        self.buf.extend_from_slice(bytes);
    }

    /// The next whole frame; `None` until more bytes came.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, BadFrame> {
        let rest = &self.buf[self.done..];
        let Some((&[a, b, c, d, kind, e, f, g, h], rest)) = rest.split_first_chunk::<HEADER>()
        else {
            return Ok(None);
        };
        let len = u32::from_be_bytes([a, b, c, d]) as usize;
        if len > MAX_PAYLOAD {
            return Err(BadFrame);
        }
        let Some(payload) = rest.get(..len) else {
            return Ok(None);
        };
        let frame = Frame::new(u32::from_be_bytes([e, f, g, h]), body(kind, payload)?);
        self.done += HEADER + len;
        Ok(Some(frame))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_survive_any_cut_of_the_stream() {
        let start = Start {
            commands: vec!["traffic_get".to_owned()],
            schemes: vec!["proc".to_owned()],
        };
        let sent: Vec<Frame> = [
            Body::Input(b"{\"name\"".to_vec()),
            Body::Input(Vec::new()),
            Body::Run,
            Body::Ack(65_536),
            Body::Gone,
            Body::Start(start),
            Body::Out(vec![0, 255, b'\n']),
            Body::Err("nề".as_bytes().to_vec()),
            Body::Exit(2),
            Body::End("over".to_owned()),
            Body::Image(vec![137, 80]),
            Body::Save("png".to_owned()),
            Body::Read(3),
        ]
        .into_iter()
        .zip(1..)
        .map(|(body, call)| Frame::new(call, body))
        .collect();
        let wire: Vec<u8> = sent.iter().flat_map(Frame::to_bytes).collect();
        for step in [1, 2, 7, wire.len()] {
            let mut decoder = Decoder::default();
            let mut got = Vec::new();
            for part in wire.chunks(step) {
                decoder.push(part);
                while let Some(frame) = decoder.next_frame().expect("valid frames") {
                    got.push(frame);
                }
            }
            assert_eq!(got, sent, "cut every {step} bytes");
        }
    }

    #[test]
    fn a_stream_that_is_no_link_is_refused() {
        for bytes in [
            &b"bash: line 1: no such thing\n"[..],
            &[0, 0, 0, 0, 99, 0, 0, 0, 0],
            &[0, 0, 0, 1, 2, 0, 0, 0, 0, 7],
        ] {
            let mut decoder = Decoder::default();
            decoder.push(bytes);
            assert_eq!(decoder.next_frame(), Err(BadFrame), "{bytes:?}");
        }
    }

    #[test]
    fn a_request_tells_text_from_what_a_file_held() {
        let request = Request {
            name: "traffic_replay".to_owned(),
            args: vec![
                Arg::Text("-j".to_owned()),
                Arg::Source {
                    origin: "@a.json".to_owned(),
                    text: "{}".to_owned(),
                },
            ],
            cwd: "/work".to_owned(),
        };
        let json = serde_json::to_string(&request).expect("strings serialize");
        assert_eq!(
            serde_json::from_str::<Request>(&json).expect("round trip"),
            request
        );
    }
}
