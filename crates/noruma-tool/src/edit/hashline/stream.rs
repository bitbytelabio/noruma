//! Lazily formats a stream of UTF-8 bytes into hashline-numbered lines, yielded as bounded
//! text chunks (port of omp hashline `stream.ts`). Each chunk holds at most
//! `max_chunk_lines` lines and `max_chunk_bytes` UTF-8 bytes.

use std::collections::VecDeque;

use super::format::format_numbered_line;
use super::types::StreamOptions;

struct ChunkEmitter {
    line_number: usize,
    out: Vec<String>,
    bytes: usize,
    options: StreamOptions,
}

impl ChunkEmitter {
    fn flush(&mut self) -> Option<String> {
        if self.out.is_empty() {
            return None;
        }
        self.bytes = 0;
        Some(std::mem::take(&mut self.out).join("\n"))
    }

    fn push_line(&mut self, line: &str, chunks: &mut VecDeque<String>) {
        let formatted = format_numbered_line(self.line_number, line);
        self.line_number += 1;
        let sep = usize::from(!self.out.is_empty());
        let len = formatted.len();
        let overflow = self.out.len() >= self.options.max_chunk_lines
            || self.bytes + sep + len > self.options.max_chunk_bytes;
        if !self.out.is_empty() && overflow {
            chunks.extend(self.flush());
        }
        self.bytes += usize::from(!self.out.is_empty()) + len;
        self.out.push(formatted);
        if self.out.len() >= self.options.max_chunk_lines
            || self.bytes >= self.options.max_chunk_bytes
        {
            chunks.extend(self.flush());
        }
    }
}

/// Iterator of numbered-line chunks over byte chunks of a UTF-8 source.
pub struct StreamHashLines<I> {
    source: I,
    pending: Vec<u8>,
    emitter: ChunkEmitter,
    ready: VecDeque<String>,
    saw_any_line: bool,
    done: bool,
}

impl<I, B> StreamHashLines<I>
where
    I: Iterator<Item = B>,
    B: AsRef<[u8]>,
{
    pub fn new(source: impl IntoIterator<IntoIter = I>, options: StreamOptions) -> Self {
        StreamHashLines {
            source: source.into_iter(),
            pending: Vec::new(),
            emitter: ChunkEmitter {
                line_number: options.start_line,
                out: Vec::new(),
                bytes: 0,
                options,
            },
            ready: VecDeque::new(),
            saw_any_line: false,
            done: false,
        }
    }

    fn push_raw_line(&mut self, raw: &[u8]) {
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        self.saw_any_line = true;
        let line = String::from_utf8_lossy(raw);
        self.emitter.push_line(&line, &mut self.ready);
    }

    fn finish(&mut self) {
        self.done = true;
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            self.push_raw_line(&tail);
        }
        if !self.saw_any_line {
            self.emitter.push_line("", &mut self.ready);
        }
        self.ready.extend(self.emitter.flush());
    }
}

impl<I, B> Iterator for StreamHashLines<I>
where
    I: Iterator<Item = B>,
    B: AsRef<[u8]>,
{
    type Item = String;

    fn next(&mut self) -> Option<String> {
        loop {
            if let Some(chunk) = self.ready.pop_front() {
                return Some(chunk);
            }
            if self.done {
                return None;
            }
            match self.source.next() {
                Some(bytes) => {
                    self.pending.extend_from_slice(bytes.as_ref());
                    while let Some(nl) = self.pending.iter().position(|&b| b == b'\n') {
                        let line: Vec<u8> = self.pending.drain(..=nl).collect();
                        self.push_raw_line(&line[..nl]);
                    }
                }
                None => self.finish(),
            }
        }
    }
}

/// Formats `source` byte chunks into numbered-line chunks.
pub fn stream_hash_lines<I, B>(source: I, options: StreamOptions) -> StreamHashLines<I::IntoIter>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    StreamHashLines::new(source, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_by_lines_and_handles_split_lines() {
        let chunks: Vec<String> = stream_hash_lines(
            ["a\r\nb", "\nc"],
            StreamOptions {
                max_chunk_lines: 2,
                ..StreamOptions::default()
            },
        )
        .collect();
        assert_eq!(chunks, ["1:a\n2:b", "3:c"]);
        let empty: Vec<String> =
            stream_hash_lines(Vec::<&[u8]>::new(), StreamOptions::default()).collect();
        assert_eq!(empty, ["1:"]);
    }
}
