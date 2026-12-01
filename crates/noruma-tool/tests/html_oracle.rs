//! Replays the Go oracle's fixtures through the Rust port of `golang.org/x/net/html`.
//!
//! `tests/fixtures/html.jsonl` is written by `.ref/oracle/tool/html` (`go run . > ...`; committed as a subset: every webkit input, every 2nd generated line under
//! 20 kB, and the smallest large and limit-error lines): one
//! JSON object per input with the hex input, Go's `Parse` error text, the html5lib-format dump
//! of `parse_test.go` (as Go's `encoding/json` encodes it: invalid UTF-8 bytes become U+FFFD)
//! and the exact pre-order node list (hex bytes, attribute order, links). This test only reads
//! the file.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a malformed fixture file is a test failure"
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;

use noruma_tool::html::{Document, NodeId, NodeType, parse};

fn dump_utf8_per_byte(mut b: &[u8]) -> String {
    let mut out = String::with_capacity(b.len());
    while !b.is_empty() {
        match std::str::from_utf8(b) {
            Ok(s) => {
                out.push_str(s);
                break;
            }
            Err(e) => {
                let (good, rest) = b.split_at(e.valid_up_to());
                if let Ok(s) = std::str::from_utf8(good) {
                    out.push_str(s);
                }
                out.push('\u{FFFD}');
                b = &rest[1..];
            }
        }
    }
    out
}

fn oracle_case_dump(doc: &Document) -> String {
    dump_utf8_per_byte(&dump(doc))
}
struct Fixture {
    input: Vec<u8>,
    error: String,
    dump: String,
    nodes: Vec<String>,
}

/// A JSON value of the fixture format: strings and arrays of strings.
enum Value {
    Str(String),
    Arr(Vec<String>),
}

/// A minimal JSON reader for the fixture lines.
struct Reader<'src> {
    s: &'src [u8],
    i: usize,
}

impl Reader<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn expect(&mut self, c: u8) {
        self.ws();
        assert_eq!(
            self.s[self.i], c,
            "fixture JSON: expected {:?} at {}",
            c as char, self.i
        );
        self.i += 1;
    }

    fn hex4(&mut self) -> u32 {
        let h = std::str::from_utf8(&self.s[self.i..self.i + 4]).expect("hex escape");
        self.i += 4;
        u32::from_str_radix(h, 16).expect("hex escape")
    }

    fn string(&mut self) -> String {
        self.expect(b'"');
        let mut out = Vec::new();
        loop {
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = self.s[self.i];
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let mut u = self.hex4();
                            if (0xd800..0xdc00).contains(&u) && self.s[self.i..].starts_with(b"\\u")
                            {
                                self.i += 2;
                                let lo = self.hex4();
                                u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
                            }
                            let ch = char::from_u32(u).unwrap_or('\u{fffd}');
                            out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                        _ => panic!("fixture JSON: bad escape {:?}", e as char),
                    }
                }
                _ => out.push(c),
            }
        }
        String::from_utf8(out).expect("fixture JSON strings are UTF-8")
    }

    fn value(&mut self) -> Value {
        self.ws();
        if self.s[self.i] == b'[' {
            self.i += 1;
            let mut items = Vec::new();
            self.ws();
            if self.s[self.i] == b']' {
                self.i += 1;
                return Value::Arr(items);
            }
            loop {
                items.push(self.string());
                self.ws();
                let c = self.s[self.i];
                self.i += 1;
                match c {
                    b',' => continue,
                    b']' => return Value::Arr(items),
                    _ => panic!("fixture JSON: bad array"),
                }
            }
        }
        Value::Str(self.string())
    }

    fn object(&mut self) -> HashMap<String, Value> {
        let mut m = HashMap::new();
        self.expect(b'{');
        loop {
            let k = self.string();
            self.expect(b':');
            let v = self.value();
            m.insert(k, v);
            self.ws();
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b',' => continue,
                b'}' => return m,
                _ => panic!("fixture JSON: bad object"),
            }
        }
    }
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(2 * b.len());
    for c in b {
        write!(s, "{c:02x}").expect("write to String");
    }
    s
}

fn fixture(line: &str) -> Fixture {
    let mut m = Reader {
        s: line.as_bytes(),
        i: 0,
    }
    .object();
    let mut take_str = |k: &str| match m.remove(k) {
        Some(Value::Str(s)) => s,
        _ => panic!("fixture JSON: missing string {k}"),
    };
    let input = unhex(&take_str("input_hex"));
    let error = take_str("error");
    let dump = take_str("dump");
    let nodes = match m.remove("nodes") {
        Some(Value::Arr(a)) => a,
        _ => panic!("fixture JSON: missing nodes"),
    };
    Fixture {
        input,
        error,
        dump,
        nodes,
    }
}

fn dump_indent(w: &mut Vec<u8>, level: usize) {
    w.extend_from_slice(b"| ");
    for _ in 0..level {
        w.extend_from_slice(b"  ");
    }
}

/// `parse_test.go`'s `dumpLevel`.
fn dump_level(doc: &Document, w: &mut Vec<u8>, id: NodeId, level: usize) {
    dump_indent(w, level);
    let mut level = level + 1;
    let n = doc.node(id);
    match n.node_type {
        NodeType::Element => {
            w.push(b'<');
            if !n.namespace.is_empty() {
                w.extend_from_slice(&n.namespace);
                w.push(b' ');
            }
            w.extend_from_slice(&n.data);
            w.push(b'>');
            let mut attr = n.attr.clone();
            attr.sort_by(|x, y| {
                x.namespace
                    .cmp(&y.namespace)
                    .then_with(|| x.key.cmp(&y.key))
            });
            for a in &attr {
                w.push(b'\n');
                dump_indent(w, level);
                if !a.namespace.is_empty() {
                    w.extend_from_slice(&a.namespace);
                    w.push(b' ');
                }
                w.extend_from_slice(&a.key);
                w.extend_from_slice(b"=\"");
                w.extend_from_slice(&a.val);
                w.push(b'"');
            }
            if n.namespace.is_empty() && n.data_atom.string() == b"template" {
                w.push(b'\n');
                dump_indent(w, level);
                level += 1;
                w.extend_from_slice(b"content");
            }
        }
        NodeType::Text => {
            w.push(b'"');
            w.extend_from_slice(&n.data);
            w.push(b'"');
        }
        NodeType::Comment => {
            w.extend_from_slice(b"<!-- ");
            w.extend_from_slice(&n.data);
            w.extend_from_slice(b" -->");
        }
        NodeType::Doctype => {
            w.extend_from_slice(b"<!DOCTYPE ");
            w.extend_from_slice(&n.data);
            let (mut p, mut s): (&[u8], &[u8]) = (b"", b"");
            for a in &n.attr {
                match a.key.as_slice() {
                    b"public" => p = &a.val,
                    b"system" => s = &a.val,
                    _ => {}
                }
            }
            if !p.is_empty() || !s.is_empty() {
                w.extend_from_slice(b" \"");
                w.extend_from_slice(p);
                w.extend_from_slice(b"\" \"");
                w.extend_from_slice(s);
                w.push(b'"');
            }
            w.push(b'>');
        }
        other => panic!("unexpected node type {other:?} in the tree"),
    }
    w.push(b'\n');
    let mut c = n.first_child;
    while let Some(id) = c {
        dump_level(doc, w, id, level);
        c = doc.node(id).next_sibling;
    }
}

/// `parse_test.go`'s `dump`.
fn dump(doc: &Document) -> Vec<u8> {
    let mut w = Vec::new();
    let mut c = doc.node(doc.root()).first_child;
    while let Some(id) = c {
        dump_level(doc, &mut w, id, 0);
        c = doc.node(id).next_sibling;
    }
    w
}

/// The oracle's `maxNodes`.
const MAX_NODES: usize = 4_000_000;

/// The oracle's `nodes`: every node reachable from the root in pre-order, with exact bytes,
/// attribute order and links.
fn nodes(doc: &Document) -> Vec<String> {
    let mut order = Vec::new();
    let mut index: HashMap<NodeId, usize> = HashMap::new();
    let mut stack = vec![doc.root()];
    while let Some(n) = stack.pop() {
        if order.len() >= MAX_NODES {
            return vec!["CYCLE".to_owned()];
        }
        index.insert(n, order.len());
        order.push(n);
        let mut kids = Vec::new();
        let mut c = doc.node(n).first_child;
        while let Some(k) = c {
            kids.push(k);
            if kids.len() > MAX_NODES {
                return vec!["CYCLE".to_owned()];
            }
            c = doc.node(k).next_sibling;
        }
        stack.extend(kids.into_iter().rev());
    }
    let link = |l: Option<NodeId>| match l {
        None => "-".to_owned(),
        Some(l) => index
            .get(&l)
            .map_or_else(|| "?".to_owned(), ToString::to_string),
    };
    order
        .iter()
        .map(|&id| {
            let n = doc.node(id);
            let typ = match n.node_type {
                NodeType::Error => 0,
                NodeType::Text => 1,
                NodeType::Document => 2,
                NodeType::Element => 3,
                NodeType::Comment => 4,
                NodeType::Doctype => 5,
                NodeType::Raw => 6,
            };
            let attrs: Vec<String> = n
                .attr
                .iter()
                .map(|a| format!("{}:{}={}", hex(&a.namespace), hex(&a.key), hex(&a.val)))
                .collect();
            let links = [
                n.parent,
                n.first_child,
                n.last_child,
                n.prev_sibling,
                n.next_sibling,
            ]
            .map(link)
            .join(",");
            format!(
                "{typ}|{}|{}|{}|{}|{links}",
                hex(&n.namespace),
                hex(&n.data),
                hex(n.data_atom.string()),
                attrs.join(",")
            )
        })
        .collect()
}

/// The first line where two texts differ, for the mismatch report.
fn first_diff(want: &str, got: &str) -> String {
    for (i, (w, g)) in want.lines().zip(got.lines()).enumerate() {
        if w != g {
            return format!("line {i}:\n    want {w:?}\n    got  {g:?}");
        }
    }
    format!(
        "line counts differ: want {} got {}",
        want.lines().count(),
        got.lines().count()
    )
}

#[test]
fn oracle_fixtures_match_go() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/html.jsonl");
    let data = fs::read_to_string(path).expect("read fixtures");
    let mut total = 0;
    let mut mismatches = Vec::new();
    for (lineno, line) in data.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        total += 1;
        let fx = fixture(line);
        let (error, dump_got, nodes_got) = match parse(&fx.input) {
            Ok(doc) => (String::new(), oracle_case_dump(&doc), nodes(&doc)),
            Err(e) => (e.message().to_owned(), String::new(), Vec::new()),
        };
        let mut problems = Vec::new();
        if error != fx.error {
            problems.push(format!("error: want {:?} got {:?}", fx.error, error));
        }
        if dump_got != fx.dump {
            problems.push(format!("dump: {}", first_diff(&fx.dump, &dump_got)));
        }
        if nodes_got != fx.nodes {
            problems.push(format!(
                "nodes: {}",
                first_diff(&fx.nodes.join("\n"), &nodes_got.join("\n"))
            ));
        }
        if !problems.is_empty() {
            mismatches.push((lineno + 1, fx.input, problems));
        }
    }
    for (lineno, input, problems) in mismatches.iter().take(10) {
        let shown = String::from_utf8_lossy(&input[..input.len().min(600)]);
        eprintln!("fixture line {lineno}: input {shown:?}");
        if input.len() <= 300 {
            eprintln!("  input hex {}", hex(input));
        }
        for p in problems {
            eprintln!("  {p}");
        }
    }
    assert!(total >= 5500, "only {total} fixtures");
    assert!(
        mismatches.is_empty(),
        "{} of {total} fixtures differ from Go",
        mismatches.len()
    );
    eprintln!("{total} fixtures match Go");
}
