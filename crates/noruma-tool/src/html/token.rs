//! Port of `token.go`: the tokenizer, reading the whole input as Go reads a `bytes.Reader`.
//!
//! Go reads the input through a growing buffer and rebases its spans when it compacts; the spans
//! here are absolute offsets into the input, which addresses the same bytes. Go's `io.EOF` is
//! the only error a `bytes.Reader` produces (no `SetMaxBuf` limit), so `err` is a flag.

use std::collections::HashSet;

use super::atom::{self, Atom};
use super::escape::{lower, unescape};
use super::node::Attribute;

/// Go `TokenType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TokenType {
    /// Go `ErrorToken`: end of input.
    Error,
    /// Go `TextToken`.
    Text,
    /// Go `StartTagToken`.
    StartTag,
    /// Go `EndTagToken`.
    EndTag,
    /// Go `SelfClosingTagToken`.
    SelfClosingTag,
    /// Go `CommentToken`.
    Comment,
    /// Go `DoctypeToken`.
    Doctype,
}

/// Go `Token`: data is unescaped; for tags, `data_atom` is the atom of `data` or zero.
#[derive(Clone, Debug)]
pub(super) struct Token {
    pub(super) typ: TokenType,
    pub(super) data_atom: Atom,
    pub(super) data: Vec<u8>,
    pub(super) attr: Vec<Attribute>,
}

/// Go `span`: a byte range of the input, start inclusive, end exclusive.
#[derive(Clone, Copy, Debug, Default)]
struct Span {
    start: usize,
    end: usize,
}

/// Go `Tokenizer`.
pub(super) struct Tokenizer<'src> {
    /// The whole input (Go's `buf` holds the part read so far).
    buf: &'src [u8],
    /// The type of the current token.
    tt: TokenType,
    /// Go's `err != nil`: the end of the input was reached.
    err: bool,
    /// `buf[raw.start..raw.end]` holds the raw bytes of the current token.
    raw: Span,
    /// `buf[data.start..data.end]` holds the current token's data: text, tag name, etc.
    data: Span,
    /// The attribute key and value being tokenized.
    pending_attr: [Span; 2],
    attr: Vec<[Span; 2]>,
    /// Go `attrNames`: `strings.ToLower` of each saved attribute key.
    attr_names: HashSet<Vec<u8>>,
    n_attr_returned: usize,
    /// The lower-cased "script" in "</script>" that closes the next token; non-empty means the
    /// next token is raw or RCDATA text.
    raw_tag: Vec<u8>,
    /// Whether the current text token's data is not escaped.
    text_is_raw: bool,
    /// Whether NUL bytes in the current token's data become U+FFFD.
    convert_nul: bool,
    /// Whether CDATA sections are allowed in the current context.
    allow_cdata: bool,
}

/// Go's `case ' ', '\n', '\r', '\t', '\f'`.
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\n' | b'\r' | b'\t' | 0x0c)
}

impl<'src> Tokenizer<'src> {
    /// Go `NewTokenizer(bytes.NewReader(input))`.
    pub(super) fn new(input: &'src [u8]) -> Tokenizer<'src> {
        Tokenizer {
            buf: input,
            tt: TokenType::Error,
            err: false,
            raw: Span::default(),
            data: Span::default(),
            pending_attr: [Span::default(); 2],
            attr: Vec::new(),
            attr_names: HashSet::new(),
            n_attr_returned: 0,
            raw_tag: Vec::new(),
            text_is_raw: false,
            convert_nul: false,
            allow_cdata: false,
        }
    }

    /// Go `AllowCDATA`.
    pub(super) fn allow_cdata(&mut self, allow_cdata: bool) {
        self.allow_cdata = allow_cdata;
    }

    /// Go `NextIsNotRawText`: the next token is not raw text.
    pub(super) fn next_is_not_raw_text(&mut self) {
        self.raw_tag.clear();
    }

    /// Go `readByte`: the next input byte; sets `err` and returns 0 at the end of the input.
    fn read_byte(&mut self) -> u8 {
        let Some(&x) = self.buf.get(self.raw.end) else {
            self.err = true;
            return 0;
        };
        self.raw.end += 1;
        x
    }

    /// Go `skipWhiteSpace`.
    fn skip_white_space(&mut self) {
        if self.err {
            return;
        }
        loop {
            let c = self.read_byte();
            if self.err {
                return;
            }
            if !is_space(c) {
                self.raw.end -= 1;
                return;
            }
        }
    }

    /// Go `readRawOrRCDATA`: reads until the next "</foo>", where "foo" is `raw_tag`.
    fn read_raw_or_rcdata(&mut self) {
        if self.raw_tag == b"script" {
            self.read_script();
            self.text_is_raw = true;
            self.raw_tag.clear();
            return;
        }
        loop {
            let c = self.read_byte();
            if self.err {
                break;
            }
            if c != b'<' {
                continue;
            }
            let c = self.read_byte();
            if self.err {
                break;
            }
            if c != b'/' {
                self.raw.end -= 1;
                continue;
            }
            if self.read_raw_end_tag() || self.err {
                break;
            }
        }
        self.data.end = self.raw.end;
        // A textarea's or title's RCDATA can contain escaped entities.
        self.text_is_raw = self.raw_tag != b"textarea" && self.raw_tag != b"title";
        self.raw_tag.clear();
    }

    /// Go `readRawEndTag`: tries to read "</foo>" where "foo" is `raw_tag` (the "</" is already
    /// consumed); on success backs up to reconsume the tag and returns true.
    fn read_raw_end_tag(&mut self) -> bool {
        for i in 0..self.raw_tag.len() {
            let c = self.read_byte();
            if self.err {
                return false;
            }
            let t = self.raw_tag[i];
            if c != t && c != t.wrapping_sub(b'a' - b'A') {
                self.raw.end -= 1;
                return false;
            }
        }
        let c = self.read_byte();
        if self.err {
            return false;
        }
        match c {
            b' ' | b'\n' | b'\r' | b'\t' | 0x0c | b'/' | b'>' => {
                // The 3 is 2 for the leading "</" plus 1 for the trailing character c.
                self.raw.end -= 3 + self.raw_tag.len();
                true
            }
            _ => {
                self.raw.end -= 1;
                false
            }
        }
    }

    /// Go `readScript`: reads until the next `</script>` tag, following the rules for
    /// escaping and hiding the closing tag. Go's `goto` labels (`scriptData`,
    /// `scriptDataLessThanSign`, ...) are the states of this loop, without the `scriptData`
    /// prefix.
    fn read_script(&mut self) {
        #[derive(Clone, Copy)]
        enum State {
            Data,
            LessThanSign,
            EndTagOpen,
            EscapeStart,
            EscapeStartDash,
            Escaped,
            EscapedDash,
            EscapedDashDash,
            EscapedLessThanSign,
            EscapedEndTagOpen,
            DoubleEscapeStart,
            DoubleEscaped,
            DoubleEscapedDash,
            DoubleEscapedDashDash,
            DoubleEscapedLessThanSign,
            DoubleEscapeEnd,
        }
        use State::*;

        let mut state = Data;
        loop {
            state = match state {
                Data => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    if c == b'<' { LessThanSign } else { Data }
                }
                LessThanSign => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'/' => EndTagOpen,
                        b'!' => EscapeStart,
                        _ => {
                            self.raw.end -= 1;
                            Data
                        }
                    }
                }
                EndTagOpen => {
                    if self.read_raw_end_tag() || self.err {
                        break;
                    }
                    Data
                }
                EscapeStart => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    if c == b'-' {
                        EscapeStartDash
                    } else {
                        self.raw.end -= 1;
                        Data
                    }
                }
                EscapeStartDash => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    if c == b'-' {
                        EscapedDashDash
                    } else {
                        self.raw.end -= 1;
                        Data
                    }
                }
                Escaped => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'-' => EscapedDash,
                        b'<' => EscapedLessThanSign,
                        _ => Escaped,
                    }
                }
                EscapedDash => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'-' => EscapedDashDash,
                        b'<' => EscapedLessThanSign,
                        _ => Escaped,
                    }
                }
                EscapedDashDash => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'-' => EscapedDashDash,
                        b'<' => EscapedLessThanSign,
                        b'>' => Data,
                        _ => Escaped,
                    }
                }
                EscapedLessThanSign => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    if c == b'/' {
                        EscapedEndTagOpen
                    } else if c.is_ascii_alphabetic() {
                        DoubleEscapeStart
                    } else {
                        self.raw.end -= 1;
                        Data
                    }
                }
                EscapedEndTagOpen => {
                    if self.read_raw_end_tag() || self.err {
                        break;
                    }
                    Escaped
                }
                DoubleEscapeStart => {
                    self.raw.end -= 1;
                    let mut next = None;
                    for (&lc, &uc) in b"script".iter().zip(b"SCRIPT") {
                        let c = self.read_byte();
                        if self.err {
                            break;
                        }
                        if c != lc && c != uc {
                            self.raw.end -= 1;
                            next = Some(Escaped);
                            break;
                        }
                    }
                    if self.err {
                        break;
                    }
                    match next {
                        Some(next) => next,
                        None => {
                            let c = self.read_byte();
                            if self.err {
                                break;
                            }
                            match c {
                                b' ' | b'\n' | b'\r' | b'\t' | 0x0c | b'/' | b'>' => DoubleEscaped,
                                _ => {
                                    self.raw.end -= 1;
                                    Escaped
                                }
                            }
                        }
                    }
                }
                DoubleEscaped => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'-' => DoubleEscapedDash,
                        b'<' => DoubleEscapedLessThanSign,
                        _ => DoubleEscaped,
                    }
                }
                DoubleEscapedDash => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'-' => DoubleEscapedDashDash,
                        b'<' => DoubleEscapedLessThanSign,
                        _ => DoubleEscaped,
                    }
                }
                DoubleEscapedDashDash => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    match c {
                        b'-' => DoubleEscapedDashDash,
                        b'<' => DoubleEscapedLessThanSign,
                        b'>' => Data,
                        _ => DoubleEscaped,
                    }
                }
                DoubleEscapedLessThanSign => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    if c == b'/' {
                        DoubleEscapeEnd
                    } else {
                        self.raw.end -= 1;
                        DoubleEscaped
                    }
                }
                DoubleEscapeEnd => {
                    if self.read_raw_end_tag() {
                        self.raw.end += b"</script>".len();
                        Escaped
                    } else if self.err {
                        break;
                    } else {
                        DoubleEscaped
                    }
                }
            };
        }
        // Go's deferred `z.data.end = z.raw.end`.
        self.data.end = self.raw.end;
    }

    /// Go `readComment`: reads the comment after an already consumed "<!--".
    fn read_comment(&mut self) {
        self.data.start = self.raw.end;
        self.read_comment_body();
        // Go's deferred fix-up.
        if self.data.end < self.data.start {
            // It's a comment with no data, like <!-->.
            self.data.end = self.data.start;
        }
    }

    /// The body of Go `readComment` before its deferred fix-up.
    fn read_comment_body(&mut self) {
        let mut dash_count = 0;
        let mut beginning = true;
        loop {
            let mut c = self.read_byte();
            if self.err {
                self.data.end = self.calculate_abrupt_comment_data_end();
                return;
            }
            match c {
                b'-' => {
                    dash_count += 1;
                    continue;
                }
                b'>' => {
                    if dash_count >= 2 || beginning {
                        self.data.end = self.raw.end - b"-->".len();
                        return;
                    }
                }
                b'!' if dash_count >= 2 => {
                    c = self.read_byte();
                    if self.err {
                        self.data.end = self.calculate_abrupt_comment_data_end();
                        return;
                    } else if c == b'>' {
                        self.data.end = self.raw.end - b"--!>".len();
                        return;
                    } else if c == b'-' {
                        dash_count = 1;
                        beginning = false;
                        continue;
                    }
                }
                _ => {}
            }
            dash_count = 0;
            beginning = false;
        }
    }

    /// Go `calculateAbruptCommentDataEnd`.
    fn calculate_abrupt_comment_data_end(&self) -> usize {
        let raw = self.raw_bytes();
        const PREFIX_LEN: usize = b"<!--".len();
        if raw.len() >= PREFIX_LEN {
            let raw = &raw[PREFIX_LEN..];
            if raw.ends_with(b"--!") {
                return self.raw.end - 3;
            } else if raw.ends_with(b"--") {
                return self.raw.end - 2;
            } else if raw.ends_with(b"-") {
                return self.raw.end - 1;
            }
        }
        self.raw.end
    }

    /// Go `readUntilCloseAngle`: reads until the next ">".
    fn read_until_close_angle(&mut self) {
        self.data.start = self.raw.end;
        loop {
            let c = self.read_byte();
            if self.err {
                self.data.end = self.raw.end;
                return;
            }
            if c == b'>' {
                self.data.end = self.raw.end - b">".len();
                return;
            }
        }
    }

    /// Go `readMarkupDeclaration`: reads a "<!--comment-->", "<!DOCTYPE foo>",
    /// "<![CDATA[section]]>" or "<!a bogus comment" after an already consumed "<!".
    fn read_markup_declaration(&mut self) -> TokenType {
        self.data.start = self.raw.end;
        let mut c = [0u8; 2];
        for b in &mut c {
            *b = self.read_byte();
            if self.err {
                self.data.end = self.raw.end;
                return TokenType::Comment;
            }
        }
        if c == *b"--" {
            self.read_comment();
            return TokenType::Comment;
        }
        self.raw.end -= 2;
        if self.read_doctype() {
            return TokenType::Doctype;
        }
        if self.allow_cdata && self.read_cdata() {
            self.convert_nul = true;
            return TokenType::Text;
        }
        // It's a bogus comment.
        self.read_until_close_angle();
        TokenType::Comment
    }

    /// Go `readDoctype`: tries to read a doctype declaration after "<!".
    fn read_doctype(&mut self) -> bool {
        const S: &[u8] = b"DOCTYPE";
        for &s in S {
            let c = self.read_byte();
            if self.err {
                self.data.end = self.raw.end;
                return false;
            }
            if c != s && c != s + (b'a' - b'A') {
                // Back up to read the fragment of "DOCTYPE" again.
                self.raw.end = self.data.start;
                return false;
            }
        }
        self.skip_white_space();
        if self.err {
            self.data.start = self.raw.end;
            self.data.end = self.raw.end;
            return true;
        }
        self.read_until_close_angle();
        true
    }

    /// Go `readCDATA`: tries to read a CDATA section after "<!".
    fn read_cdata(&mut self) -> bool {
        const S: &[u8] = b"[CDATA[";
        for &s in S {
            let c = self.read_byte();
            if self.err {
                self.data.end = self.raw.end;
                return false;
            }
            if c != s {
                // Back up to read the fragment of "[CDATA[" again.
                self.raw.end = self.data.start;
                return false;
            }
        }
        self.data.start = self.raw.end;
        let mut brackets = 0;
        loop {
            let c = self.read_byte();
            if self.err {
                self.data.end = self.raw.end;
                return true;
            }
            match c {
                b']' => brackets += 1,
                b'>' => {
                    if brackets >= 2 {
                        self.data.end = self.raw.end - b"]]>".len();
                        return true;
                    }
                    brackets = 0;
                }
                _ => brackets = 0,
            }
        }
    }

    /// Go `startTagIn`: whether the tag name case-insensitively matches one of `ss`.
    fn start_tag_in(&self, ss: &[&[u8]]) -> bool {
        let name = &self.buf[self.data.start..self.data.end];
        ss.iter().any(|s| name.eq_ignore_ascii_case(s))
    }

    /// Go `readStartTag`: reads a start tag after an already consumed "<a".
    fn read_start_tag(&mut self) -> TokenType {
        self.read_tag(true);
        if self.err {
            return TokenType::Error;
        }
        // Several tags flag the tokenizer's next token as raw.
        let raw = match self.buf[self.data.start].to_ascii_lowercase() {
            b'i' => self.start_tag_in(&[b"iframe"]),
            b'n' => self.start_tag_in(&[b"noembed", b"noframes", b"noscript"]),
            b'p' => self.start_tag_in(&[b"plaintext"]),
            b's' => self.start_tag_in(&[b"script", b"style"]),
            b't' => self.start_tag_in(&[b"textarea", b"title"]),
            b'x' => self.start_tag_in(&[b"xmp"]),
            _ => false,
        };
        if raw {
            // Go's strings.ToLower of an ASCII name.
            self.raw_tag = self.buf[self.data.start..self.data.end].to_ascii_lowercase();
        }
        // Look for a self-closing token (e.g. <br/>): the last non-bracket character is '/' and
        // is not the last character of the last attribute's unquoted value (as in <p a=/>).
        // Go compares raw.end-2 with attr[n-1][1].end-1; both sides here are one larger.
        let last_value_end = self.attr.last().map(|a| a[1].end);
        if self.buf[self.raw.end - 2] == b'/' && last_value_end != Some(self.raw.end - 1) {
            return TokenType::SelfClosingTag;
        }
        TokenType::StartTag
    }

    /// Go `readTag`: reads a tag's name and attributes after an already consumed "<a" or "</a";
    /// attributes are saved only if `save_attr`.
    fn read_tag(&mut self, save_attr: bool) {
        self.attr.clear();
        self.n_attr_returned = 0;
        self.attr_names.clear();
        // Read the tag name and attribute key/value pairs.
        self.read_tag_name();
        self.skip_white_space();
        if self.err {
            return;
        }
        loop {
            let c = self.read_byte();
            if self.err || c == b'>' {
                break;
            }
            self.raw.end -= 1;
            self.read_tag_attr_key();
            self.read_tag_attr_val();
            // Save the attribute if it has a non-empty key that has not been seen before.
            let key = self.pending_attr[0];
            if save_attr && key.start != key.end {
                let mut lowered = String::with_capacity(key.end - key.start);
                for c in String::from_utf8_lossy(&self.buf[key.start..key.end]).chars() {
                    if c == 'İ' {
                        lowered.push('i');
                    } else {
                        lowered.extend(c.to_lowercase());
                    }
                }
                if !self.attr_names.contains(lowered.as_bytes()) {
                    self.attr.push(self.pending_attr);
                    self.attr_names.insert(lowered.into_bytes());
                }
            }
            self.skip_white_space();
            if self.err {
                break;
            }
        }
    }

    /// Go `readTagName`: sets `data` to the "div" in "<div k=v>"; the first name byte is
    /// already consumed.
    fn read_tag_name(&mut self) {
        self.data.start = self.raw.end - 1;
        loop {
            let c = self.read_byte();
            if self.err {
                self.data.end = self.raw.end;
                return;
            }
            match c {
                b' ' | b'\n' | b'\r' | b'\t' | 0x0c => {
                    self.data.end = self.raw.end - 1;
                    return;
                }
                b'/' | b'>' => {
                    self.raw.end -= 1;
                    self.data.end = self.raw.end;
                    return;
                }
                _ => {}
            }
        }
    }

    /// Go `readTagAttrKey`: sets `pending_attr[0]` to the "k" in "<div k=v>".
    fn read_tag_attr_key(&mut self) {
        self.pending_attr[0].start = self.raw.end;
        loop {
            let c = self.read_byte();
            if self.err {
                self.pending_attr[0].end = self.raw.end;
                return;
            }
            match c {
                // WHATWG 13.2.5.32: an equals sign before the attribute name begins is a
                // character of the name.
                b'=' if self.pending_attr[0].start + 1 == self.raw.end => {}
                b'=' | b' ' | b'\n' | b'\r' | b'\t' | 0x0c | b'/' | b'>' => {
                    // WHATWG 13.2.5.33 Attribute name state: reconsume the character in the
                    // after attribute name state, to support '/'.
                    self.raw.end -= 1;
                    self.pending_attr[0].end = self.raw.end;
                    return;
                }
                _ => {}
            }
        }
    }

    /// Go `readTagAttrVal`: sets `pending_attr[1]` to the "v" in "<div k=v>".
    fn read_tag_attr_val(&mut self) {
        self.pending_attr[1].start = self.raw.end;
        self.pending_attr[1].end = self.raw.end;
        self.skip_white_space();
        if self.err {
            return;
        }
        let c = self.read_byte();
        if self.err {
            return;
        }
        if c == b'/' {
            // WHATWG 13.2.5.34 After attribute name state: '/' switches to the self-closing
            // start tag state.
            return;
        }
        if c != b'=' {
            self.raw.end -= 1;
            return;
        }
        self.skip_white_space();
        if self.err {
            return;
        }
        let quote = self.read_byte();
        if self.err {
            return;
        }
        match quote {
            b'>' => {
                self.raw.end -= 1;
            }
            b'\'' | b'"' => {
                self.pending_attr[1].start = self.raw.end;
                loop {
                    let c = self.read_byte();
                    if self.err {
                        self.pending_attr[1].end = self.raw.end;
                        return;
                    }
                    if c == quote {
                        self.pending_attr[1].end = self.raw.end - 1;
                        return;
                    }
                }
            }
            _ => {
                self.pending_attr[1].start = self.raw.end - 1;
                loop {
                    let c = self.read_byte();
                    if self.err {
                        self.pending_attr[1].end = self.raw.end;
                        return;
                    }
                    match c {
                        b' ' | b'\n' | b'\r' | b'\t' | 0x0c => {
                            self.pending_attr[1].end = self.raw.end - 1;
                            return;
                        }
                        b'>' => {
                            self.raw.end -= 1;
                            self.pending_attr[1].end = self.raw.end;
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Go `Next`: scans the next token and returns its type.
    pub(super) fn next(&mut self) -> TokenType {
        /// The token a '<' starts, chosen by the byte after it.
        enum Kind {
            StartTag,
            EndTag,
            Comment,
        }

        self.raw.start = self.raw.end;
        self.data.start = self.raw.end;
        self.data.end = self.raw.end;
        if self.err {
            self.tt = TokenType::Error;
            return self.tt;
        }
        if !self.raw_tag.is_empty() {
            if self.raw_tag == b"plaintext" {
                // Read everything up to EOF.
                while !self.err {
                    self.read_byte();
                }
                self.data.end = self.raw.end;
                self.text_is_raw = true;
            } else {
                self.read_raw_or_rcdata();
            }
            if self.data.end > self.data.start {
                self.tt = TokenType::Text;
                self.convert_nul = true;
                return self.tt;
            }
        }
        self.text_is_raw = false;
        self.convert_nul = false;

        loop {
            let c = self.read_byte();
            if self.err {
                break;
            }
            if c != b'<' {
                continue;
            }

            // Check if the '<' we have just read is part of a tag, comment or doctype. If not,
            // it's part of the accumulated text token.
            let c = self.read_byte();
            if self.err {
                break;
            }
            let kind = if c.is_ascii_alphabetic() {
                Kind::StartTag
            } else if c == b'/' {
                Kind::EndTag
            } else if c == b'!' || c == b'?' {
                // Comment means any of "<!--actual comments-->", "<!DOCTYPE declarations>"
                // and "<?xml processing instructions?>".
                Kind::Comment
            } else {
                // Reconsume the current character.
                self.raw.end -= 1;
                continue;
            };

            // We have a non-text token, but we might have accumulated some text before that.
            // If so, we return the text first, and return the non-text token on the
            // subsequent call to Next.
            let x = self.raw.end - b"<a".len();
            if self.raw.start < x {
                self.raw.end = x;
                self.data.end = x;
                self.tt = TokenType::Text;
                return self.tt;
            }
            match kind {
                Kind::StartTag => {
                    self.tt = self.read_start_tag();
                    return self.tt;
                }
                Kind::EndTag => {
                    let c = self.read_byte();
                    if self.err {
                        break;
                    }
                    if c == b'>' {
                        // "</>" does not generate a token at all. Generate an empty comment to
                        // allow passthrough clients to pick up the data using Raw.
                        self.tt = TokenType::Comment;
                        return self.tt;
                    }
                    if c.is_ascii_alphabetic() {
                        self.read_tag(false);
                        self.tt = if self.err {
                            TokenType::Error
                        } else {
                            TokenType::EndTag
                        };
                        return self.tt;
                    }
                    self.raw.end -= 1;
                    self.read_until_close_angle();
                    self.tt = TokenType::Comment;
                    return self.tt;
                }
                Kind::Comment => {
                    if c == b'!' {
                        self.tt = self.read_markup_declaration();
                        return self.tt;
                    }
                    self.raw.end -= 1;
                    self.read_until_close_angle();
                    self.tt = TokenType::Comment;
                    return self.tt;
                }
            }
        }
        if self.raw.start < self.raw.end {
            self.data.end = self.raw.end;
            self.tt = TokenType::Text;
            return self.tt;
        }
        self.tt = TokenType::Error;
        self.tt
    }

    /// Go `Raw`: the unmodified bytes of the current token.
    fn raw_bytes(&self) -> &'src [u8] {
        &self.buf[self.raw.start..self.raw.end]
    }

    /// Go `Text`: the unescaped text of a text, comment or doctype token.
    fn text(&mut self) -> Vec<u8> {
        match self.tt {
            TokenType::Text | TokenType::Comment | TokenType::Doctype => {
                let mut s = self
                    .buf
                    .get(self.data.start..self.data.end)
                    .map(<[u8]>::to_vec)
                    .unwrap_or_default();
                self.data.start = self.raw.end;
                self.data.end = self.raw.end;
                convert_newlines(&mut s);
                if (self.convert_nul || self.tt == TokenType::Comment) && s.contains(&0) {
                    s = replace_nul(&s);
                }
                if !self.text_is_raw {
                    s = unescape(s, false);
                }
                s
            }
            _ => Vec::new(),
        }
    }

    /// Go `TagName`: the lower-cased name of a tag token and whether it has attributes.
    fn tag_name(&mut self) -> (Vec<u8>, bool) {
        if self.data.start < self.data.end {
            match self.tt {
                TokenType::StartTag | TokenType::EndTag | TokenType::SelfClosingTag => {
                    let mut s = self.buf[self.data.start..self.data.end].to_vec();
                    self.data.start = self.raw.end;
                    self.data.end = self.raw.end;
                    lower(&mut s);
                    return (s, self.n_attr_returned < self.attr.len());
                }
                _ => {}
            }
        }
        (Vec::new(), false)
    }

    /// Go `TagAttr`: the lower-cased key and unescaped value of the next attribute of the
    /// current tag token, and whether there are more attributes.
    fn tag_attr(&mut self) -> (Vec<u8>, Vec<u8>, bool) {
        if self.n_attr_returned < self.attr.len() {
            match self.tt {
                TokenType::StartTag | TokenType::SelfClosingTag => {
                    let x = self.attr[self.n_attr_returned];
                    self.n_attr_returned += 1;
                    let mut key = self.buf[x[0].start..x[0].end].to_vec();
                    let mut val = self.buf[x[1].start..x[1].end].to_vec();
                    lower(&mut key);
                    convert_newlines(&mut val);
                    let val = unescape(val, true);
                    return (key, val, self.n_attr_returned < self.attr.len());
                }
                _ => {}
            }
        }
        (Vec::new(), Vec::new(), false)
    }

    /// Go `Token`: the current token.
    pub(super) fn token(&mut self) -> Token {
        let mut t = Token {
            typ: self.tt,
            data_atom: Atom::default(),
            data: Vec::new(),
            attr: Vec::new(),
        };
        match self.tt {
            TokenType::Text | TokenType::Comment | TokenType::Doctype => {
                t.data = self.text();
            }
            TokenType::StartTag | TokenType::SelfClosingTag | TokenType::EndTag => {
                let (name, mut more_attr) = self.tag_name();
                while more_attr {
                    let (key, val, more) = self.tag_attr();
                    more_attr = more;
                    // Go's atom.String(key) is key's bytes.
                    t.attr.push(Attribute {
                        namespace: Vec::new(),
                        key,
                        val,
                    });
                }
                let a = atom::lookup(&name);
                if a.is_zero() {
                    t.data = name;
                } else {
                    t.data_atom = a;
                    t.data = a.string().to_vec();
                }
            }
            TokenType::Error => {}
        }
        t
    }
}

/// Go `convertNewlines`: converts "\r" and "\r\n" in `s` to "\n", in place.
fn convert_newlines(s: &mut Vec<u8>) {
    let mut i = 0;
    while i < s.len() {
        if s[i] != b'\r' {
            i += 1;
            continue;
        }

        let mut src = i + 1;
        if src >= s.len() || s[src] != b'\n' {
            s[i] = b'\n';
            i += 1;
            continue;
        }

        let mut dst = i;
        while src < s.len() {
            if s[src] == b'\r' {
                if src + 1 < s.len() && s[src + 1] == b'\n' {
                    src += 1;
                }
                s[dst] = b'\n';
            } else {
                s[dst] = s[src];
            }
            src += 1;
            dst += 1;
        }
        s.truncate(dst);
        return;
    }
}

/// Go `bytes.Replace(s, nul, replacement, -1)`.
fn replace_nul(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2 * s.len().min(16));
    for &c in s {
        if c == 0 {
            out.extend_from_slice("\u{fffd}".as_bytes());
        } else {
            out.push(c);
        }
    }
    out
}
