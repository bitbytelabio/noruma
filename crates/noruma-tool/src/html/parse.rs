//! Port of `parse.go`: the HTML5 tree construction algorithm behind `html.Parse`.
//!
//! Go's parser panics on a few states (the 512 open elements limit, broken internal states,
//! runtime index and nil errors) and `Parse` recovers them into its error. Each such point
//! returns [`ParseError`] with Go's text here, propagated with `?` as the panic unwinds in Go.
//! Fragment parsing is not ported: Go's `fragment` is false and `context` nil throughout.

use std::collections::HashSet;
use std::fmt;
use std::mem;

use super::atom::{self as a, Atom};

fn equal_fold(a: &[u8], b: impl AsRef<[u8]>) -> bool {
    let a = String::from_utf8_lossy(a);
    let b = String::from_utf8_lossy(b.as_ref());
    a.eq_ignore_ascii_case(&b)
}
use super::consts::is_special_element;
use super::doctype::parse_doctype;
use super::foreign::{
    adjust_attribute_names, adjust_foreign_attributes, breakout, html_integration_point,
    mathml_attribute_adjustments, mathml_text_integration_point, svg_attribute_adjustments,
    svg_tag_name_adjustments,
};
use super::node::{Attribute, DOCUMENT, Document, Node, NodeId, NodeStack, NodeType, SCOPE_MARKER};
use super::token::{Token, TokenType, Tokenizer};

/// The error Go's `Parse` returns: the text of the panic its parser recovered, such as
/// `html: open stack of elements exceeds 512 nodes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    message: String,
}

impl ParseError {
    pub(super) fn new(message: &str) -> ParseError {
        ParseError {
            message: message.to_owned(),
        }
    }

    /// Go's runtime panic for dereferencing a nil pointer or calling a nil function.
    pub(super) fn nil_dereference() -> ParseError {
        ParseError::new("runtime error: invalid memory address or nil pointer dereference")
    }

    /// Go's runtime panic for `s[i]` with `i` outside `[0, len)`.
    pub(super) fn index_out_of_range(i: isize, len: usize) -> ParseError {
        let message = if i < 0 {
            format!("runtime error: index out of range [{i}]")
        } else {
            format!("runtime error: index out of range [{i}] with length {len}")
        };
        ParseError { message }
    }

    /// Go's runtime panic for `s[x:]` with `x` outside `[0, len]` (`len` is `y`).
    pub(super) fn slice_b_out_of_range(x: isize, y: usize) -> ParseError {
        let message = if x < 0 {
            format!("runtime error: slice bounds out of range [{x}:]")
        } else {
            format!("runtime error: slice bounds out of range [{x}:{y}]")
        };
        ParseError { message }
    }

    /// Go's `err.Error()`.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParseError {}

/// A parser step that may hit one of Go's recovered panics.
pub(super) type PResult<T> = Result<T, ParseError>;

/// Go `whitespace`.
pub(super) const WHITESPACE: &[u8] = b" \t\r\n\x0c";

/// Go `strings.TrimLeft(s, whitespace)`.
pub(super) fn trim_left_whitespace(s: &[u8]) -> &[u8] {
    let n = s.iter().take_while(|c| WHITESPACE.contains(c)).count();
    &s[n..]
}

/// Whether `s` holds a byte outside `cutset` (Go's `strings.Trim(s, cutset) != ""`).
fn has_non_cutset(s: &[u8], cutset: &[u8]) -> bool {
    s.iter().any(|c| !cutset.contains(c))
}

/// Go's `strings.Map` keeping only ' ', '\t', '\n', '\f' and '\r': every other rune, invalid
/// bytes included, maps to -1 and is dropped.
fn keep_whitespace(s: &[u8]) -> Vec<u8> {
    s.iter()
        .copied()
        .filter(|c| matches!(c, b' ' | b'\t' | b'\n' | 0x0c | b'\r'))
        .collect()
}

/// Go `strings.Replace(s, "\x00", "", -1)`.
fn remove_nul(s: &[u8]) -> Vec<u8> {
    s.iter().copied().filter(|&c| c != 0).collect()
}

/// Go `strings.Replace(s, "\x00", "\ufffd", -1)`.
fn replace_nul(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for &c in s {
        if c == 0 {
            out.extend_from_slice("\u{fffd}".as_bytes());
        } else {
            out.push(c);
        }
    }
    out
}

/// Go `insertionMode`: the state functions of the parser (section 12.2.4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InsertionMode {
    /// Go's nil `insertionMode`; calling it is a nil dereference.
    Nil,
    Initial,
    BeforeHtml,
    BeforeHead,
    InHead,
    InHeadNoscript,
    AfterHead,
    InBody,
    Text,
    InTable,
    InCaption,
    InColumnGroup,
    InTableBody,
    InRow,
    InCell,
    InSelect,
    InSelectInTable,
    InTemplate,
    AfterBody,
    InFrameset,
    AfterFrameset,
    AfterAfterBody,
    AfterAfterFrameset,
    IgnoreTheRemainingTokens,
}

/// Go `scope` as used by `indexOfElementInScope` (Go's other scopes panic there and are never
/// passed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Default,
    ListItem,
    Button,
    Table,
    Select,
}

/// Go `scope` as used by `clearStackToContext` (Go's other scopes panic there and are never
/// passed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackContext {
    Table,
    TableRow,
    TableBody,
}

/// Go `defaultScopeStopTags[namespace]`.
fn default_scope_stop_tags(namespace: &[u8]) -> &'static [Atom] {
    match namespace {
        b"" => &[
            a::APPLET,
            a::CAPTION,
            a::HTML,
            a::TABLE,
            a::TD,
            a::TH,
            a::MARQUEE,
            a::OBJECT,
            a::TEMPLATE,
        ],
        b"math" => &[a::ANNOTATION_XML, a::MI, a::MN, a::MO, a::MS, a::MTEXT],
        b"svg" => &[a::DESC, a::FOREIGN_OBJECT, a::TITLE],
        _ => &[],
    }
}

/// Go `parser`.
struct Parser<'src> {
    /// The tokenizer providing the tokens.
    tokenizer: Tokenizer<'src>,
    /// The most recently read token.
    tok: Token,
    /// Self-closing tags like `<hr/>` are treated as start tags, except that this is set while
    /// they are being processed.
    has_self_closing_token: bool,
    /// The arena; Go's `doc` is its root.
    doc: Document,
    /// The stack of open elements (section 12.2.4.2).
    oe: NodeStack,
    /// The list of active formatting elements (section 12.2.4.3).
    afe: NodeStack,
    /// Element pointers (section 12.2.4.4).
    head: Option<NodeId>,
    form: Option<NodeId>,
    /// Other parsing state flags (section 12.2.4.5).
    scripting: bool,
    frameset_ok: bool,
    /// The stack of template insertion modes.
    template_stack: Vec<InsertionMode>,
    /// The current insertion mode.
    im: InsertionMode,
    /// The insertion mode to go back to after a text or in-table-text insertion mode.
    original_im: InsertionMode,
    /// Whether new elements are inserted by the foster parenting rules (section 12.2.6.1).
    foster_parenting: bool,
    /// Whether the parser is in quirks mode.
    quirks: bool,
}

impl Parser<'_> {
    fn node(&self, id: NodeId) -> &Node {
        self.doc.node(id)
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        self.doc.node_mut(id)
    }

    /// Go `top`: the current node, or the document when the stack is empty.
    fn top(&self) -> NodeId {
        self.oe.top().unwrap_or(DOCUMENT)
    }

    /// Go's `p.oe.top()` dereferenced: a nil dereference when the stack is empty.
    fn oe_top(&self) -> PResult<NodeId> {
        self.oe.top().ok_or_else(ParseError::nil_dereference)
    }

    /// Go `popUntil`: pops the stack at the highest element whose tag is in `match_tags`,
    /// provided no higher element is a stop tag of `s`; returns whether there was one.
    fn pop_until(&mut self, s: Scope, match_tags: &[Atom]) -> bool {
        if let Some(i) = self.index_of_element_in_scope(s, match_tags) {
            self.oe.truncate(i);
            return true;
        }
        false
    }

    /// Go `indexOfElementInScope`: the index of the highest element whose tag is in
    /// `match_tags` and that is in scope `s` (Go's -1 is `None`).
    fn index_of_element_in_scope(&self, s: Scope, match_tags: &[Atom]) -> Option<usize> {
        for i in (0..self.oe.len()).rev() {
            let n = self.node(self.oe.at(i));
            let tag_atom = n.data_atom;
            if n.namespace.is_empty() {
                if match_tags.contains(&tag_atom) {
                    return Some(i);
                }
                match s {
                    Scope::Default => {}
                    Scope::ListItem => {
                        if tag_atom == a::OL || tag_atom == a::UL {
                            return None;
                        }
                    }
                    Scope::Button => {
                        if tag_atom == a::BUTTON {
                            return None;
                        }
                    }
                    Scope::Table => {
                        if tag_atom == a::HTML || tag_atom == a::TABLE || tag_atom == a::TEMPLATE {
                            return None;
                        }
                    }
                    Scope::Select => {
                        if tag_atom != a::OPTGROUP && tag_atom != a::OPTION {
                            return None;
                        }
                    }
                }
            }
            if matches!(s, Scope::Default | Scope::ListItem | Scope::Button)
                && default_scope_stop_tags(&n.namespace).contains(&tag_atom)
            {
                return None;
            }
        }
        None
    }

    /// Go `elementInScope`: like `pop_until` without modifying the stack.
    fn element_in_scope(&self, s: Scope, match_tags: &[Atom]) -> bool {
        self.index_of_element_in_scope(s, match_tags).is_some()
    }

    /// Go `clearStackToContext`: pops elements until one that `s` defines is on top.
    fn clear_stack_to_context(&mut self, s: StackContext) {
        for i in (0..self.oe.len()).rev() {
            let tag_atom = self.node(self.oe.at(i)).data_atom;
            let stop = match s {
                StackContext::Table => matches!(tag_atom, a::HTML | a::TABLE | a::TEMPLATE),
                StackContext::TableRow => matches!(tag_atom, a::HTML | a::TR | a::TEMPLATE),
                StackContext::TableBody => {
                    matches!(
                        tag_atom,
                        a::HTML | a::TBODY | a::TFOOT | a::THEAD | a::TEMPLATE
                    )
                }
            };
            if stop {
                self.oe.truncate(i + 1);
                return;
            }
        }
    }

    /// Go `parseGenericRawTextElement` (section 12.2.6.2).
    fn parse_generic_raw_text_element(&mut self) -> PResult<()> {
        self.add_element()?;
        self.original_im = self.im;
        self.im = InsertionMode::Text;
        Ok(())
    }

    /// Go `generateImpliedEndTags`: pops dd, dt, li, optgroup, option, p, rb, rp, rt and rtc
    /// elements off the stack, stopping at one whose name is in `exceptions`.
    fn generate_implied_end_tags(&mut self, exceptions: &[&[u8]]) {
        // `i` is Go's i+1.
        let mut i = self.oe.len();
        while i > 0 {
            let n = self.node(self.oe.at(i - 1));
            if n.node_type != NodeType::Element {
                break;
            }
            match n.data_atom {
                a::DD
                | a::DT
                | a::LI
                | a::OPTGROUP
                | a::OPTION
                | a::P
                | a::RB
                | a::RP
                | a::RT
                | a::RTC => {
                    if exceptions.iter().any(|e| n.data == *e) {
                        break;
                    }
                    i -= 1;
                }
                _ => break,
            }
        }
        self.oe.truncate(i);
    }

    /// Go `addChild`: adds `n` to the current node (or its foster parent), and pushes it onto
    /// the stack of open elements if it is an element.
    fn add_child(&mut self, n: NodeId) -> PResult<()> {
        if self.should_foster_parent() {
            self.foster_parent(n)?;
        } else {
            let top = self.top();
            self.doc.append_child(top, n)?;
        }

        if self.node(n).node_type == NodeType::Element {
            self.insert_open_element(n)?;
        }
        Ok(())
    }

    /// Go `insertOpenElement`.
    fn insert_open_element(&mut self, n: NodeId) -> PResult<()> {
        self.oe.push(n);
        if self.oe.len() > 512 {
            return Err(ParseError::new(
                "html: open stack of elements exceeds 512 nodes",
            ));
        }
        Ok(())
    }

    /// Go `shouldFosterParent`: whether the next node is foster parented.
    fn should_foster_parent(&self) -> bool {
        self.foster_parenting
            && matches!(
                self.node(self.top()).data_atom,
                a::TABLE | a::TBODY | a::TFOOT | a::THEAD | a::TR
            )
    }

    /// Go `fosterParent`: adds `n` by the foster parenting rules (section 12.2.6.1).
    fn foster_parent(&mut self, n: NodeId) -> PResult<()> {
        let mut table = None;
        let mut i: isize = -1;
        for k in (0..self.oe.len()).rev() {
            if self.node(self.oe.at(k)).data_atom == a::TABLE {
                table = Some(self.oe.at(k));
                i = k as isize;
                break;
            }
        }

        let mut template = None;
        let mut j: isize = -1;
        for k in (0..self.oe.len()).rev() {
            if self.node(self.oe.at(k)).data_atom == a::TEMPLATE {
                template = Some(self.oe.at(k));
                j = k as isize;
                break;
            }
        }

        if let Some(template) = template
            && (table.is_none() || j > i)
        {
            return self.doc.append_child(template, n);
        }

        let parent = match table {
            // The foster parent is the html element.
            None => Some(self.oe.get(0)?),
            Some(table) => self.node(table).parent,
        };
        let parent = match parent {
            Some(parent) => parent,
            None => self.oe.get(i - 1)?,
        };

        let prev = match table {
            Some(table) => self.node(table).prev_sibling,
            None => self.node(parent).last_child,
        };
        if let Some(prev) = prev
            && self.node(prev).node_type == NodeType::Text
            && self.node(n).node_type == NodeType::Text
        {
            let data = mem::take(&mut self.node_mut(n).data);
            self.node_mut(prev).data.extend_from_slice(&data);
            return Ok(());
        }

        self.doc.insert_before(parent, n, table)
    }

    /// Go `addText`: appends `text` to the preceding text node, or adds a new text node.
    fn add_text(&mut self, text: Vec<u8>) -> PResult<()> {
        if text.is_empty() {
            return Ok(());
        }

        if self.should_foster_parent() {
            let n = self.new_text(text);
            return self.foster_parent(n);
        }

        let t = self.top();
        if let Some(n) = self.node(t).last_child
            && self.node(n).node_type == NodeType::Text
        {
            self.node_mut(n).data.extend_from_slice(&text);
            return Ok(());
        }
        let n = self.new_text(text);
        self.add_child(n)
    }

    /// Go's `&Node{Type: TextNode, Data: data}`.
    fn new_text(&mut self, data: Vec<u8>) -> NodeId {
        let mut n = Node::new(NodeType::Text);
        n.data = data;
        self.doc.push(n)
    }

    /// Go's `&Node{Type: CommentNode, Data: p.tok.Data}`.
    fn new_comment(&mut self) -> NodeId {
        let mut n = Node::new(NodeType::Comment);
        n.data = self.tok.data.clone();
        self.doc.push(n)
    }

    /// Go `addElement`: adds an element for the current token.
    fn add_element(&mut self) -> PResult<()> {
        let mut n = Node::new(NodeType::Element);
        n.data_atom = self.tok.data_atom;
        n.data = self.tok.data.clone();
        n.attr = self.tok.attr.clone();
        let n = self.doc.push(n);
        self.add_child(n)
    }

    /// Go `addFormattingElement` (section 12.2.4.3).
    fn add_formatting_element(&mut self) -> PResult<()> {
        let tag_atom = self.tok.data_atom;
        self.add_element()?;

        // In order to optimize the search, the attributes are sorted, so they can be compared
        // with ==. Go's token and node share the attribute slice, so both are sorted.
        self.tok.attr.sort_by(attr_compare);

        // Implement the Noah's Ark clause, but with three per family instead of two.
        let mut identical_elements = 0;
        let mut i = self.afe.len();
        while i > 0 {
            i -= 1;
            let id = self.afe.at(i);
            if id == SCOPE_MARKER {
                break;
            }
            let n = self.node(id);
            if n.node_type != NodeType::Element
                || !n.namespace.is_empty()
                || n.data_atom != tag_atom
                || n.attr != self.tok.attr
            {
                continue;
            }

            identical_elements += 1;
            if identical_elements >= 3 {
                self.afe.remove(id);
            }
        }

        // Sort the attributes to optimize future identical-element searches.
        let top = self.top();
        self.node_mut(top).attr.sort_by(attr_compare);

        self.afe.push(top);
        Ok(())
    }

    /// Go `clearActiveFormattingElements` (section 12.2.4.3).
    fn clear_active_formatting_elements(&mut self) -> PResult<()> {
        loop {
            let n = self.afe.pop()?;
            if self.afe.is_empty() || n == SCOPE_MARKER {
                return Ok(());
            }
        }
    }

    /// Go `reconstructActiveFormattingElements` (section 12.2.4.3).
    fn reconstruct_active_formatting_elements(&mut self) -> PResult<()> {
        let Some(mut n) = self.afe.top() else {
            return Ok(());
        };
        if n == SCOPE_MARKER || self.oe.index(n) != -1 {
            return Ok(());
        }
        let mut i = self.afe.len() as isize - 1;
        while n != SCOPE_MARKER && self.oe.index(n) == -1 {
            if i == 0 {
                i = -1;
                break;
            }
            i -= 1;
            n = self.afe.get(i)?;
        }
        loop {
            i += 1;
            let clone = self.doc.clone_node(self.afe.get(i)?);
            self.add_child(clone)?;
            self.afe.set(i as usize, clone);
            if i == self.afe.len() as isize - 1 {
                break;
            }
        }
        Ok(())
    }

    /// Go `acknowledgeSelfClosingTag` (section 12.2.5).
    fn acknowledge_self_closing_tag(&mut self) {
        self.has_self_closing_token = false;
    }

    /// Go `setOriginalIM`: the mode to return to after a text or in-table-text mode.
    fn set_original_im(&mut self) -> PResult<()> {
        if self.original_im != InsertionMode::Nil {
            return Err(ParseError::new(
                "html: bad parser state: originalIM was set twice",
            ));
        }
        self.original_im = self.im;
        Ok(())
    }

    /// Go `resetInsertionMode` (section 12.2.4.1).
    fn reset_insertion_mode(&mut self) -> PResult<()> {
        for i in (0..self.oe.len()).rev() {
            let n = self.oe.at(i);
            let last = i == 0;

            match self.node(n).data_atom {
                a::SELECT => {
                    if !last {
                        let first = self.oe.at(0);
                        let mut ancestor = n;
                        while ancestor != first {
                            ancestor = self.oe.get(self.oe.index(ancestor) - 1)?;
                            match self.node(ancestor).data_atom {
                                a::TEMPLATE => {
                                    self.im = InsertionMode::InSelect;
                                    return Ok(());
                                }
                                a::TABLE => {
                                    self.im = InsertionMode::InSelectInTable;
                                    return Ok(());
                                }
                                _ => {}
                            }
                        }
                    }
                    self.im = InsertionMode::InSelect;
                }
                // Go diverges from the spec here (https://crbug.com/829668).
                a::TD | a::TH => self.im = InsertionMode::InCell,
                a::TR => self.im = InsertionMode::InRow,
                a::TBODY | a::THEAD | a::TFOOT => self.im = InsertionMode::InTableBody,
                a::CAPTION => self.im = InsertionMode::InCaption,
                a::COLGROUP => self.im = InsertionMode::InColumnGroup,
                a::TABLE => self.im = InsertionMode::InTable,
                a::TEMPLATE => {
                    // Go diverges from the spec here.
                    if !self.node(n).namespace.is_empty() {
                        continue;
                    }
                    self.im = self
                        .template_stack
                        .last()
                        .copied()
                        .unwrap_or(InsertionMode::Nil);
                }
                // Go diverges from the spec here (https://crbug.com/829668).
                a::HEAD => self.im = InsertionMode::InHead,
                a::BODY => self.im = InsertionMode::InBody,
                a::FRAMESET => self.im = InsertionMode::InFrameset,
                a::HTML => {
                    self.im = if self.head.is_none() {
                        InsertionMode::BeforeHead
                    } else {
                        InsertionMode::AfterHead
                    };
                }
                _ => {
                    if last {
                        self.im = InsertionMode::InBody;
                        return Ok(());
                    }
                    continue;
                }
            }
            return Ok(());
        }
        Ok(())
    }

    /// Calls insertion mode `im` (Go's `im(p)`).
    fn call_im(&mut self, im: InsertionMode) -> PResult<bool> {
        match im {
            InsertionMode::Nil => Err(ParseError::nil_dereference()),
            InsertionMode::Initial => self.initial_im(),
            InsertionMode::BeforeHtml => self.before_html_im(),
            InsertionMode::BeforeHead => self.before_head_im(),
            InsertionMode::InHead => self.in_head_im(),
            InsertionMode::InHeadNoscript => self.in_head_noscript_im(),
            InsertionMode::AfterHead => self.after_head_im(),
            InsertionMode::InBody => self.in_body_im(),
            InsertionMode::Text => self.text_im(),
            InsertionMode::InTable => self.in_table_im(),
            InsertionMode::InCaption => self.in_caption_im(),
            InsertionMode::InColumnGroup => self.in_column_group_im(),
            InsertionMode::InTableBody => self.in_table_body_im(),
            InsertionMode::InRow => self.in_row_im(),
            InsertionMode::InCell => self.in_cell_im(),
            InsertionMode::InSelect => self.in_select_im(),
            InsertionMode::InSelectInTable => self.in_select_in_table_im(),
            InsertionMode::InTemplate => self.in_template_im(),
            InsertionMode::AfterBody => self.after_body_im(),
            InsertionMode::InFrameset => self.in_frameset_im(),
            InsertionMode::AfterFrameset => self.after_frameset_im(),
            InsertionMode::AfterAfterBody => self.after_after_body_im(),
            InsertionMode::AfterAfterFrameset => self.after_after_frameset_im(),
            InsertionMode::IgnoreTheRemainingTokens => Ok(true),
        }
    }

    /// Go `initialIM` (section 12.2.6.4.1).
    fn initial_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                self.tok.data = trim_left_whitespace(&self.tok.data).to_vec();
                if self.tok.data.is_empty() {
                    // It was all whitespace, so ignore it.
                    return Ok(true);
                }
            }
            TokenType::Comment => {
                let c = self.new_comment();
                self.doc.append_child(DOCUMENT, c)?;
                return Ok(true);
            }
            TokenType::Doctype => {
                let (n, quirks) = parse_doctype(&self.tok.data);
                let n = self.doc.push(n);
                self.doc.append_child(DOCUMENT, n)?;
                self.quirks = quirks;
                self.im = InsertionMode::BeforeHtml;
                return Ok(true);
            }
            _ => {}
        }
        self.quirks = true;
        self.im = InsertionMode::BeforeHtml;
        Ok(false)
    }

    /// Go `beforeHTMLIM` (section 12.2.6.4.2).
    fn before_html_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            TokenType::Text => {
                self.tok.data = trim_left_whitespace(&self.tok.data).to_vec();
                if self.tok.data.is_empty() {
                    // It was all whitespace, so ignore it.
                    return Ok(true);
                }
            }
            TokenType::StartTag => {
                if self.tok.data_atom == a::HTML {
                    self.add_element()?;
                    self.im = InsertionMode::BeforeHead;
                    return Ok(true);
                }
            }
            TokenType::EndTag => match self.tok.data_atom {
                a::HEAD | a::BODY | a::HTML | a::BR => {
                    self.parse_implied_token(TokenType::StartTag, a::HTML)?;
                    return Ok(false);
                }
                _ => {
                    // Ignore the token.
                    return Ok(true);
                }
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.doc.append_child(DOCUMENT, c)?;
                return Ok(true);
            }
            _ => {}
        }
        self.parse_implied_token(TokenType::StartTag, a::HTML)?;
        Ok(false)
    }

    /// Go `beforeHeadIM` (section 12.2.6.4.3).
    fn before_head_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                self.tok.data = trim_left_whitespace(&self.tok.data).to_vec();
                if self.tok.data.is_empty() {
                    // It was all whitespace, so ignore it.
                    return Ok(true);
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HEAD => {
                    self.add_element()?;
                    self.head = Some(self.top());
                    self.im = InsertionMode::InHead;
                    return Ok(true);
                }
                a::HTML => return self.in_body_im(),
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::HEAD | a::BODY | a::HTML | a::BR => {
                    self.parse_implied_token(TokenType::StartTag, a::HEAD)?;
                    return Ok(false);
                }
                _ => {
                    // Ignore the token.
                    return Ok(true);
                }
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
                return Ok(true);
            }
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            _ => {}
        }

        self.parse_implied_token(TokenType::StartTag, a::HEAD)?;
        Ok(false)
    }

    /// Go `inHeadIM` (section 12.2.6.4.4).
    fn in_head_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                let s_len = trim_left_whitespace(&self.tok.data).len();
                if s_len < self.tok.data.len() {
                    // Add the initial whitespace to the current node.
                    let k = self.tok.data.len() - s_len;
                    self.add_text(self.tok.data[..k].to_vec())?;
                    if s_len == 0 {
                        return Ok(true);
                    }
                    self.tok.data.drain(..k);
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::BASE | a::BASEFONT | a::BGSOUND | a::LINK | a::META => {
                    self.add_element()?;
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                    return Ok(true);
                }
                a::NOSCRIPT => {
                    if self.scripting {
                        self.parse_generic_raw_text_element()?;
                        return Ok(true);
                    }
                    self.add_element()?;
                    self.im = InsertionMode::InHeadNoscript;
                    // Don't let the tokenizer go into raw text mode when scripting is disabled.
                    self.tokenizer.next_is_not_raw_text();
                    return Ok(true);
                }
                a::SCRIPT | a::TITLE => {
                    self.add_element()?;
                    self.set_original_im()?;
                    self.im = InsertionMode::Text;
                    return Ok(true);
                }
                a::NOFRAMES | a::STYLE => {
                    self.parse_generic_raw_text_element()?;
                    return Ok(true);
                }
                a::HEAD => {
                    // Ignore the token.
                    return Ok(true);
                }
                a::TEMPLATE => {
                    // Go diverges from the spec here: when mixing foreign content and
                    // templates, it ignores the rest of the HTML (an infinite loop guard).
                    if self.oe.iter().any(|e| !self.node(e).namespace.is_empty()) {
                        self.im = InsertionMode::IgnoreTheRemainingTokens;
                        return Ok(true);
                    }

                    self.add_element()?;
                    self.afe.push(SCOPE_MARKER);
                    self.frameset_ok = false;
                    self.im = InsertionMode::InTemplate;
                    self.template_stack.push(InsertionMode::InTemplate);
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::HEAD => {
                    self.oe.pop()?;
                    self.im = InsertionMode::AfterHead;
                    return Ok(true);
                }
                a::BODY | a::HTML | a::BR => {
                    self.parse_implied_token(TokenType::EndTag, a::HEAD)?;
                    return Ok(false);
                }
                a::TEMPLATE => {
                    if !self.oe.contains(&self.doc, a::TEMPLATE) {
                        return Ok(true);
                    }
                    // Go diverges from the spec here (https://crbug.com/829668).
                    self.generate_implied_end_tags(&[]);
                    for i in (0..self.oe.len()).rev() {
                        let n = self.node(self.oe.at(i));
                        if n.namespace.is_empty() && n.data_atom == a::TEMPLATE {
                            self.oe.truncate(i);
                            break;
                        }
                    }
                    self.clear_active_formatting_elements()?;
                    self.template_stack_pop()?;
                    self.reset_insertion_mode()?;
                    return Ok(true);
                }
                _ => {
                    // Ignore the token.
                    return Ok(true);
                }
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
                return Ok(true);
            }
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            _ => {}
        }

        self.parse_implied_token(TokenType::EndTag, a::HEAD)?;
        Ok(false)
    }

    /// Go `inHeadNoscriptIM` (section 12.2.6.4.5).
    fn in_head_noscript_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::BASEFONT | a::BGSOUND | a::LINK | a::META | a::NOFRAMES | a::STYLE => {
                    return self.in_head_im();
                }
                a::HEAD => {
                    // Ignore the token.
                    return Ok(true);
                }
                a::NOSCRIPT => {
                    // Don't let the tokenizer go into raw text mode even when a <noscript>
                    // tag is in "in head noscript" insertion mode.
                    self.tokenizer.next_is_not_raw_text();
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::NOSCRIPT | a::BR => {}
                _ => {
                    // Ignore the token.
                    return Ok(true);
                }
            },
            TokenType::Text => {
                if trim_left_whitespace(&self.tok.data).is_empty() {
                    // It was all whitespace.
                    return self.in_head_im();
                }
            }
            TokenType::Comment => return self.in_head_im(),
            _ => {}
        }
        self.oe.pop()?;
        if self.node(self.top()).data_atom != a::HEAD {
            return Err(ParseError::new(
                "html: the new current node will be a head element.",
            ));
        }
        self.im = InsertionMode::InHead;
        Ok(self.tok.data_atom == a::NOSCRIPT)
    }

    /// Go `afterHeadIM` (section 12.2.6.4.6).
    fn after_head_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                let s_len = trim_left_whitespace(&self.tok.data).len();
                if s_len < self.tok.data.len() {
                    // Add the initial whitespace to the current node.
                    let k = self.tok.data.len() - s_len;
                    self.add_text(self.tok.data[..k].to_vec())?;
                    if s_len == 0 {
                        return Ok(true);
                    }
                    self.tok.data.drain(..k);
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::BODY => {
                    self.add_element()?;
                    self.frameset_ok = false;
                    self.im = InsertionMode::InBody;
                    return Ok(true);
                }
                a::FRAMESET => {
                    self.add_element()?;
                    self.im = InsertionMode::InFrameset;
                    return Ok(true);
                }
                a::BASE
                | a::BASEFONT
                | a::BGSOUND
                | a::LINK
                | a::META
                | a::NOFRAMES
                | a::SCRIPT
                | a::STYLE
                | a::TEMPLATE
                | a::TITLE => {
                    // Go pushes p.head, which is set in this mode.
                    let head = self.head.ok_or_else(ParseError::nil_dereference)?;
                    self.insert_open_element(head)?;
                    let consumed = self.in_head_im();
                    // Go's deferred p.oe.remove(p.head).
                    self.oe.remove(head);
                    return consumed;
                }
                a::HEAD => {
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::BODY | a::HTML | a::BR => {
                    // Drop down to creating an implied <body> tag.
                }
                a::TEMPLATE => return self.in_head_im(),
                _ => {
                    // Ignore the token.
                    return Ok(true);
                }
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
                return Ok(true);
            }
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            _ => {}
        }

        self.parse_implied_token(TokenType::StartTag, a::BODY)?;
        self.frameset_ok = true;
        if self.tok.typ == TokenType::Error {
            // Stop parsing.
            return Ok(true);
        }
        Ok(false)
    }

    /// Go `inBodyIM` (section 12.2.6.4.7).
    fn in_body_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                let mut d: &[u8] = &self.tok.data;
                let n = self.oe_top()?;
                if matches!(self.node(n).data_atom, a::PRE | a::LISTING)
                    && self.node(n).first_child.is_none()
                {
                    // Ignore a newline at the start of a <pre> block.
                    if d.first() == Some(&b'\r') {
                        d = &d[1..];
                    }
                    if d.first() == Some(&b'\n') {
                        d = &d[1..];
                    }
                }
                let d = remove_nul(d);
                if d.is_empty() {
                    return Ok(true);
                }
                self.reconstruct_active_formatting_elements()?;
                let non_whitespace = has_non_cutset(&d, WHITESPACE);
                self.add_text(d)?;
                if self.frameset_ok && non_whitespace {
                    // There were non-whitespace characters inserted.
                    self.frameset_ok = false;
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => {
                    if self.oe.contains(&self.doc, a::TEMPLATE) {
                        return Ok(true);
                    }
                    let html = self.oe.get(0)?;
                    self.copy_attributes(html);
                }
                a::BASE
                | a::BASEFONT
                | a::BGSOUND
                | a::LINK
                | a::META
                | a::NOFRAMES
                | a::SCRIPT
                | a::STYLE
                | a::TEMPLATE
                | a::TITLE => return self.in_head_im(),
                a::BODY => {
                    if self.oe.contains(&self.doc, a::TEMPLATE) {
                        return Ok(true);
                    }
                    if self.oe.len() >= 2 {
                        let body = self.oe.at(1);
                        if self.node(body).node_type == NodeType::Element
                            && self.node(body).data_atom == a::BODY
                        {
                            self.frameset_ok = false;
                            self.copy_attributes(body);
                        }
                    }
                }
                a::FRAMESET => {
                    if !self.frameset_ok
                        || self.oe.len() < 2
                        || self.node(self.oe.at(1)).data_atom != a::BODY
                    {
                        // Ignore the token.
                        return Ok(true);
                    }
                    let body = self.oe.at(1);
                    if let Some(parent) = self.node(body).parent {
                        self.doc.remove_child(parent, body)?;
                    }
                    self.oe.truncate(1);
                    self.add_element()?;
                    self.im = InsertionMode::InFrameset;
                    return Ok(true);
                }
                a::ADDRESS
                | a::ARTICLE
                | a::ASIDE
                | a::BLOCKQUOTE
                | a::CENTER
                | a::DETAILS
                | a::DIALOG
                | a::DIR
                | a::DIV
                | a::DL
                | a::FIELDSET
                | a::FIGCAPTION
                | a::FIGURE
                | a::FOOTER
                | a::HEADER
                | a::HGROUP
                | a::MAIN
                | a::MENU
                | a::NAV
                | a::OL
                | a::P
                | a::SEARCH
                | a::SECTION
                | a::SUMMARY
                | a::UL => {
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                }
                a::H1 | a::H2 | a::H3 | a::H4 | a::H5 | a::H6 => {
                    self.pop_until(Scope::Button, &[a::P]);
                    if matches!(
                        self.node(self.top()).data_atom,
                        a::H1 | a::H2 | a::H3 | a::H4 | a::H5 | a::H6
                    ) {
                        self.oe.pop()?;
                    }
                    self.add_element()?;
                }
                a::PRE | a::LISTING => {
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                    // The newline, if any, will be dealt with by the TextToken case.
                    self.frameset_ok = false;
                }
                a::FORM => {
                    if self.form.is_some() && !self.oe.contains(&self.doc, a::TEMPLATE) {
                        // Ignore the token
                        return Ok(true);
                    }
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                    if !self.oe.contains(&self.doc, a::TEMPLATE) {
                        self.form = Some(self.top());
                    }
                }
                a::LI => {
                    self.frameset_ok = false;
                    for i in (0..self.oe.len()).rev() {
                        let node = self.oe.at(i);
                        match self.node(node).data_atom {
                            a::LI => self.oe.truncate(i),
                            a::ADDRESS | a::DIV | a::P => continue,
                            _ => {
                                if !is_special_element(self.node(node)) {
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                }
                a::DD | a::DT => {
                    self.frameset_ok = false;
                    for i in (0..self.oe.len()).rev() {
                        let node = self.oe.at(i);
                        match self.node(node).data_atom {
                            a::DD | a::DT => self.oe.truncate(i),
                            a::ADDRESS | a::DIV | a::P => continue,
                            _ => {
                                if !is_special_element(self.node(node)) {
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                }
                a::PLAINTEXT => {
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                }
                a::BUTTON => {
                    self.pop_until(Scope::Default, &[a::BUTTON]);
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    self.frameset_ok = false;
                }
                a::A => {
                    let mut i = self.afe.len();
                    while i > 0 && self.afe.at(i - 1) != SCOPE_MARKER {
                        i -= 1;
                        let n = self.afe.at(i);
                        if self.node(n).node_type == NodeType::Element
                            && self.node(n).data_atom == a::A
                        {
                            self.in_body_end_tag_formatting(a::A, b"a")?;
                            self.oe.remove(n);
                            self.afe.remove(n);
                            break;
                        }
                    }
                    self.reconstruct_active_formatting_elements()?;
                    self.add_formatting_element()?;
                }
                a::B
                | a::BIG
                | a::CODE
                | a::EM
                | a::FONT
                | a::I
                | a::S
                | a::SMALL
                | a::STRIKE
                | a::STRONG
                | a::TT
                | a::U => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_formatting_element()?;
                }
                a::NOBR => {
                    self.reconstruct_active_formatting_elements()?;
                    if self.element_in_scope(Scope::Default, &[a::NOBR]) {
                        self.in_body_end_tag_formatting(a::NOBR, b"nobr")?;
                        self.reconstruct_active_formatting_elements()?;
                    }
                    self.add_formatting_element()?;
                }
                a::APPLET | a::MARQUEE | a::OBJECT => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    self.afe.push(SCOPE_MARKER);
                    self.frameset_ok = false;
                }
                a::TABLE => {
                    if !self.quirks {
                        self.pop_until(Scope::Button, &[a::P]);
                    }
                    self.add_element()?;
                    self.frameset_ok = false;
                    self.im = InsertionMode::InTable;
                    return Ok(true);
                }
                a::AREA | a::BR | a::EMBED | a::IMG | a::INPUT | a::KEYGEN | a::WBR => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                    if self.tok.data_atom == a::INPUT
                        && self
                            .tok
                            .attr
                            .iter()
                            .any(|t| t.key == b"type" && equal_fold(&t.val, "hidden"))
                    {
                        // Skip setting framesetOK = false
                        return Ok(true);
                    }
                    self.frameset_ok = false;
                }
                a::PARAM | a::SOURCE | a::TRACK => {
                    self.add_element()?;
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                }
                a::HR => {
                    self.pop_until(Scope::Button, &[a::P]);
                    self.add_element()?;
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                    self.frameset_ok = false;
                }
                a::IMAGE => {
                    self.tok.data_atom = a::IMG;
                    self.tok.data = a::IMG.string().to_vec();
                    return Ok(false);
                }
                a::TEXTAREA => {
                    self.add_element()?;
                    self.set_original_im()?;
                    self.frameset_ok = false;
                    self.im = InsertionMode::Text;
                }
                a::XMP => {
                    self.pop_until(Scope::Button, &[a::P]);
                    self.reconstruct_active_formatting_elements()?;
                    self.frameset_ok = false;
                    self.parse_generic_raw_text_element()?;
                }
                a::IFRAME => {
                    self.frameset_ok = false;
                    self.parse_generic_raw_text_element()?;
                }
                a::NOEMBED => {
                    self.parse_generic_raw_text_element()?;
                }
                a::NOSCRIPT => {
                    if self.scripting {
                        self.parse_generic_raw_text_element()?;
                        return Ok(true);
                    }
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    // Don't let the tokenizer go into raw text mode when scripting is disabled.
                    self.tokenizer.next_is_not_raw_text();
                }
                a::SELECT => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    self.frameset_ok = false;
                    self.im = InsertionMode::InSelect;
                    return Ok(true);
                }
                a::OPTGROUP | a::OPTION => {
                    if self.node(self.top()).data_atom == a::OPTION {
                        self.oe.pop()?;
                    }
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                }
                a::RB | a::RTC => {
                    if self.element_in_scope(Scope::Default, &[a::RUBY]) {
                        self.generate_implied_end_tags(&[]);
                    }
                    self.add_element()?;
                }
                a::RP | a::RT => {
                    if self.element_in_scope(Scope::Default, &[a::RUBY]) {
                        self.generate_implied_end_tags(&[b"rtc"]);
                    }
                    self.add_element()?;
                }
                a::MATH | a::SVG => {
                    self.reconstruct_active_formatting_elements()?;
                    if self.tok.data_atom == a::MATH {
                        adjust_attribute_names(&mut self.tok.attr, mathml_attribute_adjustments);
                    } else {
                        adjust_attribute_names(&mut self.tok.attr, svg_attribute_adjustments);
                    }
                    adjust_foreign_attributes(&mut self.tok.attr);
                    self.add_element()?;
                    let top = self.top();
                    self.node_mut(top).namespace = self.tok.data.clone();
                    if self.has_self_closing_token {
                        self.oe.pop()?;
                        self.acknowledge_self_closing_tag();
                    }
                    return Ok(true);
                }
                a::CAPTION
                | a::COL
                | a::COLGROUP
                | a::FRAME
                | a::HEAD
                | a::TBODY
                | a::TD
                | a::TFOOT
                | a::TH
                | a::THEAD
                | a::TR => {
                    // Ignore the token.
                }
                _ => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                }
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::BODY => {
                    if self.element_in_scope(Scope::Default, &[a::BODY]) {
                        self.im = InsertionMode::AfterBody;
                    }
                }
                a::HTML => {
                    if self.element_in_scope(Scope::Default, &[a::BODY]) {
                        self.parse_implied_token(TokenType::EndTag, a::BODY)?;
                        return Ok(false);
                    }
                    return Ok(true);
                }
                a::ADDRESS
                | a::ARTICLE
                | a::ASIDE
                | a::BLOCKQUOTE
                | a::BUTTON
                | a::CENTER
                | a::DETAILS
                | a::DIALOG
                | a::DIR
                | a::DIV
                | a::DL
                | a::FIELDSET
                | a::FIGCAPTION
                | a::FIGURE
                | a::FOOTER
                | a::HEADER
                | a::HGROUP
                | a::LISTING
                | a::MAIN
                | a::MENU
                | a::NAV
                | a::OL
                | a::PRE
                | a::SEARCH
                | a::SECTION
                | a::SUMMARY
                | a::UL => {
                    self.pop_until(Scope::Default, &[self.tok.data_atom]);
                }
                a::FORM => {
                    if self.oe.contains(&self.doc, a::TEMPLATE) {
                        let Some(i) = self.index_of_element_in_scope(Scope::Default, &[a::FORM])
                        else {
                            // Ignore the token.
                            return Ok(true);
                        };
                        self.generate_implied_end_tags(&[]);
                        if self.node(self.oe.get(i as isize)?).data_atom != a::FORM {
                            // Ignore the token.
                            return Ok(true);
                        }
                        self.pop_until(Scope::Default, &[a::FORM]);
                    } else {
                        let node = self.form.take();
                        let i = self.index_of_element_in_scope(Scope::Default, &[a::FORM]);
                        let (Some(node), Some(i)) = (node, i) else {
                            // Ignore the token.
                            return Ok(true);
                        };
                        if self.oe.at(i) != node {
                            // Ignore the token.
                            return Ok(true);
                        }
                        self.generate_implied_end_tags(&[]);
                        self.oe.remove(node);
                    }
                }
                a::P => {
                    if !self.element_in_scope(Scope::Button, &[a::P]) {
                        self.parse_implied_token(TokenType::StartTag, a::P)?;
                    }
                    self.pop_until(Scope::Button, &[a::P]);
                }
                a::LI => {
                    self.pop_until(Scope::ListItem, &[a::LI]);
                }
                a::DD | a::DT => {
                    self.pop_until(Scope::Default, &[self.tok.data_atom]);
                }
                a::H1 | a::H2 | a::H3 | a::H4 | a::H5 | a::H6 => {
                    self.pop_until(Scope::Default, &[a::H1, a::H2, a::H3, a::H4, a::H5, a::H6]);
                }
                a::A
                | a::B
                | a::BIG
                | a::CODE
                | a::EM
                | a::FONT
                | a::I
                | a::NOBR
                | a::S
                | a::SMALL
                | a::STRIKE
                | a::STRONG
                | a::TT
                | a::U => {
                    let tag_name = self.tok.data.clone();
                    self.in_body_end_tag_formatting(self.tok.data_atom, &tag_name)?;
                }
                a::APPLET | a::MARQUEE | a::OBJECT => {
                    if self.pop_until(Scope::Default, &[self.tok.data_atom]) {
                        self.clear_active_formatting_elements()?;
                    }
                }
                a::BR => {
                    self.tok.typ = TokenType::StartTag;
                    return Ok(false);
                }
                a::TEMPLATE => return self.in_head_im(),
                _ => {
                    let tag_name = self.tok.data.clone();
                    self.in_body_end_tag_other(self.tok.data_atom, &tag_name);
                }
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
            }
            TokenType::Error => {
                // Go diverges from the spec here.
                if !self.template_stack.is_empty() {
                    self.im = InsertionMode::InTemplate;
                    return Ok(false);
                }
                for e in self.oe.iter() {
                    match self.node(e).data_atom {
                        a::DD
                        | a::DT
                        | a::LI
                        | a::OPTGROUP
                        | a::OPTION
                        | a::P
                        | a::RB
                        | a::RP
                        | a::RT
                        | a::RTC
                        | a::TBODY
                        | a::TD
                        | a::TFOOT
                        | a::TH
                        | a::THEAD
                        | a::TR
                        | a::BODY
                        | a::HTML => {}
                        _ => return Ok(true),
                    }
                }
            }
            _ => {}
        }

        Ok(true)
    }

    /// Go `copyAttributes`: copies the current token's attributes not found on `dst` to `dst`.
    fn copy_attributes(&mut self, dst: NodeId) {
        if self.tok.attr.is_empty() {
            return;
        }
        let dst = self.doc.node_mut(dst);
        let mut keys: HashSet<Vec<u8>> = dst.attr.iter().map(|t| t.key.clone()).collect();
        for t in &self.tok.attr {
            if !keys.contains(&t.key) {
                dst.attr.push(t.clone());
                keys.insert(t.key.clone());
            }
        }
    }

    /// Go `inBodyEndTagFormatting`: the adoption agency algorithm
    /// (https://html.spec.whatwg.org/multipage/syntax.html#adoptionAgency), translated line by
    /// line.
    fn in_body_end_tag_formatting(&mut self, tag_atom: Atom, tag_name: &[u8]) -> PResult<()> {
        // Steps 1-2
        let current = self.oe_top()?;
        if self.node(current).data == tag_name && self.afe.index(current) == -1 {
            self.oe.pop()?;
            return Ok(());
        }

        // Steps 3-5. The outer loop.
        for _ in 0..8 {
            // Step 6. Find the formatting element.
            let mut formatting_element = None;
            for j in (0..self.afe.len()).rev() {
                let id = self.afe.at(j);
                if id == SCOPE_MARKER {
                    break;
                }
                if self.node(id).data_atom == tag_atom {
                    formatting_element = Some(id);
                    break;
                }
            }
            let Some(formatting_element) = formatting_element else {
                self.in_body_end_tag_other(tag_atom, tag_name);
                return Ok(());
            };

            // Step 7. Ignore the tag if formatting element is not in the stack of open
            // elements.
            let fe_index = self.oe.index(formatting_element);
            if fe_index == -1 {
                self.afe.remove(formatting_element);
                return Ok(());
            }
            // Step 8. Ignore the tag if formatting element is not in the scope.
            if !self.element_in_scope(Scope::Default, &[tag_atom]) {
                // Ignore the tag.
                return Ok(());
            }

            // Step 9. This step is omitted because it's just a parse error but no need to
            // return.

            // Steps 10-11. Find the furthest block.
            let furthest_block = self
                .oe
                .iter()
                .skip(fe_index as usize)
                .find(|&e| is_special_element(self.node(e)));
            let Some(furthest_block) = furthest_block else {
                let mut e = self.oe.pop()?;
                while e != formatting_element {
                    e = self.oe.pop()?;
                }
                self.afe.remove(e);
                return Ok(());
            };

            // Steps 12-13. Find the common ancestor and bookmark node.
            let common_ancestor = self.oe.get(fe_index - 1)?;
            let mut bookmark = self.afe.index(formatting_element);

            // Step 14. The inner loop. Find the lastNode to reparent.
            let mut last_node = furthest_block;
            let mut node;
            let mut x = self.oe.index(furthest_block);
            // Step 14.1.
            let mut j = 0;
            loop {
                // Step 14.2.
                j += 1;
                // Step. 14.3.
                x -= 1;
                node = self.oe.get(x)?;
                // Step 14.4. Go to the next step if node is formatting element.
                if node == formatting_element {
                    break;
                }
                // Step 14.5. Remove node from the list of active formatting elements if inner
                // loop counter is greater than three and node is in the list of active
                // formatting elements.
                let ni = self.afe.index(node);
                if j > 3 && ni > -1 {
                    self.afe.remove(node);
                    // If any element of the list of active formatting elements is removed,
                    // we need to take care whether bookmark should be decremented or not.
                    // This is because the value of bookmark may exceed the size of the list
                    // by removing elements from the list.
                    if ni <= bookmark {
                        bookmark -= 1;
                    }
                    continue;
                }
                // Step 14.6. Continue the next inner loop if node is not in the list of
                // active formatting elements.
                if self.afe.index(node) == -1 {
                    self.oe.remove(node);
                    continue;
                }
                // Step 14.7.
                let clone = self.doc.clone_node(node);
                let afe_i = self.afe.index(node);
                self.afe.set(afe_i as usize, clone);
                let oe_i = self.oe.index(node);
                self.oe.set(oe_i as usize, clone);
                node = clone;
                // Step 14.8.
                if last_node == furthest_block {
                    bookmark = self.afe.index(node) + 1;
                }
                // Step 14.9.
                if let Some(parent) = self.node(last_node).parent {
                    self.doc.remove_child(parent, last_node)?;
                }
                self.doc.append_child(node, last_node)?;
                // Step 14.10.
                last_node = node;
            }

            // Step 15. Reparent lastNode to the common ancestor, or for misnested table nodes,
            // to the foster parent.
            if let Some(parent) = self.node(last_node).parent {
                self.doc.remove_child(parent, last_node)?;
            }
            match self.node(common_ancestor).data_atom {
                a::TABLE | a::TBODY | a::TFOOT | a::THEAD | a::TR => {
                    self.foster_parent(last_node)?;
                }
                _ => self.doc.append_child(common_ancestor, last_node)?,
            }

            // Steps 16-18. Reparent nodes from the furthest block's children to a clone of
            // the formatting element.
            let clone = self.doc.clone_node(formatting_element);
            self.doc.reparent_children(clone, furthest_block)?;
            self.doc.append_child(furthest_block, clone)?;

            // Step 19. Fix up the list of active formatting elements.
            let old_loc = self.afe.index(formatting_element);
            if old_loc != -1 && old_loc < bookmark {
                // Move the bookmark with the rest of the list.
                bookmark -= 1;
            }
            self.afe.remove(formatting_element);
            self.afe.insert(bookmark, clone)?;

            // Step 20. Fix up the stack of open elements.
            self.oe.remove(formatting_element);
            let at = self.oe.index(furthest_block) + 1;
            self.oe.insert(at, clone)?;
        }
        Ok(())
    }

    /// Go `inBodyEndTagOther`: the "any other end tag" algorithm of in-body mode.
    fn in_body_end_tag_other(&mut self, tag_atom: Atom, tag_name: &[u8]) {
        for i in (0..self.oe.len()).rev() {
            // Two elements have the same tag if they have the same data; known tags compare
            // by atom, unknown ones (atom zero) by name.
            let n = self.node(self.oe.at(i));
            if n.namespace.is_empty()
                && n.data_atom == tag_atom
                && (!tag_atom.is_zero() || n.data == tag_name)
            {
                self.oe.truncate(i);
                break;
            }
            if is_special_element(n) {
                break;
            }
        }
    }

    /// Go `textIM` (section 12.2.6.4.8).
    fn text_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Error => {
                self.oe.pop()?;
            }
            TokenType::Text => {
                let mut d: &[u8] = &self.tok.data;
                let n = self.oe_top()?;
                if self.node(n).data_atom == a::TEXTAREA && self.node(n).first_child.is_none() {
                    // Ignore a newline at the start of a <textarea> block.
                    if d.first() == Some(&b'\r') {
                        d = &d[1..];
                    }
                    if d.first() == Some(&b'\n') {
                        d = &d[1..];
                    }
                }
                if d.is_empty() {
                    return Ok(true);
                }
                let d = d.to_vec();
                self.add_text(d)?;
                return Ok(true);
            }
            TokenType::EndTag => {
                self.oe.pop()?;
            }
            _ => {}
        }
        self.im = self.original_im;
        self.original_im = InsertionMode::Nil;
        Ok(self.tok.typ == TokenType::EndTag)
    }

    /// Go `inTableIM` (section 12.2.6.4.9).
    fn in_table_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                self.tok.data = remove_nul(&self.tok.data);
                let top = self.oe_top()?;
                if matches!(
                    self.node(top).data_atom,
                    a::TABLE | a::TBODY | a::TFOOT | a::THEAD | a::TR
                ) && !has_non_cutset(&self.tok.data, WHITESPACE)
                {
                    self.add_text(self.tok.data.clone())?;
                    return Ok(true);
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::CAPTION => {
                    self.clear_stack_to_context(StackContext::Table);
                    self.afe.push(SCOPE_MARKER);
                    self.add_element()?;
                    self.im = InsertionMode::InCaption;
                    return Ok(true);
                }
                a::COLGROUP => {
                    self.clear_stack_to_context(StackContext::Table);
                    self.add_element()?;
                    self.im = InsertionMode::InColumnGroup;
                    return Ok(true);
                }
                a::COL => {
                    self.parse_implied_token(TokenType::StartTag, a::COLGROUP)?;
                    return Ok(false);
                }
                a::TBODY | a::TFOOT | a::THEAD => {
                    self.clear_stack_to_context(StackContext::Table);
                    self.add_element()?;
                    self.im = InsertionMode::InTableBody;
                    return Ok(true);
                }
                a::TD | a::TH | a::TR => {
                    self.parse_implied_token(TokenType::StartTag, a::TBODY)?;
                    return Ok(false);
                }
                a::TABLE => {
                    if self.pop_until(Scope::Table, &[a::TABLE]) {
                        self.reset_insertion_mode()?;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::STYLE | a::SCRIPT | a::TEMPLATE => return self.in_head_im(),
                a::INPUT => {
                    if self
                        .tok
                        .attr
                        .iter()
                        .any(|t| t.key == b"type" && equal_fold(&t.val, "hidden"))
                    {
                        self.add_element()?;
                        self.oe.pop()?;
                        return Ok(true);
                    }
                    // Otherwise drop down to the default action.
                }
                a::FORM => {
                    if self.oe.contains(&self.doc, a::TEMPLATE) || self.form.is_some() {
                        // Ignore the token.
                        return Ok(true);
                    }
                    self.add_element()?;
                    self.form = Some(self.oe.pop()?);
                }
                a::SELECT => {
                    self.reconstruct_active_formatting_elements()?;
                    if matches!(
                        self.node(self.top()).data_atom,
                        a::TABLE | a::TBODY | a::TFOOT | a::THEAD | a::TR
                    ) {
                        self.foster_parenting = true;
                    }
                    self.add_element()?;
                    self.foster_parenting = false;
                    self.frameset_ok = false;
                    self.im = InsertionMode::InSelectInTable;
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::TABLE => {
                    if self.pop_until(Scope::Table, &[a::TABLE]) {
                        self.reset_insertion_mode()?;
                        return Ok(true);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::BODY
                | a::CAPTION
                | a::COL
                | a::COLGROUP
                | a::HTML
                | a::TBODY
                | a::TD
                | a::TFOOT
                | a::TH
                | a::THEAD
                | a::TR => {
                    // Ignore the token.
                    return Ok(true);
                }
                a::TEMPLATE => return self.in_head_im(),
                _ => {}
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
                return Ok(true);
            }
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            TokenType::Error => return self.in_body_im(),
            _ => {}
        }

        self.foster_parenting = true;
        let consumed = self.in_body_im();
        // Go's deferred reset.
        self.foster_parenting = false;
        consumed
    }

    /// Go `inCaptionIM` (section 12.2.6.4.11).
    fn in_caption_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::StartTag => match self.tok.data_atom {
                a::CAPTION
                | a::COL
                | a::COLGROUP
                | a::TBODY
                | a::TD
                | a::TFOOT
                | a::THEAD
                | a::TR => {
                    if !self.pop_until(Scope::Table, &[a::CAPTION]) {
                        // Ignore the token.
                        return Ok(true);
                    }
                    self.clear_active_formatting_elements()?;
                    self.im = InsertionMode::InTable;
                    return Ok(false);
                }
                a::SELECT => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    self.frameset_ok = false;
                    self.im = InsertionMode::InSelectInTable;
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::CAPTION => {
                    if self.pop_until(Scope::Table, &[a::CAPTION]) {
                        self.clear_active_formatting_elements()?;
                        self.im = InsertionMode::InTable;
                    }
                    return Ok(true);
                }
                a::TABLE => {
                    if !self.pop_until(Scope::Table, &[a::CAPTION]) {
                        // Ignore the token.
                        return Ok(true);
                    }
                    self.clear_active_formatting_elements()?;
                    self.im = InsertionMode::InTable;
                    return Ok(false);
                }
                a::BODY
                | a::COL
                | a::COLGROUP
                | a::HTML
                | a::TBODY
                | a::TD
                | a::TFOOT
                | a::TH
                | a::THEAD
                | a::TR => {
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            _ => {}
        }
        self.in_body_im()
    }

    /// Go `inColumnGroupIM` (section 12.2.6.4.12).
    fn in_column_group_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                let s_len = trim_left_whitespace(&self.tok.data).len();
                if s_len < self.tok.data.len() {
                    // Add the initial whitespace to the current node.
                    let k = self.tok.data.len() - s_len;
                    self.add_text(self.tok.data[..k].to_vec())?;
                    if s_len == 0 {
                        return Ok(true);
                    }
                    self.tok.data.drain(..k);
                }
            }
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
                return Ok(true);
            }
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::COL => {
                    self.add_element()?;
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                    return Ok(true);
                }
                a::TEMPLATE => return self.in_head_im(),
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::COLGROUP => {
                    if self.node(self.oe_top()?).data_atom == a::COLGROUP {
                        self.oe.pop()?;
                        self.im = InsertionMode::InTable;
                    }
                    return Ok(true);
                }
                a::COL => {
                    // Ignore the token.
                    return Ok(true);
                }
                a::TEMPLATE => return self.in_head_im(),
                _ => {}
            },
            TokenType::Error => return self.in_body_im(),
            _ => {}
        }
        if self.node(self.oe_top()?).data_atom != a::COLGROUP {
            return Ok(true);
        }
        self.oe.pop()?;
        self.im = InsertionMode::InTable;
        Ok(false)
    }

    /// Go `inTableBodyIM` (section 12.2.6.4.13).
    fn in_table_body_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::StartTag => match self.tok.data_atom {
                a::TR => {
                    self.clear_stack_to_context(StackContext::TableBody);
                    self.add_element()?;
                    self.im = InsertionMode::InRow;
                    return Ok(true);
                }
                a::TD | a::TH => {
                    self.parse_implied_token(TokenType::StartTag, a::TR)?;
                    return Ok(false);
                }
                a::CAPTION | a::COL | a::COLGROUP | a::TBODY | a::TFOOT | a::THEAD => {
                    if self.pop_until(Scope::Table, &[a::TBODY, a::THEAD, a::TFOOT]) {
                        self.im = InsertionMode::InTable;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::TBODY | a::TFOOT | a::THEAD => {
                    if self.element_in_scope(Scope::Table, &[self.tok.data_atom]) {
                        self.clear_stack_to_context(StackContext::TableBody);
                        self.oe.pop()?;
                        self.im = InsertionMode::InTable;
                    }
                    return Ok(true);
                }
                a::TABLE => {
                    if self.pop_until(Scope::Table, &[a::TBODY, a::THEAD, a::TFOOT]) {
                        self.im = InsertionMode::InTable;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::BODY | a::CAPTION | a::COL | a::COLGROUP | a::HTML | a::TD | a::TH | a::TR => {
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
                return Ok(true);
            }
            _ => {}
        }

        self.in_table_im()
    }

    /// Go `inRowIM` (section 13.2.6.4.14).
    fn in_row_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::StartTag => match self.tok.data_atom {
                a::TD | a::TH => {
                    self.clear_stack_to_context(StackContext::TableRow);
                    self.add_element()?;
                    self.afe.push(SCOPE_MARKER);
                    self.im = InsertionMode::InCell;
                    return Ok(true);
                }
                a::CAPTION | a::COL | a::COLGROUP | a::TBODY | a::TFOOT | a::THEAD | a::TR => {
                    if self.element_in_scope(Scope::Table, &[a::TR]) {
                        self.clear_stack_to_context(StackContext::TableRow);
                        self.oe.pop()?;
                        self.im = InsertionMode::InTableBody;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::TR => {
                    if self.element_in_scope(Scope::Table, &[a::TR]) {
                        self.clear_stack_to_context(StackContext::TableRow);
                        self.oe.pop()?;
                        self.im = InsertionMode::InTableBody;
                        return Ok(true);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::TABLE => {
                    if self.element_in_scope(Scope::Table, &[a::TR]) {
                        self.clear_stack_to_context(StackContext::TableRow);
                        self.oe.pop()?;
                        self.im = InsertionMode::InTableBody;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::TBODY | a::TFOOT | a::THEAD => {
                    if self.element_in_scope(Scope::Table, &[self.tok.data_atom])
                        && self.element_in_scope(Scope::Table, &[a::TR])
                    {
                        self.clear_stack_to_context(StackContext::TableRow);
                        self.oe.pop()?;
                        self.im = InsertionMode::InTableBody;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::BODY | a::CAPTION | a::COL | a::COLGROUP | a::HTML | a::TD | a::TH => {
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            _ => {}
        }

        self.in_table_im()
    }

    /// Go `inCellIM` (section 12.2.6.4.15).
    fn in_cell_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::StartTag => match self.tok.data_atom {
                a::CAPTION
                | a::COL
                | a::COLGROUP
                | a::TBODY
                | a::TD
                | a::TFOOT
                | a::TH
                | a::THEAD
                | a::TR => {
                    if self.pop_until(Scope::Table, &[a::TD, a::TH]) {
                        // Close the cell and reprocess.
                        self.clear_active_formatting_elements()?;
                        self.im = InsertionMode::InRow;
                        return Ok(false);
                    }
                    // Ignore the token.
                    return Ok(true);
                }
                a::SELECT => {
                    self.reconstruct_active_formatting_elements()?;
                    self.add_element()?;
                    self.frameset_ok = false;
                    self.im = InsertionMode::InSelectInTable;
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::TD | a::TH => {
                    if !self.pop_until(Scope::Table, &[self.tok.data_atom]) {
                        // Ignore the token.
                        return Ok(true);
                    }
                    self.clear_active_formatting_elements()?;
                    self.im = InsertionMode::InRow;
                    return Ok(true);
                }
                a::BODY | a::CAPTION | a::COL | a::COLGROUP | a::HTML => {
                    // Ignore the token.
                    return Ok(true);
                }
                a::TABLE | a::TBODY | a::TFOOT | a::THEAD | a::TR => {
                    if !self.element_in_scope(Scope::Table, &[self.tok.data_atom]) {
                        // Ignore the token.
                        return Ok(true);
                    }
                    // Close the cell and reprocess.
                    if self.pop_until(Scope::Table, &[a::TD, a::TH]) {
                        self.clear_active_formatting_elements()?;
                    }
                    self.im = InsertionMode::InRow;
                    return Ok(false);
                }
                _ => {}
            },
            _ => {}
        }
        self.in_body_im()
    }

    /// Go `inSelectIM` (section 12.2.6.4.16).
    fn in_select_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                let d = remove_nul(&self.tok.data);
                self.add_text(d)?;
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::OPTION => {
                    if self.node(self.top()).data_atom == a::OPTION {
                        self.oe.pop()?;
                    }
                    self.add_element()?;
                }
                a::OPTGROUP => {
                    if self.node(self.top()).data_atom == a::OPTION {
                        self.oe.pop()?;
                    }
                    if self.node(self.top()).data_atom == a::OPTGROUP {
                        self.oe.pop()?;
                    }
                    self.add_element()?;
                }
                a::SELECT => {
                    if !self.pop_until(Scope::Select, &[a::SELECT]) {
                        // Ignore the token.
                        return Ok(true);
                    }
                    self.reset_insertion_mode()?;
                }
                a::INPUT | a::KEYGEN | a::TEXTAREA => {
                    if self.element_in_scope(Scope::Select, &[a::SELECT]) {
                        self.parse_implied_token(TokenType::EndTag, a::SELECT)?;
                        return Ok(false);
                    }
                    // In order to properly ignore <textarea>, we need to change the tokenizer
                    // mode.
                    self.tokenizer.next_is_not_raw_text();
                    // Ignore the token.
                    return Ok(true);
                }
                a::SCRIPT | a::TEMPLATE => return self.in_head_im(),
                a::IFRAME
                | a::NOEMBED
                | a::NOFRAMES
                | a::NOSCRIPT
                | a::PLAINTEXT
                | a::STYLE
                | a::TITLE
                | a::XMP => {
                    // Don't let the tokenizer go into raw text mode when there are raw tags to
                    // be ignored. These tags should be ignored from the tokenizer properly.
                    self.tokenizer.next_is_not_raw_text();
                    // Ignore the token.
                    return Ok(true);
                }
                _ => {}
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::OPTION => {
                    if self.node(self.top()).data_atom == a::OPTION {
                        self.oe.pop()?;
                    }
                }
                a::OPTGROUP => {
                    let mut i = self.oe.len() as isize - 1;
                    if self.node(self.oe.get(i)?).data_atom == a::OPTION {
                        i -= 1;
                    }
                    if self.node(self.oe.get(i)?).data_atom == a::OPTGROUP {
                        self.oe.truncate(i as usize);
                    }
                }
                a::SELECT => {
                    if !self.pop_until(Scope::Select, &[a::SELECT]) {
                        // Ignore the token.
                        return Ok(true);
                    }
                    self.reset_insertion_mode()?;
                }
                a::TEMPLATE => return self.in_head_im(),
                _ => {}
            },
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
            }
            TokenType::Doctype => {
                // Ignore the token.
                return Ok(true);
            }
            TokenType::Error => return self.in_body_im(),
            _ => {}
        }

        Ok(true)
    }

    /// Go `inSelectInTableIM` (section 12.2.6.4.17).
    fn in_select_in_table_im(&mut self) -> PResult<bool> {
        if matches!(self.tok.typ, TokenType::StartTag | TokenType::EndTag)
            && matches!(
                self.tok.data_atom,
                a::CAPTION | a::TABLE | a::TBODY | a::TFOOT | a::THEAD | a::TR | a::TD | a::TH
            )
        {
            if self.tok.typ == TokenType::EndTag
                && !self.element_in_scope(Scope::Table, &[self.tok.data_atom])
            {
                // Ignore the token.
                return Ok(true);
            }
            // This is like pop_until(Scope::Select, [SELECT]), but it also matches
            // <math select>, not just <select>, as Chromium does.
            for i in (0..self.oe.len()).rev() {
                if self.node(self.oe.at(i)).data_atom == a::SELECT {
                    self.oe.truncate(i);
                    break;
                }
            }
            self.reset_insertion_mode()?;
            return Ok(false);
        }
        self.in_select_im()
    }

    /// Go `p.templateStack.pop()`: Go panics when the stack is empty.
    fn template_stack_pop(&mut self) -> PResult<InsertionMode> {
        self.template_stack
            .pop()
            .ok_or_else(|| ParseError::index_out_of_range(-1, 0))
    }

    /// Go's `p.templateStack.pop(); p.templateStack = append(p.templateStack, im); p.im = im`.
    fn switch_template_mode(&mut self, im: InsertionMode) -> PResult<bool> {
        self.template_stack_pop()?;
        self.template_stack.push(im);
        self.im = im;
        Ok(false)
    }

    /// Go `inTemplateIM` (section 12.2.6.4.18).
    fn in_template_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text | TokenType::Comment | TokenType::Doctype => self.in_body_im(),
            TokenType::StartTag => match self.tok.data_atom {
                a::BASE
                | a::BASEFONT
                | a::BGSOUND
                | a::LINK
                | a::META
                | a::NOFRAMES
                | a::SCRIPT
                | a::STYLE
                | a::TEMPLATE
                | a::TITLE => self.in_head_im(),
                a::CAPTION | a::COLGROUP | a::TBODY | a::TFOOT | a::THEAD => {
                    self.switch_template_mode(InsertionMode::InTable)
                }
                a::COL => self.switch_template_mode(InsertionMode::InColumnGroup),
                a::TR => self.switch_template_mode(InsertionMode::InTableBody),
                a::TD | a::TH => self.switch_template_mode(InsertionMode::InRow),
                _ => self.switch_template_mode(InsertionMode::InBody),
            },
            TokenType::EndTag => match self.tok.data_atom {
                a::TEMPLATE => self.in_head_im(),
                _ => {
                    // Ignore the token.
                    Ok(true)
                }
            },
            TokenType::Error => {
                if !self.oe.contains(&self.doc, a::TEMPLATE) {
                    // Ignore the token.
                    return Ok(true);
                }
                // Go diverges from the spec here (https://crbug.com/829668).
                self.generate_implied_end_tags(&[]);
                for i in (0..self.oe.len()).rev() {
                    let n = self.node(self.oe.at(i));
                    if n.namespace.is_empty() && n.data_atom == a::TEMPLATE {
                        self.oe.truncate(i);
                        break;
                    }
                }
                self.clear_active_formatting_elements()?;
                self.template_stack_pop()?;
                self.reset_insertion_mode()?;
                Ok(false)
            }
            TokenType::SelfClosingTag => Ok(false),
        }
    }

    /// Go `afterBodyIM` (section 12.2.6.4.19).
    fn after_body_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Error => {
                // Stop parsing.
                return Ok(true);
            }
            TokenType::Text => {
                if trim_left_whitespace(&self.tok.data).is_empty() {
                    // It was all whitespace.
                    return self.in_body_im();
                }
            }
            TokenType::StartTag => {
                if self.tok.data_atom == a::HTML {
                    return self.in_body_im();
                }
            }
            TokenType::EndTag => {
                if self.tok.data_atom == a::HTML {
                    self.im = InsertionMode::AfterAfterBody;
                    return Ok(true);
                }
            }
            TokenType::Comment => {
                // The comment is attached to the <html> element.
                let html = match self.oe.iter().next() {
                    Some(html) if self.node(html).data_atom == a::HTML => html,
                    _ => {
                        return Err(ParseError::new(
                            "html: bad parser state: <html> element not found, in the \
                             after-body insertion mode",
                        ));
                    }
                };
                let c = self.new_comment();
                self.doc.append_child(html, c)?;
                return Ok(true);
            }
            _ => {}
        }
        self.im = InsertionMode::InBody;
        Ok(false)
    }

    /// Go `inFramesetIM` (section 12.2.6.4.20).
    fn in_frameset_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
            }
            TokenType::Text => {
                // Ignore all text but whitespace.
                let s = keep_whitespace(&self.tok.data);
                if !s.is_empty() {
                    self.add_text(s)?;
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::FRAMESET => {
                    self.add_element()?;
                }
                a::FRAME => {
                    self.add_element()?;
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                }
                a::NOFRAMES => return self.in_head_im(),
                _ => {}
            },
            TokenType::EndTag
                if self.tok.data_atom == a::FRAMESET
                    && self.node(self.oe_top()?).data_atom != a::HTML =>
            {
                self.oe.pop()?;
                if self.node(self.oe_top()?).data_atom != a::FRAMESET {
                    self.im = InsertionMode::AfterFrameset;
                    return Ok(true);
                }
            }
            _ => {
                // Ignore the token.
            }
        }
        Ok(true)
    }

    /// Go `afterFramesetIM` (section 12.2.6.4.21).
    fn after_frameset_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
            }
            TokenType::Text => {
                // Ignore all text but whitespace.
                let s = keep_whitespace(&self.tok.data);
                if !s.is_empty() {
                    self.add_text(s)?;
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::NOFRAMES => return self.in_head_im(),
                _ => {}
            },
            TokenType::EndTag if self.tok.data_atom == a::HTML => {
                self.im = InsertionMode::AfterAfterFrameset;
                return Ok(true);
            }
            _ => {
                // Ignore the token.
            }
        }
        Ok(true)
    }

    /// Go `afterAfterBodyIM` (section 12.2.6.4.22).
    fn after_after_body_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Error => {
                // Stop parsing.
                return Ok(true);
            }
            TokenType::Text => {
                if trim_left_whitespace(&self.tok.data).is_empty() {
                    // It was all whitespace.
                    return self.in_body_im();
                }
            }
            TokenType::StartTag => {
                if self.tok.data_atom == a::HTML {
                    return self.in_body_im();
                }
            }
            TokenType::Comment => {
                let c = self.new_comment();
                self.doc.append_child(DOCUMENT, c)?;
                return Ok(true);
            }
            TokenType::Doctype => return self.in_body_im(),
            _ => {}
        }
        self.im = InsertionMode::InBody;
        Ok(false)
    }

    /// Go `afterAfterFramesetIM` (section 12.2.6.4.23).
    fn after_after_frameset_im(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Comment => {
                let c = self.new_comment();
                self.doc.append_child(DOCUMENT, c)?;
            }
            TokenType::Text => {
                // Ignore all text but whitespace.
                let s = keep_whitespace(&self.tok.data);
                if !s.is_empty() {
                    self.tok.data = s;
                    return self.in_body_im();
                }
            }
            TokenType::StartTag => match self.tok.data_atom {
                a::HTML => return self.in_body_im(),
                a::NOFRAMES => return self.in_head_im(),
                _ => {}
            },
            TokenType::Doctype => return self.in_body_im(),
            _ => {
                // Ignore the token.
            }
        }
        Ok(true)
    }

    /// Go `parseForeignContent` (section 12.2.6.5).
    fn parse_foreign_content(&mut self) -> PResult<bool> {
        match self.tok.typ {
            TokenType::Text => {
                if self.frameset_ok {
                    self.frameset_ok = !has_non_cutset(&self.tok.data, b" \t\r\n\x0c\x00");
                }
                self.tok.data = replace_nul(&self.tok.data);
                self.add_text(self.tok.data.clone())?;
            }
            TokenType::Comment => {
                let c = self.new_comment();
                self.add_child(c)?;
            }
            TokenType::StartTag => {
                let mut b = breakout(&self.tok.data);
                if self.tok.data_atom == a::FONT
                    && self
                        .tok
                        .attr
                        .iter()
                        .any(|attr| matches!(attr.key.as_slice(), b"color" | b"face" | b"size"))
                {
                    b = true;
                }
                if b {
                    for i in (0..self.oe.len()).rev() {
                        let n = self.node(self.oe.at(i));
                        if n.namespace.is_empty()
                            || html_integration_point(n)
                            || mathml_text_integration_point(n)
                        {
                            self.oe.truncate(i + 1);
                            break;
                        }
                    }
                    return Ok(false);
                }
                let current = self.adjusted_current_node()?;
                let namespace = self.node(current).namespace.clone();
                match namespace.as_slice() {
                    b"math" => {
                        adjust_attribute_names(&mut self.tok.attr, mathml_attribute_adjustments);
                    }
                    b"svg" => {
                        // Adjust SVG tag names. The tokenizer lower-cases tag names, but SVG
                        // wants e.g. "foreignObject" with a capital second "O".
                        if let Some(x) = svg_tag_name_adjustments(&self.tok.data) {
                            self.tok.data_atom = a::lookup(x);
                            self.tok.data = x.to_vec();
                        }
                        adjust_attribute_names(&mut self.tok.attr, svg_attribute_adjustments);
                    }
                    _ => {
                        return Err(ParseError::new(
                            "html: bad parser state: unexpected namespace",
                        ));
                    }
                }
                adjust_foreign_attributes(&mut self.tok.attr);
                self.add_element()?;
                let top = self.top();
                // Don't let the tokenizer go into raw text mode in foreign content (e.g. in
                // an SVG <title> tag).
                let foreign = !namespace.is_empty();
                self.node_mut(top).namespace = namespace;
                if foreign {
                    self.tokenizer.next_is_not_raw_text();
                }
                if self.has_self_closing_token {
                    self.oe.pop()?;
                    self.acknowledge_self_closing_tag();
                }
            }
            TokenType::EndTag => {
                let last = self.oe.get(self.oe.len() as isize - 1)?;
                if equal_fold(&self.node(last).data, &self.tok.data) {
                    self.oe.truncate(self.oe.len() - 1);
                    return Ok(true);
                }
                for i in (0..self.oe.len()).rev() {
                    if equal_fold(&self.node(self.oe.at(i)).data, &self.tok.data) {
                        self.oe.truncate(i);
                        return Ok(true);
                    }
                    if i > 0 && self.node(self.oe.at(i - 1)).namespace.is_empty() {
                        break;
                    }
                }
                return self.call_im(self.im);
            }
            _ => {
                // Ignore the token.
            }
        }
        Ok(true)
    }

    /// Go `adjustedCurrentNode` (section 12.2.4.2), without fragment parsing: the current
    /// node, dereferenced.
    fn adjusted_current_node(&self) -> PResult<NodeId> {
        self.oe_top()
    }

    /// Go `inForeignContent` (section 12.2.6).
    fn in_foreign_content(&self) -> PResult<bool> {
        if self.oe.is_empty() {
            return Ok(false);
        }
        let n = self.node(self.adjusted_current_node()?);
        if n.namespace.is_empty() {
            return Ok(false);
        }
        if mathml_text_integration_point(n) {
            if self.tok.typ == TokenType::StartTag
                && self.tok.data_atom != a::MGLYPH
                && self.tok.data_atom != a::MALIGNMARK
            {
                return Ok(false);
            }
            if self.tok.typ == TokenType::Text {
                return Ok(false);
            }
        }
        if n.namespace == b"math"
            && n.data_atom == a::ANNOTATION_XML
            && self.tok.typ == TokenType::StartTag
            && self.tok.data_atom == a::SVG
        {
            return Ok(false);
        }
        if html_integration_point(n)
            && matches!(self.tok.typ, TokenType::StartTag | TokenType::Text)
        {
            return Ok(false);
        }
        if self.tok.typ == TokenType::Error {
            return Ok(false);
        }
        Ok(true)
    }

    /// Go `parseImpliedToken`: parses a token as though it had appeared in the input; `data`
    /// is the atom's name.
    fn parse_implied_token(&mut self, t: TokenType, data_atom: Atom) -> PResult<()> {
        let implied = Token {
            typ: t,
            data_atom,
            data: data_atom.string().to_vec(),
            attr: Vec::new(),
        };
        let real_token = mem::replace(&mut self.tok, implied);
        let self_closing = self.has_self_closing_token;
        self.has_self_closing_token = false;
        let result = self.parse_current_token();
        self.tok = real_token;
        self.has_self_closing_token = self_closing;
        result
    }

    /// Go `parseCurrentToken`: runs the current token through the parsing routines until it
    /// is consumed.
    fn parse_current_token(&mut self) -> PResult<()> {
        if self.tok.typ == TokenType::SelfClosingTag {
            self.has_self_closing_token = true;
            self.tok.typ = TokenType::StartTag;
        }

        let mut consumed = false;
        while !consumed {
            consumed = if self.in_foreign_content()? {
                self.parse_foreign_content()?
            } else {
                self.call_im(self.im)?
            };
        }

        if self.has_self_closing_token {
            // This is a parse error, but ignore it.
            self.has_self_closing_token = false;
        }
        Ok(())
    }

    /// Go `parser.parse`: reads and parses tokens until EOF.
    fn parse(&mut self) -> PResult<()> {
        // Iterate until EOF, the only error a byte slice reader produces.
        loop {
            // CDATA sections are allowed only in foreign content.
            let n = self.oe.top();
            let allow = n.is_some_and(|n| !self.node(n).namespace.is_empty());
            self.tokenizer.allow_cdata(allow);
            // Read and parse the next token.
            self.tokenizer.next();
            self.tok = self.tokenizer.token();
            let eof = self.tok.typ == TokenType::Error;
            self.parse_current_token()?;
            if eof {
                return Ok(());
            }
        }
    }
}

/// Go `attrCompare`: orders attributes by namespace, key, then value.
fn attr_compare(x: &Attribute, y: &Attribute) -> std::cmp::Ordering {
    x.namespace
        .cmp(&y.namespace)
        .then_with(|| x.key.cmp(&y.key))
        .then_with(|| x.val.cmp(&y.val))
}

/// Go `html.Parse(bytes.NewReader(input))`: the parse tree of `input`, or the error Go's parser
/// recovered from a panic (for example more than 512 nested open elements).
pub fn parse(input: &[u8]) -> Result<Document, ParseError> {
    let mut p = Parser {
        tokenizer: Tokenizer::new(input),
        tok: Token {
            typ: TokenType::Error,
            data_atom: Atom::default(),
            data: Vec::new(),
            attr: Vec::new(),
        },
        has_self_closing_token: false,
        doc: Document::new(),
        oe: NodeStack::default(),
        afe: NodeStack::default(),
        head: None,
        form: None,
        scripting: true,
        frameset_ok: true,
        template_stack: Vec::new(),
        im: InsertionMode::Initial,
        original_im: InsertionMode::Nil,
        foster_parenting: false,
        quirks: false,
    };
    p.parse()?;
    Ok(p.doc)
}
