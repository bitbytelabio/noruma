//! Port of `node.go`: the node tree (an arena with Go's links) and `nodeStack`.

use super::atom::Atom;
use super::parse::{PResult, ParseError};

/// Index of a node in its [`Document`]'s arena; stands in for Go's `*Node`.
pub type NodeId = usize;

/// Go `NodeType`. The parser never produces `Error` or `Raw` nodes in the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeType {
    /// Go `ErrorNode`.
    Error,
    /// Go `TextNode`.
    Text,
    /// Go `DocumentNode`.
    Document,
    /// Go `ElementNode`.
    Element,
    /// Go `CommentNode`.
    Comment,
    /// Go `DoctypeNode`.
    Doctype,
    /// Go `RawNode`.
    Raw,
}

/// Go `Attribute`: a namespace-key-value triple. `namespace` is non-empty only for foreign
/// attributes such as `xlink:href`; `val` is unescaped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribute {
    /// Go `Attribute.Namespace`.
    pub namespace: Vec<u8>,
    /// Go `Attribute.Key`.
    pub key: Vec<u8>,
    /// Go `Attribute.Val`.
    pub val: Vec<u8>,
}

/// Go `Node`: links, type, data (tag name for elements, content for text, comments and
/// doctypes), namespace (`""`, `"svg"` or `"math"`) and attributes.
#[derive(Clone, Debug)]
pub struct Node {
    /// Go `Node.Parent`.
    pub parent: Option<NodeId>,
    /// Go `Node.FirstChild`.
    pub first_child: Option<NodeId>,
    /// Go `Node.LastChild`.
    pub last_child: Option<NodeId>,
    /// Go `Node.PrevSibling`.
    pub prev_sibling: Option<NodeId>,
    /// Go `Node.NextSibling`.
    pub next_sibling: Option<NodeId>,
    /// Go `Node.Type`.
    pub node_type: NodeType,
    /// Go `Node.DataAtom`: the atom for `data`, or zero if `data` is not a known name.
    pub data_atom: Atom,
    /// Go `Node.Data`.
    pub data: Vec<u8>,
    /// Go `Node.Namespace`.
    pub namespace: Vec<u8>,
    /// Go `Node.Attr`.
    pub attr: Vec<Attribute>,
}

impl Node {
    /// A detached node with Go's zero values except `node_type`.
    pub(super) fn new(node_type: NodeType) -> Node {
        Node {
            parent: None,
            first_child: None,
            last_child: None,
            prev_sibling: None,
            next_sibling: None,
            node_type,
            data_atom: Atom::default(),
            data: Vec::new(),
            namespace: Vec::new(),
            attr: Vec::new(),
        }
    }
}

/// Arena id of the document node returned by [`Document::root`].
pub(super) const DOCUMENT: NodeId = 0;

/// Arena id of Go's `scopeMarker`, the single marker node pushed on the list of active
/// formatting elements. It is never linked into the tree.
pub(super) const SCOPE_MARKER: NodeId = 1;

/// A parsed document: the arena owning every node `html.Parse` created.
#[derive(Clone, Debug)]
pub struct Document {
    nodes: Vec<Node>,
}

impl Document {
    /// An arena holding the document node and the scope marker.
    pub(super) fn new() -> Document {
        Document {
            nodes: vec![Node::new(NodeType::Document), Node::new(NodeType::Error)],
        }
    }

    /// The document node (Go's `*Node` returned by `Parse`).
    #[must_use]
    pub fn root(&self) -> NodeId {
        DOCUMENT
    }

    /// The node with id `id`.
    ///
    /// # Panics
    ///
    /// If `id` was not taken from this document's links or [`Document::root`].
    #[must_use]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id]
    }

    pub(super) fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id]
    }

    /// Adds a detached node to the arena (Go's `&Node{...}`).
    pub(super) fn push(&mut self, n: Node) -> NodeId {
        self.nodes.push(n);
        self.nodes.len() - 1
    }

    /// Go `(*Node).InsertBefore`: inserts `new_child` as a child of `n`, immediately before
    /// `old_child`, or at the end when `old_child` is `None`.
    pub(super) fn insert_before(
        &mut self,
        n: NodeId,
        new_child: NodeId,
        old_child: Option<NodeId>,
    ) -> PResult<()> {
        let c = &self.nodes[new_child];
        if c.parent.is_some() || c.prev_sibling.is_some() || c.next_sibling.is_some() {
            return Err(ParseError::new(
                "html: InsertBefore called for an attached child Node",
            ));
        }
        let (prev, next) = match old_child {
            Some(old) => (self.nodes[old].prev_sibling, Some(old)),
            None => (self.nodes[n].last_child, None),
        };
        match prev {
            Some(prev) => self.nodes[prev].next_sibling = Some(new_child),
            None => self.nodes[n].first_child = Some(new_child),
        }
        match next {
            Some(next) => self.nodes[next].prev_sibling = Some(new_child),
            None => self.nodes[n].last_child = Some(new_child),
        }
        let c = &mut self.nodes[new_child];
        c.parent = Some(n);
        c.prev_sibling = prev;
        c.next_sibling = next;
        Ok(())
    }

    /// Go `(*Node).AppendChild`: adds `c` as the last child of `n`.
    pub(super) fn append_child(&mut self, n: NodeId, c: NodeId) -> PResult<()> {
        let child = &self.nodes[c];
        if child.parent.is_some() || child.prev_sibling.is_some() || child.next_sibling.is_some() {
            return Err(ParseError::new(
                "html: AppendChild called for an attached child Node",
            ));
        }
        let last = self.nodes[n].last_child;
        match last {
            Some(last) => self.nodes[last].next_sibling = Some(c),
            None => self.nodes[n].first_child = Some(c),
        }
        self.nodes[n].last_child = Some(c);
        self.nodes[c].parent = Some(n);
        self.nodes[c].prev_sibling = last;
        Ok(())
    }

    /// Go `(*Node).RemoveChild`: removes `c`, a child of `n`. Each link is read when Go reads
    /// it, so the effect on a malformed sibling chain is Go's.
    pub(super) fn remove_child(&mut self, n: NodeId, c: NodeId) -> PResult<()> {
        if self.nodes[c].parent != Some(n) {
            return Err(ParseError::new(
                "html: RemoveChild called for a non-child Node",
            ));
        }
        if self.nodes[n].first_child == Some(c) {
            self.nodes[n].first_child = self.nodes[c].next_sibling;
        }
        if let Some(next) = self.nodes[c].next_sibling {
            self.nodes[next].prev_sibling = self.nodes[c].prev_sibling;
        }
        if self.nodes[n].last_child == Some(c) {
            self.nodes[n].last_child = self.nodes[c].prev_sibling;
        }
        if let Some(prev) = self.nodes[c].prev_sibling {
            self.nodes[prev].next_sibling = self.nodes[c].next_sibling;
        }
        let child = &mut self.nodes[c];
        child.parent = None;
        child.prev_sibling = None;
        child.next_sibling = None;
        Ok(())
    }

    /// Go `reparentChildren`: moves all of `src`'s children to `dst`.
    pub(super) fn reparent_children(&mut self, dst: NodeId, src: NodeId) -> PResult<()> {
        while let Some(child) = self.nodes[src].first_child {
            self.remove_child(src, child)?;
            self.append_child(dst, child)?;
        }
        Ok(())
    }

    /// Go `(*Node).clone`: a new detached node with the same type, atom, data and attributes
    /// (not the namespace).
    pub(super) fn clone_node(&mut self, n: NodeId) -> NodeId {
        let src = &self.nodes[n];
        let mut m = Node::new(src.node_type);
        m.data_atom = src.data_atom;
        m.data = src.data.clone();
        m.attr = src.attr.clone();
        self.push(m)
    }
}

/// Go `nodeStack`: the stack of open elements or the list of active formatting elements.
#[derive(Clone, Debug, Default)]
pub(super) struct NodeStack(Vec<NodeId>);

impl NodeStack {
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `s[i]` for an index Go knows is in range (a loop bound).
    pub(super) fn at(&self, i: usize) -> NodeId {
        self.0[i]
    }

    /// `s[i]` for a computed index: Go's index panic when out of range.
    pub(super) fn get(&self, i: isize) -> PResult<NodeId> {
        usize::try_from(i)
            .ok()
            .and_then(|u| self.0.get(u).copied())
            .ok_or_else(|| ParseError::index_out_of_range(i, self.0.len()))
    }

    /// `s[i] = n` for an index Go knows is in range.
    pub(super) fn set(&mut self, i: usize, n: NodeId) {
        self.0[i] = n;
    }

    /// `s = s[:i]`.
    pub(super) fn truncate(&mut self, i: usize) {
        self.0.truncate(i);
    }

    /// `s = append(s, n)`.
    pub(super) fn push(&mut self, n: NodeId) {
        self.0.push(n);
    }

    pub(super) fn iter(&self) -> impl DoubleEndedIterator<Item = NodeId> + '_ {
        self.0.iter().copied()
    }

    /// Go `nodeStack.pop`: Go panics when `s` is empty.
    pub(super) fn pop(&mut self) -> PResult<NodeId> {
        self.0
            .pop()
            .ok_or_else(|| ParseError::index_out_of_range(-1, 0))
    }

    /// Go `nodeStack.top`: the most recently pushed node, or `None` (Go's nil).
    pub(super) fn top(&self) -> Option<NodeId> {
        self.0.last().copied()
    }

    /// Go `nodeStack.index`: the index of the top-most occurrence of `n`, or -1.
    pub(super) fn index(&self, n: NodeId) -> isize {
        self.0
            .iter()
            .rposition(|&x| x == n)
            .and_then(|i| isize::try_from(i).ok())
            .unwrap_or(-1)
    }

    /// Go `nodeStack.contains`: whether an HTML element with atom `a` is in `s`.
    pub(super) fn contains(&self, doc: &Document, a: Atom) -> bool {
        self.0.iter().any(|&n| {
            let n = doc.node(n);
            n.data_atom == a && n.namespace.is_empty()
        })
    }

    /// Go `nodeStack.insert`: inserts `n` at index `i`, with Go's slice panics when `i` is out
    /// of range.
    pub(super) fn insert(&mut self, i: isize, n: NodeId) -> PResult<()> {
        let len = self.0.len() + 1;
        // copy((*s)[i+1:], (*s)[i:]) after the append: s[i+1:] is checked first.
        if i + 1 < 0 || i + 1 > len as isize {
            return Err(ParseError::slice_b_out_of_range(i + 1, len));
        }
        let Ok(at) = usize::try_from(i) else {
            return Err(ParseError::slice_b_out_of_range(i, len));
        };
        self.0.insert(at, n);
        Ok(())
    }

    /// Go `nodeStack.remove`: removes the top-most occurrence of `n`, if any.
    pub(super) fn remove(&mut self, n: NodeId) {
        if let Some(i) = self.0.iter().rposition(|&x| x == n) {
            self.0.remove(i);
        }
    }
}
