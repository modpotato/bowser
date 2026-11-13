//! DOM Range (WHATWG DOM §5): a pair of boundary points into a
//! [`Document`], plus the content-extraction algorithms built on them.
//!
//! A **boundary point** is a `(container, offset)` pair. The container is a
//! "node" per the spec's definition — [`NodeKind::Text`], [`NodeKind::Comment`],
//! [`NodeKind::ProcessingInstruction`] (the three "data" kinds here), or a
//! [`NodeKind::Element`], [`NodeKind::Document`],
//! [`NodeKind::DocumentFragment`] container. An offset addresses **UTF-16
//! code units** into a data node's payload and a **child index** into a
//! container's child list.
//!
//! # Offset domains
//!
//! Scripts hand ranges UTF-16 code-unit offsets (WebIDL `unsigned long` over
//! a DOMString) and [`Document`] stores text as UTF-8 ([`NodeKind::Text`]
//! carries an `Arc<str>`), so every text algorithm here converts at the
//! boundary: [`utf16_len`] for lengths, [`units_to_byte`] for slicing. Both
//! are ASCII fast paths (a byte scan that stops at the first non-ASCII byte)
//! over a straightforward decoder, so plain prose costs one pass.
//!
//! Divergence, stated: an offset that lands **inside** a surrogate pair (i.e.
//! between the two UTF-16 units of an astral character) is rounded *down* to
//! the start of that character rather than producing half a character. A
//! `String` cannot hold a lone surrogate, so the alternatives would be
//! replacing the code point (data loss) or duplicating it (data corruption) in
//! splits; rounding down is the only lossless choice. Real browsers keep lone
//! surrogates because their DOMStrings are UTF-16; this DOM's are UTF-8.
//!
//! # Child lists and template contents
//!
//! The spec's child list is the real one, so child-index arithmetic here walks
//! the raw `first_child`/`next_sibling` links, **not**
//! [`Document::children`]/[`Document::first_child`]. Those two public
//! accessors deliberately skip the `<template>`-to-contents edge (see the
//! crate docs; general traversal is meant not to cross it), which would make
//! `template.childNodes.length` and this module's `offset <= length` rule
//! disagree for a `<template>` with contents. Following the spec on the
//! *list* is the right fudge: a `<template>`'s contents fragment occupies one
//! child slot here, exactly as in a browser. Every later JS surface must read
//! child counts the same way (this module's [`node_length`] is the one
//! authority).
//!
//! # Collapse-after-mutation divergence
//!
//! [`DomRange::delete_contents`] and [`DomRange::extract_contents`] collapse
//! the range to `(start.container, min(start.offset, new length))` instead of
//! the spec's "collapse to the first non-empty `(node, offset)` of the start
//! boundary's former ancestor chain". The two agree whenever the start
//! container still exists with its prefix intact — which is every case a
//! browser-observable test can tell apart after a *successful* extraction,
//! because the start container never loses its own prefix: an extraction can
//! only truncate it (shrinking its length) or remove nodes after the start
//! boundary. The spec's rule differs only for the empty-data-node case, where
//! the module keeps the (now empty) node instead of hunting a sibling. Text
//! nodes emptied by a delete are **not** merged with their neighbours (spec
//! parity).
//!
//! # Mutation resiliency
//!
//! Live-range fixups (the spec's "insert"/"remove" boundary updates) are *not*
//! here: ranges are plain values, and a `Document` has no registry to fix
//! them up at the mutation choke points. See
//! `exploration/selection-range-scoping.md` §6.1 — that wiring shares its
//! splice sites with [`crate::mutation_observer`]'s notify hooks and lands as
//! one change across `bowser_dom`'s mutation methods.
//!
//! No `unsafe` is used here (the crate is `#![forbid(unsafe_code)]`).

use std::cmp::Ordering;
use std::fmt;

use crate::{Document, NodeId, NodeKind};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A DOM exception raised by a [`DomRange`] operation.
///
/// The variants are named after the DOM `DOMException` names the spec throws.
/// The engine has no `DOMException` type, so bindings report these as
/// `TypeError`s whose message carries the DOM name (the same convention
/// [`crate::PopoverError`] and [`crate::DialogError`] use, see their docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeError {
    /// A boundary offset is past the end of its container, a call was given a
    /// locator that is neither at nor inside the range, or
    /// [`DomRange::collapse`] was passed a missing node.
    IndexSizeError,
    /// A node from a different [`Document`] than the range's.
    WrongDocumentError,
    /// A node kind that cannot be a boundary container
    /// ([`NodeKind::DocumentType`]).
    InvalidNodeTypeError,
    /// An insertion that the DOM hierarchy rules forbid (the same rules
    /// [`Document::append_child`] fails closed on: a text node or a second
    /// element under the document node, a data node as a parent, a cycle).
    HierarchyRequestError,
    /// [`DomRange::surround_contents`] on a selection that partially contains
    /// a non-text node, or [`DomRange::insert_node`] into a range that does
    /// not lie within the inserted node's parent.
    InvalidStateError,
}

impl fmt::Display for RangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RangeError::IndexSizeError => {
                f.write_str("IndexSizeError: offset or boundary point is outside its node")
            }
            RangeError::WrongDocumentError => {
                f.write_str("WrongDocumentError: node belongs to another document")
            }
            RangeError::InvalidNodeTypeError => {
                f.write_str("InvalidNodeTypeError: node kind cannot be a range boundary container")
            }
            RangeError::HierarchyRequestError => {
                f.write_str("HierarchyRequestError: the insertion would make an invalid tree")
            }
            RangeError::InvalidStateError => f.write_str(
                "InvalidStateError: the selection does not contain the nodes the operation requires",
            ),
        }
    }
}

impl std::error::Error for RangeError {}

// ---------------------------------------------------------------------------
// Boundary points
// ---------------------------------------------------------------------------

/// One end of a [`DomRange`]: an offset into a node.
///
/// `offset` counts UTF-16 code units for the data kinds
/// ([`NodeKind::Text`], [`NodeKind::Comment`],
/// [`NodeKind::ProcessingInstruction`]) and child nodes for the container
/// kinds ([`NodeKind::Element`], [`NodeKind::Document`],
/// [`NodeKind::DocumentFragment`]). See the module docs for the
/// intra-surrogate rounding rule.
///
/// The container is a bare [`NodeId`]: it stays meaningful across any number
/// of tree mutations (arena slots are never reused), and a boundary whose
/// container was detached still answers — it simply addresses a detached
/// subtree, which is what the spec's live ranges do too (they only *collapse*
/// when the container is removed; that fixup is not wired here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeBoundary {
    /// The node the offset counts into.
    pub container: NodeId,
    /// UTF-16 code units into a data node, child index into a container.
    pub offset: u32,
}

impl RangeBoundary {
    /// A new boundary.
    pub fn new(container: NodeId, offset: u32) -> Self {
        RangeBoundary { container, offset }
    }
}

// ---------------------------------------------------------------------------
// compareBoundaryPoints constants
// ---------------------------------------------------------------------------

/// The `how` argument of [`DomRange::compare_boundary_points`], mirroring the
/// DOM `Range` constants of the same names.
///
/// The spec's values are part of the web API (`Range.START_TO_END` is `1`),
/// so they are pinned here and exposed by [`CompareHow::code`] /
/// [`CompareHow::from_code`] for the bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompareHow(u16);

impl CompareHow {
    /// Compare the two start boundaries.
    pub const START_TO_START: CompareHow = CompareHow(0);
    /// Compare this range's start with `other`'s end.
    pub const START_TO_END: CompareHow = CompareHow(1);
    /// Compare the two end boundaries.
    pub const END_TO_END: CompareHow = CompareHow(2);
    /// Compare this range's end with `other`'s start.
    pub const END_TO_START: CompareHow = CompareHow(3);

    /// The web-visible numeric value (`Range.START_TO_START` etc.).
    pub fn code(self) -> u16 {
        self.0
    }

    /// The [`CompareHow`] for a web-visible numeric value, `None` when the
    /// value is not one of the four constants (the bindings raise
    /// `TypeError` there, per "if how is not in {..} throw a TypeError").
    pub fn from_code(code: u16) -> Option<CompareHow> {
        match code {
            0 => Some(CompareHow::START_TO_START),
            1 => Some(CompareHow::START_TO_END),
            2 => Some(CompareHow::END_TO_END),
            3 => Some(CompareHow::END_TO_START),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// UTF-16 offset domain
// ---------------------------------------------------------------------------

/// `text`'s length in UTF-16 code units (the DOM offset domain for data
/// nodes). ASCII fast path: one byte scan until the first non-ASCII byte.
pub fn utf16_len(text: &str) -> u32 {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b >= 0x80 {
            // Non-ASCII from here on: finish the ASCII prefix and hand the
            // rest to a code-point walk.
            let mut units = i as u32;
            for c in text[i..].chars() {
                units += c.len_utf16() as u32;
            }
            return units;
        }
    }
    bytes.len() as u32
}

/// The byte index in `text` for UTF-16-unit offset `units`, clamped to
/// `text.len()`.
///
/// An offset strictly inside a surrogate pair (no such thing in UTF-8, but
/// reachable from a script that asks for it) rounds **down** to the start of
/// that character; see the module docs for why rounding is the lossless
/// choice. Clamping, not erroring, matches the spec's own `slice` usage:
/// callers validate the offset against [`node_length`] first, and every
/// internal use of this helper has already done so.
pub fn units_to_byte(text: &str, units: u32) -> usize {
    // ASCII fast path: unit count == byte count, so the answer is `units`.
    let bytes = text.as_bytes();
    let mut seen = 0u32;
    let mut ascii = 0usize;
    while ascii < bytes.len() && bytes[ascii] < 0x80 {
        if seen == units {
            return ascii;
        }
        seen += 1;
        ascii += 1;
    }
    if seen == units {
        return ascii;
    }
    for (i, c) in text[ascii..].char_indices() {
        let next = seen + c.len_utf16() as u32;
        if next > units {
            // Offset lands inside this character: round down.
            return ascii + i;
        }
        seen = next;
        if seen == units {
            return ascii + i + c.len_utf8();
        }
    }
    text.len()
}

/// `text`'s substring covering UTF-16 units `[start, end)`, clamped. Panics
/// only via [`units_to_byte`]'s clamp discipline: `start <= end` is the
/// caller's job, and a reversed pair yields the empty string.
pub fn utf16_slice(text: &str, start: u32, end: u32) -> &str {
    if end <= start {
        return "";
    }
    let a = units_to_byte(text, start);
    let b = units_to_byte(text, end);
    if b <= a { "" } else { &text[a..b] }
}

// ---------------------------------------------------------------------------
// Node classification and lengths
// ---------------------------------------------------------------------------

/// True for the three "data" node kinds: the spec's `CharacterData`, whose
/// offsets are UTF-16 code units.
pub fn is_data_node(kind: &NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::Text(_) | NodeKind::Comment(_) | NodeKind::ProcessingInstruction { .. }
    )
}

/// True when `kind` can be a boundary point's container: the data kinds plus
/// `Element`, `Document`, and `DocumentFragment`. `DocumentType` is the one
/// excluded kind (the spec's "node" definition).
pub fn is_boundary_container(kind: &NodeKind) -> bool {
    is_data_node(kind)
        || matches!(
            kind,
            NodeKind::Element(_) | NodeKind::Document | NodeKind::DocumentFragment
        )
}

/// The node's length in its own offset domain: UTF-16 code units for a data
/// node, the raw child count for a container, and `0` for a
/// [`NodeKind::DocumentType`] (which cannot be a boundary container at all,
/// so its length is never a valid bound and `0` keeps the arithmetic total).
pub fn node_length(doc: &Document, node: NodeId) -> u32 {
    match doc.kind(node) {
        NodeKind::Text(t) => utf16_len(t),
        NodeKind::Comment(t) => utf16_len(t),
        NodeKind::ProcessingInstruction { data, .. } => utf16_len(data),
        NodeKind::Element(_) | NodeKind::Document | NodeKind::DocumentFragment => {
            raw_child_count(doc, node)
        }
        NodeKind::DocumentType(_) => 0,
    }
}

/// The node's *raw* child count: the real child list, including the
/// `<template>`-to-contents fragment that [`Document::children`] hides. See
/// the module docs for why the spec's list wins here.
pub fn raw_child_count(doc: &Document, node: NodeId) -> u32 {
    let mut count = 0u32;
    let mut cursor = doc.node(node).first_child;
    while let Some(c) = cursor {
        count += 1;
        cursor = doc.node(c).next_sibling;
    }
    count
}

/// The raw child at index `idx` (`None` when out of range). O(idx), matching
/// the spec's `container.childNodes[idx]`; the linked list has no index.
fn raw_child_at(doc: &Document, node: NodeId, idx: u32) -> Option<NodeId> {
    let mut cursor = doc.node(node).first_child;
    let mut i = 0u32;
    while let Some(c) = cursor {
        if i == idx {
            return Some(c);
        }
        i += 1;
        cursor = doc.node(c).next_sibling;
    }
    None
}

/// The raw index of `child` within `parent`'s child list (`None` when it is
/// not a child).
fn raw_child_index(doc: &Document, parent: NodeId, child: NodeId) -> Option<u32> {
    let mut cursor = doc.node(parent).first_child;
    let mut i = 0u32;
    while let Some(c) = cursor {
        if c == child {
            return Some(i);
        }
        i += 1;
        cursor = doc.node(c).next_sibling;
    }
    None
}

/// The data payload of a data node (`""` for any other kind, which keeps the
/// helper total for the fail-closed paths).
fn data_of(doc: &Document, node: NodeId) -> &str {
    match doc.kind(node) {
        NodeKind::Text(t) => t,
        NodeKind::Comment(t) => t,
        NodeKind::ProcessingInstruction { data, .. } => data,
        _ => "",
    }
}

// ---------------------------------------------------------------------------
// Document position
// ---------------------------------------------------------------------------

/// Compare two boundary points of the same document in tree order.
///
/// Implements the spec's "position of a boundary point relative to another":
/// a node is before its descendants, an ancestor boundary at a child index at
/// or before `a`'s path is before `a`, and two ancestors compare by child
/// index at the first divergence (the higher index is *after*).
///
/// Panics never: a detached or foreign node falls out of the ancestor walk as
/// "not a common ancestor", which yields [`Ordering::Less`] only when the two
/// containers are literally equal (see the code — the walk is total and the
/// last resort is [`Ordering::Greater`], matching "no common ancestor" being
/// impossible for two nodes of one document whose roots agree).
pub fn compare_boundary_points(doc: &Document, a: RangeBoundary, b: RangeBoundary) -> Ordering {
    if a.container == b.container {
        return a.offset.cmp(&b.offset);
    }
    // Ancestor of `a`, if `b`'s container is one: then `a` is after `b` when
    // `a.offset` is at or past the index of the child of `b` on `a`'s path.
    let mut candidate = a.container;
    while let Some(parent) = doc.parent(candidate) {
        if parent == b.container {
            let idx = raw_child_index(doc, parent, candidate).unwrap_or(0);
            return if idx >= b.offset {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        candidate = parent;
    }
    // Same the other way round: `a` precedes `b`.
    let mut candidate = b.container;
    while let Some(parent) = doc.parent(candidate) {
        if parent == a.container {
            let idx = raw_child_index(doc, parent, candidate).unwrap_or(0);
            return if idx >= a.offset {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        candidate = parent;
    }
    // Neither contains the other: walk both chains to the root and compare at
    // the first divergence.
    let a_chain = ancestor_chain(doc, a.container);
    let b_chain = ancestor_chain(doc, b.container);
    let mut i = 0;
    while i < a_chain.len() && i < b_chain.len() {
        if a_chain[i] != b_chain[i] {
            // Different roots entirely (detached subtrees): no common
            // ancestor. Fall back to a stable, arbitrary-but-total order so
            // the comparator never lies about being a total order; the spec
            // has no answer here either (it is unreachable for connected
            // nodes).
            return a_chain[i].index().cmp(&b_chain[i].index());
        }
        i += 1;
    }
    // Chains agree up to the shorter one; the node whose chain ended first is
    // an ancestor of the other's remaining nodes, handled above, so reaching
    // here means both chains are identical, i.e. the same node — impossible
    // after the equality fast path.
    Ordering::Equal
}

/// The ancestor chain including the node itself, root last.
fn ancestor_chain(doc: &Document, node: NodeId) -> Vec<NodeId> {
    let mut chain = vec![node];
    let mut cursor = node;
    while let Some(p) = doc.parent(cursor) {
        chain.push(p);
        cursor = p;
    }
    chain
}

/// Validate a boundary point: the container must be a boundary container and
/// the offset at most its length.
fn check_boundary(doc: &Document, boundary: RangeBoundary) -> Result<(), RangeError> {
    if !doc.owns(boundary.container) {
        return Err(RangeError::WrongDocumentError);
    }
    if !is_boundary_container(doc.kind(boundary.container)) {
        return Err(RangeError::InvalidNodeTypeError);
    }
    if boundary.offset > node_length(doc, boundary.container) {
        return Err(RangeError::IndexSizeError);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DomRange
// ---------------------------------------------------------------------------

/// A DOM `Range`: two boundary points into one [`Document`], start at or
/// before end, plus the content algorithms over that span.
///
/// # Which document?
///
/// The range's document is the one its boundaries live in; there is no stored
/// back-reference (a range is a plain value and stays `Copy`-free but cheap).
/// Instead every method takes `&mut Document` and the range's own boundary
/// ids carry their owner's tag, so a range used with the wrong document fails
/// closed: [`DomRange::validate`] reports
/// [`RangeError::WrongDocumentError`], and the algorithms that call it first
/// return the same. Use [`DomRange::new`] to mint a collapsed range at a
/// document's root (the DOM `new Range()` / `document.createRange()`
/// default).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomRange {
    start: RangeBoundary,
    end: RangeBoundary,
}

impl DomRange {
    /// A collapsed range at `(doc.root(), 0)`, matching `new Range()`.
    pub fn new(doc: &Document) -> Self {
        let root = doc.root();
        DomRange {
            start: RangeBoundary::new(root, 0),
            end: RangeBoundary::new(root, 0),
        }
    }

    /// Re-check that both boundaries are valid *now*. A range built by the
    /// setters is always coherent; a range whose document mutated under it
    /// may not be (its containers can have shrunk under it — the spec's
    /// live-range fixups, unwired here — so an offset can now be past the
    /// end). Bindings call this before reading boundary points.
    pub fn validate(&self, doc: &Document) -> Result<(), RangeError> {
        check_boundary(doc, self.start)?;
        check_boundary(doc, self.end)?;
        if compare_boundary_points(doc, self.start, self.end) == Ordering::Greater {
            // The setters maintain start <= end; only a shrunk container can
            // invert them.
            return Err(RangeError::IndexSizeError);
        }
        Ok(())
    }

    /// The start boundary point.
    pub fn start(&self) -> RangeBoundary {
        self.start
    }

    /// The end boundary point.
    pub fn end(&self) -> RangeBoundary {
        self.end
    }

    /// True when start and end are the same boundary point.
    pub fn is_collapsed(&self) -> bool {
        self.start == self.end
    }
}

// ---------------------------------------------------------------------------
// Boundary validation helpers
// ---------------------------------------------------------------------------

/// The root of `node`'s tree: the topmost node reachable through parent links.
/// A detached node is its own root. Foreign ids yield themselves.
fn root_of(doc: &Document, node: NodeId) -> NodeId {
    let mut cursor = node;
    while let Some(p) = doc.parent(cursor) {
        cursor = p;
    }
    cursor
}

/// The deepest node that is an inclusive ancestor of both `a` and `b`.
///
/// Totality: for two nodes with different roots (a detached subtree against
/// the document tree) no common ancestor exists and the top of `a`'s chain is
/// returned; the range algorithms never reach that state because a range's
/// boundaries always share a root (the setters check), so this is a
/// fail-closed backstop rather than a live case.
fn common_ancestor(doc: &Document, a: NodeId, b: NodeId) -> NodeId {
    let mut cursor = a;
    loop {
        if doc.is_ancestor_or_self(cursor, b) {
            return cursor;
        }
        match doc.parent(cursor) {
            Some(p) => cursor = p,
            None => return cursor,
        }
    }
}

/// Validate inserting `node` as a child of `parent` before [`DomRange::insert_node`]
/// touches the tree: the hierarchy rules [`Document::insert_before`] enforces,
/// but reported as the spec's [`RangeError::HierarchyRequestError`] instead of
/// silently doing nothing.
///
/// This is a pre-flight check only — the insertion itself still goes through
/// [`Document::insert_before`], which re-validates.
fn check_insert_target(doc: &Document, parent: NodeId, node: NodeId) -> Result<(), RangeError> {
    if !doc.owns(node) || !doc.owns(parent) {
        return Err(RangeError::WrongDocumentError);
    }
    // A [`NodeKind::Document`] child, a foreign id, or (via `is_shadow_root`
    // below) a live shadow tree cannot be spliced in.
    if doc.is_shadow_root(node) {
        return Err(RangeError::HierarchyRequestError);
    }
    let Some(expanded) = doc.expand_insert_child(node) else {
        return Err(RangeError::HierarchyRequestError);
    };
    if !doc.can_have_children(parent) {
        return Err(RangeError::HierarchyRequestError);
    }
    if doc.is_ancestor_or_self(node, parent) {
        return Err(RangeError::HierarchyRequestError);
    }
    if !doc.document_insert_valid(parent, expanded.as_slice(), None, None) {
        return Err(RangeError::HierarchyRequestError);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Boundary setters and selection
// ---------------------------------------------------------------------------

impl DomRange {
    /// Shared body of [`DomRange::set_start`] / [`DomRange::set_end`]: the
    /// spec's "set the start or end of a range" validation.
    fn check_settable(&self, doc: &Document, node: NodeId, offset: u32) -> Result<(), RangeError> {
        if !doc.owns(node) {
            return Err(RangeError::WrongDocumentError);
        }
        // Spec step 1: a doctype is not a "node" for boundary purposes.
        if matches!(doc.kind(node), NodeKind::DocumentType(_)) {
            return Err(RangeError::InvalidNodeTypeError);
        }
        if offset > node_length(doc, node) {
            return Err(RangeError::IndexSizeError);
        }
        if root_of(doc, node) != root_of(doc, self.start.container) {
            return Err(RangeError::WrongDocumentError);
        }
        Ok(())
    }

    /// Set the start boundary point (DOM `setStart`).
    ///
    /// Throws [`RangeError::InvalidNodeTypeError`] for a doctype,
    /// [`RangeError::IndexSizeError`] for an offset past the node's length,
    /// and [`RangeError::WrongDocumentError`] when `node` is not in the
    /// range's tree. Moving the start past the end drags the end along (the
    /// range stays non-inverted), matching the spec.
    pub fn set_start(
        &mut self,
        doc: &Document,
        node: NodeId,
        offset: u32,
    ) -> Result<(), RangeError> {
        self.check_settable(doc, node, offset)?;
        let point = RangeBoundary::new(node, offset);
        if compare_boundary_points(doc, point, self.end) == Ordering::Greater {
            self.end = point;
        }
        self.start = point;
        Ok(())
    }

    /// Set the end boundary point (DOM `setEnd`). Same validation as
    /// [`DomRange::set_start`]; moving the end before the start drags the
    /// start along.
    pub fn set_end(&mut self, doc: &Document, node: NodeId, offset: u32) -> Result<(), RangeError> {
        self.check_settable(doc, node, offset)?;
        let point = RangeBoundary::new(node, offset);
        if compare_boundary_points(doc, point, self.start) == Ordering::Less {
            self.start = point;
        }
        self.end = point;
        Ok(())
    }

    /// Set both boundaries (the internal primitive the `selectNode` family and
    /// [`DomRange::surround_contents`] use). Does no validation: callers have
    /// already checked the nodes and offsets.
    fn set_range(&mut self, start: RangeBoundary, end: RangeBoundary) {
        self.start = start;
        self.end = end;
    }

    /// Set the start to just before `node` (DOM `setStartBefore`).
    ///
    /// [`RangeError::InvalidNodeTypeError`] when `node` has no parent (the
    /// spec's rule: there is no "before" without a parent to index into).
    pub fn set_start_before(&mut self, doc: &Document, node: NodeId) -> Result<(), RangeError> {
        let parent = doc.parent(node).ok_or(RangeError::InvalidNodeTypeError)?;
        let index = raw_child_index(doc, parent, node).unwrap_or(0);
        self.set_start(doc, parent, index)
    }

    /// Set the start to just after `node` (DOM `setStartAfter`).
    pub fn set_start_after(&mut self, doc: &Document, node: NodeId) -> Result<(), RangeError> {
        let parent = doc.parent(node).ok_or(RangeError::InvalidNodeTypeError)?;
        let index = raw_child_index(doc, parent, node).unwrap_or(0);
        self.set_start(doc, parent, index + 1)
    }

    /// Set the end to just before `node` (DOM `setEndBefore`).
    pub fn set_end_before(&mut self, doc: &Document, node: NodeId) -> Result<(), RangeError> {
        let parent = doc.parent(node).ok_or(RangeError::InvalidNodeTypeError)?;
        let index = raw_child_index(doc, parent, node).unwrap_or(0);
        self.set_end(doc, parent, index)
    }

    /// Set the end to just after `node` (DOM `setEndAfter`).
    pub fn set_end_after(&mut self, doc: &Document, node: NodeId) -> Result<(), RangeError> {
        let parent = doc.parent(node).ok_or(RangeError::InvalidNodeTypeError)?;
        let index = raw_child_index(doc, parent, node).unwrap_or(0);
        self.set_end(doc, parent, index + 1)
    }

    /// Collapse to the start (`to_start`) or the end (DOM `collapse`).
    pub fn collapse(&mut self, to_start: bool) {
        if to_start {
            self.end = self.start;
        } else {
            self.start = self.end;
        }
    }

    /// Collapse to the start boundary (DOM `collapse(true)`).
    pub fn collapse_to_start(&mut self) {
        self.collapse(true);
    }

    /// Collapse to the end boundary (DOM `collapse(false)`).
    pub fn collapse_to_end(&mut self) {
        self.collapse(false);
    }

    /// Span exactly `node` (DOM `selectNode`): start just before it, end just
    /// after it.
    ///
    /// [`RangeError::InvalidNodeTypeError`] when `node` has no parent.
    /// A node outside the range's tree is [`RangeError::WrongDocumentError`]
    /// (the spec's `selectNode` does not re-check the root, but admitting a
    /// foreign node would leave the range incoherent, so this fails closed the
    /// same way the setters do).
    pub fn select_node(&mut self, doc: &Document, node: NodeId) -> Result<(), RangeError> {
        if !doc.owns(node) {
            return Err(RangeError::WrongDocumentError);
        }
        let parent = doc.parent(node).ok_or(RangeError::InvalidNodeTypeError)?;
        if root_of(doc, node) != root_of(doc, self.start.container) {
            return Err(RangeError::WrongDocumentError);
        }
        let index = raw_child_index(doc, parent, node).unwrap_or(0);
        self.set_range(
            RangeBoundary::new(parent, index),
            RangeBoundary::new(parent, index + 1),
        );
        Ok(())
    }

    /// Span everything inside `node` (DOM `selectNodeContents`).
    ///
    /// [`RangeError::InvalidNodeTypeError`] for a doctype (it has no contents
    /// to select); [`RangeError::WrongDocumentError`] when `node` is not in
    /// the range's tree.
    pub fn select_node_contents(&mut self, doc: &Document, node: NodeId) -> Result<(), RangeError> {
        if !doc.owns(node) {
            return Err(RangeError::WrongDocumentError);
        }
        if matches!(doc.kind(node), NodeKind::DocumentType(_)) {
            return Err(RangeError::InvalidNodeTypeError);
        }
        if root_of(doc, node) != root_of(doc, self.start.container) {
            return Err(RangeError::WrongDocumentError);
        }
        let len = node_length(doc, node);
        self.set_range(RangeBoundary::new(node, 0), RangeBoundary::new(node, len));
        Ok(())
    }

    /// A copy of this range (DOM `cloneRange`).
    pub fn clone_range(&self) -> DomRange {
        self.clone()
    }

    /// A no-op kept for API parity: DOM `detach` used to release a range's
    /// document reference and has been a no-op for years.
    pub fn detach(&self) {}
}

// ---------------------------------------------------------------------------
// Point predicates and stringification
// ---------------------------------------------------------------------------

impl DomRange {
    /// The deepest node that contains both boundaries (DOM
    /// `commonAncestorContainer`). For a collapsed range it is the boundary's
    /// container; for two boundaries in one data node, that node.
    pub fn common_ancestor_container(&self, doc: &Document) -> NodeId {
        common_ancestor(doc, self.start.container, self.end.container)
    }

    /// Compare a boundary of this range with a boundary of `other` (DOM
    /// `compareBoundaryPoints`).
    ///
    /// Returns the spec's `-1`/`0`/`1` as an [`Ordering`]: [`Ordering::Less`]
    /// means *this range's* point is before the other's. The pairing is the
    /// spec's:
    ///
    /// | `how` | this point | other point |
    /// |---|---|---|
    /// | `START_TO_START` | this start | `other` start |
    /// | `START_TO_END` | this start | `other` end |
    /// | `END_TO_END` | this end | `other` end |
    /// | `END_TO_START` | this end | `other` start |
    ///
    /// [`RangeError::WrongDocumentError`] when `other` is not in this range's
    /// tree (the spec's step 1).
    pub fn compare_boundary_points(
        &self,
        doc: &Document,
        how: CompareHow,
        other: &DomRange,
    ) -> Result<Ordering, RangeError> {
        if !doc.owns(other.start.container) || !doc.owns(other.end.container) {
            return Err(RangeError::WrongDocumentError);
        }
        if root_of(doc, other.start.container) != root_of(doc, self.start.container) {
            return Err(RangeError::WrongDocumentError);
        }
        // `CompareHow` is a newtype over the wire code, so its field's full
        // range has to be matched even though `from_code` only ever admits
        // 0..=3; anything else is a programmer error and fails closed.
        Ok(match how.code() {
            0 => (self.start, other.start),
            1 => (self.start, other.end),
            2 => (self.end, other.end),
            3 => (self.end, other.start),
            _ => return Err(RangeError::InvalidStateError),
        })
        .map(|(mine, theirs)| compare_boundary_points(doc, mine, theirs))
    }

    /// Compare `(node, offset)` against this range (DOM `comparePoint`):
    /// [`Ordering::Less`] before the start, [`Ordering::Greater`] after the
    /// end, [`Ordering::Equal`] inside.
    ///
    /// [`RangeError::InvalidNodeTypeError`] for a doctype,
    /// [`RangeError::IndexSizeError`] for an offset past the node's length,
    /// [`RangeError::WrongDocumentError`] for a node outside the range's tree.
    pub fn compare_point(
        &self,
        doc: &Document,
        node: NodeId,
        offset: u32,
    ) -> Result<Ordering, RangeError> {
        if !doc.owns(node) {
            return Err(RangeError::WrongDocumentError);
        }
        if matches!(doc.kind(node), NodeKind::DocumentType(_)) {
            return Err(RangeError::InvalidNodeTypeError);
        }
        if offset > node_length(doc, node) {
            return Err(RangeError::IndexSizeError);
        }
        if root_of(doc, node) != root_of(doc, self.start.container) {
            return Err(RangeError::WrongDocumentError);
        }
        let point = RangeBoundary::new(node, offset);
        if compare_boundary_points(doc, point, self.start) == Ordering::Less {
            return Ok(Ordering::Less);
        }
        if compare_boundary_points(doc, point, self.end) == Ordering::Greater {
            return Ok(Ordering::Greater);
        }
        Ok(Ordering::Equal)
    }

    /// True when `(node, offset)` lies inside this range (DOM
    /// `isPointInRange`), both ends inclusive.
    ///
    /// Unlike [`DomRange::compare_point`] this never reports an error — the
    /// spec's `isPointInRange` returns `false` for every invalid argument
    /// (doctype, offset past the length, foreign root), which is exactly
    /// `compare_point(..) == Ok(Equal)`.
    pub fn is_point_in_range(&self, doc: &Document, node: NodeId, offset: u32) -> bool {
        matches!(self.compare_point(doc, node, offset), Ok(Ordering::Equal))
    }

    /// True when `node` overlaps this range (DOM `intersectsNode`).
    ///
    /// The node's own span is the pair of boundary points immediately before
    /// and after it, `(parent, index)`..`(parent, index + 1)`. It intersects
    /// `[start, end]` when that span strictly overlaps the range: the node
    /// starts before the range ends and ends after it starts. Both
    /// comparisons are strict, so a caret sitting exactly on either edge —
    /// `(parent, index)` before the node, `(parent, index + 1)` after it —
    /// does *not* intersect it, since an insertion point belongs to the node
    /// that follows it. A collapsed range therefore intersects only the
    /// container it points into (and the root).
    ///
    /// `false` for a foreign root, for a parentless node that is not the
    /// range's root, and for any node outside the range's tree.
    pub fn intersects_node(&self, doc: &Document, node: NodeId) -> bool {
        if !doc.owns(node) {
            return false;
        }
        let root = root_of(doc, node);
        if root != root_of(doc, self.start.container) {
            return false;
        }
        // The root intersects any range in its own tree: it has no parent to
        // index against, and its span is the whole tree.
        if node == root {
            return true;
        }
        let Some(parent) = doc.parent(node) else {
            return false;
        };
        let index = raw_child_index(doc, parent, node).unwrap_or(0);
        // Both tests are strict, per the spec: "if (parent, offset) is
        // before end and (parent, offset + 1) is after start". A caret
        // sitting exactly on either edge does not overlap the node.
        let node_start = RangeBoundary::new(parent, index);
        if compare_boundary_points(doc, node_start, self.end) != Ordering::Less {
            return false;
        }
        // The node ends at or before the range starts.
        let node_end = RangeBoundary::new(parent, index + 1);
        if compare_boundary_points(doc, node_end, self.start) != Ordering::Greater {
            return false;
        }
        true
    }

    /// The range's text content (DOM `Range.toString`): the concatenation of
    /// every [`NodeKind::Text`] node's data slice in tree order. Comments and
    /// processing instructions contribute nothing, matching the spec's
    /// `toString` (deliberately a *narrower* node set than
    /// [`DomRange::clone_contents`] copies).
    ///
    /// Returns `""` when the range does not validate against `doc` (fail
    /// closed; the spec has no throw here).
    pub fn to_string(&self, doc: &Document) -> String {
        if self.validate(doc).is_err() {
            return String::new();
        }
        // `CaptureMode::Text` cannot hit the doctype rejection, so the only
        // possible error is unreachable and `""` is the honest fallback.
        let Ok(span) = capture_span(doc, self.start, self.end, CaptureMode::Text, false, false)
        else {
            return String::new();
        };
        let mut out = String::with_capacity(span.text_len());
        for slice in &span.slices {
            out.push_str(&slice.text);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Span capture: the one walk behind toString, clone, extract, and delete
// ---------------------------------------------------------------------------

/// Which data kinds a capture records: only [`NodeKind::Text`] payloads
/// (`toString`), or every data kind (the content algorithms, which also copy
/// comments and processing instructions into the fragment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureMode {
    /// Text nodes only.
    Text,
    /// Text, comment, and processing-instruction nodes.
    Data,
}

/// What happens to a captured data node when the span is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edit {
    /// The node lies inside a node that is moved or removed wholesale, so the
    /// span says nothing about its own payload.
    Whole,
    /// Keep the first `n` UTF-16 units (the start container).
    KeepHead(u32),
    /// Keep from UTF-16 unit `n` on (the end container).
    KeepTail(u32),
    /// Keep both ends, dropping `[head_to, tail_from)`: start and end are both
    /// in this one node.
    KeepEnds { head_to: u32, tail_from: u32 },
}

/// One captured data-node slice: the source node (whose *kind* decides what the
/// copy becomes), the captured unit range's payload, and the trim it needs.
#[derive(Clone, Debug)]
struct DataSlice {
    source: NodeId,
    text: String,
    edit: Edit,
}

/// One step of the fragment description, in the exact order it must run.
///
/// `depth` is the fragment nesting level the content lands in: `0` is the
/// fragment itself, `1` its children, and so on. Carrying the depth explicitly
/// keeps the list purely declarative — [`apply_span`] rebuilds the level chain
/// from it without replaying the walk's stack.
#[derive(Clone, Copy, Debug)]
enum Append {
    /// A structural shell for an ancestor the span cut through:
    /// `append_child(level depth, clone_node(src, false))`. It *creates* level
    /// `depth + 1` (a later append with one higher depth lands inside it).
    Shell { depth: u16, src: NodeId },
    /// Fully contained content in clone mode:
    /// `append_child(level depth, clone_node(src, true))`.
    DeepClone { depth: u16, src: NodeId },
    /// Fully contained content in extract mode: `append_child(level depth, src)`
    /// — the real node, moved out of the tree.
    Move { depth: u16, src: NodeId },
    /// A fresh copy of data slice `idx` (its own node kind, its own text).
    Slice { depth: u16, idx: usize },
}

/// The captured span: everything needed to build the fragment *and* to remove
/// the span from the tree. Purely descriptive — the walk that fills it takes
/// `&Document`, so [`DomRange::to_string`] shares it with the content
/// algorithms.
#[derive(Clone, Debug, Default)]
struct Span {
    /// Data-node copies in document order (`toString` text / fragment text).
    slices: Vec<DataSlice>,
    /// Fragment appends, in the order they must happen (outermost shell first,
    /// then its content, then the next sibling).
    appends: Vec<Append>,
    /// Top-level fully contained nodes that must be removed from the tree after
    /// the fragment is built, in document order. Never an ancestor/descendant of
    /// another entry. Empty for an extraction, whose fully contained nodes are
    /// *moved* into the fragment instead.
    removals: Vec<NodeId>,
}

impl Span {
    /// A capacity hint for the captured text.
    fn text_len(&self) -> usize {
        self.slices.iter().map(|s| s.text.len()).sum()
    }
}

/// Record `node`'s payload between UTF-16 units `from` and `to` when the mode
/// includes its kind, returning the slice index (`None` when excluded).
fn push_slice(
    doc: &Document,
    node: NodeId,
    from: u32,
    to: u32,
    mode: CaptureMode,
    edit: Edit,
    span: &mut Span,
) -> Option<usize> {
    let kind = doc.kind(node);
    let wanted = match mode {
        CaptureMode::Text => matches!(kind, NodeKind::Text(_)),
        CaptureMode::Data => is_data_node(kind),
    };
    if !wanted {
        return None;
    }
    span.slices.push(DataSlice {
        source: node,
        text: utf16_slice(data_of(doc, node), from, to).to_string(),
        edit,
    });
    Some(span.slices.len() - 1)
}

/// True when `node`'s whole subtree lies strictly inside `(start, end)`: the
/// spec's containment test, `(node, 0)` after the start and `(node, length)`
/// before the end.
fn is_fully_contained(
    doc: &Document,
    node: NodeId,
    start: RangeBoundary,
    end: RangeBoundary,
) -> bool {
    if compare_boundary_points(doc, RangeBoundary::new(node, 0), start) != Ordering::Greater {
        return false;
    }
    compare_boundary_points(doc, RangeBoundary::new(node, node_length(doc, node)), end)
        == Ordering::Less
}

/// Record a whole subtree: every data node's full payload, plus one append for
/// the subtree root at nesting level `depth`.
fn capture_subtree(
    doc: &Document,
    root: NodeId,
    mode: CaptureMode,
    extract: bool,
    depth: u16,
    build: bool,
    span: &mut Span,
) {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if is_data_node(doc.kind(n)) {
            push_slice(doc, n, 0, node_length(doc, n), mode, Edit::Whole, span);
            continue;
        }
        let mut kid = doc.node(n).last_child;
        while let Some(k) = kid {
            stack.push(k);
            kid = doc.node(k).prev_sibling;
        }
    }
    if !build {
        // No fragment: a delete just removes the subtree.
        span.removals.push(root);
        return;
    }
    span.appends.push(if extract {
        // Moved out of the tree by the append itself, so it needs no removal.
        Append::Move { depth, src: root }
    } else {
        Append::DeepClone { depth, src: root }
    });
}

/// The chain of nodes from `ca`'s child down to `level`, outermost first (empty
/// when they are the same node).
fn ladder(doc: &Document, level: NodeId, ca: NodeId) -> Vec<NodeId> {
    let mut chain = Vec::new();
    let mut cursor = level;
    while cursor != ca {
        chain.push(cursor);
        match doc.parent(cursor) {
            Some(p) => cursor = p,
            // Not on one chain (impossible: `ca` is a common ancestor of both
            // boundary containers, so it is one of `level`'s ancestors).
            None => return Vec::new(),
        }
    }
    chain.reverse();
    chain
}

/// Describe the span `[start, end]`, filling the fragment rooted at nesting level
/// `0` when `build` is set.
///
/// One forward walk, exploiting the shape of a range: at any sibling level
/// everything between the start side and the end side is fully contained, and at
/// most one node per level — the one on the path to the end container — is
/// partially contained and must be descended into. Each ancestor on that path
/// gets a shallow "shell" clone, so the fragment mirrors the structure the span
/// cut through; that is what browsers produce, and what the spec's "let newNode
/// be a clone of node" steps amount to.
///
/// `build == false` describes without building (a delete). `extract == true`
/// *moves* fully contained subtrees into the fragment instead of cloning them.
fn capture_span(
    doc: &Document,
    start: RangeBoundary,
    end: RangeBoundary,
    mode: CaptureMode,
    build: bool,
    extract: bool,
) -> Result<Span, RangeError> {
    let mut span = Span::default();
    if start == end {
        // A collapsed range holds nothing.
        return Ok(span);
    }
    let start_is_data = is_data_node(doc.kind(start.container));
    if start_is_data {
        if end.container == start.container {
            // Both ends in one data node: the span is its middle, and both ends
            // survive as the node's new head and tail.
            let idx = push_slice(
                doc,
                start.container,
                start.offset,
                end.offset,
                mode,
                Edit::KeepEnds {
                    head_to: start.offset,
                    tail_from: end.offset,
                },
                &mut span,
            );
            if let (true, Some(idx)) = (build, idx) {
                span.appends.push(Append::Slice { depth: 0, idx });
            }
            return Ok(span);
        }
        let idx = push_slice(
            doc,
            start.container,
            start.offset,
            node_length(doc, start.container),
            mode,
            Edit::KeepHead(start.offset),
            &mut span,
        );
        if let (true, Some(idx)) = (build, idx) {
            span.appends.push(Append::Slice { depth: 0, idx });
        }
    }
    // A start container with no parent is a detached subtree root: nothing
    // follows it to walk. (The range is still coherent; it just spans no
    // subtree.)
    let Some(start_parent) = doc.parent(start.container) else {
        return Ok(span);
    };
    let ca = common_ancestor(doc, start.container, end.container);
    // The level whose children are scanned first, and the first child to look
    // at: the start container's own children from the start offset, or — for a
    // data start — that data node's following siblings.
    let (mut level, mut first) = if start_is_data {
        (start_parent, doc.node(start.container).next_sibling)
    } else {
        (
            start.container,
            raw_child_at(doc, start.container, start.offset),
        )
    };
    // Nesting level the next append lands in, and whether each open level
    // emitted a shell (a transparent `<template>`-contents fragment does not, so
    // its children land one level up and leaving it must not decrement).
    let mut depth = 0u16;
    let mut open: Vec<bool> = Vec::new();
    // Shell ladder: every node strictly below the common ancestor and at or
    // above the first scanned level gets a shell, so the fragment mirrors the
    // structure the span cut through.
    for node in ladder(doc, level, ca) {
        if matches!(doc.kind(node), NodeKind::DocumentFragment) {
            open.push(false);
            continue;
        }
        if build {
            span.appends.push(Append::Shell { depth, src: node });
        }
        depth = depth.saturating_add(1);
        open.push(true);
    }
    loop {
        let mut cursor = first;
        let mut descend_into = None;
        while let Some(c) = cursor {
            // At or after the end boundary: nothing here or after it is in the
            // span.
            if compare_boundary_points(doc, RangeBoundary::new(c, 0), end) != Ordering::Less {
                break;
            }
            if is_fully_contained(doc, c, start, end) {
                if matches!(doc.kind(c), NodeKind::DocumentType(_)) {
                    // The spec's throw for this family: a doctype cannot be part
                    // of a cloned or extracted subtree.
                    return Err(RangeError::HierarchyRequestError);
                }
                capture_subtree(doc, c, mode, extract, depth, build, &mut span);
                cursor = doc.node(c).next_sibling;
                continue;
            }
            // Only the node on the path to the end container can straddle the
            // end boundary, and a data node does so only by *being* the end
            // container, whose prefix belongs to the span.
            if is_data_node(doc.kind(c)) {
                let idx = push_slice(
                    doc,
                    c,
                    0,
                    end.offset,
                    mode,
                    Edit::KeepTail(end.offset),
                    &mut span,
                );
                if let (true, Some(idx)) = (build, idx) {
                    span.appends.push(Append::Slice { depth, idx });
                }
                return Ok(span);
            }
            descend_into = Some(c);
            break;
        }
        match descend_into {
            // The end boundary is inside `c`: scan its children from the top,
            // opening a shell for it exactly like a ladder rung.
            Some(c) => {
                if matches!(doc.kind(c), NodeKind::DocumentFragment) {
                    open.push(false);
                } else {
                    if build {
                        span.appends.push(Append::Shell { depth, src: c });
                    }
                    depth = depth.saturating_add(1);
                    open.push(true);
                }
                level = c;
                first = doc.node(c).first_child;
            }
            // Nothing left at this level: move up one, resuming after the node we
            // came from. Past the common ancestor everything is out of span.
            None => {
                if level == ca {
                    return Ok(span);
                }
                let Some(p) = doc.parent(level) else {
                    return Ok(span);
                };
                if open.pop().unwrap_or(false) {
                    depth = depth.saturating_sub(1);
                }
                first = doc.node(level).next_sibling;
                level = p;
            }
        }
    }
}

/// Execute a span: fragment appends, then removals, then the two boundary trims.
///
/// Trims run last because the partial data nodes are never *moved* (only
/// shortened), so their source payloads are intact when the trims run, and a
/// trimmed node that also appears in the fragment was copied earlier.
///
/// `edit_source` is false for [`DomRange::clone_contents`], which must copy the
/// span without touching the tree: its `Span` still carries the `Keep*` edits
/// (one code path describes every case), and this flag is what keeps them from
/// being applied to a tree the caller expects to be unmodified.
fn apply_span(doc: &mut Document, fragment: Option<NodeId>, span: &Span, edit_source: bool) {
    // One node per nesting level, resolved as the appends run: a level exists
    // only once its `Shell` append has executed.
    let mut levels: Vec<NodeId> = Vec::with_capacity(4);
    for append in &span.appends {
        let (depth, node, opens_level) = match *append {
            Append::Shell { depth, src } => (depth, doc.clone_node(src, false), true),
            Append::DeepClone { depth, src } => (depth, doc.clone_node(src, true), false),
            // The node is moved out of the tree by the append itself.
            Append::Move { depth, src } => (depth, src, false),
            Append::Slice { depth, idx } => {
                let Some(slice) = span.slices.get(idx) else {
                    continue;
                };
                // Cloning the source shallowly copies Text vs Comment vs
                // ProcessingInstruction for free (there is no public
                // processing-instruction constructor); the payload is then
                // overwritten with the partial slice.
                let node = doc.clone_node(slice.source, false);
                doc.set_text_content(node, &slice.text);
                (depth, node, false)
            }
        };
        let depth = depth as usize;
        levels.truncate(depth);
        // `levels[d]` is the node created at nesting level `d`, so level `d`'s
        // content lands in `levels[d - 1]`. Level 0 has no such node: its
        // container is the fragment itself.
        let target = if depth == 0 {
            fragment
        } else {
            levels.get(depth - 1).copied()
        };
        let Some(target) = target else {
            // Depth 0 with no fragment (a delete builds nothing), or a level
            // whose chain never opened: nothing to append into, so the whole
            // subtree is skipped.
            continue;
        };
        doc.append_child(target, node);
        if opens_level {
            levels.push(node);
        }
    }
    if !edit_source {
        return;
    }
    for &node in &span.removals {
        doc.remove(node);
    }
    // Trim the partially contained data nodes in place. A node emptied by a trim
    // stays in the tree: the spec does not merge text nodes. `KeepEnds` joins the
    // surviving head and tail, which is what "keep both ends" means for a node
    // the span passed straight through.
    for slice in &span.slices {
        let (Edit::KeepHead(..) | Edit::KeepTail(..) | Edit::KeepEnds { .. }) = slice.edit else {
            // Inside a subtree that was moved or removed wholesale.
            continue;
        };
        let source = slice.source;
        let edit = slice.edit;
        // Read the payload first: `set_text_content` needs `&mut doc` while the
        // slice's borrow of `span` (not `doc`) is still live.
        let current = data_of(doc, source).to_string();
        let len = utf16_len(&current);
        let kept = match edit {
            // Handled by the `let-else` above.
            Edit::Whole => continue,
            Edit::KeepHead(n) => utf16_slice(&current, 0, n).to_string(),
            Edit::KeepTail(n) => utf16_slice(&current, n, len).to_string(),
            Edit::KeepEnds { head_to, tail_from } => {
                let head = utf16_slice(&current, 0, head_to);
                let tail = utf16_slice(&current, tail_from, len);
                let mut joined = String::with_capacity(head.len() + tail.len());
                joined.push_str(head);
                joined.push_str(tail);
                joined
            }
        };
        doc.set_text_content(source, &kept);
    }
}

// ---------------------------------------------------------------------------
// Content algorithms
// ---------------------------------------------------------------------------

impl DomRange {
    /// Copy the span into a fresh [`NodeKind::DocumentFragment`] and return it
    /// (DOM `cloneContents`): the source tree is untouched.
    ///
    /// The fragment mirrors the structure the span cut through — ancestors on
    /// the boundary path become shallow clones holding the copied content —
    /// and data nodes outside those ancestors are deep-cloned whole.
    /// [`RangeError::HierarchyRequestError`] when the span fully contains a
    /// doctype (the one throw the spec allows here).
    pub fn clone_contents(&self, doc: &mut Document) -> Result<NodeId, RangeError> {
        self.validate(doc)?;
        let fragment = doc.create_document_fragment();
        let span = capture_span(doc, self.start, self.end, CaptureMode::Data, true, false)?;
        // A clone must leave the source tree untouched.
        apply_span(doc, Some(fragment), &span, false);
        Ok(fragment)
    }

    /// Move the span's content into a fresh
    /// [`NodeKind::DocumentFragment`] and return it (DOM `extractContents`).
    ///
    /// The source tree is left with the span removed and both boundary data
    /// nodes trimmed; the range then collapses to
    /// `(start.container, min(start.offset, new length))` — see the module docs
    /// for how that compares to the spec's "collapse to the first non-empty
    /// boundary" rule.
    pub fn extract_contents(&mut self, doc: &mut Document) -> Result<NodeId, RangeError> {
        self.validate(doc)?;
        let fragment = doc.create_document_fragment();
        let span = capture_span(doc, self.start, self.end, CaptureMode::Data, true, true)?;
        apply_span(doc, Some(fragment), &span, true);
        self.collapse_after_removal(doc);
        Ok(fragment)
    }

    /// Remove the span's content from the tree (DOM `deleteContents`); the
    /// range then collapses like [`DomRange::extract_contents`].
    ///
    /// Cheaper than extracting: no fragment is built and nothing is cloned, so
    /// the span's nodes are simply detached.
    pub fn delete_contents(&mut self, doc: &mut Document) -> Result<(), RangeError> {
        self.validate(doc)?;
        let span = capture_span(doc, self.start, self.end, CaptureMode::Data, false, false)?;
        apply_span(doc, None, &span, true);
        self.collapse_after_removal(doc);
        Ok(())
    }

    /// Collapse to `(start.container, min(start.offset, new length))` after a
    /// removal. An emptied start container stays the boundary (the spec would
    /// hunt up the ancestor chain for a non-empty point); see the module docs.
    fn collapse_after_removal(&mut self, doc: &Document) {
        let container = self.start.container;
        let len = node_length(doc, container);
        let offset = self.start.offset.min(len);
        self.start = RangeBoundary::new(container, offset);
        self.end = self.start;
    }

    /// Insert `node` at the start boundary (DOM `insertNode`).
    ///
    /// Two shapes, per the spec:
    ///
    /// - **A data start container**: split its payload at `start.offset` — the
    ///   head stays in the existing node, the tail moves to a new sibling — and
    ///   insert `node` between them. The range's start does *not* move (a
    ///   documented divergence from the spec's "set start to after the split
    ///   node": this DOM has no `splitText` primitive to report, and keeping
    ///   the boundary at `(text, offset)` leaves it exactly on the seam, which
    ///   reads the same to every later algorithm here).
    /// - **A container start container**: plain insertion before the child at
    ///   `start.offset`.
    ///
    /// [`RangeError::HierarchyRequestError`] for an insertion the DOM hierarchy
    /// rules forbid, [`RangeError::InvalidNodeTypeError`] when the start is a
    /// comment or processing instruction (they cannot have children), and
    /// [`RangeError::InvalidStateError`] when `node` is an inclusive ancestor
    /// of the start container (it would land inside itself).
    pub fn insert_node(&mut self, doc: &mut Document, node: NodeId) -> Result<(), RangeError> {
        self.validate(doc)?;
        let container = self.start.container;
        let offset = self.start.offset;
        let kind_is_data = is_data_node(doc.kind(container));
        let parent = if kind_is_data {
            // A comment or PI cannot be split, so it cannot take an insertion.
            if !matches!(doc.kind(container), NodeKind::Text(_)) {
                return Err(RangeError::InvalidNodeTypeError);
            }
            let parent = doc
                .parent(container)
                .ok_or(RangeError::HierarchyRequestError)?;
            // The spec's ancestor guard: `node` may not receive its own
            // insertion point.
            if doc.is_ancestor_or_self(node, parent) {
                return Err(RangeError::InvalidStateError);
            }
            parent
        } else {
            if doc.is_ancestor_or_self(node, container) {
                return Err(RangeError::InvalidStateError);
            }
            container
        };
        check_insert_target(doc, parent, node)?;
        // Split first: the references below must be the *post-split* siblings.
        let reference = if kind_is_data {
            Some(split_data_node(doc, container, offset))
        } else {
            raw_child_at(doc, container, offset)
        };
        doc.insert_before(parent, node, reference);
        Ok(())
    }

    /// Wrap the span's content in `new_parent` (DOM `surroundContents`).
    ///
    /// [`RangeError::InvalidStateError`] when the span partially contains a
    /// non-text node (the spec's rule, checked before anything is touched), and
    /// [`RangeError::HierarchyRequestError`] when `new_parent` cannot legally
    /// receive the content (a text node parent, a doctype child, a cycle).
    /// [`RangeError::InvalidNodeTypeError`] when the start container is a
    /// comment or processing instruction (they cannot be split).
    ///
    /// On success the range selects `new_parent`'s contents.
    pub fn surround_contents(
        &mut self,
        doc: &mut Document,
        new_parent: NodeId,
    ) -> Result<(), RangeError> {
        self.validate(doc)?;
        if !doc.owns(new_parent) {
            return Err(RangeError::WrongDocumentError);
        }
        if !matches!(
            doc.kind(new_parent),
            NodeKind::Element(_) | NodeKind::DocumentFragment
        ) {
            return Err(RangeError::HierarchyRequestError);
        }
        if doc.is_shadow_root(new_parent) {
            return Err(RangeError::HierarchyRequestError);
        }
        // Spec step 2: a partially contained non-text child is an error. Walk
        // the ancestors of both boundaries up to the common ancestor and reject
        // any that is not a text node.
        let ca = common_ancestor(doc, self.start.container, self.end.container);
        if partially_contains_non_text(doc, self.start.container, ca, self.start, self.end)
            || partially_contains_non_text(doc, self.end.container, ca, self.start, self.end)
        {
            return Err(RangeError::InvalidStateError);
        }
        // The reshape runs on a *collapsed copy* of the span so a failure part-way
        // through cannot leave `new_parent` half-filled: extract into it, then
        // splice it into place.
        let fragment = self.extract_contents(doc)?;
        // Children of the fragment become children of `new_parent`.
        for child in doc.children(fragment) {
            doc.append_child(new_parent, child);
        }
        let container = self.start.container;
        let offset = self.start.offset;
        let parent = if is_data_node(doc.kind(container)) {
            if !matches!(doc.kind(container), NodeKind::Text(_)) {
                return Err(RangeError::InvalidNodeTypeError);
            }
            let parent = doc
                .parent(container)
                .ok_or(RangeError::HierarchyRequestError)?;
            let reference = Some(split_data_node(doc, container, offset));
            doc.insert_before(parent, new_parent, reference);
            parent
        } else {
            if doc.is_ancestor_or_self(new_parent, container) {
                return Err(RangeError::InvalidStateError);
            }
            let reference = raw_child_at(doc, container, offset);
            doc.insert_before(container, new_parent, reference);
            container
        };
        let _ = parent;
        self.select_node_contents(doc, new_parent)
    }
}

/// True when some node between `node`'s parent (exclusive) and `ca`
/// (exclusive) is partially contained in the span and is not a text node.
///
/// That is the spec's `surroundContents` precondition: only text nodes may be
/// split open by the operation. Walking the two boundary chains to the common
/// ancestor visits exactly the nodes whose subtree the span cuts into.
fn partially_contains_non_text(
    doc: &Document,
    node: NodeId,
    ca: NodeId,
    start: RangeBoundary,
    end: RangeBoundary,
) -> bool {
    let mut cursor = node;
    while cursor != ca {
        let Some(parent) = doc.parent(cursor) else {
            return false;
        };
        // A node on the path is partially contained when it is not fully
        // contained but does overlap the span.
        let fully = is_fully_contained(doc, cursor, start, end);
        let is_text = matches!(doc.kind(cursor), NodeKind::Text(_));
        if !fully && !is_text {
            // Comments and PIs can straddle too, and the spec rejects them the
            // same way (`CharacterData` split is required).
            return true;
        }
        cursor = parent;
    }
    false
}

/// Split the text node `node` at UTF-16 unit `offset`, returning the new tail
/// sibling.
///
/// The head keeps the original node (with its identity, so any boundary
/// pointing into the prefix stays valid and needs no fixup) and the tail lands
/// immediately after it in the same parent. Both halves stay text nodes: an
/// empty head or tail is left in place rather than removed, matching the
/// spec's "insert the new node after" with no cleanup.
///
/// This is the `splitText` primitive the crate does not expose publicly; it
/// lives here because `insertNode`/`surroundContents` need it and because the
/// alternative (clone + `set_text_content` + insert) would change the head
/// node's identity, invalidating every boundary that points into it.
fn split_data_node(doc: &mut Document, node: NodeId, offset: u32) -> NodeId {
    let current = data_of(doc, node).to_string();
    let split = units_to_byte(&current, offset);
    let (head, tail) = current.split_at(split);
    let tail_node = doc.create_text_node(tail);
    let head = head.to_string();
    // Read the payload before mutating: `set_text_content` re-interns it, so it
    // needs `&mut doc` while no borrow of the old payload is live.
    doc.set_text_content(node, &head);
    if let Some(parent) = doc.parent(node) {
        let reference = doc.next_sibling(node);
        doc.insert_before(parent, tail_node, reference);
    }
    tail_node
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Shared fixture builders for the test modules below.
#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;
    use crate::Document;

    /// `<div id=a>hel<b id=b>lo</b>wor<!-- c -->ld</div>` under the document
    /// node: a container with a leading text node, an element with its own
    /// text, more text, a comment, and trailing text. Returns the ids the
    /// tests address by name.
    ///
    /// Built by hand rather than parsed so every node id is directly in hand
    /// (the parser would also give the document a doctype, an `<html>` and a
    /// `<body>` in between).
    pub(crate) struct Fixture {
        pub(crate) doc: Document,
        pub(crate) root: NodeId,
        pub(crate) div: NodeId,
        pub(crate) head: NodeId,
        pub(crate) b: NodeId,
        pub(crate) b_text: NodeId,
        pub(crate) mid: NodeId,
        pub(crate) comment: NodeId,
        pub(crate) tail: NodeId,
    }

    pub(crate) fn fixture() -> Fixture {
        let mut doc = Document::new();
        let root = doc.root();
        let div = doc.create_element("div");
        doc.append_child(root, div);
        let head = doc.create_text_node("hel");
        doc.append_child(div, head);
        let b = doc.create_element("b");
        doc.append_child(div, b);
        let b_text = doc.create_text_node("lo");
        doc.append_child(b, b_text);
        let mid = doc.create_text_node("wor");
        doc.append_child(div, mid);
        let comment = doc.create_comment(" c ");
        doc.append_child(div, comment);
        let tail = doc.create_text_node("ld");
        doc.append_child(div, tail);
        Fixture {
            doc,
            root,
            div,
            head,
            b,
            b_text,
            mid,
            comment,
            tail,
        }
    }

    /// A range spanning `div`'s whole child list.
    pub(crate) fn spanning_div(f: &Fixture) -> DomRange {
        let mut range = DomRange::new(&f.doc);
        range.select_node_contents(&f.doc, f.div).unwrap();
        range
    }

    /// The `id`-free child list of `node` as a compact shape string, so a test
    /// can pin structure without walking ids by hand: elements render as
    /// `<tag>`, data nodes as their payload in quotes.
    pub(crate) fn shape(doc: &Document, node: NodeId) -> String {
        let mut out = String::new();
        for child in doc.children(node) {
            match doc.kind(child) {
                NodeKind::Element(el) => {
                    out.push('<');
                    out.push_str(el.tag_name.as_str());
                    out.push('>');
                }
                NodeKind::Text(t) => {
                    out.push('"');
                    out.push_str(t);
                    out.push('"');
                }
                NodeKind::Comment(t) => {
                    out.push_str("<!--");
                    out.push_str(t);
                    out.push_str("-->");
                }
                other => out.push_str(&format!("{other:?}")),
            }
            out.push(',');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::*;
    use super::*;

    #[test]
    fn compare_how_codes_match_the_web_api() {
        // The numeric values are part of the web API, so they are pinned.
        assert_eq!(CompareHow::START_TO_START.code(), 0);
        assert_eq!(CompareHow::START_TO_END.code(), 1);
        assert_eq!(CompareHow::END_TO_END.code(), 2);
        assert_eq!(CompareHow::END_TO_START.code(), 3);
    }

    #[test]
    fn compare_how_round_trips_and_rejects_unknown_codes() {
        for code in 0..=3 {
            let how = CompareHow::from_code(code).expect("0..=3 are valid");
            assert_eq!(how.code(), code);
        }
        assert_eq!(CompareHow::from_code(4), None);
        assert_eq!(CompareHow::from_code(u16::MAX), None);
    }

    // -- boundary point comparison ------------------------------------------

    #[test]
    fn boundary_points_in_one_container_compare_by_offset() {
        let f = fixture();
        let a = RangeBoundary::new(f.div, 1);
        let b = RangeBoundary::new(f.div, 2);
        assert_eq!(compare_boundary_points(&f.doc, a, b), Ordering::Less);
        assert_eq!(compare_boundary_points(&f.doc, b, a), Ordering::Greater);
        assert_eq!(compare_boundary_points(&f.doc, a, a), Ordering::Equal);
    }

    #[test]
    fn ancestor_boundary_compares_by_child_index() {
        // `(div, 1)` is a caret immediately before `b` (div's second child),
        // so everything inside `b` is after it.
        let f = fixture();
        let before_b = RangeBoundary::new(f.div, 1);
        let inside_b = RangeBoundary::new(f.b, 0);
        let inside_b_end = RangeBoundary::new(f.b, node_length(&f.doc, f.b));
        assert_eq!(
            compare_boundary_points(&f.doc, before_b, inside_b),
            Ordering::Less
        );
        assert_eq!(
            compare_boundary_points(&f.doc, before_b, inside_b_end),
            Ordering::Less,
            "the caret before `b` precedes all of `b`'s contents"
        );
        // ... and `(div, 2)`, after `b`, is past everything inside it.
        let after_b = RangeBoundary::new(f.div, 2);
        assert_eq!(
            compare_boundary_points(&f.doc, after_b, inside_b_end),
            Ordering::Greater
        );
    }

    #[test]
    fn sibling_subtrees_compare_at_the_first_divergence() {
        let f = fixture();
        // `head` (div's first child) is entirely before `b` (its second).
        assert_eq!(
            compare_boundary_points(
                &f.doc,
                RangeBoundary::new(f.head, 0),
                RangeBoundary::new(f.b, 0)
            ),
            Ordering::Less
        );
        // `b`'s text is before the comment that follows `b`.
        assert_eq!(
            compare_boundary_points(
                &f.doc,
                RangeBoundary::new(f.b_text, 0),
                RangeBoundary::new(f.comment, 0)
            ),
            Ordering::Less
        );
    }

    #[test]
    fn boundary_point_order_is_a_total_order() {
        let f = fixture();
        let points = [
            RangeBoundary::new(f.root, 0),
            RangeBoundary::new(f.div, 0),
            RangeBoundary::new(f.head, 0),
            RangeBoundary::new(f.head, 3),
            RangeBoundary::new(f.b, 0),
            RangeBoundary::new(f.b_text, 1),
            RangeBoundary::new(f.b_text, 2),
            RangeBoundary::new(f.mid, 0),
            RangeBoundary::new(f.comment, 0),
            RangeBoundary::new(f.tail, 2),
            RangeBoundary::new(f.div, 5),
        ];
        // Reflectivity, antisymmetry, and transitivity over every pair: a
        // comparator that answers "Less" for both (a, b) and (b, a) would
        // break every range algorithm silently.
        for &a in &points {
            assert_eq!(compare_boundary_points(&f.doc, a, a), Ordering::Equal);
            for &b in &points {
                let ab = compare_boundary_points(&f.doc, a, b);
                let ba = compare_boundary_points(&f.doc, b, a);
                assert_eq!(ab, ba.reverse(), "{a:?} vs {b:?}");
            }
        }
        for &a in &points {
            for &b in &points {
                for &c in &points {
                    if compare_boundary_points(&f.doc, a, b) == Ordering::Less
                        && compare_boundary_points(&f.doc, b, c) == Ordering::Less
                    {
                        assert_eq!(
                            compare_boundary_points(&f.doc, a, c),
                            Ordering::Less,
                            "transitivity: {a:?} < {b:?} < {c:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn detached_subtrees_still_compare_totally() {
        // A boundary in a detached subtree has no common ancestor with one in
        // the document, so the comparator falls back to an arbitrary but total
        // order. It must still be antisymmetric (it is, by construction).
        let f = fixture();
        let mut doc = f.doc;
        let stray = doc.create_element("s");
        let a = RangeBoundary::new(doc.root(), 0);
        let b = RangeBoundary::new(stray, 0);
        assert_eq!(
            compare_boundary_points(&doc, a, b),
            compare_boundary_points(&doc, b, a).reverse()
        );
    }

    // -- UTF-16 offset conversion -------------------------------------------

    #[test]
    fn utf16_helpers_agree_on_ascii() {
        assert_eq!(utf16_len(""), 0);
        assert_eq!(utf16_len("hello"), 5);
        assert_eq!(units_to_byte("hello", 2), 2);
        assert_eq!(utf16_slice("hello", 1, 4), "ell");
    }

    #[test]
    fn utf16_helpers_count_astral_characters_as_two_units() {
        // "a🦀b": the crab is one char, two UTF-16 units, four UTF-8 bytes.
        let s = "a🦀b";
        assert_eq!(s.chars().count(), 3);
        assert_eq!(utf16_len(s), 4);
        assert_eq!(units_to_byte(s, 1), 1, "before the crab");
        assert_eq!(units_to_byte(s, 3), 5, "after the crab: 'a' + 4 bytes");
        assert_eq!(utf16_slice(s, 1, 3), "🦀");
        assert_eq!(utf16_slice(s, 0, 1), "a");
        assert_eq!(utf16_slice(s, 3, 4), "b");
    }

    #[test]
    fn utf16_offset_inside_a_surrogate_pair_rounds_down() {
        // A `String` cannot hold half a code point, so an offset landing
        // between the crab's two units rounds down to its start (module docs).
        let s = "a🦀b";
        assert_eq!(units_to_byte(s, 2), 1, "inside the pair rounds down");
        assert_eq!(utf16_slice(s, 2, 3), "🦀", "the whole character survives");
    }

    #[test]
    fn utf16_helpers_clamp_to_the_payload() {
        let s = "ab";
        assert_eq!(units_to_byte(s, 99), 2);
        assert_eq!(utf16_slice(s, 1, 99), "b");
        assert_eq!(utf16_slice(s, 5, 9), "");
        assert_eq!(utf16_slice(s, 1, 0), "", "an inverted slice is empty");
    }

    // -- node kinds and lengths ---------------------------------------------

    #[test]
    fn node_length_uses_utf16_units_for_data_and_child_count_for_containers() {
        let f = fixture();
        assert_eq!(node_length(&f.doc, f.head), 3, "`hel`");
        assert_eq!(node_length(&f.doc, f.comment), 3, "` c `");
        assert_eq!(node_length(&f.doc, f.div), 5, "five children");
        assert_eq!(node_length(&f.doc, f.b), 1);
        assert_eq!(node_length(&f.doc, f.root), 1, "the `div`");
    }

    #[test]
    fn data_nodes_and_boundary_containers_are_classified_per_the_spec() {
        let f = fixture();
        assert!(is_data_node(f.doc.kind(f.head)));
        assert!(is_data_node(f.doc.kind(f.comment)));
        assert!(!is_data_node(f.doc.kind(f.div)));
        assert!(is_boundary_container(f.doc.kind(f.div)));
        assert!(is_boundary_container(f.doc.kind(f.root)));
        assert!(is_boundary_container(f.doc.kind(f.head)));
        // A doctype is a node but not a boundary container.
        let (parsed, _) = Document::parse_html(b"<!DOCTYPE html><p>x");
        let doctype = parsed
            .children(parsed.root())
            .into_iter()
            .find(|&n| matches!(parsed.kind(n), NodeKind::DocumentType(_)))
            .expect("the fixture has a doctype");
        assert!(!is_boundary_container(parsed.kind(doctype)));
        assert!(!is_data_node(parsed.kind(doctype)));
        assert_eq!(node_length(&parsed, doctype), 0);
    }

    // -- setStart / setEnd ---------------------------------------------------

    #[test]
    fn a_new_range_is_collapsed_at_the_document_root() {
        let f = fixture();
        let range = DomRange::new(&f.doc);
        assert!(range.is_collapsed());
        assert_eq!(range.start(), RangeBoundary::new(f.root, 0));
        assert_eq!(range.end(), RangeBoundary::new(f.root, 0));
    }

    #[test]
    fn set_start_and_end_move_the_boundaries() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 1).unwrap();
        range.set_end(&f.doc, f.tail, 1).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.head, 1));
        assert_eq!(range.end(), RangeBoundary::new(f.tail, 1));
        assert!(!range.is_collapsed());
    }

    #[test]
    fn set_start_past_the_end_drags_the_end_along() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.mid, 0).unwrap();
        range.set_end(&f.doc, f.mid, 1).unwrap();
        // Moving the start past the end must keep start <= end.
        range.set_start(&f.doc, f.tail, 2).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.tail, 2));
        assert_eq!(range.end(), RangeBoundary::new(f.tail, 2));
        assert!(range.is_collapsed());
    }

    #[test]
    fn set_end_before_the_start_drags_the_start_along() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.mid, 0).unwrap();
        range.set_end(&f.doc, f.tail, 2).unwrap();
        range.set_end(&f.doc, f.head, 1).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.head, 1));
        assert_eq!(range.end(), RangeBoundary::new(f.head, 1));
        assert!(range.is_collapsed());
    }

    #[test]
    fn set_start_rejects_an_offset_past_the_length() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        assert_eq!(
            range.set_start(&f.doc, f.head, 4),
            Err(RangeError::IndexSizeError)
        );
        assert_eq!(
            range.set_start(&f.doc, f.div, 6),
            Err(RangeError::IndexSizeError)
        );
        // Exactly at the length is fine (a caret after the last child).
        assert!(range.set_start(&f.doc, f.div, 5).is_ok());
    }

    #[test]
    fn set_start_rejects_a_doctype_container() {
        let (doc, _) = Document::parse_html(b"<!DOCTYPE html><p>x");
        let doctype = doc
            .children(doc.root())
            .into_iter()
            .find(|&n| matches!(doc.kind(n), NodeKind::DocumentType(_)))
            .expect("the fixture has a doctype");
        let mut range = DomRange::new(&doc);
        assert_eq!(
            range.set_start(&doc, doctype, 0),
            Err(RangeError::InvalidNodeTypeError)
        );
    }

    #[test]
    fn set_start_rejects_a_node_from_another_document() {
        let f = fixture();
        let other = fixture();
        let mut range = DomRange::new(&f.doc);
        assert_eq!(
            range.set_start(&f.doc, other.div, 0),
            Err(RangeError::WrongDocumentError)
        );
        // ... and a detached node in the same document is outside the tree.
        let mut doc = f.doc;
        let stray = doc.create_element("s");
        assert_eq!(
            range.set_start(&doc, stray, 0),
            Err(RangeError::WrongDocumentError)
        );
    }

    // -- setStartBefore / After and friends ---------------------------------

    #[test]
    fn set_start_before_and_after_index_the_parent() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start_before(&f.doc, f.b).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.div, 1));
        range.set_end_after(&f.doc, f.b).unwrap();
        assert_eq!(range.end(), RangeBoundary::new(f.div, 2));
    }

    #[test]
    fn set_end_before_and_start_after_index_the_parent() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start_after(&f.doc, f.head).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.div, 1));
        range.set_end_before(&f.doc, f.tail).unwrap();
        assert_eq!(range.end(), RangeBoundary::new(f.div, 4));
    }

    #[test]
    fn set_start_before_a_parentless_node_is_an_error() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        // The document root has no parent, so there is no "before" it.
        assert_eq!(
            range.set_start_before(&f.doc, f.root),
            Err(RangeError::InvalidNodeTypeError)
        );
        assert_eq!(
            range.set_end_after(&f.doc, f.root),
            Err(RangeError::InvalidNodeTypeError)
        );
    }

    // -- collapse and selectNode --------------------------------------------

    #[test]
    fn collapse_moves_both_boundaries_to_one_end() {
        let f = fixture();
        let mut range = spanning_div(&f);
        let start = range.start();
        let end = range.end();
        range.collapse(true);
        assert_eq!((range.start(), range.end()), (start, start));
        assert!(range.is_collapsed());

        let mut range = spanning_div(&f);
        range.collapse(false);
        assert_eq!((range.start(), range.end()), (end, end));
        assert!(range.is_collapsed());
    }

    #[test]
    fn select_node_spans_the_node_itself() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.select_node(&f.doc, f.b).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.div, 1));
        assert_eq!(range.end(), RangeBoundary::new(f.div, 2));
        assert_eq!(range.common_ancestor_container(&f.doc), f.div);
    }

    #[test]
    fn select_node_contents_spans_everything_inside() {
        let f = fixture();
        let range = spanning_div(&f);
        assert_eq!(range.start(), RangeBoundary::new(f.div, 0));
        assert_eq!(range.end(), RangeBoundary::new(f.div, 5));
        assert_eq!(range.common_ancestor_container(&f.doc), f.div);
    }

    #[test]
    fn select_node_contents_of_a_text_node_spans_its_payload() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.select_node_contents(&f.doc, f.head).unwrap();
        assert_eq!(range.start(), RangeBoundary::new(f.head, 0));
        assert_eq!(range.end(), RangeBoundary::new(f.head, 3));
        assert_eq!(range.common_ancestor_container(&f.doc), f.head);
    }

    #[test]
    fn select_node_rejects_a_parentless_node() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        assert_eq!(
            range.select_node(&f.doc, f.root),
            Err(RangeError::InvalidNodeTypeError)
        );
    }

    #[test]
    fn clone_range_and_detach_are_copies_and_no_ops() {
        let f = fixture();
        let range = spanning_div(&f);
        let copy = range.clone_range();
        assert_eq!(copy, range);
        // `detach` is a documented no-op.
        range.detach();
        assert_eq!(range, copy);
    }
}

// ---------------------------------------------------------------------------
// Tests: point predicates and stringification
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests_points {
    use super::tests_support::*;
    use super::*;

    #[test]
    fn to_string_concatenates_text_nodes_in_document_order() {
        let f = fixture();
        let range = spanning_div(&f);
        assert_eq!(range.to_string(&f.doc), "helloworld");
        assert_eq!(
            f.doc.text_content(f.div),
            "helloworld",
            "the fixture's text really is that"
        );
    }

    #[test]
    fn to_string_skips_comments_and_processing_instructions() {
        // The comment sits between "wor" and "ld", so its payload must not
        // appear even though the range contains it.
        let f = fixture();
        let range = spanning_div(&f);
        assert!(!range.to_string(&f.doc).contains(" c "));
    }

    #[test]
    fn to_string_slices_partial_text_nodes() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 1).unwrap();
        range.set_end(&f.doc, f.head, 3).unwrap();
        assert_eq!(range.to_string(&f.doc), "el");
    }

    #[test]
    fn to_string_of_a_collapsed_range_is_empty() {
        let f = fixture();
        let range = DomRange::new(&f.doc);
        assert_eq!(range.to_string(&f.doc), "");
    }

    #[test]
    fn to_string_spans_across_a_subtree_boundary() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        // From the middle of `head` to the middle of `b`'s text: "lo" + "lo".
        range.set_start(&f.doc, f.head, 1).unwrap();
        range.set_end(&f.doc, f.b_text, 2).unwrap();
        assert_eq!(range.to_string(&f.doc), "ello");
    }

    #[test]
    fn to_string_fails_closed_when_the_range_no_longer_validates() {
        let f = fixture();
        let mut doc = f.doc;
        let mut range = DomRange::new(&doc);
        range.set_start(&doc, doc.root(), 0).unwrap();
        range.set_end(&doc, f.tail, 2).unwrap();
        // Shrink the end container under the range: `(tail, 2)` is now past
        // the end, so the range is stale and every read fails closed.
        doc.set_text_content(f.tail, "");
        assert_eq!(range.to_string(&doc), "");
        assert_eq!(range.validate(&doc), Err(RangeError::IndexSizeError));
    }

    #[test]
    fn compare_boundary_points_across_two_ranges_uses_the_spec_pairing() {
        let f = fixture();
        let mut inner = DomRange::new(&f.doc);
        inner.set_start(&f.doc, f.b, 0).unwrap();
        inner.set_end(&f.doc, f.b, 1).unwrap();
        let outer = spanning_div(&f);

        // inner sits strictly inside outer.
        assert_eq!(
            outer
                .compare_boundary_points(&f.doc, CompareHow::START_TO_START, &inner)
                .unwrap(),
            Ordering::Less,
            "outer starts before inner"
        );
        assert_eq!(
            outer
                .compare_boundary_points(&f.doc, CompareHow::END_TO_END, &inner)
                .unwrap(),
            Ordering::Greater,
            "outer ends after inner"
        );
        assert_eq!(
            inner
                .compare_boundary_points(&f.doc, CompareHow::START_TO_START, &outer)
                .unwrap(),
            Ordering::Greater
        );
    }

    #[test]
    fn compare_boundary_points_rejects_another_document() {
        let f = fixture();
        let other = fixture();
        let range = spanning_div(&f);
        let stray = spanning_div(&other);
        assert_eq!(
            range.compare_boundary_points(&f.doc, CompareHow::START_TO_START, &stray),
            Err(RangeError::WrongDocumentError)
        );
    }

    #[test]
    fn compare_point_classifies_before_inside_and_after() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.mid, 0).unwrap();
        range.set_end(&f.doc, f.mid, 2).unwrap();
        assert_eq!(
            range.compare_point(&f.doc, f.head, 0).unwrap(),
            Ordering::Less
        );
        assert_eq!(
            range.compare_point(&f.doc, f.mid, 1).unwrap(),
            Ordering::Equal
        );
        assert_eq!(
            range.compare_point(&f.doc, f.tail, 2).unwrap(),
            Ordering::Greater
        );
    }

    #[test]
    fn compare_point_rejects_bad_arguments() {
        let f = fixture();
        let range = spanning_div(&f);
        assert_eq!(
            range.compare_point(&f.doc, f.mid, 4),
            Err(RangeError::IndexSizeError)
        );
        let other = fixture();
        assert_eq!(
            range.compare_point(&f.doc, other.div, 0),
            Err(RangeError::WrongDocumentError)
        );
    }

    #[test]
    fn is_point_in_range_is_inclusive_and_never_throws() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.mid, 1).unwrap();
        range.set_end(&f.doc, f.mid, 2).unwrap();
        assert!(range.is_point_in_range(&f.doc, f.mid, 1), "at the start");
        assert!(range.is_point_in_range(&f.doc, f.mid, 2), "at the end");
        assert!(!range.is_point_in_range(&f.doc, f.mid, 0), "before");
        // Invalid arguments answer `false` rather than throwing.
        assert!(!range.is_point_in_range(&f.doc, f.mid, 99));
        let other = fixture();
        assert!(!range.is_point_in_range(&f.doc, other.div, 0));
    }

    #[test]
    fn intersects_node_covers_contained_straddling_and_outside_nodes() {
        let f = fixture();
        // A range over `b` only.
        let mut range = DomRange::new(&f.doc);
        range.select_node(&f.doc, f.b).unwrap();
        assert!(range.intersects_node(&f.doc, f.b), "the selected node");
        assert!(range.intersects_node(&f.doc, f.div), "an ancestor");
        assert!(range.intersects_node(&f.doc, f.b_text), "a descendant");
        assert!(
            !range.intersects_node(&f.doc, f.head),
            "a preceding sibling"
        );
        assert!(
            !range.intersects_node(&f.doc, f.tail),
            "a following sibling"
        );
        assert!(!range.intersects_node(&f.doc, f.comment));
    }

    #[test]
    fn intersects_node_is_true_for_the_root_and_false_for_foreign_roots() {
        let f = fixture();
        let range = spanning_div(&f);
        assert!(
            range.intersects_node(&f.doc, f.root),
            "the root spans the whole tree"
        );
        let other = fixture();
        assert!(
            !range.intersects_node(&f.doc, other.b),
            "a node in another document never intersects"
        );
        let mut doc = f.doc;
        let stray = doc.create_element("s");
        assert!(!range.intersects_node(&doc, stray), "a detached node");
    }

    #[test]
    fn intersects_node_uses_a_half_open_node_span() {
        // A caret immediately before `b` does not intersect `b`: the insertion
        // point belongs to what follows it. This matches Chrome.
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 1).unwrap();
        range.set_end(&f.doc, f.div, 1).unwrap();
        assert!(!range.intersects_node(&f.doc, f.b));
        // A caret immediately after `b` does not intersect it either.
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 2).unwrap();
        range.set_end(&f.doc, f.div, 2).unwrap();
        assert!(!range.intersects_node(&f.doc, f.b));
        // Inside `b`'s text it does.
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.b_text, 0).unwrap();
        range.set_end(&f.doc, f.b_text, 1).unwrap();
        assert!(range.intersects_node(&f.doc, f.b));
    }
}

// ---------------------------------------------------------------------------
// Tests: content algorithms
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests_content {
    use super::tests_support::*;
    use super::*;

    // -- cloneContents -------------------------------------------------------

    #[test]
    fn clone_contents_copies_the_span_and_leaves_the_source_alone() {
        // This is the case the fragment builder must get right at nesting
        // level 0: the span is a plain run of children, so every append lands
        // directly in the fragment.
        let f = fixture();
        let range = spanning_div(&f);
        let mut doc = f.doc;
        let before = shape(&doc, f.div);
        let fragment = range.clone_contents(&mut doc).unwrap();
        // All five children are inside (div, 0)..(div, 5), so the fragment
        // holds a copy of each. `shape` renders direct children only, so the
        // `<b>` shows as a bare shell here; its contents are checked below.
        assert_eq!(shape(&doc, fragment), r#""hel",<b>,"wor",<!-- c -->,"ld","#);
        assert_eq!(doc.text_content(fragment), "helloworld");
        assert_eq!(shape(&doc, f.div), before, "the source is untouched");
    }

    #[test]
    fn clone_contents_builds_a_shell_for_a_straddled_ancestor() {
        // From inside the leading text to inside `b`: the fragment must mirror
        // the structure the span cut through, so `b` becomes a shell holding
        // the copied "lo".
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 1).unwrap();
        range.set_end(&f.doc, f.b_text, 2).unwrap();
        let mut doc = f.doc;
        let fragment = range.clone_contents(&mut doc).unwrap();
        // The shell mirrors `b` but holds only the copied part of its text.
        assert_eq!(shape(&doc, fragment), r#""el",<b>,"#);
        assert_eq!(
            doc.text_content(fragment),
            "ello",
            "the shell carries the copied `lo`"
        );
        // `shape` renders direct children only, so this pins the source's
        // structure; the text check above is what proves nothing was trimmed.
        assert_eq!(shape(&doc, f.div), r#""hel",<b>,"wor",<!-- c -->,"ld","#);
        assert_eq!(
            doc.text_content(f.div),
            "helloworld",
            "cloneContents must not modify the source tree"
        );
    }

    #[test]
    fn clone_contents_of_a_single_text_node_middle() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 0).unwrap();
        range.set_end(&f.doc, f.head, 3).unwrap();
        let mut doc = f.doc;
        let fragment = range.clone_contents(&mut doc).unwrap();
        assert_eq!(shape(&doc, fragment), r#""hel","#);
        assert_eq!(doc.text_content(fragment), "hel");
    }

    #[test]
    fn clone_contents_of_a_collapsed_range_is_an_empty_fragment() {
        let f = fixture();
        let mut doc = f.doc;
        let range = DomRange::new(&doc);
        let fragment = range.clone_contents(&mut doc).unwrap();
        assert!(matches!(doc.kind(fragment), NodeKind::DocumentFragment));
        assert!(doc.children(fragment).is_empty());
    }

    #[test]
    fn clone_contents_of_a_whole_element_deep_clones_it() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.select_node_contents(&f.doc, f.b).unwrap();
        let mut doc = f.doc;
        let fragment = range.clone_contents(&mut doc).unwrap();
        assert_eq!(shape(&doc, fragment), r#""lo","#);
        assert_eq!(doc.text_content(fragment), "lo");
    }

    // -- extractContents -----------------------------------------------------

    #[test]
    fn extract_contents_moves_the_span_out_of_the_tree() {
        let f = fixture();
        let mut range = spanning_div(&f);
        let mut doc = f.doc;
        let fragment = range.extract_contents(&mut doc).unwrap();
        // Everything inside `div` moved into the fragment.
        assert_eq!(doc.children(f.div).len(), 0);
        assert_eq!(doc.text_content(fragment), "helloworld");
        assert_eq!(shape(&doc, fragment), r#""hel",<b>,"wor",<!-- c -->,"ld","#);
        // ... and the range collapsed to the (now empty) start container.
        assert!(range.is_collapsed());
        assert_eq!(range.start(), RangeBoundary::new(f.div, 0));
    }

    #[test]
    fn extract_contents_trims_both_partial_text_ends() {
        // "hel" -> "h" + "el", "lo" -> "lo" + "". The span is "el"+"lo".
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 1).unwrap();
        range.set_end(&f.doc, f.b_text, 2).unwrap();
        let mut doc = f.doc;
        let fragment = range.extract_contents(&mut doc).unwrap();
        assert_eq!(doc.text_content(fragment), "ello");
        // The head keeps its prefix, the straddled `b` keeps its suffix.
        assert_eq!(doc.text_content(f.head), "h");
        assert_eq!(doc.text_content(f.b_text), "");
        // And the range collapsed to the trimmed start boundary.
        assert_eq!(range.start(), RangeBoundary::new(f.head, 1));
    }

    #[test]
    fn extract_contents_within_one_text_node_keeps_both_ends_joined() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.mid, 1).unwrap();
        range.set_end(&f.doc, f.mid, 2).unwrap();
        let mut doc = f.doc;
        let fragment = range.extract_contents(&mut doc).unwrap();
        assert_eq!(doc.text_content(fragment), "o");
        // "wor" loses its middle: head "w" and tail "r" are joined in place.
        assert_eq!(doc.text_content(f.mid), "wr");
        assert_eq!(range.start(), RangeBoundary::new(f.mid, 1));
    }

    // -- deleteContents ------------------------------------------------------

    #[test]
    fn delete_contents_removes_the_span_and_builds_no_fragment() {
        let f = fixture();
        let mut range = spanning_div(&f);
        let mut doc = f.doc;
        range.delete_contents(&mut doc).unwrap();
        assert!(doc.children(f.div).is_empty());
        assert!(range.is_collapsed());
        assert_eq!(range.start(), RangeBoundary::new(f.div, 0));
    }

    #[test]
    fn delete_contents_trims_partial_text_nodes() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 1).unwrap();
        range.set_end(&f.doc, f.b_text, 2).unwrap();
        let mut doc = f.doc;
        range.delete_contents(&mut doc).unwrap();
        assert_eq!(doc.text_content(f.head), "h");
        assert_eq!(doc.text_content(f.b_text), "");
        // `b` is now empty but still in the tree (no text-node merging).
        assert_eq!(doc.children(f.div).len(), 5);
        assert_eq!(shape(&doc, f.div), r#""h",<b>,"wor",<!-- c -->,"ld","#);
    }

    #[test]
    fn delete_contents_of_a_collapsed_range_changes_nothing() {
        let f = fixture();
        let mut doc = f.doc;
        let mut range = DomRange::new(&doc);
        range.set_start(&doc, f.mid, 1).unwrap();
        range.set_end(&doc, f.mid, 1).unwrap();
        let before = shape(&doc, f.div);
        range.delete_contents(&mut doc).unwrap();
        assert_eq!(shape(&doc, f.div), before);
    }

    #[test]
    fn delete_contents_keeps_nodes_outside_the_span() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 1).unwrap();
        range.set_end(&f.doc, f.div, 3).unwrap();
        let mut doc = f.doc;
        range.delete_contents(&mut doc).unwrap();
        // (div, 1)..(div, 3) covers children 1 and 2 (`b` and "wor"); the
        // comment at index 3 and "ld" at index 4 stay.
        assert_eq!(shape(&doc, f.div), r#""hel",<!-- c -->,"ld","#);
    }

    // -- insertNode ----------------------------------------------------------

    #[test]
    fn insert_node_into_a_container_inserts_before_the_child_at_the_offset() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 2).unwrap();
        range.set_end(&f.doc, f.div, 2).unwrap();
        let mut doc = f.doc;
        let inserted = doc.create_element("i");
        range.insert_node(&mut doc, inserted).unwrap();
        assert_eq!(
            shape(&doc, f.div),
            r#""hel",<b>,<i>,"wor",<!-- c -->,"ld","#,
            "the insertion lands before the child at the start offset"
        );
    }

    #[test]
    fn insert_node_into_a_text_container_splits_it() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.mid, 2).unwrap();
        range.set_end(&f.doc, f.mid, 2).unwrap();
        let mut doc = f.doc;
        let inserted = doc.create_element("i");
        range.insert_node(&mut doc, inserted).unwrap();
        // "wor" splits into "wo" + "r" with the insertion between them.
        assert_eq!(doc.text_content(f.mid), "wo");
        assert_eq!(
            shape(&doc, f.div),
            r#""hel",<b>,"wo",<i>,"r",<!-- c -->,"ld","#
        );
        // The start boundary stays on the seam (documented divergence).
        assert_eq!(range.start(), RangeBoundary::new(f.mid, 2));
    }

    #[test]
    fn insert_node_rejects_a_comment_container() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.comment, 1).unwrap();
        range.set_end(&f.doc, f.comment, 1).unwrap();
        let mut doc = f.doc;
        let inserted = doc.create_element("i");
        assert_eq!(
            range.insert_node(&mut doc, inserted),
            Err(RangeError::InvalidNodeTypeError)
        );
    }

    #[test]
    fn insert_node_rejects_an_inclusive_ancestor_of_the_start() {
        // Inserting `div` into a range that starts inside `div` would put it
        // inside itself.
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 1).unwrap();
        range.set_end(&f.doc, f.div, 1).unwrap();
        let mut doc = f.doc;
        let before = shape(&doc, f.div);
        assert_eq!(
            range.insert_node(&mut doc, f.div),
            Err(RangeError::InvalidStateError)
        );
        assert_eq!(shape(&doc, f.div), before, "nothing was touched");
    }

    #[test]
    fn insert_node_rejects_a_text_node_as_a_parent() {
        // Inserting at offset 0 of a text node whose split leaves the text as
        // the parent is fine, but inserting a *text node* under the document
        // node is not: the hierarchy rules refuse it.
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.root, 1).unwrap();
        range.set_end(&f.doc, f.root, 1).unwrap();
        let mut doc = f.doc;
        let text = doc.create_text_node("x");
        assert_eq!(
            range.insert_node(&mut doc, text),
            Err(RangeError::HierarchyRequestError),
            "a text node under the document node is a hierarchy error"
        );
    }

    // -- surroundContents ----------------------------------------------------

    #[test]
    fn surround_contents_wraps_the_span() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 1).unwrap();
        range.set_end(&f.doc, f.div, 4).unwrap();
        let mut doc = f.doc;
        let wrapper = doc.create_element("span");
        range.surround_contents(&mut doc, wrapper).unwrap();
        assert_eq!(shape(&doc, f.div), r#""hel",<span>,"ld","#);
        assert_eq!(
            shape(&doc, wrapper),
            r#"<b>,"wor",<!-- c -->,"#,
            "the wrapper holds the moved content"
        );
        assert_eq!(doc.text_content(wrapper), "lowor");
        // On success the range selects the wrapper's contents.
        assert_eq!(range.start(), RangeBoundary::new(wrapper, 0));
        assert_eq!(range.end(), RangeBoundary::new(wrapper, 3));
    }

    #[test]
    fn surround_contents_splits_a_partial_text_end() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.head, 2).unwrap();
        range.set_end(&f.doc, f.mid, 2).unwrap();
        let mut doc = f.doc;
        let wrapper = doc.create_element("span");
        range.surround_contents(&mut doc, wrapper).unwrap();
        assert_eq!(doc.text_content(wrapper), "llowo");
        assert_eq!(doc.text_content(f.head), "he");
        assert_eq!(doc.text_content(f.mid), "r");
    }

    #[test]
    fn surround_contents_rejects_a_partially_contained_element() {
        // The span starts inside `b` but ends outside it, so `b` is partially
        // contained and is not text: the spec rejects this outright.
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.b_text, 1).unwrap();
        range.set_end(&f.doc, f.div, 3).unwrap();
        let mut doc = f.doc;
        let before = shape(&doc, f.div);
        let wrapper = doc.create_element("span");
        assert_eq!(
            range.surround_contents(&mut doc, wrapper),
            Err(RangeError::InvalidStateError)
        );
        assert_eq!(shape(&doc, f.div), before, "nothing was touched");
    }

    #[test]
    fn surround_contents_rejects_a_non_container_wrapper() {
        let f = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 1).unwrap();
        range.set_end(&f.doc, f.div, 2).unwrap();
        let mut doc = f.doc;
        let text = doc.create_text_node("x");
        assert_eq!(
            range.surround_contents(&mut doc, text),
            Err(RangeError::HierarchyRequestError)
        );
    }

    #[test]
    fn surround_contents_rejects_a_wrapper_from_another_document() {
        let f = fixture();
        let other = fixture();
        let mut range = DomRange::new(&f.doc);
        range.set_start(&f.doc, f.div, 1).unwrap();
        range.set_end(&f.doc, f.div, 2).unwrap();
        let mut doc = f.doc;
        assert_eq!(
            range.surround_contents(&mut doc, other.b),
            Err(RangeError::WrongDocumentError)
        );
    }

    // -- failure modes -------------------------------------------------------

    #[test]
    fn content_algorithms_fail_closed_on_a_stale_range() {
        let f = fixture();
        let mut doc = f.doc;
        let mut range = DomRange::new(&doc);
        range.set_start(&doc, f.tail, 0).unwrap();
        range.set_end(&doc, f.tail, 2).unwrap();
        // Shrink the end container so `(tail, 2)` is now past the end.
        doc.set_text_content(f.tail, "");
        assert_eq!(
            range.clone_contents(&mut doc),
            Err(RangeError::IndexSizeError)
        );
        assert_eq!(
            range.extract_contents(&mut doc),
            Err(RangeError::IndexSizeError)
        );
        assert_eq!(
            range.delete_contents(&mut doc),
            Err(RangeError::IndexSizeError)
        );
        let inserted = doc.create_element("i");
        assert_eq!(
            range.insert_node(&mut doc, inserted),
            Err(RangeError::IndexSizeError)
        );
    }
}
