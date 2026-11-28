//! The real DOM: an arena-based node tree.
//!
//! All nodes live in a single append-only arena inside [`Document`]. Tree
//! structure is a classic first-child / next-sibling linked list, so there
//! are no reference cycles and no garbage collector: dropping the
//! [`Document`] frees everything.
//!
//! [`NodeId`]s are plain indices into the arena. Slots are never reused,
//! so a `NodeId` stays valid for the lifetime of the `Document`, across
//! any number of appends, removals, and mutations. Removed nodes are
//! detached from the tree but remain addressable (e.g. `kind` still works
//! on them). Every `NodeId` also carries its owning document's tag:
//! every accessor asserts that the tag matches, so using a `NodeId` from
//! a *different* `Document` panics loudly at the offending call instead of
//! silently addressing the wrong node. The check is unconditional (it runs
//! in release builds too; a single `u32` compare is ~free). `NodeId`s from
//! different documents never compare equal.
//!
//! Template contents convention: when `parse_html` meets a `<template>`
//! element, the template's contents fragment becomes a [`NodeKind::DocumentFragment`]
//! node that is a *child* of the template element. Serializing a template
//! serializes the fragment's children inline, so `<template><p>x</template>`
//! round-trips.
//!
//! General descendant traversal (`children`, `descendants`,
//! `text_content`, `get_elements_by_tag_name`, `query_selector_all`,
//! and the id index) does *not* cross from a `<template>` element into
//! its contents fragment, matching the spec's out-of-reach contents.
//! Traverse from the fragment node itself to see its nodes.
//!
//! Source locations from the parser are dropped on conversion (only the
//! text/attribute/doctype payloads are kept).
//!
//! No `unsafe` is used anywhere in this crate.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

pub mod anchor;

pub mod mutation_observer;

pub mod mutation_notify;

pub mod range;

mod event;

pub use bowser_html::{
    Doctype, Namespace, QuirksMode, ScriptElement, ScriptExecutor, ScriptHost, ShadowRootMode,
    SourceLoc,
};
// Interned name atoms (see `bowser_html::atom`): re-exported so
// downstream crates (e.g. `bowser_css`'s matcher) share the one table.
pub use bowser_html::atom::{AttrName, Name, NameAtom, TagName};
pub use event::{Event, PointerData, PointerType, Touch, TouchEvent, TouchList, TouchPhase};
pub use range::{CompareHow, DomRange, RangeBoundary, RangeError};

use bowser_html::Element as HtmlElement;
// `TreeSink` is an implementation detail here (only `DomSink` implements
// it, below); it stays a private import so it is not part of this
// crate's public API.
use bowser_html::TreeSink;

/// FNV-1a hasher (std-only, no dependency): one XOR-multiply round per
/// input byte. Far cheaper than SipHash (`RandomState`) for the short
/// keys here, and — unlike a bare rotate-multiply FxHash — its per-byte
/// mixing keeps the table index bits well distributed for short keys
/// that differ only in high bytes (e.g. sequential ids like
/// `"n1"`..`"n1999"`; measured 2.2x faster `get` than `RandomState` on a
/// 2000-id table, vs 2x *slower* for FxHash without a costly finalizer).
/// Used for the id string interner, whose keys are short id strings
/// probed on every id lookup and attribute mutation — throughput matters
/// and the fixed FNV-1a seed is accepted deliberately: id values come from
/// document content, which *is* attacker-controlled in a browser, so a
/// hostile page could craft colliding ids and degrade these tables to
/// linear chains. That worst case is acknowledged (not prevented): the
/// seed stays fixed because per-instance random seeds would cost a
/// SipHash-strength hasher's throughput on every probe, and the tables
/// are small, per-document, and dropped with the document.
#[derive(Clone, Debug, Default)]
struct FnvBuildHasher;

#[derive(Clone, Debug)]
struct FnvHasher(u64);

impl std::hash::BuildHasher for FnvBuildHasher {
    type Hasher = FnvHasher;
    #[inline]
    fn build_hasher(&self) -> FnvHasher {
        // FNV offset basis.
        FnvHasher(0xcbf29ce484222325)
    }
}

impl std::hash::Hasher for FnvHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // FNV prime.
        const P: u64 = 0x100000001b3;
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(P);
        }
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// [`HashMap`] with the [`FnvBuildHasher`] above.
type FnvHashMap<K, V> = HashMap<K, V, FnvBuildHasher>;
/// [`HashSet`] with the [`FnvBuildHasher`] above.
type FnvHashSet<T> = HashSet<T, FnvBuildHasher>;

/// Global document-tag counter. Each [`Document`] takes a unique tag at
/// construction so [`NodeId`]s carry their owner's identity. The counter
/// saturates at `u32::MAX` instead of wrapping: handing out a tag when the
/// counter is exhausted panics (2^32 live documents in one process is
/// unreachable in practice, and failing loud beats silently aliasing two
/// documents' [`NodeId`]s). Saturation matters because a caller that
/// catches the exhaustion panic must never see the counter wrap back to
/// 0 and start handing out colliding tags.
static NEXT_DOC_TAG: AtomicU32 = AtomicU32::new(1);

// ---------------------------------------------------------------------------
// Node identity and kinds
// ---------------------------------------------------------------------------

/// Identifies a node in a [`Document`]'s arena.
///
/// The arena index plus the owning document's tag: the arena is
/// append-only and slots are never recycled, so a `NodeId` remains valid
/// across appends, removals, and attribute changes for as long as the
/// `Document` lives. The tag lets every [`Document`] accessor fail closed
/// on `NodeId`s from another document (no-ops and neutral values, never
/// panics); `NodeId`s from different documents never compare equal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeId {
    index: u32,
    doc: u32,
}

impl NodeId {
    /// The arena index. Guaranteed: unique per node, stable for the
    /// document's lifetime, and always `<` the arena length. The arena is
    /// append-only (slots are pushed and never removed, `swap_remove`d,
    /// or cleared), so a `NodeId` keeps pointing at the same node across
    /// appends, removals, and attribute changes. Callers that memo on
    /// this index (e.g. bitset-based caches) may rely on it for as long
    /// as the owning [`Document`] lives.
    pub fn index(self) -> usize {
        self.index as usize
    }
}

/// What kind of node a [`NodeId`] points at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Document,
    DocumentType(DocumentTypeData),
    Element(ElementData),
    /// A text node. The payload is a shared [`Arc<str>`]: short repeated
    /// runs (whitespace between elements, repeated labels) are interned
    /// per document (see [`Document::intern_text`]), so they share one
    /// allocation instead of one per node, and cloning a text node is a
    /// refcount bump instead of a string copy. Note there is no
    /// `PartialEq<str> for Arc<str>`: compare via `t.as_ref()`.
    Text(Arc<str>),
    Comment(String),
    ProcessingInstruction {
        target: String,
        data: String,
    },
    DocumentFragment,
}

/// Payload of a `<!DOCTYPE ...>` node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentTypeData {
    pub name: String,
    pub public_id: Option<String>,
    pub system_id: Option<String>,
}

/// Payload of an element node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementData {
    /// Interned tag name (lowercased for HTML elements by the parser,
    /// by [`Document::create_element`], and by
    /// [`Document::create_element_ns`] in the HTML namespace;
    /// case-adjusted for SVG/MathML, e.g. `foreignObject`; kept as
    /// written by [`Document::create_element_ns`] in other
    /// namespaces). Well-known names are pure atoms
    /// — no per-element heap allocation; anything else spills onto the
    /// name's heap sidecar and round-trips exactly.
    pub tag_name: TagName,
    pub namespace: Namespace,
    /// The element's attributes. [`Attributes`] keeps the empty case —
    /// the common one — to a 16-byte null with no allocation (a `Vec`
    /// paid 24 bytes inline per element even when empty).
    pub attributes: Attributes,
    /// Declarative shadow root attached by the parser from
    /// `<template shadowrootmode>` (WHATWG HTML 13.2.6.4.7). `None`
    /// otherwise. The fragment is *not* linked as a light-DOM child:
    /// shadow content is out of reach of light-DOM traversal, like
    /// template contents.
    pub shadow_root: Option<ShadowRootData>,
}

/// A declarative shadow root attached to an element by the parser
/// (WHATWG HTML 13.2.6.4.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowRootData {
    /// From `shadowrootmode="open" | "closed"`.
    pub mode: ShadowRootMode,
    /// From the `shadowrootdelegatesfocus` boolean attribute.
    pub delegates_focus: bool,
    /// From the `shadowrootclonable` boolean attribute.
    pub clonable: bool,
    /// Unlinked [`NodeKind::DocumentFragment`] holding the shadow
    /// children. Traverse from the fragment to see its nodes; see
    /// [`Document::shadow_root`].
    pub root: NodeId,
}

/// Namespace URI for `xlink:*` foreign attributes.
pub const XLINK_NAMESPACE: &str = "http://www.w3.org/1999/xlink";
/// Namespace URI for `xml:*` foreign attributes.
pub const XML_NAMESPACE: &str = "http://www.w3.org/XML/1998/namespace";
/// Namespace URI for `xmlns` / `xmlns:*` foreign attributes.
pub const XMLNS_NAMESPACE: &str = "http://www.w3.org/2000/xmlns/";

/// A single attribute on an element: the interned qualified name plus
/// its value, and — for parser-created foreign attributes — the
/// namespace URI from the spec's "adjust foreign attributes" step.
///
/// The qualified name's prefix (`xlink` in `xlink:href`) and local name
/// (`href`) are *not* stored: they are derived mechanically from
/// [`Attribute::name`] on demand (see [`Attribute::prefix`] /
/// [`Attribute::local_name`]), saving two allocations per attribute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribute {
    /// Interned qualified name, e.g. `"xlink:href"` or `"id"`. Well-known
    /// names are pure atoms, so attribute scans compare integers.
    pub name: AttrName,
    pub value: String,
    /// Namespace URI ([`XLINK_NAMESPACE`], [`XML_NAMESPACE`], or
    /// [`XMLNS_NAMESPACE`]) for parser-created `xlink:*` / `xml:*` /
    /// `xmlns:*` attributes on foreign (SVG/MathML) elements; `None` for
    /// ordinary attributes and everything created via
    /// [`Document::set_attribute`] (which remains unnamespaced).
    pub namespace: Option<&'static str>,
}

impl Attribute {
    /// Plain unnamespaced attribute. The namespace stays `None`.
    pub fn plain(name: AttrName, value: String) -> Self {
        Attribute {
            name,
            value,
            namespace: None,
        }
    }

    /// The `prefix:` part of the qualified name, if any, derived from
    /// the interned qualified name (no stored allocation).
    pub fn prefix(&self) -> Option<&str> {
        split_attr_name(self.name.as_str()).0
    }

    /// The name after the `:`, or the whole name when unprefixed,
    /// derived from the interned qualified name (no stored allocation).
    pub fn local_name(&self) -> &str {
        split_attr_name(self.name.as_str()).1
    }
}

/// Split a qualified attribute name at the first `:` into
/// `(prefix, local_name)`, borrowed from the name.
fn split_attr_name(name: &str) -> (Option<&str>, &str) {
    match name.split_once(':') {
        Some((p, l)) => (Some(p), l),
        None => (None, name),
    }
}

/// An element's attribute list.
///
/// `None` (a null fat pointer — 16 bytes, no allocation) is the common
/// case — most elements carry no attributes — where a `Vec` paid 24 bytes
/// inline per element even when empty. A non-empty list is a single
/// exact-size boxed slice: one allocation instead of `Vec`'s possibly
/// over-allocated buffer, and no capacity bookkeeping on a list that is
/// written rarely and scanned often.
///
/// Derefs to `[Attribute]`, so every read path (`.iter()`, `.len()`,
/// indexing, `for a in &attrs`) works exactly as it did on the old
/// `Vec<Attribute>`; the only mutating operations are [`Attributes::push`]
/// and [`Attributes::retain`], which re-freeze the boxed slice (and drop
/// back to `None` when the last attribute is removed).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Attributes(Option<Box<[Attribute]>>);

impl Attributes {
    /// An empty attribute list: no allocation.
    pub fn new() -> Self {
        Self(None)
    }

    /// The attributes as a slice.
    pub fn as_slice(&self) -> &[Attribute] {
        match &self.0 {
            Some(boxed) => boxed,
            None => &[],
        }
    }

    /// Append an attribute. Cold path (attribute writes are rare next to
    /// reads): re-freezes the boxed slice.
    pub fn push(&mut self, attr: Attribute) {
        match &mut self.0 {
            Some(boxed) => {
                let mut v = std::mem::take(boxed).into_vec();
                v.push(attr);
                *boxed = v.into_boxed_slice();
            }
            None => self.0 = Some(Box::from([attr])),
        }
    }

    /// Retain only the attributes matching `predicate`, in order. Drops
    /// back to the empty (allocation-free) representation when nothing
    /// remains.
    pub fn retain(&mut self, mut predicate: impl FnMut(&Attribute) -> bool) {
        if let Some(boxed) = self.0.take() {
            let mut v = boxed.into_vec();
            v.retain(|a| predicate(a));
            if !v.is_empty() {
                self.0 = Some(v.into_boxed_slice());
            }
        }
    }
}

impl std::ops::Deref for Attributes {
    type Target = [Attribute];
    fn deref(&self) -> &[Attribute] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for Attributes {
    fn deref_mut(&mut self) -> &mut [Attribute] {
        match &mut self.0 {
            Some(boxed) => boxed,
            None => &mut [],
        }
    }
}

impl<'a> IntoIterator for &'a Attributes {
    type Item = &'a Attribute;
    type IntoIter = std::slice::Iter<'a, Attribute>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl FromIterator<Attribute> for Attributes {
    fn from_iter<I: IntoIterator<Item = Attribute>>(iter: I) -> Self {
        let v: Vec<Attribute> = iter.into_iter().collect();
        Self(if v.is_empty() {
            None
        } else {
            Some(v.into_boxed_slice())
        })
    }
}

impl From<Vec<Attribute>> for Attributes {
    fn from(v: Vec<Attribute>) -> Self {
        v.into_iter().collect()
    }
}

/// Build a DOM [`Attribute`] from a parser-produced `(name, value)` pair
/// on an element in namespace `ns`, applying the spec's "adjust foreign
/// attributes" step (WHATWG HTML 13.2.6.1): on foreign (SVG/MathML)
/// elements, the table's `xlink:*` / `xml:*` / `xmlns` / `xmlns:xlink`
/// attributes gain their namespace URI, prefix, and local name. HTML
/// elements keep plain attributes, as do foreign attributes outside the
/// table (e.g. `xmlns:foo`).
///
/// Atomized variant: the tokenizer interns names at tokenize time, so
/// well-known names arrive as pure atoms with zero heap use; this takes
/// the interned name directly instead of round-tripping through a
/// `String` and re-interning.
fn parser_attribute_atomized(ns: &Namespace, name: AttrName, value: String) -> Attribute {
    let (prefix, local_name) = split_attr_name(name.as_str());
    let namespace = if *ns != Namespace::Html {
        match (prefix, local_name) {
            (
                Some("xlink"),
                "actuate" | "arcrole" | "href" | "role" | "show" | "title" | "type",
            ) => Some(XLINK_NAMESPACE),
            (Some("xml"), "base" | "lang" | "space") => Some(XML_NAMESPACE),
            (None, "xmlns") => Some(XMLNS_NAMESPACE),
            // The table lists only `xmlns:xlink`, not `xmlns:*`.
            (Some("xmlns"), "xlink") => Some(XMLNS_NAMESPACE),
            _ => None,
        }
    } else {
        None
    };
    Attribute {
        name,
        value,
        namespace,
    }
}

/// One arena slot: the node's payload plus tree links.
#[derive(Clone, Debug)]
struct Node {
    kind: NodeKind,
    parent: Option<NodeId>,
    first_child: Option<NodeId>,
    last_child: Option<NodeId>,
    next_sibling: Option<NodeId>,
    prev_sibling: Option<NodeId>,
    /// True when the node is reachable from the document root.
    /// Maintained incrementally by [`Document::link_last`],
    /// [`Document::link_before`], and [`Document::unlink`], so
    /// [`Document::is_attached`] is an O(1) field read instead of an
    /// O(depth) parent-chain walk. `alloc` starts it `false` (detached);
    /// [`Document::new`] flips the root to `true`.
    attached: bool,
    /// True when the node's ancestor chain crosses an HTML
    /// `<template>`-to-contents edge. Maintained incrementally alongside
    /// `attached` (same writers), so
    /// [`Document::in_template_contents`] is O(1) with semantics identical
    /// to the old parent-chain walk: the flag is recomputed top-down over
    /// the linked/unlinked subtree from the parent's flag plus the
    /// template-contents edge check.
    in_template_contents: bool,
}

impl Node {
    fn new(kind: NodeKind) -> Self {
        Node {
            kind,
            parent: None,
            first_child: None,
            last_child: None,
            next_sibling: None,
            prev_sibling: None,
            attached: false,
            in_template_contents: false,
        }
    }
}

/// What DOM mutations dirtied since the last [`Document::take_dirty`].
///
/// Returned drained: each mutation is reported exactly once.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DirtyReport {
    /// Roots of the dirtied subtrees. The subtree rooted at each node
    /// needs its layout/paint output recomputed; ancestor boxes are
    /// unaffected except through normal layout of the changed subtree.
    pub subtrees: Vec<NodeId>,
    /// True when at least one recorded mutation could affect selector
    /// matching (a structural change or an attribute write — attribute
    /// selectors can match any attribute): the style stage must re-run,
    /// not just layout/paint.
    pub style: bool,
    /// Roots of subtrees whose selector matching may have changed *and*
    /// whose restyle scope is provably confined to that subtree:
    /// attribute writes on elements with no shadow-DOM involvement.
    /// An attribute write changes no node's attributes but the
    /// element's own, and changes no structure or element state, so —
    /// provided no stylesheet can observe the mutation from outside the
    /// subtree (no sibling combinators, no `:has()`; see
    /// `bowser_css::selectors_are_subtree_local`, which the embedder
    /// checks) — matching can only flip for the element and its
    /// descendants. The embedder may then service the style stage by
    /// restyling just this subtree during the partial layout pass
    /// instead of forcing a full restyle+relayout. Structural changes
    /// and text emptiness toggles are deliberately *not* recorded here:
    /// on their own they keep the old fail-closed behavior (full path),
    /// because the embedder's splice gate compares root *sets*, not dirt
    /// provenance — a structural mutation whose coalesced root coincides
    /// with a localized attribute write's root takes the partial path,
    /// which is sound because the subtree pass rebuilds from the current
    /// DOM.
    pub style_subtrees: Vec<NodeId>,
    /// True when a script-driven scroll offset changed (e.g. an
    /// `Element.scrollTop` setter): sticky constraints bake at layout
    /// time, so the embedder must run a full layout pass, not the
    /// partial subtree splice (which does not re-bake constraints at
    /// the new offsets).
    pub scroll_offset: bool,
}

impl DirtyReport {
    /// True when no mutation was recorded.
    pub fn is_empty(&self) -> bool {
        self.subtrees.is_empty() && !self.style && self.style_subtrees.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Document
// ---------------------------------------------------------------------------

/// The state of an element's `popover` content attribute (HTML
/// §6.12): `auto` (light-dismiss, auto-closed by other `auto`
/// popovers), `manual` (explicit dismiss only), `hint` (transient).
/// Invalid and empty values map to `Auto` at the
/// [`Document::popover_state`] boundary, never here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopoverState {
    Auto,
    Manual,
    Hint,
}

/// Failure of a popover show/hide/toggle call, named after the
/// `DOMException` the JS bindings surface it as (the engine has no
/// `DOMException` type, so bindings report these as `TypeError`s
/// whose message carries the DOM name, per the existing convention).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopoverError {
    /// No `popover` attribute on the element.
    NotSupported,
    /// Not connected, or already in the target state for `show`.
    InvalidState,
    /// The element is a dialog showing modally: `hidePopover`
    /// / a hide-direction `togglePopover` cannot close it
    /// (HTML §6.12 check-popover-validity). Kept distinct
    /// from [`PopoverError::InvalidState`] so the JS error
    /// message is truthful: the old shared text ("not
    /// connected or already showing") described neither the
    /// modal state nor the remedy (`close()`).
    ModalDialog,
}

impl fmt::Display for PopoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PopoverError::NotSupported => {
                f.write_str("NotSupportedError: element has no popover attribute")
            }
            PopoverError::InvalidState => {
                f.write_str("InvalidStateError: popover is not connected or already showing")
            }
            PopoverError::ModalDialog => f.write_str(
                "InvalidStateError: dialog is showing modally; \
                 hidePopover cannot close a modal dialog, use close()",
            ),
        }
    }
}

/// A dialog's computed closed-by state (WHATWG HTML §4.11.4;
/// see [`Document::computed_closed_by`]): which user actions
/// may close the dialog. `Any` admits close requests and
/// clicks outside; `CloseRequest` admits close requests
/// (Escape) but not clicks outside; `None` admits neither —
/// only developer closes (`close()`, `requestClose()`, form
/// submission) work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedBy {
    /// `closedby=any`.
    Any,
    /// `closedby=closerequest`, or Auto on a modal dialog.
    CloseRequest,
    /// `closedby=none`, or Auto on a non-modal dialog.
    None,
}

/// What pressing Escape dismisses: every escapable watcher
/// live at key-down time, in canonical event order — all
/// escapable dialogs first (newest first), then every open
/// `auto` popover (newest first, nested inner before outer).
/// Chrome 155 (w86-chrome-probes RESULTS.md verdict A) closes
/// them ALL on one Escape keyDown: `cancel` on every escapable
/// dialog newest-first, then `close` on each newest-first, then
/// `toggle closed` on every open auto newest-first. Manual and
/// hint popovers never close, and `closedby="none"` dialogs
/// (modal or not) never close and never block anything below
/// them (A4/A5/A8: fallthrough below a none dialog, modal or
/// not, in both show orders). Two sibling autos can never
/// coexist (showing the second hides the first), so the
/// multi-auto case only arises nested. The auto toggle's exact
/// position relative to the dialog closes is unstable in Chrome
/// (A7: 5/6 after closes, 1/6 between cancels and closes), so
/// Bowser implements the canonical cancels → closes → toggles
/// order and does not pin the toggle position. Callers iterate
/// [`Document::escape_targets`] and run the dialog cancels,
/// then the dialog closes, then the auto hides, in that order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscapeTarget {
    /// A modal dialog: close it with its `returnValue` unchanged
    /// (the caller fires `cancel` first and `close` after).
    /// A modal dialog with computed closed-by None is never
    /// returned here (w85 `closedby=none` gate).
    ModalDialog(NodeId),
    /// A non-modal dialog with explicit `closedby` of
    /// `closerequest` or `any`: closed through the same
    /// cancel-then-close path as a modal dialog. A non-modal
    /// dialog with missing/invalid `closedby` (Auto -> None)
    /// is never returned here.
    NonModalDialog(NodeId),
    /// An `auto` popover: hide it (the caller fires `toggle`).
    AutoPopover(NodeId),
}

/// Failure of a dialog show/showModal/close call, named after the
/// `DOMException` the JS bindings surface it as (same convention as
/// [`PopoverError`]: the engine has no `DOMException` type, so
/// bindings report these as `TypeError`s whose message carries the
/// DOM name).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialogError {
    /// The element is not an HTML `dialog` element.
    NotSupported,
    /// Not connected, or already open (for `show`/`showModal`).
    InvalidState,
}

impl fmt::Display for DialogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DialogError::NotSupported => {
                f.write_str("NotSupportedError: element is not a dialog element")
            }
            DialogError::InvalidState => {
                f.write_str("InvalidStateError: dialog is not connected or already open")
            }
        }
    }
}

/// One exit-transition retention (w82): the wall-clock instant
/// the exit transition finishes, and whether the retained
/// element was a modal dialog (so `:modal` keeps matching
/// during retention, via [`Document::is_dialog_modal`]).
/// `seq` is the element's original top-layer promotion
/// sequence (w82fix Whole-M7): the paint order
/// ([`Document::top_layer_with_retained`]) sorts live and
/// retained members by it, so a retained element interleaves
/// at its original position instead of painting above every
/// live member (appending retentions in map order inverted a
/// retained dialog below a still-live popover, and varied run
/// to run). Assigned at promotion time, not at retention
/// time: the retention creators demote from the live vec
/// before inserting the record, so by then the live position
/// is gone — the sequence survives in
/// [`Document::top_layer_seq`].
#[derive(Clone, Copy, Debug)]
struct ExitRetention {
    expires: Instant,
    was_modal: bool,
    seq: u64,
}

/// One dialog show/close event for the embedder's focus sync
/// (w82 fix, HTML §4.11.4). The DOM records the *order* of dialog
/// state changes, because the embedder only observes the document
/// once per event-loop turn: a show and a close (or a close and a
/// re-show) inside one turn are invisible to a final-state diff,
/// yet each step has focus effects (move in on show, restore on
/// close) that the next step depends on. The embedder drains this
/// journal with [`Document::take_dialog_focus_events`] and replays
/// it in order; events the journal does not cover (direct
/// `open`-attribute removal, element removal, the parse shim's
/// replayed dialog methods) are still caught by the embedder's
/// final-state diff fallback. Only the production dialog methods
/// append here; a failed show/close (error, or closing an already
/// closed dialog) appends nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialogFocusEvent {
    /// `show()` (`modal: false`) or `showModal()` (`modal: true`).
    Shown { node: NodeId, modal: bool },
    /// `close()` (sync or deferred — the dialog is closed at close
    /// time either way; retention delays rendering only).
    Closed { node: NodeId },
}

/// An HTML document: the arena that owns every node.
#[derive(Clone, Debug)]
pub struct Document {
    nodes: Vec<Node>,
    /// This document's unique tag; stamped into every [`NodeId`] minted
    /// here and checked on every access (in all builds).
    tag: u32,
    /// `id` attribute value -> first element in document order carrying
    /// it, indexed by interned id atom ([`Document::id_atoms`]). Atoms
    /// are dense `u32`s from 0, so the index is a plain `Vec` (one
    /// bounds-checked index, no second hash probe — the
    /// [`Document::get_element_by_id`] fast path is a single FNV-1a hash of
    /// the query plus one index). Maintained on every attribute and
    /// structural mutation, so [`Document::get_element_by_id`] is O(1).
    /// Only elements in the document tree are indexed; detached subtrees
    /// are invisible, exactly as with the old linear scan. Atom keys
    /// (plus the [`FnvBuildHasher`]) replace the old `String`-keyed
    /// `RandomState` map: lookups hash the query once with the cheap
    /// FNV-1a hash instead of SipHash, and mutations never clone the id string.
    ///
    /// Invariant: `id_index.len() == next_id_atom`; every atom `<`
    /// `next_id_atom` is a valid index, and every indexed id has an
    /// entry in [`Document::id_atoms`].
    id_index: Vec<Option<NodeId>>,
    /// Interner for `id` attribute values: string -> atom. Append-only;
    /// atoms are never reused, so a `u32` stays valid for the document's
    /// lifetime. The table grows by one entry per *distinct* id, bounded
    /// in practice by the number of id'd elements.
    id_atoms: FnvHashMap<String, u32>,
    /// Next fresh id atom for [`Document::id_atoms`].
    next_id_atom: u32,
    /// Fail-closed stand-in for foreign or out-of-range [`NodeId`]s: a
    /// linkless empty comment payload. Internal accessors return this
    /// (with a `debug_assert!`) instead of panicking, so every public
    /// method is total over arbitrary `NodeId`s.
    invalid_node: Node,
    /// Roots of subtrees dirtied by DOM mutations since the last
    /// [`Document::take_dirty`]. The parser builds through the internal
    /// link primitives, so a freshly parsed document starts clean; only
    /// the public mutation methods record here.
    dirty_subtrees: HashSet<NodeId>,
    /// Whether a script-driven scroll offset changed since the last
    /// [`Document::take_dirty`] (see
    /// [`Document::mark_scroll_offset_changed`]). Drained by
    /// `take_dirty` into [`DirtyReport::scroll_offset`].
    scroll_offset_dirty: bool,
    /// Whether any recorded mutation could affect selector matching
    /// (structural changes and attribute writes — attribute selectors
    /// can match any attribute). The embedder's style stage must
    /// re-run when this is set; plain layout/paint dirt never sets it.
    dirty_style: bool,
    /// Attribute-write elements whose restyle scope is provably confined
    /// to their own subtree (see [`DirtyReport::style_subtrees`]). Drained
    /// by [`Document::take_dirty`]; a subset of [`Document::dirty_subtrees`]
    /// by construction (`mark_style_localized` runs exactly where
    /// `mark_dirty` records with `style = true` for attribute writes).
    dirty_style_subtrees: HashSet<NodeId>,
    /// Shadow-root fragment -> shadow host, for every live shadow root
    /// (parser-attached declarative ones and imperative
    /// [`Document::attach_shadow_root`] ones alike, including clones of
    /// `clonable` roots). The fragment is unlinked, so a plain
    /// parent-chain walk ends at it; this map closes the loop back to
    /// the host for [`Document::shadow_host_for`] (snap-target
    /// retargeting) and for dirtying the host when shadow content
    /// mutates. Nodes are arena-allocated and never freed, so the map
    /// only grows with the arena — bounded by the document's node count.
    shadow_hosts: HashMap<NodeId, NodeId>,
    /// The top layer (CSS Position 4 / HTML popover): elements
    /// promoted by `showPopover`/`showModal`/fullscreen, in promotion
    /// order (later entries paint above earlier ones). Membership is
    /// what exempts an element from the UA `* { overlay: none
    /// !important }` rule and what makes `:popover-open` match (see
    /// [`Document::is_popover_open`]). Promotion appends (deduped);
    /// demotion removes; detaching a subtree drops every member in
    /// it (see the removal methods). The set is deliberately
    /// independent of any attribute: an element with a `popover`
    /// attribute that was never shown is not in it, and an element
    /// whose `popover` attribute is removed while open is demoted.
    top_layer: Vec<NodeId>,
    /// Promotion sequence per live top-layer member (w82fix
    /// Whole-M7): assigned by [`Document::promote_to_top_layer`]
    /// from [`Document::next_top_layer_seq`] on every real
    /// push (a deduped no-op keeps the original sequence, a
    /// re-show after a demotion gets a fresh one, so a
    /// re-shown element paints topmost again). The retention
    /// creators' direct vec edits deliberately do NOT clear
    /// this map — the sequence must survive demotion into a
    /// retention — so only the explicit demotion
    /// ([`Document::remove_from_top_layer`], which the
    /// subtree demotion funnels through) drops an entry.
    /// Stale entries for expired retentions are inert (the
    /// node is neither live nor retained) and bounded by the
    /// arena size, like the other node-keyed maps.
    top_layer_seq: HashMap<NodeId, u64>,
    /// Next promotion sequence (monotonic; wrapping is
    /// harmless — order is what matters, and two promotions
    /// never share a value within one document's lifetime in
    /// practice).
    next_top_layer_seq: u64,
    /// Modal dialogs (HTML §4.11.4, w81 phase 2): the subset of
    /// open dialogs shown via `showModal` (or adopted as such from
    /// the parse shim). Membership is what makes `:modal` match
    /// (see [`Document::is_dialog_modal`]); a modal dialog is also
    /// in [`Document::top_layer`], so demotion always clears this
    /// set too (see [`Document::demote_top_layer_subtree`] and the
    /// `open`-attribute branch of [`Document::remove_attribute`]).
    /// A dialog opened via `show()` or via a bare `open` attribute
    /// is never in this set. Nodes are arena-allocated and never
    /// freed, so the set only grows with the node count.
    dialog_modal: HashSet<NodeId>,
    /// Dialog show-order sequence (w86fix B1, Chrome 155 A3):
    /// a monotonically increasing number assigned when a
    /// dialog becomes open (`show()` / `showModal()` / a
    /// fresh `open` attribute write), so Escape and
    /// light-dismiss order escapable dialogs newest-first
    /// by SHOW order, not document order. A dialog with no
    /// recorded show (markup `<dialog open>`, whose
    /// attribute predates any API call the DOM observed)
    /// has no entry and sorts as oldest, in document order
    /// among its own kind. The entry is dropped when the
    /// dialog closes (`open` removed), so a re-show gets a
    /// fresh sequence. Sequences start at 1; 0 means "no
    /// recorded show" in the order key.
    dialog_show_seq: HashMap<NodeId, u64>,
    next_dialog_show_seq: u64,
    /// Per-dialog `returnValue` (HTML §4.11.4, w81 phase 2): the
    /// value last passed to `close(returnValue)` (or set through
    /// the IDL accessor). Not a content attribute, so it lives
    /// here rather than on the element: it survives close and
    /// re-show, and defaults to `""` when absent (see
    /// [`Document::dialog_return_value`]).
    /// Exit-transition retentions (w82, overlay-transition-dialog):
    /// top-layer elements whose close/hide started an
    /// `overlay` / `display` exit transition, keyed by node.
    /// The element is already closed (its `open` attribute is
    /// gone, its live top-layer membership is gone) but it must
    /// keep rendering — in the top layer, with `:modal` /
    /// `:popover-open` still matching — until `expires`, when
    /// the exit transition finishes. Expiry is evaluated
    /// lazily by wall clock on every read
    /// ([`Document::is_exit_retained`]), so no timer or frame
    /// hook is needed: a layout/paint pass before expiry sees
    /// the element as top-layer, a pass after expiry does not.
    /// Stale (expired) records are inert and are pruned by the
    /// next `&mut` top-layer operation. Retention is created
    /// only by the close/hide callers that measured an exit
    /// transition (see [`Document::close_dialog_deferred`]);
    /// `Document` itself knows nothing about CSS, so it cannot
    /// decide on its own — a plain `close_dialog` /
    /// `hide_popover` always demotes synchronously, exactly as
    /// before. Limits, stated not hidden: a dialog re-opened
    /// during retention cancels it (the show paths clear the
    /// record); a direct `removeAttribute("open")` never
    /// retains (it is not `close()`); and a non-modal dialog
    /// close never retains (it was never in the top layer, so
    /// there is no top-layer demotion to defer — its `display`
    /// exit transition, if any, is not rendered by this
    /// mechanism).
    exit_retained: HashMap<NodeId, ExitRetention>,
    /// Exit-transition durations measured at show time (w82
    /// fixpaths): the seconds a live top-layer member's exit
    /// transition runs, keyed by node, WITHOUT the bindings'
    /// grace (callers that consume it add their own grace, or
    /// — for the window/testdriver paths — use the value the
    /// bindings stored, which already includes the grace; see
    /// [`Document::store_exit_duration`]). The DOM knows
    /// nothing about CSS, so it cannot measure this itself:
    /// the JS bindings measure the open element's computed
    /// style after a successful show and store the result
    /// here, and the window/testdriver dismissal paths — which
    /// cannot run the bindings' `compute_style` — read it
    /// back through [`Document::take_stored_exit_duration`].
    /// That single store is the centralized mechanism that
    /// lets every demotion (script close/hide, Escape,
    /// light-dismiss, invoker hide, auto-close) render the
    /// same exit transition instead of each path measuring
    /// (or skipping) it on its own. A show through a path
    /// that does not measure (invoker, parse adoption) leaves
    /// whatever value a previous JS show stored — the best
    /// available estimate — or nothing, in which case the
    /// dismissal demotes synchronously, exactly as before.
    /// Consumed (taken) by a dismissal, so a stale value is
    /// never reused for a later incarnation.
    exit_transition_durations: HashMap<NodeId, f64>,
    dialog_return_values: HashMap<NodeId, String>,
    /// Ordered dialog show/close journal (see
    /// [`DialogFocusEvent`]). Drained, never merely read, by the
    /// embedder's focus sync.
    dialog_focus_events: Vec<DialogFocusEvent>,
    /// The host's current keyboard focus, mirrored here by the
    /// embedder on every focus change (window input path and
    /// testdriver executor; see `bowser_app`'s mirror helper).
    /// The JS bindings snapshot this at `show()`/`showModal()`
    /// time into [`Document::dialog_show_previous`]: the DOM has
    /// no view of host focus on its own, so the mirror is the
    /// only channel by which a show-time record can exist — the
    /// embedder's later sync can only see post-task focus.
    host_focused: Option<NodeId>,
    /// Previously-focused element recorded at show time, per
    /// dialog, written by the bindings (see `note_dialog_show`)
    /// and consumed by the embedder's focus sync. `Some` outer =
    /// a record exists; the inner value is the focus at show
    /// time (`None` = nothing was focused). Absent = the dialog
    /// was shown without the bindings (tests, parse shim,
    /// markup-open), and the sync falls back to current focus.
    dialog_show_previous: HashMap<NodeId, Option<NodeId>>,
    /// Scratch walk stack for [`Document::set_subtree_flags`], cleared
    /// and reused on every call so the flag walk never allocates. A
    /// plain `Vec` keeps [`Document`] `Send + Sync`.
    flag_stack: Vec<NodeId>,
    /// Scratch work stack for [`Document::clone_subtree_into`], taken,
    /// cleared, and restored on every call (same pattern as
    /// [`Document::flag_stack`]) so the clone walk never allocates in
    /// steady state. A plain `Vec` keeps [`Document`] `Send + Sync`.
    clone_stack: Vec<(NodeId, NodeId)>,
    /// Interned short text payloads: whitespace runs between elements and
    /// other repeated short strings share one [`Arc<str>`] per distinct
    /// value instead of one heap allocation per text node (see
    /// [`Document::intern_text`]). The set itself holds the shared
    /// [`Arc`]s, so interning a miss costs exactly one allocation (the
    /// [`Arc`]); cleared past [`TEXT_CACHE_CAP`] entries, so a document
    /// with many distinct short texts cannot grow it without bound —
    /// live nodes keep their [`Arc`]s, only future sharing restarts. A
    /// plain `HashSet` keeps [`Document`] `Send + Sync`.
    text_cache: HashSet<Arc<str>>,
    /// The document's encoding (WHATWG "document encoding"), detected
    /// from the BOM / `<meta charset>` prescan at parse time, UTF-8 by
    /// default. Drives the URL Standard's encoding override for query
    /// percent-encoding (see [`crate::anchor`]).
    encoding: bowser_encoding::Encoding,
    /// The document's quirks mode (WHATWG HTML 13.2.6.4.1), computed
    /// from the doctype at parse time and stored here so layout and
    /// style can branch on it without re-deriving it from the doctype
    /// (w77 quirks plumbing). `Document::new` documents — built by
    /// script, not parsed — default to [`QuirksMode::NoQuirks`];
    /// [`Document::parse_html`] and
    /// [`Document::parse_html_with_executor`] stamp the mode they
    /// return, so the returned mode and this field always agree.
    quirks_mode: QuirksMode,
}

/// Longest text payload eligible for [`Document::intern_text`] sharing.
/// Whitespace runs between elements (the dominant repeated text) are a
/// few bytes; the cap bounds both the hash cost of a cache miss and the
/// size of every cache entry.
const MAX_INTERN_TEXT_LEN: usize = 64;
/// Bound on [`Document::text_cache`] entries; past this the cache is
/// cleared (see the field docs).
const TEXT_CACHE_CAP: usize = 1024;

/// The nodes an insertion child expands to (see
/// [`Document::expand_insert_child`]): either the child itself, carried
/// inline with no allocation, or a fragment's children, collected in
/// order. Both arms expose a `&[NodeId]` so `document_insert_valid` and
/// `insert_nodes` keep their slice APIs.
enum InsertNodes {
    /// An ordinary (non-fragment) child: inserted as-is.
    Single([NodeId; 1]),
    /// A [`NodeKind::DocumentFragment`]'s children, in order.
    Fragment(Vec<NodeId>),
}

impl InsertNodes {
    /// The expanded nodes as a slice.
    fn as_slice(&self) -> &[NodeId] {
        match self {
            InsertNodes::Single(n) => n,
            InsertNodes::Fragment(v) => v,
        }
    }
}

impl Document {
    /// Create an empty document whose root is a fresh [`NodeKind::Document`] node.
    ///
    /// # Panics
    ///
    /// Panics if the global document-tag counter is exhausted (2^32
    /// documents minted in one process); unreachable in practice, and
    /// failing loud here preserves the guarantee that `NodeId`s from
    /// different documents never compare equal.
    pub fn new() -> Self {
        // Saturating increment: when the counter sits at u32::MAX the
        // update is refused and the counter stays pinned there, so the
        // exhaustion panic below can never hand out a tag first and wrap
        // to 0 (`fetch_add` would wrap before the panic fires, letting a
        // catcher see colliding tags).
        let tag = NEXT_DOC_TAG
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                if t == u32::MAX { None } else { Some(t + 1) }
            })
            .unwrap_or(u32::MAX);
        if tag == u32::MAX {
            panic!("bowser_dom: document tag counter exhausted (2^32 documents)");
        }
        let mut doc = Document {
            nodes: Vec::new(),
            tag,
            id_index: Vec::new(),
            id_atoms: HashMap::default(),
            next_id_atom: 0,
            invalid_node: Node::new(NodeKind::Comment(String::new())),
            dirty_subtrees: HashSet::new(),
            scroll_offset_dirty: false,
            dirty_style: false,
            dirty_style_subtrees: HashSet::new(),
            shadow_hosts: HashMap::new(),
            top_layer: Vec::new(),
            top_layer_seq: HashMap::new(),
            next_top_layer_seq: 0,
            dialog_modal: HashSet::new(),
            dialog_show_seq: HashMap::new(),
            next_dialog_show_seq: 1,
            dialog_return_values: HashMap::new(),
            dialog_focus_events: Vec::new(),
            host_focused: None,
            dialog_show_previous: HashMap::new(),
            exit_retained: HashMap::new(),
            exit_transition_durations: HashMap::new(),
            flag_stack: Vec::new(),
            clone_stack: Vec::new(),
            text_cache: HashSet::new(),
            encoding: bowser_encoding::Encoding::Utf8,
            quirks_mode: QuirksMode::NoQuirks,
        };
        let root = doc.alloc(NodeKind::Document);
        // The root is trivially reachable from itself; everything the
        // parser or the link primitives attach under it inherits this.
        doc.nodes[root.index()].attached = true;
        doc
    }

    /// Parse HTML bytes into a document, returning the document and its
    /// quirks mode (computed from the doctype per WHATWG 13.2.6.4.1).
    ///
    /// Single pass: the parser drives a [`TreeSink`] that builds this
    /// arena directly, moving string payloads out of the parser with no
    /// intermediate owned tree. Namespaces, doctypes, comments, and
    /// processing instructions are preserved. `<template>` contents become
    /// a [`NodeKind::DocumentFragment`] child of the template element (see
    /// the module docs). Source locations are dropped.
    pub fn parse_html(html: &[u8]) -> (Document, QuirksMode) {
        let mut doc = Document::new();
        let quirks = {
            let mut sink = DomSink::new(&mut doc);
            bowser_html::parse_into(html, &mut sink)
        };
        doc.set_encoding(bowser_html::detect_encoding(html));
        doc.set_quirks_mode(quirks);
        (doc, quirks)
    }

    /// [`parse_html`] with a script engine attached: when `scripting` is
    /// true, each eligible parser-inserted classic `<script>` element is
    /// handed to `executor` as soon as its end tag is processed, before
    /// the next token is tokenized (see [`ScriptExecutor`]). The
    /// executor's [`document.write`](bowser_html::ScriptHost::document_write)
    /// calls and DOM mutations land in the tree under construction, so the
    /// returned document reflects them, exactly as in a browser.
    pub fn parse_html_with_executor(
        html: &[u8],
        scripting: bool,
        executor: &mut dyn ScriptExecutor,
    ) -> (Document, QuirksMode) {
        let mut doc = Document::new();
        let quirks = {
            let mut sink = DomSink::new(&mut doc);
            bowser_html::parse_into_with_scripting_and_executor(
                html, &mut sink, scripting, executor,
            )
        };
        doc.set_encoding(bowser_html::detect_encoding(html));
        doc.set_quirks_mode(quirks);
        (doc, quirks)
    }

    /// The document's encoding (WHATWG "document encoding"): the BOM /
    /// `<meta charset>` prescan result at parse time, UTF-8 for documents
    /// built by script. Drives the URL Standard's encoding override for
    /// query percent-encoding (see [`crate::anchor`]).
    pub fn encoding(&self) -> bowser_encoding::Encoding {
        self.encoding
    }

    /// Set the document's encoding (see [`Self::encoding`]). Called by
    /// [`Self::parse_html`] from the parse-time charset detection; the
    /// HTML Standard also lets `<meta charset>` mutations and
    /// `document.charset` setters change it, which a future pass can wire
    /// here.
    pub fn set_encoding(&mut self, encoding: bowser_encoding::Encoding) {
        self.encoding = encoding;
    }

    /// The document's quirks mode (see the [`Document::quirks_mode`]
    /// field): stamped by [`Self::parse_html`] /
    /// [`Self::parse_html_with_executor`] from the doctype, `NoQuirks`
    /// for script-built documents. Layout and style read this instead
    /// of re-deriving the mode, so the mode survives from parse to
    /// layout input through every [`Document`] carrier (loader,
    /// navigation, script executor) with no per-site threading.
    pub fn quirks_mode(&self) -> QuirksMode {
        self.quirks_mode
    }

    /// Set the document's quirks mode (see [`Self::quirks_mode`]).
    /// Parse entry points call this; embedders that build a document
    /// by other means (e.g. a re-parse that reuses a document) use it
    /// to keep the field in sync with the doctype they installed.
    pub fn set_quirks_mode(&mut self, quirks_mode: QuirksMode) {
        self.quirks_mode = quirks_mode;
    }

    /// The realm tag of this document, used to scope MutationObserver
    /// notification hooks (see [`mutation_notify`]).
    pub fn tag(&self) -> u32 {
        self.tag
    }

    /// The `Document` node itself (always arena index 0).
    pub fn root(&self) -> NodeId {
        NodeId {
            index: 0,
            doc: self.tag,
        }
    }

    /// The first element child of the document node (the `<html>` element
    /// in a parsed document), if any.
    pub fn document_element(&self) -> Option<NodeId> {
        let mut cursor = self.node(self.root()).first_child;
        while let Some(n) = cursor {
            if matches!(self.kind(n), NodeKind::Element(_)) {
                return Some(n);
            }
            cursor = self.node(n).next_sibling;
        }
        None
    }

    /// Create an HTML-namespace element. The tag name is ASCII-lowercased,
    /// matching `document.createElement` for HTML documents.
    pub fn create_element(&mut self, tag: &str) -> NodeId {
        self.alloc(NodeKind::Element(ElementData {
            tag_name: TagName::intern_lowered(tag),
            namespace: Namespace::Html,
            attributes: Attributes::new(),
            shadow_root: None,
        }))
    }

    /// Create an element in the given namespace. The tag name is
    /// ASCII-lowercased for the HTML namespace (per DOM for HTML
    /// documents, matching `document.createElement` and the parse
    /// shim's `createElementNS`); other namespaces keep the name
    /// as-is, so foreign names like `foreignObject` survive.
    pub fn create_element_ns(&mut self, ns: Namespace, tag: &str) -> NodeId {
        let tag_name = if ns == Namespace::Html {
            TagName::intern_lowered(tag)
        } else {
            TagName::from(tag)
        };
        self.alloc(NodeKind::Element(ElementData {
            tag_name,
            namespace: ns,
            attributes: Attributes::new(),
            shadow_root: None,
        }))
    }

    /// Create a text node. Short payloads (at most
    /// [`MAX_INTERN_TEXT_LEN`] bytes) are interned per document, so
    /// repeated runs — whitespace between elements, repeated labels —
    /// share one allocation; longer payloads get their own [`Arc`].
    pub fn create_text_node(&mut self, data: &str) -> NodeId {
        let shared = self.intern_text(data);
        self.alloc(NodeKind::Text(shared))
    }

    /// Share `text` as a text-node payload: strings of at most
    /// [`MAX_INTERN_TEXT_LEN`] bytes are interned per document (one
    /// [`Arc<str>`] per distinct value), longer strings get their own
    /// [`Arc`]. Used by [`Document::create_text_node`],
    /// [`Document::set_text_content`], and the parser sink, so every text
    /// node funnels through one sharing point.
    fn intern_text(&mut self, text: &str) -> Arc<str> {
        if text.len() <= MAX_INTERN_TEXT_LEN {
            if let Some(hit) = self.text_cache.get(text) {
                return hit.clone();
            }
            if self.text_cache.len() >= TEXT_CACHE_CAP {
                // Live nodes keep their Arcs; only future sharing
                // restarts, so this is always safe.
                self.text_cache.clear();
            }
            let shared: Arc<str> = Arc::from(text);
            self.text_cache.insert(shared.clone());
            shared
        } else {
            Arc::from(text)
        }
    }

    /// Create a comment node.
    pub fn create_comment(&mut self, data: &str) -> NodeId {
        self.alloc(NodeKind::Comment(data.to_string()))
    }

    /// Create a detached document-type node.
    ///
    /// A dumb factory mirroring [`Self::create_processing_instruction`]: the
    /// JS `DOMImplementation.createDocumentType()` binding owns the argument
    /// coercion and error shapes; the crate only allocates the arena node so
    /// the parsed tree sink and script-created documents share one path.
    pub fn create_document_type(
        &mut self,
        name: &str,
        public_id: &str,
        system_id: &str,
    ) -> NodeId {
        self.alloc(NodeKind::DocumentType(DocumentTypeData {
            name: name.to_string(),
            public_id: if public_id.is_empty() {
                None
            } else {
                Some(public_id.to_string())
            },
            system_id: if system_id.is_empty() {
                None
            } else {
                Some(system_id.to_string())
            },
        }))
    }

    /// Create a detached processing-instruction node.
    ///
    /// The DOM `Document.createProcessingInstruction()` binding validates the
    /// XML Name before reaching here; the crate stays a dumb factory so a
    /// caller driving the tree sink can still mint any parsed target.
    pub fn create_processing_instruction(&mut self, target: &str, data: &str) -> NodeId {
        self.alloc(NodeKind::ProcessingInstruction {
            target: target.to_string(),
            data: data.to_string(),
        })
    }

    /// Create a detached document fragment node.
    pub fn create_document_fragment(&mut self) -> NodeId {
        self.alloc(NodeKind::DocumentFragment)
    }

    // -----------------------------------------------------------------------
    // Dirty tracking
    // -----------------------------------------------------------------------

    /// Record a mutation at `node`: the subtree rooted here needs its
    /// layout/paint output recomputed. `style` marks the mutation as
    /// style-affecting (it could change selector matching), so the
    /// embedder's style stage must re-run too.
    ///
    /// Mutations on detached subtrees are not recorded: they become
    /// visible exactly when the subtree is linked into the document, and
    /// the linking mutation records the parent then.
    fn mark_dirty(&mut self, node: NodeId, style: bool) {
        if self.owns(node) && self.is_attached(node) {
            self.dirty_subtrees.insert(node);
            self.dirty_style |= style;
        }
    }

    /// A script-driven scroll offset changed on `node` (e.g. an
    /// `Element.scrollTop` setter): the sticky constraints bake at
    /// layout time, so the next [`take_dirty`] must report layout dirt.
    /// The node itself did not mutate (no style recalc needed), only
    /// its scroll offset did.
    pub fn mark_scroll_offset_changed(&mut self, node: NodeId) {
        if self.owns(node) && self.is_attached(node) {
            self.dirty_subtrees.insert(node);
            self.scroll_offset_dirty = true;
            // `dirty_style` stays false: offset changes do not affect
            // selector matching.
        }
    }

    /// Drain the mutation dirt recorded since the last call: the roots of
    /// dirtied subtrees (each needs layout/paint recomputed) and whether
    /// any of them was style-affecting (the style stage must re-run).
    ///
    /// The embedder (see `bowser_app::tab::Tab::sync_dirty_flags`) folds
    /// this into its render-stage flags after anything that can mutate
    /// the DOM — script runs, timer callbacks, event handlers — so each
    /// mutation is accounted exactly once.
    pub fn take_dirty(&mut self) -> DirtyReport {
        DirtyReport {
            subtrees: self.dirty_subtrees.drain().collect(),
            style: std::mem::take(&mut self.dirty_style),
            style_subtrees: self.dirty_style_subtrees.drain().collect(),
            scroll_offset: std::mem::take(&mut self.scroll_offset_dirty),
        }
    }

    /// Append `child` as the last child of `parent`.
    ///
    /// If `child` already has a parent it is first removed from there
    /// (like DOM `appendChild` moving a node). Appending a node to itself,
    /// to one of its own descendants, or into its own shadow tree (a
    /// host smuggled into its own shadow fragment would form a
    /// host->shadow->host cycle) is a no-op.
    ///
    /// A [`NodeKind::DocumentFragment`] child is spliced: its children are
    /// inserted in order and the fragment is left empty, per DOM
    /// `appendChild`. Inserting into the [`NodeKind::Document`] node
    /// itself applies the DOM pre-insert validity rules (no text nodes, at
    /// most one element and one doctype, doctype before element).
    ///
    /// Fail-closed (no panics): a [`NodeId`] from another document, an
    /// out-of-range index, a [`NodeKind::Document`] child, a live
    /// shadow-root fragment ([`Document::is_shadow_root`]: splicing it
    /// would empty the shadow tree while `shadow_hosts` still maps it),
    /// or a `parent`
    /// that cannot have children ([`NodeKind::Text`],
    /// [`NodeKind::Comment`], [`NodeKind::ProcessingInstruction`], or
    /// [`NodeKind::DocumentType`] nodes, the DOM `HierarchyRequestError`
    /// analogue) makes this a no-op, as does a document-validity
    /// violation.
    pub fn append_child(&mut self, parent: NodeId, child: NodeId) {
        if !self.can_have_children(parent) || !self.owns(child) || self.is_shadow_root(child) {
            return;
        }
        let Some(expanded) = self.expand_insert_child(child) else {
            return;
        };
        let nodes = expanded.as_slice();
        // Cycle guard per inserted node; an empty fragment is a no-op.
        if nodes.iter().any(|&n| self.is_ancestor_or_self(n, parent)) {
            return;
        }
        if !self.document_insert_valid(parent, nodes, None, None) {
            return;
        }
        self.insert_nodes(parent, nodes, None);
        // Structural: the new subtree needs selector matching, and the
        // parent's boxes change. A shadow-tree insertion dirties the
        // host too (its boxes render the shadow children).
        self.mark_dirty_and_shadow_host(parent, true);
    }

    /// Remove `child` from `parent`'s children. If `child` is not currently
    /// a child of `parent`, this is a no-op.
    ///
    /// Fail-closed: [`NodeId`]s from another document (or out-of-range
    /// indexes) make this a no-op instead of panicking.
    pub fn remove_child(&mut self, parent: NodeId, child: NodeId) {
        if !self.owns(parent) || !self.owns(child) {
            return;
        }
        if self.node(child).parent == Some(parent) {
            let previous_sibling = self.node(child).prev_sibling;
            let next_sibling = self.node(child).next_sibling;
            self.unlink(child);
            self.note_detach(child);
            self.demote_top_layer_subtree(child);
            self.mark_dirty_and_shadow_host(parent, true);
            mutation_notify::notify(
                self.tag,
                mutation_notify::DomMutation::ChildList {
                    target: parent,
                    added: vec![],
                    removed: vec![child],
                    previous_sibling,
                    next_sibling,
                },
            );
        }
    }

    /// Insert `child` into `parent`'s children before `before`, or append
    /// it when `before` is `None`.
    ///
    /// If `child` already has a parent it is first removed from there (a
    /// move, like DOM `insertBefore`). Inserting a node before itself
    /// leaves it in place (the DOM algorithm re-targets the reference to
    /// the next sibling after detaching). Inserting a node into itself or
    /// into one of its own descendants is a no-op.
    ///
    /// A [`NodeKind::DocumentFragment`] child is spliced: its children are
    /// inserted in order before `before` and the fragment is left empty.
    ///
    /// Fail-closed (no panics): [`NodeId`]s from another document,
    /// out-of-range indexes, a [`NodeKind::Document`] child, a live
    /// shadow-root fragment ([`Document::is_shadow_root`], same splicing
    /// hazard as [`Document::append_child`]), a `parent`
    /// that cannot have children (the DOM `HierarchyRequestError`
    /// analogue), a `before` that is not a child of `parent` (the DOM
    /// `NotFoundError` analogue), and document-validity violations all
    /// make this a no-op.
    pub fn insert_before(&mut self, parent: NodeId, child: NodeId, before: Option<NodeId>) {
        if !self.can_have_children(parent) || !self.owns(child) || self.is_shadow_root(child) {
            return;
        }
        // Validate the reference before touching anything.
        if let Some(r) = before
            && (!self.owns(r) || self.node(r).parent != Some(parent))
        {
            return;
        }
        let Some(expanded) = self.expand_insert_child(child) else {
            return;
        };
        let nodes = expanded.as_slice();
        // Cycle guard per inserted node, same choice as `append_child`:
        // no-op, not a throw.
        if nodes.iter().any(|&n| self.is_ancestor_or_self(n, parent)) {
            return;
        }
        if !self.document_insert_valid(parent, nodes, before, None) {
            return;
        }
        // DOM pre-insert: a reference equal to the inserted node itself
        // re-targets to its next sibling (computed before any mutation).
        let reference = match before {
            Some(r) if r == child => self.node(r).next_sibling,
            other => other,
        };
        self.insert_nodes(parent, nodes, reference);
        self.mark_dirty_and_shadow_host(parent, true);
    }

    /// Replace `old_child` with `new_child` within `parent`'s children, so
    /// that `new_child` takes `old_child`'s exact position and `old_child`
    /// is detached (but stays alive, like [`Document::remove`]).
    ///
    /// If `new_child` already has a parent it is moved. Replacing a node
    /// with itself is a no-op, as is replacing into a cycle (a node into
    /// itself or one of its descendants), matching the no-op choice of
    /// [`Document::append_child`] rather than the spec's throw.
    ///
    /// A [`NodeKind::DocumentFragment`] `new_child` is spliced: its
    /// children take `old_child`'s position in order and the fragment is
    /// left empty. An empty fragment still removes `old_child`.
    ///
    /// Fail-closed (no panics): [`NodeId`]s from another document,
    /// out-of-range indexes, a [`NodeKind::Document`] `new_child`, a live
    /// shadow-root fragment ([`Document::is_shadow_root`], same splicing
    /// hazard as [`Document::append_child`]), a
    /// `parent` that cannot have children (the DOM `HierarchyRequestError`
    /// analogue), an `old_child` that is not a child of `parent` (the DOM
    /// `NotFoundError` analogue), and document-validity violations (with
    /// `old_child` excluded from the counts, since it is removed) all make
    /// this a no-op.
    pub fn replace_child(&mut self, parent: NodeId, new_child: NodeId, old_child: NodeId) {
        if !self.can_have_children(parent)
            || !self.owns(new_child)
            || !self.owns(old_child)
            || self.is_shadow_root(new_child)
        {
            return;
        }
        if self.node(old_child).parent != Some(parent) {
            return;
        }
        if new_child == old_child {
            return;
        }
        let Some(expanded) = self.expand_insert_child(new_child) else {
            return;
        };
        let nodes = expanded.as_slice();
        if nodes.iter().any(|&n| self.is_ancestor_or_self(n, parent)) {
            return;
        }
        if !self.document_insert_valid(parent, nodes, Some(old_child), Some(old_child)) {
            return;
        }
        // The replacement takes `old_child`'s exact slot: capture its next
        // sibling as the reference, detach it, then insert. (`old_child`
        // cannot be one of the new nodes: it is parent's child, they are
        // the new child's.)
        //
        // Per the DOM replace algorithm, if the reference node is itself
        // being moved into `old_child`'s slot (replacing `old` with its
        // next sibling `new`), the insertion detaches it first, so
        // retarget past it to its own next sibling (captured before any
        // mutation); otherwise `link_before` would run on a detached
        // reference.
        let mut reference = self.node(old_child).next_sibling;
        if reference == Some(new_child) {
            reference = self.node(new_child).next_sibling;
        }
        let old_prev = self.node(old_child).prev_sibling;
        // The removal record's nextSibling is the old child's successor
        // in the pre-mutation tree — not the retargeted insertion point.
        let old_next = self.node(old_child).next_sibling;
        self.unlink(old_child);
        self.note_detach(old_child);
        self.demote_top_layer_subtree(old_child);
        mutation_notify::notify(
            self.tag,
            mutation_notify::DomMutation::ChildList {
                target: parent,
                added: vec![],
                removed: vec![old_child],
                previous_sibling: old_prev,
                next_sibling: old_next,
            },
        );
        self.insert_nodes(parent, nodes, reference);
        self.mark_dirty_and_shadow_host(parent, true);
    }

    /// Detach `node` from its parent, if it has one.
    ///
    /// The node itself stays alive and addressable (matching DOM
    /// `ChildNode.remove()` semantics): [`Document::kind`] still works on
    /// it, its own children are untouched, and it can be re-inserted
    /// elsewhere. Detached nodes, the document root, and [`NodeId`]s from
    /// another document are no-ops.
    pub fn remove(&mut self, node: NodeId) {
        if !self.owns(node) {
            return;
        }
        let parent = self.node(node).parent;
        if let Some(p) = parent {
            let previous_sibling = self.node(node).prev_sibling;
            let next_sibling = self.node(node).next_sibling;
            self.unlink(node);
            self.note_detach(node);
            self.demote_top_layer_subtree(node);
            mutation_notify::notify(
                self.tag,
                mutation_notify::DomMutation::ChildList {
                    target: p,
                    added: vec![],
                    removed: vec![node],
                    previous_sibling,
                    next_sibling,
                },
            );
            self.mark_dirty_and_shadow_host(p, true);
        }
    }

    /// Clone `node`. With `deep = true` the whole subtree is copied
    /// (payloads cloned, structure preserved); with `deep = false` only the
    /// node itself is copied and the clone has no children. A `clonable`
    /// shadow root is copied for the node itself and, with `deep = true`,
    /// for every descendant host too, per WHATWG DOM "clone a node" (the
    /// shadow-root copy step is not conditioned on `deep`); a non-clonable
    /// shadow root is dropped. The clone is always detached, even when
    /// `node` is attached, matching DOM `cloneNode`.
    ///
    /// Iterative, so adversarially deep subtrees cannot overflow the stack.
    ///
    /// Fail-closed: a [`NodeId`] from another document (or an out-of-range
    /// index) yields a fresh empty [`NodeKind::DocumentFragment`] instead
    /// of panicking.
    pub fn clone_node(&mut self, node: NodeId, deep: bool) -> NodeId {
        if !self.owns(node) {
            return self.alloc(NodeKind::DocumentFragment);
        }
        let mut kind = self.node(node).kind.clone();
        // The shadow-root copy step applies even to a shallow clone:
        // `cloneNode(false)` copies a `clonable` shadow tree.
        let shadow_fragment = self.maybe_clone_shadow_root(&mut kind);
        let clone = self.alloc(kind);
        if let Some(fragment) = shadow_fragment {
            self.shadow_hosts.insert(fragment, clone);
        }
        if !deep {
            return clone;
        }
        self.clone_subtree_into(node, clone);
        clone
    }

    /// Iteratively clone the children of `src` into `dst` (payloads cloned,
    /// structure preserved). Every cloned host's shadow root goes through
    /// [`Document::maybe_clone_shadow_root`], so hosts nested inside a
    /// shadow tree are copied along with it.
    ///
    /// Iterative; safe on adversarially deep trees. The work stack is the
    /// reused [`Document::clone_stack`] scratch, taken/cleared/restored on
    /// every call like [`Document::flag_stack`]; a nested call (a shadow
    /// copy inside a clone walk) finds the field taken and falls back to a
    /// fresh `Vec`, so the steady-state path never allocates.
    fn clone_subtree_into(&mut self, src: NodeId, dst: NodeId) {
        let mut stack = std::mem::take(&mut self.clone_stack);
        stack.push((src, dst));
        while let Some((s, d)) = stack.pop() {
            let mut cursor = self.node(s).first_child;
            while let Some(k) = cursor {
                let mut kind = self.node(k).kind.clone();
                let shadow_fragment = self.maybe_clone_shadow_root(&mut kind);
                let nk = self.alloc(kind);
                if let Some(fragment) = shadow_fragment {
                    self.shadow_hosts.insert(fragment, nk);
                }
                self.link_last(d, nk);
                stack.push((k, nk));
                cursor = self.node(k).next_sibling;
            }
        }
        stack.clear();
        self.clone_stack = stack;
    }

    /// If `kind` is an element hosting a `clonable` shadow root, copy the
    /// whole shadow tree into a fresh unlinked fragment and point the
    /// cloned element at it, carrying over `mode`, `delegates_focus`, and
    /// `clonable` (slot assignment is out of scope: there is no `<slot>`
    /// support). A non-clonable shadow root, like a missing one, is
    /// dropped; the clone never aliases the original's shadow fragment.
    ///
    /// Returns the fresh fragment when one was created, so the caller
    /// can register it in [`Document::shadow_hosts`] against the clone
    /// that owns it.
    ///
    /// The fragment stays unlinked and its children keep `attached =
    /// false`, so cloned shadow content is out of reach of light-DOM
    /// traversal and of the id index (attached elements only), exactly
    /// like the parse-time shadow fragment.
    fn maybe_clone_shadow_root(&mut self, kind: &mut NodeKind) -> Option<NodeId> {
        // Take the root first: the borrow of `kind` must end before the
        // allocating `clone_subtree_into` call below.
        let shadow = match kind {
            NodeKind::Element(data) => data.shadow_root.take()?,
            _ => return None,
        };
        if !shadow.clonable {
            return None;
        }
        let fragment = self.alloc(NodeKind::DocumentFragment);
        self.clone_subtree_into(shadow.root, fragment);
        if let NodeKind::Element(data) = kind {
            data.shadow_root = Some(ShadowRootData {
                mode: shadow.mode,
                delegates_focus: shadow.delegates_focus,
                clonable: shadow.clonable,
                root: fragment,
            });
        }
        Some(fragment)
    }

    /// Set the node's text content, matching DOM `textContent`.
    ///
    /// For [`NodeKind::Element`] and [`NodeKind::DocumentFragment`] nodes,
    /// all children are removed and replaced with a single new text node
    /// holding `text` (nothing is appended when `text` is empty). For
    /// [`NodeKind::Text`], [`NodeKind::Comment`], and
    /// [`NodeKind::ProcessingInstruction`] nodes, the character data is set
    /// in place. For [`NodeKind::Document`] and [`NodeKind::DocumentType`]
    /// nodes this is a deliberate no-op, matching the DOM `textContent`
    /// setter which does nothing on those node types. A [`NodeId`] from
    /// another document is likewise a no-op.
    pub fn set_text_content(&mut self, node: NodeId, text: &str) {
        if !self.owns(node) {
            return;
        }
        if matches!(
            self.kind(node),
            NodeKind::Element(_) | NodeKind::DocumentFragment
        ) {
            let mut removed = Vec::new();
            let mut cursor = self.node(node).first_child;
            while let Some(k) = cursor {
                cursor = self.node(k).next_sibling;
                removed.push(k);
                self.unlink(k);
                self.note_detach(k);
                self.demote_top_layer_subtree(k);
            }
            let added = if text.is_empty() {
                Vec::new()
            } else {
                let t = self.create_text_node(text);
                self.link_last(node, t);
                vec![t]
            };
            if !removed.is_empty() || !added.is_empty() {
                mutation_notify::notify(
                    self.tag,
                    mutation_notify::DomMutation::ChildList {
                        target: node,
                        added,
                        removed,
                        previous_sibling: None,
                        next_sibling: None,
                    },
                );
            }
            // Structural (children went away; `:has()` matching on
            // ancestors can change), but the element's own matching does
            // not depend on the new text.
            self.mark_dirty_and_shadow_host(node, true);
            return;
        }
        // Text nodes share payloads via interning (see
        // `set_text_node_data`); everything else falls through to the
        // in-place match below.
        if matches!(self.kind(node), NodeKind::Text(_)) {
            self.set_text_node_data(node, text);
            return;
        }
        let mut old_value: Option<String> = None;
        let changed = match &mut self.node_mut(node).kind {
            NodeKind::Text(_) => {
                // Shared payloads: check-then-intern needs the `&mut`
                // borrow released first, so text nodes are handled in the
                // branch below instead.
                unreachable!("text nodes handled above")
            }
            NodeKind::Comment(t) => {
                if *t == text {
                    false
                } else {
                    old_value = Some(t.to_string());
                    *t = text.to_string();
                    true
                }
            }
            NodeKind::ProcessingInstruction { data, .. } => {
                if *data == text {
                    false
                } else {
                    old_value = Some(data.to_string());
                    *data = text.to_string();
                    true
                }
            }
            // Document and DocumentType: the DOM textContent setter is a
            // no-op on these node types.
            NodeKind::Document | NodeKind::DocumentType(_) => false,
            NodeKind::Element(_) | NodeKind::DocumentFragment => unreachable!(),
        };
        if changed {
            // Character data only: no selector matches on text, so the
            // style stage stays clean — layout and paint re-run.
            self.mark_dirty_and_shadow_host(node, false);
            mutation_notify::notify(
                self.tag,
                mutation_notify::DomMutation::CharacterData {
                    target: node,
                    old_value,
                },
            );
        }
    }

    /// Set the character data of a [`NodeKind::Text`] node, sharing the
    /// new payload through [`Document::intern_text`]. Setting identical
    /// text is a no-op (no dirty marking), matching the old behavior.
    /// The style stage re-runs only when the write toggles the node's
    /// emptiness (`:empty` matches on exactly that transition).
    /// Split out of [`Document::set_text_content`]: interning needs `&mut
    /// self` while the payload borrow is live, so the check runs first on
    /// a shared borrow.
    fn set_text_node_data(&mut self, node: NodeId, text: &str) {
        let (same, toggles_empty) = match self.kind(node) {
            NodeKind::Text(t) => (t.as_ref() == text, t.is_empty() != text.is_empty()),
            _ => return,
        };
        if same {
            return;
        }
        let old_value = if mutation_notify::any_installed() {
            match self.kind(node) {
                NodeKind::Text(t) => Some(t.to_string()),
                _ => unreachable!(),
            }
        } else {
            None
        };
        let shared = self.intern_text(text);
        if let NodeKind::Text(t) = &mut self.node_mut(node).kind {
            *t = shared;
        }
        // Character data only — except that `:empty` (and through it
        // `:not(:empty)` / `:has()`) toggles on exactly the empty <->
        // non-empty transition, which can restyle boxes outside this
        // subtree. Only the toggle re-runs the style stage; a content
        // change that keeps emptiness is layout/paint only.
        self.mark_dirty_and_shadow_host(node, toggles_empty);
        mutation_notify::notify(
            self.tag,
            mutation_notify::DomMutation::CharacterData {
                target: node,
                old_value,
            },
        );
    }

    /// Replace the children of `el` with the parsed fragment `html` (the
    /// DOM `innerHTML` setter).
    ///
    /// The fragment is parsed with [`bowser_html::parse_fragment`] using
    /// the element itself as the context element (per the WHATWG fragment
    /// parsing algorithm): `<p>one<p>two` becomes two paragraphs,
    /// entities decode, `<tr>` children of a `<table>` stay in the table,
    /// and `<template>` contents land in a [`NodeKind::DocumentFragment`]
    /// child per the module convention. When `el` is itself a `<template>`
    /// element the parsed nodes land in its contents fragment instead
    /// (the fragment is created when absent; a pre-existing one is
    /// cleared and refilled, never detached), matching the WHATWG
    /// `innerHTML` setter. The previous children are detached (like
    /// [`Document::remove`]) and the id index is maintained across the
    /// swap.
    ///
    /// Fail-closed: a [`NodeId`] from another document, an out-of-range
    /// index, or an `el` that cannot have children (the DOM
    /// `HierarchyRequestError` analogue, same rule as
    /// [`Document::append_child`]) makes this a no-op.
    pub fn set_inner_html(&mut self, el: NodeId, html: &str) {
        if !self.can_have_children(el) {
            return;
        }
        // WHATWG `innerHTML` setter: when the context element is a
        // `<template>`, the fragment's nodes land in the template's
        // contents fragment rather than as direct children of the
        // template (this crate's template-contents convention; see the
        // module docs).
        let target = if self.is_html_template(el) {
            self.template_contents_fragment(el)
        } else {
            el
        };
        let mut removed = Vec::new();
        let mut cursor = self.node(target).first_child;
        while let Some(k) = cursor {
            cursor = self.node(k).next_sibling;
            removed.push(k);
            self.unlink(k);
            self.note_detach(k);
            self.demote_top_layer_subtree(k);
        }
        // The fragment algorithm takes the element as its context (tag,
        // namespace, and attributes drive the initial insertion mode and
        // foreign-content dispatch: `<annotation-xml
        // encoding="text/html">` is only an HTML integration point when
        // its attributes are visible to the parser); for non-elements
        // there is no tag, and body is the sensible default.
        let (tag, ns, attrs) = match self.kind(el) {
            NodeKind::Element(data) => (
                data.tag_name.clone(),
                data.namespace.clone(),
                data.attributes
                    .iter()
                    .map(|a| (a.name.clone(), a.value.clone()))
                    .collect::<Vec<(AttrName, String)>>(),
            ),
            _ => (
                TagName::from("body"),
                Namespace::Html,
                Vec::<(AttrName, String)>::new(),
            ),
        };
        let context = HtmlElement {
            tag,
            ns,
            attrs,
            children: Vec::new(),
            template_contents: None,
            shadow_root: None,
            loc: None,
        };
        // Direct sink: the fragment parser drives `DomSink` rooted at
        // `target`, building the arena with no intermediate owned tree.
        // Id indexing is left to `note_attach_if_attached` below (the
        // sink's insert-if-absent would be wrong for ids colliding with
        // the rest of the document).
        self.parse_fragment_into(target, &context, html);
        let mut added = Vec::new();
        let mut cursor = self.node(target).first_child;
        while let Some(k) = cursor {
            added.push(k);
            cursor = self.node(k).next_sibling;
        }
        if !removed.is_empty() || !added.is_empty() {
            mutation_notify::notify(
                self.tag,
                mutation_notify::DomMutation::ChildList {
                    target,
                    added,
                    removed,
                    previous_sibling: None,
                    next_sibling: None,
                },
            );
        }
        self.note_attach_if_attached(target);
        // The subtree was rebuilt wholesale: matching and boxes change.
        self.mark_dirty_and_shadow_host(el, true);
    }

    /// Parse `html` as a fragment with `context` and build the resulting
    /// nodes under the (detached) `target` node, driving `DomSink`
    /// directly with no intermediate owned tree. Shared by
    /// [`Document::set_inner_html`] and [`Document::set_outer_html`].
    fn parse_fragment_into(&mut self, target: NodeId, context: &HtmlElement, html: &str) {
        let mut sink = DomSink::with_root(&mut *self, target);
        bowser_html::parse_fragment_into(html.as_bytes(), context, &mut sink);
        drop(sink);
    }

    /// The template-contents fragment of an HTML `<template>` element, if
    /// it has one. General descendant traversal skips the fragment child
    /// of a `<template>`; use this to reach the contents directly, then
    /// traverse from the returned fragment normally. Returns `None` for
    /// non-`template` elements and for foreign ids (fail-closed).
    pub fn template_contents(&self, template: NodeId) -> Option<NodeId> {
        if !self.is_html_template(template) {
            return None;
        }
        let mut cursor = self.try_node(template)?.first_child;
        while let Some(k) = cursor {
            if matches!(self.kind(k), NodeKind::DocumentFragment) {
                return Some(k);
            }
            cursor = self.node(k).next_sibling;
        }
        None
    }

    /// The declarative shadow root attached to `host` by the parser
    /// (`<template shadowrootmode>`; WHATWG HTML 13.2.6.4.7), if any.
    /// Traverse from the returned [`ShadowRootData::root`] fragment to see
    /// the shadow children; the fragment is not linked as a light-DOM
    /// child, so general traversal never crosses into it.
    pub fn shadow_root(&self, host: NodeId) -> Option<&ShadowRootData> {
        match self.kind(host) {
            NodeKind::Element(data) => data.shadow_root.as_ref(),
            _ => None,
        }
    }

    /// Imperatively attach a shadow root to `host` (the DOM
    /// `Element.attachShadow({ mode })` step). Allocates an unlinked
    /// [`NodeKind::DocumentFragment`] — shadow content stays out of
    /// reach of light-DOM traversal, exactly like the parser's
    /// declarative shadow root — records it on the host, and registers
    /// the fragment→host mapping (see [`Document::shadow_host_for`]).
    ///
    /// Returns `None` (the bindings surface this as a `TypeError`, the
    /// `InvalidStateError` analogue) when `host` is not an element or
    /// already hosts a shadow root. `delegates_focus` and `clonable`
    /// are `false`: no other init-dict members are supported in this
    /// wave.
    ///
    /// Deliberately not implemented here (documented follow-ups):
    /// slotting (`<slot>`), `:host` selectors, style scoping, and event
    /// retargeting.
    pub fn attach_shadow_root(&mut self, host: NodeId, mode: ShadowRootMode) -> Option<NodeId> {
        let already = self.element_data(host)?.shadow_root.is_some();
        if already {
            return None;
        }
        let fragment = self.alloc(NodeKind::DocumentFragment);
        // `element_data_mut` cannot fail: `element_data` just proved
        // `host` is an element, and nothing ran between.
        if let Some(data) = self.element_data_mut(host) {
            data.shadow_root = Some(ShadowRootData {
                mode,
                delegates_focus: false,
                clonable: false,
                root: fragment,
            });
        }
        self.shadow_hosts.insert(fragment, host);
        // The host's boxes now render the shadow children (see
        // `bowser_layout`'s child collection), so the host subtree is
        // style/layout dirty. (The helper also covers a host nested
        // inside another shadow tree.)
        self.mark_dirty_and_shadow_host(host, true);
        Some(fragment)
    }

    /// The shadow host when `node` is a shadow-root fragment or sits
    /// inside one, `None` otherwise. The fragment is unlinked, so a
    /// plain parent walk ends at it; the
    /// [`Document::shadow_hosts`](Self::shadow_hosts) map closes the
    /// loop back to the host. Used for snap-target retargeting (a
    /// shadow-descendant snap area reports its host). Fail-closed on
    /// foreign ids.
    pub fn shadow_host_for(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = Some(node);
        while let Some(n) = cursor {
            if let Some(&host) = self.shadow_hosts.get(&n) {
                return Some(host);
            }
            cursor = self.parent(n);
        }
        None
    }

    /// True when `node` is a live shadow-root fragment. The bindings
    /// reject inserting such a node as a child anywhere (the DOM
    /// `HierarchyRequestError` analogue), and so do
    /// [`Document::append_child`]/[`Document::insert_before`]/
    /// [`Document::replace_child`] (no-op): splicing the fragment would
    /// otherwise empty the shadow tree while `shadow_hosts` still maps
    /// it. Fail-closed on foreign ids.
    pub fn is_shadow_root(&self, node: NodeId) -> bool {
        self.shadow_hosts.contains_key(&node)
    }

    /// [`Document::mark_dirty`] plus the shadow-host rule: mutations
    /// inside a shadow tree (whose fragment is unlinked, so plain
    /// `mark_dirty` records nothing) dirty the host as well, whose
    /// boxes render the shadow children. The lookup walks up from
    /// `node` via [`Document::shadow_host_for`], so mutations on
    /// nested shadow descendants — not just the fragment itself —
    /// dirty the outermost host.
    fn mark_dirty_and_shadow_host(&mut self, node: NodeId, style: bool) {
        self.mark_dirty(node, style);
        if let Some(host) = self.shadow_host_for(node) {
            self.mark_dirty(host, style);
        }
    }

    /// Record an attribute write at `node` as style-localized: selector
    /// matching can only have changed inside the subtree rooted here,
    /// so the embedder may restyle just this subtree (see
    /// [`DirtyReport::style_subtrees`]).
    ///
    /// Fail-closed on shadow DOM: nodes inside a shadow tree, and shadow
    /// hosts themselves, are not recorded — shadow stylesheets are not
    /// part of the embedder's audited stylesheet set, so the subtree
    /// confinement argument does not apply to them. Such writes keep the
    /// old behavior (style dirt forces the full path).
    fn mark_style_localized(&mut self, node: NodeId) {
        if self.owns(node)
            && self.is_attached(node)
            && self.shadow_host_for(node).is_none()
            && self.shadow_root(node).is_none()
        {
            self.dirty_style_subtrees.insert(node);
        }
    }

    /// True when `el` is an HTML-namespace `<template>` element, the only
    /// context whose [`Document::set_inner_html`] target is the template
    /// contents fragment rather than the element itself.
    fn is_html_template(&self, el: NodeId) -> bool {
        match self.kind(el) {
            NodeKind::Element(data) => {
                data.namespace == Namespace::Html && data.tag_name == "template"
            }
            _ => false,
        }
    }

    /// True when `child` is the template-contents [`NodeKind::DocumentFragment`]
    /// of an HTML `<template>` element `parent`. General descendant
    /// traversal (children, descendants, text, selectors, id indexing)
    /// skips crossing this edge, like the spec's template contents being
    /// out of reach; traverse from the fragment itself to see its nodes.
    /// Serialization still walks the fragment inline.
    fn is_template_contents_edge(&self, parent: NodeId, child: NodeId) -> bool {
        matches!(self.kind(child), NodeKind::DocumentFragment) && self.is_html_template(parent)
    }

    /// True when `node` sits inside an HTML `<template>`'s contents
    /// fragment (the node itself, or an ancestor chain crossing a
    /// template-to-fragment edge). Id indexing ignores such nodes.
    /// O(1): the flag is maintained incrementally by `link_last` /
    /// `link_before` / `unlink`, recomputed top-down over the affected
    /// subtree with semantics identical to the old parent-chain walk.
    /// Fail-closed on foreign ids, like the old walk.
    fn in_template_contents(&self, node: NodeId) -> bool {
        self.node(node).in_template_contents
    }

    /// The template-contents fragment child of a `<template>` element,
    /// creating it when absent. Per the module's template-contents
    /// convention there is at most one; the first
    /// [`NodeKind::DocumentFragment`] child wins.
    fn template_contents_fragment(&mut self, el: NodeId) -> NodeId {
        debug_assert!(self.is_html_template(el));
        let mut cursor = self.node(el).first_child;
        while let Some(k) = cursor {
            if matches!(self.kind(k), NodeKind::DocumentFragment) {
                return k;
            }
            cursor = self.node(k).next_sibling;
        }
        let frag = self.alloc(NodeKind::DocumentFragment);
        self.link_last(el, frag);
        frag
    }

    /// The parent node, if any. `None` for a [`NodeId`] from another
    /// document (fail-closed, no panic).
    pub fn parent(&self, node: NodeId) -> Option<NodeId> {
        self.try_node(node).and_then(|n| n.parent)
    }

    /// The child nodes, in order. Empty for a [`NodeId`] from another
    /// document (fail-closed, no panic).
    pub fn children(&self, node: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut cursor = self.try_node(node).and_then(|n| n.first_child);
        while let Some(c) = cursor {
            // Template contents are out of reach of general traversal:
            // an HTML `<template>`'s fragment child is skipped (traverse
            // from the fragment itself to see its nodes).
            if !self.is_template_contents_edge(node, c) {
                out.push(c);
            }
            cursor = self.node(c).next_sibling;
        }
        out
    }

    /// The first child node, if any, as a traversal cursor. `None` for a
    /// [`NodeId`] from another document (fail-closed, no panic).
    ///
    /// O(1), non-allocating: the counterpart of [`Document::next_sibling`].
    /// Like [`Document::children`], it skips the template-contents edge —
    /// an HTML `<template>`'s fragment child is out of reach of general
    /// traversal (traverse from the fragment itself to see its nodes) — so
    /// walking `first_child` + `next_sibling` visits exactly the nodes
    /// [`Document::children`] would return, without the per-call `Vec`.
    pub fn first_child(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.try_node(node).and_then(|n| n.first_child);
        while let Some(c) = cursor
            && self.is_template_contents_edge(node, c)
        {
            cursor = self.node(c).next_sibling;
        }
        cursor
    }

    /// The next sibling, if any. `None` for a [`NodeId`] from another
    /// document (fail-closed, no panic).
    ///
    /// O(1), non-allocating: a single arena index hop per step, so it is a
    /// valid traversal cursor together with [`Document::first_child`].
    /// Like [`Document::children`], it skips the template-contents edge —
    /// an HTML `<template>`'s fragment child is out of reach of general
    /// traversal — however the fragment is positioned among its siblings
    /// (the sink links it last, but the walk does not rely on that), so
    /// walking `first_child` + `next_sibling` visits exactly the nodes
    /// [`Document::children`] would return.
    pub fn next_sibling(&self, node: NodeId) -> Option<NodeId> {
        let parent = self.try_node(node).and_then(|n| n.parent);
        let mut cursor = self.try_node(node).and_then(|n| n.next_sibling);
        while let Some(c) = cursor
            && let Some(p) = parent
            && self.is_template_contents_edge(p, c)
        {
            cursor = self.node(c).next_sibling;
        }
        cursor
    }

    /// The previous sibling, if any. `None` for a [`NodeId`] from another
    /// document (fail-closed, no panic).
    pub fn previous_sibling(&self, node: NodeId) -> Option<NodeId> {
        self.try_node(node).and_then(|n| n.prev_sibling)
    }

    /// The node's kind (payload).
    ///
    /// Fail-closed: a [`NodeId`] from another document (or an out-of-range
    /// index) yields a linkless empty [`NodeKind::Comment`] instead of
    /// panicking, so structural queries on it stay neutral.
    pub fn kind(&self, node: NodeId) -> &NodeKind {
        &self.node(node).kind
    }

    /// Mutable access to the node's kind (payload).
    ///
    /// Test-only and crate-private: mutating `ElementData.attributes`
    /// directly would bypass the [`Document::get_element_by_id`] index, so
    /// outside code must go through [`Document::set_attribute`] /
    /// [`Document::remove_attribute`], which maintain it.
    #[cfg(test)]
    pub(crate) fn kind_mut(&mut self, node: NodeId) -> &mut NodeKind {
        &mut self.node_mut(node).kind
    }

    /// Get an attribute value. For HTML-namespace elements the lookup is
    /// ASCII case-insensitive (matching DOM `getAttribute` on HTML
    /// documents); for foreign elements it is exact.
    pub fn get_attribute(&self, el: NodeId, name: &str) -> Option<&str> {
        let data = self.element_data(el)?;
        find_attr(&data.attributes, &data.namespace, name).map(|a| a.value.as_str())
    }

    /// Match an attribute by namespace. A null namespace matches only
    /// unnamespaced attributes, compared by their *qualified* name: HTML
    /// attributes with a colon (`xlink:href`) have no prefix and no namespace,
    /// so their entire qualified name is the local name (Chrome-parity).
    fn attribute_matches_ns(a: &Attribute, namespace: Option<&str>, local_name: &str) -> bool {
        match namespace {
            Some(ns) => a.namespace == Some(ns) && a.local_name() == local_name,
            None => a.namespace.is_none() && a.name.as_str() == local_name,
        }
    }

    /// `(qualified name, localName, prefix, namespaceURI)` for an attribute.
    fn attribute_spec_parts(a: &Attribute) -> (String, String, Option<String>, Option<String>) {
        let (local, prefix) = if a.namespace.is_some() {
            (a.local_name().to_owned(), a.prefix().map(str::to_owned))
        } else {
            (a.name.as_str().to_owned(), None)
        };
        (
            a.name.as_str().to_owned(),
            local,
            prefix,
            a.namespace.map(str::to_owned),
        )
    }

    /// Get an attribute value by namespace URI and local name (the DOM
    /// `getAttributeNS` lookup). `namespace` is `None` for unnamespaced
    /// attributes; only parser-created foreign attributes (WHATWG HTML
    /// 13.2.6.1, "adjust foreign attributes") ever carry a namespace —
    /// everything from [`Document::set_attribute`] is unnamespaced.
    pub fn get_attribute_ns(
        &self,
        el: NodeId,
        namespace: Option<&str>,
        local_name: &str,
    ) -> Option<&str> {
        let data = self.element_data(el)?;
        data.attributes
            .iter()
            .find(|a| Self::attribute_matches_ns(a, namespace, local_name))
            .map(|a| a.value.as_str())
    }

    /// Return the qualified name, prefix and namespace of the attribute that
    /// [`Document::get_attribute_ns`] would find. This lets JS Attr wrappers
    /// reflect spec `name`/`localName`/`prefix`/`namespaceURI` without
    /// re-deriving the DOM's namespace rules in the binding layer.
    pub fn attribute_parts_ns(
        &self,
        el: NodeId,
        namespace: Option<&str>,
        local_name: &str,
    ) -> Option<(String, String, Option<String>, Option<String>)> {
        let data = self.element_data(el)?;
        data.attributes
            .iter()
            .find(|a| Self::attribute_matches_ns(a, namespace, local_name))
            .map(Self::attribute_spec_parts)
    }

    /// Return the qualified name, prefix and namespace of the attribute
    /// found by the ordinary [`Document::get_attribute`] lookup, including
    /// the HTML-element case fold. This is the `(name, localName, prefix,
    /// namespaceURI)` source for JS `getAttributeNode`.
    pub fn attribute_parts_by_name(
        &self,
        el: NodeId,
        name: &str,
    ) -> Option<(String, String, Option<String>, Option<String>)> {
        let data = self.element_data(el)?;
        find_attr(&data.attributes, &data.namespace, name).map(Self::attribute_spec_parts)
    }

    /// Set an attribute by `(namespace, localName)`, the DOM
    /// `setAttributeNS` write path. Bowser stores namespace URIs only for
    /// parser-created foreign attributes (XLink/XML/XMLNS), so an existing
    /// namespaced pair is updated in place and a new one is created only in
    /// those supported namespaces. Returns `false` for an unsupported
    /// namespace (the caller reports a spec-parity error).
    ///
    /// The value/index/notification bookkeeping stays in
    /// [`Document::set_attribute`]; only the namespace stamp is new here.
    pub fn set_attribute_ns(
        &mut self,
        el: NodeId,
        namespace: Option<&str>,
        qualified_name: &str,
        value: &str,
    ) -> bool {
        let local = qualified_name
            .split_once(':')
            .map_or(qualified_name, |(_, local)| local);
        if let Some((stored, _, _, _)) = self.attribute_parts_ns(el, namespace, local) {
            self.set_attribute(el, &stored, value);
            return true;
        }
        if namespace.is_none() {
            self.set_attribute(el, qualified_name, value);
            return true;
        }
        let stamped = match namespace {
            Some(XLINK_NAMESPACE) => XLINK_NAMESPACE,
            Some(XML_NAMESPACE) => XML_NAMESPACE,
            Some(XMLNS_NAMESPACE) => XMLNS_NAMESPACE,
            _ => return false,
        };
        self.set_attribute(el, qualified_name, value);
        if let Some(data) = self.element_data_mut(el) {
            // The just-pushed attribute is the last match: an unnamespaced
            // attribute with the same qualified name may predate this call.
            if let Some(a) = data
                .attributes
                .iter_mut()
                .rev()
                .find(|a| a.name.as_str() == qualified_name)
            {
                a.namespace = Some(stamped);
                return true;
            }
        }
        false
    }

    /// Remove the attribute found by `(namespace, localName)`, the DOM
    /// `removeAttributeNS` write path. Returns `false` when no such
    /// attribute is present (a spec no-op).
    pub fn remove_attribute_ns(
        &mut self,
        el: NodeId,
        namespace: Option<&str>,
        local: &str,
    ) -> bool {
        let Some((qualified, _, _, _)) = self.attribute_parts_ns(el, namespace, local) else {
            return false;
        };
        self.remove_attribute(el, &qualified);
        true
    }

    /// Set an attribute, replacing any existing one with the same name.
    /// For HTML-namespace elements the stored name is ASCII-lowercased
    /// (matching DOM `setAttribute` on HTML documents).
    ///
    /// Setting the `id` attribute updates the [`Document::get_element_by_id`]
    /// index (only when the element is in the document tree; detached
    /// elements are picked up when linked in). This is the only supported
    /// way to mutate attributes: the index is kept in sync on every call
    /// here (and on [`Document::remove_attribute`], structural ops, and
    /// parsing), so the `get_element_by_id` O(1) guarantee holds as long
    /// as attribute mutation goes through this API.
    pub fn set_attribute(&mut self, el: NodeId, name: &str, value: &str) {
        // Shared-borrow pre-pass: the namespace (for name matching) and
        // the old id's atom, resolved before the write below takes
        // `&mut self`. The atom lookup is clone-free; the old code cloned
        // the old id `String` here to escape the mutable borrow.
        let (ns, is_id, old_id_atom, old_attr_value) = match self.element_data(el) {
            Some(d) => {
                let ns = d.namespace.clone();
                let is_id = is_id_name(&ns, name);
                let old_id_atom = if is_id {
                    find_attr(&d.attributes, &ns, "id").and_then(|a| self.id_atom(&a.value))
                } else {
                    None
                };
                let old_attr_value = if mutation_notify::any_installed() {
                    find_attr(&d.attributes, &ns, name).map(|a| a.value.to_string())
                } else {
                    None
                };
                (ns, is_id, old_id_atom, old_attr_value)
            }
            None => return,
        };
        let changed: bool;
        {
            let data = match self.element_data_mut(el) {
                Some(d) => d,
                // Unreachable: the pre-pass above returned early for the
                // same `el`; kept fail-closed like the rest of this impl.
                None => return,
            };
            // Intern the stored name once: it doubles as the lookup key,
            // so the replace-or-push scan below is an integer compare on
            // the fast path (see `attr_name_matches`).
            let stored = if ns == Namespace::Html {
                // Already lowercase (or ASCII-lowercased here for HTML):
                // `intern_lowered` skips the intermediate `String` when
                // no uppercase is present.
                AttrName::intern_lowered(name)
            } else {
                // Foreign elements keep case-sensitive names as written.
                AttrName::from(name)
            };
            if let Some(a) = data
                .attributes
                .iter_mut()
                .find(|a| attr_name_matches(&ns, a, &stored, name))
            {
                if a.value == value {
                    changed = false;
                } else {
                    a.value = value.to_string();
                    changed = true;
                }
            } else {
                // `set_attribute` stays unnamespaced: even a qualified
                // name like `"xlink:href"` gets no namespace URI here.
                data.attributes
                    .push(Attribute::plain(stored, value.to_string()));
                changed = true;
            }
        }
        // The id index only covers attached, non-template elements, and
        // the `id_atoms` interner is append-only (atoms are never
        // reused), so the new value is interned *only* when the index
        // actually needs its atom: the id value changed and this element
        // is indexed. No-op rewrites, detached elements, and template
        // contents never touch the interner, so `set_attribute` on them
        // costs no permanent allocation. `changed` already encodes the
        // old-value/new-value string comparison (an unchanged id means
        // the index entry, if any, is already correct), and a missing old
        // atom means the old id was never indexed, so there is nothing
        // to drop.
        if is_id && changed && self.is_attached(el) && !self.in_template_contents(el) {
            if let Some(old) = old_id_atom {
                self.note_id_loss(old, el);
            }
            let new_id_atom = self.intern_id(value);
            self.note_id_gain(new_id_atom, el);
        }
        if changed {
            // w86fix B1: a fresh `open` write on a dialog
            // records its show order (covers `show()` /
            // `showModal()`, which route through here, the
            // IDL `open` setter, and shim adoption; a
            // no-op rewrite — `changed == false` — keeps
            // the original sequence).
            if name.eq_ignore_ascii_case("open") && self.is_dialog_element(el) {
                let seq = self.next_dialog_show_seq;
                self.next_dialog_show_seq = seq.wrapping_add(1).max(1);
                self.dialog_show_seq.insert(el, seq);
            }
            // Attribute selectors (`[data-x]`, `[data-x="v"]`, ...) can
            // match any attribute, so every attribute write can change
            // selector matching: the style stage re-runs. Boxes can
            // change too (and the element always repaints). The write's
            // restyle scope is additionally recorded as subtree-local
            // (see `mark_style_localized`); the embedder checks the
            // stylesheet precondition before using it.
            self.mark_dirty_and_shadow_host(el, true);
            self.mark_style_localized(el);
            let stored_name = if ns == Namespace::Html {
                name.to_ascii_lowercase()
            } else {
                name.to_string()
            };
            mutation_notify::notify(
                self.tag,
                mutation_notify::DomMutation::Attributes {
                    target: el,
                    name: stored_name,
                    old_value: old_attr_value,
                },
            );
        }
    }

    /// Remove an attribute by name. No-op if the element has no such attribute.
    ///
    /// Removing the `id` attribute updates the
    /// [`Document::get_element_by_id`] index.
    pub fn remove_attribute(&mut self, el: NodeId, name: &str) {
        self.remove_attribute_inner(el, name, false);
    }

    /// Remove an attribute like [`Document::remove_attribute`],
    /// except that removing `open` from a dialog does NOT
    /// demote it from the top layer (the modal flag is still
    /// cleared). Only [`Document::close_dialog_deferred`] uses
    /// this: the demotion it skips is replaced by an exit
    /// retention, so a plain call here would leak a top-layer
    /// member — never call it from any other path.
    fn remove_attribute_retaining_top_layer(&mut self, el: NodeId, name: &str) {
        self.remove_attribute_inner(el, name, true);
    }

    fn remove_attribute_inner(&mut self, el: NodeId, name: &str, retain_top_layer: bool) {
        // Shared-borrow pre-pass (see `set_attribute`): the removed id's
        // atom, clone-free.
        let (ns, removed_id_atom, old_attr_value) = match self.element_data(el) {
            Some(d) => {
                let ns = d.namespace.clone();
                let removed = if is_id_name(&ns, name) {
                    find_attr(&d.attributes, &ns, "id").and_then(|a| self.id_atom(&a.value))
                } else {
                    None
                };
                let old_attr_value = if mutation_notify::any_installed() {
                    find_attr(&d.attributes, &ns, name).map(|a| a.value.to_string())
                } else {
                    None
                };
                (ns, removed, old_attr_value)
            }
            None => return,
        };
        let removed_any: bool;
        {
            let data = match self.element_data_mut(el) {
                Some(d) => d,
                // Unreachable: the pre-pass above returned early for the
                // same `el`; kept fail-closed like the rest of this impl.
                None => return,
            };
            let before = data.attributes.len();
            // Intern the query once so the scan is an integer compare on
            // the fast path (`attr_name_matches`).
            let query = if ns == Namespace::Html {
                AttrName::intern_lowered(name)
            } else {
                AttrName::from(name)
            };
            data.attributes
                .retain(|a| !attr_name_matches(&ns, a, &query, name));
            removed_any = data.attributes.len() != before;
        }
        if let Some(atom) = removed_id_atom
            && self.is_attached(el)
            && !self.in_template_contents(el)
        {
            self.note_id_loss(atom, el);
        }
        if removed_any {
            // Removing the `popover` attribute while open hides the
            // popover (HTML "popover attribute changed" step).
            if name.eq_ignore_ascii_case("popover") {
                self.remove_from_top_layer(el);
            }
            // Removing the `open` attribute from a dialog closes it
            // as far as state goes (w81 phase 2): a modal dialog
            // leaves the top layer and loses its modal flag, so it
            // can never linger as an invisible top-layer member.
            // No `close` event fires here — that event is fired
            // only by [`Document::close_dialog`] (the spec warns
            // that toggling `open` directly skips the event, and
            // direct attribute removal is the same shape).
            // The retaining variant (deferred close only) keeps
            // the top-layer membership: the caller replaces the
            // demotion with an exit retention immediately after.
            if name.eq_ignore_ascii_case("open") && self.is_dialog_element(el) {
                self.dialog_modal.remove(&el);
                // w86fix B1: closing drops the show-order
                // sequence, so a later re-show gets a fresh
                // one (a retained deferred close routes
                // through here too).
                self.dialog_show_seq.remove(&el);
                if !retain_top_layer {
                    self.remove_from_top_layer(el);
                }
            }
            // As in `set_attribute`: any attribute can take part in
            // selector matching, so removal re-runs the style stage.
            // The removal's restyle scope is subtree-local like a write.
            self.mark_dirty_and_shadow_host(el, true);
            self.mark_style_localized(el);
            let stored_name = if ns == Namespace::Html {
                name.to_ascii_lowercase()
            } else {
                name.to_string()
            };
            mutation_notify::notify(
                self.tag,
                mutation_notify::DomMutation::Attributes {
                    target: el,
                    name: stored_name,
                    old_value: old_attr_value,
                },
            );
        }
    }

    /// Drop every top-layer member in the subtree rooted at `root`
    /// (the root itself included). Removal methods and the subtree
    /// clears (`set_text_content`, `set_inner_html`) call this after
    /// unlinking: per HTML, removing a top-layer element from its
    /// document removes it from the top layer (and therefore unmatches
    /// `:popover-open` and re-applies the UA `overlay: none` rule).
    /// Moves deliberately do NOT go through here: `insert_nodes`
    /// detaches before re-linking, and a popover moved within its
    /// document stays in the top layer.
    fn demote_top_layer_subtree(&mut self, root: NodeId) {
        if self.top_layer.is_empty() && self.exit_retained.is_empty() {
            return;
        }
        let mut stack = vec![root];
        let mut members = Vec::new();
        while let Some(n) = stack.pop() {
            // Retained nodes count too: removing a subtree
            // removes its retentions with it (per HTML,
            // removing a top-layer element from its document
            // removes it from the top layer — retention is no
            // exception, it is top-layer rendering).
            if self.top_layer.contains(&n) || self.exit_retained.contains_key(&n) {
                members.push(n);
            }
            let mut child = self.first_child(n);
            while let Some(c) = child {
                stack.push(c);
                child = self.next_sibling(c);
            }
        }
        for n in members {
            // A demoted dialog loses its modal flag with its
            // top-layer membership (w81 phase 2): a removed modal
            // dialog that is reinserted comes back non-modal, like
            // a removed popover comes back hidden.
            self.dialog_modal.remove(&n);
            self.remove_from_top_layer(n);
        }
    }

    /// The top layer, in promotion order. Live members only:
    /// exit-retained elements (see [`Document::is_exit_retained`])
    /// are NOT in this slice — they are closed, so Escape,
    /// focus-trap, and stacking queries that walk this slice
    /// must not see them — but they DO count for
    /// [`Document::is_in_top_layer`] and therefore for cascade
    /// and paint. Callers that need the paint/render order
    /// including retentions use
    /// [`Document::top_layer_with_retained`].
    pub fn top_layer(&self) -> &[NodeId] {
        &self.top_layer
    }

    /// The top layer in promotion order, with unexpired
    /// exit-retained elements interleaved by their original
    /// promotion sequence (w82fix Whole-M7): a retained
    /// element paints at the position it held when live, never
    /// above a live member promoted after it, and the order is
    /// deterministic across runs (the old shape appended
    /// retentions in `HashMap` iteration order after all live
    /// members, which inverted a retained dialog below a
    /// still-live popover and varied run to run). Paint uses
    /// this for its top-layer pass and backdrop collection.
    /// A live member with no recorded sequence (unreachable:
    /// every push assigns one) sorts last, preserving the old
    /// append behavior for that case rather than dropping it.
    pub fn top_layer_with_retained(&self) -> Vec<NodeId> {
        let now = Instant::now();
        let mut ordered: Vec<(u64, NodeId)> = self
            .top_layer
            .iter()
            .map(|&n| (self.top_layer_seq.get(&n).copied().unwrap_or(u64::MAX), n))
            .collect();
        for (&n, r) in &self.exit_retained {
            if r.expires > now && !self.top_layer.contains(&n) {
                ordered.push((r.seq, n));
            }
        }
        // Stable sort: equal sequences (unreachable in
        // practice — sequences are unique per promotion) keep
        // live-before-retained insertion order.
        ordered.sort_by_key(|(seq, _)| *seq);
        ordered.into_iter().map(|(_, n)| n).collect()
    }

    /// The earliest expiry among unexpired exit retentions,
    /// if any (w82fix Whole-M1): the windowed event loop arms
    /// a wakeup at this instant so an idle page repaints
    /// promptly when the last retention lapses, instead of
    /// leaving an overlay-only element visible until the next
    /// unrelated event. `None` when no retention is live.
    pub fn earliest_exit_retention_expiry(&self) -> Option<Instant> {
        let now = Instant::now();
        self.exit_retained
            .values()
            .filter(|r| r.expires > now)
            .map(|r| r.expires)
            .min()
    }

    /// True when any live top-layer member or any unexpired
    /// exit retention exists. Paint's per-box top-layer gates
    /// use this instead of `top_layer().is_empty()`, so a
    /// retained dialog with an empty live top layer still gets
    /// its paint-last pass and backdrop. Cheap when no
    /// retention exists (the map is empty on the fast path).
    pub fn has_top_layer_or_retained(&self) -> bool {
        !self.top_layer.is_empty()
            || (!self.exit_retained.is_empty()
                && self
                    .exit_retained
                    .values()
                    .any(|r| r.expires > Instant::now()))
    }

    /// True when `node` is currently in the top layer.
    /// An unexpired exit retention counts: the element is
    /// closed but still rendering as top-layer until its exit
    /// transition finishes, so cascade (the UA `overlay: none`
    /// exemption, `:popover-open`) and paint treat it as
    /// top-layer. Expired retentions do not count.
    pub fn is_in_top_layer(&self, node: NodeId) -> bool {
        self.top_layer.contains(&node) || self.is_exit_retained(node)
    }

    /// True when `node` is retained for an exit transition
    /// that has not yet expired (wall clock, read-only: no
    /// timer or mutation is involved, so `&self` queries can
    /// evaluate expiry). Also the cascade hook: the Styler
    /// asks this to suppress the UA `dialog:not([open])`
    /// `display: none` rule for retained dialogs.
    pub fn is_exit_retained(&self, node: NodeId) -> bool {
        self.exit_retained
            .get(&node)
            .is_some_and(|r| r.expires > Instant::now())
    }

    /// Drop expired retention records. Expired records are
    /// already inert (every read checks the clock), so this is
    /// bookkeeping, not behavior: it bounds the map after many
    /// closes. Called by the `&mut` top-layer operations.
    pub fn prune_expired_exit_retentions(&mut self) {
        if self.exit_retained.is_empty() {
            return;
        }
        let now = Instant::now();
        self.exit_retained.retain(|_, r| r.expires > now);
    }

    /// Retain `node` in the top layer for an exit transition
    /// of `duration_s` seconds from now (see the field docs on
    /// `exit_retained`). The node is demoted from the live top
    /// layer first — retention, not live membership, is what
    /// keeps it rendering — and `was_modal` records whether it
    /// was a modal dialog, for `:modal` matching during
    /// retention. No-op for unknown nodes and non-positive
    /// durations. Re-opening the node cancels the retention
    /// (the show paths call [`Document::cancel_exit_retention`]).
    pub fn retain_top_layer_for_exit(&mut self, node: NodeId, duration_s: f64, was_modal: bool) {
        if !self.owns(node) || !duration_s.is_finite() || duration_s <= 0.0 {
            return;
        }
        // Capture the promotion sequence BEFORE the demotion
        // below: the direct vec edit must not clear the
        // sequence map (see the `top_layer_seq` field docs),
        // and a caller that already demoted through its own
        // direct edit (`hide_popover_deferred`) still finds
        // its sequence here. A node with no recorded sequence
        // (unreachable for the live-member callers) gets a
        // fresh one, so it sorts after existing members
        // rather than colliding with sequence 0.
        let seq = match self.top_layer_seq.get(&node).copied() {
            Some(seq) => seq,
            None => {
                let seq = self.next_top_layer_seq;
                self.next_top_layer_seq = seq.wrapping_add(1);
                self.top_layer_seq.insert(node, seq);
                seq
            }
        };
        self.prune_expired_exit_retentions();
        // Direct vec edit, NOT `remove_from_top_layer`: that
        // method cancels retentions, which would erase the
        // record inserted below (and drops the sequence this
        // record must carry).
        if self.top_layer.contains(&node) {
            self.top_layer.retain(|n| *n != node);
            self.mark_dirty(node, true);
        }
        self.exit_retained.insert(
            node,
            ExitRetention {
                expires: Instant::now() + Duration::from_secs_f64(duration_s),
                was_modal,
                seq,
            },
        );
        self.mark_dirty(node, true);
    }

    /// Cancel any exit retention for `node` (re-show during
    /// an exit transition, or an explicit demotion). The node
    /// keeps whatever live top-layer state it has; this only
    /// drops the retention record.
    pub fn cancel_exit_retention(&mut self, node: NodeId) {
        self.exit_retained.remove(&node);
    }

    /// The exit-transition duration stored for `node` at show
    /// time (see the field docs on
    /// [`Document::exit_transition_durations`]), if any.
    /// Read-only: the consumer takes it (see
    /// [`Document::take_stored_exit_duration`]) so it is
    /// never reused for a later incarnation.
    pub fn stored_exit_duration(&self, node: NodeId) -> Option<f64> {
        self.exit_transition_durations.get(&node).copied()
    }

    /// Store `node`'s exit-transition duration, measured at
    /// show time by the caller (the JS bindings, after a
    /// successful show, with their grace already included).
    /// A non-finite or non-positive duration clears any
    /// stored value instead: there is no exit transition to
    /// defer, and a stale positive value must not survive a
    /// re-show whose style no longer transitions.
    pub fn store_exit_duration(&mut self, node: NodeId, duration_s: f64) {
        if !self.owns(node) {
            return;
        }
        if duration_s.is_finite() && duration_s > 0.0 {
            self.exit_transition_durations.insert(node, duration_s);
        } else {
            self.exit_transition_durations.remove(&node);
        }
    }

    /// Take (remove and return) `node`'s stored exit
    /// duration, if any. Dismissal paths consume the value
    /// exactly once: a deferred demotion is built from it,
    /// and a synchronous demotion has no use for it — either
    /// way the next show re-measures and re-stores.
    pub fn take_stored_exit_duration(&mut self, node: NodeId) -> Option<f64> {
        self.exit_transition_durations.remove(&node)
    }

    /// Promote `node` to the top layer (append, deduped). Callers
    /// that model a spec API (`show_popover`, the parse-shim
    /// adoption) validate state first; this is the raw set operation
    /// and performs no validation beyond ownership. A real promotion
    /// dirties the document (style-affecting: `:popover-open` starts
    /// matching and the UA `overlay: none` exemption lifts), so a
    /// post-parse show repaints; a deduped no-op dirties nothing.
    /// Detached nodes record nothing (`mark_dirty` only tracks
    /// attached subtrees), so parse-time adoption stays silent until
    /// the subtree links in.
    pub fn promote_to_top_layer(&mut self, node: NodeId) {
        if self.owns(node) && !self.top_layer.contains(&node) {
            // A fresh sequence on every real push (see the
            // `top_layer_seq` field docs): a re-show after a
            // demotion — including a re-show that cancels a
            // retention — paints topmost again.
            let seq = self.next_top_layer_seq;
            self.next_top_layer_seq = seq.wrapping_add(1);
            self.top_layer_seq.insert(node, seq);
            self.top_layer.push(node);
            self.mark_dirty(node, true);
        }
    }

    /// Remove `node` from the top layer, if present. A real demotion
    /// dirties the document like a promotion (style-affecting, for
    /// the same reason); removing a non-member is a no-op that
    /// dirties nothing. Demotions of already-detached subtrees
    /// (see [`Document::demote_top_layer_subtree`]) record nothing,
    /// since the nodes are no longer attached. An explicit
    /// demotion also cancels any exit retention for the node:
    /// retention is a rendering grace period for a close/hide,
    /// not a second membership — anything that deliberately
    /// demotes the element ends it (the retention creator,
    /// [`Document::retain_top_layer_for_exit`], edits the vec
    /// directly for exactly this reason). Cancelling a
    /// retention is itself a state change (the element stops
    /// rendering as top-layer), so it dirties even when the
    /// node was not a live member — a retained-only demotion
    /// used to cancel silently and leave the next paint
    /// reading a stale tree.
    pub fn remove_from_top_layer(&mut self, node: NodeId) {
        let had_retention = self.exit_retained.remove(&node).is_some();
        // The one place a sequence dies with its membership:
        // the retention creators' direct vec edits must NOT
        // come here (they would erase the sequence the
        // retention record needs to carry).
        self.top_layer_seq.remove(&node);
        if self.top_layer.contains(&node) {
            self.top_layer.retain(|n| *n != node);
            self.mark_dirty(node, true);
        } else if had_retention {
            self.mark_dirty(node, true);
        }
    }

    /// The element's `popover` attribute state, or `None` when the
    /// attribute is absent. Per HTML the attribute is enumerated
    /// with invalid-value default `auto`: an empty value, an unknown
    /// value, and `auto` all mean [`PopoverState::Auto`].
    pub fn popover_state(&self, node: NodeId) -> Option<PopoverState> {
        let value = self.get_attribute(node, "popover")?;
        Some(match value.to_ascii_lowercase().as_str() {
            "manual" => PopoverState::Manual,
            "hint" => PopoverState::Hint,
            _ => PopoverState::Auto,
        })
    }

    /// True when `node` is a shown popover: it carries a `popover`
    /// attribute and is in the top layer. This is exactly what
    /// `:popover-open` matches.
    pub fn is_popover_open(&self, node: NodeId) -> bool {
        self.popover_state(node).is_some() && self.is_in_top_layer(node)
    }

    /// `HTMLElement.showPopover()`: promote to the top layer.
    /// A successful show dirties the document (style-affecting), so
    /// a post-parse show repaints; failed shows dirty nothing.
    /// `NotSupported` when the element has no `popover` attribute,
    /// `InvalidState` when it is not connected or already showing.
    /// Showing an `auto` popover closes every other open `auto`
    /// popover that is not an ancestor of this one (HTML "topmost
    /// popover ancestor" rule, simplified to the ancestor chain:
    /// `manual`/`hint` popovers are never auto-closed, and an
    /// `auto` popover nested inside another stays open).
    /// Modal dialogs are NEVER auto-close victims, even when
    /// they carry `popover=auto` (w84fix C10): the spec's
    /// showing auto popover list contains only top-layer
    /// elements whose opened-in-popover-mode is `auto`, and a
    /// dialog shown via `showModal` was never opened in popover
    /// mode (its opened-in-popover-mode is null) — so the
    /// "hide all popovers until" step that closes victims
    /// never touches it. The old filter (attribute state only)
    /// victimised modal dialogs, demoting them out of the top
    /// layer while leaving `dialog_modal` and the `open`
    /// attribute in place: a stranded dialog that still
    /// matched `:modal`, fired no `close`, and could never be
    /// re-shown (`showModal` throws while `open` is set).
    /// A dialog shown via `showPopover` (not modal) IS a
    /// legitimate victim and is still closed here.
    /// Returns the auto-closed set, in live promotion order:
    /// the caller fires a `toggle` event (`open` -> `closed`)
    /// for each, since this method itself fires nothing. An
    /// exit-retained `auto` popover is also demoted by the
    /// show (its retention ends, dirtied like any demotion),
    /// because a retained popover still renders as open and
    /// the new popover must not stack above a closing one —
    /// but it is NOT returned here (w85fix): its `toggle`
    /// already fired at hide time (retention delays rendering
    /// only), so returning it would fire a second
    /// `open` -> `closed` toggle and silently end retention
    /// twice. Modal dialogs are excluded from both victim
    /// lists (w84fix C10, above).
    /// A live victim
    /// with a stored exit duration is not demoted
    /// synchronously: it is retained for that duration
    /// (its `toggle` still fires now, at close time, like a
    /// script hide's), so its exit transition renders;
    /// victims without a stored duration demote at once.
    pub fn show_popover(&mut self, node: NodeId) -> Result<Vec<NodeId>, PopoverError> {
        let state = self.popover_state(node).ok_or(PopoverError::NotSupported)?;
        if !self.is_attached(node) {
            return Err(PopoverError::InvalidState);
        }
        // Re-showing during an exit transition cancels it: the
        // retention is dropped BEFORE the already-showing
        // check, or a retained popover (which still counts as
        // top-layer via `is_in_top_layer`) could never re-show.
        self.cancel_exit_retention(node);
        if self.is_in_top_layer(node) {
            return Err(PopoverError::InvalidState);
        }
        let mut closed: Vec<NodeId> = Vec::new();
        if state == PopoverState::Auto {
            self.prune_expired_exit_retentions();
            let ancestors = self.ancestors(node);
            let live: Vec<NodeId> = self
                .top_layer
                .iter()
                .copied()
                .filter(|n| {
                    *n != node
                        && !ancestors.contains(n)
                        && self.popover_state(*n) == Some(PopoverState::Auto)
                        // w84fix C10: a modal dialog is not in the
                        // spec's showing auto popover list (it was
                        // never opened in popover mode), so it is
                        // never a victim — demoting it would strand
                        // its modal flag and `open` attribute.
                        && !self.is_dialog_modal(*n)
                })
                .collect();
            let mut retained: Vec<NodeId> = self
                .exit_retained
                .keys()
                .copied()
                .filter(|n| {
                    *n != node
                        && !ancestors.contains(n)
                        && self.popover_state(*n) == Some(PopoverState::Auto)
                        // w84fix C10: same exclusion for retained
                        // victims — a retained modal dialog is
                        // already closed, and its retention record
                        // (`was_modal`) keeps `is_dialog_modal`
                        // true, so it must not be re-closed as a
                        // popover victim either.
                        && !self.is_dialog_modal(*n)
                })
                .collect();
            // HashMap order is arbitrary; arena order keeps
            // the returned set (and therefore event order)
            // deterministic.
            retained.sort_by_key(|n| n.index());
            for n in live {
                closed.push(n);
                match self.take_stored_exit_duration(n) {
                    Some(d) if d > 0.0 => {
                        let was_modal = self.dialog_modal.contains(&n);
                        self.retain_top_layer_for_exit(n, d, was_modal);
                    }
                    _ => self.remove_from_top_layer(n),
                }
            }
            for n in retained {
                // w85fix: end the retention, but do NOT
                // return the victim — its toggle fired at
                // hide time (see the method docs above).
                self.remove_from_top_layer(n);
            }
        }
        // Via the set op, so the show dirties the document (and the
        // auto-closed others above were dirtied by their removals).
        self.promote_to_top_layer(node);
        Ok(closed)
    }

    /// `HTMLElement.hidePopover()`: demote from the top layer.
    /// Hiding a shown popover dirties the document (style-affecting).
    /// `NotSupported` when the element has no `popover` attribute;
    /// hiding a popover that is not showing is a no-op (the spec's
    /// hide algorithm returns early there, it does not throw).
    /// Reconciled retention rule (w82 fixpaths): an
    /// exit-retained popover counts as hidden for API purposes
    /// — it is already closed, only its paint lingers — so
    /// hiding it is a no-op that must NOT end the retention.
    /// Only a live top-layer member is demoted here; ending a
    /// retention is a show's job (re-show cancels it), a
    /// removal's job, or expiry's job.
    /// Modal guard (w85): a LIVE modal dialog throws
    /// [`PopoverError::ModalDialog`] instead of demoting —
    /// demoting it would strand `dialog_modal` and `open`
    /// outside the top layer with no `close` event (the w84fix
    /// C10 strand, via a different entry point). The guard
    /// sits AFTER the retention no-op on purpose: a retained
    /// modal dialog is already closed for API purposes, so
    /// hiding it is the retention no-op, not a throw. A modal
    /// dialog that is not a live member is likewise the
    /// not-showing no-op, not a throw. Nothing is cleared on
    /// the error path: `dialog_modal`, `open`, and top-layer
    /// membership all survive, so `close()` and a later
    /// `showModal()` still work.
    pub fn hide_popover(&mut self, node: NodeId) -> Result<(), PopoverError> {
        self.popover_state(node).ok_or(PopoverError::NotSupported)?;
        if self.is_exit_retained(node) {
            return Ok(());
        }
        if self.top_layer.contains(&node) && self.is_dialog_modal(node) {
            return Err(PopoverError::ModalDialog);
        }
        self.remove_from_top_layer(node);
        Ok(())
    }

    /// `HTMLElement.hidePopover()` with an exit transition:
    /// like [`Document::hide_popover`], except that when the
    /// popover is showing and `exit_duration_s` is positive,
    /// the demotion is deferred — the popover leaves the live
    /// top layer but stays exit-retained (rendering, with
    /// `:popover-open` still matching) until the transition
    /// finishes. A non-positive duration behaves exactly like
    /// `hide_popover`. A popover that is not a live member —
    /// already hidden, or already exit-retained — is a no-op
    /// that must NOT end an existing retention (same
    /// reconciled rule as [`Document::hide_popover`]): the old
    /// fall-through to `remove_from_top_layer` silently
    /// cancelled the retention it was supposed to leave alone.
    /// Callers measure `exit_duration_s` before hiding (see
    /// `bowser_js::transition::exit_transition_duration`).
    pub fn hide_popover_deferred(
        &mut self,
        node: NodeId,
        exit_duration_s: f64,
    ) -> Result<(), PopoverError> {
        self.popover_state(node).ok_or(PopoverError::NotSupported)?;
        if !self.top_layer.contains(&node) {
            return Ok(());
        }
        // w85 modal guard, same ordering as `hide_popover`:
        // the not-live no-op above already covers a retained
        // modal dialog (retained members are not live), so a
        // live member reaching here that is modal throws
        // instead of being retained as a closing popover.
        if self.is_dialog_modal(node) {
            return Err(PopoverError::ModalDialog);
        }
        if exit_duration_s <= 0.0 {
            self.remove_from_top_layer(node);
            return Ok(());
        }
        let was_modal = self.dialog_modal.contains(&node);
        // Direct vec edit (see `retain_top_layer_for_exit`):
        // `remove_from_top_layer` would cancel the retention
        // inserted below.
        self.top_layer.retain(|n| *n != node);
        self.mark_dirty(node, true);
        self.retain_top_layer_for_exit(node, exit_duration_s, was_modal);
        Ok(())
    }

    /// `HTMLElement.togglePopover(force)`: show when hidden, hide
    /// when showing, returning whether the popover is open after the
    /// call plus the auto-closed set from any show branch (see
    /// [`Document::show_popover`]: the caller fires a `toggle`
    /// event for each auto-closed popover, and for the target
    /// itself exactly when its visibility changed). A forced
    /// direction that already holds is a no-op that returns
    /// the forced state without touching validity (so
    /// `togglePopover(false)` on a hidden non-popover returns
    /// `false`); otherwise this delegates to
    /// [`Document::show_popover`] / [`Document::hide_popover`] and
    /// propagates their errors — including the w85 modal guard:
    /// a forced-false or bare toggle on a live modal dialog
    /// delegates to `hide_popover` and therefore throws
    /// [`PopoverError::ModalDialog`] with the dialog intact,
    /// and the caller fires no `toggle` event on that error
    /// path (the bindings return before dispatch). A
    /// forced-true toggle on a live member is a no-op that
    /// returns `true` and never reaches the hide branch, so it
    /// does not throw. Reconciled retention rule (w82
    /// fixpaths, same as [`Document::hide_popover`]): an
    /// exit-retained popover is hidden for API purposes, so
    /// `togglePopover(false)` on it and a bare toggle on it
    /// are both no-ops that leave the retention alone — the
    /// bare toggle does NOT hide it (and therefore does not
    /// end the retention), it reports `false` while the paint
    /// still renders the exit. An explicit open —
    /// `togglePopover(true)`, or a show — is the one direction
    /// that re-opens a retained popover: it cancels the
    /// retention and promotes, keyed on live membership (not
    /// `is_popover_open`, which also reads true for a retained
    /// popover).
    pub fn toggle_popover(
        &mut self,
        node: NodeId,
        force: Option<bool>,
    ) -> Result<(bool, Vec<NodeId>), PopoverError> {
        match force {
            Some(true) if self.top_layer.contains(&node) => Ok((true, Vec::new())),
            Some(false) if !self.is_popover_open(node) => Ok((false, Vec::new())),
            // Retained: already hidden for API purposes.
            Some(false) if self.is_exit_retained(node) => Ok((false, Vec::new())),
            Some(true) => {
                let closed = self.show_popover(node)?;
                Ok((true, closed))
            }
            Some(false) => {
                self.hide_popover(node)?;
                Ok((false, Vec::new()))
            }
            None => {
                if self.is_exit_retained(node) {
                    Ok((false, Vec::new()))
                } else if self.is_popover_open(node) {
                    self.hide_popover(node)?;
                    Ok((false, Vec::new()))
                } else {
                    let closed = self.show_popover(node)?;
                    Ok((true, closed))
                }
            }
        }
    }

    /// [`Document::toggle_popover`] with an exit transition:
    /// identical, except live hide branches use
    /// [`Document::hide_popover_deferred`] with
    /// `exit_duration_s`, and the retained no-op rule above
    /// applies: a bare or forced-false toggle on a retained
    /// popover leaves the retention alone; a forced-true
    /// toggle re-shows it (live-membership key, like the sync
    /// path). The w85 modal guard is inherited the same way:
    /// live hide branches throw [`PopoverError::ModalDialog`].
    pub fn toggle_popover_deferred(
        &mut self,
        node: NodeId,
        force: Option<bool>,
        exit_duration_s: f64,
    ) -> Result<(bool, Vec<NodeId>), PopoverError> {
        match force {
            Some(true) if self.top_layer.contains(&node) => Ok((true, Vec::new())),
            Some(false) if !self.is_popover_open(node) => Ok((false, Vec::new())),
            Some(false) if self.is_exit_retained(node) => Ok((false, Vec::new())),
            Some(true) => {
                let closed = self.show_popover(node)?;
                Ok((true, closed))
            }
            Some(false) => {
                self.hide_popover_deferred(node, exit_duration_s)?;
                Ok((false, Vec::new()))
            }
            None => {
                if self.is_exit_retained(node) {
                    Ok((false, Vec::new()))
                } else if self.is_popover_open(node) {
                    self.hide_popover_deferred(node, exit_duration_s)?;
                    Ok((false, Vec::new()))
                } else {
                    let closed = self.show_popover(node)?;
                    Ok((true, closed))
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Dialog API (HTML §4.11.4, w81 phase 2)
    // ------------------------------------------------------------------

    /// True when `node` is an HTML-namespace `dialog` element.
    /// A foreign-namespace element named `dialog` is not one: the
    /// dialog API is an HTML-element API, like `showPopover`'s
    /// `popover` attribute is an HTML attribute.
    pub fn is_dialog_element(&self, node: NodeId) -> bool {
        match self.element_data(node) {
            Some(d) => {
                d.namespace == Namespace::Html && d.tag_name.as_str().eq_ignore_ascii_case("dialog")
            }
            None => false,
        }
    }

    /// True when `node` is a dialog carrying the `open` attribute.
    /// This is the dialog's open state: it covers dialogs opened
    /// via `show()` / `showModal()`, dialogs written with a bare
    /// `open` attribute in markup, and dialogs whose `open` IDL
    /// attribute was set directly — all three render open (UA
    /// `dialog[open]` rule), and all three are what `:open`
    /// matches. It deliberately does NOT require top-layer
    /// membership: a non-modal dialog is open without ever being
    /// promoted.
    pub fn is_dialog_open(&self, node: NodeId) -> bool {
        self.is_dialog_element(node) && self.has_attribute(node, "open")
    }

    /// Mirror the host's current keyboard focus (see the
    /// [`Document::host_focused`] field docs). Called by the
    /// embedder on every focus change; the bindings never write
    /// this directly.
    pub fn set_host_focus(&mut self, focused: Option<NodeId>) {
        self.host_focused = focused;
    }

    /// Record the show-time focus snapshot for `node`: the
    /// mirrored host focus at the moment the bindings ran
    /// `show()`/`showModal()`. Called by the bindings immediately
    /// after a successful show; the embedder's sync consumes the
    /// record (see [`Document::take_dialog_show_previous`]).
    /// A later focus move cannot overwrite it — that is the
    /// point: the record is show-time, not sync-time.
    pub fn note_dialog_show(&mut self, node: NodeId) {
        self.dialog_show_previous.insert(node, self.host_focused);
    }

    /// Take the show-time focus record for `node`, if the
    /// bindings recorded one. `Some(inner)` = recorded (inner
    /// may be `None`, nothing focused at show time); `None` =
    /// no record (non-bindings show path).
    pub fn take_dialog_show_previous(&mut self, node: NodeId) -> Option<Option<NodeId>> {
        self.dialog_show_previous.remove(&node)
    }

    /// Drain the dialog show/close journal (see
    /// [`DialogFocusEvent`]). The journal is empty after the
    /// call, so a second sync replays nothing.
    pub fn take_dialog_focus_events(&mut self) -> Vec<DialogFocusEvent> {
        std::mem::take(&mut self.dialog_focus_events)
    }

    /// True when `node` is a modal dialog: open via `showModal`
    /// (or adopted as modal from the parse shim) and not since
    /// demoted. This is exactly what `:modal` matches. A modal
    /// dialog retained for its exit transition also matches:
    /// it is closed (`open` is gone) but still rendering as a
    /// modal top-layer element until the transition finishes,
    /// so the UA `dialog:modal` rules (fixed centering,
    /// `overlay: auto`, backdrop dim) must keep applying —
    /// without this arm the retained dialog would render as a
    /// non-modal absolute box and lose its backdrop.
    pub fn is_dialog_modal(&self, node: NodeId) -> bool {
        (self.is_dialog_open(node) && self.dialog_modal.contains(&node))
            || (self.is_exit_retained(node)
                && self.exit_retained.get(&node).is_some_and(|r| r.was_modal))
    }

    /// The dialog's computed closed-by state (WHATWG HTML
    /// §4.11.4, w85): the `closedby` attribute lowercased —
    /// `any` / `closerequest` / `none` — with the Auto state
    /// (missing or invalid value, including the
    /// near-miss spelling `closedrequest`) resolving to
    /// Close Request for a modal dialog and None otherwise.
    /// Non-dialogs report None (no close watcher to gate).
    /// `close()` and `requestClose()` IGNORE this value (the
    /// spec says so explicitly for `requestClose`, and
    /// `close()` is a developer close in all states); it
    /// gates only user-initiated closes — Escape (close
    /// requests) and light-dismiss (Any only).
    pub fn computed_closed_by(&self, node: NodeId) -> ClosedBy {
        if !self.is_dialog_element(node) {
            return ClosedBy::None;
        }
        let explicit = match self.get_attribute(node, "closedby") {
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "any" => Some(ClosedBy::Any),
                "closerequest" => Some(ClosedBy::CloseRequest),
                "none" => Some(ClosedBy::None),
                _ => None,
            },
            None => None,
        };
        match explicit {
            Some(state) => state,
            None => {
                if self.is_dialog_modal(node) {
                    ClosedBy::CloseRequest
                } else {
                    ClosedBy::None
                }
            }
        }
    }

    /// True when `node` is in an open state for `:open` matching:
    /// an open dialog, a shown popover, or an open `details`
    /// element (Selectors 4 `:open` covers all three; the popover
    /// case is why popover tests assert `matches(':open')`).
    pub fn is_open_element(&self, node: NodeId) -> bool {
        if self.is_dialog_open(node) || self.is_popover_open(node) {
            return true;
        }
        match self.element_data(node) {
            Some(d) => {
                d.namespace == Namespace::Html
                    && d.tag_name.as_str().eq_ignore_ascii_case("details")
                    && self.has_attribute(node, "open")
            }
            None => false,
        }
    }

    /// The dialog's `returnValue`: the value last passed to
    /// [`Document::close_dialog`] or set through the IDL accessor,
    /// `""` when neither has happened. Always `""` for
    /// non-dialogs (fail-closed, like the other dialog queries).
    pub fn dialog_return_value(&self, node: NodeId) -> &str {
        if !self.is_dialog_element(node) {
            return "";
        }
        self.dialog_return_values
            .get(&node)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Set a dialog's `returnValue` through the IDL accessor path.
    /// No-op for non-dialogs. Does not open, close, or fire
    /// anything: setting `returnValue` alone is observable only
    /// on the next read (or the next `close()` without an
    /// argument, which keeps the stored value).
    pub fn set_dialog_return_value(&mut self, node: NodeId, value: &str) {
        if self.is_dialog_element(node) {
            self.dialog_return_values.insert(node, value.to_string());
        }
    }

    /// Record a parse-time dialog show in show order (w86fix B1):
    /// assign `node` the next show sequence, so a dialog shown by
    /// a mid-parse script sorts by show order in
    /// [`Document::escape_targets`] exactly like a production
    /// `show()` / `showModal()` (whose `open` write records the
    /// sequence in [`Document::set_attribute`]). Called by the
    /// parse-shim adoption, in show order, for dialogs still open
    /// at install; no-op for non-dialogs and for dialogs without
    /// `open` (already closed mid-parse). A re-show after close
    /// gets a fresh sequence because close drops the entry (see
    /// `remove_attribute_inner`).
    pub fn adopt_dialog_show_seq(&mut self, node: NodeId) {
        if self.is_dialog_open(node) {
            let seq = self.next_dialog_show_seq;
            self.next_dialog_show_seq = seq.wrapping_add(1).max(1);
            self.dialog_show_seq.insert(node, seq);
        }
    }

    /// Mark `node` as a modal dialog without validating state:
    /// the raw set operation behind parse-shim adoption and the
    /// style-rebuild promotion (both validate first — the node
    /// is a dialog, carries `open`, and is being promoted to the
    /// top layer). Callers modelling a spec API use
    /// [`Document::show_dialog_modal`], not this.
    pub fn mark_dialog_modal(&mut self, node: NodeId) {
        if self.is_dialog_element(node) {
            self.dialog_modal.insert(node);
        }
    }

    /// `HTMLDialogElement.show()`: open non-modally. Sets the
    /// `open` attribute and nothing else — no top-layer
    /// promotion, no modal flag (a shown dialog renders via the
    /// UA `dialog[open]` rule, not the top layer).
    /// `NotSupported` when the element is not a dialog,
    /// `InvalidState` when it is not connected or already open
    /// (an `open` attribute from markup counts as open here, so
    /// `show()` on a `<dialog open>` throws, per spec).
    /// Returns the open `auto` popovers this show hid (w85
    /// show-time rule, Chrome 155 probe RESULTS.md §2a:
    /// showing a dialog — modal or not — closes open auto
    /// popovers before any click, so a modal-above-auto state
    /// never arises at click time): the caller fires a
    /// `toggle` event (`open` -> `closed`) for each, in the
    /// returned order. The order is top-layer (promotion)
    /// order, matching [`Document::show_popover`]'s victim
    /// order; exit-retained victims are demoted silently
    /// and never returned (w85fix, their toggle already
    /// fired at hide time), and ancestors of the dialog
    /// are never victims (w85fix, Chrome probe 2 Q3).
    /// The dialog itself is never a victim (a dialog shown
    /// via `showPopover` then `showModal` keeps its own
    /// popover membership until the modal promotion moves
    /// it), and modal dialogs are never victims (w84fix C10).
    pub fn show_dialog(&mut self, node: NodeId) -> Result<Vec<NodeId>, DialogError> {
        if !self.is_dialog_element(node) {
            return Err(DialogError::NotSupported);
        }
        if !self.is_attached(node) || self.is_dialog_open(node) {
            return Err(DialogError::InvalidState);
        }
        // Re-showing during an exit transition cancels it.
        self.cancel_exit_retention(node);
        let closed = self.hide_open_auto_popovers_except(node);
        self.set_attribute(node, "open", "");
        self.dialog_focus_events
            .push(DialogFocusEvent::Shown { node, modal: false });
        Ok(closed)
    }

    /// Hide every open `auto` popover except `except` (the
    /// dialog being shown), except ancestors of `except`
    /// (w85fix, mirroring [`Document::show_popover`]: a
    /// dialog nested inside an open auto coexists with it —
    /// Chrome probe 2 Q3 leaves the ancestor auto open for
    /// both `show()` and `showModal()`), and except modal
    /// dialogs (C10), in the same shape as
    /// [`Document::show_popover`]'s victim handling: live
    /// victims in top-layer order, returned so the caller
    /// fires their `toggle` now; a live victim with a stored
    /// exit duration is retained for that duration (its
    /// `toggle` still fires now, at close time), the rest
    /// demote at once. An exit-retained victim's retention
    /// ends here (a show re-opens the layer, it does not
    /// stack above a closing popover) but it is NOT
    /// returned (w85fix): its `toggle` already fired at hide
    /// time, and returning it would fire a second
    /// `open` -> `closed` toggle. Retained-dual corner,
    /// decided explicitly (w85fix): a dialog dual closed
    /// via `close()` (not via a popover hide) retains with
    /// `was_modal=false` and never fired a popover `toggle`
    /// at hide time — so the blanket exclusion would drop
    /// its toggle entirely. The fix is at close time, not
    /// at retention end: the bindings fire the dual's
    /// popover `toggle` when `close()` / `requestClose()`
    /// closes a live popover member, matching the codebase
    /// rule that the event fires now and retention delays
    /// rendering only. A retention-end toggle would fire
    /// late (or never, if the retention simply expires),
    /// so it is not used.
    fn hide_open_auto_popovers_except(&mut self, except: NodeId) -> Vec<NodeId> {
        self.prune_expired_exit_retentions();
        let ancestors = self.ancestors(except);
        let live: Vec<NodeId> = self
            .top_layer
            .iter()
            .copied()
            .filter(|n| {
                *n != except
                    && !ancestors.contains(n)
                    && self.popover_state(*n) == Some(PopoverState::Auto)
                    && !self.is_dialog_modal(*n)
            })
            .collect();
        let mut retained: Vec<NodeId> = self
            .exit_retained
            .keys()
            .copied()
            .filter(|n| {
                *n != except
                    && !ancestors.contains(n)
                    && self.popover_state(*n) == Some(PopoverState::Auto)
                    && !self.is_dialog_modal(*n)
            })
            .collect();
        retained.sort_by_key(|n| n.index());
        let mut closed: Vec<NodeId> = Vec::new();
        for n in live {
            closed.push(n);
            match self.take_stored_exit_duration(n) {
                Some(d) if d > 0.0 => {
                    let was_modal = self.dialog_modal.contains(&n);
                    self.retain_top_layer_for_exit(n, d, was_modal);
                }
                _ => self.remove_from_top_layer(n),
            }
        }
        for n in retained {
            // w85fix: end the retention, but do NOT return
            // the victim — its toggle fired at hide time.
            self.remove_from_top_layer(n);
        }
        closed
    }

    /// `HTMLDialogElement.showModal()`: open modally. Sets the
    /// `open` attribute, promotes to the top layer, and marks the
    /// dialog modal. Same errors as [`Document::show_dialog`].
    /// Focus handling (previously-focused element, focus move
    /// and restore) is deliberately NOT here: the DOM has no
    /// view of window focus, so the window owns it — it diffs
    /// the tab document's live top layer against its focus
    /// stack once per script pump (w82, see
    /// `bowser_app::window`'s focus sync), and the Tab trap
    /// there confines sequential navigation while modal.
    /// Returns the open `auto` popovers this show hid, like
    /// [`Document::show_dialog`] (same w85 show-time rule).
    pub fn show_dialog_modal(&mut self, node: NodeId) -> Result<Vec<NodeId>, DialogError> {
        if !self.is_dialog_element(node) {
            return Err(DialogError::NotSupported);
        }
        if !self.is_attached(node) || self.is_dialog_open(node) {
            return Err(DialogError::InvalidState);
        }
        // Re-showing during an exit transition cancels it.
        self.cancel_exit_retention(node);
        let closed = self.hide_open_auto_popovers_except(node);
        self.set_attribute(node, "open", "");
        self.dialog_modal.insert(node);
        // Move to the end, not just promote: a dialog already in
        // the top layer as a popover keeps its old position under
        // a deduped promote, so modal promotion must demote first
        // and re-promote last, or the modal would stack below
        // members promoted after its popover show.
        self.remove_from_top_layer(node);
        self.promote_to_top_layer(node);
        self.dialog_focus_events
            .push(DialogFocusEvent::Shown { node, modal: true });
        Ok(closed)
    }

    /// `HTMLDialogElement.close(returnValue)`: close the dialog.
    /// Returns `true` when the dialog was open and is now closed
    /// (the bindings fire the `close` event exactly then);
    /// returns `false` — a no-op, no event — when the dialog was
    /// not open. When `return_value` is `Some`, it replaces the
    /// stored `returnValue` before closing; `None` (argument
    /// omitted) keeps the stored value. Closing removes the
    /// `open` attribute, which (via
    /// [`Document::remove_attribute`]) demotes a modal dialog
    /// from the top layer and clears its modal flag.
    /// `NotSupported` when the element is not a dialog; closing
    /// a closed dialog is NOT an error.
    pub fn close_dialog(
        &mut self,
        node: NodeId,
        return_value: Option<&str>,
    ) -> Result<bool, DialogError> {
        if !self.is_dialog_element(node) {
            return Err(DialogError::NotSupported);
        }
        if !self.is_dialog_open(node) {
            return Ok(false);
        }
        if let Some(v) = return_value {
            self.dialog_return_values.insert(node, v.to_string());
        }
        self.remove_attribute(node, "open");
        self.dialog_focus_events
            .push(DialogFocusEvent::Closed { node });
        Ok(true)
    }

    /// `HTMLDialogElement.close(returnValue)` with an exit
    /// transition (w82): like [`Document::close_dialog`], except
    /// that when the dialog is modal (in the live top layer)
    /// and `exit_duration_s` is positive, the top-layer
    /// demotion is deferred — the dialog leaves the live top
    /// layer but stays exit-retained (rendering as a modal
    /// top-layer element, with the UA `dialog:not([open])`
    /// hiding suppressed by the cascade) until the transition
    /// finishes, then drops out on the next read. The `close`
    /// event still fires at close time (the caller fires it
    /// exactly when this returns `true`, as for the sync
    /// path): retention delays rendering only, not the event
    /// or the closed state (`open` is gone immediately either
    /// way). A non-positive duration, or a non-modal dialog,
    /// behaves exactly like `close_dialog`. Callers measure
    /// `exit_duration_s` before closing (see
    /// `bowser_js::transition::exit_transition_duration`).
    pub fn close_dialog_deferred(
        &mut self,
        node: NodeId,
        return_value: Option<&str>,
        exit_duration_s: f64,
    ) -> Result<bool, DialogError> {
        if !self.is_dialog_element(node) {
            return Err(DialogError::NotSupported);
        }
        if !self.is_dialog_open(node) {
            return Ok(false);
        }
        if !self.top_layer.contains(&node) || exit_duration_s <= 0.0 {
            return self.close_dialog(node, return_value);
        }
        if let Some(v) = return_value {
            self.dialog_return_values.insert(node, v.to_string());
        }
        let was_modal = self.dialog_modal.contains(&node);
        self.dialog_focus_events
            .push(DialogFocusEvent::Closed { node });
        // Remove `open` without demoting: the demotion is what
        // retention replaces. The modal flag moves into the
        // retention record (see `retain_top_layer_for_exit`),
        // so it is cleared here like the sync path clears it.
        self.remove_attribute_retaining_top_layer(node, "open");
        self.retain_top_layer_for_exit(node, exit_duration_s, was_modal);
        Ok(true)
    }

    // ------------------------------------------------------------------
    // Light-dismiss / Escape (HTML §4.11.4 cancel, §6.12; w81 W-LD)
    // ------------------------------------------------------------------

    /// The topmost modal dialog, if any, regardless of what sits
    /// above it in the top layer. This is the focus-trap scope,
    /// not the Escape target (see [`Document::topmost_escape_target`]).
    pub fn topmost_modal_dialog(&self) -> Option<NodeId> {
        self.top_layer
            .iter()
            .rev()
            .find(|n| self.is_dialog_modal(**n))
            .copied()
    }

    /// The topmost open `popover=auto` element, if any, regardless
    /// of what sits above it in the top layer. A modal dialog
    /// carrying `popover=auto` is NOT a candidate (w84fix C10):
    /// the spec's showing auto popover list holds only elements
    /// opened in popover mode, so light-dismiss must not demote
    /// a modal dialog and strand its modal flag / `open`
    /// attribute the way the old victim filter did.
    pub fn topmost_auto_popover(&self) -> Option<NodeId> {
        self.top_layer
            .iter()
            .rev()
            .find(|n| {
                self.is_popover_open(**n)
                    && self.popover_state(**n) == Some(PopoverState::Auto)
                    && !self.is_dialog_modal(**n)
            })
            .copied()
    }

    /// Every open dialog, newest-shown first (w86fix B1,
    /// w86fix S2). Shared by [`Document::escape_targets`] and
    /// [`Document::topmost_open_dialog`] so Escape and
    /// light-dismiss agree on which dialog is topmost.
    /// Primary key is the recorded show sequence (0 for a
    /// dialog with no recorded show — markup `<dialog open>`,
    /// which sorts as oldest); the tiebreak among equal
    /// sequences is REVERSE DOCUMENT order, not the arena
    /// index — a script `insertBefore` move changes document
    /// position without changing the arena index, so keying
    /// on `n.index()` kept the pre-move order. The vec below
    /// is already in document order (`get_elements_by_tag_name`
    /// traverses in document order), so reversing it and then
    /// stable-sorting by sequence descending keeps equal-seq
    /// peers in reverse document order.
    fn open_dialogs_newest_first(&self) -> Vec<NodeId> {
        let mut dialogs: Vec<NodeId> = self
            .get_elements_by_tag_name("dialog")
            .into_iter()
            .filter(|&n| self.is_dialog_open(n))
            .collect();
        dialogs.reverse();
        dialogs.sort_by_key(|&n| {
            std::cmp::Reverse(self.dialog_show_seq.get(&n).copied().unwrap_or(0))
        });
        dialogs
    }

    /// What one Escape keyDown dismisses (Chrome 155,
    /// w86-chrome-probes RESULTS.md verdict A): EVERY escapable
    /// watcher live, in canonical order — all escapable dialogs
    /// newest-first, then every open `auto` popover
    /// newest-first (nested inner before outer). Callers run the
    /// dialog `cancel`s newest-first, then the dialog `close`s
    /// newest-first, then the auto hides+toggles newest-first.
    /// Dialog order is SHOW order (w86fix B1, Chrome A3a/A3b):
    /// a dialog shown later cancels first, whether modal or
    /// not — the open-dialogs list is setup order across
    /// kinds, so a non-modal shown after a modal cancels
    /// first, and vice versa. A `cancel` on an Escape
    /// `cancel` event cannot be prevented (Chrome 155 P2:
    /// the event is `cancelable=false`), so callers must
    /// use the non-cancelable Escape cancel path; a
    /// prevented `cancel` here is a no-op. Manual and hint popovers are
    /// never included and never block: a modal dialog below a
    /// manual popover still closes (A6), as does a non-modal
    /// dialog below one (probe 2 Q2). `closedby="none"` dialogs
    /// are never included and never block anything below them
    /// (A4/A5/A8). This is a pure query: the caller runs the
    /// `cancel` check (dialogs) and fires the events before
    /// closing/hiding.
    ///
    /// A non-modal dialog that is ALSO top-layered (a popover
    /// dual) appears once, as a dialog — the autos pass below
    /// skips every node already collected as a dialog
    /// (w86fix B2). Markup-open dialogs count identically to API-shown ones (Chrome
    /// probe 2 Q1): open-ness here is the `open` attribute,
    /// however it got set. The spec's close-watcher rule is
    /// what makes explicit `closerequest`/`any` modal-independent:
    /// only the Auto state distinguishes modal (CloseRequest)
    /// from non-modal (None); if explicit values were also
    /// modal-only, `closerequest` on a non-modal dialog would
    /// be a dead state.
    pub fn escape_targets(&self) -> Vec<EscapeTarget> {
        let escapable = |n: NodeId| {
            self.is_dialog_open(n)
                && matches!(
                    self.computed_closed_by(n),
                    ClosedBy::Any | ClosedBy::CloseRequest
                )
        };
        let mut out = Vec::new();
        // All escapable dialogs, newest-shown first
        // (w86fix B1/B2: one unified show-order pass, so a
        // dual dialog is collected exactly once).
        let mut dialog_nodes: Vec<NodeId> = Vec::new();
        for n in self.open_dialogs_newest_first() {
            if escapable(n) {
                dialog_nodes.push(n);
                out.push(if self.is_dialog_modal(n) {
                    EscapeTarget::ModalDialog(n)
                } else {
                    EscapeTarget::NonModalDialog(n)
                });
            }
        }
        // Every open auto popover, newest first; modal dialogs
        // are never in this set (w84fix C10: a modal dialog
        // carrying `popover=auto` was never opened in popover
        // mode, so it closes through the dialog arm, never the
        // popover toggle path). Nodes already collected as
        // dialogs are skipped (w86fix B2): a non-modal dual
        // (`<dialog popover=auto>` open via both `show()` and
        // `showPopover()`) closes through the dialog arm,
        // which fires its dual toggle after `close`.
        for &n in self.top_layer.iter().rev() {
            if self.is_popover_open(n)
                && self.popover_state(n) == Some(PopoverState::Auto)
                && !self.is_dialog_modal(n)
                && !dialog_nodes.contains(&n)
            {
                out.push(EscapeTarget::AutoPopover(n));
            }
        }
        out
    }

    /// The first [`Document::escape_targets`] member, if any:
    /// the single target the old single-winner Escape machinery
    /// dismissed. Kept for callers and tests that only need one
    /// target (a lone dialog, a lone popover); multi-target
    /// callers use `escape_targets` directly. Note the first
    /// member is a dialog whenever any escapable dialog is live,
    /// even with an auto popover on top — dialogs precede autos
    /// in the canonical order.
    pub fn topmost_escape_target(&self) -> Option<EscapeTarget> {
        self.escape_targets().into_iter().next()
    }

    /// The popover a press/release at `clicked` would light-dismiss,
    /// without dismissing it: the topmost `auto` popover when
    /// `clicked` is outside it. `None` (no hit: backdrop, empty
    /// area) counts as outside. w85 Chrome-backed change: the
    /// old rule additionally required the popover to be the
    /// top-layer member, so an auto below a manual popover or
    /// below a modal dialog never dismissed. Headless Chrome
    /// 155 (probe RESULTS.md §2b/§2c) dismisses the auto below
    /// a manual popover on an outside click, and dismisses an
    /// auto above a modal dialog on a click inside the dialog:
    /// light-dismiss keys off the auto-popover list and
    /// whether the click is inside the popover, not off
    /// top-layer position. The top-layer gate is therefore
    /// gone; the multi-popover form is
    /// [`Document::light_dismiss_popovers_until`]. Callers
    /// that track pointerdown/pointerup pairs (HTML §6.12.2)
    /// compare the press/release ancestors (see
    /// [`Document::popover_light_dismiss_ancestor`]) and
    /// dismiss the until-set only when they match; see
    /// [`Document::light_dismiss_popover`] for the one-shot form.
    pub fn light_dismiss_candidate(&self, clicked: Option<NodeId>) -> Option<NodeId> {
        let top = self.topmost_auto_popover()?;
        if let Some(c) = clicked
            && (c == top || self.ancestors(c).contains(&top))
        {
            return None;
        }
        Some(top)
    }

    /// The nearest open-popover ancestor-or-self of `clicked`,
    /// or `None` for a click outside every open popover — the
    /// press/release ancestor the hide-all-until algorithm
    /// compares (HTML §6.12: the popover pointerdown target).
    /// Only *showing* popovers count: a click inside a hidden
    /// popover element nested in an open auto resolves to
    /// that auto, and a click inside a hidden popover with no
    /// open ancestor resolves to outside. An exit-retained
    /// (closing) popover deliberately still counts here:
    /// [`Document::light_dismiss_popovers_until`] stops at
    /// its original position, so a click inside it shields
    /// the live autos below it (w85fix); dropping retained
    /// ancestors here would turn such a click into an
    /// outside click and hide everything instead.
    pub fn popover_light_dismiss_ancestor(&self, clicked: Option<NodeId>) -> Option<NodeId> {
        let mut current = clicked?;
        loop {
            if self.is_popover_open(current) {
                return Some(current);
            }
            current = self.parent(current)?;
        }
    }

    /// Hide-all-until for popovers (w85, HTML §6.12): every
    /// open `auto` OR `hint` popover above `ancestor` in top-layer
    /// order, returned topmost-first — the order their
    /// `toggle` events fire in. `ancestor` is the release
    /// ancestor from
    /// [`Document::popover_light_dismiss_ancestor`]: the
    /// set stops *before* it (an auto popover clicked inside
    /// survives, the autos above it hide; a manual popover
    /// clicked inside likewise stops the set, so the autos
    /// below it survive). `None` (outside every popover,
    /// or inside a non-popover element such as a dialog)
    /// hides every open auto/hint popover. Manual popovers
    /// are never in the set (explicit dismiss only). Hint
    /// popovers light-dismiss exactly like autos (w86fix P4:
    /// Chrome 155 closes a hint over a modal after the
    /// modal, same order as an auto); only ESCAPE excludes
    /// hints (no probe covers hint Escape, so
    /// [`Document::escape_targets`] stays auto-only).
    /// Modal dialogs are
    /// never in the set (w84fix C10): a modal dialog
    /// carrying `popover=auto` was never opened in popover
    /// mode, so hiding it as a popover would strand its
    /// modal flag / `open` attribute. This is a pure query:
    /// the caller hides each member (deferred, through its
    /// stored exit duration) and fires its `toggle`.
    /// w85fix: the walk runs over paint order (live members
    /// interleaved with exit-retained members at their
    /// original positions), not over the live slice alone —
    /// and only live members are ever returned. A retained
    /// ancestor therefore still stops the set at its original
    /// position: a press/release pair entirely inside a
    /// closing (retained) popover must shield the live autos
    /// below it, exactly as a click inside its live
    /// equivalent would. Excluding retained ancestors from
    /// [`Document::popover_light_dismiss_ancestor`] instead
    /// would NOT fix this: the pair would record `None` on
    /// both ends, match as an outside click, and
    /// `until(None)` would hide every live auto anyway.
    pub fn light_dismiss_popovers_until(&self, ancestor: Option<NodeId>) -> Vec<NodeId> {
        let mut out = Vec::new();
        for member in self.top_layer_with_retained().iter().rev().copied() {
            if Some(member) == ancestor {
                break;
            }
            if self.top_layer.contains(&member)
                && matches!(
                    self.popover_state(member),
                    Some(PopoverState::Auto) | Some(PopoverState::Hint)
                )
                && !self.is_dialog_modal(member)
            {
                out.push(member);
            }
        }
        out
    }

    /// The topmost open dialog (WHATWG §4.11.5's last element
    /// of the open dialogs list): the last-shown open dialog,
    /// in show order (w86fix B1) — dialogs with no recorded
    /// show (markup `<dialog open>`) fall back to document
    /// order among themselves. A dialog shown via
    /// `showPopover` alone is not open (no `open`
    /// attribute) and never counts here.
    pub fn topmost_open_dialog(&self) -> Option<NodeId> {
        self.open_dialogs_newest_first().into_iter().next()
    }

    /// The nearest open-dialog ancestor-or-self of `clicked`,
    /// or `None` for a click outside every open dialog — the
    /// press/release ancestor the dialog light-dismiss
    /// algorithm compares (HTML §4.11.5: the dialog
    /// pointerdown target). The caller maps a backdrop hit
    /// (the modal dialog node itself, coordinates outside
    /// its box) to `None` before calling, per the spec's
    /// nearest-clicked-dialog rule; this method itself is
    /// purely tree-based.
    pub fn dialog_light_dismiss_ancestor(&self, clicked: Option<NodeId>) -> Option<NodeId> {
        let mut current = clicked?;
        loop {
            if self.is_dialog_open(current) {
                return Some(current);
            }
            current = self.parent(current)?;
        }
    }

    /// The dialog a press/release at `clicked` would
    /// light-dismiss, without dismissing it: the topmost open
    /// dialog, when its computed closed-by state is Any and
    /// `clicked` is not inside it. Only the topmost dialog
    /// counts — a click inside a *different* open dialog does
    /// not shield the topmost one (spec §4.11.5 step 5
    /// returns early only when the ancestor IS the topmost
    /// dialog); a click inside the topmost dialog itself, or
    /// on a dialog whose state is not Any, dismisses nothing.
    /// The caller dismisses through the dialog's close
    /// watcher (`cancel`, preventable, then close with
    /// `returnValue` preserved) — never through the popover
    /// toggle path.
    pub fn light_dismiss_dialog_candidate(&self, clicked: Option<NodeId>) -> Option<NodeId> {
        let top = self.topmost_open_dialog()?;
        if self.computed_closed_by(top) != ClosedBy::Any {
            return None;
        }
        if self.dialog_light_dismiss_ancestor(clicked) == Some(top) {
            return None;
        }
        Some(top)
    }

    /// Light-dismiss (HTML §6.12) for a single click:
    /// hide the whole
    /// [`Document::light_dismiss_popovers_until`] set for
    /// `clicked`, in topmost-first order, and return every
    /// node hidden, topmost-first (empty when the set is
    /// empty). w85fix S1: the old shape returned only the
    /// topmost node, which made the return a trap for any
    /// caller that drove one `toggle` / focus clear from it
    /// — the other hidden members got neither. Callers
    /// that need a toggle per member iterate this vec.
    /// w85: this used to hide only the single popover
    /// [`Document::light_dismiss_candidate`] names, which
    /// diverged from production in three cases — a click
    /// inside a manual popover above an auto hid the auto
    /// below it (the until-set stops before the manual
    /// ancestor, so the auto survives), an outside
    /// click with nested autos hid only the inner one
    /// (the until-set hides every auto), and a click
    /// inside a retained auto above a live auto hid the
    /// live auto (the until-set stops at the retained
    /// ancestor's original position, so the live auto
    /// survives — the retained case only arises nested,
    /// since sibling autos victimise each other at show
    /// time). Delegating to `until()` removes all three
    /// divergences; the cases are pinned by tests below.
    /// Production window code still calls `until()`
    /// directly, not this helper: it tracks a
    /// press/release ancestor pair (HTML §6.12.2), while
    /// this helper takes a single click, so it is a test /
    /// single-click convenience, not a production path.
    /// A hide error stops the walk: the vec then holds
    /// only the prefix hidden before the error, never a
    /// member the caller must not toggle for.
    pub fn light_dismiss_popover(&mut self, clicked: Option<NodeId>) -> Vec<NodeId> {
        let ancestor = self.popover_light_dismiss_ancestor(clicked);
        let targets = self.light_dismiss_popovers_until(ancestor);
        let mut hidden = Vec::new();
        for node in targets {
            match self.hide_popover(node) {
                Ok(()) => hidden.push(node),
                Err(_) => break,
            }
        }
        hidden
    }

    /// True when the element has an attribute with the given name. Name
    /// matching follows [`Document::get_attribute`] (ASCII
    /// case-insensitive for HTML-namespace elements, exact for foreign
    /// ones). Always false for non-elements and foreign ids
    /// (fail-closed).
    pub fn has_attribute(&self, el: NodeId, name: &str) -> bool {
        self.get_attribute(el, name).is_some()
    }

    /// First element in document order whose `id` attribute equals `id`.
    ///
    /// O(1): an index is maintained on every attribute and structural
    /// mutation (attribute set/remove, node insert/remove, and parsing),
    /// so no tree walk happens here. Only elements in the document tree
    /// are indexed; detached subtrees and HTML `<template>` contents are
    /// invisible.
    pub fn get_element_by_id(&self, id: &str) -> Option<NodeId> {
        let atom = self.id_atom(id)? as usize;
        // `atom < id_index.len()` by the field invariant; indexing (not
        // `get`) keeps this at one bounds check with no second hash.
        self.id_index[atom]
    }

    /// All elements with the given tag name, in document order, as a
    /// *live* [`HtmlCollection`]: `"*"` matches every element. Tag
    /// matching is ASCII case-insensitive for HTML-namespace elements,
    /// exact for foreign elements.
    ///
    /// The collection re-runs its query on every access (one pre-order
    /// walk per access), so it reflects later DOM mutations — the old
    /// snapshot-`Vec` behavior is gone.
    ///
    /// Elements inside an HTML `<template>`'s contents fragment are not
    /// matched (template contents are out of reach, as in the spec).
    pub fn get_elements_by_tag_name(&self, tag: &str) -> HtmlCollection<'_> {
        HtmlCollection {
            doc: self,
            query: CollectionQuery::TagName(TagNameQuery::new(tag)),
        }
    }

    /// A live view over the elements whose `class` attribute contains
    /// *every* whitespace-separated name in `class_names` (the DOM
    /// `getElementsByClassName`). An empty `class_names` matches nothing.
    /// Class matching is exact and case-sensitive, per the spec; the
    /// `class` *attribute name* lookup follows
    /// [`Document::get_attribute`] (ASCII case-insensitive for
    /// HTML-namespace elements).
    ///
    /// Like [`Document::get_elements_by_tag_name`] this is live: the
    /// query re-runs on every access.
    pub fn get_elements_by_class_name(&self, class_names: &str) -> HtmlCollection<'_> {
        HtmlCollection {
            doc: self,
            query: CollectionQuery::ClassNames(
                class_names
                    .split_ascii_whitespace()
                    .map(str::to_string)
                    .collect(),
            ),
        }
    }

    /// First element in document order matching `selectors`, or `None`.
    ///
    /// Supported selector syntax: comma-separated groups; each group is a
    /// chain of compound selectors joined by the descendant (space),
    /// child (`>`), adjacent-sibling (`+`), or general-sibling (`~`)
    /// combinator. A compound selector is an optional type selector (or
    /// `*`) followed by any number of `#id`, `.class`, and `[attr]` /
    /// `[attr<op>=value]` parts in any order, e.g.
    /// `div.main > p#intro.note[data-x^="v"] + span`.
    ///
    /// A group that fails to parse is a [`SelectorParseError`] (the DOM
    /// `SyntaxError` analogue): unlike earlier versions it never silently
    /// matches nothing, and one bad group fails the whole call.
    ///
    /// Walks in document order and stops at the first hit: each element is
    /// tested right-to-left against the groups (last compound, then
    /// ancestors/siblings), so unlike
    /// [`query_selector_all`](Self::query_selector_all) no candidate sets
    /// are materialized. Comma-group semantics match `query_selector_all`
    /// (first hit across all groups).
    pub fn query_selector(&self, selectors: &str) -> Result<Option<NodeId>, SelectorParseError> {
        let mut scratch = SelectorScratch::new();
        self.query_selector_with_scratch(selectors, &mut scratch)
    }

    /// [`Document::query_selector`], reusing the caller's
    /// [`SelectorScratch`]: repeat queries against the same scratch skip
    /// re-parsing the selector string.
    pub fn query_selector_with_scratch(
        &self,
        selectors: &str,
        scratch: &mut SelectorScratch,
    ) -> Result<Option<NodeId>, SelectorParseError> {
        let groups = scratch.parse_groups_cached(selectors)?;
        let mut found = None;
        self.walk_preorder(self.root(), |n| {
            if self.node_matches_any_group(n, &groups) {
                found = Some(n);
                false
            } else {
                true
            }
        });
        Ok(found)
    }

    /// True when the element `el` matches `selectors` (the DOM
    /// `Element.matches`). Selector syntax and syntax-error behavior are
    /// the same as [`Document::query_selector`].
    ///
    /// Fail-closed: a non-element node or a [`NodeId`] from another
    /// document yields `Ok(false)`, never a panic.
    pub fn matches(&self, el: NodeId, selectors: &str) -> Result<bool, SelectorParseError> {
        let mut scratch = SelectorScratch::new();
        self.matches_with_scratch(el, selectors, &mut scratch)
    }

    /// [`Document::matches`], reusing the caller's [`SelectorScratch`]:
    /// repeat queries against the same scratch skip re-parsing the
    /// selector string.
    pub fn matches_with_scratch(
        &self,
        el: NodeId,
        selectors: &str,
        scratch: &mut SelectorScratch,
    ) -> Result<bool, SelectorParseError> {
        let groups = scratch.parse_groups_cached(selectors)?;
        Ok(self.node_matches_any_group(el, &groups))
    }

    /// The nearest ancestor-or-self element of `el` (including `el`
    /// itself) matching `selectors`, or `None` (the DOM
    /// `Element.closest`). Selector syntax and syntax-error behavior are
    /// the same as [`Document::query_selector`].
    ///
    /// The walk never crosses from an HTML `<template>`'s contents
    /// fragment to its host element: like all other general traversal,
    /// selector matching treats template contents as out of reach.
    pub fn closest(
        &self,
        el: NodeId,
        selectors: &str,
    ) -> Result<Option<NodeId>, SelectorParseError> {
        let mut scratch = SelectorScratch::new();
        self.closest_with_scratch(el, selectors, &mut scratch)
    }

    /// [`Document::closest`], reusing the caller's [`SelectorScratch`]:
    /// repeat queries against the same scratch skip re-parsing the
    /// selector string.
    pub fn closest_with_scratch(
        &self,
        el: NodeId,
        selectors: &str,
        scratch: &mut SelectorScratch,
    ) -> Result<Option<NodeId>, SelectorParseError> {
        let groups = scratch.parse_groups_cached(selectors)?;
        let mut cursor = Some(el);
        while let Some(n) = cursor {
            if self.node_matches_any_group(n, &groups) {
                return Ok(Some(n));
            }
            cursor = self.selector_parent(n);
        }
        Ok(None)
    }

    /// Parse a comma-separated selector list into groups. Every group
    /// must parse; the first failure is returned (an empty group, e.g.
    /// from a trailing comma, fails too).
    fn parse_selector_groups(selectors: &str) -> Result<Vec<Selector>, SelectorParseError> {
        selectors
            .split(',')
            .map(|g| Selector::parse(g.trim()))
            .collect()
    }

    /// The parent of `node` for selector ancestor walks: `None` when the
    /// step would cross the template-contents boundary (from a contents
    /// fragment to its `<template>` host), keeping selector matching out
    /// of reach of template contents like all other general traversal.
    fn selector_parent(&self, node: NodeId) -> Option<NodeId> {
        let p = self.node(node).parent?;
        if self.is_template_contents_edge(p, node) {
            None
        } else {
            Some(p)
        }
    }

    /// True when `el` matches at least one selector group.
    fn node_matches_any_group(&self, el: NodeId, groups: &[Selector]) -> bool {
        groups.iter().any(|g| self.node_matches_group(el, g))
    }

    /// Right-to-left single-node match for [`query_selector`](Self::query_selector):
    /// the last compound must match `el`, then each combinator is satisfied
    /// by walking outward — the parent for `>`, any ancestor for a space,
    /// the immediately preceding element sibling for `+`, any preceding
    /// element sibling for `~`. Ancestor chains never cross into a
    /// `<template>`'s contents fragment (candidates come from
    /// [`walk_preorder`](Self::walk_preorder), which never enters template
    /// contents, so no edge check is needed for them; the check lives in
    /// [`Document::selector_parent`] for the [`Document::closest`] /
    /// [`Document::matches`] paths, whose start node may sit inside
    /// template contents).
    fn node_matches_group(&self, el: NodeId, sel: &Selector) -> bool {
        if !self.element_matches(el, sel.compounds.last().unwrap()) {
            return false;
        }
        let mut node = el;
        for (i, combinator) in sel.combinators.iter().enumerate().rev() {
            let compound = &sel.compounds[i];
            match combinator {
                Combinator::Child => {
                    let Some(parent) = self.selector_parent(node) else {
                        return false;
                    };
                    if !self.element_matches(parent, compound) {
                        return false;
                    }
                    node = parent;
                }
                Combinator::Descendant => {
                    let mut ancestor = self.selector_parent(node);
                    loop {
                        let Some(a) = ancestor else {
                            return false;
                        };
                        if self.element_matches(a, compound) {
                            node = a;
                            break;
                        }
                        ancestor = self.selector_parent(a);
                    }
                }
                Combinator::NextSibling => {
                    let Some(sib) = self.prev_element_sibling_raw(node) else {
                        return false;
                    };
                    if !self.element_matches(sib, compound) {
                        return false;
                    }
                    node = sib;
                }
                Combinator::SubsequentSibling => {
                    let mut cursor = self.node(node).prev_sibling;
                    let mut hit = None;
                    while let Some(s) = cursor {
                        if matches!(self.kind(s), NodeKind::Element(_))
                            && self.element_matches(s, compound)
                        {
                            hit = Some(s);
                            break;
                        }
                        cursor = self.node(s).prev_sibling;
                    }
                    let Some(sib) = hit else {
                        return false;
                    };
                    node = sib;
                }
            }
        }
        true
    }

    /// The immediately preceding *element* sibling of `node`, via raw
    /// sibling links (no template-edge skipping: sibling combinators
    /// relate actual siblings, and the template-contents fragment is not
    /// an element so it never interferes).
    fn prev_element_sibling_raw(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.node(node).prev_sibling;
        while let Some(s) = cursor {
            if matches!(self.kind(s), NodeKind::Element(_)) {
                return Some(s);
            }
            cursor = self.node(s).prev_sibling;
        }
        None
    }

    /// The immediately following *element* sibling of `node`, via raw
    /// sibling links (see [`Document::prev_element_sibling_raw`]).
    fn next_element_sibling_raw(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.node(node).next_sibling;
        while let Some(s) = cursor {
            if matches!(self.kind(s), NodeKind::Element(_)) {
                return Some(s);
            }
            cursor = self.node(s).next_sibling;
        }
        None
    }

    /// All elements in document order matching `selectors`.
    ///
    /// See [`Document::query_selector`] for the supported syntax; a group
    /// that fails to parse is a [`SelectorParseError`], failing the whole
    /// call.
    ///
    /// Matching runs left-to-right, one linear pass per combinator step,
    /// so cost is O(nodes x compounds) per selector group rather than
    /// O(nodes x depth) as with right-to-left ancestor walking.
    ///
    /// Elements inside an HTML `<template>`'s contents fragment are not
    /// matched (template contents are out of reach, as in the spec).
    pub fn query_selector_all(&self, selectors: &str) -> Result<Vec<NodeId>, SelectorParseError> {
        let mut scratch = SelectorScratch::new();
        self.query_selector_all_with_scratch(selectors, &mut scratch)
    }

    /// [`Document::query_selector_all`], reusing the caller's
    /// [`SelectorScratch`]: repeat queries reuse the per-step candidate
    /// buffers and skip re-parsing the selector string.
    pub fn query_selector_all_with_scratch(
        &self,
        selectors: &str,
        scratch: &mut SelectorScratch,
    ) -> Result<Vec<NodeId>, SelectorParseError> {
        let groups = scratch.parse_groups_cached(selectors)?;
        if groups.len() == 1 {
            // Single group: the match already comes out in document order.
            return Ok(self.match_selector_group(&groups[0], scratch));
        }
        // Union of the groups' matches, emitted in document order. (A
        // node matching two groups appears once, as with per-node
        // filtering.)
        let mut matched = vec![false; self.nodes.len()];
        for g in groups.iter() {
            for n in self.match_selector_group(g, scratch) {
                matched[n.index()] = true;
            }
        }
        let mut out = Vec::new();
        self.walk_preorder(self.root(), |n| {
            if matched[n.index()] {
                out.push(n);
            }
            true
        });
        Ok(out)
    }

    /// First descendant of `el` (never `el` itself) matching `selectors`,
    /// in document order, or `None` (the DOM `Element.querySelector`).
    /// Comma-group semantics match [`Document::query_selector_all`]:
    /// the earliest descendant in document order matching any group,
    /// not the first group's first match. A group that fails to parse
    /// is a [`SelectorParseError`], failing the whole call even when
    /// `el` has no descendants. A node id from another document yields
    /// `Ok(None)`: [`Document::descendants`] is fail-closed there.
    pub fn query_selector_in(
        &self,
        el: NodeId,
        selectors: &str,
    ) -> Result<Option<NodeId>, SelectorParseError> {
        Ok(self
            .query_selector_all_in(el, selectors)?
            .into_iter()
            .next())
    }

    /// Every descendant of `el` (never `el` itself) matching `selectors`,
    /// in document order, each node once (the DOM
    /// `Element.querySelectorAll`). Comma groups are unioned in document
    /// order, like [`Document::query_selector_all`]: the candidate set
    /// is the descendant walk itself, so no dedup scan is needed — each
    /// descendant is visited exactly once and tested against all groups.
    /// Combinator steps walk ancestors/siblings with the same
    /// [`Document::node_matches_any_group`] machinery as the
    /// document-wide query (the parse-tree scoped query behaves the
    /// same way), so a descendant combinator may be satisfied by an
    /// ancestor above `el`, exactly as in the document-wide match.
    pub fn query_selector_all_in(
        &self,
        el: NodeId,
        selectors: &str,
    ) -> Result<Vec<NodeId>, SelectorParseError> {
        let mut scratch = SelectorScratch::new();
        let groups = scratch.parse_groups_cached(selectors)?;
        Ok(self
            .descendants(el)
            .into_iter()
            .filter(|n| self.node_matches_any_group(*n, &groups))
            .collect())
    }

    /// Iterative pre-order walk of the subtree rooted at `node`
    /// (inclusive). The callback returns whether to keep walking; returning
    /// `false` stops the walk immediately (useful for first-hit searches).
    /// Uses the last-child/prev-sibling links so no per-node allocation
    /// occurs; safe on adversarially deep trees.
    fn walk_preorder(&self, node: NodeId, mut f: impl FnMut(NodeId) -> bool) {
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if !f(n) {
                return;
            }
            let mut kid = self.node(n).last_child;
            while let Some(k) = kid {
                // Never cross from an HTML `<template>` into its contents
                // fragment: selectors and id repair share this walk.
                if !self.is_template_contents_edge(n, k) {
                    stack.push(k);
                }
                kid = self.node(k).prev_sibling;
            }
        }
    }

    /// Elements matching one selector group, in document order.
    ///
    /// Matches left-to-right: start with every element matching the first
    /// compound, then advance the candidate set once per combinator — to
    /// matching children for `>`, to matching proper descendants for a
    /// space, to the matching next element sibling for `+`, or to
    /// matching following element siblings for `~`. A descendant step
    /// walks only the candidate subtrees (not the whole document) and
    /// stamps visited nodes in `scratch`, so each node is visited at most
    /// once per step. Sibling steps stamp the candidate siblings first
    /// and then do one document-order walk, which keeps the output in
    /// document order and each node visited once per step.
    ///
    /// The candidate Vecs and the walk stack live in `scratch` and are
    /// reused across steps and calls — no per-step allocation.
    fn match_selector_group(&self, sel: &Selector, scratch: &mut SelectorScratch) -> Vec<NodeId> {
        scratch.current.clear();
        self.walk_preorder(self.root(), |n| {
            if self.element_matches(n, &sel.compounds[0]) {
                scratch.current.push(n);
            }
            true
        });
        for (i, combinator) in sel.combinators.iter().enumerate() {
            if scratch.current.is_empty() {
                break;
            }
            let compound = &sel.compounds[i + 1];
            match combinator {
                Combinator::Child => {
                    scratch.next.clear();
                    for &parent in scratch.current.iter() {
                        let mut kid = self.node(parent).first_child;
                        while let Some(k) = kid {
                            // Never cross into template contents.
                            if !self.is_template_contents_edge(parent, k)
                                && self.element_matches(k, compound)
                            {
                                scratch.next.push(k);
                            }
                            kid = self.node(k).next_sibling;
                        }
                    }
                }
                Combinator::Descendant => {
                    let generation = scratch.next_generation(self.nodes.len());
                    scratch.next.clear();
                    scratch.stack.clear();
                    // Sources are in document order and pairwise either
                    // disjoint or nested; the stamp makes nested sources
                    // cheap (their subtrees were already walked) and keeps
                    // `next` in document order.
                    for &src in scratch.current.iter() {
                        if scratch.mark[src.index()] == generation {
                            continue;
                        }
                        let mut kid = self.node(src).last_child;
                        while let Some(k) = kid {
                            // Never cross into template contents.
                            if !self.is_template_contents_edge(src, k) {
                                scratch.stack.push(k);
                            }
                            kid = self.node(k).prev_sibling;
                        }
                        while let Some(n) = scratch.stack.pop() {
                            if scratch.mark[n.index()] == generation {
                                // Visited before: its subtree is fully
                                // processed, so skip it without re-walking.
                                continue;
                            }
                            scratch.mark[n.index()] = generation;
                            if self.element_matches(n, compound) {
                                scratch.next.push(n);
                            }
                            let mut k2 = self.node(n).last_child;
                            while let Some(k) = k2 {
                                if !self.is_template_contents_edge(n, k) {
                                    scratch.stack.push(k);
                                }
                                k2 = self.node(k).prev_sibling;
                            }
                        }
                    }
                }
                Combinator::NextSibling | Combinator::SubsequentSibling => {
                    // Stamp the candidate siblings first: for `+` only the
                    // immediately following element sibling of each
                    // candidate, for `~` every following element sibling.
                    // One document-order walk then collects the stamped
                    // nodes matching the compound — each node visited
                    // once, output in document order, no duplicates.
                    let adjacent_only = matches!(combinator, Combinator::NextSibling);
                    let sib_gen = scratch.next_generation(self.nodes.len());
                    for &src in scratch.current.iter() {
                        let mut sib = self.next_element_sibling_raw(src);
                        while let Some(s) = sib {
                            scratch.mark[s.index()] = sib_gen;
                            if adjacent_only {
                                break;
                            }
                            sib = self.next_element_sibling_raw(s);
                        }
                    }
                    scratch.next.clear();
                    self.walk_preorder(self.root(), |n| {
                        if scratch.mark[n.index()] == sib_gen && self.element_matches(n, compound) {
                            scratch.next.push(n);
                        }
                        true
                    });
                }
            }
            std::mem::swap(&mut scratch.current, &mut scratch.next);
        }
        std::mem::take(&mut scratch.current)
    }

    /// Concatenation of all descendant text node data (including the node
    /// itself if it is a text node).
    ///
    /// Single pre-order walk appending text directly: no per-node
    /// allocation.
    ///
    /// Text inside an HTML `<template>`'s contents fragment is *not*
    /// included: template contents are out of reach of general traversal.
    /// Read the fragment's text directly from the fragment node.
    pub fn text_content(&self, node: NodeId) -> String {
        let mut out = String::new();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if let NodeKind::Text(t) = self.kind(n) {
                out.push_str(t);
            }
            let mut kid = self.node(n).last_child;
            while let Some(k) = kid {
                // Template contents are out of reach of text collection.
                if !self.is_template_contents_edge(n, k) {
                    stack.push(k);
                }
                kid = self.node(k).prev_sibling;
            }
        }
        out
    }

    /// All descendants in document order (iterative; safe on adversarially
    /// deep trees).
    ///
    /// Children are pushed via the last-child/prev-sibling links, so no
    /// per-node temporary list is allocated.
    ///
    /// Nodes inside an HTML `<template>`'s contents fragment are *not*
    /// included: general traversal does not cross from a `<template>`
    /// element into its fragment child. Traverse from the fragment itself
    /// to see its nodes.
    pub fn descendants(&self, node: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut stack = Vec::new();
        let mut cursor = self.node(node).last_child;
        while let Some(k) = cursor {
            // Skip the template-contents edge: general traversal does not
            // cross from an HTML `<template>` into its fragment child.
            if !self.is_template_contents_edge(node, k) {
                stack.push(k);
            }
            cursor = self.node(k).prev_sibling;
        }
        while let Some(n) = stack.pop() {
            out.push(n);
            let mut kid = self.node(n).last_child;
            while let Some(k) = kid {
                if !self.is_template_contents_edge(n, k) {
                    stack.push(k);
                }
                kid = self.node(k).prev_sibling;
            }
        }
        out
    }

    /// The ancestor chain, nearest first (parent, grandparent, ...).
    pub fn ancestors(&self, node: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut cursor = self.node(node).parent;
        while let Some(p) = cursor {
            out.push(p);
            cursor = self.node(p).parent;
        }
        out
    }

    /// The event propagation path for `node`: the node itself first, then
    /// each ancestor up to the document root (inclusive).
    ///
    /// The JS runtime uses this for dispatch: it walks the path in reverse
    /// for the capture phase (root down to the target's parent), invokes
    /// the target's listeners, then walks it forward for the bubble phase
    /// when the event bubbles. `bowser_dom` stores no listeners itself;
    /// see the [`event`] module for the full dispatch contract. A detached
    /// node yields a single-element path containing just the node.
    pub fn propagation_path(&self, node: NodeId) -> Vec<NodeId> {
        let mut path = vec![node];
        path.extend(self.ancestors(node));
        path
    }

    /// Serialize the whole document (equivalent to serializing the root).
    pub fn serialize(&self) -> String {
        self.serialize_node(self.root())
    }

    /// Serialize a node and its subtree to an HTML string. Iterative, so
    /// deeply nested subtrees cannot overflow the stack.
    pub fn serialize_node(&self, node: NodeId) -> String {
        let mut out = String::new();
        let mut stack = vec![StackItem::Node(node)];
        while let Some(item) = stack.pop() {
            match item {
                StackItem::Node(n) => self.serialize_open(n, &mut out, &mut stack),
                StackItem::EndTag(n) => {
                    // `n` was pushed as an element by `serialize_open`.
                    if let NodeKind::Element(data) = self.kind(n) {
                        out.push_str("</");
                        out.push_str(&data.tag_name);
                        out.push('>');
                    }
                }
            }
        }
        out
    }

    // ------------------------------------------------------------------
    // Web-parity DOM API: traversal, serialization, and matching
    // ------------------------------------------------------------------

    /// The last child node, if any, as a traversal cursor. `None` for a
    /// [`NodeId`] from another document (fail-closed, no panic).
    ///
    /// O(1), non-allocating: the counterpart of [`Document::first_child`].
    /// Like [`Document::first_child`], it skips the template-contents
    /// edge — an HTML `<template>`'s fragment child is out of reach of
    /// general traversal — so walking `last_child` + `previous_sibling`
    /// visits exactly the nodes [`Document::children`] would return, in
    /// reverse.
    pub fn last_child(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.try_node(node).and_then(|n| n.last_child);
        while let Some(c) = cursor
            && self.is_template_contents_edge(node, c)
        {
            cursor = self.node(c).prev_sibling;
        }
        cursor
    }

    /// The first child that is an element, if any (the DOM
    /// `firstElementChild`). Skips the template-contents edge like
    /// [`Document::first_child`]. `None` for foreign ids (fail-closed).
    pub fn first_element_child(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.first_child(node);
        while let Some(c) = cursor {
            if matches!(self.kind(c), NodeKind::Element(_)) {
                return Some(c);
            }
            cursor = self.next_sibling(c);
        }
        None
    }

    /// The next sibling that is an element, if any (the DOM
    /// `nextElementSibling`). `None` for foreign ids (fail-closed).
    pub fn next_element_sibling(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.next_sibling(node);
        while let Some(c) = cursor {
            if matches!(self.kind(c), NodeKind::Element(_)) {
                return Some(c);
            }
            cursor = self.next_sibling(c);
        }
        None
    }

    /// The previous sibling that is an element, if any (the DOM
    /// `previousElementSibling`). `None` for foreign ids (fail-closed).
    pub fn previous_element_sibling(&self, node: NodeId) -> Option<NodeId> {
        let mut cursor = self.previous_sibling(node);
        while let Some(c) = cursor {
            if matches!(self.kind(c), NodeKind::Element(_)) {
                return Some(c);
            }
            cursor = self.previous_sibling(c);
        }
        None
    }

    /// The number of child nodes that are elements (the DOM
    /// `childElementCount`).
    ///
    /// Allocation-free: walks the first-child/next-sibling cursors
    /// directly instead of materializing [`Document::children`]. 0 for
    /// foreign ids (fail-closed).
    pub fn child_element_count(&self, node: NodeId) -> usize {
        let mut count = 0;
        let mut cursor = self.first_child(node);
        while let Some(c) = cursor {
            if matches!(self.kind(c), NodeKind::Element(_)) {
                count += 1;
            }
            cursor = self.next_sibling(c);
        }
        count
    }

    /// Serialize the children of `node` to an HTML string (the DOM
    /// `innerHTML` getter): the fragment serialization of the node's
    /// children. For an HTML `<template>` element this is the template
    /// contents (per the module's template-contents convention), matching
    /// the WHATWG `innerHTML` getter. Fail-closed: a [`NodeId`] from
    /// another document yields an empty string.
    pub fn inner_html(&self, node: NodeId) -> String {
        if !self.owns(node) {
            return String::new();
        }
        let target = if self.is_html_template(node) {
            match self.template_contents(node) {
                Some(f) => f,
                None => return String::new(),
            }
        } else {
            node
        };
        let mut out = String::new();
        // WHATWG HTML 13.3 step 4: a shadow host's `<template
        // shadowrootmode>` serializes first, before its light-DOM
        // children.
        if let Some(shadow) = self.shadow_root(target) {
            self.serialize_shadow_template(shadow, &mut out);
        }
        for c in self.children(target) {
            out.push_str(&self.serialize_node(c));
        }
        out
    }

    /// Serialize `node` itself to an HTML string (the DOM `outerHTML`
    /// getter). Equivalent to [`Document::serialize_node`].
    pub fn outer_html(&self, node: NodeId) -> String {
        self.serialize_node(node)
    }

    /// Replace `node` with the parsed fragment `html` (the DOM `outerHTML`
    /// setter).
    ///
    /// The fragment is parsed with the node's *parent* as the context
    /// element (per the WHATWG fragment parsing algorithm, like
    /// [`Document::set_inner_html`]); the parsed nodes take `node`'s
    /// exact position in order, and `node` itself is detached but stays
    /// alive (like [`Document::remove`]). An empty `html` just removes
    /// the node. The id index is maintained across the swap, and the
    /// parent is dirtied (style-affecting, like any structural change).
    ///
    /// Fail-closed: a [`NodeId`] from another document, an out-of-range
    /// index, a node with no parent, or a parent that is the
    /// [`NodeKind::Document`] node itself (the DOM `HierarchyRequestError`
    /// analogue) makes this a no-op.
    pub fn set_outer_html(&mut self, node: NodeId, html: &str) {
        if !self.owns(node) {
            return;
        }
        let Some(parent) = self.node(node).parent else {
            return;
        };
        if matches!(self.kind(parent), NodeKind::Document) {
            return;
        }
        if !self.can_have_children(parent) {
            return;
        }
        // Context element for the fragment algorithm: the parent (its
        // tag, namespace, and attributes drive the initial insertion
        // mode), defaulting to body for non-element parents (a
        // DocumentFragment), mirroring `set_inner_html`.
        let (tag, ns, attrs) = match self.kind(parent) {
            NodeKind::Element(data) => (
                data.tag_name.clone(),
                data.namespace.clone(),
                data.attributes
                    .iter()
                    .map(|a| (a.name.clone(), a.value.clone()))
                    .collect::<Vec<(AttrName, String)>>(),
            ),
            _ => (
                TagName::from("body"),
                Namespace::Html,
                Vec::<(AttrName, String)>::new(),
            ),
        };
        let context = HtmlElement {
            tag,
            ns,
            attrs,
            children: Vec::new(),
            template_contents: None,
            shadow_root: None,
            loc: None,
        };
        let frag = self.create_document_fragment();
        self.parse_fragment_into(frag, &context, html);
        // `replace_child` splices the fragment's children into `node`'s
        // slot in order and detaches `node`; the id index, template-edge
        // handling, and dirty marking all follow from it.
        self.replace_child(parent, frag, node);
    }

    // ------------------------------------------------------------------
    // internal helpers
    // ------------------------------------------------------------------

    fn alloc(&mut self, kind: NodeKind) -> NodeId {
        // The arena index must fit in a u32; 4 billion nodes is
        // unreachable in practice, and failing loud beats silently
        // aliasing two nodes to the same NodeId. This is a hard check in
        // all builds, not a debug_assert: without it a release build
        // would wrap the index back to 0.
        let index = self.nodes.len();
        assert!(
            index <= u32::MAX as usize,
            "bowser_dom: arena exceeded 2^32 nodes"
        );
        let id = NodeId {
            index: index as u32,
            doc: self.tag,
        };
        self.nodes.push(Node::new(kind));
        id
    }

    /// Whether `id` addresses a live node in this document: the document
    /// tag matches and the index is in range. False for [`NodeId`]s minted
    /// by another [`Document`], and for out-of-range indexes (not
    /// constructible through the public API, but not assumed impossible).
    /// A single `u32` compare plus a bounds check: ~free, checked in all
    /// builds.
    #[inline]
    fn owns(&self, id: NodeId) -> bool {
        id.doc == self.tag && (id.index as usize) < self.nodes.len()
    }

    /// Total node lookup: `None` for foreign or out-of-range ids instead
    /// of panicking.
    #[inline]
    fn try_node(&self, id: NodeId) -> Option<&Node> {
        self.owns(id).then(|| &self.nodes[id.index as usize])
    }

    /// Internal fast path for ids the caller already validated (or minted
    /// in this arena): falls back to the linkless [`Document::invalid_node`]
    /// stand-in on a foreign or out-of-range id instead of panicking.
    /// Public methods pre-check with [`Document::owns`] and define their
    /// own fail-closed behavior; this is the backstop that keeps every
    /// accessor total. (Deliberately silent in all builds: cross-document
    /// use is defined fail-closed behavior, not misuse. Internal helpers
    /// with stricter contracts use `debug_assert!(self.owns(..))` at their
    /// own boundaries.)
    #[inline]
    fn node(&self, id: NodeId) -> &Node {
        match self.try_node(id) {
            Some(n) => n,
            None => &self.invalid_node,
        }
    }

    /// Mutable version of [`Document::node`]: same fail-closed contract.
    /// Note the stand-in is shared, so a `&mut` to it must never escape a
    /// no-op path; public mutators pre-check with [`Document::owns`].
    #[inline]
    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        if !self.owns(id) {
            return &mut self.invalid_node;
        }
        &mut self.nodes[id.index as usize]
    }

    fn element_data(&self, el: NodeId) -> Option<&ElementData> {
        match &self.node(el).kind {
            NodeKind::Element(d) => Some(d),
            _ => None,
        }
    }

    fn element_data_mut(&mut self, el: NodeId) -> Option<&mut ElementData> {
        match &mut self.node_mut(el).kind {
            NodeKind::Element(d) => Some(d),
            _ => None,
        }
    }

    // ------------------------------------------------------------------
    // id index maintenance
    //
    // Invariant: `id_index` maps each id carried by an *attached* element
    // to the first such element in document order. Attribute changes only
    // touch the index for attached elements; structural changes call
    // `note_attach_if_attached` / `note_detach` around the link/unlink.
    // Ids are keyed by atom (`u32`) from the `id_atoms` interner, never by
    // `String`: lookups hash once with FNV-1a instead of SipHash, and
    // mutations move atoms instead of cloning strings.
    // ------------------------------------------------------------------

    /// Intern `id`, returning its atom. Inserts on first sight (one clone
    /// per *distinct* id, amortized); repeat calls are a single FNV-1a
    /// probe with no allocation. Also extends [`Document::id_index`] so
    /// the `id_index.len() == next_id_atom` invariant holds.
    fn intern_id(&mut self, id: &str) -> u32 {
        if let Some(&atom) = self.id_atoms.get(id) {
            return atom;
        }
        let atom = self.next_id_atom;
        // Unreachable in practice (one atom pins one heap `String`; the
        // process OOMs long before 2^32 distinct ids), and failing loud
        // beats silently aliasing two ids' atoms.
        self.next_id_atom = self
            .next_id_atom
            .checked_add(1)
            .expect("bowser_dom: id atom space exhausted");
        self.id_atoms.insert(id.to_string(), atom);
        self.id_index.push(None);
        atom
    }

    /// The atom for `id`, if it was interned before. Lookup-only: never
    /// grows the table. `None` means `id` cannot be in `id_index` (every
    /// indexed id is interned — see the `id_index` field docs).
    fn id_atom(&self, id: &str) -> Option<u32> {
        self.id_atoms.get(id).copied()
    }

    /// True when `node` is reachable from the document root. O(1): the
    /// flag is maintained incrementally by `link_last` / `link_before` /
    /// `unlink`. Fail-closed on foreign ids (the linkless stand-in node
    /// is never attached), matching the old parent-chain walk.
    /// Public for the JS bindings' connectedness guards (e.g.
    /// `requestClose`, whose spec steps return silently for a
    /// disconnected dialog).
    pub fn is_attached(&self, node: NodeId) -> bool {
        self.node(node).attached
    }

    /// Every `(id, element)` pair in the subtree rooted at `node`, in
    /// document order. Iterative; safe on adversarially deep trees.
    fn subtree_id_elements(&self, node: NodeId, out: &mut Vec<(String, NodeId)>) {
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if let Some(id) = self.get_attribute(n, "id") {
                out.push((id.to_string(), n));
            }
            let mut kid = self.node(n).last_child;
            while let Some(k) = kid {
                // Template contents are out of reach of id indexing.
                if !self.is_template_contents_edge(n, k) {
                    stack.push(k);
                }
                kid = self.node(k).prev_sibling;
            }
        }
    }

    /// First element in document order whose `id` interns to `atom`.
    /// Single pre-order walk stopping at the first hit; used to repair
    /// the index after removals. Atom equality is string equality
    /// (interning is a pure function), so this matches exactly the
    /// elements the old string-keyed walk matched.
    fn first_element_with_id_atom(&self, atom: u32) -> Option<NodeId> {
        let mut found = None;
        self.walk_preorder(self.root(), |n| {
            let hit = self.get_attribute(n, "id").and_then(|id| self.id_atom(id)) == Some(atom);
            if hit {
                found = Some(n);
                false
            } else {
                true
            }
        });
        found
    }

    /// Point each id in `atoms` at its first in-document-order element.
    /// One pre-order walk total (stopping once every id has a hit),
    /// replacing one walk per duplicate id. Used to resolve duplicate ids
    /// after attach/detach.
    fn resolve_duplicate_ids(&mut self, atoms: &[u32]) {
        let mut pending: FnvHashSet<u32> = atoms.iter().copied().collect();
        let mut found: Vec<(u32, NodeId)> = Vec::new();
        self.walk_preorder(self.root(), |n| {
            if pending.is_empty() {
                return false;
            }
            if let Some(id) = self.get_attribute(n, "id")
                && let Some(atom) = self.id_atom(id)
                && pending.remove(&atom)
            {
                found.push((atom, n));
            }
            true
        });
        for (atom, el) in found {
            self.id_index[atom as usize] = Some(el);
        }
    }

    /// The attached element `el` gained the id with `atom`: index it,
    /// resolving duplicates in document order.
    fn note_id_gain(&mut self, atom: u32, el: NodeId) {
        match self.id_index[atom as usize] {
            None => {
                self.id_index[atom as usize] = Some(el);
            }
            Some(cur) if cur != el => self.resolve_duplicate_ids(&[atom]),
            Some(_) => {}
        }
    }

    /// The element `el` stopped carrying the id with `atom` (attribute
    /// removed, renamed, or the element detached): drop the index entry
    /// when it pointed at `el`, repairing it with the next
    /// in-document-order element carrying the id.
    fn note_id_loss(&mut self, atom: u32, el: NodeId) {
        if self.id_index[atom as usize] == Some(el) {
            self.id_index[atom as usize] = None;
            if let Some(next) = self.first_element_with_id_atom(atom) {
                self.id_index[atom as usize] = Some(next);
            }
        }
    }

    /// The subtree `root` was just attached to the document tree: index
    /// every id'd element in it. The subtree walk is in document order, so
    /// the first occurrence of each id in the subtree wins directly; ids
    /// that collide with elements already indexed elsewhere in the
    /// document are re-resolved with a single document walk, no matter how
    /// many duplicates there are.
    fn note_attach(&mut self, root: NodeId) {
        let mut pairs = Vec::new();
        self.subtree_id_elements(root, &mut pairs);
        // `pairs` is in subtree document order.
        let mut first_in_subtree: FnvHashMap<u32, NodeId> = HashMap::default();
        let mut seen: FnvHashSet<u32> = HashSet::default();
        let mut duplicates: Vec<u32> = Vec::new();
        for (id, el) in &pairs {
            // Interning here (one clone per *distinct* id, amortized) is
            // what makes every indexed id's atom valid.
            let atom = self.intern_id(id);
            match self.id_index[atom as usize] {
                None => {
                    first_in_subtree.entry(atom).or_insert(*el);
                }
                Some(cur) if cur == *el => {}
                Some(_) => {
                    if seen.insert(atom) {
                        duplicates.push(atom);
                    }
                }
            }
        }
        for (atom, el) in first_in_subtree {
            self.id_index[atom as usize] = Some(el);
        }
        self.resolve_duplicate_ids(&duplicates);
    }

    /// `note_attach`, but only when `root` actually ended up in the
    /// document tree. Structural ops on detached subtrees must not
    /// pollute the index; their ids are picked up when the subtree is
    /// linked into the document.
    fn note_attach_if_attached(&mut self, root: NodeId) {
        // Template contents are out of reach of id indexing even though
        // they are structurally attached (e.g. `set_inner_html` on a
        // `<template>` targets its contents fragment).
        if self.is_attached(root) && !self.in_template_contents(root) {
            self.note_attach(root);
        }
    }

    /// The subtree `root` was just detached from the document tree: drop
    /// index entries pointing into it, repairing each dropped id with the
    /// next in-document-order element carrying it (or removing the id when
    /// none remains). All repairs share a single document walk, no matter
    /// how many ids were dropped. Must run *after* the unlink, so the
    /// repair walk doesn't see the detached nodes.
    fn note_detach(&mut self, root: NodeId) {
        let mut pairs = Vec::new();
        self.subtree_id_elements(root, &mut pairs);
        let mut seen: FnvHashSet<u32> = HashSet::default();
        let mut repair: Vec<u32> = Vec::new();
        for (id, el) in &pairs {
            // Lookup-only: every indexed id is interned (see the
            // `id_index` field docs), so a missing atom means "not
            // indexed" either way.
            if let Some(atom) = self.id_atom(id)
                && self.id_index[atom as usize] == Some(*el)
            {
                self.id_index[atom as usize] = None;
                if seen.insert(atom) {
                    repair.push(atom);
                }
            }
        }
        self.resolve_duplicate_ids(&repair);
    }

    /// Set `attached` on every node of the subtree rooted at `root` and
    /// recompute `in_template_contents` top-down from
    /// `root_in_template_contents`. [`Document::link_last`] /
    /// [`Document::link_before`] derive the root's values from the parent
    /// (its flags, plus the template-to-fragment edge when the link
    /// crosses it); [`Document::unlink`] passes `false` / `false`, matching
    /// the old parent-chain walks, which stopped at the severed parent
    /// link. The top-down recompute is exactly what the old walks
    /// computed, since both flags are pure functions of the ancestor
    /// chain above the subtree root.
    ///
    /// Iterative; safe on adversarially deep trees. O(subtree size).
    /// Never allocates in steady state: a childless root (the common
    /// fresh-node link) returns after touching only the root, and the
    /// general case reuses the [`Document::flag_stack`] scratch stack.
    fn set_subtree_flags(&mut self, root: NodeId, attached: bool, root_in_template_contents: bool) {
        let r = root.index();
        self.nodes[r].attached = attached;
        self.nodes[r].in_template_contents = root_in_template_contents;
        if self.nodes[r].first_child.is_none() {
            // Common fresh-node case (the parser linking a just-created
            // node): nothing below to visit, so no walk and no stack.
            return;
        }
        let mut stack = std::mem::take(&mut self.flag_stack);
        stack.push(root);
        while let Some(n) = stack.pop() {
            let ni = n.index();
            let parent_tc = self.nodes[ni].in_template_contents;
            let mut kid = self.nodes[ni].first_child;
            while let Some(k) = kid {
                let ki = k.index();
                let edge = self.is_template_contents_edge(n, k);
                let kn = &mut self.nodes[ki];
                kn.attached = attached;
                kn.in_template_contents = parent_tc || edge;
                kid = kn.next_sibling;
                stack.push(k);
            }
        }
        stack.clear();
        self.flag_stack = stack;
    }

    /// Link `child` (known detached) as the last child of `parent`.
    ///
    /// Indexes the arena directly instead of going through `node_mut`
    /// per field: this is the hottest path in tree construction.
    fn link_last(&mut self, parent: NodeId, child: NodeId) {
        debug_assert!(self.node(child).parent.is_none());
        debug_assert!(self.owns(parent));
        debug_assert!(self.owns(child));
        let p = parent.index();
        let c = child.index();
        let prev_last = self.nodes[p].last_child;
        let cn = &mut self.nodes[c];
        cn.parent = Some(parent);
        cn.prev_sibling = prev_last;
        cn.next_sibling = None;
        match prev_last {
            Some(pl) => self.nodes[pl.index()].next_sibling = Some(child),
            None => self.nodes[p].first_child = Some(child),
        }
        self.nodes[p].last_child = Some(child);
        // The child is detached (debug_assert above), so the whole
        // inserted subtree takes the parent's attachment state;
        // template-contents membership is the parent's flag plus the
        // template-to-fragment edge when this link crosses it.
        let attached = self.nodes[p].attached;
        let in_tc =
            self.nodes[p].in_template_contents || self.is_template_contents_edge(parent, child);
        self.set_subtree_flags(child, attached, in_tc);
    }

    /// Link `child` (known detached) immediately before `reference`, which
    /// must already be a child of `parent`.
    fn link_before(&mut self, parent: NodeId, child: NodeId, reference: NodeId) {
        debug_assert!(self.node(child).parent.is_none());
        debug_assert_eq!(self.node(reference).parent, Some(parent));
        debug_assert!(self.owns(parent));
        debug_assert!(self.owns(child));
        debug_assert!(self.owns(reference));
        let p = parent.index();
        let c = child.index();
        let r = reference.index();
        let prev = self.nodes[r].prev_sibling;
        let cn = &mut self.nodes[c];
        cn.parent = Some(parent);
        cn.prev_sibling = prev;
        cn.next_sibling = Some(reference);
        match prev {
            Some(pl) => self.nodes[pl.index()].next_sibling = Some(child),
            None => self.nodes[p].first_child = Some(child),
        }
        self.nodes[r].prev_sibling = Some(child);
        // Same flag derivation as `link_last`: the detached subtree takes
        // the parent's attachment state and template-contents membership.
        let attached = self.nodes[p].attached;
        let in_tc =
            self.nodes[p].in_template_contents || self.is_template_contents_edge(parent, child);
        self.set_subtree_flags(child, attached, in_tc);
    }

    /// Whether `parent` may receive children: it must belong to this
    /// document and be a [`NodeKind::Document`], [`NodeKind::Element`], or
    /// [`NodeKind::DocumentFragment`] node. Fail-closed: foreign ids and
    /// childless node kinds yield `false` (the DOM `HierarchyRequestError`
    /// analogue, without the throw).
    fn can_have_children(&self, parent: NodeId) -> bool {
        matches!(
            self.try_node(parent).map(|n| &n.kind),
            Some(NodeKind::Document | NodeKind::Element(_) | NodeKind::DocumentFragment)
        )
    }

    /// The nodes an insertion child expands to (see
    /// [`expand_insert_child`](Self::expand_insert_child)): either the
    /// child itself, carried inline with no allocation, or a fragment's
    /// children, collected in order. Both arms expose a `&[NodeId]` so
    /// [`document_insert_valid`](Self::document_insert_valid) and
    /// [`insert_nodes`](Self::insert_nodes) keep their slice APIs.
    fn expand_insert_child(&self, child: NodeId) -> Option<InsertNodes> {
        match self.try_node(child).map(|n| &n.kind) {
            None | Some(NodeKind::Document) => None,
            Some(NodeKind::DocumentFragment) => {
                let mut out = Vec::new();
                let mut cursor = self.node(child).first_child;
                while let Some(k) = cursor {
                    if matches!(self.kind(k), NodeKind::Document) {
                        return None;
                    }
                    out.push(k);
                    cursor = self.node(k).next_sibling;
                }
                Some(InsertNodes::Fragment(out))
            }
            Some(_) => Some(InsertNodes::Single([child])),
        }
    }

    /// DOM pre-insert validity for insertions into a [`NodeKind::Document`]
    /// parent, fail-closed. `nodes` are the nodes about to be inserted
    /// (fragments already expanded); `before` is the reference child for
    /// positional checks (`Some(old_child)` for replace, whose slot the
    /// nodes take). Children that will not be there after the operation —
    /// same-parent moves (nodes already parented here) and `removed` (the
    /// node a replace detaches) — are excluded from the counts.
    ///
    /// False when the insertion must not happen: a text node, more than
    /// one new element, more than one new doctype, a second element or
    /// doctype, or a doctype/element ordering violation (an element must
    /// not precede a doctype; a doctype must not follow an element).
    fn document_insert_valid(
        &self,
        parent: NodeId,
        nodes: &[NodeId],
        before: Option<NodeId>,
        removed: Option<NodeId>,
    ) -> bool {
        if !matches!(self.kind(parent), NodeKind::Document) {
            return true;
        }
        if nodes
            .iter()
            .any(|&n| matches!(self.kind(n), NodeKind::Text(_)))
        {
            return false;
        }
        let mut new_elements = 0;
        let mut new_doctypes = 0;
        for &n in nodes {
            match self.kind(n) {
                NodeKind::Element(_) => new_elements += 1,
                NodeKind::DocumentType(_) => new_doctypes += 1,
                _ => {}
            }
        }
        if new_elements > 1 || new_doctypes > 1 {
            return false;
        }
        let mut full: Vec<NodeId> = Vec::new();
        let mut cursor = self.node(parent).first_child;
        while let Some(c) = cursor {
            full.push(c);
            cursor = self.node(c).next_sibling;
        }
        let excluded = |c: NodeId| Some(c) == removed || nodes.contains(&c);
        let is_el = |c: NodeId| matches!(self.kind(c), NodeKind::Element(_));
        let is_dt = |c: NodeId| matches!(self.kind(c), NodeKind::DocumentType(_));
        if new_elements == 1 && full.iter().any(|&c| !excluded(c) && is_el(c)) {
            return false;
        }
        if new_doctypes == 1 && full.iter().any(|&c| !excluded(c) && is_dt(c)) {
            return false;
        }
        let idx = match before {
            Some(r) => full.iter().position(|&k| k == r).unwrap_or(full.len()),
            None => full.len(),
        };
        if new_elements == 1
            && full
                .iter()
                .enumerate()
                .any(|(i, &c)| i >= idx && !excluded(c) && is_dt(c))
        {
            return false;
        }
        if new_doctypes == 1
            && full
                .iter()
                .enumerate()
                .any(|(i, &c)| i < idx && !excluded(c) && is_el(c))
        {
            return false;
        }
        true
    }

    /// Link `nodes` into `parent` in order, before `before` (or at the end
    /// when `None`). Each node is detached from its old parent first (move
    /// semantics, id index maintained per subtree). Callers must have
    /// validated ownership, kinds, cycles, and document validity; `before`
    /// must be a child of `parent` or `None`.
    fn insert_nodes(&mut self, parent: NodeId, nodes: &[NodeId], before: Option<NodeId>) {
        // MutationObserver: `previousSibling` is the node before the
        // insertion site in the pre-mutation tree: the reference node's
        // predecessor for insertBefore, or the parent's last child for
        // append. Capture it before the unlink loop; for a same-parent
        // move the anchor may itself be moved, so recompute it after the
        // unlinks below (see `prev_sibling` assignment after the loop).
        let mut prev_sibling = match before {
            Some(r) => self.node(r).prev_sibling,
            None => self.node(parent).last_child,
        };
        let observing = mutation_notify::any_installed();
        let mut moved: Vec<(NodeId, NodeId, Option<NodeId>, Option<NodeId>)> = Vec::new();
        for &n in nodes {
            if let Some(old) = self.node(n).parent {
                if observing {
                    let prev = self.node(n).prev_sibling;
                    let next = self.node(n).next_sibling;
                    moved.push((n, old, prev, next));
                }
                self.unlink(n);
                self.note_detach(n);
                // A move, not a fresh attach: the old parent loses a
                // child, so its boxes and selector matching change too.
                self.mark_dirty_and_shadow_host(old, true);
            }
        }
        if let Some(r) = before {
            // A same-parent move can detach the original predecessor;
            // the spec records the node before the insertion point in
            // the tree as it stands after the unlinks.
            prev_sibling = self.node(r).prev_sibling;
        }
        match before {
            Some(r) => {
                for &n in nodes {
                    self.link_before(parent, n, r);
                    self.note_attach_if_attached(n);
                }
            }
            None => {
                for &n in nodes {
                    self.link_last(parent, n);
                    self.note_attach_if_attached(n);
                }
            }
        }
        let tag = self.tag;
        // One insertion record per batch. A move also produces a removal
        // record on the old parent (spec: remove then insert are distinct
        // mutations, even inside `insertBefore`).
        for (n, old, prev, next) in moved {
            mutation_notify::notify(
                tag,
                mutation_notify::DomMutation::ChildList {
                    target: old,
                    added: vec![],
                    removed: vec![n],
                    previous_sibling: prev,
                    next_sibling: next,
                },
            );
        }
        if observing && !nodes.is_empty() {
            mutation_notify::notify(
                tag,
                mutation_notify::DomMutation::ChildList {
                    target: parent,
                    added: nodes.to_vec(),
                    removed: vec![],
                    previous_sibling: prev_sibling,
                    next_sibling: before,
                },
            );
        }
    }

    /// True when `maybe_ancestor` is `node` itself or reaches it through
    /// light-DOM child edges, shadow-root edges, or any mix of the two.
    ///
    /// Shadow edges matter: a shadow fragment is never linked as a
    /// light-DOM child, so a host can be smuggled into its own shadow
    /// tree (`append_child(shadow_root(host).root, host)`) and the plain
    /// parent-chain walk would miss the host->shadow->host cycle. That
    /// cycle hangs [`Document::clone_node`] (unbounded allocs) and
    /// overflows [`Document::serialize_node`], so the guard walks down
    /// from `maybe_ancestor` following both edge kinds instead.
    ///
    /// Iterative DFS with a visited set, so a cycle that somehow already
    /// exists cannot hang the guard itself.
    ///
    /// Fast path: a childless, shadowless node cannot be a proper
    /// ancestor of anything, so the cycle check is O(1) for fresh nodes
    /// (the common `append_child`/`insert_before` case) instead of
    /// O(subtree).
    /// Public form of the ancestor check, for the MutationObserver
    /// hook's `is_descendant` predicate (see `mutation_notify`).
    pub fn is_ancestor_or_self_pub(&self, maybe_ancestor: NodeId, node: NodeId) -> bool {
        self.is_ancestor_or_self(maybe_ancestor, node)
    }

    fn is_ancestor_or_self(&self, maybe_ancestor: NodeId, node: NodeId) -> bool {
        if maybe_ancestor == node {
            return true;
        }
        if self.node(maybe_ancestor).first_child.is_none()
            && self.shadow_root_fragment(maybe_ancestor).is_none()
        {
            return false;
        }
        let mut visited: HashSet<NodeId> = HashSet::new();
        let mut stack = vec![maybe_ancestor];
        while let Some(cur) = stack.pop() {
            if cur == node {
                return true;
            }
            if !visited.insert(cur) {
                continue;
            }
            let mut cursor = self.node(cur).first_child;
            while let Some(k) = cursor {
                if k == node {
                    return true;
                }
                stack.push(k);
                cursor = self.node(k).next_sibling;
            }
            if let Some(root) = self.shadow_root_fragment(cur) {
                stack.push(root);
            }
        }
        false
    }

    /// The shadow fragment attached to `node`'s element data, if any.
    fn shadow_root_fragment(&self, node: NodeId) -> Option<NodeId> {
        match &self.node(node).kind {
            NodeKind::Element(data) => data.shadow_root.as_ref().map(|s| s.root),
            _ => None,
        }
    }

    /// Detach `child` from its parent, repairing sibling and parent links.
    fn unlink(&mut self, child: NodeId) {
        debug_assert!(self.owns(child));
        let c = child.index();
        let parent = self.nodes[c].parent.expect("unlink of detached node");
        let p = parent.index();
        let prev = self.nodes[c].prev_sibling;
        let next = self.nodes[c].next_sibling;
        match prev {
            Some(pl) => self.nodes[pl.index()].next_sibling = next,
            None => self.nodes[p].first_child = next,
        }
        match next {
            Some(nx) => self.nodes[nx.index()].prev_sibling = prev,
            None => self.nodes[p].last_child = prev,
        }
        let cn = &mut self.nodes[c];
        cn.parent = None;
        cn.prev_sibling = None;
        cn.next_sibling = None;
        // Detached: the whole subtree leaves the document, so every node
        // in it becomes unattached. With no parent chain above the root,
        // its template-contents flag recomputes from `false` — the old
        // parent-chain walk stopped at the severed parent link.
        self.set_subtree_flags(child, false, false);
    }
}

impl Default for Document {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Single-pass HTML parsing: the parser drives this sink directly
// ---------------------------------------------------------------------------

/// [`TreeSink`] that builds the document arena straight from the parser,
/// with no intermediate owned tree.
///
/// The stack tracks the current parent: the document node at the bottom,
/// then open elements; a template's contents fragment is pushed while its
/// bracketed children are delivered, so it lands as the template element's
/// last child (the documented template-contents convention).
struct DomSink<'a> {
    doc: &'a mut Document,
    stack: Vec<NodeId>,
    /// Open template-contents brackets. Elements opened while this is
    /// nonzero sit inside `<template>` contents and must not feed the id
    /// index (template contents are out of reach of `get_element_by_id`).
    template_depth: u32,
    /// Whether `start_element` feeds the id index. True when parsing a
    /// fresh document (parse order is document order, so insert-if-absent
    /// lands the first occurrence); false for `set_inner_html`, where ids
    /// colliding with the rest of the document need document-order
    /// duplicate resolution via `note_attach_if_attached` instead.
    index_ids: bool,
    /// Open declarative shadow-root brackets. Shadow children are appended
    /// to the bracket's fragment (out of reach of light-DOM traversal);
    /// at the closing bracket the fragment is recorded on the host's
    /// [`ElementData::shadow_root`].
    shadow_stack: Vec<OpenShadowRoot>,
}

/// One open `start_shadow_root` / `end_shadow_root` bracket.
struct OpenShadowRoot {
    host: NodeId,
    mode: ShadowRootMode,
    delegates_focus: bool,
    clonable: bool,
    fragment: NodeId,
    /// Element-stack depth when the bracket opened. Children append to
    /// the fragment only while the stack is exactly here (i.e. the host
    /// is the current node); once elements open inside the shadow root,
    /// normal parentage applies.
    stack_len: usize,
}

impl<'a> DomSink<'a> {
    fn new(doc: &'a mut Document) -> Self {
        let root = doc.root();
        let mut sink = Self::with_root(doc, root);
        // Fresh document: parse order is document order.
        sink.index_ids = true;
        sink
    }

    /// A sink appending to `root` instead of the document root, without
    /// feeding the id index (for `set_inner_html`, which parses a
    /// fragment into an existing node; see `index_ids`).
    fn with_root(doc: &'a mut Document, root: NodeId) -> Self {
        DomSink {
            doc,
            stack: vec![root],
            template_depth: 0,
            index_ids: false,
            shadow_stack: Vec::new(),
        }
    }

    fn parent(&self) -> NodeId {
        // The driver guarantees a non-empty stack (it starts with the
        // root); a buggy third-party driver fails closed at the document
        // root instead of panicking.
        match self.stack.last() {
            Some(&p) => p,
            None => self.doc.root(),
        }
    }

    /// Where the next appended child lands: the open shadow root's
    /// fragment while the host is the current node (see
    /// [`OpenShadowRoot::stack_len`]), else the current parent.
    fn append_parent(&self) -> NodeId {
        match self.shadow_stack.last() {
            Some(open) if self.stack.len() == open.stack_len => open.fragment,
            _ => self.parent(),
        }
    }

    /// Allocate a node and link it as the last child of the current parent.
    fn append(&mut self, kind: NodeKind) {
        let id = self.doc.alloc(kind);
        let parent = self.append_parent();
        self.doc.link_last(parent, id);
    }
}

impl TreeSink for DomSink<'_> {
    fn doctype(&mut self, d: Doctype) {
        self.append(NodeKind::DocumentType(DocumentTypeData {
            name: d.name,
            public_id: d.public_id,
            system_id: d.system_id,
        }));
    }

    fn text(&mut self, text: String, _loc: Option<SourceLoc>) {
        // Funnel every parsed text run through the document's interner:
        // repeated short runs (whitespace between elements) share one
        // allocation instead of one per node.
        let text = self.doc.intern_text(&text);
        self.append(NodeKind::Text(text));
    }

    fn comment(&mut self, data: String, _loc: Option<SourceLoc>) {
        self.append(NodeKind::Comment(data));
    }

    fn processing_instruction(&mut self, target: String, data: String, _loc: Option<SourceLoc>) {
        self.append(NodeKind::ProcessingInstruction { target, data });
    }

    /// The tokenizer interns names at tokenize time, so the hot path skips
    /// the string round-trip entirely: names arrive as atoms and are
    /// stored directly, with no per-name allocation for well-known names.
    fn start_element_atomized(
        &mut self,
        tag: TagName,
        ns: Namespace,
        attrs: Vec<(AttrName, String)>,
        _loc: Option<SourceLoc>,
    ) {
        // Feed the id index while parsing: parse order is document order,
        // so insert-if-absent lands the first occurrence, matching
        // `get_element_by_id` semantics. Elements inside `<template>`
        // contents are out of reach of the index.
        // Atom fast path for the id scan: tokenizer-lowercased attribute
        // names make `name.atom() == NameAtom::id()` exactly equivalent to
        // the old `attr_name_eq(ns, name, "id")` string scan (see
        // `is_id_name` for the HTML case-insensitivity argument).
        // Interned here, while `attrs` is still borrowed: the index key
        // is the atom, so parsing never clones the id string into the map
        // (one clone per *distinct* id, amortized).
        let id_atom: Option<u32> = attrs
            .iter()
            .find(|(name, _)| name.atom() == NameAtom::id())
            .map(|(_, value)| self.doc.intern_id(value));
        let id = self.doc.alloc(NodeKind::Element(ElementData {
            tag_name: tag,
            namespace: ns.clone(),
            attributes: attrs
                .into_iter()
                .map(|(name, value)| parser_attribute_atomized(&ns, name, value))
                .collect(),
            shadow_root: None,
        }));
        let parent = self.append_parent();
        self.doc.link_last(parent, id);
        if let Some(atom) = id_atom
            && self.template_depth == 0
            && self.shadow_stack.is_empty()
            && self.index_ids
        {
            // First occurrence in parse (== document) order wins, matching
            // the old `or_insert` on the string-keyed map.
            let slot = &mut self.doc.id_index[atom as usize];
            if slot.is_none() {
                *slot = Some(id);
            }
        }
        self.stack.push(id);
    }

    fn start_element(
        &mut self,
        tag: String,
        ns: Namespace,
        attrs: Vec<(String, String)>,
        loc: Option<SourceLoc>,
    ) {
        // A driver without interned names: intern once here and funnel into
        // the atomized path, reversing the old direction (which allocated
        // Strings from atoms and re-interned them). HTML attribute names
        // are ASCII case-insensitive, so `intern_lowered` mirrors
        // `set_attribute`: a driver passing `("ID", …)` in the HTML
        // namespace feeds the id index exactly like the old
        // `attr_name_eq(ns, name, "id")` string scan did.
        // Hoisted out of the closure below: the closure borrows while `ns`
        // itself moves into `start_element_atomized`.
        let is_html = ns == Namespace::Html;
        self.start_element_atomized(
            TagName::from(tag),
            ns,
            attrs
                .into_iter()
                .map(|(name, value)| {
                    let name = if is_html {
                        AttrName::intern_lowered(&name)
                    } else {
                        AttrName::from(name)
                    };
                    (name, value)
                })
                .collect(),
            loc,
        );
    }

    fn end_element(&mut self) {
        // Fail-closed no-op on a buggy driver's unbalanced call.
        self.stack.pop();
    }

    fn start_template_contents(&mut self) {
        let frag = self.doc.alloc(NodeKind::DocumentFragment);
        let parent = self.append_parent();
        self.doc.link_last(parent, frag);
        self.stack.push(frag);
        self.template_depth = self.template_depth.saturating_add(1);
    }

    fn end_template_contents(&mut self) {
        // Fail-closed no-op on a buggy driver's unbalanced call.
        self.stack.pop();
        self.template_depth = self.template_depth.saturating_sub(1);
    }

    fn start_shadow_root(&mut self, mode: ShadowRootMode, delegates_focus: bool, clonable: bool) {
        // The driver emits the bracket in place of the
        // `<template shadowrootmode>` element, so the stack top is the
        // shadow host. Fail closed on a buggy third-party driver.
        let Some(&host) = self.stack.last() else {
            return;
        };
        // The fragment stays unlinked: shadow content is out of reach of
        // light-DOM traversal (like template contents, but without even
        // a fragment-child edge to skip).
        let fragment = self.doc.alloc(NodeKind::DocumentFragment);
        let stack_len = self.stack.len();
        self.shadow_stack.push(OpenShadowRoot {
            host,
            mode,
            delegates_focus,
            clonable,
            fragment,
            stack_len,
        });
    }

    fn end_shadow_root(&mut self) {
        // Fail-closed no-op on a buggy driver's unbalanced call.
        let Some(open) = self.shadow_stack.pop() else {
            return;
        };
        if let Some(data) = self.doc.element_data_mut(open.host) {
            data.shadow_root = Some(ShadowRootData {
                mode: open.mode,
                delegates_focus: open.delegates_focus,
                clonable: open.clonable,
                root: open.fragment,
            });
            self.doc.shadow_hosts.insert(open.fragment, open.host);
        }
    }
}

/// Attribute-name comparison honoring the HTML case-insensitivity rule.
fn attr_name_eq(ns: &Namespace, stored: &str, query: &str) -> bool {
    if *ns == Namespace::Html {
        stored.eq_ignore_ascii_case(query)
    } else {
        stored == query
    }
}

/// Whether a stored attribute's name matches a query name: an integer
/// atom compare on the fast path (both names well-known); the
/// [`attr_name_eq`] string rule when either side spilled onto the heap.
/// `query_raw` is the query as written (for the HTML case-insensitive
/// fallback); `query` is its interned form, reused for the push when the
/// attribute is new.
fn attr_name_matches(
    ns: &Namespace,
    stored: &Attribute,
    query: &AttrName,
    query_raw: &str,
) -> bool {
    let (sa, qa) = (stored.name.atom(), query.atom());
    if sa == NameAtom::UNKNOWN || qa == NameAtom::UNKNOWN {
        attr_name_eq(ns, stored.name.as_str(), query_raw)
    } else {
        sa == qa
    }
}

/// Whether `name` is the `id` attribute name under the namespace's rule
/// (ASCII case-insensitive for HTML, exact for foreign elements): an
/// atom lookup instead of a string compare.
fn is_id_name(ns: &Namespace, name: &str) -> bool {
    (if *ns == Namespace::Html {
        NameAtom::lookup_html(name)
    } else {
        NameAtom::lookup(name)
    }) == Some(NameAtom::id())
}

/// Find an attribute by name, honoring the HTML ASCII case-insensitivity
/// rule. Well-known names take the atom fast path (one table lookup,
/// then an integer scan); anything else falls back to the string scan.
/// Uses the same spill-fallback rule as [`attr_name_matches`]: a stored
/// name that spilled off the atom table (possible only via hand-built
/// `Attribute`s, never via the public DOM APIs) compares by string, so
/// get/set/remove agree on what counts as a match.
fn find_attr<'a>(attrs: &'a [Attribute], ns: &Namespace, name: &str) -> Option<&'a Attribute> {
    let atom = if *ns == Namespace::Html {
        NameAtom::lookup_html(name)
    } else {
        NameAtom::lookup(name)
    };
    match atom {
        Some(a) => attrs.iter().find(|x| {
            let xa = x.name.atom();
            if xa == NameAtom::UNKNOWN {
                attr_name_eq(ns, x.name.as_str(), name)
            } else {
                xa == a
            }
        }),
        None => attrs
            .iter()
            .find(|x| attr_name_eq(ns, x.name.as_str(), name)),
    }
}

// ---------------------------------------------------------------------------
// Selector engine (small, correct; the full CSS engine lives in bowser_css)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Combinator {
    Descendant,
    Child,
    /// `A + B`: `B`'s immediately preceding *element* sibling matches `A`.
    NextSibling,
    /// `A ~ B`: some preceding element sibling of `B` matches `A`.
    SubsequentSibling,
}

/// A selector syntax error: the offending selector string failed to
/// parse, so the query it came from reports the failure instead of
/// silently matching nothing (the DOM `SyntaxError` analogue; see
/// [`Document::query_selector`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectorParseError {
    message: String,
}

impl SelectorParseError {
    fn new(message: impl Into<String>) -> Self {
        SelectorParseError {
            message: message.into(),
        }
    }

    /// Human-readable description of what failed to parse.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for SelectorParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid selector: {}", self.message)
    }
}

impl std::error::Error for SelectorParseError {}

/// One `[attr]`, `[attr=value]`, or `[attr<op>=value]` selector.
#[derive(Debug, Clone)]
struct AttrSelector {
    name: String,
    op: AttrOp,
    value: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttrOp {
    /// `[attr]`: the attribute is present (any value).
    Exists,
    /// `[attr=value]`: exact value equality.
    Equals,
    /// `[attr~=value]`: a whitespace-separated word equals `value`.
    Includes,
    /// `[attr|=value]`: `value` exactly, or `value` followed by `-`.
    DashMatch,
    /// `[attr^=value]`: the value starts with `value`.
    Prefix,
    /// `[attr$=value]`: the value ends with `value`.
    Suffix,
    /// `[attr*=value]`: the value contains `value`.
    Substring,
}

/// Caller-owned reusable state for selector matching.
///
/// Carries the generation-stamped node marker that deduplicates
/// descendant-step visits, the per-combinator-step candidate Vecs (kept
/// alive across steps and calls instead of reallocated per step), and a
/// small cache of parsed selector groups keyed by selector string.
/// Parsing is pure, so a cached parse is always valid; the cache is the
/// bigger win for [`Document::matches`] / [`Document::closest`] /
/// [`Document::query_selector`], which otherwise parse once per call.
///
/// The parse cache is bounded: once it holds
/// [`SelectorScratch::MAX_PARSED_CACHE_ENTRIES`] entries it is cleared
/// wholesale (the cheapest correct eviction for a pure-function cache — a
/// miss simply re-parses). This caps the map plus its `Rc`-held parse
/// trees instead of letting a distinct-selector-per-query workload grow
/// the scratch without limit.
///
/// Own it in the caller (e.g. the style engine) and pass `&mut` to the
/// `*_with_scratch` query variants; the plain query methods are thin
/// wrappers that build a throwaway scratch. The parse cache lives as
/// long as the scratch does — keyed by the exact selector string, it
/// stabilizes at the distinct selector set in play.
///
/// Not shared across threads: keep one per thread or call sequence. It
/// holds no interior mutability, so [`Document`] stays `Send + Sync`
/// regardless.
#[derive(Default)]
pub struct SelectorScratch {
    mark: Vec<u32>,
    generation: u32,
    /// Reused across combinator steps and calls: the current candidate
    /// set, the next candidate set, and the descendant-step walk stack.
    current: Vec<NodeId>,
    next: Vec<NodeId>,
    stack: Vec<NodeId>,
    /// Parsed selector groups by selector string, or the parse error for
    /// selectors that failed to parse (deterministic, so cached too). The
    /// `Rc` lets a cached hit be used while the scratch is mutably
    /// borrowed for matching. Bounded: cleared when it would exceed
    /// [`SelectorScratch::MAX_PARSED_CACHE_ENTRIES`] (see
    /// [`SelectorScratch::parse_groups_cached`]).
    parsed: FnvHashMap<String, Result<Rc<Vec<Selector>>, SelectorParseError>>,
}

impl SelectorScratch {
    /// Cap on the `parsed` selector cache. Parsing is pure, so eviction
    /// is always correct — it only costs a re-parse on the next miss.
    /// 512 entries is generous for real stylesheets (hundreds of
    /// distinct selectors) while capping the map and its `Rc`-held
    /// parse trees at roughly a few hundred kilobytes worst case; a
    /// pathological distinct-selector-per-query workload thrashes and
    /// re-parses instead of growing memory without bound.
    pub const MAX_PARSED_CACHE_ENTRIES: usize = 512;

    /// An empty scratch; its buffers grow on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// Advance to a fresh generation, growing the marker only when `len`
    /// exceeds its capacity. Returns the new generation id.
    fn next_generation(&mut self, len: usize) -> u32 {
        if self.mark.len() < len {
            self.mark.resize(len, 0);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            // Wraparound (practically unreachable): clear all stamps.
            self.mark.fill(0);
            self.generation = 1;
        }
        self.generation
    }

    /// Parse `selectors` into groups, reusing the cached parse when the
    /// same string was seen before.
    fn parse_groups_cached(
        &mut self,
        selectors: &str,
    ) -> Result<Rc<Vec<Selector>>, SelectorParseError> {
        if let Some(hit) = self.parsed.get(selectors) {
            return hit.clone();
        }
        let parsed: Result<Rc<Vec<Selector>>, SelectorParseError> =
            Document::parse_selector_groups(selectors).map(Rc::new);
        if self.parsed.len() >= Self::MAX_PARSED_CACHE_ENTRIES {
            // Unbounded-growth guard: parsing is pure, so dropping the
            // whole cache is always correct; the next miss re-parses.
            self.parsed.clear();
        }
        self.parsed.insert(selectors.to_string(), parsed.clone());
        parsed
    }
}

#[derive(Debug, Default, Clone)]
struct Compound {
    /// `None` means the universal selector (`*` or omitted).
    tag: Option<String>,
    id: Option<String>,
    classes: Vec<String>,
    attrs: Vec<AttrSelector>,
    /// `:popover-open`: the element is a shown popover (see
    /// [`Document::is_popover_open`]).
    popover_open: bool,
    /// `:open` (w81 phase 2): see [`Document::is_open_element`].
    open: bool,
    /// `:modal` (w81 phase 2): see [`Document::is_dialog_modal`].
    modal: bool,
}

#[derive(Debug, Clone)]
struct Selector {
    compounds: Vec<Compound>,
    /// `combinators[i]` joins `compounds[i]` and `compounds[i + 1]`.
    combinators: Vec<Combinator>,
}

/// One token of a selector group: a compound slice (which may contain
/// bracketed attribute selectors) or an explicit combinator.
#[derive(Debug, Clone, Copy)]
enum SelToken<'a> {
    Compound(&'a str),
    Comb(Combinator),
}

impl Selector {
    /// Parse one comma-separated selector group, e.g.
    /// `div.main > p#x.note + [data-k="v"]`.
    ///
    /// Supported syntax per group: a chain of compound selectors joined
    /// by the descendant (whitespace), child (`>`), adjacent-sibling
    /// (`+`), or general-sibling (`~`) combinator. A compound selector is
    /// an optional type selector (or `*`) followed by any number of
    /// `#id`, `.class`, and `[attr]` / `[attr<op>=value]` parts in any
    /// order, with `<op>` one of `=` `~=` `|=` `^=` `$=` `*=`.
    ///
    /// Returns [`SelectorParseError`] when the group is empty or
    /// malformed (unlike the old never-match behavior, callers surface
    /// this as a syntax error).
    fn parse(group: &str) -> Result<Selector, SelectorParseError> {
        let tokens = tokenize_group(group)?;
        if tokens.is_empty() {
            return Err(SelectorParseError::new("empty selector"));
        }
        let mut compounds = Vec::new();
        let mut combinators = Vec::new();
        let mut expect_compound = true;
        for tok in tokens {
            match tok {
                SelToken::Comb(c) => {
                    if expect_compound {
                        return Err(SelectorParseError::new(
                            "unexpected combinator (leading or doubled)",
                        ));
                    }
                    combinators.push(c);
                    expect_compound = true;
                }
                SelToken::Compound(s) => {
                    if !expect_compound {
                        combinators.push(Combinator::Descendant);
                    }
                    compounds.push(parse_compound(s)?);
                    expect_compound = false;
                }
            }
        }
        if expect_compound {
            return Err(SelectorParseError::new("trailing combinator"));
        }
        debug_assert_eq!(combinators.len() + 1, compounds.len());
        Ok(Selector {
            compounds,
            combinators,
        })
    }
}

/// Split one selector group into compound slices and explicit
/// combinator tokens. `>`, `+`, and `~` outside `[...]` are combinators;
/// whitespace separates compounds (the descendant combinator).
/// Bracketed attribute selectors are kept intact inside compound
/// slices, including quoted strings that may contain whitespace or
/// combinator characters. Slicing is on char boundaries: the scan only
/// splits at ASCII bytes.
fn tokenize_group(group: &str) -> Result<Vec<SelToken<'_>>, SelectorParseError> {
    let err = |msg: &str| SelectorParseError::new(msg);
    let mut tokens = Vec::new();
    let bytes = group.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'>' || b == b'+' || b == b'~' {
            tokens.push(SelToken::Comb(match b {
                b'>' => Combinator::Child,
                b'+' => Combinator::NextSibling,
                _ => Combinator::SubsequentSibling,
            }));
            i += 1;
            continue;
        }
        // A compound: scan to whitespace or a combinator char at bracket
        // depth 0, tracking quotes so `]` / combinators inside a quoted
        // attribute value do not split or close the bracket early.
        let start = i;
        let mut quote: Option<u8> = None;
        let mut depth = 0u32;
        while i < bytes.len() {
            let c = bytes[i];
            if let Some(q) = quote {
                // No escape processing (v1 limitation): a backslash-quote
                // inside the value ends the string early and the group
                // then fails to parse as a syntax error.
                if c == q {
                    quote = None;
                }
                i += 1;
                continue;
            }
            match c {
                b'\'' | b'"' => {
                    quote = Some(c);
                    i += 1;
                }
                b'[' => {
                    depth += 1;
                    i += 1;
                }
                b']' => {
                    if depth == 0 {
                        return Err(err("stray ']'"));
                    }
                    depth -= 1;
                    i += 1;
                }
                b'>' | b'+' | b'~' if depth == 0 => break,
                _ if c.is_ascii_whitespace() && depth == 0 => break,
                _ => i += 1,
            }
        }
        if quote.is_some() {
            return Err(err("unterminated string in attribute selector"));
        }
        if depth != 0 {
            return Err(err("unterminated '[' in attribute selector"));
        }
        tokens.push(SelToken::Compound(&group[start..i]));
    }
    Ok(tokens)
}

/// Parse one compound selector: optional type/`*`, then `#id`, `.class`,
/// and `[attr]` / `[attr<op>=value]` parts in any order.
fn parse_compound(tok: &str) -> Result<Compound, SelectorParseError> {
    let err = |msg: &str| SelectorParseError::new(msg);
    let mut c = Compound::default();
    let mut any = false;
    let bytes = tok.as_bytes();
    let mut i = 0;
    if i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[' | b':') {
        let mut j = i;
        while j < bytes.len() && !matches!(bytes[j], b'.' | b'#' | b'[' | b':') {
            j += 1;
        }
        let tag = &tok[i..j];
        // A `]` here is stray: the tokenizer only lets `]` through inside
        // `[...]`, which the attr parser below consumes. Anything that is
        // not a CSS ident (e.g. `p:first-child`, `div!`) is a syntax
        // error, not a never-match.
        if tag.is_empty() || tag.bytes().any(|b| b == b']') {
            return Err(err("bad type selector"));
        }
        if tag != "*" && !tag.bytes().all(is_name_char) {
            return Err(err("invalid tag name in selector"));
        }
        c.tag = if tag == "*" {
            None
        } else {
            Some(tag.to_string())
        };
        any = true;
        i = j;
    }
    while i < bytes.len() {
        match bytes[i] {
            b'#' | b'.' => {
                let sigil = bytes[i];
                i += 1;
                let mut j = i;
                while j < bytes.len() && !matches!(bytes[j], b'.' | b'#' | b'[' | b':') {
                    j += 1;
                }
                let name = &tok[i..j];
                if name.is_empty()
                    || name.bytes().any(|b| b == b']')
                    || !name.bytes().all(is_name_char)
                {
                    return Err(err("bad id or class name in selector"));
                }
                if sigil == b'#' {
                    if c.id.is_some() {
                        return Err(err("duplicate id selector"));
                    }
                    c.id = Some(name.to_string());
                } else {
                    c.classes.push(name.to_string());
                }
                any = true;
                i = j;
            }
            b'[' => {
                let (attr, next) = parse_attr_selector(tok, i)?;
                c.attrs.push(attr);
                any = true;
                i = next;
            }
            // The one supported pseudo-class. Anything else
            // (`:hover`, `:not(...)`, `::backdrop`, ...) is a parse
            // error, exactly like the old "invalid tag name" outcome
            // for `p:first-child` — this parser never matched
            // pseudo-classes, it just failed later and less clearly.
            b':' => {
                i += 1;
                let mut j = i;
                while j < bytes.len() && !matches!(bytes[j], b'.' | b'#' | b'[' | b':') {
                    j += 1;
                }
                let name = &tok[i..j];
                // Pseudo-class names are ASCII case-insensitive in
                // CSS (the production selector engine lowercases
                // them before matching), so `:POPOVER-OPEN` matches
                // here too. Every other name still errors, including
                // the empty name from `::backdrop` and `:not(...)`.
                // w81 phase 2 adds `:open` and `:modal` (dialog).
                if name.eq_ignore_ascii_case("popover-open") {
                    c.popover_open = true;
                } else if name.eq_ignore_ascii_case("open") {
                    c.open = true;
                } else if name.eq_ignore_ascii_case("modal") {
                    c.modal = true;
                } else {
                    return Err(err("unsupported pseudo-class in selector"));
                }
                any = true;
                i = j;
            }
            _ => return Err(err("unexpected character in compound selector")),
        }
    }
    if !any {
        return Err(err("empty compound selector"));
    }
    Ok(c)
}

/// CSS ident character for selector names: ASCII alphanumerics, `-`,
/// `_`, and non-ASCII bytes (passed through whole; the tokenizer only
/// ever splits on ASCII, so byte boundaries stay on char boundaries).
fn is_name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b >= 0x80
}

/// Parse the `[...]` attribute selector at `tok[start]`
/// (`start` points at `[`). Returns the selector and the index just past
/// the closing `]`.
///
/// Grammar: `[` ws* name ws* (`<op>` ws* value ws*)? `]`, where `<op>` is
/// one of `=` `~=` `|=` `^=` `$=` `*=` and `value` is a quoted string or
/// an unquoted word. Operator-specific validity follows CSS: `~=` needs a
/// non-empty word value, and `|=` `^=` `$=` `*=` need a non-empty value;
/// violations are syntax errors, not just non-matches.
fn parse_attr_selector(
    tok: &str,
    start: usize,
) -> Result<(AttrSelector, usize), SelectorParseError> {
    let err = |msg: &str| SelectorParseError::new(format!("bad attribute selector: {msg}"));
    let bytes = tok.as_bytes();
    let mut i = start + 1;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    let name_start = i;
    // Name: CSS ident chars only — anything else (e.g. `!`) ends the
    // name and fails below at the `]` expectation, so `[data-x!="1"]`
    // is a syntax error rather than a match on an attribute named
    // `data-x!`.
    while i < bytes.len() && is_name_char(bytes[i]) {
        i += 1;
    }
    let name = &tok[name_start..i];
    if name.is_empty() {
        return Err(err("missing attribute name"));
    }
    skip_ws(&mut i);
    if i >= bytes.len() {
        return Err(err("unterminated '['"));
    }
    if bytes[i] == b']' {
        return Ok((
            AttrSelector {
                name: name.to_string(),
                op: AttrOp::Exists,
                value: String::new(),
            },
            i + 1,
        ));
    }
    let op = match bytes[i] {
        b'=' => {
            i += 1;
            AttrOp::Equals
        }
        b'~' | b'|' | b'^' | b'$' | b'*' => {
            if bytes.get(i + 1) != Some(&b'=') {
                return Err(err("expected '=' after operator"));
            }
            let op = match bytes[i] {
                b'~' => AttrOp::Includes,
                b'|' => AttrOp::DashMatch,
                b'^' => AttrOp::Prefix,
                b'$' => AttrOp::Suffix,
                _ => AttrOp::Substring,
            };
            i += 2;
            op
        }
        _ => return Err(err("expected operator or ']'")),
    };
    skip_ws(&mut i);
    if i >= bytes.len() {
        return Err(err("unterminated '['"));
    }
    let value = if bytes[i] == b'\'' || bytes[i] == b'"' {
        let q = bytes[i];
        i += 1;
        let vstart = i;
        while i < bytes.len() && bytes[i] != q {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(err("unterminated string"));
        }
        let v = tok[vstart..i].to_string();
        i += 1;
        v
    } else {
        let vstart = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b']' {
            i += 1;
        }
        tok[vstart..i].to_string()
    };
    match op {
        AttrOp::Includes if value.is_empty() || value.bytes().any(|b| b.is_ascii_whitespace()) => {
            return Err(err("~= value must be a single non-empty word"));
        }
        AttrOp::DashMatch | AttrOp::Prefix | AttrOp::Suffix | AttrOp::Substring
            if value.is_empty() =>
        {
            return Err(err("operator value must not be empty"));
        }
        _ => {}
    }
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b']') {
        return Err(err("expected ']'"));
    }
    Ok((
        AttrSelector {
            name: name.to_string(),
            op,
            value,
        },
        i + 1,
    ))
}

// ---------------------------------------------------------------------------
// Live HTMLCollection
// ---------------------------------------------------------------------------

/// A live view over the elements matching
/// [`Document::get_elements_by_tag_name`] or
/// [`Document::get_elements_by_class_name`]: the DOM `HTMLCollection`
/// analogue.
///
/// The query re-runs on every access, so the view reflects DOM mutations
/// made after it was created — no snapshot staleness, and no
/// cache-invalidation bookkeeping in the [`Document`]: each access costs
/// one pre-order walk, O(nodes). Call [`to_vec`](Self::to_vec) if you
/// need to iterate repeatedly.
///
/// Elements inside an HTML `<template>`'s contents fragment are never
/// matched (template contents are out of reach, as in the spec).
pub struct HtmlCollection<'a> {
    doc: &'a Document,
    query: CollectionQuery,
}

#[derive(Clone, Debug)]
enum CollectionQuery {
    TagName(TagNameQuery),
    ClassNames(Vec<String>),
}

/// A pre-atomized `getElementsByTagName` query: the raw text (for `"*"`)
/// plus the selector-name atoms resolved once at query construction, so
/// the per-node scan is an integer compare on the fast path.
#[derive(Clone, Debug)]
struct TagNameQuery {
    text: String,
    /// Case-sensitive atom (foreign elements).
    atom: Option<NameAtom>,
    /// ASCII case-insensitive atom (HTML elements).
    atom_insensitive: Option<NameAtom>,
}

impl TagNameQuery {
    fn new(tag: &str) -> Self {
        TagNameQuery {
            text: tag.to_string(),
            atom: NameAtom::lookup(tag),
            atom_insensitive: NameAtom::lookup_html(tag),
        }
    }

    fn matches(&self, data: &ElementData) -> bool {
        if self.text == "*" {
            return true;
        }
        if data.namespace == Namespace::Html {
            // Spill-first ordering (mirrors `bowser_css::matching`): an
            // element whose tag name is not in the atom table — e.g.
            // a foreign-namespace name from `createElementNS`, whose
            // case is preserved and which spills, or an unknown
            // (custom) HTML tag — falls back to the ASCII
            // case-insensitive string compare instead of silently
            // missing on `UNKNOWN == atom`. A mixed-case HTML
            // well-known name is not such a case anymore:
            // `createElementNS` lowercases HTML-namespace names
            // since w80fix F1, so `createElementNS(Namespace::Html,
            // "DIV")` becomes `div` and matches via its atom.
            if data.tag_name.atom() == NameAtom::UNKNOWN {
                data.tag_name.as_str().eq_ignore_ascii_case(&self.text)
            } else {
                match self.atom_insensitive {
                    Some(a) => data.tag_name.atom() == a,
                    None => data.tag_name.as_str().eq_ignore_ascii_case(&self.text),
                }
            }
        } else {
            match self.atom {
                Some(a) => data.tag_name.atom() == a,
                None => data.tag_name.as_str() == self.text,
            }
        }
    }
}

impl<'a> HtmlCollection<'a> {
    /// Number of matching elements, in document order. Re-runs the query.
    pub fn len(&self) -> usize {
        let mut n = 0;
        self.doc.walk_preorder(self.doc.root(), |c| {
            if self.matches_node(c) {
                n += 1;
            }
            true
        });
        n
    }

    /// True when no element matches. Re-runs the query (stops at the
    /// first hit).
    pub fn is_empty(&self) -> bool {
        let mut found = false;
        self.doc.walk_preorder(self.doc.root(), |c| {
            if self.matches_node(c) {
                found = true;
                false
            } else {
                true
            }
        });
        !found
    }

    /// The `index`-th matching element in document order, or `None`.
    /// Re-runs the query.
    pub fn item(&self, index: usize) -> Option<NodeId> {
        let mut seen = 0;
        let mut out = None;
        self.doc.walk_preorder(self.doc.root(), |c| {
            if self.matches_node(c) {
                if seen == index {
                    out = Some(c);
                    return false;
                }
                seen += 1;
            }
            true
        });
        out
    }

    /// The first matching element in document order, or `None`.
    /// Re-runs the query.
    pub fn first(&self) -> Option<NodeId> {
        self.item(0)
    }

    /// All matching elements in document order. Re-runs the query.
    pub fn to_vec(&self) -> Vec<NodeId> {
        let mut out = Vec::new();
        self.doc.walk_preorder(self.doc.root(), |c| {
            if self.matches_node(c) {
                out.push(c);
            }
            true
        });
        out
    }

    /// Iterate the matching elements in document order. Re-runs the query
    /// (the walk happens eagerly, when the iterator is created).
    pub fn iter(&self) -> impl Iterator<Item = NodeId> + 'a {
        self.to_vec().into_iter()
    }

    fn matches_node(&self, n: NodeId) -> bool {
        let NodeKind::Element(data) = self.doc.kind(n) else {
            return false;
        };
        match &self.query {
            CollectionQuery::TagName(q) => q.matches(data),
            CollectionQuery::ClassNames(want) => {
                // An empty class list matches nothing, per the spec.
                if want.is_empty() {
                    return false;
                }
                let class_attr = self.doc.get_attribute(n, "class").unwrap_or("");
                want.iter()
                    .all(|c| class_attr.split_ascii_whitespace().any(|have| have == *c))
            }
        }
    }
}

impl<'a> IntoIterator for HtmlCollection<'a> {
    type Item = NodeId;
    type IntoIter = std::vec::IntoIter<NodeId>;
    fn into_iter(self) -> Self::IntoIter {
        self.to_vec().into_iter()
    }
}

impl Document {
    fn element_matches(&self, el: NodeId, c: &Compound) -> bool {
        let NodeKind::Element(data) = self.kind(el) else {
            return false;
        };
        if let Some(tag) = &c.tag {
            let same = if data.namespace == Namespace::Html {
                data.tag_name.eq_ignore_ascii_case(tag)
            } else {
                data.tag_name == *tag
            };
            if !same {
                return false;
            }
        }
        if let Some(id) = &c.id
            && self.get_attribute(el, "id") != Some(id.as_str())
        {
            return false;
        }
        if !c.classes.is_empty() {
            let class_attr = self.get_attribute(el, "class").unwrap_or("");
            for want in &c.classes {
                if !class_attr
                    .split_ascii_whitespace()
                    .any(|have| have == *want)
                {
                    return false;
                }
            }
        }
        for a in &c.attrs {
            // Name lookup goes through `get_attribute`, so HTML elements
            // match attribute names ASCII case-insensitively, like the
            // DOM. Values are always case-sensitive here (the CSS `i`
            // flag is not supported).
            let have = self.get_attribute(el, &a.name);
            let ok = match a.op {
                AttrOp::Exists => have.is_some(),
                AttrOp::Equals => have == Some(a.value.as_str()),
                AttrOp::Includes => {
                    have.is_some_and(|v| v.split_ascii_whitespace().any(|w| w == a.value))
                }
                AttrOp::DashMatch => have.is_some_and(|v| {
                    v == a.value
                        || v.strip_prefix(a.value.as_str())
                            .is_some_and(|rest| rest.starts_with('-'))
                }),
                AttrOp::Prefix => have.is_some_and(|v| v.starts_with(a.value.as_str())),
                AttrOp::Suffix => have.is_some_and(|v| v.ends_with(a.value.as_str())),
                AttrOp::Substring => have.is_some_and(|v| v.contains(a.value.as_str())),
            };
            if !ok {
                return false;
            }
        }
        if c.popover_open && !self.is_popover_open(el) {
            return false;
        }
        if c.open && !self.is_open_element(el) {
            return false;
        }
        if c.modal && !self.is_dialog_modal(el) {
            return false;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

/// HTML void elements: serialized without an end tag (HTML namespace only).
const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

/// HTML raw-text elements: their text children serialize literally, never
/// entity-escaped (WHATWG fragment serialization algorithm). `title` and
/// `textarea` are RCDATA, not raw text: their contents are entity-decoded
/// on parse and must be re-escaped here, so they are deliberately absent.
const RAW_TEXT_ELEMENTS: &[&str] = &["script", "style", "xmp", "iframe", "noembed", "noframes"];

/// True when `node` is a text node whose parent is an HTML-namespace
/// raw-text element.
fn is_raw_text_child(doc: &Document, node: NodeId) -> bool {
    match doc.parent(node).and_then(|p| doc.element_data(p)) {
        Some(data) => {
            data.namespace == Namespace::Html && RAW_TEXT_ELEMENTS.contains(&data.tag_name.as_str())
        }
        None => false,
    }
}

enum StackItem {
    Node(NodeId),
    /// Closing tag for `NodeId`, which must be an element; the tag name
    /// is re-read from the arena instead of cloning a `String` per
    /// element.
    EndTag(NodeId),
}

impl Document {
    fn serialize_open(&self, node: NodeId, out: &mut String, stack: &mut Vec<StackItem>) {
        match self.kind(node) {
            NodeKind::Document | NodeKind::DocumentFragment => {
                push_children_reversed(self, node, stack);
            }
            NodeKind::DocumentType(d) => {
                out.push_str("<!DOCTYPE ");
                out.push_str(&d.name);
                match (&d.public_id, &d.system_id) {
                    (Some(pid), Some(sid)) => {
                        out.push_str(" PUBLIC \"");
                        out.push_str(pid);
                        out.push_str("\" \"");
                        out.push_str(sid);
                        out.push('"');
                    }
                    (Some(pid), None) => {
                        out.push_str(" PUBLIC \"");
                        out.push_str(pid);
                        out.push('"');
                    }
                    (None, Some(sid)) => {
                        out.push_str(" SYSTEM \"");
                        out.push_str(sid);
                        out.push('"');
                    }
                    (None, None) => {}
                }
                out.push('>');
            }
            NodeKind::Text(t) => {
                // Raw-text elements (script, style, ...) serialize their
                // text children literally per the WHATWG fragment
                // serialization algorithm; everything else is escaped.
                if is_raw_text_child(self, node) {
                    out.push_str(t);
                } else {
                    escape_text(t, out);
                }
            }
            NodeKind::Comment(c) => {
                out.push_str("<!--");
                out.push_str(c);
                out.push_str("-->");
            }
            NodeKind::ProcessingInstruction { target, data } => {
                out.push_str("<?");
                out.push_str(target);
                if !data.is_empty() {
                    out.push(' ');
                    out.push_str(data);
                }
                out.push_str("?>");
            }
            NodeKind::Element(data) => {
                let void = data.namespace == Namespace::Html
                    && VOID_ELEMENTS.contains(&data.tag_name.as_str());
                out.push('<');
                out.push_str(&data.tag_name);
                for a in &data.attributes {
                    out.push(' ');
                    out.push_str(&a.name);
                    out.push_str("=\"");
                    escape_attr(&a.value, out);
                    out.push('"');
                }
                if void {
                    out.push('>');
                } else {
                    out.push('>');
                    stack.push(StackItem::EndTag(node));
                    push_children_reversed(self, node, stack);
                }
                // A declarative shadow root re-emits as
                // `<template shadowrootmode>` (WHATWG HTML 13.3 step 4),
                // first inside the host, so a parse→serialize→parse
                // round-trip reattaches it instead of silently dropping
                // it. The light-DOM children above are only queued on the
                // stack, so writing the template inline here keeps it
                // first.
                if let Some(shadow) = &data.shadow_root {
                    self.serialize_shadow_template(shadow, out);
                }
            }
        }
    }

    /// Append one declarative shadow root as `<template shadowrootmode>`
    /// (WHATWG HTML 13.3 step 4): the mode plus the reflected boolean
    /// flags, the shadow children, and the close tag. Shared by
    /// `serialize_open` (host elements) and `inner_html` (which
    /// serializes the host's children directly and would otherwise skip
    /// the root).
    fn serialize_shadow_template(&self, shadow: &ShadowRootData, out: &mut String) {
        out.push_str("<template shadowrootmode=\"");
        out.push_str(match shadow.mode {
            ShadowRootMode::Open => "open",
            ShadowRootMode::Closed => "closed",
        });
        out.push('"');
        if shadow.delegates_focus {
            out.push_str(" shadowrootdelegatesfocus=\"\"");
        }
        if shadow.clonable {
            out.push_str(" shadowrootclonable=\"\"");
        }
        out.push('>');
        out.push_str(&self.serialize_node(shadow.root));
        out.push_str("</template>");
    }
}

/// Push a node's children onto `stack` in reverse document order, using
/// the last-child/prev-sibling links so no temporary list is allocated.
fn push_children_reversed(doc: &Document, node: NodeId, stack: &mut Vec<StackItem>) {
    let mut kid = doc.node(node).last_child;
    while let Some(k) = kid {
        stack.push(StackItem::Node(k));
        kid = doc.node(k).prev_sibling;
    }
}

/// Escape text content by scanning bytes for the (ASCII) special bytes
/// and copying the runs between them, instead of pushing one `char` at a
/// time. Slicing is on char boundaries: every match position is either an
/// ASCII byte or the 0xC2 lead byte of U+00A0, both of which start a char.
fn escape_text(t: &str, out: &mut String) {
    out.reserve(t.len());
    escape_bytes(t, out, &[(b'&', "&amp;"), (b'<', "&lt;"), (b'>', "&gt;")]);
}

fn escape_attr(v: &str, out: &mut String) {
    out.reserve(v.len());
    escape_bytes(v, out, &[(b'&', "&amp;"), (b'"', "&quot;")]);
}

/// Shared byte scanner for the escapers above. `table` maps a special
/// byte to its entity; U+00A0 (bytes C2 A0) maps to `&nbsp;` in both.
fn escape_bytes(s: &str, out: &mut String, table: &[(u8, &str)]) {
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let mut rep: Option<&str> = None;
        for &(special, entity) in table {
            if b == special {
                rep = Some(entity);
                break;
            }
        }
        let mut len = 1;
        if rep.is_none() && b == 0xC2 && bytes.get(i + 1) == Some(&0xA0) {
            rep = Some("&nbsp;");
            len = 2;
        }
        match rep {
            Some(r) => {
                out.push_str(&s[start..i]);
                out.push_str(r);
                i += len;
                start = i;
            }
            None => i += 1,
        }
    }
    out.push_str(&s[start..]);
}

/// Wave 65 perf tests: the [`Attributes`] small-storage and the
/// atom-keyed id index. Behavior pins: every test below passed on the
/// old `Vec<Attribute>` / `HashMap<String, NodeId>` representation too,
/// except the two size pins, which record the measured win
/// (`ElementData` 88 -> 80 bytes).
#[cfg(test)]
mod w65_p_dom_tests {
    use super::*;

    #[test]
    fn attributes_storage_is_compact_when_empty() {
        // A boxed slice is a fat pointer: 16 bytes inline (vs 24 for
        // Vec), still with no allocation when empty.
        assert_eq!(std::mem::size_of::<Attributes>(), 16);
        assert_eq!(
            std::mem::size_of::<Attributes>(),
            std::mem::size_of::<Option<Box<[Attribute]>>>()
        );
        let a = Attributes::new();
        assert!(a.is_empty());
        assert_eq!(a.len(), 0);
        assert!(a.0.is_none(), "empty Attributes must hold no allocation");
        assert_eq!(a.as_slice(), &[] as &[Attribute]);
    }

    #[test]
    fn element_data_shrank_by_eight_bytes() {
        // 24-byte inline Vec -> 16-byte Option<Box<[Attribute]>>: 8 bytes
        // saved per element node (measured 88 -> 80), and no allocation
        // at all for the common attribute-less element.
        assert_eq!(std::mem::size_of::<ElementData>(), 80);
    }

    #[test]
    fn attributes_push_retain_roundtrip() {
        let mut a = Attributes::new();
        a.push(Attribute::plain("id".into(), "x".into()));
        a.push(Attribute::plain("class".into(), "c".into()));
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].name.as_str(), "id");
        assert_eq!(a[1].value.as_str(), "c");
        assert!(a.0.is_some());
        // Deref read paths agree with the old Vec.
        assert_eq!(a.iter().count(), 2);
        assert_eq!(a.as_slice()[1].name.as_str(), "class");
        a.retain(|attr| attr.name.as_str() != "id");
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].value.as_str(), "c");
        // Removing the last attribute frees back to the empty
        // representation.
        a.retain(|_| false);
        assert!(a.is_empty());
        assert!(a.0.is_none());
    }

    #[test]
    fn attributes_from_iter() {
        let empty: Attributes = Vec::<Attribute>::new().into_iter().collect();
        assert!(empty.0.is_none());
        let two: Attributes = vec![
            Attribute::plain("a".into(), "1".into()),
            Attribute::plain("b".into(), "2".into()),
        ]
        .into_iter()
        .collect();
        assert_eq!(two.len(), 2);
        // Clone/eq behave element-wise, like the old Vec.
        assert_eq!(two.clone(), two);
        assert_ne!(two, Attributes::new());
    }

    #[test]
    fn id_index_tracks_rename() {
        let mut doc = Document::new();
        let root = doc.root();
        let e = doc.create_element("div");
        doc.append_child(root, e);
        assert_eq!(doc.get_element_by_id("a"), None);
        doc.set_attribute(e, "id", "a");
        assert_eq!(doc.get_element_by_id("a"), Some(e));
        // Same-value rewrite: index undisturbed.
        doc.set_attribute(e, "id", "a");
        assert_eq!(doc.get_element_by_id("a"), Some(e));
        // Rename: old id gone, new id present.
        doc.set_attribute(e, "id", "b");
        assert_eq!(doc.get_element_by_id("a"), None);
        assert_eq!(doc.get_element_by_id("b"), Some(e));
        doc.remove_attribute(e, "id");
        assert_eq!(doc.get_element_by_id("b"), None);
    }

    #[test]
    fn id_index_duplicate_first_in_document_order() {
        let mut doc = Document::new();
        // A container: the document node itself takes only one element
        // child per DOM validity, so duplicates need a real parent.
        let root = doc.create_element("div");
        doc.append_child(doc.root(), root);
        let a = doc.create_element("div");
        let b = doc.create_element("span");
        doc.append_child(root, a);
        doc.append_child(root, b);
        doc.set_attribute(a, "id", "dup");
        doc.set_attribute(b, "id", "dup");
        assert_eq!(doc.get_element_by_id("dup"), Some(a));
        // Losing the winner repairs to the next in document order.
        doc.remove_attribute(a, "id");
        assert_eq!(doc.get_element_by_id("dup"), Some(b));
        // And back again on re-gain.
        doc.set_attribute(a, "id", "dup");
        assert_eq!(doc.get_element_by_id("dup"), Some(a));
    }

    #[test]
    fn id_index_ignores_detached_subtrees() {
        let mut doc = Document::new();
        let root = doc.root();
        let e = doc.create_element("div");
        doc.set_attribute(e, "id", "detached");
        assert_eq!(doc.get_element_by_id("detached"), None);
        doc.append_child(root, e);
        assert_eq!(doc.get_element_by_id("detached"), Some(e));
        doc.remove_child(root, e);
        assert_eq!(doc.get_element_by_id("detached"), None);
        // Re-attaching re-indexes.
        doc.append_child(root, e);
        assert_eq!(doc.get_element_by_id("detached"), Some(e));
    }

    #[test]
    fn id_index_parse_duplicate_first_wins() {
        let (doc, _) = Document::parse_html(b"<div id=\"d\"></div><p id=\"d\"></p>");
        let first = doc.get_elements_by_tag_name("div").item(0).unwrap();
        assert_eq!(doc.get_element_by_id("d"), Some(first));
    }

    #[test]
    fn quirks_mode_field_matches_parse_return() {
        // w77 quirks plumbing: the mode returned by `parse_html` must
        // also be the mode the document carries, for all three modes,
        // so downstream layout/style need no separate threading.
        assert_eq!(Document::new().quirks_mode(), QuirksMode::NoQuirks);
        let (doc, q) = Document::parse_html(b"<!DOCTYPE html><html></html>");
        assert_eq!(q, QuirksMode::NoQuirks);
        assert_eq!(doc.quirks_mode(), QuirksMode::NoQuirks);
        let (doc, q) = Document::parse_html(
            b"<!DOCTYPE html PUBLIC \"-//W3C//DTD HTML 4.01 Transitional//EN\" \"http://www.w3.org/TR/html4/loose.dtd\"><html></html>",
        );
        assert_eq!(q, QuirksMode::LimitedQuirks);
        assert_eq!(doc.quirks_mode(), QuirksMode::LimitedQuirks);
        let (doc, q) = Document::parse_html(b"<html></html>");
        assert_eq!(q, QuirksMode::Quirks);
        assert_eq!(doc.quirks_mode(), QuirksMode::Quirks);
        let mut doc = Document::new();
        doc.set_quirks_mode(QuirksMode::Quirks);
        assert_eq!(doc.quirks_mode(), QuirksMode::Quirks);
    }

    #[test]
    fn id_index_foreign_id_is_case_sensitive() {
        // SVG: only the exact name "id" feeds the index, matching
        // `is_id_name`'s exact-match rule for foreign elements.
        let mut doc = Document::new();
        let root = doc.root();
        let e = doc.create_element_ns(Namespace::Svg, "rect");
        doc.append_child(root, e);
        doc.set_attribute(e, "id", "s");
        assert_eq!(doc.get_element_by_id("s"), Some(e));
        let f = doc.create_element_ns(Namespace::Svg, "circle");
        doc.append_child(root, f);
        doc.set_attribute(f, "ID", "t");
        assert_eq!(doc.get_element_by_id("t"), None);
        assert_eq!(doc.get_attribute(f, "ID"), Some("t"));
    }

    #[test]
    fn id_lookup_miss_allocates_nothing_observable() {
        // A never-seen id misses without growing any table: repeated
        // misses are pure lookups.
        let mut doc = Document::new();
        let root = doc.root();
        let e = doc.create_element("div");
        doc.append_child(root, e);
        doc.set_attribute(e, "id", "real");
        for _ in 0..10 {
            assert_eq!(doc.get_element_by_id("never-seen"), None);
        }
        assert_eq!(doc.get_element_by_id("real"), Some(e));
    }
}

#[cfg(test)]
mod w81_light_dismiss_tests {
    use super::*;

    /// One shared stage under the document root: a Document node
    /// accepts a single element child, so every test element hangs
    /// off this one host (separate top-level hosts are silently
    /// rejected by `append_child`'s document-validity check).
    fn stage(doc: &mut Document) -> NodeId {
        let host = doc.create_element("div");
        doc.append_child(doc.root(), host);
        host
    }

    fn attached(doc: &mut Document, host: NodeId, tag: &str) -> NodeId {
        let el = doc.create_element(tag);
        doc.append_child(host, el);
        el
    }

    fn open_modal(doc: &mut Document, host: NodeId) -> NodeId {
        let dlg = attached(doc, host, "dialog");
        doc.show_dialog_modal(dlg).expect("showModal");
        dlg
    }

    fn open_popover(doc: &mut Document, host: NodeId, state: &str) -> NodeId {
        let pop = attached(doc, host, "div");
        doc.set_attribute(pop, "popover", state);
        doc.show_popover(pop).expect("showPopover");
        pop
    }

    #[test]
    fn escape_target_is_top_layer_member_only() {
        let mut doc = Document::new();
        assert_eq!(
            doc.escape_targets(),
            Vec::<EscapeTarget>::new(),
            "nothing open"
        );
        let host = stage(&mut doc);
        let dlg = open_modal(&mut doc, host);
        assert_eq!(doc.escape_targets(), vec![EscapeTarget::ModalDialog(dlg)]);
        // An auto popover above the dialog does not win
        // outright: the dialog precedes it in canonical
        // order, and one Escape closes both (w86 A1).
        let pop = open_popover(&mut doc, host, "auto");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::ModalDialog(dlg),
                EscapeTarget::AutoPopover(pop)
            ]
        );
        // Hiding the popover hands the key back to the dialog.
        doc.hide_popover(pop).expect("hide");
        assert_eq!(doc.escape_targets(), vec![EscapeTarget::ModalDialog(dlg)]);
        // A manual popover on top dismisses nothing itself,
        // and does not block the dialog below it (w86 A6).
        let manual = open_popover(&mut doc, host, "manual");
        assert_eq!(doc.escape_targets(), vec![EscapeTarget::ModalDialog(dlg)]);
        doc.hide_popover(manual).expect("hide manual");
        assert_eq!(doc.escape_targets(), vec![EscapeTarget::ModalDialog(dlg)]);
        // A hint popover on top likewise neither closes nor
        // blocks.
        let hint = open_popover(&mut doc, host, "hint");
        assert_eq!(doc.escape_targets(), vec![EscapeTarget::ModalDialog(dlg)]);
        doc.hide_popover(hint).expect("hide hint");
    }

    #[test]
    fn escape_close_keeps_dialog_return_value() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal(&mut doc, host);
        doc.set_dialog_return_value(dlg, "ok");
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::ModalDialog(dlg))
        );
        // Escape closes with no argument: the stored value survives.
        assert!(doc.close_dialog(dlg, None).expect("close"));
        assert!(!doc.is_dialog_open(dlg));
        assert_eq!(doc.dialog_return_value(dlg), "ok");
    }

    #[test]
    fn topmost_queries_ignore_lower_members() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal(&mut doc, host);
        let manual = open_popover(&mut doc, host, "manual");
        let auto = open_popover(&mut doc, host, "auto");
        assert_eq!(doc.topmost_modal_dialog(), Some(dlg));
        assert_eq!(doc.topmost_auto_popover(), Some(auto));
        // The manual popover is open but never an auto candidate.
        assert!(doc.is_popover_open(manual));
        assert_ne!(doc.topmost_auto_popover(), Some(manual));
    }

    #[test]
    fn light_dismiss_closes_only_topmost_auto_on_outside_press() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let manual = open_popover(&mut doc, host, "manual");
        let auto = open_popover(&mut doc, host, "auto");
        // No hit (backdrop / empty area) is outside: only the auto
        // popover closes, the manual one stays.
        assert_eq!(doc.light_dismiss_popover(None), vec![auto]);
        assert!(!doc.is_popover_open(auto));
        assert!(doc.is_popover_open(manual));
        // Nothing dismissible left: a further outside press is a no-op.
        assert_eq!(doc.light_dismiss_popover(None), Vec::<NodeId>::new());

        // Inside presses never dismiss, neither on the popover
        // itself nor on a descendant.
        let auto2 = open_popover(&mut doc, host, "auto");
        let inner = doc.create_element("span");
        doc.append_child(auto2, inner);
        assert_eq!(doc.light_dismiss_popover(Some(auto2)), Vec::<NodeId>::new());
        assert_eq!(doc.light_dismiss_popover(Some(inner)), Vec::<NodeId>::new());
        assert!(doc.is_popover_open(auto2));
        // An unrelated element is outside: it dismisses.
        let other = attached(&mut doc, host, "div");
        assert_eq!(doc.light_dismiss_popover(Some(other)), vec![auto2]);
        assert!(!doc.is_popover_open(auto2));
    }

    #[test]
    fn show_dialog_modal_moves_popover_promoted_dialog_to_end() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "popover", "auto");
        doc.show_popover(dlg).expect("show as popover");
        let manual = open_popover(&mut doc, host, "manual");
        assert_eq!(
            doc.top_layer().last(),
            Some(&manual),
            "precondition: the manual popover sits above the dialog"
        );
        doc.show_dialog_modal(dlg).expect("showModal");
        assert!(doc.is_dialog_modal(dlg));
        assert_eq!(
            doc.top_layer().last(),
            Some(&dlg),
            "modal promotion must move the dialog to the end, not keep its popover position"
        );
    }

    #[test]
    fn show_popover_never_victimises_a_modal_dialog() {
        // w84fix C10: a `<dialog popover=auto>` shown via
        // `showModal` is not in the spec's showing auto popover
        // list (never opened in popover mode), so showing a
        // second auto popover must leave it fully intact: still
        // open, still modal, still in the top layer, and the
        // show must report no victims. The old attribute-only
        // filter demoted it and stranded `:modal` true outside
        // the top layer with `open` still set.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "popover", "auto");
        doc.show_dialog_modal(dlg).expect("showModal");
        let pop = open_popover(&mut doc, host, "auto");
        // Re-show path needs a fresh popover: hide the first,
        // then show a second one while the dialog is modal.
        doc.hide_popover(pop).expect("hide");
        let pop2 = attached(&mut doc, host, "div");
        doc.set_attribute(pop2, "popover", "auto");
        let closed = doc.show_popover(pop2).expect("show second");
        assert!(
            closed.is_empty(),
            "a modal dialog must never be an auto-close victim, got {closed:?}"
        );
        assert!(doc.is_dialog_open(dlg));
        assert!(doc.is_dialog_modal(dlg));
        assert!(doc.is_in_top_layer(dlg));
        assert!(doc.is_popover_open(pop2));
        // And the reverse direction still works: a dialog
        // shown via `showPopover` (not modal) IS a victim.
        let dlg2 = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg2, "popover", "auto");
        doc.hide_popover(pop2).expect("hide second");
        doc.show_popover(dlg2).expect("show dialog as popover");
        assert!(!doc.is_dialog_modal(dlg2));
        let pop3 = attached(&mut doc, host, "div");
        doc.set_attribute(pop3, "popover", "auto");
        let closed = doc.show_popover(pop3).expect("show third");
        assert_eq!(closed, vec![dlg2]);
        assert!(!doc.is_popover_open(dlg2));
    }

    #[test]
    fn light_dismiss_never_targets_a_modal_dialog() {
        // w84fix C10, light-dismiss twin of the victim fix: a
        // modal dialog with `popover=auto` on top is not the
        // topmost auto popover, so an outside press dismisses
        // nothing and leaves the dialog modal and open.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "popover", "auto");
        doc.show_dialog_modal(dlg).expect("showModal");
        assert_eq!(doc.topmost_auto_popover(), None);
        assert_eq!(doc.light_dismiss_candidate(None), None);
        assert_eq!(doc.light_dismiss_popover(None), Vec::<NodeId>::new());
        assert!(doc.is_dialog_modal(dlg));
        assert!(doc.is_dialog_open(dlg));
        assert!(doc.is_in_top_layer(dlg));
    }

    #[test]
    fn light_dismiss_candidate_is_a_pure_query() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        assert_eq!(doc.light_dismiss_candidate(None), Some(auto));
        assert!(
            doc.is_popover_open(auto),
            "naming the candidate must not dismiss it"
        );
        let other = attached(&mut doc, host, "div");
        assert_eq!(doc.light_dismiss_candidate(Some(other)), Some(auto));
        assert_eq!(doc.light_dismiss_candidate(Some(auto)), None);
        let inner = doc.create_element("span");
        doc.append_child(auto, inner);
        assert_eq!(doc.light_dismiss_candidate(Some(inner)), None);
    }

    #[test]
    fn light_dismiss_never_closes_manual_and_show_hides_auto_below_modal() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let manual = open_popover(&mut doc, host, "manual");
        assert_eq!(doc.light_dismiss_popover(None), Vec::<NodeId>::new());
        assert!(doc.is_popover_open(manual));

        // w85 revision (Chrome 155 probe RESULTS.md §2a/§2b):
        // the old second half pinned "a modal dialog above an
        // auto popover blocks the press, the popover below
        // survives". That state no longer arises: showing the
        // modal hides the auto at show time (the Chrome
        // datum: auto-then-showModal leaves the auto closed
        // before any click), and an auto below a *manual*
        // popover DOES dismiss on an outside click (pinned by
        // light_dismiss_hides_auto_below_manual below). So
        // this half now pins the show-time rule itself: after
        // showModal the auto is already closed, the dialog is
        // modal, and a further outside press dismisses
        // nothing.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let dlg = open_modal(&mut doc, host);
        assert!(
            !doc.is_popover_open(auto),
            "showModal must hide the open auto popover at show time"
        );
        assert!(doc.is_dialog_modal(dlg));
        assert_eq!(doc.light_dismiss_popover(None), Vec::<NodeId>::new());
    }

    #[test]
    fn light_dismiss_hides_auto_below_manual_and_above_modal() {
        // w85, Chrome 155 probe §2b: a manual popover above
        // an auto does NOT shield it — an outside click
        // dismisses the auto below, the manual stays open.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let manual = open_popover(&mut doc, host, "manual");
        assert_eq!(doc.light_dismiss_popovers_until(None), vec![auto]);
        assert_eq!(doc.light_dismiss_popover(None), vec![auto]);
        assert!(!doc.is_popover_open(auto));
        assert!(doc.is_popover_open(manual));

        // w85, Chrome 155 probe §2c: an auto above a modal
        // dialog dismisses on a click inside the dialog but
        // outside the popover (the click's popover ancestor
        // is `None`, so hide-all-until hides every auto).
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal(&mut doc, host);
        let auto = open_popover(&mut doc, host, "auto");
        let sibling = attached(&mut doc, host, "div");
        assert_eq!(doc.popover_light_dismiss_ancestor(Some(sibling)), None);
        assert_eq!(doc.light_dismiss_popovers_until(None), vec![auto]);
        assert_eq!(doc.light_dismiss_popover(Some(sibling)), vec![auto]);
        assert!(!doc.is_popover_open(auto));
        assert!(doc.is_dialog_modal(dlg));
        assert!(doc.is_dialog_open(dlg));
    }

    #[test]
    fn light_dismiss_popover_matches_until_inside_manual_above_auto() {
        // w85: the pre-delegation one-shot hid the auto
        // below a manual popover on a click inside the
        // manual (the candidate keys only on the auto,
        // not on what sits above it). The production
        // until-set stops before the manual ancestor, so
        // the auto survives; the delegated one-shot must
        // agree with it.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let manual = open_popover(&mut doc, host, "manual");
        let inner = doc.create_element("span");
        doc.append_child(manual, inner);
        assert_eq!(
            doc.popover_light_dismiss_ancestor(Some(inner)),
            Some(manual)
        );
        assert_eq!(
            doc.light_dismiss_popovers_until(Some(manual)),
            Vec::<NodeId>::new()
        );
        assert_eq!(doc.light_dismiss_popover(Some(inner)), Vec::<NodeId>::new());
        assert!(doc.is_popover_open(auto));
        assert!(doc.is_popover_open(manual));
        // Control: an outside click still hides the auto.
        assert_eq!(doc.light_dismiss_popovers_until(None), vec![auto]);
        assert_eq!(doc.light_dismiss_popover(None), vec![auto]);
        assert!(!doc.is_popover_open(auto));
        assert!(doc.is_popover_open(manual));
    }

    #[test]
    fn light_dismiss_popover_hides_all_nested_autos_on_outside_click() {
        // w85: sibling autos victimise each other at show
        // time, so the multi-auto case is nested autos.
        // The pre-delegation one-shot hid only the inner
        // auto; the until-set (and now the delegated
        // one-shot) hides every auto, topmost first,
        // returning the whole set, topmost first.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let outer = open_popover(&mut doc, host, "auto");
        let inner = attached(&mut doc, outer, "div");
        doc.set_attribute(inner, "popover", "auto");
        doc.show_popover(inner).expect("show nested auto");
        assert_eq!(doc.light_dismiss_popovers_until(None), vec![inner, outer]);
        assert_eq!(doc.light_dismiss_popover(None), vec![inner, outer]);
        assert!(!doc.is_popover_open(inner));
        assert!(
            !doc.is_popover_open(outer),
            "an outside click hides every auto, not just the topmost"
        );
    }

    #[test]
    fn light_dismiss_popover_click_inside_retained_auto_shields_live_auto_below() {
        // w85fix S5, third one-shot divergence: a live
        // auto below a retained auto, with a click inside
        // the retained popover, must survive. The old
        // one-shot keyed only on the live topmost auto
        // and hid it (the click was not inside the live
        // auto); the delegated one-shot stops at the
        // retained ancestor's original position and
        // returns empty. Nesting is what lets both
        // coexist: sibling autos victimise each other at
        // show time, so a retained-above-live pair only
        // arises nested (cf.
        // `light_dismiss_until_stops_at_retained_ancestor_position`).
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let outer = open_popover(&mut doc, host, "auto");
        let inner = attached(&mut doc, outer, "div");
        doc.set_attribute(inner, "popover", "auto");
        doc.show_popover(inner).expect("show nested auto");
        let clicked = attached(&mut doc, inner, "span");
        doc.hide_popover_deferred(inner, 60.0).expect("hide inner");
        assert!(doc.is_exit_retained(inner));
        assert_eq!(
            doc.light_dismiss_popover(Some(clicked)),
            Vec::<NodeId>::new(),
            "a click inside the retained auto must shield the live auto below it"
        );
        assert!(doc.is_popover_open(outer));
        assert!(doc.is_exit_retained(inner));
        // Control: an outside click still hides the live auto.
        assert_eq!(doc.light_dismiss_popover(None), vec![outer]);
        assert!(!doc.is_popover_open(outer));
    }

    #[test]
    fn escape_none_dialogs_never_block_fallthrough() {
        // w86, Chrome 155 A4/A5/A8: a closedby=none dialog
        // (modal or not) never closes on Escape and NEVER
        // blocks anything below it — the escapable dialog
        // below still closes, and an auto above a none-modal
        // still closes. The w85 pin (None, no fallthrough)
        // is replaced: A8 contradicts it directly.
        // A8: escapable non-modal dialog below a none modal.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let below = attached(&mut doc, host, "dialog");
        doc.set_attribute(below, "closedby", "any");
        doc.show_dialog(below).expect("show non-modal");
        assert_eq!(
            doc.escape_targets(),
            vec![EscapeTarget::NonModalDialog(below)]
        );
        let modal = attached(&mut doc, host, "dialog");
        doc.set_attribute(modal, "closedby", "none");
        doc.show_dialog_modal(modal).expect("showModal");
        assert_eq!(doc.top_layer().last(), Some(&modal));
        assert_eq!(
            doc.escape_targets(),
            vec![EscapeTarget::NonModalDialog(below)],
            "none modal must not block Escape to the escapable dialog below (A8)"
        );
        assert!(doc.is_dialog_open(below));
        assert!(doc.is_dialog_open(modal));

        // A5: none non-modal above an escapable dialog, both
        // show orders.
        for none_first in [true, false] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let esc = attached(&mut doc, host, "dialog");
            doc.set_attribute(esc, "closedby", "any");
            let none = attached(&mut doc, host, "dialog");
            doc.set_attribute(none, "closedby", "none");
            if none_first {
                doc.show_dialog(none).expect("show none");
                doc.show_dialog(esc).expect("show escapable");
            } else {
                doc.show_dialog(esc).expect("show escapable");
                doc.show_dialog(none).expect("show none");
            }
            assert_eq!(
                doc.escape_targets(),
                vec![EscapeTarget::NonModalDialog(esc)],
                "none_first={none_first}: fallthrough below a none non-modal (A5)"
            );
        }

        // A4: none modal + auto: only the auto closes.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let modal = attached(&mut doc, host, "dialog");
        doc.set_attribute(modal, "closedby", "none");
        doc.show_dialog_modal(modal).expect("showModal");
        let auto = open_popover(&mut doc, host, "auto");
        assert_eq!(
            doc.escape_targets(),
            vec![EscapeTarget::AutoPopover(auto)],
            "none modal must not block Escape to the auto above it (A4)"
        );

        // Control: a lone none dialog (modal or not) has no
        // Escape target at all.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let modal = attached(&mut doc, host, "dialog");
        doc.set_attribute(modal, "closedby", "none");
        doc.show_dialog_modal(modal).expect("showModal");
        assert_eq!(doc.escape_targets(), Vec::<EscapeTarget>::new());
    }

    #[test]
    fn nonmodal_escape_and_topmost_dialog_use_show_order() {
        // w86fix B1, Chrome 155 A3a/A3b: Escape order is
        // SHOW order, not document order — the last-shown
        // dialog cancels first in both show orders. This
        // replaces the w85/w86 pin that asserted
        // document-last wins (falsified by A3b: show D2
        // then D1 → cancels D1,D2).
        for second_shown_first in [false, true] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let first = attached(&mut doc, host, "dialog");
            doc.set_attribute(first, "closedby", "any");
            let second = attached(&mut doc, host, "dialog");
            doc.set_attribute(second, "closedby", "any");
            if second_shown_first {
                doc.show_dialog(second).expect("show second");
                doc.show_dialog(first).expect("show first");
            } else {
                doc.show_dialog(first).expect("show first");
                doc.show_dialog(second).expect("show second");
            }
            assert!(
                doc.top_layer().is_empty(),
                "non-modal dialogs are not top-layered"
            );
            let (newest, oldest) = if second_shown_first {
                (first, second)
            } else {
                (second, first)
            };
            assert_eq!(
                doc.topmost_escape_target(),
                Some(EscapeTarget::NonModalDialog(newest)),
                "second_shown_first={second_shown_first}: last-shown wins, not document-last"
            );
            assert_eq!(
                doc.topmost_open_dialog(),
                Some(newest),
                "second_shown_first={second_shown_first}"
            );
            assert_eq!(
                doc.escape_targets(),
                vec![
                    EscapeTarget::NonModalDialog(newest),
                    EscapeTarget::NonModalDialog(oldest),
                ],
                "second_shown_first={second_shown_first}: Escape newest-first by show order (A3)"
            );
        }
    }

    #[test]
    fn markup_open_dialogs_fall_back_to_document_order() {
        // w86fix B1: dialogs with no recorded show (bare
        // `open` attribute from the parser, which builds
        // elements with attributes directly and never
        // routes through `set_attribute`) have no show
        // sequence, so they order among themselves by
        // document order (document-last first), and sort
        // as older than any API-shown dialog.
        let (mut doc, _) = Document::parse_html(
            b"<html><body><dialog id=\"a\" closedby=\"any\" open>x</dialog>\
              <dialog id=\"b\" closedby=\"any\" open>y</dialog></body></html>",
        );
        let first = doc.get_element_by_id("a").expect("a");
        let second = doc.get_element_by_id("b").expect("b");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(second),
                EscapeTarget::NonModalDialog(first),
            ],
            "markup-open dialogs fall back to document order among themselves"
        );
        assert_eq!(doc.topmost_open_dialog(), Some(second));
        // And an API-shown dialog sorts newer than both.
        let shown = {
            let body = doc
                .get_elements_by_tag_name("body")
                .into_iter()
                .next()
                .expect("body");
            let d = doc.create_element("dialog");
            doc.append_child(body, d);
            doc.set_attribute(d, "closedby", "any");
            doc.show_dialog(d).expect("show");
            d
        };
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(shown),
                EscapeTarget::NonModalDialog(second),
                EscapeTarget::NonModalDialog(first),
            ],
            "API-shown dialog is newer than markup-open ones"
        );
        // w86fix S2: moving a markup-open dialog with
        // `insertBefore` flips the tiebreak — the order follows
        // live document position, not the arena index (which
        // the move does not change). Move `a` after `b` (i.e.
        // `b` before `a`) and the newest-first order becomes
        // [shown, a, b] (the API-shown dialog stays newest).
        let body = doc
            .get_elements_by_tag_name("body")
            .into_iter()
            .next()
            .expect("body");
        doc.insert_before(body, second, Some(first));
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(shown),
                EscapeTarget::NonModalDialog(first),
                EscapeTarget::NonModalDialog(second),
            ],
            "moved markup-open dialogs re-tiebreak by live document order"
        );
    }

    #[test]
    fn escape_targets_mixed_modal_nonmodal_show_order() {
        // w86fix B1/S7: the open-dialogs list is setup
        // order ACROSS kinds — a non-modal shown after a
        // modal cancels first, and a modal shown after a
        // non-modal cancels first. No w86 probe mixes the
        // kinds; this is the A3 rule extrapolated across
        // them, matching the spec's single setup-order list.
        // Modal first, non-modal second.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let modal = attached(&mut doc, host, "dialog");
        doc.set_attribute(modal, "closedby", "any");
        doc.show_dialog_modal(modal).expect("showModal");
        let nonmodal = attached(&mut doc, host, "dialog");
        doc.set_attribute(nonmodal, "closedby", "any");
        doc.show_dialog(nonmodal).expect("show non-modal");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(nonmodal),
                EscapeTarget::ModalDialog(modal),
            ],
            "non-modal shown after modal cancels first"
        );
        assert_eq!(doc.topmost_open_dialog(), Some(nonmodal));
        // Non-modal first, modal second.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let nonmodal = attached(&mut doc, host, "dialog");
        doc.set_attribute(nonmodal, "closedby", "any");
        doc.show_dialog(nonmodal).expect("show non-modal");
        let modal = attached(&mut doc, host, "dialog");
        doc.set_attribute(modal, "closedby", "any");
        doc.show_dialog_modal(modal).expect("showModal");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::ModalDialog(modal),
                EscapeTarget::NonModalDialog(nonmodal),
            ],
            "modal shown after non-modal cancels first"
        );
        assert_eq!(doc.topmost_open_dialog(), Some(modal));
        // Three-way interleave: D1, MD, D2 → D2, MD, D1.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let d1 = attached(&mut doc, host, "dialog");
        doc.set_attribute(d1, "closedby", "any");
        doc.show_dialog(d1).expect("show d1");
        let md = attached(&mut doc, host, "dialog");
        doc.set_attribute(md, "closedby", "any");
        doc.show_dialog_modal(md).expect("showModal");
        let d2 = attached(&mut doc, host, "dialog");
        doc.set_attribute(d2, "closedby", "any");
        doc.show_dialog(d2).expect("show d2");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(d2),
                EscapeTarget::ModalDialog(md),
                EscapeTarget::NonModalDialog(d1),
            ],
            "interleaved show order is a single newest-first list"
        );
    }

    #[test]
    fn escape_targets_dual_dialog_listed_once() {
        // w86fix B2: a `<dialog popover=auto>` open via
        // both `show()` and `showPopover()` is one Escape
        // target (NonModalDialog), not two — the autos pass
        // skips nodes already collected as dialogs. (The
        // prevented-cancel half of this case is pinned at
        // the window/testdriver level, where the Escape
        // cancel is non-cancelable per Chrome 155 P2.)
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dual = attached(&mut doc, host, "dialog");
        doc.set_attribute(dual, "popover", "auto");
        doc.set_attribute(dual, "closedby", "any");
        doc.show_popover(dual).expect("showPopover");
        doc.show_dialog(dual).expect("show dialog");
        assert_eq!(
            doc.escape_targets(),
            vec![EscapeTarget::NonModalDialog(dual)],
            "dual dialog must appear exactly once in escape_targets"
        );
    }

    #[test]
    fn computed_closed_by_whitespace_padded_any_falls_back_to_auto() {
        // w85 pin, no behavior change: the value is
        // lowercased but NOT trimmed, so " any " matches
        // no explicit state and falls back to Auto — None
        // for a non-modal dialog, CloseRequest for a modal
        // one. Contrast: unpadded "ANY" is explicit Any.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.show_dialog(dlg).expect("show");
        doc.set_attribute(dlg, "closedby", " any ");
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::None);
        assert_eq!(doc.topmost_escape_target(), None);
        doc.set_attribute(dlg, "closedby", "ANY");
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::Any);
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::NonModalDialog(dlg))
        );

        let mut doc = Document::new();
        let host = stage(&mut doc);
        let modal = open_modal(&mut doc, host);
        doc.set_attribute(modal, "closedby", " any ");
        assert_eq!(
            doc.computed_closed_by(modal),
            ClosedBy::CloseRequest,
            "padded value falls back to Auto, which is CloseRequest for a modal"
        );
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::ModalDialog(modal))
        );
    }

    #[test]
    fn light_dismiss_until_stops_at_clicked_popover_ancestor() {
        // Nested autos (an auto inside another auto survives
        // the inner's show): a click inside the outer auto
        // but outside the inner dismisses only the inner.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let outer = open_popover(&mut doc, host, "auto");
        let inner = attached(&mut doc, outer, "div");
        doc.set_attribute(inner, "popover", "auto");
        doc.show_popover(inner).expect("show nested auto");
        let other = attached(&mut doc, outer, "span");
        assert_eq!(doc.popover_light_dismiss_ancestor(Some(other)), Some(outer));
        assert_eq!(doc.light_dismiss_popovers_until(Some(outer)), vec![inner]);
        // And a click inside the inner dismisses nothing.
        assert_eq!(doc.light_dismiss_popovers_until(Some(inner)), vec![]);
        assert_eq!(doc.light_dismiss_candidate(Some(inner)), None);
    }

    #[test]
    fn show_dialog_and_show_modal_hide_open_auto_popovers() {
        // w85 show-time rule, both show paths, with the
        // victim list in top-layer order and the dialog
        // itself never a victim.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let dlg = attached(&mut doc, host, "dialog");
        let closed = doc.show_dialog(dlg).expect("show");
        assert_eq!(closed, vec![auto]);
        assert!(!doc.is_popover_open(auto));
        assert!(doc.is_dialog_open(dlg));
        assert!(!doc.is_dialog_modal(dlg));

        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let dlg = attached(&mut doc, host, "dialog");
        let closed = doc.show_dialog_modal(dlg).expect("showModal");
        assert_eq!(closed, vec![auto]);
        assert!(!doc.is_popover_open(auto));
        assert!(doc.is_dialog_modal(dlg));

        // A modal dialog is never a show victim (C10), and a
        // dialog shown via showPopover then showModal does
        // not victimise itself.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "popover", "auto");
        doc.show_popover(dlg).expect("show as popover");
        let closed = doc.show_dialog_modal(dlg).expect("showModal dual");
        assert!(closed.is_empty(), "self must never be a victim");
        assert!(doc.is_dialog_modal(dlg));
    }

    #[test]
    fn show_dialog_and_show_popover_never_return_retained_victims() {
        // w85fix issue 1: a retained auto's toggle already
        // fired at hide time, so a later show ends its
        // retention silently and must NOT return it — the
        // bindings would otherwise fire a second
        // open -> closed toggle.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        doc.hide_popover_deferred(auto, 60.0).expect("hide");
        assert!(doc.is_exit_retained(auto));
        let dlg = attached(&mut doc, host, "dialog");
        let closed = doc.show_dialog(dlg).expect("show");
        assert!(
            closed.is_empty(),
            "retained victim must not be returned, got {closed:?}"
        );
        assert!(!doc.is_exit_retained(auto), "retention must end");
        assert!(doc.is_dialog_open(dlg));

        // Same flaw, pre-existing in show_popover's retained
        // loop: showing a second auto ends the first's
        // retention without returning it.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let first = open_popover(&mut doc, host, "auto");
        doc.hide_popover_deferred(first, 60.0).expect("hide");
        let second = attached(&mut doc, host, "div");
        doc.set_attribute(second, "popover", "auto");
        let closed = doc.show_popover(second).expect("show second");
        assert!(
            closed.is_empty(),
            "retained victim must not be returned by show_popover, got {closed:?}"
        );
        assert!(!doc.is_exit_retained(first));
        assert!(doc.is_popover_open(second));

        // But a LIVE victim with a stored exit duration IS
        // returned (its toggle fires now, at close time)
        // even though it is newly retained for the exit.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let live = open_popover(&mut doc, host, "auto");
        doc.store_exit_duration(live, 60.0);
        let dlg = attached(&mut doc, host, "dialog");
        let closed = doc.show_dialog(dlg).expect("show");
        assert_eq!(closed, vec![live]);
        assert!(doc.is_exit_retained(live));
    }

    #[test]
    fn show_dialog_leaves_ancestor_auto_open() {
        // w85fix issue 5 + Chrome probe 2 Q3: a dialog
        // nested inside an open auto popover coexists with
        // it — showing the dialog (non-modal or modal)
        // hides sibling autos but never its own ancestor.
        for modal in [false, true] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let outer = open_popover(&mut doc, host, "auto");
            let inner = attached(&mut doc, outer, "dialog");
            let sibling = open_popover(&mut doc, host, "auto");
            // Sibling show victimised nothing (outer is an
            // ancestor of nothing here, sibling is a sibling
            // of outer: showing it hid outer). Rebuild the
            // ancestor state explicitly instead: hide the
            // sibling, re-show the outer.
            doc.hide_popover(sibling).expect("hide sibling");
            doc.show_popover(outer).expect("re-show outer");
            let closed = if modal {
                doc.show_dialog_modal(inner).expect("showModal")
            } else {
                doc.show_dialog(inner).expect("show")
            };
            assert!(
                closed.is_empty(),
                "modal={modal}: ancestor auto must not be a victim, got {closed:?}"
            );
            assert!(doc.is_popover_open(outer), "ancestor auto stays open");
            assert!(doc.is_dialog_open(inner));
            assert_eq!(doc.is_dialog_modal(inner), modal);
        }
        // And the sibling case is unchanged: an unrelated
        // auto still hides at dialog-show time.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let dlg = attached(&mut doc, host, "dialog");
        let closed = doc.show_dialog(dlg).expect("show");
        assert_eq!(closed, vec![auto]);
    }

    #[test]
    fn light_dismiss_until_stops_at_retained_ancestor_position() {
        // w85fix issue 4: a live auto below a retained
        // popover, with a press/release pair inside the
        // retained popover, must survive — the until-set
        // stops at the retained ancestor's original
        // position. (Nesting is what lets both coexist:
        // sibling autos victimise each other at show time.)
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let outer = open_popover(&mut doc, host, "auto");
        let inner = attached(&mut doc, outer, "div");
        doc.set_attribute(inner, "popover", "auto");
        doc.show_popover(inner).expect("show nested auto");
        let clicked = attached(&mut doc, inner, "span");
        doc.hide_popover_deferred(inner, 60.0).expect("hide inner");
        assert!(doc.is_exit_retained(inner));
        assert_eq!(
            doc.popover_light_dismiss_ancestor(Some(clicked)),
            Some(inner),
            "a retained ancestor still records, so until() can stop at it"
        );
        assert_eq!(
            doc.light_dismiss_popovers_until(Some(inner)),
            Vec::<NodeId>::new(),
            "live auto below the retained popover must survive"
        );
        // An auto above the retained ancestor still hides.
        let above = attached(&mut doc, inner, "div");
        doc.set_attribute(above, "popover", "auto");
        doc.show_popover(above).expect("show above retained");
        assert_eq!(doc.light_dismiss_popovers_until(Some(inner)), vec![above]);
        assert_eq!(
            doc.light_dismiss_popovers_until(None),
            vec![above, outer],
            "an outside click still hides every live auto"
        );
    }

    #[test]
    fn escape_falls_through_watcherless_top_to_nonmodal_dialog() {
        // w85fix, Chrome probe 2 Q2: Escape closes an
        // escapable non-modal dialog while a manual popover
        // stays open, in both setup orders (the dialog is
        // not top-layered by show(), so the top member is
        // the manual popover either way).
        for closedby in ["any", "closerequest"] {
            for manual_first in [true, false] {
                let mut doc = Document::new();
                let host = stage(&mut doc);
                let manual = attached(&mut doc, host, "div");
                doc.set_attribute(manual, "popover", "manual");
                let dlg = attached(&mut doc, host, "dialog");
                doc.set_attribute(dlg, "closedby", closedby);
                if manual_first {
                    doc.show_popover(manual).expect("show manual");
                    doc.show_dialog(dlg).expect("show dialog");
                } else {
                    doc.show_dialog(dlg).expect("show dialog");
                    doc.show_popover(manual).expect("show manual");
                }
                assert_eq!(
                    doc.topmost_escape_target(),
                    Some(EscapeTarget::NonModalDialog(dlg)),
                    "closedby={closedby} manual_first={manual_first}"
                );
                assert!(doc.is_popover_open(manual));
            }
        }
        // A hint popover on top likewise does not block the
        // A hint popover on top likewise does not block the
        // non-modal watcher. A modal dialog below a manual
        // popover is NOT blocked either (w86, Chrome 155 A6:
        // Escape closes the modal and leaves the manual open,
        // in both show orders) — the old w84 pin said blocked.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let hint = open_popover(&mut doc, host, "hint");
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "closedby", "any");
        doc.show_dialog(dlg).expect("show dialog");
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::NonModalDialog(dlg))
        );
        assert!(doc.is_popover_open(hint));

        // Modal below a manual popover (A6): the modal is
        // still an Escape target; the manual never is.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let modal = open_modal(&mut doc, host);
        let manual = open_popover(&mut doc, host, "manual");
        assert_eq!(
            doc.escape_targets(),
            vec![EscapeTarget::ModalDialog(modal)],
            "modal below a manual popover still closes on Escape"
        );
        assert!(doc.is_popover_open(manual));
    }

    #[test]
    fn escape_manual_over_auto_closes_dialog_and_auto() {
        // w86, Chrome 155 probe 3 / verdict A: one Escape
        // closes BOTH the escapable dialog and the live auto
        // below a watcher-less top member, dialog first,
        // leaving the manual popover open — in both
        // constructions where all three coexist. The w85
        // stopgap (None: the live auto blocks the dialog
        // fallback) is replaced by the multi-target rule.
        // Construction note: production `show_dialog`
        // hides a non-ancestor auto, so the dialog must
        // be shown first (or nested inside the auto) for
        // all three to coexist.
        for dialog_first in [true, false] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let auto = attached(&mut doc, host, "div");
            doc.set_attribute(auto, "popover", "auto");
            let manual = attached(&mut doc, host, "div");
            doc.set_attribute(manual, "popover", "manual");
            let dlg = if dialog_first {
                attached(&mut doc, host, "dialog")
            } else {
                attached(&mut doc, auto, "dialog")
            };
            doc.set_attribute(dlg, "closedby", "any");
            if dialog_first {
                doc.show_dialog(dlg).expect("show dialog");
                doc.show_popover(auto).expect("show auto");
            } else {
                doc.show_popover(auto).expect("show auto");
                doc.show_dialog(dlg).expect("show nested dialog");
            }
            doc.show_popover(manual).expect("show manual");
            assert_eq!(
                doc.top_layer().last(),
                Some(&manual),
                "dialog_first={dialog_first}: manual must be top"
            );
            assert_eq!(
                doc.escape_targets(),
                vec![
                    EscapeTarget::NonModalDialog(dlg),
                    EscapeTarget::AutoPopover(auto),
                ],
                "dialog_first={dialog_first}: dialog and auto both close, manual never does"
            );
            assert!(doc.is_popover_open(auto));
            assert!(doc.is_popover_open(manual));
            assert!(doc.is_dialog_open(dlg));
        }
        // Control: the same stack without the auto still
        // falls through, and an auto on top no longer wins
        // outright — the dialog precedes it in canonical
        // order, and both close on one Escape.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let manual = open_popover(&mut doc, host, "manual");
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "closedby", "any");
        doc.show_dialog(dlg).expect("show dialog");
        assert_eq!(
            doc.escape_targets(),
            vec![EscapeTarget::NonModalDialog(dlg)],
            "no live auto below: fallthrough survives"
        );
        let auto = open_popover(&mut doc, host, "auto");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(dlg),
                EscapeTarget::AutoPopover(auto),
            ],
            "auto on top no longer wins outright: dialog first, auto second"
        );
        assert!(doc.is_popover_open(manual));
    }

    #[test]
    fn escape_targets_two_dialogs_and_nested_autos() {
        // w86fix B1, Chrome 155 A3a/A3b: two non-modal
        // closedby=any dialogs both close, newest first
        // by SHOW order — last-shown first in both
        // configurations (the old comment claimed
        // document order stands in for show order; A3b
        // falsifies that).
        for second_shown_first in [false, true] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let first = attached(&mut doc, host, "dialog");
            doc.set_attribute(first, "closedby", "any");
            let second = attached(&mut doc, host, "dialog");
            doc.set_attribute(second, "closedby", "any");
            if second_shown_first {
                doc.show_dialog(second).expect("show second");
                doc.show_dialog(first).expect("show first");
            } else {
                doc.show_dialog(first).expect("show first");
                doc.show_dialog(second).expect("show second");
            }
            let (newest, oldest) = if second_shown_first {
                (first, second)
            } else {
                (second, first)
            };
            assert_eq!(
                doc.escape_targets(),
                vec![
                    EscapeTarget::NonModalDialog(newest),
                    EscapeTarget::NonModalDialog(oldest),
                ],
                "second_shown_first={second_shown_first}: both dialogs, last-shown first (A3)"
            );
        }

        // A7: two dialogs + one auto — dialogs first
        // (newest first), then the auto.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let d1 = attached(&mut doc, host, "dialog");
        doc.set_attribute(d1, "closedby", "any");
        doc.show_dialog(d1).expect("show d1");
        let d2 = attached(&mut doc, host, "dialog");
        doc.set_attribute(d2, "closedby", "any");
        doc.show_dialog(d2).expect("show d2");
        let auto = open_popover(&mut doc, host, "auto");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(d2),
                EscapeTarget::NonModalDialog(d1),
                EscapeTarget::AutoPopover(auto),
            ],
            "A7: cancels/closes run dialog-newest-first, auto last"
        );

        // A2c: dialog + nested autos — inner auto before
        // outer auto (newest first in top-layer order).
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "closedby", "any");
        doc.show_dialog(dlg).expect("show dialog");
        let outer = open_popover(&mut doc, host, "auto");
        let inner = attached(&mut doc, outer, "div");
        doc.set_attribute(inner, "popover", "auto");
        doc.show_popover(inner).expect("show nested auto");
        assert_eq!(
            doc.escape_targets(),
            vec![
                EscapeTarget::NonModalDialog(dlg),
                EscapeTarget::AutoPopover(inner),
                EscapeTarget::AutoPopover(outer),
            ],
            "A2c: nested autos close inner before outer"
        );
    }

    #[test]
    fn markup_open_dialog_matches_api_shown_for_closedby() {
        // Chrome probe 2 Q1 confirmation: a markup-open
        // dialog (open attribute, never shown via API)
        // behaves identically to an API-shown dialog for
        // Escape and light-dismiss, per closedby value.
        for closedby in ["any", "closerequest"] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let markup = attached(&mut doc, host, "dialog");
            doc.set_attribute(markup, "open", "");
            doc.set_attribute(markup, "closedby", closedby);
            assert_eq!(
                doc.topmost_escape_target(),
                Some(EscapeTarget::NonModalDialog(markup)),
                "markup-open closedby={closedby} must gain Escape"
            );
            let outside = attached(&mut doc, host, "div");
            if closedby == "any" {
                assert_eq!(
                    doc.light_dismiss_dialog_candidate(Some(outside)),
                    Some(markup),
                    "markup-open closedby=any must light-dismiss on an outside click"
                );
            } else {
                assert_eq!(
                    doc.light_dismiss_dialog_candidate(Some(outside)),
                    None,
                    "markup-open closedby=closerequest must not light-dismiss"
                );
            }
            // API-shown control: identical answers.
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let api = attached(&mut doc, host, "dialog");
            doc.set_attribute(api, "closedby", closedby);
            doc.show_dialog(api).expect("show");
            assert_eq!(
                doc.topmost_escape_target(),
                Some(EscapeTarget::NonModalDialog(api))
            );
            let outside = attached(&mut doc, host, "div");
            assert_eq!(
                doc.light_dismiss_dialog_candidate(Some(outside)),
                if closedby == "any" { Some(api) } else { None }
            );
        }
    }

    #[test]
    fn computed_closed_by_states_and_escape_gate() {
        // Missing/invalid -> Auto: modal is CloseRequest,
        // non-modal is None. The near-miss `closedrequest`
        // is invalid, not a fourth value.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal(&mut doc, host);
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::CloseRequest);
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::ModalDialog(dlg))
        );
        doc.set_attribute(dlg, "closedby", "none");
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::None);
        assert_eq!(
            doc.topmost_escape_target(),
            None,
            "closedby=none blocks Escape even for a modal dialog"
        );
        doc.set_attribute(dlg, "closedby", "any");
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::Any);
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::ModalDialog(dlg))
        );
        doc.set_attribute(dlg, "closedby", "closedrequest");
        assert_eq!(
            doc.computed_closed_by(dlg),
            ClosedBy::CloseRequest,
            "misspelled value falls back to Auto, which is CloseRequest for a modal"
        );
        doc.set_attribute(dlg, "closedby", "CLOSEREQUEST");
        assert_eq!(
            doc.computed_closed_by(dlg),
            ClosedBy::CloseRequest,
            "values are ASCII case-insensitive"
        );

        // Non-modal: Auto is None (no Escape), explicit
        // closerequest/any gain Escape (w85 decision).
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.show_dialog(dlg).expect("show");
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::None);
        assert_eq!(doc.topmost_escape_target(), None);
        doc.set_attribute(dlg, "closedby", "closerequest");
        assert_eq!(doc.computed_closed_by(dlg), ClosedBy::CloseRequest);
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::NonModalDialog(dlg))
        );
        doc.set_attribute(dlg, "closedby", "any");
        assert_eq!(
            doc.topmost_escape_target(),
            Some(EscapeTarget::NonModalDialog(dlg))
        );
        doc.set_attribute(dlg, "closedby", "none");
        assert_eq!(doc.topmost_escape_target(), None);

        // close() ignores closedby: a closedby=none dialog
        // still closes via close().
        assert!(doc.close_dialog(dlg, None).expect("close"));
        assert!(!doc.is_dialog_open(dlg));

        // Non-dialogs report None, never Any/CloseRequest.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let div = attached(&mut doc, host, "div");
        doc.set_attribute(div, "closedby", "any");
        assert_eq!(doc.computed_closed_by(div), ClosedBy::None);
    }

    #[test]
    fn dialog_light_dismiss_candidate_needs_any_and_outside_click() {
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.show_dialog_modal(dlg).expect("showModal");
        // Default modal state is CloseRequest: no
        // light-dismiss, even outside.
        assert_eq!(doc.light_dismiss_dialog_candidate(None), None);
        let other = attached(&mut doc, host, "div");
        assert_eq!(doc.light_dismiss_dialog_candidate(Some(other)), None);
        // Explicit any: outside dismisses, inside does not.
        doc.set_attribute(dlg, "closedby", "any");
        assert_eq!(doc.light_dismiss_dialog_candidate(None), Some(dlg));
        assert_eq!(doc.light_dismiss_dialog_candidate(Some(other)), Some(dlg));
        assert_eq!(doc.light_dismiss_dialog_candidate(Some(dlg)), None);
        let inner = attached(&mut doc, dlg, "span");
        assert_eq!(doc.light_dismiss_dialog_candidate(Some(inner)), None);
        assert_eq!(doc.dialog_light_dismiss_ancestor(Some(inner)), Some(dlg));
        assert_eq!(doc.dialog_light_dismiss_ancestor(Some(other)), None);
        // closerequest: close requests only, no
        // light-dismiss.
        doc.set_attribute(dlg, "closedby", "closerequest");
        assert_eq!(doc.light_dismiss_dialog_candidate(None), None);

        // Non-modal dialog with any is a dialog candidate
        // too (topmost open dialog, no top-layer member).
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = attached(&mut doc, host, "dialog");
        doc.show_dialog(dlg).expect("show");
        doc.set_attribute(dlg, "closedby", "any");
        assert_eq!(doc.light_dismiss_dialog_candidate(None), Some(dlg));
    }

    /// A `<dialog popover=auto>` shown via `showPopover` then
    /// `showModal`: the dual sequence from the w85 brief.
    fn open_modal_dual(doc: &mut Document, host: NodeId) -> NodeId {
        let dlg = attached(doc, host, "dialog");
        doc.set_attribute(dlg, "popover", "auto");
        doc.show_popover(dlg).expect("show as popover");
        doc.show_dialog_modal(dlg).expect("showModal");
        assert!(doc.is_dialog_modal(dlg));
        dlg
    }

    fn assert_modal_dual_intact(doc: &Document, dlg: NodeId) {
        assert!(doc.is_dialog_open(dlg), "dialog must stay open");
        assert!(doc.is_dialog_modal(dlg), "dialog must stay :modal");
        assert!(
            doc.is_in_top_layer(dlg),
            "dialog must stay in the top layer"
        );
        assert_eq!(
            doc.top_layer().last(),
            Some(&dlg),
            "dialog must stay on top"
        );
    }

    #[test]
    fn hide_popover_throws_for_live_modal_dialog_and_leaves_it_intact() {
        // w85: the old code demoted here, stranding
        // `dialog_modal` and `open` outside the top layer
        // with no `close` event, so a later `showModal`
        // threw InvalidState while the dialog still matched
        // `:modal`. Now both hide paths throw, and the
        // dialog survives whole: `close()` and a later
        // `showModal()` still work.
        for deferred in [false, true] {
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let dlg = open_modal_dual(&mut doc, host);
            let err = if deferred {
                doc.hide_popover_deferred(dlg, 60.0)
            } else {
                doc.hide_popover(dlg)
            }
            .expect_err("hide on a live modal dialog must throw");
            assert_eq!(err, PopoverError::ModalDialog);
            assert!(
                err.to_string().contains("showing modally"),
                "error must name the modal state, got {err}"
            );
            assert_modal_dual_intact(&doc, dlg);
            assert!(doc.close_dialog(dlg, None).expect("close"));
            assert!(!doc.is_dialog_open(dlg));
            doc.show_dialog_modal(dlg).expect("re-showModal");
            assert_modal_dual_intact(&doc, dlg);
        }
    }

    #[test]
    fn hide_popover_retained_modal_is_a_no_op_not_a_throw() {
        // Ordering: the exit-retention no-op comes BEFORE
        // the modal throw. A modal dialog closed with an
        // exit transition is already closed for API purposes;
        // hiding it must leave the retention alone.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal_dual(&mut doc, host);
        assert!(doc.close_dialog_deferred(dlg, None, 60.0).expect("close"));
        assert!(!doc.is_dialog_open(dlg));
        assert!(doc.is_exit_retained(dlg));
        assert!(
            doc.is_dialog_modal(dlg),
            "retained modal still matches :modal"
        );
        doc.hide_popover(dlg).expect("retained hide is a no-op");
        assert!(doc.is_exit_retained(dlg), "retention must survive");
        doc.hide_popover_deferred(dlg, 60.0)
            .expect("retained deferred hide is a no-op");
        assert!(doc.is_exit_retained(dlg));
        // Not-showing is likewise a no-op, never a throw:
        // a closed, non-retained dual and a never-shown
        // popover both hide cleanly.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let plain = open_popover(&mut doc, host, "auto");
        doc.hide_popover(plain).expect("plain hide");
        doc.hide_popover(plain).expect("hidden hide is a no-op");
        let dlg = attached(&mut doc, host, "dialog");
        doc.set_attribute(dlg, "popover", "auto");
        doc.hide_popover(dlg)
            .expect("never-shown dual hide is a no-op");
    }

    #[test]
    fn toggle_popover_hide_directions_throw_for_live_modal_dialog() {
        // w85: toggle inherits the guard via delegation.
        // Forced-false and bare toggles throw; forced-true
        // on the already-live member is a no-op returning
        // true, never a hide, so it does not throw. The
        // deferred twin behaves the same.
        for deferred in [false, true] {
            for force in [Some(false), None] {
                let mut doc = Document::new();
                let host = stage(&mut doc);
                let dlg = open_modal_dual(&mut doc, host);
                let err = if deferred {
                    doc.toggle_popover_deferred(dlg, force, 60.0)
                } else {
                    doc.toggle_popover(dlg, force)
                }
                .expect_err("hide-direction toggle on a modal must throw");
                assert_eq!(err, PopoverError::ModalDialog);
                assert_modal_dual_intact(&doc, dlg);
            }
            let mut doc = Document::new();
            let host = stage(&mut doc);
            let dlg = open_modal_dual(&mut doc, host);
            let (open, _) = if deferred {
                doc.toggle_popover_deferred(dlg, Some(true), 60.0)
            } else {
                doc.toggle_popover(dlg, Some(true))
            }
            .expect("forced-true on a live member is a no-op");
            assert!(open);
            assert_modal_dual_intact(&doc, dlg);
        }
    }

    #[test]
    fn plain_popover_inside_modal_dialog_hides_alone() {
        // The guard keys on the TARGET, not its ancestors:
        // a plain popover nested inside a modal dialog hides
        // via `hidePopover` and via light-dismiss from a press
        // inside the dialog but outside the popover, while the
        // dialog stays modal, open, and on top.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal(&mut doc, host);
        let pop = attached(&mut doc, dlg, "div");
        doc.set_attribute(pop, "popover", "auto");
        doc.show_popover(pop).expect("show nested popover");
        assert_eq!(doc.top_layer().last(), Some(&pop));
        doc.hide_popover(pop).expect("nested hide");
        assert!(!doc.is_popover_open(pop));
        assert_modal_dual_intact(&doc, dlg);

        // Light-dismiss twin: press inside the dialog (a
        // sibling of the popover) but outside the popover.
        doc.show_popover(pop).expect("re-show nested popover");
        let sibling = attached(&mut doc, dlg, "span");
        assert_eq!(doc.light_dismiss_popover(Some(sibling)), vec![pop]);
        assert!(!doc.is_popover_open(pop));
        assert_modal_dual_intact(&doc, dlg);
    }

    #[test]
    fn window_level_light_dismiss_with_modal_on_top_dismisses_nothing() {
        // A modal dialog on top (itself a `popover=auto`
        // dual, or a plain modal above an auto popover)
        // blocks a window-level outside press entirely.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let dlg = open_modal_dual(&mut doc, host);
        assert_eq!(doc.light_dismiss_popover(None), Vec::<NodeId>::new());
        assert_modal_dual_intact(&doc, dlg);

        // w85 revision: the old second half pinned an auto
        // surviving under a modal dialog. That state no
        // longer arises — showing the modal hides the auto
        // at show time (Chrome 155 probe §2a) — so this half
        // now pins the show-time outcome: the auto is
        // already closed when the press would land, and the
        // dialog stays modal and open.
        let mut doc = Document::new();
        let host = stage(&mut doc);
        let auto = open_popover(&mut doc, host, "auto");
        let dlg = open_modal(&mut doc, host);
        assert!(!doc.is_popover_open(auto));
        assert_eq!(doc.light_dismiss_popover(None), Vec::<NodeId>::new());
        assert!(doc.is_dialog_modal(dlg));
        assert!(doc.is_dialog_open(dlg));
    }
}
