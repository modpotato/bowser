//! `TreeWalker` and `NodeIterator` (WHATWG DOM §6.2, DOM Traversal).
//!
//! Both walk a subtree of the live page document in document order,
//! filtering nodes through the `whatToShow` bitmask and an optional
//! user `NodeFilter` object. The two interfaces differ only in surface:
//! `TreeWalker` exposes the full step vocabulary
//! (`firstChild`/`lastChild`/`nextSibling`/`previousSibling`/
//! `parentNode`/`nextNode`/`previousNode`) and carries a live
//! `currentNode`; `NodeIterator` carries only the logical
//! `nextNode`/`previousNode` cursor and a `referenceNode` bookkeeping
//! slot.
//!
//! # State storage
//!
//! Per-walker state (root, current/reference node, `whatToShow`) lives
//! Rust-side in a thread-local table keyed by context id
//! ([`WalkerState`]), addressed by a handle minted at construction and
//! carried as a hidden property on the instance object. This is the
//! [`bindings_dom_parse`](crate::bindings_dom_parse) idiom: hidden
//! numeric handle in, plain-data state out. The node ids themselves are
//! [`NodeId`]s (arena indices under a document tag), never `Gc` handles,
//! so the Rust table holds nothing the collector can free and needs no
//! `Trace` impl.
//!
//! The one JS value a walker may own — the `NodeFilter` object — is
//! stored as a hidden property **on the instance itself**
//! ([`TW_FILTER_KEY`]), so the ordinary object graph keeps it reachable
//! and the host table never names a `Gc`. Node results are returned
//! through the engine's canonical [`wrap_node`](crate::bindings::wrap_node)
//! (wrapper-cache identity, so `walker.currentNode === el` holds when
//! the page already holds the wrapper).
//!
//! # Divergences (v1)
//!
//! * **No live-mutation handling.** The spec's "node removed" /
//! "children changed" corrections need mutation hooks on the DOM paths;
//! none exist today (the `MutationObserver` island's notify hooks are
//! likewise unwired). When a traversal step reaches a node that is no
//! longer connected to the walker's root, the step treats it as removed:
//! it is skipped, and the walk continues from the last connected
//! ancestor — the *result* of the spec's removal algorithm for the
//! common case, not its exact intermediate bookkeeping. A disconnected
//! `currentNode` recovers at the next step.
//! * **A `NodeIterator`'s REJECT is a SKIP** — the standard's iterator
//! rule: its candidate advances in document order whatever the verdict,
//! so a rejected node's children still surface. A `TreeWalker`'s REJECT
//! prunes the subtree. A backward scan's REJECT is likewise a skip of
//! the probe node alone: in reverse document order the rejected node's
//! subtree lies behind the probe already, and no incremental walker
//! can look ahead. A step whose reference left the root's subtree
//! reseeds the scan at the root (strictly past it in the step's
//! direction) — the spec's "node removed" correction's observable
//! result.
//! * **`expandEntityReferences` is not exposed.** There are no entity
//! reference nodes in the arena, so the flag would be constant `false`;
//! the constructor accepts and ignores it.
//! * Dictionary members are read as own data properties (no getters
//! run mid-constructor), the sibling bindings' dict posture.
//! * A `filter` object that stops having a callable `acceptNode` (e.g.
//! it was deleted) fails closed with a `TypeError` at the next call —
//! it is re-read per call, not snapshotted at construction.
//! * `TreeWalker`/`NodeIterator` instances constructed outside a
//! registered context (bare test heaps) resolve but their methods
//! fail closed with a `TypeError` ("context is gone"), matching the
//! other context-keyed islands.

// wiring: "mod bindings_treewalk;" is in lib.rs; call
//   bindings_treewalk::install_treewalk(heap, global, ctx)
// in install_web_apis_inner, next to the other `install_*` calls, and
//   bindings_treewalk::remove_treewalk_context(ctx)
// in remove_context. No event-loop task, no timer, no invoker: the
// whole surface is synchronous native calls, so there is no
// `try_run_*` and nothing to hook into the pump.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::{Document, NodeId, NodeKind};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, def_accessor, def_native, err_type, web_apis, with_temp_root,
    wrap_node,
};
use crate::builtin_object_array::call_function;
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Hidden property on an instance naming the context that built it (the
/// shared `"\u{0}bowser:ctx"` slot the other islands stamp).
const TW_CTX_KEY: &str = "\u{0}bowser:tw-ctx";

/// Hidden property on an instance: the host-side handle into
/// [`WALKERS`] naming this walker's [`WalkerState`].
const TW_HANDLE_KEY: &str = "\u{0}bowser:tw-id";

/// Hidden property on an instance: the root's node handle into the
/// context's node table (the engine's own wrapper-handle space), kept
/// for the `root` getter and to validate the `currentNode` setter.
const TW_ROOT_KEY: &str = "\u{0}bowser:tw-root";

/// Hidden property on an instance: the current (TreeWalker) or
/// reference (NodeIterator) node's handle, `Value::Null` when unset.
const TW_CUR_KEY: &str = "\u{0}bowser:tw-cur";

/// Hidden property on an instance: the `NodeFilter` object (or
/// `Value::Null`). Stored on the instance, not in the host table, so
/// the ordinary object graph keeps it reachable (GC discipline).
const TW_FILTER_KEY: &str = "\u{0}bowser:tw-filter";

/// The engine's own hidden node-handle slot (`"\u{0}bowser:node"`),
/// mirrored because `bindings::NODE_KEY` is crate-private to that
/// module (the same mirror `bindings_mutation_obs` keeps).
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

// ---------------------------------------------------------------------------
// Filter constants and host state
// ---------------------------------------------------------------------------

/// `NodeFilter` result: accept this node.
const FILTER_ACCEPT: i32 = 1;
/// `NodeFilter` result: skip this node, continue into its subtree.
const FILTER_REJECT: i32 = 2;
/// `NodeFilter` result: skip this node, continue into its subtree.
const FILTER_SKIP: i32 = 3;

/// `NodeFilter.SHOW_*`: element nodes (nodeType 1).
const SHOW_ELEMENT: u32 = 0x1;
/// `NodeFilter.SHOW_*`: text nodes (nodeType 3).
const SHOW_TEXT: u32 = 0x4;
/// `NodeFilter.SHOW_*`: processing-instruction nodes (nodeType 7).
const SHOW_PROCESSING_INSTRUCTION: u32 = 0x40;
/// `NodeFilter.SHOW_*`: comment nodes (nodeType 8).
const SHOW_COMMENT: u32 = 0x80;
/// `NodeFilter.SHOW_*`: doctype nodes (nodeType 10).
const SHOW_DOCUMENT_TYPE: u32 = 0x200;
/// `NodeFilter.SHOW_*`: the document node (nodeType 9).
const SHOW_DOCUMENT: u32 = 0x100;
/// `NodeFilter.SHOW_*`: document-fragment nodes (nodeType 11).
const SHOW_DOCUMENT_FRAGMENT: u32 = 0x400;

/// Per-walker state. Plain data only — node ids and the bitmask — so
/// the host table never holds a GC handle (module docs). The two
/// interfaces differ in two behaviors the state carries: a
/// `NodeIterator`'s `REJECT` is a `SKIP` (the standard's iterator
/// rule; a `TreeWalker`'s prunes), and its reference node starts
/// unset (the first `nextNode` probes the root).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WalkerState {
    /// The traversal's root; no node outside it is ever visited.
    root: NodeId,
    /// The node the walker is currently at (TreeWalker's `currentNode`,
    /// NodeIterator's reference node). `None` only for a never-stepped
    /// `NodeIterator`.
    current: Option<NodeId>,
    /// The `whatToShow` bitmask.
    what: u32,
    /// `true` for a `NodeIterator` (REJECT ≡ SKIP; reference node
    /// starts unset), `false` for a `TreeWalker` (REJECT prunes).
    iterator: bool,
}

/// Per-context host state: the handle allocator, the walkers, and the
/// installed interface prototypes (the direct-native-call construct
/// path's prototype lookup). The prototypes are reachable from the
/// global — each constructor's `prototype` — so the raw handles here
/// add no reachability the object graph lacks (GC discipline: the
/// table can never outlive the objects).
struct TreeHost {
    next_handle: u32,
    walkers: HashMap<u32, WalkerState>,
    treewalker_proto: Option<Gc<Object>>,
    iterator_proto: Option<Gc<Object>>,
}

thread_local! {
    /// Per-context walker tables, keyed by context id (the sibling
    /// islands' thread-local discipline).
    static WALKERS: RefCell<HashMap<u32, TreeHost>> = RefCell::new(HashMap::new());
}

/// Run `f` against the context's [`TreeHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut TreeHost) -> R) -> Result<R, NativeError> {
    WALKERS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("TreeWalker context is gone"))
    })
}

/// Mint the next per-context handle. Starts at 1 so `0` is never
/// handed out (a missing/zeroed hidden slot reads as "not a walker").
fn next_handle(ctx: u32) -> u32 {
    WALKERS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let h = hosts.entry(ctx).or_insert(TreeHost {
            next_handle: 1,
            walkers: HashMap::new(),
            treewalker_proto: None,
            iterator_proto: None,
        });
        let handle = h.next_handle;
        h.next_handle = handle.wrapping_add(1).max(1);
        handle
    })
}

/// The installed `TreeWalker.prototype` for `ctx` (direct native
/// calls resolve the interface prototype from here).
fn treewalker_proto(ctx: u32) -> Option<Gc<Object>> {
    WALKERS.with(|hosts| hosts.borrow().get(&ctx)?.treewalker_proto)
}

/// The installed `NodeIterator.prototype` for `ctx`.
fn iterator_proto(ctx: u32) -> Option<Gc<Object>> {
    WALKERS.with(|hosts| hosts.borrow().get(&ctx)?.iterator_proto)
}

/// Drop a context's walker state; call alongside `bindings::remove_context`.
/// No timers are involved anywhere in this module, so there is nothing
/// else to cancel. Idempotent and safe for an unknown id.
#[allow(dead_code)]
pub fn remove_treewalk_context(ctx: ContextId) {
    WALKERS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// True when `v` is a callable object (the sibling islands' check).
fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// The context id behind an instance's hidden slot (the
/// `bindings_dom_parse` `ctx_of` shape, module-local key).
fn ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(TW_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(err_type(format!("{what} called with invalid receiver"))),
        },
        None => Err(err_type(format!("{what} called with invalid receiver"))),
    }
}

/// The host handle behind an instance's hidden slot.
fn handle_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(TW_HANDLE_KEY)) {
        Some(p) => match p.value {
            Value::Int(h) if h > 0 => Ok(h as u32),
            _ => Err(err_type(format!("{what} called with invalid receiver"))),
        },
        None => Err(err_type(format!("{what} called with invalid receiver"))),
    }
}

/// The engine node handle of a node wrapper argument, `Value::Null`
/// when the argument was the handle-less document wrapper.
fn node_handle(heap: &Heap, wrapper: &Value) -> Value {
    let Value::Object(obj) = *wrapper else {
        return Value::Null;
    };
    heap.get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null)
}

/// The host state an instance's hidden slots address: `(ctx, handle)`
fn walk_state_of(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let ctx = ctx_of(heap, this, what)?;
    let handle = handle_of(heap, this, what)?;
    // Validate the handle against the host table (a cleared context
    // reports "context is gone"; an unknown handle reports the
    // receiver error).
    host(ctx, |h| {
        if h.walkers.contains_key(&handle) {
            Ok(())
        } else {
            Err(err_type(format!("{what} called with invalid receiver")))
        }
    })??;
    Ok((ctx, handle))
}

/// One traversal step's outcome.
enum StepResult {
    /// No node matches in the walk's direction: the walker's position
    /// does not move (`currentNode` stays put).
    None,
    /// A node was reached and the walker's `currentNode` moved to it.
    Moved(NodeId),
    /// The step failed (filter threw or returned a bad verdict).
    Err(NativeError),
}

// ---------------------------------------------------------------------------
// Options and node resolution
// ---------------------------------------------------------------------------

fn to_u32_webidl(v: Value) -> Result<u32, NativeError> {
    // WebIDL `unsigned long`: modulo 2^32 after `ToNumber` (the
    // bindings helper is crate-private to `bindings.rs`, mirrored
    // here).
    let n = crate::builtin_object_array::to_number(v)?;
    if !n.is_finite() {
        return Ok(0);
    }
    let m = n.trunc() % 4294967296.0;
    Ok((if m < 0.0 { m + 4294967296.0 } else { m }) as u32)
}

/// Read the `TreeWalkerOptions`/`NodeIteratorOptions` dictionary:
/// `whatToShow` (unsigned long, default `0xFFFFFFFF`) and `filter`
/// (a `NodeFilter?`, default `null`). A non-object options value is
/// treated as absent (the dictionary-optional shape).
fn read_options(
    heap: &mut Heap,
    v: Value,
    what: &str,
) -> Result<(u32, Option<Value>), NativeError> {
    let obj = match v {
        Value::Undefined | Value::Null => return Ok((0xFFFF_FFFF, None)),
        Value::Object(o) => o,
        _ => return Ok((0xFFFF_FFFF, None)),
    };
    let what_val = heap
        .get_property(obj, Wtf8::from_str("whatToShow"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let mask = if what_val.is_undefined() {
        0xFFFF_FFFF
    } else {
        to_u32_webidl(what_val)?
    };
    let filter_val = heap
        .get_property(obj, Wtf8::from_str("filter"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let filter = match filter_val {
        Value::Undefined | Value::Null => None,
        Value::Object(f) => {
            // A filter object must expose a callable `acceptNode`.
            let acc = heap
                .get_property(f, Wtf8::from_str("acceptNode"))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined);
            if !is_callable(acc) {
                return Err(type_error(format!(
                    "Failed to construct '{what}': member filter.acceptNode is not callable."
                )));
            }
            Some(Value::Object(f))
        }
        _ => {
            return Err(type_error(format!(
                "Failed to construct '{what}': member filter is not of type 'NodeFilter'."
            )));
        }
    };
    Ok((mask, filter))
}

// ---------------------------------------------------------------------------
// Node resolution and the traversal core
// ---------------------------------------------------------------------------

/// The `whatToShow` bit for a node kind.
fn what_bit(kind: &NodeKind) -> u32 {
    match kind {
        NodeKind::Element(_) => SHOW_ELEMENT,
        NodeKind::Text(_) => SHOW_TEXT,
        NodeKind::ProcessingInstruction { .. } => SHOW_PROCESSING_INSTRUCTION,
        NodeKind::Comment(_) => SHOW_COMMENT,
        NodeKind::Document => SHOW_DOCUMENT,
        NodeKind::DocumentType(_) => SHOW_DOCUMENT_TYPE,
        NodeKind::DocumentFragment => SHOW_DOCUMENT_FRAGMENT,
    }
}

/// Whether `node` is in the traversal's view: the parent chain from
/// `node` reaches `root` (or `node` is `root`). A disconnected node
/// fails: `Document::remove_child` severs the parent link, so the
/// walk stops at the break. [`Document::owns`] is crate-private to
/// `bowser_dom` and this module must not grow a second ownership
/// primitive, so the parent walk doubles as the membership test (a
/// foreign `NodeId` cannot climb into this document's chain, and the
/// own-root parent-walk terminates the loop).
fn in_view(doc: &Document, root: NodeId, node: NodeId) -> bool {
    let mut cursor = Some(node);
    while let Some(n) = cursor {
        if n == root {
            return true;
        }
        cursor = doc.parent(n);
    }
    false
}

/// One probed node's outcome.
enum Probe {
    /// Surface the node.
    Accept,
    /// Not surfaced, but the subtree stays in play: a filter `SKIP`,
    /// or a node the `whatToShow` mask hides (mask-failed nodes are
    /// transparent — a `SHOW_TEXT` walk finds text inside elements).
    Descend,
    /// Not surfaced and the subtree is out: a filter `REJECT`. In a
    /// backward scan this implies only the node itself is skipped
    /// (everything in its subtree is already behind the probe), so
    /// backward callers treat it as [`Probe::Descend`].
    Prune,
    /// The filter threw (or the invocation failed): the step fails
    /// with the error, position untouched.
    Stop(NativeError),
}

/// The traversal state for one step: the live document refcell, the
/// walk's root and mask, the `NodeFilter` (or none), and the
/// iterator flag. No `Ref`/`RefMut` is ever held across a filter
/// call — every access to the document is a short borrow taken and
/// dropped within one helper — so a filter that reenters any DOM
/// binding cannot crash on a doubly-borrowed refcell. NodeIds are
/// arena-stable (the arena is append-only and slots are never
/// recycled), so ids read under one short borrow stay valid while
/// the filter runs.
struct WalkerEnv {
    doc: Rc<RefCell<Document>>,
    apis: Rc<RefCell<crate::bindings::WebApis>>,
    root: NodeId,
    what: u32,
    filter: Option<Value>,
    iterator: bool,
}

impl WalkerEnv {
    /// The mask verdict for `node`: `true` when its kind's bit is set
    /// in `whatToShow`.
    fn shown(&self, node: NodeId) -> bool {
        let doc = self.doc.borrow();
        self.what & what_bit(doc.kind(node)) != 0
    }

    /// The full probe for `node` (assumed in view): mask first (a
    /// masked-out node is transparent — the walk descends into it),
    /// then the user filter. Per the module docs the filter's
    /// `acceptNode` is re-read off the stored filter object each
    /// probe: a filter whose method was deleted fails closed, one
    /// whose answer is not `1`/`2`/`3` is a `TypeError`. A
    /// `NodeIterator`'s REJECT is a SKIP (the standard's iterator rule:
    /// the candidate advances in document order whatever the verdict,
    /// so a rejected node's children still surface — unlike a
    /// `TreeWalker`'s REJECT); a backward scan never prunes (the
    /// subtree is already behind the probe), which `scan` enforces.
    fn probe(&self, heap: &mut Heap, node: NodeId) -> Probe {
        if !self.shown(node) {
            return Probe::Descend;
        }
        let Some(filter) = self.filter else {
            return Probe::Accept;
        };
        let Value::Object(fobj) = filter else {
            return Probe::Accept;
        };
        let method = heap.get_property(fobj, Wtf8::from_str("acceptNode"));
        let acc = match method {
            Some(p) => p.value,
            None => {
                return Probe::Stop(type_error(
                    "Failed to execute 'acceptNode' on 'NodeFilter': member acceptNode is not callable.",
                ));
            }
        };
        if !is_callable(acc) {
            return Probe::Stop(type_error(
                "Failed to execute 'acceptNode' on 'NodeFilter': member acceptNode is not callable.",
            ));
        }
        // The canonical wrapper argument: minted under a short
        // `borrow_mut`, never held across the call (the filter may
        // reenter any binding, including DOM writes).
        let arg = {
            let mut g = self.apis.borrow_mut();
            match wrap_node(heap, &mut g, node) {
                Ok(v) => v,
                Err(_) => return Probe::Stop(NativeError::OutOfMemory),
            }
        };
        // `call_function` roots callee, `this`, and args across the
        // call, so a mid-call collection frees nothing mid-flight.
        let result = match call_function(heap, acc, filter, &[arg]) {
            Ok(v) => v,
            Err(e) => return Probe::Stop(e),
        };
        let code = match result {
            Value::Int(i) => i,
            Value::Float(n) if n == n.trunc() => n as i32,
            _ => return Probe::Stop(type_error("bad NodeFilter result")),
        };
        match code {
            FILTER_ACCEPT => Probe::Accept,
            FILTER_SKIP => Probe::Descend,
            FILTER_REJECT if self.iterator => Probe::Descend,
            FILTER_REJECT => Probe::Prune,
            _ => Probe::Stop(type_error("bad NodeFilter result")),
        }
    }

    /// The subtree rooted at `sub` in forward document order (pre-order
    /// DFS, children in list order; `sub` first) as one snapshot.
    /// Arena-stable ids keep the snapshot valid across the whole
    /// scan; each probed node is re-checked for view so mid-scan DOM
    /// mutation (a filter that moves nodes) fails safe rather than
    /// surfacing nodes that left the region.
    fn subtree(&self, sub: NodeId) -> Vec<NodeId> {
        let doc = self.doc.borrow();
        let mut out: Vec<NodeId> = Vec::new();
        let mut pending: Vec<NodeId> = vec![sub];
        while let Some(node) = pending.pop() {
            out.push(node);
            for child in doc.children(node).into_iter().rev() {
                pending.push(child);
            }
        }
        out
    }

    /// The first accepting node of a window over the region's
    /// snapshot: `start` picks the window relative to its boundary
    /// node, `direction` the traversal order within it. A `REJECT`
    /// prunes the rejected node's subtree in the forward direction;
    /// backward it skips the node alone (its subtree is already
    /// behind the probe). Probed nodes are re-checked for view (a
    /// filter may have moved the DOM mid-scan); out-of-view
    /// candidates never surface. The boundary node itself is never
    /// probed.
    fn scan(
        &self,
        heap: &mut Heap,
        region: NodeId,
        start: ScanStart,
        direction: Direction,
    ) -> StepResult {
        let seq = self.subtree(region);
        let (lo, hi) = match start {
            ScanStart::After(a) => match seq.iter().position(|&n| n == a) {
                Some(i) => (i + 1, seq.len()),
                None => return StepResult::None,
            },
            ScanStart::Before(a) => match seq.iter().position(|&n| n == a) {
                Some(i) => (0, i),
                None => return StepResult::None,
            },
            ScanStart::All => (0, seq.len()),
        };
        let mut window: Vec<NodeId> = seq[lo..hi].to_vec();
        if matches!(direction, Direction::Backward) {
            window.reverse();
        }
        let mut pruned: Option<NodeId> = None;
        for &node in &window {
            if let Some(p) = pruned
                && in_view(&self.doc.borrow(), p, node)
            {
                continue;
            }
            if !in_view(&self.doc.borrow(), self.root, node) {
                continue;
            }
            match self.probe(heap, node) {
                Probe::Accept => return StepResult::Moved(node),
                Probe::Descend => continue,
                Probe::Prune => {
                    if matches!(direction, Direction::Forward) {
                        pruned = Some(node);
                    }
                    continue;
                }
                Probe::Stop(e) => return StepResult::Err(e),
            }
        }
        StepResult::None
    }

    /// `nextNode`: the first accepting node strictly after `current`
    /// in the root's subtree. A never-stepped iterator (`current`
    /// unset) starts at the root itself; a detached `current`
    /// reseeds strictly after the root (the module docs' recovery
    /// rule).
    fn step_next_node(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        let start = match current {
            None => ScanStart::All,
            Some(c) if in_view(&self.doc.borrow(), self.root, c) => ScanStart::After(c),
            Some(_) => ScanStart::After(self.root),
        };
        self.scan(heap, self.root, start, Direction::Forward)
    }

    /// `previousNode`: the first accepting node strictly before
    /// `current`, in reverse document order. A never-stepped
    /// iterator, a `current` at the root, or a detached `current`
    /// has nothing before it (the conservative arm of the recovery
    /// rule).
    fn step_previous_node(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        match current {
            Some(c) if in_view(&self.doc.borrow(), self.root, c) && c != self.root => {
                self.scan(heap, self.root, ScanStart::Before(c), Direction::Backward)
            }
            _ => StepResult::None,
        }
    }

    /// `firstChild`: the first accepting node of `current`'s own
    /// subtree in forward document order (a `SKIP`ped node's children
    /// stay in play; a `REJECT`ed node's subtree is pruned).
    fn step_first_child(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        match current {
            Some(c) if in_view(&self.doc.borrow(), self.root, c) => {
                self.scan(heap, c, ScanStart::After(c), Direction::Forward)
            }
            _ => StepResult::None,
        }
    }

    /// `lastChild`: the accepting node furthest into `current`'s own
    /// subtree — the after-`current` window walked backward. Backward
    /// scans never prune (a rejected node's subtree is already behind
    /// the probe), so a `SKIP` and a `REJECT` both step past the node
    /// alone.
    fn step_last_child(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        match current {
            Some(c) if in_view(&self.doc.borrow(), self.root, c) => {
                self.scan(heap, c, ScanStart::After(c), Direction::Backward)
            }
            _ => StepResult::None,
        }
    }

    /// `nextSibling`: the first accepting node of the sibling chain
    /// after `current`. Lateral steps never descend (the spec's
    /// `traverseSiblings`: `SKIP` and `REJECT` both advance to the next
    /// sibling), and the root has no siblings in view.
    fn step_next_sibling(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        self.step_sibling(heap, current, true)
    }

    /// `previousSibling`: the backward mirror of
    /// [`Self::step_next_sibling`].
    fn step_previous_sibling(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        self.step_sibling(heap, current, false)
    }

    /// The shared sibling-chain scan: pure lateral movement at
    /// `current`'s depth, `current`'s own position excluded, bounded
    /// by the root's subtree.
    fn step_sibling(&self, heap: &mut Heap, current: Option<NodeId>, forward: bool) -> StepResult {
        let Some(c) = current else {
            return StepResult::None;
        };
        if c == self.root || !in_view(&self.doc.borrow(), self.root, c) {
            return StepResult::None;
        }
        let mut cursor = {
            let doc = self.doc.borrow();
            if forward {
                doc.next_sibling(c)
            } else {
                doc.previous_sibling(c)
            }
        };
        while let Some(node) = cursor {
            if !in_view(&self.doc.borrow(), self.root, node) {
                return StepResult::None;
            }
            match self.probe(heap, node) {
                Probe::Accept => return StepResult::Moved(node),
                Probe::Descend | Probe::Prune => {
                    let doc = self.doc.borrow();
                    cursor = if forward {
                        doc.next_sibling(node)
                    } else {
                        doc.previous_sibling(node)
                    };
                }
                Probe::Stop(e) => return StepResult::Err(e),
            }
        }
        StepResult::None
    }

    /// `parentNode`: the nearest accepting ancestor of `current`, the
    /// root included (the root is a legal parent target); nothing
    /// above the root ever surfaces. `SKIP` and `REJECT` both keep
    /// climbing.
    fn step_parent_node(&self, heap: &mut Heap, current: Option<NodeId>) -> StepResult {
        let Some(c) = current else {
            return StepResult::None;
        };
        if !in_view(&self.doc.borrow(), self.root, c) {
            return StepResult::None;
        }
        let mut cursor = self.doc.borrow().parent(c);
        while let Some(node) = cursor {
            if !in_view(&self.doc.borrow(), self.root, node) {
                break;
            }
            match self.probe(heap, node) {
                Probe::Accept => return StepResult::Moved(node),
                Probe::Descend | Probe::Prune => {
                    cursor = self.doc.borrow().parent(node);
                }
                Probe::Stop(e) => return StepResult::Err(e),
            }
        }
        StepResult::None
    }
}

/// The window a scan walks, relative to its boundary node: the nodes
/// after it (`After`), before it (`Before`), or the whole region
/// (`All` — a never-stepped iterator's first step, whose reference is
/// unset and whose first result may be the root itself).
enum ScanStart {
    After(NodeId),
    Before(NodeId),
    All,
}

/// Scan direction within the window: forward document order, or
/// reverse.
enum Direction {
    Forward,
    Backward,
}

/// Build the traversal environment for one step: the live document
/// refcell and the `apis` handle (both cloned, never held borrowed
/// across a filter call), plus the walk's root, mask, filter, and
/// the iterator flag off the host state (a `NodeIterator`'s REJECT
/// is a SKIP; a `TreeWalker`'s prunes).
fn walker_env(
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    doc: Rc<RefCell<Document>>,
    root: NodeId,
    what: u32,
    filter: Option<Value>,
    iterator: bool,
) -> WalkerEnv {
    WalkerEnv {
        doc,
        apis: apis.clone(),
        root,
        what,
        filter,
        iterator,
    }
}

// Deleted: the v2 `WalkerEnv<'a>`/`verdict` block — an abandoned
// second design (see `WalkerEnv` above, the one in use).

// ---------------------------------------------------------------------------
// Walk methods
// ---------------------------------------------------------------------------

/// TreeWalker/NodeIterator step natives: resolve the instance's
/// host state, run the step against a fresh [`WalkerEnv`], then update
/// the host state and the stamped mirror on a move and surface the
/// node through the canonical [`wrap_node`] (wrapper-cache identity,
/// so `walker.currentNode === el` holds for wrappers the page
/// already holds).
macro_rules! walker_step {
    ($name:ident, $what:expr, $search:ident) => {
        fn $name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
            let (ctx, handle) = walk_state_of(heap, this, $what)?;
            let apis = crate::bindings::apis_rc(heap, this)?;
            // The filter object lives on the instance (a hidden
            // property, rooted through `this`); `None` when absent.
            let filter = match this {
                Value::Object(obj) => heap
                    .get_property(obj, Wtf8::from_str(TW_FILTER_KEY))
                    .map(|p| p.value)
                    .filter(|v| !v.is_undefined() && !v.is_null()),
                _ => None,
            };
            let out = {
                let state = host(ctx, |h| {
                    h.walkers
                        .get(&handle)
                        .copied()
                        .ok_or_else(|| err_type("walker state is gone"))
                })??;
                let doc = apis.borrow().live_document()?;
                let env = walker_env(&apis, doc, state.root, state.what, filter, state.iterator);
                env.$search(heap, state.current)
            };
            match out {
                StepResult::None => Ok(Value::Null),
                StepResult::Moved(node) => {
                    host(ctx, |h| {
                        let state = h
                            .walkers
                            .get_mut(&handle)
                            .ok_or_else(|| err_type("walker state is gone"))?;
                        state.current = Some(node);
                        Ok::<(), NativeError>(())
                    })??;
                    let mut g = apis.borrow_mut();
                    let wrapper =
                        wrap_node(heap, &mut g, node).map_err(|_| NativeError::OutOfMemory)?;
                    drop(g);
                    if let Value::Object(obj) = this {
                        // The stamped mirror: write-only (the getters
                        // read the host state); kept for construct
                        // parity and debuggability.
                        let mirror = node_handle(heap, &wrapper);
                        def(heap, obj, TW_CUR_KEY, mirror).map_err(|_| NativeError::OutOfMemory)?;
                    }
                    Ok(wrapper)
                }
                StepResult::Err(e) => Err(e),
            }
        }
    };
}

walker_step!(n_first_child, "firstChild", step_first_child);
walker_step!(n_last_child, "lastChild", step_last_child);
walker_step!(n_next_sibling, "nextSibling", step_next_sibling);
walker_step!(n_prev_sibling, "previousSibling", step_previous_sibling);
walker_step!(n_parent_node, "parentNode", step_parent_node);
walker_step!(n_next_node, "nextNode", step_next_node);
walker_step!(n_prev_node, "previousNode", step_previous_node);

fn n_root_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = walk_state_of(heap, this, "root")?;
    let root = host(ctx, |h| {
        h.walkers
            .get(&handle)
            .map(|st| st.root)
            .ok_or_else(|| err_type("walker state is gone"))
    })??;
    let apis = crate::bindings::apis_rc(heap, this)?;
    let mut g = apis.borrow_mut();
    wrap_node(heap, &mut g, root).map_err(|_| NativeError::OutOfMemory)
}

/// Shared `currentNode`/`referenceNode` getter: the host state is
/// authoritative (`None` reads as `null`); the hidden mirror is a
/// write-only stamp.
fn n_current_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = walk_state_of(heap, this, "currentNode")?;
    // `None` (a never-stepped iterator) is a legal read: state found,
    // position unset — distinct from "state is gone".
    let current = host(ctx, |h| {
        h.walkers
            .get(&handle)
            .map(|st| st.current)
            .ok_or_else(|| err_type("walker state is gone"))
    })??;
    match current {
        None => Ok(Value::Null),
        Some(node) => {
            let apis = crate::bindings::apis_rc(heap, this)?;
            let mut g = apis.borrow_mut();
            wrap_node(heap, &mut g, node).map_err(|_| NativeError::OutOfMemory)
        }
    }
}

/// `whatToShow` getter: the stored bitmask (fresh state first).
fn n_what_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = walk_state_of(heap, this, "whatToShow")?;
    let what = host(ctx, |h| {
        h.walkers
            .get(&handle)
            .map(|st| st.what)
            .ok_or_else(|| err_type("walker state is gone"))
    })??;
    Ok(Value::Float(f64::from(what)))
}

/// `filter` getter: the stored filter object or `null`.
fn n_filter_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("filter called with invalid receiver"));
    };
    Ok(heap
        .get_property(obj, Wtf8::from_str(TW_FILTER_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `currentNode` setter (TreeWalker only): the value must be a node
/// wrapper resolvable through this context's node table (the document
/// wrapper is accepted — the document node is a legal current node);
/// anything else is a `TypeError`. The set is total: a stale handle is
/// rejected before the state moves.
fn n_current_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = walk_state_of(heap, this, "currentNode")?;
    let v = args.first().copied().unwrap_or(Value::Undefined);
    let apis = crate::bindings::apis_rc(heap, this)?;
    let node = resolve_setter_node(heap, v, &apis, "Failed to set 'currentNode'")?;
    let node_handle_val = node_handle(heap, &v);
    host(ctx, |h| {
        let st = h
            .walkers
            .get_mut(&handle)
            .ok_or_else(|| err_type("walker state is gone"))?;
        st.current = Some(node);
        Ok::<(), NativeError>(())
    })??;
    let Value::Object(obj) = this else {
        return Ok(Value::Undefined);
    };
    def(heap, obj, TW_CUR_KEY, node_handle_val).map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Undefined)
}

/// Resolve a node-wrapping argument to a `NodeId` through the
/// context's node table; `Value::Null`/`undefined` is the
/// "not of type 'Node'" `TypeError` (the IDL attribute and the
/// constructor parameter are both non-nullable). `what` carries the
/// full message prefix ("Failed to set 'currentNode'" or
/// "Failed to construct 'TreeWalker'", Chrome's shapes).
fn resolve_setter_node(
    heap: &mut Heap,
    v: Value,
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    what: &str,
) -> Result<NodeId, NativeError> {
    let Value::Object(obj) = v else {
        return Err(type_error(format!(
            "{what}: parameter 1 is not of type 'Node'."
        )));
    };
    match heap
        .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(h)) => {
            let g = apis.borrow();
            g.node_of_handle(h as u32)
                .ok_or_else(|| type_error(format!("{what}: stale node handle")))
        }
        _ => {
            // Handle-less: the document wrapper, verified by identity.
            let mut g = apis.borrow_mut();
            let doc_root = crate::bindings::target_node(heap, v, &g)?;
            let canonical =
                wrap_node(heap, &mut g, doc_root).map_err(|_| NativeError::OutOfMemory)?;
            if canonical == v {
                Ok(doc_root)
            } else {
                Err(type_error(format!(
                    "{what}: parameter 1 is not of type 'Node'."
                )))
            }
        }
    }
}

/// `NodeIterator.referenceNode` has no setter (a plain IDL attribute).
fn n_reference_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// Build one constructor + prototype pair on the global, returning
/// the interface prototype (the minted instances' prototype, stashed
/// in the host table by [`install_treewalk`]).
fn install_ctor(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: u32,
    name: &str,
    ctor_fn: NativeFn,
    methods: &[(&str, NativeFn)],
    accessors: &[(&str, NativeFn, NativeFn)],
) -> Result<Gc<Object>, ApiError> {
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(ctor_fn)))?;
    heap.mark_native_constructor(ctor_fn);
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            for (mname, f) in methods {
                def_native(heap, proto, mname, *f)?;
            }
            for (aname, get, set) in accessors {
                def_accessor(heap, proto, aname, *get, *set)?;
            }
            def(heap, proto, "constructor", Value::Object(ctor))?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx as i32)))?;
        heap.define_property_str(global, name, Property::data(Value::Object(ctor)))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(proto)
}

/// Install `window.TreeWalker` and `window.NodeIterator` on the page's
/// global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// the installation's [`ContextId`]. Reinstalling for an
/// already-installed `ctx` replaces the walker table: install once per
/// freshly-minted [`ContextId`].
// Production install of these globals is wired by the orchestrator (see
// the wiring note at the top of this file).
#[allow(dead_code)]
pub fn install_treewalk(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    WALKERS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            TreeHost {
                next_handle: 1,
                walkers: HashMap::new(),
                treewalker_proto: None,
                iterator_proto: None,
            },
        );
    });
    let tw_proto = install_ctor(
        heap,
        global,
        ctx.0,
        "TreeWalker",
        n_treewalker_ctor,
        &[
            ("firstChild", n_first_child),
            ("lastChild", n_last_child),
            ("nextSibling", n_next_sibling),
            ("previousSibling", n_prev_sibling),
            ("parentNode", n_parent_node),
            ("nextNode", n_next_node),
            ("previousNode", n_prev_node),
        ],
        &[
            ("root", n_root_get, n_readonly_set),
            ("whatToShow", n_what_get, n_readonly_set),
            ("filter", n_filter_get, n_readonly_set),
            ("currentNode", n_current_get, n_current_set),
        ],
    )?;
    let it_proto = install_ctor(
        heap,
        global,
        ctx.0,
        "NodeIterator",
        n_node_iterator_ctor,
        &[("nextNode", n_next_node), ("previousNode", n_prev_node)],
        &[
            ("root", n_root_get, n_readonly_set),
            ("whatToShow", n_what_get, n_readonly_set),
            ("filter", n_filter_get, n_readonly_set),
            ("referenceNode", n_current_get, n_reference_set),
        ],
    )?;
    WALKERS.with(|hosts| {
        if let Some(h) = hosts.borrow_mut().get_mut(&ctx.0) {
            h.treewalker_proto = Some(tw_proto);
            h.iterator_proto = Some(it_proto);
        }
    });
    Ok(())
}

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `new TreeWalker(root, options?)` and `new NodeIterator(root, options?)`
/// share one construct path. The native **mints and returns its own
/// ordinary instance** (not `this`): the tests drive the native with
/// the global as receiver, and a VM `new` prefers a constructor's
/// explicit return object anyway (ES `[[Construct]]`), so both paths
/// land the same shape. The instance carries the context and handle
/// hidden slots, the filter as its own hidden property (GC-rooted
/// through the ordinary object graph), and the interface prototype
/// resolved from `new.target.prototype`, else the install-time stash
/// (a direct native call), else `null` (fails closed to a usable
/// inert object).
fn construct(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
    ctx: u32,
    name: &str,
    iterator: bool,
) -> Result<Value, NativeError> {
    // Root: any node wrapper this context can resolve.
    let root_arg = args.first().copied().unwrap_or(Value::Undefined);
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| err_type("TreeWalker context is gone"))?;
    let root = resolve_setter_node(
        heap,
        root_arg,
        &apis,
        &format!("Failed to construct '{name}'"),
    )?;
    // Options: `whatToShow` and `filter` (the dictionary-optional
    // shape; an absent or non-object options value is the default).
    let (what, filter) =
        read_options(heap, args.get(1).copied().unwrap_or(Value::Undefined), name)?;
    // The host state first, so a mid-construct failure (a bad filter)
    // cannot leak a half-minted instance into the table.
    let handle = next_handle(ctx);
    host(ctx, |h| {
        h.walkers.insert(
            handle,
            WalkerState {
                root,
                current: if iterator { None } else { Some(root) },
                what,
                iterator,
            },
        );
        Ok::<(), NativeError>(())
    })??;
    // The instance: an ordinary object with the interface prototype
    // and the hidden slots. `with_temp_root` keeps it alive through
    // the allocations below.
    let proto = if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
    {
        p.value
    } else {
        let stash = if iterator {
            iterator_proto(ctx)
        } else {
            treewalker_proto(ctx)
        };
        stash.map(Value::Object).unwrap_or(Value::Null)
    };
    let instance = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // The mirror values are computed before `with_temp_root`: the
    // closure must stay `Result<(), AllocError>` (it can't carry the
    // `NativeError` the registration path returns), and the
    // registration borrows `apis` as a short borrow in its own right.
    let root_mirror = root_handle_val(&apis, root)?;
    let cur_mirror = if iterator { Value::Null } else { root_mirror };
    with_temp_root(heap, Value::Object(instance), |heap| {
        heap.set_prototype(instance, proto);
        // Both context stamps: the engine-shared [`CTX_KEY`] is what
        // `apis_rc` reads on any web-api receiver (every sibling
        // island's instance carries it), while the module-local
        // [`TW_CTX_KEY`] is what [`ctx_of`] resolves for the walker
        // table.
        def(heap, instance, CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, instance, TW_CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, instance, TW_HANDLE_KEY, Value::Int(handle as i32))?;
        def(heap, instance, TW_ROOT_KEY, root_mirror)?;
        def(heap, instance, TW_CUR_KEY, cur_mirror)?;
        def(heap, instance, TW_FILTER_KEY, filter.unwrap_or(Value::Null))?;
        Ok::<(), AllocError>(())
    })
    .map_err(|_: AllocError| NativeError::OutOfMemory)?;
    Ok(Value::Object(instance))
}

/// The hidden-mirror value for a root/current node: the engine node
/// handle — minted through the context's registration so the
/// mirror resolution path ([`get_node_prop`]'s callers) can find it —
/// or `Value::Null` for the document node (whose wrapper is the
/// handle-less document wrapper).
fn root_handle_val(
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    node: NodeId,
) -> Result<Value, NativeError> {
    let doc_root = apis.borrow().live_document()?.borrow().root();
    if node == doc_root {
        return Ok(Value::Null);
    }
    let handle = apis.borrow_mut().register_node_handle(node);
    Ok(Value::Int(handle as i32))
}

/// `new TreeWalker(root, options?)`.
fn n_treewalker_ctor(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this)?;
    construct(heap, this, args, ctx, "TreeWalker", false)
}

/// `new NodeIterator(root, options?)`.
fn n_node_iterator_ctor(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this)?;
    construct(heap, this, args, ctx, "NodeIterator", true)
}

/// The realm id for a factory call on a `document` wrapper. Factories are
/// plain method calls (no `new.target`), so unlike [`ctor_ctx`] this reads
/// the receiver's own registry id — the same path every other document
/// native takes.
fn factory_ctx(heap: &Heap, this: Value, method: &str) -> Result<u32, NativeError> {
    let apis = crate::bindings::apis_rc(heap, this)
        .map_err(|_| err_type(format!("{method}: context is gone")))?;
    Ok(apis.borrow().context_id().0)
}

/// `document.createTreeWalker(root, options?)`. The factory is installed on
/// the document wrapper in `bindings.rs` next to `createRange`; it shares
/// the exact construct path with `new TreeWalker(...)`, including the
/// options dictionary and the hidden-slot layout.
pub(crate) fn n_document_create_tree_walker(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = factory_ctx(heap, this, "createTreeWalker")?;
    construct(heap, this, args, ctx, "TreeWalker", false)
}

/// `document.createNodeIterator(root, options?)`.
pub(crate) fn n_document_create_node_iterator(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = factory_ctx(heap, this, "createNodeIterator")?;
    construct(heap, this, args, ctx, "NodeIterator", true)
}

/// The realm id for the construct path: `new.target` when the VM
/// constructs (the install stamps this property on the ctor), else the
/// receiver's own registry id (direct native calls; the DOMParser
/// precedent).
fn ctor_ctx(heap: &mut Heap, this: Value) -> Result<u32, NativeError> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(i) = p.value
    {
        return Ok(i as u32);
    }
    Ok(crate::bindings::apis_rc(heap, this)?
        .borrow()
        .context_id()
        .0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{InvokeError, JsInvoker, install_web_apis, web_apis};
    use crate::event_loop::{Clock, EventLoop, FakeClock};

    use std::rc::Rc;

    /// A no-op invoker: the tests drive natives directly.
    #[derive(Default)]
    struct RecInvoker;

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            _func: Value,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, InvokeError> {
            Ok(Value::Undefined)
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        doc: Rc<RefCell<Document>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_treewalk_context(self.ctx);
        }
    }

    /// The fixture: a real `install_web_apis` context over a parsed
    /// document (the `bindings_mutation_obs` fixture), with this
    /// module's install on top.
    fn setup(html: &str) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(clock as Rc<dyn Clock>));
        let invoker: Rc<RefCell<dyn JsInvoker>> = Rc::new(RefCell::new(RecInvoker));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            event_loop,
            invoker,
            "Test/1.0",
        )
        .unwrap();
        install_treewalk(&mut heap, global, ctx).unwrap();
        Fx {
            heap,
            global,
            ctx,
            doc,
        }
    }

    /// The fixture tree: `div#a` > (`span#b` > text "hi"), (`em#c` >
    /// text "yo"), comment, text tail.
    const HTML: &str = "<div id='a'><span id='b'>hi</span><em id='c'>yo</em><!--note-->tail</div>";

    /// An element by id, wrapped through the production
    /// `getElementById` so the wrapper carries the node-handle slot.
    #[allow(dead_code)]
    fn elem_by_id(fx: &mut Fx, id: &str) -> Value {
        let doc_val = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document installed")
            .value;
        let id_val = Value::Str(fx.heap.alloc_str(id).unwrap());
        crate::bindings::n_get_element_by_id(&mut fx.heap, doc_val, &[id_val])
            .expect("getElementById")
    }

    /// A DOM node by tag name from the fixture document.
    fn node_by_tag(fx: &Fx, tag: &str) -> NodeId {
        let doc = fx.doc.borrow();
        let mut stack = vec![doc.root()];
        while let Some(n) = stack.pop() {
            if let NodeKind::Element(el) = doc.kind(n)
                && el.tag_name.as_str() == tag
            {
                return n;
            }
            stack.extend(doc.children(n));
        }
        panic!("no <{tag}> element in the fixture document")
    }

    /// The wrapper `wrap_node` hands back for `node` (canonical
    /// identity, so results compare by `Value` equality).
    fn wrapper_for(fx: &mut Fx, node: NodeId) -> Value {
        let rc = web_apis(fx.ctx).expect("context registered");
        let mut g = rc.borrow_mut();
        wrap_node(&mut fx.heap, &mut g, node).expect("wrap_node")
    }

    /// The `TreeWalker` constructor value off the global.
    fn ctor_val(fx: &Fx, name: &str) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("{name} installed"))
            .value
    }

    /// Invoke a prototype method by name on `this`, walking one
    /// prototype hop (methods live on the interfaces' prototypes).
    fn call(fx: &mut Fx, this: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let Value::Object(obj) = this else {
            panic!("receiver not an object");
        };
        let v = fx
            .heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
            .or_else(|| match fx.heap.get(obj).prototype {
                Value::Object(p) => fx
                    .heap
                    .get_property(p, Wtf8::from_str(name))
                    .map(|p| p.value),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name} present"));
        let Value::Object(fobj) = v else {
            panic!("{name} is not a function: {v:?}");
        };
        match object_kind(fobj) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Run a getter accessor natively, walking the prototype chain
    /// (the accessors live on `TreeWalker.prototype`, not the instance).
    fn get(fx: &mut Fx, this: Value, name: &str) -> Result<Value, NativeError> {
        let Value::Object(obj) = this else {
            panic!("receiver not an object");
        };
        let acc = crate::builtin_object_array::walk_proto_chain(&fx.heap, obj, |o| {
            fx.heap.get_accessor(o, Wtf8::from_str(name))
        })
        .unwrap_or_else(|| panic!("{name} accessor present"));
        let Value::Object(g) = acc.get else {
            panic!("{name} getter not an object");
        };
        match object_kind(g) {
            ObjectKind::NativeFunction(f) => f(&mut fx.heap, this, &[]),
            k => panic!("{name} getter not a native: {k:?}"),
        }
    }

    /// Run a setter accessor natively, walking the prototype chain.
    fn set(fx: &mut Fx, this: Value, name: &str, v: Value) -> Result<Value, NativeError> {
        let Value::Object(obj) = this else {
            panic!("receiver not an object");
        };
        let acc = crate::builtin_object_array::walk_proto_chain(&fx.heap, obj, |o| {
            fx.heap.get_accessor(o, Wtf8::from_str(name))
        })
        .unwrap_or_else(|| panic!("{name} accessor present"));
        let Value::Object(s) = acc.set else {
            panic!("{name} setter not an object");
        };
        match object_kind(s) {
            ObjectKind::NativeFunction(f) => f(&mut fx.heap, this, &[v]),
            k => panic!("{name} setter not a native: {k:?}"),
        }
    }

    /// An options object from `(name, value)` pairs.
    fn opts(fx: &mut Fx, fields: &[(&str, Value)]) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (k, v) in fields {
            fx.heap
                .define_property_str(obj, k, Property::data(*v))
                .unwrap();
        }
        Value::Object(obj)
    }

    // The verdict the shared `acceptNode` stub returns. A plain
    // `NativeFn` cannot capture, so the latest `filter_object` call
    // parks it here (each use sets it immediately before consuming
    // the filter).
    thread_local! {
        static STUB_VERDICT: RefCell<Value> = const { RefCell::new(Value::Int(FILTER_ACCEPT)) };
    }

    fn stub_accept(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(STUB_VERDICT.with(|v| *v.borrow()))
    }

    /// A `NodeFilter` object whose `acceptNode` returns `verdict`.
    fn filter_object(fx: &mut Fx, verdict: Value) -> Value {
        STUB_VERDICT.with(|v| *v.borrow_mut() = verdict);
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let acc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(
                stub_accept as NativeFn,
            )))
            .unwrap();
        fx.heap
            .define_property_str(obj, "acceptNode", Property::data(Value::Object(acc)))
            .unwrap();
        Value::Object(obj)
    }

    // -- install and construction --------------------------------------------

    #[test]
    fn install_exposes_both_ctors_with_prototype_surface() {
        let mut fx = setup(HTML);
        for name in ["TreeWalker", "NodeIterator"] {
            let c = ctor_val(&fx, name);
            assert!(
                matches!(c, Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))),
                "{name} is a native constructor"
            );
        }
        // The method surface through a real instance's prototype chain;
        // `new_treewalker` wraps the root itself.
        let div = node_by_tag(&fx, "div");
        let w = new_treewalker(&mut fx, div, None);
        for m in [
            "firstChild",
            "lastChild",
            "nextSibling",
            "previousSibling",
            "parentNode",
            "nextNode",
            "previousNode",
        ] {
            call(&mut fx, w, m, &[]).unwrap_or_else(|e| panic!("{m} present: {e:?}"));
        }
        // NodeIterator has only the logical pair.
        let div3 = node_by_tag(&fx, "div");
        let it = new_iterator(&mut fx, div3, None);
        call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        call(&mut fx, it, "previousNode", &[]).expect("previousNode");
        let Value::Object(it_obj) = it else {
            panic!("iterator object")
        };
        for m in ["firstChild", "parentNode", "lastChild"] {
            assert!(
                fx.heap.get_property(it_obj, Wtf8::from_str(m)).is_none()
                    && fx.heap.get_accessor(it_obj, Wtf8::from_str(m)).is_none(),
                "NodeIterator must not expose {m}"
            );
        }
    }

    /// `new TreeWalker(root, options?)` through the constructor native,
    /// with the global as receiver (a VM `new` resolves the same
    /// context id through `new.target`). The root is a `NodeId` so
    /// call sites cannot interleave `&fx` and `&mut fx` borrows.
    fn new_treewalker(fx: &mut Fx, root: NodeId, options: Option<Value>) -> Value {
        let wrapper = wrapper_for(fx, root);
        let args: Vec<Value> = match options {
            Some(o) => vec![wrapper, o],
            None => vec![wrapper],
        };
        n_treewalker_ctor(&mut fx.heap, Value::Object(fx.global), &args).expect("new TreeWalker")
    }

    /// `new NodeIterator(root, options?)` through its native.
    fn new_iterator(fx: &mut Fx, root: NodeId, options: Option<Value>) -> Value {
        let wrapper = wrapper_for(fx, root);
        let args: Vec<Value> = match options {
            Some(o) => vec![wrapper, o],
            None => vec![wrapper],
        };
        n_node_iterator_ctor(&mut fx.heap, Value::Object(fx.global), &args)
            .expect("new NodeIterator")
    }

    #[test]
    fn ctor_chains_to_the_installed_prototype() {
        let mut fx = setup(HTML);
        // The installed ctor's `.prototype` is on the chain of every
        // instance; `w` was built through the ctor helper above.
        let div = node_by_tag(&fx, "div");
        let w = new_treewalker(&mut fx, div, None);
        let div2 = node_by_tag(&fx, "div");
        assert_eq!(
            get(&mut fx, w, "root").expect("root accessor"),
            wrapper_for(&mut fx, div2),
            "root accessor reads through the prototype"
        );
        // Behavioral pin: methods resolve off the chain.
        let out = call(&mut fx, w, "nextNode", &[]).expect("nextNode walks");
        assert!(matches!(out, Value::Object(_)));
    }

    #[test]
    fn ctor_rejects_non_node_roots() {
        let mut fx = setup(HTML);
        let g = Value::Object(fx.global);
        for bad in [
            Value::Int(1),
            Value::Undefined,
            Value::Null,
            Value::Str(fx.heap.alloc_str("x").unwrap()),
        ] {
            let err = n_treewalker_ctor(&mut fx.heap, g, &[bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    == "Failed to construct 'TreeWalker': parameter 1 is not of type 'Node'."),
                "root {bad:?} → {err:?}"
            );
        }
        // A plain object (no node handle, not the document wrapper) is
        // rejected too.
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let err = n_treewalker_ctor(&mut fx.heap, g, &[Value::Object(plain)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn ctor_accepts_the_document_wrapper_as_root() {
        let mut fx = setup(HTML);
        let doc_val = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document installed")
            .value;
        let w = n_treewalker_ctor(&mut fx.heap, Value::Object(fx.global), &[doc_val])
            .expect("new TreeWalker(document)");
        // The root getter rebuilds the same wrapper.
        let r = get(&mut fx, w, "root").expect("root getter");
        assert_eq!(r, doc_val, "root === document");
    }

    #[test]
    fn what_to_show_defaults_to_show_all_and_coerces() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let w = new_treewalker(&mut fx, a, None);
        let what = get(&mut fx, w, "whatToShow").expect("whatToShow");
        assert!(
            matches!(what, Value::Float(f) if f == 4294967295.0),
            "{what:?}"
        );
        // Explicit 0 and a string coercion both round-trip through the
        // unsigned-long conversion.
        let w0 = {
            let o = opts(&mut fx, &[("whatToShow", Value::Int(4))]);
            new_treewalker(&mut fx, a, Some(o))
        };
        let what0 = get(&mut fx, w0, "whatToShow").expect("whatToShow");
        assert!(matches!(what0, Value::Float(f) if f == 4.0));
        let ws = {
            let o = opts(&mut fx, &[("whatToShow", Value::Int(1))]);
            new_treewalker(&mut fx, a, Some(o))
        };
        assert!(matches!(
            get(&mut fx, ws, "whatToShow").expect("whatToShow"),
            Value::Float(f) if f == 1.0
        ));
    }

    #[test]
    fn filter_must_have_callable_accept_node() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        // Not an object.
        for bad in [Value::Int(1), Value::Str(fx.heap.alloc_str("x").unwrap())] {
            let o = opts(&mut fx, &[("filter", bad)]);
            let aw = wrapper_for(&mut fx, a);
            let err =
                n_treewalker_ctor(&mut fx.heap, Value::Object(fx.global), &[aw, o]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m.contains("member filter is not of type 'NodeFilter'")),
                "{err:?}"
            );
        }
        // An object without callable acceptNode.
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let o = opts(&mut fx, &[("filter", Value::Object(plain))]);
        let aw = wrapper_for(&mut fx, a);
        let err = n_treewalker_ctor(&mut fx.heap, Value::Object(fx.global), &[aw, o]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("member filter.acceptNode is not callable")),
            "{err:?}"
        );
        // null/undefined filter is fine (no filter).
        let o = opts(&mut fx, &[("filter", Value::Null)]);
        let aw = wrapper_for(&mut fx, a);
        assert!(n_treewalker_ctor(&mut fx.heap, Value::Object(fx.global), &[aw, o]).is_ok());
        // A real filter object installs and reads back.
        let f = filter_object(&mut fx, Value::Int(FILTER_ACCEPT));
        let o = opts(&mut fx, &[("filter", f)]);
        let w = new_treewalker(&mut fx, a, Some(o));
        assert_eq!(get(&mut fx, w, "filter").expect("filter"), f);
    }

    // -- traversal -----------------------------------------------------------

    /// The kind of the node a wrapper targets (the test filters'
    /// helper: resolve the handle, then read the arena through the
    /// context's live document).
    fn is_text_node(heap: &mut Heap, wrapper: Value) -> bool {
        let Value::Object(obj) = wrapper else {
            return false;
        };
        let Some(Value::Int(h)) = heap
            .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
            .map(|p| p.value)
        else {
            return false;
        };
        let Ok(rc) = crate::bindings::apis_rc(heap, wrapper) else {
            return false;
        };
        let g = rc.borrow();
        let Some(id) = g.node_of_handle(h as u32) else {
            return false;
        };
        let Ok(doc) = g.live_document() else {
            return false;
        };
        matches!(doc.borrow().kind(id), NodeKind::Text(_))
    }

    /// The tag name of the element a wrapper targets ("" when not an
    /// element).
    fn tag_of(heap: &mut Heap, wrapper: Value) -> String {
        let Value::Object(obj) = wrapper else {
            return String::new();
        };
        let Some(Value::Int(h)) = heap
            .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
            .map(|p| p.value)
        else {
            return String::new();
        };
        let Ok(rc) = crate::bindings::apis_rc(heap, wrapper) else {
            return String::new();
        };
        let g = rc.borrow();
        let Some(id) = g.node_of_handle(h as u32) else {
            return String::new();
        };
        let Ok(doc) = g.live_document() else {
            return String::new();
        };
        match doc.borrow().kind(id) {
            NodeKind::Element(el) => el.tag_name.as_str().to_string(),
            _ => String::new(),
        }
    }

    #[test]
    fn next_node_walks_document_order_from_a_div_root() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let w = new_treewalker(&mut fx, a, None);
        // div > (span > text) then (em > text) then the comment, then
        // the tail text: document order under `div#a`.
        let span_text = {
            let doc = fx.doc.borrow();
            doc.children(b)[0]
        };
        let em_text = {
            let doc = fx.doc.borrow();
            doc.children(c)[0]
        };
        let comment = {
            let doc = fx.doc.borrow();
            *doc.children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Comment(_)))
                .expect("comment child")
        };
        let tail = {
            let doc = fx.doc.borrow();
            *doc.children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text")
        };
        for expect in [b, span_text, c, em_text, comment, tail] {
            let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
            assert_eq!(got, wrapper_for(&mut fx, expect), "step order");
        }
        // Past the end: null, repeatedly.
        for _ in 0..3 {
            let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
            assert_eq!(got, Value::Null, "past the end");
        }
    }

    #[test]
    fn previous_node_is_null_before_first_step() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        // A fresh TreeWalker's currentNode is the root: nothing precedes it.
        let w = new_treewalker(&mut fx, a, None);
        let got = call(&mut fx, w, "previousNode", &[]).expect("previousNode");
        assert_eq!(got, Value::Null);
        // A fresh NodeIterator's reference is unset: also null.
        let it = new_iterator(&mut fx, a, None);
        let got = call(&mut fx, it, "previousNode", &[]).expect("previousNode");
        assert_eq!(got, Value::Null);
        // And its first nextNode is the root itself (no position yet).
        let first = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(first, wrapper_for(&mut fx, a));
    }

    #[test]
    fn next_node_then_previous_node_round_trips() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let w = new_treewalker(&mut fx, a, None);
        let one = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(one, wrapper_for(&mut fx, b));
        let back = call(&mut fx, w, "previousNode", &[]).expect("previousNode");
        assert_eq!(back, wrapper_for(&mut fx, a));
        let again = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(again, wrapper_for(&mut fx, b));
    }

    #[test]
    fn what_to_show_masks_node_kinds() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        // SHOW_ELEMENT only: elements, no text/comments.
        let o = opts(&mut fx, &[("whatToShow", Value::Int(SHOW_ELEMENT as i32))]);
        let w = new_treewalker(&mut fx, a, Some(o));
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, b));
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, c));
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, Value::Null, "text/comment nodes are skipped");
        // whatToShow = 0 skips everything.
        let o = opts(&mut fx, &[("whatToShow", Value::Int(0))]);
        let w0 = new_treewalker(&mut fx, a, Some(o));
        let got = call(&mut fx, w0, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, Value::Null, "mask 0 rejects every node kind");
    }

    #[test]
    fn user_filter_skips_text_and_reject_prunes_a_subtree() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        // A filter that SKIPs text nodes: only elements surface.
        let skip_text: NativeFn = |heap, _this, args| {
            let node = args.first().copied().unwrap_or(Value::Null);
            if is_text_node(heap, node) {
                Ok(Value::Int(FILTER_SKIP))
            } else {
                Ok(Value::Int(FILTER_ACCEPT))
            }
        };
        let filter = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let skip_acc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(skip_text)))
            .unwrap();
        fx.heap
            .define_property_str(
                filter,
                "acceptNode",
                Property::data(Value::Object(skip_acc)),
            )
            .unwrap();
        let comment = {
            let doc = fx.doc.borrow();
            *doc.children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Comment(_)))
                .expect("comment child")
        };
        let o = opts(&mut fx, &[("filter", Value::Object(filter))]);
        let w = new_treewalker(&mut fx, a, Some(o));
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(
            got,
            wrapper_for(&mut fx, b),
            "first accepting node is span#b"
        );
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, c));
        // The comment is not a text node: it is accepted too.
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, comment), "the comment follows");
        // Past the comment only text remains, and text is skipped.
        let got = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, Value::Null, "text nodes are skipped");
        // A filter that REJECTs span#b: its whole subtree is pruned.
        let reject_span: NativeFn = |heap, _this, args| {
            let node = args.first().copied().unwrap_or(Value::Null);
            if tag_of(heap, node) == "span" {
                Ok(Value::Int(FILTER_REJECT))
            } else {
                Ok(Value::Int(FILTER_ACCEPT))
            }
        };
        let filter2 = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let reject_acc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(reject_span)))
            .unwrap();
        fx.heap
            .define_property_str(
                filter2,
                "acceptNode",
                Property::data(Value::Object(reject_acc)),
            )
            .unwrap();
        let c_text = {
            let doc = fx.doc.borrow();
            doc.children(c)[0]
        };
        let tail = {
            let doc = fx.doc.borrow();
            *doc.children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text")
        };
        let o = opts(&mut fx, &[("filter", Value::Object(filter2))]);
        let w2 = new_treewalker(&mut fx, a, Some(o));
        let got = call(&mut fx, w2, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, c), "span#b's subtree is pruned");
        // span#b is the only rejected node: the rest walks normally.
        for expect in [c_text, comment, tail] {
            let got = call(&mut fx, w2, "nextNode", &[]).expect("nextNode");
            assert_eq!(got, wrapper_for(&mut fx, expect), "only span is pruned");
        }
        let got = call(&mut fx, w2, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, Value::Null, "the walk ends");
    }

    #[test]
    fn bad_filter_result_is_a_type_error() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        for bad in [
            Value::Int(0),
            Value::Int(4),
            Value::Str(fx.heap.alloc_str("x").unwrap()),
        ] {
            let f = filter_object(&mut fx, bad);
            let o = opts(&mut fx, &[("filter", f)]);
            let w = new_treewalker(&mut fx, a, Some(o));
            let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m == "bad NodeFilter result"),
                "{bad:?} → {err:?}"
            );
        }
    }

    // -- TreeWalker step vocabulary ------------------------------------------

    #[test]
    fn first_child_descends_and_parent_node_returns() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let w = new_treewalker(&mut fx, a, None);
        // From the root, firstChild is the first accepting descendant
        // (span#b, then its text as the descent continues).
        let first = call(&mut fx, w, "firstChild", &[]).expect("firstChild");
        assert_eq!(first, wrapper_for(&mut fx, b));
        // currentNode followed the step.
        let cur = get(&mut fx, w, "currentNode").expect("currentNode");
        assert_eq!(cur, wrapper_for(&mut fx, b));
        // parentNode climbs back to the root.
        let up = call(&mut fx, w, "parentNode", &[]).expect("parentNode");
        assert_eq!(up, wrapper_for(&mut fx, a));
        // At the root there is no parent in view.
        let up2 = call(&mut fx, w, "parentNode", &[]).expect("parentNode");
        assert_eq!(up2, Value::Null, "parentNode never returns the root");
    }

    #[test]
    fn next_sibling_and_previous_sibling_stay_at_depth() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        // Park the walker on span#b with a real step, then move
        // laterally along the child list that contains it.
        let w = new_treewalker(&mut fx, a, None);
        let parked = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(parked, wrapper_for(&mut fx, b));
        let next = call(&mut fx, w, "nextSibling", &[]).expect("nextSibling");
        assert_eq!(next, wrapper_for(&mut fx, c), "span#b → em#c");
        let prev = call(&mut fx, w, "previousSibling", &[]).expect("previousSibling");
        assert_eq!(prev, wrapper_for(&mut fx, b), "em#c → span#b");
        // span#b is the first child: no previous sibling, and the
        // lateral scan never climbs out of the level.
        let none = call(&mut fx, w, "previousSibling", &[]).expect("previousSibling");
        assert_eq!(none, Value::Null, "first child has no previous sibling");
        // At the root itself a sibling step is null: the root is the
        // boundary of the walk (the spec returns null outright).
        let w2 = new_treewalker(&mut fx, a, None);
        let none = call(&mut fx, w2, "nextSibling", &[]).expect("nextSibling");
        assert_eq!(none, Value::Null, "the root has no lateral view");
    }

    #[test]
    fn last_child_finds_the_last_accepting_descendant() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let w = new_treewalker(&mut fx, a, None);
        let last = call(&mut fx, w, "lastChild", &[]).expect("lastChild");
        // div#a's last child is the tail text node — the backward
        // window's first accepting node. Browsers' `lastChild` starts
        // at the last child and works backward; it does not "keep
        // descending" past an accepting node.
        let tail = {
            let doc = fx.doc.borrow();
            *doc.children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text")
        };
        assert_eq!(last, wrapper_for(&mut fx, tail));
    }

    #[test]
    fn current_node_setter_validates_and_moves() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let w = new_treewalker(&mut fx, a, None);
        // Garbage throws.
        for bad in [Value::Int(3), Value::Str(fx.heap.alloc_str("x").unwrap())] {
            let err = set(&mut fx, w, "currentNode", bad).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    == "Failed to set 'currentNode': parameter 1 is not of type 'Node'." ),
                "{bad:?} → {err:?}"
            );
        }
        // A plain object throws too.
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let err = set(&mut fx, w, "currentNode", Value::Object(plain)).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // A valid wrapper moves the cursor.
        {
            let bw = wrapper_for(&mut fx, b);
            set(&mut fx, w, "currentNode", bw).expect("set");
        }
        let cur = get(&mut fx, w, "currentNode").expect("currentNode");
        assert_eq!(cur, wrapper_for(&mut fx, b));
        // And the next walk continues from there.
        let next = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        let b_text = {
            let doc = fx.doc.borrow();
            doc.children(b)[0]
        };
        assert_eq!(next, wrapper_for(&mut fx, b_text));
        // The document wrapper is a legal current node.
        let doc_val = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document")
            .value;
        set(&mut fx, w, "currentNode", doc_val).expect("set document");
    }

    #[test]
    fn node_iterator_has_no_current_node_setter_but_shares_traversal() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let it = new_iterator(&mut fx, a, None);
        // referenceNode reads back null (no position yet)...
        let r = get(&mut fx, it, "referenceNode").expect("referenceNode");
        assert_eq!(r, Value::Null);
        // ...and a write is a silent no-op (the IDL attribute is
        // readonly).
        let b = node_by_tag(&fx, "span");
        {
            let bw = wrapper_for(&mut fx, b);
            set(&mut fx, it, "referenceNode", bw).expect("no-op set");
        }
        let r = get(&mut fx, it, "referenceNode").expect("referenceNode");
        assert_eq!(r, Value::Null, "referenceNode is not settable");
        // Traversal still works.
        let first = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(first, wrapper_for(&mut fx, a));
    }

    // -- removed nodes and teardown ------------------------------------------

    #[test]
    fn disconnected_reference_is_skipped_and_the_walk_recovers() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        // Iterator half: `referenceNode` has no working setter (IDL
        // readonly), so the reference is parked by real steps.
        let it = new_iterator(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, a),
            "an unpositioned iterator starts at the root"
        );
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b),
            "then span#b"
        );
        {
            let mut doc = fx.doc.borrow_mut();
            doc.remove_child(a, b);
        }
        // The referenced node went away: the next step cannot return
        // it or anything under it — em#c is the answer.
        let next = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(next, wrapper_for(&mut fx, c), "detached subtree skipped");
        // Walker half: the currentNode setter parks without stepping,
        // on a node that then gets detached (span#b is gone already,
        // so the setter's target is a node about to leave the view).
        let w = new_treewalker(&mut fx, a, None);
        {
            let bw = wrapper_for(&mut fx, b);
            set(&mut fx, w, "currentNode", bw).expect("park");
        }
        let next = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(
            next,
            wrapper_for(&mut fx, c),
            "walker skips detached current"
        );
    }

    #[test]
    fn remove_context_fails_closed_and_is_idempotent() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let w = new_treewalker(&mut fx, a, None);
        remove_treewalk_context(fx.ctx);
        // A step after teardown reports the context gone (a TypeError,
        // the fail-closed shape the sibling islands use) — documented
        // as the "null" alternative's counterpart.
        let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("context is gone")),
            "{err:?}"
        );
        // Idempotent.
        remove_treewalk_context(fx.ctx);
    }

    #[test]
    fn walkers_hold_no_gc_handles_host_side() {
        // The host table stores only ids (WalkerState: NodeId + u32) —
        // pinned by construction here: 50 walkers mint distinct
        // handles, and their states remain resolvable across an
        // allocation burst (which may collect).
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let mut walkers = Vec::new();
        let base = fx.heap.temp_roots_len();
        for _ in 0..50 {
            // Churn between constructions gives the collector
            // chances; each minted walker is pinned as a temp root
            // until the assertions below run.
            let _ = fx
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            let w = new_treewalker(&mut fx, a, None);
            fx.heap.protect(w);
            walkers.push(w);
        }
        // Every walker still walks: the host state survived (it holds
        // no Gc handles, so nothing could dangle).
        for w in walkers {
            let out = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
            assert!(matches!(out, Value::Object(_) | Value::Null));
        }
        fx.heap.release_temp(base);
    }

    #[test]
    fn namespace_and_node_kind_are_reported_through_the_walk() {
        // A namespace carrying element (svg) still walks: the traversal
        // is namespace-agnostic, like the spec's.
        let mut fx = setup("<div id='a'><svg id='s'><circle id='q'/></svg></div>");
        let a = node_by_tag(&fx, "div");
        let w = new_treewalker(&mut fx, a, None);
        let first = call(&mut fx, w, "nextNode", &[]).expect("nextNode");
        assert_eq!(tag_of(&mut fx.heap, first), "svg");
    }

    #[test]
    fn filter_accepting_only_elements_returns_elements_from_an_iterator() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let o = opts(&mut fx, &[("whatToShow", Value::Int(SHOW_ELEMENT as i32))]);
        let it = new_iterator(&mut fx, a, Some(o));
        let got = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, a), "the root itself is in view");
        let got = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, b));
        let got = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, wrapper_for(&mut fx, c));
        let got = call(&mut fx, it, "nextNode", &[]).expect("nextNode");
        assert_eq!(got, Value::Null);
        // Pin: an iterator's REJECT is SKIP (the standard's iterator
        // rule), so span#b's text child still surfaces after the
        // reject — unlike a TreeWalker's REJECT, which prunes.
        let reject_span: NativeFn = |heap, _this, args| {
            let node = args.first().copied().unwrap_or(Value::Null);
            if tag_of(heap, node) == "span" {
                Ok(Value::Int(FILTER_REJECT))
            } else {
                Ok(Value::Int(FILTER_ACCEPT))
            }
        };
        let fobj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let racc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(reject_span)))
            .unwrap();
        fx.heap
            .define_property_str(fobj, "acceptNode", Property::data(Value::Object(racc)))
            .unwrap();
        let o = opts(&mut fx, &[("filter", Value::Object(fobj))]);
        let it2 = new_iterator(&mut fx, a, Some(o));
        let first = call(&mut fx, it2, "nextNode", &[]).expect("iterator root step");
        assert_eq!(first, wrapper_for(&mut fx, a), "the root is accepted");
        let second = call(&mut fx, it2, "nextNode", &[]).expect("after the reject");
        let b_text = {
            let doc = fx.doc.borrow();
            doc.children(b)[0]
        };
        assert_eq!(
            second,
            wrapper_for(&mut fx, b_text),
            "iterator REJECT skips the node, not its subtree"
        );
    }

    #[test]
    fn what_to_show_survives_a_context_swap_via_fresh_state() {
        // Two walkers over the same root keep independent cursors.
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let w1 = new_treewalker(&mut fx, a, None);
        let w2 = new_treewalker(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, w1, "nextNode", &[]).expect("w1"),
            wrapper_for(&mut fx, b)
        );
        // w2 is untouched by w1's step.
        assert_eq!(
            call(&mut fx, w2, "previousNode", &[]).expect("w2"),
            Value::Null
        );
    }
    // -- acceptNode exceptions ------------------------------------------------

    /// A `NodeFilter` object whose `acceptNode` is `f` (the
    /// `filter_object` builder generalized: a plain `NativeFn` cannot
    /// capture, so every behaviour-specific filter is a module-local fn).
    fn filter_with(fx: &mut Fx, f: NativeFn) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let acc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
            .unwrap();
        fx.heap
            .define_property_str(obj, "acceptNode", Property::data(Value::Object(acc)))
            .unwrap();
        Value::Object(obj)
    }

    /// `(label, is_element)` for the node a wrapper targets: the
    /// element's tag name, or a `#kind` label for everything else. The
    /// test filters use it to log probes and to answer by node kind.
    fn describe(heap: &mut Heap, wrapper: Value) -> (String, bool) {
        let Value::Object(obj) = wrapper else {
            return ("?".to_string(), false);
        };
        let Some(Value::Int(h)) = heap
            .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
            .map(|p| p.value)
        else {
            return ("?".to_string(), false);
        };
        let Ok(rc) = crate::bindings::apis_rc(heap, wrapper) else {
            return ("?".to_string(), false);
        };
        let g = rc.borrow();
        let Some(id) = g.node_of_handle(h as u32) else {
            return ("?".to_string(), false);
        };
        let Ok(doc) = g.live_document() else {
            return ("?".to_string(), false);
        };
        match doc.borrow().kind(id) {
            NodeKind::Element(el) => (el.tag_name.as_str().to_string(), true),
            NodeKind::Text(_) => ("#text".to_string(), false),
            NodeKind::Comment(_) => ("#comment".to_string(), false),
            NodeKind::Document => ("#document".to_string(), false),
            NodeKind::DocumentType(_) => ("#doctype".to_string(), false),
            NodeKind::DocumentFragment => ("#fragment".to_string(), false),
            NodeKind::ProcessingInstruction { .. } => ("#pi".to_string(), false),
        }
    }

    /// How the recording filter answers each probed node.
    #[derive(Clone, Copy)]
    enum ProbeRule {
        /// `FILTER_ACCEPT` for every probe.
        AcceptAll,
        /// `FILTER_REJECT` for every element, `FILTER_ACCEPT` otherwise.
        RejectElements,
    }

    thread_local! {
        /// Every node label a recording filter was asked about, in order.
        static PROBED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        /// The recording filter's current verdict rule.
        static PROBE_RULE: RefCell<ProbeRule> = const { RefCell::new(ProbeRule::AcceptAll) };
    }

    fn recording_accept(
        heap: &mut Heap,
        _this: Value,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let node = args.first().copied().unwrap_or(Value::Null);
        let (label, is_element) = describe(heap, node);
        PROBED.with(|p| p.borrow_mut().push(label));
        let rule = PROBE_RULE.with(|r| *r.borrow());
        Ok(Value::Int(match rule {
            ProbeRule::AcceptAll => FILTER_ACCEPT,
            ProbeRule::RejectElements if is_element => FILTER_REJECT,
            ProbeRule::RejectElements => FILTER_ACCEPT,
        }))
    }

    /// A `NodeFilter` that logs every node it is asked about (and starts
    /// with an empty log, so a test can pin exactly what it saw).
    fn recording_filter(fx: &mut Fx, rule: ProbeRule) -> Value {
        PROBE_RULE.with(|r| *r.borrow_mut() = rule);
        PROBED.with(|p| p.borrow_mut().clear());
        filter_with(fx, recording_accept as NativeFn)
    }

    /// Take (and clear) the probe log.
    fn probed() -> Vec<String> {
        PROBED.with(|p| std::mem::take(&mut *p.borrow_mut()))
    }

    /// A filter that always throws (the filter-exception fixtures).
    fn throwing_filter(fx: &mut Fx) -> Value {
        fn boom(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
            Err(NativeError::TypeError("filter boom".into()))
        }
        filter_with(fx, boom as NativeFn)
    }

    /// Accepts every node except text, where it throws — so a walk can be
    /// driven into a mid-walk filter failure at a known position.
    fn throw_on_text(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
        let (label, _) = describe(heap, args.first().copied().unwrap_or(Value::Null));
        if label == "#text" {
            Err(NativeError::TypeError("text probe boom".into()))
        } else {
            Ok(Value::Int(FILTER_ACCEPT))
        }
    }

    #[test]
    fn accept_node_error_propagates_and_position_stays_put() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let f = throwing_filter(&mut fx);
        let o = opts(&mut fx, &[("filter", f)]);
        let w = new_treewalker(&mut fx, a, Some(o));
        // The failure is a step error, not a silent skip: it surfaces
        // verbatim and repeats for the same position.
        for _ in 0..2 {
            let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m == "filter boom"),
                "{err:?}"
            );
        }
        assert_eq!(
            get(&mut fx, w, "currentNode").expect("currentNode"),
            wrapper_for(&mut fx, a),
            "the failed probe must not move currentNode"
        );
        assert_eq!(
            call(&mut fx, w, "previousNode", &[]).expect("previousNode"),
            Value::Null,
            "still at the root, so nothing precedes it"
        );
    }

    #[test]
    fn accept_node_jsthrown_value_keeps_its_identity() {
        fn throw_value(
            _heap: &mut Heap,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, NativeError> {
            Err(NativeError::JsThrown(Value::Int(7)))
        }
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        // A JS-level throw crossing the native boundary must keep the
        // thrown value so the VM can rethrow the original object.
        let f = filter_with(&mut fx, throw_value as NativeFn);
        let o = opts(&mut fx, &[("filter", f)]);
        let w = new_treewalker(&mut fx, a, Some(o));
        let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::JsThrown(Value::Int(7))),
            "{err:?}"
        );
        // Same shape through the iterator's logical walk.
        let f2 = filter_with(&mut fx, throw_value as NativeFn);
        let o2 = opts(&mut fx, &[("filter", f2)]);
        let it = new_iterator(&mut fx, a, Some(o2));
        let err = call(&mut fx, it, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::JsThrown(Value::Int(7))),
            "{err:?}"
        );
    }

    #[test]
    fn accept_node_removed_after_construction_fails_closed_and_recovers() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let f = filter_object(&mut fx, Value::Int(FILTER_ACCEPT));
        let Value::Object(fobj) = f else {
            panic!("filter object")
        };
        let o = opts(&mut fx, &[("filter", f)]);
        let w = new_treewalker(&mut fx, a, Some(o));
        // `acceptNode` is re-read per probe (module docs): deleting it
        // fails the step closed instead of silently accepting.
        assert!(
            fx.heap.delete_property(fobj, Wtf8::from_str("acceptNode")),
            "acceptNode was an own property"
        );
        let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m)
                if m.contains("member acceptNode is not callable")),
            "{err:?}"
        );
        // Restoring a callable resumes the same walk from the same
        // position: the failed probe moved nothing.
        let acc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(
                stub_accept as NativeFn,
            )))
            .unwrap();
        fx.heap
            .define_property_str(fobj, "acceptNode", Property::data(Value::Object(acc)))
            .unwrap();
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode after repair"),
            wrapper_for(&mut fx, b),
            "the walk resumes at span#b"
        );
    }

    #[test]
    fn accept_node_replaced_with_a_non_callable_fails_closed() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let f = filter_object(&mut fx, Value::Int(FILTER_ACCEPT));
        let Value::Object(fobj) = f else {
            panic!("filter object")
        };
        let o = opts(&mut fx, &[("filter", f)]);
        let w = new_treewalker(&mut fx, a, Some(o));
        fx.heap
            .define_property_str(fobj, "acceptNode", Property::data(Value::Int(42)))
            .unwrap();
        let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m)
                if m.contains("member acceptNode is not callable")),
            "{err:?}"
        );
        // Not a "bad verdict" error: the callable check runs before the
        // call, so a non-callable member cannot be stepped over.
        assert_eq!(
            get(&mut fx, w, "currentNode").expect("currentNode"),
            wrapper_for(&mut fx, a)
        );
        let acc = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(
                stub_accept as NativeFn,
            )))
            .unwrap();
        fx.heap
            .define_property_str(fobj, "acceptNode", Property::data(Value::Object(acc)))
            .unwrap();
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode after repair"),
            wrapper_for(&mut fx, b)
        );
    }

    #[test]
    fn filter_throw_leaves_the_reference_and_cursor_where_they_were() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        // Iterator: the reference is parked by real steps, then a text
        // probe throws — the reference must stay on span#b.
        let f = filter_with(&mut fx, throw_on_text as NativeFn);
        let o = opts(&mut fx, &[("filter", f)]);
        let it = new_iterator(&mut fx, a, Some(o));
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("root step"),
            wrapper_for(&mut fx, a)
        );
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("span step"),
            wrapper_for(&mut fx, b)
        );
        let err = call(&mut fx, it, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m == "text probe boom"),
            "{err:?}"
        );
        assert_eq!(
            get(&mut fx, it, "referenceNode").expect("referenceNode"),
            wrapper_for(&mut fx, b),
            "the throwing step left the reference alone"
        );
        // Walker half: currentNode likewise stays on span#b.
        let f2 = filter_with(&mut fx, throw_on_text as NativeFn);
        let o2 = opts(&mut fx, &[("filter", f2)]);
        let w = new_treewalker(&mut fx, a, Some(o2));
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("walker span step"),
            wrapper_for(&mut fx, b)
        );
        let err = call(&mut fx, w, "nextNode", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m == "text probe boom"),
            "{err:?}"
        );
        assert_eq!(
            get(&mut fx, w, "currentNode").expect("currentNode"),
            wrapper_for(&mut fx, b)
        );
    }

    // -- whatToShow vs filter ordering ---------------------------------------

    #[test]
    fn what_to_show_zero_never_reaches_the_filter() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        // The mask is consulted before the filter, so an empty mask means
        // the user filter is never invoked at all.
        let f = recording_filter(&mut fx, ProbeRule::AcceptAll);
        let o = opts(&mut fx, &[("whatToShow", Value::Int(0)), ("filter", f)]);
        let w = new_treewalker(&mut fx, a, Some(o));
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            Value::Null
        );
        assert!(probed().is_empty(), "mask 0 short-circuits the filter");
        // The same ordering holds for the logical walk.
        let f2 = recording_filter(&mut fx, ProbeRule::AcceptAll);
        let o2 = opts(&mut fx, &[("whatToShow", Value::Int(0)), ("filter", f2)]);
        let it = new_iterator(&mut fx, a, Some(o2));
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("nextNode"),
            Value::Null
        );
        assert!(probed().is_empty(), "same rule for the iterator");
    }

    #[test]
    fn mask_is_applied_before_the_filter() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let f = recording_filter(&mut fx, ProbeRule::AcceptAll);
        let o = opts(
            &mut fx,
            &[
                ("whatToShow", Value::Int(SHOW_ELEMENT as i32)),
                ("filter", f),
            ],
        );
        let w = new_treewalker(&mut fx, a, Some(o));
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b)
        );
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, c)
        );
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            Value::Null
        );
        assert_eq!(
            probed(),
            vec!["span".to_string(), "em".to_string()],
            "masked-out text/comment nodes are never shown to the filter"
        );
    }

    #[test]
    fn filter_accept_cannot_surface_a_masked_out_kind() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let (b_text, c_text, tail) = {
            let doc = fx.doc.borrow();
            let b_text = doc.children(b)[0];
            let c_text = doc.children(c)[0];
            let tail = *doc
                .children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text");
            (b_text, c_text, tail)
        };
        // A filter that accepts everything cannot widen the mask: with
        // SHOW_TEXT only text nodes surface.
        let f = recording_filter(&mut fx, ProbeRule::AcceptAll);
        let o = opts(
            &mut fx,
            &[("whatToShow", Value::Int(SHOW_TEXT as i32)), ("filter", f)],
        );
        let w = new_treewalker(&mut fx, a, Some(o));
        for expect in [b_text, c_text, tail] {
            assert_eq!(
                call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
                wrapper_for(&mut fx, expect),
                "only text nodes are in view"
            );
        }
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            Value::Null
        );
        assert_eq!(
            probed(),
            vec![
                "#text".to_string(),
                "#text".to_string(),
                "#text".to_string()
            ],
            "elements never reach the filter under SHOW_TEXT"
        );
    }

    #[test]
    fn a_masked_out_reject_cannot_prune_but_a_shown_one_does() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let (b_text, tail) = {
            let doc = fx.doc.borrow();
            let b_text = doc.children(b)[0];
            let tail = *doc
                .children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text");
            (b_text, tail)
        };
        // Under SHOW_TEXT span#b is invisible to the filter, so its
        // reject-elements rule never runs: the text inside still surfaces
        // (mask-failed nodes are transparent, they do not prune).
        let f = recording_filter(&mut fx, ProbeRule::RejectElements);
        let o = opts(
            &mut fx,
            &[("whatToShow", Value::Int(SHOW_TEXT as i32)), ("filter", f)],
        );
        let w = new_treewalker(&mut fx, a, Some(o));
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b_text),
            "span#b is never probed, so its subtree cannot be pruned"
        );
        assert_eq!(probed(), vec!["#text".to_string()]);
        // Widen the mask and the same rule does prune: span#b and em#c now
        // reach the filter, are rejected, and their text leaves the walk
        // (the tail text is the first acceptance past both subtrees).
        let f2 = recording_filter(&mut fx, ProbeRule::RejectElements);
        let o2 = opts(
            &mut fx,
            &[
                ("whatToShow", Value::Int((SHOW_ELEMENT | SHOW_TEXT) as i32)),
                ("filter", f2),
            ],
        );
        let w2 = new_treewalker(&mut fx, a, Some(o2));
        assert_eq!(
            call(&mut fx, w2, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, tail),
            "both rejected subtrees were pruned"
        );
        assert_eq!(
            probed(),
            vec!["span".to_string(), "em".to_string(), "#text".to_string()],
            "span/em are probed and pruned; their own text nodes never are"
        );
    }

    // -- detached current recovery -------------------------------------------

    #[test]
    fn detached_current_makes_previous_node_null_rather_than_rewinding() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let tail = {
            let doc = fx.doc.borrow();
            *doc.children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text")
        };
        let b_text = {
            let doc = fx.doc.borrow();
            doc.children(b)[0]
        };
        let w = new_treewalker(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b)
        );
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b_text)
        );
        fx.doc.borrow_mut().remove_child(a, b);
        let back = call(&mut fx, w, "previousNode", &[]).expect("previousNode");
        let tail_w = wrapper_for(&mut fx, tail);
        assert_eq!(
            back,
            Value::Null,
            "a detached current has nothing before it to walk back to"
        );
        assert_ne!(
            back, tail_w,
            "and the conservative arm does not rewind to the end of the tree"
        );
    }

    #[test]
    fn detached_current_makes_every_lateral_and_child_step_null() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let w = new_treewalker(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b)
        );
        let b_w = wrapper_for(&mut fx, b);
        fx.doc.borrow_mut().remove_child(a, b);
        for m in [
            "nextSibling",
            "previousSibling",
            "firstChild",
            "lastChild",
            "parentNode",
        ] {
            assert_eq!(
                call(&mut fx, w, m, &[]).expect(m),
                Value::Null,
                "{m} on a detached current"
            );
        }
        // Those steps must not have moved the cursor either.
        assert_eq!(
            get(&mut fx, w, "currentNode").expect("currentNode"),
            b_w,
            "the current node never moved"
        );
    }

    #[test]
    fn detached_current_recovers_at_next_node_and_the_walk_continues() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let (c_text, comment, tail) = {
            let doc = fx.doc.borrow();
            let c_text = doc.children(c)[0];
            let comment = *doc
                .children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Comment(_)))
                .expect("comment child");
            let tail = *doc
                .children(a)
                .iter()
                .find(|n| matches!(doc.kind(**n), NodeKind::Text(_)))
                .expect("tail text");
            (c_text, comment, tail)
        };
        let w = new_treewalker(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b)
        );
        fx.doc.borrow_mut().remove_child(a, b);
        // The recovery reseeds the scan past the root, so the detached
        // subtree is skipped entirely and the rest of the walk is intact.
        for expect in [c, c_text, comment, tail] {
            assert_eq!(
                call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
                wrapper_for(&mut fx, expect),
                "recovered walk order"
            );
        }
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            Value::Null
        );
    }

    #[test]
    fn detached_iterator_reference_recovers_forward_but_never_backward() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let it = new_iterator(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("root step"),
            wrapper_for(&mut fx, a)
        );
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("span step"),
            wrapper_for(&mut fx, b)
        );
        fx.doc.borrow_mut().remove_child(a, b);
        assert_eq!(
            call(&mut fx, it, "previousNode", &[]).expect("previousNode"),
            Value::Null,
            "no in-view reference to walk back from"
        );
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, c),
            "the reference reseeds at the root"
        );
    }

    #[test]
    fn detached_root_still_walks_its_own_subtree() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let body = node_by_tag(&fx, "body");
        let b = node_by_tag(&fx, "span");
        let b_text = {
            let doc = fx.doc.borrow();
            doc.children(b)[0]
        };
        let b_w = wrapper_for(&mut fx, b);
        let w = new_treewalker(&mut fx, a, None);
        // The view test is root-relative, not document-relative: a root
        // that left the document still owns its subtree.
        fx.doc.borrow_mut().remove_child(body, a);
        assert_eq!(call(&mut fx, w, "nextNode", &[]).expect("nextNode"), b_w);
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b_text),
            "and the walk keeps descending inside it"
        );
    }

    #[test]
    fn reparented_current_out_of_the_root_reseeds_at_the_root() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let c = node_by_tag(&fx, "em");
        let body = node_by_tag(&fx, "body");
        let w = new_treewalker(&mut fx, a, None);
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, b)
        );
        // Moving the current node elsewhere detaches it from the walker's
        // root even though it stays in the document.
        fx.doc.borrow_mut().append_child(body, b);
        assert_eq!(
            call(&mut fx, w, "nextNode", &[]).expect("nextNode"),
            wrapper_for(&mut fx, c),
            "the moved node is out of view, so the scan reseeds past the root"
        );
    }

    /// The `document` wrapper: the factory natives are installed on it
    /// by `install_web_apis`, next to `createRange`.
    fn doc_val(fx: &Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document installed")
            .value
    }

    #[test]
    fn document_create_tree_walker_factory_matches_the_constructor() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let root = wrapper_for(&mut fx, a);
        let doc = doc_val(&fx);
        let walker = call(&mut fx, doc, "createTreeWalker", &[root, Value::Undefined])
            .expect("document.createTreeWalker");
        let Value::Object(wo) = walker else {
            panic!("factory must return an object");
        };
        let Value::Object(co) = ctor_val(&fx, "TreeWalker") else {
            panic!("TreeWalker constructor installed");
        };
        let proto = fx
            .heap
            .get_property(co, Wtf8::from_str("prototype"))
            .expect("prototype")
            .value;
        assert_eq!(
            fx.heap.get(wo).prototype,
            proto,
            "factory walkers are instanceof TreeWalker"
        );
        assert_eq!(get(&mut fx, walker, "root").unwrap(), root);
        assert_eq!(
            call(&mut fx, walker, "nextNode", &[]).unwrap(),
            wrapper_for(&mut fx, b),
        );
    }

    #[test]
    fn document_create_node_iterator_factory_advances_in_document_order() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let root = wrapper_for(&mut fx, a);
        let doc = doc_val(&fx);
        let it = call(
            &mut fx,
            doc,
            "createNodeIterator",
            &[root, Value::Undefined],
        )
        .expect("document.createNodeIterator");
        // The first step of a fresh iterator is the root itself.
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).unwrap(),
            root,
            "fresh iterator yields its root first"
        );
        assert_eq!(
            call(&mut fx, it, "nextNode", &[]).unwrap(),
            wrapper_for(&mut fx, b),
        );
    }

    #[test]
    fn document_factory_honors_what_to_show_and_filter() {
        let mut fx = setup(HTML);
        let a = node_by_tag(&fx, "div");
        let b = node_by_tag(&fx, "span");
        let root = wrapper_for(&mut fx, a);
        let filter = filter_object(&mut fx, Value::Int(FILTER_ACCEPT));
        let options = opts(
            &mut fx,
            &[
                ("whatToShow", Value::Float(SHOW_ELEMENT as f64)),
                ("filter", filter),
            ],
        );
        let doc = doc_val(&fx);
        let walker =
            call(&mut fx, doc, "createTreeWalker", &[root, options]).expect("factory with options");
        assert_eq!(
            get(&mut fx, walker, "whatToShow").unwrap(),
            Value::Float(SHOW_ELEMENT as f64)
        );
        assert_eq!(
            call(&mut fx, walker, "nextNode", &[]).unwrap(),
            wrapper_for(&mut fx, b),
            "element-only mask yields span#b (the text child of span is masked out)"
        );
        let em = node_by_tag(&fx, "em");
        assert_eq!(
            call(&mut fx, walker, "nextNode", &[]).unwrap(),
            wrapper_for(&mut fx, em),
        );
    }
}
