//! MutationObserver bookkeeping: the record model, per-observer bounded
//! record queues, the observer registry, and the passive notification hooks
//! the DOM mutation paths will call.
//!
//! wiring: this module is bookkeeping only. The DOM mutation paths do *not*
//! call the `notify_*` hooks yet, and no JS native exists yet. A later
//! change adds `mod mutation_observer;` to `lib.rs`, splices
//! [`ObserverRegistry::notify_child_list`] into `Document::append_child` /
//! `insert_before` / `remove`, [`ObserverRegistry::notify_attributes`] into
//! `Document::set_attribute` / `remove_attribute`, and
//! [`ObserverRegistry::notify_character_data`] into the text/comment data
//! setters, plus a `bowser_js` native that mints [`ObserverId`]s and calls
//! [`ObserverRegistry::observe`] / [`ObserverRegistry::disconnect`] /
//! [`ObserverRegistry::take_records`].
//!
//! Records reference nodes by [`NodeId`] and are otherwise self-contained
//! (owned `String`s, owned `Vec<NodeId>`s): a record survives any later
//! tree mutation, which is what the spec's "queue a mutation record" step
//! requires.
//!
//! No `unsafe` is used here (the crate is `#![forbid(unsafe_code)]`).

use std::collections::{HashMap, VecDeque};

use crate::NodeId;

// ---------------------------------------------------------------------------
// Record model
// ---------------------------------------------------------------------------

/// The kind of mutation a [`MutationRecord`] describes.
///
/// The JS layer serializes these to the spec's `MutationRecord.type`
/// strings (`"attributes"`, `"characterData"`, `"childList"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MutationType {
    /// An attribute was added, changed, or removed on an element.
    Attributes,
    /// A `CharacterData` node's data was replaced.
    CharacterData,
    /// Child nodes were added and/or removed.
    ChildList,
}

impl MutationType {
    /// The spec's `MutationRecord.type` string for this kind.
    pub fn as_str(self) -> &'static str {
        match self {
            MutationType::Attributes => "attributes",
            MutationType::CharacterData => "characterData",
            MutationType::ChildList => "childList",
        }
    }
}

/// One observed mutation, mirroring the DOM `MutationRecord` interface.
#[derive(Clone, Debug, PartialEq)]
pub struct MutationRecord {
    /// Which kind of mutation occurred.
    pub kind: MutationType,
    /// The mutated node. For an observer with `subtree` set this is the
    /// node that actually changed, not the observed root (matching the
    /// spec: "target is the node on which the mutation occurred").
    pub target: NodeId,
    /// Attribute name for [`MutationType::Attributes`]; `None` otherwise.
    pub attribute_name: Option<String>,
    /// The value *before* the mutation, when the observer asked for it
    /// (`attribute_old_value` / `character_data_old_value`). `None`
    /// otherwise, and `None` for `ChildList` always.
    pub old_value: Option<String>,
    /// Nodes added by a `ChildList` mutation, in document order. Empty for
    /// other kinds.
    pub added: Vec<NodeId>,
    /// Nodes removed by a `ChildList` mutation, in document order. Empty
    /// for other kinds.
    pub removed: Vec<NodeId>,
    /// The node preceding the added/removed nodes at the mutation site, as
    /// it was *before* the mutation.
    pub previous_sibling: Option<NodeId>,
    /// The node following the added/removed nodes at the mutation site, as
    /// it was *after* the mutation.
    pub next_sibling: Option<NodeId>,
}

// ---------------------------------------------------------------------------
// Observer options
// ---------------------------------------------------------------------------

/// One `observe()` call's options, already resolved from the JS dictionary.
///
/// `attribute_filter` holds the `attributeFilter` array verbatim: the spec
/// matches attribute names against it case-sensitively as given (the HTML
/// binding lowercases them before this point), and an empty list means
/// "every attribute".
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObserveOptions {
    /// Observe child-list mutations on the root.
    pub child_list: bool,
    /// Observe attribute mutations on the root.
    pub attributes: bool,
    /// Observe `CharacterData` mutations on the root.
    pub character_data: bool,
    /// Also observe the root's descendants.
    pub subtree: bool,
    /// Include the previous attribute value in records.
    pub attribute_old_value: bool,
    /// Include the previous character data in records.
    pub character_data_old_value: bool,
    /// If non-empty, only these attribute names are recorded.
    pub attribute_filter: Vec<String>,
}

/// Returned by [`ObserveOptions::validate`] /
/// [`ObserverRegistry::observe`] when none of `child_list`, `attributes`,
/// or `character_data` is set. The JS layer turns this into a `TypeError`
/// (the spec throws it from `observe()` before any registration happens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidOptions;

impl std::fmt::Display for InvalidOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("At least one of childList, attributes, or characterData must be true")
    }
}

impl std::error::Error for InvalidOptions {}

impl ObserveOptions {
    /// The spec's validation step: at least one of `childList`,
    /// `attributes`, `characterData` must be true.
    pub fn validate(&self) -> Result<(), InvalidOptions> {
        if self.child_list || self.attributes || self.character_data {
            Ok(())
        } else {
            Err(InvalidOptions)
        }
    }
}

// ---------------------------------------------------------------------------
// Observer identity and the bounded queue
// ---------------------------------------------------------------------------

/// Opaque handle for one JS `MutationObserver` instance. The JS layer
/// mints these (a counter on the JS side is enough); the registry treats
/// them as pure keys and never dereferences them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObserverId(pub u32);

/// Records kept per observer before the oldest are dropped (2^16).
///
/// The spec lets a UA discard records under memory pressure (its own
/// "queue a mutation record" step is allowed to fail and drop the whole
/// queue). Dropping *oldest* is a deliberate divergence: a page that
/// mutates in a loop without ever flushing keeps the newest records
/// (usually the ones its callback cares about) instead of losing
/// everything, and the queue stays bounded either way.
pub const MAX_QUEUED_RECORDS: usize = 1 << 16;

/// A single observer's pending records, oldest first, bounded by
/// [`MAX_QUEUED_RECORDS`].
#[derive(Clone, Debug)]
struct RecordQueue {
    records: VecDeque<MutationRecord>,
}

impl RecordQueue {
    fn new() -> Self {
        RecordQueue {
            records: VecDeque::new(),
        }
    }

    /// Append a record, evicting the oldest when at capacity.
    fn push(&mut self, record: MutationRecord) {
        if self.records.len() >= MAX_QUEUED_RECORDS {
            self.records.pop_front();
        }
        self.records.push_back(record);
    }

    /// Drain every record, leaving the queue empty.
    fn take_all(&mut self) -> Vec<MutationRecord> {
        self.records.drain(..).collect()
    }

    fn len(&self) -> usize {
        self.records.len()
    }
}

/// One `observe(root, options)` registration belonging to an observer.
#[derive(Clone, Debug)]
struct Registration {
    root: NodeId,
    options: ObserveOptions,
}

/// Which mutation kind a notification is about, used to select the
/// observers whose options match. Carries the attribute name so the
/// `attributeFilter` check happens in one place.
enum Notify<'a> {
    ChildList,
    Attributes(&'a str),
    CharacterData,
}

// ---------------------------------------------------------------------------
// Observer registry
// ---------------------------------------------------------------------------

/// Every registered `MutationObserver` and its pending records.
///
/// Single-threaded, like the rest of `bowser_dom`: this lives on whatever
/// per-realm context the JS layer owns, not behind a lock.
///
/// Lifecycle (all driven by the JS native):
/// 1. `new MutationObserver(cb)` → [`ObserverRegistry::register_observer`].
/// 2. `observe(root, opts)` → [`ObserverRegistry::observe`] (validates).
/// 3. `disconnect()` → [`ObserverRegistry::disconnect`].
/// 4. `takeRecords()` / callback flush → [`ObserverRegistry::take_records`].
/// 5. DOM mutation paths → `notify_*` (see the module docs: not wired yet).
///
/// Transient registrations (the spec's step during subtree removal, which
/// keeps recording mutations inside a detached subtree until the
/// notification microtask runs) are not modelled here. v1 records
/// mutations as they happen; the JS layer schedules the flush.
#[derive(Clone, Debug, Default)]
pub struct ObserverRegistry {
    /// Pending records per observer. An observer exists here from
    /// registration until [`ObserverRegistry::unregister_observer`], even
    /// with no registrations (spec: `takeRecords` on a disconnected
    /// observer returns an empty list, not an error).
    queues: HashMap<ObserverId, RecordQueue>,
    /// Active `observe()` registrations per observer.
    registrations: HashMap<ObserverId, Vec<Registration>>,
    /// Next id handed out by [`ObserverRegistry::register_observer`].
    next_id: u32,
}

impl ObserverRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a fresh observer slot and return its id.
    pub fn register_observer(&mut self) -> ObserverId {
        let id = ObserverId(self.next_id);
        self.next_id += 1;
        self.queues.insert(id, RecordQueue::new());
        self.registrations.insert(id, Vec::new());
        id
    }

    /// Create a slot for an id the JS layer minted itself. Idempotent: an
    /// existing id keeps its queue and registrations.
    pub fn register_with_id(&mut self, id: ObserverId) {
        self.queues.entry(id).or_insert_with(RecordQueue::new);
        self.registrations.entry(id).or_default();
    }

    /// Drop an observer entirely (JS object collected, or realm torn
    /// down). Pending records and registrations go with it. Unknown ids
    /// are ignored.
    pub fn unregister_observer(&mut self, id: ObserverId) {
        self.queues.remove(&id);
        self.registrations.remove(&id);
    }

    /// `observe(root, options)`. Returns [`InvalidOptions`] when the
    /// options select no mutation kind; the JS layer maps that to a
    /// `TypeError`. Observing an unknown id is a no-op that still reports
    /// `Ok`, mirroring a fail-closed DOM: the JS layer always registers
    /// first.
    pub fn observe(
        &mut self,
        observer: ObserverId,
        root: NodeId,
        options: ObserveOptions,
    ) -> Result<(), InvalidOptions> {
        options.validate()?;
        if let Some(regs) = self.registrations.get_mut(&observer) {
            regs.push(Registration { root, options });
        }
        Ok(())
    }

    /// `disconnect()`: drop every registration and every pending record.
    pub fn disconnect(&mut self, observer: ObserverId) {
        if let Some(regs) = self.registrations.get_mut(&observer) {
            regs.clear();
        }
        if let Some(queue) = self.queues.get_mut(&observer) {
            queue.take_all();
        }
    }

    /// `takeRecords()`: hand back the pending records and empty the queue.
    /// An unknown observer yields an empty `Vec`.
    pub fn take_records(&mut self, observer: ObserverId) -> Vec<MutationRecord> {
        self.queues
            .get_mut(&observer)
            .map(RecordQueue::take_all)
            .unwrap_or_default()
    }

    /// Drop every pending record without returning them, keeping the
    /// registrations. Used when the JS layer discards a callback's
    /// records (e.g. the observer's callback was replaced and the queue
    /// flushed) without disconnecting.
    pub fn clear_records(&mut self, observer: ObserverId) {
        if let Some(queue) = self.queues.get_mut(&observer) {
            queue.take_all();
        }
    }

    /// Whether `observer` has records waiting.
    pub fn has_pending(&self, observer: ObserverId) -> bool {
        self.queues.get(&observer).is_some_and(|q| q.len() > 0)
    }

    /// Number of pending records for `observer` (0 when unknown).
    pub fn pending_len(&self, observer: ObserverId) -> usize {
        self.queues.get(&observer).map_or(0, RecordQueue::len)
    }

    /// Whether `observer` has any active `observe()` registration.
    pub fn is_observing(&self, observer: ObserverId) -> bool {
        self.registrations
            .get(&observer)
            .is_some_and(|regs| !regs.is_empty())
    }

    /// How many observers the registry holds (registered, observing or
    /// not).
    pub fn len(&self) -> usize {
        self.queues.len()
    }

    /// Whether the registry holds no observers.
    pub fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    /// Observers whose registrations match `node` for `notify`, paired with
    /// whether they asked for the old value.
    ///
    /// A registration matches when its root *is* `node`, or when it has
    /// `subtree` set and its root is an ancestor of `node`. The
    /// kind-specific gates (`child_list` / `attributes` +
    /// `attribute_filter` / `character_data`) are applied here so every
    /// notification path filters identically.
    ///
    /// Allocation note: the returned `Vec` is empty (and allocation-free)
    /// when nothing matches, which is the overwhelmingly common case on a
    /// page with no observers.
    fn matching(
        &self,
        node: NodeId,
        notify: &Notify<'_>,
        is_descendant: &dyn Fn(NodeId, NodeId) -> bool,
    ) -> Vec<(ObserverId, bool)> {
        let mut out = Vec::new();
        for (id, regs) in &self.registrations {
            for reg in regs {
                let in_scope =
                    reg.root == node || (reg.options.subtree && is_descendant(reg.root, node));
                if !in_scope {
                    continue;
                }
                let (enabled, wants_old) = match notify {
                    Notify::ChildList => (reg.options.child_list, false),
                    Notify::Attributes(name) => {
                        let wanted = reg.options.attribute_filter.is_empty()
                            || reg.options.attribute_filter.iter().any(|f| f == *name);
                        (
                            reg.options.attributes && wanted,
                            reg.options.attribute_old_value,
                        )
                    }
                    Notify::CharacterData => (
                        reg.options.character_data,
                        reg.options.character_data_old_value,
                    ),
                };
                if enabled {
                    out.push((*id, wants_old));
                }
            }
        }
        out
    }

    /// Queue `record` for `observer`. No-op for an unknown id.
    fn push(&mut self, observer: ObserverId, record: MutationRecord) {
        if let Some(queue) = self.queues.get_mut(&observer) {
            queue.push(record);
        }
    }

    // -----------------------------------------------------------------------
    // Notification hooks (called by the DOM mutation paths; not wired yet)
    // -----------------------------------------------------------------------

    /// Queue a `childList` record for every matching observer.
    ///
    /// `target` is the parent whose children changed. `added` and `removed`
    /// are the affected nodes in document order; at least one of them is
    /// non-empty. `previous_sibling` / `next_sibling` are the anchors at
    /// the mutation site (`previous_sibling` from before the mutation,
    /// `next_sibling` from after it), per the spec's record fields.
    ///
    /// Returns how many observers queued the record.
    pub fn notify_child_list(
        &mut self,
        target: NodeId,
        added: Vec<NodeId>,
        removed: Vec<NodeId>,
        previous_sibling: Option<NodeId>,
        next_sibling: Option<NodeId>,
        is_descendant: impl Fn(NodeId, NodeId) -> bool,
    ) -> usize {
        let matched = self.matching(target, &Notify::ChildList, &is_descendant);
        for (id, _) in &matched {
            self.push(
                *id,
                MutationRecord {
                    kind: MutationType::ChildList,
                    target,
                    attribute_name: None,
                    old_value: None,
                    added: added.clone(),
                    removed: removed.clone(),
                    previous_sibling,
                    next_sibling,
                },
            );
        }
        matched.len()
    }

    /// Queue an `attributes` record for every matching observer.
    ///
    /// `name` is the attribute name as stored (ASCII-lowercased for HTML
    /// elements); `old_value` is the previous value, or `None` when the
    /// caller cannot supply it (a freshly added attribute) — observers that
    /// set `attribute_old_value` get `None` in that case, which is what the
    /// spec's "old value" step produces for an absent attribute.
    ///
    /// Returns how many observers queued the record.
    pub fn notify_attributes(
        &mut self,
        target: NodeId,
        name: &str,
        old_value: Option<&str>,
        is_descendant: impl Fn(NodeId, NodeId) -> bool,
    ) -> usize {
        let matched = self.matching(target, &Notify::Attributes(name), &is_descendant);
        for (id, wants_old) in &matched {
            self.push(
                *id,
                MutationRecord {
                    kind: MutationType::Attributes,
                    target,
                    attribute_name: Some(name.to_string()),
                    old_value: if *wants_old {
                        old_value.map(str::to_string)
                    } else {
                        None
                    },
                    added: Vec::new(),
                    removed: Vec::new(),
                    previous_sibling: None,
                    next_sibling: None,
                },
            );
        }
        matched.len()
    }

    /// Queue a `characterData` record for every matching observer.
    ///
    /// `old_value` is the data before the replacement, or `None` when the
    /// caller cannot supply it.
    ///
    /// Returns how many observers queued the record.
    pub fn notify_character_data(
        &mut self,
        target: NodeId,
        old_value: Option<&str>,
        is_descendant: impl Fn(NodeId, NodeId) -> bool,
    ) -> usize {
        let matched = self.matching(target, &Notify::CharacterData, &is_descendant);
        for (id, wants_old) in &matched {
            self.push(
                *id,
                MutationRecord {
                    kind: MutationType::CharacterData,
                    target,
                    attribute_name: None,
                    old_value: if *wants_old {
                        old_value.map(str::to_string)
                    } else {
                        None
                    },
                    added: Vec::new(),
                    removed: Vec::new(),
                    previous_sibling: None,
                    next_sibling: None,
                },
            );
        }
        matched.len()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;

    /// A fresh document with `<div id=parent><span id=child>text</span></div>`
    /// under the document node. Returns `(doc, parent, child, text)`.
    fn fixture() -> (Document, NodeId, NodeId, NodeId) {
        let mut doc = Document::new();
        let root = doc.root();
        let parent = doc.create_element("div");
        doc.append_child(root, parent);
        let child = doc.create_element("span");
        doc.append_child(parent, child);
        let text = doc.create_text_node("hello");
        doc.append_child(child, text);
        (doc, parent, child, text)
    }

    /// The ancestor check the real DOM paths will pass in
    /// (`Document::ancestors`), as a closure for the notify hooks.
    fn ancestors(doc: &Document) -> impl Fn(NodeId, NodeId) -> bool + '_ {
        |root, node| root == node || doc.ancestors(node).contains(&root)
    }

    // -- options validation -------------------------------------------------

    #[test]
    fn invalid_options_are_rejected() {
        let none = ObserveOptions::default();
        assert_eq!(none.validate(), Err(InvalidOptions));

        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        let doc = Document::new();
        assert_eq!(
            reg.observe(id, doc.root(), ObserveOptions::default()),
            Err(InvalidOptions)
        );
        assert!(!reg.is_observing(id));
        assert!(!reg.has_pending(id));
    }

    #[test]
    fn any_single_kind_flag_is_valid() {
        for opts in [
            ObserveOptions {
                child_list: true,
                ..Default::default()
            },
            ObserveOptions {
                attributes: true,
                ..Default::default()
            },
            ObserveOptions {
                character_data: true,
                ..Default::default()
            },
        ] {
            assert_eq!(opts.validate(), Ok(()));
        }
    }

    // -- attributes ---------------------------------------------------------

    #[test]
    fn attribute_record_carries_old_value() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                attribute_old_value: true,
                ..Default::default()
            },
        )
        .unwrap();

        let n = reg.notify_attributes(parent, "class", Some("old-value"), ancestors(&doc));
        assert_eq!(n, 1);

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].kind, MutationType::Attributes);
        assert_eq!(records[0].kind.as_str(), "attributes");
        assert_eq!(records[0].target, parent);
        assert_eq!(records[0].attribute_name.as_deref(), Some("class"));
        assert_eq!(records[0].old_value.as_deref(), Some("old-value"));
        assert!(records[0].added.is_empty());
        assert!(records[0].removed.is_empty());
        assert_eq!(records[0].previous_sibling, None);
        assert_eq!(records[0].next_sibling, None);
    }

    #[test]
    fn attribute_old_value_not_requested_is_omitted() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                attribute_old_value: false,
                ..Default::default()
            },
        )
        .unwrap();

        reg.notify_attributes(parent, "class", Some("old-value"), ancestors(&doc));

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].old_value, None);
    }

    #[test]
    fn attribute_filter_hit_and_miss() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                attribute_filter: vec!["id".to_string(), "class".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        // Hit: filtered-in name.
        assert_eq!(
            reg.notify_attributes(parent, "class", None, ancestors(&doc)),
            1
        );
        // Miss: filtered-out name.
        assert_eq!(
            reg.notify_attributes(parent, "style", None, ancestors(&doc)),
            0
        );

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].attribute_name.as_deref(), Some("class"));
    }

    #[test]
    fn attributes_flag_off_records_nothing() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        // Observes childList only.
        reg.observe(
            id,
            parent,
            ObserveOptions {
                child_list: true,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            reg.notify_attributes(parent, "class", Some("x"), ancestors(&doc)),
            0
        );
        assert!(!reg.has_pending(id));
    }

    // -- childList ----------------------------------------------------------

    #[test]
    fn child_list_added_records_sibling_anchors() {
        let (mut doc, parent, child, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                child_list: true,
                ..Default::default()
            },
        )
        .unwrap();

        let new_child = doc.create_element("b");
        // Insert `new_child` before `child`: nothing precedes `child`, so
        // previous_sibling is None and next_sibling is `child`.
        let n = reg.notify_child_list(
            parent,
            vec![new_child],
            Vec::new(),
            None,
            Some(child),
            ancestors(&doc),
        );
        assert_eq!(n, 1);

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].kind, MutationType::ChildList);
        assert_eq!(records[0].kind.as_str(), "childList");
        assert_eq!(records[0].target, parent);
        assert_eq!(records[0].added, vec![new_child]);
        assert!(records[0].removed.is_empty());
        assert_eq!(records[0].previous_sibling, None);
        assert_eq!(records[0].next_sibling, Some(child));
        assert_eq!(records[0].attribute_name, None);
        assert_eq!(records[0].old_value, None);
    }

    #[test]
    fn child_list_removed_records_sibling_anchors() {
        let (doc, parent, child, text) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                child_list: true,
                ..Default::default()
            },
        )
        .unwrap();

        // Remove `child` from `parent`: no previous sibling, no next
        // sibling (it was the only child).
        reg.notify_child_list(parent, Vec::new(), vec![child], None, None, ancestors(&doc));

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert!(records[0].added.is_empty());
        assert_eq!(records[0].removed, vec![child]);
        assert_eq!(records[0].previous_sibling, None);
        assert_eq!(records[0].next_sibling, None);

        // A second record with both lists and both anchors, to pin the
        // fields independently of the tree shape above.
        reg.notify_child_list(
            parent,
            vec![child],
            vec![text],
            Some(text),
            Some(child),
            ancestors(&doc),
        );
        let records = reg.take_records(id);
        assert_eq!(records[0].added, vec![child]);
        assert_eq!(records[0].removed, vec![text]);
        assert_eq!(records[0].previous_sibling, Some(text));
        assert_eq!(records[0].next_sibling, Some(child));
    }

    #[test]
    fn child_list_flag_off_records_nothing() {
        let (doc, parent, child, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            reg.notify_child_list(parent, vec![child], Vec::new(), None, None, ancestors(&doc)),
            0
        );
        assert!(!reg.has_pending(id));
    }

    // -- characterData ------------------------------------------------------

    #[test]
    fn character_data_records_old_value() {
        let (doc, _, _, text) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            text,
            ObserveOptions {
                character_data: true,
                character_data_old_value: true,
                ..Default::default()
            },
        )
        .unwrap();

        let n = reg.notify_character_data(text, Some("hello"), ancestors(&doc));
        assert_eq!(n, 1);

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].kind, MutationType::CharacterData);
        assert_eq!(records[0].kind.as_str(), "characterData");
        assert_eq!(records[0].target, text);
        assert_eq!(records[0].old_value.as_deref(), Some("hello"));
        assert_eq!(records[0].attribute_name, None);
        assert!(records[0].added.is_empty());
    }

    #[test]
    fn character_data_old_value_not_requested_is_omitted() {
        let (doc, _, _, text) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            text,
            ObserveOptions {
                character_data: true,
                character_data_old_value: false,
                ..Default::default()
            },
        )
        .unwrap();

        reg.notify_character_data(text, Some("hello"), ancestors(&doc));

        let records = reg.take_records(id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].old_value, None);
    }

    // -- subtree semantics --------------------------------------------------

    #[test]
    fn subtree_records_descendant_with_actual_target() {
        let (doc, parent, child, text) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                character_data: true,
                child_list: true,
                subtree: true,
                ..Default::default()
            },
        )
        .unwrap();

        // Mutation on a grandchild text node, not the observed root.
        reg.notify_character_data(text, Some("hello"), ancestors(&doc));
        // Mutation on the child element.
        reg.notify_attributes(child, "style", Some(""), ancestors(&doc));

        let records = reg.take_records(id);
        assert_eq!(records.len(), 2);
        // The record's target is the mutated node, not the observed root.
        assert_eq!(records[0].target, text);
        assert_eq!(records[1].target, child);
    }

    #[test]
    fn without_subtree_descendant_mutations_are_ignored() {
        let (doc, parent, child, text) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                character_data: true,
                child_list: true,
                subtree: false,
                ..Default::default()
            },
        )
        .unwrap();

        reg.notify_attributes(child, "style", None, ancestors(&doc));
        reg.notify_character_data(text, None, ancestors(&doc));
        reg.notify_child_list(child, vec![text], Vec::new(), None, None, ancestors(&doc));

        assert!(!reg.has_pending(id));
        // The root itself still records.
        reg.notify_attributes(parent, "id", None, ancestors(&doc));
        assert_eq!(reg.pending_len(id), 1);
    }

    // -- queue management ---------------------------------------------------

    #[test]
    fn take_records_returns_and_clears() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                attribute_old_value: true,
                ..Default::default()
            },
        )
        .unwrap();

        reg.notify_attributes(parent, "a", Some("1"), ancestors(&doc));
        reg.notify_attributes(parent, "b", Some("2"), ancestors(&doc));
        assert_eq!(reg.pending_len(id), 2);

        let taken = reg.take_records(id);
        assert_eq!(taken.len(), 2);
        assert_eq!(taken[0].attribute_name.as_deref(), Some("a"));
        assert_eq!(taken[1].attribute_name.as_deref(), Some("b"));

        // Queue is empty afterwards, and taking again yields nothing.
        assert!(!reg.has_pending(id));
        assert!(reg.take_records(id).is_empty());
    }

    #[test]
    fn clear_records_drops_queue_but_keeps_registrations() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                ..Default::default()
            },
        )
        .unwrap();

        reg.notify_attributes(parent, "a", None, ancestors(&doc));
        assert_eq!(reg.pending_len(id), 1);

        reg.clear_records(id);
        assert_eq!(reg.pending_len(id), 0);
        assert!(reg.take_records(id).is_empty());
        // Still observing, so the next mutation is recorded again.
        assert!(reg.is_observing(id));
        reg.notify_attributes(parent, "b", None, ancestors(&doc));
        assert_eq!(reg.pending_len(id), 1);
    }

    #[test]
    fn queue_drops_oldest_at_capacity() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                ..Default::default()
            },
        )
        .unwrap();

        let names: Vec<String> = (0..MAX_QUEUED_RECORDS + 8)
            .map(|i| format!("a{i}"))
            .collect();
        for name in &names {
            reg.notify_attributes(parent, name, None, ancestors(&doc));
        }

        let records = reg.take_records(id);
        assert_eq!(records.len(), MAX_QUEUED_RECORDS);
        // The first 8 were evicted; the oldest survivor is a8 and the
        // newest record is still queued.
        assert_eq!(
            records[0].attribute_name.as_deref(),
            Some(names[8].as_str())
        );
        assert_eq!(
            records[MAX_QUEUED_RECORDS - 1].attribute_name.as_deref(),
            Some(names[MAX_QUEUED_RECORDS + 7].as_str())
        );
    }

    #[test]
    fn disconnect_clears_records_and_registrations() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                ..Default::default()
            },
        )
        .unwrap();
        reg.notify_attributes(parent, "class", None, ancestors(&doc));
        assert!(reg.has_pending(id));

        reg.disconnect(id);
        assert!(!reg.has_pending(id));
        assert!(!reg.is_observing(id));
        // The observer slot itself survives (takeRecords still answers).
        assert_eq!(reg.len(), 1);
        assert!(reg.take_records(id).is_empty());

        // And it no longer records.
        assert_eq!(
            reg.notify_attributes(parent, "id", None, ancestors(&doc)),
            0
        );
    }

    #[test]
    fn unregister_stops_recording_and_forgets_the_queue() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let id = reg.register_observer();
        reg.observe(
            id,
            parent,
            ObserveOptions {
                attributes: true,
                ..Default::default()
            },
        )
        .unwrap();
        reg.notify_attributes(parent, "class", None, ancestors(&doc));

        reg.unregister_observer(id);
        assert_eq!(reg.len(), 0);
        assert!(reg.is_empty());
        assert!(!reg.has_pending(id));
        assert!(reg.take_records(id).is_empty());
        assert_eq!(
            reg.notify_attributes(parent, "id", None, ancestors(&doc)),
            0
        );
    }

    #[test]
    fn observers_have_independent_queues_and_filters() {
        let (doc, parent, _, _) = fixture();
        let mut reg = ObserverRegistry::new();
        let all = reg.register_observer();
        let only_id = reg.register_observer();
        reg.observe(
            all,
            parent,
            ObserveOptions {
                attributes: true,
                attribute_old_value: true,
                ..Default::default()
            },
        )
        .unwrap();
        reg.observe(
            only_id,
            parent,
            ObserveOptions {
                attributes: true,
                attribute_filter: vec!["id".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        // Both match "id"; only `all` matches "class".
        assert_eq!(
            reg.notify_attributes(parent, "id", Some("n1"), ancestors(&doc)),
            2
        );
        assert_eq!(
            reg.notify_attributes(parent, "class", Some("c"), ancestors(&doc)),
            1
        );

        let all_records = reg.take_records(all);
        assert_eq!(all_records.len(), 2);
        assert_eq!(all_records[0].old_value.as_deref(), Some("n1"));

        let filtered = reg.take_records(only_id);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].attribute_name.as_deref(), Some("id"));
        // `only_id` did not ask for old values.
        assert_eq!(filtered[0].old_value, None);
    }

    #[test]
    fn register_with_id_is_idempotent() {
        let mut reg = ObserverRegistry::new();
        reg.register_with_id(ObserverId(7));
        reg.register_with_id(ObserverId(7));
        assert_eq!(reg.len(), 1);
        assert!(reg.take_records(ObserverId(7)).is_empty());
        // Minted ids and `register_observer` ids coexist.
        let fresh = reg.register_observer();
        assert_eq!(fresh, ObserverId(0));
        assert_eq!(reg.len(), 2);
    }

    #[test]
    fn default_registry_is_empty() {
        let reg = ObserverRegistry::default();
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);
        assert!(!reg.has_pending(ObserverId(0)));
        assert_eq!(reg.pending_len(ObserverId(0)), 0);
        assert!(!reg.is_observing(ObserverId(0)));
    }
}
