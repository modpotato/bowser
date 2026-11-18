//! Thread-safe-by-construction bridge from `Document` mutation paths to
//! per-realm MutationObserver registries.
//!
//! `bowser_dom` is single-threaded and its `Document` stays `Clone + Debug`
//! with no `Rc<RefCell<..>>` fields, so the callback table lives here as a
//! thread-local keyed by the document tag (`NodeId::doc`). The JS binding
//! registers one closure per realm; every core mutation method calls the
//! hook with exact before/after data. The hook is invoked with the
//! notification *after* the tree change, matching the spec's "queue a
//! mutation record" step.
//!
//! Reentrancy: `notify` snapshots the matching callbacks before invoking
//! them, so a callback that mutates the DOM (re-entering `notify`) or that
//! installs/drops a guard cannot panic on a conflicting `RefCell` borrow.
//! Callbacks must be push-only with respect to their own state — the JS
//! bridge defers and resolves registries later. The guard returned by
//! [`install`] removes the exact slot on drop, so contexts cannot leak hooks.

use crate::NodeId;
use std::cell::{Cell, RefCell};

/// The payload of one DOM mutation notification.
///
/// Fields mirror [`crate::mutation_observer::MutationRecord`], but use the
/// post-mutation tree only where the spec says so (`next_sibling`). The
/// JS layer decides which observers match and which old values they want.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DomMutation {
    /// A node was inserted or removed in `target`'s child list.
    ChildList {
        /// The parent whose children changed.
        target: NodeId,
        /// Inserted nodes, in document order.
        added: Vec<NodeId>,
        /// Removed nodes, in document order.
        removed: Vec<NodeId>,
        /// The node before the mutation site (pre-mutation).
        previous_sibling: Option<NodeId>,
        /// The node after the mutation site (post-mutation).
        next_sibling: Option<NodeId>,
    },
    /// An attribute on `target` was added, changed, or removed.
    Attributes {
        /// The element whose attribute changed.
        target: NodeId,
        /// The attribute name as stored (lowercased for HTML elements).
        name: String,
        /// The value before the change (`None` for a fresh attribute).
        old_value: Option<String>,
    },
    /// Character data of `target` changed.
    CharacterData {
        /// The text/comment/PI node that changed.
        target: NodeId,
        /// The data before the change (`None` when unavailable).
        old_value: Option<String>,
    },
}

use std::rc::Rc;
type Hook = Rc<dyn Fn(DomMutation)>;

thread_local! {
    static HOOKS: RefCell<Vec<(u32, u64, Hook)>> = const { RefCell::new(Vec::new()) };
    static NEXT_HOOK_ID: Cell<u64> = const { Cell::new(1) };
}

/// Register a mutation callback for every document carrying `doc_tag`.
/// Dropping the returned guard unregisters exactly this callback.
pub fn install(doc_tag: u32, callback: Box<dyn Fn(DomMutation)>) -> MutationHookGuard {
    let id = NEXT_HOOK_ID.with(|n| {
        let id = n.get();
        n.set(id.wrapping_add(1));
        id
    });
    HOOKS.with(|h| h.borrow_mut().push((doc_tag, id, Rc::from(callback))));
    MutationHookGuard { id }
}

/// Handle returned by [`install`]; unregisters on drop.
#[derive(Debug)]
pub struct MutationHookGuard {
    id: u64,
}

impl Drop for MutationHookGuard {
    fn drop(&mut self) {
        // Thread-local destructors run while other TLS slots may already
        // be gone; `with` would panic there. Fail closed instead.
        let _ = HOOKS.try_with(|h| h.borrow_mut().retain(|(_, id, _)| *id != self.id));
    }
}

/// Cheap gate for mutation call sites: true when at least one notify hook
/// is installed. Callers use this to skip building record payloads when no
/// observer exists (the hot path for observer-free pages).
#[inline]
pub(crate) fn any_installed() -> bool {
    HOOKS.try_with(|h| !h.borrow().is_empty()).unwrap_or(false)
}

/// Notify every hook registered for `doc_tag`. Called after the mutation.
pub(crate) fn notify(doc_tag: u32, mutation: DomMutation) {
    // Snapshot to release the borrow before invoking callbacks: they may
    // mutate the DOM again or install/drop guards.
    let hooks: Vec<Hook> = HOOKS.with(|h| {
        h.borrow()
            .iter()
            .filter(|(tag, _, _)| *tag == doc_tag)
            .map(|(_, _, cb)| Rc::clone(cb))
            .collect()
    });
    for cb in hooks {
        cb(mutation.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;
    use std::sync::{Arc, Mutex};

    fn element(doc: &mut Document, name: &str) -> NodeId {
        let root = doc.root();
        let n = doc.create_element(name);
        doc.append_child(root, n);
        n
    }

    #[test]
    fn hook_sees_child_list_add_and_remove() {
        let mut doc = Document::new();
        let parent = element(&mut doc, "div");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let tag = doc.tag();
        let sink = Arc::clone(&seen);
        let _g = install(tag, Box::new(move |m| sink.lock().unwrap().push(m)));
        let a = doc.create_element("span");
        doc.append_child(parent, a);
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[DomMutation::ChildList {
                target: parent,
                added: vec![a],
                removed: vec![],
                previous_sibling: None,
                next_sibling: None,
            }]
        );
        seen.lock().unwrap().clear();
        doc.remove_child(parent, a);
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[DomMutation::ChildList {
                target: parent,
                added: vec![],
                removed: vec![a],
                previous_sibling: None,
                next_sibling: None,
            }]
        );
    }

    #[test]
    fn hook_sees_attribute_name_and_old_value() {
        let mut doc = Document::new();
        let el = element(&mut doc, "div");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let _g = install(doc.tag(), Box::new(move |m| sink.lock().unwrap().push(m)));
        doc.set_attribute(el, "data-x", "new");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[DomMutation::Attributes {
                target: el,
                name: "data-x".to_string(),
                old_value: None,
            }]
        );
        seen.lock().unwrap().clear();
        doc.set_attribute(el, "data-x", "newer");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[DomMutation::Attributes {
                target: el,
                name: "data-x".to_string(),
                old_value: Some("new".to_string()),
            }]
        );
    }

    #[test]
    fn hook_sees_character_data_old_value() {
        let mut doc = Document::new();
        let text = doc.create_text_node("old");
        doc.append_child(doc.root(), text);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let _g = install(doc.tag(), Box::new(move |m| sink.lock().unwrap().push(m)));
        seen.lock().unwrap().clear();
        doc.set_text_content(text, "new");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[DomMutation::CharacterData {
                target: text,
                old_value: Some("old".to_string()),
            }]
        );
    }

    #[test]
    fn hook_sees_remove_and_replace_child() {
        let mut doc = Document::new();
        let parent = element(&mut doc, "div");
        let a = doc.create_element("span");
        let b = doc.create_element("em");
        doc.append_child(parent, a);
        doc.append_child(parent, b);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let _g = install(doc.tag(), Box::new(move |m| sink.lock().unwrap().push(m)));
        seen.lock().unwrap().clear();

        // ChildNode.remove() emits a removal on the parent.
        doc.remove(a);
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[DomMutation::ChildList {
                target: parent,
                added: vec![],
                removed: vec![a],
                previous_sibling: None,
                next_sibling: Some(b),
            }]
        );
        seen.lock().unwrap().clear();

        // replaceChild emits the removal, then insert_nodes emits the add.
        let c = doc.create_element("i");
        doc.replace_child(parent, c, b);
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[
                DomMutation::ChildList {
                    target: parent,
                    added: vec![],
                    removed: vec![b],
                    previous_sibling: None,
                    next_sibling: None,
                },
                DomMutation::ChildList {
                    target: parent,
                    added: vec![c],
                    removed: vec![],
                    previous_sibling: None,
                    next_sibling: None,
                },
            ]
        );
    }

    #[test]
    fn hook_sees_text_content_and_inner_html_child_swaps() {
        let mut doc = Document::new();
        let el = element(&mut doc, "div");
        let a = doc.create_element("span");
        doc.append_child(el, a);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let _g = install(doc.tag(), Box::new(move |m| sink.lock().unwrap().push(m)));
        seen.lock().unwrap().clear();

        // textContent on an element replaces all children with one text node.
        doc.set_text_content(el, "hello");
        let swaps = seen.lock().unwrap();
        assert_eq!(swaps.len(), 1);
        match &swaps[0] {
            DomMutation::ChildList {
                target,
                removed,
                added,
                ..
            } => {
                assert_eq!(*target, el);
                assert_eq!(removed.as_slice(), &[a]);
                assert_eq!(added.len(), 1);
                assert!(matches!(doc.kind(added[0]), crate::NodeKind::Text(_)));
            }
            other => panic!("expected childList, got {other:?}"),
        }
        drop(swaps);
        seen.lock().unwrap().clear();

        // innerHTML swaps children again, this time via the fragment parser.
        doc.set_inner_html(el, "<b>x</b>");
        let swaps = seen.lock().unwrap();
        assert_eq!(swaps.len(), 1);
        match &swaps[0] {
            DomMutation::ChildList { target, added, .. } => {
                assert_eq!(*target, el);
                assert_eq!(added.len(), 1);
                assert!(
                    matches!(doc.kind(added[0]), crate::NodeKind::Element(e) if e.tag_name.as_str() == "b")
                );
            }
            other => panic!("expected childList, got {other:?}"),
        }
    }

    #[test]
    fn hook_is_scoped_to_its_document_tag() {
        let doc_a = Document::new();
        let doc_b = Document::new();
        let seen_a = Arc::new(Mutex::new(0usize));
        let sink = Arc::clone(&seen_a);
        let _g = install(doc_a.tag(), Box::new(move |_| *sink.lock().unwrap() += 1));
        let mut b = doc_b;
        let n = b.create_element("span");
        b.append_child(b.root(), n);
        assert_eq!(*seen_a.lock().unwrap(), 0);
        drop(b);
        let mut a = doc_a;
        let n = a.create_element("span");
        a.append_child(a.root(), n);
        assert_eq!(*seen_a.lock().unwrap(), 1);
    }

    #[test]
    fn html_attribute_name_is_lowercased_in_records() {
        let mut doc = Document::new();
        let el = doc.create_element("div");
        doc.append_child(doc.root(), el);
        let names = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&names);
        let _g = install(
            doc.tag(),
            Box::new(move |m| {
                if let DomMutation::Attributes { name, .. } = m {
                    sink.lock().unwrap().push(name);
                }
            }),
        );
        doc.set_attribute(el, "DaTa-X", "1");
        assert_eq!(names.lock().unwrap().as_slice(), &["data-x".to_string()]);
    }

    #[test]
    fn comment_character_data_emits_a_record() {
        let mut doc = Document::new();
        let c = doc.create_comment("before");
        doc.append_child(doc.root(), c);
        let vals = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&vals);
        let _g = install(
            doc.tag(),
            Box::new(move |m| {
                if let DomMutation::CharacterData { old_value, .. } = m {
                    sink.lock().unwrap().push(old_value.unwrap_or_default());
                }
            }),
        );
        doc.set_text_content(c, "after");
        assert_eq!(vals.lock().unwrap().as_slice(), &["before".to_string()]);
    }

    #[test]
    fn guard_unregisters_the_exact_hook() {
        let mut doc = Document::new();
        let el = doc.create_element("div");
        doc.append_child(doc.root(), el);
        let a = Arc::new(Mutex::new(0usize));
        let b = Arc::new(Mutex::new(0usize));
        let sa = Arc::clone(&a);
        let sb = Arc::clone(&b);
        let g1 = install(doc.tag(), Box::new(move |_| *sa.lock().unwrap() += 1));
        let _g2 = install(doc.tag(), Box::new(move |_| *sb.lock().unwrap() += 1));
        doc.set_attribute(el, "x", "1");
        assert_eq!((*a.lock().unwrap(), *b.lock().unwrap()), (1, 1));
        drop(g1);
        doc.set_attribute(el, "x", "2");
        assert_eq!((*a.lock().unwrap(), *b.lock().unwrap()), (1, 2));
    }
}
