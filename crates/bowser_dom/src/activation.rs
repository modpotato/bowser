//! Shared activation rules for host input and scripted element clicks.

use crate::{Document, Namespace, NodeId, NodeKind};

/// Whether a button can invoke a popover, before target lookup. A submit
/// button with a form owner submits the form instead of toggling a popover.
pub fn is_valid_popover_invoker(doc: &Document, node: NodeId) -> bool {
    let NodeKind::Element(data) = doc.kind(node) else {
        return false;
    };
    if data.namespace != Namespace::Html {
        return false;
    }
    let tag = data.tag_name.as_str();
    let is_button = tag == "button";
    let input_type = if tag == "input" {
        doc.get_attribute(node, "type")
    } else {
        None
    };
    let is_button_input = input_type.is_some_and(|t| t.eq_ignore_ascii_case("button"));
    // Explicit type=submit only: a missing/invalid input type
    // defaults to text, never to submit.
    let is_submit_input = input_type.is_some_and(|t| t.eq_ignore_ascii_case("submit"));
    if !is_button && !is_button_input && !is_submit_input {
        return false;
    }
    if doc.has_attribute(node, "disabled") || disabled_by_fieldset_ancestor(doc, node) {
        return false;
    }
    if is_button {
        // Submit-button gate: missing/invalid type defaults to submit.
        let is_submit = doc
            .get_attribute(node, "type")
            .is_none_or(|t| !matches!(t.to_ascii_lowercase().as_str(), "button" | "reset"));
        if is_submit && has_form_owner(doc, node) {
            return false;
        }
    } else if is_submit_input && has_form_owner(doc, node) {
        return false;
    }
    true
}

/// True when `node` has a form owner (HTML §4.10.17.3): when the
/// `form` attribute is present it overrides — the owner is the
/// HTML `<form>` element with that id, or nothing when the id
/// names nothing or a non-form (no ancestor fallback). Only with
/// no `form` attribute is the owner the nearest ancestor HTML
/// `<form>`.
fn has_form_owner(doc: &Document, node: NodeId) -> bool {
    form_owner(doc, node).is_some()
}

/// The form owner of `node` (HTML §4.10.17.3), as a node: the
/// element named by the `form` attribute when present (or nothing
/// when that id names nothing or a non-form — no ancestor
/// fallback), else the nearest ancestor HTML `<form>`. The node
/// form of [`has_form_owner`], for submit activation, which needs
/// the form itself (its method, its dialog ancestor) rather than
/// just the existence of an owner.
pub fn form_owner(doc: &Document, node: NodeId) -> Option<NodeId> {
    if let Some(form_id) = doc.get_attribute(node, "form") {
        return doc.get_element_by_id(form_id).filter(|form| {
            matches!(doc.kind(*form), NodeKind::Element(data)
                if data.tag_name.as_str() == "form" && data.namespace == Namespace::Html)
        });
    }
    doc.ancestors(node).into_iter().find(|ancestor| {
        matches!(doc.kind(*ancestor), NodeKind::Element(data)
            if data.tag_name.as_str() == "form" && data.namespace == Namespace::Html)
    })
}

/// Whether `node` is disabled through an ancestor
/// `<fieldset disabled>`: any HTML-namespace disabled
/// fieldset ancestor disables it, except when the node is the
/// fieldset's first `legend` element child or a descendant of
/// it (the same first-legend rule `:disabled` uses in
/// `bowser_css`). A directly `disabled` node is handled by
/// the caller; this covers only the ancestor case.
pub fn disabled_by_fieldset_ancestor(doc: &Document, node: NodeId) -> bool {
    let mut ancestor = doc.parent(node);
    while let Some(fieldset) = ancestor {
        let is_fieldset = matches!(doc.kind(fieldset), NodeKind::Element(data)
            if data.namespace == Namespace::Html
                && data.tag_name.eq_ignore_ascii_case("fieldset"));
        if is_fieldset
            && doc.has_attribute(fieldset, "disabled")
            && !in_first_legend(doc, fieldset, node)
        {
            return true;
        }
        ancestor = doc.parent(fieldset);
    }
    false
}

/// Whether `node` is the fieldset's first `legend` element
/// child or a descendant of it (see
/// [`disabled_by_fieldset_ancestor`]).
fn in_first_legend(doc: &Document, fieldset: NodeId, node: NodeId) -> bool {
    let legend = doc.children(fieldset).into_iter().find(|child| {
        matches!(doc.kind(*child), NodeKind::Element(data)
            if data.namespace == Namespace::Html
                && data.tag_name.eq_ignore_ascii_case("legend"))
    });
    let Some(legend) = legend else {
        return false;
    };
    node == legend || doc.descendants(legend).contains(&node)
}

/// Live HTML input state; `None` means the content attribute still governs
/// checkedness. Assigning even the current value sets the dirty flag.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct InputState {
    checked: Option<bool>,
    indeterminate: bool,
}

/// State captured before click dispatch, consumed after event listeners.
/// The caller must never hold a document borrow across those listeners.
#[derive(Debug)]
pub struct CheckboxActivation {
    node: NodeId,
    checked: bool,
    indeterminate: bool,
}

impl Document {
    /// Whether the node is an HTML input (not a foreign-namespace element).
    pub fn is_html_input(&self, node: NodeId) -> bool {
        matches!(self.kind(node), NodeKind::Element(data)
            if data.namespace == Namespace::Html && data.tag_name == "input")
    }

    /// Whether the input's current type has checkbox activation behavior.
    pub fn is_checkbox(&self, node: NodeId) -> bool {
        self.is_html_input(node)
            && self
                .get_attribute(node, "type")
                .is_some_and(|t| t.eq_ignore_ascii_case("checkbox"))
    }

    /// Current checkedness, separate from the checked content attribute.
    pub fn input_checked(&self, node: NodeId) -> bool {
        self.input_state
            .get(&node)
            .and_then(|s| s.checked)
            .unwrap_or_else(|| self.has_attribute(node, "checked"))
    }

    /// Set live checkedness without reflecting the value back into HTML.
    pub fn set_input_checked(&mut self, node: NodeId, value: bool) {
        if self.owns(node) && self.is_html_input(node) {
            let changed = self.input_checked(node) != value;
            self.input_state.entry(node).or_default().checked = Some(value);
            if changed {
                self.mark_dirty_and_shadow_host(node, true);
            }
        }
    }

    /// The mixed state is independent of checkedness and of markup.
    pub fn input_indeterminate(&self, node: NodeId) -> bool {
        self.input_state.get(&node).is_some_and(|s| s.indeterminate)
    }

    /// Set the mixed state. Checking an input by script need not clear it.
    pub fn set_input_indeterminate(&mut self, node: NodeId, value: bool) {
        if self.owns(node) && self.is_html_input(node) && self.input_indeterminate(node) != value {
            self.input_state.entry(node).or_default().indeterminate = value;
            self.mark_dirty_and_shadow_host(node, true);
        }
    }

    pub(super) fn clone_input_state(&mut self, source: NodeId, copy: NodeId) {
        if let Some(checked) = self.input_state.get(&source).and_then(|s| s.checked) {
            self.input_state.entry(copy).or_default().checked = Some(checked);
        }
    }

    /// Legacy pre-activation: listeners see the *new* state. Disabled
    /// controls must already have been filtered by the invoking API.
    pub fn begin_checkbox_click(&mut self, node: NodeId) -> Option<CheckboxActivation> {
        if !self.is_checkbox(node) {
            return None;
        }
        let old = CheckboxActivation {
            node,
            checked: self.input_checked(node),
            indeterminate: self.input_indeterminate(node),
        };
        self.set_input_checked(node, !old.checked);
        self.set_input_indeterminate(node, false);
        Some(old)
    }

    /// Restore a canceled activation. Otherwise return whether to fire
    /// input followed by change (no such events on a detached checkbox).
    pub fn finish_checkbox_click(&mut self, old: CheckboxActivation, canceled: bool) -> bool {
        let node = old.node;
        if canceled {
            self.set_input_checked(node, old.checked);
            self.set_input_indeterminate(node, old.indeterminate);
            return false;
        }
        self.is_checkbox(node) && self.is_attached(node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkbox_dirty_state_survives_clone_and_unlink() {
        let (mut doc, _) = Document::parse_html(b"<input type=checkbox>");
        let node = doc.get_elements_by_tag_name("input").first().unwrap();
        doc.set_input_checked(node, false);
        doc.set_attribute(node, "checked", "");
        assert!(!doc.input_checked(node));
        let copy = doc.clone_node(node, false);
        assert!(doc.has_attribute(copy, "checked"));
        assert!(!doc.input_checked(copy));
        let old = doc.begin_checkbox_click(copy).unwrap();
        assert!(!doc.finish_checkbox_click(old, false));
        assert!(doc.input_checked(copy));
        assert!(!doc.input_checked(node));
    }
}
