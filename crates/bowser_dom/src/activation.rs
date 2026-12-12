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
