//! Declarative shadow DOM pinning tests: `<template shadowrootmode>`.
//!
//! WHATWG HTML 13.2.6.4.7: a `template` start tag whose `shadowrootmode` is
//! in the Open or Closed state produces no template element at all — it
//! attaches a shadow root to the template's parent, and the template's
//! contents parse straight into that root. These tests pin the exact tree
//! `bowser_html` builds, including cases where it deviates from the spec and
//! from browsers. Deviations are marked `// divergence vs WHATWG:`;
//! everything else is a regression pin.
//!
//! Every pinned behavior was established by probe against this snapshot and
//! cross-checked against Chrome, not assumed from the spec.

use bowser_html::atom::{AttrName, TagName};
use bowser_html::{
    Doctype, Element, Namespace, Node, ShadowRoot, ShadowRootMode, SourceLoc, TreeSink, parse,
    parse_fragment, parse_into, parse_with_errors,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn shadow_open_tag(s: &ShadowRoot) -> String {
    let mode = match s.mode {
        ShadowRootMode::Open => "open",
        ShadowRootMode::Closed => "closed",
    };
    format!(
        "{{shadow-root({mode},delegates_focus={},clonable={}):",
        s.delegates_focus, s.clonable
    )
}

/// Render compactly, inlining template contents and shadow roots into their
/// owner element so one string pins the light/shadow split.
fn render(n: &Node, out: &mut String) {
    match n {
        Node::Document(kids) => kids.iter().for_each(|k| render(k, out)),
        Node::Element(e) => {
            out.push_str(&format!("<{}", e.tag));
            for (k, v) in &e.attrs {
                out.push_str(&format!(" {k}=\"{v}\""));
            }
            out.push('>');
            e.children.iter().for_each(|k| render(k, out));
            if let Some(t) = &e.template_contents {
                out.push_str("{template:");
                t.iter().for_each(|k| render(k, out));
                out.push('}');
            }
            if let Some(s) = &e.shadow_root {
                out.push_str(&shadow_open_tag(s));
                s.children.iter().for_each(|k| render(k, out));
                out.push('}');
            }
            out.push_str(&format!("</{}>", e.tag));
        }
        Node::Text { text, .. } => out.push_str(text),
        Node::Comment { data, .. } => out.push_str(&format!("<!--{data}-->")),
        Node::ProcessingInstruction { target, data, .. } => {
            out.push_str(&format!("<?{target} {data}?>"));
        }
        Node::Doctype(d) => out.push_str(&format!("<!DOCTYPE {}>", d.name)),
    }
}

fn rendered(n: &Node) -> String {
    let mut s = String::new();
    render(n, &mut s);
    s
}

fn rendered_kids(kids: &[Node]) -> String {
    let mut s = String::new();
    kids.iter().for_each(|k| render(k, &mut s));
    s
}

fn find_in<'a>(kids: &'a [Node], tag: &str) -> Option<&'a Element> {
    kids.iter().find_map(|k| find(k, tag))
}

/// Document-order search over the **light** tree only: element children and
/// template contents, never `shadow_root`. A hit therefore proves the node is
/// reachable without crossing a shadow boundary.
fn find<'a>(n: &'a Node, tag: &str) -> Option<&'a Element> {
    match n {
        Node::Element(e) => {
            if e.tag == tag {
                return Some(e);
            }
            find_in(&e.children, tag)
                .or_else(|| e.template_contents.as_deref().and_then(|t| find_in(t, tag)))
        }
        Node::Document(kids) => find_in(kids, tag),
        _ => None,
    }
}

/// The `<div id="h">` host of a document.
fn host(doc: &Node) -> &Element {
    let div = find(doc, "div").expect("host div");
    assert_eq!(div.attrs[0], (AttrName::from("id"), "h".to_string()));
    div
}

fn shadow(doc: &Node) -> &ShadowRoot {
    host(doc).shadow_root.as_ref().expect("host shadow root")
}

fn shadow_html(doc: &Node) -> String {
    rendered_kids(&shadow(doc).children)
}

fn parse_host(html: &str) -> Node {
    parse(html.as_bytes())
}

fn ctx(tag: &str) -> Element {
    Element {
        tag: TagName::from(tag),
        ns: Namespace::Html,
        attrs: vec![(AttrName::from("id"), "h".to_string())],
        children: vec![],
        template_contents: None,
        shadow_root: None,
        loc: None,
    }
}

// ---------------------------------------------------------------------------
// Open / closed: the template is replaced by the shadow root
// ---------------------------------------------------------------------------

#[test]
fn open_mode_attaches_shadow_root_and_drops_the_template() {
    let doc = parse_host("<div id=h><template shadowrootmode=open><b>x</b></template></div>");
    let h = host(&doc);
    assert!(h.children.is_empty(), "template replaced: {:?}", h.children);
    assert!(h.template_contents.is_none(), "no template contents either");
    let s = h.shadow_root.as_ref().expect("shadow root");
    assert_eq!(s.mode, ShadowRootMode::Open);
    assert!(!s.delegates_focus);
    assert!(!s.clonable);
    assert_eq!(rendered_kids(&s.children), "<b>x</b>");
    // The host itself stays in the light tree, under body.
    assert_eq!(
        rendered(&doc),
        "<html><head></head><body><div id=\"h\">{shadow-root(open,delegates_focus=false,clonable=false):<b>x</b>}</div></body></html>"
    );
}

#[test]
fn closed_mode_and_body_host() {
    let doc = parse_host("<div id=h><template shadowrootmode=closed><b>x</b></template></div>");
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Closed);
    assert_eq!(shadow_html(&doc), "<b>x</b>");

    // `body` is a valid shadow host name too. (A *top-level* template has no
    // element parent yet and lands in head instead; see
    // `top_level_shadow_template_lands_in_head_as_a_plain_template`.)
    let doc = parse_host("<body><template shadowrootmode=open>b</template></body>");
    let body = find(&doc, "body").expect("body");
    assert!(
        body.children.is_empty(),
        "template replaced: {:?}",
        body.children
    );
    let s = body.shadow_root.as_ref().expect("body shadow root");
    assert_eq!(rendered_kids(&s.children), "b");
}

#[test]
fn valid_shadow_host_names_attach() {
    // DOM "valid shadow host name" (WHATWG DOM 4.9) plus custom elements.
    // The tokenizer lowercases ASCII, so `x-Y` arrives as `x-y`.
    for tag in [
        "article",
        "aside",
        "blockquote",
        "div",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "main",
        "nav",
        "p",
        "section",
        "span",
        "my-host",
        "x-Y",
    ] {
        let doc = parse_host(&format!(
            "<{tag}><template shadowrootmode=open>k</template></{tag}>"
        ));
        let want = tag.to_ascii_lowercase();
        let el = find(&doc, &want).unwrap_or_else(|| panic!("{tag}: element missing"));
        assert!(
            el.shadow_root.is_some(),
            "{tag} is a valid shadow host name"
        );
        assert!(el.children.is_empty(), "{tag}: template replaced");
        assert_eq!(
            rendered_kids(&el.shadow_root.as_ref().unwrap().children),
            "k"
        );
    }
}

#[test]
fn invalid_shadow_host_names_keep_the_template_plain() {
    // 13.2.6.4.7 runs DOM "attach a shadow root", which throws
    // NotSupportedError for these local names; the parser catches it and
    // keeps the template an ordinary element with its contents intact.
    for tag in [
        "label", "button", "a", "li", "form", "table", "select", "pre", "code", "em", "ul", "ol",
        "details", "dialog", "canvas", "slot", "marquee",
    ] {
        let doc = parse_host(&format!(
            "<{tag} id=h><template shadowrootmode=open>k</template></{tag}>"
        ));
        let el = find(&doc, tag).unwrap_or_else(|| panic!("{tag}: element missing"));
        assert!(
            el.shadow_root.is_none(),
            "{tag} is not a valid shadow host name; the template must stay plain"
        );
        let t = find_in(&el.children, "template").expect("plain template child");
        assert!(t.shadow_root.is_none());
        assert_eq!(rendered_kids(t.template_contents.as_ref().unwrap()), "k");
    }
}

#[test]
fn a_void_element_is_never_the_template_parent() {
    // `img`/`input` are void, so they close immediately: the following
    // template's parent is `body`, which *can* host, and the shadow root
    // attaches there — the void element is just a light-DOM sibling.
    for tag in ["img", "input", "br", "hr"] {
        let doc = parse_host(&format!(
            "<{tag} id=h><template shadowrootmode=open>k</template>"
        ));
        let el = find(&doc, tag).unwrap_or_else(|| panic!("{tag}: element missing"));
        assert!(el.shadow_root.is_none(), "{tag} cannot host");
        assert!(el.children.is_empty(), "{tag} is void");
        let body = find(&doc, "body").expect("body");
        assert_eq!(
            rendered_kids(&body.shadow_root.as_ref().expect("body hosts").children),
            "k",
            "{tag}"
        );
        assert_eq!(
            rendered_kids(&body.children),
            format!("<{tag} id=\"h\"></{tag}>")
        );
    }
}

#[test]
fn plain_template_contexts_keep_contents_in_the_fragment() {
    // A template in table context is handled by the "in table" rules (not
    // foster-parented); a template nested in another template's contents has
    // a `template` parent, which cannot host.
    let doc = parse_host("<table><template shadowrootmode=open><p>x</p></template></table>");
    let table = find(&doc, "table").expect("table");
    assert!(table.shadow_root.is_none());
    let t = find_in(&table.children, "template").expect("template child");
    assert!(t.shadow_root.is_none());
    assert_eq!(
        rendered_kids(t.template_contents.as_ref().unwrap()),
        "<p>x</p>"
    );

    let doc = parse_host("<template><template shadowrootmode=open>k</template></template>");
    let outer = find(&doc, "template").expect("outer template");
    assert!(outer.shadow_root.is_none());
    let inner = find_in(outer.template_contents.as_deref().unwrap(), "template").expect("inner");
    assert!(inner.shadow_root.is_none());
    assert!(inner.template_contents.is_some());
}

// ---------------------------------------------------------------------------
// The light / shadow split
// ---------------------------------------------------------------------------

#[test]
fn shadow_children_are_not_reachable_from_the_hosts_children() {
    // The point of the split: a light-DOM walk must not see the shadow
    // content, and the shadow root must hold exactly it.
    let doc = parse_host("<div id=h><template shadowrootmode=open><b>shadow</b></template></div>");
    let h = host(&doc);
    assert!(h.children.is_empty());
    assert!(
        find(&doc, "b").is_none(),
        "shadow content leaked into the light tree"
    );
    let s = h.shadow_root.as_ref().unwrap();
    assert_eq!(rendered_kids(&s.children), "<b>shadow</b>");
    assert_eq!(
        rendered(&doc),
        "<html><head></head><body><div id=\"h\">{shadow-root(open,delegates_focus=false,clonable=false):<b>shadow</b>}</div></body></html>"
    );
}

#[test]
fn light_children_surrounding_the_template_survive_in_order() {
    let doc = parse_host(
        "<div id=h><b>1</b><template shadowrootmode=open><i>2</i></template><u>3</u></div>",
    );
    let h = host(&doc);
    assert_eq!(rendered_kids(&h.children), "<b>1</b><u>3</u>");
    assert_eq!(shadow_html(&doc), "<i>2</i>");
    // The shadow root is a separate list, never interleaved into `children`:
    // the template's *position* is only observable in sink events.
    assert_eq!(h.children.len(), 2);
}

#[test]
fn shadow_children_keep_their_parsed_markup() {
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open><slot></slot><style>.a{}</style><!--c--><?pi d?><br><textarea>a<b></textarea></template></div>",
    );
    assert_eq!(
        shadow_html(&doc),
        "<slot></slot><style>.a{}</style><!--c--><?pi d?><br></br><textarea>a<b></textarea>"
    );
}

#[test]
fn td_inside_a_shadow_root_is_not_foster_parented() {
    // The shadow root is a fresh insertion target: a stray `td` lands in the
    // shadow tree rather than escaping into the host's parent.
    let doc = parse_host("<div id=h><template shadowrootmode=open><td>c</td></template></div>");
    assert_eq!(shadow_html(&doc), "<td>c</td>");
    assert!(host(&doc).children.is_empty());
}

// ---------------------------------------------------------------------------
// Mode attribute parsing
// ---------------------------------------------------------------------------

#[test]
fn mode_value_is_ascii_case_insensitive_and_names_lowercase() {
    for (value, want) in [
        ("open", ShadowRootMode::Open),
        ("OPEN", ShadowRootMode::Open),
        ("Open", ShadowRootMode::Open),
        ("closed", ShadowRootMode::Closed),
        ("CLOSED", ShadowRootMode::Closed),
        ("ClOsEd", ShadowRootMode::Closed),
    ] {
        let doc = parse_host(&format!(
            "<div id=h><template shadowrootmode={value}>x</template></div>"
        ));
        assert_eq!(shadow(&doc).mode, want, "shadowrootmode={value}");
    }
    // The tokenizer lowercases attribute names, so any casing of
    // `shadowrootmode` reaches the same enumerated lookup.
    let doc = parse_host("<div id=h><template ShadowRootMode=open>x</template></div>");
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Open);
}

#[test]
fn mode_value_is_not_whitespace_trimmed() {
    // Enumerated attribute matching is exact: no leading/trailing whitespace
    // stripping, so all of these are invalid values => plain template.
    for value in [" open", "open ", "open\t", "op en", "ope n"] {
        let doc = parse_host(&format!(
            "<div id=h><template shadowrootmode=\"{value}\">x</template></div>"
        ));
        let h = host(&doc);
        assert!(
            h.shadow_root.is_none(),
            "shadowrootmode={value:?} must not attach"
        );
        let t = find_in(&h.children, "template").expect("template kept");
        assert_eq!(rendered_kids(t.template_contents.as_ref().unwrap()), "x");
    }
}

#[test]
fn invalid_mode_is_a_mundane_template() {
    // Invalid value default is the None state: no shadow root, and the
    // attribute stays on the ordinary template element untouched.
    for value in ["bogus", "", "none", "open closed"] {
        assert_eq!(
            rendered(&parse_host(&format!(
                "<div id=h><template shadowrootmode=\"{value}\">x</template></div>"
            ))),
            format!(
                "<html><head></head><body><div id=\"h\"><template shadowrootmode=\"{value}\">{{template:x}}</template></div></body></html>"
            ),
            "shadowrootmode={value:?}"
        );
    }
}

#[test]
fn valueless_self_closing_and_duplicate_attributes() {
    // `<template shadowrootmode>`: the value is the empty string => invalid.
    // `<template shadowrootmode=open/>`: not self-closing in HTML, the
    // unquoted value runs to `>`, so the value is literally `open/`.
    // Duplicate attributes: the tokenizer keeps the first, so `open` wins.
    assert_eq!(
        rendered(&parse_host(
            "<div id=h><template shadowrootmode>x</template></div>"
        )),
        "<html><head></head><body><div id=\"h\"><template shadowrootmode=\"\">{template:x}</template></div></body></html>"
    );
    assert_eq!(
        rendered(&parse_host(
            "<div id=h><template shadowrootmode=open/><b>y</b></div>"
        )),
        "<html><head></head><body><div id=\"h\"><template shadowrootmode=\"open/\">{template:<b>y</b>}</template></div></body></html>"
    );
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open shadowrootmode=closed>x</template></div>",
    );
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Open);
}

#[test]
fn delegates_focus_and_clonable_are_presence_only_booleans() {
    // Boolean attributes: presence means true, for any value at all.
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open shadowrootdelegatesfocus=false shadowrootclonable=false>x</template></div>",
    );
    let s = shadow(&doc);
    assert!(s.delegates_focus, "presence wins over the value");
    assert!(s.clonable, "presence wins over the value");

    let doc = parse_host("<div id=h><template shadowrootmode=open>x</template></div>");
    let s = shadow(&doc);
    assert!(!s.delegates_focus && !s.clonable);
}

#[test]
fn serializable_and_slot_assignment_attributes_are_ignored() {
    // divergence vs WHATWG: `shadowrootserializable`,
    // `shadowrootslotassignment` and `shadowrootcustomelementregistry` are
    // real declarative-shadow-root content attributes (HTML 4.12.3) that set
    // `ShadowRoot.serializable` / `.slotAssignment` / the shadow's custom
    // element registry. `bowser_html::ShadowRoot` models none of them, so the
    // attributes are silently dropped and the root is built as if they were
    // absent. Pinned as-is; the root still attaches.
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open shadowrootserializable shadowrootslotassignment=manual shadowrootcustomelementregistry>x</template></div>",
    );
    let s = shadow(&doc);
    assert_eq!(s.mode, ShadowRootMode::Open);
    assert!(!s.delegates_focus && !s.clonable, "no other flag leaks in");
    assert_eq!(shadow_html(&doc), "x");
}

// ---------------------------------------------------------------------------
// Legacy `shadowroot` attribute
// ---------------------------------------------------------------------------

#[test]
fn legacy_shadowroot_attribute_attaches_an_open_root() {
    // divergence vs WHATWG: the spec's `template` element has no `shadowroot`
    // content attribute — only `shadowrootmode` — and Chrome ignores
    // `shadowroot` entirely (template stays plain, contents inert).
    // `bowser_html` treats its *presence* as an alias for
    // `shadowrootmode=open` (tree.rs:3490). Pinned as-is.
    let doc = parse_host("<div id=h><template shadowroot=open><b>x</b></template></div>");
    assert!(host(&doc).children.is_empty());
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Open);
    assert_eq!(shadow_html(&doc), "<b>x</b>");

    // Bare attribute, no value at all, behaves identically.
    let doc = parse_host("<div id=h><template shadowroot><b>x</b></template></div>");
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Open);
}

#[test]
fn legacy_shadowroot_ignores_its_value() {
    // divergence vs WHATWG: browsers ignore the attribute completely. Here
    // the value is never read, so `shadowroot=closed` still yields an *open*
    // root — the legacy spelling cannot express a closed root at all.
    for value in ["closed", "bogus", "OPEN"] {
        let doc = parse_host(&format!(
            "<div id=h><template shadowroot={value}>x</template></div>"
        ));
        assert_eq!(
            shadow(&doc).mode,
            ShadowRootMode::Open,
            "shadowroot={value}"
        );
    }
}

#[test]
fn legacy_shadowroot_vs_shadowrootmode() {
    // divergence vs WHATWG: an invalid `shadowrootmode` falls back to the
    // legacy attribute rather than to "no shadow root". Browsers, which do
    // not know the legacy attribute, keep the template plain here.
    let doc = parse_host("<div id=h><template shadowrootmode=bogus shadowroot>x</template></div>");
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Open);
    assert_eq!(shadow_html(&doc), "x");

    // When both are present and `shadowrootmode` is valid it wins, so the
    // legacy spelling can never force an open root onto a closed one.
    let doc =
        parse_host("<div id=h><template shadowrootmode=closed shadowroot=open>x</template></div>");
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Closed);
}

// ---------------------------------------------------------------------------
// Nesting
// ---------------------------------------------------------------------------

#[test]
fn second_shadow_template_for_the_same_host_stays_plain() {
    // DOM "attach a shadow root" throws when the element already has a shadow
    // root, so the parser keeps the later template an ordinary element. The
    // *first* template wins.
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open>a</template><template shadowrootmode=open>b</template></div>",
    );
    let h = host(&doc);
    assert_eq!(shadow_html(&doc), "a");
    assert_eq!(h.children.len(), 1);
    let t = find_in(&h.children, "template").expect("second template kept");
    assert!(t.shadow_root.is_none());
    assert_eq!(rendered_kids(t.template_contents.as_ref().unwrap()), "b");
}

#[test]
fn an_invalid_template_does_not_consume_the_one_root_per_host_slot() {
    // The "already a shadow host" check only counts templates that actually
    // attached, so a plain template before the real one changes nothing.
    let doc = parse_host(
        "<div id=h><template shadowrootmode=bogus>a</template><template shadowrootmode=open>b</template></div>",
    );
    assert_eq!(shadow_html(&doc), "b");
    assert_eq!(
        rendered_kids(&host(&doc).children),
        "<template shadowrootmode=\"bogus\">{template:a}</template>"
    );
}

#[test]
fn shadow_template_directly_inside_a_shadow_root_stays_plain() {
    // The inner template's parent is the shadow root (a document fragment),
    // not an element, so there is nothing to attach to: it stays a plain
    // template inside the shadow tree.
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open>a<template shadowrootmode=open>b</template>c</template></div>",
    );
    assert_eq!(shadow(&doc).children.len(), 3);
    assert_eq!(
        shadow_html(&doc),
        "a<template shadowrootmode=\"open\">{template:b}</template>c"
    );
    assert!(
        host(&doc).children.is_empty(),
        "nothing leaked into the light DOM"
    );
}

#[test]
fn a_nested_shadow_host_inside_the_shadow_tree_still_attaches() {
    // A *descendant element* inside the shadow tree can host its own shadow
    // root: the inner bracket pairs with the inner host, not the outer one.
    let doc = parse_host(
        "<div id=h><template shadowrootmode=open><div id=i><template shadowrootmode=open><b>x</b></template></div></template></div>",
    );
    let outer = shadow(&doc);
    let Node::Element(inner) = &outer.children[0] else {
        panic!("expected inner div, got {:?}", outer.children[0]);
    };
    assert_eq!(inner.tag, "div");
    let inner_shadow = inner.shadow_root.as_ref().expect("inner shadow root");
    assert_eq!(rendered_kids(&inner_shadow.children), "<b>x</b>");
    assert!(inner.children.is_empty());
}

#[test]
fn a_shadow_template_inside_plain_template_contents_attaches() {
    // Template contents are inert, but they are still a real tree: a
    // declarative shadow root inside them attaches to its parent element.
    let doc = parse_host(
        "<template><div id=h><template shadowrootmode=open>x</template></div></template>",
    );
    assert_eq!(shadow(&doc).mode, ShadowRootMode::Open);
    assert_eq!(shadow_html(&doc), "x");
    assert!(host(&doc).children.is_empty());
    // The outer template element is still a template, in the head.
    let outer = find(&doc, "template").expect("outer template");
    assert!(outer.shadow_root.is_none());
}

// ---------------------------------------------------------------------------
// Contexts that opt out
// ---------------------------------------------------------------------------

#[test]
fn fragment_parsing_never_creates_declarative_shadow_roots() {
    // WHATWG 13.4: "allow declarative shadow roots" is false for a fragment
    // parser (the `innerHTML` equivalent), so the template stays a template.
    for tag in ["div", "body", "template"] {
        let node = parse_fragment(
            b"<template shadowrootmode=open><b>x</b></template>",
            &ctx(tag),
        );
        let t = find(&node, "template").expect("template kept");
        assert!(t.shadow_root.is_none(), "context {tag}");
        assert_eq!(
            rendered_kids(t.template_contents.as_ref().unwrap()),
            "<b>x</b>"
        );
    }
}

#[test]
fn top_level_shadow_template_lands_in_head_as_a_plain_template() {
    // No element parent yet => nothing to attach to; the template is inserted
    // into head by the "before head" rules like any other template.
    for html in [
        "<template shadowrootmode=open><b>x</b></template>",
        "<html><template shadowrootmode=open><b>x</b></template></html>",
        "<head><template shadowrootmode=open><b>x</b></template></head>",
    ] {
        assert_eq!(
            rendered(&parse_host(html)),
            "<html><head><template shadowrootmode=\"open\">{template:<b>x</b>}</template></head><body></body></html>",
            "input: {html}"
        );
    }
}

#[test]
fn a_template_in_foreign_content_is_not_a_declarative_shadow_root() {
    // In SVG/MathML a `template` tag is an ordinary foreign element: the
    // declarative-shadow-root branch is HTML-only, so the element ends up
    // empty and its "contents" are re-parented out of it. (Chrome builds
    // exactly this tree too.)
    let doc = parse_host("<svg><template shadowrootmode=open><b>x</b></template></svg>");
    assert_eq!(
        rendered(&doc),
        "<html><head></head><body><svg><template shadowrootmode=\"open\"></template></svg><b>x</b></body></html>"
    );
    let t = find(&doc, "template").expect("svg template");
    assert_eq!(t.ns, Namespace::Svg);
    assert!(t.shadow_root.is_none());
    assert!(t.template_contents.is_none());
}

// ---------------------------------------------------------------------------
// Sink events and diagnostics
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Recorder {
    events: Vec<String>,
}

impl TreeSink for Recorder {
    fn doctype(&mut self, d: Doctype) {
        self.events.push(format!("doctype({})", d.name));
    }
    fn text(&mut self, t: String, _l: Option<SourceLoc>) {
        self.events.push(format!("text({t})"));
    }
    fn comment(&mut self, d: String, _l: Option<SourceLoc>) {
        self.events.push(format!("comment({d})"));
    }
    fn processing_instruction(&mut self, t: String, d: String, _l: Option<SourceLoc>) {
        self.events.push(format!("pi({t},{d})"));
    }
    fn start_element(
        &mut self,
        tag: String,
        _ns: Namespace,
        _a: Vec<(String, String)>,
        _l: Option<SourceLoc>,
    ) {
        self.events.push(format!("<{tag}>"));
    }
    fn end_element(&mut self) {
        self.events.push("</>".to_string());
    }
    fn start_template_contents(&mut self) {
        self.events.push("{template".to_string());
    }
    fn end_template_contents(&mut self) {
        self.events.push("}template".to_string());
    }
    fn start_shadow_root(&mut self, mode: ShadowRootMode, df: bool, cl: bool) {
        self.events
            .push(format!("{{shadow-root {mode:?} df={df} cl={cl}"));
    }
    fn end_shadow_root(&mut self) {
        self.events.push("}shadow-root".to_string());
    }
}

#[test]
fn sink_brackets_the_shadow_root_at_the_template_position() {
    // The driver emits a shadow-root bracket *in place of* the template, at
    // its position among the host's children, with the contents inside and no
    // element brackets for the template itself.
    let mut rec = Recorder::default();
    parse_into(
        b"<div id=h><b>1</b><template shadowrootmode=open><i>2</i></template><u>3</u></div>",
        &mut rec,
    );
    assert_eq!(
        rec.events,
        [
            "<html>",
            "<head>",
            "</>",
            "<body>",
            "<div>",
            "<b>",
            "text(1)",
            "</>",
            "{shadow-root Open df=false cl=false",
            "<i>",
            "text(2)",
            "</>",
            "}shadow-root",
            "<u>",
            "text(3)",
            "</>",
            "</>",
            "</>",
            "</>",
        ]
        .map(str::to_string)
    );
}

#[test]
fn no_parse_errors_are_reported_for_shadow_templates() {
    // 13.2.6.4.7 defines no parse error for a declarative shadow root, for an
    // invalid `shadowrootmode` value, or for a second template on the same
    // host (the failed attach is caught, not reported).
    for html in [
        "<div id=h><template shadowrootmode=open>x</template></div>",
        "<div id=h><template shadowrootmode=bogus>x</template></div>",
        "<div id=h><template shadowrootmode=open>x</template><template shadowrootmode=open>y</template></div>",
        "<label><template shadowrootmode=open>x</template></label>",
        "<table><template shadowrootmode=open>x</template></table>",
    ] {
        let (_, errors) = parse_with_errors(html.as_bytes());
        assert!(errors.is_empty(), "{html} reported {errors:?}");
    }
}

// ---------------------------------------------------------------------------
// Text-node shape around the removed template
// ---------------------------------------------------------------------------

#[test]
fn adjacent_text_nodes_are_not_coalesced_across_the_removed_template() {
    // divergence vs WHATWG: removing the template element leaves the text
    // runs on either side as *separate* text nodes (`a` and `c` below).
    // Browsers coalesce them, because the character runs on each side of the
    // removed element end up adjacent in the DOM — Chrome yields one "ac"
    // node. `bowser_html` keeps two. The rendered string is identical; the
    // child list is not.
    let doc = parse_host("<div id=h>a<template shadowrootmode=open>b</template>c</div>");
    let texts: Vec<String> = host(&doc)
        .children
        .iter()
        .filter_map(|k| match k {
            Node::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, ["a".to_string(), "c".to_string()]);
    assert!(rendered(&doc).contains("<div id=\"h\">ac"));

    // Same for whitespace-only runs.
    let doc = parse_host("<div id=h> <template shadowrootmode=open>x</template> </div>");
    let texts: Vec<String> = host(&doc)
        .children
        .iter()
        .filter_map(|k| match k {
            Node::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, [" ".to_string(), " ".to_string()]);
}
