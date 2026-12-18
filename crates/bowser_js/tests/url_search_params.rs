//! Exercise the URL bindings through the same property lookups as page scripts.

use bowser_js::{Value, Vm};
use std::cell::RefCell;
use std::rc::Rc;

fn check_page_script(script: &str) {
    let mut vm = Vm::new();
    let (doc, _) = bowser_dom::Document::parse_html(b"<!doctype html><title>Search</title>");
    let base = bowser_url::parse("https://example.test/", None).unwrap();
    let ctx = vm
        .install_page_web_apis(Rc::new(RefCell::new(doc)), base, "BowserTest/1.0")
        .unwrap();
    let result = vm.eval(script);
    vm.remove_page_web_apis(ctx);
    assert_eq!(result.unwrap(), Value::Bool(true), "{script}");
}

#[test]
fn edit_search_filters_and_reopen_the_link() {
    check_page_script(
        r#"
        const url = new URL("https://example.test/find??q=keep&q=old%20term&page=2&q=extra#results");
        const params = url.searchParams;
        const original = params.get("q");
        const form = params.toString();
        const untouched = url.search;
        params.set("q", "C++ tips");
        const reopened = new URL(url.href);
        params instanceof URLSearchParams && !(params instanceof URL) &&
            original === "old term" &&
            form === "%3Fq=keep&q=old+term&page=2&q=extra" &&
            untouched === "??q=keep&q=old%20term&page=2&q=extra" &&
            params === url.searchParams && params.size === 3 &&
            url.href === "https://example.test/find?%3Fq=keep&q=C%2B%2B+tips&page=2#results" &&
            reopened.searchParams.get("?q") === "keep" &&
            reopened.searchParams.get("q") === "C++ tips";
        "#,
    );
}

#[test]
fn saved_params_follow_url_changes_but_a_copy_is_independent() {
    check_page_script(
        r#"
        const url = new URL("https://example.test/find?tag=rust#results");
        const params = url.searchParams;
        const copy = new URLSearchParams(params);
        url.setSearch("?page=2");
        const updated = params.get("page");
        params.delete("page");
        const cleared = url.href;
        params.append("tag", "web browser");
        updated === "2" && cleared === "https://example.test/find#results" &&
            params === url.searchParams && params.size === 1 &&
            url.search === "?tag=web+browser" &&
            copy.get("tag") === "rust" && copy.size === 1;
        "#,
    );
}
