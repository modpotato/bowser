//! Browser-specific JavaScript runtime.
//!
//! The public embedder surface is intentionally minimal: [`Vm`] evaluates
//! scripts, [`VmError`] reports failures, [`Value`] is the JS value type,
//! [`NativeError`] is the error type returned by native (Rust) builtins,
//! and [`modules`] evaluates ES modules. The whole compiler pipeline
//! (lexer, parser, AST, opcodes, compiler), the GC, the event loop, the
//! builtins, and the bindings are crate-private. See /AGENTS.md
//! ("Public APIs are minimal and documented").

mod gc;
mod value;
pub use value::{NativeError, Property, Str, Value};
/// WTF-8 string storage: [`Wtf8`] is the borrowed view (the analogue of
/// `str`), [`Wtf8Buf`] the owned buffer (the analogue of `String`).
/// Public: [`Str::as_wtf8`](crate::Str::as_wtf8) exposes `&Wtf8` in the
/// embedder surface, so the types must be nameable from outside.
pub mod wtf8;
pub use wtf8::{Wtf8, Wtf8Buf};

/// Unicode ID_Start/ID_Continue tables used by the lexer.
mod id_tables;
mod lexer;

mod event_loop;

mod builtin_collections;
mod builtin_date;

mod builtin_reflect_proxy;
/// Test-harness surface: installs the test262 `$262` helper object
/// (`$262.detachArrayBuffer`) on a realm's global. Called by the
/// test262 runner only; never installed for real pages.
#[doc(hidden)]
pub use builtin_reflect_proxy::install_test262_helpers;

/// Wave-33 typed-array foundation: native `Uint8Array` construction API
/// for `TextEncoder` and friends. The JS-visible constructors stay owned
/// by [`builtin_reflect_proxy`]; this module owns the native layer.
mod builtin_typedarray;

mod builtin_json;

// __BOWSER_MODULES__
mod vm;
/// [`OwnDescriptor`] is the Phase-B test-harness reset surface: it lets the
/// test262 runner snapshot and compare own-property descriptors natively
/// instead of evaluating generated-JS `Object.getOwnPropertyDescriptor`
/// calls. [`Property`] and [`Str`] are re-exported for the same consumer
/// (native repair writes and key scans).
pub use vm::{OwnDescriptor, ScriptHandle, Vm, VmError};
mod ast;
mod builtin_error_function;
mod builtin_object_array;

mod parser;

mod opcode;

mod compiler;

/// Web Animations (WAAPI) surface skeleton (w81): `Element.animate()`
/// plus the animation-state registry worker B's keyframe-effect
/// engine plugs into. Value application is NOT implemented here yet
/// (see `animation::apply_animations`); the `getComputedStyle` hooks
/// for it are wired in `bindings.rs`, after the transition hook.
mod animation;
mod bindings;
/// `AbortController`/`AbortSignal` roots: each page context owns
/// controller/signal objects whose `abort()` fans out to listeners
/// (see `bindings_abort`).
mod bindings_abort;
/// ARIA reflection accessors on the shared element prototype (see
/// `bindings_aria`).
mod bindings_aria;
/// `Blob` construction, `slice`/`text`/`arrayBuffer` reads, and
/// object-URL-adjacent part collection (see `bindings_blob`).
mod bindings_blob;
/// `BroadcastChannel` cross-document messaging bindings.
mod bindings_broadcast;
/// `<canvas>` 2D context bindings: `getContext("2d")` records
/// commands into the paint-side registry (see `bowser_paint::canvas`).
mod bindings_canvas;
/// `navigator.clipboard`: copy/paste text through a per-context buffer
/// with promise-like thenables (see `bindings_clipboard`).
mod bindings_clipboard;
/// `console.assert`/`dir`/`trace`: text records rendered through `console.log`
/// or `console.warn` (see `bindings_console_assert`).
mod bindings_console_assert;
/// `console.group`/`groupCollapsed`/`groupEnd`: indented log grouping.
mod bindings_console_groups;
/// `console.table`: tabular console output rendered via `console.log`
/// (see `bindings_console_table`).
mod bindings_console_table;
/// `console.count`/`time`: label counters and timers rendered via `console.log`
/// (see `bindings_console_timing`).
mod bindings_console_timing;
/// `crypto.getRandomValues`/`randomUUID`: CSPRNG-backed WebCrypto
/// surface over `bowser_net::crypto` (see `bindings_crypto`).
mod bindings_crypto;
/// `CSS.escape`: serialize a string as a CSS identifier, added to the
/// realm's existing `CSS` namespace object (see `bindings_css_escape`).
mod bindings_css_escape;
/// `CSS.registerProperty`: validated custom-property registration with a
/// per-realm registry (see `bindings_css_register`).
mod bindings_css_register;
/// `customElements` registry and lifecycle callback delivery (see
/// `bindings_custom_el`).
mod bindings_custom_el;
/// `Element.dataset` and its `DOMStringMap` view (see `bindings_dataset`).
mod bindings_dataset;
/// `HTMLDialogElement` interface object: brand-checked `instanceof` and
/// dialog methods delegating to the engine state machine (see `bindings_dialog`).
mod bindings_dialog;
/// `DOMException` global with legacy name/code table.
mod bindings_dom_exception;
mod bindings_dom_extras;
/// `Element.toggleAttribute` and `insertAdjacentHTML` using the engine’s
/// fragment parser (see `bindings_dom_extras`).
mod bindings_dom_implementation;
/// `DOMParser.parseFromString`: parses HTML into a detached
/// document and hands back descriptor objects reading from it (see
/// `bindings_dom_parse`).
mod bindings_dom_parse;
/// `DOMRect`/`DOMRectReadOnly` geometry objects.
mod bindings_dom_rect;
/// `DataTransfer`/`DataTransferItem(List)`: the HTML drag data store
/// (see `bindings_dtl`).
mod bindings_dtl;
/// `TextEncoder`/`TextDecoder` per the WHATWG Encoding Standard, installed
/// on the page global next to the URL bindings.
mod bindings_element_reflection;
mod bindings_encoding;
/// `Event`/`CustomEvent` constructors producing the same wrapped-event
/// object shape the DOM event machinery already uses
/// (see `bindings_event`).
mod bindings_event;
/// `EventSource` (server-sent events) client with worker-backed streaming
/// delivery (see `bindings_eventsource`).
mod bindings_eventsource;
/// `File` and `FileReader`: blob-backed file objects and async reads.
mod bindings_file;
/// Web `FormData`: name/value pairs, copy-on-construct form walks,
/// and the full iteration surface (see `bindings_form_data`).
mod bindings_form_data;
/// Fullscreen API: `requestFullscreen`/`exitFullscreen` and the
/// `fullscreenchange` listener surface (see `bindings_fullscreen`).
mod bindings_fullscreen;
/// IndexedDB throw-not-implemented stub surface: `indexedDB.open` /
/// `deleteDatabase` hand back requests that always fail with a
/// `NotSupportedError`-shaped error event (see `bindings_idb`).
mod bindings_idb;
/// `requestIdleCallback`/`cancelIdleCallback`: zero-delay one-shot
/// timers on the shared timer heap, with an `IdleDeadline` object per
/// fire (see `bindings_idle`).
mod bindings_idle;
/// `createImageBitmap()` and the `ImageBitmap` interface, backed by the
/// shared image decoder (see `bindings_image_bitmap`).
mod bindings_image_bitmap;
/// Text-input selection: `setSelectionRange`/`select` and the three
/// selection accessors on the shared element prototype (see
/// `bindings_input_selection`).
mod bindings_input_selection;
/// `IntersectionObserver`: the observe/unobserve/disconnect/
/// takeRecords surface over the DOM crate's threshold evaluator
/// (no geometry, no deliveries in v1 — see `bindings_intersection`).
mod bindings_intersection;
/// `KeyboardEvent`/`FocusEvent`/`InputEvent`: the UI Events (§5)
/// constructor trio completing the engine's event-constructor set
/// (see `bindings_keyboard_events`).
mod bindings_keyboard_events;
/// `window.matchMedia` and the `MediaQueryList` objects it returns:
/// live `matches`/`media` getters plus legacy and modern listener
/// surfaces, re-evaluating the query through the css crate's own
/// media-query parser (see `bindings_media`).
mod bindings_media;
/// `MessageChannel`/`MessagePort`: port pairs with structured-clone
/// message payloads, timer-queue delivery, and a deep-clone copy per
/// message (see `bindings_messagechannel`).
mod bindings_messagechannel;
/// `MutationObserver` over the DOM crate's record registry
/// (see `bindings_mutation_obs`).
mod bindings_mutation_obs;
/// Navigator detail properties (`hardwareConcurrency`, `deviceMemory`,
/// `language(s)`, `onLine`, `userAgentData`) on the base page object.
mod bindings_navigator_details;
/// `URL.createObjectURL`/`revokeObjectURL`: the per-document object-URL
/// registry over blob identities (see `bindings_object_url`).
mod bindings_object_url;
/// User Timing: `performance.mark`/`measure`/`getEntries*`.
mod bindings_performance;
mod bindings_performance_observer;
/// `Range` plus a v1 single-range `Selection`: the full DOM range
/// surface over the `bowser_dom` range core, with `document.createRange`
/// and `window.getSelection` hooks (see `bindings_range`).
mod bindings_range;
mod bindings_readablestream;
/// `ResizeObserver`: observe an element's content-box/border-box size,
/// delivering entries on the shared timer heap after layout settles
/// (see `bindings_resize`).
mod bindings_resize;
/// Static `Response` factories (`error`, `json`, `redirect`) layered on the
/// page realm's existing synthetic response machinery.
mod bindings_response_static;
/// `navigator.sendBeacon`: a boolean-returning keepalive POST built on the
/// realm's own `fetch` native (see `bindings_sendbeacon`).
mod bindings_sendbeacon;
mod bindings_storage;
/// `navigator.storage` (`StorageManager`) surface: quota/usage estimate,
/// persistence queries and an explicit unsupported `getDirectory()`.
mod bindings_storage_manager;
/// CSS Typed OM page surface (`CSSUnitValue`, `CSSKeywordValue`, …).
mod bindings_typed_om;
/// `WebGLRenderingContext` stub surface: constants, state recording and
/// `canvas.getContext("webgl")` (see `bindings_webgl`).
mod bindings_webgl;
/// `WebSocket` (RFC 6455) client with worker-backed frames.
mod bindings_websocket;
/// Storage, history (including the [`JsHistoryOp`] queue drained by the
/// embedder's tab mirror), and fetch-`Response` extensions.
pub use bindings_storage::{JsHistoryOp, take_pending_history_ops};
mod bindings_timers;
/// `TreeWalker`/`NodeIterator`/`createNodeIterator`/`createTreeWalker`
/// traversal over the document arena (see `bindings_treewalk`).
mod bindings_treewalk;
/// `XMLHttpRequest`: the classic sync-surface, async-poll engine
/// binding — open/send/setRequestHeader/getAllResponseHeaders plus
/// the full readyState event chain, delivered on a background
/// worker thread through the event loop's task runner (see
/// `bindings_xhr`).
mod bindings_xhr;

mod bindings_url;
/// `URLPattern`: URL pattern matching and named path captures.
mod bindings_urlpattern;
/// Host-owned document visibility and focus state.
mod bindings_visibility;
/// `navigator.locks` Web Locks API (see `bindings_web_locks`).
mod bindings_web_locks;
/// `XMLSerializer`: serialize a live DOM node back into XML syntax.
mod bindings_xml;
/// Clock-at-read CSS Transitions engine for discrete properties
/// (w80): [`transition::apply_transitions`] is hooked into the parse
/// shim's `getComputedStyle`, where WPT testharness scripts run.
mod transition;
/// Viewport scroll state shared with the embedder: [`ScrollState`] is the
/// tab's scroll offset (and its content-bound maximum), [`share_scroll_state`]
/// attaches it to a page's web APIs so `window.scrollTo` and friends
/// operate on the tab's offset, and [`take_scroll_into_view_request`]
/// drains pending `scrollIntoView()` targets for the embedder to resolve
/// against the layout tree. [`ElementScrollStates`] is the per-element
/// counterpart for nested scroll containers, attached with
/// [`share_element_scroll_states`] so `Element.scrollTop`/`scrollLeft`
/// read and write the tab's per-container offsets. [`share_layout_tree`]
/// publishes the latest layout tree so the CSSOM View geometry getters
/// (`offsetWidth`, `offsetParent`, ...) measure against real layout.
pub use bindings::{
    ActionItem, ActionItemKind, ActionOrigin, ActionSource, ActionSourceKind, ContextId,
    ElementScrollStates, LayoutEnsurer, ParseShimGuard, PendingSmoothScroll, PointerMouseKind,
    ScrollBehavior, ScrollIntoViewAlign, ScrollIntoViewRequest, ScrollState, TestDriverAction,
    TestDriverActionSequence, TestDriverRequest, clear_layout_tree, drain_page_microtasks,
    font_load_generation, inject_font_load_completion, install_parse_document_shim, layout_ensurer,
    pump_animation_frame, pump_page_event_loop, pump_page_event_loop_with_budget,
    set_layout_ensurer, set_parse_shim_document_url, share_completed_image_loads, share_cookie_jar,
    share_element_scroll_states, share_font_cache, share_layout_tree, share_scroll_state,
    take_pending_element_smooth_scroll, take_pending_font_load_generation,
    take_pending_font_load_invalidation, take_pending_smooth_scroll, take_scroll_into_view_request,
    take_testdriver_requests, web_apis_context_registered, web_apis_now_ms,
};
/// Out-of-VM animation-frame driver: the headless pump's entry point for
/// firing `requestAnimationFrame` callbacks from outside the JS engine.
pub use bindings_timers::pump_animation_frame_in_vm;
mod builtin_regexp;
mod builtin_string_number;
mod module_loader;
mod normalize;
/// ES module loading: [`ModuleLoader`] and [`ModuleError`].
///
/// The loader's internals (module map, linking, source rewriting) stay
/// crate-private; this namespace exposes exactly what an embedder needs:
/// construct a [`ModuleLoader`], optionally pre-register sources with
/// [`ModuleLoader::add_source`] or disable the network fallback with
/// [`ModuleLoader::set_allow_net`], then fetch, link, and evaluate with
/// [`ModuleLoader::load`] or [`ModuleLoader::load_source`]. All failures
/// surface as [`ModuleError`].
pub mod modules {
    pub use super::module_loader::{ModuleError, ModuleLoader};
}
mod regex_engine;
