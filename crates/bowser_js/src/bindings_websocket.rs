//! `WebSocket`: the RFC 6455 client surface, as a `bowser_js` bindings
//! island.
//!
//!
//! # What is real
//!
//! * `new WebSocket(url, protocols?)` resolves the URL against the
//!   context's base URL, applies the spec's `http:`→`ws:` /
//!   `https:`→`wss:` scheme rewrite, validates the `protocols` argument
//!   (string or sequence of strings, HTTP tokens, no duplicates —
//!   `SyntaxError` otherwise), mints an instance in `CONNECTING`, and
//!   hands the connection to a worker thread.
//! * The opening handshake is the real RFC 6455 §4.1 exchange, built and
//!   validated by [`bowser_net::websocket`]: `handshake_request` /
//!   `parse_handshake_response` (which checks the status line,
//!   `Upgrade`/`Connection` tokens, `Sec-WebSocket-Accept` against
//!   [`accept_key`](bowser_net::websocket::accept_key), and rejects any
//!   unrequested extension or subprotocol). Nothing about the handshake
//!   is re-derived here.
//! * `wss:` is a real TLS connection through [`bowser_net::tls`]
//!   (`TlsConnection::connect`), with the same certificate verification
//!   the fetch stack uses. Not a stub, not `http`.
//! * The frame layer is [`encode_client_frame`] (masked, minimal length
//!   encoding) and [`decode_frame`] (unmasked-server-frame rule, RSV
//!   rejection, control-frame rules, 16 MiB frame cap) plus
//!   [`MessageAssembler`] for fragmented messages and their 64 MiB
//!   cumulative cap. Ping is answered with Pong, Close is parsed with
//!   [`parse_close_payload`] and echoed, and the close handshake is
//!   tracked so `wasClean` means what it says.
//! * `send(string | ArrayBuffer | TypedArray | Blob)` (text vs binary
//!   frame, `data`-exact), `close(code?, reason?)` with the spec's code
//!   and 123-byte-reason validation, `readyState`, `url`, `protocol`,
//!   `extensions`, `bufferedAmount`, `binaryType`, the
//!   `onopen`/`onmessage`/`onerror`/`onclose` attributes *and*
//!   `addEventListener`/`removeEventListener`, and the four `readyState`
//!   constants on both the interface object and its prototype.
//!
//! # Transport: a worker thread, shared through a mutex pair
//!
//! A connection is a blocking socket, so it lives on its own
//! `std::thread` (2 MiB stack, named `bowser-websocket-N`). That thread
//! dials, runs TLS when the URL is `wss:`, performs the handshake, and
//! then loops: flush queued outbound frames, read with a
//! [`READ_POLL_MS`] read timeout, decode frames, publish wire events.
//!
//! The socket is shared with the page thread through
//! `Mutex<Option<Conn>>` so `send()` can write immediately instead of
//! waiting for the worker's next wake-up: `send()` appends the encoded
//! frame to a bounded outbound queue and then *tries* the socket lock —
//! when the worker is not mid-read (the common case between messages) the
//! frame is on the wire before `send()` returns; otherwise the worker
//! writes it at its next wake-up, at most [`READ_POLL_MS`] later. The
//! page thread never blocks on the socket lock (it is a `try_lock`), so a
//! silent peer cannot stall script.
//!
//! Cancellation is an `AtomicBool`; the worker re-checks it before every
//! read and every flush, and the read timeout is what turns a blocking
//! read into a poll so `close()` is noticed even while the peer is
//! silent.
//!
//! # Completion delivery: a self-arming poll timer
//!
//! The worker cannot touch the heap. It publishes [`WireEvent`]s into a
//! `Mutex`-guarded queue shared with the host, and a
//! [`POLL_INTERVAL_MS`]-millisecond timer on the page's event loop drains
//! that queue into real dispatches. There is one poll per connection,
//! re-arming until the worker reports itself finished and the queue is
//! empty. `EventLoop::has_pending_work()` therefore stays true for as
//! long as a socket is live, which is what keeps a headless pump running.
//!
//! [`try_run_websocket_task`] is the delivery point the embedder chains
//! into `BindingRunner::try_run_task`.
//!
//! # Storage and GC
//!
//! Rust-side state holds **no `Gc` handles**: [`WsHost`] stores ids,
//! timers, `Arc<Shared>` and the close bookkeeping, and a live instance is
//! rooted through a hidden dense array on a holder object hanging off the
//! page global (the `bindings_xhr` / `bindings_eventsource` shape). At
//! fire time the instance is recovered by scanning that array for its
//! hidden id, and unrooted once the connection has closed.
//!
//! Event objects are plain inert objects carrying the fields page code
//! reads (`type`, `target`, `currentTarget`, `bubbles`, `cancelable`,
//! `isTrusted`, `eventPhase`, plus `data`/`origin`/`lastEventId`/`source`
//! /`ports` on messages and `code`/`reason`/`wasClean` on closes) — the
//! engine's real event wrappers are private to `bindings.rs`, so no
//! `preventDefault`/`stopPropagation` machinery is reachable here. Same
//! divergence the `bindings_xhr` and `bindings_eventsource` islands
//! document.
//!
//! # Caps
//!
//! * [`MAX_CONCURRENT_SOCKETS`] = 16 live sockets per context; the 17th
//!   construction throws `TypeError`. Browsers cap per-origin
//!   connections too, just at a different number.
//! * [`MAX_MESSAGE_BYTES`] = 16 MiB of assembled message delivered to
//!   script; a larger message fails the connection with 1009. (The
//!   assembler's own cap is 64 MiB — this one bounds what a page can
//!   force onto the heap in one event.)
//! * [`MAX_SEND_BYTES`] = 16 MiB per `send()` (one frame, so the frame
//!   codec's own cap applies); [`MAX_OUTBOUND_BYTES`] = 16 MiB of queued
//!   unsent frames.
//! * [`MAX_QUEUED_EVENTS`] = 1024 events buffered between the worker and
//!   the poll; past that the worker drops the *newest* event and bumps a
//!   counter (it must never block, and starving the poll of the oldest
//!   events would reorder the stream).
//! * [`MAX_LISTENERS_PER_TYPE`] = 64 listeners per event type; extras are
//!   silently ignored (an allocation bound, not a DOM rule).
//! * [`MAX_HEAD_BYTES`] = 16 KiB for the handshake response head, and
//!   [`MAX_PROTOCOLS`] = 16 entries in the `protocols` argument.
//!
//! # Divergences
//!
//! * **No subprotocol is offered.** The wire layer
//!   ([`handshake_request`]) deliberately sends no
//!   `Sec-WebSocket-Protocol`, and `parse_handshake_response` rejects a
//!   response that selects one. `protocols` is therefore validated per
//!   spec and then dropped, and `protocol` always reads `""`. Offering
//!   one would need a seam in `bowser_net`; this island does not fork the
//!   handshake to get it.
//! * `extensions` is always `""`: nothing is negotiated and RSV bits are
//!   rejected in both directions, so `permessage-deflate` is unavailable.
//! * No `Origin` header is sent (the wire layer's documented choice:
//!   origin checking is a browser policy decision). A server that gates on
//!   `Origin` sees none, and no `SecurityError` path exists.
//! * `bufferedAmount` counts the bytes still sitting in this module's
//!   outbound queue. Bytes already handed to the kernel are not visible
//!   here, so a `bufferedAmount` of 0 does not mean "acknowledged by the
//!   peer".
//! * A message is delivered as one event after reassembly; there is no
//!   streaming of partial messages (the spec does not require it either).
//! * `binaryType` is honoured (`"blob"` and `"arraybuffer"`): a binary
//!   message arrives as a real `Blob` when the realm has one (through
//!   `bindings_blob`'s payload seam) and falls back to an `ArrayBuffer`
//!   when it does not. Unlike a browser, the default `"blob"` therefore
//!   degrades to `ArrayBuffer` in a realm without `Blob` instead of
//!   throwing.
//! * `send()` on a `CONNECTING` socket throws `InvalidStateError`, and so
//!   does `send()` on a `CLOSING`/`CLOSED` one; `close()` during
//!   `CONNECTING` fails the connection without first firing `open`.
//! * Text frames are validated as UTF-8 at delivery; invalid bytes fail
//!   the connection with 1007 (RFC 6455 §5.6) rather than being replaced.
//! * The close handshake gets [`CLOSE_GRACE_MS`] to complete after
//!   `close()`; a peer that never answers is dropped with 1006.
//! * `url`/`protocol`/`readyState`/`extensions`/`binaryType` are
//!   prototype accessors, so page script cannot forge or drift the state
//!   every native reads (the accessors' setters are the module's
//!   readonly twin).
//!
//! # Wiring
//!
//! This is an island: `bindings.rs` must (1) `install_websocket(heap,
//! global, ContextId(id), apis.event_loop.clone(), apis.invoker.clone())`
//! from `install_web_apis_inner`, (2) call
//! `remove_websocket_context(id)` from `remove_context`, and (3) chain
//! `try_run_websocket_task(heap, ctx, &task)` into `BindingRunner`'s
//! `Task::FireTimer` dispatch. `lib.rs` needs `mod bindings_websocket;`.
//! Nothing else is required.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bowser_net::tls::{TlsConfig, TlsConnection};
use bowser_net::websocket::{MessageAssembler, Opcode, WsError, WsUrl};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_accessor, def_native, err_type,
    with_temp_root,
};
use crate::builtin_object_array::is_callable;
use crate::builtin_reflect_proxy::{js_num, new_native_constructor};
use crate::event_loop::{ConsoleLevel, EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden property on the page global holding this module's holder object:
/// an ordinary object whose hidden dense [`OPEN_KEY`] array roots every
/// live `WebSocket`.
const WS_HOLDER_KEY: &str = "\u{0}bowser:websocket";
/// The holder's own context id (a cross-check for stale holders).
const HOLDER_CTX_KEY: &str = "\u{0}bowser:websocket-holder-ctx";
/// The holder's dense array of rooted instances.
const OPEN_KEY: &str = "\u{0}bowser:websocket-open";
/// Instance: hidden socket id.
const WS_ID_KEY: &str = "\u{0}bowser:websocket-id";
/// Instance: hidden `readyState` (`0` CONNECTING … `3` CLOSED).
const WS_STATE_KEY: &str = "\u{0}bowser:websocket-state";
/// Instance: hidden serialized URL (the `url` getter's answer).
const WS_URL_KEY: &str = "\u{0}bowser:websocket-url";
/// Instance: hidden `binaryType` (`"blob"` or `"arraybuffer"`).
const WS_BINARY_TYPE_KEY: &str = "\u{0}bowser:websocket-binary-type";
/// Instance: per-type listener array prefix (suffixed with the event type).
const LISTENERS_KEY_PREFIX: &str = "\u{0}bowser:websocket-l:";
/// Instance: per-type `on<event>` attribute prefix.
const ON_KEY_PREFIX: &str = "\u{0}bowser:websocket-on:";

/// `readyState` values, per the WebSocket interface.
const CONNECTING: i32 = 0;
const OPEN: i32 = 1;
const CLOSING: i32 = 2;
const CLOSED: i32 = 3;

/// The event types this module fires. `addEventListener` accepts any type
/// (the DOM does), but only these ever dispatch.
const EVENT_TYPES: [&str; 4] = ["open", "message", "error", "close"];

/// Callback ids start here so they cannot collide with timers, microtasks,
/// or another island's task space. Every `0x?000_0000` base below `0xF5` is
/// taken (idle `0x4`, abort `0x5`, idb `0x6`, resize `0x7`, blob `0x8`,
/// xhr `0x9`, intersection `0xA`, subtle `0xB`, messagechannel `0xC`,
/// stream `0xD`, file `0xE1`, eventsource `0xF1`, web locks `0xF2`,
/// broadcast `0xF4`), so this module claims `0xF500_0000`.
pub const FIRST_WEBSOCKET_CALLBACK_ID: u32 = 0xF500_0000;

/// Live sockets per context.
pub const MAX_CONCURRENT_SOCKETS: usize = 16;

/// Largest payload one `send()` may hand to the frame codec.
pub const MAX_SEND_BYTES: usize = 16 * 1024 * 1024;

/// How often the poll timer drains the worker's queue, in milliseconds.
const POLL_INTERVAL_MS: u64 = 4;

/// Socket read timeout. It turns the worker's blocking read into a poll,
/// so a cancel (or a queued `send()`) is noticed within this interval.
const READ_POLL_MS: u64 = 20;

/// Dial deadline. `std`'s `TcpStream::connect` has none, so the worker
/// resolves and connects with [`TcpStream::connect_timeout`] instead.
const CONNECT_TIMEOUT_MS: u64 = 10_000;

/// How long the close handshake may take after `close()` before the worker
/// drops the socket and reports 1006.
const CLOSE_GRACE_MS: u64 = 5_000;

/// Handshake response head cap.
const MAX_HEAD_BYTES: usize = 16 * 1024;

/// Events buffered between the worker and the poll.
const MAX_QUEUED_EVENTS: usize = 1024;

/// Bytes of assembled message handed to script in one `message` event.
/// The assembler's own cap is 64 MiB; this bounds what one event can force
/// onto the heap.
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Unsent bytes buffered in the outbound queue.
const MAX_OUTBOUND_BYTES: usize = 16 * 1024 * 1024;

/// Listeners per event type per instance.
const MAX_LISTENERS_PER_TYPE: usize = 64;

/// Entries accepted in the `protocols` argument.
const MAX_PROTOCOLS: usize = 16;

/// RFC 6455 §5.5.1 caps a close reason at 123 bytes (125 minus the code).
const MAX_CLOSE_REASON_BYTES: usize = 123;

/// Worker thread stack.
const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Wire-level types: what a worker publishes for the poll to dispatch
// ---------------------------------------------------------------------------

/// One event a worker produces, in stream order. Pure data (no heap
/// handles), so it crosses the thread boundary and waits in the queue.
#[derive(Clone, Debug)]
enum WireEvent {
    /// The handshake was accepted: the connection is live.
    Open,
    /// One complete message after reassembly.
    Message {
        /// `true` for a Text frame (payload already UTF-8 validated),
        /// `false` for Binary.
        text: bool,
        data: Vec<u8>,
    },
    /// The peer sent a Close frame (or we finished the close handshake).
    Closed {
        code: u16,
        reason: String,
        was_clean: bool,
    },
    /// The connection failed. Reported as an `error` event followed by a
    /// `close` event carrying `code` and `was_clean: false`.
    Failure { code: u16, reason: String },
}

/// The worker ⇄ host handoff for one socket.
#[derive(Default)]
struct Shared {
    /// Encoded frames the page enqueued and the worker has not written.
    outbound: Mutex<VecDeque<Vec<u8>>>,
    /// Bytes sitting in `outbound` (the `bufferedAmount` answer).
    outbound_bytes: AtomicUsize,
    /// Events the worker produced and the poll has not drained yet.
    events: Mutex<VecDeque<WireEvent>>,
    /// Set once the worker has nothing more to publish.
    finished: AtomicBool,
    /// Set by teardown: the worker must stop at its next wake-up.
    cancel: AtomicBool,
    /// Set by `close()`: the worker is in the close handshake and must
    /// treat the peer's Close as the end rather than echoing a new one.
    close_requested: AtomicBool,
    /// Events dropped because the queue was full, for the host console.
    dropped: Mutex<usize>,
}

impl Shared {
    /// Publish one event, unless the connection was cancelled. Never
    /// blocks and never grows past [`MAX_QUEUED_EVENTS`]: past the cap the
    /// *newest* event is dropped, because dropping the oldest would
    /// reorder the stream the page already sees.
    fn publish(&self, ev: WireEvent) {
        let mut q = match self.events.lock() {
            Ok(q) => q,
            Err(_) => return,
        };
        if q.len() >= MAX_QUEUED_EVENTS {
            if let Ok(mut d) = self.dropped.lock() {
                *d += 1;
            }
            return;
        }
        q.push_back(ev);
    }

    /// Queue one already-encoded frame for the worker to write.
    fn enqueue_frame(&self, frame: Vec<u8>) -> bool {
        let mut q = match self.outbound.lock() {
            Ok(q) => q,
            Err(_) => return false,
        };
        if self.outbound_bytes.load(Ordering::SeqCst) + frame.len() > MAX_OUTBOUND_BYTES {
            return false;
        }
        self.outbound_bytes.fetch_add(frame.len(), Ordering::SeqCst);
        q.push_back(frame);
        true
    }

    /// Take everything queued for writing.
    fn take_outbound(&self) -> Vec<Vec<u8>> {
        let mut q = match self.outbound.lock() {
            Ok(q) => q,
            Err(_) => return Vec::new(),
        };
        let out: Vec<Vec<u8>> = q.drain(..).collect();
        for f in &out {
            self.outbound_bytes.fetch_sub(f.len(), Ordering::SeqCst);
        }
        out
    }

    /// Mark the worker done, so the poll knows an empty queue means "close".
    fn finish(&self) {
        self.finished.store(true, Ordering::SeqCst);
    }

    /// Take everything queued for dispatch.
    fn drain(&self) -> Vec<WireEvent> {
        match self.events.lock() {
            Ok(mut q) => q.drain(..).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Take (and reset) the dropped-event counter.
    fn take_dropped(&self) -> usize {
        match self.dropped.lock() {
            Ok(mut d) => std::mem::take(&mut *d),
            Err(_) => 0,
        }
    }

    /// Whether the worker has finished and its queue is empty.
    fn idle_and_finished(&self) -> bool {
        if !self.finished.load(Ordering::SeqCst) {
            return false;
        }
        match self.events.lock() {
            Ok(q) => q.is_empty(),
            Err(_) => true,
        }
    }
}

/// The established socket. Both arms expose the same four operations, so
/// the worker does not care whether the URL was `ws:` or `wss:`.
enum Conn {
    Plain(TcpStream),
    Tls(Box<TlsConnection>),
}

impl Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(s) => s.read(buf),
            Conn::Tls(s) => s.read(buf),
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self {
            Conn::Plain(s) => s.write_all(buf),
            // `TlsConnection::write` returns the number of plaintext bytes
            // consumed and always takes the whole slice on success.
            Conn::Tls(s) => s.write(buf).map(|_| ()),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Conn::Plain(s) => s.flush(),
            Conn::Tls(_) => Ok(()),
        }
    }

    fn set_read_timeout(&mut self, timeout: Option<Duration>) -> std::io::Result<()> {
        match self {
            Conn::Plain(s) => s.set_read_timeout(timeout),
            Conn::Tls(s) => s.set_read_timeout(timeout),
        }
    }
}

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// One live socket as the host tracks it. Holds no `Gc` handles: the
/// instance is rooted in the holder's [`OPEN_KEY`] array and recovered by
/// [`WS_ID_KEY`] at fire time.
struct Socket {
    /// The armed delivery poll.
    timer: TimerId,
    /// Shared with the worker.
    shared: Arc<Shared>,
    /// The socket, shared with the worker so `send()` can write without
    /// waiting for a wake-up. `None` once the worker dropped it.
    conn: Arc<Mutex<Option<Conn>>>,
}

/// What the page thread has decided about the close handshake.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Closing {
    /// No `close()` yet.
    Open,
    /// `Close` frame written; waiting for the peer's answer.
    Sent,
    /// The `close` event has already been dispatched (or is queued), so
    /// nothing further may be delivered.
    Done,
}

/// Per-page WebSocket state, keyed by context id.
struct WsHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Poll callback → socket.
    sockets: HashMap<u32, Socket>,
    /// Instance id → its poll callback (so `close()` finds the worker).
    by_id: HashMap<u32, u32>,
    /// Instance id → close-handshake bookkeeping.
    closing: HashMap<u32, Closing>,
    next_id: u32,
    next_callback: u32,
}

impl WsHost {
    /// Next instance id (dense, never reused).
    fn next_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = id.wrapping_add(1);
        id
    }

    /// Next callback id in this module's space; wraps back to
    /// [`FIRST_WEBSOCKET_CALLBACK_ID`] at the u32 ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        // Timer ids live in the low half of the u32 space (`TimerId` uses
        // the high bit for its "cancelled" marker), so wrap at 2^31 rather
        // than at 2^32. Every other island uses the same convention.
        self.next_callback = if id == 0x7FFF_FFFF {
            FIRST_WEBSOCKET_CALLBACK_ID
        } else {
            id + 1
        };
        id
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, WsHost>> = RefCell::new(HashMap::new());
}

// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install the `WebSocket` constructor and its prototype on the page's
/// global object.
///
/// `event_loop` carries the delivery polls; `invoker` runs the registered
/// listeners. The argument list matches
/// [`install_eventsource`](crate::bindings_eventsource::install_eventsource).
// WIRING: called from `install_web_apis_inner` in bindings.rs (see the
// module docs).
pub fn install_websocket(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: an ordinary object whose hidden dense array roots every
    // live instance (reachable from the global, so everything under it
    // survives collections).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let open = heap.new_dense_array()?;
        heap.define_property_str(holder, OPEN_KEY, Property::data(Value::Object(open)))?;
        heap.define_property_str(
            holder,
            HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(global, WS_HOLDER_KEY, Property::data(Value::Object(holder)))?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            WsHost {
                event_loop,
                invoker,
                global,
                sockets: HashMap::new(),
                by_id: HashMap::new(),
                closing: HashMap::new(),
                next_id: 0,
                next_callback: FIRST_WEBSOCKET_CALLBACK_ID,
            },
        );
    });

    // The constructor: a native ctor (so `IsConstructor` holds and `new`
    // reaches it through `active_new_target`), plus the prototype holding
    // every accessor and method.
    let ctor = new_native_constructor(heap, "WebSocket", n_websocket_ctor, 1)
        .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            def_native(heap, proto, "send", n_send)?;
            def_native(heap, proto, "close", n_close)?;
            def_native(heap, proto, "addEventListener", n_add_listener)?;
            def_native(heap, proto, "removeEventListener", n_remove_listener)?;
            def_accessor(heap, proto, "readyState", n_ready_state_get, n_readonly_set)?;
            def_accessor(heap, proto, "url", n_url_get, n_readonly_set)?;
            def_accessor(heap, proto, "protocol", n_protocol_get, n_readonly_set)?;
            def_accessor(heap, proto, "extensions", n_extensions_get, n_readonly_set)?;
            def_accessor(
                heap,
                proto,
                "bufferedAmount",
                n_buffered_get,
                n_readonly_set,
            )?;
            def_accessor(
                heap,
                proto,
                "binaryType",
                n_binary_type_get,
                n_binary_type_set,
            )?;
            for ty in EVENT_TYPES {
                let (get, set) = handler_pair(ty);
                def_accessor(heap, proto, handler_name(ty), get, set)?;
            }
            // WebIDL constants live on both the interface object and its
            // prototype, non-writable and non-configurable but enumerable.
            define_constants(heap, ctor)?;
            define_constants(heap, proto)?;
            define_to_string_tag(heap, proto, "WebSocket")?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(global, "WebSocket", Property::data(Value::Object(ctor)))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// `CONNECTING`/`OPEN`/`CLOSING`/`CLOSED` as locked data properties.
fn define_constants(heap: &mut Heap, obj: Gc<Object>) -> Result<(), AllocError> {
    for (name, value) in [
        ("CONNECTING", CONNECTING),
        ("OPEN", OPEN),
        ("CLOSING", CLOSING),
        ("CLOSED", CLOSED),
    ] {
        heap.define_property_str(
            obj,
            name,
            Property {
                value: Value::Int(value),
                writable: false,
                enumerable: true,
                configurable: false,
            },
        )?;
    }
    Ok(())
}

/// The `on<type>` attribute name for an event type.
fn handler_name(ty: &str) -> &'static str {
    match ty {
        "open" => "onopen",
        "message" => "onmessage",
        "error" => "onerror",
        _ => "onclose",
    }
}

/// The `(getter, setter)` native pair for one event type.
fn handler_pair(ty: &str) -> (crate::value::NativeFn, crate::value::NativeFn) {
    fn get_open(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "open")
    }
    fn set_open(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "open", a)
    }
    fn get_msg(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "message")
    }
    fn set_msg(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "message", a)
    }
    fn get_err(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "error")
    }
    fn set_err(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "error", a)
    }
    fn get_close(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "close")
    }
    fn set_close(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "close", a)
    }
    match ty {
        "open" => (get_open, set_open),
        "message" => (get_msg, set_msg),
        "error" => (get_err, set_err),
        _ => (get_close, set_close),
    }
}

/// `proto[Symbol.toStringTag] = tag`: non-writable, non-enumerable,
/// configurable, under the real well-known symbol key.
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag_str = heap.alloc_str(tag)?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag_str),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// Tear down a context's WebSocket state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab closes.
/// Cancels every worker, clears every poll, and forgets the host. Safe for
/// a context that never installed WebSocket, and idempotent.
pub fn remove_websocket_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for socket in host.sockets.values() {
            host.event_loop.clear_timeout(socket.timer);
            socket.shared.cancel.store(true, Ordering::SeqCst);
        }
        let _ = host;
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids so the embedder's runner can chain this
/// after the other island dispatchers.
pub fn try_run_websocket_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    let ours = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .is_some_and(|h| h.sockets.contains_key(&callback))
    });
    if !ours {
        return false;
    }
    poll_socket(heap, ctx, callback);
    true
}

/// Run `f` against the calling context's [`WsHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut WsHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("WebSocket: context is gone"))
    })
}

/// The WebSocket holder object on the page global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx.0, |h| h.global)?;
    match heap.get_property(global, Wtf8::from_str(WS_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("WebSocket: context is gone")),
        },
        None => Err(err_type("WebSocket: context is gone")),
    }
}

/// The holder's [`OPEN_KEY`] array.
fn open_array(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let holder = holder_of(heap, ctx)?;
    match heap.get_property(holder, Wtf8::from_str(OPEN_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("WebSocket: context is gone")),
        },
        None => Err(err_type("WebSocket: context is gone")),
    }
}

/// Find the instance whose hidden id matches `id` by scanning the holder's
/// open array (the handle lives only in the heap, never in Rust state).
fn find_instance(heap: &Heap, ctx: ContextId, id: u32) -> Option<Gc<Object>> {
    let open = open_array(heap, ctx).ok()?;
    let len = heap.dense_len(open);
    for i in 0..len {
        let Some(Value::Object(inst)) = heap.dense_get(open, i) else {
            continue;
        };
        if read_hidden_int(heap, inst, WS_ID_KEY) == Some(id as i32) {
            return Some(inst);
        }
    }
    None
}

/// Drop an instance from the holder's open array (the dense store has no
/// in-place delete, so it is rebuilt without the entry).
fn unroot_instance(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>) -> Result<(), NativeError> {
    let open = open_array(heap, ctx)?;
    let len = heap.dense_len(open);
    let mut found = false;
    for i in 0..len {
        if let Some(Value::Object(o)) = heap.dense_get(open, i)
            && o == inst
        {
            found = true;
            break;
        }
    }
    if !found {
        return Ok(());
    }
    let fresh = heap.new_dense_array()?;
    for i in 0..len {
        if let Some(v) = heap.dense_get(open, i) {
            if let Value::Object(o) = v
                && o == inst
            {
                continue;
            }
            heap.dense_push(fresh, v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
    }
    let holder = holder_of(heap, ctx)?;
    heap.define_property_str(holder, OPEN_KEY, Property::data(Value::Object(fresh)))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(())
}

/// Root a live instance in the holder's open array.
fn root_instance(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>) -> Result<(), NativeError> {
    let open = open_array(heap, ctx)?;
    heap.dense_push(open, Value::Object(inst))
        .map_err(|_| NativeError::OutOfMemory)
}

// ---------------------------------------------------------------------------
// Instance construction and hidden-slot helpers
// ---------------------------------------------------------------------------

/// `new WebSocket(url, protocols?)`.
///
/// `url` is required and must parse (after the `http:`→`ws:` /
/// `https:`→`wss:` rewrite) as a `ws:`/`wss:` URL with no credentials and
/// no fragment — [`WsUrl::parse`] is the authority. `protocols` is
/// validated per spec (string or sequence, HTTP tokens, no duplicates, no
/// more than [`MAX_PROTOCOLS`]) and then dropped: nothing is offered on
/// the wire (see the module docs). The instance lands in `CONNECTING` and
/// the worker starts immediately.
fn n_websocket_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_context(heap, "WebSocket")?;
    let raw_url = match args.first().copied() {
        None | Some(Value::Undefined) => {
            return Err(err_type(
                "Failed to construct 'WebSocket': 1 argument required, but only 0 present.",
            ));
        }
        Some(v) => arg_to_string(heap, v)?,
    };
    let serialized = resolve_url(heap, ctx, &raw_url)?;
    read_protocols(heap, args.get(1).copied())?;

    let over_cap = host(ctx.0, |h| h.sockets.len() >= MAX_CONCURRENT_SOCKETS)?;
    if over_cap {
        return Err(err_type(format!(
            "WebSocket: this context already has {MAX_CONCURRENT_SOCKETS} sockets open"
        )));
    }

    let url = WsUrl::parse(&serialized)
        .map_err(|e| NativeError::SyntaxError(format!("Failed to construct 'WebSocket': {e}")))?;
    let id = host(ctx.0, |h| h.next_id())?;
    let proto = ctor_proto(heap);
    let inst = build_instance(heap, ctx, id, proto, &serialized)?;

    let shared = Arc::new(Shared::default());
    let conn: Arc<Mutex<Option<Conn>>> = Arc::new(Mutex::new(None));
    host(ctx.0, |h| {
        let poll = h.next_callback();
        let timer = h.event_loop.set_timeout(poll, POLL_INTERVAL_MS);
        h.sockets.insert(
            poll,
            Socket {
                timer,
                shared: Arc::clone(&shared),
                conn: Arc::clone(&conn),
            },
        );
        h.by_id.insert(id, poll);
        h.closing.insert(id, Closing::Open);
    })?;
    root_instance(heap, ctx, inst)?;
    spawn_worker(serialized, url, id, shared, conn);
    Ok(Value::Object(inst))
}

/// The realm id baked onto the constructor at install, reached through
/// `new.target` (a constructor call has no receiver to mine).
fn ctor_context(heap: &Heap, what: &str) -> Result<ContextId, NativeError> {
    let Some(Value::Object(ctor)) = crate::vm::active_new_target() else {
        return Err(err_type(format!(
            "{what}: constructor called without new.target (use new)"
        )));
    };
    match heap.get_property(ctor, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(ContextId(id as u32)),
            _ => Err(err_type(format!(
                "{what}: constructor called with invalid context"
            ))),
        },
        None => Err(err_type(format!(
            "{what}: constructor called without a context"
        ))),
    }
}

/// The prototype link for a construction: `new.target.prototype` when it
/// names an object (keeps `Reflect.construct` and subclasses honest), else
/// `None` (a bare heap's null-prototype shape).
fn ctor_proto(heap: &Heap) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    None
}

/// Resolve the URL against the context's base URL and apply the spec's
/// scheme rewrite (`http:`→`ws:`, `https:`→`wss:`). Returns the
/// serialization the worker dials and the `url` getter reports.
fn resolve_url(heap: &mut Heap, ctx: ContextId, raw: &str) -> Result<String, NativeError> {
    if raw.is_empty() {
        return Err(NativeError::SyntaxError(
            "Failed to construct 'WebSocket': The URL is empty.".to_string(),
        ));
    }
    let base = crate::bindings::web_apis(ctx).map(|apis| apis.borrow().base_url.clone());
    let parsed = bowser_url::parse(raw, base.as_ref()).map_err(|e| {
        NativeError::SyntaxError(format!("Failed to construct 'WebSocket': invalid URL: {e}"))
    })?;
    let _ = heap;
    let scheme = parsed.scheme();
    // `serialize_without_fragment` below would silently drop a fragment, so
    // the spec's refusal has to happen here, before serialization. The
    // credentials check is the wire layer's (`WsUrl::parse` keeps and
    // rejects them).
    if parsed.fragment().is_some() {
        return Err(NativeError::SyntaxError(
            "Failed to construct 'WebSocket': a fragment identifier is not allowed.".to_string(),
        ));
    }
    // The spec rewrites http(s) to ws(s) before validating; anything else
    // must already be ws/wss.
    let rewritten = match scheme {
        "http" => replace_scheme(&parsed, "ws"),
        "https" => replace_scheme(&parsed, "wss"),
        "ws" | "wss" => parsed.serialize_without_fragment(),
        other => {
            return Err(NativeError::SyntaxError(format!(
                "Failed to construct 'WebSocket': URL scheme '{other}' is not allowed."
            )));
        }
    };
    Ok(rewritten)
}

/// Swap a URL's scheme, keeping the rest of the serialization. Used for
/// the `http:`→`ws:` rewrite; the URL parser has already normalized
/// everything else, so replacing the prefix is exact.
fn replace_scheme(url: &bowser_url::Url, scheme: &str) -> String {
    let full = url.serialize_without_fragment();
    match full.find(':') {
        Some(i) => {
            let mut out = String::with_capacity(full.len() + 1);
            out.push_str(scheme);
            out.push_str(&full[i..]);
            out
        }
        None => full,
    }
}

/// Validate the `protocols` argument per WebIDL `(DOMString or sequence<
/// DOMString>)` and RFC 6455 §4.1: each entry must be an HTTP token
/// (`is_token`), entries must be unique, and there must be at most
/// [`MAX_PROTOCOLS`]. The list is discarded: nothing is offered on the
/// wire (see the module docs).
fn read_protocols(heap: &mut Heap, arg: Option<Value>) -> Result<(), NativeError> {
    let Some(arg) = arg else {
        return Ok(());
    };
    let mut seen: Vec<String> = Vec::new();
    match arg {
        Value::Undefined | Value::Null => return Ok(()),
        // A string is the single-protocol form.
        Value::Str(_) => {
            seen.push(arg_to_string(heap, arg)?);
        }
        Value::Object(o) if heap.get(o).kind == ObjectKind::Array => {
            let len = heap.dense_len(o);
            // A page-built array is not dense (the customElements lesson):
            // fall back to indexed reads when the dense store is empty.
            let elems = array_elems(heap, o, len);
            if elems.len() > MAX_PROTOCOLS {
                return Err(err_type(format!(
                    "WebSocket: at most {MAX_PROTOCOLS} protocols may be requested"
                )));
            }
            for v in elems {
                seen.push(arg_to_string(heap, v)?);
            }
        }
        Value::Object(_) => {
            return Err(err_type(
                "WebSocket: protocols must be a string or an array of strings",
            ));
        }
        // Any other primitive: WebIDL would stringify it as the
        // sequence-of-DOMString overload is not selected; browsers throw.
        _ => {
            return Err(err_type(
                "WebSocket: protocols must be a string or an array of strings",
            ));
        }
    }
    let mut names: Vec<String> = Vec::with_capacity(seen.len());
    for p in seen {
        if !is_http_token(p.as_bytes()) {
            return Err(NativeError::SyntaxError(format!(
                "Failed to construct 'WebSocket': The subprotocol '{p}' is not a valid token."
            )));
        }
        if names.iter().any(|n| n.eq_ignore_ascii_case(&p)) {
            return Err(NativeError::SyntaxError(format!(
                "Failed to construct 'WebSocket': The subprotocol '{p}' is duplicated."
            )));
        }
        names.push(p);
    }
    Ok(())
}

/// The elements of an array argument: the dense store when it is populated,
/// otherwise the indexed properties plus `length` (the shape a page-built
/// `["a", "b"]` literal actually has).
fn array_elems(heap: &Heap, arr: Gc<Object>, dense: u64) -> Vec<Value> {
    let mut out = Vec::new();
    if dense > 0 {
        for i in 0..dense {
            if let Some(v) = heap.dense_get(arr, i) {
                out.push(v);
            }
        }
        return out;
    }
    let len = match heap
        .get_property(arr, Wtf8::from_str("length"))
        .map(|p| p.value)
    {
        Some(Value::Int(n)) => n.max(0) as usize,
        Some(Value::Float(n)) if n.is_finite() && n > 0.0 => n as usize,
        _ => 0,
    };
    for i in 0..len.min(MAX_PROTOCOLS + 1) {
        let key = i.to_string();
        if let Some(p) = heap.get_property(arr, Wtf8::from_str(&key)) {
            out.push(p.value);
        }
    }
    out
}

/// Whether `bytes` is an HTTP token (RFC 9110 §5.6.2). Hand-rolled because
/// `bowser_net::http1::is_token` is `pub(crate)` to that crate.
fn is_http_token(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes.iter().all(|&b| {
            matches!(
                b,
                b'!' | b'#'
                    | b'$'
                    | b'%'
                    | b'&'
                    | b'\''
                    | b'*'
                    | b'+'
                    | b'-'
                    | b'.'
                    | b'^'
                    | b'_'
                    | b'`'
                    | b'|'
                    | b'~'
            ) || b.is_ascii_alphanumeric()
        })
}

/// Build one `WebSocket` in its `CONNECTING` state. The public members
/// live on the prototype; everything here is a hidden slot.
fn build_instance(
    heap: &mut Heap,
    ctx: ContextId,
    id: u32,
    proto: Option<Gc<Object>>,
    url: &str,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(obj, Value::Object(p));
        }
        def_hidden(heap, obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, obj, WS_ID_KEY, Value::Int(id as i32))?;
        def_hidden(heap, obj, WS_STATE_KEY, Value::Int(CONNECTING))?;
        let url_str = heap.alloc_str(url)?;
        def_hidden(heap, obj, WS_URL_KEY, Value::Str(url_str))?;
        let blob_type = heap.alloc_str("blob")?;
        def_hidden(heap, obj, WS_BINARY_TYPE_KEY, Value::Str(blob_type))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(obj)
}

/// A hidden (non-enumerable, non-configurable, engine-writable) data slot.
fn def_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        key,
        Property {
            value: val,
            writable: true,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(NativeError::from)
}

/// Overwrite one hidden slot (the slot already exists, so this is a plain
/// write with no shape transition).
fn set_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
    def_hidden(heap, obj, key, val)
}

/// Read a hidden int property, `None` when absent or not an int.
fn read_hidden_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Int(i) => Some(i),
            _ => None,
        },
        None => None,
    }
}

/// Read a hidden string property, `None` when absent or not a string.
fn read_hidden_str(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<String> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Str(s) => Some(s.as_wtf8().to_string()),
            _ => None,
        },
        None => None,
    }
}

/// The receiver's `(context, instance id)` off its hidden slots: the brand
/// check every native runs (the slots are engine-written and
/// non-configurable, so a forged plain object fails it).
fn brand(heap: &Heap, this: Value, what: &str) -> Result<(ContextId, u32), NativeError> {
    let Value::Object(o) = this else {
        return Err(err_type(format!("WebSocket.{what}: invalid receiver")));
    };
    let ctx = read_hidden_int(heap, o, CTX_KEY)
        .ok_or_else(|| err_type(format!("WebSocket.{what}: invalid receiver")))?;
    let id = read_hidden_int(heap, o, WS_ID_KEY)
        .ok_or_else(|| err_type(format!("WebSocket.{what}: invalid receiver")))?;
    Ok((ContextId(ctx as u32), id as u32))
}

/// The receiver's current `readyState`.
fn state_of(heap: &Heap, o: Gc<Object>) -> i32 {
    read_hidden_int(heap, o, WS_STATE_KEY).unwrap_or(CLOSED)
}

/// The readonly no-op setter every attribute pairs with: assignments are
/// silently ignored in sloppy mode and throw in strict mode (the
/// engine-wide `n_readonly_set` convention; that native is private to
/// `bindings.rs`, so this is the module's twin).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Attribute getters
// ---------------------------------------------------------------------------

/// `readyState`: `0` CONNECTING, `1` OPEN, `2` CLOSING, `3` CLOSED.
fn n_ready_state_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "readyState")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(Value::Int(state_of(heap, inst)))
}

/// `url`: the resolved serialization (already scheme-rewritten).
fn n_url_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "url")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(heap
        .get_property(inst, Wtf8::from_str(WS_URL_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `protocol`: always `""` — no subprotocol is offered, so none can be
/// selected (see the module docs).
fn n_protocol_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "protocol")?;
    let s = heap.alloc_str("")?;
    Ok(Value::Str(s))
}

/// `extensions`: always `""` — RSV bits are rejected in both directions,
/// so nothing can be negotiated.
fn n_extensions_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "extensions")?;
    let s = heap.alloc_str("")?;
    Ok(Value::Str(s))
}

/// `bufferedAmount`: bytes still sitting in this module's outbound queue.
/// Bytes already handed to the kernel are not counted (module docs).
fn n_buffered_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "bufferedAmount")?;
    let bytes = host(ctx.0, |h| {
        h.by_id.get(&id).and_then(|poll| {
            h.sockets
                .get(poll)
                .map(|s| s.shared.outbound_bytes.load(Ordering::SeqCst))
        })
    })
    .ok()
    .flatten()
    .unwrap_or(0);
    Ok(js_num(bytes as f64))
}

/// `binaryType`: `"blob"` or `"arraybuffer"`.
fn n_binary_type_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "binaryType")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(heap
        .get_property(inst, Wtf8::from_str(WS_BINARY_TYPE_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `binaryType = value`: the spec's two-value enumeration. Any other value
/// is ignored (a browser leaves the previous setting in place).
fn n_binary_type_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "binaryType")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let v = args.first().copied().unwrap_or(Value::Undefined);
    let text = arg_to_string(heap, v)?;
    if text != "blob" && text != "arraybuffer" {
        return Ok(Value::Undefined);
    }
    let s = heap
        .alloc_str(&text)
        .map_err(|_| NativeError::OutOfMemory)?;
    set_hidden(heap, inst, WS_BINARY_TYPE_KEY, Value::Str(s))?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// send() and close()
// ---------------------------------------------------------------------------

/// `send(data)`: one Text frame for a string, one Binary frame for an
/// `ArrayBuffer` / typed-array view / `Blob`.
///
/// The encoded frame goes into the bounded outbound queue and is then
/// written immediately when the worker is not mid-read, so a `send()`
/// followed by a handler that waits for the echo usually goes out before
/// the worker next wakes. Anything the worker has not written yet is
/// counted by `bufferedAmount`.
fn n_send(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "send")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    if state_of(heap, inst) != OPEN {
        return Err(err_type("InvalidStateError: WebSocket is not open"));
    }
    let Some(data) = args.first().copied() else {
        return Err(err_type(
            "WebSocket.send: 1 argument required, but only 0 present",
        ));
    };
    let (opcode, payload) = send_payload(heap, data)?;
    if payload.len() > MAX_SEND_BYTES {
        return Err(err_type(format!(
            "WebSocket.send: payload exceeds the {MAX_SEND_BYTES}-byte limit"
        )));
    }
    let mut frame = Vec::with_capacity(payload.len() + 14);
    bowser_net::websocket::encode_client_frame(opcode, &payload, true, &mut frame);
    if !host(ctx.0, |h| {
        match h.by_id.get(&id).and_then(|p| h.sockets.get(p)) {
            Some(s) => s.shared.enqueue_frame(frame),
            None => false,
        }
    })? {
        // The queue is full (or the socket is gone): fail the connection
        // the way a broken transport would, rather than silently losing
        // the frame.
        fail_instance(
            heap,
            ctx,
            id,
            1009,
            "WebSocket.send: outbound queue is full",
        );
        return Ok(Value::Undefined);
    }
    flush_now(heap, ctx, id);
    Ok(Value::Undefined)
}

/// The `(opcode, bytes)` for one `send()` argument.
fn send_payload(heap: &mut Heap, data: Value) -> Result<(Opcode, Vec<u8>), NativeError> {
    match data {
        Value::Undefined
        | Value::Null
        | Value::Bool(_)
        | Value::Int(_)
        | Value::Float(_)
        | Value::Symbol(_)
        | Value::BigInt(_) => {
            let text = arg_to_string(heap, data)?;
            Ok((Opcode::Text, text.into_bytes()))
        }
        Value::Str(_) => {
            let text = arg_to_string(heap, data)?;
            Ok((Opcode::Text, text.into_bytes()))
        }
        Value::Object(o) => match crate::gc::object_kind(o) {
            ObjectKind::ArrayBuffer | ObjectKind::TypedArrayView { .. } => {
                Ok((Opcode::Binary, bytes_of_view(heap, o)?))
            }
            _ => {
                // A Blob is accepted where the platform can serialize it
                // (the fetch body seam); anything else is stringified, the
                // way WebIDL's DOMString overload would be reached last.
                if let Some(body) = crate::bindings_blob::fetch_body_bytes_of(heap, data) {
                    return match body {
                        Ok((bytes, _ty)) => Ok((Opcode::Binary, bytes)),
                        Err(e) => Err(e),
                    };
                }
                let text = arg_to_string(heap, data)?;
                Ok((Opcode::Text, text.into_bytes()))
            }
        },
    }
}

/// The live bytes of an `ArrayBuffer` or typed-array view.
fn bytes_of_view(heap: &Heap, o: Gc<Object>) -> Result<Vec<u8>, NativeError> {
    match crate::gc::object_kind(o) {
        ObjectKind::ArrayBuffer => heap
            .object_bytes(o)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| err_type("WebSocket.send: the ArrayBuffer is detached")),
        ObjectKind::TypedArrayView { .. } => {
            let Some((buffer, byte_offset, len_elems, etype)) =
                crate::builtin_reflect_proxy::typed_array_parts(heap, o)
            else {
                return Err(err_type(
                    "WebSocket.send: the typed-array view is not attached to a buffer",
                ));
            };
            let bytes = heap
                .object_bytes(buffer)
                .ok_or_else(|| err_type("WebSocket.send: the ArrayBuffer is detached"))?;
            let avail = (bytes.len() as u64).saturating_sub(byte_offset);
            let span = if heap.get(o).view_length_tracking() {
                avail
            } else {
                len_elems.saturating_mul(etype.size() as u64).min(avail)
            };
            let start = byte_offset as usize;
            let end = start + span as usize;
            Ok(bytes
                .get(start..end)
                .map(<[u8]>::to_vec)
                .unwrap_or_default())
        }
        _ => Err(err_type("WebSocket.send: not a byte buffer")),
    }
}

/// Write everything queued right now, when the worker is not mid-read.
/// Uses `try_lock` so page script never blocks on the socket.
fn flush_now(heap: &mut Heap, ctx: ContextId, id: u32) {
    let Ok(Some((shared, conn))) = host(ctx.0, |h| {
        h.by_id
            .get(&id)
            .and_then(|p| h.sockets.get(p))
            .map(|s| (Arc::clone(&s.shared), Arc::clone(&s.conn)))
    }) else {
        return;
    };
    let _ = heap;
    let mut guard = match conn.try_lock() {
        Ok(g) => g,
        // The worker owns the socket for this read; it writes the queue at
        // its next wake-up (at most `READ_POLL_MS` later).
        Err(_) => return,
    };
    let Some(c) = guard.as_mut() else {
        return;
    };
    for frame in shared.take_outbound() {
        if c.write_all(&frame).is_err() {
            shared.cancel.store(true, Ordering::SeqCst);
            break;
        }
    }
    let _ = c.flush();
}

/// `close(code?, reason?)`: start the close handshake.
///
/// `CONNECTING` fails the connection outright (1006, no `open` first);
/// `CLOSING`/`CLOSED` are no-ops. On `OPEN` the code and reason are
/// validated per RFC 6455 §7.4, the `Close` frame is queued, and the
/// worker gets [`CLOSE_GRACE_MS`] to complete the handshake before it
/// drops the socket and reports 1006.
fn n_close(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "close")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let state = state_of(heap, inst);
    if state == CLOSING || state == CLOSED {
        return Ok(Value::Undefined);
    }
    if state == CONNECTING {
        // No handshake completed: fail the connection without an `open`.
        set_hidden(heap, inst, WS_STATE_KEY, Value::Int(CLOSED))?;
        shut_down(heap, ctx, id);
        fire_event(
            heap,
            ctx,
            inst,
            "close",
            EventPayload::Close {
                code: 1006,
                reason: String::new(),
                was_clean: false,
            },
        );
        return Ok(Value::Undefined);
    }
    let code = match args.first().copied() {
        None | Some(Value::Undefined) => 1000u16,
        Some(v) => {
            let n = crate::builtin_object_array::to_number(v)?;
            if !n.is_finite() || n.fract() != 0.0 {
                return Err(err_type(
                    "WebSocket.close: the close code must be an integer",
                ));
            }
            let n = n as i64;
            if !(1000..=4999).contains(&n) || !bowser_net::websocket::is_valid_close_code(n as u16)
            {
                return Err(err_type(format!(
                    "InvalidAccessError: {n} is not a valid close code"
                )));
            }
            n as u16
        }
    };
    let reason = match args.get(1).copied() {
        None | Some(Value::Undefined) => String::new(),
        Some(v) => arg_to_string(heap, v)?,
    };
    if reason.len() > MAX_CLOSE_REASON_BYTES {
        return Err(err_type(format!(
            "SyntaxError: the close reason must be at most {MAX_CLOSE_REASON_BYTES} bytes"
        )));
    }
    if !reason.is_empty() && code == 1005 {
        return Err(err_type(
            "InvalidAccessError: a close reason needs an explicit close code",
        ));
    }
    let mut payload = Vec::with_capacity(2 + reason.len());
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(reason.as_bytes());
    let mut frame = Vec::with_capacity(payload.len() + 8);
    bowser_net::websocket::encode_client_frame(Opcode::Close, &payload, true, &mut frame);

    set_hidden(heap, inst, WS_STATE_KEY, Value::Int(CLOSING))?;
    host(ctx.0, |h| {
        h.closing.insert(id, Closing::Sent);
        if let Some(s) = h.by_id.get(&id).and_then(|p| h.sockets.get(p)) {
            if s.shared.enqueue_frame(frame) {
                s.shared.close_requested.store(true, Ordering::SeqCst);
            } else {
                s.shared.cancel.store(true, Ordering::SeqCst);
            }
        }
    })?;
    flush_now(heap, ctx, id);
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Listener surface
// ---------------------------------------------------------------------------

/// `addEventListener(type, listener)`: appends to that type's per-instance
/// list, ignoring a duplicate registration and a non-callable listener
/// (silently, per the DOM). Any type is storable (the DOM allows it), but
/// only [`EVENT_TYPES`] ever dispatch.
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "addEventListener")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let ty = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    if !is_callable(heap, cb) {
        return Ok(Value::Undefined);
    }
    let arr = listeners_of(heap, inst, &ty)?;
    let len = heap.dense_len(arr);
    if len as usize >= MAX_LISTENERS_PER_TYPE {
        return Ok(Value::Undefined);
    }
    for i in 0..len {
        if heap.dense_get(arr, i) == Some(cb) {
            return Ok(Value::Undefined);
        }
    }
    heap.dense_push(arr, cb)
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Undefined)
}

/// `removeEventListener(type, listener)`: drop every matching
/// registration. The dense store has no in-place delete, so the array is
/// rebuilt (the `bindings_media` idiom).
fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "removeEventListener")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let ty = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    if !is_callable(heap, cb) {
        return Ok(Value::Undefined);
    }
    let arr = listeners_of(heap, inst, &ty)?;
    let len = heap.dense_len(arr);
    let mut kept = Vec::new();
    let mut removed = false;
    for i in 0..len {
        match heap.dense_get(arr, i) {
            Some(v) if v == cb => removed = true,
            Some(v) => kept.push(v),
            None => {}
        }
    }
    if !removed {
        return Ok(Value::Undefined);
    }
    let fresh = heap.new_dense_array()?;
    for v in kept {
        heap.dense_push(fresh, v)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    def_hidden(heap, inst, &listener_key(&ty), Value::Object(fresh))?;
    Ok(Value::Undefined)
}

/// The hidden slot name holding `ty`'s listener array.
fn listener_key(ty: &str) -> String {
    format!("{LISTENERS_KEY_PREFIX}{ty}")
}

/// The per-type listener array on `inst`, created on first use.
fn listeners_of(heap: &mut Heap, inst: Gc<Object>, ty: &str) -> Result<Gc<Object>, NativeError> {
    let key = listener_key(ty);
    if let Some(Value::Object(arr)) = heap
        .get_property(inst, Wtf8::from_str(&key))
        .map(|p| p.value)
    {
        return Ok(arr);
    }
    let arr = heap.new_dense_array()?;
    def_hidden(heap, inst, &key, Value::Object(arr))?;
    Ok(arr)
}

/// Snapshot one per-type listener array before any invocation (a listener
/// may add or remove listeners, which rewrites the hidden arrays).
fn listener_snapshot(heap: &Heap, inst: Gc<Object>, ty: &str) -> Vec<Value> {
    let Some(Value::Object(arr)) = heap
        .get_property(inst, Wtf8::from_str(&listener_key(ty)))
        .map(|p| p.value)
    else {
        return Vec::new();
    };
    let len = heap.dense_len(arr);
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        if let Some(v) = heap.dense_get(arr, i) {
            out.push(v);
        }
    }
    out
}

/// The `on<type>` getter: the registered handler, or `null`.
fn handler_get(heap: &mut Heap, this: Value, ty: &str) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "on")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(heap
        .get_property(inst, Wtf8::from_str(&format!("{ON_KEY_PREFIX}{ty}")))
        .map(|p| p.value)
        .filter(|v| is_callable(heap, *v))
        .unwrap_or(Value::Null))
}

/// The `on<type>` setter: store a callable, else clear (the DOM's
/// "assigning a non-callable clears the handler" rule).
fn handler_set(
    heap: &mut Heap,
    this: Value,
    ty: &str,
    args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "on")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    let val = if is_callable(heap, cb) {
        cb
    } else {
        Value::Null
    };
    def_hidden(heap, inst, &format!("{ON_KEY_PREFIX}{ty}"), val)?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Delivery: poll the worker's queue and dispatch real events
// ---------------------------------------------------------------------------

/// The per-event-type extra fields a dispatched event carries.
enum EventPayload {
    /// No extra fields (`open`, `error`).
    None,
    /// A `message`: the assembled payload and the frame kind.
    Message { text: bool, data: Vec<u8> },
    /// A `close`: the status code, reason and cleanliness.
    Close {
        code: u16,
        reason: String,
        was_clean: bool,
    },
}

/// One poll fired for `callback`. Drains the worker's queue in order and
/// dispatches it; re-arms while the socket is still live, and tears the
/// socket down once the worker has finished and its queue is empty.
fn poll_socket(heap: &mut Heap, ctx: ContextId, callback: u32) {
    // Take the shared handle under one short borrow, and confirm the poll
    // is still registered (a `close()` from a listener may have removed it
    // mid-drain).
    let Some(shared) = host(ctx.0, |h| {
        h.sockets.get(&callback).map(|s| Arc::clone(&s.shared))
    })
    .ok()
    .flatten() else {
        return;
    };
    let events = shared.drain();
    let dropped = shared.take_dropped();
    if dropped > 0
        && let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone())
    {
        let msg = format!(
            "WebSocket: {dropped} event(s) dropped (the page did not drain the queue fast enough)"
        );
        event_loop.console_log(ConsoleLevel::Warn, &[&msg]);
    }
    for ev in events {
        // Re-check liveness per event: a listener may have torn the
        // socket down.
        let alive = host(ctx.0, |h| h.sockets.contains_key(&callback)).unwrap_or(false);
        if !alive {
            return;
        }
        dispatch(heap, ctx, callback, ev);
    }
    // Finished and drained: close the socket and forget the poll.
    if shared.idle_and_finished() {
        let id = host(ctx.0, |h| {
            h.by_id
                .iter()
                .find(|(_, p)| **p == callback)
                .map(|(i, _)| *i)
        })
        .ok()
        .flatten();
        if let Some(id) = id {
            finish_close(heap, ctx, id);
            shut_down(heap, ctx, id);
        }
        return;
    }
    // Still live: re-arm, recording the new timer id so teardown cancels
    // the live one (the old id just fired).
    host(ctx.0, |h| {
        let event_loop = Rc::clone(&h.event_loop);
        if let Some(socket) = h.sockets.get_mut(&callback) {
            socket.timer = event_loop.set_timeout(callback, POLL_INTERVAL_MS);
        }
    })
    .ok();
}

/// Dispatch one wire event to the instance whose poll is `callback`.
fn dispatch(heap: &mut Heap, ctx: ContextId, callback: u32, ev: WireEvent) {
    let Some(id) = host(ctx.0, |h| {
        h.by_id
            .iter()
            .find(|(_, p)| **p == callback)
            .map(|(i, _)| *i)
    })
    .ok()
    .flatten() else {
        return;
    };
    let Some(inst) = find_instance(heap, ctx, id) else {
        return;
    };
    // A connection that has already delivered its `close` receives nothing.
    let closing = host(ctx.0, |h| h.closing.get(&id).copied())
        .ok()
        .flatten()
        .unwrap_or(Closing::Open);
    if closing == Closing::Done {
        return;
    }
    match ev {
        WireEvent::Open => {
            // `OPEN` before the event: a listener reading `readyState` sees it.
            let _ = set_hidden(heap, inst, WS_STATE_KEY, Value::Int(OPEN));
            fire_event(heap, ctx, inst, "open", EventPayload::None);
        }
        WireEvent::Message { text, data } => {
            fire_event(
                heap,
                ctx,
                inst,
                "message",
                EventPayload::Message { text, data },
            );
        }
        WireEvent::Closed {
            code,
            reason,
            was_clean,
        } => {
            let _ = set_hidden(heap, inst, WS_STATE_KEY, Value::Int(CLOSED));
            host(ctx.0, |h| h.closing.insert(id, Closing::Done)).ok();
            fire_event(
                heap,
                ctx,
                inst,
                "close",
                EventPayload::Close {
                    code,
                    reason,
                    was_clean,
                },
            );
        }
        WireEvent::Failure { code, reason } => {
            if let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone()) {
                let msg = format!("WebSocket: {reason}");
                event_loop.console_log(ConsoleLevel::Error, &[&msg]);
            }
            let _ = set_hidden(heap, inst, WS_STATE_KEY, Value::Int(CLOSED));
            host(ctx.0, |h| h.closing.insert(id, Closing::Done)).ok();
            fire_event(heap, ctx, inst, "error", EventPayload::None);
            fire_event(
                heap,
                ctx,
                inst,
                "close",
                EventPayload::Close {
                    code,
                    reason,
                    was_clean: false,
                },
            );
        }
    }
}

/// Queue the terminating `close` event for a connection the worker
/// finished without one (a clean close handshake the worker already
/// reported stays untouched; a page-thread teardown reports 1006).
fn finish_close(heap: &mut Heap, ctx: ContextId, id: u32) {
    let closing = host(ctx.0, |h| h.closing.get(&id).copied()).ok().flatten();
    if !matches!(closing, Some(Closing::Open)) {
        return;
    }
    let Some(inst) = find_instance(heap, ctx, id) else {
        return;
    };
    let _ = set_hidden(heap, inst, WS_STATE_KEY, Value::Int(CLOSED));
    host(ctx.0, |h| h.closing.insert(id, Closing::Done)).ok();
    // The worker finished without publishing a Close: the peer vanished,
    // so this is an abnormal closure (RFC 6455 §7.1.5, 1006).
    fire_event(
        heap,
        ctx,
        inst,
        "close",
        EventPayload::Close {
            code: 1006,
            reason: String::new(),
            was_clean: false,
        },
    );
}

/// Tear one socket down right now: clear its poll, cancel its worker, drop
/// the host entry, and unroot the instance. The instance's own state is the
/// caller's business.
fn shut_down(heap: &mut Heap, ctx: ContextId, id: u32) {
    host(ctx.0, |h| {
        let Some(poll) = h.by_id.remove(&id) else {
            return;
        };
        if let Some(socket) = h.sockets.remove(&poll) {
            h.event_loop.clear_timeout(socket.timer);
            socket.shared.cancel.store(true, Ordering::SeqCst);
        }
        h.closing.remove(&id);
    })
    .ok();
    if let Some(inst) = find_instance(heap, ctx, id) {
        let _ = unroot_instance(heap, ctx, inst);
    }
}

/// Fail one live connection from the page thread: move it to `CLOSED`,
/// report `error` then `close` with `code`, and tear it down.
fn fail_instance(heap: &mut Heap, ctx: ContextId, id: u32, code: u16, reason: &str) {
    let Some(inst) = find_instance(heap, ctx, id) else {
        return;
    };
    if state_of(heap, inst) == CLOSED {
        return;
    }
    let _ = set_hidden(heap, inst, WS_STATE_KEY, Value::Int(CLOSED));
    host(ctx.0, |h| h.closing.insert(id, Closing::Done)).ok();
    if let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone()) {
        let msg = format!("WebSocket: {reason}");
        event_loop.console_log(ConsoleLevel::Error, &[&msg]);
    }
    fire_event(heap, ctx, inst, "error", EventPayload::None);
    fire_event(
        heap,
        ctx,
        inst,
        "close",
        EventPayload::Close {
            code,
            reason: reason.to_string(),
            was_clean: false,
        },
    );
    shut_down(heap, ctx, id);
}

/// Fire one event type on `inst`: the `on<type>` attribute first, then the
/// `addEventListener` list in registration order (the DOM's "event
/// handlers are the first listener" ordering). A throwing listener is
/// report-and-continue, the discipline every dispatch path in this crate
/// follows.
fn fire_event(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>, ty: &str, payload: EventPayload) {
    let Ok(invoker) = host(ctx.0, |h| h.invoker.clone()) else {
        return;
    };
    let attribute = heap
        .get_property(inst, Wtf8::from_str(&format!("{ON_KEY_PREFIX}{ty}")))
        .map(|p| p.value)
        .filter(|v| is_callable(heap, *v));
    let listed = listener_snapshot(heap, inst, ty);
    let mut all: Vec<Value> = Vec::with_capacity(listed.len() + 1);
    if let Some(a) = attribute {
        all.push(a);
    }
    all.extend(listed);
    // The binary payload is built once and shared: rebuilding it per
    // listener would copy the whole message again for each one.
    let payload = Rc::new(payload);
    for cb in all {
        let Ok(event) = make_event(heap, inst, ty, &payload) else {
            continue;
        };
        let event = Value::Object(event);
        if let Err(msg) =
            invoker
                .borrow()
                .call(heap, cb, Value::Object(inst), std::slice::from_ref(&event))
            && let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone())
        {
            event_loop.console_log(ConsoleLevel::Error, &[&msg.0]);
        }
    }
}

/// Build the plain event object handed to a listener. See the module docs'
/// divergence note: no real event wrapper machinery is reachable from a
/// bindings island, so this is an inert object carrying the fields page
/// code reads.
fn make_event(
    heap: &mut Heap,
    inst: Gc<Object>,
    ty: &str,
    payload: &EventPayload,
) -> Result<Gc<Object>, NativeError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str(ty)?;
        def(heap, event, "type", Value::Str(type_str))?;
        match payload {
            EventPayload::None => {}
            EventPayload::Message { text, data } => {
                if *text {
                    // Text frames are UTF-8 validated at delivery, so a
                    // lossy decode here never substitutes.
                    let s = String::from_utf8_lossy(data).into_owned();
                    let data_str = heap.alloc_str(&s)?;
                    def(heap, event, "data", Value::Str(data_str))?;
                } else {
                    let v = binary_payload(heap, inst, data)?;
                    def(heap, event, "data", v)?;
                }
                let origin = heap.alloc_str("")?;
                def(heap, event, "origin", Value::Str(origin))?;
                let last = heap.alloc_str("")?;
                def(heap, event, "lastEventId", Value::Str(last))?;
                def(heap, event, "source", Value::Null)?;
                let ports = heap.new_dense_array()?;
                def(heap, event, "ports", Value::Object(ports))?;
            }
            EventPayload::Close {
                code,
                reason,
                was_clean,
            } => {
                def(heap, event, "code", Value::Int(i32::from(*code)))?;
                let reason_str = heap.alloc_str(reason)?;
                def(heap, event, "reason", Value::Str(reason_str))?;
                def(heap, event, "wasClean", Value::Bool(*was_clean))?;
            }
        }
        def(heap, event, "target", Value::Object(inst))?;
        def(heap, event, "currentTarget", Value::Object(inst))?;
        def(heap, event, "bubbles", Value::Bool(false))?;
        def(heap, event, "cancelable", Value::Bool(false))?;
        def(heap, event, "isTrusted", Value::Bool(true))?;
        def(heap, event, "eventPhase", Value::Int(0))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(event)
}

/// A binary message's `data`, honouring `binaryType`: a real `Blob` when
/// the realm has one (built on the blob island's payload seam), else an
/// `ArrayBuffer` — see the module docs for that degradation.
fn binary_payload(heap: &mut Heap, inst: Gc<Object>, data: &[u8]) -> Result<Value, NativeError> {
    let want_blob = read_hidden_str(heap, inst, WS_BINARY_TYPE_KEY).as_deref() == Some("blob");
    if want_blob
        && let Some(ctx) = read_hidden_int(heap, inst, CTX_KEY)
        && let Some(blob) = blob_from_bytes(heap, ContextId(ctx as u32), data)
    {
        return Ok(blob);
    }
    array_buffer_value(heap, data)
}

/// Mint a `Blob` over `bytes` in `ctx`'s realm.
///
/// The blob island owns its host table and exposes exactly one writing
/// seam ([`attach_blob_payload`](crate::bindings_blob::attach_blob_payload)),
/// so the instance is built here — an ordinary object chained to the
/// realm's `Blob.prototype` — and then stamped with the blob identity slots
/// by that seam. `None` when the realm has no `Blob` (or it is not yet
/// installed), which is the caller's cue to fall back.
fn blob_from_bytes(heap: &mut Heap, ctx: ContextId, bytes: &[u8]) -> Option<Value> {
    let global = host(ctx.0, |h| h.global).ok()?;
    let ctor = match heap
        .get_property(global, Wtf8::from_str("Blob"))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => o,
        _ => return None,
    };
    let proto = match heap
        .get_property(ctor, Wtf8::from_str("prototype"))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => o,
        _ => return None,
    };
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary)).ok()?;
    // Rooted by hand rather than through `with_temp_root`: every failure
    // here is a `None`, and the seam's own allocation can collect.
    let base = heap.protect(Value::Object(obj));
    heap.set_prototype(obj, Value::Object(proto));
    let built = crate::bindings_blob::attach_blob_payload(heap, ctx, obj, bytes, "")
        .ok()
        .map(|()| Value::Object(obj));
    heap.release_temp(base);
    built
}

/// A real `ArrayBuffer` holding a copy of `bytes`.
fn array_buffer_value(heap: &mut Heap, bytes: &[u8]) -> Result<Value, NativeError> {
    if bytes.len() > u32::MAX as usize {
        return Err(NativeError::RangeError(
            "ArrayBuffer length exceeds maximum".into(),
        ));
    }
    let mut store = Vec::new();
    store
        .try_reserve_exact(bytes.len())
        .map_err(|_| NativeError::OutOfMemory)?;
    store.resize(bytes.len(), 0);
    store.copy_from_slice(bytes);
    let mut obj = Object::new(ObjectKind::ArrayBuffer);
    obj.set_bytes(Some(store.into_boxed_slice()));
    let buf = heap.alloc_object(obj).map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(buf), |heap| {
        heap.define_property_str(
            buf,
            "byteLength",
            Property {
                value: js_num(bytes.len() as f64),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )
        .map_err(NativeError::from)?;
        if let Some(p) = heap.arraybuffer_prototype {
            heap.set_prototype(buf, Value::Object(p));
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(buf))
}

/// Define `obj[name] = val` as an ordinary writable data property (the
/// event objects are plain, page-mutable objects by design).
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    heap.define_property_str(obj, name, Property::data(val))
        .map_err(NativeError::from)
}

// ---------------------------------------------------------------------------
// The worker: dial, handshake, then the frame loop
// ---------------------------------------------------------------------------

/// Move one connection onto a worker thread. The thread owns its copies of
/// everything it needs (no heap access, no host access) and publishes into
/// the shared queue, which the poll timer drains on the page thread.
fn spawn_worker(
    url_text: String,
    url: WsUrl,
    id: u32,
    shared: Arc<Shared>,
    conn: Arc<Mutex<Option<Conn>>>,
) {
    let name = format!("bowser-websocket-{id}");
    let worker_shared = Arc::clone(&shared);
    let spawn = std::thread::Builder::new()
        .name(name)
        .stack_size(WORKER_STACK_BYTES)
        .spawn(move || {
            run_worker(&url_text, &url, &worker_shared, &conn);
            worker_shared.finish();
        });
    if spawn.is_err() {
        // No thread available: publish the failure so the poll turns it
        // into `error` + `close` instead of polling forever.
        shared.publish(WireEvent::Failure {
            code: 1006,
            reason: "could not start a connection worker".to_string(),
        });
        shared.finish();
    }
}

/// One connection's whole life, on the worker thread.
///
/// The established socket is handed to the shared slot before `Open` is
/// published, so a `send()` from the `open` handler already has something
/// to write to. After that the worker never owns it exclusively: each
/// iteration borrows it for one read and returns it, which is what lets
/// the page thread's `try_lock` succeed between reads.
fn run_worker(
    url_text: &str,
    url: &WsUrl,
    shared: &Arc<Shared>,
    conn_slot: &Arc<Mutex<Option<Conn>>>,
) {
    let mut established = match establish(url, shared) {
        Ok(v) => v,
        Err((code, reason)) => {
            shared.publish(WireEvent::Failure { code, reason });
            return;
        }
    };
    // The handshake read may already have collected the peer's first
    // frames: they are decoded before the next socket read.
    let inbound = std::mem::take(&mut established.1);
    // The read timeout is the worker's poll: it is what bounds how long a
    // `close()`/`send()` notice can wait behind a silent peer.
    let _ = established
        .0
        .set_read_timeout(Some(Duration::from_millis(READ_POLL_MS)));
    match conn_slot.lock() {
        Ok(mut slot) => *slot = Some(established.0),
        Err(_) => {
            shared.publish(WireEvent::Failure {
                code: 1006,
                reason: "the connection handle is poisoned".to_string(),
            });
            return;
        }
    }
    shared.publish(WireEvent::Open);
    frame_loop(shared, conn_slot, inbound);
    let _ = url_text;
}

/// The established connection's frame loop: flush outbound frames, read
/// whatever the socket has, decode, publish.
fn frame_loop(shared: &Arc<Shared>, conn_slot: &Arc<Mutex<Option<Conn>>>, mut inbound: Vec<u8>) {
    let mut assembler = MessageAssembler::new();
    let mut chunk = [0u8; 8192];
    let mut close_sent = false;
    let mut close_deadline: Option<Instant> = None;
    loop {
        if shared.cancel.load(Ordering::SeqCst) {
            return;
        }
        // Outbound first: a `send()` between two reads is already queued.
        if let Err(e) = flush_outbound(shared, conn_slot) {
            shared.publish(WireEvent::Failure {
                code: 1006,
                reason: format!("write failed: {e}"),
            });
            return;
        }
        // `n_close` queues the Close frame and raises the flag; the flush
        // above is what actually put it on the wire, so the grace timer
        // starts here rather than in `close()`.
        if !close_sent && shared.close_requested.load(Ordering::SeqCst) {
            close_sent = true;
            close_deadline = Some(Instant::now() + Duration::from_millis(CLOSE_GRACE_MS));
        }
        if let Some(deadline) = close_deadline
            && Instant::now() >= deadline
        {
            // The peer never answered the close handshake.
            shared.publish(WireEvent::Closed {
                code: 1006,
                reason: String::new(),
                was_clean: false,
            });
            return;
        }
        if shared.cancel.load(Ordering::SeqCst) {
            return;
        }
        // Borrow the socket only for the read itself, so a `send()` from a
        // listener can take the lock instead of waiting out the timeout.
        let read = {
            let mut guard = match conn_slot.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            match guard.as_mut() {
                Some(c) => c.read(&mut chunk),
                None => return,
            }
        };
        match read {
            Ok(0) => {
                // The peer closed the TCP stream: if it already sent a
                // Close frame, that event is out and nothing is owed.
                if !close_sent {
                    shared.publish(WireEvent::Closed {
                        code: 1006,
                        reason: String::new(),
                        was_clean: false,
                    });
                }
                return;
            }
            Ok(n) => inbound.extend_from_slice(&chunk[..n]),
            // Nothing to read: loop back to the flush/cancel/grace checks.
            Err(e) if is_timeout(&e) => {}
            Err(e) => {
                shared.publish(WireEvent::Failure {
                    code: 1006,
                    reason: format!("read failed: {e}"),
                });
                return;
            }
        }
        if !inbound.is_empty()
            && !drain_frames(
                shared,
                conn_slot,
                &mut assembler,
                &mut inbound,
                &mut close_sent,
            )
        {
            return;
        }
    }
}

/// Write everything the page has queued. Returns the I/O error, if any.
fn flush_outbound(
    shared: &Arc<Shared>,
    conn_slot: &Arc<Mutex<Option<Conn>>>,
) -> Result<(), std::io::Error> {
    let frames = shared.take_outbound();
    if frames.is_empty() {
        return Ok(());
    }
    let mut guard = match conn_slot.lock() {
        Ok(g) => g,
        // A poisoned slot means the page thread panicked mid-write: treat
        // it as a dead connection rather than spinning.
        Err(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the connection handle is poisoned",
            ));
        }
    };
    let Some(c) = guard.as_mut() else {
        return Ok(());
    };
    for frame in frames {
        c.write_all(&frame)?;
    }
    c.flush()
}

/// Decode every complete frame currently buffered. Returns `false` when the
/// connection ended (a Close or a protocol failure was published).
fn drain_frames(
    shared: &Arc<Shared>,
    conn_slot: &Arc<Mutex<Option<Conn>>>,
    assembler: &mut MessageAssembler,
    inbound: &mut Vec<u8>,
    close_sent: &mut bool,
) -> bool {
    loop {
        let decoded = match bowser_net::websocket::decode_frame(inbound) {
            Ok(Some((frame, consumed))) => (frame, consumed),
            Ok(None) => return true,
            Err(e) => {
                shared.publish(WireEvent::Failure {
                    code: 1002,
                    reason: format!("protocol error: {e}"),
                });
                return false;
            }
        };
        let (frame, consumed) = decoded;
        inbound.drain(..consumed);
        match frame.opcode {
            Opcode::Ping => {
                // RFC 6455 §5.5.2: answer with a Pong carrying the same
                // payload. The codec already rejected an oversized one.
                let mut pong = Vec::with_capacity(frame.payload.len() + 8);
                bowser_net::websocket::encode_client_frame(
                    Opcode::Pong,
                    &frame.payload,
                    true,
                    &mut pong,
                );
                if let Err(e) = write_now(conn_slot, &pong) {
                    shared.publish(WireEvent::Failure {
                        code: 1006,
                        reason: format!("write failed: {e}"),
                    });
                    return false;
                }
            }
            Opcode::Pong => {}
            Opcode::Close => {
                let close = match bowser_net::websocket::parse_close_payload(&frame.payload) {
                    Ok(c) => c,
                    Err(e) => {
                        shared.publish(WireEvent::Failure {
                            code: 1002,
                            reason: format!("protocol error: {e}"),
                        });
                        return false;
                    }
                };
                // Clean means both halves completed: we sent a Close (a
                // page `close()` earlier, or the echo just below).
                let was_clean = *close_sent;
                if !*close_sent {
                    // Echo the peer's Close (RFC 6455 §5.5.1) before
                    // reporting it.
                    let mut echo = Vec::with_capacity(frame.payload.len() + 8);
                    bowser_net::websocket::encode_client_frame(
                        Opcode::Close,
                        &frame.payload,
                        true,
                        &mut echo,
                    );
                    let _ = write_now(conn_slot, &echo);
                    *close_sent = true;
                }
                let reason = String::from_utf8_lossy(&close.reason).into_owned();
                shared.publish(WireEvent::Closed {
                    code: close.code,
                    reason,
                    was_clean,
                });
                return false;
            }
            Opcode::Text | Opcode::Binary | Opcode::Continuation => {
                match assembler.push(frame) {
                    Ok(Some(msg)) => {
                        // The wire layer hands back raw bytes and documents
                        // that the UTF-8 check is the consumer's (module
                        // docs). RFC 6455 §5.6: a bad text frame fails the
                        // connection with 1007.
                        if msg.kind == bowser_net::websocket::MessageKind::Text
                            && std::str::from_utf8(&msg.payload).is_err()
                        {
                            shared.publish(WireEvent::Failure {
                                code: 1007,
                                reason: "a text message was not valid UTF-8".to_string(),
                            });
                            return false;
                        }
                        if msg.payload.len() > MAX_MESSAGE_BYTES {
                            shared.publish(WireEvent::Failure {
                                code: 1009,
                                reason: format!(
                                    "a message exceeded the {MAX_MESSAGE_BYTES}-byte delivery limit"
                                ),
                            });
                            return false;
                        }
                        // The message's own kind, not this frame's opcode:
                        // a Continuation frame completes a Text message and
                        // must still arrive as a string.
                        shared.publish(WireEvent::Message {
                            text: msg.kind == bowser_net::websocket::MessageKind::Text,
                            data: msg.payload,
                        });
                    }
                    Ok(None) => {}
                    Err(e) => {
                        shared.publish(WireEvent::Failure {
                            code: 1002,
                            reason: format!("protocol error: {e}"),
                        });
                        return false;
                    }
                }
            }
        }
    }
}

/// Write one control frame immediately (Pong/Close echo).
fn write_now(conn_slot: &Arc<Mutex<Option<Conn>>>, frame: &[u8]) -> std::io::Result<()> {
    let mut guard = match conn_slot.lock() {
        Ok(g) => g,
        Err(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the connection handle is poisoned",
            ));
        }
    };
    match guard.as_mut() {
        Some(c) => {
            c.write_all(frame)?;
            c.flush()
        }
        None => Err(std::io::Error::new(
            std::io::ErrorKind::NotConnected,
            "the connection is gone",
        )),
    }
}

// ---------------------------------------------------------------------------
// Dial and the opening handshake
// ---------------------------------------------------------------------------

/// Dial, run TLS when the URL is `wss:`, complete the opening handshake, and
/// return the ready socket plus any bytes that arrived past the response
/// head (the first frames can be coalesced with it).
fn establish(url: &WsUrl, shared: &Arc<Shared>) -> Result<(Conn, Vec<u8>), (u16, String)> {
    let stream = dial(url).map_err(|e| (1006, format!("connect failed: {e}")))?;
    let _ = stream.set_nodelay(true);
    stream
        .set_read_timeout(Some(Duration::from_millis(CONNECT_TIMEOUT_MS)))
        .map_err(|e| (1006, format!("socket setup failed: {e}")))?;
    let mut conn = if url.is_secure() {
        let config = TlsConfig {
            server_name: strip_brackets(url.host()),
            alpn: vec!["http/1.1".to_string()],
            fingerprint_profile: None,
            psk: None,
        };
        match TlsConnection::connect(stream, &config) {
            Ok(c) => Conn::Tls(Box::new(c)),
            Err(e) => return Err((1006, format!("tls handshake failed: {e}"))),
        }
    } else {
        Conn::Plain(stream)
    };
    if shared.cancel.load(Ordering::SeqCst) {
        return Err((
            1006,
            "the connection was closed during the handshake".to_string(),
        ));
    }
    let key = bowser_net::websocket::generate_key()
        .map_err(|e| (1006, format!("no entropy for the handshake key: {e}")))?;
    let request = bowser_net::websocket::handshake_request(url, &key);
    conn.write_all(request.as_bytes())
        .map_err(|e| (1006, format!("write failed: {e}")))?;
    conn.flush()
        .map_err(|e| (1006, format!("flush failed: {e}")))?;
    let rest = read_handshake(&mut conn, &key, shared)?;
    Ok((conn, rest))
}

/// Read the handshake response head, validating it with the wire layer, and
/// return the bytes that arrived past it.
fn read_handshake(
    conn: &mut Conn,
    key: &[u8; 16],
    shared: &Arc<Shared>,
) -> Result<Vec<u8>, (u16, String)> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        // `parse_handshake_response` reports `Eof` for an incomplete head,
        // which is the signal to read more.
        match bowser_net::websocket::parse_handshake_response(&buf, key) {
            Ok(()) => {
                let head_len = find_head_end(&buf).unwrap_or(buf.len());
                return Ok(buf[head_len..].to_vec());
            }
            Err(WsError::Eof) => {}
            Err(e) => return Err((1006, format!("handshake rejected: {e}"))),
        }
        if buf.len() > MAX_HEAD_BYTES {
            return Err((
                1006,
                format!("the handshake response head exceeded the {MAX_HEAD_BYTES}-byte limit"),
            ));
        }
        if shared.cancel.load(Ordering::SeqCst) {
            return Err((
                1006,
                "the connection was closed during the handshake".to_string(),
            ));
        }
        match conn.read(&mut chunk) {
            Ok(0) => return Err((1006, "the server closed during the handshake".to_string())),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if is_timeout(&e) => continue,
            Err(e) => return Err((1006, format!("read failed: {e}"))),
        }
    }
}

/// Resolve and dial `url`'s authority with a bounded connect (`std`'s
/// `TcpStream::connect` has no timeout, and a worker thread pinned on a
/// black-holed address would never notice a cancel).
fn dial(url: &WsUrl) -> std::io::Result<TcpStream> {
    let host = strip_brackets(url.host());
    let addrs: Vec<std::net::SocketAddr> = (host.as_str(), url.port()).to_socket_addrs()?.collect();
    let deadline = Instant::now() + Duration::from_millis(CONNECT_TIMEOUT_MS);
    let mut last = std::io::Error::new(
        std::io::ErrorKind::AddrNotAvailable,
        "no address resolved for the host",
    );
    for addr in addrs {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        match TcpStream::connect_timeout(&addr, remaining) {
            Ok(s) => return Ok(s),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Strip the brackets an IPv6 literal's serialization carries: SNI omits
/// the extension for IP literals and `ToSocketAddrs` wants the bare form.
fn strip_brackets(host: &str) -> String {
    host.strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host)
        .to_string()
}

/// A read timeout means "check the cancel flag and keep waiting".
fn is_timeout(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    )
}

/// Offset just past the blank line ending the header block.
fn find_head_end(raw: &[u8]) -> Option<usize> {
    raw.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
        .or_else(|| raw.windows(2).position(|w| w == b"\n\n").map(|p| p + 2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;
    use std::io::Write;
    use std::net::TcpListener;

    // -- fixture -----------------------------------------------------------

    /// A recording invoker that also *runs* native listeners, so the log
    /// below fills exactly the way production dispatch would.
    #[derive(Default)]
    struct RecInvoker {
        calls: RefCell<Vec<(Value, Vec<Value>)>>,
    }

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, args.to_vec()));
            if let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = crate::gc::object_kind(o)
            {
                f(heap, this, args).map_err(|e| InvokeError(format!("listener failed: {e:?}")))?;
            }
            Ok(Value::Undefined)
        }
    }

    /// Task runner handing this module's tasks to
    /// [`try_run_websocket_task`] (mirrors how `BindingRunner` chains the
    /// island dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_websocket_task(self.heap, self.ctx, &task);
        }
    }

    thread_local! {
        /// Event log: `"{type}:{extra}"` per listener invocation, where
        /// `extra` is `data`, `code` or empty.
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn log_clear() {
        LOG.with(|l| l.borrow_mut().clear());
    }

    fn log() -> Vec<String> {
        LOG.with(|l| l.borrow().clone())
    }

    /// The shared listener: records `type:data` / `type:code` for the event
    /// it received.
    fn record(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
        let Some(Value::Object(e)) = args.first().copied() else {
            LOG.with(|l| l.borrow_mut().push("<non-object>".to_string()));
            return Ok(Value::Undefined);
        };
        let ty = field(heap, e, "type");
        // `data` on a message, `code` on a close, and "" for `open`/`error`
        // (which carry neither) — the three shapes the tests assert on.
        let extra = match heap.get_property(e, Wtf8::from_str("data")) {
            Some(p) => value_text(p.value),
            None => match heap.get_property(e, Wtf8::from_str("code")) {
                Some(p) => value_text(p.value),
                None => String::new(),
            },
        };
        LOG.with(|l| l.borrow_mut().push(format!("{ty}:{extra}")));
        Ok(Value::Undefined)
    }

    fn value_text(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            Value::Int(i) => i.to_string(),
            Value::Bool(b) => b.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn field(heap: &Heap, obj: Gc<Object>, name: &str) -> String {
        match heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
        {
            Some(v) => value_text(v),
            None => "<missing>".to_string(),
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        #[allow(dead_code)] // the host holds its own clone; keep the Rc alive
        invoker: Rc<RefCell<RecInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Fx {
        /// Run the loop until nothing is pending, or `deadline` elapses.
        fn pump(&mut self, deadline: Duration) {
            let start = Instant::now();
            loop {
                {
                    let mut runner = Runner {
                        heap: &mut self.heap,
                        ctx: self.ctx,
                    };
                    self.event_loop.run_until_idle(&mut runner);
                }
                if !self.event_loop.has_pending_work() {
                    return;
                }
                if start.elapsed() > deadline {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        fn ctor(&mut self) -> Value {
            self.heap
                .get_property(self.global, Wtf8::from_str("WebSocket"))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined)
        }

        fn proto(&mut self) -> Gc<Object> {
            let Value::Object(c) = self.ctor() else {
                panic!("WebSocket ctor missing");
            };
            match self.heap.get_property(c, Wtf8::from_str("prototype")) {
                Some(p) => match p.value {
                    Value::Object(o) => o,
                    v => panic!("prototype is not an object: {v:?}"),
                },
                None => panic!("prototype missing"),
            }
        }

        /// `new WebSocket(url, protocols)` through the constructor native
        /// with the `new.target` the engine would set.
        fn construct(
            &mut self,
            url: &str,
            protocols: Option<Value>,
        ) -> Result<Gc<Object>, NativeError> {
            let c = self.ctor();
            let u = self.heap.alloc_str(url).unwrap();
            let args = match protocols {
                Some(p) => vec![Value::Str(u), p],
                None => vec![Value::Str(u)],
            };
            let prev = crate::vm::set_new_target(Some(c));
            let r = n_websocket_ctor(&mut self.heap, Value::Undefined, &args);
            crate::vm::set_new_target(prev);
            match r? {
                Value::Object(o) => Ok(o),
                v => panic!("instance is not an object: {v:?}"),
            }
        }

        /// Drive a prototype method by name.
        fn call_method(
            &mut self,
            name: &str,
            this: Gc<Object>,
            args: &[Value],
        ) -> Result<Value, NativeError> {
            let p = self.proto();
            let f = match self.heap.get_property(p, Wtf8::from_str(name)) {
                Some(p) => match p.value {
                    Value::Object(o) => o,
                    v => panic!("{name} is not a function: {v:?}"),
                },
                None => panic!("prototype.{name} missing"),
            };
            match crate::gc::object_kind(f) {
                ObjectKind::NativeFunction(n) => n(&mut self.heap, Value::Object(this), args),
                k => panic!("{name} is not a native: {k:?}"),
            }
        }

        /// Read an accessor's getter result.
        fn get_attr(&mut self, name: &str, this: Gc<Object>) -> Result<Value, NativeError> {
            let p = self.proto();
            let acc = self
                .heap
                .get_accessor(p, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no {name} accessor"));
            let Value::Object(g) = acc.get else {
                panic!("{name} getter not callable");
            };
            match crate::gc::object_kind(g) {
                ObjectKind::NativeFunction(n) => n(&mut self.heap, Value::Object(this), &[]),
                k => panic!("{name} getter is not a native: {k:?}"),
            }
        }

        /// Write through an accessor's setter.
        fn set_attr(
            &mut self,
            name: &str,
            this: Gc<Object>,
            v: Value,
        ) -> Result<Value, NativeError> {
            let p = self.proto();
            let acc = self
                .heap
                .get_accessor(p, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no {name} accessor"));
            let Value::Object(s) = acc.set else {
                panic!("{name} setter not callable");
            };
            match crate::gc::object_kind(s) {
                ObjectKind::NativeFunction(n) => n(&mut self.heap, Value::Object(this), &[v]),
                k => panic!("{name} setter is not a native: {k:?}"),
            }
        }

        /// A callable listener value (the shared `record` native).
        fn listener(&mut self) -> Value {
            let f = self
                .heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
                .unwrap();
            if let Some(fp) = self.heap.function_prototype {
                self.heap.set_prototype(f, Value::Object(fp));
            }
            Value::Object(f)
        }

        /// Register the recording listener for `ty` through
        /// `addEventListener`.
        fn listen(&mut self, ws: Gc<Object>, ty: &str) {
            let cb = self.listener();
            let t = self.heap.alloc_str(ty).unwrap();
            self.call_method("addEventListener", ws, &[Value::Str(t), cb])
                .expect("addEventListener");
        }

        /// The instance's hidden id (for table assertions).
        fn id_of(&self, ws: Gc<Object>) -> u32 {
            read_hidden_int(&self.heap, ws, WS_ID_KEY).expect("id slot") as u32
        }
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_websocket_context(self.ctx);
            log_clear();
        }
    }

    /// A fresh context id per fixture, so the thread-local host table never
    /// confuses two tests.
    fn next_ctx() -> ContextId {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(9900);
        ContextId(NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = next_ctx();
        let invoker = Rc::new(RefCell::new(RecInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        // A real clock: the workers do real socket I/O.
        let event_loop = Rc::new(EventLoop::new());
        install_websocket(&mut heap, global, ctx, event_loop.clone(), invoker_obj)
            .expect("install");
        log_clear();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    // -- canned WebSocket servers ------------------------------------------

    /// Compute the `Sec-WebSocket-Accept` value for the key a client sent,
    /// using the wire layer's own primitive (never a re-derivation, so a
    /// broken handshake in the module under test cannot be masked by a
    /// matching bug here).
    fn accept_for(request: &str) -> String {
        let key_b64 = request
            .lines()
            .find_map(|l| {
                let (name, value) = l.split_once(':')?;
                name.eq_ignore_ascii_case("sec-websocket-key")
                    .then(|| value.trim().to_string())
            })
            .expect("the client must send Sec-WebSocket-Key");
        // The wire layer takes the 16 raw nonce bytes; decode the base64.
        let raw = bowser_url::base64_decode(&key_b64).expect("key is base64");
        let mut key = [0u8; 16];
        key.copy_from_slice(&raw[..16]);
        bowser_net::websocket::accept_key(&key)
    }

    /// One unmasked server-to-client frame (RFC 6455: a server never masks).
    fn server_frame(opcode: Opcode, payload: &[u8], fin: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 10);
        let mut b0 = opcode.bits();
        if fin {
            b0 |= 0x80;
        }
        out.push(b0);
        let n = payload.len();
        if n < 126 {
            out.push(n as u8);
        } else if n <= usize::from(u16::MAX) {
            out.push(126);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        } else {
            out.push(127);
            out.extend_from_slice(&(n as u64).to_be_bytes());
        }
        out.extend_from_slice(payload);
        out
    }

    /// What a canned server does after the handshake.
    enum Script {
        /// Send these frames, then close the TCP stream.
        Send(Vec<Vec<u8>>),
        /// Send these frames, then hold the connection open (a peer that
        /// never answers a Close).
        SendAndHold(Vec<Vec<u8>>),
        /// Send these frames and wait for the client's Close, recording that
        /// it arrived.
        SendThenAwaitClose(Vec<Vec<u8>>),
        /// Answer the handshake with this raw response instead of 101.
        RawHead(String),
    }

    /// The frames a canned server read off the wire, in order.
    type Received = Arc<Mutex<Vec<(Opcode, Vec<u8>)>>>;

    /// Serve exactly one connection. Returns the port and a handle for the
    /// frames the client sent (so tests can assert on the wire).
    fn serve(script: Script) -> (u16, Received) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let received: Received = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&received);
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            // Read the request head.
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                match std::io::Read::read(&mut stream, &mut byte) {
                    Ok(1) => head.push(byte[0]),
                    _ => return,
                }
                if head.len() > 8192 {
                    return;
                }
            }
            let request = String::from_utf8_lossy(&head).into_owned();
            if let Script::RawHead(raw) = script {
                let _ = stream.write_all(raw.as_bytes());
                let _ = stream.flush();
                return;
            }
            let accept = accept_for(&request);
            let response = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            match script {
                Script::RawHead(_) => {}
                Script::Send(frames) => {
                    for f in frames {
                        let _ = stream.write_all(&f);
                        let _ = stream.flush();
                    }
                    // Drain whatever the client sent before closing, so a
                    // `send()` in flight is not lost to a reset.
                    drain_client_frames(&mut stream, &sink, Some(Duration::from_millis(200)));
                }
                Script::SendAndHold(frames) => {
                    for f in frames {
                        let _ = stream.write_all(&f);
                        let _ = stream.flush();
                    }
                    // Never answer anything; just keep the socket open so the
                    // client's close grace expires.
                    std::thread::sleep(Duration::from_secs(8));
                }
                Script::SendThenAwaitClose(frames) => {
                    for f in frames {
                        let _ = stream.write_all(&f);
                        let _ = stream.flush();
                    }
                    drain_client_frames(&mut stream, &sink, Some(Duration::from_secs(5)));
                }
            }
        });
        (port, received)
    }

    /// Read and decode masked client frames until the timeout or EOF.
    fn drain_client_frames(stream: &mut TcpStream, sink: &Received, timeout: Option<Duration>) {
        let _ = stream.set_read_timeout(timeout);
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match std::io::Read::read(stream, &mut chunk) {
                Ok(0) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => return,
            }
            loop {
                match bowser_net::websocket::decode_client_frame(&buf) {
                    Ok(Some((frame, consumed))) => {
                        if let Ok(mut s) = sink.lock() {
                            s.push((frame.opcode, frame.payload.clone()));
                        }
                        buf.drain(..consumed);
                        if frame.opcode == Opcode::Close {
                            return;
                        }
                    }
                    Ok(None) => break,
                    Err(_) => return,
                }
            }
        }
    }

    fn url_for(port: u16) -> String {
        format!("ws://127.0.0.1:{port}/chat")
    }

    /// A port that is bound and then released, so nothing listens on it.
    fn dead_port() -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        port
    }

    // -- small helpers -----------------------------------------------------

    fn own(heap: &Heap, obj: Gc<Object>, key: &str) -> Value {
        heap.get_property(obj, Wtf8::from_str(key))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn str_of(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("not a string: {other:?}"),
        }
    }

    fn int_of(v: Value) -> i32 {
        match v {
            Value::Int(i) => i,
            Value::Float(f) => f as i32,
            other => panic!("not an int: {other:?}"),
        }
    }

    /// The `type` field of every logged event, in order.
    fn types() -> Vec<String> {
        log()
            .into_iter()
            .map(|e| e.split(':').next().unwrap_or("").to_string())
            .collect()
    }

    /// The `extra` field of every logged event, in order.
    fn extras() -> Vec<String> {
        log()
            .into_iter()
            .map(|e| e.split_once(':').map(|(_, d)| d).unwrap_or("").to_string())
            .collect()
    }

    /// Pump until the socket reaches `want`, or the deadline passes.
    fn pump_until_state(fx: &mut Fx, ws: Gc<Object>, want: i32, deadline: Duration) -> i32 {
        let start = Instant::now();
        loop {
            fx.pump(Duration::from_millis(50));
            let now = int_of(fx.get_attr("readyState", ws).unwrap());
            if now == want || start.elapsed() > deadline {
                return now;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn surface_constants_prototype_and_defaults() {
        let mut fx = setup();
        let ctor = fx.ctor();
        let Value::Object(ctor_obj) = ctor else {
            panic!("ctor not an object");
        };
        let proto = fx.proto();

        // WebIDL constants live on both the interface object and the
        // prototype, non-writable / non-configurable.
        for obj in [ctor_obj, proto] {
            assert_eq!(int_of(own(&fx.heap, obj, "CONNECTING")), 0);
            assert_eq!(int_of(own(&fx.heap, obj, "OPEN")), 1);
            assert_eq!(int_of(own(&fx.heap, obj, "CLOSING")), 2);
            assert_eq!(int_of(own(&fx.heap, obj, "CLOSED")), 3);
            let p = fx.heap.get_property(obj, Wtf8::from_str("OPEN")).unwrap();
            assert!(!p.writable, "OPEN must be read-only");
            assert!(!p.configurable, "OPEN must be non-configurable");
        }
        assert_eq!(own(&fx.heap, proto, "constructor"), Value::Object(ctor_obj));
        let sym = fx
            .heap
            .well_known_symbol(WellKnown::ToStringTag)
            .expect("tag symbol");
        let tag = fx
            .heap
            .get_property_key(proto, PropKey::Symbol(sym))
            .map(|p| p.value);
        assert_eq!(tag.map(str_of).as_deref(), Some("WebSocket"));

        // A fresh instance: CONNECTING, the resolved url, empty
        // protocol/extensions, no buffered bytes.
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        assert_eq!(int_of(fx.get_attr("readyState", ws).unwrap()), CONNECTING);
        assert_eq!(
            str_of(fx.get_attr("url", ws).unwrap()),
            url_for(port),
            "url reports the resolved serialization"
        );
        assert_eq!(str_of(fx.get_attr("protocol", ws).unwrap()), "");
        assert_eq!(str_of(fx.get_attr("extensions", ws).unwrap()), "");
        assert_eq!(int_of(fx.get_attr("bufferedAmount", ws).unwrap()), 0);
        assert_eq!(str_of(fx.get_attr("binaryType", ws).unwrap()), "blob");
        // The instance's prototype chain reaches WebSocket.prototype.
        assert_eq!(fx.heap.get(ws).prototype, Value::Object(proto));
        // Attributes are read-only: the setter accepts and ignores.
        fx.set_attr("readyState", ws, Value::Int(7)).unwrap();
        assert_eq!(int_of(fx.get_attr("readyState", ws).unwrap()), CONNECTING);
        // `binaryType` accepts the two enum values and ignores anything else.
        let abs = fx.heap.alloc_str("arraybuffer").unwrap();
        fx.set_attr("binaryType", ws, Value::Str(abs)).unwrap();
        assert_eq!(
            str_of(fx.get_attr("binaryType", ws).unwrap()),
            "arraybuffer"
        );
        let bogus = fx.heap.alloc_str("BLOB").unwrap();
        fx.set_attr("binaryType", ws, Value::Str(bogus)).unwrap();
        assert_eq!(
            str_of(fx.get_attr("binaryType", ws).unwrap()),
            "arraybuffer",
            "an unknown binaryType leaves the previous value alone"
        );
    }

    #[test]
    fn construct_validates_url_protocols_and_the_socket_cap() {
        let mut fx = setup();

        // Scheme rewriting: http → ws, https → wss.
        assert_eq!(
            resolve_url(&mut fx.heap, fx.ctx, "http://example.com/chat").unwrap(),
            "ws://example.com/chat"
        );
        assert_eq!(
            resolve_url(&mut fx.heap, fx.ctx, "https://example.com/a?b=1").unwrap(),
            "wss://example.com/a?b=1"
        );
        // Any other scheme is refused.
        let err = resolve_url(&mut fx.heap, fx.ctx, "ftp://example.com/").unwrap_err();
        assert!(format!("{err:?}").contains("not allowed"), "{err:?}");
        // An empty URL is its own message.
        let err = resolve_url(&mut fx.heap, fx.ctx, "").unwrap_err();
        assert!(format!("{err:?}").contains("URL is empty"), "{err:?}");

        // Credentials and fragments are the wire layer's refusals.
        let err = fx
            .construct("ws://user:pw@127.0.0.1:1/x", None)
            .expect_err("credentials must throw");
        assert!(format!("{err:?}").contains("credentials"), "{err:?}");
        let err = fx
            .construct("ws://127.0.0.1:1/x#frag", None)
            .expect_err("a fragment must throw");
        assert!(format!("{err:?}").contains("fragment"), "{err:?}");

        // A missing argument is the WebIDL arity error.
        let c = fx.ctor();
        let prev = crate::vm::set_new_target(Some(c));
        let r = n_websocket_ctor(&mut fx.heap, Value::Undefined, &[]);
        crate::vm::set_new_target(prev);
        let err = r.expect_err("no url must throw");
        assert!(
            format!("{err:?}").contains("1 argument required"),
            "{err:?}"
        );

        // protocols: a bad token, a duplicate, and a non-string entry.
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let url = url_for(port);
        let bad = fx.heap.alloc_str("not a token").unwrap();
        let err = fx
            .construct(&url, Some(Value::Str(bad)))
            .expect_err("a bad protocol token must throw");
        assert!(format!("{err:?}").contains("not a valid token"), "{err:?}");

        let a = fx.heap.alloc_str("chat").unwrap();
        let a2 = fx.heap.alloc_str("CHAT").unwrap();
        let arr = fx.heap.new_dense_array().unwrap();
        // Two protocols that differ only by case are a duplicate.
        let c1 = fx.heap.alloc_str("chat").unwrap();
        let c2 = fx.heap.alloc_str("CHAT").unwrap();
        fx.heap.dense_push(arr, Value::Str(c1)).unwrap();
        fx.heap.dense_push(arr, Value::Str(c2)).unwrap();
        let err = fx
            .construct(&url, Some(Value::Object(arr)))
            .expect_err("a duplicate protocol must throw");
        assert!(format!("{err:?}").contains("duplicated"), "{err:?}");
        let _ = (a, a2);

        // A valid array is accepted (then dropped: nothing is offered).
        let ok = fx.heap.new_dense_array().unwrap();
        let chat = fx.heap.alloc_str("chat").unwrap();
        fx.heap.dense_push(ok, Value::Str(chat)).unwrap();
        let ws = fx
            .construct(&url, Some(Value::Object(ok)))
            .expect("a valid protocol list is accepted");
        assert_eq!(str_of(fx.get_attr("protocol", ws).unwrap()), "");

        // A non-string, non-array protocols argument throws.
        let err = fx
            .construct(&url, Some(Value::Int(5)))
            .expect_err("a number is not a protocols argument");
        assert!(format!("{err:?}").contains("must be a string"), "{err:?}");

        // The per-context cap: after `MAX_CONCURRENT_SOCKETS` the next
        // construction throws before anything observable lands. An earlier
        // construction in this test already holds one slot.
        let already = HOSTS.with(|h| {
            h.borrow()
                .get(&fx.ctx.0)
                .map(|host| host.sockets.len())
                .unwrap_or(0)
        });
        assert_eq!(
            already, 1,
            "the valid-protocol construct above holds a slot"
        );
        let mut made = 0usize;
        loop {
            match fx.construct(&url, None) {
                Ok(_) => made += 1,
                Err(e) => {
                    assert!(format!("{e:?}").contains("already has"), "{e:?}");
                    break;
                }
            }
            assert!(made <= MAX_CONCURRENT_SOCKETS, "the cap never fired");
        }
        assert_eq!(already + made, MAX_CONCURRENT_SOCKETS);
    }

    // -- handshake and open ------------------------------------------------

    #[test]
    fn handshake_opens_and_delivers_a_text_message() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::Send(vec![server_frame(
            Opcode::Text,
            b"hello",
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fx.listen(ws, "open");
        fx.listen(ws, "message");
        fx.listen(ws, "close");
        assert_eq!(
            pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10)),
            CLOSED,
            "the server closes after its one frame"
        );
        // `open` first, then the message, then the close the TCP EOF
        // implies (the server never sent a Close frame).
        assert_eq!(extras(), ["", "hello", "1006"]);
        assert_eq!(types(), ["open", "message", "close"]);
    }

    #[test]
    fn fragmented_text_message_is_reassembled_and_binary_goes_to_arraybuffer() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::Send(vec![
            server_frame(Opcode::Text, b"Hel", false),
            server_frame(Opcode::Continuation, b"lo", true),
            server_frame(Opcode::Binary, &[0xDE, 0xAD, 0xBE, 0xEF], true),
        ]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        // `arraybuffer` so the payload is a byte buffer, not a Blob.
        let abs = fx.heap.alloc_str("arraybuffer").unwrap();
        fx.set_attr("binaryType", ws, Value::Str(abs)).unwrap();
        fx.listen(ws, "message");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        // The text fragment pair is one message; the binary frame another.
        let logged = extras();
        assert_eq!(logged.len(), 2, "two messages: {logged:?}");
        assert_eq!(logged[0], "Hello", "the fragment pair reassembles to text");
        // The binary `data` is an ArrayBuffer, so `record` prints its debug
        // form; `binary_message_data_is_a_real_byte_buffer_of_the_right_length`
        // is the byte-exact check.
        assert!(logged[1].starts_with("Object("), "{logged:?}");
    }

    #[test]
    fn binary_message_data_is_a_real_byte_buffer_of_the_right_length() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::Send(vec![server_frame(
            Opcode::Binary,
            b"\x00\x01\x02\x03",
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        let abs = fx.heap.alloc_str("arraybuffer").unwrap();
        fx.set_attr("binaryType", ws, Value::Str(abs)).unwrap();
        // Capture the raw `data` value instead of describing it.
        fn capture(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let Some(Value::Object(e)) = args.first().copied() else {
                return Ok(Value::Undefined);
            };
            let data = heap
                .get_property(e, Wtf8::from_str("data"))
                .map(|p| p.value);
            let described = match data {
                Some(Value::Object(o)) => match crate::gc::object_kind(o) {
                    ObjectKind::ArrayBuffer => format!(
                        "ArrayBuffer:{}",
                        heap.object_bytes(o).map(<[u8]>::len).unwrap_or(0)
                    ),
                    other => format!("other:{other:?}"),
                },
                Some(v) => format!("scalar:{}", value_text(v)),
                None => "<missing>".to_string(),
            };
            LOG.with(|l| l.borrow_mut().push(format!("data:{described}")));
            Ok(Value::Undefined)
        }
        let f = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(capture)))
            .unwrap();
        let ty = fx.heap.alloc_str("message").unwrap();
        fx.call_method("addEventListener", ws, &[Value::Str(ty), Value::Object(f)])
            .expect("addEventListener");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        assert_eq!(extras(), ["ArrayBuffer:4"], "byte-exact binary payload");
    }

    #[test]
    fn binary_type_blob_yields_a_blob_when_the_realm_has_one() {
        let mut fx = setup();
        // Install a minimal `Blob` + `Blob.prototype` on the global, which is
        // all the module's mint path needs (it chains to the realm's
        // prototype and stamps the identity slots through the blob seam).
        let blob_ctor = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let blob_proto = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        if let Some(op) = fx.heap.object_prototype {
            fx.heap.set_prototype(blob_proto, Value::Object(op));
        }
        fx.heap
            .define_property_str(
                blob_ctor,
                "prototype",
                Property::data(Value::Object(blob_proto)),
            )
            .unwrap();
        fx.heap
            .define_property_str(fx.global, "Blob", Property::data(Value::Object(blob_ctor)))
            .unwrap();
        crate::bindings_blob::install_blob(
            &mut fx.heap,
            fx.global,
            fx.ctx,
            fx.event_loop.clone(),
            fx.invoker.clone(),
        )
        .expect("install blob");

        let (port, _rx) = serve(Script::Send(vec![server_frame(
            Opcode::Binary,
            b"abc",
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fn capture(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let Some(Value::Object(e)) = args.first().copied() else {
                return Ok(Value::Undefined);
            };
            let data = heap
                .get_property(e, Wtf8::from_str("data"))
                .map(|p| p.value);
            let described = match data {
                Some(Value::Object(o)) => {
                    // A real Blob carries `size` and a `Blob.prototype`
                    // ancestor; the island's identity slots are hidden, so
                    // `size` is the observable proof.
                    let is_blob = heap
                        .get_property(o, Wtf8::from_str("\u{0}bowser:blob-id"))
                        .is_some();
                    format!("obj:blob={is_blob}")
                }
                Some(v) => format!("scalar:{}", value_text(v)),
                None => "<missing>".to_string(),
            };
            LOG.with(|l| l.borrow_mut().push(format!("data:{described}")));
            Ok(Value::Undefined)
        }
        let f = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(capture)))
            .unwrap();
        let ty = fx.heap.alloc_str("message").unwrap();
        fx.call_method("addEventListener", ws, &[Value::Str(ty), Value::Object(f)])
            .expect("addEventListener");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        assert_eq!(extras(), ["obj:blob=true"], "binaryType=blob mints a Blob");
    }

    #[test]
    fn ping_is_answered_with_a_pong() {
        let mut fx = setup();
        let (port, rx) = serve(Script::SendThenAwaitClose(vec![server_frame(
            Opcode::Ping,
            b"probe",
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        // Close so the server stops and hands back what it read.
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));
        let reason = fx.heap.alloc_str("done").unwrap();
        fx.call_method("close", ws, &[Value::Int(1000), Value::Str(reason)])
            .expect("close");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(150));
        let got = rx.lock().unwrap().clone();
        let opcodes: Vec<Opcode> = got.iter().map(|(o, _)| *o).collect();
        assert!(
            opcodes.contains(&Opcode::Pong),
            "Ping must be answered: {got:?}"
        );
        let pong = got.iter().find(|(o, _)| *o == Opcode::Pong).unwrap();
        assert_eq!(pong.1, b"probe", "the Pong echoes the Ping payload");
    }

    // -- send() ------------------------------------------------------------

    #[test]
    fn send_writes_text_and_binary_frames_onto_the_wire() {
        let mut fx = setup();
        let (port, rx) = serve(Script::SendThenAwaitClose(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));
        assert_eq!(int_of(fx.get_attr("readyState", ws).unwrap()), OPEN);

        // Text.
        let hi = fx.heap.alloc_str("hi there").unwrap();
        fx.call_method("send", ws, &[Value::Str(hi)])
            .expect("send text");

        // Binary through an ArrayBuffer.
        let buf = array_buffer_value(&mut fx.heap, &[1, 2, 3]).expect("buffer");
        fx.call_method("send", ws, &[buf]).expect("send buffer");

        // Binary through a Uint8Array view.
        let view =
            crate::builtin_typedarray::uint8array_from_bytes(&mut fx.heap, &[9, 8], Value::Null)
                .expect("uint8 view");
        fx.call_method("send", ws, &[view]).expect("send view");

        // Non-string primitives go as text (WebIDL DOMString).
        fx.call_method("send", ws, &[Value::Int(42)])
            .expect("send int");

        let reason = fx.heap.alloc_str("bye").unwrap();
        fx.call_method("close", ws, &[Value::Int(1000), Value::Str(reason)])
            .expect("close");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(150));

        let got = rx.lock().unwrap().clone();
        let sent: Vec<(Opcode, Vec<u8>)> = got
            .into_iter()
            .filter(|(o, _)| *o != Opcode::Close)
            .collect();
        assert_eq!(sent.len(), 4, "four data frames: {sent:?}");
        assert_eq!(sent[0], (Opcode::Text, b"hi there".to_vec()));
        assert_eq!(sent[1], (Opcode::Binary, vec![1, 2, 3]));
        assert_eq!(sent[2], (Opcode::Binary, vec![9, 8]));
        assert_eq!(sent[3], (Opcode::Text, b"42".to_vec()));
    }

    #[test]
    fn send_before_open_throws_invalid_state() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        // Still CONNECTING: the spec refuses.
        let payload = fx.heap.alloc_str("x").unwrap();
        let err = fx
            .call_method("send", ws, &[Value::Str(payload)])
            .expect_err("send while CONNECTING must throw");
        assert!(format!("{err:?}").contains("InvalidStateError"), "{err:?}");
        // ...and the same after the close.
        let reason = fx.heap.alloc_str("").unwrap();
        fx.call_method("close", ws, &[Value::Int(1000), Value::Str(reason)])
            .expect("close");
        let err = fx
            .call_method("send", ws, &[Value::Str(payload)])
            .expect_err("send after close must throw");
        assert!(format!("{err:?}").contains("InvalidStateError"), "{err:?}");
    }

    #[test]
    fn send_with_no_argument_throws() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));
        let err = fx
            .call_method("send", ws, &[])
            .expect_err("an argument is required");
        assert!(
            format!("{err:?}").contains("1 argument required"),
            "{err:?}"
        );
    }

    // -- close -------------------------------------------------------------

    #[test]
    fn close_sends_a_close_frame_with_the_code_and_reason() {
        let mut fx = setup();
        let (port, rx) = serve(Script::SendThenAwaitClose(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));
        let reason = fx.heap.alloc_str("going away").unwrap();
        fx.call_method("close", ws, &[Value::Int(1001), Value::Str(reason)])
            .expect("close");
        assert_eq!(
            int_of(fx.get_attr("readyState", ws).unwrap()),
            CLOSING,
            "close() moves to CLOSING immediately"
        );
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(200));
        let got = rx.lock().unwrap().clone();
        let close = got
            .iter()
            .find(|(o, _)| *o == Opcode::Close)
            .expect("a Close frame must reach the server");
        // 1001 in big-endian, then the UTF-8 reason.
        assert_eq!(close.1[0..2], [0x03, 0xE9]);
        assert_eq!(&close.1[2..], b"going away");
    }

    #[test]
    fn close_validates_the_code_and_reason() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));

        // 1005/1006/1015 must never be sent; 1004 is reserved.
        for bad in [1005i32, 1006, 1015, 1004, 999, 5000] {
            let err = fx
                .call_method("close", ws, &[Value::Int(bad)])
                .expect_err("an invalid code must throw");
            assert!(
                format!("{err:?}").contains("not a valid close code"),
                "code {bad}: {err:?}"
            );
        }
        // App codes and 1000/1011/3000/4999 are fine — but the socket is
        // still open, so a fractional code is the remaining gate.
        let err = fx
            .call_method("close", ws, &[Value::Float(1000.5)])
            .expect_err("a fractional code must throw");
        assert!(format!("{err:?}").contains("must be an integer"), "{err:?}");
        // A reason over 123 bytes is refused.
        let long = "x".repeat(MAX_CLOSE_REASON_BYTES + 1);
        let long_str = fx.heap.alloc_str(&long).unwrap();
        let err = fx
            .call_method("close", ws, &[Value::Int(1000), Value::Str(long_str)])
            .expect_err("an over-long reason must throw");
        assert!(format!("{err:?}").contains("at most"), "{err:?}");
    }

    #[test]
    fn close_while_connecting_fails_without_firing_open() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fx.listen(ws, "open");
        fx.listen(ws, "close");
        assert_eq!(int_of(fx.get_attr("readyState", ws).unwrap()), CONNECTING);
        fx.call_method("close", ws, &[]).expect("close");
        assert_eq!(int_of(fx.get_attr("readyState", ws).unwrap()), CLOSED);
        // The close event is 1006 and no `open` precedes it.
        assert_eq!(extras(), ["1006"]);
        assert_eq!(types(), ["close"]);
        // A second close is a no-op.
        fx.call_method("close", ws, &[]).expect("close again");
        fx.pump(Duration::from_millis(200));
        assert_eq!(log().len(), 1, "close() is idempotent");
    }

    #[test]
    fn peer_close_is_reported_with_its_code_and_echoed() {
        let mut fx = setup();
        let mut payload = Vec::new();
        payload.extend_from_slice(&1000u16.to_be_bytes());
        payload.extend_from_slice(b"bye");
        let (port, rx) = serve(Script::SendThenAwaitClose(vec![server_frame(
            Opcode::Close,
            &payload,
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fx.listen(ws, "open");
        fx.listen(ws, "close");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        // type:extra — open carries no extra, close carries the code.
        assert_eq!(extras(), ["", "1000"]);
        // The client echoed the Close (RFC 6455 §5.5.1).
        std::thread::sleep(Duration::from_millis(200));
        let got = rx.lock().unwrap().clone();
        assert!(
            got.iter()
                .any(|(o, p)| *o == Opcode::Close && p == &payload),
            "the peer's Close must be echoed: {got:?}"
        );
    }

    #[test]
    fn close_was_clean_is_true_only_when_the_page_initiated_it() {
        let mut fx = setup();
        let mut payload = Vec::new();
        payload.extend_from_slice(&1000u16.to_be_bytes());
        let (port, _rx) = serve(Script::SendThenAwaitClose(vec![server_frame(
            Opcode::Close,
            &payload,
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fn watch_clean(
            heap: &mut Heap,
            _this: Value,
            args: &[Value],
        ) -> Result<Value, NativeError> {
            let Some(Value::Object(e)) = args.first().copied() else {
                return Ok(Value::Undefined);
            };
            let clean = heap
                .get_property(e, Wtf8::from_str("wasClean"))
                .map(|p| p.value.is_truthy())
                .unwrap_or(false);
            LOG.with(|l| l.borrow_mut().push(format!("clean:{clean}")));
            Ok(Value::Undefined)
        }
        let f = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(watch_clean)))
            .unwrap();
        let ty = fx.heap.alloc_str("close").unwrap();
        fx.call_method("addEventListener", ws, &[Value::Str(ty), Value::Object(f)])
            .expect("addEventListener");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        // Nobody on the page side sent a Close first, so this is unclean
        // even though the frame carried 1000. (`extras` returns what
        // follows the listener's own `clean:` prefix.)
        assert_eq!(extras(), ["false"]);
    }

    // -- failures ----------------------------------------------------------

    #[test]
    fn refused_connection_fires_error_then_close() {
        let mut fx = setup();
        let ws = fx
            .construct(&url_for(dead_port()), None)
            .expect("construct");
        fx.listen(ws, "open");
        fx.listen(ws, "error");
        fx.listen(ws, "close");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        assert_eq!(types(), ["error", "close"], "no open, error then close");
        assert_eq!(extras()[1], "1006", "an abnormal closure");
    }

    #[test]
    fn handshake_rejection_closes_without_opening() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::RawHead(
            "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_string(),
        ));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fx.listen(ws, "open");
        fx.listen(ws, "error");
        fx.listen(ws, "close");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        assert_eq!(types(), ["error", "close"]);
        assert!(!log().iter().any(|e| e.starts_with("open")));
    }

    #[test]
    fn invalid_utf8_text_frame_fails_with_1007() {
        let mut fx = setup();
        // A lone continuation byte: not valid UTF-8.
        let (port, _rx) = serve(Script::Send(vec![server_frame(
            Opcode::Text,
            &[0x80, 0x80],
            true,
        )]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        fx.listen(ws, "message");
        fx.listen(ws, "error");
        fx.listen(ws, "close");
        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        assert_eq!(types(), ["error", "close"], "no message is delivered");
        assert_eq!(extras()[1], "1007");
    }

    #[test]
    fn peer_silence_after_close_expires_the_grace() {
        let mut fx = setup();
        // The server never answers the Close.
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));
        fx.listen(ws, "close");
        fx.call_method("close", ws, &[]).expect("close");
        // CLOSE_GRACE_MS is 5s plus poll latency; allow generous slack.
        assert_eq!(
            pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(20)),
            CLOSED,
            "the grace timer must end the connection"
        );
        assert_eq!(extras(), ["1006"], "an unanswered close is 1006");
    }

    // -- listener surface --------------------------------------------------

    #[test]
    fn listener_surface_attributes_and_remove() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::Send(vec![server_frame(Opcode::Text, b"m", true)]));
        let ws = fx.construct(&url_for(port), None).expect("construct");

        // `onmessage` is the first listener; a non-callable assignment
        // clears it.
        let cb = fx.listener();
        fx.set_attr("onmessage", ws, cb).expect("set handler");
        assert!(!fx.get_attr("onmessage", ws).unwrap().is_undefined());
        fx.set_attr("onerror", ws, Value::Int(1)).expect("set");
        assert_eq!(fx.get_attr("onerror", ws).unwrap(), Value::Null);

        // A listener removed before delivery never runs.
        let removed = fx.listener();
        let ty = fx.heap.alloc_str("message").unwrap();
        fx.call_method("addEventListener", ws, &[Value::Str(ty), removed])
            .expect("add");
        fx.call_method("removeEventListener", ws, &[Value::Str(ty), removed])
            .expect("remove");

        pump_until_state(&mut fx, ws, CLOSED, Duration::from_secs(10));
        // Only the attribute fired.
        assert_eq!(extras(), ["m"]);
        // Removing an unregistered listener is a no-op.
        fx.call_method("removeEventListener", ws, &[Value::Str(ty), removed])
            .expect("remove again");
        // A non-callable listener is ignored on both paths.
        fx.call_method("addEventListener", ws, &[Value::Str(ty), Value::Int(3)])
            .expect("add non-callable");
    }

    #[test]
    fn listener_cap_and_duplicates_are_ignored() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        let ty = fx.heap.alloc_str("message").unwrap();
        let cb = fx.listener();
        // Registering the same listener twice stores it once.
        for _ in 0..3 {
            fx.call_method("addEventListener", ws, &[Value::Str(ty), cb])
                .expect("add");
        }
        let arr = listeners_of(&mut fx.heap, ws, "message").expect("listener array");
        assert_eq!(fx.heap.dense_len(arr), 1, "duplicates collapse");
        // Past the cap the extra registrations are silently dropped.
        for _ in 0..(MAX_LISTENERS_PER_TYPE + 8) {
            let next = fx.listener();
            fx.call_method("addEventListener", ws, &[Value::Str(ty), next])
                .expect("add");
        }
        let arr = listeners_of(&mut fx.heap, ws, "message").expect("listener array");
        assert_eq!(fx.heap.dense_len(arr) as usize, MAX_LISTENERS_PER_TYPE);
    }

    // -- rejects / brand ---------------------------------------------------

    #[test]
    fn foreign_receivers_are_rejected_by_every_native() {
        let mut fx = setup();
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (name, args) in [
            ("send", vec![Value::Int(1)]),
            ("close", vec![]),
            ("addEventListener", vec![Value::Int(1), Value::Int(2)]),
            ("removeEventListener", vec![Value::Int(1), Value::Int(2)]),
        ] {
            let err = fx
                .call_method(name, foreign, &args)
                .expect_err("a plain object is not a WebSocket");
            assert!(format!("{err:?}").contains("invalid receiver"), "{err:?}");
        }
        for name in [
            "readyState",
            "url",
            "protocol",
            "extensions",
            "bufferedAmount",
        ] {
            let err = fx
                .get_attr(name, foreign)
                .expect_err("a plain object is not a WebSocket");
            assert!(format!("{err:?}").contains("invalid receiver"), "{err:?}");
        }
        let err = fx
            .set_attr("binaryType", foreign, Value::Int(1))
            .expect_err("a plain object is not a WebSocket");
        assert!(format!("{err:?}").contains("invalid receiver"), "{err:?}");
    }

    // -- teardown / runner -------------------------------------------------

    #[test]
    fn teardown_cancels_and_is_idempotent() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        pump_until_state(&mut fx, ws, OPEN, Duration::from_secs(10));
        let id = fx.id_of(ws);
        assert!(HOSTS.with(|h| h.borrow().contains_key(&fx.ctx.0)));
        remove_websocket_context(fx.ctx);
        assert!(
            !HOSTS.with(|h| h.borrow().contains_key(&fx.ctx.0)),
            "the host table is cleared"
        );
        // A second teardown is a no-op (and a context that never installed
        // one is too).
        remove_websocket_context(fx.ctx);
        remove_websocket_context(ContextId(fx.ctx.0.wrapping_add(1000)));
        // The instance is still readable; only the transport is gone.
        assert_eq!(int_of(fx.get_attr("readyState", ws).unwrap()), OPEN);
        assert_eq!(id, fx.id_of(ws));
    }

    #[test]
    fn try_run_websocket_task_ignores_foreign_callback_ids() {
        let mut fx = setup();
        let (port, _rx) = serve(Script::SendAndHold(vec![]));
        let ws = fx.construct(&url_for(port), None).expect("construct");
        let id = fx.id_of(ws);
        let _ = id;
        // A timer id that belongs to no socket of this context is declined,
        // so the embedder's runner falls through to the next island.
        let foreign = Task::FireTimer {
            timer_id: 1,
            callback: 0x1234_5678,
        };
        assert!(!try_run_websocket_task(&mut fx.heap, fx.ctx, &foreign));
        // A non-timer task is declined too.
        assert!(!try_run_websocket_task(
            &mut fx.heap,
            fx.ctx,
            &Task::PromiseJob { job: 0 },
        ));
        // And a context that never installed the module.
        assert!(!try_run_websocket_task(
            &mut fx.heap,
            ContextId(fx.ctx.0.wrapping_add(777)),
            &foreign,
        ));
    }

    #[test]
    fn callback_ids_start_at_the_module_base() {
        let fx = setup();
        assert_eq!(FIRST_WEBSOCKET_CALLBACK_ID, 0xF500_0000);
        let start = HOSTS.with(|h| {
            h.borrow()
                .get(&fx.ctx.0)
                .map(|host| host.next_callback)
                .unwrap_or(0)
        });
        assert_eq!(start, FIRST_WEBSOCKET_CALLBACK_ID);
        HOSTS.with(|h| {
            let mut h = h.borrow_mut();
            let host = h.get_mut(&fx.ctx.0).unwrap();
            host.next_callback = 0x7FFF_FFFF;
            assert_eq!(host.next_callback(), 0x7FFF_FFFF);
            assert_eq!(host.next_callback, FIRST_WEBSOCKET_CALLBACK_ID);
        });
    }

    // -- pure helpers ------------------------------------------------------

    #[test]
    fn token_and_protocol_helpers() {
        // Tokens per RFC 9110 §5.6.2.
        assert!(is_http_token(b"chat"));
        assert!(is_http_token(b"v1.chat-x_y"));
        assert!(is_http_token(b"!#$%&'*+-.^_`|~"));
        assert!(!is_http_token(b""));
        assert!(!is_http_token(b"has space"));
        assert!(!is_http_token(b"has:colon"));
        assert!(!is_http_token(b"has/slash"));
        assert!(
            !is_http_token("caf\u{e9}".as_bytes()),
            "non-ASCII is not a token"
        );
    }

    #[test]
    fn head_end_and_scheme_rewrite_helpers() {
        // "HTTP/1.1 101\r\nA: b\r\n\r\n" is 22 bytes.
        assert_eq!(find_head_end(b"HTTP/1.1 101\r\nA: b\r\n\r\nrest"), Some(22));
        // "HTTP/1.1 101\nA: b\n\n" is 19 bytes.
        assert_eq!(find_head_end(b"HTTP/1.1 101\nA: b\n\nrest"), Some(19));
        assert_eq!(find_head_end(b"HTTP/1.1 101\r\n"), None);
        assert_eq!(strip_brackets("[::1]"), "::1");
        assert_eq!(strip_brackets("example.com"), "example.com");
        // Every opcode this module sends or expects round-trips.
        for op in [
            Opcode::Text,
            Opcode::Binary,
            Opcode::Close,
            Opcode::Ping,
            Opcode::Pong,
        ] {
            let frame = server_frame(op, b"x", true);
            let (decoded, consumed) = bowser_net::websocket::decode_frame(&frame)
                .expect("decode")
                .expect("complete");
            assert_eq!(consumed, frame.len());
            assert_eq!(decoded.opcode, op);
            assert_eq!(decoded.payload, b"x");
        }
    }
}
