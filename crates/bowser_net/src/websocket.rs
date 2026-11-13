//! RFC 6455 WebSocket client: opening handshake and frame codec.
//!
//! Standard-library Rust only. See /AGENTS.md.
//!
//! This module is the wire layer for the `WebSocket` web API. It knows
//! nothing about the DOM, the event loop, or JavaScript: it builds the
//! HTTP/1.1 upgrade request, validates the `101 Switching Protocols`
//! response (RFC 6455 §4.1, §4.2.2), and encodes/decodes the frame layer
//! (§5). A later wave binds it to a socket and to JS.
//!
//! Scope of what lives here:
//!
//! * [`WsUrl`] — the `ws:`/`wss:` URL decomposed into the pieces the
//!   request needs (scheme, host, port, request-target). Parsing reuses
//!   [`bowser_url`], so percent-encoding, IDNA, and default-port rules are
//!   the same ones the rest of the engine uses.
//! * [`handshake_request`] / [`parse_handshake_response`] — the opening
//!   handshake. Response head parsing reuses [`crate::http1`], so header
//!   syntax rules (rejecting `obs-fold`, whitespace before the colon,
//!   illegal value bytes) are shared with the fetch stack rather than
//!   re-derived.
//! * [`encode_client_frame`] / [`decode_frame`] — the frame codec, plus
//!   [`MessageAssembler`] for the fragmentation layer.
//!
//! Deliberate decisions, documented so callers are not surprised:
//!
//! * **SHA-1 is implemented here, not in `crypto`.** `Sec-WebSocket-Accept`
//!   needs SHA-1 (RFC 6455 §4.2.2). The `crypto.subtle.digest` binding is
//!   the one in-engine consumer that needs it as a callable primitive, so
//!   the ~60-line implementation is `pub` here (bowser's only SHA-1 — no
//!   second fork) instead of living in `crypto` unexported. The input
//!   is a public 16-byte nonce, not key material, so there is nothing to
//!   zeroize.
//! * **Base64 is implemented here, not imported.** `bowser_url` exports
//!   `base64_encode`, but the handshake needs one tiny, self-contained
//!   encoder for a 16-byte key and a 20-byte digest; duplicating 20 lines
//!   keeps this module's dependency surface at "`std` plus the two crate
//!   modules above".
//! * **Text payloads are not UTF-8 validated.** RFC 6455 §5.6 requires a
//!   text message to be valid UTF-8 and a client to fail the connection
//!   otherwise, but that check belongs where the message is handed to
//!   JavaScript (`WebSocket` delivers a JS string). Doing it here would
//!   validate twice and would also mean partial-message validation state
//!   in the codec. [`MessageAssembler`] therefore hands back raw bytes and
//!   documents the requirement at the call site.
//! * **Non-minimal length encodings are accepted.** RFC 6455 §5.2 says a
//!   sender MUST use the minimal length encoding; a receiver that rejected
//!   everything else would break on peers that pad. Decoding is tolerant,
//!   encoding is minimal.
//! * **No extensions and no subprotocols.** Nothing is negotiated, so
//!   RSV1/RSV2/RSV3 must be zero on every frame and a handshake response
//!   that selects an extension or a subprotocol is rejected rather than
//!   silently ignored.
//!
//! Frame layout (RFC 6455 §5.2), for reference:
//!
//! ```text
//!  0                   1                   2                   3
//!  0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
//! +-+-+-+-+-------+-+-------------+-------------------------------+
//! |F|R|R|R| opcode|M| Payload len |    Extended payload length    |
//! |I|S|S|S|  (4)  |A|     (7)     |             (16/64)           |
//! |N|V|V|V|       |S|             |   (if payload len==126/127)   |
//! | |1|2|3|       |K|             |                               |
//! +-+-+-+-+-------+-+-------------+ - - - - - - - - - - - - - - - +
//! |     Extended payload length continued, if payload len == 127  |
//! + - - - - - - - - - - - - - - - +-------------------------------+
//! |                               |Masking-key, if MASK set to 1  |
//! +-------------------------------+-------------------------------+
//! | Masking-key (continued)       |          Payload Data         |
//! +-------------------------------- - - - - - - - - - - - - - - - +
//! ```

use std::error::Error;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::http1::{self, HttpError};

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

/// Largest payload accepted in a single frame (16 MiB).
///
/// A frame length is attacker-controlled: the 64-bit form can name a
/// payload no process could hold. The cap is checked against the length
/// field *before* anything is allocated or copied, so a hostile frame
/// costs one comparison. It also bounds the copy done by [`decode_frame`],
/// which returns an owned payload.
pub const MAX_FRAME_PAYLOAD: usize = 16 * 1024 * 1024;

/// Largest payload accepted in a reassembled message (64 MiB).
///
/// Fragmentation means a message's size is not known until its final
/// frame, so [`MessageAssembler`] enforces this cumulatively and fails the
/// connection as soon as the total crosses it.
pub const MAX_MESSAGE_PAYLOAD: usize = 64 * 1024 * 1024;

/// Largest payload a control frame may carry (RFC 6455 §5.5).
pub const MAX_CONTROL_PAYLOAD: usize = 125;

/// Close status used when a Close frame carries no status code
/// (RFC 6455 §7.1.5: "no status code was present").
pub const NO_STATUS_CODE: u16 = 1005;

/// The handshake GUID (RFC 6455 §1.3).
const WS_GUID: &[u8; 36] = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// The only protocol version this client speaks (RFC 6455 §4.1).
const WS_VERSION: &str = "13";

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Every way the WebSocket handshake or frame codec can fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsError {
    /// The input ended in the middle of a message that must be complete:
    /// a truncated handshake response head.
    Eof,
    /// The URL is not a usable `ws:`/`wss:` URL.
    InvalidUrl(&'static str),
    /// The peer violated RFC 6455, or answered the handshake in a way this
    /// client must not accept.
    Protocol(&'static str),
    /// A single frame's payload exceeded [`MAX_FRAME_PAYLOAD`].
    FrameTooLarge,
    /// A reassembled message exceeded [`MAX_MESSAGE_PAYLOAD`].
    MessageTooLarge,
}

impl fmt::Display for WsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WsError::Eof => f.write_str("unexpected end of input"),
            WsError::InvalidUrl(why) => write!(f, "invalid WebSocket URL: {why}"),
            WsError::Protocol(why) => write!(f, "WebSocket protocol error: {why}"),
            WsError::FrameTooLarge => write!(
                f,
                "WebSocket frame payload exceeds {MAX_FRAME_PAYLOAD} bytes"
            ),
            WsError::MessageTooLarge => {
                write!(f, "WebSocket message exceeds {MAX_MESSAGE_PAYLOAD} bytes")
            }
        }
    }
}

impl Error for WsError {}

// ---------------------------------------------------------------------------
// Base64 (encode only)
// ---------------------------------------------------------------------------

/// Standard alphabet, RFC 4648 §4, with padding.
const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base64-encode `bytes` with standard padding.
///
/// Encode-only: the handshake never decodes base64 (the `Sec-WebSocket-Key`
/// arrives already encoded and is hashed as an ASCII string).
fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

// ---------------------------------------------------------------------------
// SHA-1 (FIPS 180-4)
// ---------------------------------------------------------------------------

/// SHA-1 of `msg`, as used by the `Sec-WebSocket-Accept` computation.
///
/// Pub since it is bowser's only SHA-1 (the `crypto.subtle.digest`
/// binding reuses it rather than forking a second implementation).
/// Straight FIPS 180-4: big-endian message schedule, 80 rounds, five
/// 32-bit words, `0x80` padding byte and a 64-bit big-endian bit length.
pub fn sha1(msg: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut block = [0u8; 64];

    let full = msg.len() / 64;
    for i in 0..full {
        block.copy_from_slice(&msg[i * 64..i * 64 + 64]);
        sha1_compress(&mut h, &block);
    }

    // Tail: remainder, then 0x80, then zeros, then the 64-bit bit length.
    // One or two blocks depending on whether the remainder leaves room for
    // the 8-byte length field (56 bytes or fewer).
    let rem = &msg[full * 64..];
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    for i in 0..tail_len / 64 {
        block.copy_from_slice(&tail[i * 64..i * 64 + 64]);
        sha1_compress(&mut h, &block);
    }

    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// One SHA-1 compression function application over a 64-byte block.
fn sha1_compress(h: &mut [u32; 5], block: &[u8; 64]) {
    let mut w = [0u32; 80];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }

    let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
    for (i, &wi) in w.iter().enumerate() {
        let (f, k) = match i {
            0..=19 => ((b & c) | (!b & d), 0x5A82_7999u32),
            20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
            40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
            _ => (b ^ c ^ d, 0xCA62_C1D6),
        };
        let tmp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(wi);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = tmp;
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
}

// ---------------------------------------------------------------------------
// URL
// ---------------------------------------------------------------------------

/// A `ws:`/`wss:` URL, decomposed into what the handshake needs.
///
/// Fragment identifiers are rejected: RFC 6455 §3 says the fragment is
/// meaningless and must not be sent, and the `WebSocket` constructor throws
/// for a URL that has one, so accepting it here would only hide a caller
/// bug.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsUrl {
    secure: bool,
    host: String,
    port: u16,
    resource: String,
}

impl WsUrl {
    /// Parse a `ws:`/`wss:` URL.
    ///
    /// Credentials (`ws://user:pass@host/`) are rejected: the WebSocket
    /// handshake has no way to authenticate them (the request carries no
    /// `Authorization`), so silently dropping them would be a surprise.
    pub fn parse(input: &str) -> Result<WsUrl, WsError> {
        let url = bowser_url::parse(input, None)
            .map_err(|_| WsError::InvalidUrl("the URL could not be parsed"))?;
        let secure = match url.scheme() {
            "ws" => false,
            "wss" => true,
            _ => return Err(WsError::InvalidUrl("the scheme must be ws or wss")),
        };
        if !url.username().is_empty() || !url.password().is_empty() {
            return Err(WsError::InvalidUrl("credentials are not allowed"));
        }
        if url.fragment().is_some() {
            return Err(WsError::InvalidUrl("a fragment identifier is not allowed"));
        }
        let host = url
            .host()
            .ok_or(WsError::InvalidUrl("the URL must have a host"))?
            .to_string();
        if host.is_empty() {
            return Err(WsError::InvalidUrl("the host must not be empty"));
        }
        let port = url.port().unwrap_or_else(|| Self::default_port(secure));
        let mut resource = String::with_capacity(url.path().len() + 8);
        if url.path().is_empty() {
            resource.push('/');
        } else {
            resource.push_str(url.path());
        }
        if let Some(query) = url.query() {
            resource.push('?');
            resource.push_str(query);
        }
        Ok(WsUrl {
            secure,
            host,
            port,
            resource,
        })
    }

    /// The scheme's default port: 443 for `wss`, 80 for `ws`.
    pub fn default_port(secure: bool) -> u16 {
        if secure { 443 } else { 80 }
    }

    /// The scheme as it is written on the wire: `ws` or `wss`.
    pub fn scheme(&self) -> &'static str {
        if self.secure { "wss" } else { "ws" }
    }

    /// Whether the connection runs over TLS.
    pub fn is_secure(&self) -> bool {
        self.secure
    }

    /// The serialized host: a domain, a dotted-quad IPv4 address, or a
    /// bracketed IPv6 literal.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The port to connect to: the URL's port, or the scheme default.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Whether [`port`](WsUrl::port) is the scheme default (and so is
    /// omitted from the `Host` header).
    pub fn is_default_port(&self) -> bool {
        self.port == Self::default_port(self.secure)
    }

    /// The `Host` header value: `host`, or `host:port` when the port is not
    /// the scheme default.
    pub fn host_header(&self) -> String {
        if self.is_default_port() {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// The request-target: path plus query, never a fragment.
    pub fn resource(&self) -> &str {
        &self.resource
    }
}

// ---------------------------------------------------------------------------
// Opening handshake
// ---------------------------------------------------------------------------

/// Fresh 16-byte `Sec-WebSocket-Key` material (RFC 6455 §4.1).
///
/// # Errors
///
/// Propagates [`crate::crypto::fill_random`]'s error when the platform has
/// no entropy source.
pub fn generate_key() -> std::io::Result<[u8; 16]> {
    let mut key = [0u8; 16];
    crate::crypto::fill_random(&mut key)?;
    Ok(key)
}

/// The expected `Sec-WebSocket-Accept` value for `key` (RFC 6455 §4.2.2):
/// `base64(sha1(base64(key) || GUID))`.
pub fn accept_key(key: &[u8; 16]) -> String {
    let encoded = base64_encode(key);
    let mut input = Vec::with_capacity(encoded.len() + WS_GUID.len());
    input.extend_from_slice(encoded.as_bytes());
    input.extend_from_slice(WS_GUID);
    base64_encode(&sha1(&input))
}

/// Build the HTTP/1.1 upgrade request for `url` with `key`.
///
/// The returned string is the complete head, CRLF-terminated and ending in
/// the blank line; nothing follows it on the wire until the server's
/// response. Header order follows the RFC 6455 §4.1 example. No `Origin`,
/// `Sec-WebSocket-Protocol`, or `Sec-WebSocket-Extensions` is sent: origin
/// checking is a browser-side policy decision that belongs to the caller,
/// and nothing is negotiated here.
pub fn handshake_request(url: &WsUrl, key: &[u8; 16]) -> String {
    let mut out = String::with_capacity(160 + url.resource().len() + url.host().len());
    out.push_str("GET ");
    out.push_str(url.resource());
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(&url.host_header());
    out.push_str("\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ");
    out.push_str(&base64_encode(key));
    out.push_str("\r\nSec-WebSocket-Version: ");
    out.push_str(WS_VERSION);
    out.push_str("\r\n\r\n");
    out
}

/// Validate the server's `101 Switching Protocols` response head.
///
/// `bytes` may hold anything from exactly the head to the head followed by
/// the first frame(s); only the head is examined, and the caller locates
/// the first frame with [`crate::http1::parse_response_head`]'s consumed
/// count if it needs to. [`WsError::Eof`] means the head is incomplete:
/// read more bytes and retry.
///
/// Checks, in order: the status line is HTTP/1.1 with status 101;
/// `Upgrade` contains the `websocket` token; `Connection` contains the
/// `Upgrade` token; `Sec-WebSocket-Accept` equals [`accept_key`] for
/// `key`; and no extension or subprotocol was selected, since none was
/// offered.
pub fn parse_handshake_response(bytes: &[u8], key: &[u8; 16]) -> Result<(), WsError> {
    let limits = http1::Limits::default();
    let (head, _consumed) = http1::parse_response_head(bytes, &limits).map_err(|e| match e {
        HttpError::Incomplete => WsError::Eof,
        _ => WsError::Protocol("malformed handshake response head"),
    })?;

    if head.version != http1::HttpVersion::HTTP_11 {
        return Err(WsError::Protocol("handshake response is not HTTP/1.1"));
    }
    if head.status != 101 {
        return Err(WsError::Protocol("handshake response status is not 101"));
    }
    if !header_has_token(&head.headers, "upgrade", b"websocket") {
        return Err(WsError::Protocol(
            "handshake response lacks Upgrade: websocket",
        ));
    }
    if !header_has_token(&head.headers, "connection", b"upgrade") {
        return Err(WsError::Protocol(
            "handshake response lacks Connection: Upgrade",
        ));
    }
    let accept = head
        .headers
        .get("sec-websocket-accept")
        .ok_or(WsError::Protocol(
            "handshake response lacks Sec-WebSocket-Accept",
        ))?;
    let expected = accept_key(key);
    if accept != expected.as_bytes() {
        return Err(WsError::Protocol(
            "Sec-WebSocket-Accept does not match the key",
        ));
    }
    if head.headers.get("sec-websocket-extensions").is_some() {
        return Err(WsError::Protocol(
            "server selected an extension that was not offered",
        ));
    }
    if head.headers.get("sec-websocket-protocol").is_some() {
        return Err(WsError::Protocol(
            "server selected a subprotocol that was not offered",
        ));
    }
    Ok(())
}

/// Whether some field named `name` contains `token` in its comma-separated
/// list, comparing case-insensitively (RFC 9110 §5.6.1).
fn header_has_token(headers: &http1::Headers<'_>, name: &str, token: &[u8]) -> bool {
    headers.get_all(name).any(|value| {
        value.split(|&b| b == b',').any(|item| {
            let item = trim_ows(item);
            item.eq_ignore_ascii_case(token)
        })
    })
}

/// Strip leading and trailing optional whitespace (SP / HTAB).
fn trim_ows(mut bytes: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = bytes {
        if *first == b' ' || *first == b'\t' {
            bytes = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = bytes {
        if *last == b' ' || *last == b'\t' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

// ---------------------------------------------------------------------------
// Frame codec: types
// ---------------------------------------------------------------------------

/// A frame opcode (RFC 6455 §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    /// Payload continues the previous data frame's message.
    Continuation,
    /// Payload is UTF-8 text.
    Text,
    /// Payload is opaque binary.
    Binary,
    /// Connection close, with an optional status code and reason.
    Close,
    /// Liveness probe; the peer must answer with a Pong.
    Ping,
    /// Answer to a Ping.
    Pong,
}

impl Opcode {
    /// Decode the low nibble of the first frame byte.
    ///
    /// The reserved data opcodes 0x3–0x7 and reserved control opcodes
    /// 0xB–0xF are rejected: no extension is negotiated, so nothing can
    /// define them.
    pub fn from_bits(bits: u8) -> Result<Opcode, WsError> {
        match bits {
            0x0 => Ok(Opcode::Continuation),
            0x1 => Ok(Opcode::Text),
            0x2 => Ok(Opcode::Binary),
            0x8 => Ok(Opcode::Close),
            0x9 => Ok(Opcode::Ping),
            0xA => Ok(Opcode::Pong),
            _ => Err(WsError::Protocol("unknown frame opcode")),
        }
    }

    /// The wire value of this opcode.
    pub fn bits(self) -> u8 {
        match self {
            Opcode::Continuation => 0x0,
            Opcode::Text => 0x1,
            Opcode::Binary => 0x2,
            Opcode::Close => 0x8,
            Opcode::Ping => 0x9,
            Opcode::Pong => 0xA,
        }
    }

    /// Whether this is a control opcode (Close, Ping, Pong).
    pub fn is_control(self) -> bool {
        matches!(self, Opcode::Close | Opcode::Ping | Opcode::Pong)
    }
}

/// One decoded frame. The payload is owned and already unmasked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// FIN: this is the last (or only) fragment of its message.
    pub fin: bool,
    /// What the payload is.
    pub opcode: Opcode,
    /// Payload bytes, unmasked.
    pub payload: Vec<u8>,
}

/// Which side sent the frame being decoded.
///
/// RFC 6455 §5.1 makes masking directional: a client MUST mask every frame
/// it sends and MUST close the connection on an unmasked server frame; a
/// server MUST NOT mask and MUST close on a masked client frame. Decoding
/// therefore has to know which rule applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// A frame from the server, which must be unmasked. This is the
    /// direction a browser client normally decodes.
    ServerToClient,
    /// A frame from a client, which must be masked and is unmasked while
    /// decoding. Only a server-side consumer (and the encoder round-trip
    /// tests) needs this.
    ClientToServer,
}

/// Outcome of [`decode_frame`].
///
/// `Ok(None)` means the buffer holds a prefix of a frame: read more bytes
/// and call again with the extended buffer. `Ok(Some((frame, consumed)))`
/// means one whole frame was decoded and `consumed` bytes of `buf` belong
/// to it.
pub type FrameResult = Result<Option<(Frame, usize)>, WsError>;

// ---------------------------------------------------------------------------
// Frame codec: decode
// ---------------------------------------------------------------------------

/// Decode one server-to-client frame from the front of `buf`.
pub fn decode_frame(buf: &[u8]) -> FrameResult {
    decode_frame_in(buf, Direction::ServerToClient)
}

/// Decode one client-to-server (masked) frame from the front of `buf`.
pub fn decode_client_frame(buf: &[u8]) -> FrameResult {
    decode_frame_in(buf, Direction::ClientToServer)
}

/// Decode one frame from the front of `buf`, applying `dir`'s masking rule.
///
/// Validation is ordered so the cheapest and most hostile-relevant checks
/// run before any allocation: RSV bits, opcode, mask bit, control-frame
/// shape, and the length cap are all decided from the header alone.
pub fn decode_frame_in(buf: &[u8], dir: Direction) -> FrameResult {
    if buf.len() < 2 {
        return Ok(None);
    }
    let b0 = buf[0];
    let b1 = buf[1];

    // No extension is negotiated, so all three RSV bits must be zero.
    if b0 & 0x70 != 0 {
        return Err(WsError::Protocol("reserved frame bits are set"));
    }
    let fin = b0 & 0x80 != 0;
    let opcode = Opcode::from_bits(b0 & 0x0F)?;

    let masked = b1 & 0x80 != 0;
    match dir {
        Direction::ServerToClient if masked => {
            return Err(WsError::Protocol("server frame is masked"));
        }
        Direction::ClientToServer if !masked => {
            return Err(WsError::Protocol("client frame is not masked"));
        }
        _ => {}
    }

    let len7 = b1 & 0x7F;
    if opcode.is_control() {
        // RFC 6455 §5.5: control frames are never fragmented and their
        // payload is at most 125 bytes, which forbids the extended forms.
        if !fin {
            return Err(WsError::Protocol("control frame is fragmented"));
        }
        if len7 >= 126 {
            return Err(WsError::Protocol("control frame uses an extended length"));
        }
    }

    let mut pos = 2usize;
    let payload_len: u64 = match len7 {
        126 => {
            if buf.len() < pos + 2 {
                return Ok(None);
            }
            let n = u64::from(u16::from_be_bytes([buf[pos], buf[pos + 1]]));
            pos += 2;
            n
        }
        127 => {
            if buf.len() < pos + 8 {
                return Ok(None);
            }
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&buf[pos..pos + 8]);
            pos += 8;
            let n = u64::from_be_bytes(raw);
            // RFC 6455 §5.2: the most significant bit must be 0.
            if n & (1 << 63) != 0 {
                return Err(WsError::Protocol("frame length has the high bit set"));
            }
            n
        }
        n => u64::from(n),
    };

    if payload_len > MAX_FRAME_PAYLOAD as u64 {
        return Err(WsError::FrameTooLarge);
    }
    let payload_len = payload_len as usize;

    let mask_key = if masked {
        if buf.len() < pos + 4 {
            return Ok(None);
        }
        let key = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
        pos += 4;
        Some(key)
    } else {
        None
    };

    let total = pos + payload_len;
    if buf.len() < total {
        return Ok(None);
    }
    let mut payload = buf[pos..total].to_vec();
    if let Some(key) = mask_key {
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= key[i & 3];
        }
    }
    Ok(Some((
        Frame {
            fin,
            opcode,
            payload,
        },
        total,
    )))
}

// ---------------------------------------------------------------------------
// Frame codec: encode
// ---------------------------------------------------------------------------

/// Encode a client-to-server frame into `out`, returning the bytes written.
///
/// Client frames are always masked (RFC 6455 §5.3). The mask is drawn from
/// the OS entropy source; if that source is unavailable (a platform without
/// one, or a failed read) a `std` `RandomState`-seeded value is used
/// instead, so this function cannot fail. Masks are not a confidentiality
/// mechanism — they exist so a misbehaving intermediary cannot be tricked
/// into interpreting attacker-chosen bytes as a request — but they still
/// need to be unpredictable, which both sources provide.
///
/// Control frames (Close/Ping/Pong) must be sent with `fin = true` and a
/// payload of at most [`MAX_CONTROL_PAYLOAD`] bytes; that is a caller
/// invariant, checked by `debug_assert` rather than by a `Result`, so use
/// [`encode_client_frame_masked`] when you want the mask pinned (tests, or
/// replaying a recorded stream).
pub fn encode_client_frame(opcode: Opcode, payload: &[u8], fin: bool, out: &mut Vec<u8>) -> usize {
    encode_client_frame_masked(opcode, payload, fin, mask_key(), out)
}

/// Encode a client frame with an explicit mask. See
/// [`encode_client_frame`].
pub fn encode_client_frame_masked(
    opcode: Opcode,
    payload: &[u8],
    fin: bool,
    mask: [u8; 4],
    out: &mut Vec<u8>,
) -> usize {
    debug_assert!(
        !opcode.is_control() || (fin && payload.len() <= MAX_CONTROL_PAYLOAD),
        "control frames must be final and at most {MAX_CONTROL_PAYLOAD} bytes",
    );

    let start = out.len();
    let mut b0 = opcode.bits();
    if fin {
        b0 |= 0x80;
    }
    out.push(b0);

    let n = payload.len();
    if n < 126 {
        out.push(0x80 | n as u8);
    } else if n <= usize::from(u16::MAX) {
        out.push(0x80 | 126);
        out.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(n as u64).to_be_bytes());
    }

    out.extend_from_slice(&mask);
    out.reserve(n);
    for (i, &byte) in payload.iter().enumerate() {
        out.push(byte ^ mask[i & 3]);
    }
    out.len() - start
}

/// A fresh 4-byte masking key.
fn mask_key() -> [u8; 4] {
    let mut key = [0u8; 4];
    if crate::crypto::fill_random(&mut key).is_ok() {
        return key;
    }
    // Fallback: `RandomState` is seeded from the OS by `std`, so mixing a
    // process-local counter through it still yields distinct, unguessable
    // masks per frame.
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(n);
    let mixed = hasher.finish();
    key.copy_from_slice(&(mixed as u32).to_ne_bytes());
    key
}

// ---------------------------------------------------------------------------
// Close frames
// ---------------------------------------------------------------------------

/// A parsed Close frame payload (RFC 6455 §5.5.1, §7.1.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Close {
    /// The status code, or [`NO_STATUS_CODE`] when the payload was empty.
    pub code: u16,
    /// The reason text. RFC 6455 requires it to be valid UTF-8; that is the
    /// consumer's check (see the module docs).
    pub reason: Vec<u8>,
}

/// Parse a Close frame's payload.
///
/// An empty payload means "no status code was present" and yields
/// [`NO_STATUS_CODE`] (1005). A one-byte payload is a protocol error
/// (RFC 6455 §5.5.1: the code is either absent or exactly two bytes).
pub fn parse_close_payload(payload: &[u8]) -> Result<Close, WsError> {
    match payload {
        [] => Ok(Close {
            code: NO_STATUS_CODE,
            reason: Vec::new(),
        }),
        [_] => Err(WsError::Protocol("close frame payload is a lone byte")),
        [hi, lo, reason @ ..] => {
            let code = u16::from_be_bytes([*hi, *lo]);
            if !is_valid_close_code(code) {
                return Err(WsError::Protocol(
                    "close frame carries an invalid status code",
                ));
            }
            Ok(Close {
                code,
                reason: reason.to_vec(),
            })
        }
    }
}

/// Whether `code` may appear on the wire (RFC 6455 §7.4.1 plus the IANA
/// registry entries 1012–1014, which were assigned after RFC 6455).
///
/// 1004 is reserved, 1005 and 1006 must never be sent (they are synthesized
/// locally to report "no status" and "abnormal closure"), and 1015 must
/// never be sent (TLS handshake failure, also local).
pub fn is_valid_close_code(code: u16) -> bool {
    matches!(
        code,
        1000 | 1001 | 1002 | 1003 | 1007 | 1008 | 1009 | 1010 | 1011 | 1012 | 1013 | 1014
    ) || (3000..=4999).contains(&code)
}

// ---------------------------------------------------------------------------
// Message assembly
// ---------------------------------------------------------------------------

/// Whether an assembled message is text or binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageKind {
    /// A Text message; its payload must be valid UTF-8.
    Text,
    /// A Binary message.
    Binary,
}

/// A complete, reassembled data message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Text or Binary.
    pub kind: MessageKind,
    /// The message payload, unmasked and with fragment boundaries removed.
    pub payload: Vec<u8>,
}

/// Reassembles fragmented messages from a frame stream (RFC 6455 §5.4).
///
/// Control frames may interleave with the fragments of a data message;
/// [`push`](MessageAssembler::push) returns `Ok(None)` for them and leaves
/// the in-progress message untouched, so the caller handles Ping/Pong/Close
/// on its own timeline. A message is emitted only when its final fragment
/// arrives.
///
/// Protocol violations detected here: a continuation frame with no message
/// open, and a new Text/Binary frame while a message is still open. The
/// cumulative size cap ([`MAX_MESSAGE_PAYLOAD`]) is enforced as fragments
/// arrive, so a peer cannot grow the buffer past it.
#[derive(Debug, Default)]
pub struct MessageAssembler {
    open: Option<MessageKind>,
    buf: Vec<u8>,
}

impl MessageAssembler {
    /// A fresh assembler with no message in progress.
    pub fn new() -> Self {
        Self {
            open: None,
            buf: Vec::new(),
        }
    }

    /// Whether a fragmented message is currently in progress.
    pub fn is_in_progress(&self) -> bool {
        self.open.is_some()
    }

    /// Bytes buffered for the in-progress message (0 when none).
    pub fn buffered(&self) -> usize {
        self.buf.len()
    }

    /// Feed one frame.
    ///
    /// Returns `Ok(Some(message))` when this frame completed a message,
    /// `Ok(None)` when more fragments are needed or the frame was a control
    /// frame, and an error on a protocol violation.
    pub fn push(&mut self, frame: Frame) -> Result<Option<Message>, WsError> {
        match frame.opcode {
            // Control frames never contribute payload to a message and may
            // appear between any two fragments.
            Opcode::Close | Opcode::Ping | Opcode::Pong => Ok(None),
            Opcode::Continuation => {
                let Some(kind) = self.open else {
                    return Err(WsError::Protocol(
                        "continuation frame with no message in progress",
                    ));
                };
                if self.buf.len() + frame.payload.len() > MAX_MESSAGE_PAYLOAD {
                    return Err(WsError::MessageTooLarge);
                }
                self.buf.extend_from_slice(&frame.payload);
                if frame.fin {
                    let payload = std::mem::take(&mut self.buf);
                    self.open = None;
                    Ok(Some(Message { kind, payload }))
                } else {
                    Ok(None)
                }
            }
            Opcode::Text | Opcode::Binary => {
                if self.open.is_some() {
                    return Err(WsError::Protocol(
                        "new data frame while a fragmented message is in progress",
                    ));
                }
                if frame.payload.len() > MAX_MESSAGE_PAYLOAD {
                    return Err(WsError::MessageTooLarge);
                }
                let kind = if frame.opcode == Opcode::Text {
                    MessageKind::Text
                } else {
                    MessageKind::Binary
                };
                if frame.fin {
                    Ok(Some(Message {
                        kind,
                        payload: frame.payload,
                    }))
                } else {
                    self.open = Some(kind);
                    self.buf = frame.payload;
                    Ok(None)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- helpers ------------------------------------------------------------

    /// Decode a hex literal, so wire bytes in tests read like the RFC.
    fn hex(s: &str) -> Vec<u8> {
        let digits: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        assert_eq!(digits.len() % 2, 0, "hex literal has an odd digit count");
        digits
            .chunks(2)
            .map(|pair| {
                let hi = (pair[0] as char).to_digit(16).expect("hex digit") as u8;
                let lo = (pair[1] as char).to_digit(16).expect("hex digit") as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn key_the_sample_nonce() -> [u8; 16] {
        // The RFC 6455 §1.3 key "dGhlIHNhbXBsZSBub25jZQ==" decodes to this.
        *b"the sample nonce"
    }

    // -- SHA-1 --------------------------------------------------------------

    #[test]
    fn sha1_known_vectors() {
        // FIPS 180-4 / RFC 3174 known answers.
        assert_eq!(
            to_hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            to_hex(&sha1(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            to_hex(&sha1(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
    }

    #[test]
    fn sha1_multi_block_message() {
        // 1000 bytes is 15 full blocks plus a 40-byte tail, exercising both
        // the block loop and the single-block padding path.
        let digest = sha1(&vec![b'a'; 1000]);
        assert_eq!(to_hex(&digest), "291e9a6c66994949b57ba5e650361e98fc36b1ba");
        // A 56-byte remainder leaves no room for the 8-byte length field,
        // so it needs the two-block tail; 120 bytes gives a 56-byte
        // remainder and pins that path against a fixed answer.
        assert_eq!(
            to_hex(&sha1(&[b'a'; 120])),
            "f34c1488385346a55709ba056ddd08280dd4c6d6"
        );
    }

    // -- base64 -------------------------------------------------------------

    #[test]
    fn base64_vectors() {
        // RFC 4648 §10.
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(&[0u8; 16]), "AAAAAAAAAAAAAAAAAAAAAA==");
        assert_eq!(
            base64_encode(&key_the_sample_nonce()),
            "dGhlIHNhbXBsZSBub25jZQ=="
        );
    }

    // -- URL ----------------------------------------------------------------

    #[test]
    fn ws_url_defaults_and_explicit_port() {
        let url = WsUrl::parse("ws://example.com/chat").expect("parse");
        assert_eq!(url.scheme(), "ws");
        assert!(!url.is_secure());
        assert_eq!(url.host(), "example.com");
        assert_eq!(url.port(), 80);
        assert!(url.is_default_port());
        assert_eq!(url.host_header(), "example.com");
        assert_eq!(url.resource(), "/chat");

        let url = WsUrl::parse("wss://example.com:8443/a/b?x=1&y=2").expect("parse");
        assert_eq!(url.scheme(), "wss");
        assert!(url.is_secure());
        assert_eq!(url.port(), 8443);
        assert!(!url.is_default_port());
        assert_eq!(url.host_header(), "example.com:8443");
        assert_eq!(url.resource(), "/a/b?x=1&y=2");

        // Default ports collapse to the scheme default, and an empty path
        // becomes "/".
        let url = WsUrl::parse("wss://example.com:443").expect("parse");
        assert_eq!(url.port(), 443);
        assert!(url.is_default_port());
        assert_eq!(url.host_header(), "example.com");
        assert_eq!(url.resource(), "/");
    }

    #[test]
    fn ws_url_rejects_unusable_input() {
        assert_eq!(
            WsUrl::parse("http://example.com/"),
            Err(WsError::InvalidUrl("the scheme must be ws or wss"))
        );
        assert_eq!(
            WsUrl::parse("ws://user:pw@example.com/"),
            Err(WsError::InvalidUrl("credentials are not allowed"))
        );
        assert_eq!(
            WsUrl::parse("ws://example.com/#frag"),
            Err(WsError::InvalidUrl("a fragment identifier is not allowed"))
        );
        assert!(matches!(
            WsUrl::parse("not a url"),
            Err(WsError::InvalidUrl(_))
        ));
    }

    // -- handshake request --------------------------------------------------

    #[test]
    fn handshake_request_exact_output() {
        let url = WsUrl::parse("ws://example.com/chat").expect("parse");
        let request = handshake_request(&url, &key_the_sample_nonce());
        assert_eq!(
            request,
            "GET /chat HTTP/1.1\r\n\
             Host: example.com\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\
             \r\n"
        );
    }

    #[test]
    fn handshake_request_includes_non_default_port() {
        let url = WsUrl::parse("wss://example.com:8443/x?q=1").expect("parse");
        let request = handshake_request(&url, &[0u8; 16]);
        assert!(request.starts_with("GET /x?q=1 HTTP/1.1\r\nHost: example.com:8443\r\n"));
        assert!(request.contains("Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\n"));
    }

    // -- handshake response -------------------------------------------------

    #[test]
    fn handshake_response_accepts_valid() {
        // The expected accept value is the RFC 6455 §1.3 constant for the
        // sample nonce, cross-checked independently (python3 hashlib):
        //   base64(sha1("dGhlIHNhbXBsZSBub25jZQ==" + GUID))
        //   = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        // Deliberately a literal: computing it with this module's own sha1
        // would make the test unable to detect a broken hash.
        let response = b"HTTP/1.1 101 Switching Protocols\r\n\
                         Upgrade: websocket\r\n\
                         Connection: Upgrade\r\n\
                         Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                         \r\n";
        parse_handshake_response(response, &key_the_sample_nonce()).expect("valid response");
    }

    #[test]
    fn handshake_response_header_checks_are_case_insensitive() {
        let response = b"HTTP/1.1 101 Switching Protocols\r\n\
                         upgrade: WebSocket\r\n\
                         CONNECTION: keep-alive, upgrade\r\n\
                         sec-websocket-accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                         \r\n";
        parse_handshake_response(response, &key_the_sample_nonce()).expect("valid response");
    }

    #[test]
    fn handshake_response_rejects_wrong_accept() {
        let response = b"HTTP/1.1 101 Switching Protocols\r\n\
                         Upgrade: websocket\r\n\
                         Connection: Upgrade\r\n\
                         Sec-WebSocket-Accept: AAAAAAAAAAAAAAAAAAAAAA==\r\n\
                         \r\n";
        assert_eq!(
            parse_handshake_response(response, &key_the_sample_nonce()),
            Err(WsError::Protocol(
                "Sec-WebSocket-Accept does not match the key"
            ))
        );
    }

    #[test]
    fn handshake_response_rejects_non_101_status() {
        let response = b"HTTP/1.1 200 OK\r\n\
                         Upgrade: websocket\r\n\
                         Connection: Upgrade\r\n\
                         Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                         \r\n";
        assert_eq!(
            parse_handshake_response(response, &key_the_sample_nonce()),
            Err(WsError::Protocol("handshake response status is not 101"))
        );
    }

    #[test]
    fn handshake_response_rejects_missing_tokens() {
        let no_upgrade = b"HTTP/1.1 101 Switching Protocols\r\n\
                           Connection: Upgrade\r\n\
                           Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                           \r\n";
        assert_eq!(
            parse_handshake_response(no_upgrade, &key_the_sample_nonce()),
            Err(WsError::Protocol(
                "handshake response lacks Upgrade: websocket"
            ))
        );

        let no_connection = b"HTTP/1.1 101 Switching Protocols\r\n\
                              Upgrade: websocket\r\n\
                              Connection: keep-alive\r\n\
                              Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                              \r\n";
        assert_eq!(
            parse_handshake_response(no_connection, &key_the_sample_nonce()),
            Err(WsError::Protocol(
                "handshake response lacks Connection: Upgrade"
            ))
        );

        let no_accept = b"HTTP/1.1 101 Switching Protocols\r\n\
                          Upgrade: websocket\r\n\
                          Connection: Upgrade\r\n\
                          \r\n";
        assert_eq!(
            parse_handshake_response(no_accept, &key_the_sample_nonce()),
            Err(WsError::Protocol(
                "handshake response lacks Sec-WebSocket-Accept"
            ))
        );
    }

    #[test]
    fn handshake_response_rejects_unrequested_negotiation() {
        let extension = b"HTTP/1.1 101 Switching Protocols\r\n\
                          Upgrade: websocket\r\n\
                          Connection: Upgrade\r\n\
                          Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                          Sec-WebSocket-Extensions: permessage-deflate\r\n\
                          \r\n";
        assert_eq!(
            parse_handshake_response(extension, &key_the_sample_nonce()),
            Err(WsError::Protocol(
                "server selected an extension that was not offered"
            ))
        );

        let protocol = b"HTTP/1.1 101 Switching Protocols\r\n\
                         Upgrade: websocket\r\n\
                         Connection: Upgrade\r\n\
                         Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
                         Sec-WebSocket-Protocol: chat\r\n\
                         \r\n";
        assert_eq!(
            parse_handshake_response(protocol, &key_the_sample_nonce()),
            Err(WsError::Protocol(
                "server selected a subprotocol that was not offered"
            ))
        );
    }

    #[test]
    fn handshake_response_truncated_head_is_eof() {
        let partial = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n";
        assert_eq!(
            parse_handshake_response(partial, &key_the_sample_nonce()),
            Err(WsError::Eof)
        );
    }

    // -- frame decode -------------------------------------------------------

    #[test]
    fn decode_unmasked_text_frame() {
        // FIN + Text, length 5, "Hello" (RFC 6455 §5.7, unmasked form).
        let bytes = hex("810548656c6c6f");
        let (frame, consumed) = decode_frame(&bytes).expect("decode").expect("complete");
        assert_eq!(consumed, bytes.len());
        assert!(frame.fin);
        assert_eq!(frame.opcode, Opcode::Text);
        assert_eq!(frame.payload, b"Hello");
        // The buffer may hold a following frame; decoding reports only what
        // this frame used.
        let mut two = bytes.clone();
        two.extend_from_slice(&hex("8900"));
        let (_, consumed) = decode_frame(&two).expect("decode").expect("complete");
        assert_eq!(consumed, 7);
    }

    #[test]
    fn decode_masked_client_frame_unmasks_payload() {
        // RFC 6455 §5.7: single-frame masked text "Hello" with mask
        // 0x37fa213d.
        let bytes = hex("818537fa213d7f9f4d5158");
        let (frame, consumed) = decode_client_frame(&bytes)
            .expect("decode")
            .expect("complete");
        assert_eq!(consumed, bytes.len());
        assert_eq!(frame.opcode, Opcode::Text);
        assert!(frame.fin);
        assert_eq!(frame.payload, b"Hello");
    }

    #[test]
    fn decode_16_and_64_bit_lengths() {
        let payload = vec![0xABu8; 300];

        let mut sixteen = vec![0x82, 0x7E, 0x01, 0x2C];
        sixteen.extend_from_slice(&payload);
        let (frame, consumed) = decode_frame(&sixteen).expect("decode").expect("complete");
        assert_eq!(consumed, sixteen.len());
        assert_eq!(frame.opcode, Opcode::Binary);
        assert_eq!(frame.payload, payload);

        let mut sixty_four = vec![0x82, 0x7F, 0, 0, 0, 0, 0, 0, 0x01, 0x2C];
        sixty_four.extend_from_slice(&payload);
        let (frame, consumed) = decode_frame(&sixty_four)
            .expect("decode")
            .expect("complete");
        assert_eq!(consumed, sixty_four.len());
        assert_eq!(frame.payload, payload);
    }

    #[test]
    fn decode_rejects_masked_server_frame() {
        // RFC 6455 §5.1: a client must fail the connection on a masked
        // server frame.
        let bytes = hex("818537fa213d7f9f4d5158");
        assert_eq!(
            decode_frame(&bytes),
            Err(WsError::Protocol("server frame is masked"))
        );
    }

    #[test]
    fn decode_rejects_unmasked_client_frame() {
        let bytes = hex("810548656c6c6f");
        assert_eq!(
            decode_client_frame(&bytes),
            Err(WsError::Protocol("client frame is not masked"))
        );
    }

    #[test]
    fn decode_rejects_reserved_bits_and_unknown_opcodes() {
        // RSV1 set.
        assert_eq!(
            decode_frame(&hex("c10548656c6c6f")),
            Err(WsError::Protocol("reserved frame bits are set"))
        );
        // RSV2 + RSV3.
        assert_eq!(
            decode_frame(&hex("b10548656c6c6f")),
            Err(WsError::Protocol("reserved frame bits are set"))
        );
        // Reserved non-control opcode 0x3.
        assert_eq!(
            decode_frame(&hex("830548656c6c6f")),
            Err(WsError::Protocol("unknown frame opcode"))
        );
        // Reserved control opcode 0xB.
        assert_eq!(
            decode_frame(&hex("8b00")),
            Err(WsError::Protocol("unknown frame opcode"))
        );
    }

    #[test]
    fn decode_rejects_oversized_and_malformed_lengths() {
        // 16 MiB + 1 in the 64-bit form: rejected from the header alone,
        // without allocating.
        let too_big = hex("827f0000000001000001");
        assert_eq!(decode_frame(&too_big), Err(WsError::FrameTooLarge));
        // High bit set on the 64-bit length.
        let high_bit = hex("827f8000000000000000");
        assert_eq!(
            decode_frame(&high_bit),
            Err(WsError::Protocol("frame length has the high bit set"))
        );
    }

    #[test]
    fn decode_enforces_control_frame_rules() {
        // 126-byte Ping: control frames must not use the extended length.
        let mut extended = vec![0x89, 0x7E, 0x00, 0x7E];
        extended.extend(std::iter::repeat_n(0u8, 126));
        assert_eq!(
            decode_frame(&extended),
            Err(WsError::Protocol("control frame uses an extended length"))
        );
        // Fragmented Ping.
        assert_eq!(
            decode_frame(&hex("0900")),
            Err(WsError::Protocol("control frame is fragmented"))
        );
        // A 125-byte Ping is legal and round-trips.
        let mut ping = vec![0x89, 0x7D];
        ping.extend(std::iter::repeat_n(0x5Au8, 125));
        let (frame, consumed) = decode_frame(&ping).expect("decode").expect("complete");
        assert_eq!(consumed, ping.len());
        assert_eq!(frame.opcode, Opcode::Ping);
        assert_eq!(frame.payload.len(), MAX_CONTROL_PAYLOAD);
    }

    #[test]
    fn decode_truncated_frames_need_more() {
        // Every strict prefix of a complete frame must report "need more".
        let mut frame = vec![0x82, 0x7E, 0x01, 0x2C];
        frame.extend(std::iter::repeat_n(0x11u8, 300));
        for split in 0..frame.len() {
            assert_eq!(
                decode_frame(&frame[..split]),
                Ok(None),
                "prefix of length {split} should need more bytes"
            );
        }
        // Same for a masked frame, including inside the mask key.
        let masked = hex("818537fa213d7f9f4d5158");
        for split in 0..masked.len() {
            assert_eq!(
                decode_client_frame(&masked[..split]),
                Ok(None),
                "masked prefix of length {split} should need more bytes"
            );
        }
    }

    // -- frame encode -------------------------------------------------------

    #[test]
    fn encode_sets_fin_opcode_and_mask_bit() {
        let mut out = Vec::new();
        let n = encode_client_frame(Opcode::Text, b"Hello", true, &mut out);
        assert_eq!(n, out.len());
        assert_eq!(out[0], 0x81);
        assert_eq!(out[1] & 0x80, 0x80, "client frames must be masked");
        assert_eq!(usize::from(out[1] & 0x7F), 5);
        assert_eq!(out.len(), 2 + 4 + 5);

        // FIN clear for a fragment.
        let mut out = Vec::new();
        encode_client_frame(Opcode::Text, b"Hi", false, &mut out);
        assert_eq!(out[0], 0x01);
    }

    #[test]
    fn encode_uses_a_fresh_mask_per_frame() {
        let mut a = Vec::new();
        let mut b = Vec::new();
        encode_client_frame(Opcode::Binary, b"payload", true, &mut a);
        encode_client_frame(Opcode::Binary, b"payload", true, &mut b);
        // Two 32-bit draws colliding has probability 2^-32; the payloads
        // differ iff the masks differ.
        assert_ne!(a[2..6], b[2..6]);
    }

    #[test]
    fn encode_decode_round_trip() {
        // Client-to-server round trip: encode (masked) then decode with the
        // client direction, which unmasks. Covers the 7-, 16- and 64-bit
        // length forms and the empty payload.
        for len in [0usize, 1, 125, 126, 65_535, 65_536] {
            let payload: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut out = Vec::new();
            let written =
                encode_client_frame_masked(Opcode::Binary, &payload, true, [1, 2, 3, 4], &mut out);
            assert_eq!(written, out.len());
            let (frame, consumed) = decode_client_frame(&out)
                .expect("decode")
                .expect("complete");
            assert_eq!(consumed, out.len(), "len {len}");
            assert_eq!(frame.payload, payload, "len {len}");
            assert!(frame.fin);
            assert_eq!(frame.opcode, Opcode::Binary);
        }
    }

    #[test]
    fn encode_decode_round_trip_control_frames() {
        for (opcode, payload) in [
            (Opcode::Ping, &b"ping"[..]),
            (Opcode::Pong, &b"pong"[..]),
            (Opcode::Close, &[0x03, 0xE8][..]),
        ] {
            let mut out = Vec::new();
            encode_client_frame_masked(opcode, payload, true, [9, 8, 7, 6], &mut out);
            let (frame, _) = decode_client_frame(&out)
                .expect("decode")
                .expect("complete");
            assert_eq!(frame.opcode, opcode);
            assert_eq!(frame.payload, payload);
        }
    }

    // -- close --------------------------------------------------------------

    #[test]
    fn close_payload_parsing() {
        // No status code present.
        assert_eq!(
            parse_close_payload(&[]),
            Ok(Close {
                code: NO_STATUS_CODE,
                reason: Vec::new()
            })
        );
        // 1000 + "bye".
        assert_eq!(
            parse_close_payload(&hex("03e8627965")),
            Ok(Close {
                code: 1000,
                reason: b"bye".to_vec()
            })
        );
        // A lone byte is a protocol error.
        assert_eq!(
            parse_close_payload(&[0x03]),
            Err(WsError::Protocol("close frame payload is a lone byte"))
        );
        // 1005/1006/1015 must never appear on the wire; 1004 is reserved.
        for code in [1004u16, 1005, 1006, 1015, 999, 2000] {
            assert_eq!(
                parse_close_payload(&code.to_be_bytes()),
                Err(WsError::Protocol(
                    "close frame carries an invalid status code"
                )),
                "code {code} should be rejected"
            );
        }
        // Application codes and the IANA post-RFC additions are accepted.
        for code in [1000u16, 1011, 1012, 1014, 3000, 4999] {
            assert_eq!(
                parse_close_payload(&code.to_be_bytes()).map(|c| c.code),
                Ok(code)
            );
        }
    }

    // -- assembler ----------------------------------------------------------

    fn data(opcode: Opcode, payload: &[u8], fin: bool) -> Frame {
        Frame {
            fin,
            opcode,
            payload: payload.to_vec(),
        }
    }

    #[test]
    fn assembler_reassembles_fragments() {
        let mut asm = MessageAssembler::new();
        assert_eq!(asm.push(data(Opcode::Text, b"Hel", false)), Ok(None));
        assert!(asm.is_in_progress());
        assert_eq!(asm.buffered(), 3);
        assert_eq!(
            asm.push(data(Opcode::Continuation, b"lo", true)),
            Ok(Some(Message {
                kind: MessageKind::Text,
                payload: b"Hello".to_vec()
            }))
        );
        assert!(!asm.is_in_progress());
        assert_eq!(asm.buffered(), 0);

        // Three fragments, binary.
        assert_eq!(asm.push(data(Opcode::Binary, b"a", false)), Ok(None));
        assert_eq!(asm.push(data(Opcode::Continuation, b"b", false)), Ok(None));
        assert_eq!(
            asm.push(data(Opcode::Continuation, b"c", true)),
            Ok(Some(Message {
                kind: MessageKind::Binary,
                payload: b"abc".to_vec()
            }))
        );

        // A single unfragmented frame is a message on its own.
        assert_eq!(
            asm.push(data(Opcode::Text, b"solo", true)),
            Ok(Some(Message {
                kind: MessageKind::Text,
                payload: b"solo".to_vec()
            }))
        );
    }

    #[test]
    fn assembler_ignores_interleaved_control_frames() {
        let mut asm = MessageAssembler::new();
        assert_eq!(asm.push(data(Opcode::Text, b"Hel", false)), Ok(None));
        // Control frames interleave without disturbing the open message.
        assert_eq!(asm.push(data(Opcode::Ping, b"", true)), Ok(None));
        assert_eq!(asm.push(data(Opcode::Pong, b"", true)), Ok(None));
        assert!(asm.is_in_progress());
        assert_eq!(asm.buffered(), 3);
        assert_eq!(
            asm.push(data(Opcode::Continuation, b"lo", true)),
            Ok(Some(Message {
                kind: MessageKind::Text,
                payload: b"Hello".to_vec()
            }))
        );
        // A Close frame is also just a control frame to the assembler.
        assert_eq!(asm.push(data(Opcode::Close, &hex("03e8"), true)), Ok(None));
    }

    #[test]
    fn assembler_enforces_message_cap() {
        let mut asm = MessageAssembler::new();
        // Open a message just under the cap, then cross it.
        let chunk = vec![0u8; MAX_FRAME_PAYLOAD];
        let mut filled = 0usize;
        // The first frame opens the message; every later one continues it.
        assert_eq!(asm.push(data(Opcode::Binary, &chunk, false)), Ok(None));
        filled += MAX_FRAME_PAYLOAD;
        while filled + MAX_FRAME_PAYLOAD <= MAX_MESSAGE_PAYLOAD {
            assert_eq!(
                asm.push(data(Opcode::Continuation, &chunk, false)),
                Ok(None)
            );
            filled += MAX_FRAME_PAYLOAD;
        }
        let overshoot = MAX_MESSAGE_PAYLOAD - filled + 1;
        assert_eq!(
            asm.push(data(Opcode::Continuation, &vec![0u8; overshoot], true)),
            Err(WsError::MessageTooLarge)
        );
    }

    #[test]
    fn assembler_rejects_sequencing_violations() {
        let mut asm = MessageAssembler::new();
        assert_eq!(
            asm.push(data(Opcode::Continuation, b"x", true)),
            Err(WsError::Protocol(
                "continuation frame with no message in progress"
            ))
        );
        assert_eq!(asm.push(data(Opcode::Text, b"a", false)), Ok(None));
        assert_eq!(
            asm.push(data(Opcode::Binary, b"b", true)),
            Err(WsError::Protocol(
                "new data frame while a fragmented message is in progress"
            ))
        );
        assert_eq!(
            asm.push(data(Opcode::Text, b"c", true)),
            Err(WsError::Protocol(
                "new data frame while a fragmented message is in progress"
            ))
        );
    }

    // -- error display ------------------------------------------------------

    #[test]
    fn error_display_is_informative() {
        assert_eq!(
            WsError::Eof.to_string(),
            "unexpected end of input",
            "eof message"
        );
        assert_eq!(
            WsError::Protocol("bad").to_string(),
            "WebSocket protocol error: bad"
        );
        assert_eq!(
            WsError::InvalidUrl("no host").to_string(),
            "invalid WebSocket URL: no host"
        );
        assert_eq!(
            WsError::FrameTooLarge.to_string(),
            format!("WebSocket frame payload exceeds {MAX_FRAME_PAYLOAD} bytes")
        );
        assert_eq!(
            WsError::MessageTooLarge.to_string(),
            format!("WebSocket message exceeds {MAX_MESSAGE_PAYLOAD} bytes")
        );
    }
}
