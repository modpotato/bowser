//! Incremental `Transfer-Encoding: chunked` body decoder (RFC 9112 §7.1).
//!
//! This is the accumulating, pull-based decoder for a streaming response
//! reader: bytes are pushed in as they arrive off the socket, complete chunks
//! are decoded into an internal buffer, and the decoder pauses cleanly in the
//! middle of a chunk-size line, a chunk payload, or a chunk-data terminator
//! when a feed ends early.
//!
//! # Relationship to [`crate::http1::ChunkedDecoder`]
//!
//! `http1` already ships a chunked decoder, and it is the right tool when the
//! caller wants borrowed zero-copy slices of its own input buffer and will
//! handle pipelined bytes itself. This module differs in four deliberate ways,
//! each of which the fetch streaming reader needs:
//!
//! * **Accumulating instead of event-based.** [`feed`](ChunkedDecoder::feed)
//!   appends decoded payload to an internal buffer readable through
//!   [`completed`](ChunkedDecoder::completed), rather than emitting borrowed
//!   events the caller must drain and copy.
//! * **Chunk-boundary commits.** Payload is committed to `completed()` only
//!   once its chunk's trailing CRLF has also arrived, so `completed()` always
//!   ends on a chunk boundary even if the feed stopped mid-payload.
//! * **Strict CRLF everywhere.** A lone LF is rejected on chunk-size lines,
//!   chunk-data terminators and trailers alike. `http1`'s decoder keeps a
//!   lenient lone-LF path for chunk-data terminators.
//! * **Late bytes are an error.** Anything fed after the terminating chunk and
//!   its trailer section is rejected with
//!   [`ChunkedError::DataAfterDone`]; `http1`'s decoder instead stops and
//!   leaves those bytes to the caller as the start of the next message.
//!
//! Because the two decoders reject different inputs, prefer one per code path
//! rather than mixing them.
//!
//! # Poison-on-error
//!
//! After [`feed`](ChunkedDecoder::feed) returns an error the decoder is in an
//! indeterminate state and must not be fed again; drop it and build a new one.
//! This matches the contract of [`crate::http1::ChunkedDecoder`].
//!
//! # Bounds
//!
//! * A single chunk's size is capped at [`crate::http1::MAX_CHUNK_SIZE`]
//!   (16 MiB).
//! * Cumulative decoded payload is capped at the `total_cap` given to
//!   [`new`](ChunkedDecoder::new). The check happens as soon as a chunk-size
//!   line is read, so an oversized chunk is rejected before any of its payload
//!   is buffered.
//! * A chunk extension may not exceed [`MAX_CHUNK_EXT_BYTES`], and no single
//!   line may exceed [`MAX_LINE_BYTES`].
//! * At most [`MAX_TRAILERS`] trailer fields are accepted.

use std::error::Error;
use std::fmt;
use std::str;

/// Maximum bytes of `chunk-ext` accepted after a chunk size, counted across
/// the whole extension section.
pub const MAX_CHUNK_EXT_BYTES: usize = 512;

/// Maximum bytes of one chunk-size line or one trailer line.
pub const MAX_LINE_BYTES: usize = 8 * 1024;

/// Maximum number of trailer fields accepted after the terminating chunk.
pub const MAX_TRAILERS: usize = 16;

/// Every way [`ChunkedDecoder::feed`] or [`ChunkedDecoder::finish`] can fail.
///
/// Standalone rather than reusing [`crate::http1::HttpError`]: several
/// conditions here (a chunk extension over its cap, a trailer over its cap,
/// bytes after the terminator, an unfinished body) have no equivalent variant
/// there, and mapping them onto unrelated ones would lose information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkedError {
    /// A chunk-size line held no hexadecimal digits, held a non-hex byte, or
    /// held more than sixteen digits.
    InvalidChunkSize,
    /// A chunk size exceeded [`crate::http1::MAX_CHUNK_SIZE`].
    ChunkTooLarge,
    /// A chunk extension exceeded [`MAX_CHUNK_EXT_BYTES`] or held a byte that
    /// is neither `HTAB`, `VCHAR`, nor `obs-text`.
    InvalidChunkExtension,
    /// A chunk-size line or trailer line exceeded [`MAX_LINE_BYTES`].
    LineTooLong,
    /// Chunk payload was not followed by CRLF.
    InvalidChunkTerminator,
    /// A CR was not followed by LF.
    BareCr,
    /// A line was terminated by a bare LF instead of CRLF.
    BareLf,
    /// Cumulative decoded payload exceeded the cap given to
    /// [`ChunkedDecoder::new`].
    BodyTooLarge,
    /// More than [`MAX_TRAILERS`] trailer fields were sent.
    TooManyTrailers,
    /// A trailer field-name was empty or not a token.
    InvalidTrailerName,
    /// A trailer line had no colon.
    MissingTrailerColon,
    /// A trailer field-value held a CTL, DEL or bare CR.
    InvalidTrailerValue,
    /// Bytes were fed after the terminating chunk and its trailer section.
    DataAfterDone,
    /// [`ChunkedDecoder::finish`] was called before the terminating chunk and
    /// its trailer section had been fully received.
    Truncated,
}

impl fmt::Display for ChunkedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::InvalidChunkSize => "invalid chunk-size",
            Self::ChunkTooLarge => "chunk size exceeds limit",
            Self::InvalidChunkExtension => "invalid chunk extension",
            Self::LineTooLong => "chunked body line exceeds size limit",
            Self::InvalidChunkTerminator => "chunk data not followed by CRLF",
            Self::BareCr => "bare CR in chunked body",
            Self::BareLf => "bare LF in chunked body",
            Self::BodyTooLarge => "chunked body exceeds size limit",
            Self::TooManyTrailers => "too many chunked trailer fields",
            Self::InvalidTrailerName => "invalid chunked trailer field-name",
            Self::MissingTrailerColon => "chunked trailer line without colon",
            Self::InvalidTrailerValue => "invalid chunked trailer field-value",
            Self::DataAfterDone => "data after chunked body terminator",
            Self::Truncated => "chunked body ended before the terminating chunk",
        };
        f.write_str(msg)
    }
}

impl Error for ChunkedError {}

/// Result of one [`ChunkedDecoder::feed`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedOutcome {
    /// Input was absorbed, but the terminating chunk has not arrived yet.
    Consumed,
    /// The terminating zero-length chunk and its trailer section were fully
    /// consumed. No further input may be fed.
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Reading a chunk-size line (hex digits plus optional extension).
    Size,
    /// Reading `remaining` bytes of chunk payload.
    Data,
    /// Expecting the CR of the CRLF that terminates chunk payload.
    DataCr,
    /// Expecting the LF of the CRLF that terminates chunk payload.
    DataLf,
    /// Reading a trailer line, or the empty line that ends the section.
    Trailer,
    /// The terminating chunk and trailer section were consumed.
    Done,
}

/// Incremental decoder for a `Transfer-Encoding: chunked` body.
///
/// See the module docs for the wire rules enforced and for how this differs
/// from [`crate::http1::ChunkedDecoder`].
#[derive(Debug)]
pub struct ChunkedDecoder {
    state: State,
    /// Partial chunk-size or trailer line accumulated across feeds.
    line: Vec<u8>,
    /// Payload of the chunk currently being received. Committed to `data` only
    /// once the chunk's trailing CRLF has also arrived.
    pending: Vec<u8>,
    /// Payload of every fully received chunk.
    data: Vec<u8>,
    trailers: Vec<(String, String)>,
    /// Bytes of chunk payload still expected in the current chunk.
    remaining: usize,
    total_cap: usize,
}

impl ChunkedDecoder {
    /// Create a decoder that rejects a body whose cumulative decoded payload
    /// exceeds `total_cap` bytes.
    pub fn new(total_cap: usize) -> Self {
        Self {
            state: State::Size,
            line: Vec::new(),
            pending: Vec::new(),
            data: Vec::new(),
            trailers: Vec::new(),
            remaining: 0,
            total_cap,
        }
    }

    /// Feed input bytes as they arrive.
    ///
    /// Complete chunks are decoded into [`completed`](Self::completed); a feed
    /// that ends mid-line, mid-payload or mid-terminator simply returns
    /// [`FeedOutcome::Consumed`] and waits for more. Returns
    /// [`FeedOutcome::Done`] once the terminating zero-length chunk and its
    /// trailer section have been consumed.
    ///
    /// Feeding a non-empty slice after [`FeedOutcome::Done`] fails with
    /// [`ChunkedError::DataAfterDone`]. Feeding an empty slice always succeeds.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<FeedOutcome, ChunkedError> {
        if self.state == State::Done {
            return if bytes.is_empty() {
                Ok(FeedOutcome::Done)
            } else {
                Err(ChunkedError::DataAfterDone)
            };
        }
        let mut i = 0usize;
        while i < bytes.len() {
            match self.state {
                // Reached when the terminating chunk completes mid-feed and
                // the same feed carried further bytes.
                State::Done => return Err(ChunkedError::DataAfterDone),
                State::Size => {
                    if self.take_line(bytes, &mut i)? {
                        let size = parse_size_line(&self.line)?;
                        self.line.clear();
                        if size == 0 {
                            self.state = State::Trailer;
                        } else {
                            // Reject before buffering: the cap bounds memory,
                            // so an oversized chunk must not be accumulated
                            // first and measured afterwards. Subtracting from
                            // the cap keeps this overflow-free for any
                            // `total_cap`, including `usize::MAX`.
                            if size > self.total_cap.saturating_sub(self.data.len()) {
                                return Err(ChunkedError::BodyTooLarge);
                            }
                            self.remaining = size;
                            self.state = State::Data;
                        }
                    }
                }
                State::Data => {
                    let take = self.remaining.min(bytes.len() - i);
                    self.pending.extend_from_slice(&bytes[i..i + take]);
                    i += take;
                    self.remaining -= take;
                    if self.remaining == 0 {
                        self.state = State::DataCr;
                    }
                }
                State::DataCr => {
                    if bytes[i] != b'\r' {
                        return Err(ChunkedError::InvalidChunkTerminator);
                    }
                    i += 1;
                    self.state = State::DataLf;
                }
                State::DataLf => {
                    if bytes[i] != b'\n' {
                        return Err(ChunkedError::InvalidChunkTerminator);
                    }
                    i += 1;
                    // The chunk is only now complete, so `completed()` never
                    // exposes a payload whose terminator is still missing.
                    self.data.extend_from_slice(&self.pending);
                    self.pending.clear();
                    self.state = State::Size;
                }
                State::Trailer => {
                    if self.take_line(bytes, &mut i)? {
                        if self.line.is_empty() {
                            self.state = State::Done;
                        } else {
                            self.push_trailer()?;
                            self.line.clear();
                        }
                    }
                }
            }
        }
        Ok(if self.state == State::Done {
            FeedOutcome::Done
        } else {
            FeedOutcome::Consumed
        })
    }

    /// Assert the body ended where it should have.
    ///
    /// Feeding a truncated body is not an error on its own — the decoder
    /// cannot tell a slow sender from a closed connection, so
    /// [`feed`](Self::feed) keeps returning [`FeedOutcome::Consumed`]. A
    /// caller that knows the stream is over (EOF) demands the terminator here.
    ///
    /// Takes `&self`, so it does not disturb a decoder that is still waiting
    /// for more input.
    pub fn finish(&self) -> Result<(), ChunkedError> {
        if self.state == State::Done {
            Ok(())
        } else {
            Err(ChunkedError::Truncated)
        }
    }

    /// Decoded payload of every fully received chunk, in order.
    ///
    /// Always ends on a chunk boundary: a partially received chunk's bytes are
    /// held back until its trailing CRLF arrives.
    pub fn completed(&self) -> &[u8] {
        &self.data
    }

    /// Trailer fields received after the terminating chunk, in order.
    ///
    /// Empty until the trailer section has been consumed. Field-values that
    /// are not valid UTF-8 (they may carry `obs-text`) are replaced lossily.
    pub fn trailers(&self) -> &[(String, String)] {
        &self.trailers
    }

    /// Bytes buffered but not yet decoded: a partial chunk-size or trailer
    /// line, plus the payload of a chunk whose terminator has not arrived.
    ///
    /// Useful for backpressure accounting — it is the amount of memory this
    /// decoder is holding on the sender's behalf.
    pub fn bytes_pending(&self) -> usize {
        self.line.len() + self.pending.len()
    }

    /// Accumulate one CRLF-terminated line into `self.line`, advancing `i`
    /// past it. Returns `true` when `self.line` now holds a complete line with
    /// its terminator stripped, `false` when more input is needed.
    ///
    /// Strict CRLF: a lone LF is [`ChunkedError::BareLf`] and a CR not
    /// followed by LF is [`ChunkedError::BareCr`].
    fn take_line(&mut self, bytes: &[u8], i: &mut usize) -> Result<bool, ChunkedError> {
        let start = *i;
        // A CR left at the end of the previous feed is only valid if this feed
        // starts with the LF that completes it. Checked first because in every
        // other shape that buffered CR is bare.
        if self.line.last() == Some(&b'\r') && bytes[start] != b'\n' {
            return Err(ChunkedError::BareCr);
        }
        match bytes[start..].iter().position(|&b| b == b'\n') {
            Some(off) => {
                let lf = start + off;
                if lf == start {
                    // The LF is the first byte of this feed, so the CR must
                    // have been the last byte of the previous one.
                    if self.line.last() != Some(&b'\r') {
                        return Err(ChunkedError::BareLf);
                    }
                    self.line.pop();
                } else {
                    if bytes[lf - 1] != b'\r' {
                        return Err(ChunkedError::BareLf);
                    }
                    self.line.extend_from_slice(&bytes[start..lf - 1]);
                }
                if self.line.contains(&b'\r') {
                    return Err(ChunkedError::BareCr);
                }
                if self.line.len() > MAX_LINE_BYTES {
                    return Err(ChunkedError::LineTooLong);
                }
                *i = lf + 1;
                Ok(true)
            }
            None => {
                if self.line.len() + (bytes.len() - start) > MAX_LINE_BYTES {
                    return Err(ChunkedError::LineTooLong);
                }
                // No LF in this segment, so a CR is only acceptable as the
                // final byte (a split CRLF); anywhere else it is bare.
                let seg = &bytes[start..];
                if let Some(cr) = seg.iter().position(|&b| b == b'\r')
                    && cr + 1 != seg.len()
                {
                    return Err(ChunkedError::BareCr);
                }
                self.line.extend_from_slice(seg);
                *i = bytes.len();
                Ok(false)
            }
        }
    }

    /// Parse the complete line in `self.line` as a trailer field and record it.
    ///
    /// Name and value syntax are validated the way the message head validates
    /// them: the field-name is checked with [`crate::http1::is_token`], and the
    /// field-value rejects CTLs, DEL and bare CR.
    fn push_trailer(&mut self) -> Result<(), ChunkedError> {
        if self.trailers.len() >= MAX_TRAILERS {
            return Err(ChunkedError::TooManyTrailers);
        }
        let colon = self
            .line
            .iter()
            .position(|&b| b == b':')
            .ok_or(ChunkedError::MissingTrailerColon)?;
        let (name_bytes, rest) = self.line.split_at(colon);
        if !crate::http1::is_token(name_bytes) {
            return Err(ChunkedError::InvalidTrailerName);
        }
        // A token is pure ASCII, so this cannot fail; keep the error anyway.
        let name = str::from_utf8(name_bytes)
            .map_err(|_| ChunkedError::InvalidTrailerName)?
            .to_owned();
        let value = trim_ows(&rest[1..]);
        if !valid_field_value(value) {
            return Err(ChunkedError::InvalidTrailerValue);
        }
        self.trailers
            .push((name, String::from_utf8_lossy(value).into_owned()));
        Ok(())
    }
}

/// Parse a chunk-size line: `1*HEXDIG [ chunk-ext ]`.
///
/// The extension begins at the first `;` or SP and runs to the end of the
/// line. It is skipped, not interpreted, and validated loosely: `HTAB`,
/// `VCHAR` and `obs-text` are allowed so that quoted extensions and extended
/// characters pass through, while CTLs and DEL are not.
fn parse_size_line(line: &[u8]) -> Result<usize, ChunkedError> {
    let end = line
        .iter()
        .position(|&b| b == b';' || b == b' ')
        .unwrap_or(line.len());
    let digits = &line[..end];
    // RFC 9112 §7.1.1: chunk-size is `1*HEXDIG`. Leading zeros are legal and
    // are not special-cased; an empty run or a non-hex byte is rejected.
    // Sixteen digits is the most that fits the u64 accumulator.
    if digits.is_empty() || digits.len() > 16 || !digits.iter().all(|b| b.is_ascii_hexdigit()) {
        return Err(ChunkedError::InvalidChunkSize);
    }
    let mut size: u64 = 0;
    for &b in digits {
        let d = match b {
            b'0'..=b'9' => u64::from(b - b'0'),
            b'a'..=b'f' => u64::from(b - b'a') + 10,
            b'A'..=b'F' => u64::from(b - b'A') + 10,
            // Unreachable: `is_ascii_hexdigit` was checked above.
            _ => return Err(ChunkedError::InvalidChunkSize),
        };
        // At most sixteen digits, so the largest intermediate is 0x0FFF...F0
        // and this cannot overflow u64.
        size = size * 16 + d;
    }
    if size > crate::http1::MAX_CHUNK_SIZE {
        return Err(ChunkedError::ChunkTooLarge);
    }
    let ext = &line[end..];
    if ext.len() > MAX_CHUNK_EXT_BYTES {
        return Err(ChunkedError::InvalidChunkExtension);
    }
    if ext
        .iter()
        .any(|&b| !(b == b'\t' || (0x20..=0x7e).contains(&b) || b >= 0x80))
    {
        return Err(ChunkedError::InvalidChunkExtension);
    }
    // `MAX_CHUNK_SIZE` is 16 MiB, so this always fits a `usize`.
    Ok(size as usize)
}

/// Strip optional whitespace (SP / HTAB) from both ends.
///
/// Mirrors the private helper in [`crate::http1`]; it is repeated here because
/// that one is not visible outside its module.
fn trim_ows(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|&b| b != b' ' && b != b'\t')
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|&b| b != b' ' && b != b'\t')
        .map_or(0, |i| i + 1);
    // On all-whitespace input `start == len` and `end == 0`; clamp so the slice
    // is empty instead of `start > end` (which would panic).
    &bytes[start..end.max(start)]
}

/// A field-value may hold HTAB, VCHAR, and obs-text — nothing else.
///
/// Mirrors the private validator in [`crate::http1`].
fn valid_field_value(value: &[u8]) -> bool {
    value
        .iter()
        .all(|&b| b == b'\t' || (0x20..=0x7e).contains(&b) || b >= 0x80)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode `chunks` as a chunked body with an optional extension on the
    /// first chunk and optional trailers. Uppercase hex, CRLF throughout.
    fn encode(chunks: &[&[u8]], ext: Option<&str>, trailers: &[(&str, &str)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            out.extend_from_slice(format!("{:X}", chunk.len()).as_bytes());
            if i == 0 {
                if let Some(ext) = ext {
                    out.push(b';');
                    out.extend_from_slice(ext.as_bytes());
                }
            }
            out.extend_from_slice(b"\r\n");
            out.extend_from_slice(chunk);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"0\r\n");
        for (name, value) in trailers {
            out.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out
    }

    /// Decode a whole body in one feed, asserting it completes.
    fn decode_all(body: &[u8]) -> ChunkedDecoder {
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(body), Ok(FeedOutcome::Done));
        dec.finish().unwrap();
        dec
    }

    #[test]
    fn full_body_decodes_to_expected_payload() {
        let body = encode(&[b"hello", b" world"], None, &[]);
        let dec = decode_all(&body);
        assert_eq!(dec.completed(), b"hello world");
        assert!(dec.trailers().is_empty());
        assert_eq!(dec.bytes_pending(), 0);
    }

    #[test]
    fn empty_body_decodes_to_nothing() {
        let dec = decode_all(b"0\r\n\r\n");
        assert!(dec.completed().is_empty());
        assert!(dec.trailers().is_empty());
    }

    #[test]
    fn leading_zeros_in_chunk_size_accepted() {
        // RFC 9112 §7.1.1 allows any `1*HEXDIG`; leading zeros are not
        // special-cased in either direction.
        let dec = decode_all(b"00000002\r\nhi\r\n0\r\n\r\n");
        assert_eq!(dec.completed(), b"hi");
    }

    #[test]
    fn lowercase_and_uppercase_hex_both_accepted() {
        assert_eq!(
            decode_all(b"a\r\n0123456789\r\n0\r\n\r\n").completed(),
            b"0123456789"
        );
        assert_eq!(
            decode_all(b"A\r\n0123456789\r\n0\r\n\r\n").completed(),
            b"0123456789"
        );
    }

    /// The core streaming property: whatever the split points, the decoded
    /// bytes must be identical to a single-shot feed.
    #[test]
    fn split_feed_at_every_offset_matches_single_feed() {
        let body = encode(&[b"hello", b" ", b"chunked", b"world"], None, &[]);
        let expected = decode_all(&body).completed().to_vec();

        // One byte at a time: the worst case for every buffered-state path.
        let mut dec = ChunkedDecoder::new(1 << 20);
        for (i, &byte) in body.iter().enumerate() {
            let outcome = dec.feed(&[byte]).unwrap();
            let last = i + 1 == body.len();
            assert_eq!(
                outcome,
                if last {
                    FeedOutcome::Done
                } else {
                    FeedOutcome::Consumed
                },
                "outcome at byte {i}"
            );
            // Never expose payload past a chunk boundary: whatever is visible
            // mid-stream must be a prefix of the final payload.
            assert!(
                expected.starts_with(dec.completed()),
                "completed() is not a prefix of the payload at byte {i}"
            );
        }
        assert_eq!(dec.completed(), expected.as_slice());
        dec.finish().unwrap();

        // Two-phase split at every offset.
        for split in 0..=body.len() {
            let mut dec = ChunkedDecoder::new(1 << 20);
            let first = dec.feed(&body[..split]).unwrap();
            if split < body.len() {
                assert_eq!(first, FeedOutcome::Consumed, "first phase at {split}");
            }
            let second = dec.feed(&body[split..]).unwrap();
            assert_eq!(second, FeedOutcome::Done, "second phase at {split}");
            assert_eq!(
                dec.completed(),
                expected.as_slice(),
                "payload at split {split}"
            );
            dec.finish().unwrap();
        }
    }

    #[test]
    fn split_feed_with_trailers_matches_single_feed() {
        let body = encode(&[b"abc"], None, &[("X-Sum", "1"), ("X-More", "two")]);
        let mut dec = ChunkedDecoder::new(1 << 20);
        for (i, &byte) in body.iter().enumerate() {
            let _ = dec
                .feed(&[byte])
                .unwrap_or_else(|e| panic!("byte {i}: {e}"));
        }
        assert_eq!(dec.completed(), b"abc");
        assert_eq!(
            dec.trailers(),
            [
                ("X-Sum".to_owned(), "1".to_owned()),
                ("X-More".to_owned(), "two".to_owned())
            ]
        );
    }

    #[test]
    fn chunk_extension_is_ignored() {
        let body = encode(&[b"hello"], Some("name=value;other=\"quoted\""), &[]);
        assert_eq!(decode_all(&body).completed(), b"hello");
    }

    #[test]
    fn chunk_extension_may_be_space_separated() {
        let dec = decode_all(b"3 foo=bar\r\nabc\r\n0\r\n\r\n");
        assert_eq!(dec.completed(), b"abc");
    }

    #[test]
    fn chunk_extension_accepts_obs_text() {
        // obs-text (>= 0x80) is legal in an extension value.
        let dec = decode_all(b"2;n=\xff\xfe\r\nhi\r\n0\r\n\r\n");
        assert_eq!(dec.completed(), b"hi");
    }

    #[test]
    fn chunk_extension_over_cap_rejected() {
        // The cap counts the whole extension section, its leading `;`
        // included, so one byte past the cap is rejected.
        let ext = "a".repeat(MAX_CHUNK_EXT_BYTES);
        let line = format!("2;{ext}\r\nhi\r\n0\r\n\r\n");
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(line.as_bytes()),
            Err(ChunkedError::InvalidChunkExtension)
        );
    }

    #[test]
    fn chunk_extension_at_cap_accepted() {
        // Exactly at the cap: the `;` introducing the extension counts toward
        // it, so the extension itself gets one byte less.
        let ext = "a".repeat(MAX_CHUNK_EXT_BYTES - 1);
        let line = format!("2;{ext}\r\nhi\r\n0\r\n\r\n");
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(line.as_bytes()),
            Ok(FeedOutcome::Done)
        );
    }

    #[test]
    fn chunk_extension_with_control_byte_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"2;n=\x07\r\nhi\r\n0\r\n\r\n"),
            Err(ChunkedError::InvalidChunkExtension)
        );
    }

    #[test]
    fn oversized_chunk_size_rejected() {
        // MAX_CHUNK_SIZE is 16 MiB; one byte more must be refused.
        let line = format!("{:X}\r\n", crate::http1::MAX_CHUNK_SIZE + 1);
        assert_eq!(
            ChunkedDecoder::new(usize::MAX).feed(line.as_bytes()),
            Err(ChunkedError::ChunkTooLarge)
        );
    }

    #[test]
    fn chunk_size_of_all_ones_rejected_without_overflow() {
        // 16 F's is the widest size the accumulator accepts; it must be
        // rejected on the cap rather than overflowing any arithmetic.
        assert_eq!(
            ChunkedDecoder::new(usize::MAX).feed(b"FFFFFFFFFFFFFFFF\r\n"),
            Err(ChunkedError::ChunkTooLarge)
        );
    }

    #[test]
    fn seventeen_hex_digits_rejected() {
        assert_eq!(
            ChunkedDecoder::new(usize::MAX).feed(b"00000000000000001\r\n"),
            Err(ChunkedError::InvalidChunkSize)
        );
    }

    #[test]
    fn empty_chunk_size_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"\r\n"),
            Err(ChunkedError::InvalidChunkSize)
        );
    }

    #[test]
    fn non_hex_chunk_size_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"zz\r\n"),
            Err(ChunkedError::InvalidChunkSize)
        );
        // A sign is not a hex digit.
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"-1\r\n"),
            Err(ChunkedError::InvalidChunkSize)
        );
    }

    #[test]
    fn oversized_chunk_rejected_before_payload_buffered() {
        // The cap must bite on the size line, before 16 MiB is accumulated.
        let mut dec = ChunkedDecoder::new(4);
        assert_eq!(dec.feed(b"5\r\n"), Err(ChunkedError::BodyTooLarge));
        assert_eq!(dec.bytes_pending(), 0);
        assert!(dec.completed().is_empty());
    }

    #[test]
    fn bare_lf_in_chunk_size_line_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"2\nhi\r\n0\r\n\r\n"),
            Err(ChunkedError::BareLf)
        );
    }

    #[test]
    fn bare_cr_in_chunk_size_line_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"2\rX\r\n"),
            Err(ChunkedError::BareCr)
        );
    }

    #[test]
    fn bare_cr_split_across_feeds_rejected() {
        // CR at the end of one feed, then a non-LF byte: the CR was bare.
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(b"2\r"), Ok(FeedOutcome::Consumed));
        assert_eq!(dec.feed(b"X"), Err(ChunkedError::BareCr));
    }

    #[test]
    fn chunk_data_not_followed_by_crlf_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"2\r\nhiXX0\r\n\r\n"),
            Err(ChunkedError::InvalidChunkTerminator)
        );
    }

    #[test]
    fn chunk_data_followed_by_bare_lf_rejected() {
        // Strict CRLF on the chunk-data terminator too.
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"2\r\nhi\n0\r\n\r\n"),
            Err(ChunkedError::InvalidChunkTerminator)
        );
    }

    #[test]
    fn chunk_data_terminator_split_between_cr_and_lf() {
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(b"2\r\nhi\r"), Ok(FeedOutcome::Consumed));
        // The payload is not exposed until its terminator has fully arrived.
        assert!(dec.completed().is_empty());
        assert_eq!(dec.bytes_pending(), 2);
        assert_eq!(dec.feed(b"\n"), Ok(FeedOutcome::Consumed));
        assert_eq!(dec.completed(), b"hi");
        assert_eq!(dec.feed(b"0\r\n\r\n"), Ok(FeedOutcome::Done));
    }

    #[test]
    fn truncated_mid_chunk_is_consumed_until_finish_demanded() {
        // Feed reports "need more" for every proper prefix of a valid body,
        // and only an explicit finish() turns that into an error.
        let body = encode(&[b"hello", b"world"], None, &[]);
        for cut in 0..body.len() {
            let mut dec = ChunkedDecoder::new(1 << 20);
            assert_eq!(
                dec.feed(&body[..cut]),
                Ok(FeedOutcome::Consumed),
                "prefix of {cut} bytes"
            );
            assert_eq!(
                dec.finish(),
                Err(ChunkedError::Truncated),
                "prefix of {cut} bytes"
            );
        }
        // The whole body is the only prefix that finishes cleanly.
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(&body), Ok(FeedOutcome::Done));
        assert_eq!(dec.finish(), Ok(()));
    }

    #[test]
    fn truncated_mid_payload_hides_partial_chunk() {
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(b"5\r\nhel"), Ok(FeedOutcome::Consumed));
        assert!(dec.completed().is_empty());
        assert_eq!(dec.bytes_pending(), 3);
        assert_eq!(dec.feed(b"lo\r\n"), Ok(FeedOutcome::Consumed));
        assert_eq!(dec.completed(), b"hello");
        assert_eq!(dec.bytes_pending(), 0);
    }

    #[test]
    fn trailers_parsed_and_stripped_of_ows() {
        let dec = decode_all(b"2\r\nhi\r\n0\r\nX-Sum:   42   \r\nX-More:two\r\n\r\n");
        assert_eq!(dec.completed(), b"hi");
        assert_eq!(
            dec.trailers(),
            [
                ("X-Sum".to_owned(), "42".to_owned()),
                ("X-More".to_owned(), "two".to_owned())
            ]
        );
    }

    #[test]
    fn trailer_with_empty_value_accepted() {
        let dec = decode_all(b"0\r\nX-Empty:\r\n\r\n");
        assert_eq!(dec.trailers(), [("X-Empty".to_owned(), String::new())]);
    }

    #[test]
    fn trailer_invalid_name_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"0\r\nBad Name: v\r\n\r\n"),
            Err(ChunkedError::InvalidTrailerName)
        );
        // A leading space is obs-fold-ish; it is not a token either.
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"0\r\n X: v\r\n\r\n"),
            Err(ChunkedError::InvalidTrailerName)
        );
    }

    #[test]
    fn trailer_missing_colon_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"0\r\nNoColon\r\n\r\n"),
            Err(ChunkedError::MissingTrailerColon)
        );
    }

    #[test]
    fn trailer_control_byte_in_value_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"0\r\nX: a\x01b\r\n\r\n"),
            Err(ChunkedError::InvalidTrailerValue)
        );
    }

    #[test]
    fn trailer_bare_lf_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"0\r\nX: v\n\r\n"),
            Err(ChunkedError::BareLf)
        );
    }

    #[test]
    fn too_many_trailers_rejected() {
        let mut body = b"0\r\n".to_vec();
        for i in 0..=MAX_TRAILERS {
            body.extend_from_slice(format!("X-{i}: v\r\n").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(&body),
            Err(ChunkedError::TooManyTrailers)
        );
    }

    #[test]
    fn exactly_max_trailers_accepted() {
        let mut body = b"0\r\n".to_vec();
        for i in 0..MAX_TRAILERS {
            body.extend_from_slice(format!("X-{i}: v\r\n").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(&body), Ok(FeedOutcome::Done));
        assert_eq!(dec.trailers().len(), MAX_TRAILERS);
    }

    #[test]
    fn data_after_done_in_same_feed_rejected() {
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(b"0\r\n\r\nEXTRA"),
            Err(ChunkedError::DataAfterDone)
        );
    }

    #[test]
    fn data_after_done_in_later_feed_rejected() {
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(b"2\r\nhi\r\n0\r\n\r\n"), Ok(FeedOutcome::Done));
        assert_eq!(dec.feed(b"x"), Err(ChunkedError::DataAfterDone));
        // Feeding nothing again is still fine and still Done.
        assert_eq!(dec.feed(b""), Ok(FeedOutcome::Done));
        assert_eq!(dec.completed(), b"hi");
    }

    #[test]
    fn bytes_after_last_chunk_without_empty_line_rejected() {
        // The trailer section is only complete after the empty line.
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(b"0\r\n"), Ok(FeedOutcome::Consumed));
        assert_eq!(dec.finish(), Err(ChunkedError::Truncated));
    }

    #[test]
    fn many_small_chunks_hit_total_cap() {
        let chunks: Vec<&[u8]> = vec![b"a".as_slice(); 12];
        let body = encode(&chunks, None, &[]);
        let mut dec = ChunkedDecoder::new(10);
        assert_eq!(dec.feed(&body), Err(ChunkedError::BodyTooLarge));
        // Everything before the offending chunk was decoded.
        assert_eq!(dec.completed().len(), 10);
    }

    #[test]
    fn total_cap_exact_is_accepted() {
        let chunks: Vec<&[u8]> = vec![b"a".as_slice(); 10];
        let body = encode(&chunks, None, &[]);
        let mut dec = ChunkedDecoder::new(10);
        assert_eq!(dec.feed(&body), Ok(FeedOutcome::Done));
        assert_eq!(dec.completed(), b"aaaaaaaaaa");
    }

    #[test]
    fn zero_cap_accepts_only_empty_body() {
        let mut dec = ChunkedDecoder::new(0);
        assert_eq!(dec.feed(b"0\r\n\r\n"), Ok(FeedOutcome::Done));
        assert!(dec.completed().is_empty());

        let mut dec = ChunkedDecoder::new(0);
        assert_eq!(
            dec.feed(b"1\r\na\r\n0\r\n\r\n"),
            Err(ChunkedError::BodyTooLarge)
        );
    }

    #[test]
    fn huge_total_cap_does_not_overflow_the_size_check() {
        // A cap of usize::MAX makes the cap arithmetic saturate; it must not
        // wrap into a bogus rejection of a legitimate chunk.
        let mut dec = ChunkedDecoder::new(usize::MAX);
        assert_eq!(dec.feed(b"3\r\nabc\r\n"), Ok(FeedOutcome::Consumed));
        assert_eq!(dec.completed(), b"abc");
    }

    #[test]
    fn line_too_long_rejected() {
        let line = "a".repeat(MAX_LINE_BYTES + 1);
        assert_eq!(
            ChunkedDecoder::new(1 << 20).feed(line.as_bytes()),
            Err(ChunkedError::LineTooLong)
        );
    }

    #[test]
    fn many_chunks_of_one_byte_decode_correctly() {
        // Exercises the Size -> Data -> DataCr -> DataLf -> Size cycle a lot.
        let chunks: Vec<&[u8]> = vec![b"x".as_slice(); 64];
        let body = encode(&chunks, None, &[]);
        let dec = decode_all(&body);
        assert_eq!(dec.completed().len(), 64);
        assert!(dec.completed().iter().all(|&b| b == b'x'));
    }

    #[test]
    fn empty_feed_before_start_is_consumed() {
        let mut dec = ChunkedDecoder::new(1 << 20);
        assert_eq!(dec.feed(b""), Ok(FeedOutcome::Consumed));
        assert_eq!(dec.bytes_pending(), 0);
        assert_eq!(dec.finish(), Err(ChunkedError::Truncated));
    }

    #[test]
    fn error_display_messages_are_distinct() {
        // Every variant must say something; no two share a message, so a
        // failure is identifiable from the string alone.
        let all = [
            ChunkedError::InvalidChunkSize,
            ChunkedError::ChunkTooLarge,
            ChunkedError::InvalidChunkExtension,
            ChunkedError::LineTooLong,
            ChunkedError::InvalidChunkTerminator,
            ChunkedError::BareCr,
            ChunkedError::BareLf,
            ChunkedError::BodyTooLarge,
            ChunkedError::TooManyTrailers,
            ChunkedError::InvalidTrailerName,
            ChunkedError::MissingTrailerColon,
            ChunkedError::InvalidTrailerValue,
            ChunkedError::DataAfterDone,
            ChunkedError::Truncated,
        ];
        let mut seen = Vec::new();
        for e in all {
            let msg = e.to_string();
            assert!(!msg.is_empty());
            assert!(!seen.contains(&msg), "duplicate message: {msg}");
            seen.push(msg);
        }
    }
}
