//! Length-capped framing: writing, encoding, and reading newline-delimited
//! frames, with and without absolute deadlines.

use super::{
    ATOMIC_IMPORT_UNKNOWN_PREFIX, LifecycleResponseEnvelope, LifecycleV1Response, MAX_FRAME_BYTES,
    PAGE_ITEM_TOO_LARGE_PREFIX, Payload, ResponseEnvelopeRef, WireError, WireResult,
};
use serde::Serialize;
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::Instant;

/// Serializes `value` as one compact JSON line and writes it, newline included.
///
/// Used only for frames that are small by construction (the handshake, a typed
/// error). A payload that could grow past [`MAX_FRAME_BYTES`] — a `Sync`
/// snapshot, a dense `GetTrial`, a large request — must go through
/// [`write_response`] (server) or the client's request pre-check via
/// [`encode_frame`], which refuse to put an over-cap frame on the wire.
///
/// # Errors
///
/// An [`io::Error`] if serialization fails or the write does.
pub(crate) fn write_frame<W: Write, T: Serialize>(writer: W, value: &T) -> io::Result<()> {
    let bytes = encode_line(value)?;
    write_bytes(writer, &bytes)
}

fn encode_line<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Writes an already-encoded frame (newline included) and flushes.
///
/// # Errors
///
/// An [`io::Error`] if the underlying write or flush fails.
pub(crate) fn write_bytes<W: Write>(mut writer: W, bytes: &[u8]) -> io::Result<()> {
    writer.write_all(bytes)?;
    writer.flush()
}

/// Serializes `value` to one newline-terminated frame **iff** it fits `cap`.
///
/// Returns `Ok(None)` when the serialized frame would exceed `cap`. The caller
/// must then NOT transmit it: an over-cap frame is fatal to the connection
/// because the peer's [`read_frame`] rejects it at the cap *without draining to
/// the terminating newline*, leaving the byte stream offset by a whole frame so
/// a later read returns the wrong response as `Ok`. Instead the server
/// substitutes a small error frame (see [`write_response`]) and the client
/// fails the oversized call before sending a byte — both keep the stream
/// aligned.
///
/// # Errors
///
/// An [`io::Error`] if serialization fails.
pub(crate) fn encode_frame<T: Serialize>(value: &T, cap: usize) -> io::Result<Option<Vec<u8>>> {
    // Count first, so an oversized response is rejected before `Vec` reserves
    // space proportional to an untrusted/backend-sized payload. The second
    // serialization is bounded by the same cap for ordinary deterministic
    // serde values used by this protocol.
    let size = super::representation::encoded_len(value)?;
    if size > cap {
        return Ok(None);
    }
    let mut bytes = Vec::with_capacity(size.saturating_add(1));
    serde_json::to_writer(&mut bytes, value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    Ok(Some(bytes))
}

/// Writes a response frame, capped at [`MAX_FRAME_BYTES`].
///
/// Since wire 3 every unbounded read is paged, so a response is sized to its
/// [`PageLimit`](super::PageLimit) long before this. The substitution stays as the backstop it
/// always was: rather than transmit an over-cap frame — which the client's
/// capped [`read_frame`] would reject mid-stream, desyncing every later call
/// into silent wrong data — a small `Storage` error frame goes out instead, the
/// connection stays byte-aligned, and the client can retry with a smaller page.
///
/// # Errors
///
/// An [`io::Error`] if serialization or the underlying write fails.
pub(crate) fn write_response<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
) -> io::Result<()> {
    write_response_capped(writer, seq, request_id, response, MAX_FRAME_BYTES)
}

/// Writes an atomic-import commit response with an ambiguity marker if the
/// response itself cannot fit the transport frame. The backend has already
/// consumed the staged session before this point, so a caller must not be
/// invited to retry merely because the result was too large to acknowledge.
pub(crate) fn write_response_atomic_import_commit<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
) -> io::Result<()> {
    write_response_capped_with_context(writer, seq, request_id, response, MAX_FRAME_BYTES, true)
}

/// [`write_response`] with an explicit cap, so the substitution path is testable
/// without materializing a 64-MiB payload.
pub(super) fn write_response_capped<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
    cap: usize,
) -> io::Result<()> {
    write_response_capped_with_context(writer, seq, request_id, response, cap, false)
}

#[cfg(test)]
pub(super) fn write_response_capped_atomic_import_commit<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
    cap: usize,
) -> io::Result<()> {
    write_response_capped_with_context(writer, seq, request_id, response, cap, true)
}

fn write_response_capped_with_context<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
    cap: usize,
    atomic_import_commit: bool,
) -> io::Result<()> {
    let envelope = ResponseEnvelopeRef {
        seq,
        request_id,
        result: response,
    };
    match encode_frame(&envelope, cap)? {
        Some(bytes) => write_bytes(writer, &bytes),
        // The substitute answers the same call, so it carries the same number:
        // the client must be able to read it as this call's failure and keep
        // going, not mistake it for a stray frame and poison the connection.
        None => write_frame(
            writer,
            &ResponseEnvelopeRef {
                seq,
                request_id,
                result: &over_cap_response(cap, atomic_import_commit),
            },
        ),
    }
}

/// The small, aligned error frame substituted for a response that overflows the
/// cap.
fn over_cap_response(cap: usize, atomic_import_commit: bool) -> WireResult {
    let message = if atomic_import_commit {
        format!("{ATOMIC_IMPORT_UNKNOWN_PREFIX}response exceeds the {cap}-byte frame limit")
    } else {
        format!("response exceeds the {cap}-byte frame limit; retry with a smaller page limit")
    };
    WireResult::Err(WireError::Storage(message))
}

/// Trims an outbox page until its complete response envelope fits `cap`.
///
/// Core page accounting measures only the durable record representations. The
/// lifecycle DTO adds a cursor and page wrapper around every item, so the
/// transport performs one final exact check before writing. Removing only the
/// trailing items preserves the keyset continuation: the final retained
/// cursor becomes the next page's `after` anchor. A page whose one remaining
/// item cannot fit is converted to the existing typed page-too-large error.
pub(crate) fn trim_outbox_page_response(
    seq: u64,
    request_id: u64,
    response: &mut WireResult,
    cap: usize,
) -> io::Result<()> {
    if !matches!(
        response,
        WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::OutboxPage(_)
        )))
    ) {
        return Ok(());
    }
    loop {
        let size = super::representation::encoded_len(&ResponseEnvelopeRef {
            seq,
            request_id,
            result: response,
        })?;
        if size <= cap {
            return Ok(());
        }

        let WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::OutboxPage(page),
        ))) = response
        else {
            return Ok(());
        };

        if page.items.len() <= 1 {
            *response = WireResult::Err(WireError::PageTooLarge(format!(
                "{PAGE_ITEM_TOO_LARGE_PREFIX}: outbox page item cannot fit the {cap}-byte frame"
            )));
            return Ok(());
        }

        page.items.pop();
        page.next = page.items.last().map(|item| item.cursor);
        page.more = true;
    }
}

/// Reads one newline-terminated frame, capped at `cap` bytes.
///
/// Returns `Ok(None)` on a clean EOF at a frame boundary (the peer closed the
/// connection). A frame that would exceed `cap` is rejected *before* the excess
/// is buffered, so the caller can never be made to allocate without bound.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidData`] if the frame exceeds `cap`;
/// [`io::ErrorKind::UnexpectedEof`] if the stream ends mid-frame; any other
/// [`io::Error`] the underlying reader raises.
pub(crate) fn read_frame<R: BufRead>(reader: &mut R, cap: usize) -> io::Result<Option<Vec<u8>>> {
    let mut frame = Vec::new();
    loop {
        let chunk = loop {
            match reader.fill_buf() {
                Ok(chunk) => break chunk,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        };
        if chunk.is_empty() {
            return frame_eof(&frame);
        }
        let (complete, consumed) = append_frame_chunk(&mut frame, chunk, cap)?;
        reader.consume(consumed);
        if complete {
            return Ok(Some(frame));
        }
    }
}

fn frame_eof(frame: &[u8]) -> io::Result<Option<Vec<u8>>> {
    if frame.is_empty() {
        return Ok(None);
    }
    Err(io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "connection closed mid-frame",
    ))
}

/// Reads one frame while enforcing an absolute socket deadline.
///
/// [`TcpStream`] timeouts are per system call. Calling [`read_frame`] once
/// with the remaining handshake duration would therefore let a peer that
/// supplies one byte per read keep resetting the effective budget. This
/// variant refreshes the socket timeout before each buffered read and checks
/// the deadline between chunks, so the total exchange remains bounded even
/// for an active trickle. It is intentionally specialized to the handshake's
/// `BufReader<TcpStream>`; ordinary request frames use the longer idle timeout.
pub(crate) fn read_frame_with_deadline(
    reader: &mut BufReader<TcpStream>,
    cap: usize,
    deadline: Instant,
) -> io::Result<Option<Vec<u8>>> {
    let mut frame = Vec::new();
    loop {
        fill_before_deadline(reader, deadline)?;
        let chunk = reader.buffer();
        if chunk.is_empty() {
            if frame.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed mid-frame",
            ));
        }
        let (complete, consumed) = append_frame_chunk(&mut frame, chunk, cap)?;
        reader.consume(consumed);
        if complete {
            return Ok(Some(frame));
        }
    }
}

/// Fills `reader`'s buffer before `deadline`, refreshing the socket timeout
/// before each read and retrying interrupted reads; the filled bytes are then
/// [`BufReader::buffer`].
fn fill_before_deadline(reader: &mut BufReader<TcpStream>, deadline: Instant) -> io::Result<()> {
    loop {
        if Instant::now() >= deadline {
            return Err(frame_deadline_exceeded());
        }
        super::handshake::set_io_deadline(reader.get_ref(), deadline);
        match reader.fill_buf() {
            Ok(_) if Instant::now() >= deadline => return Err(frame_deadline_exceeded()),
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

fn append_frame_chunk(frame: &mut Vec<u8>, chunk: &[u8], cap: usize) -> io::Result<(bool, usize)> {
    if let Some(pos) = chunk.iter().position(|&byte| byte == b'\n') {
        if frame.len().saturating_add(pos) > cap {
            return Err(frame_too_large(cap));
        }
        frame.extend_from_slice(&chunk[..pos]);
        return Ok((true, pos + 1));
    }
    // No terminator in this chunk: reject before buffering if it would blow
    // the cap, otherwise append the whole chunk and read more.
    if frame.len().saturating_add(chunk.len()) > cap {
        return Err(frame_too_large(cap));
    }
    let consumed = chunk.len();
    frame.extend_from_slice(chunk);
    Ok((false, consumed))
}

/// Writes one small handshake frame under an absolute deadline.
///
/// The ordinary [`write_frame`] helper is sufficient for normal responses,
/// whose socket carries the idle timeout. The handshake needs the same
/// absolute, trickle-resistant bound as [`read_frame_with_deadline`].
pub(crate) fn write_frame_with_deadline<T: Serialize>(
    stream: &TcpStream,
    value: &T,
    deadline: Instant,
) -> io::Result<()> {
    let bytes = encode_line(value)?;
    write_bytes_with_deadline(stream, &bytes, deadline)
}

fn write_bytes_with_deadline(
    stream: &TcpStream,
    bytes: &[u8],
    deadline: Instant,
) -> io::Result<()> {
    let mut written = 0;
    while written < bytes.len() {
        if Instant::now() >= deadline {
            return Err(frame_deadline_exceeded());
        }
        super::handshake::set_io_deadline(stream, deadline);
        let mut writer = stream;
        match writer.write(&bytes[written..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "connection closed while writing frame",
                ));
            }
            Ok(count) => written += count,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    flush_with_deadline(stream, deadline)
}

fn flush_with_deadline(stream: &TcpStream, deadline: Instant) -> io::Result<()> {
    if Instant::now() >= deadline {
        return Err(frame_deadline_exceeded());
    }
    super::handshake::set_io_deadline(stream, deadline);
    let mut writer = stream;
    writer.flush()
}

fn frame_deadline_exceeded() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "frame deadline exceeded")
}

fn frame_too_large(cap: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("frame exceeds the {cap}-byte cap"),
    )
}

pub(super) fn page_item_too_large(kind: &str, item_bytes: usize, budget: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "{PAGE_ITEM_TOO_LARGE_PREFIX}: {kind} is {item_bytes} encoded bytes, page budget is {budget}"
        ),
    )
}

pub(crate) fn is_page_item_too_large(error: &io::Error) -> bool {
    error.to_string().starts_with(PAGE_ITEM_TOO_LARGE_PREFIX)
}

#[cfg(test)]
mod tests {
    use super::append_frame_chunk;

    #[test]
    fn unterminated_chunk_at_exact_cap_is_accepted() {
        let mut frame = vec![b'a'; 3];
        let chunk = b"bc";

        assert_eq!(
            append_frame_chunk(&mut frame, chunk, 5).unwrap(),
            (false, 2)
        );
        assert_eq!(frame, b"aaabc");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn read_frame_with_deadline_returns_peer_reset() {
        use super::fill_before_deadline;
        use std::io::{BufReader, ErrorKind, Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::thread;
        use std::time::{Duration, Instant};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut trigger = [0; 1];
            stream.read_exact(&mut trigger).unwrap();
            stream.write_all(b"r").unwrap();
            let mut unread = [0; 1];
            assert_eq!(stream.peek(&mut unread).unwrap(), 1);
            // Dropping with confirmed unread client data resets this TCP
            // connection; the client must return that socket error promptly.
        });

        let mut stream = TcpStream::connect(address).unwrap();
        stream.write_all(b"t").unwrap();
        let mut ready = [0; 1];
        stream.read_exact(&mut ready).unwrap();
        stream.write_all(b"unread bytes trigger reset").unwrap();
        server.join().unwrap();

        let mut reader = BufReader::new(stream);
        let error =
            fill_before_deadline(&mut reader, Instant::now() + Duration::from_secs(5)).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::ConnectionReset);
    }
}
