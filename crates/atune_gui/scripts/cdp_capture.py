#!/usr/bin/env python3
"""Capture one already-served atune_gui page through Chrome DevTools Protocol.

Chrome 150 applies Local Network Access restrictions to a fresh page. The
temporary CDP browser context grants universal access only to the loopback
origin under test, while retaining Chrome's normal sandboxing.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from urllib.parse import urlparse

DEBUG = os.environ.get("ATUNE_CDP_DEBUG") == "1"
LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIN_CONTENT_COLORS = 16
EXPECTED_SCREENSHOT_SIZE = (1280, 800)
COMPOSITE_BACKGROUND = (0, 0, 0)
KNOWN_CRITICAL_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IDAT", b"IEND"})
PROC_MAPS = Path("/proc/self/maps")
PROC_EXECUTABLE = Path("/proc/self/exe")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _loaded_libpython_path(maps: str) -> Path | None:
    paths: set[Path] = set()
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 6:
            continue
        candidate = fields[5].strip()
        path = Path(candidate)
        if path.is_absolute() and "libpython" in path.name.lower():
            if candidate.endswith(" (deleted)"):
                raise RuntimeError("loaded libpython mapping is deleted")
            paths.add(path)
    if len(paths) > 1:
        names = ", ".join(sorted(str(path) for path in paths))
        raise RuntimeError(f"multiple loaded libpython paths: {names}")
    return next(iter(paths), None)


def python_runtime_identity() -> dict[str, object]:
    """Return identity for the interpreter executing this evidence helper."""

    try:
        implementation = sys.implementation.name
        full_version = sys.version
        if not implementation or not full_version:
            raise RuntimeError("implementation or full version is empty")
        executable = Path(sys.executable).resolve(strict=True)
        running_executable = PROC_EXECUTABLE.resolve(strict=True)
        if not executable.samefile(running_executable):
            raise RuntimeError(
                f"sys.executable does not identify the running binary: {executable}"
            )
        executable_sha256 = _sha256_file(executable)
        loaded_libpython = _loaded_libpython_path(PROC_MAPS.read_text(encoding="utf-8"))
        shared_libpython = None
        if loaded_libpython is not None:
            resolved_libpython = loaded_libpython.resolve(strict=True)
            shared_libpython = {
                "path": str(resolved_libpython),
                "sha256": _sha256_file(resolved_libpython),
            }
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(f"Python runtime identity unreadable: {error}") from error
    return {
        "implementation": implementation,
        "full_version": full_version,
        "executable": str(executable),
        "executable_sha256": executable_sha256,
        "shared_libpython": shared_libpython,
    }


def with_python_runtime_identity(
    manifest: dict[str, object],
) -> dict[str, object]:
    """Add this process's runtime identity to a terminal manifest."""

    output = dict(manifest)
    output["python_runtime"] = python_runtime_identity()
    return output


def validate_manifest_metadata(
    manifest: object, expected_head: str, expected_iteration: int
) -> None:
    """Require the terminal metadata needed to consume an earlier attempt."""

    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    if manifest.get("head") != expected_head:
        raise ValueError("manifest head does not match the captured HEAD")
    iteration = manifest.get("iteration")
    if type(iteration) is not int or iteration != expected_iteration:
        raise ValueError("manifest iteration does not match the consumed slot")
    status = manifest.get("status")
    if not isinstance(status, str) or status not in {"failed", "passed"}:
        raise ValueError("manifest status is not terminal")


def publish_json_manifest(path: Path, manifest: dict[str, object]) -> None:
    """Publish a manifest atomically and durably when the platform supports it."""

    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(
                path.parent,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
        except OSError:
            pass
        else:
            try:
                os.fsync(directory_fd)
            except OSError:
                pass
            finally:
                os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def validate_capture_png_path(
    root: Path, backend: str, slug: str, png_path: Path
) -> Path:
    """Require a capture record to use its backend and route's canonical PNG."""

    if backend not in {"native", "wasm"}:
        raise ValueError(f"unknown capture backend: {backend}")
    actual = png_path.resolve(strict=False)
    expected = (root / backend / f"{slug}.png").resolve(strict=False)
    if actual != expected:
        raise ValueError(
            f"PNG path does not match route {backend}/{slug}: "
            f"got {actual}, expected {expected}"
        )
    return actual


def debug(message: str) -> None:
    if DEBUG:
        print(f"[cdp-debug] {message}", file=sys.stderr, flush=True)


def _paeth(left: int, above: int, upper_left: int) -> int:
    estimate = left + above - upper_left
    left_distance = abs(estimate - left)
    above_distance = abs(estimate - above)
    upper_left_distance = abs(estimate - upper_left)
    if left_distance <= above_distance and left_distance <= upper_left_distance:
        return left
    if above_distance <= upper_left_distance:
        return above
    return upper_left


def _visible_rgb(pixel: bytes | bytearray, channels: int) -> tuple[int, int, int]:
    """Return the pixel's visible RGB after compositing transparent pixels.

    PNG color type 6 stores source RGB plus alpha. Counting source RGBA
    tuples would let transparent metadata variation make a blank surface look
    rendered. Composite onto the fixed opaque harness background instead; a
    fully transparent pixel therefore contributes only the background color.
    """

    if channels == 3:
        return pixel[0], pixel[1], pixel[2]
    red, green, blue, alpha = pixel
    if alpha == 0:
        return COMPOSITE_BACKGROUND
    if alpha == 255:
        return red, green, blue
    inverse_alpha = 255 - alpha
    composited = [
        (channel * alpha + background * inverse_alpha + 127) // 255
        for channel, background in zip((red, green, blue), COMPOSITE_BACKGROUND)
    ]
    return composited[0], composited[1], composited[2]


def inspect_png(
    data: bytes, max_colors: int = MIN_CONTENT_COLORS
) -> tuple[tuple[int, int], int]:
    """Return PNG dimensions and a capped count of compositor pixel colors.

    Chrome's ``Page.captureScreenshot`` emits non-interlaced 8-bit RGB/RGBA
    PNGs. Decoding the returned image here makes readiness depend on pixels
    that Chrome actually composited, rather than on a DOM marker or delay.
    The color count is capped because acceptance only needs to distinguish a
    CSS-only solid background from rendered UI.
    """

    if max_colors < 1:
        raise ValueError("max_colors must be positive")
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("screenshot is not a PNG")

    offset = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = None
    compression_method = filter_method = interlace = None
    idat = bytearray()
    saw_header = False
    saw_iend = False
    while offset < len(data):
        chunk_start = offset
        if offset + 12 > len(data):
            raise ValueError("truncated PNG chunk")
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_end = offset + 12 + length
        if chunk_end > len(data):
            raise ValueError("truncated PNG payload")
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        crc = struct.unpack(">I", data[offset + 8 + length : chunk_end])[0]
        calculated_crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        if crc != calculated_crc:
            raise ValueError(f"PNG CRC mismatch in {kind!r}")
        if kind[0] & 0x20 == 0 and kind not in KNOWN_CRITICAL_CHUNKS:
            raise ValueError(f"unknown critical PNG chunk: {kind!r}")
        offset = chunk_end
        if kind == b"IHDR":
            if saw_header or chunk_start != len(PNG_SIGNATURE) or length != 13:
                raise ValueError("invalid PNG header")
            saw_header = True
            (
                width,
                height,
                bit_depth,
                color_type,
                compression_method,
                filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat.extend(payload)
        elif kind == b"IEND":
            if length != 0:
                raise ValueError("invalid PNG end marker")
            saw_iend = True
            break

    if not saw_iend or offset != len(data):
        raise ValueError("PNG must end immediately after IEND")
    if not saw_header or width is None or height is None or width < 1 or height < 1:
        raise ValueError("PNG has no valid dimensions")
    if (
        bit_depth != 8
        or color_type not in (2, 6)
        or compression_method != 0
        or filter_method != 0
        or interlace != 0
    ):
        raise ValueError("unsupported Chrome screenshot PNG encoding")

    channels = 3 if color_type == 2 else 4
    row_size = width * channels
    decompressor = zlib.decompressobj()
    try:
        decoded = decompressor.decompress(bytes(idat))
        decoded += decompressor.flush()
    except zlib.error as error:
        raise ValueError(f"invalid PNG image data: {error}") from error
    if not decompressor.eof:
        raise ValueError("PNG image data did not reach the zlib end marker")
    if decompressor.unused_data:
        raise ValueError("PNG image data has trailing compressed bytes")
    if decompressor.unconsumed_tail:
        raise ValueError("PNG image data has an unconsumed compressed tail")
    expected_size = height * (row_size + 1)
    if len(decoded) != expected_size:
        raise ValueError(
            f"invalid PNG scanline size: got {len(decoded)}, expected {expected_size}"
        )

    colors: set[tuple[int, ...]] = set()
    previous = bytearray(row_size)
    cursor = 0
    for _ in range(height):
        filter_type = decoded[cursor]
        filtered = decoded[cursor + 1 : cursor + 1 + row_size]
        cursor += row_size + 1
        row = bytearray(row_size)
        for index, value in enumerate(filtered):
            left = row[index - channels] if index >= channels else 0
            above = previous[index]
            upper_left = previous[index - channels] if index >= channels else 0
            if filter_type == 0:
                correction = 0
            elif filter_type == 1:
                correction = left
            elif filter_type == 2:
                correction = above
            elif filter_type == 3:
                correction = (left + above) // 2
            elif filter_type == 4:
                correction = _paeth(left, above, upper_left)
            else:
                raise ValueError(f"unsupported PNG filter type: {filter_type}")
            row[index] = (value + correction) & 0xFF
        previous = row
        for start in range(0, row_size, channels):
            if len(colors) < max_colors:
                colors.add(_visible_rgb(row[start : start + channels], channels))
    return (width, height), len(colors)


def contentful_screenshot(
    data: bytes,
    expected_size: tuple[int, int] = EXPECTED_SCREENSHOT_SIZE,
    minimum_colors: int = MIN_CONTENT_COLORS,
) -> bool:
    dimensions, colors = inspect_png(data, max_colors=minimum_colors)
    return dimensions == expected_size and colors >= minimum_colors


def read_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise RuntimeError("Chrome closed the DevTools connection")
        chunks.extend(chunk)
    return bytes(chunks)


class DevTools:
    def __init__(self, websocket_url: str, expected_port: int) -> None:
        debug(f"connect {websocket_url}")
        validate_websocket_url(websocket_url, expected_port)
        parsed = urlparse(websocket_url)
        if parsed.hostname is None or parsed.port is None:
            raise RuntimeError(
                f"invalid validated DevTools websocket URL: {websocket_url}"
            )
        self.sock = socket.create_connection((parsed.hostname, parsed.port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {parsed.path or '/'} HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self.sock.sendall(request)
        response = bytearray()
        while b"\r\n\r\n" not in response:
            response.extend(self.sock.recv(4096))
            if len(response) > 16_384:
                raise RuntimeError("oversized DevTools websocket handshake")
        if not response.startswith(b"HTTP/1.1 101"):
            raise RuntimeError(
                f"DevTools websocket handshake failed: {response[:80]!r}"
            )
        header_end = response.index(b"\r\n\r\n") + 4
        self.pending = bytearray(response[header_end:])
        self.sock.settimeout(10)
        self.next_id = 1
        debug("websocket ready")

    def send(self, payload: bytes) -> None:
        length = len(payload)
        header = bytearray((0x81,))
        if length < 126:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        self.sock.sendall(header + masked)

    def receive(self) -> tuple[int, bytes]:
        first, second = self._read_exact(2)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else b""
        payload = self._read_exact(length)
        if masked:
            payload = bytes(
                value ^ mask[index % 4] for index, value in enumerate(payload)
            )
        preview = payload[:240].decode("utf-8", errors="replace")
        debug(f"frame opcode={opcode} length={length} payload={preview!r}")
        return opcode, payload

    def _read_exact(self, size: int) -> bytes:
        if size <= len(self.pending):
            payload = bytes(self.pending[:size])
            del self.pending[:size]
            return payload
        payload = bytes(self.pending)
        self.pending.clear()
        return payload + read_exact(self.sock, size - len(payload))

    def call(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]:
        call_id = self.next_id
        self.next_id += 1
        debug(f"send {method} id={call_id}")
        message = {"id": call_id, "method": method}
        if params:
            message["params"] = params
        self.send(json.dumps(message, separators=(",", ":")).encode("utf-8"))
        while True:
            opcode, payload = self.receive()
            if opcode == 0x9:
                self.send(payload)
                continue
            if opcode == 0x8:
                raise RuntimeError("Chrome closed the DevTools connection")
            if opcode != 0x1:
                continue
            response = json.loads(payload)
            if response.get("id") != call_id:
                continue
            if "error" in response:
                raise RuntimeError(f"DevTools {method} failed: {response['error']}")
            debug(f"receive {method} id={call_id}")
            return response

    def wait_for_event(self, method: str, deadline: float) -> None:
        debug(f"wait for {method}")
        while time.monotonic() < deadline:
            self.sock.settimeout(max(0.1, min(10.0, deadline - time.monotonic())))
            opcode, payload = self.receive()
            if opcode == 0x9:
                self.send(payload)
                continue
            if opcode == 0x8:
                raise RuntimeError("Chrome closed the DevTools connection")
            if opcode != 0x1:
                continue
            message = json.loads(payload)
            if message.get("method") == method:
                debug(f"event {method}")
                return
        raise RuntimeError(f"Chrome did not emit {method}")

    def evaluate(self, expression: str) -> object:
        response = self.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        result = response.get("result", {}).get("result", {})
        if "exceptionDetails" in response.get("result", {}):
            raise RuntimeError(
                f"page evaluation failed: {response['result']['exceptionDetails']}"
            )
        if "value" not in result:
            raise RuntimeError(f"page evaluation returned no value: {result}")
        debug(f"evaluate result={result['value']!r}")
        return result["value"]

    def close(self) -> None:
        try:
            self.call("Browser.close")
        except (OSError, RuntimeError, socket.timeout):
            pass
        self.sock.close()

    def disconnect(self) -> None:
        self.sock.close()


def browser_websocket_url(port: int, deadline: float) -> str:
    endpoint = f"http://127.0.0.1:{port}/json/version"
    debug(f"poll browser {endpoint}")
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with LOOPBACK_OPENER.open(endpoint, timeout=2) as response:
                version = json.load(response)
            websocket = version.get("webSocketDebuggerUrl")
            if isinstance(websocket, str):
                debug("browser target ready")
                return validate_websocket_url(websocket, port)
        except (OSError, ValueError) as error:
            last_error = error
        time.sleep(0.1)
    detail = f": {last_error}" if last_error else ""
    raise RuntimeError(f"Chrome browser target did not become ready{detail}")


def websocket_url(port: int, deadline: float, target_id: str | None = None) -> str:
    endpoint = f"http://127.0.0.1:{port}/json/list"
    debug(f"poll target {endpoint}")
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with LOOPBACK_OPENER.open(endpoint, timeout=2) as response:
                targets = json.load(response)
            for target in targets:
                if (
                    target.get("type") == "page"
                    and (target_id is None or target.get("id") == target_id)
                    and target.get("webSocketDebuggerUrl")
                ):
                    debug("target ready")
                    websocket = target["webSocketDebuggerUrl"]
                    if isinstance(websocket, str):
                        return validate_websocket_url(websocket, port)
        except (OSError, ValueError) as error:
            last_error = error
        time.sleep(0.1)
    detail = f": {last_error}" if last_error else ""
    raise RuntimeError(f"Chrome DevTools target did not become ready{detail}")


def capture_origin(url: str) -> str:
    parsed = urlparse(url)
    if (
        "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise RuntimeError("capture URL must not contain credentials")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError("capture URL must be HTTP(S)")
    # Accept only literal loopback addresses.  In particular, do not resolve
    # or accept aliases such as localhost: the browser must reach the exact
    # origin that the harness started.
    if parsed.hostname not in {"127.0.0.1", "::1"}:
        raise RuntimeError("capture URL must use a literal loopback host")
    return f"{parsed.scheme}://{parsed.netloc}"


def validate_websocket_url(websocket_url: str, expected_port: int) -> str:
    """Accept only Chrome's loopback DevTools endpoint for this launch."""

    parsed = urlparse(websocket_url)
    try:
        port = parsed.port
    except ValueError as error:
        raise RuntimeError(
            f"invalid DevTools websocket port: {websocket_url}"
        ) from error
    if (
        parsed.scheme != "ws"
        or parsed.hostname != "127.0.0.1"
        or port != expected_port
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise RuntimeError(
            "DevTools websocket must use ws://127.0.0.1 on the requested port"
        )
    return websocket_url


def capture_screenshot(devtools: DevTools) -> bytes:
    response = devtools.call(
        "Page.captureScreenshot", {"format": "png", "fromSurface": True}
    )
    encoded = response.get("result", {}).get("data")
    if not isinstance(encoded, str):
        raise RuntimeError(f"Page.captureScreenshot returned no image: {response}")
    try:
        return base64.b64decode(encoded, validate=True)
    except ValueError as error:
        raise RuntimeError(
            f"Page.captureScreenshot returned invalid base64: {error}"
        ) from error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp-port", type=int, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--study", type=int, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--param", required=True)
    parser.add_argument("--png", required=True)
    parser.add_argument("--dom", required=True)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    deadline = time.monotonic() + args.timeout
    debug(f"start navigation {args.url}")
    browser: DevTools | None = None
    browser_context_id: str | None = None
    devtools: DevTools | None = None
    origin = capture_origin(args.url)
    try:
        browser = DevTools(
            browser_websocket_url(args.cdp_port, deadline), args.cdp_port
        )
        browser_context_id = browser.call(
            "Target.createBrowserContext",
            {
                "disposeOnDetach": True,
                "originsWithUniversalNetworkAccess": [origin],
            },
        )["result"]["browserContextId"]
        target_id = browser.call(
            "Target.createTarget",
            {"url": args.url, "browserContextId": browser_context_id},
        )["result"]["targetId"]
        devtools = DevTools(
            websocket_url(args.cdp_port, deadline, target_id), args.cdp_port
        )
        if devtools is None:
            raise RuntimeError("Chrome page target was not created")
        devtools.call("Page.enable")
        devtools.call("Runtime.enable")
        devtools.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": 1280,
                "height": 800,
                "deviceScaleFactor": 1,
                "mobile": False,
                "screenWidth": 1280,
                "screenHeight": 800,
            },
        )
        debug("navigation command complete")
        if DEBUG:
            debug(
                "page probe "
                f"{devtools.evaluate('({href: location.href, readyState: document.readyState, body: document.body?.innerHTML.length ?? -1})')!r}"
            )
        expected_view = json.dumps(args.view)
        expected_study = json.dumps(args.study)
        expected_trial = json.dumps(args.trial)
        expected_param = json.dumps(args.param)
        # Query the context owned by eframe's canvas. The declared WebGL2
        # route is only accepted when this exact canvas reports a renderer;
        # external glxinfo or a browser launch flag is not application
        # renderer evidence. Prefer the unmasked identity when the debug
        # extension is available, with the standard WebGL2 renderer as the
        # privacy-preserving fallback.
        expression = (
            "(() => { const canvas = document.querySelector('canvas[data-atune-ready=\"true\"]'); "
            f"if (!canvas || canvas.dataset.atuneView !== {expected_view} "
            f"|| canvas.dataset.atuneStudy !== String({expected_study}) "
            f"|| canvas.dataset.atuneTrial !== {expected_trial} "
            f"|| canvas.dataset.atuneParam !== {expected_param}) return null; "
            "const gl = canvas.getContext('webgl2'); if (!gl) return null; "
            "const debug = gl.getExtension('WEBGL_debug_renderer_info'); "
            "const rendererParameter = debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER; "
            "const vendorParameter = debug ? debug.UNMASKED_VENDOR_WEBGL : gl.VENDOR; "
            "const renderer = gl.getParameter(rendererParameter); "
            "const vendor = gl.getParameter(vendorParameter); "
            "const version = gl.getParameter(gl.VERSION); "
            "if ([renderer, vendor, version].some(value => typeof value !== 'string' || !value.trim())) return null; "
            "return {view: canvas.dataset.atuneView, study: canvas.dataset.atuneStudy, "
            "trial: canvas.dataset.atuneTrial, param: canvas.dataset.atuneParam, "
            "renderer, vendor, version, "
            "renderer_source: debug ? 'WEBGL_debug_renderer_info' : 'WebGL2RenderingContext.RENDERER', "
            "consoleErrors: Number(document.getElementById('atune-console-errors')?.dataset.count ?? 0)}; })()"
        )
        state: object | None = None
        last_screenshot: bytes | None = None
        last_summary = "no compositor screenshot was captured"
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            debug("poll ready state")
            state = devtools.evaluate(expression)
            if state is not None:
                try:
                    candidate = capture_screenshot(devtools)
                    last_screenshot = candidate
                    dimensions, colors = inspect_png(candidate)
                    last_summary = (
                        f"last compositor screenshot was {dimensions[0]}x{dimensions[1]} "
                        f"with {colors} colors"
                    )
                    # ``inspect_png`` already caps its scan at the acceptance
                    # threshold, so do not decode the same compositor result
                    # twice on every poll.
                    if (
                        dimensions == EXPECTED_SCREENSHOT_SIZE
                        and colors >= MIN_CONTENT_COLORS
                    ):
                        break
                except (RuntimeError, ValueError) as error:
                    last_error = error
                    last_summary = f"last compositor probe failed: {error}"
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(0.1, remaining))
        else:
            # Retain the last compositor result and DOM for a failed attempt.
            # The harness manifest still marks the attempt failed; these files
            # make a blank-surface diagnosis actionable without accepting it.
            if last_screenshot is not None:
                with open(args.png, "wb") as output:
                    output.write(last_screenshot)
            try:
                diagnostic_dom = devtools.evaluate("document.documentElement.outerHTML")
                if isinstance(diagnostic_dom, str):
                    with open(args.dom, "w", encoding="utf-8") as output:
                        output.write(diagnostic_dom)
            except (OSError, RuntimeError):
                pass
            detail = f"; latest error: {last_error}" if last_error else ""
            raise RuntimeError(
                f"page did not produce a contentful compositor screenshot for {args.view} "
                f"before timeout ({last_summary}){detail}"
            )

        screenshot = last_screenshot
        if screenshot is None:
            raise RuntimeError(
                f"page did not produce a compositor screenshot for {args.view}"
            )
        with open(args.png, "wb") as output:
            output.write(screenshot)

        dom = devtools.evaluate("document.documentElement.outerHTML")
        if not isinstance(dom, str):
            raise RuntimeError("document.outerHTML was not a string")
        with open(args.dom, "w", encoding="utf-8") as output:
            output.write(dom)
        print(json.dumps(state, sort_keys=True))
        return 0
    finally:
        if browser is not None and browser_context_id is not None:
            try:
                browser.call(
                    "Target.disposeBrowserContext",
                    {"browserContextId": browser_context_id},
                )
            except (OSError, RuntimeError, socket.timeout):
                pass
        if devtools is not None:
            devtools.close()
        if browser is not None:
            browser.disconnect()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, urllib.error.URLError) as error:
        print(f"cdp capture failed: {error}", file=sys.stderr)
        raise SystemExit(1)
