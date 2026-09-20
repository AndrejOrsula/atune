"""Unit tests for visual evidence acceptance checks."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cdp_capture import (
    capture_origin,
    contentful_screenshot,
    inspect_png,
    publish_json_manifest,
    validate_capture_png_path,
    validate_manifest_metadata,
    validate_websocket_url,
)
from visual_checks import (
    contentful_color_count,
    renderer_identity_from_browser_log,
    renderer_identity_from_browser_state,
    renderer_identity_from_native_logs,
    scan_evidence,
)

SCRIPT_DIR = Path(__file__).resolve().parent
GUI_ROOT = SCRIPT_DIR.parent


class VisualChecksTests(unittest.TestCase):
    def test_png_inspection_rejects_css_only_screenshot(self) -> None:
        # A tiny known PNG with one opaque color exercises the same image
        # parser used before a compositor screenshot is accepted.
        blank = bytes.fromhex(
            "89504e470d0a1a0a"
            "0000000d49484452000000010000000108060000001f15c489"
            "0000000d49444154789c63e0e317fe0f00018f0130e8c49fbe"
            "0000000049454e44ae426082"
        )
        self.assertEqual(inspect_png(blank), ((1, 1), 1))
        self.assertFalse(contentful_screenshot(blank, expected_size=(1, 1)))

    def test_png_inspection_counts_rendered_pixels(self) -> None:
        # Four differently coloured RGB pixels, encoded as one unfiltered row.
        import struct
        import zlib

        raw = bytes((0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255))

        def chunk(kind: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + kind
                + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
            )

        rendered = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )
        self.assertEqual(inspect_png(rendered), ((4, 1), 4))
        self.assertTrue(
            contentful_screenshot(rendered, expected_size=(4, 1), minimum_colors=4)
        )

        corrupt_crc = bytearray(rendered)
        idat_payload = zlib.compress(raw)
        idat_crc = 8 + 25 + 8 + len(idat_payload)
        corrupt_crc[idat_crc] ^= 1
        with self.assertRaises(ValueError):
            inspect_png(bytes(corrupt_crc))
        with self.assertRaises(ValueError):
            inspect_png(rendered[:-12])
        with self.assertRaises(ValueError):
            inspect_png(rendered + b"trailing bytes")

        compressed_tail_payload = zlib.compress(raw) + b"compressed tail"
        compressed_tail = bytearray(
            rendered[: 8 + 25]
            + chunk(b"IDAT", compressed_tail_payload)
            + chunk(b"IEND", b"")
        )
        with self.assertRaises(ValueError):
            inspect_png(bytes(compressed_tail))

        def with_ihdr_byte(offset: int, value: int) -> bytes:
            malformed = bytearray(rendered)
            payload_offset = 8 + 4 + 4
            malformed[payload_offset + offset] = value
            payload = malformed[payload_offset : payload_offset + 13]
            crc_offset = payload_offset + 13
            malformed[crc_offset : crc_offset + 4] = struct.pack(
                ">I", zlib.crc32(b"IHDR" + payload) & 0xFFFFFFFF
            )
            return bytes(malformed)

        with self.assertRaises(ValueError):
            inspect_png(with_ihdr_byte(10, 1))
        with self.assertRaises(ValueError):
            inspect_png(with_ihdr_byte(11, 1))

        ancillary = (
            rendered[: 8 + 25]
            + chunk(b"tEXt", b"note\x00permitted")
            + rendered[8 + 25 :]
        )
        self.assertEqual(inspect_png(ancillary), ((4, 1), 4))
        unknown_critical = rendered[: 8 + 25] + chunk(b"ABCD", b"") + rendered[8 + 25 :]
        with self.assertRaises(ValueError):
            inspect_png(unknown_critical)

    def test_png_inspection_counts_visible_rgb_not_transparent_alpha(self) -> None:
        import struct
        import zlib

        def chunk(kind: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + kind
                + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
            )

        # Alpha-only changes in fully transparent pixels have no visible RGB
        # effect and must not make an otherwise blank surface contentful.
        raw = bytes((0,)) + bytes(
            channel for alpha in range(16) for channel in (0, 0, 0, alpha)
        )
        transparent = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 1, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )
        self.assertEqual(inspect_png(transparent), ((16, 1), 1))
        self.assertFalse(contentful_screenshot(transparent, expected_size=(16, 1)))

    def test_png_inspection_accepts_all_png_filters(self) -> None:
        import struct
        import zlib

        def chunk(kind: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + kind
                + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
            )

        def paeth(left: int, above: int, upper_left: int) -> int:
            estimate = left + above - upper_left
            distances = (
                (abs(estimate - left), left),
                (abs(estimate - above), above),
                (abs(estimate - upper_left), upper_left),
            )
            return min(distances)[1]

        rows = [
            bytes(
                channel
                for value in range(1, 5)
                for channel in (value, 2 * value, 3 * value)
            ),
            bytes(
                channel
                for value in range(11, 15)
                for channel in (value, 2 * value, 3 * value)
            ),
            bytes(
                channel
                for value in range(21, 25)
                for channel in (value, 2 * value, 3 * value)
            ),
            bytes(
                channel
                for value in range(31, 35)
                for channel in (value, 2 * value, 3 * value)
            ),
            bytes(
                channel
                for value in range(41, 45)
                for channel in (value, 2 * value, 3 * value)
            ),
        ]
        channels = 3
        encoded_rows = []
        previous = bytes(len(rows[0]))
        for filter_type, row in enumerate(rows):
            filtered = bytearray(len(row))
            for index, value in enumerate(row):
                left = row[index - channels] if index >= channels else 0
                above = previous[index]
                upper_left = previous[index - channels] if index >= channels else 0
                if filter_type == 0:
                    prediction = 0
                elif filter_type == 1:
                    prediction = left
                elif filter_type == 2:
                    prediction = above
                elif filter_type == 3:
                    prediction = (left + above) // 2
                else:
                    prediction = paeth(left, above, upper_left)
                filtered[index] = (value - prediction) & 0xFF
            encoded_rows.append(bytes((filter_type,)) + bytes(filtered))
            previous = row
        filtered_png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 5, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(encoded_rows)))
            + chunk(b"IEND", b"")
        )
        self.assertEqual(inspect_png(filtered_png, max_colors=32), ((4, 5), 20))

    def test_png_inspection_validates_filters_after_color_limit(self) -> None:
        import struct
        import zlib

        def chunk(kind: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + kind
                + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
            )

        first_row = bytes((0,)) + bytes(
            channel for value in range(16) for channel in (value, 0, 0)
        )
        second_row = bytes((9,)) + bytes(16 * 3)
        malformed_later_filter = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(first_row + second_row))
            + chunk(b"IEND", b"")
        )
        with self.assertRaises(ValueError):
            inspect_png(malformed_later_filter)

    def test_color_count_rejects_blank_and_accepts_rendered_content(self) -> None:
        self.assertFalse(contentful_color_count(1))
        self.assertFalse(contentful_color_count(15))
        self.assertTrue(contentful_color_count(16))

    def test_capture_origin_requires_credential_free_literal_loopback_http(
        self,
    ) -> None:
        self.assertEqual(
            capture_origin("http://127.0.0.1:4173/view"), "http://127.0.0.1:4173"
        )
        self.assertEqual(
            capture_origin("https://[::1]:4173/view"), "https://[::1]:4173"
        )
        for url in (
            "about:blank",
            "file:///tmp/page.html",
            "http://localhost:4173/view",
            "http://example.invalid/view",
            "http://@127.0.0.1:4173/view",
            "http://user:password@127.0.0.1:4173/view",
        ):
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                capture_origin(url)

    def test_cdp_websocket_is_pinned_to_loopback_and_requested_port(self) -> None:
        self.assertEqual(
            validate_websocket_url("ws://127.0.0.1:4173/devtools/browser/id", 4173),
            "ws://127.0.0.1:4173/devtools/browser/id",
        )
        for websocket in (
            "ws://localhost:4173/devtools/browser/id",
            "ws://127.0.0.1:4174/devtools/browser/id",
            "ws://192.0.2.1:4173/devtools/browser/id",
            "ws://user:pass@127.0.0.1:4173/devtools/browser/id",
            "http://127.0.0.1:4173/devtools/browser/id",
        ):
            with self.subTest(websocket=websocket), self.assertRaises(RuntimeError):
                validate_websocket_url(websocket, 4173)
        source = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        self.assertIn(
            "browser_websocket_url(args.cdp_port, deadline), args.cdp_port", source
        )
        self.assertIn(
            "websocket_url(args.cdp_port, deadline, target_id), args.cdp_port", source
        )

    def test_wasm_logger_is_initialized_before_eframe_runner(self) -> None:
        source = (GUI_ROOT / "src" / "lib.rs").read_text(encoding="utf-8")
        wasm_start = source.index("pub fn start()")
        logger = source.index("eframe::WebLogger::init", wasm_start)
        runner = source.index("eframe::WebRunner::new", logger)
        self.assertLess(logger, runner)
        self.assertIn(
            "let _ = eframe::WebLogger::init", source[logger - 20 : logger + 80]
        )

    def test_renderer_identity_comes_from_each_application_context(self) -> None:
        native = renderer_identity_from_native_logs(
            "DEBUG egui_glow::painter:\n"
            "opengl version: 4.6 Mesa 24.0\n"
            "opengl renderer: llvmpipe (LLVM 18.1.8, 256 bits)\n"
            "opengl vendor: Mesa\n"
        )
        self.assertEqual(native["backend"], "native-glow")
        self.assertEqual(native["source"], "egui_glow::Painter::new")
        self.assertEqual(native["renderer"], "llvmpipe (LLVM 18.1.8, 256 bits)")
        with self.assertRaises(ValueError):
            renderer_identity_from_native_logs("opengl renderer: unknown")

        browser = renderer_identity_from_browser_state(
            {
                "renderer": "ANGLE (SwiftShaderDevice)",
                "vendor": "Google Inc.",
                "version": "WebGL 2.0",
                "renderer_source": "WEBGL_debug_renderer_info",
            }
        )
        self.assertEqual(browser["backend"], "wasm-webgl2")
        self.assertEqual(browser["renderer"], "ANGLE (SwiftShaderDevice)")
        self.assertEqual(
            renderer_identity_from_browser_log(
                '{"renderer":"ANGLE (SwiftShaderDevice)",'
                '"vendor":"Google Inc.","version":"WebGL 2.0",'
                '"renderer_source":"WEBGL_debug_renderer_info"}'
            ),
            browser,
        )

        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        cdp = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        self.assertIn("renderer_identity_from_native_logs", harness)
        self.assertIn("native_renderer_identity", harness)
        self.assertIn("wasm_renderer_identity", harness)
        self.assertIn("canvas.getContext('webgl2')", cdp)
        self.assertIn("gl.getParameter(rendererParameter)", cdp)
        self.assertIn("gl.getParameter(vendorParameter)", cdp)
        self.assertIn("gl.getParameter(gl.VERSION)", cdp)
        self.assertNotIn("glxinfo", harness)

    def test_browser_rejects_invalid_routes_without_history_fallback(self) -> None:
        source = (GUI_ROOT / "src" / "lib.rs").read_text(encoding="utf-8")
        start = source.index("let selection = match selection::Selection::from_map")
        end = source.index("let view_slug", start)
        selection = source[start:end]
        self.assertIn("web_sys::console::error_1", selection)
        self.assertIn("data-atune-selection-error", selection)
        self.assertIn("return;", selection)
        self.assertNotIn("selection::Selection::default()", selection)

    def test_cleanup_uses_validated_launch_process_groups(self) -> None:
        source = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        cleanup_start = source.index("terminate_owned() {")
        cleanup_end = source.index("bounded_remove() {")
        cleanup = source[cleanup_start:cleanup_end]
        self.assertIn('local stored_pgid="$2"', cleanup)
        self.assertIn('kill -TERM -- "-$stored_pgid"', cleanup)
        self.assertIn('process_group_running "$stored_pgid"', cleanup)
        self.assertIn("process group still lives after bounded termination", cleanup)
        self.assertIn("leader exited while its process group still lives", cleanup)
        self.assertIn("refusing an unproven PGID", cleanup)
        self.assertNotIn('\n    pgid=$(ps -o pgid= -p "$pid"', cleanup)
        for process in ("xvfb", "native", "trunk", "chrome"):
            self.assertIn(f'{process}_pgid="$owned_pgid"', source)
            self.assertIn(f'{process}_start="$owned_start"', source)
        self.assertIn("process_start_identity", source)
        self.assertIn("assert_owned_process", source)

    def test_xvfb_proves_server_ownership_before_native_capture(self) -> None:
        source = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        verify_start = source.index("verify_xvfb_ready() {")
        verify_end = source.index("terminate_owned() {", verify_start)
        verify = source[verify_start:verify_end]
        self.assertIn("verify_xvfb_ready()", source)
        self.assertIn("xdpyinfo -display", source)
        self.assertIn("Xvfb reported a startup error", source)
        self.assertIn("fatal_startup_error", verify)
        self.assertNotIn("server already running", verify)
        self.assertIn("^[[:space:]]*dimensions:[[:space:]]*1280x800 pixels", verify)
        self.assertIn("local deadline=$(( $(date +%s) + 10 ))", source)
        self.assertIn("timeout --preserve-status --kill-after=1s 2s", source)
        self.assertLess(
            source.index("verify_xvfb_ready"), source.index("native_target_dir=")
        )
        self.assertLess(
            source.index("xdpyinfo -display"), source.index("native_target_dir=")
        )
        probe_call = source.index('verify_xvfb_ready "$xvfb_display"')
        self.assertLess(probe_call, source.index('export DISPLAY=":$xvfb_display"'))
        self.assertLess(probe_call, source.index("native_target_dir="))
        self.assertGreaterEqual(source.count('verify_xvfb_ready "$xvfb_display"'), 2)

    def test_xvfb_retries_only_transient_displayfd_collisions(self) -> None:
        source = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        launch_start = source.index("launch_xvfb() {")
        launch_end = source.index("bounded_remove() {", launch_start)
        launch = source[launch_start:launch_end]

        self.assertIn("local max_attempts=5", launch)
        self.assertIn(
            'xvfb_stdout="$native_dir/xvfb-attempt-$attempt.displayfd"', launch
        )
        self.assertIn(
            'xvfb_stderr="$native_dir/xvfb-attempt-$attempt.diagnostic"', launch
        )
        self.assertIn('verify_xvfb_ready "$xvfb_display"; then', launch)
        self.assertIn('if ! rg -q -i "$xvfb_collision" "$xvfb_stderr"; then', launch)
        self.assertIn(
            'terminate_owned "$xvfb_pid" "$xvfb_pgid" "$xvfb_start" Xvfb 5',
            launch,
        )
        self.assertIn("Xvfb displayfd collision", launch)
        self.assertIn("exhausted %s displayfd attempts", launch)
        self.assertIn("allocator_diagnostics", source)
        self.assertIn("allocator_diagnostics_sha256", source)
        self.assertIn('launch_xvfb || fail "Xvfb allocation failed"', source)

    def test_attempt_reservation_is_sequential_and_atomic(self) -> None:
        source = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        self.assertIn("for slot in 1 2 3", source)
        self.assertIn('slot_dir="$visual_head_dir/iteration-$slot"', source)
        self.assertIn("candidate_slot", source)
        self.assertIn("manifest.json", source)
        self.assertIn("manifest_is_complete", source)
        self.assertIn("json.load(source)", source)
        self.assertIn("validate_manifest_metadata", source)
        self.assertIn('mkdir "$evidence_dir"', source)
        self.assertNotIn('mkdir -p "$native_dir" "$wasm_dir"', source)
        self.assertIn("attempt slots are strictly sequential", source)

    def test_prior_manifest_requires_exact_terminal_metadata(self) -> None:
        expected_head = "a" * 40
        for status in ("failed", "passed"):
            validate_manifest_metadata(
                {"head": expected_head, "iteration": 2, "status": status},
                expected_head,
                2,
            )

        hostile_json = (
            "",
            "{}",
            json.dumps({"head": expected_head}),
            json.dumps({"head": "b" * 40, "iteration": 2, "status": "failed"}),
            json.dumps({"head": expected_head, "iteration": 1, "status": "failed"}),
            json.dumps({"head": expected_head, "iteration": "2", "status": "failed"}),
            json.dumps({"head": expected_head, "iteration": 2, "status": "running"}),
            json.dumps({"head": expected_head, "iteration": 2, "status": []}),
        )
        for raw in hostile_json:
            with self.subTest(raw=raw), self.assertRaises(
                (ValueError, json.JSONDecodeError)
            ):
                validate_manifest_metadata(json.loads(raw), expected_head, 2)

    def test_manifest_publication_is_atomic_and_durable(self) -> None:
        manifest = {"status": "failed", "head": "a" * 40, "iteration": 1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            with patch("cdp_capture.os.replace", wraps=os.replace) as replace, patch(
                "cdp_capture.os.fsync", wraps=os.fsync
            ) as fsync:
                publish_json_manifest(path, manifest)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), manifest)
            replace.assert_called_once()
            self.assertEqual(replace.call_args.args[1], path)
            self.assertEqual(Path(replace.call_args.args[0]).parent, path.parent)
            self.assertGreaterEqual(fsync.call_count, 2)
            self.assertEqual(tuple(path.parent.glob(".manifest.json.*.tmp")), ())

    def test_readiness_requires_contentful_compositor_screenshot(self) -> None:
        source = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        self.assertIn("Page.captureScreenshot", source)
        self.assertIn("inspect_png", source)
        self.assertIn("contentful compositor screenshot", source)
        self.assertIn('"fromSurface": True', source)
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        self.assertIn("contentful_color_count(strict_color_count)", harness)

    def test_manifest_redecodes_pngs_with_strict_decoder(self) -> None:
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        self.assertIn("from cdp_capture import", harness)
        self.assertIn("inspect_png(png_path.read_bytes())", harness)
        self.assertIn("strict_color_count", harness)
        self.assertIn("strict_dimensions", harness)
        self.assertIn("reported_color_count != strict_color_count", harness)
        self.assertNotIn("def png_dimensions", harness)

    def test_manifest_rejects_duplicate_routes_and_png_paths(self) -> None:
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        self.assertIn("seen_routes", harness)
        self.assertIn("seen_png_paths", harness)
        self.assertIn("duplicate capture route", harness)
        self.assertIn("duplicate PNG path", harness)

    def test_manifest_requires_canonical_png_path_for_each_route(self) -> None:
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        cdp = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        self.assertIn("validate_capture_png_path", harness)
        self.assertIn(
            'expected = (root / backend / f"{slug}.png").resolve(strict=False)',
            cdp,
        )
        self.assertIn("actual != expected", cdp)
        self.assertIn("PNG path does not match route", cdp)
        self.assertIn('backend not in {"native", "wasm"}', cdp)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "iteration-1"
            expected = root / "native" / "history.png"
            swapped = root / "native" / "pareto.png"
            self.assertEqual(
                validate_capture_png_path(root, "native", "history", expected),
                expected.resolve(strict=False),
            )
            with self.assertRaises(ValueError):
                validate_capture_png_path(root, "native", "history", swapped)

    def test_manifest_publication_has_no_direct_partial_write(self) -> None:
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        source = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        self.assertEqual(
            harness.count("publish_json_manifest(Path(manifest_path), manifest)"), 2
        )
        self.assertNotIn("Path(manifest_path).write_text", harness)
        self.assertIn('temporary.open("xb")', source)
        self.assertIn("os.fsync(output.fileno())", source)
        self.assertIn("os.replace(temporary, path)", source)
        self.assertIn('getattr(os, "O_DIRECTORY", 0)', source)
        self.assertIn("temporary.unlink()", source)

    def test_png_decoder_requires_a_complete_zlib_stream(self) -> None:
        source = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        self.assertIn("zlib.decompressobj()", source)
        self.assertIn("decompressor.eof", source)
        self.assertIn("decompressor.unused_data", source)
        self.assertIn("decompressor.unconsumed_tail", source)

    def test_readiness_includes_requested_trial_and_parameter(self) -> None:
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        cdp = (SCRIPT_DIR / "cdp_capture.py").read_text(encoding="utf-8")
        gui = (GUI_ROOT / "src" / "lib.rs").read_text(encoding="utf-8")
        self.assertIn("--trial", harness)
        self.assertIn("--param", harness)
        self.assertIn("data-atune-trial", harness)
        self.assertIn("data-atune-param", harness)
        self.assertIn("args.trial", cdp)
        self.assertIn("args.param", cdp)
        self.assertIn("trial={}", gui)
        self.assertIn("param={}", gui)

    def test_browser_selects_full_swiftshader_driver_without_disabling_sandboxes(
        self,
    ) -> None:
        harness = (SCRIPT_DIR / "visual_evidence.sh").read_text(encoding="utf-8")
        self.assertIn("--use-gl=angle", harness)
        self.assertIn("--use-angle=swiftshader", harness)
        self.assertNotIn("--use-angle=swiftshader-webgl", harness)
        self.assertIn("--enable-unsafe-swiftshader", harness)
        self.assertNotIn("--no-sandbox", harness)
        self.assertNotIn("--disable-gpu-sandbox", harness)

    def test_readme_requires_new_head_after_three_consumed_attempts(self) -> None:
        readme = (GUI_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("new committed HEAD", readme)
        self.assertIn("all three\nattempt slots", readme)
        self.assertIn("strict decoder", readme)
        self.assertIn("visible RGB", readme)
        self.assertIn("strictly sequential", readme)
        self.assertIn("atomic `mkdir`", readme)

    def test_scan_rejects_automatic_webgl_fallback_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "wasm" / "history.chrome.stderr"
            log.parent.mkdir()
            log.write_text(
                "ERROR:gpu/command_buffer Automatic fallback to software WebGL has been deprecated\n"
                "panic: should fail\n",
                encoding="utf-8",
            )
            scan = scan_evidence(root)
            self.assertFalse(scan["stderr_clean"])
            self.assertEqual(len(scan["log_scans"][0]["matches"]), 2)
            self.assertEqual(len(scan["render_errors"]), 2)

    def test_console_error_count_is_read_from_dom(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dom = root / "wasm" / "history.dom.html"
            dom.parent.mkdir()
            dom.write_text(
                '<pre id="atune-console-errors" data-count="1">boom</pre>',
                encoding="utf-8",
            )
            errors = scan_evidence(root)["console_errors"]
            self.assertEqual(
                errors, [{"path": "wasm/history.dom.html", "count": 1, "text": "boom"}]
            )


if __name__ == "__main__":
    unittest.main()
