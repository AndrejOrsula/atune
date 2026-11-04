"""Unit tests for `browser_check.py` helpers that need no browser or site."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "browser_check", HERE / "browser_check.py"
)
browser_check = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(browser_check)


class LaunchChromeEnvironment(unittest.TestCase):
    """Headless Chrome must not see the caller's display.

    An inherited display can prevent SwiftShader's ANGLE from initializing
    WebGL2, so the browser process must not inherit either display variable.
    """

    def test_the_display_variables_are_dropped_and_the_rest_kept(self) -> None:
        caller = {
            "DISPLAY": "localhost:10.0",
            "WAYLAND_DISPLAY": "wayland-0",
            "ATUNE_KEEP_ME": "1",
        }
        with (
            mock.patch.dict(os.environ, caller),
            mock.patch.object(browser_check.subprocess, "Popen") as popen,
        ):
            browser_check.launch_chrome("chrome", 9222, Path("/nonexistent"))
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("DISPLAY", env)
        self.assertNotIn("WAYLAND_DISPLAY", env)
        self.assertEqual(env["ATUNE_KEEP_ME"], "1")


if __name__ == "__main__":
    unittest.main()
