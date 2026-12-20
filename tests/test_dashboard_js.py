"""Run the dashboard's JavaScript unit tests (web/tests) with Node, when Node is installed."""

import shutil
import subprocess
from pathlib import Path

import pytest

WEB_TESTS = Path(__file__).resolve().parents[1] / "web" / "tests"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_dashboard_js_unit_tests():
    files = sorted(str(p) for p in WEB_TESTS.glob("*.test.mjs"))
    assert files, f"no JavaScript tests found in {WEB_TESTS}"
    result = subprocess.run(["node", "--test", *files], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
