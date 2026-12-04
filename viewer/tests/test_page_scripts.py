"""Runs the page scripts' own tests (tests/js) in Node, when Node is installed."""

import shutil
import subprocess
from pathlib import Path

import pytest

JS_TESTS = Path(__file__).parent / "js"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_page_script_tests_pass():
    files = sorted(str(p) for p in JS_TESTS.glob("*.test.cjs"))
    assert files, "no page script tests found"
    done = subprocess.run(["node", "--test", *files], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
