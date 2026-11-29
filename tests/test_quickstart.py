"""examples/agent_quickstart.py runs correctly in < 30s."""
import subprocess
import sys
import time


def test_quickstart_runs():
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "examples/agent_quickstart.py"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(__import__("pathlib").Path(__file__).parent.parent),
    )
    elapsed = time.perf_counter() - t0
    assert result.returncode == 0, f"Quickstart failed:\n{result.stderr}"
    assert "PimFit" in result.stdout
    assert elapsed < 30, f"Quickstart took {elapsed:.1f}s (> 30s limit)"
