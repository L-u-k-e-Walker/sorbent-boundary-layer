import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bottleneck_cli_runs():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "bottleneck.py"), "--Ls", "100e-6",
                          "--Ps", "2.5e-6", "--alpha", "1"], capture_output=True, text=True, check=True)
    assert "verdict" in out.stdout
    assert "BOUNDARY LAYER" in out.stdout
