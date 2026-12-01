"""The workstation scripts parse, and the fan controller runs in its fake mode."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent.parent / "scripts"


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("name", ["tp-run.sh", "tp-bench.sh"])
def test_shell_scripts_parse(name):
    subprocess.run(["bash", "-n", str(HERE / name)], check=True)


def test_fan_controller_dry_run(tmp_path):
    out = subprocess.run([sys.executable, str(HERE / "tp-fans.py"), "--fake", "--dry-run", "--duration", "2",
                          "--interval", "0.5", "--status-every", "1"],
                         env={"TP_FANS_STATE": str(tmp_path / "state.json"), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert "blowers" in out.stdout and "back to automatic" in out.stdout
