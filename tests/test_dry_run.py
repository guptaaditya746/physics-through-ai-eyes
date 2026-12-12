"""The CPU dry run of the whole cluster driver (cluster/dry_run.sh).

Always: both driver scripts parse. Opt-in (about 5-10 min, needs network to huggingface.co and the
four clones side by side): set DRY_RUN_VENV to a venv as described in cluster/dry_run.sh and every
stage must finish (exit 0) or be a documented skip (exit 75), and the summary, plot data, paired
comparisons and refinement JSON must exist. Nothing the dry run produces is a result.
"""
import os
import subprocess
from pathlib import Path

import pytest

CLUSTER = Path(__file__).parents[1] / "cluster"


@pytest.mark.parametrize("script", ["run_all.sh", "dry_run.sh"])
def test_driver_scripts_parse(script):
    subprocess.run(["bash", "-n", str(CLUSTER / script)], check=True)


@pytest.mark.skipif(not os.environ.get("DRY_RUN_VENV"), reason="opt-in: set DRY_RUN_VENV to run the full dry run")
def test_full_dry_run(tmp_path):
    env = dict(os.environ, DRY_VENV=os.environ["DRY_RUN_VENV"], DRY_ROOT=str(tmp_path / "root"),
               OUT=str(tmp_path / "root" / "results" / "test"))
    done = subprocess.run(["bash", str(CLUSTER / "dry_run.sh")], env=env, capture_output=True, text=True,
                          timeout=3600)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
