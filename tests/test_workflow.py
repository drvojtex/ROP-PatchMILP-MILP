"""Check automation without submitting a job or contacting a remote service."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_workflow_permissions_and_coverage():
    workflow = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    tests = workflow["jobs"]["test"]
    assert "permissions" not in tests
    assert any("xml:coverage.xml" in step.get("run", "") for step in tests["steps"])
    upload = workflow["jobs"]["codecov"]
    assert upload["needs"] == "test"
    assert "!= 'pull_request'" in upload["if"]
    assert upload["permissions"] == {"contents": "read", "id-token": "write"}
    assert upload["steps"][-1]["with"]["use_oidc"] == "true"


@pytest.mark.parametrize("file", ["submit_slurm.sh", "slurm_job.sh", "run_stage.sh"])
def test_shell_syntax(file):
    subprocess.run(["bash", "-n", ROOT / "scripts" / file], check=True)


def test_slurm_dependencies_and_run_protection(tmp_path):
    fake = tmp_path / "sbatch"
    fake.write_text("""#!/bin/bash
echo "$*" >> "$OUT/commands"
wc -l < "$OUT/commands" | tr -d ' '
""")
    fake.chmod(0o700)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        OUT=str(tmp_path),
        ROP_PATCHMILP_MILP_RUNS=str(tmp_path / "runs"),
    )
    command = ["bash", "scripts/submit_slurm.sh", str(tmp_path)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    jobs = (tmp_path / "commands").read_text().splitlines()
    assert len(jobs) == 8
    assert all(f"--dependency=afterok:{i}" in job for i, job in enumerate(jobs[1:], 1))
    assert "--array=0-7%4" in jobs[3]
    assert all("--array=0-3%4" in jobs[i] for i in [1, 5])
    assert sum("--gres=gpu:1" in job for job in jobs) == 2
    assert subprocess.run(command, cwd=ROOT, env=env, capture_output=True).returncode != 0
    assert (tmp_path / "commands").read_text().splitlines() == jobs
