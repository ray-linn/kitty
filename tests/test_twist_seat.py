"""Vectors for twist's attention-policy seat check (patch 0001).

These run *against the twist checkout*, not against the generator: the check
lives in `deploy_policy/dense_llm/client/dense_model_source.h` and only exists
once patch 0001 is merged there. Three states, no fourth:

  * twist checkout missing / no verify_policy_seat -> SKIP (patch not merged)
  * no nvcc / CUDA headers                        -> SKIP (cannot compile)
  * both present                                  -> the vectors must pass

A skip is not a pass: run `pytest -q` and look, don't read the summary line.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
TWIST = Path(os.environ.get("PKGEN_TWIST_ROOT", HERE.parent / "twist"))
SRC = Path(__file__).resolve().parent / "cpp" / "policy_seat.cpp"


def _nvcc() -> Path | None:
    cand = os.environ.get("PKGEN_NVCC")
    if cand and Path(cand).exists():
        return Path(cand)
    w = shutil.which("nvcc")
    if w:
        return Path(w)
    for pat in ("~/.local/cuda_nvcc/*/bin/nvcc", "/usr/local/cuda*/bin/nvcc"):
        hits = sorted(glob.glob(os.path.expanduser(pat)))
        if hits:
            return Path(hits[-1])
    return None


def _cuda_dirs(nvcc: Path) -> tuple[list[Path], list[Path]]:
    root = nvcc.resolve().parents[1]
    inc = [root / "include"]
    lib = [root / "lib64", root / "lib"]
    # pip wheels put headers and libs under site-packages/nvidia/*; the CUDA
    # toolkit root above only carries nvcc on this box.
    for pat in ("~/.local/lib/python*/site-packages/nvidia",
                "/usr/lib/python*/site-packages/nvidia",
                "/usr/local/lib/python*/site-packages/nvidia"):
        for base in sorted(glob.glob(os.path.expanduser(pat))):
            for sub in ("cuda_runtime", "cuda_cccl", "cuda_nvcc"):
                if Path(base, sub, "include").is_dir():
                    inc.append(Path(base, sub, "include"))
                if Path(base, sub, "lib").is_dir():
                    lib.append(Path(base, sub, "lib"))
    return inc, lib


def test_policy_seat_vectors():
    if not (TWIST / "deploy_policy/dense_llm/client/dense_model_source.h").exists():
        pytest.skip(f"no twist checkout at {TWIST} (set PKGEN_TWIST_ROOT)")
    if "verify_policy_seat" not in (
        TWIST / "deploy_policy/dense_llm/client/dense_model_source.h"
    ).read_text(encoding="utf-8"):
        pytest.skip("twist checkout does not carry patch 0001 (verify_policy_seat)")

    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available on this host")
    inc, lib = _cuda_dirs(nvcc)
    inc = [p for p in inc if p.is_dir()]
    lib = [p for p in lib if p.is_dir()]
    if not inc:
        pytest.skip("CUDA headers not available on this host")

    # The tree under test may declare an op the public registry has not got yet
    # (gpt_neox's gelu at the time of writing). That is a gap in the tree, not in
    # the vectors; supply the missing enumerator so the TU can compile at all.
    registry = (TWIST / "sdk/include/kruntime/krt_op_registry.h").read_text(encoding="utf-8")
    extra: list[str] = []
    if not re.search(r"\bKRT_OP_GELU_UNARY\b\s*=", registry):
        extra.append("-DKRT_OP_GELU_UNARY=43")

    exe = Path(os.environ.get("TMPDIR", "/tmp")) / "pkgen_policy_seat"
    cmd = [str(nvcc), "-std=c++20", "-arch=sm_80", *extra,
           f"-I{TWIST}/sdk/include", f"-I{TWIST}/deploy_policy/dense_llm",
           f"-I{TWIST}/deploy_policy/dense_llm/client", f"-I{TWIST}/kernel",
           f"-I{TWIST}",
           *[f"-I{p}" for p in inc], *[f"-L{p}" for p in lib],
           "-o", str(exe), str(SRC)]
    build = subprocess.run(cmd, capture_output=True, text=True)
    assert build.returncode == 0, build.stderr[-2000:]

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in lib) + ":" + env.get("LD_LIBRARY_PATH", "")
    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("ok   ") == 5, run.stdout
    assert "FAIL" not in run.stdout
