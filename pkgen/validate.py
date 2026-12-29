"""Host-side gates for a generated Private Op Package.

Everything here checks generated artifacts against EXTERNAL facts:
  * g++ -fsyntax-only on the generated ops / policy headers (the static_assert
    baseline really compiles against twist's own kruntime headers);
  * twist's real kernel/fiber/graph_loader.cpp accepting the emitted graphs
    with the generated closure, and refusing them with the public-only closure.
"""
from __future__ import annotations

import glob
import os
import shutil
import site
import subprocess
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from .emit import stage_validation_headers
from .spec import pascal
from .twist import TwistProfile

TESTS_DIR = Path(__file__).resolve().parents[1] / "tests"


@dataclass
class CmdResult:
    rc: int
    out: str
    err: str

    @property
    def ok(self) -> bool:
        return self.rc == 0


def _run(cmd: list[str], cwd: Path | None = None) -> CmdResult:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    return CmdResult(p.returncode, p.stdout, p.stderr)


def find_nvcc() -> Path | None:
    """Locate an nvcc: $PKGEN_NVCC, PATH, /usr/local/cuda*, user-local fallback."""
    env = os.environ.get("PKGEN_NVCC")
    if env and Path(env).exists():
        return Path(env)
    w = shutil.which("nvcc")
    if w:
        return Path(w)
    for pat in ("~/.local/cuda_nvcc/*/bin/nvcc", "/usr/local/cuda*/bin/nvcc"):
        hits = sorted(glob.glob(os.path.expanduser(pat)))
        if hits:
            return Path(hits[-1])
    return None


def cuda_includes(nvcc: Path) -> list[Path]:
    """Header roots needed to compile a .cu without a system CUDA install:
    nvcc's own include + cuda_runtime/cuda_cccl headers (pip wheels or system)."""
    cand: list[Path] = []
    if os.environ.get("PKGEN_CUDA_INCLUDE"):
        cand += [Path(x) for x in os.environ["PKGEN_CUDA_INCLUDE"].split(os.pathsep) if x]
    root = nvcc.resolve().parents[1]           # <cuda>/bin/nvcc -> <cuda>
    cand.append(root / "include")
    cand.append(Path("/usr/local/cuda/include"))
    for base in filter(None, {sysconfig.get_paths().get("purelib"),
                              sysconfig.get_paths().get("platlib"),
                              site.getusersitepackages()}):
        cand.append(Path(base) / "nvidia/cuda_runtime/include")
        cand.append(Path(base) / "nvidia/cuda_cccl/include")
    inc: list[Path] = []
    seen: set[str] = set()
    for c in cand:
        if c.exists() and str(c) not in seen:
            inc.append(c)
            seen.add(str(c))
    has_rt = any((c / "cuda_runtime.h").exists() for c in inc)
    has_target = any((c / "nv/target").exists() for c in inc)
    return inc if (has_rt and has_target) else []


class Validator:
    def __init__(self, profile: TwistProfile, out_root: str | Path,
                 workdir: str | Path, deployment: str = "dense_llm"):
        self.profile = profile
        self.deployment = deployment
        self.out_root = Path(out_root).resolve()
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        stage_validation_headers(self.out_root, profile)

    # includes shared by every compile
    def _incs(self, extra: list[str] | None = None) -> list[str]:
        inc = [f"-I{self.profile.root / 'sdk/include'}",
               f"-I{self.out_root}"]
        for e in extra or []:
            inc.append(f"-I{e}")
        return inc

    def check_ops_header(self, variant: str) -> CmdResult:
        vp = pascal(variant)
        hdr = self.out_root / self.deployment / "families" / variant / f"{variant}_ops.h"
        return _run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(hdr),
                     *self._incs()])

    def check_header(self, header: Path, provisional: Path | None = None) -> CmdResult:
        """Syntax-check an arbitrary generated header (any layout).

        The 2026-12 layout puts contracts under deploy_policy/<deployment>/, not
        under out_root/<deployment>/ -- so this takes a path instead of guessing
        one, and `provisional` carries the not-yet-merged registry names."""
        cmd = ["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(header)]
        if provisional is not None:
            cmd += ["-include", str(provisional)]
        return _run(cmd + self._incs())

    def check_policy_closure(self, header: Path, provisional: Path) -> CmdResult:
        """Syntax-check a NEW policy root's closure before its registry patch is
        merged: `provisional` supplies the not-yet-existing KRT_OP_* / KRT_DEP_*
        names, so a typo in the generated header still fails here."""
        return _run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(header),
                     "-include", str(provisional),
                     *self._incs()])

    def check_policy_header(self, variant: str) -> CmdResult:
        hdr = self.out_root / self.deployment / "families" / variant / f"{variant}_policy.h"
        return _run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(hdr),
                     *self._incs()])

    def check_ops_header_expect_fail(self, variant: str, ops_header_text: str) -> CmdResult:
        """Negative: a header violating the baseline must FAIL to compile."""
        # the mutated copy lives next to the real header so its relative
        # include of ../../contracts/supported_ops.h still resolves
        tmp = self.out_root / self.deployment / "families" / variant / "_neg_ops.h"
        tmp.write_text(ops_header_text, encoding="utf-8")
        try:
            return _run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(tmp),
                         *self._incs()])
        finally:
            tmp.unlink(missing_ok=True)

    def build_gate(self, variant: str) -> tuple[Path | None, CmdResult]:
        vp = pascal(variant)
        exe = self.workdir / f"gate_{variant}"
        twist = self.profile.root
        cmd = ["g++", "-std=c++17", "-O1", "-o", str(exe),
               str(TESTS_DIR / "cpp" / "graph_gate.cpp"),
               str(twist / "kernel/fiber/graph_loader.cpp"),
               # deploy_policy/dense_llm carries families/callgraph_params.h: the
               # param vocabulary a graph with declared facts must be parsed against.
               *self._incs([twist / "kernel", twist / "kernel/kruntime",
                            twist / "deploy_policy/dense_llm"]),
               f'-DGATE_OPS_HEADER="{self.deployment}/families/{variant}/{variant}_ops.h"',
               f"-DGATE_NS={variant}", f"-DGATE_OPS=k{vp}Ops",
               f"-DGATE_COUNT=k{vp}OpCount"]
        r = _run(cmd)
        return (exe if r.ok else None), r

    def run_gate(self, exe: Path, mode: str, graph: Path) -> CmdResult:
        return _run([str(exe), mode, str(graph)])

    # ── CUDA gates (compile only; no GPU / no execution) ──────────────────
    def _cuda_env(self) -> tuple[Path, list[Path]] | None:
        nvcc = find_nvcc()
        if nvcc is None:
            return None
        inc = cuda_includes(nvcc)
        return (nvcc, inc) if inc else None

    def check_cuda_kernel(self, variant: str, op_name: str,
                          arch: str = "sm_80") -> CmdResult | None:
        """nvcc -c the generated private kernel into out/_gate/<variant>_<op>.o."""
        env = self._cuda_env()
        if env is None:
            return None
        nvcc, inc = env
        sub = self.out_root / "dense_llm" / "families" / variant
        obj = self.workdir / f"{variant}_{op_name}.o"
        cmd = [str(nvcc), "-std=c++17", "-O2", f"-arch={arch}", "-c",
               str(sub / f"{op_name}.cu"), "-o", str(obj),
               f"-I{sub}", f"-I{self.profile.root / 'sdk/include'}"]
        cmd += [f"-I{i}" for i in inc]
        return _run(cmd)

    def check_commands_tu(self, variant: str) -> CmdResult | None:
        """Host-compile the generated A-side handler TU (twist is C++20)."""
        env = self._cuda_env()
        if env is None:
            return None
        _, inc = env
        root = self.profile.root
        src = self.out_root / "dense_llm" / "families" / variant / f"{variant}_commands.cpp"
        cmd = ["g++", "-std=c++20", "-fsyntax-only", str(src),
               f"-I{root / 'deploy_policy/dense_llm'}",
               f"-I{self.out_root / 'dense_llm'}",
               f"-I{root / 'sdk/include'}",
               f"-I{root / 'kernel'}",
               f"-I{root / 'kernel/fiber'}",
               f"-I{self.out_root / "dense_llm/families" / variant}"]
        cmd += [f"-I{i}" for i in inc]
        return _run(cmd)