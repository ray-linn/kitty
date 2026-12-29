"""The three model-owned deployments, judged from outside the generator.

Two judgments, both taken from facts the generator does not own:

  * **number agreement** -- the ledger's number for a family equals the number
    `sdk/include/kruntime/krt_op_registry.h` assigns. The registry is the issuer
    (append at tail, never reclaim, never shift); the ledger only records. If
    these two disagree, the plan carries one id and twist compiles another, and
    nothing complains until both sides meet in a linker error nobody expected.
  * **coexistence** -- all three packs compile in ONE translation unit. They used
    to be emitted into `twist::dense` each, so any two of them collided on
    `KrtOpId` / `kSupportedOps` with a redefinition. g++ exit code is the fact.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

from pkgen.op_ledger import base_from_registry, registry_tail

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
REGISTRY = TWIST / "sdk/include/kruntime/krt_op_registry.h"
LEDGER = ROOT / "deployments" / "op_ledger.yaml"
OUT = ROOT / "out"

needs_twist = pytest.mark.skipif(not REGISTRY.exists(), reason="twist checkout absent")

PACKS = {"protein_fold": "esmfold", "vit": "vit", "deepseek_mla": "mla"}


def registry_numbers() -> dict[str, int]:
    """KRT_OP_* -> number, read out of twist's enum."""
    text = REGISTRY.read_text(encoding="utf-8")
    body = text.split("KRT_OP_FIRST", 1)[1].split("};", 1)[0]
    value, out = 1, {}
    for line in body.splitlines():
        line = line.split("//", 1)[0].strip().rstrip(",")
        if not line:
            continue
        if "=" in line:
            name, _, rhs = line.partition("=")
            name, rhs = name.strip(), rhs.strip()
            if rhs.isdigit():
                value = int(rhs)
                if name.startswith("KRT_OP_"):
                    out[name] = value
                continue
        if line.startswith("KRT_OP_"):
            value += 1
            out[line] = value
    return out


def ledger() -> dict:
    return yaml.safe_load(LEDGER.read_text(encoding="utf-8"))["ops"]


@needs_twist
def test_ledger_numbers_are_the_registry_numbers():
    reg = registry_numbers()
    for symbol, rec in ledger().items():
        assert symbol in reg, f"{symbol}: minted in the ledger, absent from twist's registry"
        assert rec["number"] == reg[symbol], (
            f"{symbol}: ledger says {rec['number']}, twist assigns {reg[symbol]}")


@needs_twist
def test_ledger_base_is_the_registry_tail_plus_one():
    tail = registry_tail(REGISTRY)
    first = min(r["number"] for r in ledger().values())
    assert first == tail - (len(ledger()) - 1), (
        "the minted band must be the contiguous tail of twist's table: "
        f"tail={tail}, band starts {first}, entries {len(ledger())}")


@needs_twist
def test_band_has_no_holes():
    numbers = sorted(r["number"] for r in ledger().values())
    assert numbers == list(range(numbers[0], numbers[0] + len(numbers))), numbers


@needs_twist
def test_three_packs_compile_in_one_translation_unit(tmp_path):
    """The redefinition tripwire: including two packs must not break the build."""
    src = tmp_path / "coexist.cpp"
    lines = ["#include <kruntime/krt_op_registry.h>"]
    for dep, fam in PACKS.items():
        lines.append(f"#include <{dep}/contracts/supported_ops.h>")
        lines.append(f"#include <{dep}/families/{fam}/{fam}_ops.h>")
    lines.append("int main() { return 0; }")
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Each pack's <dep>/... resolves through its own deploy_policy root, so every
    # pack contributes one -I. That is the whole point: three roots, one TU.
    incs = ["-I", str(TWIST / "sdk/include")]
    for dep in PACKS:
        root = OUT / f"{dep}_twist" / "deploy_policy"
        if not root.exists():
            pytest.skip(f"{root} absent (bootstrap not run for {dep})")
        incs += ["-I", str(root)]
    r = subprocess.run(["g++", "-std=c++20", "-fsyntax-only", *incs, str(src)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@needs_twist
def test_packs_that_carry_the_same_symbol_carry_the_same_number():
    """Linear=2 is shared by all three; the shared ids must agree, not merely exist."""
    seen: dict[str, int] = {}
    for dep in PACKS:
        hdr = OUT / f"{dep}_twist" / "deploy_policy" / dep / "contracts/supported_ops.h"
        if not hdr.exists():
            pytest.skip(f"{hdr} absent (bootstrap not run for {dep})")
        for symbol in re.findall(r"krt_make_op_id_v2\((KRT_OP_[A-Z0-9_]+),", hdr.read_text(encoding="utf-8")):
            reg = registry_numbers().get(symbol)
            assert reg is not None, f"{dep}: {symbol} is not in twist's registry"
            assert symbol not in seen or seen[symbol] == reg, f"{symbol} means two numbers"
            seen[symbol] = reg
