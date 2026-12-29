"""The op-number ledger, and the ViT deployment it exists to make safe.

Unit layer: minting is global, so a family minted by one deployment must be
reused by the next instead of getting a second number.
Intent layer: the ViT pack partitions the real inventory, reuses LayerNorm and
GeluUnary by name, and does NOT reach for `AttentionCore` -- the one public op
whose negative vector (no cache, bidirectional, no causal mask) ViT fails.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pkgen.family_plan import check_partition, load_plan
from pkgen.op_ledger import OpLedger
from pkgen.twist import TwistProfile
from pkgen.twist_layout import emit_twist_layout, family_dir_name, resolve_ops

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
LEDGER = ROOT / "deployments" / "op_ledger.yaml"
VIT_PLAN = ROOT / "deployments" / "vit.yaml"
VIT_REPORT = ROOT / "out" / "vit_discovery_report.json"

needs_twist = pytest.mark.skipif(not (TWIST / "sdk/include/kruntime/krt_op_registry.h").exists(),
                                 reason="twist checkout not present")


def write_plan(path: Path, name: str, new_public: dict[str, str]) -> Path:
    body = [f"deployment: {name}", f"deployment_symbol: KRT_DEP_{name.upper()}",
            "deployment_id: 9", "family_number_base: 64", "arch: Probe", "buckets:",
            "  reuse: {}", "  new_public:"]
    body += [f"    {t}: {f}" for t, f in new_public.items()]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return path


@needs_twist
def test_ledger_reuses_a_family_minted_by_another_deployment(tmp_path):
    """Two plans minting 'the next free number' from the same base collide: Add
    would be 64 twice while a second family takes 65 in one plan and 64 in the
    other. The ledger makes minting global."""
    profile = TwistProfile.load(TWIST)
    ledger = OpLedger.load(tmp_path / "ledger.yaml", base=64)

    a = load_plan(write_plan(tmp_path / "a.yaml", "alpha",
                             {"aten.add.Tensor": "Add", "aten.clamp.default": "Clamp"}))
    ops_a, _ = resolve_ops(a, profile, ledger)
    assert {o.family: o.number for o in ops_a} == {"Add": 64, "Clamp": 65}

    b = load_plan(write_plan(tmp_path / "b.yaml", "beta",
                             {"aten.add.Tensor": "Add", "aten.cat.default": "Concat"}))
    ops_b, _ = resolve_ops(b, profile, ledger)
    numbers_b = {o.family: (o.number, o.source) for o in ops_b}
    assert numbers_b["Add"] == (64, "ledger")
    assert numbers_b["Concat"] == (66, "minted")

    by_family: dict[str, set[int]] = {}
    by_number: dict[int, set[str]] = {}
    for o in ops_a + ops_b:
        by_family.setdefault(o.family, set()).add(o.number)
        by_number.setdefault(o.number, set()).add(o.family)
    assert all(len(v) == 1 for v in by_family.values()), f"one family, two numbers: {by_family}"
    assert all(len(v) == 1 for v in by_number.values()), f"two families, one number: {by_number}"


@needs_twist
def test_ledger_persists_through_reload(tmp_path):
    ledger = OpLedger.load(tmp_path / "ledger.yaml", base=64)
    ledger.mint("Tanh", "KRT_OP_TANH", "alpha")
    ledger.save()
    again = OpLedger.load(tmp_path / "ledger.yaml", base=64)
    assert again.next_number == 65
    hit = again.lookup("Tanh")
    assert hit is not None and hit.number == 64 and hit.minted_by == "alpha"


@needs_twist
@pytest.mark.skipif(not VIT_REPORT.exists(), reason="vit discovery report absent")
def test_vit_pack_follows_the_rule(tmp_path):
    profile = TwistProfile.load(TWIST)
    plan = load_plan(VIT_PLAN)
    inventory = json.loads(VIT_REPORT.read_text(encoding="utf-8"))["targets"]
    assert len(inventory) == 18, "inventory drifted; re-classify before regenerating"
    assert check_partition(plan, inventory) == []

    ledger_path = tmp_path / "op_ledger.yaml"
    shutil.copy(LEDGER, ledger_path)
    ledger = OpLedger.load(ledger_path, base=plan.family_number_base)
    out = tmp_path / "vit"
    emit_twist_layout(plan, profile, out, inventory, ledger)
    ledger.save()

    dep = out / "deploy_policy" / "vit"
    fam = family_dir_name(plan)
    assert fam == "vit"
    contract = (dep / "contracts" / "supported_ops.h").read_text(encoding="utf-8")

    # by-name reuse of the two existing public families
    ops, _ = resolve_ops(plan, profile, OpLedger.load(ledger_path))
    by_family = {o.family: (o.registry, o.number) for o in ops}
    assert by_family["LayerNorm"] == ("KRT_OP_LAYERNORM", 25)
    assert by_family["GeluUnary"] == ("KRT_OP_GELU_UNARY", 43)
    assert by_family["Sdpa"][1] >= 93          # minted after protein_fold's range
    assert by_family["Add"][1] == 64           # ledger, not a second 64/65

    # the decision this deployment turns on: cached attention is not reused
    assert "Sdpa" in contract
    assert "AttentionCore" not in contract

    if shutil.which("g++") is None:
        pytest.skip("no g++")
    for header in (dep / "contracts" / "supported_ops.h",
                   dep / "families" / fam / f"{fam}_ops.h",
                   dep / "families" / fam / f"{fam}_policy.h"):
        r = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++",
                            str(header), "-include",
                            str(out / "patches" / "pkgen_provisional_ids.h"),
                            f"-I{TWIST / 'sdk/include'}"], capture_output=True, text=True)
        assert r.returncode == 0, f"{header.name}: {r.stderr[-800:]}"
