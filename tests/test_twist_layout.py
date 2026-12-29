"""Judgments for the twist 2026-12 layout emission.

Two layers, as agreed:
  * function level -- resolve_ops / check_contract_copy / the emitted text;
  * intent level   -- the generated pack is what twist would build: every family
                      directory carries the files twist's glob/registration
                      points read, and the headers compile against the real
                      twist headers (g++ exit code is the external fact).

The one thing deliberately NOT asserted as present: graph assets. A generator
that invents topology is worse than one that admits it has none, so the tests
assert the absence and the reason that goes with it.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pkgen.family_plan import load_plan
from pkgen.twist import TwistProfile
from pkgen.twist_layout import (check_contract_copy, emit_twist_layout, family_dir_name,
                                resolve_ops)

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
PLAN = ROOT / "deployments" / "protein_fold.yaml"
REPORT = ROOT / "out" / "esmfold_discovery_report.json"

needs_twist = pytest.mark.skipif(not (TWIST / "sdk/include/kruntime/krt_op_registry.h").exists(),
                                 reason="twist checkout not present")
needs_report = pytest.mark.skipif(not REPORT.exists(), reason="esmfold discovery report absent")


@pytest.fixture(scope="module")
def profile() -> TwistProfile:
    return TwistProfile.load(TWIST)


@pytest.fixture(scope="module")
def inventory() -> dict[str, int]:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return report.get("targets") or report["discovery"]["targets"]


@pytest.fixture(scope="module")
def plan():
    return load_plan(PLAN)


@pytest.fixture(scope="module")
def emitted(tmp_path_factory, plan, profile, inventory):
    out = tmp_path_factory.mktemp("pkgen_twist") / "protein_fold"
    emit_twist_layout(plan, profile, out, inventory)
    return out


@needs_twist
@needs_report
def test_family_directory_is_complete(emitted, plan):
    """Every member twist reads must exist; a family missing one is an unfinished
    directory, not a smaller family."""
    fam = family_dir_name(plan)
    d = emitted / "deploy_policy" / plan.deployment / "families" / fam
    for name in (f"{fam}_ops.h", f"{fam}_policy.h", f"{fam}_commands.cpp",
                 "CMakeLists.txt", "qualified.yaml", "registry.yaml",
                 "graphs/SEGMENTATION.md"):
        assert (d / name).exists(), f"missing {name}"


@needs_twist
@needs_report
def test_resolution_never_numbers_an_existing_family_twice(profile, plan):
    """LayerNorm is spelled KRT_OP_LAYERNORM in twist's registry. The plan says
    `LayerNorm`; if the resolver minted a second number the same op would live in
    two closures under two ids."""
    ops, _warn = resolve_ops(plan, profile)
    by_family = {r.family: r for r in ops}
    assert "LayerNorm" in by_family
    ln = by_family["LayerNorm"]
    assert ln.registry == "KRT_OP_LAYERNORM"
    assert ln.number == profile.families["KRT_OP_LAYERNORM"]
    assert ln.is_new is False

    numbers = [r.number for r in ops]
    assert len(numbers) == len(set(numbers)), "two families share one number"

    new = [r for r in ops if r.is_new]
    assert all(r.number >= plan.family_number_base for r in new)
    assert sorted(r.number for r in new) == list(range(plan.family_number_base,
                                                      plan.family_number_base + len(new)))


@needs_twist
@needs_report
def test_contracts_and_closure_agree(emitted, plan, profile):
    dep = emitted / "deploy_policy" / plan.deployment
    contracts = (dep / "contracts" / "supported_ops.h").read_text(encoding="utf-8")
    ops, _ = resolve_ops(plan, profile)
    reuse = sorted(set(plan.reuse.values()))
    total = len(reuse) + len(ops)

    assert contracts.count("krt_make_op_id_v2(") == len(ops)
    assert f"kSupportedOps[{total - 1}]" not in contracts  # the array is emitted whole
    body = contracts.split("kSupportedOps[] = {", 1)[1].split("};", 1)[0]
    assert body.count("static_cast<KrtOpId64>") == total

    fam = family_dir_name(plan)
    ops_h = (dep / "families" / fam / f"{fam}_ops.h").read_text(encoding="utf-8")
    assert f"k{''.join(p.capitalize() for p in fam.split('_'))}OpCount == {total}" in ops_h


@needs_twist
@needs_report
def test_no_graph_is_invented(emitted, plan):
    """The family claims zero graphs and carries a segmentation note instead.
    A generator that fabricates topology would pass every syntactic gate and
    still be wrong the first time it is loaded."""
    fam = family_dir_name(plan)
    d = emitted / "deploy_policy" / plan.deployment / "families" / fam
    assert not list((d / "graphs").glob("*.graph"))
    camel = "".join(part.capitalize() for part in fam.split("_"))
    policy = (d / f"{fam}_policy.h").read_text(encoding="utf-8")
    assert f"k{camel}CallSequence[] = {{" in policy
    assert f"k{camel}CallSequence, 0u," in policy
    note = (d / "graphs" / "SEGMENTATION.md").read_text(encoding="utf-8")
    assert "KRT_DAG_MAX_NODES" in note and "16" in note


@needs_twist
@needs_report
def test_registration_points_name_the_family(emitted, plan):
    fam = family_dir_name(plan)
    dep = emitted / "deploy_policy" / plan.deployment
    table = (dep / "families" / "family_policies.h").read_text(encoding="utf-8")
    assert f"&{fam}::kPolicy" in table
    plugin = (dep / "plugin" / "attention_commands.cpp").read_text(encoding="utf-8")
    assert f"{{&{fam}::kPolicy, &{fam}::{fam}_command}}" in plugin
    cmake = (dep / "families" / fam / "CMakeLists.txt").read_text(encoding="utf-8")
    assert f"twist_{plan.deployment}_host" in cmake


@needs_twist
@needs_report
def test_deployment_root_refuses_without_host_skeleton(emitted, plan):
    """Half a deployment must not configure: the root CMakeLists fails loudly
    instead of building a module that links nothing."""
    root = (emitted / "deploy_policy" / plan.deployment / "CMakeLists.txt").read_text(
        encoding="utf-8")
    assert "FATAL_ERROR" in root
    assert f"twist_{plan.deployment}_host" in root


@needs_twist
@needs_report
def test_headers_compile_against_real_twist(emitted, plan):
    """Intent-level: the emitted headers are what twist's compiler sees. The
    provisional header stands in for the unmerged registry patch."""
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    fam = family_dir_name(plan)
    dep = emitted / "deploy_policy" / plan.deployment
    prov = emitted / "patches" / "pkgen_provisional_ids.h"
    targets = [dep / "contracts" / "supported_ops.h",
               dep / "families" / fam / f"{fam}_ops.h",
               dep / "families" / fam / f"{fam}_policy.h"]
    for t in targets:
        r = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(t),
                            "-include", str(prov),
                            f"-I{TWIST / 'sdk/include'}"],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{t.name}: {r.stderr[-800:]}"


@needs_twist
@needs_report
def test_contract_copy_detects_drift(tmp_path, emitted, profile, plan):
    """The copied data-side interface is a debt; the fingerprint is the guard.
    A hand-edited copy must be reported, not silently accepted."""
    dep = tmp_path / "deploy_policy" / plan.deployment
    src = emitted / "deploy_policy" / plan.deployment / "families" / "attention_policy.h"
    (dep / "families").mkdir(parents=True)
    text = src.read_text(encoding="utf-8")
    (dep / "families" / "attention_policy.h").write_text(text, encoding="utf-8")
    ok, msg = check_contract_copy(dep, profile)
    assert ok, msg

    stale = re.sub(r"source sha256 = [0-9a-f]{64}", "source sha256 = " + "0" * 64, text)
    (dep / "families" / "attention_policy.h").write_text(stale, encoding="utf-8")
    ok, msg = check_contract_copy(dep, profile)
    assert not ok and "stale" in msg


@needs_twist
@needs_report
def test_closure_index_agrees_with_contract_order(emitted, plan):
    """A permutation of indices still compiles (no duplicate, right owner) and
    would silently map the wrong kernel onto the wrong ATen target. The only
    cheap place to catch that is name-level agreement between the contract's
    index order and the family's closure."""
    fam = family_dir_name(plan)
    dep = emitted / "deploy_policy" / plan.deployment
    contracts = (dep / "contracts" / "supported_ops.h").read_text(encoding="utf-8")
    enum_body = contracts.split("enum class KrtOpId : KrtOpId64 {", 1)[1].split("};", 1)[0]
    order = [m.group(1) for m in re.finditer(r"^\s*(\w+)\s*=", enum_body, re.M)]

    ops_h = (dep / "families" / fam / f"{fam}_ops.h").read_text(encoding="utf-8")
    entries = re.findall(r"kSupportedOps\[(\d+)\],\s*//\s*(\w+)", ops_h)
    assert entries, "closure is empty"
    for idx, name in entries:
        assert int(idx) < len(order), f"index {idx} outside contract"
        assert order[int(idx)] == name, (
            f"closure maps {name} to kSupportedOps[{idx}], contract has {order[int(idx)]}")
