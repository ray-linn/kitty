"""Family-plan tests for a NEW policy root (protein_fold bootstrap).

Intent-level gates here rest on facts outside the generator:
  * the ESMFold ATen inventory actually exported from torch.export;
  * g++ really refusing a closure header that names a family the registry patch
    does not declare (so the compile gate is not vacuous).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pkgen.family_plan import (ARTIFACT, NEW_PUBLIC, PLUMBING, PRIVATE, REUSE,
                               TEMPLATE, UNREPRESENTABLE, check_partition,
                               closure_header, emit_bootstrap, load_plan,
                               provisional_header, registry_name)
from pkgen.twist import TwistProfile
from pkgen.validate import Validator

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
PLAN_YAML = ROOT / "deployments" / "protein_fold.yaml"
REPORT = ROOT / "out" / "esmfold_discovery_report.json"


@pytest.fixture(scope="session")
def profile() -> TwistProfile:
    return TwistProfile.load(TWIST)


@pytest.fixture(scope="session")
def inventory() -> dict[str, int]:
    return json.loads(REPORT.read_text(encoding="utf-8"))["targets"]


@pytest.fixture(scope="session")
def plan():
    return load_plan(PLAN_YAML)


# ═══════════════════════════════════════════════════════════════════════════
# Function-level
# ═══════════════════════════════════════════════════════════════════════════
def test_every_inventoried_target_is_classified(plan, inventory):
    """Partition completeness: 89/89 classified, none invented."""
    assert len(inventory) == 89
    assert check_partition(plan, inventory) == []


def test_unclassified_target_is_rejected(plan, inventory):
    """A silent default is how a public op turns into a bogus private op."""
    bigger = dict(inventory)
    bigger["aten.tanh.default"] = 1
    errors = check_partition(plan, bigger)
    assert len(errors) == 1 and "aten.tanh.default" in errors[0]


def test_double_classification_is_rejected(plan, inventory):
    plan.plumbing.append("aten.linear.default")   # already in reuse
    try:
        errors = check_partition(plan, inventory)
    finally:
        plan.plumbing.remove("aten.linear.default")
    assert any("classified twice" in e for e in errors)


def test_family_numbers_are_unique_and_off_the_registry(plan, profile):
    """Numbers are unique, and never collide with an id twist already issued.

    Two acceptable shapes for a family: it is already in twist's registry (then
    its number IS the registry number), or it is not yet (then it must sit above
    the registry's tail, where append puts it). A number that is neither is a
    second issuer having taken a slot twist owns.
    """
    from pkgen.op_ledger import base_from_registry
    base = base_from_registry(TWIST)
    fams = plan.families(profile)
    numbers = [f.number for f in fams]
    assert len(set(numbers)) == len(numbers)
    for f in fams:
        if f.registry in profile.families:
            assert f.number == profile.families[f.registry], f.registry
        else:
            assert f.number >= base, f"{f.registry}={f.number} is inside twist's issued range"
    assert len({f.registry for f in fams}) == len(fams)
    assert registry_name("LayerNorm") == "KRT_OP_LAYER_NORM"
    assert registry_name("MatMul") == "KRT_OP_MAT_MUL"


def test_reused_family_keeps_the_public_identity(plan):
    """Same public family => same opid in every deployment's closure."""
    text = closure_header(plan, TwistProfile.load(TWIST))
    assert "Linear = 0x0000000200000003," in text


def test_plan_counts_are_the_documented_headline(plan):
    assert len(plan.reuse) == 1
    assert len(plan.families()) == 30
    assert len(plan.plumbing) == 19
    assert len(plan.export_artifact) == 16
    assert len(plan.needs_template) == 9
    assert len(plan.unrepresentable) == 8
    assert len(plan.private_candidate) == 1


# ═══════════════════════════════════════════════════════════════════════════
# Intent-level
# ═══════════════════════════════════════════════════════════════════════════
def test_closure_header_compiles_with_provisional_ids(plan, profile, tmp_path, inventory):
    out = emit_bootstrap(plan, profile, tmp_path, inventory)
    v = Validator(profile, out, tmp_path / "_gate", deployment=plan.deployment)
    r = v.check_policy_closure(out / "contracts" / "supported_ops.h",
                               out / "patches" / "pkgen_provisional_ids.h")
    assert r.ok, r.err[-2000:]


def test_compile_gate_rejects_unknown_family(plan, profile, tmp_path):
    """Negative vector: the gate must fail on an undeclared registry name."""
    text = closure_header(plan, profile).replace("KRT_OP_RELU", "KRT_OP_RELU_TYPO")
    hdr = tmp_path / "broken.h"
    hdr.write_text(text, encoding="utf-8")
    prov = tmp_path / "prov.h"
    prov.write_text(provisional_header(plan), encoding="utf-8")
    v = Validator(profile, tmp_path, tmp_path / "_gate", deployment=plan.deployment)
    r = v.check_policy_closure(hdr, prov)
    assert not r.ok and "KRT_OP_RELU_TYPO" in r.err


def test_bootstrap_writes_the_documented_set(plan, profile, tmp_path, inventory):
    out = emit_bootstrap(plan, profile, tmp_path, inventory)
    for rel in ("contracts/supported_ops.h",
                "patches/patch_krt_op_registry.txt",
                "patches/pkgen_provisional_ids.h",
                "REGISTER.txt", "plan.json"):
        assert (out / rel).exists(), rel
    manifest = json.loads((out / "plan.json").read_text())
    buckets = manifest["buckets"]
    assert sum(len(v) for v in buckets.values()) == len(inventory)
    assert set(buckets) == {REUSE, NEW_PUBLIC, PLUMBING, ARTIFACT, TEMPLATE,
                            UNREPRESENTABLE, PRIVATE}
    # the registry patch must carry one line per new family, with its number
    patch = (out / "patches" / "patch_krt_op_registry.txt").read_text()
    for fd in plan.families():
        assert f"{fd.registry} = {fd.number}," in patch
    # ...and the deployment id line
    assert f"{plan.deployment_symbol} = {plan.deployment_id}," in patch
