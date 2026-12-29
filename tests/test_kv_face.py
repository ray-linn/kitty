"""The KV face gate: a negative vector that does not depend on us remembering.

Twist's own comment on `SdkStoreKvDesc` states the promise this gate enforces:

    kv_width == heads_kv * head_dim (the cache row is one contiguous K segment)

MLA keeps a latent row instead (kv_lora_rank + qk_rope_head_dim), so the pair
(latent face, store_kvcache) must be refused and the pair (latent face,
fused_mla_kv_write) must be allowed. Both directions are checked, because
"accepted" alone is the vacuous half of a judgment.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pkgen.family_plan import check_partition, expand_default_artifacts, load_plan
from pkgen.kv_face import KvFace, face_from_plan, kv_face_gate
from pkgen.op_ledger import OpLedger
from pkgen.twist import TwistProfile
from pkgen.twist_layout import emit_twist_layout, family_dir_name, resolve_ops

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
LEDGER = ROOT / "deployments" / "op_ledger.yaml"
MLA_PLAN = ROOT / "deployments" / "deepseek_mla.yaml"
MLA_REPORT = ROOT / "out" / "deepseek_mla_discovery_report.json"

needs_twist = pytest.mark.skipif(not (TWIST / "sdk/include/kruntime/krt_op_registry.h").exists(),
                                 reason="twist checkout not present")


def test_latent_face_cannot_be_written_by_store_kvcache():
    face = KvFace(latent=24, heads_kv=4, head_dim=16)
    ok, why = face.store_kvcache_compatible()
    assert not ok
    assert "heads_kv*head_dim" in why
    assert face.elems == 24


def test_gqa_face_is_compatible():
    face = KvFace(heads_kv=8, head_dim=128)
    ok, why = face.store_kvcache_compatible()
    assert ok and face.elems == 1024 and "1024" in why


@needs_twist
def test_gate_refuses_the_wrong_writer_in_both_directions():
    class Fake:
        kv_face = {"latent": 24, "heads_kv": 4, "head_dim": 16}
        kv_write_op = "StoreKvcache"

    errs = kv_face_gate(Fake())
    assert errs and "cannot write this family's cache" in errs[0]

    Fake.kv_write_op = "FusedMlaKvWrite"
    assert kv_face_gate(Fake()) == []

    class Gqa:
        kv_face = {"heads_kv": 8, "head_dim": 128}
        kv_write_op = "FusedMlaKvWrite"

    errs = kv_face_gate(Gqa())
    assert errs and "false claim" in errs[0]
    Gqa.kv_write_op = "KRT_OP_STORE_KVCACHE"
    assert kv_face_gate(Gqa()) == []


@needs_twist
def test_unknown_write_op_is_refused():
    class Fake:
        kv_face = {"heads_kv": 8, "head_dim": 128}
        kv_write_op = "SomethingNew"

    assert kv_face_gate(Fake())


@needs_twist
@pytest.mark.skipif(not MLA_REPORT.exists(), reason="mla discovery report absent")
def test_mla_pack_never_claims_the_generic_store(tmp_path):
    profile = TwistProfile.load(TWIST)
    plan = load_plan(MLA_PLAN)
    inventory = json.loads(MLA_REPORT.read_text(encoding="utf-8"))["targets"]
    added = expand_default_artifacts(plan, inventory)
    assert "aten._assert_tensor_metadata.default" in added
    assert check_partition(plan, inventory) == []
    assert kv_face_gate(plan) == []

    face = face_from_plan(plan)
    assert face.is_latent and face.elems == 24
    assert plan.kv_write_op == "FusedMlaKvWrite"

    ledger_path = tmp_path / "ledger.yaml"
    shutil.copy(LEDGER, ledger_path)
    ledger = OpLedger.load(ledger_path, base=plan.family_number_base)
    out = tmp_path / "mla"
    emit_twist_layout(plan, profile, out, inventory, ledger)
    ledger.save()

    fam = family_dir_name(plan)
    dep = out / "deploy_policy" / plan.deployment
    contract = (dep / "contracts" / "supported_ops.h").read_text(encoding="utf-8")
    # the generic writer is not in this deployment's closure, the latent one is
    # named in REGISTER; and the cached-attention op is not reachable either.
    assert "KRT_OP_STORE_KVCACHE" not in contract
    assert "AttentionCore" not in contract
    register = (out / "REGISTER.md").read_text(encoding="utf-8")
    assert "FusedMlaKvWrite" in register and "无法承载" in register

    # numbers come from twist's registry — the single issuer — not from this
    # plan's base and not from the ledger's opinion (the ledger only records).
    ops, _ = resolve_ops(plan, profile, OpLedger.load(ledger_path))
    nums = {o.family: (o.number, o.source) for o in ops}
    reg = profile.families
    assert nums["Add"][0] == reg["KRT_OP_ADD"]
    assert nums["MatMul"][0] == reg["KRT_OP_MAT_MUL"]
    assert nums["RSqrt"][0] == reg["KRT_OP_RSQRT"]
    assert nums["ReduceMean"][0] == reg["KRT_OP_REDUCE_MEAN"]
    assert all(src == "twist_registry" for _, src in nums.values())

    if shutil.which("g++") is None:
        pytest.skip("no g++")
    for header in (dep / "contracts" / "supported_ops.h",
                   dep / "families" / fam / f"{fam}_ops.h",
                   dep / "families" / fam / f"{fam}_policy.h"):
        r = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", str(header),
                            "-include", str(out / "patches" / "pkgen_provisional_ids.h"),
                            f"-I{TWIST / 'sdk/include'}"], capture_output=True, text=True)
        assert r.returncode == 0, f"{header.name}: {r.stderr[-800:]}"
