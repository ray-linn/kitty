"""pkgen tests — function-level (unit) and intent-level (external gates).

Intent-level gates lean on facts outside the generator:
  * twist's real kernel/fiber/graph_loader.cpp accepting/refusing the graphs;
  * g++ compiling the generated headers against twist's kruntime headers;
  * the emitted package structurally matching twist's hand-written qk_norm set.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from pkgen.atengraph import export_graph
from pkgen.discovery import discover
from pkgen.emit import generate, graph_text
from pkgen.recipes import qk_norm_rope as recipe
from pkgen.spec import load_spec
from pkgen.twist import (TwistProfile, hex_opid, make_private_op_id,
                         make_public_op_id)
from pkgen.validate import Validator
from tiny_model import example_model, qk_norm_rope_reference

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
DENSE_FAMILIES = TWIST / "deploy_policy/dense_llm/families"


@pytest.fixture(scope="session")
def profile() -> TwistProfile:
    return TwistProfile.load(TWIST)


# ═══════════════════════════════════════════════════════════════════════════
# Function-level unit tests
# ═══════════════════════════════════════════════════════════════════════════
def test_twist_profile_matches_headers(profile):
    assert profile.dep("KRT_DEP_DENSE_LLM") == 2
    assert profile.dtype("BF16") == 3
    fams = {o.enum_name: o.family for o in profile.public_ops}
    assert fams == {"SiluAndMul": 7, "Linear": 2, "FusedAddRmsnorm": 3,
                    "Rope": 12, "StoreKvcache": 5, "AttentionCore": 6}
    # registered family prefixes, read from their own ops headers
    fam = profile.sub_policies
    assert fam["gqa"] == 0 and fam["qk_norm"] == 1
    assert fam["softcap"] == 2 and fam["sliding_window"] == 3
    assert fam["query_pre_attn_scalar"] == 4
    used = [p for p in fam.values() if p]
    assert len(used) == len(set(used)), f"two families mint the same slot prefix: {fam}"
    # the deployment default set is what a family REFERENCES, and the family flag
    # enum is what a policy row may name
    assert profile.deployment_ns == "twist::dense"
    assert "kAttentionPolicyNeedsQkNorm" in profile.policy_flags


def test_opid_encoding_matches_twist():
    op = make_private_op_id(2, 0x100, 3)
    assert op == 0x0200010000000003
    assert (op >> 32) == 0x02000100          # family
    assert ((op >> 56) & 0xFF) == 2          # domain byte
    assert (op & 0xFF) == 3                  # bf16
    pub = make_public_op_id(12, 0, 3)        # public rope
    assert pub == 0x0000000C00000003


def test_spec_qk_norm_matches_twist_closure(profile):
    spec = load_spec(ROOT / "specs/qk_norm.yaml")
    assert spec.resolved_prefix(profile) == 1
    closure = spec.closure(profile)
    assert [hex_opid(oid) for _, oid, _ in closure] == [
        "0x0000000700000003",  # silu_and_mul
        "0x0000000200000003",  # linear
        "0x0000000300000003",  # fused_add_rmsnorm
        "0x0000000500000003",  # store_kvcache
        "0x0000000600000003",  # attention_core
        "0x0200010000000003",  # private qk_norm_rope
    ]
    assert [priv for _, _, priv in closure] == [False] * 5 + [True]


def test_discovery_finds_qk_norm_rope_gap():
    model, inputs = example_model()
    g = export_graph(model, inputs)
    res = discover(g)
    assert [m["family"] for m in res.matched] == ["Linear", "Linear"]
    assert len(res.gaps) == 1
    gap = res.gaps[0]
    assert gap.pattern == "qk_norm_rope" and gap.suggested_recipe == "qk_norm_rope"
    assert res.unconsumed == []
    # the fused region is anchored on both rms_norm nodes and stops before
    # the output packing / projection
    assert set(gap.anchors) == {"rms_norm", "rms_norm_1"}
    assert {"rms_norm", "rms_norm_1", "neg", "cat_2", "add", "add_1"} <= set(gap.body_nodes)
    assert not ({"linear_1", "cat_6"} & set(gap.subgraph_nodes))
    # cos/sin row gather is classified as address prep, not body
    assert "index" in gap.prep_nodes


class _PlainNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(16, 16))

    def forward(self, x):
        return F.rms_norm(x @ self.w, (16,))


def test_discovery_negative_no_private_pattern():
    g = export_graph(_PlainNorm().eval(), (torch.randn(4, 16),))
    res = discover(g)
    assert all(gap.pattern != "qk_norm_rope" for gap in res.gaps)
    assert res.unconsumed  # honestly reported as an uncovered unknown region


def _naive_reference(qkv, wq, wk, cos_sin, pos, hq, hkv, eps):
    """Straight element-wise transcription of the kernel body (fp32)."""
    t = qkv.shape[0]
    d = cos_sin.shape[1]
    half = d // 2
    out = qkv.clone()
    for r in range(t):
        p = int(pos[r])
        cs = cos_sin[p]
        for h in range(hq + hkv):
            base = h * d
            w = wq if h < hq else wk
            x = [float(out[r, base + i]) for i in range(d)]
            sumsq = sum(v * v for v in x)
            rms = 1.0 / (sumsq / d + eps) ** 0.5
            y = [x[i] * rms * float(w[i]) for i in range(d)]
            for i in range(half):
                j = half + i
                c, s = float(cs[i]), float(cs[j])
                out[r, base + i] = y[i] * c - y[j] * s
                out[r, base + j] = y[j] * c + y[i] * s
    return out


@pytest.mark.parametrize("hq,hkv,d,t", [(4, 2, 16, 3), (2, 1, 4, 5), (1, 1, 2, 1)])
def test_recipe_reference_matches_naive_kernel_body(hq, hkv, d, t):
    torch.manual_seed(7)
    qkv = torch.randn(t, (hq + 2 * hkv) * d)
    wq = torch.randn(d)
    wk = torch.randn(d)
    cos_sin = torch.randn(8, d)
    pos = torch.randint(0, 8, (t,))
    eps = 1e-6
    got = recipe.conformance_reference(qkv, wq, wk, cos_sin, pos, hq, hkv, eps)
    want = _naive_reference(qkv, wq, wk, cos_sin, pos, hq, hkv, eps)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)
    # v heads bit-for-bit untouched
    v0 = hq * d + hkv * d
    assert torch.equal(got[:, v0:], qkv[:, v0:])
    # agrees with the tiny model's own decomposition
    ref2 = qk_norm_rope_reference(qkv, wq, wk, cos_sin, pos, hq, hkv, eps)
    assert torch.allclose(got, ref2, atol=1e-5, rtol=1e-5)


def test_recipe_reference_rejects_bad_geometry():
    with pytest.raises(ValueError):
        recipe.conformance_reference(torch.randn(2, 8), torch.ones(4), torch.ones(4),
                                     torch.randn(4, 4), torch.tensor([0, 1]), 1, 1, 1e-6)
    with pytest.raises(ValueError):
        recipe.conformance_reference(torch.randn(2, 12), torch.ones(4), torch.ones(4),
                                     torch.randn(4, 3), torch.tensor([0, 1]), 1, 1, 1e-6)


def test_graph_emitter_rejects_bind_family_drift(profile):
    raw = (ROOT / "specs/qk_norm.yaml").read_text(encoding="utf-8")
    bad = raw.replace("bind: [2, 0, 1, 1]", "bind: [9, 0, 1, 1]")
    spec = load_spec(ROOT / "specs/qk_norm.yaml")
    from dataclasses import replace
    tpls = list(spec.graph.templates)
    nodes = list(tpls[0].nodes)
    nodes[1] = replace(nodes[1], bind=(9, 0, 1, 1))
    tpls[0] = replace(tpls[0], nodes=tuple(nodes))
    spec.graph = replace(spec.graph, templates=tuple(tpls))
    assert "bind: [9, 0, 1, 1]" in bad  # sanity: mutation hit the right word
    with pytest.raises(ValueError, match="bind family word"):
        graph_text(spec, profile, "prefill")


def test_prefix_allocation_skips_taken_prefixes(profile):
    spec = load_spec(ROOT / "specs/qk_norm_v2.yaml")
    assert spec.prefix is None
    taken = {p for p in profile.sub_policies.values() if p}
    assert spec.resolved_prefix(profile) == max(taken) + 1
    v1 = load_spec(ROOT / "specs/qk_norm.yaml")
    assert v1.op_id(profile, v1.private_ops[0]) != spec.op_id(profile, spec.private_ops[0])


def test_prefix_collision_is_rejected(profile, tmp_path):
    spec = load_spec(ROOT / "specs/qk_norm_v2.yaml")
    spec.variant = "qk_norm_v3"
    spec.prefix = 1  # taken by qk_norm
    with pytest.raises(ValueError, match="collides"):
        generate(spec, profile, tmp_path)


# ═══════════════════════════════════════════════════════════════════════════
# Intent-level tests (external gates)
# ═══════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="session")
def generated(tmp_path_factory, profile):
    out = tmp_path_factory.mktemp("out")
    spec = load_spec(ROOT / "specs/qk_norm.yaml")
    manifest = generate(spec, profile, out)
    v = Validator(profile, out, out / "_gate")
    exe, build = v.build_gate("qk_norm")
    assert exe is not None, build.err
    return {"out": out, "spec": spec, "manifest": manifest, "validator": v, "gate": exe,
            "profile": profile}


def test_generated_headers_compile_with_static_asserts(generated):
    v: Validator = generated["validator"]
    r = v.check_ops_header("qk_norm")
    assert r.ok, r.err
    r = v.check_policy_header("qk_norm")
    assert r.ok, r.err


def test_header_rejects_opid_baseline_drift(generated):
    """Negative conformance: a header whose pinned opid moved must NOT compile."""
    v: Validator = generated["validator"]
    text = (generated["out"] / "dense_llm/families/qk_norm/qk_norm_ops.h").read_text(encoding="utf-8")
    assert "0x0200010000000003ULL" in text
    mutated = text.replace("0x0200010000000003ULL", "0x0200020000000003ULL")
    r = v.check_ops_header_expect_fail("qk_norm", mutated)
    assert not r.ok
    assert "static assertion failed" in r.err and "baseline" in r.err


def test_real_graph_loader_accepts_generated_graphs(generated):
    for role in ("prefill", "decode"):
        g = generated["out"] / f"dense_llm/families/qk_norm/graphs/graph_{role}.graph"
        r = generated["validator"].run_gate(generated["gate"], "parse", g)
        assert r.ok and r.out.strip() == "OK", r.out + r.err


def generated_validator_profile(generated):
    return generated["profile"]


def test_public_only_closure_refuses_with_hex_identity(generated):
    g = generated["out"] / "dense_llm/families/qk_norm/graphs/graph_prefill.graph"
    r = generated["validator"].run_gate(generated["gate"], "parse-public", g)
    assert not r.ok
    # loader prints the offending op identity unpadded: 0x200010000000003
    op = generated["spec"].op_id(generated_validator_profile(generated), generated["spec"].private_ops[0])
    assert f"0x{op:x}" in r.out
    assert "is not in the deployment closure" in r.out


def test_roundtrip_structure_equals_twist_handwritten(generated):
    """Real loader dump of generated graphs == dump of twist's hand-written ones."""
    v: Validator = generated["validator"]
    for role in ("prefill", "decode"):
        gen_g = generated["out"] / f"dense_llm/families/qk_norm/graphs/graph_{role}.graph"
        ref_g = DENSE_FAMILIES / "qk_norm/graphs" / f"graph_{role}.graph"
        a = v.run_gate(generated["gate"], "dump", gen_g)
        b = v.run_gate(generated["gate"], "dump", ref_g)
        assert a.ok and b.ok
        assert a.out == b.out, f"{role} dump differs"
        tpls = [int(line.split()[1]) for line in a.out.splitlines() if line.startswith("T ")]
        assert tpls == [0, 1]  # layer chain + epilogue


def test_generated_commands_body_matches_twist(generated):
    def code_lines(p: Path) -> list[str]:
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.split("//")[0].rstrip()
            if s.strip():
                out.append(s)
        return out

    gen = code_lines(generated["out"] / "dense_llm/families/qk_norm/qk_norm_commands.cpp")
    ref = code_lines(DENSE_FAMILIES / "qk_norm/qk_norm_commands.cpp")
    assert gen == ref


def test_nvcc_compiles_generated_kernel(generated):
    """nvcc -c the emitted .cu: real device code, compile only (no GPU)."""
    v: Validator = generated["validator"]
    r = v.check_cuda_kernel("qk_norm", "qk_norm_rope")
    if r is None:
        pytest.skip("nvcc / CUDA headers not available on this host")
    assert r.ok, r.err
    obj = generated["out"] / "_gate" / "qk_norm_qk_norm_rope.o"
    assert obj.exists() and b".nv_fatbin" in obj.read_bytes()  # device image embedded


def test_commands_tu_syntax_compiles(generated):
    """The generated A-side handler TU compiles against twist's real host API."""
    v: Validator = generated["validator"]
    r = v.check_commands_tu("qk_norm")
    if r is None:
        pytest.skip("CUDA headers not available on this host")
    assert r.ok, r.err


def test_generated_models_yaml_keeps_admission_rows(generated):
    text = (generated["out"] / "dense_llm/families/qk_norm/models.yaml").read_text(encoding="utf-8")
    assert "  - arch: Qwen3ForCausalLM" in text
    assert "    name: Qwen3-*" in text


def test_register_rows_cover_both_tables_and_cmake(generated):
    text = (generated["out"] / "dense_llm/families/qk_norm/REGISTER.txt").read_text(encoding="utf-8")
    for needle in ("families/attention_policies.h",
                   '#include "qk_norm/qk_norm_policy.h"', "&qk_norm::kPolicy,",
                   "plugin/attention_commands.cpp",
                   "{&qk_norm::kPolicy, &qk_norm::qk_norm_command},",
                   "qk_norm_commands.cpp", "qk_norm_rope.cu"):
        assert needle in text


def test_second_variant_is_a_distinct_identity(profile, tmp_path):
    spec = load_spec(ROOT / "specs/qk_norm_v2.yaml")
    manifest = generate(spec, profile, tmp_path)
    assert manifest["prefix"] == 5          # 1..4 are taken by registered families
    assert manifest["private_ops"][0]["opid"] == "0x0200050000000003"
    assert manifest["private_ops"][0]["family"] == "0x02000500"
    out = tmp_path
    v = Validator(profile, out, out / "_gate")
    assert v.check_ops_header("qk_norm_v2").ok
    assert v.check_policy_header("qk_norm_v2").ok
    exe, build = v.build_gate("qk_norm_v2")
    assert exe is not None, build.err
    for role in ("prefill", "decode"):
        g = out / f"dense_llm/families/qk_norm_v2/graphs/graph_{role}.graph"
        assert v.run_gate(exe, "parse", g).ok
        r = v.run_gate(exe, "parse-public", g)
        assert not r.ok and "0x200050000000003" in r.out
    # v2's private node carries its own opid, not qk_norm's
    gtext = (out / "dense_llm/families/qk_norm_v2/graphs/graph_prefill.graph").read_text()
    assert "0x0200050000000003" in gtext and "0x0200010000000003" not in gtext
    # v1's closure refuses v2's graph (different private family)
    v1out = out / "_v1"
    generate(load_spec(ROOT / "specs/qk_norm.yaml"), profile, v1out)
    v1 = Validator(profile, v1out, v1out / "_gate")
    exe1, build1 = v1.build_gate("qk_norm")
    assert exe1 is not None, build1.err
    r = v1.run_gate(exe1, "parse", out / "dense_llm/families/qk_norm_v2/graphs/graph_prefill.graph")
    assert not r.ok and "0x200050000000003" in r.out

# ═══════════════════════════════════════════════════════════════════════════
# Geometry is a placeholder: the graph declares slot references only
# ═══════════════════════════════════════════════════════════════════════════
def test_graphs_carry_slot_references_only(generated):
    """twist resolves m/n at binding time from the loaded slab
    (dense_resources.h::bind_linear -> slab_matrix_dims) and refuses shape
    words outright, so an emitted graph must not carry any matrix face even
    though the ATen graph we discovered from knew the numbers."""
    from pkgen.emit import BIND_ARITY
    text = (generated["out"] / "dense_llm/families/qk_norm/graphs/graph_prefill.graph")
    body = text.read_text(encoding="utf-8")
    for line in body.splitlines():
        if not line.startswith("bind "):
            continue
        words = line.split("#")[0].split()[2:]
        family = int(words[0])
        arity = BIND_ARITY["Linear"] if family == 2 else BIND_ARITY["FusedAddRmsnorm"]
        assert len(words) in arity, f"{line!r}: {len(words)} words, allowed {arity}"
    for dim in ("2048", "1536", "17920", "8960", "151936"):
        assert f" {dim}" not in body, f"matrix face {dim} leaked into the graph"


def test_linear_shape_is_an_expectation_not_a_bind_word(generated):
    m = generated["manifest"]
    exp = m["shape_expectations"]["layer_chain"]
    assert exp["1"] == [2048, 1536]
    assert m["shape_expectations"]["epilogue"]["11"] == [151936, 1536]
    # ...and the emitted graph text still has no face
    body = (generated["out"] / "dense_llm/families/qk_norm/graphs/graph_prefill.graph")
    assert "[" not in body.read_text(encoding="utf-8")


def test_bind_with_shape_words_is_rejected(profile):
    spec = load_spec(ROOT / "specs/qk_norm.yaml")
    from dataclasses import replace
    tpls = list(spec.graph.templates)
    nodes = list(tpls[0].nodes)
    nodes[1] = replace(nodes[1], bind=(2, 0, 1, 1, 2048, 1536))
    tpls[0] = replace(tpls[0], nodes=tuple(nodes))
    spec.graph = replace(spec.graph, templates=tuple(tpls))
    with pytest.raises(ValueError, match="slot references only"):
        graph_text(spec, profile, "prefill")


def test_linear_node_without_shape_expectation_is_rejected(profile, tmp_path):
    spec = load_spec(ROOT / "specs/qk_norm.yaml")
    from dataclasses import replace
    tpls = list(spec.graph.templates)
    nodes = list(tpls[0].nodes)
    nodes[1] = replace(nodes[1], shape=None)
    tpls[0] = replace(tpls[0], nodes=tuple(nodes))
    spec.graph = replace(spec.graph, templates=tuple(tpls))
    with pytest.raises(ValueError, match="binding-time expectation"):
        generate(spec, profile, tmp_path)
