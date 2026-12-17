"""Operator Discovery: match public Twist families, else emit a GapRecord.

v0.1 ships one composite recognizer (`qk_norm_rope`): the Qwen3-style
"per-head RMSNorm(q) + RMSNorm(k) + NEOX rope" pattern.  Twist's public
closure has a weight-free `rope` family and no per-head q/k norm, so the
pattern is a genuine gap -> the generator must mint a private op.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .atengraph import ATenGraph

# ATen targets that are semantically a public Twist family (the closure
# identity itself is resolved by the emitter against twist's headers).
PUBLIC_ATEN: dict[str, str] = {
    "aten.linear.default": "Linear",
    "aten.mm.default": "Linear",
    "aten.addmm.default": "Linear",
}

# Layout plumbing only: no standalone Twist family needed.
PLUMBING = {
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default",
    "aten.split_with_sizes.default", "aten.split.Tensor", "aten.split.Tensor",
    "aten.slice.Tensor", "aten.unsqueeze.default", "aten.squeeze.default",
    "aten.contiguous.default", "getitem",
    # packing/concat is layout unless it was claimed inside a fused region
    "aten.cat.default",
}


@dataclass
class GapRecord:
    pattern: str
    semantics: str
    anchors: list[str] = field(default_factory=list)
    body_nodes: list[str] = field(default_factory=list)
    prep_nodes: list[str] = field(default_factory=list)
    composable: bool = False
    reason: str = ""
    suggested_recipe: str = ""

    @property
    def subgraph_nodes(self) -> list[str]:
        return sorted(set(self.body_nodes) | set(self.prep_nodes))

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["subgraph_nodes"] = self.subgraph_nodes
        return d


@dataclass
class DiscoveryResult:
    matched: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[GapRecord] = field(default_factory=list)
    plumbing: list[str] = field(default_factory=list)
    unconsumed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "gaps": [g.to_dict() for g in self.gaps],
            "plumbing": self.plumbing,
            "unconsumed": self.unconsumed,
        }


def _forward_closure(g: ATenGraph, seeds: list[str]) -> set[str]:
    seen: set[str] = set()
    stack = list(seeds)
    by = {n.name: n for n in g.nodes}
    while stack:
        cur = stack.pop()
        n = by.get(cur)
        if n is None:
            continue
        for u in n.users:
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return seen


def _backward_closure(g: ATenGraph, seeds: list[str]) -> set[str]:
    by = {n.name: n for n in g.nodes}
    seen: set[str] = set()
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        n = by.get(cur)
        if n is None or cur in seen:
            continue
        seen.add(cur)
        stack.extend(n.inputs)
    return seen


def _forward_within(g: ATenGraph, seeds: list[str], within: set[str]) -> set[str]:
    by = {n.name: n for n in g.nodes}
    seen: set[str] = set()
    stack = list(seeds)
    while stack:
        n = by.get(stack.pop())
        if n is None:
            continue
        for u in n.users:
            if u in within and u not in seen:
                seen.add(u)
                stack.append(u)
    return seen


def _recognize_qk_norm_rope(g: ATenGraph, claimed: set[str]) -> GapRecord | None:
    """Per-head q/k RMSNorm + NEOX rope fused into one private op."""
    rms = [n for n in g.nodes if n.target == "aten.rms_norm.default"
           and n.name not in claimed]
    if len(rms) < 2:
        return None
    anchors = [n.name for n in rms[:2]]
    fwd = _forward_closure(g, anchors)
    region = fwd | set(anchors)
    add_nodes = {n.name for n in g.nodes if n.name in region and n.target == "aten.add.Tensor"}
    if len(add_nodes) < 2:
        return None
    # The rotation signature: neg + cat + two muls (cos/sin) + add.
    targets = {g.by_name(a).target for a in region}
    if not {"aten.neg.default", "aten.cat.default", "aten.mul.Tensor"} <= targets:
        return None
    # rope sinks: add nodes in region with no further add reachable inside region
    sinks = [a for a in add_nodes if not (_forward_within(g, [a], region) & add_nodes)]
    if len(sinks) < 2:
        return None
    # Sinks must trim downstream merging (packing q,k back into qkv / projection):
    # body = nodes on the path anchors -> sinks, i.e. backward(sinks) ∩ forward(anchors)
    back_sinks = _backward_closure(g, sinks)
    body = back_sinks & region
    # address prep = cos/sin gather+broadcast from buffers/inputs, excluding
    # whatever merely produces the anchors' own inputs (upstream qkv projection)
    upstream_anchor = _backward_closure(g, anchors) - set(anchors)
    prep = (back_sinks - region) - upstream_anchor
    both_anchors_used = all(a in back_sinks for a in anchors)
    if not both_anchors_used:
        return None
    # both q and k paths must feed the sinks through a cat (interleaved pair)
    cat_nodes = {n.name for n in g.nodes if n.target == "aten.cat.default"}
    if not (body & cat_nodes):
        return None
    return GapRecord(
        pattern="qk_norm_rope",
        semantics="per-head q/k RMSNorm fused with NEOX half-split rope on packed "
                  "q|k|v rows (v untouched); cos/sin rows selected by position_ids",
        anchors=anchors,
        body_nodes=sorted(body),
        prep_nodes=sorted(prep),
        composable=False,
        reason="public closure has no per-head q/k RMSNorm; weight-free rope "
               "(KRT_OP_ROPE) cannot absorb the norm",
        suggested_recipe="qk_norm_rope",
    )


def discover(g: ATenGraph) -> DiscoveryResult:
    res = DiscoveryResult()
    claimed: set[str] = set()

    for n in g.nodes:
        fam = PUBLIC_ATEN.get(n.target)
        if fam is not None:
            res.matched.append({"node": n.name, "aten": n.target, "family": fam})
            claimed.add(n.name)

    gap = _recognize_qk_norm_rope(g, claimed)
    if gap is not None:
        res.gaps.append(gap)
        claimed.update(gap.subgraph_nodes)

    for n in g.nodes:
        if n.name in claimed:
            continue
        if n.target in PLUMBING:
            res.plumbing.append(n.name)
            continue
        res.unconsumed.append(n.name)

    if res.unconsumed:
        res.gaps.append(GapRecord(
            pattern="unknown_region",
            semantics="unmatched ATen nodes",
            body_nodes=list(res.unconsumed),
            composable=False,
            reason="no public family and no recognizer covers these nodes",
        ))
    return res