"""Private Op Package spec (the generator's input contract).

One spec = one model family under deploy_policy/dense_llm/families/<variant>/
= a graph model + a private-op closure + a model registry.  Everything the
emitter needs is here; identity numbers are resolved against TwistProfile so
the spec carries names, not magic numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .twist import TwistProfile, hex_opid, make_private_op_id


def pascal(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in name.split("_") if p)


@dataclass(frozen=True)
class PrivateOpSpec:
    name: str
    counter: int
    dtype: str
    recipe: str
    descriptor: str
    summary: str = ""


@dataclass(frozen=True)
class ModelRow:
    kind: str      # "arch" or "fingerprint"
    value: str
    name: str = ""


@dataclass(frozen=True)
class NodeSpec:
    id: int
    op: str                       # public enum name (e.g. "Linear") or "op:<private>"
    bind: tuple[int, ...] = ()
    # Declared EXPECTATION of the weight matrix face (out, in), never emitted:
    # the graph declares slot references only, and the binding resolves m/n from
    # the loaded slab (dense_resources.h::bind_linear → slab_matrix_dims). Kept
    # here so conformance can assert the asset really has this face, and so a
    # shape change in a checkpoint is caught instead of silently absorbed.
    shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class TemplateSpec:
    role: str                     # "layer_chain" / "epilogue"
    nodes: tuple[NodeSpec, ...]


@dataclass(frozen=True)
class GraphSpec:
    module_name: str
    names: dict[str, str]         # {"prefill": ..., "decode": ...}
    templates: tuple[TemplateSpec, ...]


@dataclass
class VariantSpec:
    variant: str
    claims: tuple[str, ...]
    flags: tuple[str, ...]
    prefix: int | None
    deployment: str
    public_ops: tuple[str, ...]
    private_ops: tuple[PrivateOpSpec, ...]
    models: tuple[ModelRow, ...]
    graph: GraphSpec
    source: Path | None = None

    # ── identity resolution against a TwistProfile ─────────────────────
    def resolved_prefix(self, profile: TwistProfile) -> int:
        if self.prefix is not None:
            return self.prefix
        # prefix 0 means "no private ops" in twist's attention-policy table
        used = {v for k, v in profile.sub_policies.items() if k != self.variant and v}
        n = 1
        while n in used:
            n += 1
        return n

    def op_slot(self, profile: TwistProfile, op: PrivateOpSpec) -> int:
        return (self.resolved_prefix(profile) << 8) | op.counter

    def op_id(self, profile: TwistProfile, op: PrivateOpSpec) -> int:
        dep = profile.dep(self.deployment)
        return make_private_op_id(dep, self.op_slot(profile, op), profile.dtype(op.dtype))

    def closure(self, profile: TwistProfile) -> list[tuple[str, int, bool]]:
        """(label, opid, is_private) in closure order: publics then privates."""
        out: list[tuple[str, int, bool]] = []
        for name in self.public_ops:
            out.append((name, profile.public_op(name).opid, False))
        for op in self.private_ops:
            out.append((op.name, self.op_id(profile, op), True))
        return out

    def graph_opid(self, profile: TwistProfile, token: str) -> int:
        if token.startswith("op:"):
            name = token[3:]
            for op in self.private_ops:
                if op.name == name:
                    return self.op_id(profile, op)
            raise KeyError(f"private op {name!r} not declared in spec")
        return profile.public_op(token).opid


def _load_node(d: dict[str, Any]) -> NodeSpec:
    shape = d.get("shape")
    return NodeSpec(id=int(d["id"]), op=str(d["op"]),
                    bind=tuple(int(w) for w in d.get("bind", ())),
                    shape=(int(shape[0]), int(shape[1])) if shape else None)


def load_spec(path: str | Path) -> VariantSpec:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    priv = tuple(PrivateOpSpec(name=str(o["name"]), counter=int(o.get("counter", 0)),
                               dtype=str(o.get("dtype", "BF16")),
                               recipe=str(o["recipe"]),
                               descriptor=str(o["descriptor"]),
                               summary=str(o.get("summary", "")))
                 for o in raw["private_ops"])
    models_list: list[ModelRow] = []
    for row in raw.get("models", []):
        for k, v in row.items():
            if k == "name":
                continue
            models_list.append(ModelRow(kind=str(k), value=str(v), name=str(row.get("name", ""))))
    models = tuple(models_list)
    g = raw["graph"]
    templates = tuple(TemplateSpec(role=str(t["role"]),
                                   nodes=tuple(_load_node(n) for n in t["nodes"]))
                      for t in g["templates"])
    gspec = GraphSpec(module_name=str(g["module_name"]),
                      names={str(k): str(v) for k, v in g["names"].items()},
                      templates=templates)
    return VariantSpec(
        variant=str(raw["variant"]),
        claims=tuple(str(c) for c in raw["claims"]),
        flags=tuple(str(f) for f in raw.get("flags", [])),
        prefix=(int(raw["prefix"]) if raw.get("prefix") is not None else None),
        deployment=str(raw.get("deployment", "KRT_DEP_DENSE_LLM")),
        public_ops=tuple(str(o) for o in raw["public_ops"]),
        private_ops=priv, models=models, graph=gspec, source=path)