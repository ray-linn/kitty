"""ATen graph capture for operator discovery (torch.export front end).

Step 1 of the pipeline: PyTorch model definition + example input -> exported
ATen graph -> a plain, JSON-friendly node list the discovery rules run over.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class ANode:
    name: str
    target: str
    inputs: tuple[str, ...] = ()
    users: tuple[str, ...] = ()


@dataclass
class ATenGraph:
    nodes: list[ANode] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)

    def by_name(self, name: str) -> ANode | None:
        for n in self.nodes:
            if n.name == name:
                return n
        return None


def _target_str(target: Any) -> str:
    s = str(target)
    if s.startswith("<built-in function "):
        return s[len("<built-in function "):].rstrip(">")
    return s


def _dep_names(args: Any) -> list[str]:
    out: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, torch.fx.Node):
            if x.name not in out:
                out.append(x.name)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)

    walk(args)
    return out


def export_graph(model: torch.nn.Module, example_inputs: tuple[Any, ...],
                 kwargs: dict[str, Any] | None = None) -> ATenGraph:
    """torch.export -> ATen graph (call_function nodes only, in program order)."""
    program = torch.export.export(model, example_inputs, kwargs=kwargs)
    gm = program.graph_module
    g = ATenGraph()
    users: dict[str, list[str]] = {}
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            g.placeholders.append(node.name)
            continue
        if node.op == "output":
            g.outputs = _dep_names(node.args)
            continue
        if node.op != "call_function":
            continue
        deps = tuple(_dep_names(node.args))
        g.nodes.append(ANode(name=node.name, target=_target_str(node.target), inputs=deps))
        for d in deps:
            users.setdefault(d, []).append(node.name)
    for n in g.nodes:
        n.users = tuple(users.get(n.name, ()))
    return g


def to_dict(g: ATenGraph) -> dict[str, Any]:
    return {
        "placeholders": g.placeholders,
        "outputs": g.outputs,
        "nodes": [{"name": n.name, "target": n.target, "inputs": list(n.inputs),
                   "users": list(n.users)} for n in g.nodes],
    }