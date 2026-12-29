"""ViT probe: a vision transformer through torch.export and Operator Discovery.

ESMFold showed what a non-LLM architecture does to the dense_llm private-op
route. ViT asks the other question: an architecture whose attention has no KV
cache and no causal mask, so the one op that makes a decoder cheap
(`KRT_OP_ATTENTION_CORE`) is the one op that does not fit. Whatever lands here
decides whether ViT reuses the public attention family or opens a new one.

Run:  PYTHONPATH=. python3 examples/vit_probe.py
Writes out/vit_discovery_report.json
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import torch
from transformers import ViTConfig, ViTModel

from pkgen.atengraph import export_graph
from pkgen.discovery import discover


def mini_vit() -> ViTModel:
    """A ViT-B-shaped config with dims shrunk so the export finishes on CPU."""
    cfg = ViTConfig(image_size=32, patch_size=8, num_channels=3, hidden_size=64,
                    num_hidden_layers=2, num_attention_heads=4,
                    intermediate_size=128, hidden_act="gelu", layer_norm_eps=1e-6,
                    add_pooling_layer=False)
    return ViTModel(cfg).eval()


def main() -> None:
    model = mini_vit()
    pixels = torch.randn(1, 3, 32, 32)
    graph = export_graph(model, (pixels,))
    res = discover(graph)
    hist = collections.Counter(n.target for n in graph.nodes)
    unc = collections.Counter(graph.by_name(n).target for n in res.unconsumed)
    report = {
        "params": sum(p.numel() for p in model.parameters()),
        "call_function_nodes": len(graph.nodes),
        "distinct_aten_targets": len(hist),
        "matched_public": len(res.matched),
        "matched_by_family": dict(collections.Counter(m["family"] for m in res.matched)),
        "plumbing": len(res.plumbing),
        "unconsumed": len(res.unconsumed),
        "targets": dict(hist.most_common()),
        "unconsumed_targets": dict(unc.most_common()),
        "gaps": [g.to_dict() for g in res.gaps],
    }
    out = Path(__file__).resolve().parents[1] / "out" / "vit_discovery_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"nodes {len(graph.nodes)}  distinct ATen {len(hist)}  "
          f"matched {len(res.matched)}  plumbing {len(res.plumbing)}  "
          f"unconsumed {len(res.unconsumed)}")
    for g in res.gaps:
        print(f"gap: {g.pattern} ({len(g.subgraph_nodes)} nodes) "
              f"recipe={g.suggested_recipe or '-'}")
    print("report ->", out)


if __name__ == "__main__":
    main()
