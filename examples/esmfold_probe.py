"""ESMFold stress probe: feed the real `transformers` EsmForProteinFolding
(same module code as facebook/esmfold_v1, shrunk dims) through torch.export
and pkgen's Operator Discovery, to see what the dense_llm private-op route
does with a non-LLM, structure-prediction architecture.

Run:  PYTHONPATH=. python3 examples/esmfold_probe.py
Writes out/esmfold_discovery_report.json
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import torch
from transformers import EsmConfig, EsmForProteinFolding

from pkgen.atengraph import export_graph
from pkgen.discovery import discover


def mini_esmfold() -> EsmForProteinFolding:
    """facebook/esmfold_v1 config with dims shrunk for CPU export."""
    d = EsmConfig.from_pretrained("facebook/esmfold_v1").to_dict()
    d.update(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
             intermediate_size=128, max_position_embeddings=64, vocab_size=33)
    ef = dict(d["esmfold_config"])
    ef.update(esm_type=None, fp16_esm=False)
    tr = dict(ef["trunk"])
    tr.update(num_blocks=1, sequence_state_dim=64, pairwise_state_dim=32,
              sequence_head_width=16, pairwise_head_width=16, position_bins=8,
              max_recycles=0, chunk_size=None)
    sm = dict(tr["structure_module"])
    sm.update(sequence_dim=32, pairwise_dim=32, ipa_dim=8, resnet_dim=16,
              num_heads_ipa=2, num_qk_points=2, num_v_points=2, num_blocks=1,
              num_transition_layers=1, num_resnet_blocks=1, dropout_rate=0.0)
    tr["structure_module"] = sm
    ef["trunk"] = tr
    d["esmfold_config"] = ef
    model = EsmForProteinFolding(EsmConfig.from_dict(d)).eval()
    model.trunk.set_chunk_size(None)   # axial attention chunking = python control flow
    return model


def main() -> None:
    model = mini_esmfold()
    ids = torch.arange(1, 13).unsqueeze(0)      # one sequence of length 12
    # num_recycles is a python loop bound inside trunk.forward -> pass a constant
    graph = export_graph(model, (ids,), kwargs={"num_recycles": 0})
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
    out = Path(__file__).resolve().parents[1] / "out" / "esmfold_discovery_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"nodes {len(graph.nodes)}  distinct ATen {len(hist)}  "
          f"matched {len(res.matched)}  plumbing {len(res.plumbing)}  "
          f"unconsumed {len(res.unconsumed)}")
    for g in res.gaps:
        print(f"gap: {g.pattern} ({len(g.subgraph_nodes)} nodes) recipe={g.suggested_recipe or '-'}")
    print("report ->", out)


if __name__ == "__main__":
    main()