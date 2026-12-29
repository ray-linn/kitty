"""MLA probe: the DeepSeek attention segment on its own.

The full DeepSeek-V3 export (342 nodes) mixes two very different things: MLA
attention, which is an ordinary op graph over a *latent* KV face, and MoE
routing, which is control flow (topk/sort/histc/scatter) that cannot be a
kernel. This probe keeps only the first, because that is the part that questions
a contract twist states explicitly -- `SdkStoreKvDesc.kv_width == heads_kv *
head_dim` -- and a latent face (kv_lora_rank + qk_rope_head_dim) does not satisfy
it for any head count.

Run:  PYTHONPATH=. python3 examples/deepseek_mla_probe.py
Writes out/deepseek_mla_discovery_report.json
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import torch
from torch import nn

from transformers import DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention

from pkgen.atengraph import export_graph
from pkgen.discovery import discover

HIDDEN = 64
HEADS = 4
KV_LORA = 16
ROPE_DIM = 8
NOPE_DIM = 8
V_DIM = 8


class AttentionOnly(nn.Module):
    """The attention module with its optional arguments pinned.

    Nothing is reimplemented: the forward just drops the cache/weights outputs
    and passes cache=None, which is the prefill path (the one a serving stack
    uses when it writes the cache itself).
    """

    def __init__(self, attn: DeepseekV3Attention) -> None:
        super().__init__()
        self.attn = attn

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        out = self.attn(hidden_states=hidden, position_embeddings=(cos, sin),
                        attention_mask=mask, cache=None)
        return out[0]


def config() -> DeepseekV3Config:
    return DeepseekV3Config(vocab_size=128, hidden_size=HIDDEN, intermediate_size=128,
                            num_hidden_layers=1, num_attention_heads=HEADS,
                            num_key_value_heads=HEADS, kv_lora_rank=KV_LORA,
                            q_lora_rank=16, qk_rope_head_dim=ROPE_DIM,
                            qk_nope_head_dim=NOPE_DIM, v_head_dim=V_DIM,
                            max_position_embeddings=64)


def main() -> None:
    cfg = config()
    model = AttentionOnly(DeepseekV3Attention(cfg, layer_idx=0)).eval()
    tokens = 8
    hidden = torch.randn(1, tokens, HIDDEN)
    cos = torch.randn(1, tokens, ROPE_DIM)
    sin = torch.randn(1, tokens, ROPE_DIM)
    mask = torch.zeros(1, 1, tokens, tokens)
    graph = export_graph(model, (hidden, cos, sin, mask))
    res = discover(graph)
    hist = collections.Counter(n.target for n in graph.nodes)
    report = {
        "kv_face": {"heads_kv": cfg.num_key_value_heads, "head_dim": cfg.head_dim,
                    "heads_kv_head_dim": cfg.num_key_value_heads * cfg.head_dim,
                    "latent": cfg.kv_lora_rank + cfg.qk_rope_head_dim},
        "call_function_nodes": len(graph.nodes),
        "distinct_aten_targets": len(hist),
        "matched_public": len(res.matched),
        "matched_by_family": dict(collections.Counter(m["family"] for m in res.matched)),
        "plumbing": len(res.plumbing),
        "unconsumed": len(res.unconsumed),
        "targets": dict(hist.most_common()),
        "gaps": [g.to_dict() for g in res.gaps],
    }
    out = Path(__file__).resolve().parents[1] / "out" / "deepseek_mla_discovery_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"nodes {len(graph.nodes)}  distinct {len(hist)}  matched {len(res.matched)}")
    print(f"latent KV face {report['kv_face']['latent']} vs "
          f"heads_kv*head_dim {report['kv_face']['heads_kv_head_dim']}")
    for t, c in hist.most_common():
        print(f"  {c:3d} {t}")
    print("report ->", out)


if __name__ == "__main__":
    main()
