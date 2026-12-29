"""Candidate probe: what does each architecture family actually ask of twist?

Runs a shrunken instance of a few candidate families through torch.export +
Operator Discovery and prints the distinct ATen targets and what they resolve
to. The point is not to generate a deployment for each, it is to rank them by
*information per kernel written*: which candidates question a contract
(cache layout, payload shape, state) rather than just adding more elementwise
ops.

Run:  PYTHONPATH=. python3 examples/candidate_probe.py [name ...]
      names: deepseek_v3 mamba2 whisper t5
"""
from __future__ import annotations

import collections
import json
import sys
import traceback
from pathlib import Path

import torch

from pkgen.atengraph import export_graph
from pkgen.discovery import discover

OUT = Path(__file__).resolve().parents[1] / "out"


def deepseek_v3():
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    cfg = DeepseekV3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                           num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=16,
                           qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8,
                           n_routed_experts=4, n_shared_experts=1,
                           num_experts_per_tok=2, n_group=1, topk_group=1,
                           first_k_dense_replace=1, moe_layer_freq=1, max_position_embeddings=64)
    cfg.use_cache = False        # a DynamicCache in the output is not exportable
    model = DeepseekV3ForCausalLM(cfg).eval()
    return model, (torch.arange(1, 9).unsqueeze(0),)


def mamba2():
    from transformers import Mamba2Config, Mamba2ForCausalLM
    cfg = Mamba2Config(vocab_size=128, hidden_size=64, num_hidden_layers=2,
                       state_size=16, head_dim=16, num_heads=8, n_groups=1,
                       intermediate_size=64, conv_kernel=4, expand=2,
                       max_position_embeddings=64)
    cfg.use_cache = False
    model = Mamba2ForCausalLM(cfg).eval()
    return model, (torch.arange(1, 9).unsqueeze(0),)


def whisper():
    from transformers import WhisperConfig, WhisperModel
    cfg = WhisperConfig(vocab_size=128, d_model=64, encoder_layers=1, decoder_layers=1,
                        encoder_attention_heads=4, decoder_attention_heads=4,
                        encoder_ffn_dim=128, decoder_ffn_dim=128, num_mel_bins=80,
                        max_source_positions=16, max_target_positions=16)
    cfg.use_cache = False
    cfg.pad_token_id = 0
    cfg.decoder_start_token_id = 0
    model = WhisperModel(cfg).eval()
    return model, (torch.randn(1, 80, 32),), {"decoder_input_ids": torch.arange(2, 8).unsqueeze(0)}


def t5():
    from transformers import T5Config, T5ForConditionalGeneration
    cfg = T5Config(vocab_size=128, d_model=64, d_kv=16, d_ff=128, num_layers=1,
                   num_decoder_layers=1, num_heads=4, is_encoder_decoder=True,
                   max_position_embeddings=64, relative_attention_num_buckets=8)
    cfg.use_cache = False
    model = T5ForConditionalGeneration(cfg).eval()
    return model, (torch.arange(1, 7).unsqueeze(0),), {"decoder_input_ids": torch.arange(1, 5).unsqueeze(0)}


CASES = {"deepseek_v3": deepseek_v3, "mamba2": mamba2, "whisper": whisper, "t5": t5}


def run(name: str) -> dict:
    got = CASES[name]()
    model, args = got[0], got[1]
    kwargs = got[2] if len(got) > 2 else None
    graph = export_graph(model, args, kwargs=kwargs)
    res = discover(graph)
    hist = collections.Counter(n.target for n in graph.nodes)
    return {
        "nodes": len(graph.nodes),
        "distinct": len(hist),
        "matched_by_family": dict(collections.Counter(m["family"] for m in res.matched)),
        "plumbing": len(res.plumbing),
        "unconsumed": len(res.unconsumed),
        "targets": dict(hist.most_common()),
    }


def main() -> None:
    names = sys.argv[1:] or list(CASES)
    OUT.mkdir(exist_ok=True)
    for name in names:
        try:
            rec = run(name)
        except Exception as exc:                      # export refusal is a result
            rec = {"error": f"{type(exc).__name__}: {exc}".split("\n")[0]}
            traceback.print_exc(limit=2)
        (OUT / f"probe_{name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"\n=== {name}: {rec.get('nodes', 'FAIL')} nodes, "
              f"{rec.get('distinct', '?')} distinct ATen")
        if "error" in rec:
            print("  ", rec["error"])
        else:
            print("   matched:", rec["matched_by_family"], " plumbing:", rec["plumbing"])
            print("   ", ", ".join(rec["targets"]))


if __name__ == "__main__":
    main()
