"""Tiny Qwen3-style model definition (the extraction region of one layer).

x -> qkv projection -> per-head RMSNorm(q) + RMSNorm(k) -> NEOX half-split
rope -> out projection.  The attention math is deliberately left out: it is
the public `attention_core` / `store_kvcache` region owned by Twist's policy
and not something the generator touches.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def qk_norm_rope_reference(qkv: torch.Tensor, w_q_norm: torch.Tensor, w_k_norm: torch.Tensor,
                           cos_sin: torch.Tensor, position_ids: torch.Tensor,
                           num_heads_q: int, num_heads_kv: int, eps: float) -> torch.Tensor:
    """Ground-truth semantics of the private `qk_norm_rope` op.

    qkv: [T, (hq + hkv) * d]; cos_sin: [max_pos, d] fp32 rows `[cos half | sin half]`.
    """
    t = qkv.shape[0]
    d = cos_sin.shape[1]
    half = d // 2
    hqv, hkv = num_heads_q * d, num_heads_kv * d
    q = qkv[:, :hqv].reshape(t, num_heads_q, d)
    k = qkv[:, hqv:hqv + hkv].reshape(t, num_heads_kv, d)
    q = F.rms_norm(q, (d,), w_q_norm, eps)
    k = F.rms_norm(k, (d,), w_k_norm, eps)
    rows = cos_sin[position_ids]                       # [T, d]
    half_cos, half_sin = rows[:, :half], rows[:, half:]
    # kernel layout is `[cos half | sin half]`; replicate each half to all d
    cos = torch.cat([half_cos, half_cos], -1).unsqueeze(1)   # [T, 1, d]
    sin = torch.cat([half_sin, half_sin], -1).unsqueeze(1)

    def neox(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return torch.cat([x1, x2], dim=-1) * cos + rot * sin

    q, k = neox(q), neox(k)
    return torch.cat([q.reshape(t, hqv), k.reshape(t, hkv), qkv[:, hqv + hkv:]], dim=-1)


class TinyQkNormRopeModel(nn.Module):
    def __init__(self, hidden: int = 96, num_heads_q: int = 4, num_heads_kv: int = 2,
                 head_dim: int = 16, max_pos: int = 32, eps: float = 1e-6):
        super().__init__()
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.head_dim = head_dim
        self.eps = eps
        self.wqkv = nn.Parameter(torch.randn((num_heads_q + num_heads_kv) * head_dim, hidden) * 0.02)
        self.wo = nn.Parameter(torch.randn(hidden, hidden) * 0.02)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.register_buffer("cos_sin", torch.randn(max_pos, head_dim))

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        qkv = F.linear(x, self.wqkv)
        y = qk_norm_rope_reference(qkv, self.q_norm, self.k_norm, self.cos_sin,
                                   position_ids, self.num_heads_q, self.num_heads_kv, self.eps)
        return F.linear(y, self.wo)


def example_model() -> tuple[TinyQkNormRopeModel, tuple[torch.Tensor, torch.Tensor]]:
    torch.manual_seed(0)
    model = TinyQkNormRopeModel().eval()
    x = torch.randn(4, 96)
    position_ids = torch.arange(4, dtype=torch.int64)
    return model, (x, position_ids)