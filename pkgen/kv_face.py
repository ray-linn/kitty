"""The KV face: what shape a family's cache actually has, and what may write it.

Twist states one geometry promise for the generic store path, in
`krt_sdk_invoke.h` on `SdkStoreKvDesc`:

    kv_width == heads_kv * head_dim (the cache row is one contiguous K segment)

MLA breaks it by construction: its cache row is a latent vector
(`kv_lora_rank + qk_rope_head_dim`), not H_kv*D. No head count makes those equal,
so the honest statement is not "MLA is unsupported", it is "MLA is not served by
that op" -- twist already has `KRT_OP_FUSED_MLA_KV_WRITE = 19` for it.

This module makes that a gate instead of a comment: a plan declares its face and
its write op, and bootstrap refuses a pair that cannot work. The refusal is the
negative vector -- a latent face handed to `store_kvcache` must fail, a GQA face
must pass, and neither answer depends on us remembering the rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# op numbers as of twist @ 575f74e (krt_op_registry.h)
STORE_KVCACHE = 5
FUSED_MLA_KV_WRITE = 19

_STORE_OPS = {"StoreKvcache": STORE_KVCACHE, "KRT_OP_STORE_KVCACHE": STORE_KVCACHE,
              "FusedMlaKvWrite": FUSED_MLA_KV_WRITE,
              "KRT_OP_FUSED_MLA_KV_WRITE": FUSED_MLA_KV_WRITE}


@dataclass(frozen=True)
class KvFace:
    """A family's cache row, in the family's own terms."""
    latent: int = 0          # elements per row when the row is a latent vector
    heads_kv: int = 0
    head_dim: int = 0
    note: str = ""

    @property
    def is_latent(self) -> bool:
        return self.latent > 0

    @property
    def elems(self) -> int:
        return self.latent if self.is_latent else self.heads_kv * self.head_dim

    def store_kvcache_compatible(self) -> tuple[bool, str]:
        """Can `SdkStoreKvDesc` carry this face at all?"""
        if self.is_latent:
            return False, (f"latent face ({self.latent} elems/row) is not a heads_kv*head_dim "
                           f"row; SdkStoreKvDesc's geometry promise cannot carry it")
        if self.heads_kv <= 0 or self.head_dim <= 0:
            return False, "face declares neither a latent width nor heads_kv*head_dim"
        return True, f"{self.heads_kv}x{self.head_dim} = {self.elems} elems/row"


def face_from_plan(plan: Any) -> KvFace | None:
    raw = getattr(plan, "kv_face", None)
    if not raw:
        return None
    return KvFace(latent=int(raw.get("latent") or 0),
                  heads_kv=int(raw.get("heads_kv") or 0),
                  head_dim=int(raw.get("head_dim") or 0),
                  note=str(raw.get("note", "")))


def kv_face_gate(plan: Any) -> list[str]:
    """Refuse a plan whose declared write op cannot serve its declared face."""
    face = face_from_plan(plan)
    if face is None:
        return []
    op = getattr(plan, "kv_write_op", "") or ""
    if op not in _STORE_OPS:
        return [f"kv_write_op {op!r} is not one of "
                f"{sorted({k for k in _STORE_OPS if k.startswith('KRT_')})}"]
    ok, why = face.store_kvcache_compatible()
    chosen = _STORE_OPS[op]
    if chosen == STORE_KVCACHE and not ok:
        return [f"{op} cannot write this family's cache: {why}. "
                f"Use FusedMlaKvWrite ({FUSED_MLA_KV_WRITE}) or open a new strategy."]
    if chosen == FUSED_MLA_KV_WRITE and not face.is_latent:
        return [f"{op} is the latent-cache writer, but the declared face is "
                f"heads_kv*head_dim ({why}); that is a false claim, use StoreKvcache "
                f"({STORE_KVCACHE})"]
    return []
