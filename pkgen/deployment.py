"""Deployment-level facts: which policy root a variant belongs to.

dense_llm was hardcoded in v0.1; a second policy root (protein_fold) must not
require touching the generator, so root/closure/sub paths and the deployment
symbol are resolved here.  A deployment's public closure is its OWN
contracts/supported_ops.h — the global KrtOpSemantic registry only supplies
family numbers shared across deployments.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .twist import TwistProfile, _strip_comments, _split_top_commas, make_public_op_id

DEPLOY_POLICY = "deploy_policy"


@dataclass(frozen=True)
class DeploymentProfile:
    name: str
    root: Path                       # deploy_policy/<name>
    closure_header: Path             # <root>/contracts/supported_ops.h
    sub_dir: Path                    # <root>/sub

    def exists(self) -> bool:
        return self.closure_header.exists()


def deploy_root(profile: TwistProfile, name: str) -> Path:
    return profile.root / DEPLOY_POLICY / name


def list_deployments(profile: TwistProfile) -> list[str]:
    base = profile.root / DEPLOY_POLICY
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and (p / "contracts").is_dir())


def load_deployment(profile: TwistProfile, name: str) -> DeploymentProfile:
    root = deploy_root(profile, name)
    return DeploymentProfile(name=name, root=root,
                             closure_header=root / "contracts/supported_ops.h",
                             sub_dir=root / "sub")


def parse_closure(path: Path) -> dict[str, int]:
    """KrtOpIdName -> opid, from a deployment's contracts/supported_ops.h.

    Same shape dense_llm uses: `enum class KrtOpId : KrtOpId64 { Name =
    krt_make_op_id_v2(KRT_OP_X, KRT_NS_Y, KRT_DTYPE_Z), ... }` plus
    `kSupportedOps[]` giving the closure order.
    """
    text = _strip_comments(Path(path).read_text(encoding="utf-8"))
    body = re.search(r"enum\s+class\s+KrtOpId\s*:[^{]*\{(.*?)\};", text, re.S)
    if not body:
        raise ValueError(f"{path}: KrtOpId enum not found")
    out: dict[str, int] = {}
    for token in _split_top_commas(body.group(1)):
        m = re.match(r"^(\w+)\s*=\s*krt_make_op_id_v2\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)$",
                     token.strip())
        if not m:
            continue
        out[m.group(1)] = 0  # numbers resolved by the caller against the registry
    listed = re.search(r"kSupportedOps\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if listed:
        order = re.findall(r"KrtOpId::(\w+)", listed.group(1))
        if order:
            out = {k: out.get(k, 0) for k in order}
    return out