"""Twist policy ground-truth reader.

All identity facts (public family numbers, private domain ids, dtype enum,
existing sub-policy prefixes and public closure) are parsed from the twist
tree itself — never hardcoded here.  If a header renumbers a family, the
profile follows and the generator's static_assert baselines move with it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_TWIST_ROOT = Path(__file__).resolve().parents[2] / "twist"


def _strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        cut = line.find("//")
        out.append(line if cut < 0 else line[:cut])
    return "\n".join(out)


def _split_top_commas(body: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur))
    return out


def _parse_enum_values(text: str, enum_name: str) -> dict[str, int]:
    """Parse a C++ enum into name -> ordinal (honours explicit `= N`)."""
    clean = _strip_comments(text)
    m = re.search(r"enum\s+(?:class\s+)?" + re.escape(enum_name) + r"\b[^{]*\{(.*?)\};",
                  clean, re.S)
    if not m:
        raise ValueError(f"enum {enum_name} not found")
    values: dict[str, int] = {}
    nxt = 0
    for token in _split_top_commas(m.group(1)):
        token = token.strip()
        if not token:
            continue
        mm = re.match(r"^([A-Za-z_]\w*)\s*(?:=\s*([0-9u <>|&+()\-]+))?$", token)
        if not mm:
            continue
        name = mm.group(1)
        if mm.group(2) is None:
            val = nxt
        else:
            # `0u`, `1u << 0`, `(1u << 1) | 4u` ...: integers and shifts only
            expr = mm.group(2).replace("u", "").strip()
            if not re.fullmatch(r"[0-9 <>|&+()\-]+", expr):
                raise ValueError(f"enum {enum_name}.{name}: unsupported initializer {mm.group(2)!r}")
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - digits/operators only
        values[name] = val
        nxt = val + 1
    return values


def hex_opid(v: int) -> str:
    return f"0x{v:016X}"


def make_private_op_id(deployment_id: int, slot: int, dtype: int) -> int:
    """Mirror of krt_make_private_op_id (krt_op_id64.h)."""
    return ((((deployment_id & 0xFF) << 24) | (slot & 0x00FFFFFF)) << 32) | (dtype & 0xFF)


def make_public_op_id(family: int, ns: int, dtype: int) -> int:
    return (family << 32) | ((ns & 0xFFFF) << 16) | (dtype & 0xFF)


@dataclass(frozen=True)
class PublicOp:
    enum_name: str      # e.g. "Linear"
    registry_name: str  # e.g. "KRT_OP_LINEAR"
    family: int
    ns: int
    dtype: int
    opid: int


@dataclass
class TwistProfile:
    root: Path
    deps: dict[str, int] = field(default_factory=dict)        # KRT_DEP_* -> id
    dtypes: dict[str, int] = field(default_factory=dict)      # KRT_DTYPE_* -> tag
    namespaces: dict[str, int] = field(default_factory=dict)  # KRT_NS_* -> id
    families: dict[str, int] = field(default_factory=dict)    # KRT_OP_* -> family
    public_ops: list[PublicOp] = field(default_factory=list)  # deployment default set
    sub_policies: dict[str, int] = field(default_factory=dict)  # family -> prefix (0 = none)
    deployment_ns: str = "twist::dense"        # namespace of contracts/supported_ops.h
    policy_flags: dict[str, int] = field(default_factory=dict)  # AttentionPolicyFlag names

    # ── lookups ────────────────────────────────────────────────────────
    def dep(self, name: str) -> int:
        key = name if name.startswith("KRT_DEP_") else f"KRT_DEP_{name}"
        if key not in self.deps:
            raise KeyError(f"unknown deployment id {key}")
        return self.deps[key]

    def dtype(self, name: str) -> int:
        key = name if name.startswith("KRT_DTYPE_") else f"KRT_DTYPE_{name}"
        if key not in self.dtypes:
            raise KeyError(f"unknown dtype tag {key}")
        return self.dtypes[key]

    def ns(self, name: str) -> int:
        key = name if name.startswith("KRT_NS_") else f"KRT_NS_{name}"
        return self.namespaces[key]

    def public_op(self, enum_name: str) -> PublicOp:
        for op in self.public_ops:
            if op.enum_name == enum_name:
                return op
        raise KeyError(f"public op {enum_name!r} not in dense_llm supported_ops.h")

    def family_of(self, opid: int) -> int:
        return (opid >> 32) & 0xFFFFFFFF

    # ── loader ─────────────────────────────────────────────────────────
    @classmethod
    def load(cls, root: str | Path | None = None) -> "TwistProfile":
        root = Path(root) if root is not None else _DEFAULT_TWIST_ROOT
        root = root.resolve()
        if not (root / "sdk" / "include" / "kruntime" / "krt_op_id64.h").exists():
            raise FileNotFoundError(f"{root} does not look like a twist tree")
        prof = cls(root=root)

        id64 = (root / "sdk/include/kruntime/krt_op_id64.h").read_text(encoding="utf-8")
        prof.dtypes = _parse_enum_values(id64, "KrtDtypeTag")

        reg = (root / "sdk/include/kruntime/krt_op_registry.h").read_text(encoding="utf-8")
        prof.families = _parse_enum_values(reg, "KrtOpSemantic")
        prof.deps = _parse_enum_values(reg, "KrtDeploymentId")
        prof.namespaces = (_parse_enum_values(reg, "KrtOpNamespace")
                           if "enum KrtOpNamespace" in reg else {"KRT_NS_TWIST": 0})

        # public closure + identities from dense_llm's supported_ops.h
        sup_path = root / "deploy_policy/dense_llm/contracts/supported_ops.h"
        sup = _strip_comments(sup_path.read_text(encoding="utf-8"))
        ns_match = re.search(r"namespace\s+(twist::\w+)\s*\{", sup)
        if not ns_match:
            raise ValueError("supported_ops.h does not open a namespace twist::<deployment>")
        prof.deployment_ns = ns_match.group(1)
        enum_body = re.search(r"enum\s+class\s+KrtOpId\s*:[^{]*\{(.*?)\};", sup, re.S)
        if not enum_body:
            raise ValueError("KrtOpId enum not found in supported_ops.h")
        for token in _split_top_commas(enum_body.group(1)):
            token = token.strip()
            if not token:
                continue
            mm = re.match(r"^(\w+)\s*=\s*krt_make_op_id_v2\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)$",
                          token)
            if not mm:
                continue
            enum_name, op_reg, ns_reg, dt_reg = mm.groups()
            family = prof.families[op_reg]
            ns = prof.namespaces.get(ns_reg, prof.namespaces.get("KRT_NS_TWIST", 0))
            dt = prof.dtypes[dt_reg]
            prof.public_ops.append(PublicOp(enum_name, op_reg, family, ns, dt,
                                            make_public_op_id(family, ns, dt)))
        listed = re.search(r"kSupportedOps\[\]\s*=\s*\{(.*?)\};", sup, re.S)
        if listed:
            order = re.findall(r"KrtOpId::(\w+)", listed.group(1))
            by_name = {o.enum_name: o for o in prof.public_ops}
            prof.public_ops = [by_name[n] for n in order if n in by_name]

        # attention-policy flag enum (spec.flags must name a real bit)
        apol = (root / "deploy_policy/dense_llm/families/attention_policy.h")
        prof.policy_flags = (_parse_enum_values(apol.read_text(encoding="utf-8"),
                                                "AttentionPolicyFlag")
                             if apol.exists() else {})

        # deployment default set predicates the emitter's static_asserts rely on
        preds = id64 + reg
        for sym in ("krt_ops_unique", "krt_ops_owned_by", "krt_op_is_private",
                    "krt_op_domain", "krt_opid_slot", "krt_op_family",
                    "krt_make_private_op_id"):
            if sym not in preds:
                raise ValueError(f"kruntime headers have no {sym}; "
                                 "the emitted closure cannot be gated")

        # existing family prefixes (collision guard for new variants)
        sub_dir = root / "deploy_policy/dense_llm/families"
        for child in sorted(sub_dir.iterdir()):
            if not child.is_dir() or not (child / "CMakeLists.txt").exists():
                continue
            prefix = 0
            for hdr in child.glob("*_ops.h"):
                txt = _strip_comments(hdr.read_text(encoding="utf-8"))
                pm = re.search(r"constexpr\s+std::uint32_t\s+k\w*Prefix\s*=\s*(\d+)u?\s*;", txt)
                if pm:
                    prefix = int(pm.group(1))
            prof.sub_policies[child.name] = prefix
        return prof


def parse_kv_config(path: str | Path) -> dict[str, str]:
    """Tiny `key value` / `key = value` reader for .graph-style headers."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace("=", " ").split(None, 1)
        out[parts[0]] = parts[1].strip() if len(parts) > 1 else ""
    return out