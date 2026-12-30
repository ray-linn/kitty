"""Bootstrap a NEW policy root: turn an operator inventory into a family plan.

Rule the plan encodes (user-confirmed):
    public closure already has it  -> reuse it, do not generate a private op
    public closure lacks it        -> open a new strategy (new policy root / new
                                      variant), never silently substitute

Nothing here invents families at will: every ATen target in the inventory must
be classified by a hand-written table (`deployments/<name>.yaml`).  An
unclassified target is an error, because a silent default is exactly how a
private op gets generated for something that should have been public.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .twist import TwistProfile, hex_opid, make_public_op_id

# Export residue that appears in every torch.export graph and never computes a
# model op. Enumerated so a plan can opt in by name (`use_default_artifacts`).
DEFAULT_ARTIFACTS = (
    "aten._assert_tensor_metadata.default",   # exporter's own shape assertion
    "aten.to.dtype",                          # dtype plumbing left by export
    "aten.to.dtype_layout",
    "aten.to.device",
    "aten.alias.default",
    "aten.contiguous.default",
)

BUCKETS = ("reuse", "new_public", "plumbing", "export_artifact",
           "needs_template", "unrepresentable", "private_candidate")

REUSE = "reuse"
NEW_PUBLIC = "new_public"
PLUMBING = "plumbing"
ARTIFACT = "export_artifact"
TEMPLATE = "needs_template"
UNREPRESENTABLE = "unrepresentable"
PRIVATE = "private_candidate"


def registry_name(family: str) -> str:
    """LayerNorm -> KRT_OP_LAYER_NORM (twist's registry naming)."""
    out = []
    for i, ch in enumerate(family):
        if ch.isupper() and i and (not family[i - 1].isupper()):
            out.append("_")
        out.append(ch.upper())
    return "KRT_OP_" + "".join(out)


@dataclass
class FamilyDef:
    name: str
    registry: str
    number: int
    members: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class Plan:
    deployment: str
    deployment_symbol: str
    deployment_id: int
    dtype: str
    arch: str
    family_number_base: int
    source_report: str = ""
    reuse: dict[str, str] = field(default_factory=dict)            # target -> closure enum
    new_public: dict[str, tuple[str, str]] = field(default_factory=dict)  # target -> (family, note)
    plumbing: list[str] = field(default_factory=list)
    export_artifact: list[str] = field(default_factory=list)
    needs_template: list[str] = field(default_factory=list)
    unrepresentable: list[str] = field(default_factory=list)
    private_candidate: dict[str, str] = field(default_factory=dict)
    kv_face: dict = field(default_factory=dict)
    kv_write_op: str = ""
    use_default_artifacts: bool = False
    # The checkpoint's geometry, the only place emitted kernel constants may come
    # from (kernel recipes read it; nothing else may hard-code it either).
    geometry: dict = field(default_factory=dict)

    def profile_deps(self) -> dict[str, int]:
        return {self.deployment_symbol: self.deployment_id}

    # ── classification view ────────────────────────────────────────────
    def bucket_of(self, target: str) -> str | None:
        if target in self.reuse:
            return REUSE
        if target in self.new_public:
            return NEW_PUBLIC
        if target in self.plumbing:
            return PLUMBING
        if target in self.export_artifact:
            return ARTIFACT
        if target in self.needs_template:
            return TEMPLATE
        if target in self.unrepresentable:
            return UNREPRESENTABLE
        if target in self.private_candidate:
            return PRIVATE
        return None

    def families(self, profile: "TwistProfile | None" = None,
                 ledger=None) -> list[FamilyDef]:
        """Family numbers for every new public family, stable order.

        Numbering has one issuer: twist's registry. A family twist already has
        takes the registry's number; a family the ledger has seen (another
        deployment minted it) takes the ledger's; only then is a number minted,
        from the registry's tail. `base + i` is the last resort with neither —
        and with neither there is no cross-plan guarantee, which is exactly why
        every real caller passes profile.
        """
        grouped: dict[str, FamilyDef] = {}
        for target, (name, note) in sorted(self.new_public.items()):
            fd = grouped.setdefault(name, FamilyDef(name, registry_name(name), 0, [], note))
            fd.members.append(target)
        out = [grouped[k] for k in sorted(grouped)]
        from .op_ledger import base_from_registry
        base = (base_from_registry(profile.root) if profile is not None
                else self.family_number_base)
        for i, fd in enumerate(out):
            if profile is not None and fd.registry in profile.families:
                fd.number = profile.families[fd.registry]
                continue
            hit = ledger.lookup(fd.name) if ledger is not None else None
            if hit is not None:
                fd.number = hit.number
                continue
            fd.number = base + i
        return out


def load_plan(path: str | Path) -> Plan:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    plan = Plan(
        deployment=raw["deployment"],
        deployment_symbol=raw["deployment_symbol"],
        deployment_id=int(raw["deployment_id"]),
        dtype=raw.get("dtype", "BF16"),
        arch=raw.get("arch", ""),
        family_number_base=int(raw.get("family_number_base", 64)),
        source_report=raw.get("source_report", ""),
        kv_face=raw.get("kv_face") or {},
        kv_write_op=str(raw.get("kv_write_op", "")),
        use_default_artifacts=bool(raw.get("use_default_artifacts")),
        geometry=dict(raw.get("geometry") or {}),
    )
    b = raw["buckets"]

    for target, enum_name in (b.get(REUSE) or {}).items():
        plan.reuse[target] = enum_name

    for target, spec in (b.get(NEW_PUBLIC) or {}).items():
        if isinstance(spec, str):
            plan.new_public[target] = (spec, "")
        else:
            plan.new_public[target] = (spec["family"], spec.get("note", ""))

    plan.plumbing = list(b.get(PLUMBING) or [])
    plan.export_artifact = list(b.get(ARTIFACT) or [])
    plan.needs_template = list(b.get(TEMPLATE) or [])
    plan.unrepresentable = list(b.get(UNREPRESENTABLE) or [])
    for target, spec in (b.get(PRIVATE) or {}).items():
        plan.private_candidate[target] = (spec if isinstance(spec, str)
                                          else spec.get("note", ""))

    return plan


def expand_default_artifacts(plan: Plan, inventory: dict[str, int]) -> list[str]:
    """Opt-in expansion, bounded by the inventory.

    Only targets this graph actually contains are added: a hard-coded list would
    otherwise classify things that are not there, and "classified but absent"
    is the same class of lie as "present but unclassified". Returns what it
    added so the caller can print it instead of acting silently.
    """
    if not plan.use_default_artifacts:
        return []
    added: list[str] = []
    for target in DEFAULT_ARTIFACTS:
        if target in inventory and plan.bucket_of(target) is None:
            plan.export_artifact.append(target)
            added.append(target)
    return added


def check_partition(plan: Plan, inventory: dict[str, int]) -> list[str]:
    """Every inventoried target classified exactly once; nothing invented."""
    errors: list[str] = []
    membership: dict[str, list[str]] = {}
    members = {REUSE: plan.reuse, NEW_PUBLIC: plan.new_public, PLUMBING: plan.plumbing,
               ARTIFACT: plan.export_artifact, TEMPLATE: plan.needs_template,
               UNREPRESENTABLE: plan.unrepresentable, PRIVATE: plan.private_candidate}
    for bucket, table in members.items():
        for target in table:
            membership.setdefault(target, []).append(bucket)

    for target in inventory:
        buckets = membership.get(target)
        if not buckets:
            errors.append(f"unclassified ATen target: {target} (count {inventory[target]})")
        elif len(buckets) > 1:
            errors.append(f"{target} classified twice: {' and '.join(buckets)}")

    for bucket in (plan.reuse, plan.new_public, plan.plumbing, plan.export_artifact,
                   plan.needs_template, plan.unrepresentable, plan.private_candidate):
        for target in bucket:
            if target not in inventory:
                errors.append(f"{target} classified but absent from the inventory")
    return errors


# ── emitters ───────────────────────────────────────────────────────────

def closure_header(plan: Plan, profile: TwistProfile) -> str:
    fams = plan.families()
    lines = [
        f"// Public op closure of the {plan.deployment} policy root (generated by pkgen bootstrap).",
        "// Rule: anything listed here must be reused, never re-generated as a private op.",
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "#include <kruntime/krt_op_id64.h>",
        "#include <kruntime/krt_op_registry.h>",
        "",
        f"namespace twist::{plan.deployment} {{",
        "",
        f"enum class KrtOpId : KrtOpId64 {{",
    ]
    dt = profile.dtype(plan.dtype)
    ns = profile.ns("KRT_NS_TWIST")
    reuse_ops = [profile.public_op(name) for name in sorted(set(plan.reuse.values()))]
    for op in reuse_ops:
        lines.append(f"    {op.enum_name} = {hex_opid(make_public_op_id(op.family, ns, dt))},")
    for fd in fams:
        lines.append(f"    {fd.name} = krt_make_op_id_v2({fd.registry}, KRT_NS_TWIST, "
                     f"KRT_DTYPE_{plan.dtype}),")
    lines += [
        "};",
        "",
        "inline constexpr KrtOpId64 kSupportedOps[] = {",
    ]
    for op in reuse_ops:
        lines.append(f"    static_cast<KrtOpId64>(KrtOpId::{op.enum_name}),")
    for fd in fams:
        lines.append(f"    static_cast<KrtOpId64>(KrtOpId::{fd.name}),")
    lines += [
        "};",
        "",
        "inline constexpr std::size_t kSupportedOpCount =",
        "    sizeof(kSupportedOps) / sizeof(kSupportedOps[0]);",
        "",
        "static_assert(sizeof(kSupportedOps) / sizeof(kSupportedOps[0]) == kSupportedOpCount,",
        '              "kSupportedOps and kSupportedOpCount disagree");',
        "",
        f"}}  // namespace twist::{plan.deployment}",
        "",
    ]
    return "\n".join(lines)


def registry_patch(plan: Plan, profile: TwistProfile) -> str:
    """The lines a human must append to the GLOBAL registry (it is a public API)."""
    used = set(profile.families.values())
    fams = plan.families()
    clashes = [f for f in fams if f.number in used]
    dtype = plan.dtype
    lines = [
        f"// pkgen bootstrap patch for the {plan.deployment} policy root.",
        "// Not applied automatically: KrtOpSemantic / KrtDeploymentId are global",
        "// public identities shared by every deployment, so a human merges these.",
        "",
        "// ---- sdk/include/kruntime/krt_op_registry.h :: KrtDeploymentId ----",
        f"    {plan.deployment_symbol} = {plan.deployment_id},",
        "// (pick the id together with any in-flight branch; the generator only needs",
        "//  it to be stable and unique among KRT_DEP_*)",
        "",
        "// ---- sdk/include/kruntime/krt_op_registry.h :: KrtOpSemantic ----",
    ]
    for fd in fams:
        lines.append(f"    {fd.registry} = {fd.number},  // {fd.name}: "
                     f"{len(fd.members)} ATen target(s)")
    lines += [
        "",
        "// family numbers already taken by the current registry:",
        "//   " + " ".join(f"{k}={v}" for k, v in sorted(profile.families.items(),
                                                      key=lambda kv: kv[1])),
    ]
    if clashes:
        lines += ["", "// !! COLLISION: " + ", ".join(f"{f.name}={f.number}" for f in clashes)]
    lines += [
        "",
        "// ---- deploy_policy/%s/contracts/supported_ops.h ----" % plan.deployment,
        "// (this file is generated complete: out/%s/contracts/supported_ops.h)" % plan.deployment,
        "",
        f"// New ops are BF16-only for now; add other dtypes as F32-verified kernels appear.",
    ]
    return "\n".join(lines) + "\n"


def provisional_header(plan: Plan, profile: TwistProfile | None = None) -> str:
    """Compile-gate stand-in for the registry patch (offline verification only).

    Supplies ONLY names twist does not already declare. Once the patch is merged
    the registry holds them as enum constants, and injecting a second
    `constexpr std::uint32_t KRT_OP_X` is a redeclaration — a stand-in that keeps
    supplying merged names keeps a merged tree from compiling."""
    lines = [
        "// GENERATED by pkgen bootstrap for the offline compile gate ONLY.",
        "// It lets a new policy root's closure header be syntax-checked before the",
        "// global registry patch is merged. Never ship this in a build.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
    ]
    issued = set()
    if profile is not None:
        issued = set(profile.families) | set(profile.deps)
    for name, value in sorted(plan.profile_deps().items()):
        if name in issued:
            continue
        lines.append(f"constexpr std::uint32_t {name} = {value}u;")
    for fd in plan.families():
        if fd.registry in issued:
            continue
        lines.append(f"constexpr std::uint32_t {fd.registry} = {fd.number}u;")
    return "\n".join(lines) + "\n"


def register_text(plan: Plan, profile: TwistProfile, out_dir: Path) -> str:
    fams = plan.families()
    rows = [
        f"{plan.deployment} policy root bootstrap (generated by pkgen)",
        "",
        f"deployment symbol : {plan.deployment_symbol} = {plan.deployment_id}",
        f"architecture      : {plan.arch}",
        f"dtype             : {plan.dtype}",
        f"public closure    : {len(set(plan.reuse.values()))} reused + {len(fams)} new"
        f" = {len(set(plan.reuse.values())) + len(fams)} families",
        "",
        "1) merge the registry patch (human step, global identity):",
        f"   {out_dir}/patches/patch_krt_op_registry.txt",
        "",
        "2) new public families (each needs a real kernel or a documented delegate):",
    ]
    for fd in fams:
        rows.append(f"   {fd.registry:<28} = {fd.number:<4} {fd.name:<14} "
                    f"({len(fd.members)} target)")
        for m in fd.members:
            rows.append(f"       <- {m}")
    rows += [
        "",
        "3) what the policy root must provide before any variant can be generated:",
        "   contracts/supported_ops.h          (this bootstrap emits it)",
        "   sub/sub_policy.h                   (copy dense_llm/sub/sub_policy.h)",
        "   sub/sub_policies.h                 (data table of sub-policies)",
        "   plugin/sub_commands.cpp            (policy -> command fn table)",
        "   CMakeLists.txt                     (TWIST_*_HOST_SOURCES rows)",
        "",
        "4) not yet generated / still open:",
        f"   - private op recipes for: {', '.join(sorted(plan.private_candidate)) or '(none)'}",
        f"   - {len(plan.needs_template)} allocation targets must become planes or init ops",
        f"   - {len(plan.unrepresentable)} data-dependent targets must be lifted out of the graph",
        f"   - {len(plan.export_artifact)} export/mutation artifacts must be functionalized away",
    ]
    return "\n".join(rows) + "\n"


def emit_bootstrap(plan: Plan, profile: TwistProfile, out_dir: str | Path,
                   inventory: dict[str, int]) -> Path:
    out = Path(out_dir)
    (out / "contracts").mkdir(parents=True, exist_ok=True)
    (out / "patches").mkdir(parents=True, exist_ok=True)

    (out / "contracts" / "supported_ops.h").write_text(closure_header(plan, profile),
                                                       encoding="utf-8")
    (out / "patches" / "patch_krt_op_registry.txt").write_text(
        registry_patch(plan, profile), encoding="utf-8")
    (out / "patches" / "pkgen_provisional_ids.h").write_text(
        provisional_header(plan, profile), encoding="utf-8")
    (out / "REGISTER.txt").write_text(register_text(plan, profile, out), encoding="utf-8")

    fams = plan.families(profile)
    manifest = {
        "deployment": plan.deployment,
        "deployment_symbol": plan.deployment_symbol,
        "deployment_id": plan.deployment_id,
        "arch": plan.arch,
        "dtype": plan.dtype,
        "inventory_size": len(inventory),
        "buckets": {
            bucket: sorted(t for t in inventory if plan.bucket_of(t) == bucket)
            for bucket in BUCKETS
        },
        "reused_families": sorted(set(plan.reuse.values())),
        "new_families": [{"name": f.name, "registry": f.registry, "number": f.number,
                          "members": f.members} for f in fams],
    }
    (out / "plan.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    return out