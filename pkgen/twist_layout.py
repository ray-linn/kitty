"""Emit a NEW deployment in twist's 2026-12 layout (one directory per family).

The layout this module targets is the one twist actually builds — nothing here
is our own invention, every file the generator writes has a counterpart in
deploy_policy/<deployment>/:

    contracts/supported_ops.h          the deployment's default op set
    families/CMakeLists.txt            globs families/*/CMakeLists.txt
    families/family_policies.h         the model-family table (one row per family)
    families/<family>/CMakeLists.txt   appends that family's TUs to the host archive
    families/<family>/<f>_ops.h        the family's op closure
    families/<family>/<f>_policy.h     its static AttentionPolicy row
    families/<family>/<f>_commands.cpp its A-side node handler
    families/<family>/qualified.yaml   legacy qualified list (named by the row)
    families/<family>/registry.yaml    declarative registry fragment
    plugin/attention_commands.cpp      policy -> handler binding table

Deliberately NOT emitted: the graph assets. A .graph file is a claim about
topology, and topology comes from the export, not from the inventory table.  The
generated family therefore carries a SEGMENTATION.md naming the blocks and
call_sequence stays empty; the deployment CMakeLists refuses to configure until
the host skeleton exists, so "no graphs yet" cannot turn into a silent half
module.

Naming: new public families borrow twist's registry spelling. The plan's yaml
says `LayerNorm`, twist's registry says `KRT_OP_LAYERNORM` -- those must not
become two numbers, so every family name is resolved against the real registry
first and only the misses get a fresh number.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .op_ledger import OpLedger
from .family_plan import (Plan, registry_name, NEW_PUBLIC, REUSE, PRIVATE)
from .twist import TwistProfile, hex_opid, make_public_op_id

DEPLOYMENTS_DIR = "deploy_policy"


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def family_dir_name(plan: Plan) -> str:
    """The model family's directory: ESMFold -> esmfold."""
    base = plan.arch or plan.deployment
    return re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")


@dataclass(frozen=True)
class OpResolution:
    family: str          # CamelCase name from the plan
    registry: str        # KRT_OP_*
    number: int
    is_new: bool         # False -> twist already mints this number
    members: tuple[str, ...]  # ATen targets that resolve to this family
    source: str = "minted"   # twist_registry | ledger | minted

    @property
    def opid(self) -> int:
        return (self.number << 32) | (0 << 16) | 0x03  # ns=twist, bf16


def resolve_ops(plan: Plan, profile: TwistProfile,
                ledger: OpLedger | None = None) -> tuple[list[OpResolution], list[str]]:
    """Map every plan family onto a registry name, reusing existing numbers.

    Returns (resolutions sorted by name, warnings). Lookup order is
    twist registry -> op ledger -> mint. The first two are reuses: giving an
    existing family a second number puts the same op in two closures under two
    ids, and for the ledger it also collides with another deployment's op that
    happens to sit on the same number.
    """
    warnings: list[str] = []
    grouped: dict[str, list[str]] = {}
    for target, (name, _note) in sorted(plan.new_public.items()):
        grouped.setdefault(name, []).append(target)

    reuse_names = set(plan.reuse.values())
    next_number = plan.family_number_base
    out: list[OpResolution] = []
    for name in sorted(grouped):
        candidates = [registry_name(name), "KRT_OP_" + name.upper(), "KRT_OP_" + snake(name).upper()]
        hit = next((c for c in candidates if c in profile.families), None)
        if hit is not None:
            out.append(OpResolution(name, hit, profile.families[hit], False,
                                    tuple(grouped[name]), "twist_registry"))
            if name in reuse_names:
                warnings.append(
                    f"{name} is both reuse and new_public; it resolves to the existing "
                    f"{hit}={profile.families[hit]} and is emitted once")
            continue
        reg = registry_name(name)
        if reg in {o.registry for o in out}:
            reg = reg + "_T"
        led = ledger.lookup(name) if ledger is not None else None
        if led is not None:
            # Some earlier deployment already minted this family: same op, same
            # number. is_new stays True because twist's registry still has no
            # such symbol -- the human merge is still owed, but only once.
            out.append(OpResolution(name, led.registry, led.number, True,
                                    tuple(grouped[name]), "ledger"))
        else:
            number = ledger.mint(name, reg, plan.deployment) if ledger is not None else next_number
            out.append(OpResolution(name, reg, number, True, tuple(grouped[name]), "minted"))
            next_number = max(next_number, number) + (0 if ledger is not None else 1)
    return out, warnings


def _ns(plan: Plan) -> str:
    # twist::dense::<deployment>，不是 twist::dense：骨架与数据侧接口仍复用
    # dense_llm 那一份（DenseHostPlane / AttentionPolicy 在 twist::dense 与
    # twist::dense::families 下不变），但**本部署自己的算子身份**必须各占一格。
    # 三个部署都往 twist::dense 里塞 KrtOpId / kSupportedOps 时，任何同时包含两包
    # 的 TU 都会撞名重定义 —— 而「同时包含」正是发布前要能做的检查。
    return f"namespace twist::dense::{plan.deployment} {{"


def supported_ops_header(plan: Plan, profile: TwistProfile,
                         ops: list[OpResolution]) -> str:
    reuse = [profile.public_op(n) for n in sorted(set(plan.reuse.values()))]
    lines = [
        f"// {DEPLOYMENTS_DIR}/{plan.deployment}/contracts/supported_ops.h — 本部署的默认算子集。",
        "//",
        "// GENERATED by pkgen bootstrap. 两半的来源不同，改的时候别混：",
        "//   reuse      : twist 公共域名已经发过号，这里只是把它们列进本部署的默认集；",
        "//   new_public : 本部署要新增的公共域，号来自 patches/krt_op_registry.txt，",
        "//                那个补丁是人合并的（全局身份，不由生成器改）。",
        "//",
        "// 每个模型族只能引用 kSupportedOps[i] 或自带私有 opid（krt_make_private_op_id），",
        "// 不允许在自己的闭包里重写一次公共号。",
        "#pragma once",
        "",
        "#include <cstddef>",
        "",
        "#include <kruntime/krt_op_id64.h>",
        "#include <kruntime/krt_op_registry.h>",
        "",
        _ns(plan),
        "enum class KrtOpId : KrtOpId64 {",
    ]
    for op in reuse:
        lines.append(f"    {op.enum_name} = {hex_opid(op.opid)},")
    for r in ops:
        lines.append(f"    {r.family} = krt_make_op_id_v2({r.registry}, KRT_NS_TWIST, "
                     f"KRT_DTYPE_BF16),")
    lines += [
        "};",
        "",
        "inline constexpr KrtOpId64 kSupportedOps[] = {",
    ]
    for op in reuse:
        lines.append(f"    static_cast<KrtOpId64>(KrtOpId::{op.enum_name}),")
    for r in ops:
        lines.append(f"    static_cast<KrtOpId64>(KrtOpId::{r.family}),")
    lines += [
        "};",
        "inline constexpr std::size_t kSupportedOpCount =",
        "    sizeof(kSupportedOps) / sizeof(kSupportedOps[0]);",
        "",
        "static_assert(sizeof(kSupportedOps) / sizeof(kSupportedOps[0]) == kSupportedOpCount,",
        '              "kSupportedOps and kSupportedOpCount disagree");',
        "static_assert(krt_ops_unique(kSupportedOps, kSupportedOpCount),",
        '              "the default op set declares each family once");',
        "",
        f"}}  // namespace twist::dense::{plan.deployment}",
        "",
    ]
    return "\n".join(lines)


def provisional_header(plan: Plan, profile: TwistProfile,
                       ops: list[OpResolution]) -> str:
    """Stand-in for the not-yet-merged registry patch (compile gate only).

    Only names twist does NOT already have go in here. Once the patch is merged the
    registry declares them as enum constants (`KRT_OP_ADD = 44`); a second
    `constexpr std::uint32_t KRT_OP_ADD` injected with -include then collides —
    "redeclared as different kind of entity" — so a stand-in that keeps supplying
    them keeps a merged tree from compiling. What is already issued is not this
    file's to supply: the gate reads the real registry for those.
    """
    have = set(profile.families) | set(profile.deps)
    missing_dep = plan.deployment_symbol not in have
    missing_ops = [r for r in ops if r.is_new and r.registry not in have]
    lines = [
        "// GENERATED by pkgen bootstrap: offline compile gate ONLY.",
        "// Supplies ONLY the KRT_OP_* / KRT_DEP_* names twist does not have yet, so a",
        "// typo in the generated headers fails here instead of after the merge.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
    ]
    if not missing_dep and not missing_ops:
        lines += ["// Nothing to supply: twist's registry already carries every name this",
                  "// deployment needs. Re-supplying them would redeclare the enum constants.",
                  ""]
        return "\n".join(lines)
    if missing_dep:
        lines.append(f"constexpr std::uint32_t {plan.deployment_symbol} = {plan.deployment_id}u;")
    for r in missing_ops:
        lines.append(f"constexpr std::uint32_t {r.registry} = {r.number}u;")
    return "\n".join(lines) + "\n"


def registry_patch(plan: Plan, profile: TwistProfile, ops: list[OpResolution]) -> str:
    new = [r for r in ops if r.is_new]
    reused = [r for r in ops if not r.is_new]
    lines = [
        f"// pkgen bootstrap patch for {DEPLOYMENTS_DIR}/{plan.deployment}.",
        "// 不自动应用：KrtDeploymentId / KrtOpSemantic 是全局公共身份，由人合并。",
        "",
        "// ---- sdk/include/kruntime/krt_op_registry.h :: KrtDeploymentId ----",
        f"    {plan.deployment_symbol} = {plan.deployment_id},",
        "",
        "// ---- sdk/include/kruntime/krt_op_registry.h :: KrtOpSemantic ----",
    ]
    for r in new:
        lines.append(f"    {r.registry} = {r.number},  // {r.family}: "
                     f"{len(r.members)} ATen target(s)")
    if not new:
        lines += ["    // (no new numbers needed: every family already has one)"]
    lines += [
        "",
        f"// numbers already taken (reused, NOT re-emitted): {' '.join(f'{r.registry}={r.number}' for r in reused) or '(none)'}",
        "",
        "// 现有号（改之前先确认没有在途分支占用同一号）：",
        "//   " + " ".join(f"{k}={v}" for k, v in sorted(profile.families.items(),
                                                      key=lambda kv: kv[1]))[:2000],
    ]
    return "\n".join(lines) + "\n"


def families_cmake(plan: Plan) -> str:
    return (
        f"# {DEPLOYMENTS_DIR}/{plan.deployment}/families/CMakeLists.txt — 族目录自动发现。\n"
        "#\n"
        "# 每个 families/<variant>/ 自带 CMakeLists.txt，把自己的 TU 追加进本部署的 host\n"
        "# archive。加一个族 = 加一个目录；本文件不点任何族名（GENERATED 同 dense_llm 口径）。\n"
        "file(GLOB _fam_dirs LIST_DIRECTORIES true CONFIGURE_DEPENDS\n"
        '    "${CMAKE_CURRENT_SOURCE_DIR}/*")\n'
        "foreach(_dir IN LISTS _fam_dirs)\n"
        '    if(NOT IS_DIRECTORY "${_dir}" OR NOT EXISTS "${_dir}/CMakeLists.txt")\n'
        "        continue()\n"
        "    endif()\n"
        '    get_filename_component(_name "${_dir}" NAME)\n'
        '    add_subdirectory("${_dir}" "${CMAKE_CURRENT_BINARY_DIR}/${_name}")\n'
        "endforeach()\n"
    )


def family_ops_header(plan: Plan, profile: TwistProfile, fam: str,
                      ops: list[OpResolution]) -> str:
    reuse = [profile.public_op(n) for n in sorted(set(plan.reuse.values()))]
    total = len(reuse) + len(ops)
    camel = "".join(part.capitalize() for part in fam.split("_"))
    lines = [
        f"// {fam}/{fam}_ops.h — 该模型族的 op 闭包（GENERATED by pkgen bootstrap）。",
        "//",
        "// 闭包只做两件事：引用本部署默认集里的项（kSupportedOps[i]），或自带私有 opid。",
        "// 这里全是前者——规划表把这 %d 个 ATen 目标都归到了公共域；私有那一格" % total,
        "// （private_candidate）还没有 recipe，所以没有进闭包，见文件末尾。",
        "#pragma once",
        "",
        "#include <cstddef>",
        "",
        "#include <kruntime/krt_op_id64.h>",
        "#include <kruntime/krt_op_registry.h>",
        "",
        f'#include "../../contracts/supported_ops.h"',
        "",
        f"namespace twist::dense::families::{fam} {{",
        "",
        # 默认集住在 twist::dense::<deployment>：三包同处一个 TU 时各自的
        # kSupportedOps 才不撞名。族闭包用 using 把本部署那一份引进来。
        f"using ::twist::dense::{plan.deployment}::kSupportedOps;",
        f"using ::twist::dense::{plan.deployment}::kSupportedOpCount;",
        "",
        f"inline constexpr KrtOpId64 k{camel}Ops[] = {{",
    ]
    idx = 0
    for op in reuse:
        lines.append(f"    kSupportedOps[{idx}],   // {op.enum_name}")
        idx += 1
    for r in ops:
        lines.append(f"    kSupportedOps[{idx}],   // {r.family}")
        idx += 1
    lines += [
        "};",
        f"inline constexpr std::size_t k{camel}OpCount =",
        f"    sizeof(k{camel}Ops) / sizeof(k{camel}Ops[0]);",
        "",
        f'static_assert(k{camel}OpCount == {total},',
        f'              "the {fam} closure must name exactly the default op set");',
        f"static_assert(krt_ops_unique(k{camel}Ops, k{camel}OpCount),",
        f'              "the {fam} closure declares each family once");',
        f"static_assert(k{camel}OpCount == kSupportedOpCount,",
        '              "closure and default set drifted apart");',
        "",
    ]
    priv = [t for t in plan.private_candidate]
    if priv:
        lines += [
            "// private_candidate 还没有 recipe，这里只留号不放进闭包：",
            "//   " + ", ".join(sorted(priv)),
            f"//   slot 从 0x100 起（同 dense_llm 的 qk_norm 前缀惯例），recipe 落地后再进闭包。",
            "",
        ]
    lines += [f"}} // namespace twist::dense::families::{fam}", ""]
    return "\n".join(lines)


def family_policy_header(plan: Plan, fam: str) -> str:
    camel = "".join(part.capitalize() for part in fam.split("_"))
    head = (
        "// {fam}/{fam}_policy.h — 该模型族的静态策略行（GENERATED by pkgen bootstrap）。\n"
        "//\n"
        "// 它是 families/family_policies.h 里的一行（模型族半边；attention 族那半边在\n"
        "// families/attention_policies.h，由 arch 表的 attn_kind 选）。\n"
        "//\n"
        "// call_sequence 现在是空的：图资产还没有生成（见 graphs/SEGMENTATION.md）。\n"
        "// 空序列不是「跑一遍就懂」，是「还没有拓扑」——装载期会因为没图而拒绝启动。\n"
        "#pragma once\n"
        "\n"
        "// 数据侧接口没有共享的家：本部署拿的是 families/attention_policy.h 的带指纹副本\n"
        "// （见 REGISTER.md 的债）。include 走相对路径是因为它就在本部署的 families/ 里；\n"
        "// 副本头里写着源文件 sha256，pkgen check-contract 能判出哪份旧了。\n"
        '#include "../attention_policy.h"\n'
        '#include "{fam}_ops.h"\n'
        "\n"
        "#include <cstdint>\n"
        "\n"
        "namespace twist::dense::families::{fam} {{\n"
        "\n"
        'inline constexpr const char* k{camel}Claims[] = {{"{arch}"}};\n'
        "\n"
        "inline constexpr const char* k{camel}CallSequence[] = {{\n"
        "    // 图资产未生成：这里必须是真的 .graph 路径，加载器不会替你猜。\n"
        "}};\n"
        "\n"
        "inline constexpr ::twist::dense::families::AttentionPolicy kPolicy = {{\n"
        '    "{fam}",\n'
        "    k{camel}Claims, sizeof(k{camel}Claims) / sizeof(k{camel}Claims[0]),\n"
        "    k{camel}CallSequence, 0u,\n"
        "    k{camel}Ops, k{camel}OpCount,\n"
        '    "families/{fam}/qualified.yaml",\n'
        "    ::twist::dense::families::kAttentionPolicyFlagNone,\n"
        "    0u,   // seat_head_dim: 0 = 任意\n"
        "}};\n"
        "\n"
        "void {fam}_command(void* plane, std::uint32_t tpl, std::uint32_t node,\n"
        "                  std::uint32_t family, const void* binding, void* out_cmd);\n"
        "\n"
        "}} // namespace twist::dense::families::{fam}\n"
    )
    return head.format(fam=fam, camel=camel, arch=plan.arch)


def family_commands_cpp(plan: Plan, fam: str, ops: list[OpResolution]) -> str:
    cases = []
    for r in ops:
        cases += [
            f"    case {r.registry}:",
            f'        p.refuse_family(node, family);   // {r.family}: 没有 descriptor 面',
            "        return;",
        ]
    body = "\n".join(cases)
    return (
        f"// {fam}/{fam}_commands.cpp — 该族的 A 侧节点处理（GENERATED by pkgen bootstrap）。\n"
        "//\n"
        "// 唯一把图节点的 SDK family 变成一个 host command 的地方。骨架替它服务的那些族\n"
        "// 直接委派给 DenseHostPlane 的描述符构造；还没有 descriptor 面的族在命令期就\n"
        "// 拒绝——装载不是一次静默的错误答案（同 dense_llm 的 gpt_neox_commands.cpp 口径）。\n"
        f'#include "{fam}_policy.h"\n'
        "\n"
        "#include <plugin/dense_host_plane.h>\n"
        "\n"
        "#include <kruntime/krt_op_registry.h>\n"
        "\n"
        "#include <string>\n"
        "\n"
        f"namespace twist::dense::families::{fam} {{\n"
        "\n"
        f"void {fam}_command(void *plane, std::uint32_t tpl, std::uint32_t node,\n"
        "                      std::uint32_t family, const void *binding, void *out_cmd) {\n"
        "    (void)binding;\n"
        "    auto &p = *static_cast<host::DenseHostPlane *>(plane);\n"
        "    auto *cmd = static_cast<::twist::fiber::HostNodeCommand *>(out_cmd);\n"
        "    switch (family) {\n"
        "    case KRT_OP_LINEAR:\n"
        "        *cmd = p.linear_command(tpl, node);\n"
        "        return;\n"
        f"{body}\n"
        "    default:\n"
        "        p.refuse_family(node, family);\n"
        "    }\n"
        "}\n"
        "\n"
        f"}} // namespace twist::dense::families::{fam}\n"+""
    )


def family_cmake(plan: Plan, fam: str) -> str:
    target = f"twist_{plan.deployment}_host"
    return (
        f"# {DEPLOYMENTS_DIR}/{plan.deployment}/families/{fam}/CMakeLists.txt — 该族的 TU 追加\n"
        f"# 进本部署的 host archive（GENERATED by pkgen bootstrap）。\n"
        f"target_sources({target} PRIVATE\n"
        f'    "${{CMAKE_CURRENT_SOURCE_DIR}}/{fam}_commands.cpp")\n'
    )


def family_policies_header(plan: Plan, fam: str) -> str:
    camel = "".join(part.capitalize() for part in fam.split("_"))
    return (
        f"// {DEPLOYMENTS_DIR}/{plan.deployment}/families/family_policies.h — 模型族策略表\n"
        "//（GENERATED by pkgen bootstrap）。\n"
        "//\n"
        "// 加一个族 = 加一个目录 + 这里一行；骨架不改。\n"
        "#pragma once\n"
        "\n"
        "#include <cstddef>\n"
        "\n"
        f'#include "{fam}/{fam}_policy.h"\n'
        "\n"
        f"namespace twist::{plan.deployment}::families {{\n"
        "\n"
        "inline const families::AttentionPolicy* const* family_policy_table(\n"
        "    std::size_t& count) noexcept\n"
        "{\n"
        "    static const families::AttentionPolicy* const kTable[] = {\n"
        f"        &{fam}::kPolicy,\n"
        "    };\n"
        "    count = sizeof(kTable) / sizeof(kTable[0]);\n"
        "    return kTable;\n"
        "}\n"
        "\n"
        f"}} // namespace twist::dense::families\n"+""
    )


def plugin_commands_cpp(plan: Plan, fam: str) -> str:
    camel = "".join(part.capitalize() for part in fam.split("_"))
    return (
        f"// {DEPLOYMENTS_DIR}/{plan.deployment}/plugin/attention_commands.cpp 的 GENERATED 版本\n"
        "//（GENERATED by pkgen bootstrap）。\n"
        "//\n"
        "// 注册点的第二半：策略 → 处理函数。数据半边在 families/family_policies.h；\n"
        "// 这里没有的 policy 在命令期被拒绝，而不是被静默误解成别的族。\n"
        "#include <families/family_policies.h>\n"
        "\n"
        f'#include <families/{fam}/{fam}_policy.h>\n'
        "\n"
        "#include <plugin/dense_host_plane.h>\n"
        "\n"
        "#include <cstdint>\n"
        "#include <stdexcept>\n"
        "#include <string>\n"
        "\n"
        f"namespace twist::{plan.deployment}::families {{\n"
        "namespace {\n"
        "\n"
        "using CommandFn = void (*)(void *plane, std::uint32_t tpl, std::uint32_t node,\n"
        "                           std::uint32_t family, const void *binding, void *out_cmd);\n"
        "\n"
        "struct Entry {\n"
        "    const AttentionPolicy *policy;\n"
        "    CommandFn command;\n"
        "};\n"
        "\n"
        "const Entry kPolicies[] = {\n"
        f"    {{&{fam}::kPolicy, &{fam}::{fam}_command}},\n"
        "};\n"
        "\n"
        "} // namespace\n"
        "\n"
        "void attention_build_command(const AttentionPolicy &policy,\n"
        "                       host::DenseHostPlane &plane,\n"
        "                       std::uint32_t tpl, std::uint32_t node,\n"
        "                       std::uint32_t family, const DenseNodeBinding *binding,\n"
        "                       void *out_cmd) {\n"
        "    for (const Entry &entry : kPolicies) {\n"
        "        if (entry.policy == &policy) {\n"
        "            entry.command(&plane, tpl, node, family, binding, out_cmd);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        '    throw std::runtime_error(std::string("' + plan.deployment +
        ': no handler for policy \'") +\n'
        '                             (policy.name != nullptr ? policy.name : "?") + "\'");\n'
        "}\n"
        "\n"
        f"}} // namespace twist::dense::families\n"+""
    )


def deployment_cmake(plan: Plan) -> str:
    return (
        f"# {DEPLOYMENTS_DIR}/{plan.deployment}/CMakeLists.txt — 本部署根的骨架（GENERATED）。\n"
        "#\n"
        "# 只装族：host 骨架（walker 接线、settings/registry 拷贝、cublasLt）没有生成。\n"
        "# 在它落地之前这里显式拒绝配置——半个链接的模块比配置失败难查得多。\n"
        f"if(NOT TARGET twist_{plan.deployment}_host)\n"
        f'    message(FATAL_ERROR "'
        f'{plan.deployment}: host archive twist_{plan.deployment}_host 不存在；'
        '族包先落地，骨架后接")\n'
        "endif()\n"
        "\n"
        "add_subdirectory(families)\n"
    )


def registry_yaml(plan: Plan, fam: str) -> str:
    return (
        f"# {fam}/registry.yaml — 声明式注册片段（GENERATED by pkgen bootstrap）。\n"
        "# 由父 CMake 部署到 <build>/settings/registry/models.d/，与 models.yaml 合并。\n"
        "schema_version: 1\n"
        f"policy: {plan.deployment}\n"
        "\n"
        "models:\n"
        "  - id: " + fam + "\n"
        f"    policy: {plan.deployment}\n"
        f"    family: {fam}\n"
        "    match:\n"
        "      architectures:\n"
        f"        - {plan.arch}\n"
        "    plugin: default\n"
        "    graph: default\n"
        '    notes: "generated family row; graphs pending (see graphs/SEGMENTATION.md)"\n'
    )


def qualified_yaml(plan: Plan, fam: str) -> str:
    return (
        f"# {fam}/qualified.yaml — 旧格式的合格模型清单（GENERATED）。\n"
        f"# 族准入现在走声明式注册（registry.yaml）；本文件保留是因为策略行要点它的路径。\n"
        "qualified:\n"
    )


def segmentation_md(plan: Plan, ops: list[OpResolution]) -> str:
    new = [r for r in ops if r.is_new]
    lines = [
        f"# {family_dir_name(plan)} 图分段计划（未生成）",
        "",
        "图资产不是从清单表推出来的，是从导出的 ATen 图推出来的。当前状态：",
        "",
        "- `kPolicy.call_count == 0`：加载期会因为「没有图」而拒绝启动，而不是跑一半。",
        f"- 缺口：{len(new)} 个族号需要先合并 `patches/krt_op_registry.txt`，",
        "  否则这些 `KRT_OP_*` 名字在本部署里不存在。",
        "",
        "## 分段要解决的硬约束",
        "",
        "| 约束 | 数值 | 出处 |",
        "|---|---|---|",
        "| 单图节点上限 | 16 | `kernel/twist/graph_limits.h` KRT_DAG_MAX_NODES |",
        "| 单图边上限 | 16 | 同上 KRT_DAG_MAX_EDGES |",
        "| 每图模板数 | 2 | `kernel/twist/program_types.h` KRT_PROGRAM_MAX_TEMPLATES |",
        "",
        "ESMFold 的导出图有数千节点，所以它一个图装不下：`call_sequence` 必须是**一串**图，",
        "每个图 ≤16 节点、≤2 模板。这就把\"生成族\"变成了\"生成分段\"：先按块边界切",
        "（embedding / trunk ×N / IPA / structure module / heads），再在每个块内按 16 节点切，",
        "切点必须是张量生命周期的边界（跨段传递的只有 plane 槽，不是中间张量）。",
        "",
        "## 待办顺序",
        "",
        "1. 合并注册补丁，让上面那 " + str(len(new)) + " 个号真的存在；",
        "2. 写分段器（导出图 → 每段 ≤16 节点的 .graph 序列），产物用",
        "   `devtool/callgraph --check` 复核（DSL 是图的唯一前端，生成器不另立格式）；",
        "3. 段内节点绑到 `kSupportedOps[i]` 或私有 opid，`bind` 只写槽引用，不写形状。",
        "",
    ]
    return "\n".join(lines)


def register_md(plan: Plan, profile: TwistProfile, ops: list[OpResolution],
                inventory: dict[str, int]) -> str:
    reuse = sorted(set(plan.reuse.values()))
    new = [r for r in ops if r.is_new]
    reused = [r for r in ops if not r.is_new]
    fam = family_dir_name(plan)
    lines = [
        f"# {plan.deployment} 的 twist 布局产出（GENERATED by pkgen bootstrap）",
        "",
        f"- 部署：`{DEPLOYMENTS_DIR}/{plan.deployment}/`（{plan.deployment_symbol}={plan.deployment_id}）",
        f"- 模型族：`families/{fam}/`（一行策略，两个注册点）",
        f"- ATen 目标：{len(inventory)}；复用公共 {len(reuse)} 个族，"
        f"新增公共 {len(ops)} 个族（其中 {len(new)} 个要新号，{len(reused)} 个已有号）",
        "",
        "## 落下后必须做的三件事（都不由生成器做）",
        "",
        "1. 合并 `patches/krt_op_registry.txt`（全局身份，人工）：",
    ]
    for r in new:
        lines.append(f"   - `{r.registry} = {r.number}` ({r.family})")
    lines += [
        "",
        "2. 把 `deploy_policy/CMakeLists.txt` 的部署选择指向本目录，并落地 host 骨架",
        "   （walker 接线 / settings 拷贝）。骨架没落地前本部署根的 CMakeLists 会显式拒绝配置。",
        "",
        "3. 生成图资产（见 `families/" + fam + "/graphs/SEGMENTATION.md`）。",
        "",
    ]
    if plan.kv_face:
        from .kv_face import face_from_plan
        face = face_from_plan(plan)
        ok, why = face.store_kvcache_compatible()
        lines += [
            "",
            "## KV 面（这份计划最容易被含糊过去的一格）",
            "",
            f"- 缓存一行：{'latent ' + str(face.latent) if face.is_latent else why} 元素",
            f"- `heads_kv*head_dim` = {face.heads_kv}x{face.head_dim} = "
            f"{face.heads_kv * face.head_dim}；latent = {face.latent}",
            f"- `SdkStoreKvDesc` 的 kv_width 几何承诺：{'可以承载' if ok else '无法承载（' + why + '）'}",
            f"- 写 cache 只能走 `{plan.kv_write_op}`；走 `StoreKvcache` 会被 "
            "`pkgen` 的 kv_face_gate 拒（见 tests/test_kv_face.py 的负向量）",
        ]
    lines += [
        "",
        "## 已知债（生成器不假装已解决）",
        "",
        "- 数据侧接口（`AttentionPolicy`、`attention_policy.h`）没有共享的家：本部署拿的是",
        "  `families/attention_policy.h` 的**带指纹副本**，头部记 `source sha256`。副本会漂，",
        "  所以判据是 `pkgen check-contract --deploy-policy <out>/deploy_policy --deployment "
        + plan.deployment + "`：",
        "  指纹不符即 STALE（退出码 1），重跑 bootstrap 覆盖。把它提到公共位置之前，",
        "  这债由这条命令兜着，不由记忆兜着。",
        "",
        "## 已经复用现有号的族（不许再发一次）",
        "",
    ]
    for r in reused:
        lines.append(f"- `{r.registry} = {r.number}` ({r.family}：{', '.join(r.members)})")
    if not reused:
        lines.append("- （无）")
    lines += [
        "",
        "## 未进入闭包的",
        "",
        f"- needs_template {len(plan.needs_template)}：先变成 plane 或 init 期算子",
        f"- unrepresentable {len(plan.unrepresentable)}：必须在图外提升",
        f"- export_artifact {len(plan.export_artifact)}：functionalize 掉",
        f"- plumbing {len(plan.plumbing)}：视图处理，无 kernel",
        f"- private_candidate {len(plan.private_candidate)}：recipe 未写",
        "",
    ]
    return "\n".join(lines)


def emit_twist_layout(plan: Plan, profile: TwistProfile, out_dir: str | Path,
                      inventory: dict[str, int], ledger: OpLedger | None = None) -> Path:
    out = Path(out_dir)
    dep = out / DEPLOYMENTS_DIR / plan.deployment
    fam = family_dir_name(plan)
    ops, warnings = resolve_ops(plan, profile, ledger)

    (dep / "contracts").mkdir(parents=True, exist_ok=True)
    (dep / "families" / fam / "graphs").mkdir(parents=True, exist_ok=True)
    (dep / "plugin").mkdir(parents=True, exist_ok=True)
    (out / "patches").mkdir(parents=True, exist_ok=True)

    (dep / "contracts" / "supported_ops.h").write_text(
        supported_ops_header(plan, profile, ops), encoding="utf-8")
    (dep / "CMakeLists.txt").write_text(deployment_cmake(plan), encoding="utf-8")
    (dep / "families" / "CMakeLists.txt").write_text(families_cmake(plan), encoding="utf-8")
    # 数据侧接口的带指纹副本：接口本身住在 dense_llm/families，没有共享的家。抄一份是债，
    # 但抄的时候把源文件 sha256 写进头里，`pkgen check-contract` 就能判出哪份旧了 —— 这比
    # "两份看起来一样"强，也比"靠相对路径够过去"可移植（out/ 里的包不在 twist 树里）。
    contract_src = profile.root / "deploy_policy/dense_llm/families/attention_policy.h"
    if not contract_src.exists():
        raise FileNotFoundError(f"twist tree has no {contract_src}")
    contract_text = contract_src.read_text(encoding="utf-8")
    contract_sha = hashlib.sha256(contract_text.encode("utf-8")).hexdigest()
    banner = (
        "// COPIED by pkgen from deploy_policy/dense_llm/families/attention_policy.h\n"
        f"// source sha256 = {contract_sha}\n"
        "// DEBT: two copies of the data-side interface exist. `pkgen check-contract`\n"
        "// compares this fingerprint with the source and fails on drift -- until the\n"
        "// interface gets a shared home (sdk or modules), this is the cheapest honest guard.\n"
        "\n"
    )
    (dep / "families" / "attention_policy.h").write_text(banner + contract_text,
                                                        encoding="utf-8")
    (dep / "families" / "family_policies.h").write_text(
        family_policies_header(plan, fam), encoding="utf-8")
    (dep / "families" / fam / f"{fam}_ops.h").write_text(
        family_ops_header(plan, profile, fam, ops), encoding="utf-8")
    (dep / "families" / fam / f"{fam}_policy.h").write_text(
        family_policy_header(plan, fam), encoding="utf-8")
    (dep / "families" / fam / f"{fam}_commands.cpp").write_text(
        family_commands_cpp(plan, fam, ops), encoding="utf-8")
    (dep / "families" / fam / "CMakeLists.txt").write_text(
        family_cmake(plan, fam), encoding="utf-8")
    (dep / "families" / fam / "qualified.yaml").write_text(
        qualified_yaml(plan, fam), encoding="utf-8")
    (dep / "families" / fam / "registry.yaml").write_text(
        registry_yaml(plan, fam), encoding="utf-8")
    (dep / "families" / fam / "graphs" / "SEGMENTATION.md").write_text(
        segmentation_md(plan, ops), encoding="utf-8")
    (dep / "plugin" / "attention_commands.cpp").write_text(
        plugin_commands_cpp(plan, fam), encoding="utf-8")

    (out / "patches" / "krt_op_registry.txt").write_text(
        registry_patch(plan, profile, ops), encoding="utf-8")
    (out / "patches" / "pkgen_provisional_ids.h").write_text(
        provisional_header(plan, profile, ops), encoding="utf-8")
    (out / "REGISTER.md").write_text(
        register_md(plan, profile, ops, inventory), encoding="utf-8")

    manifest = {
        "deployment": plan.deployment,
        "layout": "twist-2026-12",
        "deployment_symbol": plan.deployment_symbol,
        "deployment_id": plan.deployment_id,
        "family": fam,
        "arch": plan.arch,
        "inventory_size": len(inventory),
        "ops": [
            {"family": r.family, "registry": r.registry, "number": r.number,
             "is_new": r.is_new, "members": list(r.members)}
            for r in ops
        ],
        "new_numbers": [r.registry for r in ops if r.is_new],
        "reused_numbers": {r.registry: r.number for r in ops if not r.is_new},
        "warnings": warnings,
        "contract_copy": {"source": "deploy_policy/dense_llm/families/attention_policy.h",
                          "sha256": contract_sha},
    }
    (out / "plan.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    return out


def check_contract_copy(dep_dir: str | Path, profile: TwistProfile) -> tuple[bool, str]:
    """Compare the copied data-side interface against its source by fingerprint.

    The copy is a debt (see REGISTER.md); the fingerprint is what makes the debt
    judgeable. Returns (ok, message) and never raises for a stale copy -- a stale
    copy is a fact to report, not an exception.
    """
    copy_path = Path(dep_dir) / "families" / "attention_policy.h"
    if not copy_path.exists():
        return False, f"missing contract copy: {copy_path}"
    text = copy_path.read_text(encoding="utf-8")
    m = re.search(r"source sha256 = ([0-9a-f]{64})", text)
    if not m:
        return False, f"contract copy has no fingerprint banner: {copy_path}"
    recorded = m.group(1)
    src = profile.root / "deploy_policy/dense_llm/families/attention_policy.h"
    if not src.exists():
        return False, f"twist tree has no source contract: {src}"
    actual = hashlib.sha256(src.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if recorded != actual:
        return False, (f"contract copy is stale: banner says {recorded[:12]}, "
                       f"source is {actual[:12]} -- regenerate the deployment")
    return True, f"contract copy matches its source ({recorded[:12]})"
