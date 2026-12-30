"""pkgen command line.

  python -m pkgen.cli discover [--out out/discovery_report.json]
  python -m pkgen.cli generate --spec specs/qk_norm.yaml [--out out] [--twist ../twist]
  python -m pkgen.cli verify   --spec specs/qk_norm.yaml [--out out] [--twist ../twist]
  python -m pkgen.cli bootstrap --plan deployments/protein_fold.yaml [--out out/protein_fold]

`discover` runs the torch.export front end over the bundled tiny Qwen3-style
model and writes the GapRecords.  `generate` emits the Private Op Package.
`verify` runs the host gates (header compile + real graph_loader accept and
refuse) on the emitted package.  `bootstrap` turns an operator inventory into a
family plan for a NEW policy root (public closure + registry patch + report).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .spec import load_spec
from .twist import TwistProfile

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TWIST = PKG_ROOT.parent / "twist"
DEFAULT_OUT = PKG_ROOT / "out"


def cmd_discover(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(PKG_ROOT / "examples"))
    from tiny_model import example_model
    from .atengraph import export_graph, to_dict
    from .discovery import discover

    model, inputs = example_model()
    graph = export_graph(model, inputs)
    result = discover(graph)
    report = {"atengraph": to_dict(graph), "discovery": result.to_dict()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"atengraph: {len(graph.nodes)} call_function nodes")
    print(f"matched public families: {len(result.matched)}")
    for g in result.gaps:
        print(f"gap: {g.pattern} ({len(g.body_nodes)} body, {len(g.prep_nodes)} prep) "
              f"-> recipe {g.suggested_recipe or '?'}")
    print(f"plumbing: {len(result.plumbing)}  unconsumed: {len(result.unconsumed)}")
    print(f"report -> {out}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    profile = TwistProfile.load(args.twist)
    spec = load_spec(args.spec)
    from .emit import generate

    manifest = generate(spec, profile, args.out)
    op = manifest["private_ops"][0]
    print(f"variant {manifest['variant']} prefix {manifest['prefix']} -> {args.out}")
    for c in manifest["closure"]:
        print(f"  closure: {c['opid']}  {c['label']}{'  (private)' if c['private'] else ''}")
    print(f"  private op: {op['name']} slot={op['slot']} family={op['family']}")
    print(f"  files: {len(manifest['files'])}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    profile = TwistProfile.load(args.twist)
    spec = load_spec(args.spec)
    from .validate import Validator

    out = Path(args.out)
    v = Validator(profile, out, out / "_gate")
    failures = 0

    r = v.check_ops_header(spec.variant)
    print(f"[{'OK' if r.ok else 'FAIL'}] compile {spec.variant}_ops.h")
    if not r.ok:
        failures += 1
        print(r.err[-2000:])

    r = v.check_policy_header(spec.variant)
    print(f"[{'OK' if r.ok else 'FAIL'}] compile {spec.variant}_policy.h")
    if not r.ok:
        failures += 1
        print(r.err[-2000:])

    exe, r = v.build_gate(spec.variant)
    print(f"[{'OK' if exe else 'FAIL'}] build graph_gate ({spec.variant})")
    if exe is None:
        failures += 1
        print(r.err[-2000:])
        return 1

    sub = out / "dense_llm" / "families" / spec.variant
    for role in spec.graph.names:
        g = sub / "graphs" / f"graph_{role}.graph"
        r = v.run_gate(exe, "parse", g)
        print(f"[{'OK' if r.ok else 'FAIL'}] graph_loader accepts graph_{role}.graph"
              f"{'' if r.ok else ': ' + r.out.strip()}")
        failures += 0 if r.ok else 1
        r2 = v.run_gate(exe, "parse-public", g)
        refused = (not r2.ok) and ("0x" in r2.out)
        print(f"[{'OK' if refused else 'FAIL'}] graph_loader refuses graph_{role}.graph "
              f"under public-only closure with hex identity")
        failures += 0 if refused else 1

    # CUDA compile gates (compile only; never executed — no GPU needed)
    op_name = spec.private_ops[0].name
    r = v.check_cuda_kernel(spec.variant, op_name)
    if r is None:
        print("[SKIP] nvcc compile " + op_name + ".cu (no nvcc / CUDA headers found)")
    else:
        print(f"[{'OK' if r.ok else 'FAIL'}] nvcc -c {op_name}.cu -> {spec.variant}_{op_name}.o"
              f"{'' if r.ok else ': ' + r.err[-2000:]}")
        failures += 0 if r.ok else 1
    r = v.check_commands_tu(spec.variant)
    if r is None:
        print("[SKIP] g++ -fsyntax-only " + spec.variant + "_commands.cpp (no CUDA headers found)")
    else:
        print(f"[{'OK' if r.ok else 'FAIL'}] compile {spec.variant}_commands.cpp "
              f"(C++20 host TU, CUDA headers on include path)"
              f"{'' if r.ok else ': ' + r.err[-2000:]}")
        failures += 0 if r.ok else 1
    print("verify:", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


def cmd_bootstrap(args: argparse.Namespace) -> int:
    from .family_plan import check_partition, emit_bootstrap, load_plan

    profile = TwistProfile.load(args.twist)
    plan = load_plan(args.plan)
    report_path = Path(args.report or plan_source(plan))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    inventory = report.get("targets") or report["discovery"]["targets"]

    from .family_plan import expand_default_artifacts
    from .kv_face import kv_face_gate

    for target in expand_default_artifacts(plan, inventory):
        print(f"artifact (by use_default_artifacts): {target}")
    errors = check_partition(plan, inventory) + kv_face_gate(plan)
    if errors:
        print("family plan rejected:")
        for e in errors:
            print("  " + e)
        return 2

    args.out = args.out or str(DEFAULT_OUT / plan.deployment)
    if args.layout == "twist":
        from .op_ledger import OpLedger
        from .twist_layout import emit_twist_layout, family_dir_name, resolve_ops
        ledger = OpLedger.load(args.op_ledger, base=plan.family_number_base)
        out = emit_twist_layout(plan, profile, args.out, inventory, ledger)
        ledger.save()
        fam = family_dir_name(plan)
        ops, warnings = resolve_ops(plan, profile)
        new = [r for r in ops if r.is_new]
        reused = [r for r in ops if not r.is_new]
        print(f"layout twist-2026-12 -> {out}/deploy_policy/{plan.deployment}")
        print(f"  families/{fam}/ 一行策略 + 两个注册点")
        print(f"  op families {len(ops)}: 新号 {len(new)} + 复用已有号 {len(reused)}")
        for w in warnings:
            print("  warn: " + w)

        from .kernels import kernels_for, stage_kernels
        arts = kernels_for(plan)
        reason = ("plan has no geometry block: kernel constants would be guessed"
                  if not plan.geometry
                  else "no closure family has a private kernel recipe")
        # Always staged, even when empty: the previous run's files have to be
        # cleared, or a stale TU from another deployment stays in the pack.
        files = stage_kernels(Path(args.out) / "deploy_policy" / plan.deployment,
                              arts, fam, reason=reason if not arts else "")
        if arts:
            print(f"  kernels: {len(arts)} recipe(s) -> "
                  f"{', '.join(a.stem for a in arts)} ({len(files)} files)")
        else:
            print(f"  kernels: none ({reason})")

        from .validate import Validator
        prov = Path(args.out) / "patches" / "pkgen_provisional_ids.h"
        v = Validator(profile, out, Path(args.out) / "_gate", deployment=plan.deployment)
        dep = Path(args.out) / "deploy_policy" / plan.deployment
        gates = [
            ("contracts/supported_ops.h", dep / "contracts" / "supported_ops.h"),
            (f"families/{fam}/{fam}_ops.h", dep / "families" / fam / f"{fam}_ops.h"),
            (f"families/{fam}/{fam}_policy.h", dep / "families" / fam / f"{fam}_policy.h"),
        ]
        bad = 0
        for label, path in gates:
            r = v.check_header(path, prov)
            print(f"[{'OK' if r.ok else 'FAIL'}] compile {label}")
            if not r.ok:
                bad += 1
                print(r.err[-2000:])
        print(f"-> {out}")
        return 0 if bad == 0 else 1

    out = emit_bootstrap(plan, profile, args.out, inventory)
    fams = plan.families()
    reused = sorted(set(plan.reuse.values()))
    print(f"deployment {plan.deployment} ({plan.deployment_symbol}={plan.deployment_id})")
    print(f"inventory {len(inventory)} ATen targets -> "
          f"{len(reused)} reused + {len(fams)} new public families")
    print(f"  plumbing {len(plan.plumbing)}  artifact {len(plan.export_artifact)}  "
          f"template {len(plan.needs_template)}  unrepresentable {len(plan.unrepresentable)}  "
          f"private {len(plan.private_candidate)}")

    from .validate import Validator
    v = Validator(profile, out, Path(args.out) / "_gate", deployment=plan.deployment)
    r = v.check_policy_closure(out / "contracts" / "supported_ops.h",
                               out / "patches" / "pkgen_provisional_ids.h")
    print(f"[{'OK' if r.ok else 'FAIL'}] compile contracts/supported_ops.h "
          f"(with provisional registry ids)")
    if not r.ok:
        print(r.err[-2000:])
    print(f"-> {out}")
    return 0 if r.ok else 1


def cmd_check_contract(args: argparse.Namespace) -> int:
    from .twist_layout import check_contract_copy
    profile = TwistProfile.load(args.twist)
    dep = Path(args.deploy_policy) / args.deployment
    ok, msg = check_contract_copy(dep, profile)
    print(("[OK] " if ok else "[STALE] ") + msg)
    return 0 if ok else 1


def plan_source(plan) -> str:
    return str(PKG_ROOT / plan.source_report)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pkgen", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("discover")
    p.add_argument("--out", default=str(DEFAULT_OUT / "discovery_report.json"))
    p.set_defaults(fn=cmd_discover)

    for name, fn in (("generate", cmd_generate), ("verify", cmd_verify)):
        p = sub.add_parser(name)
        p.add_argument("--spec", required=True)
        p.add_argument("--out", default=str(DEFAULT_OUT))
        p.add_argument("--twist", default=str(DEFAULT_TWIST))
        p.set_defaults(fn=fn)

    p = sub.add_parser("bootstrap")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--twist", default=str(DEFAULT_TWIST))
    p.add_argument("--op-ledger", default=str(PKG_ROOT / "deployments" / "op_ledger.yaml"),
                   help="全局发号账本；跨部署同族复用号，避免两个计划各发一个号")
    p.add_argument("--layout", choices=("twist", "legacy"), default="twist",
                   help="twist: 2026-12 one-directory-per-family layout (default); "
                        "legacy: the pre-reorg flat bootstrap")
    p.set_defaults(fn=cmd_bootstrap)

    p = sub.add_parser("check-contract")
    p.add_argument("--deploy-policy", required=True,
                   help="目录，其下是 <deployment>/families/attention_policy.h")
    p.add_argument("--deployment", required=True)
    p.add_argument("--twist", default=str(DEFAULT_TWIST))
    p.set_defaults(fn=cmd_check_contract)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())