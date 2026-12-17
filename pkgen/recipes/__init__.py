"""Kernel recipes: one per private-op semantics family.

A recipe owns the device-side artifacts (descriptor node header + .cu launch
body) and the A-side command-case block.  The emitter owns everything that is
sub-policy bookkeeping (ops closure, policy record, graphs, registry lines).
"""
from . import qk_norm_rope

RECIPES = {
    "qk_norm_rope": qk_norm_rope,
}