#!/usr/bin/env python3
"""K1 #9823 conv2d batch>1 correctness control (no deployment change).

Code reading of ``_spacemit.ops.conv2d.bmm_kernel`` (commit 5481b6a): the
im2col block pointer is built with ``shape=(1, GEMM_M, GEMM_K)`` while its
offsets start at ``pid_b``.  With ``boundary_check=(0, 1, 2)`` every batch
except 0 must be masked to zero, so out[b >= 1] should collapse to the bias
(zeros when bias is None).  This script tests that on the real installed
``flag_gems.conv2d`` and on an isolated module copy whose only change is
``1 -> NBATCH`` in that shape.  The batch-1 hotspot shape is checked too:
the fix must not alter the already-verified batch-1 numbers.

Deterministic content (torch.Generator, fixed seed); batches are separated by
a per-batch constant offset so a collapsed batch is unambiguous.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys

from pathlib import Path

import torch
import torch.nn.functional as F

SEED = 20261123
OLD = "shape=(1, GEMM_M, GEMM_K),"
NEW = "shape=(NBATCH, GEMM_M, GEMM_K),"


def load_fixed(V):
    src = Path(V.__file__).read_text(encoding="utf-8")
    n = src.count(OLD)
    assert n == 1, f"expected exactly one {OLD!r}, found {n}"
    patched = src.replace(OLD, NEW)
    assert patched.count("shape=(NBATCH, GEMM_M, GEMM_K),") == 1
    work = Path(os.environ.get("BMM_STAGE_WORK", ".")).resolve()
    dst = work / "conv2d_batchfix.py"
    dst.write_text(patched + "\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("conv2d_batchfix", dst)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["conv2d_batchfix"] = mod
    spec.loader.exec_module(mod)
    return mod, {"old_occurrences": n, "patched_file": str(dst),
                 "patched_sha256": hashlib.sha256(
                     dst.read_bytes()).hexdigest()}


ORIG_RUNS = {}


def count_launches(mod, tag):
    counts = {"im2col_kernel": 0, "bmm_kernel": 0}
    for name in counts:
        k = getattr(mod, name)
        key = (tag, name)
        ORIG_RUNS.setdefault(key, k.run)
        orig = ORIG_RUNS[key]

        def make(orig=orig, name=name):
            def run(*a, **kw):
                counts[name] += 1
                return orig(*a, **kw)

            return run

        k.run = make()
    return counts


def make_input(shape, batches_differ=True):
    g = torch.Generator().manual_seed(SEED)
    x = torch.randn(shape, generator=g, dtype=torch.float32)
    if batches_differ and x.shape[0] > 1:
        ramp = torch.arange(x.shape[0], dtype=torch.float32)
        x = x + ramp.reshape(-1, 1, 1, 1)
    return x


def make_weight(shape):
    g = torch.Generator().manual_seed(SEED + 1)
    return torch.randn(shape, generator=g, dtype=torch.float32)


def per_batch(out, ref64, bias):
    d = (out.double() - ref64).abs()
    rows = []
    for b in range(out.shape[0]):
        ob = out[b]
        ref_bias = None if bias is None else bias
        if ref_bias is not None:
            bias_only = ref_bias.double().reshape(-1, 1, 1).expand_as(ob.double())
            bias_resid = float((ob.double() - bias_only).abs().max())
        else:
            bias_resid = float(ob.double().abs().max())
        rows.append({
            "batch": b,
            "max_abs_vs_fp64": float(d[b].max()),
            "allclose_1e-3": bool(torch.allclose(ob.double(), ref64[b], atol=1e-3, rtol=1e-3)),
            "zero_frac": float((ob == 0).float().mean()),
            "max_abs_after_bias_only_removed": bias_resid,
        })
    return rows


CASES = [
    # name, input shape, weight shape, stride, padding, bias
    ("n2_s2p1_nobias", (2, 3, 9, 7), (4, 3, 3, 3), 2, 1, False),
    ("n2_s2p1_bias", (2, 3, 9, 7), (4, 3, 3, 3), 2, 1, True),
    ("n2_s1p1", (2, 16, 16, 16), (8, 16, 3, 3), 1, 1, False),
]


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    import flag_gems  # noqa: F401  (registers the _spacemit backend aliases)

    V = importlib.import_module("_spacemit.ops.conv2d")
    fixed, patch_info = load_fixed(V)

    payload = {
        "kind": "k1_bmm_stage_batch_probe",
        "installed_module": V.__file__,
        "source_len": len(Path(V.__file__).read_text(encoding="utf-8")),
        "patch": {"old": OLD.strip(), "new": NEW.strip(), **patch_info},
        "seed": SEED,
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cases": {},
        "errors": {},
    }

    arms = [("installed", V)]
    if os.environ.get("SKIP_FIXED") != "1":
        arms.append(("rel_axis0", fixed))

    cases = list(CASES)
    if os.environ.get("SKIP_HOTSPOT") != "1":
        cases.append(("n1_hotspot", (1, 256, 16, 16), (256, 256, 3, 3), 1, 1, False))

    for cname, xs, ws, stride, padding, use_bias in cases:
        x = make_input(xs)
        w = make_weight(ws)
        bias = None
        if use_bias:
            g = torch.Generator().manual_seed(SEED + 2)
            bias = torch.randn((ws[0],), generator=g, dtype=torch.float32)
        ref64 = F.conv2d(
            x.double(), w.double(),
            None if bias is None else bias.double(),
            stride=stride, padding=padding,
        )
        rec = {
            "input": list(xs), "weight": list(ws), "stride": stride,
            "padding": padding, "bias": bool(use_bias),
            "batches_differ_max_abs": float((x[0] - x[1]).abs().max()) if xs[0] > 1 else None,
            "arms": {},
        }
        for aname, mod in arms:
            counts = count_launches(mod, aname)
            try:
                out = mod.conv2d(x, w, bias, stride, padding, 1, 1)
                rec["arms"][aname] = {
                    "finite": bool(torch.isfinite(out).all()),
                    "launches": dict(counts),
                    "shape": list(out.shape),
                    "per_batch": per_batch(out, ref64, bias),
                }
                if aname == "installed":
                    rec["_installed_out"] = out
            except Exception:
                import traceback
                rec["arms"][aname] = {"error": traceback.format_exc(limit=8)}
        io_ = rec.pop("_installed_out", None)
        if io_ is not None and "rel_axis0" in rec["arms"]:
            try:
                fout = fixed.conv2d(x, w, bias, stride, padding, 1, 1)
                rec["arms"]["rel_axis0"]["max_abs_vs_installed"] = float((fout - io_).abs().max())
                rec["arms"]["rel_axis0"]["batch0_bit_identical"] = bool(
                    torch.equal(fout[0], io_[0]))
            except Exception:
                import traceback
                rec["arms"]["rel_axis0"]["compare_error"] = traceback.format_exc(limit=6)
        payload["cases"][cname] = rec
        print(f"[case] {cname}: " + "; ".join(
            f"{a}: b0={v.get('per_batch',[{}])[0].get('max_abs_vs_fp64')} "
            f"b1={v.get('per_batch',[{},{}])[-1].get('max_abs_vs_fp64')}"
            for a, v in rec["arms"].items()))

    Path("bmm_stage_batch.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "json": str(Path("bmm_stage_batch.json").resolve()),
        "cases": {k: {a: [pb["max_abs_vs_fp64"] for pb in v.get("per_batch", [])]
                      for a, v in c["arms"].items() if "per_batch" in v}
                  for k, c in payload["cases"].items()},
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())