#!/usr/bin/env python3
"""#7909 probe: public ``flag_gems.conv2d`` from an unmodified upstream snapshot.

Intended invocation (separate process, snapshot first on the path)::

    PYTHONPATH=<snapshot>/src:$PYTHONPATH python3 -u k1_7909_snapshot_probe.py

The script records *which* ``flag_gems`` was imported, then calls the public
wrapper on a small N=2 FP32/no-grad case with per-batch FP64 deltas and, only
if that succeeds, runs one 3x3 hotspot correctness smoke.  It never patches the
snapshot, never installs anything and never uses #9823-private kernel names.

Output: ``bmm_7909.json`` in the current directory.  Exit codes:
0 both stages ok, 2 small case failed, 3 import failed.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import torch

SMALL = {"x": (2, 3, 9, 7), "w": (4, 3, 3, 3), "stride": 2, "padding": 1}
HOTSPOT = {"x": (1, 256, 16, 16), "w": (256, 256, 3, 3), "stride": 1, "padding": 1}


def run_case(fn, spec, seed, fp64=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(spec["x"], generator=g, dtype=torch.float32)
    w = torch.randn(spec["w"], generator=g, dtype=torch.float32)
    out = fn(x, w, None, spec["stride"], spec["padding"], 1, 1)
    rec = {
        "shape": {"x": list(x.shape), "w": list(w.shape), "stride": spec["stride"],
                  "padding": spec["padding"], "dilation": 1, "groups": 1, "bias": None,
                  "dtype": "float32"},
        "out_shape": list(out.shape),
        "out_dtype": str(out.dtype),
        "finite": bool(torch.isfinite(out).all()),
        "device": str(out.device),
    }
    if fp64:
        ref = torch.nn.functional.conv2d(x.double(), w.double(), None, spec["stride"], spec["padding"])
        d = (out.double() - ref).abs()
        rec["per_batch_max_abs_vs_fp64"] = [float(d[i].max()) for i in range(x.shape[0])]
        rec["overall_max_abs_vs_fp64"] = float(d.max())
        rec["allclose_1e-3"] = bool(torch.allclose(out.double(), ref, atol=1e-3, rtol=1e-3))
        rec["zero_fraction"] = float((out == 0).float().mean())
    return rec


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    torch.set_grad_enabled(False)
    rec = {
        "kind": "k1_7909_snapshot_probe",
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "env": {k: os.environ.get(k) for k in ("PYTHONPATH", "GEMS_VENDOR", "TRITON_CACHE_DIR")},
        "sys_path_head": sys.path[:6],
        "stages": {},
        "errors": {},
    }
    out_path = Path("bmm_7909.json")

    def dump():
        out_path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")

    try:
        import flag_gems  # noqa: F401
    except Exception:
        rec["errors"]["import"] = traceback.format_exc(limit=10)
        dump()
        print(json.dumps(rec["errors"]["import"]))
        return 3

    rec["flag_gems"] = {
        "file": getattr(flag_gems, "__file__", None),
        "version": getattr(flag_gems, "__version__", None),
        "vendor_name": getattr(flag_gems, "vendor_name", None),
        "has_public_conv2d": hasattr(flag_gems, "conv2d"),
        "conv_like_names": sorted(n for n in dir(flag_gems) if "conv" in n.lower()),
        "public_conv2d_module": getattr(getattr(flag_gems, "conv2d", None), "__module__", None),
        "public_conv2d_qualname": getattr(getattr(flag_gems, "conv2d", None), "__qualname__", None),
    }
    try:
        import triton  # noqa: F401
        rec["triton"] = {"version": triton.__version__, "file": triton.__file__}
    except Exception:
        rec["triton"] = {"error": traceback.format_exc(limit=4)}

    fn = getattr(flag_gems, "conv2d", None)
    if fn is None:
        rec["errors"]["public_api"] = "flag_gems.conv2d missing from snapshot"
        dump()
        print(rec["errors"]["public_api"])
        return 3

    try:
        rec["stages"]["n2_small"] = run_case(fn, SMALL, 20261123)
    except Exception:
        rec["errors"]["n2_small"] = traceback.format_exc(limit=14)
        dump()
        print(json.dumps(rec["errors"]["n2_small"]))
        return 2

    try:
        rec["stages"]["hotspot_3x3"] = run_case(fn, HOTSPOT, 20261124)
    except Exception:
        rec["errors"]["hotspot_3x3"] = traceback.format_exc(limit=14)

    dump()
    print("SUMMARY_BEGIN")
    print(json.dumps({"flag_gems": rec["flag_gems"], "stages": rec["stages"],
                      "errors": rec["errors"]}, indent=1)[:3000])
    print("SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())