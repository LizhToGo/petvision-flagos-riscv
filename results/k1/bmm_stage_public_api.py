#!/usr/bin/env python3
"""Public-API baseline for the #9823 batch>1 defect (no deployment change).

Same minimal case as bmm_stage_batch_probe.py: x=(2,3,9,7), w=(4,3,3,3),
stride=2, padding=1, bias=None, FP32, no-grad, deterministic content.
Calls the public ``flag_gems.conv2d`` and records the dispatch target, the
vendor kernel launch counts, and per-batch error against float64.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

SEED = 20261123


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    import flag_gems

    V = importlib.import_module("_spacemit.ops.conv2d")
    counts = {"im2col_kernel": 0, "bmm_kernel": 0}
    for name in list(counts):
        k = getattr(V, name)
        orig = k.run

        def make(orig=orig, name=name):
            def run(*a, **kw):
                counts[name] += 1
                return orig(*a, **kw)

            return run

        k.run = make()

    g = torch.Generator().manual_seed(SEED)
    x = torch.randn((2, 3, 9, 7), generator=g, dtype=torch.float32)
    x = x + torch.arange(2, dtype=torch.float32).reshape(-1, 1, 1, 1)
    w = torch.randn((4, 3, 3, 3), generator=torch.Generator().manual_seed(SEED + 1),
                    dtype=torch.float32)
    ref = F.conv2d(x.double(), w.double(), None, stride=2, padding=1)

    out = flag_gems.conv2d(x, w, None, 2, 1)
    d = (out.double() - ref).abs()
    payload = {
        "kind": "k1_bmm_stage_public_api",
        "public_fn_module": getattr(flag_gems.conv2d, "__module__", None),
        "public_fn_name": getattr(flag_gems.conv2d, "__name__", None),
        "public_fn_is_installed_vendor_fn": bool(flag_gems.conv2d is V.conv2d),
        "vendor_conv2d_module": V.conv2d.__module__,
        "launches": dict(counts),
        "shape": {"input": [2, 3, 9, 7], "weight": [4, 3, 3, 3],
                  "stride": 2, "padding": 1, "bias": False, "dtype": "float32"},
        "seed": SEED,
        "batches_differ_max_abs": float((x[0] - x[1]).abs().max()),
        "per_batch": [
            {"batch": b, "max_abs_vs_fp64": float(d[b].max()),
             "allclose_1e-3": bool(torch.allclose(out[b].double(), ref[b],
                                                  atol=1e-3, rtol=1e-3)),
             "zero_frac": float((out[b] == 0).float().mean())}
            for b in range(out.shape[0])
        ],
        "finite": bool(torch.isfinite(out).all()),
        "torch": torch.__version__,
        "flag_gems_version": getattr(flag_gems, "__version__", None),
    }
    Path("bmm_stage_public_api.json").write_text(
        json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())