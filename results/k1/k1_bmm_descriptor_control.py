#!/usr/bin/env python3
"""One distinguishing control: M=256,K=256,OC=1024 1x1 matmul on K1.

Arms, all fed the SAME pre-built FP32 X/weight (fixed seed, contiguous):
  vendor_bmm      : #9823 installed bmm_kernel, legal whole-tile params
  spacemit_bmm    : installed _spacemit.ops.bmm.bmm (descriptor_load, tuned config)
  spacemit_mm     : installed _spacemit.ops.mm.mm   (descriptor_load, tuned config)
  aten_mm         : torch.mm, same matrices
No production kernel is written or modified.  Cold compile/autotune happens in
warm-up calls that are reported separately and excluded from the samples.
"""
from __future__ import annotations

import importlib
import json
import math
import statistics as st
import time
import traceback
from pathlib import Path

import torch

SEED = 20261123
M = K = 256
OC = 1024


def now():
    return time.perf_counter()


def ms(dt):
    return dt * 1e3


def med(xs):
    return st.median(xs) if xs else None


def wrap_run(fn, name):
    """Best-effort launch counter on the real kernel object."""
    try:
        kernel = fn.__globals__[name]
        target = kernel if hasattr(kernel, "run") else getattr(kernel, "fn", kernel)
        orig = target.run
        rec = []

        def counted(*a, **kw):
            rec.append(1)
            return orig(*a, **kw)

        target.run = counted
        return target, orig, rec
    except Exception:
        return None


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    import flag_gems
    from flag_gems.runtime import torch_device_fn
    V = importlib.import_module("_spacemit.ops.conv2d")
    B = importlib.import_module("_spacemit.ops.bmm")
    Mmod = importlib.import_module("_spacemit.ops.mm")
    from flag_gems import runtime as fgruntime

    g = torch.Generator().manual_seed(SEED)
    x_nchw = torch.randn((1, 256, 16, 16), generator=g, dtype=torch.float32)
    weight = torch.randn((OC, 256, 1, 1), generator=g, dtype=torch.float32)
    x2d = x_nchw.permute(0, 2, 3, 1).contiguous().view(M, K)  # (M,K)
    xt = x2d.t().contiguous()                                   # (K,M) = X^T, same values
    w2d = weight.reshape(OC, K).contiguous()                  # (OC,K)
    # Reference: out[oc, m] = sum_k w[oc,k] * x[m,k]
    ref64 = w2d.double() @ x2d.double().t()
    bias_ptr = torch.empty(0, dtype=torch.float32)

    def vendor_bmm():
        out = torch.empty((1, OC, M), dtype=torch.float32)
        with torch_device_fn.device("cpu"):
            V.bmm_kernel[(min(math.ceil(M / 32) * math.ceil(OC / 64), V.MAX_PROGRAMS),)](
                w2d, bias_ptr, x2d, out,
                OC, M, K, 1,
                w2d.stride(0), w2d.stride(1),
                M * K, K, 1,
                out.stride(0), out.stride(1), out.stride(2),
                TILE_M=32, TILE_N=64, BLOCK_K=256,
                NUM_TILES_M=math.ceil(M / 32), NUM_TILES_N=math.ceil(OC / 64),
                HAS_BIAS=False, MICRO_M=8, MICRO_K=8, MICRO_N=16,
            )
        return out

    def spacemit_bmm():
        return B.bmm(w2d.unsqueeze(0), xt.unsqueeze(0))

    def spacemit_mm():
        return Mmod.mm(w2d, xt)

    def aten_mm():
        return torch.mm(w2d, xt)

    arms = {"vendor_bmm": vendor_bmm, "spacemit_bmm": spacemit_bmm,
            "spacemit_mm": spacemit_mm, "aten_mm": aten_mm}
    payload = {
        "kind": "k1_bmm_descriptor_control",
        "shape": {"input_nchw": list(x_nchw.shape), "weight": list(weight.shape),
                  "M": M, "K": K, "OC": OC},
        "seed": SEED,
        "dtype": "float32",
        "layout": {"x2d_contiguous": bool(x2d.is_contiguous()),
                   "w2d_contiguous": bool(w2d.is_contiguous()),
                   "xt_contiguous": bool(xt.is_contiguous()),
                   "x2d_strides": list(x2d.stride()), "w2d_strides": list(w2d.stride()),
                   "xt_strides": list(xt.stride()),
                   "x2d_dtype": str(x2d.dtype), "w2d_dtype": str(w2d.dtype),
                   "xt_dtype": str(xt.dtype),
                   "x2d_sum": float(x2d.sum()), "w2d_sum": float(w2d.sum()),
                   "x2d_ptr": x2d.data_ptr(), "w2d_ptr": w2d.data_ptr(),
                   "vendor_operand": "W(OC,K) @ X2d(M,K) transposed inside bmm_kernel",
                   "descriptor_operand": "W(OC,K) @ X^T(K,M) contiguous (same math, API layout)",
                   "all_arms_same_values": True},
        "tuned_configs": {},
        "arms": {}, "errors": {}, "warmup": {},
        "vendor_bmm_params": {"TILE_M": 32, "TILE_N": 64, "BLOCK_K": 256,
                              "MICRO_M": 8, "MICRO_K": 8, "MICRO_N": 16,
                              "grid": min(math.ceil(M / 32) * math.ceil(OC / 64), V.MAX_PROGRAMS),
                              "MAX_PROGRAMS": V.MAX_PROGRAMS},
        "torch_num_threads": torch.get_num_threads(),
        "modules": {"vendor": V.conv2d.__module__, "bmm": B.bmm.__module__,
                    "mm": Mmod.mm.__module__,
                    "bmm_is_flag_gems_attr": B.bmm is flag_gems.bmm,
                    "mm_is_flag_gems_attr": Mmod.mm is flag_gems.mm},
    }
    for key in ("bmm_spacemit", "mm_spacemit"):
        try:
            cfg = fgruntime.get_tuned_config(key)
            payload["tuned_configs"][key] = [
                {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                 for k, v in (c.items() if isinstance(c, dict) else
                              getattr(c, "kwargs", {}).items())}
                for c in cfg
            ]
        except Exception:
            payload["tuned_configs"][key] = {"error": traceback.format_exc(limit=3)}

    # Cold path: warm every arm, record first-call time separately.
    available = {}
    for name, fn in arms.items():
        t0 = now()
        try:
            out = fn()
            torch.isfinite(out).all()
            payload["warmup"][name] = {"ms_including_compile": ms(now() - t0),
                                       "shape": list(out.shape)}
            available[name] = fn
        except Exception:
            payload["errors"][name] = traceback.format_exc(limit=8)
    if "vendor_bmm" not in available:
        Path("bmm_descriptor_control.json").write_text(json.dumps(payload, indent=1))
        print(json.dumps(payload["errors"], indent=1))
        return 1

    # Second warm call for each available arm (compile excluded).
    for name, fn in available.items():
        for _ in range(2):
            fn()

    # launch evidence: one call per arm
    for name, fn in list(available.items()):
        if name == "aten_mm":
            continue
        kname = {"vendor_bmm": "bmm_kernel", "spacemit_bmm": "bmm_kernel",
                 "spacemit_mm": "mm_kernel"}[name]
        mod = {"vendor_bmm": V, "spacemit_bmm": B, "spacemit_mm": Mmod}[name]
        hook = wrap_run(mod, kname)
        try:
            fn()
        finally:
            if hook:
                hook[0].run = hook[1]
        payload["arms"].setdefault(name, {})["launch_runs_per_call"] = len(hook[2]) if hook else None

    # samples: 6 rounds, order rotated every round
    names = list(available)
    samples = {n: [] for n in names}
    for r in range(6):
        order = names[r % len(names):] + names[:r % len(names)]
        for name in order:
            t0 = now()
            out = available[name]()
            samples[name].append(ms(now() - t0))
            del out
    for name, vals in samples.items():
        out = available[name]()
        vendor_ref = available["vendor_bmm"]()
        o = out.reshape(OC, M).double()
        payload["arms"].setdefault(name, {}).update({
            "samples_ms": [round(v, 4) for v in vals],
            "median_ms": round(med(vals), 4),
            "min_ms": round(min(vals), 4),
            "max_ms": round(max(vals), 4),
            "finite": bool(torch.isfinite(out).all()),
            "max_abs_vs_fp64": float((o - ref64).abs().max()),
            "allclose_fp64_1e-3": bool(torch.allclose(o, ref64, atol=1e-3, rtol=1e-3)),
            "max_abs_vs_vendor": float((out.reshape(OC, M).float()
                                        - vendor_ref.reshape(OC, M)).abs().max()),
        })
    payload["samples_note"] = "6 rounds, arm order rotated; 2 warm calls excluded"
    p = Path("bmm_descriptor_control.json")
    p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("SUMMARY_BEGIN")
    print(json.dumps({k: {"median_ms": v.get("median_ms"),
                          "launch_runs": v.get("launch_runs_per_call"),
                          "max_abs_vs_fp64": v.get("max_abs_vs_fp64"),
                          "max_abs_vs_vendor": v.get("max_abs_vs_vendor")}
                      for k, v in payload["arms"].items()}, indent=1))
    print("SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())