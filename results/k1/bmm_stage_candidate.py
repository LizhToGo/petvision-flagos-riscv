#!/usr/bin/env python3
"""Operator-level A/B for the FP32 3x3 N=1 hotspot (no deployment change).

Shape: x=(1,256,16,16), w=(256,256,3,3), stride=1, padding=1, bias=None.

  installed : ``_spacemit.ops.conv2d.conv2d`` (#9823): im2col writes an M x K
              buffer and ``bmm_kernel`` transposes every tile before
              ``smt.dot``.
  candidate : the same installed ``im2col_kernel`` unchanged, only its buffer
              strides change so the *same* stores land K-major
              (buf_stride_m=1, buf_stride_k=M, buf_stride_n=M*K), feeding the
              K-major bmm that was already proven bit-identical to the
              installed one (bmm_stage_hotspot.json: A_vs_B 0.0 / 8-8 wins).

Everything else stays identical: same input/weight preparation, same
allocations inside the timed call, same two launches, no separate transpose
pass.  8 alternating warm rounds, FP64 reference, and a direct comparison
against the installed operator output.
"""
from __future__ import annotations

import importlib
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmm_stage_split import bmm_km_kernel  # noqa: E402  (K-major bmm, same math)

SEED = 20261123
ROUNDS = 8


def now():
    return time.perf_counter()


def ms(dt):
    return dt * 1e3


def med(xs):
    return st.median(xs) if xs else None


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    import flag_gems  # noqa: F401
    import triton as _t

    V = importlib.import_module("_spacemit.ops.conv2d")
    g = torch.Generator().manual_seed(SEED)
    x = torch.randn((1, 256, 16, 16), generator=g, dtype=torch.float32)
    w = torch.randn((256, 256, 3, 3), generator=g, dtype=torch.float32)

    M, OC, K = 256, 256, 2304
    TILE_M = 32 if M >= 32 else 8
    TILE_N = max(16, min(64, _t.next_power_of_2(OC)))
    BLOCK_K = max(32, min(256, _t.next_power_of_2(K)))
    MICRO_M, MICRO_K, MICRO_N = 8, 8, 16
    n_tm, n_tn = _t.cdiv(M, TILE_M), _t.cdiv(OC, TILE_N)
    BLOCK_C = min(_t.next_power_of_2(256), 128)
    grid_i, grid_b = min(M, V.MAX_PROGRAMS), min(n_tm * n_tn, V.MAX_PROGRAMS)

    timing = {"installed": [], "candidate": [], "im2col": [], "bmm_inst": [], "bmm_km": []}
    state = {"on": False, "arm": None}

    def wrap(k, key):
        orig = k.run

        def run(*a, **kw):
            if not state["on"]:
                return orig(*a, **kw)
            t0 = now()
            try:
                return orig(*a, **kw)
            finally:
                timing[key].append(ms(now() - t0))

        k.run = run

    wrap(V.im2col_kernel, "im2col")
    wrap(V.bmm_kernel, "bmm_inst")
    wrap(bmm_km_kernel, "bmm_km")

    def conv_km(xx, ww):
        assert xx.shape[0] == 1, "candidate arm is N=1 only"
        n, c, ih, iw = xx.shape
        oc, _, kh, kw = ww.shape
        oh, ow = ih, iw
        m, k = oh * ow, c * kh * kw
        out = torch.empty((n, oc, oh, ow), dtype=xx.dtype)
        buf = torch.empty((n, k, m), dtype=xx.dtype)
        x_nhwc = xx.permute(0, 2, 3, 1).contiguous()
        wflat = ww.reshape(oc, -1).contiguous()
        V.im2col_kernel[(grid_i,)](
            x_nhwc, buf, c, ih, iw, kh, kw, 1, 1, 1, 1, 1, 1, oh, ow, n * m,
            x_nhwc.stride(0), x_nhwc.stride(1), x_nhwc.stride(2), x_nhwc.stride(3),
            buf.stride(0), buf.stride(2), buf.stride(1),
            BLOCK_C=BLOCK_C,
        )
        bmm_km_kernel[(grid_b,)](
            wflat, buf, out.view(n, oc, m), oc, m, k,
            wflat.stride(0), wflat.stride(1),
            buf.stride(1), buf.stride(2),
            out.view(n, oc, m).stride(1), out.view(n, oc, m).stride(2),
            TILE_M=TILE_M, TILE_N=TILE_N, BLOCK_K=BLOCK_K,
            NUM_TILES_M=n_tm, NUM_TILES_N=n_tn,
            MICRO_M=MICRO_M, MICRO_K=MICRO_K, MICRO_N=MICRO_N,
        )
        return out

    ref64 = F.conv2d(x.double(), w.double(), None, stride=1, padding=1)
    payload = {
        "kind": "k1_bmm_stage_candidate",
        "shape": {"input": [1, 256, 16, 16], "weight": [256, 256, 3, 3],
                  "stride": 1, "padding": 1, "bias": None, "dtype": "float32"},
        "seed": SEED,
        "config": {"M": M, "OC": OC, "K": K, "TILE_M": TILE_M, "TILE_N": TILE_N,
                   "BLOCK_K": BLOCK_K, "BLOCK_C": BLOCK_C,
                   "grid_im2col": grid_i, "grid_bmm": grid_b,
                   "installed_buf_strides": [M * K, K, 1],
                   "candidate_buf_strides": [K * M, 1, M]},
        "env": {"torch": torch.__version__, "triton": _t.__version__,
                "torch_num_threads": torch.get_num_threads(),
                "triton_cache": os.environ.get("TRITON_CACHE_DIR"),
                "loadavg": Path("/proc/loadavg").read_text().strip()},
        "errors": {},
    }

    arms = {"installed": lambda: V.conv2d(x, w, None, 1, 1, 1, 1),
            "candidate": lambda: conv_km(x, w)}

    # compile + one correctness pass per arm
    outs = {}
    for name, fn in arms.items():
        try:
            t0 = now()
            outs[name] = fn()
            t1 = now()
            outs[name] = fn()
            payload.setdefault("first_call_ms", {})[name] = round(ms(t1 - t0), 1)
            payload.setdefault("second_call_ms", {})[name] = round(ms(now() - t1), 3)
        except Exception:
            import traceback
            payload["errors"][name] = traceback.format_exc(limit=12)
    if payload["errors"]:
        Path("bmm_stage_candidate.json").write_text(json.dumps(payload, indent=1) + "\n")
        print("COMPILE_ERRORS", list(payload["errors"]))
        print(payload["errors"])
        return 1

    d_inst = (outs["installed"].double() - ref64).abs()
    d_cand = (outs["candidate"].double() - ref64).abs()
    payload["numerics"] = {
        "installed_max_abs_vs_fp64": float(d_inst.max()),
        "candidate_max_abs_vs_fp64": float(d_cand.max()),
        "installed_allclose_1e-3": bool(torch.allclose(outs["installed"].double(), ref64, atol=1e-3, rtol=1e-3)),
        "candidate_allclose_1e-3": bool(torch.allclose(outs["candidate"].double(), ref64, atol=1e-3, rtol=1e-3)),
        "candidate_vs_installed_max_abs": float((outs["candidate"] - outs["installed"]).abs().max()),
        "candidate_vs_installed_bit_identical": bool(torch.equal(outs["candidate"], outs["installed"])),
        "finite": bool(torch.isfinite(outs["candidate"]).all()),
    }

    rounds = []
    names = ["installed", "candidate"]
    for r in range(ROUNDS):
        order = names[r % 2:] + names[:r % 2]
        rec = {"round": r, "order": order, "samples": {}}
        for name in order:
            for _k in ("im2col", "bmm_inst", "bmm_km"):
                timing[_k].clear()
            state["on"] = True
            t0 = now()
            arms[name]()
            rec["samples"][name] = {
                "op_ms": round(ms(now() - t0), 3),
                "im2col_ms": round(sum(timing["im2col"]), 3),
                "bmm_ms": round(sum(timing["bmm_inst"] + timing["bmm_km"]), 3),
            }
            state["on"] = False
        rounds.append(rec)
    payload["rounds"] = rounds

    for name in names:
        vals = [r["samples"][name]["op_ms"] for r in rounds]
        ic = [r["samples"][name]["im2col_ms"] for r in rounds]
        bm = [r["samples"][name]["bmm_ms"] for r in rounds]
        payload.setdefault("arms", {})[name] = {
            "op_samples_ms": vals, "op_median_ms": round(med(vals), 3),
            "im2col_median_ms": round(med(ic), 3),
            "bmm_median_ms": round(med(bm), 3),
            "non_kernel_median_ms": round(med([a - b - c for a, b, c in zip(vals, ic, bm)]), 3),
        }
    base = payload["arms"]["installed"]
    cand = payload["arms"]["candidate"]
    cand["delta_vs_installed_pct"] = round(100.0 * (base["op_median_ms"] - cand["op_median_ms"]) / base["op_median_ms"], 2)
    cand["rounds_faster_than_installed"] = sum(
        1 for r in rounds if r["samples"]["candidate"]["op_ms"] < r["samples"]["installed"]["op_ms"])
    payload["env"]["loadavg_end"] = Path("/proc/loadavg").read_text().strip()

    Path("bmm_stage_candidate.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("SUMMARY_BEGIN")
    print(json.dumps({k: payload[k] for k in ("numerics", "arms", "first_call_ms", "errors")}, indent=1)[:2500])
    print("SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())