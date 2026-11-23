#!/usr/bin/env python3
"""K1 hotspot control: 3x3(256->256) conv, only bmm BLOCK_K changes.

Shape: x=(1,256,16,16), w=(256,256,3,3), stride=1, padding=1, bias=None.
BMM: M=256, OC=256, K=2304; NUM_TILES_M=8, NUM_TILES_N=4 -> 32 programs
(MAX_PROGRAMS=512 is not reached).

Same process, same pre-built FP32 X/W.  Every arm calls the installed
``V.conv2d``; a single instance-level ``bmm_kernel.run`` wrapper overrides
``BLOCK_K`` (256 baseline / 128 / 512) and times the bmm call.  No kernel,
compiler, or deployment file is changed.  The 512 arm has a K tail; it relies
on the existing block-pointer boundary handling.  Whole-operator and bmm times
are recorded for 6 rounds with rotated arm order after warm-up compiles.
"""
from __future__ import annotations

import importlib
import json
import statistics as st
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

SEED = 20261123
BK_ARMS = (256, 128, 512)


def now():
    return time.perf_counter()


def ms(dt):
    return dt * 1e3


def med(xs):
    return st.median(xs) if xs else None


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    import flag_gems
    from flag_gems import runtime as fgruntime
    import triton

    V = importlib.import_module("_spacemit.ops.conv2d")
    g = torch.Generator().manual_seed(SEED)
    x = torch.randn((1, 256, 16, 16), generator=g, dtype=torch.float32)
    w = torch.randn((256, 256, 3, 3), generator=g, dtype=torch.float32)

    # Installed LibEntry objects and their original bound run methods.
    bmm = V.bmm_kernel
    i2c = V.im2col_kernel
    orig_bmm_run = bmm.run
    orig_i2c_run = i2c.run
    state = {"block_k": None, "wrap": False, "bmm": [], "i2c": []}

    def bmm_run(*args, **kwargs):
        if state["wrap"]:
            kwargs["BLOCK_K"] = state["block_k"]
            t0 = now()
            try:
                return orig_bmm_run(*args, **kwargs)
            finally:
                state["bmm"].append(ms(now() - t0))
        return orig_bmm_run(*args, **kwargs)

    def i2c_run(*args, **kwargs):
        if state["wrap"]:
            t0 = now()
            try:
                return orig_i2c_run(*args, **kwargs)
            finally:
                state["i2c"].append(ms(now() - t0))
        return orig_i2c_run(*args, **kwargs)

    bmm.run = bmm_run
    i2c.run = i2c_run

    M, OC, K = 256, 256, 2304
    TILE_M, TILE_N = 32, 64
    n_tiles_m, n_tiles_n = triton.cdiv(M, TILE_M), triton.cdiv(OC, TILE_N)
    payload = {
        "kind": "k1_bmm_blockk_hotspot",
        "shape": {"input": list(x.shape), "weight": list(w.shape),
                  "stride": 1, "padding": 1, "bias": None, "dtype": "float32"},
        "seed": SEED,
        "kernel": {
            "module": V.conv2d.__module__,
            "class": type(bmm).__name__,
            "TILE_M": TILE_M, "TILE_N": TILE_N,
            "MICRO_M": 8, "MICRO_K": 8, "MICRO_N": 16,
            "NUM_TILES_M": n_tiles_m, "NUM_TILES_N": n_tiles_n,
            "total_programs": n_tiles_m * n_tiles_n,
            "MAX_PROGRAMS": V.MAX_PROGRAMS,
            "M": M, "OC": OC, "K": K,
            "num_k_per_arm": {str(bk): (K + bk - 1) // bk for bk in BK_ARMS},
            "wrapper": "instance-level bmm_kernel.run override of kwargs['BLOCK_K']",
        },
        "env": {
            "torch": torch.__version__, "torch_num_threads": torch.get_num_threads(),
            "affinity": sorted(__import__("os").sched_getaffinity(0))
            if hasattr(__import__("os"), "sched_getaffinity") else None,
            "triton_target": str(triton.runtime.driver.active.get_current_target()),
            "tuned_bmm_config": None,
        },
        "warmup": {}, "arms": {}, "errors": {},
        "only_block_k_changed": True,
        "bias": None,
        "loadavg_start": Path("/proc/loadavg").read_text().strip(),
    }
    try:
        cfg = fgruntime.get_tuned_config("bmm_spacemit")
        payload["env"]["tuned_bmm_config"] = [
            dict(c) if isinstance(c, dict) else str(c) for c in cfg]
    except Exception:
        payload["env"]["tuned_bmm_config"] = traceback.format_exc(limit=3)

    def conv():
        return V.conv2d(x, w, None, 1, 1, 1, 1)

    ref64 = F.conv2d(x.double(), w.double(), None, stride=1, padding=1)

    # warm/compile each arm separately; timing excluded
    for bk in BK_ARMS:
        state["block_k"] = bk
        state["wrap"] = True
        try:
            t0 = now()
            out = conv()
            first = ms(now() - t0)
            t1 = now()
            conv()
            payload["warmup"][str(bk)] = {"first_call_ms_including_compile": round(first, 3),
                                          "second_call_ms": round(ms(now() - t1), 3)}
            payload["arms"][str(bk)] = {
                "finite_warm": bool(torch.isfinite(out).all())}
        except Exception:
            payload["errors"][str(bk)] = traceback.format_exc(limit=8)
    available = [bk for bk in BK_ARMS if str(bk) in payload["arms"]]
    if 256 not in available:
        Path("bmm_blockk_hotspot.json").write_text(json.dumps(payload, indent=1))
        print(json.dumps(payload["errors"], indent=1))
        return 1

    def timed_arm(bk):
        state["block_k"] = bk
        state["wrap"] = True
        state["bmm"].clear()
        state["i2c"].clear()
        t0 = now()
        out = conv()
        op_ms = ms(now() - t0)
        return op_ms, sum(state["bmm"]), sum(state["i2c"]), out

    rounds = []
    for r in range(6):
        order = available[r % len(available):] + available[:r % len(available)]
        rec = {"round": r, "order": [str(b) for b in order], "samples": {}}
        for bk in order:
            op_ms, bmm_ms, i2c_ms, _ = timed_arm(bk)
            rec["samples"][str(bk)] = {
                "op_ms": round(op_ms, 4), "bmm_ms": round(bmm_ms, 4),
                "im2col_ms": round(i2c_ms, 4)}
        rounds.append(rec)

    # correctness + launch counts, one call per arm through the same wrapper
    for bk in available:
        state["block_k"] = bk
        state["wrap"] = True
        state["bmm"].clear()
        state["i2c"].clear()
        try:
            out = conv()
            o = out.double()
            diff = (o - ref64).abs()
            payload["arms"][str(bk)].update({
                "finite": bool(torch.isfinite(out).all()),
                "max_abs_vs_fp64": float(diff.max()),
                "allclose_fp64_1e-3": bool(torch.allclose(o, ref64, atol=1e-3, rtol=1e-3)),
                "bmm_runs": len(state["bmm"]),
                "im2col_runs": len(state["i2c"]),
            })
        except Exception:
            payload["errors"].setdefault(str(bk), traceback.format_exc(limit=8))

    for bk in available:
        vals = [r["samples"][str(bk)] for r in rounds]
        payload["arms"][str(bk)].update({
            "op_samples_ms": [v["op_ms"] for v in vals],
            "bmm_samples_ms": [v["bmm_ms"] for v in vals],
            "im2col_samples_ms": [v["im2col_ms"] for v in vals],
            "op_median_ms": round(med([v["op_ms"] for v in vals]), 4),
            "bmm_median_ms": round(med([v["bmm_ms"] for v in vals]), 4),
            "im2col_median_ms": round(med([v["im2col_ms"] for v in vals]), 4),
            "non_bmm_median_ms": round(med([v["op_ms"] - v["bmm_ms"] for v in vals]), 4),
        })
    # stability: per-round comparison against the 256 baseline
    base = str(256)
    stability = {}
    for bk in available:
        s = str(bk)
        wins = sum(1 for r in rounds
                   if r["samples"][s]["op_ms"] < r["samples"][base]["op_ms"])
        b_wins = sum(1 for r in rounds
                     if r["samples"][s]["bmm_ms"] < r["samples"][base]["bmm_ms"])
        stability[s] = {"rounds_op_faster_than_256": wins,
                        "rounds_bmm_faster_than_256": b_wins,
                        "rounds_total": len(rounds)}
    for bk in available:
        if bk != 256:
            payload["arms"][str(bk)]["median_op_gain_vs_256"] = round(
                1.0 - payload["arms"][str(bk)]["op_median_ms"]
                / payload["arms"][base]["op_median_ms"], 4)
    payload["rounds"] = rounds
    payload["stability"] = stability
    payload["max_abs_arm_vs_256"] = {}
    payload["loadavg_end"] = Path("/proc/loadavg").read_text().strip()
    outs = {}
    for bk in available:
        state["block_k"] = bk; state["wrap"] = True
        outs[bk] = conv()
    for bk in available:
        payload["max_abs_arm_vs_256"][str(bk)] = float(
            (outs[bk] - outs[256]).abs().max())

    bmm.run = orig_bmm_run
    i2c.run = orig_i2c_run
    p = Path("bmm_blockk_hotspot.json")
    p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("SUMMARY_BEGIN")
    print(json.dumps({s: {k: a.get(k) for k in
                          ("op_median_ms", "bmm_median_ms", "im2col_median_ms",
                           "non_bmm_median_ms", "max_abs_vs_fp64",
                           "allclose_fp64_1e-3", "median_op_gain_vs_256")}
                      for s, a in payload["arms"].items()}, indent=1))
    print(json.dumps({"stability": stability, "errors": list(payload["errors"])}, indent=1))
    print("SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())