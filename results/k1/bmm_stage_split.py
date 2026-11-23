#!/usr/bin/env python3
"""Split the K1 #9823 bmm hotspot into transform / scheduling / MMA stages.

Shape: x=(1,256,16,16), w=(256,256,3,3), s1 p1, no bias ->
M=256, OC=256, K=2304, TILE_M/N=32/64, BLOCK_K=256, 32 tiles/programs.

Arms (all FP32, same fixed seed data, isolated TRITON_CACHE_DIR):
  A_gridN     installed `_spacemit.ops.conv2d.bmm_kernel` at N programs
              (its grid-stride loop keeps the work constant) -> parallelism.
  A           installed kernel at grid=32, reference.
  B           our copy with the per-tile M x K -> K x M transpose replaced by a
              direct K-major load (`X` pre-transposed once outside the kernel).
              Same math/order: output must be bit-identical to A.
  C           A's loads + transpose, `smt.dot` replaced by vector reductions:
              a falsifiable memory+transform bound (cannot be smaller than the
              transform cost, so `A - C` bounds the MMA contribution).
  ext         wall time of the one-off `X.t().contiguous()` that B needs.

No profiler is used (Proton availability is probed separately); all numbers are
host wall clock around `kernel.run`, so they include launch cost.  Thread
evidence comes from /proc/self/task CPU-time deltas over a burst.
"""
from __future__ import annotations

import importlib
import json
import os
import statistics as st
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.language.extra.smt as smt

SEED = 20261123
ROUNDS = 8


@triton.jit
def bmm_km_kernel(
    weight_ptr,
    buf_ptr,
    output_ptr,
    OC,
    GEMM_M,
    GEMM_K,
    weight_stride_oc,
    weight_stride_k,
    buf_stride_k,
    buf_stride_m,
    output_stride_oc,
    output_stride_m,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_TILES_M: tl.constexpr,
    NUM_TILES_N: tl.constexpr,
    MICRO_M: tl.constexpr,
    MICRO_K: tl.constexpr,
    MICRO_N: tl.constexpr,
):
    """out[oc, m] = sum_k weight[oc, k] * buf[k, m] (K-major buffer)."""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_tiles = NUM_TILES_M * NUM_TILES_N
    num_k = (GEMM_K + BLOCK_K - 1) // BLOCK_K
    for tile in tl.range(pid, total_tiles, num_programs):
        block_m = (tile // NUM_TILES_N) * TILE_M
        block_n = (tile % NUM_TILES_N) * TILE_N
        acc = tl.zeros((TILE_N, TILE_M), dtype=tl.float32)
        acc = smt.view(acc, (0, 0), (TILE_N, TILE_M), (MICRO_N, MICRO_M))
        for k in tl.range(0, num_k):
            weight_block_ptr = tl.make_block_ptr(
                base=weight_ptr,
                shape=(OC, GEMM_K),
                strides=(weight_stride_oc, weight_stride_k),
                offsets=(block_n, k * BLOCK_K),
                block_shape=(TILE_N, BLOCK_K),
                order=(1, 0),
            )
            weight_tile = tl.load(weight_block_ptr, boundary_check=(0, 1))
            weight_packed = smt.view(
                weight_tile, (0, 0), (TILE_N, BLOCK_K), (MICRO_N, MICRO_K)
            )
            x_block_ptr = tl.make_block_ptr(
                base=buf_ptr,
                shape=(GEMM_K, GEMM_M),
                strides=(buf_stride_k, buf_stride_m),
                offsets=(k * BLOCK_K, block_m),
                block_shape=(BLOCK_K, TILE_M),
                order=(1, 0),
            )
            x_tile = tl.load(x_block_ptr, boundary_check=(0, 1))
            x_packed = smt.view(x_tile, (0, 0), (BLOCK_K, TILE_M), (MICRO_K, MICRO_M))
            acc += smt.dot(weight_packed, x_packed)
        acc = smt.view(acc, (0, 0), (TILE_N, TILE_M), (1, 1))
        acc = acc.to(output_ptr.dtype.element_ty)
        output_block_ptr = tl.make_block_ptr(
            base=output_ptr,
            shape=(OC, GEMM_M),
            strides=(output_stride_oc, output_stride_m),
            offsets=(block_n, block_m),
            block_shape=(TILE_N, TILE_M),
            order=(1, 0),
        )
        tl.store(output_block_ptr, acc, boundary_check=(0, 1))


@triton.jit
def bmm_nomma_kernel(
    weight_ptr,
    buf_ptr,
    output_ptr,
    OC,
    GEMM_M,
    GEMM_K,
    weight_stride_oc,
    weight_stride_k,
    buf_stride_n,
    buf_stride_m,
    buf_stride_k,
    output_stride_oc,
    output_stride_m,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_TILES_M: tl.constexpr,
    NUM_TILES_N: tl.constexpr,
    MICRO_M: tl.constexpr,
    MICRO_K: tl.constexpr,
    MICRO_N: tl.constexpr,
):
    """A's loads, transpose and packing, no matrix multiply (memory bound)."""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_tiles = NUM_TILES_M * NUM_TILES_N
    num_k = (GEMM_K + BLOCK_K - 1) // BLOCK_K
    for tile in tl.range(pid, total_tiles, num_programs):
        block_m = (tile // NUM_TILES_N) * TILE_M
        block_n = (tile % NUM_TILES_N) * TILE_N
        acc = tl.zeros((TILE_N, TILE_M), dtype=tl.float32)
        for k in tl.range(0, num_k):
            weight_block_ptr = tl.make_block_ptr(
                base=weight_ptr,
                shape=(OC, GEMM_K),
                strides=(weight_stride_oc, weight_stride_k),
                offsets=(block_n, k * BLOCK_K),
                block_shape=(TILE_N, BLOCK_K),
                order=(1, 0),
            )
            weight_tile = tl.load(weight_block_ptr, boundary_check=(0, 1))
            im2col_block_ptr = tl.make_block_ptr(
                base=buf_ptr,
                shape=(1, GEMM_M, GEMM_K),
                strides=(buf_stride_n, buf_stride_m, buf_stride_k),
                offsets=(0, block_m, k * BLOCK_K),
                block_shape=(1, TILE_M, BLOCK_K),
                order=(2, 1, 0),
            )
            im2col_tile = tl.load(im2col_block_ptr, boundary_check=(0, 1, 2))
            im2col_tile = tl.trans(tl.reshape(im2col_tile, (TILE_M, BLOCK_K)))
            acc += tl.sum(im2col_tile, axis=0)[None, :]
            acc += tl.sum(weight_tile, axis=1)[:, None]
        acc = acc.to(output_ptr.dtype.element_ty)
        output_block_ptr = tl.make_block_ptr(
            base=output_ptr,
            shape=(OC, GEMM_M),
            strides=(output_stride_oc, output_stride_m),
            offsets=(block_n, block_m),
            block_shape=(TILE_N, TILE_M),
            order=(1, 0),
        )
        tl.store(output_block_ptr, acc, boundary_check=(0, 1))


def now():
    return time.perf_counter()


def ms(dt):
    return dt * 1e3


def med(xs):
    return st.median(xs) if xs else None


def task_cpu():
    out = {}
    for tid in os.listdir("/proc/self/task"):
        try:
            st_ = Path(f"/proc/self/task/{tid}/stat").read_text().split()
            comm = Path(f"/proc/self/task/{tid}/comm").read_text().strip()
        except OSError:
            continue
        out[tid] = {"u": int(st_[13]), "s": int(st_[14]), "comm": comm}
    return out


def thread_report(before, after, wall_s, tck):
    rows = []
    for tid, a in after.items():
        b = before.get(tid)
        if b is None:
            continue
        d = (a["u"] - b["u"] + a["s"] - b["s"]) / tck
        if d <= 0.0:
            continue
        rows.append({"tid": int(tid), "comm": a["comm"], "cpu_s": round(d, 4),
                     "affinity": sorted(os.sched_getaffinity(int(tid)))
                     if hasattr(os, "sched_getaffinity") else None})
    rows.sort(key=lambda r: -r["cpu_s"])
    total = sum(r["cpu_s"] for r in rows)
    return {
        "wall_s": round(wall_s, 4),
        "threads_seen": len(after),
        "threads_with_cpu": len(rows),
        "total_cpu_s": round(total, 4),
        "mean_parallel_width": round(total / wall_s, 3) if wall_s else None,
        "top": rows[:6],
    }


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    import flag_gems  # noqa: F401
    import triton as _t

    V = importlib.import_module("_spacemit.ops.conv2d")
    bmm = V.bmm_kernel

    g = torch.Generator().manual_seed(SEED)
    x = torch.randn((1, 256, 16, 16), generator=g, dtype=torch.float32)
    w = torch.randn((256, 256, 3, 3), generator=g, dtype=torch.float32)

    M, OC, K = 256, 256, 2304
    TILE_M = 32 if M >= 32 else 8
    TILE_N = max(16, min(64, _t.next_power_of_2(OC)))
    BLOCK_K = max(32, min(256, _t.next_power_of_2(K)))
    MICRO_M, MICRO_K, MICRO_N = 8, 8, 16
    n_tm, n_tn = _t.cdiv(M, TILE_M), _t.cdiv(OC, TILE_N)
    grid = n_tm * n_tn

    payload = {
        "kind": "k1_bmm_stage_split",
        "shape": {"input": [1, 256, 16, 16], "weight": [256, 256, 3, 3],
                  "stride": 1, "padding": 1, "bias": None, "dtype": "float32"},
        "seed": SEED,
        "config": {"M": M, "OC": OC, "K": K, "TILE_M": TILE_M, "TILE_N": TILE_N,
                   "BLOCK_K": BLOCK_K, "MICRO": [MICRO_M, MICRO_K, MICRO_N],
                   "num_tiles": [n_tm, n_tn], "total_tiles": grid},
        "env": {
            "torch": torch.__version__, "triton": _t.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "sched_clk_tck": os.sysconf("SC_CLK_TCK"),
            "triton_target": str(_t.runtime.driver.active.get_current_target()),
            "status_threads": [ln.strip() for ln in Path("/proc/self/status").read_text().splitlines()
                               if ln.startswith("Threads")],
            "loadavg": Path("/proc/loadavg").read_text().strip(),
            "triton_cache": os.environ.get("TRITON_CACHE_DIR"),
        },
        "rounds": [], "arms": {}, "errors": {},
    }

    weight_flat = w.reshape(OC, -1).contiguous()
    buf_mk = torch.randn((1, M, K), generator=torch.Generator().manual_seed(SEED + 3),
                         dtype=torch.float32)
    out_a = torch.empty((OC, M), dtype=torch.float32)
    out_b = torch.empty((OC, M), dtype=torch.float32)
    out_c = torch.empty((OC, M), dtype=torch.float32)

    def call_inst(grid_n):
        bmm[(grid_n,)](
            weight_flat, torch.empty(0, dtype=torch.float32), buf_mk, out_a,
            OC, M, K, 1,
            weight_flat.stride(0), weight_flat.stride(1),
            buf_mk.stride(0), buf_mk.stride(1), buf_mk.stride(2),
            OC * M, out_a.stride(0), out_a.stride(1),
            TILE_M=TILE_M, TILE_N=TILE_N, BLOCK_K=BLOCK_K,
            NUM_TILES_M=n_tm, NUM_TILES_N=n_tn, HAS_BIAS=False,
            MICRO_M=MICRO_M, MICRO_K=MICRO_K, MICRO_N=MICRO_N,
        )

    buf_km = torch.empty((K, M), dtype=torch.float32)

    def call_km():
        bmm_km_kernel[(grid,)](
            weight_flat, buf_km, out_b,
            OC, M, K,
            weight_flat.stride(0), weight_flat.stride(1),
            buf_km.stride(0), buf_km.stride(1),
            out_b.stride(0), out_b.stride(1),
            TILE_M=TILE_M, TILE_N=TILE_N, BLOCK_K=BLOCK_K,
            NUM_TILES_M=n_tm, NUM_TILES_N=n_tn,
            MICRO_M=MICRO_M, MICRO_K=MICRO_K, MICRO_N=MICRO_N,
        )

    def call_nomma():
        bmm_nomma_kernel[(grid,)](
            weight_flat, buf_mk, out_c,
            OC, M, K,
            weight_flat.stride(0), weight_flat.stride(1),
            buf_mk.stride(0), buf_mk.stride(1), buf_mk.stride(2),
            out_c.stride(0), out_c.stride(1),
            TILE_M=TILE_M, TILE_N=TILE_N, BLOCK_K=BLOCK_K,
            NUM_TILES_M=n_tm, NUM_TILES_N=n_tn,
            MICRO_M=MICRO_M, MICRO_K=MICRO_K, MICRO_N=MICRO_N,
        )

    def timed(fn):
        t0 = now()
        fn()
        return ms(now() - t0)

    # ---- warm up / compile (also records first-call cost) ----
    warm = {}
    for name, fn in (("A", lambda: call_inst(grid)),
                     ("B", call_km),
                     ("C", call_nomma)):
        try:
            t0 = now()
            fn()
            warm[name] = {"first_call_ms": round(ms(now() - t0), 1)}
            fn()
        except Exception:
            import traceback
            payload["errors"][name] = traceback.format_exc(limit=10)
    payload["warmup"] = warm
    if any(k in payload["errors"] for k in ("A", "B", "C")):
        Path("bmm_stage_hotspot.json").write_text(json.dumps(payload, indent=1) + "\n")
        print("COMPILE_ERRORS", list(payload["errors"]))
        print(payload["errors"])
        return 1

    # ---- one-off external transpose (what arm B needs outside the kernel) ----
    t0 = now()
    buf_km.copy_(buf_mk[0].t())
    ext_ms = ms(now() - t0)
    payload["external_transpose_ms"] = round(ext_ms, 3)

    # ---- numerics: A must equal B bit for bit; record FP64 of the arm ----
    call_inst(grid)
    call_km()
    call_nomma()
    # out[oc, m] = sum_k weight[oc, k] * buf[m, k]
    ref64 = weight_flat.double() @ buf_mk[0].double().t()  # (OC,K) @ (K,M)
    payload["numerics"] = {
        "A_vs_B_max_abs": float((out_a - out_b).abs().max()),
        "A_vs_B_bit_identical": bool(torch.equal(out_a, out_b)),
        "A_vs_fp64_max_abs": float((out_a.double() - ref64).abs().max()),
        "A_allclose_1e-3": bool(torch.allclose(out_a.double(), ref64, atol=1e-3, rtol=1e-3)),
        "A_finite": bool(torch.isfinite(out_a).all()),
        "C_is_different_schedule": float((out_c - out_a).abs().max()),
    }

    # ---- grid scaling (scheduling) ----
    scaling = {}
    for gsz in (1, 2, 4, 8, 16, 32):
        samples = [timed(lambda gsz=gsz: call_inst(gsz)) for _ in range(3)]
        scaling[str(gsz)] = {"median_ms": round(med(samples), 3),
                             "samples_ms": [round(s, 3) for s in samples]}
    payload["grid_scaling"] = scaling
    base = scaling["1"]["median_ms"]
    for gsz in scaling:
        payload["grid_scaling"][gsz]["speedup_vs_1"] = round(
            base / scaling[gsz]["median_ms"], 3)

    # ---- paired rounds: A, B, C rotated ----
    arms = {"A_installed": lambda: call_inst(grid), "B_km": call_km, "C_nomma": call_nomma}
    names = list(arms)
    rounds = []
    for r in range(ROUNDS):
        order = names[r % len(names):] + names[:r % len(names)]
        rec = {"round": r, "order": order, "samples": {}}
        for name in order:
            rec["samples"][name] = round(timed(arms[name]), 3)
        rounds.append(rec)
    payload["rounds"] = rounds
    for name in names:
        vals = [r["samples"][name] for r in rounds]
        payload["arms"][name] = {
            "samples_ms": vals, "median_ms": round(med(vals), 3),
            "min_ms": round(min(vals), 3), "max_ms": round(max(vals), 3)}
    med_a = payload["arms"]["A_installed"]["median_ms"]
    for name in ("B_km", "C_nomma"):
        payload["arms"][name]["delta_vs_A_pct"] = round(
            100.0 * (med_a - payload["arms"][name]["median_ms"]) / med_a, 2)
        payload["arms"][name]["rounds_faster_than_A"] = sum(
            1 for r in rounds if r["samples"][name] < r["samples"]["A_installed"])
    payload["arms"]["B_cold_start_ms"] = round(ext_ms + payload["arms"]["B_km"]["median_ms"], 3)

    # ---- thread evidence over a burst ----
    tck = os.sysconf("SC_CLK_TCK")
    bursts = {}
    for name, fn, n in (("A_installed", lambda: call_inst(grid), 20),
                        ("C_nomma", call_nomma, 20)):
        before = task_cpu()
        t0 = now()
        for _ in range(n):
            fn()
        wall = now() - t0
        after = task_cpu()
        rep = thread_report(before, after, wall, tck)
        rep["calls"] = n
        rep["per_call_ms"] = round(ms(wall) / n, 3)
        bursts[name] = rep
    payload["threads"] = bursts

    # ---- whole operator reference (vendor conv2d, includes prep) ----
    op_samples = []
    conv = lambda: V.conv2d(x, w, None, 1, 1, 1, 1)
    conv()
    for _ in range(5):
        op_samples.append(round(timed(conv), 3))
    ref64_op = F.conv2d(x.double(), w.double(), None, stride=1, padding=1)
    out_op = conv()
    payload["operator"] = {
        "conv2d_samples_ms": op_samples,
        "conv2d_median_ms": round(med(op_samples), 3),
        "max_abs_vs_fp64": float((out_op.double() - ref64_op).abs().max()),
        "allclose_1e-3": bool(torch.allclose(out_op.double(), ref64_op, atol=1e-3, rtol=1e-3)),
        "finite": bool(torch.isfinite(out_op).all()),
    }

    payload["env"]["loadavg_end"] = Path("/proc/loadavg").read_text().strip()
    Path("bmm_stage_hotspot.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("SUMMARY_BEGIN")
    print(json.dumps({k: payload[k] for k in ("numerics", "grid_scaling", "arms",
                                              "threads", "operator",
                                              "external_transpose_ms")},
                     indent=1)[:4000])
    print("SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())