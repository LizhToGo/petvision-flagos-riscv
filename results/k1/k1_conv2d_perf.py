#!/usr/bin/env python3
"""K1: where does FlagGems SpacemiT two-kernel Conv2d (#9823) lose time,
and does a zero-copy 1x1/stride1/pad0 path help?

Real PetVision checkpoint + real image, FP32, batch=1, torch threads=8.
All JIT compilation happens in warm-up forwards; measured forwards are separate.

Outputs (written on the machine that runs it):
  --out-profile  layer decomposition + native/vendor aggregates + layout microbench
  --out-ab       alternating native/vendor pairs, 1x1 operator A/B, patched-model A/B

The installed FlagGems package is never modified.  The 1x1 candidate lives only
in this file and reuses the installed ``bmm_kernel`` with the same wall-clock
layout/accumulator; the whole-model patched arm swaps the live
``flag_gems.conv2d`` attribute before ``use_gems(include=["conv2d"])``
registration, which FlagGems' registrar resolves at __enter__ time.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def now() -> float:
    return time.perf_counter()


def ms(dt: float) -> float:
    return dt * 1e3


def median(xs):
    return statistics.median(xs) if xs else None


def pair(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def wrap_kernel_runs(vendor_fn, kernel_name: str):
    """Wrap the real LibEntry.run captured in the vendor function globals."""
    kernel = vendor_fn.__globals__[kernel_name]
    target = kernel if hasattr(kernel, "run") else getattr(kernel, "fn", kernel)
    original = target.run
    rec = []

    def counted(*args, **kwargs):
        t0 = now()
        try:
            return original(*args, **kwargs)
        finally:
            rec.append(ms(now() - t0))

    target.run = counted
    return target, original, rec


def restore_kernel(target, original):
    target.run = original


def cpu_snapshot():
    fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in fields]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return idle, sum(vals)


def loadavg():
    return Path("/proc/loadavg").read_text().strip()


def env_payload():
    import flag_gems
    import triton
    target = target_obj = None
    try:
        target_obj = triton.runtime.driver.active.get_current_target()
        target = str(target_obj)
    except Exception:
        pass
    try:
        from triton.backends.spine_triton.driver import CPUDriver

        sync_src = inspect.getsource(CPUDriver.synchronize)
    except Exception:
        sync_src = None
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "triton": getattr(triton, "__version__", None),
        "triton_target": target,
        "triton_target_num_threads": getattr(target_obj, "num_threads", None),
        "flag_gems": getattr(flag_gems, "__version__", None),
        "vendor": getattr(flag_gems, "vendor_name", None),
        "conv2d_module": getattr(flag_gems.conv2d, "__module__", None),
        "torch_num_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "env": {k: v for k, v in os.environ.items()
                if k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TRITON_NUM_THREADS",
                         "GEMS_VENDOR", "TRITON_CACHE_DIR")},
        "cpu_driver_synchronize_source": sync_src,
        "loadavg": loadavg(),
    }


def conv_meta(module, inp, out):
    return {
        "input": list(inp.shape),
        "weight": list(module.weight.shape),
        "output": list(out.shape),
        "stride": list(pair(module.stride)),
        "padding": list(pair(module.padding)),
        "dilation": list(pair(module.dilation)),
        "groups": int(module.groups),
        "bias": module.bias is not None,
    }


def category(meta):
    kh, kw = meta["weight"][2], meta["weight"][3]
    sh, sw = meta["stride"]
    ph, pw = meta["padding"]
    if max(sh, sw) > 1:
        return "downsample"
    if kh == 7:
        return "stem"
    if kh == 1 and kw == 1 and ph == 0 and pw == 0:
        return "1x1_s1"
    if kh == 3 and kw == 3:
        return "3x3_s1"
    return "other"


def aggregate(runs, metas):
    """runs: list of {"layers": [[idx, ms, im2col_ms, bmm_ms], ...]}"""
    out = {}
    for cat in ("stem", "downsample", "1x1_s1", "3x3_s1", "other"):
        idxs = [i for i, m in enumerate(metas) if m["category"] == cat]
        if not idxs:
            continue
        entries = []
        for r in runs:
            by_idx = {e[0]: e for e in r["layers"]}
            entries.append([
                sum(by_idx[i][1] for i in idxs),
                None if by_idx[idxs[0]][2] is None else sum(by_idx[i][2] for i in idxs),
                None if by_idx[idxs[0]][3] is None else sum(by_idx[i][3] for i in idxs),
            ])
        row = {
            "count": len(idxs),
            "layer_ms_median": round(median([e[0] for e in entries]), 4),
            "layer_ms_per_rep": [[None if v is None else round(v, 4) for v in e] for e in entries],
        }
        if entries[0][1] is not None:
            row["im2col_ms_median"] = round(median([e[1] for e in entries]), 4)
            row["bmm_ms_median"] = round(median([e[2] for e in entries]), 4)
            row["residual_ms_median"] = round(
                median([e[0] - e[1] - e[2] for e in entries]), 4)
        out[cat] = row
    return out


def resolve_fast_bmm(input, weight, bias, variant, V, triton, torch_device_fn):
    """Reuse the installed bmm_kernel; only the row source changes.

    variant "direct": feed NCHW storage with buf strides (1, H*W) -> no copy.
    variant "nhwc"  : one permute().contiguous() then a contiguous (M, C) view.
    """
    N, C, H, W = input.shape
    OC = weight.shape[0]
    assert N == 1 and weight.shape[1] == C
    M = H * W
    K = C
    output = torch.empty((N, OC, H, W), dtype=input.dtype, device=input.device)
    weight_flat = weight.reshape(OC, K).contiguous()
    bias_ptr = bias.contiguous() if bias is not None else torch.empty(
        0, device=input.device, dtype=input.dtype)
    if variant == "direct":
        buf = input.permute(0, 2, 3, 1)  # view, NCHW -> NHWC logical
        s0, s1, s2 = C * H * W, 1, H * W
    else:
        buf = input.permute(0, 2, 3, 1).contiguous().view(N, M, K)
        s0, s1, s2 = M * K, K, 1
    TILE_M = 32 if M >= 32 else 8
    TILE_N = max(16, min(64, triton.next_power_of_2(OC)))
    BLOCK_K = max(32, min(256, triton.next_power_of_2(K)))
    num_tiles_n = triton.cdiv(OC, TILE_N)
    num_tiles_m = triton.cdiv(M, TILE_M)
    total_tiles = num_tiles_m * num_tiles_n
    output_3d = output.view(N, OC, M)
    with torch_device_fn.device(input.device):
        V.bmm_kernel[(min(total_tiles, V.MAX_PROGRAMS),)](
            weight_flat, bias_ptr, buf, output_3d,
            OC, M, K, N,
            weight_flat.stride(0), weight_flat.stride(1),
            s0, s1, s2,
            output_3d.stride(0), output_3d.stride(1), output_3d.stride(2),
            TILE_M=TILE_M, TILE_N=TILE_N, BLOCK_K=BLOCK_K,
            NUM_TILES_M=num_tiles_m, NUM_TILES_N=num_tiles_n,
            HAS_BIAS=bias is not None,
            MICRO_M=8, MICRO_K=8, MICRO_N=16,
        )
    return output


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--x86-logits", default="", help="JSON with x86 reference logits")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--patch-pairs", type=int, default=5)
    ap.add_argument("--profile-reps", type=int, default=3)
    ap.add_argument("--op-pairs", type=int, default=8)
    ap.add_argument("--atol", type=float, default=2e-3)
    ap.add_argument("--out-profile", required=True)
    ap.add_argument("--out-ab", required=True)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    import flag_gems
    import importlib
    import triton
    from flag_gems.runtime import torch_device_fn
    V = importlib.import_module("_spacemit.ops.conv2d")
    import triton.language as tl  # noqa: F401  (kept for parity with vendor)

    from petvision_forward import image_input, load_model, logits_metrics

    ORIG_CONV = flag_gems.conv2d
    assert getattr(flag_gems.conv2d, "__module__", "") == "_spacemit.ops.conv2d", \
        flag_gems.conv2d.__module__
    orig_is_module_fn = ORIG_CONV is V.conv2d

    model, checkpoint, class_names = load_model(Path(args.weights))
    image_size = int(checkpoint.get("image_size", 256))
    tensor, image_meta = image_input(Path(args.image), image_size)
    inputs = tensor.unsqueeze(0)

    names = {}
    conv_modules = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            names[id(mod)] = name
            conv_modules.append(mod)

    env = env_payload()
    profile = {
        "schema": 1,
        "kind": "k1_conv2d_layer_profile",
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "env": env,
        "input": image_meta,
        "model": {
            "conv2d_layers": len(conv_modules),
            "names": [names[id(m)] for m in conv_modules],
            "branch": {
                "ORIG_CONV": f"{ORIG_CONV.__module__}.{ORIG_CONV.__name__}",
                "flag_gems_conv_is_spacemit_module_fn": orig_is_module_fn,
                "im2col_kernel": type(V.im2col_kernel).__name__,
                "bmm_kernel": type(V.bmm_kernel).__name__,
                "max_programs": V.MAX_PROGRAMS,
            },
        },
    }
    ab = {
        "schema": 1,
        "kind": "k1_conv2d_ab",
        "generated_at": profile["generated_at"],
        "env": env,
        "model": "PetVision ResNet-50 37-class",
        "config": {
            "threads": torch.get_num_threads(),
            "pairs": args.pairs,
            "patch_pairs": args.patch_pairs,
            "op_pairs": args.op_pairs,
            "profile_reps": args.profile_reps,
            "batch": 1,
            "dtype": "float32",
            "registered_scope": ["conv2d"],
        },
        "notes": [
            "native = ATen CPU; vendor = FlagGems SpacemiT #9823 conv2d registered via"
            " flag_gems.use_gems(include=['conv2d'], record=False).",
            "Cold JIT compilation is excluded: every measured forward happens after"
            " warm-up forwards in the same process.",
            "CPU Triton driver synchronize() is a no-op and launcher timing hooks wrap"
            " the kernel call itself; see env.cpu_driver_synchronize_source.",
        ],
    }

    def forward():
        return model(inputs)

    def vendor_ctx(fn=None):
        flag_gems.conv2d = ORIG_CONV if fn is None else fn
        return flag_gems.use_gems(include=["conv2d"], record=False)

    # ---------------- compile + warm-up (excluded from measurements)
    print("PHASE warmup", flush=True)
    with torch.no_grad():
        native_warm = forward()
        forward()
    with vendor_ctx():
        with torch.no_grad():
            vendor_warm = forward()
            forward()
    assert torch.isfinite(vendor_warm).all()
    ab["numerics"] = {
        "warmup_vendor_vs_native_max_abs": float(
            (vendor_warm - native_warm).abs().max().item()),
        "warmup_native_top1": int(native_warm.argmax()),
        "warmup_vendor_top1": int(vendor_warm.argmax()),
    }

    # ---------------- hook-off alternating model A/B
    print("PHASE model_ab", flush=True)
    load_before = loadavg()
    idle0, total0 = cpu_snapshot()
    pairs = []
    last_native = last_vendor = None
    for i in range(args.pairs):
        order = "native_first" if i % 2 == 0 else "vendor_first"
        rec = {"pair": i, "order": order}
        if order == "native_first":
            t0 = now(); last_native = forward(); rec["native_ms"] = ms(now() - t0)
            with vendor_ctx():
                t0 = now(); last_vendor = forward(); rec["vendor_ms"] = ms(now() - t0)
        else:
            with vendor_ctx():
                t0 = now(); last_vendor = forward(); rec["vendor_ms"] = ms(now() - t0)
            t0 = now(); last_native = forward(); rec["native_ms"] = ms(now() - t0)
        rec["logits_max_abs_diff"] = float((last_native - last_vendor).abs().max().item())
        pairs.append(rec)
    idle1, total1 = cpu_snapshot()
    cpu_busy = 1.0 - (idle1 - idle0) / max(1, (total1 - total0))
    ab["model_ab"] = {
        "pairs": pairs,
        "medians": {
            "native_ms": median([p["native_ms"] for p in pairs]),
            "vendor_ms": median([p["vendor_ms"] for p in pairs]),
            "max_logits_diff": max(p["logits_max_abs_diff"] for p in pairs),
        },
        "cpu_busy_frac_during_ab": round(cpu_busy, 4),
        "loadavg_before_ab": load_before,
        "loadavg_after_ab": loadavg(),
        "samples_ms": {
            "native": [round(p["native_ms"], 4) for p in pairs],
            "vendor": [round(p["vendor_ms"], 4) for p in pairs],
        },
    }

    # ---------------- numerics: vendor / native vs x86 and each other
    x86 = None
    if args.x86_logits:
        raw = json.loads(Path(args.x86_logits).read_text())
        x86 = torch.tensor(raw["logits"], dtype=torch.float32)
    ab["numerics"].update({
        "vendor_vs_native": logits_metrics(last_vendor, last_native, args.atol, args.atol),
        "native_vs_x86": (logits_metrics(last_native, x86, args.atol, args.atol)
                          if x86 is not None else None),
        "vendor_vs_x86": (logits_metrics(last_vendor, x86, args.atol, args.atol)
                          if x86 is not None else None),
        "top1_class": class_names[int(last_vendor.argmax())],
    })

    # ---------------- sync evidence: call vs call+read
    print("PHASE sync_check", flush=True)
    x_stem = inputs
    w_stem = conv_modules[0].weight
    def conv_once():
        return F.conv2d(x_stem, w_stem, None, 2, 3)
    ts, tr = [], []
    for _ in range(3):
        t0 = now(); y = conv_once(); ts.append(ms(now() - t0))
        t0 = now(); y = conv_once(); float(y.flatten()[0]); tr.append(ms(now() - t0))
    ab["sync_check"] = {
        "note": "call-only vs call+read; equal times with synchronize()==pass means"
                " the CPU launch has already completed on return",
        "conv_call_ms": [round(v, 4) for v in ts],
        "conv_call_plus_read_ms": [round(v, 4) for v in tr],
        "delta_ms_median": round(median(tr) - median(ts), 4),
    }

    # ---------------- 1x1 fast-path prototype availability
    print("PHASE op_ab", flush=True)
    real_acts = {}
    target_keys = [(64, 56, 56), (256, 14, 14), (512, 7, 7)]

    def pre_capture(module, inp):
        w = module.weight
        if (tuple(w.shape[2:]) != (1, 1) or pair(module.stride) != (1, 1)
                or pair(module.padding) != (0, 0) or module.groups != 1):
            return
        x = inp[0]
        key = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        if key in real_acts:
            return
        if key in target_keys or (key[0] >= 256 and key[1] <= 14
                                  and x.numel() <= 1_500_000):
            real_acts[key] = {
                "input": x.detach().clone(),
                "weight": w.detach().clone(),
                "bias": None if module.bias is None else module.bias.detach().clone(),
                "name": names[id(module)],
            }

    # ---------------- per-layer profile with hooks (separate forwards)
    layer_meta = []
    layer_runs = {"native": [], "vendor": []}
    run_totals = {}
    capture_done = False

    def run_profile(backend, rep):
        nonlocal capture_done
        for m in conv_modules:
            m._k1_rec = None
        stack = []
        wrapped = None
        if backend == "vendor":
            wrapped = [
                wrap_kernel_runs(V.conv2d, "im2col_kernel"),
                wrap_kernel_runs(V.conv2d, "bmm_kernel"),
            ]
        hooks = []

        def pre(module, inp):
            stack.append({
                "name": names[id(module)],
                "t0": now(),
                "ci": len(wrapped[0][2]) if wrapped else 0,
                "cb": len(wrapped[1][2]) if wrapped else 0,
            })
        def post(module, inp, out):
            s = stack.pop()
            rec = {
                "name": s["name"],
                "ms": ms(now() - s["t0"]),
                "meta": conv_meta(module, inp[0], out),
            }
            if wrapped:
                rec["im2col_ms"] = sum(wrapped[0][2][s["ci"]:])
                rec["bmm_ms"] = sum(wrapped[1][2][s["cb"]:])
                rec["n_im2col"] = len(wrapped[0][2]) - s["ci"]
                rec["n_bmm"] = len(wrapped[1][2]) - s["cb"]
            layer_meta.append(rec["meta"]) if not capture_done else None
            layer_runs[backend].append({"rep": rep, "rec": rec})
        for m in conv_modules:
            hooks.append(m.register_forward_pre_hook(pre))
            hooks.append(m.register_forward_hook(post))
        try:
            t0 = now()
            if backend == "vendor":
                with vendor_ctx():
                    out = forward()
            else:
                out = forward()
            total = ms(now() - t0)
            return total, out
        finally:
            for h in hooks:
                h.remove()
            if wrapped:
                restore_kernel(wrapped[0][0], wrapped[0][1])
                restore_kernel(wrapped[1][0], wrapped[1][1])

    # capture real activations used by the 1x1 operator A/B
    hooks = [m.register_forward_pre_hook(pre_capture) for m in conv_modules]
    with vendor_ctx():
        with torch.no_grad():
            forward()
    for h in hooks:
        h.remove()
    assert real_acts, "failed to capture real 1x1 activations"
    priority = [k for k in target_keys if k in real_acts]
    extra = sorted(k for k in real_acts if k not in priority)
    keep = (priority + extra)[:4]
    real_acts = {k: real_acts[k] for k in keep}

    # profile: native and vendor reps, alternating
    for rep in range(args.profile_reps):
        if rep % 2 == 0:
            seq = ("native", "vendor")
        else:
            seq = ("vendor", "native")
        for backend in seq:
            total, _ = run_profile(backend, rep)
            run_totals[(backend, rep)] = total
            print(f"  profile {backend} rep{rep}: {total:.1f} ms", flush=True)

    # layer meta is appended per (native) post-hook; keep first len(conv_modules)
    metas = layer_meta[:len(conv_modules)]
    for m, meta in zip(conv_modules, metas):
        meta["category"] = category(meta)
        meta["name"] = names[id(m)]
    # reorder vendor/native recs by module order for stable aggregation
    def rep_layers(backend, rep):
        recs = [r["rec"] for r in layer_runs[backend] if r["rep"] == rep]
        by_name = {r["name"]: r for r in recs}
        out = []
        for i, m in enumerate(conv_modules):
            r = by_name[names[id(m)]]
            out.append([
                i, round(r["ms"], 4),
                None if backend == "native" else round(r["im2col_ms"], 4),
                None if backend == "native" else round(r["bmm_ms"], 4),
            ])
        return out

    def backend_runs(backend):
        runs = []
        for rep in range(args.profile_reps):
            total = [run_totals[(backend, rep)]]
            layers = rep_layers(backend, rep)
            runs.append({
                "rep": rep,
                "total_ms": round(total[0], 4),
                "sum_layer_ms": round(sum(e[1] for e in layers), 4),
                "sum_im2col_ms": (None if backend == "native"
                                  else round(sum(e[2] for e in layers), 4)),
                "sum_bmm_ms": (None if backend == "native"
                               else round(sum(e[3] for e in layers), 4)),
                "layers": layers,
            })
        return runs

    native_runs = backend_runs("native")
    vendor_runs = backend_runs("vendor")
    profile["profile"] = {
        "layers": [dict(meta, index=i) for i, meta in enumerate(metas)],
        "native": {"runs": native_runs, "groups": aggregate(native_runs, metas)},
        "vendor": {"runs": vendor_runs, "groups": aggregate(vendor_runs, metas)},
        "kernel_launches_per_forward": {
            "im2col": [int(sum(r["n_im2col"] for r in
                               [x["rec"] for x in layer_runs["vendor"] if x["rep"] == rep]))
                       for rep in range(args.profile_reps)],
            "bmm": [int(sum(r["n_bmm"] for r in
                            [x["rec"] for x in layer_runs["vendor"] if x["rep"] == rep]))
                    for rep in range(args.profile_reps)],
            "conv2d_calls": len(conv_modules),
        },
    }
    Path(args.out_profile).write_text(json.dumps(profile, indent=1) + "\n", encoding="utf-8")
    Path(args.out_ab).write_text(json.dumps(ab, indent=1) + "\n", encoding="utf-8")
    print("WROTE_EARLY_PROFILE_AND_AB", flush=True)

    # ---------------- layout/alloc microbenchmark (outside timed forwards)
    layout = []
    for m, meta in zip(conv_modules, metas):
        x = torch.randn(meta["input"], dtype=torch.float32)
        N, C, H, W = meta["input"]
        M = (H + 2 * meta["padding"][0] - meta["weight"][2]) // meta["stride"][0] + 1
        KM = M * M
        K = C * meta["weight"][2] * meta["weight"][3]
        perm, alloc = [], []
        for _ in range(3):
            t0 = now(); x.permute(0, 2, 3, 1).contiguous(); perm.append(ms(now() - t0))
            t0 = now(); torch.empty((1, KM, K), dtype=torch.float32); alloc.append(ms(now() - t0))
        layout.append({
            "name": meta["name"],
            "im2col_bytes": KM * K * 4,
            "permute_contiguous_ms": round(median(perm), 4),
            "im2col_alloc_ms": round(median(alloc), 4),
        })
    profile["layout_microbench"] = {
        "note": "median of 3, outside timed forwards; approximates the wrapper's"
                " layout copy and im2col allocation per layer",
        "layers": layout,
        "sum_permute_contiguous_ms": round(sum(e["permute_contiguous_ms"] for e in layout), 4),
        "sum_im2col_alloc_ms": round(sum(e["im2col_alloc_ms"] for e in layout), 4),
        "sum_im2col_bytes": sum(e["im2col_bytes"] for e in layout),
        "sum_im2col_bytes_1x1_s1": sum(
            e["im2col_bytes"] for e, m in zip(layout, metas) if m["category"] == "1x1_s1"),
    }
    for path, payload in ((args.out_profile, profile), (args.out_ab, ab)):
        Path(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("WROTE_EARLY_PROFILE_AND_AB", flush=True)

    # ---------------- 1x1 operator paired A/B on captured real matrices
    def conv_vendor(x, w, b):
        return V.conv2d(x, w, b, 1, 0, 1, 1)

    def conv_native(x, w, b):
        return F.conv2d(x, w, b, 1, 0, 1, 1)

    def conv_fast(x, w, b, variant):
        return resolve_fast_bmm(x, w, b, variant, V, triton, torch_device_fn)

    arm_defs = {
        "native": conv_native,
        "vendor": conv_vendor,
        "fast_direct": lambda x, w, b: conv_fast(x, w, b, "direct"),
        "fast_nhwc": lambda x, w, b: conv_fast(x, w, b, "nhwc"),
    }
    op_ab = []
    for key, blob in sorted(real_acts.items()):
        x, w, b = blob["input"], blob["weight"], blob["bias"]
        entry = {
            "name": blob["name"],
            "capture_key": list(key),
            "input": list(x.shape),
            "weight": list(w.shape),
            "M": int(x.shape[2] * x.shape[3]),
            "K": int(w.shape[1]),
            "OC": int(w.shape[0]),
            "real_activation": True,
            "arms": {},
            "availability": {},
        }
        ref64 = F.conv2d(x.double(), w.double(),
                         None if b is None else b.double(), 1, 0)
        # availability + validation
        for arm, fn in arm_defs.items():
            try:
                y = fn(x, w, b)
                entry["availability"][arm] = True
                diff = (y.double() - ref64).abs()
                entry.setdefault("validation", {})[arm] = {
                    "finite": bool(torch.isfinite(y).all()),
                    "max_abs_vs_fp64": float(diff.max()),
                    "allclose_1e-3": bool(torch.allclose(y.double(), ref64, atol=1e-3, rtol=1e-3)),
                    "max_abs_vs_vendor": float((y - conv_vendor(x, w, b)).abs().max()),
                }
            except Exception:
                entry["availability"][arm] = False
                entry["validation"] = entry.get("validation", {})
                entry["validation"][arm] = {"error": traceback.format_exc(limit=4)}
        # warm all available arms
        for arm, fn in arm_defs.items():
            if entry["availability"][arm]:
                for _ in range(2):
                    fn(x, w, b)
        samples = {arm: [] for arm in arm_defs if entry["availability"][arm]}
        for r in range(args.op_pairs):
            arms = list(samples)
            if r % 2:
                arms = list(reversed(arms))
            for arm in arms:
                t0 = now(); y = arm_defs[arm](x, w, b); samples[arm].append(ms(now() - t0))
                del y
        entry["samples_ms"] = {k: [round(v, 4) for v in vals] for k, vals in samples.items()}
        entry["medians_ms"] = {
            k: round(median(v), 4) for k, v in samples.items()
        }
        # kernel-run evidence for one call per arm
        entry["kernels_per_call"] = {}
        for arm in ("vendor", "fast_direct", "fast_nhwc"):
            if not entry["availability"].get(arm):
                continue
            hooks = (wrap_kernel_runs(V.conv2d, "im2col_kernel"),
                     wrap_kernel_runs(V.conv2d, "bmm_kernel"))
            try:
                arm_defs[arm](x, w, b)
            finally:
                for t, o, _ in hooks:
                    restore_kernel(t, o)
            entry["kernels_per_call"][arm] = {
                "im2col": len(hooks[0][2]), "bmm": len(hooks[1][2])}
        op_ab.append(entry)
    ab["operator_1x1"] = {
        "note": "real activations/weights captured from the vendor forward;"
                " fast paths call the installed bmm_kernel with the same tile"
                " constants and the same weight/bias/output",
        "shapes": op_ab,
    }

    # ---------------- whole-model patched A/B (only if the operator wins)
    def is_fast_candidate(weight, stride, padding, dilation, groups):
        kh, kw = int(weight.shape[2]), int(weight.shape[3])
        sh, sw = pair(stride); ph, pw = pair(padding)
        dh, dw = pair(dilation)
        return (groups == 1 and kh == 1 and kw == 1 and sh == 1 and sw == 1
                and ph == 0 and pw == 0 and dh == 1 and dw == 1)

    wins = {}
    for entry in op_ab:
        vend = entry["medians_ms"].get("vendor")
        for arm in ("fast_direct", "fast_nhwc"):
            v = entry["medians_ms"].get(arm)
            if vend and v:
                wins.setdefault(arm, []).append(v / vend)
    best_variant = None
    if wins:
        best_variant = min(wins, key=lambda a: median(wins[a]))
        gain = 1.0 - median(wins[best_variant])
    else:
        gain = None
    patch = {"triggered": False, "best_variant": best_variant,
             "median_ratio_vs_vendor": (round(median(wins[best_variant]), 4)
                                        if best_variant else None)}
    if best_variant and gain is not None and median(wins[best_variant]) < 0.99:
        patch["triggered"] = True
        fast_count = {"n": 0}

        def routed(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            if is_fast_candidate(weight, stride, padding, dilation, groups):
                fast_count["n"] += 1
                return resolve_fast_bmm(input, weight, bias, best_variant,
                                        V, triton, torch_device_fn)
            return ORIG_CONV(input, weight, bias, stride, padding, dilation, groups)

        # warm both registered arms
        with vendor_ctx():
            forward()
        with vendor_ctx(routed):
            forward()

        def timed_arm(fn):
            with vendor_ctx(fn):
                t0 = now(); out = forward(); return ms(now() - t0), out

        pairs2 = []
        last_base = last_patch = None
        for i in range(args.patch_pairs):
            rec = {"pair": i}
            if i % 2 == 0:
                rec["baseline_ms"], last_base = timed_arm(None)
                rec["patched_ms"], last_patch = timed_arm(routed)
            else:
                rec["patched_ms"], last_patch = timed_arm(routed)
                rec["baseline_ms"], last_base = timed_arm(None)
            rec["logits_max_abs_diff"] = float((last_base - last_patch).abs().max().item())
            pairs2.append(rec)

        # launch counts on one patched forward
        fast_count["n"] = 0
        hooks = (wrap_kernel_runs(V.conv2d, "im2col_kernel"),
                 wrap_kernel_runs(V.conv2d, "bmm_kernel"))
        with vendor_ctx(routed):
            with torch.no_grad():
                out_patch = forward()
        for t, o, _ in hooks:
            restore_kernel(t, o)
        n_fast = fast_count["n"]
        n_cat = sum(1 for m in metas if m["category"] == "1x1_s1")
        patch.update({
            "pairs": pairs2,
            "medians": {
                "baseline_ms": median([p["baseline_ms"] for p in pairs2]),
                "patched_ms": median([p["patched_ms"] for p in pairs2]),
                "max_logits_diff": max(p["logits_max_abs_diff"] for p in pairs2),
            },
            "launch_counts_one_forward": {
                "conv2d_calls": len(conv_modules),
                "fast_path_calls": n_fast,
                "profile_category_1x1_s1": n_cat,
                "im2col_runs": len(hooks[0][2]),
                "bmm_runs": len(hooks[1][2]),
                "expected_im2col_runs": len(conv_modules) - n_cat,
            },
            "launch_counts_match": (
                n_fast == n_cat
                and len(hooks[1][2]) == len(conv_modules)
                and len(hooks[0][2]) == len(conv_modules) - n_cat
            ),
            "numerics": {
                "patched_vs_native": logits_metrics(out_patch, native_warm, args.atol, args.atol),
                "patched_vs_baseline": logits_metrics(out_patch, last_base, args.atol, args.atol),
                "patched_vs_x86": (logits_metrics(out_patch, x86, args.atol, args.atol)
                                   if x86 is not None else None),
                "top1_class": class_names[int(out_patch.argmax())],
            },
        })
    else:
        patch["reason"] = ("the 1x1 candidate was not faster than the vendor two-kernel"
                           " path on the captured real matrices"
                           if best_variant else "no 1x1 candidate compiled/ran")
    ab["patch_model"] = patch

    for path, payload in ((args.out_profile, profile), (args.out_ab, ab)):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"WROTE {p}", flush=True)

    summary = {
        "model_ab": ab["model_ab"]["medians"],
        "vendor_groups": {k: {kk: vv for kk, vv in v.items() if kk != "layer_ms_per_rep"}
                          for k, v in profile["profile"]["vendor"]["groups"].items()},
        "native_groups": {k: {kk: vv for kk, vv in v.items() if kk != "layer_ms_per_rep"}
                          for k, v in profile["profile"]["native"]["groups"].items()},
        "kernel_launches": profile["profile"]["kernel_launches_per_forward"],
        "operator_1x1": {e["name"]: e["medians_ms"] for e in op_ab},
        "patch": {k: patch[k] for k in ("triggered", "best_variant",
                                        "median_ratio_vs_vendor") if k in patch},
    }
    print("SUMMARY_JSON_BEGIN")
    print(json.dumps(summary, indent=1))
    print("SUMMARY_JSON_END")
    print("DONE_K1_CONV2D_EXPERIMENT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())