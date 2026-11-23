#!/usr/bin/env python3
"""PetVision ResNet-50: native ATen vs #7909 SpacemiT ``conv2d`` on K1.

Loads the real course checkpoint, the real acceptance image and the x86
reference logits (all read-only) through ``petvision_forward``.  Only the
``conv2d`` operator is registered from an isolated FlagGems snapshot via
``flag_gems.use_gems(include=["conv2d"], record=False)``; every other operator
stays native.

What this script records
------------------------
* one instrumented, untimed forward that attributes every effective vendor
  Conv2d call to a layer and to ``conv2d_kernel`` (implicit GEMM) or
  ``bmm_kernel`` (1x1/stride1/pad0).  Logical ``LibEntry.run`` entries are
  separated from the real hot-path launches on the cached
  ``CompiledKernel.run``; ``JITFunction.run`` is reported only as the
  first-call tuning/compilation lane, because on this FlagGems version a cache
  hit calls ``kernel[grid](...)`` directly.
* direct evidence that no call fell back to the generic Conv2d: public
  ``GEMS_SPACEMIT CONV2D`` log count, per-layer vendor kernel-entry count and a
  counter around the snapshot's private ``_general_conv2d`` fallback.  The
  ``TorchDispatchMode`` ATen counter is diagnostic only (different PyTorch
  versions may expose ``aten::convolution`` or ``aten::conv2d``), never a pass
  condition.
* at least ``--pairs`` alternating native/vendor rounds (order flips), one full
  forward per timed sample, no hooks/logging/profiling in the timed region.
* 37-class logits vs the same-process native forward and vs the x86 reference
  at atol=rtol=2e-3, Top-1 name/probability, finite/max-abs, load average,
  environment and source paths.

The installed FlagGems package is never modified.  Everything for the run
(snapshot copy, Triton cache, FlagGems tuning DB) should live in scratch; set
``TRITON_CACHE_DIR`` and ``FLAGGEMS_CACHE_DIR`` before starting the process.

Exit codes: 0 all checks pass, 2 the vendor path failed (diagnostics written),
3 precondition/import/registration failure.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import importlib.metadata as md
import json
import logging
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from petvision_forward import (
    image_input,
    load_model,
    logits_metrics,
    topk_summary,
)

EXPECTED_VENDOR_MODULE = "_spacemit.ops.conv2d"
PUBLIC_LOG_MESSAGE = "GEMS_SPACEMIT CONV2D"


def now() -> float:
    return time.perf_counter()


def ms(dt: float) -> float:
    return dt * 1e3


def median(xs):
    return statistics.median(xs) if xs else None


def loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return "unavailable"


def rss_kb() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "processor")):
                if line.lower().startswith("processor"):
                    continue
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def wheel_meta(name: str) -> dict:
    info = {"distribution": name}
    try:
        dist = md.distribution(name)
        info["version"] = dist.version
        info["dist_info"] = str(getattr(dist, "_path", "") or "")
        try:
            info["requires_python"] = dist.metadata.get("Requires-Python")
        except Exception:  # pragma: no cover - metadata is best effort
            pass
    except Exception as exc:
        info["error"] = f"{exc.__class__.__name__}: {exc}"
    return info


def collect_env(flaggems_src: str) -> dict:
    info = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "env": {
            key: os.environ.get(key)
            for key in (
                "PYTHONPATH",
                "GEMS_VENDOR",
                "FLAGGEMS_VENDOR",
                "TRITON_CACHE_DIR",
                "FLAGGEMS_CACHE_DIR",
                "FLAGGEMS_DB_URL",
                "SPINE_TRITON_TARGET_ARCH",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TRITON_NUM_THREADS",
            )
        },
        "wheels": {
            name: wheel_meta(name)
            for name in ("torch", "torchvision", "triton", "flag-gems")
        },
        "sys_path_head": sys.path[:10],
        "loadavg_start": loadavg(),
        "rss_kb_start": rss_kb(),
    }
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except Exception as exc:  # pragma: no cover
        info["torchvision"] = f"unavailable: {exc.__class__.__name__}"
    try:
        import triton

        info["triton"] = triton.__version__
        info["triton_file"] = getattr(triton, "__file__", None)
        try:
            target = triton.runtime.driver.active.get_current_target()
            info["triton_target"] = str(target)
            info["triton_target_num_threads"] = getattr(target, "num_threads", None)
        except Exception as exc:  # pragma: no cover
            info["triton_target"] = f"unavailable: {exc.__class__.__name__}"
    except Exception as exc:  # pragma: no cover
        info["triton"] = f"unavailable: {exc.__class__.__name__}"
    try:
        import flag_gems

        info["flag_gems"] = {
            "version": getattr(flag_gems, "__version__", None),
            "file": getattr(flag_gems, "__file__", None),
            "vendor": getattr(flag_gems, "vendor_name", None),
            "device": str(getattr(flag_gems, "device", None)),
            "has_use_gems": hasattr(flag_gems, "use_gems"),
            "public_conv2d_module": getattr(
                getattr(flag_gems, "conv2d", None), "__module__", None
            ),
            "conv_like_names": sorted(
                name for name in dir(flag_gems) if "conv" in name.lower()
            ),
        }
        gf = Path(getattr(flag_gems, "__file__", "") or "").resolve()
        info["flag_gems_under_expected_src"] = (
            bool(flaggems_src) and str(gf).startswith(str(Path(flaggems_src).resolve()))
        )
        info["expected_flag_gems_src"] = str(Path(flaggems_src).resolve()) if flaggems_src else None
    except Exception as exc:  # pragma: no cover
        info["flag_gems"] = f"unavailable: {exc.__class__.__name__}: {exc}"
    return info


def vendor_module() -> tuple:
    """Return (flag_gems, module, conv2d_fn) for the registered public op."""
    import flag_gems

    V = importlib.import_module(EXPECTED_VENDOR_MODULE)
    fn = getattr(flag_gems, "conv2d", None)
    if fn is None:
        raise RuntimeError("flag_gems.conv2d is missing")
    if getattr(fn, "__module__", None) != EXPECTED_VENDOR_MODULE:
        raise RuntimeError(
            f"flag_gems.conv2d resolved to {getattr(fn, '__module__', None)!r}, "
            f"expected {EXPECTED_VENDOR_MODULE!r}"
        )
    return flag_gems, V, fn


def find_registered_conv2d() -> tuple | None:
    """Locate the exact (name, function) pair the registrar will register."""
    import flag_gems

    for entry in getattr(flag_gems, "_FULL_CONFIG", ()):  # diagnostic only
        try:
            name, fn = entry
        except Exception:
            continue
        if name == "conv2d":
            return fn
    return None


class KernelCounters:
    """Count logical kernel entries and raw Triton launches per Conv2d layer."""

    def __init__(self) -> None:
        self.total: dict[str, int] = {
            "conv2d_kernel_logical": 0,
            "bmm_kernel_logical": 0,
            "conv2d_kernel_jit_first": 0,
            "bmm_kernel_jit_first": 0,
            "general_conv2d_fallback": 0,
        }
        self.compiled_launches: dict[str, int] = {}
        self.by_layer: dict[str, dict[str, int]] = {}
        self.layer: str | None = None
        self.reset()

    def reset(self) -> dict:
        snap = {
            "total": dict(self.total),
            "compiled_launches": dict(self.compiled_launches),
            "by_layer": {
                layer: dict(counts) for layer, counts in self.by_layer.items()
            },
        }
        self.total = {"conv2d_kernel_logical": 0, "bmm_kernel_logical": 0,
                      "conv2d_kernel_jit_first": 0, "bmm_kernel_jit_first": 0,
                      "general_conv2d_fallback": 0}
        self.compiled_launches = {}
        self.by_layer = {}
        self.layer = None
        return snap

    def hit_compiled(self, name: str) -> None:
        self.compiled_launches[name] = self.compiled_launches.get(name, 0) + 1
        if self.layer is not None:
            counts = self.by_layer.setdefault(self.layer, {})
            key = f"compiled:{name}"
            counts[key] = counts.get(key, 0) + 1

    def hit(self, kind: str) -> None:
        self.total[kind] = self.total.get(kind, 0) + 1
        if self.layer is not None:
            counts = self.by_layer.setdefault(self.layer, {})
            counts[kind] = counts.get(kind, 0) + 1


def wrap_method(obj, attr: str, counters: KernelCounters, kind: str) -> tuple:
    original = getattr(obj, attr)

    def counted(*args, **kwargs):
        counters.hit(kind)
        return original(*args, **kwargs)

    setattr(obj, attr, counted)
    return obj, attr, original


def unwrap(handle) -> None:
    obj, attr, original = handle
    setattr(obj, attr, original)


def instrument_vendor(V, counters: KernelCounters) -> list:
    """Patch kernel entries and the real hot-path launch. Returns handles.

    On the pinned FlagGems ``LibEntry.run`` a cache hit calls
    ``kernel[grid](*args)`` on a cached ``CompiledKernel``; it does not go
    through ``JITFunction.run``.  ``JITFunction.run`` therefore only counts
    first-call tuning/compilation launches.  The real per-call launches are
    counted on ``triton.compiler.compiler.CompiledKernel.run``.
    """
    handles = []
    for attr, kernel, tag in (
        ("conv2d_kernel", getattr(V, "conv2d_kernel", None), "conv2d_kernel"),
        ("bmm_kernel", getattr(V, "bmm_kernel", None), "bmm_kernel"),
    ):
        if kernel is None:
            continue
        if hasattr(kernel, "run"):
            handles.append(wrap_method(kernel, "run", counters, f"{tag}_logical"))
        jit = getattr(kernel, "jit_function", None)
        if jit is not None and hasattr(jit, "run"):
            handles.append(
                wrap_method(jit, "run", counters, f"{tag}_jit_first")
            )

    try:
        from triton.compiler.compiler import CompiledKernel

        # ``CompiledKernel.run`` is a property on this Triton build and
        # ``__getitem__`` returns a ``runner`` closure that calls it.  Wrap the
        # closure so every real hot-path launch is counted.
        original_compiled_getitem = CompiledKernel.__getitem__

        def counted_compiled_getitem(self, grid):
            runner = original_compiled_getitem(self, grid)
            name = getattr(self, "name", None)
            if not name:
                metadata = getattr(self, "metadata", None)
                name = getattr(metadata, "name", None) or type(self).__name__

            def counted_runner(*args, **kwargs):
                counters.hit_compiled(str(name))
                return runner(*args, **kwargs)

            return counted_runner

        CompiledKernel.__getitem__ = counted_compiled_getitem
        handles.append(("__class_attr__", CompiledKernel, "__getitem__",
                        original_compiled_getitem))
    except Exception:  # pragma: no cover - older Triton layout
        pass

    general = getattr(V, "_general_conv2d", None)
    if general is not None:
        def counted_general(*args, _original=general, **kwargs):
            counters.hit("general_conv2d_fallback")
            return _original(*args, **kwargs)

        V._general_conv2d = counted_general
        handles.append(("__module_dict__", V, "_general_conv2d",
                        general))
    return handles


def unwrap_all(handles) -> None:
    for handle in reversed(handles):
        if len(handle) == 3:
            unwrap(handle)
        else:  # module dict style
            _, module, attr, original = handle
            setattr(module, attr, original)


class AtenCounter(TorchDispatchMode):
    """Count ATen dispatch keys for one untimed forward."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        schema = getattr(func, "_schema", None)
        key = (
            f"{schema.name}.{schema.overload_name or 'default'}"
            if schema is not None
            else str(func)
        )
        self.counts[key] = self.counts.get(key, 0) + 1
        return func(*args, **(kwargs or {}))


class LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:  # pragma: no cover
            pass


def phase_summary(counters: KernelCounters, layers_seen: dict, elapsed: float,
                  extra: dict | None = None) -> dict:
    snap = counters.reset()
    per = snap["total"]
    logical = per.get("conv2d_kernel_logical", 0) + per.get("bmm_kernel_logical", 0)
    compiled = snap["compiled_launches"]
    conv_compiled = sum(
        count for name, count in compiled.items() if "conv2d_kernel" in name
    )
    bmm_compiled = sum(
        count for name, count in compiled.items() if "bmm_kernel" in name
    )
    matched = conv_compiled + bmm_compiled
    raw = matched if matched else sum(compiled.values())
    out = {
        "elapsed_ms_untimed": round(ms(elapsed), 3),
        "logical_kernel_calls": {
            "conv2d_kernel": per.get("conv2d_kernel_logical", 0),
            "bmm_kernel": per.get("bmm_kernel_logical", 0),
            "total": logical,
        },
        "compiled_kernel_launches": dict(compiled),
        "hot_path_launches": {
            "conv2d_kernel": conv_compiled,
            "bmm_kernel": bmm_compiled,
            "total": raw,
            "name_matched": bool(matched),
        },
        "first_call_jit_launches": {
            "conv2d_kernel": per.get("conv2d_kernel_jit_first", 0),
            "bmm_kernel": per.get("bmm_kernel_jit_first", 0),
            "total": per.get("conv2d_kernel_jit_first", 0)
            + per.get("bmm_kernel_jit_first", 0),
            "note": "JITFunction.run is the tuning/first-call lane on this "
            "FlagGems version; hot cache hits use CompiledKernel.run",
        },
        "hot_launches_per_logical_call": (
            round(raw / logical, 3) if logical else None
        ),
        "general_conv2d_fallback_calls": per.get("general_conv2d_fallback", 0),
        "layers": {
            name: {"module_calls": count, **snap["by_layer"].get(name, {})}
            for name, count in layers_seen.items()
        },
    }
    if extra:
        out.update(extra)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--x86-logits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--atol", type=float, default=2e-3)
    ap.add_argument("--rtol", type=float, default=2e-3)
    ap.add_argument("--require-vendor", default="spacemit")
    ap.add_argument("--flaggems-src", default="")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    out_path = Path(args.out)
    weights_path = Path(args.weights).expanduser().resolve()
    image_path = Path(args.image).expanduser().resolve()
    x86_path = Path(args.x86_logits).expanduser().resolve()
    for path in (weights_path, image_path, x86_path):
        if not path.is_file():
            raise SystemExit(f"missing read-only input: {path}")

    payload = {
        "schema": 1,
        "kind": "k1_conv2d_pr_7909_model_ab",
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "note": args.note,
        "environment": collect_env(args.flaggems_src),
        "inputs": {
            "weights": str(weights_path),
            "image": str(image_path),
            "x86_logits": str(x86_path),
            "read_only": True,
        },
        "config": {
            "pairs": args.pairs,
            "warmup": args.warmup,
            "threads": torch.get_num_threads(),
            "dtype": "float32",
            "batch": 1,
            "registered_scope": ["conv2d"],
            "record": False,
            "atol": args.atol,
            "rtol": args.rtol,
            "timed_forward_count_per_sample": 1,
        },
        "checks": {},
    }

    def dump(payload_obj, exit_code):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload_obj, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {out_path}", flush=True)
        return exit_code

    weight_stat = weights_path.stat()
    payload["inputs"]["weights_size_bytes"] = weight_stat.st_size
    payload["inputs"]["weights_mtime_ns_before"] = weight_stat.st_mtime_ns

    # ---- model / input / reference (same code path as petvision_forward)
    model, checkpoint, class_names = load_model(weights_path)
    model.eval()
    image_size = int(checkpoint.get("image_size", 256))
    tensor, image_meta = image_input(image_path, image_size)
    inputs = tensor.unsqueeze(0)
    payload["model"] = {
        "architecture": checkpoint.get("architecture"),
        "num_classes": len(class_names),
        "image_size": image_size,
        "conv2d_layers": sum(1 for m in model.modules() if isinstance(m, nn.Conv2d)),
    }
    payload["input"] = {**image_meta, "shape": list(inputs.shape)}

    x86_raw = json.loads(x86_path.read_text(encoding="utf-8"))
    x86_logits = torch.tensor(x86_raw["logits"], dtype=torch.float32).reshape(1, -1)
    if x86_logits.numel() != len(class_names):
        payload["checks"]["x86_reference_shape"] = False
        payload["error"] = (
            f"x86 logits have {x86_logits.numel()} entries, model has {len(class_names)}"
        )
        return dump(payload, 3)
    payload["checks"]["x86_reference_shape"] = True

    def forward():
        return model(inputs)

    # ---- preconditions: the snapshot must be first on the path
    try:
        flag_gems, V, public_fn = vendor_module()
    except Exception:
        payload["error"] = traceback.format_exc(limit=12)
        return dump(payload, 3)
    payload["vendor"] = {
        "module_file": getattr(V, "__file__", None),
        "public_fn_module": getattr(public_fn, "__module__", None),
        "public_fn_is_module_fn": public_fn is getattr(V, "conv2d", None),
        "flag_gems_file": getattr(flag_gems, "__file__", None),
        "vendor_name": getattr(flag_gems, "vendor_name", None),
        "has_conv2d_kernel": hasattr(V, "conv2d_kernel"),
        "has_bmm_kernel": hasattr(V, "bmm_kernel"),
        "has_general_conv2d_fallback": hasattr(V, "_general_conv2d"),
        "registered_fn_is_module_fn": find_registered_conv2d() is getattr(V, "conv2d", None),
        "kernel_trace": {
            name: {
                "libentry_run": hasattr(getattr(V, name, None), "run"),
                "jit_run_first_call_only": hasattr(
                    getattr(getattr(V, name, None), "jit_function", None), "run"
                ),
            }
            for name in ("conv2d_kernel", "bmm_kernel")
        },
        "compiled_kernel_trace": hasattr(
            __import__("triton.compiler.compiler", fromlist=["CompiledKernel"]),
            "CompiledKernel",
        ),
    }
    if args.require_vendor and getattr(flag_gems, "vendor_name", None) != args.require_vendor:
        payload["error"] = (
            f"vendor mismatch: {getattr(flag_gems, 'vendor_name', None)!r} != "
            f"{args.require_vendor!r}"
        )
        return dump(payload, 3)
    if not payload["vendor"]["public_fn_is_module_fn"]:
        payload["error"] = "flag_gems.conv2d is not the snapshot's _spacemit.ops.conv2d.conv2d"
        return dump(payload, 3)

    # ---- untimed native reference forward
    with torch.no_grad():
        native_logits = forward()
    payload["native"] = {
        "logits": [float(v) for v in native_logits.detach().cpu().reshape(-1)],
        "top1": topk_summary(native_logits, class_names),
        "finite": bool(torch.isfinite(native_logits).all()),
    }
    payload["checks"]["native_forward_ok"] = True

    # ---- native warmup (2 by default)
    for _ in range(args.warmup):
        with torch.no_grad():
            forward()

    # ---- vendor instrumentation (untimed): first call = autotune, then warm
    counters = KernelCounters()
    layers_seen: dict[str, int] = {}
    layer_current = {"name": None}
    conv_modules = []
    names = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            names[id(module)] = name
            conv_modules.append(module)

    def pre_hook(module, _inputs):
        layer_current["name"] = names[id(module)]
        counters.layer = layer_current["name"]

    def post_hook(module, _inputs, _output):
        layers_seen[counters.layer] = layers_seen.get(counters.layer, 0) + 1
        layer_current["name"] = None
        counters.layer = None

    hooks = []
    for module in conv_modules:
        hooks.append(module.register_forward_pre_hook(pre_hook))
        hooks.append(module.register_forward_hook(post_hook))

    handles = instrument_vendor(V, counters)
    phases = {}
    payload["vendor_probe"] = phases
    try:
        with flag_gems.use_gems(include=["conv2d"], record=False):
            # phase 1: first vendor forward, autotuning/compilation happens here
            t0 = now()
            with torch.no_grad():
                out_first = forward()
            phases["first_forward_autotune"] = phase_summary(
                counters, layers_seen, now() - t0
            )
            layers_seen.clear()

            # phase 2: two warm forwards (cache hit path)
            t0 = now()
            for _ in range(args.warmup):
                with torch.no_grad():
                    forward()
            phases["warm_forwards"] = phase_summary(
                counters, layers_seen, now() - t0
            )
            layers_seen.clear()

            # phase 3: dedicated instrumented untimed forward with ATen count,
            # public vendor log capture and no timing claims
            log_capture = LogCapture()
            logger = logging.getLogger(EXPECTED_VENDOR_MODULE)
            old_level, old_propagate = logger.level, logger.propagate
            logger.addHandler(log_capture)
            logger.setLevel(logging.DEBUG)
            aten = AtenCounter()
            t0 = now()
            try:
                with aten:
                    with torch.no_grad():
                        out_probe = forward()
                aten_counts = dict(sorted(aten.counts.items()))
                aten_error = None
            except Exception:
                aten_counts = {}
                aten_error = traceback.format_exc(limit=8)
                with torch.no_grad():
                    out_probe = forward()
            finally:
                logger.removeHandler(log_capture)
                logger.setLevel(old_level)
                logger.propagate = old_propagate
            public_logs = sum(PUBLIC_LOG_MESSAGE in msg for msg in log_capture.messages)
            phases["instrumented_forward"] = phase_summary(
                counters,
                layers_seen,
                now() - t0,
                extra={
                    "aten_dispatch_counts": aten_counts,
                    "aten_dispatch_error": aten_error,
                    "public_vendor_log_messages": public_logs,
                    "log_message_sample": log_capture.messages[:3],
                },
            )
            layers_seen.clear()

            # registered scope proof while the context is active
            try:
                registered = flag_gems.all_registered_ops()
                if isinstance(registered, dict):
                    registered = list(registered)
                payload["vendor"]["registered_ops"] = sorted(map(str, registered))
            except Exception as exc:  # pragma: no cover - diagnostic
                payload["vendor"]["registered_ops_error"] = (
                    f"{exc.__class__.__name__}: {exc}"
                )

            # two clean warmups after instrumentation so the measured region
            # has no hooks/wrappers/log handlers attached
            for _ in range(args.warmup):
                with torch.no_grad():
                    forward()
    except Exception:
        payload["error"] = traceback.format_exc(limit=16)
        payload["failure_context"] = {
            "last_layer": layer_current["name"],
            "current_kernel_counters": dict(counters.total),
            "phase_snapshots": {
                key: value for key, value in phases.items()
            },
        }
        try:
            payload["failure_context"]["diagnosis"] = diagnose_failure(
                V, model, inputs, names
            )
        except Exception:
            payload["failure_context"]["diagnosis"] = traceback.format_exc(limit=12)
        return dump(payload, 2)
    finally:
        unwrap_all(handles)
        for hook in hooks:
            hook.remove()

    # ---- numerics of the instrumented forward vs native
    payload["probe_numerics"] = {
        "first_forward_vs_native_max_abs": float(
            (out_first.detach() - native_logits).abs().max()
        ),
        "probe_forward_vs_native_max_abs": float(
            (out_probe.detach() - native_logits).abs().max()
        ),
        "probe_forward_finite": bool(torch.isfinite(out_probe).all()),
    }
    instrumented = phases.get("instrumented_forward", {})
    payload["checks"].update(
        {
            "module_conv2d_calls_53": bool(instrumented.get("layers"))
            and sum(v["module_calls"] for v in instrumented["layers"].values()) == 53,
            "logical_vendor_kernel_calls_53": (
                instrumented.get("logical_kernel_calls", {}).get("total") == 53
            ),
            "no_general_conv2d_fallback": (
                instrumented.get("general_conv2d_fallback_calls") == 0
            ),
            "public_vendor_log_53": instrumented.get("public_vendor_log_messages") == 53,
            "post_warm_raw_equals_logical": (
                phases.get("warm_forwards", {}).get(
                    "hot_launches_per_logical_call"
                )
                == 1.0
                and instrumented.get("hot_launches_per_logical_call") == 1.0
            ),
        }
    )
    payload["checks"]["all_effective_calls_vendor"] = all(
        payload["checks"].get(key)
        for key in (
            "module_conv2d_calls_53",
            "logical_vendor_kernel_calls_53",
            "no_general_conv2d_fallback",
            "public_vendor_log_53",
        )
    )

    # ---- alternating timed A/B (clean; no hooks/log/profile)
    def vendor_ctx():
        return flag_gems.use_gems(include=["conv2d"], record=False)

    samples = []
    last_native = None
    last_vendor = None
    load_before = loadavg()
    try:
        for pair in range(args.pairs):
            order = "native_first" if pair % 2 == 0 else "vendor_first"
            rec = {"pair": pair, "order": order}
            if order == "native_first":
                with torch.no_grad():
                    t0 = now()
                    last_native = forward()
                    rec["native_ms"] = ms(now() - t0)
                with vendor_ctx():
                    with torch.no_grad():
                        t0 = now()
                        last_vendor = forward()
                        rec["vendor_ms"] = ms(now() - t0)
            else:
                with vendor_ctx():
                    with torch.no_grad():
                        t0 = now()
                        last_vendor = forward()
                        rec["vendor_ms"] = ms(now() - t0)
                with torch.no_grad():
                    t0 = now()
                    last_native = forward()
                    rec["native_ms"] = ms(now() - t0)
            rec["vendor_vs_native_max_abs"] = float(
                (last_vendor.detach() - last_native.detach()).abs().max()
            )
            rec["vendor_allclose_native"] = bool(
                torch.allclose(last_vendor, last_native, atol=args.atol, rtol=args.rtol)
            )
            rec["vendor_finite"] = bool(torch.isfinite(last_vendor).all())
            rec["vendor_top1_index"] = int(last_vendor.argmax(dim=1)[0])
            samples.append(rec)
            print(
                f"pair {pair} {order}: native={rec['native_ms']:.1f} ms "
                f"vendor={rec['vendor_ms']:.1f} ms "
                f"diff={rec['vendor_vs_native_max_abs']:.2e}",
                flush=True,
            )
    except Exception:
        payload["error"] = traceback.format_exc(limit=16)
        payload["failure_context"] = {
            "phase": "timed_ab",
            "completed_pairs": len(samples),
            "samples": samples,
        }
        try:
            payload["failure_context"]["diagnosis"] = diagnose_failure(
                V, model, inputs, names
            )
        except Exception:
            payload["failure_context"]["diagnosis"] = traceback.format_exc(limit=12)
        return dump(payload, 2)

    native_ms = [s["native_ms"] for s in samples]
    vendor_ms = [s["vendor_ms"] for s in samples]
    vendor_wins = sum(v < n for n, v in zip(native_ms, vendor_ms))
    payload["model_ab"] = {
        "samples": samples,
        "native_ms": [round(v, 4) for v in native_ms],
        "vendor_ms": [round(v, 4) for v in vendor_ms],
        "median_native_ms": round(median(native_ms), 4),
        "median_vendor_ms": round(median(vendor_ms), 4),
        "median_ratio_vendor_over_native": round(
            median(vendor_ms) / median(native_ms), 4
        ),
        "vendor_win_rounds": vendor_wins,
        "pairs": args.pairs,
        "loadavg_before": load_before,
        "loadavg_after": loadavg(),
        "threads": torch.get_num_threads(),
    }

    # ---- full logits comparison (37 classes)
    vendor_final = last_vendor.detach().cpu().reshape(-1)
    native_final = native_logits.detach().cpu().reshape(-1)
    payload["logits"] = {
        "vendor": [float(v) for v in vendor_final],
        "native": [float(v) for v in native_final],
        "x86": [float(v) for v in x86_logits.reshape(-1)],
        "vendor_vs_native": logits_metrics(
            last_vendor, native_logits, args.atol, args.rtol
        ),
        "native_vs_x86": logits_metrics(
            native_logits, x86_logits, args.atol, args.rtol
        ),
        "vendor_vs_x86": logits_metrics(
            last_vendor, x86_logits, args.atol, args.rtol
        ),
        "vendor_top1": topk_summary(last_vendor, class_names),
    }
    payload["prediction"] = {
        "top1_class": class_names[int(vendor_final.argmax())],
        "top1_index": int(vendor_final.argmax()),
        "top1_probability": float(
            torch.softmax(vendor_final, dim=-1)[int(vendor_final.argmax())]
        ),
        "top5": topk_summary(last_vendor, class_names)["topk"],
    }
    vendor_metrics = payload["logits"]["vendor_vs_x86"]
    payload["checks"].update(
        {
            "vendor_finite": bool(torch.isfinite(vendor_final).all()),
            "vendor_vs_native_allclose": bool(
                payload["logits"]["vendor_vs_native"]["allclose"]
            ),
            "vendor_vs_x86_allclose": bool(vendor_metrics["allclose"]),
            "top1_agree_vs_native": bool(
                payload["logits"]["vendor_vs_native"]["top1_agree"]
            ),
            "top1_agree_vs_x86": bool(vendor_metrics["top1_agree"]),
        }
    )
    weight_stat_after = weights_path.stat()
    payload["inputs"]["weights_unchanged"] = (
        weight_stat_after.st_size == weight_stat.st_size
        and weight_stat_after.st_mtime_ns == weight_stat.st_mtime_ns
    )
    payload["checks"]["weights_unchanged"] = payload["inputs"]["weights_unchanged"]
    payload["environment"]["loadavg_end"] = loadavg()
    payload["environment"]["rss_kb_end"] = rss_kb()
    payload["passed"] = all(
        bool(v) for v in payload["checks"].values() if v is not None
    )
    print("CHECKS", json.dumps(payload["checks"], sort_keys=True), flush=True)
    return dump(payload, 0 if payload["passed"] else 1)


def diagnose_failure(V, model, inputs, names) -> dict:
    """Per-layer vendor-vs-native probe for the first failing ResNet layer."""
    captured = []

    def pre(module, inp):
        captured.append(
            {
                "name": names[id(module)],
                "x": inp[0].detach().clone(),
                "w": module.weight.detach().clone(),
                "b": None if module.bias is None else module.bias.detach().clone(),
                "stride": module.stride,
                "padding": module.padding,
                "dilation": module.dilation,
                "groups": module.groups,
            }
        )

    hooks = [
        module.register_forward_pre_hook(pre)
        for module in model.modules()
        if isinstance(module, nn.Conv2d)
    ]
    try:
        with torch.no_grad():
            model(inputs)
    finally:
        for hook in hooks:
            hook.remove()

    records = []
    first_failure = None
    for item in captured:
        rec = {
            "name": item["name"],
            "input": list(item["x"].shape),
            "weight": list(item["w"].shape),
            "stride": list(item["stride"]),
            "padding": list(item["padding"]),
            "dilation": list(item["dilation"]),
            "groups": item["groups"],
            "bias": item["b"] is not None,
        }
        try:
            with torch.no_grad():
                vendor_out = V.conv2d(
                    item["x"], item["w"], item["b"], item["stride"],
                    item["padding"], item["dilation"], item["groups"],
                )
            native_out = F.conv2d(
                item["x"], item["w"], item["b"], item["stride"],
                item["padding"], item["dilation"], item["groups"],
            )
            diff = (vendor_out.detach() - native_out.detach()).abs()
            rec.update(
                {
                    "vendor_ok": True,
                    "finite": bool(torch.isfinite(vendor_out).all()),
                    "max_abs_vs_native": float(diff.max()),
                    "allclose_1e-3": bool(
                        torch.allclose(vendor_out, native_out, atol=1e-3, rtol=1e-3)
                    ),
                    "zero_fraction": float((vendor_out == 0).float().mean()),
                }
            )
        except Exception:
            rec["vendor_ok"] = False
            rec["error"] = traceback.format_exc(limit=8)
        records.append(rec)
        if not rec["vendor_ok"] or not rec.get("allclose_1e-3", False):
            first_failure = rec
            break
    return {
        "captured_layers": len(captured),
        "probed_layers": len(records),
        "first_failure": first_failure,
        "records": records,
    }


if __name__ == "__main__":
    raise SystemExit(main())