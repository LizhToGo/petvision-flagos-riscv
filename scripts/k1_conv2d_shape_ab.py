#!/usr/bin/env python3
"""Shape-level Conv2d attribution for PetVision ResNet-50 on K1 (#7909).

This is a focused follow-up to ``k1_conv2d_model_ab.py``.  It does not run the
whole model A/B again.  Instead it:

* loads the real FP32 PetVision ResNet-50 checkpoint and the real acceptance
  image (read-only), with 8 torch threads;
* captures the geometry of every Conv2d call from one native forward, using
  forward pre-hooks, and groups calls whose input shape/stride, weight
  shape/stride, bias flag and conv stride/padding/dilation/groups are
  identical.  One real representative tensor and weight are cloned per group,
  preserving layout;
* for every distinct group, runs a locally warmed, alternating A/B between
  native ``torch.nn.functional.conv2d`` and the public pinned #7909
  ``flag_gems.conv2d`` on the same arguments, in ``torch.no_grad()``.  Defaults
  are 4 pairs and 2 warmups.  Warmup/JIT/autotune/setup time is excluded from
  the recorded samples;
* verifies that the public callable is exactly the snapshot's
  ``_spacemit.ops.conv2d.conv2d`` (not the generic FlagGems function) and
  records the actual import path, including the source root selected through
  ``PYTHONPATH``;
* checks the expected kernel route for every group (``bmm_kernel`` only for
  1x1/stride1/pad0/dilation1/group1, otherwise ``conv2d_kernel``) against an
  explicit prior model-evidence JSON, and/or a narrow untimed route trace on
  the warmed representative.  The evidence path uses the recorded per-layer
  physical ``CompiledKernel`` launches, not the public ``.module`` debug log;
* records raw paired milliseconds, group counts, per-layer mapping, medians and
  vendor-minus-native deltas, then computes a frequency-weighted conv-only
  estimate and separates implicit-GEMM groups from 1x1-BMM groups.  The
  estimate is explicitly not an end-to-end timing.

No logits, activations, weights or other tensor values are written.  Output
contains input filenames/hashes plus scalars, shapes, routes and timings only.

Exit codes:
  0 all checks pass
  1 a check failed (numerics, route, coverage, import pin, etc.)
  2 a benchmark/vendor call raised
  3 setup failed (import, evidence, model capture, read-only input)

Usage (paths are placeholders; the output path is the only write):
    source scripts/k1_env.sh
    export PYTHONPATH="<spine-FlagGems-src>:${PYTHONPATH}"
    python -u scripts/k1_conv2d_shape_ab.py \\
        --weights <best_slim.pt> --image <acceptance.jpg> \\
        --model-evidence results/k1/conv2d_pr_7909_model.json \\
        --flaggems-src <spine-FlagGems-src> \\
        --out <scratch>/conv2d_shape_ab.json \\
        --pairs 4 --warmup 2 --threads 8
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib
import importlib.metadata as md
import inspect
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Do not leave __pycache__ files in the read-only course/app or FlagGems tree.
sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    # Keep the course helper importable when the script is launched from the
    # repository root without placing the repository on PYTHONPATH.
    sys.path.append(str(_REPO_ROOT))

from petvision_forward import image_input, load_model

EXPECTED_VENDOR_MODULE = "_spacemit.ops.conv2d"
ROUTE_CONV = "conv2d_kernel"
ROUTE_BMM = "bmm_kernel"
ROUTES = (ROUTE_CONV, ROUTE_BMM)
ROUTE_LABEL = {
    ROUTE_CONV: "implicit GEMM (conv2d_kernel)",
    ROUTE_BMM: "1x1 BMM (bmm_kernel)",
}
COMMIT_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")
EXPECTED_CONV_LAYERS = 53


class SetupError(RuntimeError):
    """Precondition failure that must be distinguishable from a timing result."""


def now() -> float:
    return time.perf_counter()


def to_ms(seconds: float) -> float:
    return seconds * 1e3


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
            lowered = line.lower()
            if lowered.startswith("processor"):
                continue
            if lowered.startswith(("model name", "hardware", "processor")):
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path: Path) -> str | None:
    for parent in (path, *path.parents):
        head = parent / ".git" / "HEAD"
        if head.is_file():
            try:
                return head.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                return None
    return None


def commit_from_text(text) -> str | None:
    if not text:
        return None
    match = COMMIT_RE.search(str(text))
    return match.group(0) if match else None


def same_path(candidate: str, target: Path) -> bool:
    try:
        return Path(candidate).expanduser().resolve() == target
    except OSError:
        return False


def sanitize_payload(value, replacements: list[tuple[str, str]]):
    """Keep full private input paths out of the JSON, including tracebacks."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, str):
        for source, target in replacements:
            value = value.replace(source, target)
        return value
    if isinstance(value, list):
        return [sanitize_payload(item, replacements) for item in value]
    if isinstance(value, tuple):
        return [sanitize_payload(item, replacements) for item in value]
    if isinstance(value, dict):
        return {
            key: sanitize_payload(item, replacements)
            for key, item in value.items()
        }
    return value


def collect_env() -> dict:
    info = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "torch_mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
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
        "sys_path_head": [str(entry) for entry in sys.path[:12]],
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
    return info


def import_vendor(flaggems_src: str, require_vendor: str) -> dict:
    """Import and pin the public #7909 Conv2d callable.

    The checks here deliberately reject a generic ``flag_gems.conv2d`` and a
    ``_spacemit`` package that is not part of the same source tree as
    ``flag_gems``.  The returned proof records the actual files and the
    ``sys.path`` entry that selected them.
    """
    try:
        flag_gems = importlib.import_module("flag_gems")
    except Exception as exc:
        raise SetupError(
            f"cannot import flag_gems: {exc.__class__.__name__}: {exc}"
        ) from exc
    try:
        spacemit_pkg = importlib.import_module("_spacemit")
    except Exception:
        spacemit_pkg = None
    try:
        vendor = importlib.import_module(EXPECTED_VENDOR_MODULE)
    except Exception as exc:
        raise SetupError(
            f"cannot import {EXPECTED_VENDOR_MODULE}: "
            f"{exc.__class__.__name__}: {exc}"
        ) from exc

    public_fn = getattr(flag_gems, "conv2d", None)
    if public_fn is None:
        raise SetupError("flag_gems.conv2d is missing")
    public_module = getattr(public_fn, "__module__", None)
    if public_module != EXPECTED_VENDOR_MODULE:
        raise SetupError(
            f"flag_gems.conv2d resolved to {public_module!r}, expected "
            f"{EXPECTED_VENDOR_MODULE!r}"
        )
    module_fn = getattr(vendor, "conv2d", None)
    if module_fn is None:
        raise SetupError(f"{EXPECTED_VENDOR_MODULE}.conv2d is missing")
    if public_fn is not module_fn:
        raise SetupError(
            "flag_gems.conv2d is not the snapshot's "
            f"{EXPECTED_VENDOR_MODULE}.conv2d"
        )

    flag_gems_file = Path(getattr(flag_gems, "__file__", "") or "").resolve()
    if not flag_gems_file.is_file():
        raise SetupError(f"flag_gems.__file__ is not a file: {flag_gems_file}")
    src_root = (
        flag_gems_file.parent.parent
        if flag_gems_file.parent.name == "flag_gems"
        else flag_gems_file.parent
    )
    vendor_file = Path(getattr(vendor, "__file__", "") or "").resolve()
    if not vendor_file.is_file():
        raise SetupError(f"{EXPECTED_VENDOR_MODULE}.__file__ is not a file")
    try:
        public_source = Path(inspect.getsourcefile(public_fn)).resolve()
    except (TypeError, OSError):
        public_source = None

    expected_src = Path(flaggems_src).expanduser().resolve() if flaggems_src else None
    if expected_src is not None:
        if not expected_src.exists():
            raise SetupError(f"--flaggems-src does not exist: {expected_src}")
        flag_gems_under = (
            flag_gems_file == expected_src or expected_src in flag_gems_file.parents
        )
        vendor_under = (
            vendor_file == expected_src or expected_src in vendor_file.parents
        )
        if not flag_gems_under:
            raise SetupError(
                f"imported flag_gems is not under --flaggems-src: "
                f"{flag_gems_file} not under {expected_src}"
            )
        if not vendor_under:
            raise SetupError(
                f"imported {EXPECTED_VENDOR_MODULE} is not under "
                f"--flaggems-src: {vendor_file} not under {expected_src}"
            )
    else:
        flag_gems_under = None
        vendor_under = None

    vendor_under_src_root = (
        vendor_file == src_root or src_root in vendor_file.parents
    )
    spacemit_file = None
    if spacemit_pkg is not None:
        candidate = getattr(spacemit_pkg, "__file__", None)
        if candidate:
            spacemit_file = str(Path(candidate).resolve())

    sys_path_head = [str(entry) for entry in sys.path[:12]]
    src_index = None
    for index, entry in enumerate(sys.path):
        if same_path(entry, src_root):
            src_index = index
            break
    pythonpath_entries = [
        entry
        for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if entry
    ]
    src_on_pythonpath = any(
        same_path(entry, src_root) for entry in pythonpath_entries
    )

    vendor_name = getattr(flag_gems, "vendor_name", None)
    if require_vendor and vendor_name != require_vendor:
        raise SetupError(
            f"vendor mismatch: {vendor_name!r} != {require_vendor!r}"
        )

    proof = {
        "python_executable": sys.executable,
        "sys_path_head": sys_path_head,
        "flag_gems_file": str(flag_gems_file),
        "flag_gems_version": getattr(flag_gems, "__version__", None),
        "flag_gems_vendor": vendor_name,
        "flag_gems_device": str(getattr(flag_gems, "device", None)),
        "inferred_src_root": str(src_root),
        "src_root_sys_path_index": src_index,
        "src_root_on_pythonpath": src_on_pythonpath,
        "expected_src": str(expected_src) if expected_src else None,
        "flag_gems_under_expected_src": flag_gems_under,
        "vendor_under_expected_src": vendor_under,
        "vendor_under_flag_gems_src": vendor_under_src_root,
        "spacemit_file": spacemit_file,
        "conv2d_module_file": str(vendor_file),
        "conv2d_module_sha256": sha256_file(vendor_file),
        "conv2d_commit": commit_from_text(str(vendor_file)),
        "flag_gems_git_head": git_head(src_root),
        "public_fn_module": public_module,
        "public_fn_qualname": getattr(public_fn, "__qualname__", None),
        "public_fn_is_module_fn": public_fn is module_fn,
        "public_fn_source_file": (
            str(public_source) if public_source is not None else None
        ),
        "has_conv2d_kernel": hasattr(vendor, "conv2d_kernel"),
        "has_bmm_kernel": hasattr(vendor, "bmm_kernel"),
        "has_general_conv2d": hasattr(vendor, "_general_conv2d"),
    }
    pinned = (
        proof["public_fn_module"] == EXPECTED_VENDOR_MODULE
        and proof["public_fn_is_module_fn"]
        and proof["vendor_under_flag_gems_src"]
        and (
            expected_src is None
            or (proof["flag_gems_under_expected_src"] and proof["vendor_under_expected_src"])
        )
    )
    proof["public_conv2d_pinned"] = bool(pinned)
    proof["public_conv2d_not_generic"] = bool(
        proof["public_fn_module"] == EXPECTED_VENDOR_MODULE
    )
    if not pinned:
        raise SetupError("public Conv2d callable is not the pinned snapshot function")
    return {
        "flag_gems": flag_gems,
        "module": vendor,
        "public_fn": public_fn,
        "proof": proof,
    }


def _tuple_ints(value, field: str, layer: str) -> tuple:
    try:
        return tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise SetupError(f"{layer}: unsupported {field}={value!r}") from exc


def geometry_from(module: nn.Conv2d, args, layer: str) -> tuple[dict, tuple]:
    if not args or not isinstance(args[0], torch.Tensor):
        raise SetupError(f"{layer}: Conv2d hook received no input tensor")
    inputs = args[0]
    weight = module.weight
    bias = module.bias
    if weight is None:
        raise SetupError(f"{layer}: Conv2d has no weight")
    if module.padding_mode != "zeros":
        raise SetupError(
            f"{layer}: unsupported padding_mode={module.padding_mode!r}"
        )
    if inputs.dtype != torch.float32 or weight.dtype != torch.float32:
        raise SetupError(
            f"{layer}: expected float32 activations/weights, got "
            f"{inputs.dtype}/{weight.dtype}"
        )
    if bias is not None and bias.dtype != torch.float32:
        raise SetupError(f"{layer}: expected float32 bias, got {bias.dtype}")
    if module.groups != 1:
        raise SetupError(
            f"{layer}: grouped Conv2d (groups={module.groups}) is not part of "
            "the real PetVision model and is rejected by the vendored kernel"
        )

    stride = _tuple_ints(module.stride, "stride", layer)
    padding = _tuple_ints(module.padding, "padding", layer)
    dilation = _tuple_ints(module.dilation, "dilation", layer)
    groups = int(module.groups)

    input_shape = list(inputs.shape)
    weight_shape = list(weight.shape)
    if len(input_shape) != 4 or len(weight_shape) != 4:
        raise SetupError(f"{layer}: expected 4D input/weight")
    if weight_shape[1] * groups != input_shape[1]:
        raise SetupError(
            f"{layer}: weight in_channels {weight_shape[1]} does not match "
            f"input channels {input_shape[1]}"
        )

    key_obj = {
        "input_shape": input_shape,
        "input_stride": list(inputs.stride()),
        "input_dtype": str(inputs.dtype),
        "input_contiguous": bool(inputs.is_contiguous()),
        "weight_shape": weight_shape,
        "weight_stride": list(weight.stride()),
        "weight_dtype": str(weight.dtype),
        "weight_contiguous": bool(weight.is_contiguous()),
        "bias": bias is not None,
        "bias_shape": list(bias.shape) if bias is not None else None,
        "conv_stride": list(stride),
        "conv_padding": list(padding),
        "conv_dilation": list(dilation),
        "groups": groups,
        "padding_mode": module.padding_mode,
    }
    call_args = (inputs, weight, bias, stride, padding, dilation, groups)
    return key_obj, call_args


def expected_route(geometry: dict) -> str:
    kernel = geometry["weight_shape"][2:]
    if (
        kernel == [1, 1]
        and geometry["conv_stride"] == [1, 1]
        and geometry["conv_padding"] == [0, 0]
        and geometry["conv_dilation"] == [1, 1]
        and geometry["groups"] == 1
    ):
        return ROUTE_BMM
    return ROUTE_CONV


def gemm_shape(geometry: dict) -> dict:
    _, in_channels, height, width = geometry["input_shape"]
    out_channels, _, kernel_h, kernel_w = geometry["weight_shape"]
    stride_h, stride_w = geometry["conv_stride"]
    pad_h, pad_w = geometry["conv_padding"]
    dil_h, dil_w = geometry["conv_dilation"]
    groups = geometry["groups"]
    out_h = (height + 2 * pad_h - dil_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (width + 2 * pad_w - dil_w * (kernel_w - 1) - 1) // stride_w + 1
    return {
        "M": out_h * out_w,
        "K": (in_channels // groups) * kernel_h * kernel_w,
        "OC": out_channels,
        "output_spatial": [out_h, out_w],
    }


def capture_conv_cases(model: nn.Module, inputs: torch.Tensor) -> tuple[list, dict]:
    """Run one native forward and capture one representative per geometry."""
    conv_modules = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
    ]
    if len(conv_modules) != EXPECTED_CONV_LAYERS:
        raise SetupError(
            f"model has {len(conv_modules)} Conv2d modules, expected "
            f"{EXPECTED_CONV_LAYERS}"
        )
    names = {id(module): name for name, module in conv_modules}
    records: list[dict] = []
    cases: dict[str, dict] = {}
    order: list[str] = []

    def pre_hook(module, args):
        layer = names[id(module)]
        key_obj, call_args = geometry_from(module, args, layer)
        key = json.dumps(key_obj, sort_keys=True)
        records.append({"name": layer, "key": key})
        case = cases.get(key)
        if case is None:
            inputs_t, weight_t, bias_t, stride, padding, dilation, groups = call_args
            inputs_clone = inputs_t.detach().clone(memory_format=torch.preserve_format)
            weight_clone = weight_t.detach().clone(memory_format=torch.preserve_format)
            if list(inputs_clone.stride()) != key_obj["input_stride"]:
                raise SetupError(f"{layer}: input layout changed while cloning")
            if list(weight_clone.stride()) != key_obj["weight_stride"]:
                raise SetupError(f"{layer}: weight layout changed while cloning")
            case = {
                "case": f"g{len(order):02d}",
                "key_obj": key_obj,
                "representative_layer": layer,
                "layer_names": [],
                "x": inputs_clone,
                "w": weight_clone,
                "b": None if bias_t is None else bias_t.detach().clone(),
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "groups": groups,
            }
            cases[key] = case
            order.append(key)
        case["layer_names"].append(layer)

    hooks = [
        module.register_forward_pre_hook(pre_hook)
        for _, module in conv_modules
    ]
    try:
        with torch.no_grad():
            output = model(inputs)
    finally:
        for hook in hooks:
            hook.remove()

    total_calls = len(records)
    unique_names = len({record["name"] for record in records})
    counts = Counter(record["name"] for record in records)
    if total_calls != EXPECTED_CONV_LAYERS:
        raise SetupError(
            f"native forward made {total_calls} Conv2d calls, expected "
            f"{EXPECTED_CONV_LAYERS}"
        )
    if unique_names != EXPECTED_CONV_LAYERS:
        raise SetupError(
            f"native forward covered {unique_names} distinct Conv2d layers, "
            f"expected {EXPECTED_CONV_LAYERS}"
        )
    repeated = {name: count for name, count in counts.items() if count != 1}
    if repeated:
        raise SetupError(f"Conv2d layers called more than once: {repeated}")
    ordered_cases = [cases[key] for key in order]
    covered = sum(len(case["layer_names"]) for case in ordered_cases)
    if covered != EXPECTED_CONV_LAYERS:
        raise SetupError(
            f"grouped cases cover {covered} calls, expected "
            f"{EXPECTED_CONV_LAYERS}"
        )
    meta = {
        "mode": (
            "one native PetVision forward with Conv2d forward_pre_hooks; "
            "geometry grouped; one real activation/weight cloned per group"
        ),
        "module_calls": total_calls,
        "unique_module_names": unique_names,
        "distinct_cases": len(ordered_cases),
        "covered_calls": covered,
        "native_forward_finite": bool(torch.isfinite(output).all()),
        "representatives_preserve_layout": True,
    }
    return ordered_cases, meta


def load_model_evidence(path: Path, expected_names: set[str], current_vendor: dict) -> dict:
    """Validate and summarize the prior model A/B evidence without copying it."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SetupError(
            f"cannot read --model-evidence {path}: "
            f"{exc.__class__.__name__}: {exc}"
        ) from exc
    if raw.get("passed") is False:
        raise SetupError("model evidence is marked passed=false")

    probe = raw.get("vendor_probe") or {}
    phase = "instrumented_forward"
    instrumented = probe.get(phase)
    if not isinstance(instrumented, dict):
        raise SetupError(
            "model evidence has no vendor_probe.instrumented_forward section"
        )
    layers = instrumented.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise SetupError("model evidence instrumented_forward.layers is empty")

    evidence_names = set(layers)
    missing = sorted(expected_names - evidence_names)
    extra = sorted(evidence_names - expected_names)
    if missing or extra:
        raise SetupError(
            "model evidence layer coverage mismatch: "
            f"missing={missing[:5]} extra={extra[:5]} "
            f"(missing={len(missing)}, extra={len(extra)})"
        )
    if len(layers) != EXPECTED_CONV_LAYERS:
        raise SetupError(
            f"model evidence covers {len(layers)} layers, expected "
            f"{EXPECTED_CONV_LAYERS}"
        )

    layer_routes: dict[str, str] = {}
    module_calls_total = 0
    physical_total = 0
    physical_exact = True
    details = {}
    for name, entry in layers.items():
        if not isinstance(entry, dict):
            raise SetupError(f"model evidence entry for {name} is not an object")
        module_calls = entry.get("module_calls")
        if not isinstance(module_calls, int) or module_calls <= 0:
            raise SetupError(f"model evidence entry for {name} has no module_calls")
        module_calls_total += module_calls

        physical = []
        logical = []
        for route in ROUTES:
            hot_value = entry.get(f"compiled:{route}")
            if isinstance(hot_value, int) and hot_value > 0:
                physical.append(route)
            logical_value = entry.get(f"{route}_logical")
            if isinstance(logical_value, int) and logical_value > 0:
                logical.append(route)
        if len(physical) != 1:
            physical_exact = False
            raise SetupError(
                f"model evidence for {name} does not show exactly one physical "
                f"CompiledKernel route (compiled keys: {physical})"
            )
        route = physical[0]
        hot_count = entry.get(f"compiled:{route}")
        if hot_count != module_calls:
            physical_exact = False
        if len(logical) == 1 and logical[0] != route:
            raise SetupError(
                f"model evidence for {name}: logical route {logical[0]} != "
                f"physical route {route}"
            )
        layer_routes[name] = route
        physical_total += hot_count
        details[name] = {
            "module_calls": module_calls,
            "physical_route": route,
            "physical_launches": hot_count,
            "logical_route": logical[0] if len(logical) == 1 else None,
        }

    if module_calls_total != EXPECTED_CONV_LAYERS:
        raise SetupError(
            f"model evidence module_calls total is {module_calls_total}, "
            f"expected {EXPECTED_CONV_LAYERS} (one forward)"
        )
    if physical_total != EXPECTED_CONV_LAYERS:
        physical_exact = False

    hot = instrumented.get("hot_path_launches") or {}
    hot_total = hot.get("total")
    hot_named = hot.get("name_matched")
    if hot_total is None or hot_named is None:
        raise SetupError(
            "model evidence has no hot_path_launches total/name_matched"
        )
    logical = instrumented.get("logical_kernel_calls") or {}
    fallback = instrumented.get("general_conv2d_fallback_calls")
    public_logs = instrumented.get("public_vendor_log_messages")

    vendor_meta = raw.get("vendor") or {}
    evidence_public_module = vendor_meta.get("public_fn_module")
    evidence_public_is_module = vendor_meta.get("public_fn_is_module_fn")
    evidence_vendor_name = vendor_meta.get("vendor_name")
    evidence_module_file = vendor_meta.get("module_file")
    if evidence_public_module != EXPECTED_VENDOR_MODULE:
        raise SetupError(
            "model evidence was not produced with "
            f"{EXPECTED_VENDOR_MODULE}: {evidence_public_module!r}"
        )
    if evidence_public_is_module is False:
        raise SetupError("model evidence public Conv2d was not the module function")
    current_vendor_name = current_vendor["proof"]["flag_gems_vendor"]
    if evidence_vendor_name and current_vendor_name and (
        evidence_vendor_name != current_vendor_name
    ):
        raise SetupError(
            f"model evidence vendor {evidence_vendor_name!r} != current "
            f"vendor {current_vendor_name!r}"
        )

    evidence_commit = commit_from_text(evidence_module_file)
    current_commit = current_vendor["proof"]["conv2d_commit"]
    snapshot_match = None
    if evidence_commit and current_commit:
        snapshot_match = evidence_commit == current_commit
        if not snapshot_match:
            raise SetupError(
                "model evidence snapshot does not match the imported FlagGems "
                f"snapshot: {evidence_commit} != {current_commit}"
            )

    summary = {
        "provided": True,
        "file_name": path.name,
        "sha256": sha256_file(path),
        "kind": raw.get("kind"),
        "phase": phase,
        "layer_count": len(layers),
        "coverage_exact": not missing and not extra,
        "module_calls_total": module_calls_total,
        "physical_launches_total": physical_total,
        "physical_launch_per_layer": bool(physical_exact),
        "hot_path_launches": {
            "conv2d_kernel": hot.get("conv2d_kernel"),
            "bmm_kernel": hot.get("bmm_kernel"),
            "total": hot_total,
            "name_matched": hot_named,
        },
        "logical_kernel_calls": logical,
        "general_conv2d_fallback_calls": fallback,
        "public_vendor_log_messages": public_logs,
        "public_fn_module": evidence_public_module,
        "vendor_name": evidence_vendor_name,
        "snapshot_commit": evidence_commit,
        "snapshot_matches_current": snapshot_match,
        "layer_routes_source": "compiled_kernel_hot_launches",
        "layer_details": details,
    }
    return {
        "summary": summary,
        "layer_routes": layer_routes,
        "hot_total": hot_total,
        "hot_named": hot_named,
        "logical_total": logical.get("total"),
        "fallback": fallback,
        "physical_launch_per_layer": bool(physical_exact),
        "snapshot_match": snapshot_match,
    }


class RouteCounters:
    def __init__(self) -> None:
        self.logical = {route: 0 for route in ROUTES}
        self.hot = {route: 0 for route in ROUTES}
        self.general_conv2d_fallback = 0

    def add_logical(self, route: str) -> None:
        self.logical[route] += 1

    def add_hot(self, name: str) -> None:
        for route in ROUTES:
            if route in name:
                self.hot[route] += 1

    def summary(self) -> dict:
        hot_routes = [route for route in ROUTES if self.hot[route]]
        logical_routes = [route for route in ROUTES if self.logical[route]]
        route = None
        source = "none"
        if len(hot_routes) == 1:
            route = hot_routes[0]
            source = "compiled_kernel"
        elif len(logical_routes) == 1:
            route = logical_routes[0]
            source = "libentry_run"
        return {
            "route": route,
            "source": source,
            "logical": dict(self.logical),
            "hot": dict(self.hot),
            "general_conv2d_fallback": self.general_conv2d_fallback,
            "ambiguous": len(hot_routes) > 1 or (
                not hot_routes and len(logical_routes) > 1
            ),
        }


class RouteInstrumentation:
    """Narrow, untimed wrappers around the vendor kernel entry points."""

    def __init__(self, vendor_module, counters: RouteCounters) -> None:
        self.vendor = vendor_module
        self.counters = counters
        self.handles = []

    def __enter__(self):
        for route in ROUTES:
            kernel = getattr(self.vendor, route, None)
            if kernel is None or not hasattr(kernel, "run"):
                continue
            original = kernel.run

            def counted(*args, _original=original, _route=route, **kwargs):
                self.counters.add_logical(_route)
                return _original(*args, **kwargs)

            try:
                setattr(kernel, "run", counted)
                self.handles.append((kernel, "run", original))
            except Exception:  # pragma: no cover - instrumentation is best effort
                pass

        try:
            from triton.compiler.compiler import CompiledKernel

            original_getitem = CompiledKernel.__getitem__

            def counted_getitem(self_, grid):
                runner = original_getitem(self_, grid)
                name = getattr(self_, "name", None)
                if not name:
                    metadata = getattr(self_, "metadata", None)
                    name = getattr(metadata, "name", None) or type(self_).__name__

                def counted_runner(*args, **kwargs):
                    self.counters.add_hot(str(name))
                    return runner(*args, **kwargs)

                return counted_runner

            CompiledKernel.__getitem__ = counted_getitem
            self.handles.append((CompiledKernel, "__getitem__", original_getitem))
        except Exception:  # pragma: no cover - older/different Triton layout
            pass

        general = getattr(self.vendor, "_general_conv2d", None)
        if general is not None:
            def counted_general(*args, _original=general, **kwargs):
                self.counters.general_conv2d_fallback += 1
                return _original(*args, **kwargs)

            try:
                setattr(self.vendor, "_general_conv2d", counted_general)
                self.handles.append((self.vendor, "_general_conv2d", general))
            except Exception:  # pragma: no cover
                pass
        return self

    def __exit__(self, exc_type, exc, tb):
        for obj, attr, original in reversed(self.handles):
            try:
                setattr(obj, attr, original)
            except Exception:  # pragma: no cover
                pass
        self.handles = []
        return False


def call_args(case: dict) -> tuple:
    return (
        case["x"],
        case["w"],
        case["b"],
        case["stride"],
        case["padding"],
        case["dilation"],
        case["groups"],
    )


def run_case(
    case: dict,
    native_fn,
    vendor_fn,
    pairs: int,
    warmup: int,
    atol: float,
    rtol: float,
) -> dict:
    args = call_args(case)
    setup_start = now()
    with torch.no_grad():
        for index in range(warmup):
            if index % 2 == 0:
                native_fn(*args)
                vendor_fn(*args)
            else:
                vendor_fn(*args)
                native_fn(*args)
    setup_ms = to_ms(now() - setup_start)

    samples = []
    native_times = []
    vendor_times = []
    last_native = None
    last_vendor = None
    with torch.no_grad():
        for pair in range(pairs):
            if pair % 2 == 0:
                order = "native_first"
                start = now()
                last_native = native_fn(*args)
                native_ms = to_ms(now() - start)
                start = now()
                last_vendor = vendor_fn(*args)
                vendor_ms = to_ms(now() - start)
            else:
                order = "vendor_first"
                start = now()
                last_vendor = vendor_fn(*args)
                vendor_ms = to_ms(now() - start)
                start = now()
                last_native = native_fn(*args)
                native_ms = to_ms(now() - start)
            samples.append(
                {
                    "pair": pair,
                    "order": order,
                    "native_ms": round(native_ms, 4),
                    "vendor_ms": round(vendor_ms, 4),
                }
            )
            native_times.append(native_ms)
            vendor_times.append(vendor_ms)

    if last_native is None or last_vendor is None:
        raise RuntimeError("no paired Conv2d outputs were produced")
    if last_native.shape != last_vendor.shape:
        raise RuntimeError(
            f"output shape mismatch: native={list(last_native.shape)} "
            f"vendor={list(last_vendor.shape)}"
        )
    with torch.no_grad():
        difference = (last_vendor - last_native).abs()
        finite_native = bool(torch.isfinite(last_native).all())
        finite_vendor = bool(torch.isfinite(last_vendor).all())
        max_abs = float(difference.max())
        mean_abs = float(difference.mean())
        ref_abs_max = float(last_native.abs().max())
        allclose = bool(
            torch.allclose(last_vendor, last_native, atol=atol, rtol=rtol)
        )
        output_shape = list(last_vendor.shape)
        output_dtype = str(last_vendor.dtype)

    native_median = statistics.median(native_times)
    vendor_median = statistics.median(vendor_times)
    return {
        "warmup": warmup,
        "pairs": pairs,
        "setup_ms_untimed": round(setup_ms, 3),
        "samples": samples,
        "native_ms": [round(value, 4) for value in native_times],
        "vendor_ms": [round(value, 4) for value in vendor_times],
        "native_median_ms": round(native_median, 4),
        "vendor_median_ms": round(vendor_median, 4),
        "vendor_minus_native_ms": round(vendor_median - native_median, 4),
        "vendor_over_native_ratio": round(vendor_median / native_median, 4),
        "numerics": {
            "finite_native": finite_native,
            "finite_vendor": finite_vendor,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "native_abs_max": ref_abs_max,
            "max_abs_over_native_abs_max": max_abs / max(ref_abs_max, 1e-12),
            "allclose": allclose,
            "atol": atol,
            "rtol": rtol,
            "output_shape": output_shape,
            "output_dtype": output_dtype,
        },
    }


def trace_case_route(case: dict, vendor_fn, vendor_module) -> dict:
    counters = RouteCounters()
    args = call_args(case)
    with torch.no_grad():
        with RouteInstrumentation(vendor_module, counters):
            output = vendor_fn(*args)
    summary = counters.summary()
    summary["finite"] = bool(torch.isfinite(output).all())
    summary["output_shape"] = list(output.shape)
    return summary


def build_estimate(groups: list[dict]) -> tuple[dict, list[dict]]:
    timed = [
        group
        for group in groups
        if group.get("timing") and "error" not in group["timing"]
    ]
    ranked = []
    for group in timed:
        count = group["count"]
        timing = group["timing"]
        native_median = timing["native_median_ms"]
        vendor_median = timing["vendor_median_ms"]
        delta = timing["vendor_minus_native_ms"]
        ranked.append(
            {
                "group": group["group"],
                "representative_layer": group["representative_layer"],
                "count": count,
                "route": group["route"]["final"],
                "route_label": ROUTE_LABEL.get(group["route"]["final"]),
                "native_median_ms": native_median,
                "vendor_median_ms": vendor_median,
                "vendor_minus_native_ms": delta,
                "weighted_native_ms": round(native_median * count, 4),
                "weighted_vendor_ms": round(vendor_median * count, 4),
                "weighted_vendor_minus_native_ms": round(delta * count, 4),
            }
        )
    ranked.sort(
        key=lambda item: (
            -item["weighted_vendor_minus_native_ms"],
            item["group"],
        )
    )
    for index, item in enumerate(ranked, start=1):
        item["rank"] = index
        for group in groups:
            if group["group"] == item["group"]:
                group["contribution"] = dict(item)
                break

    complete = len(timed) == len(groups)
    totals = {
        "groups": len(groups),
        "groups_timed": len(timed),
        "calls": sum(group["count"] for group in groups),
        "complete": complete,
        "native_ms": (
            round(sum(item["weighted_native_ms"] for item in ranked), 4)
            if complete
            else None
        ),
        "vendor_ms": (
            round(sum(item["weighted_vendor_ms"] for item in ranked), 4)
            if complete
            else None
        ),
        "vendor_minus_native_ms": (
            round(
                sum(item["weighted_vendor_minus_native_ms"] for item in ranked),
                4,
            )
            if complete
            else None
        ),
    }

    by_route = {}
    total_delta = totals["vendor_minus_native_ms"]
    for route in ROUTES:
        subset = [item for item in ranked if item["route"] == route]
        route_delta = (
            round(
                sum(item["weighted_vendor_minus_native_ms"] for item in subset),
                4,
            )
            if complete
            else None
        )
        by_route[route] = {
            "label": ROUTE_LABEL[route],
            "groups": len(subset),
            "calls": sum(item["count"] for item in subset),
            "native_ms": (
                round(sum(item["weighted_native_ms"] for item in subset), 4)
                if complete
                else None
            ),
            "vendor_ms": (
                round(sum(item["weighted_vendor_ms"] for item in subset), 4)
                if complete
                else None
            ),
            "vendor_minus_native_ms": route_delta,
            "share_of_estimated_conv_delta_pct": (
                round(100.0 * route_delta / total_delta, 2)
                if complete and total_delta not in (None, 0)
                else None
            ),
            "share_of_calls_pct": round(
                100.0 * sum(item["count"] for item in subset) / totals["calls"],
                2,
            ),
        }
    unknown = [item for item in ranked if item["route"] not in ROUTES]
    if unknown:
        by_route["unknown"] = {
            "label": "unknown route",
            "groups": len(unknown),
            "calls": sum(item["count"] for item in unknown),
        }

    estimate = {
        "kind": "shape-level frequency-weighted conv-only estimate",
        "is_estimate": True,
        "is_end_to_end": False,
        "method": (
            "sum over distinct geometries of representative paired median "
            "milliseconds multiplied by the number of identical calls in the "
            "native PetVision forward"
        ),
        "excludes": (
            "setup and autotuning, non-Conv2d operators, model-forward overhead, "
            "and inter-layer effects; includes Conv2d allocation and launch costs"
        ),
        "representative_note": (
            "each geometry uses one real activation tensor and one real weight "
            "tensor captured from the model; layers sharing a geometry reuse "
            "that representative"
        ),
        "totals": totals,
        "by_route": by_route,
        "ranked_groups": ranked,
        "top_shapes": ranked[:10],
    }
    return estimate, ranked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Shape-level native-vs-#7909 Conv2d attribution on the real "
            "PetVision ResNet-50."
        )
    )
    parser.add_argument("--weights", required=True, help="PetVision checkpoint, read-only")
    parser.add_argument("--image", required=True, help="acceptance image, read-only")
    parser.add_argument(
        "--model-evidence",
        default="",
        help=(
            "optional prior k1_conv2d_model_ab JSON providing per-layer "
            "CompiledKernel routes; validated for exact 53-layer coverage"
        ),
    )
    parser.add_argument("--out", required=True, help="JSON output path")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--require-vendor", default="spacemit")
    parser.add_argument(
        "--flaggems-src",
        default="",
        help="FlagGems snapshot src directory that must provide both imports",
    )
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    if args.pairs < 4:
        parser.error("--pairs must be at least 4")
    if args.warmup < 2:
        parser.error("--warmup must be at least 2")
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    weights_path = Path(args.weights).expanduser().resolve()
    image_path = Path(args.image).expanduser().resolve()
    evidence_path = (
        Path(args.model_evidence).expanduser().resolve()
        if args.model_evidence
        else None
    )
    out_path = Path(args.out).expanduser()
    for path in (weights_path, image_path):
        if not path.is_file():
            raise SystemExit(f"missing read-only input: {path}")
    if evidence_path is not None and not evidence_path.is_file():
        raise SystemExit(f"missing --model-evidence: {evidence_path}")
    out_resolved = out_path.resolve()
    for read_only_path in (weights_path, image_path, evidence_path):
        if read_only_path is not None and out_resolved == read_only_path:
            raise SystemExit("--out must not point at a read-only input")

    weight_stat = weights_path.stat()
    image_stat = image_path.stat()
    payload = {
        "schema": 1,
        "kind": "k1_conv2d_shape_ab",
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": args.note,
        "environment": collect_env(),
        "config": {
            "pairs": args.pairs,
            "warmup": args.warmup,
            "threads_requested": args.threads,
            "threads_actual": torch.get_num_threads(),
            "dtype": "float32",
            "device": "cpu",
            "batch": 1,
            "atol": args.atol,
            "rtol": args.rtol,
            "tolerance_source": "prior PetVision Conv2d smoke (atol=rtol=2e-3)",
            "require_vendor": args.require_vendor,
            "timed_calls_per_sample": 1,
            "alternating_order": True,
            "instrumentation_during_timing": False,
            "model_evidence_requested": evidence_path is not None,
        },
        "inputs": {
            "weights": {
                "name": weights_path.name,
                "size_bytes": weight_stat.st_size,
                "mtime_ns_before": weight_stat.st_mtime_ns,
                "read_only": True,
            },
            "image": {
                "name": image_path.name,
                "size_bytes": image_stat.st_size,
                "mtime_ns_before": image_stat.st_mtime_ns,
                "read_only": True,
            },
        },
        "checks": {},
    }

    def dump(exit_code: int) -> int:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        replacements = [
            (str(weights_path), "<weights>"),
            (str(image_path), "<image>"),
        ]
        if evidence_path is not None:
            replacements.append((str(evidence_path), "<model_evidence>"))
        clean_payload = sanitize_payload(payload, replacements)
        out_path.write_text(
            json.dumps(clean_payload, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {out_path}", flush=True)
        for group in payload.get("groups", []):
            timing = group.get("timing") or {}
            if "error" in timing:
                print(
                    f"  {group['group']} count={group['count']} "
                    f"ERROR {timing['error'].splitlines()[-1]}",
                    flush=True,
                )
            elif timing:
                print(
                    f"  {group['group']} count={group['count']} "
                    f"route={group['route']['final']} "
                    f"native={timing['native_median_ms']:.3f} ms "
                    f"vendor={timing['vendor_median_ms']:.3f} ms "
                    f"delta={timing['vendor_minus_native_ms']:.3f} ms",
                    flush=True,
                )
        estimate = payload.get("estimate") or {}
        totals = estimate.get("totals") or {}
        if totals:
            print(
                "estimate conv-only totals: "
                f"native={totals.get('native_ms')} ms "
                f"vendor={totals.get('vendor_ms')} ms "
                f"delta={totals.get('vendor_minus_native_ms')} ms "
                f"complete={totals.get('complete')}",
                flush=True,
            )
        if payload.get("error"):
            print(
                f"FAILED stage={payload.get('failure_stage')}: "
                f"{payload['error']}",
                flush=True,
            )
        failed = [name for name, value in payload["checks"].items() if not value]
        if failed:
            print(f"FAILED CHECKS: {failed}", flush=True)
        elif not payload.get("error"):
            print("CHECKS PASSED", flush=True)
        return exit_code

    try:
        vendor = import_vendor(args.flaggems_src, args.require_vendor)
    except SetupError as exc:
        payload["failure_stage"] = "vendor_import"
        payload["error"] = str(exc)
        payload["traceback"] = traceback.format_exc(limit=8)
        return dump(3)

    payload["vendor"] = {
        **vendor["proof"],
        "require_vendor": args.require_vendor,
    }
    payload["environment"].update(
        {
            "flag_gems": {
                "version": vendor["proof"]["flag_gems_version"],
                "vendor": vendor["proof"]["flag_gems_vendor"],
                "device": vendor["proof"]["flag_gems_device"],
                "file": vendor["proof"]["flag_gems_file"],
            }
        }
    )
    payload["checks"]["vendor_import_pinned"] = bool(
        vendor["proof"]["public_conv2d_pinned"]
    )
    payload["checks"]["vendor_conv2d_not_generic"] = bool(
        vendor["proof"]["public_conv2d_not_generic"]
    )
    payload["checks"]["vendor_source_on_pythonpath"] = bool(
        vendor["proof"]["src_root_on_pythonpath"]
    )

    try:
        model, checkpoint, class_names = load_model(weights_path)
        model.eval()
        image_size = int(checkpoint.get("image_size", 256))
        image_tensor, image_meta = image_input(image_path, image_size)
        inputs = image_tensor.unsqueeze(0)
        if inputs.dtype != torch.float32:
            raise SetupError(f"image input dtype is {inputs.dtype}, expected float32")
        payload["model"] = {
            "architecture": checkpoint.get("architecture"),
            "num_classes": len(class_names),
            "image_size": image_size,
            "conv2d_layers": EXPECTED_CONV_LAYERS,
            "conv2d_layers_expected": EXPECTED_CONV_LAYERS,
            "checkpoint_precision": checkpoint.get("precision"),
            "input_shape": list(inputs.shape),
            "input_dtype": str(inputs.dtype),
            "input_contiguous": bool(inputs.is_contiguous()),
        }
        payload["inputs"]["image"].update(
            {
                "sha256": image_meta.get("sha256"),
                "shape": list(inputs.shape),
                "dtype": str(inputs.dtype),
                "resize": image_meta.get("resize"),
                "resample": image_meta.get("resample"),
                "color": image_meta.get("color"),
                "normalize": image_meta.get("normalize"),
            }
        )
        cases, capture_meta = capture_conv_cases(model, inputs)
        payload["capture"] = capture_meta
        captured_names = {
            name for case in cases for name in case["layer_names"]
        }
        del model, checkpoint
    except SetupError as exc:
        payload["failure_stage"] = "model_capture"
        payload["error"] = str(exc)
        payload["traceback"] = traceback.format_exc(limit=12)
        return dump(3)
    except Exception as exc:
        payload["failure_stage"] = "model_capture"
        payload["error"] = f"{exc.__class__.__name__}: {exc}"
        payload["traceback"] = traceback.format_exc(limit=12)
        return dump(3)

    layer_routes: dict[str, str] = {}
    evidence = None
    if evidence_path is not None:
        try:
            evidence = load_model_evidence(
                evidence_path, captured_names, vendor
            )
        except SetupError as exc:
            payload["failure_stage"] = "model_evidence"
            payload["error"] = str(exc)
            payload["traceback"] = traceback.format_exc(limit=12)
            return dump(3)
        except Exception as exc:
            payload["failure_stage"] = "model_evidence"
            payload["error"] = f"{exc.__class__.__name__}: {exc}"
            payload["traceback"] = traceback.format_exc(limit=12)
            return dump(3)
        payload["model_evidence"] = evidence["summary"]
        layer_routes = evidence["layer_routes"]
    else:
        payload["model_evidence"] = {
            "provided": False,
            "note": (
                "no --model-evidence path; routes are derived only from the "
                "narrow untimed trace on each warmed representative"
            ),
        }

    groups = []
    for case in cases:
        geometry = case["key_obj"]
        expected = expected_route(geometry)
        evidence_routes = [layer_routes.get(name) for name in case["layer_names"]]
        evidence_common = None
        if evidence_routes and all(
            route is not None and route == evidence_routes[0]
            for route in evidence_routes
        ):
            evidence_common = evidence_routes[0]
        groups.append(
            {
                "group": case["case"],
                "geometry": geometry,
                "representative_layer": case["representative_layer"],
                "count": len(case["layer_names"]),
                "layer_names": list(case["layer_names"]),
                "matrix": gemm_shape(geometry),
                "route": {
                    "expected": expected,
                    "evidence": evidence_common,
                    "traced": None,
                    "final": evidence_common,
                    "source": "model_evidence" if evidence_common else "unknown",
                    "matches_expected": None,
                    "evidence_matches_traced": None,
                    "trace": None,
                },
                "timing": None,
                "numerics": None,
                "contribution": None,
            }
        )
    cases_by_group = {case["case"]: case for case in cases}

    errors = []
    trace_errors = []
    trace_observed = 0
    route_mismatches = []
    for group in groups:
        case = cases_by_group[group["group"]]
        try:
            timing = run_case(
                case,
                F.conv2d,
                vendor["public_fn"],
                args.pairs,
                args.warmup,
                args.atol,
                args.rtol,
            )
        except Exception as exc:
            timing = {
                "error": traceback.format_exc(limit=8),
                "exception_type": exc.__class__.__name__,
            }
            errors.append(
                {
                    "group": group["group"],
                    "representative_layer": group["representative_layer"],
                    "stage": "timed_ab",
                    "error": f"{exc.__class__.__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                }
            )
        group["timing"] = timing
        if "error" not in timing:
            group["numerics"] = timing["numerics"]

        trace = None
        if "error" not in timing:
            try:
                trace = trace_case_route(case, vendor["public_fn"], vendor["module"])
            except Exception as exc:
                trace = {
                    "route": None,
                    "source": "error",
                    "exception_type": exc.__class__.__name__,
                    "error": traceback.format_exc(limit=8),
                }
                trace_errors.append(
                    {
                        "group": group["group"],
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
                )
        else:
            trace = {
                "route": None,
                "source": "skipped",
                "reason": "timed A/B failed",
            }
        group["route"]["trace"] = trace
        traced = trace.get("route")
        group["route"]["traced"] = traced
        if traced:
            trace_observed += 1
        if evidence and traced and traced != group["route"]["evidence"]:
            route_mismatches.append(
                {
                    "group": group["group"],
                    "evidence": group["route"]["evidence"],
                    "traced": traced,
                }
            )
        final = group["route"]["evidence"] or traced
        group["route"]["final"] = final
        group["route"]["source"] = (
            "model_evidence"
            if group["route"]["evidence"]
            else ("untimed_trace" if traced else "unknown")
        )
        group["route"]["matches_expected"] = bool(final == group["route"]["expected"])
        if group["route"]["evidence"] and traced:
            group["route"]["evidence_matches_traced"] = bool(
                group["route"]["evidence"] == traced
            )
        elif group["route"]["evidence"]:
            group["route"]["evidence_matches_traced"] = None
        else:
            group["route"]["evidence_matches_traced"] = None

    estimate, _ = build_estimate(groups)
    payload["estimate"] = estimate
    payload["layer_mapping"] = {
        name: {
            "group": group["group"],
            "route": group["route"]["final"],
            "route_source": group["route"]["source"],
        }
        for group in groups
        for name in group["layer_names"]
    }
    payload["groups"] = groups

    all_native_finite = all(
        (group.get("numerics") or {}).get("finite_native") for group in groups
    )
    all_vendor_finite = all(
        (group.get("numerics") or {}).get("finite_vendor") for group in groups
    )
    all_allclose = all(
        (group.get("numerics") or {}).get("allclose") for group in groups
    )
    all_float32 = all(
        (group.get("numerics") or {}).get("output_dtype") == "torch.float32"
        for group in groups
    )
    all_benchmarked = not errors
    route_common = all(
        group["route"]["evidence"] is not None for group in groups
    ) if evidence else None
    routes_expected = all(
        group["route"]["final"] is not None
        and group["route"]["final"] == group["route"]["expected"]
        for group in groups
    )
    trace_complete = all(group["route"]["traced"] is not None for group in groups)

    payload["checks"].update(
        {
            "native_forward_ok": bool(payload["capture"]["native_forward_finite"]),
            "capture_53_module_calls": (
                payload["capture"]["module_calls"] == EXPECTED_CONV_LAYERS
            ),
            "capture_53_unique_layers": (
                payload["capture"]["unique_module_names"] == EXPECTED_CONV_LAYERS
            ),
            "capture_coverage_53": (
                payload["capture"]["covered_calls"] == EXPECTED_CONV_LAYERS
            ),
            "groups_match_capture_cases": (
                len(groups) == payload["capture"]["distinct_cases"]
            ),
            "layer_mapping_53": (
                len(payload["layer_mapping"]) == EXPECTED_CONV_LAYERS
            ),
            "all_groups_benchmarked": all_benchmarked,
            "all_groups_finite_native": bool(all_native_finite),
            "all_groups_finite_vendor": bool(all_vendor_finite),
            "all_groups_numerics_allclose": bool(all_allclose),
            "all_group_outputs_float32": bool(all_float32),
            "group_routes_expected": bool(routes_expected),
        }
    )
    if evidence:
        payload["checks"].update(
            {
                "evidence_coverage_exact": bool(
                    payload["model_evidence"]["coverage_exact"]
                ),
                "evidence_physical_launch_per_layer": bool(
                    payload["model_evidence"]["physical_launch_per_layer"]
                ),
                "evidence_hot_launches_53": (
                    payload["model_evidence"]["hot_path_launches"]["total"]
                    == EXPECTED_CONV_LAYERS
                ),
                "evidence_hot_names_matched": bool(
                    payload["model_evidence"]["hot_path_launches"]["name_matched"]
                ),
                "evidence_group_routes_common": bool(route_common),
                "evidence_snapshot_matches_current": (
                    True
                    if payload["model_evidence"]["snapshot_matches_current"] is None
                    else bool(payload["model_evidence"]["snapshot_matches_current"])
                ),
            }
        )
        fallback = payload["model_evidence"].get(
            "general_conv2d_fallback_calls"
        )
        if fallback is not None:
            payload["checks"]["evidence_no_general_fallback"] = fallback == 0
        logical_total = payload["model_evidence"].get(
            "logical_kernel_calls", {}
        ).get("total")
        if logical_total is not None:
            payload["checks"]["evidence_logical_calls_53"] = (
                logical_total == EXPECTED_CONV_LAYERS
            )
        if trace_observed:
            payload["checks"]["route_trace_matches_evidence"] = not route_mismatches
    else:
        payload["checks"]["route_trace_complete"] = bool(trace_complete)
        payload["checks"]["route_trace_matches_expected"] = bool(
            routes_expected
        )
    fallback_seen = any(
        (group["route"]["trace"] or {}).get("general_conv2d_fallback", 0) > 0
        for group in groups
    )
    if trace_observed:
        payload["checks"]["route_trace_no_general_fallback"] = not fallback_seen

    weight_stat_after = weights_path.stat()
    image_stat_after = image_path.stat()
    weights_unchanged = (
        weight_stat_after.st_size == weight_stat.st_size
        and weight_stat_after.st_mtime_ns == weight_stat.st_mtime_ns
    )
    image_unchanged = (
        image_stat_after.st_size == image_stat.st_size
        and image_stat_after.st_mtime_ns == image_stat.st_mtime_ns
    )
    payload["inputs"]["weights"].update(
        {
            "mtime_ns_after": weight_stat_after.st_mtime_ns,
            "unchanged": weights_unchanged,
        }
    )
    payload["inputs"]["image"].update(
        {
            "mtime_ns_after": image_stat_after.st_mtime_ns,
            "unchanged": image_unchanged,
        }
    )
    payload["checks"]["weights_unchanged"] = weights_unchanged
    payload["checks"]["image_unchanged"] = image_unchanged
    payload["environment"]["loadavg_end"] = loadavg()
    payload["environment"]["rss_kb_end"] = rss_kb()
    payload["environment"]["torch_num_threads_end"] = torch.get_num_threads()
    payload["trace"] = {
        "observed_groups": trace_observed,
        "total_groups": len(groups),
        "errors": trace_errors,
        "mismatches_with_evidence": route_mismatches,
    }
    if errors:
        payload["errors"] = errors
    if trace_errors and evidence:
        payload["warnings"] = [
            {
                "kind": "untimed_route_trace_error",
                "note": (
                    "the explicit model evidence still provides physical "
                    "per-layer routes; trace errors are reported but not used "
                    "to override it"
                ),
                "errors": trace_errors,
            }
        ]

    payload["passed"] = all(
        bool(value) for value in payload["checks"].values()
    )
    if errors:
        return dump(2)
    if not payload["passed"]:
        return dump(1)
    return dump(0)


if __name__ == "__main__":
    raise SystemExit(main())