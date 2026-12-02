#!/usr/bin/env python3
"""K1 mean_dim overlap experiment: master vs #9773 vs #7909.

Three isolated arms run in separate processes on the same K1 venv/wheel.  Each
arm puts exactly one pinned FlagGems source tree first on PYTHONPATH, gets its
own Triton cache / TMPDIR / pycache prefix and has FLAGGEMS_DB_URL unset.  The
script measures the *public* ``flag_gems.mean_dim`` symbol (which the SpacemiT
backend installs into the ``flag_gems`` namespace), not a private kernel.

Cases:
  * (1, 2048, 8, 8), dim=[2, 3], keepdim=True  -- exact #9773 pool shape
  * (2, 3, 513),     dim=[2],    keepdim=True  -- exact #9773 513 tail
  * (513, 513),      dim=[1],    keepdim=True  -- 513 rows (program cap) x
                                                  513 reduction (block tail)

Every call is compared with native torch FP64.  Outputs are hashed for a
deterministic repeat; exceptions are recorded separately from bad floats.
Only the existing hypot import-compatibility patch may be applied, and only
to a scratch source copy, with its own fingerprints.

Modes
-----
--orchestrate : runs the three arms, applies the optional existing import
                patch only on a missing-hypot import failure, merges results.
--arm NAME    : one measurement process (used by --orchestrate).
--probe-import: one import experiment used to decide about the patch.
--merge DIR   : rebuild the merged artifact from arm_*.json files.

The final artifact is written by --orchestrate to --final (default:
<root>/out/mean_dim_overlap.json).  It is plain JSON; no prose summary is
embedded.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

CASES = (
    {
        "name": "p9773_pool_1x2048x8x8_d23",
        "shape": [1, 2048, 8, 8],
        "dim": [2, 3],
        "keepdim": True,
        "why": "exact #9773 PetVision global-pool shape; M=2048 exceeds the "
        "512-program K1 limit, N=64",
    },
    {
        "name": "p9773_tail_2x3x513_d2",
        "shape": [2, 3, 513],
        "dim": [2],
        "keepdim": True,
        "why": "exact #9773 reduction-tail shape; M=6, N=513",
    },
    {
        "name": "both_513x513_d1",
        "shape": [513, 513],
        "dim": [1],
        "keepdim": True,
        "why": "combines both boundaries: M=513 rows (>512 program cap) and "
        "N=513 reduction (block tail), keepdim=True",
    },
)

ARM_SPECS = {
    "master": {
        "repo": "flagos-ai/FlagGems",
        "sha": "8376abdfe08bb0b28cab065ca2db6fdb6408d1c1",
        "archive_sha256": "3fd907eee3bc019236c28f7e96e2e8950302e6ce57c27c59e9c1c79f4bd8383a",
    },
    "pr9773": {
        "repo": "LizhToGo/FlagGems",
        "sha": "cdb08f59d4e36510bf2c608f7aeac00f8c186830",
        "archive_sha256": "8c50319b95bfa5c79524eed75e1b00971b5e4ec85b2f75ebc1c59138fdcd267f",
    },
    "pr7909": {
        "repo": "spacemit-com/spine-FlagGems",
        "sha": "093841066b595183b959be7664de788cd450ad21",
        "archive_sha256": "8c4d0a573bbf5845699dd963bf65f7a5947d08ca045fb929952d904445d098a9",
    },
}

ATOL = 1e-5
RTOL = 1e-5
DEFAULT_SEED = 20261123
THREADS = 8
KERNEL_NAMES = ("mean_dim_kernel", "_mean_dim1_rvisa_host")
ENV_KEYS = (
    "PYTHONPATH",
    "GEMS_VENDOR",
    "TRITON_CACHE_DIR",
    "TMPDIR",
    "TEMP",
    "TMP",
    "PYTHONPYCACHEPREFIX",
    "FLAGGEMS_DB_URL",
    "SPACEMIT_SMT_RVISA",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
)


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t) -> str | None:
    try:
        import torch

        if not isinstance(t, torch.Tensor):
            return None
        a = t.detach().to("cpu").contiguous()
        return hashlib.sha256(a.numpy().tobytes()).hexdigest()
    except Exception:
        return None


def num(value):
    """JSON-safe number: non-finite floats become short strings."""
    try:
        f = float(value)
    except Exception:
        return None
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f


def exc_record(exc: BaseException, traceback_limit: int = 20) -> dict:
    return {
        "type": type(exc).__name__,
        "module": type(exc).__module__,
        "message": str(exc)[:6000],
        "traceback": traceback.format_exc(limit=traceback_limit)[-12000:],
    }


def write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def env_snapshot(import_stacks: bool = True) -> dict:
    rec = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "node": platform.node(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
        "sys_path_head": sys.path[:10],
    }
    if import_stacks:
        try:
            import torch

            rec["torch"] = {
                "version": torch.__version__,
                "file": torch.__file__,
                "num_threads": torch.get_num_threads(),
                "num_interop_threads": torch.get_num_interop_threads(),
            }
        except Exception:
            rec["torch"] = {"error": traceback.format_exc(limit=6)}
        try:
            import triton

            rec["triton"] = {"version": triton.__version__, "file": triton.__file__}
            try:
                drv = triton.runtime.driver.active
                rec["triton_driver"] = {
                    "type": type(drv).__name__,
                    "target": str(drv.get_current_target()),
                }
            except Exception:
                rec["triton_driver"] = {"error": traceback.format_exc(limit=4)}
        except Exception:
            rec["triton"] = {"error": traceback.format_exc(limit=6)}
    return rec


class LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(
                {
                    "name": record.name,
                    "level": record.levelname,
                    "path": record.pathname,
                    "lineno": record.lineno,
                    "message": record.getMessage(),
                }
            )
        except Exception:
            pass


class LaunchCounter:
    """Count real ``run`` entries on the kernel objects the vendor fn calls."""

    def __init__(self, fn) -> None:
        self.fn = fn
        self.counts: dict[str, int] = {}
        self._entries: list[tuple[object, object]] = []

    def __enter__(self) -> "LaunchCounter":
        globals_ = getattr(self.fn, "__globals__", {})
        for name in KERNEL_NAMES:
            obj = globals_.get(name)
            if obj is None:
                continue
            target = obj if hasattr(obj, "run") else getattr(obj, "fn", obj)
            if not hasattr(target, "run"):
                continue
            original = target.run

            def counted(*args, _orig=original, _name=name, **kwargs):
                self.counts[_name] = self.counts.get(_name, 0) + 1
                return _orig(*args, **kwargs)

            target.run = counted
            self._entries.append((target, original))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for target, original in self._entries:
            target.run = original
        self._entries.clear()


def public_api(flag_gems) -> dict:
    import inspect

    fn = getattr(flag_gems, "mean_dim", None)
    rec = {
        "symbol": "flag_gems.mean_dim",
        "present": fn is not None,
        "flag_gems_file": getattr(flag_gems, "__file__", None),
        "flag_gems_version": getattr(flag_gems, "__version__", None),
        "vendor_name": getattr(flag_gems, "vendor_name", None),
        "device": str(getattr(flag_gems, "device", None)),
    }
    if fn is None:
        return rec
    module_name = getattr(fn, "__module__", None)
    module = sys.modules.get(module_name)
    source_file = None
    try:
        source_file = inspect.getsourcefile(fn)
    except Exception:
        pass
    globals_ = getattr(fn, "__globals__", {})
    rec.update(
        {
            "name": getattr(fn, "__name__", None),
            "qualname": getattr(fn, "__qualname__", None),
            "module": module_name,
            "module_file": getattr(module, "__file__", None),
            "source_file": source_file,
            "source_sha256": sha256_file(source_file) if source_file else None,
            "is_spacemit": bool(module_name and "_spacemit" in module_name),
            "has_mean_dim_kernel": "mean_dim_kernel" in globals_,
            "has_rvisa_host": "_mean_dim1_rvisa_host" in globals_,
            "HAS_SMT_RVISA": globals_.get("HAS_SMT_RVISA"),
            "MAX_MEAN_PROGRAMS": globals_.get("MAX_MEAN_PROGRAMS"),
        }
    )
    smt = globals_.get("smt_rvisa_enabled")
    if callable(smt):
        try:
            rec["smt_rvisa_enabled"] = bool(smt())
        except Exception:
            rec["smt_rvisa_enabled"] = None
    return rec


def metrics(out, ref, atol: float = ATOL, rtol: float = RTOL) -> dict:
    import torch

    if not isinstance(out, torch.Tensor):
        raise TypeError(f"public mean_dim returned {type(out).__name__}, not Tensor")
    rec = {
        "out_shape": list(out.shape),
        "out_dtype": str(out.dtype),
        "out_device": str(out.device),
        "out_stride": list(out.stride()),
        "ref_shape": list(ref.shape),
        "ref_dtype": str(ref.dtype),
        "shape_match": tuple(out.shape) == tuple(ref.shape),
        "atol": atol,
        "rtol": rtol,
    }
    rec["out_sha256"] = sha256_tensor(out)
    rec["ref_sha256"] = sha256_tensor(ref)
    if not rec["shape_match"]:
        return rec

    o = out.detach().to(torch.float64).reshape(-1)
    r = ref.detach().to(torch.float64).reshape(-1)
    of = torch.isfinite(o)
    rf = torch.isfinite(r)
    both = of & rf
    diff = (o - r).abs()
    close = torch.isclose(o, r, atol=atol, rtol=rtol, equal_nan=False)
    bad = ~close
    bad_idx = torch.nonzero(bad, as_tuple=False).flatten()

    rec.update(
        {
            "numel": int(o.numel()),
            "finite_out_count": int(of.sum()),
            "nonfinite_out_count": int((~of).sum()),
            "finite_ref_count": int(rf.sum()),
            "nonfinite_ref_count": int((~rf).sum()),
            "close_count": int(close.sum()),
            "mismatch_count": int(bad.sum()),
            "allclose": bool(close.all()),
            "out_zero_count": int((o == 0).sum()),
            "all_zero": bool(o.numel() and (o == 0).all()),
        }
    )
    finite_diff = diff[both]
    rec["max_abs_both_finite"] = (
        num(finite_diff.max().item()) if finite_diff.numel() else None
    )
    out_finite_diff = diff[of]
    rec["max_abs_out_finite"] = (
        num(out_finite_diff.max().item()) if out_finite_diff.numel() else None
    )
    mean_both = diff[both].mean() if both.any() else None
    rec["mean_abs_both_finite"] = (
        num(mean_both.item()) if mean_both is not None else None
    )

    nonfinite_idx = torch.nonzero(~of, as_tuple=False).flatten().tolist()
    rec["nonfinite_out_first10"] = [
        {
            "flat": int(i),
            "out": num(o[i]),
            "ref": num(r[i]),
        }
        for i in nonfinite_idx[:10]
    ]

    bad_list = bad_idx.tolist()
    rec["first_wrong_flat"] = bad_list[0] if bad_list else None
    rec["last_wrong_flat"] = bad_list[-1] if bad_list else None
    ranges = []
    if bad_list:
        start = prev = bad_list[0]
        count = 1
        for idx in bad_list[1:]:
            if idx == prev + 1:
                prev = idx
                count += 1
            else:
                ranges.append([start, prev, count])
                start = prev = idx
                count = 1
        ranges.append([start, prev, count])
    rec["wrong_flat_ranges_total"] = len(ranges)
    rec["wrong_flat_ranges_first20"] = ranges[:20]
    dims = tuple(out.shape)
    samples = []
    for i in bad_list[:5]:
        multi = torch.unravel_index(torch.tensor(i), dims)
        samples.append(
            {
                "flat": int(i),
                "index": [int(v) for v in multi],
                "out": num(o[i]),
                "ref": num(r[i]),
                "abs": num(diff[i]),
                "out_finite": bool(of[i]),
                "ref_finite": bool(rf[i]),
            }
        )
    rec["wrong_samples"] = samples
    rec["flat_index_note"] = (
        "flat index in row-major order of the output; for these cases it is "
        "the row index along the compressed M dimension"
    )
    return rec


def infer_branch(kernel_runs: dict, api: dict) -> str:
    if kernel_runs.get("_mean_dim1_rvisa_host"):
        return "rvisa_raw_kernel"
    if kernel_runs.get("mean_dim_kernel"):
        return "triton_mean_dim_kernel"
    if api.get("smt_rvisa_enabled"):
        return "rvisa_enabled_no_launch"
    return "no_vendor_launch_observed"


def run_case(fn, case: dict, seed: int, repeat: int, api: dict) -> dict:
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(case["shape"], generator=generator, dtype=torch.float32)
    ref = torch.mean(x.double(), dim=list(case["dim"]), keepdim=case["keepdim"])
    rec = {
        "repeat": repeat,
        "x_shape": list(x.shape),
        "x_dtype": str(x.dtype),
        "x_sha256": sha256_tensor(x),
        "ref_sha256": sha256_tensor(ref),
    }
    logger = logging.getLogger(fn.__module__)
    capture = LogCapture()
    old_level = logger.level
    old_propagate = logger.propagate
    logger.addHandler(capture)
    logger.setLevel(logging.DEBUG)
    counter = LaunchCounter(fn)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            with counter:
                out = fn(x, dim=list(case["dim"]), keepdim=case["keepdim"])
        rec["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        rec.update(metrics(out, ref))
        rec["outcome"] = (
            "ok" if rec.get("shape_match") and rec.get("allclose") else "bad_floats"
        )
    except Exception as exc:
        rec["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        rec["outcome"] = "exception"
        rec["exception"] = exc_record(exc)
    finally:
        logger.removeHandler(capture)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
    rec["kernel_runs"] = dict(counter.counts)
    rec["branch"] = infer_branch(counter.counts, api)
    mean_dims = [m for m in capture.messages if "GEMS_SPACEMIT MEAN_DIM" in m["message"]]
    vendor_msgs = [m for m in capture.messages if "GEMS_SPACEMIT" in m["message"]]
    rec["log"] = {
        "logger": fn.__module__,
        "mean_dim_message_count": len(mean_dims),
        "vendor_message_count": len(vendor_msgs),
        "sample": vendor_msgs[:3],
    }
    return rec


def case_record(fn, case: dict, seed: int, api: dict, repeats: int) -> dict:
    runs = [run_case(fn, case, seed, i, api) for i in range(repeats)]
    outcomes = [r.get("outcome") for r in runs]
    rec = {
        "case": case,
        "seed": seed,
        "repeats": runs,
        "repeat_outcome_identical": len(set(outcomes)) == 1,
        "repeat_output_identical": (
            runs[0].get("out_sha256") is not None
            and runs[0].get("out_sha256") == runs[1].get("out_sha256")
        )
        if len(runs) > 1
        else None,
        "repeat_metrics_identical": (
            tuple(
                runs[0].get(k)
                for k in (
                    "close_count",
                    "mismatch_count",
                    "nonfinite_out_count",
                    "max_abs_both_finite",
                )
            )
            == tuple(
                runs[1].get(k)
                for k in (
                    "close_count",
                    "mismatch_count",
                    "nonfinite_out_count",
                    "max_abs_both_finite",
                )
            )
        )
        if len(runs) > 1
        else None,
        "repeat_exception_identical": (
            runs[0].get("exception", {}).get("type")
            == runs[1].get("exception", {}).get("type")
        )
        if len(runs) > 1
        else None,
        "primary": runs[0],
    }
    return rec


def probe_import_main(args) -> int:
    rec = {
        "schema": 1,
        "kind": "k1_mean_dim_import_probe",
        "generated_at": utcnow(),
        "command": sys.argv,
        "environment": env_snapshot(import_stacks=False),
    }
    try:
        import flag_gems

        rec["status"] = "ok"
        rec["flag_gems_file"] = getattr(flag_gems, "__file__", None)
        rec["mean_dim_module"] = getattr(
            getattr(flag_gems, "mean_dim", None), "__module__", None
        )
        rec["vendor_name"] = getattr(flag_gems, "vendor_name", None)
    except Exception as exc:
        rec["status"] = "error"
        rec["exception"] = exc_record(exc, traceback_limit=40)
    write_json(args.out, rec)
    return 0 if rec["status"] == "ok" else 3


def arm_main(args) -> int:
    import torch

    torch.set_grad_enabled(False)
    torch.set_num_threads(THREADS)
    rec = {
        "schema": 1,
        "kind": "k1_mean_dim_compare_arm",
        "generated_at": utcnow(),
        "arm": args.arm,
        "command": sys.argv,
        "seed": args.seed,
        "environment": env_snapshot(import_stacks=True),
    }
    if args.meta:
        rec["meta"] = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    try:
        import flag_gems
    except Exception as exc:
        rec["import"] = {"status": "error", "exception": exc_record(exc)}
        write_json(args.out, rec)
        print("ARM_IMPORT_ERROR", args.arm)
        return 3
    rec["import"] = {"status": "ok"}
    api = public_api(flag_gems)
    rec["public_api"] = api
    fn = getattr(flag_gems, "mean_dim", None)
    if fn is None:
        rec["error"] = "flag_gems.mean_dim missing"
        write_json(args.out, rec)
        print("ARM_NO_PUBLIC_API", args.arm)
        return 4
    src_root = str(Path(args.src).resolve())
    source_file = api.get("source_file") or ""
    module = sys.modules.get(fn.__module__)
    rec["identity_checks"] = {
        "module_is_spacemit": bool(api.get("is_spacemit")),
        "source_file_under_arm_src": bool(
            source_file and str(Path(source_file).resolve()).startswith(src_root)
        ),
        "flag_gems_under_arm_src": bool(
            str(Path(api.get("flag_gems_file") or "").resolve()).startswith(src_root)
        ),
        "same_object_as_module_attr": fn
        is getattr(module, "mean_dim", None),
        "symbol_is_mean_dim": getattr(fn, "__name__", None) == "mean_dim",
    }
    checks = rec["identity_checks"]
    if not (
        checks["module_is_spacemit"]
        and checks["source_file_under_arm_src"]
        and checks["flag_gems_under_arm_src"]
        and checks["same_object_as_module_attr"]
    ):
        rec["error"] = "public mean_dim identity is not the SpacemiT source arm"
        write_json(args.out, rec)
        print("ARM_IDENTITY_ERROR", args.arm)
        return 5
    cases = {}
    for case in CASES:
        cases[case["name"]] = case_record(fn, case, args.seed, api, args.repeats)
    rec["cases"] = cases
    rec["summary"] = summarize_arm(cases)
    write_json(args.out, rec)
    print("ARM_DONE", args.arm)
    return 0


def summarize_arm(cases: dict) -> dict:
    out = {}
    for name, rec in cases.items():
        p = rec["primary"]
        out[name] = {
            "outcome": p.get("outcome"),
            "exception_type": p.get("exception", {}).get("type"),
            "shape_match": p.get("shape_match"),
            "out_shape": p.get("out_shape"),
            "allclose": p.get("allclose"),
            "close_count": p.get("close_count"),
            "mismatch_count": p.get("mismatch_count"),
            "nonfinite_out_count": p.get("nonfinite_out_count"),
            "max_abs_both_finite": p.get("max_abs_both_finite"),
            "all_zero": p.get("all_zero"),
            "branch": p.get("branch"),
            "kernel_runs": p.get("kernel_runs"),
            "log_mean_dim_count": p.get("log", {}).get("mean_dim_message_count"),
            "repeat_output_identical": rec.get("repeat_output_identical"),
            "repeat_outcome_identical": rec.get("repeat_outcome_identical"),
        }
    return out


def is_hypot_blocker(probe: dict) -> bool:
    if not probe or probe.get("status") == "ok":
        return False
    blob = json.dumps(probe.get("exception", {}))
    return "hypot" in blob and "_foreach_complex_math" in blob


def apply_existing_patch(root: Path, arm: str, patch_path: Path) -> dict:
    src = root / "src" / arm
    target = src / "src" / "flag_gems" / "ops" / "_foreach_complex_math.py"
    rec = {
        "patch_file": str(patch_path),
        "patch_sha256": sha256_file(patch_path),
        "patch_bytes": patch_path.stat().st_size if patch_path.is_file() else None,
        "target": str(target),
        "target_sha256_before": sha256_file(target),
        "dry_run": None,
        "apply": None,
    }
    if not patch_path.is_file():
        rec["error"] = "patch file missing"
        return rec
    dry = subprocess.run(
        ["patch", "--batch", "--forward", "--dry-run", "-p1", "-i", str(patch_path)],
        cwd=str(src),
        capture_output=True,
        text=True,
        timeout=120,
    )
    rec["dry_run"] = {
        "returncode": dry.returncode,
        "stdout": dry.stdout[-4000:],
        "stderr": dry.stderr[-4000:],
    }
    if dry.returncode != 0:
        rec["error"] = "dry-run failed"
        return rec
    applied = subprocess.run(
        ["patch", "--batch", "--forward", "-p1", "-i", str(patch_path)],
        cwd=str(src),
        capture_output=True,
        text=True,
        timeout=120,
    )
    rec["apply"] = {
        "returncode": applied.returncode,
        "stdout": applied.stdout[-4000:],
        "stderr": applied.stderr[-4000:],
    }
    rec["target_sha256_after"] = sha256_file(target)
    rec["target_changed"] = (
        rec["target_sha256_before"] != rec["target_sha256_after"]
    )
    rec["patch_text"] = patch_path.read_text(encoding="utf-8")[:8000]
    return rec


def build_env(root: Path, arm: str) -> dict:
    env = dict(os.environ)
    package_root = root / "src" / arm / "src"
    env.update(
        {
            "PYTHONPATH": str(package_root),
            "TRITON_CACHE_DIR": str(root / "cache" / arm),
            "TMPDIR": str(root / "tmp" / arm),
            "TEMP": str(root / "tmp" / arm),
            "TMP": str(root / "tmp" / arm),
            "PYTHONPYCACHEPREFIX": str(root / "pycache" / arm),
            "GEMS_VENDOR": "spacemit",
            "K1MEAN_THREADS": str(THREADS),
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
        }
    )
    for key in ("FLAGGEMS_DB_URL", "SPACEMIT_SMT_RVISA"):
        env.pop(key, None)
    return env


def run_child(args_list, env, out_path: Path, log_path: Path, timeout: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve())] + args_list
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"cmd": cmd, "out": str(out_path), "log": str(log_path)}
    with log_path.open("wb") as log:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(out_path.parent.parent / "work"),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    rec["returncode"] = proc.returncode
    if out_path.is_file():
        try:
            rec["json"] = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            rec["json_error"] = traceback.format_exc(limit=6)
    else:
        rec["json"] = None
    return rec


def orchestrate(args) -> int:
    root = Path(args.root).resolve()
    for sub in ("src", "cache", "tmp", "pycache", "out", "work", "log"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    runner_sha = sha256_file(Path(__file__).resolve())
    arms = args.arms or list(ARM_SPECS)
    arm_records = {}
    for arm in arms:
        spec = ARM_SPECS[arm]
        src = root / "src" / arm
        archive = root / "src" / (arm + ".tar.gz")
        actual = sha256_file(archive)
        pin = {
            "repo": spec["repo"],
            "sha": spec["sha"],
            "archive": str(archive),
            "archive_sha256_expected": spec["archive_sha256"],
            "archive_sha256_actual": actual,
            "pin_ok": actual == spec["archive_sha256"],
            "src": str(src),
            "package_src": str(src / "src"),
            "src_present": src.is_dir(),
        }
        env = build_env(root, arm)
        meta = {
            "arm": arm,
            "pin": pin,
            "patch": {"applied": False},
        }
        probe_path = root / "out" / ("probe_unpatched_" + arm + ".json")
        probe = run_child(
            ["--probe-import", "--out", str(probe_path)],
            env,
            probe_path,
            root / "log" / ("probe_unpatched_" + arm + ".log"),
            args.timeout,
        )
        probe_json = probe.get("json") or {}
        import_rec = {"unpatched": probe}
        blocked = None
        if not pin["pin_ok"]:
            blocked = "archive checksum mismatch"
        if blocked is None and probe_json.get("status") != "ok":
            if is_hypot_blocker(probe_json):
                if not args.patch:
                    blocked = "missing-hypot import failure but no --patch supplied"
                    import_rec["blocked_reason"] = blocked
                else:
                    patch_rec = apply_existing_patch(root, arm, Path(args.patch))
                    import_rec["patch"] = patch_rec
                    meta["patch"] = {
                        "applied": bool(
                            patch_rec.get("apply")
                            and patch_rec["apply"].get("returncode") == 0
                        ),
                        "patch_sha256": patch_rec.get("patch_sha256"),
                        "target_sha256_before": patch_rec.get("target_sha256_before"),
                        "target_sha256_after": patch_rec.get("target_sha256_after"),
                        "patch_text": patch_rec.get("patch_text"),
                    }
                    recheck_path = root / "out" / ("probe_patched_" + arm + ".json")
                    recheck = run_child(
                        ["--probe-import", "--out", str(recheck_path)],
                        env,
                        recheck_path,
                        root / "log" / ("probe_patched_" + arm + ".log"),
                        args.timeout,
                    )
                    import_rec["after_patch"] = recheck
                    if not meta["patch"]["applied"]:
                        blocked = "existing hypot patch did not apply"
                    elif not (recheck.get("json") or {}).get("status") == "ok":
                        blocked = "import still fails after the existing hypot patch"
            else:
                blocked = "non-hypot import blocker"
        meta["import"] = import_rec
        meta_path = root / "work" / ("meta_" + arm + ".json")
        write_json(meta_path, meta)

        arm_out = root / "out" / ("arm_" + arm + ".json")
        if blocked:
            rec = {
                "schema": 1,
                "kind": "k1_mean_dim_compare_arm",
                "generated_at": utcnow(),
                "arm": arm,
                "blocked": blocked,
                "pin": pin,
                "import": import_rec,
                "meta": meta,
                "command": None,
            }
            write_json(arm_out, rec)
            arm_records[arm] = rec
            print("ARM_BLOCKED", arm, blocked)
            continue
        child = run_child(
            [
                "--arm",
                arm,
                "--src",
                str(src / "src"),
                "--out",
                str(arm_out),
                "--meta",
                str(meta_path),
                "--seed",
                str(args.seed),
                "--repeats",
                str(args.repeats),
            ],
            env,
            arm_out,
            root / "log" / ("arm_" + arm + ".log"),
            args.timeout,
        )
        rec = child.get("json") or {
            "schema": 1,
            "kind": "k1_mean_dim_compare_arm",
            "generated_at": utcnow(),
            "arm": arm,
            "error": "arm process produced no parseable JSON",
            "pin": pin,
            "import": import_rec,
            "meta": meta,
        }
        rec["pin"] = pin
        rec.setdefault("meta", meta)
        rec["child_process"] = {
            "cmd": child.get("cmd"),
            "returncode": child.get("returncode"),
            "log": child.get("log"),
            "out": child.get("out"),
        }
        write_json(arm_out, rec)
        arm_records[arm] = rec
        print("ARM_FINISHED", arm, rec.get("summary") is not None)

    final = merge_records(
        root,
        arm_records,
        args,
        runner_sha,
        [str(Path(__file__).resolve())],
    )
    write_json(args.final, final)
    print("MERGE_DONE", args.final, sha256_file(args.final))
    print(
        "FINAL_SUMMARY",
        json.dumps(final.get("summary", {}), separators=(",", ":"))[:4000],
    )
    return 0


def compact_case(rec: dict) -> dict:
    p = rec.get("primary", {})
    out = {
        "outcome": p.get("outcome"),
        "exception_type": p.get("exception", {}).get("type"),
        "exception_message": p.get("exception", {}).get("message"),
        "shape_match": p.get("shape_match"),
        "out_shape": p.get("out_shape"),
        "out_dtype": p.get("out_dtype"),
        "ref_shape": p.get("ref_shape"),
        "allclose": p.get("allclose"),
        "atol": p.get("atol"),
        "rtol": p.get("rtol"),
        "close_count": p.get("close_count"),
        "mismatch_count": p.get("mismatch_count"),
        "numel": p.get("numel"),
        "nonfinite_out_count": p.get("nonfinite_out_count"),
        "max_abs_both_finite": p.get("max_abs_both_finite"),
        "all_zero": p.get("all_zero"),
        "first_wrong_flat": p.get("first_wrong_flat"),
        "last_wrong_flat": p.get("last_wrong_flat"),
        "wrong_flat_ranges_total": p.get("wrong_flat_ranges_total"),
        "wrong_flat_ranges_first20": p.get("wrong_flat_ranges_first20"),
        "wrong_samples": p.get("wrong_samples"),
        "nonfinite_out_first10": p.get("nonfinite_out_first10"),
        "out_sha256": p.get("out_sha256"),
        "branch": p.get("branch"),
        "kernel_runs": p.get("kernel_runs"),
        "log": p.get("log"),
        "wall_ms": p.get("wall_ms"),
        "repeat_outcome_identical": rec.get("repeat_outcome_identical"),
        "repeat_output_identical": rec.get("repeat_output_identical"),
        "repeat_metrics_identical": rec.get("repeat_metrics_identical"),
        "repeat_exception_identical": rec.get("repeat_exception_identical"),
    }
    return out


def merge_records(root: Path, arm_records: dict, args, runner_sha, runner_paths) -> dict:
    names = [c["name"] for c in CASES]
    cases = {name: {} for name in names}
    outcomes = {}
    for arm, rec in arm_records.items():
        outcomes[arm] = {}
        arm_cases = rec.get("cases") or {}
        for name in names:
            if name in arm_cases:
                cases[name][arm] = compact_case(arm_cases[name])
                outcomes[arm][name] = cases[name][arm]["outcome"]
            else:
                cases[name][arm] = {
                    "outcome": "blocked",
                    "blocked": rec.get("blocked"),
                    "exception_type": None,
                }
                outcomes[arm][name] = "blocked"

    input_identical = {}
    for name in names:
        shas = {}
        for arm, rec in arm_records.items():
            case = (rec.get("cases") or {}).get(name)
            if case:
                shas[arm] = [
                    r.get("x_sha256") for r in (case.get("repeats") or [])
                ]
        vals = {json.dumps(v, sort_keys=True) for v in shas.values() if v}
        input_identical[name] = len(vals) <= 1

    wheels = {}
    for arm, rec in arm_records.items():
        env = rec.get("environment") or {}
        wheels[arm] = {
            "executable": env.get("executable"),
            "torch": (env.get("torch") or {}).get("version"),
            "triton": (env.get("triton") or {}).get("version"),
        }
    wheel_set = {json.dumps(v, sort_keys=True) for v in wheels.values()}
    same_wheel = len(wheel_set) == 1

    identities = {
        arm: (rec.get("public_api") or {}) for arm, rec in arm_records.items()
    }
    identity_summary = {
        arm: {
            "module": ident.get("module"),
            "source_file": ident.get("source_file"),
            "source_sha256": ident.get("source_sha256"),
            "is_spacemit": ident.get("is_spacemit"),
            "has_mean_dim_kernel": ident.get("has_mean_dim_kernel"),
            "MAX_MEAN_PROGRAMS": ident.get("MAX_MEAN_PROGRAMS"),
            "HAS_SMT_RVISA": ident.get("HAS_SMT_RVISA"),
            "smt_rvisa_enabled": ident.get("smt_rvisa_enabled"),
        }
        for arm, ident in identities.items()
    }

    pair_bitwise = {}
    for name in names:
        pair_bitwise[name] = {}
        for a, b in (("pr9773", "pr7909"), ("master", "pr9773"), ("master", "pr7909")):
            if a in cases[name] and b in cases[name]:
                pair_bitwise[name][a + "_vs_" + b] = (
                    cases[name][a].get("out_sha256") is not None
                    and cases[name][a].get("out_sha256")
                    == cases[name][b].get("out_sha256")
                )

    summary = {
        "same_wheel_across_arms": same_wheel,
        "wheels": wheels,
        "input_identical_across_arms": input_identical,
        "outcomes": outcomes,
        "outputs_bitwise_equal_pairs": pair_bitwise,
        "identity": identity_summary,
        "by_arm": {
            arm: rec.get("summary") or {"blocked": rec.get("blocked")}
            for arm, rec in arm_records.items()
        },
    }
    return {
        "schema": 1,
        "kind": "k1_mean_dim_overlap",
        "generated_at": utcnow(),
        "invocation": {
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "root": str(root),
            "runner": str(Path(__file__).resolve()),
            "runner_sha256": runner_sha,
            "seed": args.seed,
            "repeats": args.repeats,
            "atol": ATOL,
            "rtol": RTOL,
            "threads": THREADS,
        },
        "cases_definition": CASES,
        "pins": {arm: rec.get("pin") for arm, rec in arm_records.items()},
        "summary": summary,
        "cases": cases,
        "arms": arm_records,
        "cleanup": {"scratch": str(root), "status": "pending"},
        "notes": [
            "flag_gems.mean_dim is the SpacemiT vendor symbol installed by the "
            "backend registrar; each arm verifies its module/source path.",
            "native reference is torch.mean(x.double(), dim, keepdim=True).",
            "flat index is the row index along the compressed M dimension.",
            "exceptions are recorded separately from bad/non-finite floats.",
        ],
    }


def merge_main(args) -> int:
    root = Path(args.root).resolve()
    arm_records = {}
    for arm in args.arms or list(ARM_SPECS):
        path = root / "out" / ("arm_" + arm + ".json")
        if path.is_file():
            arm_records[arm] = json.loads(path.read_text(encoding="utf-8"))
    if not arm_records:
        print("NO_ARM_RECORDS", root)
        return 2
    final = merge_records(
        root,
        arm_records,
        args,
        sha256_file(Path(__file__).resolve()),
        [str(Path(__file__).resolve())],
    )
    write_json(args.final, final)
    print("MERGE_DONE", args.final, sha256_file(args.final))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestrate", action="store_true")
    parser.add_argument("--probe-import", action="store_true")
    parser.add_argument("--arm", choices=sorted(ARM_SPECS))
    parser.add_argument("--src")
    parser.add_argument("--meta")
    parser.add_argument("--out")
    parser.add_argument("--final")
    parser.add_argument("--root")
    parser.add_argument("--patch", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--arms", nargs="*", choices=sorted(ARM_SPECS))
    args = parser.parse_args(argv)
    if args.probe_import:
        if not args.out:
            parser.error("--probe-import needs --out")
        return probe_import_main(args)
    if args.arm:
        if not (args.src and args.out):
            parser.error("--arm needs --src and --out")
        return arm_main(args)
    if args.merge:
        if not (args.root and args.final):
            parser.error("--merge needs --root and --final")
        return merge_main(args)
    if args.orchestrate:
        if not (args.root and args.final):
            parser.error("--orchestrate needs --root and --final")
        return orchestrate(args)
    parser.error("choose --orchestrate, --arm, --probe-import or --merge")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())