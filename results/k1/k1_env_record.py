#!/usr/bin/env python3
"""One-shot K1 environment record (triton wheel/source identity + CPU topology).

Writes ``env_k1.json`` in the current directory.  Read-only: no dependency or
deployment changes.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def sh(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return {"rc": p.returncode, "out": p.stdout.strip(), "err": p.stderr.strip()[:2000]}
    except Exception as exc:  # noqa: BLE001
        return {"rc": None, "err": repr(exc)}


def read(p):
    try:
        return Path(p).read_text(errors="replace").replace("\x00", "").strip()
    except Exception as exc:  # noqa: BLE001
        return f"<{exc!r}>"


def main():
    import torch
    import triton

    rec = {
        "kind": "k1_env_wheel_source_topology",
        "python": {
            "version": sys.version.split()[0],
            "version_full": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "torch": {
            "version": torch.__version__,
            "file": torch.__file__,
            "num_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "backends_cpu_capability": getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", lambda: None)(),
        },
        "triton": {
            "version": triton.__version__,
            "file": triton.__file__,
            "dist_version": None,
            "distributions": [],
            "backend": None,
            "target": None,
        },
        "cpuinfo": {},
        "sysfs": {},
        "tools": {},
        "env": {k: os.environ.get(k) for k in
                ("GEMS_VENDOR", "TRITON_CACHE_DIR", "LD_LIBRARY_PATH", "PYTHONPATH", "GEMS_DEBUG")},
    }

    try:
        rec["triton"]["dist_version"] = md.version("triton")
    except Exception as exc:  # noqa: BLE001
        rec["triton"]["dist_version"] = f"<{exc!r}>"
    for d in md.distributions():
        name = (d.metadata["Name"] or "")
        if "triton" in name.lower():
            rec["triton"]["distributions"].append({
                "name": name,
                "version": d.version,
                "path": str(getattr(d, "_path", "")),
                "installer": (d.read_text("INSTALLER") or "").strip() or None,
                "direct_url": (d.read_text("direct_url.json") or "").strip() or None,
                "summary": d.metadata.get("Summary"),
            })
    try:
        rec["triton"]["backend"] = type(triton.runtime.driver.active).__name__
        rec["triton"]["target"] = str(triton.runtime.driver.active.get_current_target())
    except Exception as exc:  # noqa: BLE001
        rec["triton"]["target"] = f"<{exc!r}>"

    cpuinfo = read("/proc/cpuinfo")
    procs = [ln for ln in cpuinfo.splitlines() if ln.startswith("processor")]
    rec["cpuinfo"] = {
        "processor_lines": len(procs),
        "isa": sorted({ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("isa")}),
        "uarch": sorted({ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("uarch")}),
        "model_name": sorted({ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("model name")}),
        "mvendorid": sorted({ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("mvendorid")}),
        "marchid": sorted({ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("marchid")}),
        "raw_head": "\n".join(cpuinfo.splitlines()[:14]),
    }
    cpus = sorted(int(p.split(":", 1)[1]) for p in procs)
    topo = {}
    for c in cpus:
        base = f"/sys/devices/system/cpu/cpu{c}/topology"
        topo[c] = {k: read(f"{base}/{k}") for k in
                   ("core_id", "physical_package_id", "core_cpus_list", "thread_siblings_list", "cluster_id")}
    rec["sysfs"] = {
        "possible": read("/sys/devices/system/cpu/possible"),
        "present": read("/sys/devices/system/cpu/present"),
        "online": read("/sys/devices/system/cpu/online"),
        "kernel_max": read("/sys/devices/system/cpu/kernel_max"),
        "cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "topology": topo,
        "l2_clusters": read("/sys/devices/system/cpu/cpu0/cache/index2/shared_cpu_list"),
        "l2_size": read("/sys/devices/system/cpu/cpu0/cache/index2/size"),
        "device_tree_model": read("/proc/device-tree/model"),
        "device_tree_compatible": read("/proc/device-tree/compatible").replace("\n", " "),
    }
    rec["tools"] = {
        "nproc": sh("nproc"),
        "lscpu": sh("lscpu"),
        "uname": sh("uname -a"),
        "loadavg": read("/proc/loadavg"),
        "top_cpu": sh("ps -eo pid,pcpu,comm --sort=-pcpu | head -6"),
    }
    Path("env_k1.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "triton_version": rec["triton"]["version"],
        "triton_dist_version": rec["triton"]["dist_version"],
        "triton_file": rec["triton"]["file"],
        "distributions": rec["triton"]["distributions"],
        "target": rec["triton"]["target"],
        "cpu_count": rec["sysfs"]["cpu_count"],
        "possible": rec["sysfs"]["possible"],
        "online": rec["sysfs"]["online"],
        "l2_clusters": rec["sysfs"]["l2_clusters"],
        "model": rec["sysfs"]["device_tree_model"],
        "compatible": rec["sysfs"]["device_tree_compatible"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())