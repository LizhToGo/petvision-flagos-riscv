#!/usr/bin/env python3
"""Which instructions does the installed #9823 bmm_kernel actually emit?

Compiles the real hotspot conv2d once into the isolated TRITON_CACHE_DIR and
reports, per generated artifact: file list, and for .llir/.s files the
instruction counts attributed to the symbol containing ``bmm`` versus
``im2col``.  No binary parsing, no profiler: only compiler output.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import os
import re
import time
from pathlib import Path

import torch

GROUPS = {
    "fp32_fma": r"\b(vfmacc(?:\.[a-z]+)?|vfmadd(?:\.[a-z]+)?|vfnmacc(?:\.[a-z]+)?|vfmsub(?:\.[a-z]+)?|vfmsac(?:\.[a-z]+)?)\b",
    "widening_or_half": r"\b(vfwmacc(?:\.[a-z]+)?|vfwnmacc(?:\.[a-z]+)?|vfwcvt(?:\.[a-z]+)?|vfncvt(?:\.[a-z]+)?)\b|\.f16\b|bfloat",
    "int_dot_or_ime": r"\b(xsmt\w*|smtv\w*|vdot\w*|vwmacc\w*|vwmulu\w*|vmadc\w*)\b",
    "vec_mem": r"\b(vle32\.[a-z]+|vse32\.[a-z]+|vle16\.[a-z]+|vle8\.[a-z]+|vlm\.v|vsm\.v|vlse\w*|vsse\w*|vluxei\w*|vsuxei\w*)\b",
    "scalar_fp": r"\b(fmadd\.s|fmsub\.s|fmul\.s|fadd\.s|fsub\.s|flw|fsw)\b",
    "shuffle_pack": r"\b(vrgather\w*|vslide\w*|vcompress\w*|vpermi\w*|vrev8\w*|vmv\d+r\w*)\b",
    "llvm_ir_matmul": r"llvm\.riscv\.(vfmacc|vfmadd|vfwmacc|xsmt\w*)|llvm\.smt\w*|vector\.reduce\.fadd|llvm\.fmuladd\.v",
}


def sha(p, n=16):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:n]


def symbols_s(text):
    """Yield (symbol, [lines]) for .s files by top-level label."""
    cur, buf = None, []
    label = re.compile(r"^([A-Za-z_.$][\w.$@]*):\s*$")
    for line in text.splitlines():
        m = label.match(line)
        if m:
            if cur is not None:
                yield cur, buf
            cur, buf = m.group(1), []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        yield cur, buf


def symbols_ll(text):
    cur, buf = None, []
    head = re.compile(r"^define\b.*?@([\w.$]+)\(")
    for line in text.splitlines():
        m = head.match(line)
        if m:
            if cur is not None:
                yield cur, buf
            cur, buf = m.group(1), []
        elif line.startswith("}") and cur is not None:
            buf.append(line)
            yield cur, buf
            cur, buf = None, []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        yield cur, buf


def counts(lines):
    text = "\n".join(lines)
    return {k: len(re.findall(v, text, re.IGNORECASE if k == "widening_or_half" else 0))
            for k, v in GROUPS.items()}


def examples(lines, pat, n=2):
    out = []
    for line in lines:
        if re.search(pat, line):
            out.append(line.strip()[:150])
            if len(out) >= n:
                break
    return out


def main():
    torch.set_num_threads(8)
    import flag_gems  # noqa: F401
    import triton
    import triton.language.extra.smt as smt

    V = importlib.import_module("_spacemit.ops.conv2d")
    cache = Path(os.environ["TRITON_CACHE_DIR"]).resolve()
    payload = {
        "kind": "k1_bmm_stage_ir",
        "env": {
            "torch": torch.__version__, "triton": triton.__version__,
            "triton_target": str(triton.runtime.driver.active.get_current_target()),
            "cache": str(cache),
            "conv2d_py": str(V.__file__), "conv2d_py_sha256_16": sha(V.__file__),
            "smt_clock_names": [n for n in dir(smt)
                                if any(t in n.lower() for t in ("clock", "cycle", "timer", "timer"))],
            "smt_names_sample": [n for n in dir(smt) if not n.startswith("_")],
            "tl_clock": hasattr(__import__("triton.language", fromlist=["x"]), "clock"),
        },
        "files": [], "artifacts": {}, "totals": {}, "errors": {},
    }

    g = torch.Generator().manual_seed(20261123)
    x = torch.randn((1, 256, 16, 16), generator=g, dtype=torch.float32)
    w = torch.randn((256, 256, 3, 3), generator=g, dtype=torch.float32)
    t0 = time.perf_counter()
    V.conv2d(x, w, None, 1, 1, 1, 1)
    payload["first_call_s_including_compile"] = round(time.perf_counter() - t0, 2)

    for p in sorted(cache.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(cache))
            payload["files"].append({"path": rel, "size": p.stat().st_size,
                                     "sha256_16": sha(p)})

    totals = {}
    for ent in payload["files"]:
        ext = Path(ent["path"]).suffix
        if ext not in (".s", ".S", ".llir", ".ll", ".ptx"):
            continue
        p = cache / ent["path"]
        try:
            text = p.read_text(errors="replace")
        except Exception:
            payload["errors"][ent["path"]] = "unreadable"
            continue
        syms = list(symbols_s(text) if ext in (".s", ".S", ".ptx") else symbols_ll(text))
        art = {"size": ent["size"], "symbols": {}}
        for name, lines in syms:
            if not lines:
                continue
            c = counts(lines)
            if not sum(c.values()) and len(lines) < 200:
                continue
            art["symbols"][name] = {"lines": len(lines), "counts": c}
            for k in c:
                totals[k] = totals.get(k, 0) + c[k]
        # examples from the bmm symbol only
        for name, lines in syms:
            if "bmm" in name.lower():
                art["bmm_examples"] = {k: examples(lines, v) for k, v in GROUPS.items()}
                break
        payload["artifacts"][ent["path"]] = art
    payload["totals"] = totals
    Path("bmm_stage_ir.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    # compact console summary
    print("FILES", len(payload["files"]))
    for a, v in payload["artifacts"].items():
        print("ART", a, "symbols", list(v["symbols"])[:6])
    print("TOTALS", json.dumps(totals))
    for a, v in payload["artifacts"].items():
        if v.get("bmm_examples"):
            print("BMM_IN", a, json.dumps(v["bmm_examples"])[:1800])
            break
    print("SHA", payload["env"]["conv2d_py_sha256_16"],
          "TRITON", payload["env"]["triton"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())