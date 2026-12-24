#!/usr/bin/env python3
"""Pick timing candidates from an accuracy scan.

For every target relative RMS force error and every cutoff, keep the loosest
tolerance whose measured error meets the target (separately for every method).
Prints one line per candidate: "<method> <cutoff> <tol> <target> <error>".
"""
import argparse
import json

p = argparse.ArgumentParser()
p.add_argument("scan")
p.add_argument("--targets", default="1e-3,1e-4")
p.add_argument("--min-cutoff", type=float, default=0.0)
p.add_argument("--max-cutoff", type=float, default=99.0)
args = p.parse_args()
rows = [json.loads(l) for l in open(args.scan)]
rows = [r for r in rows if "force_rel" in r and "error" not in r and args.min_cutoff <= r["cutoff"] <= args.max_cutoff]
methods = [m for m in ("pme", "esp", "esp-c5") if any(r["method"] == m for r in rows)]
for target in (float(t) for t in args.targets.split(",")):
    for method in methods:
        for cutoff in sorted({r["cutoff"] for r in rows}):
            ok = [r for r in rows if r["method"] == method and r["cutoff"] == cutoff and r["force_rel"] <= target]
            if ok:
                best = max(ok, key=lambda r: r["tol"])
                print(method, cutoff, best["tol"], target, f"{best['force_rel']:.3g}")
