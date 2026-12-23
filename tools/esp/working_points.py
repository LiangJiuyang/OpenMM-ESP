#!/usr/bin/env python3
"""Pick the working point of each method: the fastest timed configuration that meets an accuracy target.

Inputs are the JSON lines written by ``espbench.py accuracy`` and ``espbench.py timing`` for one system (the
accuracy must be measured on the snapshots of the same system that was timed). For every target and method, the
fastest configuration whose relative RMS force error is at most the target is printed as
"<target> <method> <cutoff> <tol> <ms_per_step> <force_rel>".

Example:
  working_points.py --accuracy acc.jsonl --timing time.jsonl --tiles 4 --targets 1e-3,1e-4
"""
import argparse
import json
import math
import sys


def rows(paths):
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def measured(row, field):
    """True if the row is a completed measurement of field: it has no error and the value is a finite number."""
    value = row.get(field)
    return ("error" not in row and isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accuracy", nargs="+", required=True, help="espbench.py accuracy output(s)")
    p.add_argument("--timing", nargs="+", required=True, help="espbench.py timing output(s); later files win")
    p.add_argument("--targets", default="1e-3,1e-4")
    p.add_argument("--tiles", type=int, help="use only rows of this system size (for files that mix sizes)")
    args = p.parse_args()
    key = lambda r: (r["method"], r["cutoff"], r["tol"])
    size = lambda r: args.tiles is None or r.get("tiles") == args.tiles
    error = {key(r): r["force_rel"] for r in rows(args.accuracy) if measured(r, "force_rel") and size(r)}
    # A timing counts only if the run completed and reported a finite final energy ("finite": true).  Rows of
    # failed runs are skipped, whatever fields they carry; --prewarm rows only built a Context.
    ms, failed = {}, []
    for r in rows(args.timing):
        if not size(r) or r.get("prewarm"):
            continue
        if measured(r, "ms_per_step") and r.get("finite") is True:
            ms[key(r)] = r["ms_per_step"]
        else:
            failed.append(key(r))
    if failed:
        print(f"ignored {len(failed)} failed timing row(s): " + ", ".join(f"{m} {c:g} {t:g}" for m, c, t in failed),
              file=sys.stderr)
    measured_methods = {k[0] for k in [*error, *ms, *failed]}
    methods = [m for m in ("pme", "esp", "esp-c5") if m in measured_methods]
    for target in (float(t) for t in args.targets.split(",")):
        for method in methods:
            ok = [(ms[k], k) for k in ms if k[0] == method and k in error and error[k] <= target]
            if ok:
                t, (m, cutoff, tol) = min(ok)
                print(f"{target:g} {m} {cutoff:g} {tol:g} {t:.3f} {error[(m, cutoff, tol)]:.3g}")
            else:
                print(f"{target:g} {method} none")


if __name__ == "__main__":
    main()
