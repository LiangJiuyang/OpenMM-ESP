#!/usr/bin/env python3
"""Export the selected validated payloads, or rerun their numerical construction.

Default: JSON-to-counted-text export, using only the Python standard library.
--verify requires byte identity with the shipped validated text payloads.
--rebuild-selected refits pinned source polynomials without candidate selection.
--regenerate reruns optimization as a new design. Both need NumPy/SciPy and
receive their own provenance and coefficient IDs. Exact runtime reproduction
uses the default export; preserve the shipped validated artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).with_name("hippo_c3")/"coefficients"


def transpose_flat(rows):
    return [value for column in zip(*rows) for value in column]


def write_counted(path, schema, fields, arrays):
    lines = [schema]
    for key, value in fields.items():
        lines.append(f"{key} {value:.17g}" if isinstance(value, float) else f"{key} {value}")
    for key, values in arrays.items():
        lines.append(f"{key} {len(values)} " + " ".join(f"{float(value):.17g}" for value in values))
    path.write_text("\n".join(lines)+"\nend\n")


def export_coulomb(record, path):
    scalar, window, fourier = (record[name] for name in ("scalar_fit", "window_fit", "fourier_split_fit"))
    fields = dict(coefficient_id=record["coefficient_id"], P=record["P"], c_s=record["c_s"], c_w=record["c_w"],
        cutoff_nm=scalar["cutoff_nm"], scalar_smoothness=3, window_endpoint_order=3,
        spread_order=window["coefficient_count"], d1_order=window["degree"], d2_order=window["degree"]-1,
        d3_order=window["degree"]-2, far_h_degree=scalar["degree"], split_degree=fourier["degree"],
        psi0=scalar["psi0_for_retained_h"], c0=record["split"]["c0"],
        dipole_far_field_A0=scalar["dipole_far_field_A0"], quadrupole_far_field_B0=scalar["quadrupole_far_field_B0"],
        plasma_energy_factor=scalar["plasma_energy_factor"])
    arrays = dict(spread=transpose_flat(window["coefficients"]))
    arrays.update({f"d{d}": transpose_flat(window["runtime_float32_derivative_coefficients"][str(d)]) for d in range(1, 4)})
    arrays["far_h_cheb"] = scalar["h_chebyshev"]
    arrays.update({f"far_r{d}_cheb": row for d, row in enumerate(scalar["radial_chebyshev"])})
    arrays["split_cheb"] = fourier["chebyshev"]
    arrays.update({f"inv_moduli{n}": row["inverse_moduli"] for n, row in record["deconvolution"].items()})
    write_counted(path, record["format"], fields, arrays)


def export_dispersion(record, path):
    scalar, window, fourier = (record[name] for name in ("scalar_fit", "window_fit", "fourier_table"))
    fields = dict(coefficient_id=record["coefficient_id"], P_disp=record["P_disp"], c_s=record["c_s"], c_w=record["c_w"],
        cutoff_nm=scalar["cutoff_nm"], scalar_smoothness=3, window_endpoint_order=3,
        spread_order=window["coefficient_count"], d1_order=window["degree"], scalar_h_degree=scalar["degree"],
        hermite_points=record["hermite"]["intervals"], fourier_nodes=fourier["nodes"], fourier_qmax=fourier["qmax"],
        self_value=scalar["self_value"], fourier_zero=fourier["fourier_zero"])
    arrays = dict(h6_cheb=scalar["h6_cheb"],
        hermite_coefficients=[v for row in record["hermite"]["coefficients"] for v in row],
        spread=transpose_flat(window["runtime_float32_coefficients"]),
        d1=transpose_flat(window["runtime_float32_derivative_coefficients"]["1"]),
        inv_moduli42=record["deconvolution"]["42"]["inverse_moduli_float32"], fourier_values=fourier["values"])
    write_counted(path, record["format"], fields, arrays)


def regenerate(output, design_box_nm):
    from hippo_c3 import hippo_c3_coefficients as c, hippo_d6_coefficients as d, hippo_d6_tables as t
    candidates = []
    for count in (5, 6, 8, 10):
        split = c.design_split(count=count)
        errors = c._independent_agreement(split, "c_s", 5)
        split["independent_reference_relative_errors"] = errors
        split["independent_reference_certified"] = max(errors) <= 1e-9
        if split["independent_reference_certified"]:
            candidates.append(split)
    if not candidates:
        raise RuntimeError("No independently certified Coulomb split")
    split = min(candidates, key=lambda item: item["concentration"]["energy"])
    window, screen = c.select_window(7, (5, 6, 8, 10))
    window["screened_candidates"] = screen
    charge = c.assemble_record(split, window, c.fit_window(window), c.fit_scalar(split), c.fit_fourier_split(split))
    split = d.design_split()
    scalar = d.fit_scalar(split)
    hermite = t.build_hermite(scalar)
    fourier = t.build_fourier_table(scalar, hermite=hermite)
    window = d.design_window(5, scalar=scalar, box_nm=design_box_nm)
    dispersion = d.assemble_record(split, scalar, hermite, fourier, window, d.fit_dispersion_window(window))
    for name, record, exporter in (("coulomb-P7", charge, export_coulomb), ("dispersion-P5", dispersion, export_dispersion)):
        (output/(name+".json")).write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
        exporter(record, output/(name+".txt"))
        if not record["cpu_integrity"]["admissible"]:
            raise RuntimeError("Regenerated coefficient checks failed: "+name)


def rebuild_selected(output):
    """Refit pinned PSWF source polynomials without reoptimizing their selection."""
    from copy import deepcopy
    from hippo_c3 import hippo_c3_coefficients as c, hippo_d6_coefficients as d, hippo_d6_tables as t
    selected = {name: json.loads((DATA/(name+".json")).read_text()) for name in ("coulomb-P7", "dispersion-P5")}
    source = selected["coulomb-P7"]
    split, window = deepcopy(source["split"]), deepcopy(source["window"])
    errors = c._independent_agreement(window, "c_w", 3)
    if max(errors) > 1e-8:
        raise RuntimeError("Independent pinned Coulomb window oracle failed: "+str(errors))
    window["independent_reference_relative_errors"] = errors
    window["independent_reference_certified"] = True
    charge = c.assemble_record(split, window, c.fit_window(window),
        c.fit_scalar(split, cutoff_nm=source["scalar_fit"]["cutoff_nm"]), c.fit_fourier_split(split))
    source = selected["dispersion-P5"]
    split, window = deepcopy(source["split"]), deepcopy(source["window"])
    errors = c._independent_agreement(window, "c_w", 3)
    if max(errors) > 1e-8:
        raise RuntimeError("Independent pinned dispersion window oracle failed: "+str(errors))
    window["independent_reference_relative_errors"] = errors
    window["independent_reference_certified"] = True
    scalar = d.fit_scalar(split, cutoff_nm=source["scalar_fit"]["cutoff_nm"])
    hermite = t.build_hermite(scalar, intervals=source["hermite"]["intervals"])
    fourier = t.build_fourier_table(scalar, nodes=source["fourier_table"]["nodes"],
        qmax=source["fourier_table"]["qmax"], hermite=hermite)
    dispersion = d.assemble_record(split, scalar, hermite, fourier, window, d.fit_dispersion_window(window))
    for name, record, exporter in (("coulomb-P7", charge, export_coulomb), ("dispersion-P5", dispersion, export_dispersion)):
        (output/(name+".json")).write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
        exporter(record, output/(name+".txt"))
        if not record["cpu_integrity"]["admissible"]:
            raise RuntimeError("Pinned-source rebuild checks failed: "+name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--regenerate", action="store_true", help="rerun candidate optimization as a new design")
    modes.add_argument("--rebuild-selected", action="store_true", help="refit the pinned source polynomials without a new search")
    parser.add_argument("--design-box-nm", type=float, help="cubic design length; defaults to the selected record metadata")
    args = parser.parse_args()
    if (args.regenerate or args.rebuild_selected) and args.verify:
        parser.error("--verify checks exact frozen exports; use it without numerical rebuild/search")
    if args.design_box_nm is not None and not args.regenerate:
        parser.error("--design-box-nm applies only to a new --regenerate design")
    if args.output.resolve() == DATA.resolve():
        parser.error("choose a new output directory to preserve the validated artifacts")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.rebuild_selected:
        rebuild_selected(args.output)
        print("PASS: pinned scalar/window source rebuild and independent CPU oracles; no candidate reselection or GPU qualification")
        return
    if args.regenerate:
        selected = json.loads((DATA/"dispersion-P5.json").read_text())
        design_box_nm = (args.design_box_nm if args.design_box_nm is not None else
                         selected["window"]["force_alias_optimization"]["box_nm"])
        regenerate(args.output, design_box_nm)
        print("PASS: regenerated selected PSWF designs and CPU approximation/oracle checks; no GPU qualification")
        return
    for name, exporter in (("coulomb-P7", export_coulomb), ("dispersion-P5", export_dispersion)):
        exporter(json.loads((DATA/(name+".json")).read_text()), args.output/(name+".txt"))
        if args.verify:
            actual = hashlib.sha256((args.output/(name+".txt")).read_bytes()).hexdigest()
            expected = hashlib.sha256((DATA/(name+".txt")).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError("Export byte identity failed: "+name)
    print("PASS: selected counted-text exports" + (" match the validated payloads byte for byte" if args.verify else " written"))


if __name__ == "__main__":
    main()
