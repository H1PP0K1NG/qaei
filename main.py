import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from emissions import FLIGHTS, cell_area_m2, inventory, sensitivity
from impacts import (
    GC_REFERENCE_KG, Atmosphere, compare_saf, evaluate, integrate_reference_emissions,
    load_contrail_year, load_population,
)
from maps import composition_map, fuel_map, load_grid

DEFAULT_JET_PRICE = 2.338 / (0.80 * 3.785411784)
DEFAULT_CONTRAIL_REDUCTION = 0.43


def locate(data_dir, subdir, names):
    for directory in (data_dir / subdir, data_dir):
        if directory.is_dir():
            indexed = {entry.name.casefold(): entry for entry in directory.iterdir() if entry.is_file()}
            for name in names:
                if name.casefold() in indexed:
                    return indexed[name.casefold()]
    return None


def inputs(args):
    root = args.data
    emission = locate(root, "Emissions", ["ATLANTIC.nc"])
    target = locate(root, "GC_Output", ["atlantic_data_v2.npz", "atlantic_data.npz", "ATLANTIC.npz"])
    baseline = args.baseline or locate(root, "GC_Output", [
        "base_data_v2.npz", "baseline_data_v2.npz", "baseline_v2.npz", "baseline_data.npz", "baseline.npz",
    ])
    grid = args.grid or locate(root, "GC_Output", ["c48_grid.nc4", "c48_grid.nc"])
    population = args.population or locate(root, "GC_Output", [
        "Population_2015_c48.nc", "Population_2015_c48.nc4",
    ])
    months = {
        f"ATLANTIC_{month:02d}.npz": locate(root, "QAEI_Contrails", [f"ATLANTIC_{month:02d}.npz"])
        for month in range(1, 13)
    }
    missing = [name for name, data in {
        "atlantic_data_v2.npz": target,
        "GEOS-Chem baseline NPZ": baseline,
        "c48_grid.nc4 or .nc": grid,
        "Population_2015_c48.nc": population,
        **months,
    }.items() if data is None]
    atmosphere = Atmosphere.compare(target, baseline) if target and baseline else None
    population_data = load_population(population, args.population_variable, target) if population else None
    contrails = load_contrail_year(list(months.values())) if all(months.values()) else None
    files = {
        "emissions": emission, "treatment": target, "baseline": baseline,
        "grid": grid, "population": population,
    }
    manifest = {key: path.name if path else None for key, path in files.items()}
    manifest["contrails"] = [path.name for path in months.values() if path]
    return {
        "atmosphere": atmosphere,
        "grid": load_grid(grid) if grid else None,
        "population": population_data,
        "contrails": contrails,
        "source_kg": integrate_reference_emissions(emission) if emission else None,
        "files": manifest,
        "missing": missing,
    }


def write_sensitivity(path):
    columns = ["case", "fuel_kg", "nox_kg_as_no2", "nvpm_kg", "nvpm_particles"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for case, result in sensitivity().items():
            writer.writerow([case, result.fuel_kg, result.nox_kg, result.nvpm_kg, result.nvpm_number])


def format_value(value):
    if value is None:
        return "NA"
    if isinstance(value, (float, int)):
        return f"{value:.10g}"
    return str(value)


def write_results(folder, payload):
    with (folder / "numerical.dat").open("w", encoding="utf-8") as stream:
        stream.write(f"# {payload['method']} | Legacy Airline | annual cruise only | all USD are USD2024\n")
        stream.write("# NOx is reported as NO2-equivalent mass. Climate quantities use GWP100.\n")
        stream.write("# NA means a required input is unavailable.\n")
        for section in ("configuration", "BAU", "SAF", "comparison"):
            stream.write(f"\n[{section}]\n")
            for key, value in payload[section].items():
                stream.write(f"{key} = {format_value(value)}\n")
        if payload["missing_inputs"]:
            stream.write("\n[missing_inputs]\n" + "\n".join(payload["missing_inputs"]) + "\n")
    (folder / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8"
    )


def run(args):
    data = inputs(args)
    if data["missing"] and not args.allow_partial:
        print("Missing inputs: " + ", ".join(data["missing"]), file=sys.stderr)
        return 2
    models = {"Basic": inventory(), "Advanced": inventory(advanced=True)}
    reference_area = cell_area_m2(np.arange(-90, 91), np.arange(-180, 181)) / 1e6
    max_fuel = max((model.fuel_grid() / reference_area).max() for model in models.values())
    outputs = {}
    for method, model in models.items():
        def annual(saf):
            return evaluate(
                model, data["atmosphere"], data["population"], data["contrails"],
                args.jet_price, args.saf_contrail_reduction, args.gc_reference_nox_kg, saf,
            )
        bau, ozone, pm = annual(False)
        saf, ozone_saf, pm_saf = annual(True)
        outputs[method] = (bau, saf, (ozone, pm), (ozone_saf, pm_saf))

    fields = {"Ozone.png": ("Change in surface ozone", "Δ ozone [pptv]"),
              "PM.png": ("Change in surface PM₂.₅", "Δ PM₂.₅ [ng m⁻³]")}
    for method, model in models.items():
        folder = args.output / f"Results_{method}"
        folder.mkdir(parents=True, exist_ok=True)
        bau, saf, bau_maps, saf_maps = outputs[method]
        grid = model.fuel_grid()
        if not np.isclose(grid.sum(), model.fuel_kg, rtol=1e-12):
            raise RuntimeError("Gridded fuel burn does not conserve annual fuel mass")
        fuel_map(grid, folder / "Fuelburn.png", method, max_fuel)
        np.savez_compressed(
            folder / "fuel_grid_3d.npz", fuel_kg=grid[None, :, :],
            altitude_lower_edge_m=np.array([100 * (model.altitude_m // 100)]),
            altitude_bin_width_m=100, lat_center_deg=np.arange(-89.5, 90),
            lon_center_deg=np.arange(-179.5, 180),
        )
        if data["grid"] is not None and bau_maps[0] is not None:
            saf_dir = folder / "SAF"
            saf_dir.mkdir(exist_ok=True)
            for idx, (name, (title, label)) in enumerate(fields.items()):
                limit = max(float(np.abs(row[2][idx]).max()) for row in outputs.values()) or 1.0
                composition_map(data["grid"], bau_maps[idx], folder / name, f"{title} | {method} BAU", label, limit)
                composition_map(data["grid"], saf_maps[idx], saf_dir / name, f"{title} | {method} SAF", label, limit)
        else:
            for name in fields:
                (folder / name).unlink(missing_ok=True)
                (folder / "SAF" / name).unlink(missing_ok=True)
        payload = {
            "method": method,
            "configuration": {
                "cruise_km_one_way": model.distance_m / 1e3,
                "cruise_hours_one_way": model.duration_s / 3600,
                "cruise_start_mass_kg": model.start_mass_kg,
                "cruise_end_mass_kg": model.end_mass_kg,
                "cruise_altitude_m": model.altitude_m,
                "fuel_kg_per_flight": model.fuel_kg / FLIGHTS,
                "gc_reference_nox_kg": args.gc_reference_nox_kg,
                "provided_emissions_integral_kg": data["source_kg"],
                "jet_fuel_price_2024_usd_per_kg": args.jet_price,
                "saf_contrail_reduction_fraction": args.saf_contrail_reduction,
            },
            "BAU": bau, "SAF": saf, "comparison": compare_saf(bau, saf),
            "missing_inputs": data["missing"], "sources": data["files"],
        }
        write_results(folder, payload)
    write_sensitivity(args.output / "Results_Advanced" / "emissions_sensitivity.csv")
    poll = inventory(advanced=True, poll_only=True)
    (args.output / "Results_Advanced" / "poll_only.json").write_text(json.dumps({
        "fuel_kg": poll.fuel_kg, "nox_kg_as_no2": poll.nox_kg,
        "nvpm_kg": poll.nvpm_kg, "nvpm_particles": poll.nvpm_number,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Results_Basic and Results_Advanced in {args.output.resolve()}")
    if data["missing"]:
        print("Partial results. Missing inputs: " + ", ".join(data["missing"]), file=sys.stderr)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Run the basic and advanced Legacy Airline calculations on the QAEI archive."
    )
    parser.add_argument("data", type=Path, help="coursework data root with Emissions and GC_Output")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    parser.add_argument("--baseline", type=Path, help="explicit matched GEOS-Chem baseline NPZ")
    parser.add_argument("--grid", type=Path, help="explicit C48 coordinate NetCDF")
    parser.add_argument("--population", type=Path, help="explicit C48 population NetCDF")
    parser.add_argument("--population-variable", help="NetCDF population count variable")
    parser.add_argument("--jet-price", type=float, default=DEFAULT_JET_PRICE)
    parser.add_argument("--saf-contrail-reduction", type=float, default=DEFAULT_CONTRAIL_REDUCTION)
    parser.add_argument("--gc-reference-nox-kg", type=float, default=GC_REFERENCE_KG)
    parser.add_argument("--allow-partial", action="store_true", help="return success if unavailable outputs are expected")
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f"Data directory does not exist: {args.data}")
    if not np.isfinite(args.jet_price) or args.jet_price <= 0:
        parser.error("--jet-price must be positive and finite")
    if not np.isfinite(args.gc_reference_nox_kg) or args.gc_reference_nox_kg <= 0:
        parser.error("--gc-reference-nox-kg must be positive and finite")
    if not 0 <= args.saf_contrail_reduction <= 1:
        parser.error("--saf-contrail-reduction must be between 0 and 1")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        print(f"QAEI input or output error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
