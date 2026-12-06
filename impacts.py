import calendar
from dataclasses import dataclass
from pathlib import Path

from netCDF4 import Dataset
import numpy as np

from emissions import CO2_EI, DAYS, FLIGHTS, JET_SULPHUR_FRACTION, R_EARTH_M, SEATS, cell_area_m2

GC_REFERENCE_KG = 28.1e6
NOX_GWP100 = 34.7
CONTRAIL_ERF_RF = 0.42
AGWP100_CO2 = 8.8e-14
SECONDS_PER_METRIC_YEAR = 365.25 * 86400
SCC_2024_USD = 226.0
VSL_2024_USD = 12.93e6
ADULT_SHARE = 0.65
OZONE_MORTALITY_RATE = 490e-6
PM_MORTALITY_RATE = 0.007
BETA_O3 = np.log(1.14) / 10
BETA_JERRETT = np.log(1.04) / 10
BETA_PM = np.log(1.01)
C48_SHAPE = (6, 48, 48)


def open_netcdf(path):
    try:
        return Dataset(path)
    except OSError:
        if not path.is_file() or str(path).isascii():
            raise
        return Dataset("course_input.nc", memory=path.read_bytes())


@dataclass(frozen=True)
class Atmosphere:
    ozone_mol_mol: np.ndarray
    pm_ug_m3: np.ndarray
    global_ozone_kg: float

    @classmethod
    def compare(cls, treatment_path, base_path):
        keys = {
            "mean_sfc_O3": C48_SHAPE,
            "mean_sfc_PM": C48_SHAPE,
            "mean_global_O3": (72, *C48_SHAPE),
            "cs_area": C48_SHAPE,
        }
        with np.load(treatment_path, allow_pickle=False) as treatment, np.load(
            base_path, allow_pickle=False
        ) as baseline:
            case = {key: checked_array(treatment[key], shape, key) for key, shape in keys.items()}
            base = {key: checked_array(baseline[key], shape, key) for key, shape in keys.items()}
            if not np.allclose(case["cs_area"], base["cs_area"], rtol=1e-6, atol=1):
                raise ValueError("GEOS-Chem treatment and baseline have different cell areas/order")
        return cls(
            case["mean_sfc_O3"] - base["mean_sfc_O3"],
            case["mean_sfc_PM"] - base["mean_sfc_PM"],
            float(np.sum(case["mean_global_O3"] - base["mean_global_O3"])),
        )


def checked_array(values, shape, label):
    out = np.asarray(np.ma.asarray(values, dtype=np.float64).filled(np.nan))
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f"{label} must be finite with shape {shape}, got {out.shape}")
    return out


def netcdf_c48(variable):
    values = np.ma.asarray(variable[:]).squeeze()
    if values.ndim != 3:
        raise ValueError(f"{variable.name} needs three C48 dimensions")
    dimensions = [dim.lower() for dim, n in zip(variable.dimensions, variable.shape) if n != 1]
    face_candidates = [axis for axis, n in enumerate(values.shape) if n == 6]
    if len(face_candidates) != 1:
        raise ValueError(f"Cannot identify a unique six-face dimension in {variable.name}")
    face = face_candidates[0]
    horizontal = [axis for axis in range(3) if axis != face]
    x_names = {"x", "xdim", "x_b", "x_edge", "x_edges", "lon", "longitude"}
    y_names = {"y", "ydim", "y_b", "y_edge", "y_edges", "lat", "latitude"}
    if dimensions[horizontal[0]] in x_names or dimensions[horizontal[1]] in y_names:
        horizontal.reverse()
    return values.transpose(face, *horizontal)


def load_population(path, variable_name, case):
    with open_netcdf(path) as ds:
        if variable_name is None:
            preferred = ("pop", "population_count", "pop_count", "population_2015", "population")
            coordinates = {"lon", "lat", "longitude", "latitude", "area", "cs_area"}
            all_fields = [
                key for key, var in ds.variables.items()
                if sorted(n for n in var.shape if n != 1) == [6, 48, 48]
                and key.lower() not in coordinates
            ]
            by_name = {key.lower(): key for key in all_fields}
            variable_name = next((by_name[name] for name in preferred if name in by_name), None)
            if variable_name is None:
                candidates = [key for key in all_fields if "pop" in key.lower()] or all_fields
                if len(candidates) != 1:
                    raise ValueError(f"Specify --population-variable for {path.name}. Candidates: {candidates}")
                variable_name = candidates[0]
        var = ds.variables[variable_name]
        units = str(getattr(var, "units", "")).lower().replace(" ", "")
        values = netcdf_c48(var).astype(float).filled(0)
    if "km" in units:
        if case is None:
            raise ValueError("The atmospheric treatment file is needed for C48 population density")
        with np.load(case, allow_pickle=False) as archive:
            values *= checked_array(archive["cs_area"], C48_SHAPE, "cs_area") / 1e6
    elif variable_name.lower().endswith("_per_m2") or any(
        token in units for token in ("/m2", "/m^2", "m-2", "m^-2", "m**-2")
    ):
        if case is None:
            raise ValueError("The atmospheric treatment file is needed for C48 population density")
        with np.load(case, allow_pickle=False) as archive:
            values *= checked_array(archive["cs_area"], C48_SHAPE, "cs_area")
    values = checked_array(values, C48_SHAPE, "Population")
    if np.any(values < 0) or not 1e9 < values.sum() < 1e10:
        raise ValueError(f"C48 population counts should total a plausible global population, got {values.sum():.6g}")
    return values


def climate_contrails_tco2e(annual_energy_j):
    earth_area = 4 * np.pi * R_EARTH_M**2
    return annual_energy_j * CONTRAIL_ERF_RF / (AGWP100_CO2 * earth_area * SECONDS_PER_METRIC_YEAR) / 1e3


def load_contrail_year(paths):
    months = []
    distances = []
    for month, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as archive:
            energy = checked_array(archive["ef"].reshape(-1), (calendar.monthrange(2019, month)[1],), "ef")
            distance_km = float(archive["distance_in_km"].item())
            if not np.isfinite(distance_km) or distance_km <= 0:
                raise ValueError(f"Invalid route distance in {path.name}")
            months.append(energy)
            distances.append(distance_km)
    if len(months) != 12 or not np.allclose(distances, distances[0], rtol=0.01):
        raise ValueError("Expected 12 monthly ATLANTIC files with consistent route lengths")
    return np.concatenate(months), float(np.mean(distances))


def integrate_reference_emissions(path: Path):
    with open_netcdf(path) as ds:
        source = ds.variables[next(key for key in ds.variables if key.lower() == "nox")]
        dimensions = tuple(dim.lower() for dim in source.dimensions)
        if dimensions != ("time", "lev", "lat", "lon"):
            raise ValueError(f"{path.name} has unexpected NOx dimensions {dimensions}")
        flux = source[:]
        if flux.shape[0] != 1 or np.ma.getmaskarray(flux).any() or not np.isfinite(flux).all():
            raise ValueError(f"{path.name} needs one finite annual-average rate")
        lat, lon = [ds[name][:] for name in ("lat", "lon")]
        if not np.allclose(np.diff(lat), 1) or not np.allclose(np.diff(lon), 1):
            raise ValueError(f"{path.name} requires increasing 1° coordinates")
    cell_area = cell_area_m2(np.r_[lat - 0.5, lat[-1] + 0.5], np.r_[lon - 0.5, lon[-1] + 0.5])
    return float(np.sum(flux[0] * cell_area) * SECONDS_PER_METRIC_YEAR)


def evaluate(inventory, atmosphere, population, contrails, jet_price, saf_reduction, reference_kg, saf=False):
    nox = inventory.nox_kg * (0.95 if saf else 1.0)
    fuel = inventory.fuel_kg
    co2 = fuel * CO2_EI
    scale = nox / reference_kg
    ask = SEATS * FLIGHTS * inventory.distance_m / 1000
    numbers = {
        "flights": FLIGHTS,
        "distance_km_one_way": inventory.distance_m / 1000,
        "available_seat_km": ask,
        "fuel_kg": fuel,
        "fuel_expense_usd": fuel * jet_price * (2 if saf else 1),
        "co2_kg": co2,
        "nox_kg_as_no2": nox,
        "nvpm_kg": inventory.nvpm_kg * (0.5 if saf else 1.0),
        "nvpm_particles": inventory.nvpm_number * (0.5 if saf else 1.0),
        "so2_kg": fuel * (0 if saf else 0.98 * JET_SULPHUR_FRACTION * 2),
        "sulphate_h2so4_kg": fuel * (0 if saf else 0.02 * JET_SULPHUR_FRACTION * 98 / 32),
        "geos_chem_nox_scale": scale,
        "global_ozone_change_tg": None,
        "surface_ozone_min_pptv": None,
        "surface_ozone_max_pptv": None,
        "surface_pm25_min_ng_m3": None,
        "surface_pm25_max_ng_m3": None,
        "exposure_ozone_ppbv": None,
        "exposure_pm25_ug_m3": None,
        "ozone_mortalities": None,
        "ozone_mortalities_jerrett": None,
        "pm25_mortalities": None,
        "co2_tco2e": co2 / 1000,
        "nox_tco2e": nox * NOX_GWP100 / 1000,
        "contrail_annual_ef_j": None,
        "contrail_mean_ef_j_per_km": None,
        "contrail_tco2e": None,
        "contrail_cooling_percent": None,
        "contrail_warming_percent": None,
        "contrail_zero_percent": None,
    }
    ozone_pptv, pm_ng_m3 = None, None
    if atmosphere is not None:
        numbers["global_ozone_change_tg"] = atmosphere.global_ozone_kg * scale / 1e9
        ozone_pptv = atmosphere.ozone_mol_mol * scale * 1e12
        pm_ng_m3 = atmosphere.pm_ug_m3 * scale * 1e3
        numbers.update(
            surface_ozone_min_pptv=float(ozone_pptv.min()),
            surface_ozone_max_pptv=float(ozone_pptv.max()),
            surface_pm25_min_ng_m3=float(pm_ng_m3.min()),
            surface_pm25_max_ng_m3=float(pm_ng_m3.max()),
        )
        if population is not None:
            ozone_ppb, pm_ug = ozone_pptv / 1e3, pm_ng_m3 / 1e3
            adults = population * ADULT_SHARE
            numbers["exposure_ozone_ppbv"] = float(np.average(ozone_ppb, weights=population))
            numbers["exposure_pm25_ug_m3"] = float(np.average(pm_ug, weights=population))
            numbers["ozone_mortalities"] = float(
                np.sum(adults * OZONE_MORTALITY_RATE * np.expm1(BETA_O3 * ozone_ppb))
            )
            numbers["ozone_mortalities_jerrett"] = float(
                np.sum(adults * OZONE_MORTALITY_RATE * np.expm1(BETA_JERRETT * ozone_ppb))
            )
            numbers["pm25_mortalities"] = float(
                np.sum(adults * PM_MORTALITY_RATE * np.expm1(BETA_PM * pm_ug))
            )
    if contrails is not None:
        ef, distance_km = contrails
        scenario_ef = ef * (1 - saf_reduction if saf else 1.0)
        annual_ef = float(2 * scenario_ef.sum())
        numbers.update(
            contrail_annual_ef_j=annual_ef,
            contrail_mean_ef_j_per_km=float(scenario_ef.mean() / distance_km),
            contrail_tco2e=float(climate_contrails_tco2e(annual_ef)),
            contrail_cooling_percent=float(100 * np.count_nonzero(scenario_ef < 0) / DAYS),
            contrail_warming_percent=float(100 * np.count_nonzero(scenario_ef > 0) / DAYS),
            contrail_zero_percent=float(100 * np.count_nonzero(scenario_ef == 0) / DAYS),
        )
    for cost, metric, price in [
        ("cost_co2_usd", "co2_tco2e", SCC_2024_USD),
        ("cost_nox_usd", "nox_tco2e", SCC_2024_USD),
        ("cost_contrail_usd", "contrail_tco2e", SCC_2024_USD),
        ("cost_ozone_usd", "ozone_mortalities", VSL_2024_USD),
        ("cost_pm25_usd", "pm25_mortalities", VSL_2024_USD),
    ]:
        value = numbers[metric]
        numbers[cost] = None if value is None else value * price
    costs = [numbers[name] for name in ("cost_co2_usd", "cost_nox_usd", "cost_contrail_usd",
                                       "cost_ozone_usd", "cost_pm25_usd")]
    total = None if any(value is None for value in costs) else sum(costs)
    numbers["cost_total_external_usd"] = total
    numbers["cost_total_external_usd_per_ask"] = None if total is None else total / ask
    numbers["cost_co2_plus_nox_usd"] = sum(costs[:2])
    return numbers, ozone_pptv, pm_ng_m3


def compare_saf(bau, saf):
    premium = saf["fuel_expense_usd"] - bau["fuel_expense_usd"]
    known_benefit = bau["cost_co2_plus_nox_usd"] - saf["cost_co2_plus_nox_usd"]
    result = {
        "saf_fuel_premium_usd": premium,
        "saf_avoided_co2_plus_nox_cost_usd": known_benefit,
        "saf_remaining_benefit_to_break_even_usd": premium - known_benefit,
        "saf_avoided_total_external_cost_usd": None,
        "saf_net_benefit_usd": None,
        "saf_break_even_price_multiplier": None,
    }
    if bau["cost_total_external_usd"] is not None:
        avoided = bau["cost_total_external_usd"] - saf["cost_total_external_usd"]
        result.update(
            saf_avoided_total_external_cost_usd=avoided,
            saf_net_benefit_usd=avoided - premium,
            saf_break_even_price_multiplier=1 + avoided / bau["fuel_expense_usd"],
        )
    return result
