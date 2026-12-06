from dataclasses import dataclass, replace
from math import exp, sqrt

import numpy as np

R_EARTH_M = 6_371_000.0
G = 9.80665
R_AIR = 287.05
GAMMA = 1.4
DAYS = 365
FLIGHTS = 2 * DAYS
SEATS = 206
MTOW_KG = 97_000
MAX_FUEL_KG = 26_300
PASSENGER_MASS_KG = 100
EMPTY_MASS_KG = MTOW_KG - MAX_FUEL_KG - SEATS * PASSENGER_MASS_KG
LHR = (51 + 28 / 60 + 39 / 3600, -(27 / 60 + 41 / 3600))
BOS = (42 + 21 / 60 + 47 / 3600, -(71 + 23 / 3600))
Q_FUEL = 43.2e6
CO2_EI = 3.16
JET_SULPHUR_FRACTION = 600e-6

LTO_FLOW = np.array([0.099, 0.279, 0.839, 1.023])
LTO_NOX_G_KG = np.array([5.74, 10.79, 22.01, 28.88])
LTO_NVPM_MG_KG = np.array([2.7, 0.4, 31.4, 37.7])
LTO_NVPM_N_KG = np.array([3.25e14, 4.07e13, 4.01e14, 3.12e14])
LTO_NVPM_LOSS_CORRECTED_MG_KG = np.array([6.0249, 0.86655, 38.71286, 44.89307])
LTO_NVPM_LOSS_CORRECTED_N_KG = np.array([4.50670e14, 4.30199e14, 1.38041e15, 8.71554e14])
LTO_INSTALLATION = np.array([1.100, 1.020, 1.013, 1.010])


@dataclass(frozen=True)
class Cruise:
    mach: float = 0.78
    altitude_m: int = 10_700
    load_factor: float = 0.80
    reserve_kg: float = 0.0
    humidity: float = 0.0
    segment_m: float = 2_000.0
    eta_multiplier: float = 1.0
    nvpm_loss_corrected: bool = False


@dataclass(frozen=True)
class Inventory:
    distance_m: float
    duration_s: float
    start_mass_kg: float
    end_mass_kg: float
    altitude_m: int
    longitude: np.ndarray
    latitude: np.ndarray
    west_fuel_kg: np.ndarray
    east_fuel_kg: np.ndarray
    nox_kg: float
    nvpm_kg: float
    nvpm_number: float

    @property
    def fuel_kg(self):
        return float(DAYS * (self.west_fuel_kg.sum() + self.east_fuel_kg.sum()))

    def fuel_grid(self):
        lat_idx = np.minimum(np.floor(self.latitude + 90).astype(int), 179)
        lon_idx = np.floor((self.longitude + 180) % 360).astype(int)
        grid = np.zeros((180, 360))
        np.add.at(grid, (lat_idx, lon_idx), DAYS * (self.west_fuel_kg + self.east_fuel_kg))
        return grid


def spherical_track(segment_m):
    lat, lon = np.radians(np.array([LHR, BOS])).T
    endpoints = np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )
    origin, destination = endpoints
    angle = np.arctan2(np.linalg.norm(np.cross(origin, destination)), origin @ destination)
    distance_m = R_EARTH_M * angle
    n = int(np.ceil(distance_m / segment_m))
    fraction = (np.arange(n) + 0.5) / n
    points = (
        np.sin((1 - fraction) * angle)[:, None] * origin
        + np.sin(fraction * angle)[:, None] * destination
    ) / np.sin(angle)
    lon = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    lat = np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    return float(distance_m), lon, lat


def cell_area_m2(lat_edges_deg, lon_edges_deg):
    area = np.diff(np.sin(np.radians(lat_edges_deg)))[:, None]
    return R_EARTH_M**2 * area * np.diff(np.radians(lon_edges_deg))[None, :]


def isa(altitude_m):
    z = min(altitude_m, 11_000)
    t = 288.15 - 0.0065 * z
    p = 101325 * (t / 288.15) ** (G / (R_AIR * 0.0065))
    p *= exp(-G * (altitude_m - z) / (R_AIR * t))
    return p, t


def cruise_drag_and_efficiency(pressure, temperature, mach):
    area, aspect, sweep_cos = 122.4, 10.16317729, 0.906307767
    tas = mach * sqrt(GAMMA * R_AIR * temperature)
    q_area = 0.5 * GAMMA * pressure * mach**2 * area
    viscosity = 1.458e-6 * temperature**1.5 / (temperature + 110.4)
    reynolds = pressure / (R_AIR * temperature) * tas * sqrt(area) / viscosity
    drag_zero = 8.080988052 * 0.0269 * reynolds**(-0.14)
    non_vortex = 0.8 * (1 - 0.53 * sweep_cos) * drag_zero
    oswald = 1.075 / (1.03 + 0.025084952 + non_vortex * np.pi * aspect)
    design_mach, design_thrust = 0.7527, 0.032774858
    optimal_thrust = (
        design_thrust * (1 + 0.55 * mach) / (1 + 0.55 * design_mach)
        * (design_mach / mach)**2
    )
    peak_efficiency = 0.379556514 * mach**0.38526913

    def performance(mass_kg):
        lift = mass_kg * G / q_area
        critical_mach = 0.776932809 - 0.10 * lift / sweep_cos**2
        swept_mach = mach * sweep_cos / critical_mach
        wave_strength = max(0.0, swept_mach - 0.873049689)
        wave_drag = 0.077052255 * sweep_cos**3 * wave_strength**2
        excess_mach = max(0.0, swept_mach - 0.973612104)
        wave_drag += 70 * excess_mach**4
        drag_coeff = drag_zero + lift**2 / (np.pi * oswald * aspect) + wave_drag
        thrust_ratio = drag_coeff / optimal_thrust
        if thrust_ratio < 0.3:
            raise ValueError("Poll–Schumann cruise calculation is outside the supported thrust range")
        efficiency = peak_efficiency * max(0.5, 1 - 0.43 * (thrust_ratio - 1)**2)
        return drag_coeff * q_area, efficiency

    return performance


def turbine_temperature_ratio(mach, temperature, thrust_fraction):
    t2 = temperature * (1 + 0.2 * mach**2)
    p3_over_p2 = 1 + (38.1 - 1) * thrust_fraction
    t3 = t2 * p3_over_p2 ** ((GAMMA - 1) / (GAMMA * 0.9))
    air_fuel = 1 / (0.0121 * thrust_fraction + 0.008)
    if mach > 0:
        air_fuel *= t2 / 288.15
    return (air_fuel * 1004 * t3 + Q_FUEL) / (1250 * (1 + air_fuel) * t2)


def emissions_indices(aircraft_flow, p, t, cruise, advanced):
    theta, delta = t / 288.15, p / 101325
    eq_flow = aircraft_flow / 2 * theta**3.8 / delta * exp(0.2 * cruise.mach**2)
    reference_flow = LTO_FLOW * LTO_INSTALLATION
    nox_sl = np.exp(np.interp(np.log(eq_flow), np.log(reference_flow), np.log(LTO_NOX_G_KG)))
    humidity_factor = exp(-19 * (cruise.humidity - 0.0063))
    nox = nox_sl * sqrt(delta**1.02 / theta**3.3) * humidity_factor * 1e-3

    nvpm_mass_lto = LTO_NVPM_LOSS_CORRECTED_MG_KG if cruise.nvpm_loss_corrected else LTO_NVPM_MG_KG
    nvpm_num_lto = LTO_NVPM_LOSS_CORRECTED_N_KG if cruise.nvpm_loss_corrected else LTO_NVPM_N_KG
    if advanced:
        x_ref = turbine_temperature_ratio(0, 290.21, LTO_FLOW / LTO_FLOW[-1])
        x = turbine_temperature_ratio(cruise.mach, t, np.clip(eq_flow / LTO_FLOW[-1], 0.03, 1))
        nvpm_m = np.interp(x, x_ref, nvpm_mass_lto)
        nvpm_n = np.interp(x, x_ref, nvpm_num_lto)
    else:
        nvpm_m = np.exp(np.interp(np.log(eq_flow), np.log(reference_flow), np.log(nvpm_mass_lto)))
        nvpm_n = np.exp(np.interp(np.log(eq_flow), np.log(reference_flow), np.log(nvpm_num_lto)))
    return nox, nvpm_m * 1e-6, nvpm_n


def inventory(cruise=Cruise(), advanced=False, poll_only=False):
    distance, lon, lat = spherical_track(cruise.segment_m)
    p, t = isa(cruise.altitude_m)
    speed = cruise.mach * sqrt(GAMMA * R_AIR * t)
    duration = distance / speed
    dt = duration / lon.size
    ds = distance / lon.size
    arrival = EMPTY_MASS_KG + SEATS * cruise.load_factor * PASSENGER_MASS_KG + cruise.reserve_kg
    if advanced:
        performance = cruise_drag_and_efficiency(p, t, cruise.mach)
        fuel = np.empty(lon.size)
        mass = arrival
        for idx in range(fuel.size - 1, -1, -1):
            drag, eta = performance(mass)
            trial_fuel = drag * ds / (eta * Q_FUEL * cruise.eta_multiplier)
            drag, eta = performance(mass + trial_fuel / 2)
            fuel[idx] = drag * ds / (eta * Q_FUEL * cruise.eta_multiplier)
            mass += fuel[idx]
        flow = fuel / dt
    else:
        exponent = G * distance / (20 * 0.30 * Q_FUEL)
        burn = arrival * np.expm1(exponent)
        fuel = np.full(lon.size, burn / lon.size)
        flow = burn / duration
    if arrival + fuel.sum() > MTOW_KG or fuel.sum() + cruise.reserve_kg > MAX_FUEL_KG:
        raise ValueError("Cruise mass or fuel exceeds the Tutorial 1 aircraft limit")
    nox, particles_mass, particles_number = emissions_indices(
        flow, p, t, cruise, advanced and not poll_only
    )
    return Inventory(
        distance, duration, float(arrival + fuel.sum()), arrival, cruise.altitude_m,
        lon, lat, fuel, fuel[::-1],
        float(FLIGHTS * (fuel @ np.broadcast_to(nox, fuel.shape))),
        float(FLIGHTS * (fuel @ np.broadcast_to(particles_mass, fuel.shape))),
        float(FLIGHTS * (fuel @ np.broadcast_to(particles_number, fuel.shape))),
    )


def sensitivity():
    c = Cruise()
    cases = {
        "Central": c,
        "Load 70%": replace(c, load_factor=0.70),
        "Load 90%": replace(c, load_factor=0.90),
        "Lower cruise 10.1 km": replace(c, altitude_m=10_100),
        "Higher cruise 11.3 km": replace(c, altitude_m=11_300),
        "Mach 0.76": replace(c, mach=0.76),
        "Mach 0.80": replace(c, mach=0.80),
        "Efficiency -5%": replace(c, eta_multiplier=0.95),
        "Efficiency +5%": replace(c, eta_multiplier=1.05),
        "2 t retained fuel": replace(c, reserve_kg=2_000),
        "Specific humidity 0.0003 kg/kg": replace(c, humidity=0.0003),
        "EDB nvPM corrected for sampling losses": replace(c, nvpm_loss_corrected=True),
    }
    return {name: inventory(settings, advanced=True) for name, settings in cases.items()}
