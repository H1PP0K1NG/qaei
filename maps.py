import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emissions import cell_area_m2
from impacts import C48_SHAPE, checked_array, netcdf_c48, open_netcdf


def load_grid(path):
    with open_netcdf(path) as ds:
        names = {name.lower(): name for name in ds.variables}
        for lon_name, lat_name in (("lon_b", "lat_b"), ("lon_corner", "lat_corner"),
                                   ("corner_lon", "corner_lat"), ("lon", "lat"),
                                   ("longitude", "latitude")):
            if lon_name in names and lat_name in names:
                lon = netcdf_c48(ds.variables[names[lon_name]])
                lat = netcdf_c48(ds.variables[names[lat_name]])
                if lon.shape in (C48_SHAPE, (6, 49, 49)):
                    return checked_array(lon, lon.shape, "Longitude"), checked_array(lat, lon.shape, "Latitude")
    raise ValueError(f"{path.name} has no supported C48 latitude/longitude pair")


def make_axes(title):
    fig, ax = plt.subplots(figsize=(9.0, 5.0), layout="constrained",
                           subplot_kw={"projection": ccrs.EqualEarth()})
    ax.set_global()
    ax.set_title(title, fontsize=12, loc="left", pad=12)
    ax.gridlines(linewidth=0.35, alpha=0.35, color="#627385")
    ax.coastlines(resolution="110m", linewidth=0.45, color="#354554")
    return fig, ax


def save_map(fig, ax, mesh, label, path):
    fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.045, shrink=0.72,
                 aspect=35, label=label)
    try:
        fig.savefig(path, dpi=210)
    finally:
        plt.close(fig)


def fuel_map(grid, path, method, max_density):
    lat, lon = np.arange(-90, 91), np.arange(-180, 181)
    density = grid / (cell_area_m2(lat, lon) / 1e6)
    fig, ax = make_axes(f"Annual cruise fuel burn | {method}")
    field = np.ma.masked_where(density == 0, density)
    mesh = ax.pcolormesh(lon, lat, field, transform=ccrs.PlateCarree(),
                         cmap="magma_r", vmin=0, vmax=max_density, shading="flat")
    save_map(fig, ax, mesh, "Annual fuel burn [kg km⁻² per grid cell]", path)


def composition_map(grid, field, path, title, label, max_abs):
    lon, lat = grid
    fig, ax = make_axes(title)
    for face in range(6):
        face_lon = np.degrees(np.unwrap(np.unwrap(np.radians(lon[face]), axis=-1), axis=-2))
        mesh = ax.pcolormesh(face_lon, lat[face], field[face], transform=ccrs.PlateCarree(),
                             cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, shading="auto")
    save_map(fig, ax, mesh, label, path)
