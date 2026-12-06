# QAEI Legacy Airline

Cruise-only assessment of the Heathrow–Boston route over 730 annual flights. The advanced run uses Poll–Schumann for cruise fuel burn and GAIA-style interpolation for nvPM. Both runs use BFFM2 for NOₓ.

## Run

Use Python 3.12. Extract the full QAEI data archive into a folder called `course_data` next to `main.py`. From the code folder, run:

```sh
python -m pip install -r requirements.txt
python main.py course_data
```

In Spyder, open `main.py` and enter the data folder path in **Run configuration → Command line options**. Quote paths containing spaces. Cartopy may download coastline data on the first run.

## Required data

```text
course_data/
  Emissions/ATLANTIC.nc
  GC_Output/atlantic_data_v2.npz
  GC_Output/base_data_v2.npz
  GC_Output/c48_grid.nc4
  GC_Output/Population_2015_c48.nc
  QAEI_Contrails/ATLANTIC_01.npz to ATLANTIC_12.npz
```

## Results

- `Results_Basic/` and `Results_Advanced/` contain `numerical.dat`, the fuel grid, and the fuel, ozone and PM₂.₅ maps for the BAU and SAF comparison. SAF ozone and PM₂.₅ maps are in the `SAF/` subfolders.
- `Results_Advanced/emissions_sensitivity.csv` gives the sensitivity results. For the SAF case with unchanged contrail forcing, run `python main.py course_data --saf-contrail-reduction 0 --output Results_No_Contrail_Change`.
