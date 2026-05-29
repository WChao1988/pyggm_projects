# pyggms Usage Notes

`pyggms` provides Python implementations of the Gravity-Geologic Method (GGM)
and Enhanced Gravity-Geologic Method (EGGM) for bathymetry or interface
inversion from gravity anomalies.

## Data assumptions

The main inputs are two NumPy-compatible matrices with the same grid geometry:

- `faa_matrix`: gridded free-air gravity anomalies.
- `ship_grid`: shipborne bathymetry values at control points, with `0` used for
  locations that do not have shipborne observations.

The geographic bounds supplied to the model must describe the matrix extent:

- `lat_up`: northern latitude boundary.
- `lat_down`: southern latitude boundary.
- `lon_left`: western longitude boundary.
- `lon_right`: eastern longitude boundary.

Bathymetry values in the examples use negative elevations below sea level. The
reference depth is commonly set to `ship_grid.min()`.

## GGM workflow

```python
from pyggms import ggmModel

model = ggmModel(
    delta_rho=1.63,
    lat_up=22,
    lat_down=19,
    lon_left=157,
    lon_right=160,
    radius=0.5,
    sigma=0.0001,
)

model.fit(faa_matrix, ship_grid, reference_depth=ship_grid.min())
predicted_grid = model.prediction_matrix()
```

The fitted model can also predict selected points supplied as a DataFrame with
`latitude` and `longitude` columns:

```python
predicted_points = model.predict(target_points)
```

## EGGM workflow

EGGM uses a prior bathymetry matrix, commonly produced by GGM, and adds a local
terrain-correction term:

```python
from pyggms import eggmModel

enhanced = eggmModel(
    delta_rho1=1.63,
    delta_rho2=0.83,
    lat_up=22,
    lat_down=19,
    lon_left=157,
    lon_right=160,
    pad=1,
    radius=0.5,
    sigma=0.5,
)

enhanced.fit(
    prior_bathymetry_matrix=predicted_grid,
    faa_matrix=faa_matrix,
    ship_grid=ship_grid,
    reference_depth=ship_grid.min(),
)
enhanced_grid = enhanced.predict_matrix()
```

## Parameters

- `delta_rho`: density contrast used by GGM.
- `delta_rho1`: main density contrast used by EGGM.
- `delta_rho2`: density contrast used for the EGGM terrain correction.
- `radius`: spatial search radius for long-wavelength interpolation.
- `sigma`: smoothing parameter for interpolation weights.
- `pad`: half-window size for the EGGM local prism calculation.

The density contrasts should be selected for the geological setting. The paper
uses iterative parameter exploration against shipborne control data.

## Examples and tests

Use the fast low-resolution smoke test when checking that the repository works:

```bash
python examples/quick_test.py
```

The quick-test reads `examples/data/faa_lowres_45x45.txt` and
`examples/data/ship_lowres_45x45.txt`, which are derived from the full western
Pacific demo matrices. Regenerate those files with:

```bash
python examples/prepare_lowres_inputs.py
```

The README preview figure is generated from the same low-resolution inputs:

```bash
python examples/make_quick_test_figure.py
```

This figure script requires `matplotlib`; the quick test itself does not.

Use the larger included data demonstration only when you want to exercise the
full grid workflow:

```bash
python demo.py
```

The first call to `ggmModel` or `eggmModel` can be slower because `numba`
compiles numerical kernels at runtime.
