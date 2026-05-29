# pyggms

`pyggms` is a Python package for gravity-geologic modeling of seafloor
topography. It implements two workflows described in the accompanying paper:

- `ggmModel`: the conventional Gravity-Geologic Method (GGM), which predicts
  bathymetry from free-air gravity anomalies and sparse shipborne measurements.
- `eggmModel`: an Enhanced Gravity-Geologic Method (EGGM), which adds a local
  terrain-correction term to account for nonlinear effects from surrounding
  topography.

The package is intended for marine geophysics and interface inversion studies
where a relatively stable density contrast can be assumed.

## Example result

The figure below shows the lightweight quick-test included in this repository.
It uses low-resolution inputs derived from the western Pacific demo matrices:
a free-air gravity anomaly grid, shipborne control observations, and the
bathymetry predicted by `ggmModel`.

<p align="center">
  <img src="./docs/assets/quick_test_result.png" alt="pyggms quick-test result from low-resolution demo data" width="100%">
</p>

Quick-test summary:

| Item | Value |
| --- | ---: |
| Input grid size | 45 x 45 |
| Shipborne control cells | 1816 |
| Predicted bathymetry range | -5800.37 to -1295.52 m |
| Control-point RMSE | 10.25 m |

The figure file is stored at
[`docs/assets/quick_test_result.png`](./docs/assets/quick_test_result.png).

## Repository contents

- `pyggms/`: importable Python package.
- `examples/quick_test.py`: quick smoke test using low-resolution demo data.
- `examples/data/`: low-resolution inputs derived from the included data matrices.
- `demo.py`: larger example using the included western Pacific data matrices.
- `docs/usage.md`: additional usage notes and API overview.
- `faa_matrix_22_19_157_160.txt`: free-air gravity anomaly grid used by `demo.py`.
- `ship_matrix_22_19_157_160.txt`: sparse shipborne bathymetry grid used by `demo.py`.

## Installation

Install the released package from PyPI:

```bash
python -m pip install pyggms
```

For development from this repository:

```bash
git clone https://github.com/WChao1988/pyggm_projects.git
cd pyggm_projects
python -m pip install -e .
```

Core dependencies are `numpy`, `pandas`, `scipy`, and `numba`.

## Quick test

Run the lightweight test/example from the repository root:

```bash
python examples/quick_test.py
```

Expected output includes:

```text
pyggms quick test passed
```

The first run may take several seconds because `numba` compiles numerical
kernels when they are first called.

The quick-test input files are derived from the larger demo matrices. To
regenerate them, run:

```bash
python examples/prepare_lowres_inputs.py
```

To regenerate the README figure, run:

```bash
python examples/make_quick_test_figure.py
```

Regenerating the figure requires `matplotlib`; running the quick test itself
only uses the package dependencies.

## Larger data example

The repository also includes a larger example using the provided text matrices:

```bash
python demo.py
```

This example works on a 720 x 720 grid and can take minutes on a normal laptop.
It is meant as a data demonstration, not as the quick repository test.

## Basic usage

```python
import numpy as np
from pyggms import ggmModel, eggmModel

faa_matrix = np.loadtxt("faa_matrix_22_19_157_160.txt")
ship_grid = np.loadtxt("ship_matrix_22_19_157_160.txt")

model = ggmModel(
    delta_rho=1.63,
    lat_up=22,
    lat_down=19,
    lon_left=157,
    lon_right=160,
    radius=0.5,
    sigma=0.0001,
)

reference_depth = ship_grid.min()
model.fit(faa_matrix, ship_grid, reference_depth)
predicted_bathymetry = model.prediction_matrix()

enhanced = eggmModel(
    delta_rho1=1.63,
    delta_rho2=0.83,
    lat_up=22,
    lat_down=19,
    lon_left=157,
    lon_right=160,
    radius=0.5,
    sigma=0.5,
)
enhanced.fit(predicted_bathymetry, faa_matrix, ship_grid, reference_depth)
enhanced_bathymetry = enhanced.predict_matrix()
```

Input matrices should have matching grid geometry. In `ship_grid`, use `0` for
locations without shipborne bathymetry observations.

## Documentation

See [docs/usage.md](docs/usage.md) for parameter descriptions, data assumptions,
and notes on running the included examples.

## License

No open-source license file is currently included. Add a license before public
reuse if you want to define third-party usage rights.
