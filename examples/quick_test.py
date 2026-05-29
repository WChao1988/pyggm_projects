"""Quick test using low-resolution inputs derived from the demo data.

Run from the repository root with:

    python examples/quick_test.py
"""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pyggms import ggmModel


DATA_DIR = Path(__file__).resolve().parent / "data"
FAA_PATH = DATA_DIR / "faa_lowres_45x45.txt"
SHIP_PATH = DATA_DIR / "ship_lowres_45x45.txt"

BOUNDS = {
    "lat_up": 22.0,
    "lat_down": 19.0,
    "lon_left": 157.0,
    "lon_right": 160.0,
}


def load_lowres_inputs():
    faa_matrix = np.loadtxt(FAA_PATH)
    ship_grid = np.loadtxt(SHIP_PATH)
    return faa_matrix, ship_grid


def run_ggm(faa_matrix, ship_grid):
    observed = ship_grid != 0
    if not np.any(observed):
        raise ValueError("The low-resolution ship grid has no control points.")

    model = ggmModel(
        delta_rho=1.63,
        radius=0.5,
        sigma=0.0001,
        **BOUNDS,
    )
    model.fit(faa_matrix, ship_grid, reference_depth=float(ship_grid[observed].min()))
    return model.prediction_matrix()


def summarize(predicted, ship_grid):
    observed = ship_grid != 0
    residual = predicted[observed] - ship_grid[observed]
    rmse = float(np.sqrt(np.mean(residual**2)))
    return {
        "control_points": int(observed.sum()),
        "predicted_min": float(predicted.min()),
        "predicted_max": float(predicted.max()),
        "control_rmse": rmse,
    }


def main():
    faa_matrix, ship_grid = load_lowres_inputs()
    predicted = run_ggm(faa_matrix, ship_grid)
    stats = summarize(predicted, ship_grid)

    assert faa_matrix.shape == (45, 45)
    assert ship_grid.shape == faa_matrix.shape
    assert predicted.shape == faa_matrix.shape
    assert np.isfinite(predicted).all()
    assert stats["control_points"] > 0
    assert stats["predicted_min"] < stats["predicted_max"] < 0
    assert stats["control_rmse"] < 250

    print("pyggms quick test passed")
    print(f"input shape: {faa_matrix.shape}")
    print(f"shipborne control points: {stats['control_points']}")
    print(
        "predicted bathymetry range: "
        f"{stats['predicted_min']:.2f} to {stats['predicted_max']:.2f} m"
    )
    print(f"control-point RMSE: {stats['control_rmse']:.2f} m")


if __name__ == "__main__":
    main()
