"""Regenerate the README quick-test figure.

This script requires matplotlib and the low-resolution files in examples/data.
Run from the repository root with:

    python examples/make_quick_test_figure.py
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from quick_test import BOUNDS, load_lowres_inputs, run_ggm


FIGURE_PATH = ROOT / "docs" / "assets" / "quick_test_result.png"


def main():
    faa_matrix, ship_grid = load_lowres_inputs()
    predicted = run_ggm(faa_matrix, ship_grid)

    rows, cols = faa_matrix.shape
    latitudes = np.linspace(BOUNDS["lat_up"], BOUNDS["lat_down"], rows)
    longitudes = np.linspace(BOUNDS["lon_left"], BOUNDS["lon_right"], cols)
    longitude_grid, latitude_grid = np.meshgrid(longitudes, latitudes)

    extent = [
        BOUNDS["lon_left"],
        BOUNDS["lon_right"],
        BOUNDS["lat_down"],
        BOUNDS["lat_up"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), constrained_layout=True)

    gravity = axes[0].imshow(faa_matrix, extent=extent, origin="upper", cmap="viridis")
    axes[0].set_title("Low-res FAA anomaly")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    gravity_bar = fig.colorbar(gravity, ax=axes[0], shrink=0.86)
    gravity_bar.set_label("mGal")

    observed = ship_grid != 0
    axes[1].set_facecolor("#f3f4f6")
    controls = axes[1].scatter(
        longitude_grid[observed],
        latitude_grid[observed],
        c=ship_grid[observed],
        cmap="terrain",
        s=10,
        linewidths=0,
    )
    axes[1].set_xlim(BOUNDS["lon_left"], BOUNDS["lon_right"])
    axes[1].set_ylim(BOUNDS["lat_down"], BOUNDS["lat_up"])
    axes[1].set_title("Low-res ship controls")
    axes[1].set_xlabel("Longitude")
    axes[1].set_yticklabels([])
    controls_bar = fig.colorbar(controls, ax=axes[1], shrink=0.86)
    controls_bar.set_label("m")

    bathymetry = axes[2].imshow(predicted, extent=extent, origin="upper", cmap="terrain")
    axes[2].set_title("GGM predicted bathymetry")
    axes[2].set_xlabel("Longitude")
    axes[2].set_yticklabels([])
    bathymetry_bar = fig.colorbar(bathymetry, ax=axes[2], shrink=0.86)
    bathymetry_bar.set_label("m")

    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=180)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
