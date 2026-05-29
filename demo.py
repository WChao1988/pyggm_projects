import numpy as np
from pyggms import ggmModel, eggmModel


def upscale_to_ship_grid(faa_matrix, ship_grid):
    """Upscale the FAA grid to the ship grid using nearest-neighbor repeats."""
    row_scale = ship_grid.shape[0] // faa_matrix.shape[0]
    col_scale = ship_grid.shape[1] // faa_matrix.shape[1]
    if faa_matrix.shape[0] * row_scale != ship_grid.shape[0]:
        raise ValueError("FAA and ship grids have incompatible row counts.")
    if faa_matrix.shape[1] * col_scale != ship_grid.shape[1]:
        raise ValueError("FAA and ship grids have incompatible column counts.")
    return np.repeat(np.repeat(faa_matrix, row_scale, axis=0), col_scale, axis=1)


if __name__ == "__main__":
    faa_matrix = np.loadtxt('faa_matrix_22_19_157_160.txt')
    ship_grid = np.loadtxt('ship_matrix_22_19_157_160.txt')
    faa_matrix = upscale_to_ship_grid(faa_matrix, ship_grid)

    gm = ggmModel(1.63, lat_up=22, lat_down=19, lon_left=157, lon_right=160, radius=0.5, sigma=0.0001)
    reference_depth = ship_grid.min()
    gm.fit(faa_matrix, ship_grid, reference_depth)
    ggm_matrix = gm.prediction_matrix()
    print(f"GGM prediction complete: shape={ggm_matrix.shape}, min={ggm_matrix.min():.3f}, max={ggm_matrix.max():.3f}")

    # egm = eggmModel(1.63, 0.83, lat_up=22, lat_down=19, lon_left=157, lon_right=160, radius=0.5, sigma=0.5)
    # egm.fit(ggm_matrix, faa_matrix, ship_grid, reference_depth)
    # eggm_matrix = egm.predict_matrix()
