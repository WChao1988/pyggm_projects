import numpy as np
from pyggms import ggmModel, eggmModel
from cv2 import resize


if __name__ == "__main__":
    faa_matrix = np.loadtxt('faa_matrix_22_19_157_160.txt')
    faa_matrix = resize(faa_matrix, (720, 720))
    target_size = faa_matrix.shape
    ship_grid = np.loadtxt('ship_matrix_22_19_157_160.txt')
    gm = ggmModel(1.63, lat_up=22, lat_down=19, lon_left=157, lon_right=160, radius=0.5, sigma=0.0001)
    reference_depth = ship_grid.min()
    gm.fit(faa_matrix, ship_grid, reference_depth)
    ggm_matrix = gm.prediction_matrix()

    # egm = eggmModel(1.63, 0.83, lat_up=22, lat_down=19, lon_left=157, lon_right=160, radius=0.5, sigma=0.5)
    # egm.fit(ggm_matrix, faa_matrix, ship_grid, reference_depth)
    # eggm_matrix = egm.predict_matrix()
