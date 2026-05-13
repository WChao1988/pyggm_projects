import numpy as np
from .utls.distance import haversine
from .utls.transform import df2matrix, matrix2df
from .utls.mat_interpolator import MatInterpolator
from numba import njit, prange



@njit(parallel=True, fastmath=True)
def _calculate_tc_gravity_(prior_bathymetry_matrix, ship_grid, pad, cd, rd, step_row_m, step_col_m):
    row_indice, col_indice = np.nonzero(ship_grid)
    radius = np.sqrt(cd ** 2 + rd ** 2)
    m, n = prior_bathymetry_matrix.shape
    output = np.zeros_like(ship_grid)
    for idx in prange(len(row_indice)):
        row_idx, col_idx = row_indice[idx], col_indice[idx]
        start_row, end_row = row_idx - pad, row_idx + pad +1
        start_col, end_col = col_idx - pad, col_idx + pad +1
        start_row = 0 if start_row < 0 else start_row
        end_row = m if end_row > m else end_row
        start_col = 0 if start_col < 0 else start_col
        end_col = m if end_col > m else end_col

        window = prior_bathymetry_matrix[start_row:end_row, start_col:end_col]
        average_depth = np.mean(window)
        radiusi = radius[start_row - row_idx + pad:pad + end_row - row_idx, start_col - col_idx + pad:pad + end_col - col_idx]
        cdi = cd[start_row - row_idx + pad:pad + end_row - row_idx, start_col - col_idx + pad:pad + end_col - col_idx]
        rdi = rd[start_row - row_idx + pad:pad + end_row - row_idx, start_col - col_idx + pad:pad + end_col - col_idx]
        refined_term = 1 / np.sqrt(window ** 2 + radiusi ** 2) - 1 / np.sqrt(average_depth ** 2 + radiusi ** 2)
        gravity_tc = rdi * cdi * refined_term
        output[row_idx, col_idx] = np.sum(gravity_tc)
    return output


class eggmModel:
    def __init__(self, delta_rho1, delta_rho2, lat_up, lat_down, lon_left, lon_right, pad=1, radius=0.5, sigma=0.5):
        self.delta_rho1 = delta_rho1
        self.delta_rho2 = delta_rho2
        self.lat_up, self.lat_down = lat_up, lat_down
        self.lon_left, self.lon_right = lon_left, lon_right
        self.pad = pad
        self.radius, self.sigma = radius, sigma
        self.prior_bathymetry_matrix = None
        self.faa_matrix = None
        self.ship_grid = None
        self.reference_depth = None
        self.G = 6.67*1e-3
        # gravity long model
        self.gravity_long_model = None
        self.gravity_model = None

    def __calculate_short_gravity__(self, depth_series):
        return 2 * np.pi * self.G * self.delta_rho1 * (depth_series - self.reference_depth)

    def __calculate_tc_gravity__(self, prior_bathymetry_matrix, ship_grid):
        row, col = prior_bathymetry_matrix.shape
        row_length = haversine(self.lon_left, self.lat_up, self.lon_left, self.lat_down) * 1e3
        col_length = haversine(self.lon_left, (self.lat_up + self.lat_down) / 2,
                               self.lon_right, (self.lat_up + self.lat_down) / 2) * 1e3
        step_row_m, step_col_m = row_length / (row - 1), col_length / (col - 1)
        dist_latitude = np.abs(np.arange(-self.pad, self.pad + 1)) * step_row_m
        dist_longitude = np.abs(np.arange(-self.pad, self.pad + 1)) * step_col_m
        cd, rd = np.meshgrid(dist_longitude, dist_latitude)
        output = _calculate_tc_gravity_(prior_bathymetry_matrix, ship_grid, self.pad, cd, rd, step_row_m, step_col_m)
        return output

    def fit(self, prior_bathymetry_matrix, faa_matrix, ship_grid, reference_depth):
        # initialize the prior bathymetry model dataframe ggm
        self.prior_bathymetry_matrix = prior_bathymetry_matrix
        self.faa_matrix = faa_matrix
        self.ship_grid = ship_grid
        self.reference_depth = reference_depth
        # calculate the faa_df at the ship survey points
        mask = ship_grid !=0
        faa_ship_list = faa_matrix[mask]
        # calculate the faa_short_list at the ship survey points
        faa_short_ship_list = self.__calculate_short_gravity__(self.ship_grid[mask])
        # calculate the faa_ts_list at the ship survey points
        faa_tc_ship_matrix = self.__calculate_tc_gravity__(self.prior_bathymetry_matrix, self.ship_grid) * self.G * self.delta_rho2
        # calculate the faa_long_ship_series
        faa_long_ship_series = faa_ship_list - faa_tc_ship_matrix[mask] - faa_short_ship_list
        faa_long_matrix = np.zeros_like(faa_matrix)
        faa_long_matrix[mask] = faa_long_ship_series
        # format vgg_long_ship_df
        self.gravity_long_model = MatInterpolator(self.radius, self.sigma)
        self.gravity_long_model.fit(faa_long_matrix, self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        self.gravity_model = MatInterpolator()
        self.gravity_model.fit(faa_matrix, self.lat_up, self.lat_down, self.lon_left, self.lon_right)

    def __calculate_ship_depth__(self, short_gravity_series):
        return short_gravity_series / (2 * np.pi * self.G * self.delta_rho1) + self.reference_depth

    def predict(self, target_df):
        # calculate the faa_coordinate_list at the coordinate
        faa_target_df = self.gravity_model.predict_by_nearest(target_df)
        faa_target_matrix = df2matrix(faa_target_df, self.faa_matrix.shape, self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        mask = faa_target_matrix != 0
        faa_target_long_df = self.gravity_long_model.predict_by_gaussian(target_df)
        faa_tc_matrix = self.__calculate_tc_gravity__(self.prior_bathymetry_matrix, faa_target_matrix)
        # calculate the faa_short_coordinate_array
        faa_short_coordinate_array = \
            faa_target_matrix[mask] - np.array(faa_target_long_df['bathymetry']) - faa_tc_matrix[mask]
        # calculate the ship depth
        result = self.__calculate_ship_depth__(faa_short_coordinate_array)
        output = target_df.copy()
        output['bathymetry'] = result
        return output

    def predict_matrix(self):
        faa_df = matrix2df(self.faa_matrix, self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        result_df = self.predict(faa_df)
        return df2matrix(result_df, self.faa_matrix.shape, self.lat_up, self.lat_down, self.lon_left, self.lon_right)

