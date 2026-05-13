import numpy as np
from .utls.mat_interpolator import MatInterpolator
from .utls.longwave import LongWave


class ggmModel:
    def __init__(self, delta_rho, lat_up, lat_down, lon_left, lon_right, radius=2, sigma=0.01):
        self.delta_rho = delta_rho
        self.lat_up, self.lat_down = lat_up, lat_down
        self.lon_left, self.lon_right = lon_left, lon_right
        self.faa_matrix = None
        self.ship_grid = None
        self.reference_depth = None
        self.G = 6.67e-3
        self.radius, self.sigma = radius, sigma
        # gravity long model
        self.gravity_long_model = None
        self.gravity_model = None

    def __calculate_short_gravity__(self, depth_matrix):
        return 2 * np.pi * self.G * self.delta_rho * (depth_matrix - self.reference_depth)

    def fit(self,faa_matrix, ship_grid, reference_depth):
        self.faa_matrix = faa_matrix
        self.ship_grid = ship_grid
        self.reference_depth = reference_depth
        # calculate the faa_df at the ship survey points
        mask = ship_grid !=0
        # calculate the faa_short_df at the ship survey points
        faa_short_ship_series = self.__calculate_short_gravity__(ship_grid[mask])
        # calculate the faa_long_ship_series
        faa_long_ship = np.zeros_like(faa_matrix)
        faa_long_ship[mask] = faa_matrix[mask] - faa_short_ship_series
        self.gravity_long_model = MatInterpolator(radius=self.radius, sigma=self.sigma)
        self.gravity_long_model.fit(faa_long_ship, self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        self.gravity_model = MatInterpolator()
        self.gravity_model.fit(faa_matrix, self.lat_up, self.lat_down, self.lon_left, self.lon_right)

    def __calculate_ship_depth__(self, short_gravity_series):
        return short_gravity_series / (2 * np.pi * self.G * self.delta_rho) + self.reference_depth

    def predict(self, target_df):
        # calculate the faa_coordinate_list at the coordinate
        faa_df_target = self.gravity_model.predict_by_nearest(target_df)
        faa_long_target = self.gravity_long_model.predict_by_inverse_distance(target_df)

        short_gravity_series = faa_df_target['bathymetry'] - faa_long_target['bathymetry']
        result = self.__calculate_ship_depth__(short_gravity_series)
        output = target_df.copy()
        output['bathymetry'] = result
        return output

    def prediction_matrix(self):
        mask = self.ship_grid != 0
        # calculate the faa_short_df at the ship survey points
        faa_short_ship_series = self.__calculate_short_gravity__(self.ship_grid[mask])
        # calculate the faa_long_ship_series
        faa_long_ship = np.zeros_like(self.faa_matrix)
        faa_long_ship[mask] = self.faa_matrix[mask] - faa_short_ship_series
        faa_long_model = LongWave(faa_long_ship, self.lat_up,
                                  self.lat_down, self.lon_left, self.lon_right, self.radius, self.sigma)
        faa_long_matrix = faa_long_model.long_wave_matrix()
        faa_short_matrix = self.faa_matrix - faa_long_matrix
        result = self.__calculate_ship_depth__(faa_short_matrix)
        return result










