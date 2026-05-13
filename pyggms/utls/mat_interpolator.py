import numpy as np
import pandas as pd
from numba import njit, prange


@njit(parallel=True, fastmath=True)
def parallel_nearest_interpolation(matrix, arr, lat_up, lat_down, lon_left, lon_right):
    rows, cols = matrix.shape
    r_step = (lat_up - lat_down) / (rows - 1)
    c_step = (lon_right - lon_left) / (cols - 1)
    output = np.zeros((arr.shape[0], 3), dtype=np.float64)
    for idx in prange(arr.shape[0]):
        latitude, longitude = arr[idx, 0], arr[idx, 1]
        row_idx = np.round((lat_up - latitude) / r_step)
        col_idx = np.round((longitude - lon_left) / c_step)
        output[idx, 2] = matrix[int(row_idx), int(col_idx)]
        output[idx, 0] = latitude
        output[idx, 1] = longitude
    return output


@njit(parallel=True, fastmath=True)
def parallel_interpolation(matrix, arr, kernel, lat_up, lat_down, lon_left, lon_right):
    rows, cols = matrix.shape
    r_step = (lat_up - lat_down) / (rows - 1)
    c_step = (lon_right - lon_left) / (cols - 1)
    k_size = kernel.shape[0]
    pad = k_size // 2
    padded = np.zeros((rows + 2 * pad, cols + 2 * pad), dtype=matrix.dtype)
    padded[pad:-pad, pad:-pad] = matrix
    output = np.zeros((arr.shape[0], 3), dtype=np.float64)
    output[:, :2] = arr
    for idx in prange(arr.shape[0]):
        latitude, longitude = arr[idx, 0], arr[idx, 1]
        row_idx = np.round((lat_up - latitude) / r_step)
        col_idx = np.round((longitude - lon_left) / c_step)
        window = padded[int(row_idx):int(row_idx) + k_size, int(col_idx):int(col_idx) + k_size]
        kernel_window = kernel.copy()
        mask = window != 0
        valid_mask = mask & (kernel_window != 0)
        if np.any(valid_mask):
            valid_weights = kernel_window * valid_mask
            weight_sum = valid_weights.sum()
            if weight_sum != 0:
                normalized = valid_weights / weight_sum
                output[idx, 2] = (window * normalized).sum()
    return output


class MatInterpolator:
    def __init__(self, radius=0.5, sigma=0.5):
        self.radius, self.sigma = radius, sigma
        self.origin_matrix = None
        self.lat_up = self.lat_down = self.lon_left = self.lon_right = None

    def fit(self, orgin_matrix, lat_up, lat_down, lon_left, lon_right):
        self.origin_matrix = orgin_matrix
        self.lat_up, self.lat_down, self.lon_left, self.lon_right = lat_up, lat_down, lon_left, lon_right

    def predict_by_nearest(self, target_df):
        arr = np.array(target_df[['latitude', 'longitude']])
        output = parallel_nearest_interpolation(self.origin_matrix, arr,
                                                self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        return pd.DataFrame(output, columns=['latitude', 'longitude', 'bathymetry'])

    def predict_by_inverse_distance(self, target_df):
        rows, cols = self.origin_matrix.shape
        r_step = (self.lat_up - self.lat_down) / (rows - 1)
        c_step = (self.lon_right - self.lon_left) / (cols - 1)
        pad = self.radius // min(r_step, c_step)
        indicator = np.ones((2 * int(pad) + 1, 2 * int(pad) + 1))
        row_index, col_index = np.nonzero(indicator)
        row_distance = abs(row_index - pad) * r_step
        col_distance = abs(col_index - pad) * c_step
        weight = np.sqrt(row_distance ** 2 + col_distance ** 2)
        kernel = 1 / (weight.reshape(indicator.shape) + self.sigma)
        kernel[weight.reshape(indicator.shape) > self.radius] = 0
        arr = np.array(target_df[['latitude', 'longitude']])
        output = parallel_interpolation(self.origin_matrix, arr, kernel,
                                        self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        return pd.DataFrame(output, columns=['latitude', 'longitude', 'bathymetry'])

    def predict_by_gaussian(self, target_df):
        rows, cols = self.origin_matrix.shape
        r_step = (self.lat_up - self.lat_down) / (rows - 1)
        c_step = (self.lon_right - self.lon_left) / (cols - 1)
        pad = self.radius // min(r_step, c_step)
        indicator = np.ones((2 * int(pad) + 1, 2 * int(pad) + 1))
        row_index, col_index = np.nonzero(indicator)
        row_distance = abs(row_index - pad) * r_step
        col_distance = abs(col_index - pad) * c_step
        weight = row_distance ** 2 + col_distance ** 2
        kernel = np.exp(-weight.reshape(indicator.shape) / 2 / self.sigma ** 2)
        kernel[weight.reshape(indicator.shape) > self.radius ** 2] = 0
        arr = np.array(target_df[['latitude', 'longitude']])
        output = parallel_interpolation(self.origin_matrix, arr, kernel,
                                        self.lat_up, self.lat_down, self.lon_left, self.lon_right)
        return pd.DataFrame(output, columns=['latitude', 'longitude', 'bathymetry'])