import pandas as pd
import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True)
def _matrix_to_array(matrix, lat_up, lat_down, lon_left, lon_right):
    rows, cols = matrix.shape
    r_step = (lat_up - lat_down) / (rows - 1)
    c_step = (lon_right - lon_left) / (cols - 1)
    row_idx, col_idx = np.nonzero(matrix)
    n = len(row_idx)
    output = np.zeros((n, 3), dtype=np.float64)
    for i in prange(n):
        r = row_idx[i]
        c = col_idx[i]
        output[i, 0] = lat_up - r * r_step
        output[i, 1] = lon_left + c * c_step
        output[i, 2] = matrix[r, c]
    return output


def matrix2df(matrix, lat_up, lat_down, lon_left, lon_right):
    arr = _matrix_to_array(matrix, lat_up, lat_down, lon_left, lon_right)
    return pd.DataFrame(arr, columns=['latitude', 'longitude', 'bathymetry'])


@njit(parallel=True, fastmath=True)
def _array_to_matrix(arr, target_size, lat_up, lat_down, lon_left, lon_right):
    output = np.zeros(target_size, dtype=np.float64)
    n, p = target_size
    r_step = (lat_up - lat_down) / (n - 1)
    c_step = (lon_right - lon_left) / (p - 1)
    for idx in prange(arr.shape[0]):
        latitude, longitude, bathymetry = arr[idx, 0], arr[idx, 1], arr[idx, 2]
        row_idx = np.round((lat_up - latitude) / r_step)
        col_idx = np.round((longitude - lon_left) / c_step)
        output[int(row_idx), int(col_idx)] = bathymetry
    return output


def df2matrix(df, target_size, lat_up, lat_down, lon_left, lon_right):
    arr = np.array(df[['latitude', 'longitude', 'bathymetry']])
    return _array_to_matrix(arr, target_size, lat_up, lat_down, lon_left, lon_right)