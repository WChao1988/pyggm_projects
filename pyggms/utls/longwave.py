import numpy as np
import pandas as pd
from scipy.fftpack import fft2, ifft2
from pyggms.utls.mat_interpolator import MatInterpolator
from pyggms.utls.transform import df2matrix
from pyggms.utls.distance import longrc


class LongWave:
    def __init__(self, origin_matrix, lat_up, lat_down, lon_left, lon_right, radius=1, sigma=1):
        self.origin_matrix = origin_matrix
        self.lat_up, self.lat_down, self.lon_left, self.lon_right = lat_up, lat_down, lon_left, lon_right
        self.radius = radius
        self.sigma = sigma
        self.long_model = None
        self.__delay_init__()

    def __delay_init__(self):
        self.long_model = MatInterpolator(self.radius, self.sigma)
        self.long_model.fit(self.origin_matrix, self.lat_up, self.lat_down, self.lon_left, self.lon_right)

    def long_wave_df(self, target_df):
        return self.long_model.predict_by_inverse_distance(target_df)

    def long_wave_matrix(self):
        rows, cols = self.origin_matrix.shape
        lats = np.linspace(self.lat_up, self.lat_down, rows)
        lons = np.linspace(self.lon_left, self.lon_right, cols)
        llats, llons = np.meshgrid(lats, lons)
        full_df = pd.DataFrame({'latitude': llats.flatten(), 'longitude': llons.flatten()})
        output_df = self.long_model.predict_by_inverse_distance(full_df)
        return df2matrix(output_df, (rows, cols), self.lat_up, self.lat_down, self.lon_left, self.lon_right)

    def short_wave_df(self, target_df):
        long_df = self.long_model.predict_by_inverse_distance(target_df)
        result_df = target_df.copy()
        result_df['bathymetry'] = target_df['bathymetry'] - long_df['bathymetry']
        return result_df

    def __frequency__(self):
        nrow, ncol = self.origin_matrix.shape
        longrkm, longckm = longrc((self.lat_up + self.lat_down) / 2,
                                  (self.lon_left + self.lon_right) / 2,
                                  self.lat_up - self.lat_down)
        frequency = np.zeros((nrow, ncol))
        for i in range(nrow):
            for j in range(ncol):
                ii = i if i <= nrow / 2 else i - nrow
                jj = j if j <= ncol / 2 else j - ncol
                frequency[i, j] = np.sqrt((ii / longrkm) ** 2 + (jj / longckm) ** 2)
        return frequency

    def filter_w1(self):
        return 1 - np.exp(-2 * (np.pi * self.__frequency__() * 30) ** 2)

    def long_wave_sas_matrix(self):
        return ifft2(fft2(self.origin_matrix) * (1 - self.filter_w1())).real