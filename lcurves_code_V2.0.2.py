import re
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargleMultiband
from scipy import signal
import warnings
import json
import csv
import os
from matplotlib import pyplot as plt
import matplotlib.cm as cm
warnings.filterwarnings("ignore", category=FutureWarning)
from astropy.time import Time
import itertools
import csv
import sys

# Define OGLE lightcurve paths
##


ogle_V_path = '../../OGLE/ogle_lightcurves/V'
ogle_I_path = '../../OGLE/ogle_lightcurves/I'

# Function to check if OGLE lightcurve files exist
def ogle_files_exist(ogle_id):
    file_V = os.path.join(ogle_V_path, f'{ogle_id}.dat')
    file_I = os.path.join(ogle_I_path, f'{ogle_id}.dat')
    return os.path.exists(file_V) and os.path.exists(file_I)

gaia_path = '../../GAIA/Cgold_epoch_phot'
# Function to check if GAIA lightcurve files exist
def gaia_files_exist(gaia_id):
    file = os.path.join(gaia_path, f'EPOCH_PHOTOMETRY-Gaia DR3 {gaia_id}.csv')
    return os.path.exists(file)

vmc_path = '../../VMC/timeseries_all'
# Function to check if VMC lightcurve files exist
def vmc_files_exist(vmc_id):
    file_J = os.path.join(vmc_path, f'{vmc_id}_J.csv')
    file_K = os.path.join(vmc_path, f'{vmc_id}_K.csv')
    file_Y = os.path.join(vmc_path, f'{vmc_id}_Y.csv')
    return os.path.exists(file_J) and os.path.exists(file_K) and os.path.exists(file_Y)

wise_path = '../../WISE/wise_lcurves'
# Function to check if WISE lightcurve files exist
def wise_files_exist(wise_id):
    file_allwise = os.path.join(wise_path, f'{wise_id}_allwise.ipac')
    file_neowise = os.path.join(wise_path, f'{wise_id}_neowise.ipac')
    return os.path.exists(file_allwise) and os.path.exists(file_neowise)    

def get_gaia_lightcurve(gaia_id):
    home = os.getenv("HOME")
    gaia_lightcurves_path = '../../GAIA/Cgold_epoch_phot/'
    file_path_gaia = os.path.join(gaia_lightcurves_path, f'EPOCH_PHOTOMETRY-Gaia DR3 {gaia_id}.csv')
    if not os.path.exists(file_path_gaia):
        print(f"Error: Gaia light curve file not found for star {gaia_id}")
        return None
    
    return file_path_gaia

def get_ogle_lightcurve_I(ogle_id):
    home = os.getenv("HOME")
    ogle_I_path = '../../OGLE/ogle_lightcurves/I'
    file_path_ogle_I = os.path.join(ogle_I_path, f'{ogle_id}.dat')
    if not os.path.exists(file_path_ogle_I):
        print(f"Error: OGLE I-band light curve file not found for star {ogle_id}")
        return None
    return file_path_ogle_I

def get_ogle_lightcurve_V(ogle_id):
    home = os.getenv("HOME")
    ogle_V_path = '../../OGLE/ogle_lightcurves/V'
    file_path_ogle_V = os.path.join(ogle_V_path, f'{ogle_id}.dat')
    if not os.path.exists(file_path_ogle_V):
        print(f"Error: OGLE V-band light curve file not found for star {ogle_id}")
        return None
    return file_path_ogle_V

def get_vmc_lightcurves_J(gaia_id):
    home = os.getenv("HOME")
    vmc_path = '../../VMC/timeseries_all'
    file_J = os.path.join(vmc_path, f'{gaia_id}_J.csv')
    if not os.path.exists(file_J):
        print(f"Error: VMC J-band light curve file not found for star {gaia_id}")
        return None
    return file_J
def get_vmc_lightcurves_K(gaia_id):
    home = os.getenv("HOME")
    vmc_path = '../../VMC/timeseries_all'
    file_K = os.path.join(vmc_path, f'{gaia_id}_K.csv')
    if not os.path.exists(file_K):
        print(f"Error: VMC K-band light curve file not found for star {gaia_id}")
        return None
    return file_K
def get_vmc_lightcurves_Y(gaia_id):
    home = os.getenv("HOME")
    vmc_path = '../../VMC/timeseries_all'
    file_Y = os.path.join(vmc_path, f'{gaia_id}_Y.csv')
    if not os.path.exists(file_Y):
        print(f"Error: VMC Y-band light curve file not found for star {gaia_id}")
        return None
    return file_Y

def get_wise_lightcurves_allwise(gaia_id):
    home = os.getenv("HOME")
    wise_path = '../../WISE/wise_lcurves'
    file_allwise = os.path.join(wise_path, f'{gaia_id}_allwise.ipac')
    if not os.path.exists(file_allwise):
        print(f"Error: WISE AllWISE light curve file not found for star {gaia_id}")
        return None
    return file_allwise

def get_wise_lightcurves_neowise(gaia_id):
    home = os.getenv("HOME")
    wise_path = '../../WISE/wise_lcurves'
    file_neowise = os.path.join(wise_path, f'{gaia_id}_neowise.ipac')
    if not os.path.exists(file_neowise):
        print(f"Error: WISE NEOWISE light curve file not found for star {gaia_id}")
        return None
    return file_neowise


from astropy.timeseries import LombScargle
import numpy as np
import matplotlib.pyplot as plt

class TimeSeries:
    def __init__(self, time, mag, err, name):
        self.time = time
        self.mag = mag
        self.err = err
        self.name = name
        self.best_period = None
        self.model = None

    def periodogram(self, min_period=10, max_period=700, chosen_period=None):
        """
        Compute the Lomb-Scargle periodogram and find the best period.

        Parameters:
        - min_period: Minimum period to consider (default: 10).
        - max_period: Maximum period to consider (default: 700).
        - chosen_period: Specific period to use for the best fit (default: None).

        Returns:
        - freq: Array of frequencies.
        - power: Array of power values.
        - best_period: The best-fit period (if chosen_period is None).
        """
        # Convert periods to frequencies
        min_freq = 1. / max_period
        max_freq = 1. / min_period

        # Compute the Lomb-Scargle periodogram
        freq, power = LombScargle(self.time, self.mag).autopower(minimum_frequency=min_freq, maximum_frequency=max_freq)

        if chosen_period is None:
            # Find the best period automatically
            best_freq = freq[np.argmax(power)]
            self.best_period = 1 / best_freq
        else:
            # Use the chosen period
            self.best_period = chosen_period
        
        # Generate the model based on the best period
        if self.best_period:
            #phase = np.linspace(0, 1, 100)
            model_time = np.linspace(min(self.time), max(self.time), 1000)
            self.model = LombScargle(self.time, self.mag).model(model_time, 1 / self.best_period)

        return freq, power, self.best_period

    def plot(self, ax=None, c='k'):
        """
        Plot the time series data with error bars and model (if available).

        Parameters:
        - ax: Matplotlib axis object (optional).
        - c: Color of the points (default: 'k').

        Returns:
        - fig, ax: Matplotlib figure and axis objects.
        """
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()
        
        ax.errorbar(self.time, self.mag, self.err, fmt='o', color=c, label='Data')

        # Plot the model if available
        if self.model is not None:
            #phase = np.linspace(0, 1, 100)
            #model_time = phase * self.best_period + min(self.time)
            model_time = np.linspace(min(self.time), max(self.time), 1000)
            ax.plot(model_time, self.model, color='red', label='Model with period {:.3f}'.format(self.best_period))

        ax.set_xlabel('Time')
        ax.set_ylabel('Magnitude')
        ylim = ax.get_ylim()
        if ylim[0] < ylim[1]:
            ax.invert_yaxis()
        ax.legend()
        return fig, ax

    def plot_periodogram(self, min_period=10, max_period=700, chosen_period=None):
        """
        Plot the Lomb-Scargle periodogram.

        Parameters:
        - min_period: Minimum period to consider.
        - max_period: Maximum period to consider.
        - chosen_period: Specific period to use for the best fit (default: None).
        """
        freq, power, best_period = self.periodogram(min_period, max_period, chosen_period)

        fig, ax = plt.subplots()
        ax.plot(1 / freq, power, 'k-')  # Convert frequency to period for the x-axis
        ax.set_xlabel('Period')
        ax.set_ylabel('Power')
        ax.set_title('Lomb-Scargle Periodogram')
        ax.set_xlim(min_period, max_period)

        if chosen_period is None:
            ax.axvline(best_period, color='r', linestyle='--', label=f'Best Period: {best_period:.3f}')
        else:
            ax.axvline(chosen_period, color='b', linestyle='--', label=f'Chosen Period: {chosen_period:.3f}')
        ax.legend()

        plt.show()


import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class GaiaSource:
    def __init__(self, sourceid, base_dir='../../GAIA/Cgold_epoch_phot/'):
        self.sourceid = sourceid
        self.base_dir = base_dir
        self.bands = {}
        self.path_gaia()
        self.read()

    def path_gaia(self):
        self.file_path_gaia = os.path.join(self.base_dir, f'EPOCH_PHOTOMETRY-Gaia DR3 {self.sourceid}.csv')
        if not os.path.exists(self.file_path_gaia):
            print(f"Error: Gaia light curve file not found for star {self.sourceid}")

    def clean_data(self, df, clean=True):
        """
        Clean the data by removing rows where:
        - 'rejected_by_photometry' is True
        - 'variability_flag_g_reject' is True
        - Any required columns contain NaN values

        Parameters:
        - df: Pandas DataFrame to clean.

        Returns:
        - Cleaned DataFrame.
        """
        if clean is True:
            if 'rejected_by_photometry' in df.columns and 'variability_flag_g_reject' in df.columns and 'variability_flag_bp_reject' in df.columns and 'variability_flag_rp_reject' in df.columns:
                df = df[
                    (df['rejected_by_photometry'] == False) &
                    (df['variability_flag_g_reject'] == False) &
                    (df['variability_flag_bp_reject'] == False) &
                    (df['variability_flag_rp_reject'] == False)
                ]
        # Drop rows with NaN values in required columns
        df = df.dropna()
        return df

    def read(self, clean=True):
        F0_G = 2.49769e-9	# Zero-point flux for Gaia G-band
        F0_BP = 4.10926e-9 # Zero-point flux for Gaia BP-band
        F0_RP = 1.23742e-9 # Zero-point flux for Gaia RP-band
        df = pd.read_csv(self.file_path_gaia)
        
        if clean:
            df = self.clean_data(df)
        
        for band in ['G', 'BP', 'RP']:
            b = band.lower()
            if band == 'G':
                time = df[f'{b}_transit_time'] + 2455197.5
                mag = df[f'{b}_transit_mag']

                err_flux = df[f'{b}_transit_flux_error']
                flux = df[f'{b}_transit_flux']
                err_mag = 2.5 * (err_flux/flux) / np.log(10)
                err = abs(err_mag)
                name = 'G'
            elif band == 'BP':
                time = df[f'{b}_obs_time'] + 2455197.5
                mag = df[f'{b}_mag']

                err_flux = df[f'{b}_flux_error']
                flux = df[f'{b}_flux']
                err_mag = 2.5 * (err_flux/flux) / np.log(10)
                err = abs(err_mag)
                name = band
            elif band == 'RP':
                time = df[f'{b}_obs_time'] + 2455197.5
                mag = df[f'{b}_mag']

                err_flux = df[f'{b}_flux_error']
                flux = df[f'{b}_flux']
                err_mag = 2.5 * (err_flux/flux) / np.log(10)
                err = abs(err_mag)
                name = band
            self.bands[band] = TimeSeries(time, mag, err, name=name)


    def plot(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        for band in self.bands:
            fig, ax = self.bands[band].plot(ax, c='k')

class OgleSource:
    home = os.getenv("HOME")
    def __init__(self, sourceid, base_dir='../../OGLE/ogle_lightcurves/'):
        self.sourceid = sourceid
        self.base_dir = base_dir
        self.bands = {}
        self.path_ogle()
        self.read()

    def path_ogle(self):
        self.file_path_ogle_I = os.path.join(self.base_dir, 'I', f'{self.sourceid}.dat')
        self.file_path_ogle_V = os.path.join(self.base_dir, 'V', f'{self.sourceid}.dat')

        if not os.path.exists(self.file_path_ogle_I):
            print(f"Error: OGLE I-band light curve file not found for star {self.sourceid}")
            print(f"Path searched: {self.file_path_ogle_I}")
        if not os.path.exists(self.file_path_ogle_V):
            print(f"Error: OGLE V-band light curve file not found for star {self.sourceid}")
            print(f"Path searched: {self.file_path_ogle_V}")

    def clean_data(self, df, clean=True):
        if clean:
            df = df.dropna()
        return df

    def read(self, clean=True):
        if os.path.exists(self.file_path_ogle_I):
            df_I = pd.read_csv(self.file_path_ogle_I, delim_whitespace=True, header=None, names=['HJD', 'mag', 'err'])
            df_I['HJD'] = df_I['HJD'] + 2450000
            if clean:
                df_I = self.clean_data(df_I)
            self.bands['I'] = TimeSeries(df_I['HJD'], df_I['mag'], df_I['err'], name='I')

        if os.path.exists(self.file_path_ogle_V):
            df_V = pd.read_csv(self.file_path_ogle_V, delim_whitespace=True, header=None, names=['HJD', 'mag', 'err'])
            df_V['HJD'] = df_V['HJD'] + 2450000
            if clean:
                df_V = self.clean_data(df_V)
            self.bands['V'] = TimeSeries(df_V['HJD'], df_V['mag'], df_V['err'], name='V')

    def plot(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        for band in self.bands:
            fig, ax = self.bands[band].plot(ax, c='k')

class VmcSource:
    home = os.getenv("HOME")
    def __init__(self, sourceid, base_dir='../../VMC/timeseries_all/'):
        self.sourceid = sourceid
        self.base_dir = base_dir
        self.bands = {}
        self.path_vmc()
        self.read()

    def path_vmc(self):
        self.file_path_J = os.path.join(self.base_dir, f'{self.sourceid}_J.csv')
        self.file_path_K = os.path.join(self.base_dir, f'{self.sourceid}_K.csv')
        self.file_path_Y = os.path.join(self.base_dir, f'{self.sourceid}_Y.csv')

        if not os.path.exists(self.file_path_J):
            print(f"Error: VMC J-band light curve file not found for star {self.sourceid}")
        if not os.path.exists(self.file_path_K):
            print(f"Error: VMC K-band light curve file not found for star {self.sourceid}")
        if not os.path.exists(self.file_path_Y):
            print(f"Error: VMC Y-band light curve file not found for star {self.sourceid}")

    def clean(self):
        pass

    def read(self):
        if os.path.exists(self.file_path_J):
            df_J = pd.read_csv(self.file_path_J)
            df_J = df_J[['MJD','Mag','Mag_Err']]
            df_J = df_J.apply(pd.to_numeric, errors='coerce')
            df_J['MJD'] = df_J['MJD'] + 2400000.5
            self.bands['J'] = TimeSeries(df_J['MJD'], df_J['Mag'], df_J['Mag_Err'], name='J')

        if os.path.exists(self.file_path_K):
            df_K = pd.read_csv(self.file_path_K)
            df_K = df_K[['MJD','Mag','Mag_Err']]
            df_K = df_K.apply(pd.to_numeric, errors='coerce')
            df_K['MJD'] = df_K['MJD'] + 2400000.5
            self.bands['K'] = TimeSeries(df_K['MJD'], df_K['Mag'], df_K['Mag_Err'], name='K')

        if os.path.exists(self.file_path_Y):
            df_Y = pd.read_csv(self.file_path_Y)
            df_Y = df_Y[['MJD','Mag','Mag_Err']]
            df_Y = df_Y.apply(pd.to_numeric, errors='coerce')
            df_Y['MJD'] = df_Y['MJD'] + 2400000.5
            self.bands['Y'] = TimeSeries(df_Y['MJD'], df_Y['Mag'], df_Y['Mag_Err'], name='Y')

    def plot(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        for band in self.bands:
            fig, ax = self.bands[band].plot(ax, c='k')


# class WiseSource:
#     home = os.getenv("HOME")

#     def __init__(self, sourceid,
#                  base_dir='../../WISE/wise_lcurves/'):
#         self.sourceid = sourceid
#         self.base_dir = base_dir
#         self.bands = {}
#         self.path_wise()
#         self.read()

#     # --------------------------------------------------
#     def path_wise(self):
#         self.file_path_allwise = os.path.join(
#             self.base_dir, f'{self.sourceid}_allwise.ipac'
#         )
#         self.file_path_neowise = os.path.join(
#             self.base_dir, f'{self.sourceid}_neowise.ipac'
#         )

#     # --------------------------------------------------
#     def _read_ipac_manual(self, path):
#         """Manual IPAC reader, VMC-style"""

#         with open(path) as f:
#             lines = f.readlines()

#         # trova header
#         header_idx = None
#         for i, l in enumerate(lines):
#             if l.startswith('|') and 'mjd' in l.lower():
#                 header_idx = i
#                 break

#         if header_idx is None:
#             raise RuntimeError(f"Header not found in {path}")

#         # nomi colonne
#         cols = [c.strip() for c in lines[header_idx].strip().split('|')[1:-1]]

#         # dati iniziano dopo 4 righe dall'header
#         data_start = header_idx + 4

#         data = []
#         for l in lines[data_start:]:
#             if not l.strip() or l.startswith('\\'):
#                 continue
#             row = [x.strip() for x in l.split()]
#             if len(row) != len(cols):
#                 continue
#             data.append(row)

#         df = pd.DataFrame(data, columns=cols)

#         return df

#     # --------------------------------------------------
#     def _extract_band(self, df, band):
#         # allwise data band name
#         mag_allwise = f'{band}mpro_ep'
#         err_allwise = f'{band}sigmpro_ep'
#         mjd_allwise = 'mjd'

#         # if no data for the band, return
#         if mag_allwise not in df.columns or err_allwise not in df.columns:
#             print(f"Band {band} not found in AllWISE data columns.")
#             return
        
#                 # retrieve magnitudes and errors from both surveys
#         magv_allwise = pd.to_numeric(df[mag_allwise], errors='coerce')
#         errv_allwise = pd.to_numeric(df[err_allwise], errors='coerce')
#         mjd_allwise = pd.to_numeric(df[mjd_allwise], errors='coerce')


#         # neowise data band name
#         mag_neowise = f'{band}mpro'
#         err_neowise = f'{band}sigmpro'
#         mjd_neowise = 'mjd'

#         # if no data for the band, return
#         if mag_neowise not in df.columns or err_neowise not in df.columns:
#             print(f"Band {band} not found in NEOWISE data columns.")
#             return

    

#         magv_neowise = pd.to_numeric(df[mag_neowise], errors='coerce')
#         errv_neowise = pd.to_numeric(df[err_neowise], errors='coerce')
#         mjd_neowise = pd.to_numeric(df[mjd_neowise], errors='coerce')

#         magv = pd.concat([magv_allwise, magv_neowise], ignore_index=True)
#         errv = pd.concat([errv_allwise, errv_neowise], ignore_index=True)
#         mjd = pd.concat([mjd_allwise, mjd_neowise], ignore_index=True)

#         mask = np.isfinite(mjd) & np.isfinite(magv) & np.isfinite(errv)
#         if not mask.any():
#             return

#         self.bands[band.upper()] = TimeSeries(
#             mjd[mask] + 2400000.5,
#             magv[mask],
#             errv[mask],
#             name=band.upper()
#         )

#     # --------------------------------------------------
#     def read(self):
#         for path in [self.file_path_allwise, self.file_path_neowise]:
#             if not os.path.exists(path):
#                 continue

#             df = self._read_ipac_manual(path)

#             for band in ['w1', 'w2', 'w3', 'w4']:
#                 if band.upper() in self.bands:
#                     continue
#                 self._extract_band(df, band)

#     # --------------------------------------------------
#     def plot(self, ax=None):
#         if ax is None:
#             fig, ax = plt.subplots()

#         for ts in self.bands.values():
#             ts.plot(ax=ax)

#         ax.invert_yaxis()
#         ax.set_xlabel('JD')
#         ax.set_ylabel('Mag')
#         return ax
    
class WiseSource:
    home = os.getenv("HOME")
    
    def __init__(self, sourceid, base_dir='../../WISE/wise_lcurves/'):
        self.sourceid = sourceid
        self.base_dir = base_dir
        self.bands = {}
        self.path_wise()
        self.read()
    
    # --------------------------------------------------
    def path_wise(self):
        self.file_path_allwise = os.path.join(
            self.base_dir, f'{self.sourceid}_allwise.ipac'
        )
        self.file_path_neowise = os.path.join(
            self.base_dir, f'{self.sourceid}_neowise.ipac'
        )
    
    # --------------------------------------------------
    def _read_ipac_manual(self, path):
        """Manual IPAC reader, VMC-style"""
        with open(path) as f:
            lines = f.readlines()
        
        # trova header
        header_idx = None
        for i, l in enumerate(lines):
            if l.startswith('|') and 'mjd' in l.lower():
                header_idx = i
                break
        
        if header_idx is None:
            raise RuntimeError(f"Header not found in {path}")
        
        # nomi colonne
        cols = [c.strip() for c in lines[header_idx].strip().split('|')[1:-1]]
        
        # dati iniziano dopo 4 righe dall'header
        data_start = header_idx + 4
        data = []
        for l in lines[data_start:]:
            if not l.strip() or l.startswith('\\'):
                continue
            row = [x.strip() for x in l.split()]
            if len(row) != len(cols):
                continue
            data.append(row)
        
        df = pd.DataFrame(data, columns=cols)
        return df
    
    # --------------------------------------------------
    def _extract_band_allwise(self, df, band):
        """Estrae dati dalla survey ALLWISE"""
        mag_col = f'{band}mpro_ep'
        err_col = f'{band}sigmpro_ep'
        mjd_col = 'mjd'
        
        # Controlla se le colonne esistono
        if mag_col not in df.columns or err_col not in df.columns:
            return None, None, None
        
        magv = pd.to_numeric(df[mag_col], errors='coerce')
        errv = pd.to_numeric(df[err_col], errors='coerce')
        mjd = pd.to_numeric(df[mjd_col], errors='coerce')
        
        mask = np.isfinite(mjd) & np.isfinite(magv) & np.isfinite(errv)
        
        if not mask.any():
            return None, None, None
        
        return mjd[mask], magv[mask], errv[mask]
    
    # --------------------------------------------------
    def _extract_band_neowise(self, df, band):
        """Estrae dati dalla survey NEOWISE"""
        mag_col = f'{band}mpro'
        err_col = f'{band}sigmpro'
        mjd_col = 'mjd'
        
        # Controlla se le colonne esistono
        if mag_col not in df.columns or err_col not in df.columns:
            return None, None, None
        
        magv = pd.to_numeric(df[mag_col], errors='coerce')
        errv = pd.to_numeric(df[err_col], errors='coerce')
        mjd = pd.to_numeric(df[mjd_col], errors='coerce')
        
        mask = np.isfinite(mjd) & np.isfinite(magv) & np.isfinite(errv)
        
        if not mask.any():
            return None, None, None
        
        return mjd[mask], magv[mask], errv[mask]
    
    # --------------------------------------------------
    def read(self):
        for band in ['w1', 'w2', 'w3', 'w4']:
            mjd_list = []
            mag_list = []
            err_list = []
            
            # Leggi ALLWISE
            if os.path.exists(self.file_path_allwise):
                df_allwise = self._read_ipac_manual(self.file_path_allwise)
                mjd_aw, mag_aw, err_aw = self._extract_band_allwise(df_allwise, band)
                if mjd_aw is not None:
                    mjd_list.append(mjd_aw)
                    mag_list.append(mag_aw)
                    err_list.append(err_aw)
            
            # Leggi NEOWISE
            if os.path.exists(self.file_path_neowise):
                df_neowise = self._read_ipac_manual(self.file_path_neowise)
                mjd_nw, mag_nw, err_nw = self._extract_band_neowise(df_neowise, band)
                if mjd_nw is not None:
                    mjd_list.append(mjd_nw)
                    mag_list.append(mag_nw)
                    err_list.append(err_nw)
            
            # Merge dei dati se presenti
            if len(mjd_list) > 0:
                mjd_merged = pd.concat(mjd_list, ignore_index=True)
                mag_merged = pd.concat(mag_list, ignore_index=True)
                err_merged = pd.concat(err_list, ignore_index=True)
                
                self.bands[band.upper()] = TimeSeries(
                    mjd_merged + 2400000.5,
                    mag_merged,
                    err_merged,
                    name=band.upper()
                )
    
    # --------------------------------------------------
    def plot(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        for ts in self.bands.values():
            ts.plot(ax=ax)
        ax.invert_yaxis()
        ax.set_xlabel('JD')
        ax.set_ylabel('Mag')
        return ax




class AverageMagnitude:    
    def __init__(self, times, mags, errs, delta_t=10.0):
        # Ensure input arrays are numpy arrays
        self.times = np.array(times)
        self.mags = np.array(mags)
        self.errs = np.array(errs)
        self.delta_t = delta_t
        self.avg_time = None
        self.avg_mag = None
        self.avg_err = None
        
        # check if there are any data points
        if len(self.times) > 0:
            self.compute_average()
        else:
            self.avg_time = np.array([])
            self.avg_mag = np.array([])
            self.avg_err = np.array([])

        self.compute_average()

    def compute_average(self, delta_t=None):
        if delta_t is None:
            delta_t = self.delta_t

        # 1. Sort data by time (crucial for grouping)
        sort_idx = np.argsort(self.times)
        t_sorted = self.times[sort_idx]
        m_sorted = self.mags[sort_idx]
        e_sorted = self.errs[sort_idx]

        unique_times = []
        avg_mags = []
        avg_errs = []

        # Variables to manage the current group
        current_group_idxs = [0]
        start_time_of_group = t_sorted[0]

        for i in range(1, len(t_sorted)):
            # If the point is within delta_t from the START of the group, add it
            if t_sorted[i] - start_time_of_group < delta_t:
                current_group_idxs.append(i)
            else:
                # The point is too far: close the previous group and calculate the average
                t_out, m_out, e_out = self.calculate_weighted_mean(
                    t_sorted[current_group_idxs], 
                    m_sorted[current_group_idxs], 
                    e_sorted[current_group_idxs]
                )
                unique_times.append(t_out)
                avg_mags.append(m_out)
                avg_errs.append(e_out)

                # Start a new group
                current_group_idxs = [i]
                start_time_of_group = t_sorted[i]

        # Process the last remaining group
        if current_group_idxs:
            t_out, m_out, e_out = self.calculate_weighted_mean(
                t_sorted[current_group_idxs], 
                m_sorted[current_group_idxs], 
                e_sorted[current_group_idxs]
            )
            unique_times.append(t_out)
            avg_mags.append(m_out)
            avg_errs.append(e_out)

        self.avg_time = np.array(unique_times)
        self.avg_mag = np.array(avg_mags)
        self.avg_err = np.array(avg_errs)


    def calculate_weighted_mean(self, t, m, e):
        """Calculate the weighted mean (more accurate for scientific data)"""
        if len(t) == 1:
            return t[0], m[0], e[0]
        
        # Avoid division by zero if errors are zero
        weights = 1.0 / (e**2) if np.all(e > 0) else np.ones_like(e)
        
        w_sum = np.sum(weights)
        
        # Weighted mean of the magnitude
        mean_mag = np.sum(m * weights) / w_sum
        
        # Error on the weighted mean (1 / sqrt(sum(weights)))
        mean_err = 1.0 / np.sqrt(w_sum)
        
        # For time, use the simple mean
        mean_time = np.mean(t)
        
        return mean_time, mean_mag, mean_err
            # Usage example:
            # avg_time, avg_mag, avg_err = AverageMagnitude(times, mags, errs, delta_t=1.0)



class Multiband:
    def __init__(self, *datasets, nterms_base=1, nterms_bands=1, min_period=None, max_period=None, average_short_timescales=False, delta_t=1.0):

        self.datasets = datasets
        self.average_short_timescales = average_short_timescales
        self.delta_t = delta_t
        self.construct_data(self.datasets)
        self.nterms_base = nterms_base
        self.nterms_bands = nterms_bands
        self.min_period = min_period
        self.max_period = max_period
        self.P = None
        self.lsm = []
        self.bands = {}
        self.models = {}
        

    
    def get_home_dir(self):
        self.home = os.getenv("HOME")
        return self.home

    
    def construct_data(self, datasets):
        if self.average_short_timescales is True:
            delta_t = self.delta_t
            # Create averaged TimeSeries objects
            averaged_bands = {}
            for d in datasets:
                if hasattr(d, 'time') and hasattr(d, 'mag') and hasattr(d, 'err'):
                    avg_mag_obj = AverageMagnitude(d.time, d.mag, d.err, delta_t=delta_t)
                    # Create new TimeSeries with averaged data
                    averaged_bands[d.name] = TimeSeries(
                        avg_mag_obj.avg_time,
                        avg_mag_obj.avg_mag,
                        avg_mag_obj.avg_err,
                        name=d.name
                    )
            self.bands = averaged_bands
        else:
            # Populate the bands dictionary with original data
            self.bands = {d.name: d for d in datasets if hasattr(d, 'name')}
        
        times = []
        mags = []
        bands = []
        for band_name in self.bands:
            band = self.bands[band_name]
            times.extend(band.time)
            mags.extend(band.mag)
            bands.extend([band_name] * len(band.time))

        return np.array(times), np.array(mags), np.array(bands)



    ## function to run the lombscarglemultiband fitting
    def run_lsm(self, times=None, mags=None, bands=None, n_period_sample=None):
        if times is None or mags is None or bands is None:
            #self.construct_data(self.datasets)
            times, mags, bands = self.construct_data(self.datasets)

        lsm = LombScargleMultiband(times, mags, bands, center_data=False, fit_mean=True, nterms_base=self.nterms_base, nterms_band=self.nterms_bands)

        # Set min_period and max_period if provided, otherwise use defaults
        if self.min_period is not None:
            P_min = self.min_period  # Use provided min_period
        else:
            P_min = np.median(np.diff(times))  # Default to median time difference
            #P_min = 60.  # Default to 30 days

        if self.max_period is not None:
            P_max = self.max_period  # Use provided max_period
        else:
            P_max = times.max() - times.min()  # Default to full observation span

        f_min = 1 / P_max  # Min frequency = 1 / max period
        f_max = 1 / P_min  # Max frequency = 1 / min period

        # Compute power spectrum within the correct frequency range
        if n_period_sample is None:
            freq, power = lsm.autopower(minimum_frequency=f_min, maximum_frequency=f_max)

        else:
            freq = 1. / np.logspace(np.log10(P_min), np.log10(P_max), n_period_sample)
            power = lsm.power(freq)
        #freq = np.arange(f_min, f_max)

        peaks = signal.find_peaks(power)[0]  # find peaks in frequency in the power spectrum

        if len(peaks) == 0:
            print("No peaks found in power spectrum.")
            return None

        sorted_peaks = np.array([pk for _, pk in sorted(zip(power[peaks], peaks), reverse=True)])
        main_period = 1 / freq[sorted_peaks[0]]  # find the main period of the general model as (1/frequency of the highest peak)
        lsm.P = main_period  # save the main period in the lsm object
        lsm.freq = freq  # save the frequency
        lsm.power = power  # save the power
        lsm.peaks = peaks  # save the peaks in frequency
        lsm.main_period = main_period  # save the main period
        self.lsm.append(lsm)
        return lsm




    def plot_periodogram(self):
        pass




    def find_best_period(self):
        ## finding best period calling run_lsm and then finding the best period
        times, mags, bands = self.construct_data(self.datasets)
        lsm = self.run_lsm(times, mags, bands)
        P = lsm.P
        return P

    def set_period(self, P=None):
        if P is None:
            self.P = self.find_best_period()
        else:
            self.P = P
        
    



    def compute_t(self, n=4000):
        t = []
        for band in self.bands:
            t.append(self.bands[band].time.min())
            t.append(self.bands[band].time.max())
        self.t = np.linspace(min(t), max(t), n)  





    def derive_lsm_model(self, lsm=None, t=None):
        """
        Compute the model using the provided LombScargleMultiband object.

        Parameters:
        - lsm: LombScargleMultiband object to use for the model computation. If None, use the last LSM in self.lsm.
        - t: Array of times to compute the model. If None, it will be generated automatically.

        Returns:
        - The computed model.
        """
        if t is None:
            if not hasattr(self, 't'):
                self.compute_t()
            t = self.t
        
        if self.P is None:
            self.set_period()

        if lsm is None:
            if not self.lsm:
                raise ValueError("No LombScargleMultiband object found. Provide an LSM object or run `run_lsm` first.")
            lsm = self.lsm[-1]  # Use the last LSM object in the list if not provided

       
        # Sort band names to match the internal order used by LombScargleMultiband
        band_names = sorted(self.bands.keys())
        
        # Compute models
        models = lsm.model(t, 1.0 / self.P)
        
        # Assign models to correct band names
        self.models = {band_names[i]: models[i] for i in range(len(band_names))}

        return self.models


    def calculate_lightcurve_model_parameters_from_thetas(self):
        """
        Compute the model parameters for each band.
        """
        if self.P is None:
            self.set_period()
        
        if not self.lsm:
            # Run LSM if no models exist yet
            times, mags, bands = self.construct_data(self.datasets)
            self.run_lsm(times, mags, bands)
        
        # Use the latest LSM model
        latest_lsm = self.lsm[-1]
        
        self.thetas = latest_lsm.model_parameters(1 / self.P)
        
        unique_bands = np.unique(latest_lsm.bands)  # finding the unique bands in the dataset
        
        theta_base = self.thetas[: (2 * self.nterms_base + 1)]  # base model theta parameters
        theta_bands = self.thetas[(2 * self.nterms_base + 1):]  # band-specific theta parameters
        
        band_params = {}  # dictionary to store the bandwise parameters
        
        for i, band_name in enumerate(unique_bands):
            base_idx = i * (2 * self.nterms_bands + 1)
            theta0 = theta_bands[base_idx]
            
            amplitudes = []
            phases = []
            
            # for n in range(self.nterms_bands):
            #     theta_base_1 = theta_base[2 * n + 1]
            #     theta_base_2 = theta_base[2 * n + 2]
            #     theta_band_1 = theta_bands[base_idx + 2 * n + 1]
            #     theta_band_2 = theta_bands[base_idx + 2 * n + 2]
                
            #     # Updated Amplitude and Phase definitions
            #     A_n = np.sqrt((theta_base_1 + theta_band_1)**2 + (theta_base_2 + theta_band_2)**2)
            #     phi_n = np.arctan2(-(theta_base_1 + theta_band_1), (theta_base_2 + theta_band_2))
                
            #     amplitudes.append(A_n)
            #     phases.append(phi_n)


            for n in range(max(self.nterms_base, self.nterms_bands)):
                # Default values (zeros)
                theta_base_1 = 0.0
                theta_base_2 = 0.0
                theta_band_1 = 0.0
                theta_band_2 = 0.0
                
                # Set base values if n is within base terms range
                if n < self.nterms_base:
                    theta_base_1 = theta_base[2 * n + 1]
                    theta_base_2 = theta_base[2 * n + 2]
                
                # Set band values if n is within band terms range
                if n < self.nterms_bands:
                    theta_band_1 = theta_bands[base_idx + 2 * n + 1]
                    theta_band_2 = theta_bands[base_idx + 2 * n + 2]
                
                # Calculate amplitude and phase for this harmonic
                A_n = np.sqrt((theta_base_1 + theta_band_1)**2 + (theta_base_2 + theta_band_2)**2)
                phi_n = np.arctan2(-(theta_base_1 + theta_band_1), (theta_base_2 + theta_band_2))
                
                amplitudes.append(A_n)
                phases.append(phi_n)


            
            band_params[band_name] = {
                "MagZero": theta_base[0] + theta0,
                "Amplitude": amplitudes,
                "Phase": phases,
                "Thetas": theta_bands[base_idx: base_idx + (2 * self.nterms_bands + 1)]
            }
        
        # Base model parameters
        base_amplitudes = [
            np.sqrt(theta_base[2 * n + 1]**2 + theta_base[2 * n + 2]**2)
            for n in range(self.nterms_base)
        ]
        base_phases = [
            np.arctan2(-theta_base[2 * n + 1], theta_base[2 * n + 2])
            for n in range(self.nterms_base)
        ]
        
        band_params["base"] = {
            "MagZero": theta_base[0],
            "Amplitude": base_amplitudes,
            "Phase": base_phases,
            "thetas": theta_base
        }
        
        return band_params


    def build_lightcurve_model_from_parameters(self, t=None):
        """
        Compute the model directly from the band parameters.
        
        Parameters:
        - t: array of times (optional). If not provided, it will generate a default time grid.

        Returns:
        - Computed model for each band.
        """
        if not hasattr(self, 'band_params'):
            self.band_params = self.calculate_lightcurve_model_parameters_from_thetas()
        
        if t is None:
            if not hasattr(self, 't'):
                self.compute_t()
            t = self.t

        models = {}

        for band, params in self.band_params.items():
            A0 = params['MagZero']
            amplitudes = params['Amplitude']
            phases = params['Phase']

            # Initialize model with zero point (A0)
            model = np.zeros_like(t) + A0
            
            # Add the harmonic terms
            for n in range(len(amplitudes)):
                model += amplitudes[n] * np.cos(2 * np.pi * (n + 1) * t / self.P + phases[n])

            models[band] = model
        
        self.models = models
        return models


    def plot_computed_model(self):
        """
        Plot the computed model for each band.
        """
        if not hasattr(self, 'models') or self.models is None:
            raise ValueError("Models have not been computed. Run `compute_model_from_params()` first.")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        color_dict = {'G': 'green', 'BP': 'blue', 'RP': 'red', 'V': 'orange', 
                    'I': 'purple', 'J': 'black', 'H': 'brown', 'K': 'pink'}
        
        for band_name, model in self.models.items():
            ax.plot(self.t, model, label=f"{band_name} computed model",
                    color=color_dict.get(band_name, 'gray'), linewidth=2)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Magnitude')
        ax.invert_yaxis()
        ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
        plt.show()



    def compare_models(self, save=False, gaiaid=None):
        """
        Compare the computed model with the direct LSM model for each band.
        """
        if not hasattr(self, 'models') or self.models is None:
            raise ValueError("Models have not been computed. Run `compute_model_from_params()` first.")
        
        if not self.lsm:
            raise ValueError("No LombScargleMultiband object found. Run `run_lsm()` first.")
        
        lsm = self.lsm[-1]
        
        if not hasattr(self, 't') or self.t is None:
            self.compute_t()

        fig, ax = plt.subplots(figsize=(10, 6))
        
        color_dict = {'G': 'green', 'BP': 'blue', 'RP': 'red', 'V': 'orange', 
                    'I': 'purple', 'J': 'black', 'H': 'brown', 'K': 'pink'}
        
        band_names = sorted(self.bands.keys())
        lsm_models = lsm.model(self.t, 1.0 / self.P)

        for i, band_name in enumerate(band_names):
            computed_model = self.models[band_name]
            direct_lsm_model = lsm_models[i]

            ### plot horizontal dotted line representing median magnitude of the band
            median_mag = np.median(computed_model)
            ax.axhline(y=median_mag, color=color_dict.get(band_name, 'gray'), linestyle='--', label=f"{band_name} median mag", linewidth=0.9, alpha=1)
            
            ax.plot(self.t, computed_model, label=f"{band_name} computed model",
                    color=color_dict.get(band_name, 'gray'), linewidth=2)
            
            ax.plot(self.t, direct_lsm_model, '--', label=f"{band_name} LSM model",
                    color=color_dict.get(band_name, 'gray'), linewidth=1)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Magnitude')
        ax.invert_yaxis()
        ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')

        if save is True and gaiaid is not None:
            dir = '../figures'
            os.makedirs(dir, exist_ok=True)
            plt.savefig(f'{dir}/models_comparison_GaiaDR3_{gaiaid}.png', dpi=300, bbox_inches='tight')
        plt.show()



    def plot(self, lsm_model_plot=True, parameters_model_plot=True, mean_mag_plot=True, save=False, gaiaid=None, show_plot=True):
        """
        Plot the data, computed model, and parameters."
        """
        # Make sure we have models computed
        if not hasattr(self, 'models') or self.models is None:
            self.compute_model()
        
        if not hasattr(self, 'P') or self.P is None:
            raise ValueError("Period not set. Run set_period() first.")
        
        lsm = self.lsm[-1]
        
        if not hasattr(self, 't') or self.t is None:
            self.compute_t()

        fig, ax = plt.subplots(figsize=(10, 6))

        # Color mapping for bands
        color_dict = {'G': 'green', 'BP': 'blue', 'RP': 'red', 'V': 'orange', 
                    'I': 'purple', 'J': 'black', 'H': 'brown', 'K': 'pink', 
                    'W1': 'cyan', 'W2': 'magenta', 'W3': 'yellow', 'W4': 'gray', 
                    'J': 'black', 'K': 'pink', 'Y': 'brown'}

        # Plot the data for each band
        for band_name, band_data in self.bands.items():
            times = band_data.time
            mags = band_data.mag
            errors = getattr(band_data, 'err', None)
            ax.errorbar(times, mags, yerr=errors, fmt='o', 
                        color=color_dict.get(band_name, 'gray'), label=f"{band_name} data", markersize=3)
            

        band_names = sorted(self.bands.keys())
        lsm_models = lsm.model(self.t, 1.0 / self.P)

        for i, band_name in enumerate(band_names):
            computed_model = self.models[band_name]
            direct_lsm_model = lsm_models[i]


            if mean_mag_plot:
                ### plot horizontal dotted line representing median magnitude of the band
                median_mag = np.median(computed_model)
                ax.axhline(y=median_mag, color=color_dict.get(band_name, 'gray'), linestyle='--', label=f"{band_name} median mag", linewidth=0.7, alpha=0.8)
            ### plot horizontal dotted line representing median magnitude of the band
            

            if parameters_model_plot:
                ax.plot(self.t, computed_model, label=f"{band_name} model",
                        color=color_dict.get(band_name, 'gray'), linewidth=1.2)
            
            if lsm_model_plot:
                ax.plot(self.t, direct_lsm_model, '--', #label=f"{band_name} LSM model",
                        color=color_dict.get(band_name, 'gray'), linewidth=0.8, alpha=0.8)

        ax.set_xlabel('Time')
        ax.set_ylabel('Magnitude')
        ax.invert_yaxis()
        ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize='small')
        if save is True and gaiaid is not None:
            dir = '../figures'
            os.makedirs(dir, exist_ok=True)
            plt.savefig(f'{dir}/lightcurve_GaiaDR3_{gaiaid}.png', dpi=300, bbox_inches='tight')

        if show_plot:
            plt.show()
        else:
            plt.close(fig)


# Read the catalogue data
##
home = os.getenv("HOME")
path_catalogue = '../catalogue/GGSCS_catalogue_light_2massJD.csv'


catalogue = pd.read_csv(path_catalogue)
# Filter sources that have OGLE IDs and corresponding lightcurve files in both bands
# catalogue_ogle = catalogue[catalogue['OGLE_ID'].notna()]
# catalogue_ogle = catalogue_ogle[catalogue_ogle['OGLE_ID'].apply(ogle_files_exist)]
# Filter sources that have GAIA IDs and corresponding lightcurve files
catalogue = catalogue[catalogue['source_id_GAIA'].notna()]
print(f"Total number of stars in the catalogue: {len(catalogue)}")

catalogue = catalogue[catalogue['source_id_GAIA'].apply(gaia_files_exist)]
print(f"Number of stars with Gaia light curves: {len(catalogue)}")

catalogue = catalogue[catalogue['source_id_GAIA'].apply(wise_files_exist)]
print(f"Number of stars with Gaia and WISE light curves: {len(catalogue)}")

catalogue = catalogue[catalogue['source_id_GAIA'].apply(vmc_files_exist)]
print(f"Number of stars with Gaia, VMC, and WISE light curves: {len(catalogue)}")

# catalogue = catalogue[catalogue['OGLE_ID'].apply(ogle_files_exist)]
# print(f"Number of stars with Gaia, VMC, WISE, and OGLE light curves: {len(catalogue)}")

print("################################################")
print(f"Number of stars to process: {len(catalogue)}")
print("################################################")




##################################################################
#### launching the code for the stars having only Gaia data
##################################################################
import pandas as pd
import numpy as np
import logging
import os
from tqdm import tqdm

# ===== CONFIGURATION =====
nbands = 1  # number of bands terms for the Fourier series
nbase = 1   # number of base terms for the Fourier series
time_avg=10.0  # time interval for averaging data points
nstars=None # number of stars to process; set to None to process all stars
save_csv_path = '../results_csv/lightcurve_parameters_Gaia_VMC_WISE_test.csv'  # CSV file to save results
log_path = '../logfile/lightcurve_Gaia_VMC_WISE_test.txt'              # Log file path
enable_logging = True                        # Set to False to print to console instead

# ===== SET UP LOGGING =====
if enable_logging:
    logging.basicConfig(filename=log_path, level=logging.INFO, format='%(asctime)s - %(message)s')
    log = logging.info
else:
    log = print

# ===== LIMIT NUMBER OF STARS IF NEEDED =====
if nstars is not None:
    catalogue = catalogue.iloc[:nstars]

# ===== CREATE EMPTY DATAFRAME =====
columns = [
    'GAIA_ID', 'Period',
    'BP_MagZero', 'BP_Amplitude', 'BP_Phase', 'BP_Thetas',
    'G_MagZero', 'G_Amplitude', 'G_Phase', 'G_Thetas',
    'RP_MagZero', 'RP_Amplitude', 'RP_Phase', 'RP_Thetas',
    'base_MagZero', 'base_Amplitude', 'base_Phase', 'base_Thetas'
]
results = pd.DataFrame(columns=columns)

# ===== LOOP OVER STARS WITH PROGRESS BAR =====
for i in tqdm(range(0, len(catalogue)), desc="Processing stars", unit="star"):
    gaia_id = catalogue['source_id_GAIA'].iloc[i]
    ogle_id = catalogue['OGLE_ID'].iloc[i]
    log(f'Processing GAIA ID: {gaia_id},  ({(i + 1) / len(catalogue) * 100:.2f}%)')
    
    # Load sources
    gaia = GaiaSource(gaia_id)
    ogledata = OgleSource(ogle_id)
    vmcdata = VmcSource(gaia_id)
    wisedata = WiseSource(gaia_id)


    # Instantiate and run LSM
    mb = Multiband( 
        gaia.bands['G'], 
        gaia.bands['BP'], 
        gaia.bands['RP'],
        # ogledata.bands.get('I', None),
        # ogledata.bands.get('V', None),
        # # vmcdata.bands.get('J', None), 
        vmcdata.bands.get('K', None), 
        # vmcdata.bands.get('Y', None),
        wisedata.bands.get('W1', None), wisedata.bands.get('W2', None),
        #wisedata.bands.get('W3', None), wisedata.bands.get('W4', None),
        nterms_base=nbase, nterms_bands=nbands,
        min_period=60., max_period=None,
        average_short_timescales=True, delta_t=time_avg
    )
    
    mb.run_lsm(n_period_sample=2501)
    mb.derive_lsm_model()
    log(f'Main period: {mb.lsm[-1].main_period}')
    
    mb.set_period()
    parameters = mb.calculate_lightcurve_model_parameters_from_thetas()
    mb.build_lightcurve_model_from_parameters()
    
    # Storing results in DataFrame for each band
    PARAM_KEYS = ['MagZero', 'Amplitude', 'Phase', 'Thetas']
    row = {
    'GAIA_ID': gaia_id,
    'Period': mb.lsm[-1].main_period
            }
    for band, band_params in parameters.items():

        for key in PARAM_KEYS:

            colname = f'{band}_{key}'

            if key not in band_params:
                row[colname] = np.nan if key != 'Thetas' else ''
                continue

            value = band_params[key]

            # Gestione vettori (Amplitude, Phase, Thetas)
            if isinstance(value, (list, np.ndarray)):
                if key == 'Thetas':
                    row[colname] = ','.join(map(str, value))
                else:
                    row[colname] = value[0] if len(value) > 0 else np.nan
            else:
                row[colname] = value
            
    # Add row to the DataFrame
    results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

    # add npoints for each band
    ####################################################
    npoints_tot = 0
    for i in mb.bands:
        npoints = len(mb.bands[i].time)
        npoints_tot += npoints
        log(f'Number of points in band {i}: {npoints}')
        npoints_band = npoints
        row['npoints_tot'] = npoints_tot
    
        results.loc[results['GAIA_ID'] == gaia_id, [f'{i}_npoints' for i in mb.bands]] = npoints_band
    results.loc[results['GAIA_ID'] == gaia_id, 'npoints_tot'] = npoints_tot
    ####################################################


    ### add a sort of chi-squared value representing the goodness of the fit
     ####################################################
    chi_squared = 0
    for band in mb.bands:
        times = mb.bands[band].time
        mags = mb.bands[band].mag
        model_mags = mb.models[band][np.searchsorted(mb.t, times)]
        residuals = mags - model_mags
        chi_squared += np.sum((residuals) ** 2)
    row['chi_squared'] = chi_squared
    results.loc[results['GAIA_ID'] == gaia_id, 'chi_squared'] = chi_squared
     ####################################################

    
    ### add a parameter tracing the clumpiness of the data points during time
     ####################################################
    time_diffs = []
    for band in mb.bands:
        times = np.abs(np.sort(mb.bands[band].time))
        diffs = np.diff(times)
        time_diffs.extend(diffs)

        if len(time_diffs) > 0:
            clumpiness = np.std(time_diffs) / np.mean(time_diffs)
        else:
            clumpiness = np.nan

        row[f'{band}_clumpiness'] = clumpiness
        results.loc[results['GAIA_ID'] == gaia_id, f'{band}_clumpiness'] = clumpiness
     ####################################################


    ### add a parameter tracing the burstiness of the data points during time
    ## burstiness parameter
    ####################################################
    for band in mb.bands:
        # 1. Ordering the time points
        times = np.sort(mb.bands[band].time)
    
        # If less than 3 points, burstiness is undefined
        if len(times) < 3:
            row[f'{band}_burstiness'] = np.nan
            results.loc[results['GAIA_ID'] == gaia_id, f'{band}_burstiness'] = np.nan
            continue

        # 2. Calculate the differences (the "gaps")
        diffs = np.diff(times)
        
        # 3. Calculate Mean and Standard Deviation of the GAPS
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs)
        
        # 4. Calculate Burstiness (normalized between -1 and 1)
        # Avoid division by zero if mean and std are both 0 (pathological cases)
        if (std_diff + mean_diff) == 0:
            burstiness = 0 
        else:
            burstiness = (std_diff - mean_diff) / (std_diff + mean_diff)

        # Assegna al risultato
        row[f'{band}_burstiness'] = burstiness
        results.loc[results['GAIA_ID'] == gaia_id, f'{band}_burstiness'] = burstiness
        ####################################################






    # Optional: plot if needed
    # mb.compare_models(save=True, gaiaid=gaia_id)
    mb.plot(lsm_model_plot=True, gaiaid=gaia_id, save=True, show_plot=False)
    
    log(f'Done for GAIA ID: {gaia_id}')

# ===== SAVE RESULTS TO CSV ===== de-indent this to make it faster
if not results.empty:
    if os.path.exists(save_csv_path):
        # Append without rewriting the header
        results.to_csv(save_csv_path, mode='a', index=False, header=False)
    else:
        # Write with header if file does not exist
        results.to_csv(save_csv_path, mode='w', index=False)

log(f'Result for star Gaia DR3 {gaia_id} saved to {save_csv_path}.')

# results = pd.read_csv(save_csv_path)
# ### drop duplicates in the column 'GAIA_ID'
# results = results.drop_duplicates(subset='GAIA_ID')
# results.to_csv(save_csv_path, index=False)
log(f'Process completed successfully.')