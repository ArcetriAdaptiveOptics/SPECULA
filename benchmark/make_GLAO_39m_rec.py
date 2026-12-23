"""MMSE reconstructor of GLAO_39m from the stacked interaction matrix of the 6 LGS.

Purpose
-------
Last calibration step of GLAO_39m (after calib_GLAO_39m_im.yml):
R = (D^T Cn^-1 D + Cphi^-1)^-1 D^T Cn^-1, with D the stacked interaction
matrix, Cphi the turbulence covariance of the DM modes in nm^2 and
Cn = sigma2 * I (computed by Intmat.generate_rec_mmse()).

sigma2 = <diag(D Cphi D^T)> / SNR^2: the noise variance is given relative to
the mean turbulence variance of the slopes. SNR = 1 is not the noise of the
simulated WFSs: it is chosen to make the regularization, and so the POLC,
visible (with SNR = 10, R D is the identity within 0.1%).

Inputs:  im/GLAO_39m, ifunc/39m_zonal, m2c/39m_kl (in ROOT_DIR)
Outputs: rec/GLAO_39m, rec/GLAO_39m_identity (projection matrix of the POLC);
         printout of sigma2 and diag(R D)

How to run
----------
    python make_GLAO_39m_rec.py ROOT_DIR          # GPU 0
    python make_GLAO_39m_rec.py ROOT_DIR --cpu
"""
import argparse

parser = argparse.ArgumentParser(description='MMSE reconstructor of GLAO_39m')
parser.add_argument('root_dir', help='calibration folder of the benchmark')
parser.add_argument('--cpu', action='store_true', help='run on CPU instead of GPU 0')
args = parser.parse_args()

import os

import specula
specula.init(-1 if args.cpu else 0, precision=1)

from specula import cpuArray, np, xp
from specula.calib_manager import CalibManager
from specula.data_objects.ifunc import IFunc
from specula.data_objects.intmat import Intmat
from specula.data_objects.m2c import M2C
from specula.data_objects.recmat import Recmat
from specula.lib.modal_base_generator import compute_ifs_covmat

# ---------------------------------------------------------------- config
NMODES = 1000
DIAMETER = 39.0      # [m]
SEEING = 0.65        # ["] at zenith, 500 nm, as params_GLAO_39m.yml
ZENITH = 30.0        # [deg]
L0 = 25.0            # [m]
SNR = 1.0            # turbulence rms / noise rms, per slope
# ------------------------------------------------------------------------

r0 = 0.98 * 500e-9 / (SEEING / 206265) * np.cos(np.radians(ZENITH)) ** (3 / 5)  # [m] on the line of sight

calib = CalibManager(args.root_dir)
intmat = Intmat.restore(calib.filename('im', 'GLAO_39m'))
D = intmat.intmat                                          # (n_slopes, NMODES)

# Modal basis: row j is the shape of a unit command on mode j
ifunc = IFunc.restore(calib.filename('ifunc', '39m_zonal'))
m2c = M2C.restore(calib.filename('m2c', '39m_kl'))
modes = m2c.m2c[:, :NMODES].T @ ifunc.influence_function   # (NMODES, n_pixels)
modal_base = IFunc(ifunc=modes, mask=ifunc.mask_inf_func)

# Noise variance from SNR, with the same prior as generate_rec_mmse() (rad^2 -> nm^2)
c_phi = compute_ifs_covmat(modal_base.mask_inf_func, DIAMETER, modes, r0, L0,
                           xp=xp, dtype=xp.float32) * (500 / (2 * np.pi)) ** 2
slope_var = ((D @ c_phi) * D).sum(axis=1)                  # diag(D Cphi D^T), (n_slopes,)
sigma2 = float(slope_var.mean()) / SNR ** 2
print(f'IM {D.shape}, r0 = {r0:.3f} m, sigma2 = {sigma2:.3g}')

rec = intmat.generate_rec_mmse(r0, L0, DIAMETER, modal_base, sigma2)
identity = Recmat(xp.eye(NMODES, dtype=xp.float32))

os.makedirs(calib.root_subdir('rec'), exist_ok=True)
rec.save(calib.filename('rec', 'GLAO_39m'), overwrite=True)
identity.save(calib.filename('rec', 'GLAO_39m_identity'), overwrite=True)

# 1 for a pseudo-inverse: it shows how much the MMSE attenuates each mode
gain = cpuArray(xp.diag(rec.recmat @ D))
print(f'diag(R D): min {gain.min():.3f}, median {np.median(gain):.3f}, max {gain.max():.3f}')
print(f'saved in {args.root_dir}')
