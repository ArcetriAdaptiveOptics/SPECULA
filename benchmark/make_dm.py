"""Pupil, influence functions and modal basis of the benchmark DMs.

Purpose
-------
First step of the benchmark calibration: everything is computed from the
parameters below, no external file is needed. The DM '8m' is shared by the
SH_8m and PYR_8m cases, '39m' by PYR_39m and GLAO_39m (6 petals, see
docs/tutorials/elt_segmented_dm_tutorial.rst).

1. pupil mask, shared by the pupil stop and the influence functions;
2. zonal influence functions on a circular actuator grid, with the edge
   actuators slaved to their neighbours (no mechanical coupling);
3. modal basis: tip, tilt, focus and astigmatisms, then the KL modes.

Outputs (in ROOT_DIR, the root_dir of the benchmark parameter files)
--------------------------------------------------------------------
- pupilstop/<name>.fits
- ifunc/<name>_zonal.fits   (n_actuators, n_pupil_pixels)
- m2c/<name>_kl.fits        (n_actuators, n_modes), modes with unit rms;
                            at most N_MODES_MAX
and a printout of sizes, mode rms, largest actuator command and times.

How to run
----------
    python make_dm.py ROOT_DIR 8m          # GPU 0, about 10 s
    python make_dm.py ROOT_DIR 39m
    python make_dm.py ROOT_DIR 8m --cpu
"""
import argparse
import os
import time

parser = argparse.ArgumentParser(description='Pupil, influence functions and modal basis')
parser.add_argument('root_dir', help='calibration folder of the benchmark')
parser.add_argument('name', choices=['8m', '39m'], help='DM to compute')
parser.add_argument('--cpu', action='store_true', help='run on CPU instead of GPU 0')
args = parser.parse_args()

import specula
specula.init(-1 if args.cpu else 0, precision=1)

from specula import cpuArray, np, xp
from specula.calib_manager import CalibManager
from specula.data_objects.ifunc import IFunc
from specula.data_objects.m2c import M2C
from specula.data_objects.pupilstop import Pupilstop
from specula.data_objects.simul_params import SimulParams
from specula.lib.compute_zonal_ifunc import compute_zonal_ifunc
from specula.lib.make_mask import make_mask
from specula.lib.modal_base_generator import make_modal_base_from_ifs_fft

# ---------------------------------------------------------------- config
NAME = args.name
if NAME == '8m':
    DIAMETER = 8.0       # [m]
    PIXEL_PUPIL = 160    # [px] 4 px per subaperture of a 40x40 WFS
    OBSRATIO = 0.14      # central obstruction / diameter
    N_ACT = 41           # actuators on the diameter (corners of 40 subapertures)
    SPIDER = {}          # no spider
else:
    DIAMETER = 39.0
    PIXEL_PUPIL = 400    # [px] 4 px per detector pixel of a 100x100 pyramid
    OBSRATIO = 0.28
    N_ACT = 90
    SPIDER = dict(spider=True, spider_width=5, n_petals=6)   # width in [px], about 0.49 m
N_MODES_MAX = 4000   # modes saved at most
R0, L0 = 0.15, 25.0  # [m] turbulence that orders the KL modes, not the simulated one
ZERN_MODES = 5       # tip, tilt, focus and astigmatisms before the KL modes
# ------------------------------------------------------------------------

t0 = time.time()
mask = make_mask(PIXEL_PUPIL, obsratio=OBSRATIO, xp=xp, **SPIDER)

ifs, _, _, _ = compute_zonal_ifunc(PIXEL_PUPIL, N_ACT, xp=xp, dtype=xp.float32, circ_geom=True,
                                   do_slaving=True, slaving_thr=0.1, linear_slaving=True, mask=mask)
print(f'{NAME}: {ifs.shape[0]} actuators, {ifs.shape[1]} pupil pixels ({time.time() - t0:.1f} s)')

t0 = time.time()
modes, m2c, _ = make_modal_base_from_ifs_fft(mask, DIAMETER, ifs, R0, L0, zern_modes=ZERN_MODES,
                                             xp=xp, dtype=xp.float32)
modes, m2c = cpuArray(modes[:N_MODES_MAX]), cpuArray(m2c[:, :N_MODES_MAX])
rms = modes.std(axis=1)
print(f'{NAME}: {modes.shape[0]} modes ({time.time() - t0:.1f} s), rms {rms.min():.3f}-{rms.max():.3f}, '
      f'largest command for a unit mode {np.abs(m2c).max():.1f}')

calib = CalibManager(args.root_dir)
for subdir in ('pupilstop', 'ifunc', 'm2c'):
    os.makedirs(calib.root_subdir(subdir), exist_ok=True)

simul_params = SimulParams(pixel_pupil=PIXEL_PUPIL, pixel_pitch=DIAMETER / PIXEL_PUPIL)
Pupilstop(simul_params, input_mask=cpuArray(mask)).save(calib.filename('pupilstop', NAME), overwrite=True)
IFunc(ifunc=ifs, mask=mask).save(calib.filename('ifunc', f'{NAME}_zonal'), overwrite=True)
M2C(m2c=m2c).save(calib.filename('m2c', f'{NAME}_kl'), overwrite=True)
print(f'saved in {args.root_dir}')
