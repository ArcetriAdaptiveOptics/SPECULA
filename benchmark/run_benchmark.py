"""SPECULA benchmark: speed, GPU memory and a closed loop check of four AO systems.

Purpose
-------
For each case: run the missing calibration steps, run the loop N_RUNS times
in a new process, and measure the last run (the first one also computes and
saves the phase screens). See README.md for the cases.

Inputs:  the parameter files in this folder, and ROOT_DIR (calibration
         folder, created if missing). GPU only, it must be idle.
Outputs: a table on the terminal, ROOT_DIR/results/<date>.csv and the logs
         ROOT_DIR/results/<date>_<case>_<step>.log.

Measured quantities
-------------------
- frames/s: loop steps between the 2nd and the last speed report of the log
  divided by the wall time between them (no setup, no CUDA graph capture).
- GPU memory: memory.used of nvidia-smi minus the value before the run,
  median over the loop.
- startup: from the start of the process to the first speed report (imports,
  setup and the first 10 steps).
- SR: mean over the second half of the run. The log has the SR of every step,
  including the bootstrap (0.35 s for PYR_39m). The case is OK if it is above
  the threshold in CASES: the thresholds only tell if the loop is closed.

How to run
----------
    python run_benchmark.py ROOT_DIR                    # all the cases
    python run_benchmark.py ROOT_DIR SH_8m PYR_8m       # some of them
    python run_benchmark.py ROOT_DIR --recalibrate      # redo the calibration
    python run_benchmark.py ROOT_DIR --gpu 1
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median

# ---------------------------------------------------------------- config
N_RUNS = 2
# name: (simulation time step [s], minimum mean SR)
CASES = {
    'SH_8m':    (0.001, 0.85),
    'PYR_8m':   (0.001, 0.87),
    'PYR_39m':  (0.002, 0.87),
    'GLAO_39m': (0.002, 0.10),
}
# Calibration steps of each case, in order: (script or parameter file, files that it writes and
# that the loop or a later step reads)
DM_8M = ('make_dm.py 8m', ['pupilstop/8m.fits', 'ifunc/8m_zonal.fits', 'm2c/8m_kl.fits'])
DM_39M = ('make_dm.py 39m', ['pupilstop/39m.fits', 'ifunc/39m_zonal.fits', 'm2c/39m_kl.fits'])
CALIB = {
    'SH_8m':    [DM_8M,
                 ('calib_SH_8m_subaps.yml',     ['subapdata/SH_8m.fits']),
                 ('calib_SH_8m_rec.yml',        ['rec/SH_8m.fits'])],
    'PYR_8m':   [DM_8M,
                 ('calib_PYR_8m_pupils.yml',    ['pupils/PYR_8m.fits']),
                 ('calib_PYR_8m_rec.yml',       ['rec/PYR_8m.fits'])],
    'PYR_39m':  [DM_39M,
                 ('calib_PYR_39m_pupils.yml',   ['pupils/PYR_39m.fits']),
                 ('calib_PYR_39m_rec.yml',      ['rec/PYR_39m.fits'])],
    'GLAO_39m': [DM_39M,
                 ('calib_GLAO_39m_subaps.yml',  ['subapdata/GLAO_39m.fits']),
                 ('calib_GLAO_39m_im.yml',      ['im/GLAO_39m.fits']),
                 ('make_GLAO_39m_rec.py',       ['rec/GLAO_39m.fits', 'rec/GLAO_39m_identity.fits'])],
}
# ------------------------------------------------------------------------

parser = argparse.ArgumentParser(description='SPECULA benchmark')
parser.add_argument('root_dir', type=Path, help='calibration folder, created if missing')
parser.add_argument('cases', nargs='*', help=f'cases to run, default all: {", ".join(CASES)}')
parser.add_argument('--recalibrate', action='store_true', help='redo the calibration of the cases')
parser.add_argument('--gpu', type=int, default=0, help='GPU index, as in nvidia-smi')
args = parser.parse_args()
cases = args.cases or list(CASES)
for case in cases:
    if case not in CASES:
        parser.error(f'unknown case {case}, choose from {", ".join(CASES)}')

HERE = Path(__file__).resolve().parent
ROOT_DIR = args.root_dir.resolve()
OUT_DIR = ROOT_DIR / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATE = datetime.now().strftime('%Y%m%d_%H%M%S')

# The runs use the SPECULA version of this folder, also if another one is installed
ENV = dict(os.environ, PYTHONUNBUFFERED='1',
           CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu),
           PYTHONPATH=str(HERE.parent) + os.pathsep + os.environ.get('PYTHONPATH', ''))
SIMUL = [sys.executable, '-m', 'specula.scripts.specula_main']
OVERRIDES = ['--overrides', f'{{main.root_dir: {ROOT_DIR}}}']


def run(cmd, log_path):
    """Run cmd from this folder; return its log lines as (seconds from the start, line)."""
    lines = []
    t0 = time.perf_counter()
    with open(log_path, 'w') as log, subprocess.Popen(
            cmd, env=ENV, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            lines.append((time.perf_counter() - t0, line))
            log.write(f'{lines[-1][0]:9.3f} {line}')
    if proc.returncode != 0:
        sys.exit(f'FAILED (exit code {proc.returncode}), see {log_path}')
    return lines


def gpu_memory():
    """Memory used on the GPU [GiB]"""
    out = subprocess.run(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.used',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    return float(out.stdout) / 1024


def run_with_memory(cmd, log_path):
    """As run(), and the GPU memory as (seconds from the start, GiB) every 0.2 s."""
    samples, stop = [], threading.Event()
    t0 = time.perf_counter()

    def sample():
        while not stop.wait(0.2):
            samples.append((time.perf_counter() - t0, gpu_memory()))
    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        lines = run(cmd, log_path)
    finally:
        stop.set()
        sampler.join()
    return lines, samples


memory_before = gpu_memory()
if memory_before > 0.5:
    sys.exit(f'GPU {args.gpu} is not idle ({memory_before:.1f} GiB used)')

done = set()                 # calibration steps run by this script (the DMs are shared)
rows = []
for case in cases:
    params = f'params_{case}.yml'

    # Calibration: a step runs if one of its files is missing, or if a previous step has changed
    redo = args.recalibrate
    for step, outputs in CALIB[case]:
        if step in done:
            redo = True
            continue
        if not redo and all((ROOT_DIR / f).exists() for f in outputs):
            continue
        redo = True
        name, *options = step.split()
        if name.endswith('.py'):
            cmd = [sys.executable, name, str(ROOT_DIR), *options]
        else:
            cmd = [*SIMUL, params, name, *OVERRIDES]
        print(f'{case}: {step}', flush=True)
        t0 = time.perf_counter()
        run(cmd, OUT_DIR / f'{DATE}_{case}_{Path(name).stem}.log')
        print(f'    {time.perf_counter() - t0:.0f} s')
        done.add(step)

    # Loop
    time_step, min_sr = CASES[case]
    for k in range(1, N_RUNS + 1):
        print(f'{case}: loop {k}/{N_RUNS}', flush=True)
        log_path = OUT_DIR / f'{DATE}_{case}_loop{k}.log'
        lines, samples = run_with_memory([*SIMUL, params, *OVERRIDES], log_path)

    # (wall time, simulated time) of each speed report, and the SR values
    speed = [(t, float(m[1])) for t, line in lines if (m := re.search(r't=([0-9.]+) [0-9.]+ Hz', line))]
    sr = [float(m[1]) for _, line in lines if (m := re.search(r'SR at .*nm : (\S+)', line))]
    sr = sr[len(sr) // 2:]                                # without the bootstrap
    if len(speed) < 3 or not sr:
        sys.exit(f'{case}: no speed reports or SR values in {log_path}')
    (wall1, sim1), (wall2, sim2) = speed[1], speed[-1]
    memory = [m for t, m in samples if wall1 <= t <= wall2]
    rows.append({
        'case': case,
        'frames/s': round((sim2 - sim1) / time_step / (wall2 - wall1), 1),
        'GPU memory [GiB]': round(median(memory) - memory_before, 2) if memory else '',
        'startup [s]': round(speed[0][0], 1),
        'SR': round(mean(sr), 3),
        'loop': 'OK' if mean(sr) > min_sr else f'SR below {min_sr}',   # also if the SR is NaN
    })

csv_path = OUT_DIR / f'{DATE}.csv'
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

print()
for row in [dict(zip(rows[0], rows[0])), *rows]:
    print(''.join(f'{str(v):<18}' for v in row.values()))
print(f'\n{csv_path}')
sys.exit(any(row['loop'] != 'OK' for row in rows))
