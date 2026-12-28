# SPECULA benchmark

Four closed loop simulations to measure the speed and the GPU memory of SPECULA, and to
check that the loops still close. Everything is computed from the files in this folder:
no external calibration file is needed.

| Case | System | WFS | Modes | Loop |
|---|---|---|---|---|
| `SH_8m` | SCAO, 8 m | 40x40 Shack-Hartmann, 6x6 px per subaperture | 700 | 1 kHz |
| `PYR_8m` | SCAO, 8 m | 40x40 pyramid, modulation 3 λ/D | 500 | 1 kHz |
| `PYR_39m` | SCAO, 39 m, 6 petals | 100x100 pyramid, modulation 3 λ/D | 4000 | 500 Hz |
| `GLAO_39m` | 6 LGS, 39 m, 6 petals | 6 Shack-Hartmann 68x68, 14x14 px per subaperture | 1000 | 500 Hz |

`GLAO_39m` has the WFS load of a tomographic system, but no tomography: its MMSE
reconstructor averages the 6 LGS, and is used in pseudo open loop (POLC). Its Strehl
ratio is low by design.

## Run

    python run_benchmark.py ROOT_DIR                  # all the cases
    python run_benchmark.py ROOT_DIR SH_8m PYR_8m     # some of them

It needs an idle NVIDIA GPU. `ROOT_DIR` is any folder with about 4 GB free: it receives the
calibration files, the logs and the results (`results/<date>.csv`). The first run also
computes the calibration: the longest step is the interaction matrix of `PYR_39m` (about
5 minutes on an L40S). The next runs use the files already there.

The files are not checked against the parameters: after a change to `make_dm.py`, to a
`calib_*.yml` or to a parameter used by the calibration, add `--recalibrate`. The DM is
shared by the two cases of the same diameter: if it changes, recalibrate both.

The script always runs the SPECULA version that contains this folder. To compare two
versions, run it from both, with a different `ROOT_DIR` for each.

## Results

One row per case: frames/s and GPU memory in the loop, startup time, Strehl ratio at
2200 nm (mean over the second half of the run). `loop` is `OK` if the Strehl ratio is above
a threshold (in `run_benchmark.py`) that only tells if the loop is closed: it is not a test
of the performance. The exit code is 1 if a loop is not `OK`.

## Files

- `run_benchmark.py`: runs the missing calibration steps, then the loops
- `make_dm.py`: pupil, influence functions and modal basis (8 m or 39 m)
- `params_<case>.yml`: closed loop
- `calib_<case>_*.yml`, `make_GLAO_39m_rec.py`: calibration, in the order given at the top
  of `params_<case>.yml`

A single step can also be run by hand, from this folder:

    specula params_SH_8m.yml calib_SH_8m_rec.yml --overrides "{main.root_dir: ROOT_DIR}"
