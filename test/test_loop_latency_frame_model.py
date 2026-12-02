"""
Closed-loop latency seen at the frame rate: equivalences, frame boundaries, stability.

Frame-rate model
----------------
A CCD-like sensor (WindowedIntegration, update_time_on_dt=True, frame of N steps) outputs
the mean of the residual over the exposure, time-stamped at the LAST step of the exposure.
The ':-1' feedback makes a DM update effective one step later. Hence:
  - Integrator ``delay: d`` (integer, no DelayLine): the command of exposure k changes the
    residual exactly at the start of exposure k+d+1. At the frame rate the loop is
    z^-(d+1), whatever N.
  - Integrator ``delay: 0`` + DelayLine(delay_s): delay_s is the delay to add, i.e. the
    total delay of the loop minus the integration time (see docs/loop_delay.rst).
    delay_s = (n-1) frames gives z^-n, so it is equivalent to Integrator ``delay: n-1``.
    delay_s = 7 steps with N = 4 makes the DM change on the LAST step of an exposure, so the exposure k+2 sees 0.25 of the new command and exposure k+3 the
    rest: z^-2 (0.25 + 0.75 z^-1), NOT a 2-frame loop although the lag between time
    stamps is 8 steps = 2 frames.
  - Sensor refreshed at every step (update_time_on_dt=False: zero between the ends of the
    exposures): the Integrator is triggered at every step and its delay is in steps;
    ``delay: N`` gives the same loop as ``delay: 1`` with a frame-refreshed sensor.

Integrator out[k] = out[k-1] + g*in[k], i.e. C(z) = g z/(z-1), unit sensor response.
Analytic stability limits (loop gain g below which the loop is stable):
  z^-2                    -> g < 1.000
  z^-3                    -> g < 0.618
  z^-2 (0.25 + 0.75 z^-1) -> g < 0.714
  z^-3 (0.25 + 0.75 z^-1) -> g < 0.489

The stability tests use a small step disturbance and compare max|residual| over the last
20 frames with max|residual| over frames 2-21 (the step arrives at frame 2): ratio < 0.1
means convergence, > 10 divergence. Gains are chosen well away from the limits.
"""
import os
import shutil
import tempfile
import unittest

import specula
specula.init(-1)  # CPU only, no optics in these loops

import numpy as np
import yaml
from astropy.io import fits

from specula.simul import Simul

TIME_STEP = 0.001   # [s]
STEP_TIME = 0.008   # [s] the unit step starts at the beginning of a sensor frame (N = 1, 2, 4, 8)
TOTAL_TIME = 0.400  # [s] 100 frames of 4 steps
THRESHOLD = 1e-6
N_WINDOW = 20       # frames


def _read(path):
    """Return (times [s], first column of the data) of a DataStore fits file."""
    with fits.open(path) as h:
        times = np.asarray(h['TIMES'].data, dtype=float).ravel()
        values = np.asarray(h[0].data, dtype=float).reshape(len(times), -1)[:, 0]
    times = times * (1e-9 if times.max() > 1e3 else 1.0)  # ns ticks or seconds
    return times, values


class TestLoopLatencyFrameModel(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _run(self, n_frame, int_delay=0, tau_steps=None, gain=0.5, total_time=TOTAL_TIME,
             frame_refresh=True):
        """Closed loop. tau_steps=None: no DelayLine. Return (t_res, res, t_meas)."""
        feedback = 'control.out_comm:-1' if tau_steps is None else 'latency.out_value:-1'
        params = {
            'main': {'class': 'SimulParams', 'root_dir': self.tmp, 'time_step': TIME_STEP,
                     'total_time': total_time},
            'step': {'class': 'ScheduleGenerator', 'scheduled_values': [[0.0], [1.0]],
                     'scheduled_times': [STEP_TIME], 'modes_per_group': 1},
            'residual': {'class': 'BaseOperation', 'sub': True,
                         'inputs': {'in_value1': 'step.output', 'in_value2': feedback}},
            'sensor': {'class': 'WindowedIntegration', 'simul_params_ref': 'main', 'n_elem': 1,
                       'dt': n_frame * TIME_STEP, 'update_time_on_dt': frame_refresh,
                       'inputs': {'input': 'residual.out_value'}},
            'control': {'class': 'Integrator', 'int_gain': [gain], 'delay': int_delay,
                        'inputs': {'delta_comm': 'sensor.output'}},
            'data_store': {'class': 'DataStore', 'store_dir': self.tmp, 'create_tn': False,
                           'inputs': {'input_list': ['res-residual.out_value',
                                                     'meas-sensor.output']}},
        }
        if tau_steps is not None:
            params['latency'] = {'class': 'DelayLine', 'simul_params_ref': 'main',
                                 'delay_s': tau_steps * TIME_STEP,
                                 'inputs': {'in_value': 'control.out_comm'}}
        path = os.path.join(self.tmp, 'params.yml')
        with open(path, 'w') as f:
            yaml.dump(params, f)
        Simul(path, accelerate=False, speed_report=False).run()
        t_res, res = _read(os.path.join(self.tmp, 'res.fits'))
        t_meas, _ = _read(os.path.join(self.tmp, 'meas.fits'))
        return t_res, res, t_meas

    def _ratio(self, n_frame, gain, **kw):
        """max|res| over the last N_WINDOW frames / max|res| over frames 2..2+N_WINDOW."""
        t_res, res, _ = self._run(n_frame, gain=gain, **kw)
        k0 = int(round(STEP_TIME / TIME_STEP))
        w = N_WINDOW * n_frame
        first = np.max(np.abs(res[k0:k0 + w]))
        last = np.max(np.abs(res[-w:]))
        return last / first

    # ---- equivalences -------------------------------------------------------------

    def test_integrator_delay_equals_delay_line_of_whole_frames(self):
        """N=4: Integrator delay d == Integrator delay 0 + DelayLine(d frames)."""
        for d in (1, 2):
            with self.subTest(delay=d):
                _, res_int, _ = self._run(4, int_delay=d, gain=0.5)
                _, res_dl, _ = self._run(4, int_delay=0, tau_steps=4 * d, gain=0.5)
                self.assertGreater(np.max(np.abs(res_int - 1.0)), 0.1)  # the loop acts
                np.testing.assert_allclose(res_dl, res_int, atol=1e-12)

    def test_step_refresh_delay_in_steps(self):
        """N=4, sensor refreshed at every step: Integrator delay 4 (steps) == delay 1 with a
        frame-refreshed sensor."""
        _, res_frame, _ = self._run(4, int_delay=1, gain=0.5)
        _, res_step, _ = self._run(4, int_delay=4, gain=0.5, frame_refresh=False)
        self.assertGreater(np.max(np.abs(res_frame - 1.0)), 0.1)  # the loop acts
        np.testing.assert_allclose(res_step, res_frame, atol=1e-12)

    # ---- frame boundaries ---------------------------------------------------------

    def _change_steps(self, t_res, res):
        """Step indices at which the residual differs from the previous step, excluding the
        step of the disturbance itself (so only changes made by the DM)."""
        idx = np.rint(t_res / TIME_STEP).astype(int)
        changed = np.abs(np.diff(res)) > THRESHOLD
        changes = idx[1:][changed]
        return changes[changes > int(round(STEP_TIME / TIME_STEP))]

    def test_integrator_delay_1_changes_residual_at_exposure_start(self):
        """N=4, delay 1: the residual is constant within each exposure and changes only at
        the first step of an exposure (the step after a sensor time stamp)."""
        t_res, res, t_meas = self._run(4, int_delay=1, gain=0.5)
        stamps = np.rint(t_meas / TIME_STEP).astype(int)  # last step of each exposure
        changes = self._change_steps(t_res, res)
        self.assertGreater(len(changes), 10)
        self.assertTrue(np.all((changes - (stamps[0] + 1)) % 4 == 0), changes)

    def test_delay_line_7_steps_changes_residual_on_last_step_of_exposure(self):
        """N=4, DelayLine 7 steps: the DM changes on the last step of an exposure, i.e.
        at a sensor time stamp."""
        t_res, res, t_meas = self._run(4, int_delay=0, tau_steps=7, gain=0.5)
        stamps = np.rint(t_meas / TIME_STEP).astype(int)
        changes = self._change_steps(t_res, res)
        self.assertGreater(len(changes), 10)
        self.assertTrue(np.all((changes - stamps[0]) % 4 == 0), changes)

    # ---- stability ----------------------------------------------------------------

    def test_z2_integrator_delay_1(self):
        """z^-2 limit g = 1."""
        self.assertLess(self._ratio(4, 0.9, int_delay=1), 0.1)
        self.assertGreater(self._ratio(4, 1.1, int_delay=1), 10)

    def test_z3_integrator_delay_2(self):
        """z^-3 limit g = 0.618."""
        self.assertLess(self._ratio(4, 0.55, int_delay=2), 0.1)
        self.assertGreater(self._ratio(4, 0.7, int_delay=2), 10)

    def test_delay_line_7_steps_limit_0p714(self):
        """z^-2 (0.25 + 0.75 z^-1) limit g = 0.714; g = 0.9 diverges although the lag
        between time stamps is 'nominally 2 frames' (a true z^-2 loop is stable at 0.9)."""
        self.assertLess(self._ratio(4, 0.62, tau_steps=7), 0.1)
        self.assertGreater(self._ratio(4, 0.82, tau_steps=7), 10)
        self.assertGreater(self._ratio(4, 0.9, tau_steps=7), 10)

    def test_delay_line_11_steps_limit_0p489(self):
        """z^-3 (0.25 + 0.75 z^-1) limit g = 0.489 (3-frame loop with the same mistake)."""
        self.assertLess(self._ratio(4, 0.40, tau_steps=11), 0.1)
        self.assertGreater(self._ratio(4, 0.60, tau_steps=11), 10)

    def test_single_rate_integrator_delay_1(self):
        """N=1: same z^-2 limit g = 1 as N=4."""
        self.assertLess(self._ratio(1, 0.9, int_delay=1), 0.1)
        self.assertGreater(self._ratio(1, 1.1, int_delay=1), 10)


if __name__ == '__main__':
    unittest.main()
