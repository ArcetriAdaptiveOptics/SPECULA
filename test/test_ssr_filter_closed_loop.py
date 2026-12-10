"""
SsrFilter closed-loop timing contract: the stability limits predicted from the closed-loop
monodromy match full YAML simulations.

Common setup: loop time step 1 ms, scalar mode, unit plant response. The residual is
r[t] = d[t] - c[t-1] (BaseOperation, ':-1' feedback), d a unit step starting at 8 ms.
The model is saved to a file and read by SsrFilter through ``ssr_filter_data_object``.

Class 1: delay units, with a delay state in the model (single sensor)
---------------------------------------------------------------------
A check of the time units, not a recommended use: a delay state of the model is one model
step, i.e. one sensor frame, and it adds up with the SsrFilter ``delay``. (In practice the
latency goes in ``delay``; the past-command states of e.g. an LQG model do not delay the output.)
Model (T = 1, output_uses_new_state=True), state [x_int, x_d]:
    x_int[k+1] = x_int[k] + g u[k],  x_d[k+1] = x_int[k],  y[k] = x_d[k+1] = x_int[k]
    A = [[1, 0], [1, 0]], B = [[g], [0]], C = [[0, 1]], D = [[0]]
i.e. C(z) = g/(z-1): the ``Integrator`` of int_gain g with delay 1. At the frame rate
(sensor frame of N steps, the command of frame k acts from frame k+1) the loop is z^-2.
Closed-loop state [x_int, x_d], r[k] = -y[k-1] = -x_d[k]:
    x_int[k+1] = x_int[k] - g x_d[k],  x_d[k+1] = x_int[k]
    A_cl = [[1, -g], [1, 0]],  char. polynomial z^2 - z + g
complex roots of modulus sqrt(g): stable for g < 1 exactly. With an extra ``delay: 1`` of the
SsrFilter the two delays add up (z^-3): limit g = 0.618 (``Integrator`` delay 2).

Class 2: multi-rate periodic loop (two sensors, T = 2)
------------------------------------------------------
Fast sensor: WindowedIntegration dt = 1 ms, s_f[t] = r[t] at every step. Slow sensor:
WindowedIntegration dt = 2 ms, update_time_on_dt, refreshed at the odd steps t = 1, 3, ...
with s_s[t] = (r[t-1] + r[t]) / 2. SsrFilter (dt = 1 ms, T = 2): phase = t mod 2, so
sensor_schedule = [[True, False], [True, True]], delta_comm_list = [fast, slow].
Controller (one state, output_uses_new_state=True): A_t = 1, C_t = 1, D_t = 0,
B_0 = [gf, 0] (exact zero in the slow column), B_1 = [gf, gs]:
    x[t+1] = x[t] + gf s_f[t] + [t odd] gs s_s[t],   c[t] = x[t+1]
Closed-loop state z[t] = [x[t], c[t-1], c[t-2]] (d = 0, r[t] = -c[t-1]), per phase p:
    row_x = [1, -gf - p gs/2, -p gs/2],  A_p = [row_x, row_x, [0, 1, 0]]
Monodromy Phi = A_1 A_0. For gf = 0.4 the limit is gs = 1.70 (rho(Phi) = 1). At 1.1 * 1.70
the per-phase matrices have spectral radius 0.60 and 0.967 (each "stable") while
rho(Phi) = 1.136: per-phase stability is not enough.

Criteria
--------
Small step disturbance; max|r| over the last window divided by max|r| over the window after
the step: ratio < 0.1 means convergence, > 10 divergence (as in test_loop_latency_frame_model).
Gains are chosen well away from the limits.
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
from iteras.data_objects.ssr_filter_data import SsrFilterData

TIME_STEP = 0.001   # [s]
STEP_TIME = 0.008   # [s] the unit step starts at an even step, at the start of a sensor frame
TOTAL_TIME = 0.400  # [s]
N_WINDOW = 20       # frames (class 1)

GF = 0.4
GS_LIMIT = 1.70     # class 2 limit, rounded to 3 digits (rho(Phi) = 1.000 at 1.70)


def _read(path):
    """Return (times [s], first column of the data) of a DataStore fits file."""
    with fits.open(path) as h:
        times = np.asarray(h['TIMES'].data, dtype=float).ravel()
        values = np.asarray(h[0].data, dtype=float).reshape(len(times), -1)[:, 0]
    times = times * (1e-9 if times.max() > 1e3 else 1.0)  # ns ticks or seconds
    return times, values


def _ratio_of(res, n_first, n_window):
    """max|res| over the last n_window steps / over n_window steps starting at n_first."""
    first = np.max(np.abs(res[n_first:n_first + n_window]))
    last = np.max(np.abs(res[-n_window:]))
    return last / first


# ---- class 1 models ------------------------------------------------------------------

def _delay_integrator_model(g):
    """x_int[k+1] = x_int[k] + g u, x_d[k+1] = x_int[k], y = x_d[k+1]: C(z) = g/(z-1)."""
    return SsrFilterData.from_phases(
        np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([[g], [0.0]]),
        np.array([[0.0, 1.0]]), np.array([[0.0]]),
        output_uses_new_state=True, target_device_idx=-1)


def _delay_integrator_closed_loop(g):
    """Frame-rate closed loop, state [x_int, x_d], r[k] = -x_d[k] (B, C, D are dummies)."""
    return SsrFilterData.from_phases(
        np.array([[1.0, -g], [1.0, 0.0]]), np.zeros((2, 1)), np.zeros((1, 2)),
        np.zeros((1, 1)), output_uses_new_state=True, target_device_idx=-1)


# ---- class 2 models ------------------------------------------------------------------

def _multirate_model(gf, gs):
    """The two-phase controller of the docstring (sensors fast, slow)."""
    A = np.array([[1.0]])
    C = np.array([[1.0]])
    D = np.zeros((1, 2))
    B = [np.array([[gf, 0.0]]), np.array([[gf, gs]])]
    return SsrFilterData.from_phases(
        A, B, C, D, output_uses_new_state=True, sensor_inputs=[1, 1],
        sensor_schedule=[[True, False], [True, True]], target_device_idx=-1)


def _multirate_closed_loop_matrices(gf, gs):
    """Closed-loop A_p of the docstring, state [x[t], c[t-1], c[t-2]], p = phase = t mod 2."""
    mats = []
    for p in (0, 1):
        row_x = [1.0, -gf - p * gs / 2, -p * gs / 2]
        mats.append(np.array([row_x, row_x, [0.0, 1.0, 0.0]]))
    return mats


def _multirate_closed_loop(gf, gs):
    """SsrFilterData of the periodic closed loop (B, C, D are dummies of the right size)."""
    A0, A1 = _multirate_closed_loop_matrices(gf, gs)
    return SsrFilterData.from_phases(
        [A0, A1], np.zeros((3, 2)), np.zeros((1, 3)), np.zeros((1, 2)),
        output_uses_new_state=True, sensor_inputs=[1, 1],
        sensor_schedule=[[True, False], [True, True]], target_device_idx=-1)


def _multirate_recursion(gf, gs, n_steps, step_index):
    """Residual of the loop computed directly from the equations of the docstring."""
    r = np.zeros(n_steps)
    x, c_prev = 0.0, 0.0  # x[t], c[t-1]
    r_prev = 0.0
    for t in range(n_steps):
        d = 1.0 if t >= step_index else 0.0
        r[t] = d - c_prev
        x_new = x + gf * r[t]
        if t % 2 == 1:
            x_new += gs * 0.5 * (r_prev + r[t])
        x, c_prev, r_prev = x_new, x_new, r[t]
    return r


class _SimTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _simulate(self, params):
        path = os.path.join(self.tmp, 'params.yml')
        with open(path, 'w') as f:
            yaml.dump(params, f)
        Simul(path, accelerate=False, speed_report=False).run()
        return _read(os.path.join(self.tmp, 'res.fits'))

    def _base_params(self, total_time):
        return {
            'main': {'class': 'SimulParams', 'root_dir': self.tmp, 'time_step': TIME_STEP,
                     'total_time': total_time},
            'step': {'class': 'ScheduleGenerator', 'scheduled_values': [[0.0], [1.0]],
                     'scheduled_times': [STEP_TIME], 'modes_per_group': 1},
            'data_store': {'class': 'DataStore', 'store_dir': self.tmp, 'create_tn': False,
                           'data_format': 'fits',
                           'inputs': {'input_list': ['res-residual.out_value']}},
        }


class TestDelayUnits(_SimTestCase):
    """Class 1: single sensor, C(z) = g/(z-1) with a delay state in the model (time units)."""

    def _run(self, n_frame, g, kind, delay=0, int_delay=1, dt_model=None):
        """kind 'ssr' (SsrFilter of the delay-integrator model) or 'int' (Integrator)."""
        params = self._base_params(TOTAL_TIME)
        params['residual'] = {'class': 'BaseOperation', 'sub': True,
                              'inputs': {'in_value1': 'step.output',
                                         'in_value2': 'control.out_comm:-1'}}
        params['sensor'] = {'class': 'WindowedIntegration', 'simul_params_ref': 'main',
                            'n_elem': 1, 'dt': n_frame * TIME_STEP, 'update_time_on_dt': True,
                            'inputs': {'input': 'residual.out_value'}}
        if kind == 'int':
            params['control'] = {'class': 'Integrator', 'int_gain': [g], 'delay': int_delay,
                                 'inputs': {'delta_comm': 'sensor.output'}}
        else:
            model = os.path.join(self.tmp, 'model.npz')
            _delay_integrator_model(g).save(model)
            params['control'] = {'class': 'SsrFilter', 'ssr_filter_data_object': model,
                                 'simul_params_ref': 'main', 'delay': delay,
                                 'target_device_idx': -1, 'precision': 0,
                                 'inputs': {'delta_comm': 'sensor.output'}}
            if dt_model is not None:
                params['control']['dt'] = dt_model
        _, res = self._simulate(params)
        return res

    def _ratio(self, n_frame, g, **kw):
        res = self._run(n_frame, g, 'ssr', **kw)
        return _ratio_of(res, int(round(STEP_TIME / TIME_STEP)), N_WINDOW * n_frame)

    def test_a_basic_mode_equals_integrator_delay_1(self):
        """N=1, SsrFilter without dt (basic use, run by the sensor) == Integrator delay 1."""
        res_ssr = self._run(1, 0.5, 'ssr')
        res_int = self._run(1, 0.5, 'int', int_delay=1)
        self.assertGreater(np.max(np.abs(res_int - 1.0)), 0.1)  # the loop acts
        np.testing.assert_allclose(res_ssr, res_int, rtol=0, atol=1e-12)

    def test_b_timed_mode_equals_integrator_delay_1(self):
        """N=4, SsrFilter with dt = 4 ms == Integrator delay 1."""
        res_ssr = self._run(4, 0.5, 'ssr', dt_model=4 * TIME_STEP)
        res_int = self._run(4, 0.5, 'int', int_delay=1)
        self.assertGreater(np.max(np.abs(res_int - 1.0)), 0.1)
        np.testing.assert_allclose(res_ssr, res_int, rtol=0, atol=1e-12)

    def test_c_stability_limit_g_equals_1(self):
        """z^-2: stable at g = 0.9, unstable at g = 1.1, in simulation and from the monodromy."""
        dt = 4 * TIME_STEP
        r_stable = self._ratio(4, 0.9, dt_model=dt)
        r_unstable = self._ratio(4, 1.1, dt_model=dt)
        self.assertLess(r_stable, 0.1)
        self.assertGreater(r_unstable, 10)
        self.assertTrue(_delay_integrator_closed_loop(0.9).is_stable())
        self.assertFalse(_delay_integrator_closed_loop(1.1).is_stable())
        # Roots of z^2 - z + g: modulus sqrt(g) (complex pair for g > 1/4), exactly 1 at g = 1
        for g in (0.5, 0.9, 1.0, 1.1):
            rho = np.max(np.abs(_delay_integrator_closed_loop(g).get_eigenvalues()))
            self.assertAlmostEqual(rho, np.sqrt(g), places=12)

    def test_d_delay_state_and_filter_delay_add_up(self):
        """SsrFilter delay=1 on top of the delay state of the model: z^-3, limit 0.618."""
        dt = 4 * TIME_STEP
        res_ssr = self._run(4, 0.5, 'ssr', delay=1, dt_model=dt)
        res_int = self._run(4, 0.5, 'int', int_delay=2)
        self.assertGreater(np.max(np.abs(res_int - 1.0)), 0.1)
        np.testing.assert_allclose(res_ssr, res_int, rtol=0, atol=1e-12)
        r_div = self._ratio(4, 0.9, delay=1, dt_model=dt)   # stable for z^-2
        r_ok = self._ratio(4, 0.55, delay=1, dt_model=dt)
        self.assertGreater(r_div, 10)
        self.assertLess(r_ok, 0.1)


class TestMultiRatePeriodicLoop(_SimTestCase):
    """Class 2: fast + slow sensor, T = 2, phase = t mod 2."""

    def _run(self, gf, gs, total_time=0.2, shift=0.0):
        """Residual of the YAML loop. shift: start_time of the sensors and of the filter [s]."""
        params = self._base_params(total_time)
        params['residual'] = {'class': 'BaseOperation', 'sub': True,
                              'inputs': {'in_value1': 'step.output',
                                         'in_value2': 'control.out_comm:-1'}}
        params['fast'] = {'class': 'WindowedIntegration', 'simul_params_ref': 'main',
                          'n_elem': 1, 'dt': TIME_STEP, 'start_time': shift,
                          'update_time_on_dt': True,
                          'inputs': {'input': 'residual.out_value'}}
        params['slow'] = {'class': 'WindowedIntegration', 'simul_params_ref': 'main',
                          'n_elem': 1, 'dt': 2 * TIME_STEP, 'start_time': shift,
                          'update_time_on_dt': True,
                          'inputs': {'input': 'residual.out_value'}}
        model = os.path.join(self.tmp, 'model.npz')
        _multirate_model(gf, gs).save(model)
        params['control'] = {'class': 'SsrFilter', 'ssr_filter_data_object': model,
                             'simul_params_ref': 'main', 'start_time': shift,
                             'target_device_idx': -1, 'precision': 0,
                             'inputs': {'delta_comm_list': ['fast.output', 'slow.output']}}
        _, res = self._simulate(params)
        return res

    def _ratio(self, gs, **kw):
        res = self._run(GF, gs, **kw)
        return _ratio_of(res, int(round(STEP_TIME / TIME_STEP)), 40)

    def test_numbers_of_the_docstring(self):
        """Spectral radii of the per-phase matrices and of the monodromy."""
        def rho(M):
            return np.max(np.abs(np.linalg.eigvals(M)))
        A0, A1 = _multirate_closed_loop_matrices(GF, 1.1 * GS_LIMIT)
        self.assertAlmostEqual(rho(A0), 0.60, places=3)
        self.assertAlmostEqual(rho(A1), 0.967, places=3)
        self.assertAlmostEqual(rho(A1 @ A0), 1.136, places=3)
        A0, A1 = _multirate_closed_loop_matrices(GF, GS_LIMIT)
        self.assertAlmostEqual(rho(A1 @ A0), 1.0, places=12)
        # The same through SsrFilterData
        ev = _multirate_closed_loop(GF, 1.1 * GS_LIMIT).get_eigenvalues()
        self.assertAlmostEqual(np.max(np.abs(ev)), 1.136, places=3)

    def test_e_trajectory_matches_recursion(self):
        """Sharp timing check: simulated residual == recursion from the equations."""
        res = self._run(GF, 1.0, total_time=0.100)
        expected = _multirate_recursion(GF, 1.0, len(res), int(round(STEP_TIME / TIME_STEP)))
        # The slow loop acts (not a trivial match of a fast-only loop)
        fast_only = _multirate_recursion(GF, 0.0, len(res), int(round(STEP_TIME / TIME_STEP)))
        self.assertGreater(np.max(np.abs(expected - fast_only)), 0.05)
        np.testing.assert_allclose(res, expected, rtol=0, atol=1e-10)

    def test_f_stability_on_both_sides_of_the_monodromy_limit(self):
        r_stable = self._ratio(0.9 * GS_LIMIT)
        r_unstable = self._ratio(1.1 * GS_LIMIT)
        self.assertLess(r_stable, 0.1)
        self.assertGreater(r_unstable, 10)
        # Per-phase stability is not enough
        gs = 1.1 * GS_LIMIT
        for A in _multirate_closed_loop_matrices(GF, gs):
            self.assertLess(np.max(np.abs(np.linalg.eigvals(A))), 1.0)
        self.assertFalse(_multirate_closed_loop(GF, gs).is_stable())
        self.assertTrue(_multirate_closed_loop(GF, 0.9 * GS_LIMIT).is_stable())

    def test_g_start_time_shift(self):
        """Sensors and filter with start_time 1 ms: frames shifted by one step, same limit."""
        r_stable = self._ratio(0.9 * GS_LIMIT, shift=TIME_STEP)
        r_unstable = self._ratio(1.1 * GS_LIMIT, shift=TIME_STEP)
        self.assertLess(r_stable, 0.1)
        self.assertGreater(r_unstable, 10)


if __name__ == '__main__':
    unittest.main()
