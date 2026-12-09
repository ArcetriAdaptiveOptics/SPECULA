"""
Tests of the general (sparse, periodic, multi-input) SsrFilterData: sparse constructors,
read-only dense properties, from_phases checks, save/restore in all formats (and version 1),
a large block-diagonal system, stability of periodic systems, and the SsrFilter checks.
"""
import specula
specula.init(0)  # Default target device

import os
import tempfile
import time
import unittest

import numpy as np
import scipy.linalg
import scipy.sparse
from astropy.io import fits

from iteras.data_objects.ssr_filter_data import SsrFilterData
from iteras.lib.periodic_sparse_matrix import PeriodicSparseMatrix
from iteras.lib import storage

CPU = -1


def general_system(sparse_A_phase1=False):
    """
    n = 3 states, sensors of 2 and 1 inputs + 1 command input (m = 4), p = 2 outputs, T = 2.
    Sensor 1 (column 2) is not refreshed at phase 0, so B_0 and D_0 have a zero column 2.
    """
    A0 = np.array([[0.5, 0.1, 0.0], [0.0, 0.6, 0.2], [0.3, 0.0, 0.7]])
    A1 = np.array([[0.4, 0.0, 0.1], [0.2, 0.5, 0.0], [0.0, 0.1, 0.9]])
    B0 = np.array([[1.0, 2.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [3.0, 0.0, 0.0, 1.0]])
    B1 = np.array([[1.0, 0.0, 4.0, 0.0], [0.5, 1.0, 1.0, 0.2], [0.0, 2.0, 1.0, 1.0]])
    C0 = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]])
    C1 = np.array([[0.0, 1.0, 1.0], [2.0, 0.0, 0.0]])
    D0 = np.array([[0.1, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.3]])
    D1 = np.array([[0.0, 0.1, 0.5, 0.0], [0.4, 0.0, 0.0, 0.0]])
    dense = {'A': [A0, A1], 'B': [B0, B1], 'C': [C0, C1], 'D': [D0, D1]}
    given = {k: list(v) for k, v in dense.items()}
    if sparse_A_phase1:
        given['A'][1] = scipy.sparse.csr_matrix(A1)
    kwargs = dict(sensor_inputs=[2, 1], command_inputs=1,
                  sensor_schedule=[[True, False], [True, True]])
    return given, dense, kwargs


def integrator_blocks(gain, ff):
    """Expected dense block-diagonal matrices of from_integrator(), computed independently."""
    n = len(gain)
    return {'A': np.diag(ff), 'B': np.diag(gain), 'C': np.eye(n), 'D': np.zeros((n, n))}


class TestSparseConstructors(unittest.TestCase):

    def assert_dense_equal(self, data, expected):
        for name, exp in expected.items():
            np.testing.assert_array_equal(data.to_dense(name), exp, err_msg=name)
            got = getattr(data, name)
            self.assertEqual(got.dtype, np.float64)
            self.assertIsInstance(got, np.ndarray)
            np.testing.assert_array_equal(got, data.to_dense(name))
            self.assertIsInstance(data.to_sparse(name), scipy.sparse.csr_matrix)

    def test_from_integrator(self):
        gain, ff = [0.5, 0.3, 0.2], [0.9, 1.0, 0.95]
        data = SsrFilterData.from_integrator(gain=gain, ff=ff, target_device_idx=CPU)
        self.assert_dense_equal(data, integrator_blocks(gain, ff))

    def test_from_gain(self):
        gain = [1, 2, 3]
        data = SsrFilterData.from_gain(gain, target_device_idx=CPU)
        n = len(gain)
        expected = {'A': np.zeros((n, n)), 'B': np.zeros((n, n)), 'C': np.zeros((n, n)),
                    'D': np.diag(gain).astype(float)}
        self.assert_dense_equal(data, expected)

    def test_list_mixed_block_sizes(self):
        A1, B1, C1, D1 = np.array([[0.8]]), np.array([[0.2]]), np.array([[1.0]]), np.array([[0.1]])
        A2 = np.array([[0.5, 0.1], [0.0, 0.7]])
        B2 = np.array([[1.0], [0.5]])
        C2 = np.array([[2.0, 3.0]])
        D2 = np.array([[0.4]])
        data = SsrFilterData([A1, A2], [B1, B2], [C1, C2], [D1, D2], target_device_idx=CPU)
        expected = {'A': scipy.linalg.block_diag(A1, A2), 'B': scipy.linalg.block_diag(B1, B2),
                    'C': scipy.linalg.block_diag(C1, C2), 'D': scipy.linalg.block_diag(D1, D2)}
        self.assertEqual(data.total_states, 3)
        self.assertEqual(data.nfilter, 2)
        self.assert_dense_equal(data, expected)

    def test_n_modes(self):
        A1, B1, C1, D1 = np.array([[0.8]]), np.array([[0.2]]), np.array([[1.0]]), np.array([[0.1]])
        A2 = np.array([[0.5, 0.1], [0.0, 0.7]])
        B2 = np.array([[1.0], [0.5]])
        C2 = np.array([[2.0, 3.0]])
        D2 = np.array([[0.4]])
        data = SsrFilterData([A1, A2], [B1, B2], [C1, C2], [D1, D2], n_modes=[2, 3],
                             target_device_idx=CPU)
        As, Bs, Cs, Ds = [A1] * 2 + [A2] * 3, [B1] * 2 + [B2] * 3, [C1] * 2 + [C2] * 3, [D1] * 2 + [D2] * 3
        expected = {'A': scipy.linalg.block_diag(*As), 'B': scipy.linalg.block_diag(*Bs),
                    'C': scipy.linalg.block_diag(*Cs), 'D': scipy.linalg.block_diag(*Ds)}
        self.assertEqual(data.nfilter, 5)
        self.assertEqual(data.total_states, 2 * 1 + 3 * 2)
        self.assert_dense_equal(data, expected)

    def test_n_modes_template_count_must_match(self):
        """A, B, C, D need one template per group of modes (as IirFilterData)."""
        def templates(nB=2):
            A = [np.array([[0.5]]), np.array([[0.9]])]
            B = [np.array([[1.0]]), np.array([[2.0]]), np.array([[3.0]])][:nB]
            C = [np.array([[1.0]]), np.array([[1.5]])]
            D = [np.array([[0.1]]), np.array([[0.2]])]
            return A, B, C, D

        # Shorter n_modes: the extra templates used to be silently ignored
        with self.assertRaisesRegex(ValueError, "n_modes has"):
            SsrFilterData(*templates(), n_modes=[2], target_device_idx=CPU)
        # Longer n_modes: used to fail with an incidental IndexError
        with self.assertRaisesRegex(ValueError, "n_modes has"):
            SsrFilterData(*templates(), n_modes=[2, 3, 1], target_device_idx=CPU)
        # Only one matrix with a different number of templates: the message names it
        with self.assertRaisesRegex(ValueError, r"n_modes has 2 groups, B has 3"):
            SsrFilterData(*templates(nB=3), n_modes=[2, 3], target_device_idx=CPU)

        # Matching lengths are accepted
        A, B, C, D = templates()
        data = SsrFilterData(A, B, C, D, n_modes=[2, 3], target_device_idx=CPU)
        self.assertEqual(data.nfilter, 5)
        np.testing.assert_array_equal(
            data.A, scipy.linalg.block_diag(*([A[0]] * 2 + [A[1]] * 3)))


class TestReadOnlyAndAccess(unittest.TestCase):

    def test_properties_read_only(self):
        data = SsrFilterData.from_integrator([0.5, 0.3], target_device_idx=CPU)
        with self.assertRaises(ValueError):
            data.A[0, 0] = 1
        with self.assertRaises(AttributeError):
            data.A = np.eye(2)
        np.testing.assert_array_equal(data.A, np.eye(2))

    def test_periodic_access(self):
        A0, A1 = np.array([[0.5]]), np.array([[0.25]])
        data = SsrFilterData.from_phases([A0, A1], np.eye(1), np.eye(1), np.zeros((1, 1)),
                                         target_device_idx=CPU)
        self.assertEqual(data.n_phases, 2)
        with self.assertRaises(ValueError):
            data.A
        np.testing.assert_array_equal(data.to_dense('A', 1), A1)
        np.testing.assert_array_equal(data.to_dense('A', 0), A0)
        with self.assertRaises(ValueError):
            data.to_dense('E')
        with self.assertRaises(ValueError):
            data.to_dense('A', 2)
        with self.assertRaises(ValueError):
            data.to_sparse('A', -1)


class TestToSparseIsACopy(unittest.TestCase):

    def test_editing_returned_matrix_does_not_change_model(self):
        # B_0 has an exact zero in the column of sensor 1 (not refreshed at phase 0), but the slot
        # exists in the common pattern because B_1 is non-zero there.
        given, dense, kwargs = general_system()
        data = SsrFilterData.from_phases(given['A'], given['B'], given['C'], given['D'],
                                         target_device_idx=CPU, **kwargs)
        before = [data.to_dense('B', t).copy() for t in range(2)]
        self.assertEqual(before[0][0, 2], 0.0)
        self.assertNotEqual(before[1][0, 2], 0.0)

        M = data.to_sparse('B', 0)
        M.data[:] = 99.0
        M.indices[:] = 0
        M.indptr[:] = 0

        for t in range(2):
            np.testing.assert_array_equal(data.to_dense('B', t), before[t])
            np.testing.assert_array_equal(data.to_sparse('B', t).toarray(), before[t])
        np.testing.assert_array_equal(data.to_dense('B', 0), dense['B'][0])
        np.testing.assert_array_equal(data.to_dense('B', 1), dense['B'][1])


class TestFromPhasesMetadata(unittest.TestCase):

    def build(self, mutate=None, **overrides):
        given, dense, kwargs = general_system()
        kwargs.update(overrides)
        if mutate is not None:
            mutate(given)
        return SsrFilterData.from_phases(given['A'], given['B'], given['C'], given['D'],
                                         target_device_idx=CPU, **kwargs)

    def test_defaults(self):
        data = SsrFilterData.from_phases(np.array([[0.5]]), np.array([[1.0]]), np.array([[1.0]]),
                                         np.array([[0.0]]), target_device_idx=CPU)
        self.assertFalse(data.output_uses_new_state)
        self.assertEqual(data.n_phases, 1)
        self.assertEqual(data.sensor_inputs, [1])
        self.assertEqual(data.command_inputs, 0)
        np.testing.assert_array_equal(data.sensor_schedule, [[True]])

    def test_legacy_constructors_use_new_state(self):
        self.assertTrue(SsrFilterData.from_integrator([0.5], target_device_idx=CPU).output_uses_new_state)
        self.assertTrue(SsrFilterData.from_gain([0.5], target_device_idx=CPU).output_uses_new_state)
        d = SsrFilterData([np.array([[0.5]])], [np.array([[1.0]])], [np.array([[1.0]])],
                          [np.array([[0.0]])], target_device_idx=CPU)
        self.assertTrue(d.output_uses_new_state)

    def test_positional_args_follow_upstream_signature(self):
        # (A, B, C, D, n_modes, target_device_idx, precision): output_uses_new_state is keyword-only
        d = SsrFilterData([0.5], [1.0], [1.0], [0.0], None, CPU, 1)
        self.assertEqual(d.target_device_idx, CPU)
        self.assertEqual(d.precision, 1)
        self.assertEqual(d.dtype, np.float32)
        self.assertTrue(d.output_uses_new_state)
        with self.assertRaises(TypeError):
            SsrFilterData([0.5], [1.0], [1.0], [0.0], None, CPU, 1, False)

    def test_general_system_accepted(self):
        data = self.build()
        self.assertEqual((data.total_states, data.n_inputs, data.n_outputs, data.n_phases), (3, 4, 2, 2))
        self.assertEqual(data.sensor_inputs, [2, 1])
        self.assertEqual(data.command_inputs, 1)
        self.assertEqual(data.n_sensors, 2)
        np.testing.assert_array_equal(data.sensor_schedule, [[True, False], [True, True]])

    def test_nonzero_unrefreshed_sensor_columns_rejected(self):
        def set_B(g):
            g['B'][0] = g['B'][0].copy()
            g['B'][0][1, 2] = 1e-3
        def set_D(g):
            g['D'][0] = g['D'][0].copy()
            g['D'][0][0, 2] = 1e-3
        with self.assertRaises(ValueError):
            self.build(mutate=set_B)
        with self.assertRaises(ValueError):
            self.build(mutate=set_D)

    def test_bad_schedule_shape(self):
        with self.assertRaises(ValueError):
            self.build(sensor_schedule=[[True, True, True], [True, True, True]])
        with self.assertRaises(ValueError):
            self.build(sensor_schedule=[[True, True]])

    def test_inputs_not_summing_to_m(self):
        with self.assertRaises(ValueError):
            self.build(sensor_inputs=[2, 2], command_inputs=1)
        with self.assertRaises(ValueError):
            self.build(sensor_inputs=[2, 1], command_inputs=0)

    def test_phase_counts(self):
        I, Z = np.eye(2), np.zeros((2, 2))
        # 1 phase or T phases are fine
        d = SsrFilterData.from_phases([0.5 * I, 0.4 * I], I, [I, I], Z, target_device_idx=CPU)
        self.assertEqual(d.n_phases, 2)
        with self.assertRaises(ValueError):
            SsrFilterData.from_phases([I, I], [I, I, I], I, Z, target_device_idx=CPU)


class TestNfilterAndInputChecks(unittest.TestCase):

    def test_nfilter_square_is_number_of_gains(self):
        data = SsrFilterData.from_integrator([0.5, 0.3, 0.2], target_device_idx=CPU)
        self.assertEqual(data.n_inputs, data.n_outputs)
        self.assertEqual(data.nfilter, 3)

    def test_nfilter_non_square_raises(self):
        given, _, kwargs = general_system()
        data = SsrFilterData.from_phases(given['A'], given['B'], given['C'], given['D'],
                                         target_device_idx=CPU, **kwargs)
        self.assertEqual((data.n_inputs, data.n_outputs), (4, 2))
        with self.assertRaises(ValueError):
            data.nfilter

    def test_nested_list_matrix_rejected(self):
        A = [np.eye(2), 0.5 * np.eye(2)]
        B, C = np.eye(2), np.eye(2)
        with self.assertRaisesRegex(ValueError, 'nested list'):
            SsrFilterData.from_phases(A, B, C, [[1.0, 2.0], [3.0, 4.0]], target_device_idx=CPU)

    def test_1d_phase_rejected(self):
        A, B, C = np.eye(2), np.eye(2), np.eye(2)
        with self.assertRaises(ValueError):
            SsrFilterData.from_phases(A, B, C, np.array([1.0, 2.0]), target_device_idx=CPU)
        with self.assertRaises(ValueError):
            SsrFilterData.from_phases(A, B, C, [np.array([1.0, 2.0])], target_device_idx=CPU)

    def test_2d_numpy_matrix_not_in_list_accepted(self):
        D = np.array([[1.0, 2.0], [3.0, 4.0]])
        data = SsrFilterData.from_phases([np.eye(2), 0.5 * np.eye(2)], np.eye(2), np.eye(2), D,
                                         target_device_idx=CPU)
        self.assertEqual(data.n_phases, 2)
        for t in range(2):
            np.testing.assert_array_equal(data.to_dense('D', t), D)

    def build_sensors(self, m=2, **kwargs):
        return SsrFilterData.from_phases(0.5 * np.eye(1), np.ones((1, m)), np.ones((1, 1)),
                                         np.zeros((1, m)), target_device_idx=CPU, **kwargs)

    def test_empty_sensor_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.build_sensors(sensor_inputs=[])

    def test_sensor_block_of_size_zero_rejected(self):
        with self.assertRaises(ValueError):
            self.build_sensors(sensor_inputs=[0, 2])

    def test_no_sensor_left_rejected(self):
        # All the inputs are command inputs and sensor_inputs=None: no sensor remains
        with self.assertRaises(ValueError):
            self.build_sensors(m=2, command_inputs=2)

    def test_valid_sensor_split_accepted(self):
        data = self.build_sensors(m=2, sensor_inputs=[1, 1])
        self.assertEqual(data.n_sensors, 2)
        data = self.build_sensors(m=2, command_inputs=1)
        self.assertEqual(data.sensor_inputs, [1])


class TestZeroStateSystem(unittest.TestCase):
    """Pure feedthrough y = D u, with no state."""

    D = np.array([[1.0, 2.0], [3.0, 4.0]])

    def build(self):
        return SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0)),
                                         self.D, target_device_idx=CPU)

    def test_properties(self):
        data = self.build()
        self.assertEqual(data.total_states, 0)
        self.assertEqual((data.n_inputs, data.n_outputs, data.n_phases), (2, 2, 1))
        self.assertEqual(data.state_blocks(), [])
        ev = data.get_eigenvalues()
        self.assertEqual(ev.dtype, np.complex128)
        self.assertEqual(ev.shape, (0,))
        self.assertTrue(data.is_stable())  # vacuously
        np.testing.assert_array_equal(data.to_dense('D'), self.D)
        self.assertEqual(data.to_dense('A').shape, (0, 0))

    def round_trip(self, ext):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'zero' + ext)
            self.build().save(path)
            restored = SsrFilterData.restore(path, target_device_idx=CPU)
        self.assertEqual(restored.total_states, 0)
        self.assertEqual(restored.get_eigenvalues().shape, (0,))
        np.testing.assert_array_equal(restored.to_dense('D'), self.D)
        self.assertEqual(restored.to_dense('B').shape, (0, 2))
        self.assertEqual(restored.to_dense('C').shape, (2, 0))

    def test_round_trip_npz(self):
        self.round_trip('.npz')

    def test_round_trip_other_formats(self):
        for ext in ('.fits', '.npy', '.h5'):
            with self.subTest(ext=ext):
                self.round_trip(ext)


class TestSaveRestore(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def assert_same(self, a, b):
        self.assertEqual(a.n_phases, b.n_phases)
        self.assertEqual(a.output_uses_new_state, b.output_uses_new_state)
        self.assertEqual(a.sensor_inputs, b.sensor_inputs)
        self.assertEqual(a.command_inputs, b.command_inputs)
        np.testing.assert_array_equal(a.sensor_schedule, b.sensor_schedule)
        for name in 'ABCD':
            for t in range(a.n_phases):
                np.testing.assert_array_equal(a.to_dense(name, t), b.to_dense(name, t),
                                              err_msg=f'{name} phase {t}')

    def round_trip(self, data, ext):
        path = os.path.join(self.dir, 'ssr' + ext)
        data.save(path)
        with storage.read_object(path) as f:
            hdr = f.header
            self.assertEqual(hdr['VERSION'], 2)
            # NFILTER only for as many outputs as inputs (filters with one input and one output)
            if hdr['NINPUTS'] == hdr['NOUTPUTS']:
                self.assertEqual(hdr['NFILTER'], hdr['NINPUTS'])
            else:
                self.assertNotIn('NFILTER', hdr)
        self.assert_same(data, SsrFilterData.restore(path, target_device_idx=CPU))

    def test_general_system(self):
        given, _, kwargs = general_system(sparse_A_phase1=True)
        data = SsrFilterData.from_phases(given['A'], given['B'], given['C'], given['D'],
                                         output_uses_new_state=True, target_device_idx=CPU, **kwargs)
        for ext in ('.fits', '.npz', '.npy', '.h5'):
            with self.subTest(ext=ext):
                self.round_trip(data, ext)

    def test_restore_non_square_system(self):
        given, _, kwargs = general_system()
        data = SsrFilterData.from_phases(given['A'], given['B'], given['C'], given['D'],
                                         target_device_idx=CPU, **kwargs)
        for ext in ('.fits', '.npz', '.npy', '.h5'):
            with self.subTest(ext=ext):
                path = os.path.join(self.dir, 'nonsq' + ext)
                data.save(path)
                restored = SsrFilterData.restore(path, target_device_idx=CPU)
                self.assertEqual(restored.n_outputs, 2)
                self.assertEqual(restored.n_inputs, 4)
                with self.assertRaises(ValueError):
                    restored.nfilter

    def test_legacy_integrator(self):
        data = SsrFilterData.from_integrator([0.5, 0.3, 0.2], ff=[0.9, 1.0, 0.95], target_device_idx=CPU)
        for ext in ('.fits', '.npz', '.npy', '.h5'):
            with self.subTest(ext=ext):
                self.round_trip(data, ext)
                self.assertTrue(SsrFilterData.restore(os.path.join(self.dir, 'ssr' + ext),
                                                      target_device_idx=CPU).output_uses_new_state)

    def test_version_1_files(self):
        exp = integrator_blocks([0.5, 0.3], [0.9, 1.0])
        for ext in ('.fits', '.npz'):
            with self.subTest(ext=ext):
                path = os.path.join(self.dir, 'v1' + ext)
                hdr = fits.Header()
                hdr['VERSION'] = 1
                hdr['NFILTER'] = 2
                hdr['NSTATES'] = 2
                storage.write_object(path, hdr, {k.lower(): v for k, v in exp.items()})
                data = SsrFilterData.restore(path, target_device_idx=CPU)
                for name in 'ABCD':
                    np.testing.assert_array_equal(data.to_dense(name), exp[name])
                self.assertEqual(data.n_phases, 1)
                self.assertTrue(data.output_uses_new_state)

    def test_unknown_version(self):
        for ext in ('.fits', '.npz'):
            with self.subTest(ext=ext):
                path = os.path.join(self.dir, 'v3' + ext)
                hdr = fits.Header()
                hdr['VERSION'] = 3
                storage.write_object(path, hdr, {'a': np.eye(2)})
                with self.assertRaises(ValueError):
                    SsrFilterData.restore(path, target_device_idx=CPU)


def chain_filters(n_filters, n_states=20):
    """Filter i: A = 0.1 I + 0.5 on the subdiagonal, B and C ones, D = 0."""
    A = 0.1 * np.eye(n_states) + 0.5 * np.eye(n_states, k=-1)
    B = np.ones((n_states, 1))
    C = np.ones((1, n_states))
    D = np.zeros((1, 1))
    return [A] * n_filters, [B] * n_filters, [C] * n_filters, [D] * n_filters


class TestLargeSystem(unittest.TestCase):

    def test_1000_filters_of_20_states(self):
        t0 = time.perf_counter()
        data = SsrFilterData(*chain_filters(1000), target_device_idx=CPU)
        self.assertEqual(data.total_states, 20000)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'big.fits')
            data.save(path)
            # Dense A alone would be 20000^2 * 8 bytes = 3.2 GB
            self.assertLess(os.path.getsize(path), 5e6)
            restored = SsrFilterData.restore(path, target_device_idx=CPU)
        self.assertLess(time.perf_counter() - t0, 10)
        diff = data.to_sparse('A') - restored.to_sparse('A')
        self.assertEqual(diff.nnz, 0)
        self.assertEqual(restored.to_sparse('B').nnz, data.to_sparse('B').nnz)

    def test_blocks_and_eigenvalues(self):
        data = SsrFilterData(*chain_filters(200), target_device_idx=CPU)
        # Lower bidiagonal A_i has no cycle but the self loops: every state is its own block
        blocks = data.state_blocks()
        self.assertEqual(len(blocks), 200 * 20)
        self.assertTrue(all(b.size == 1 for b in blocks))
        ev = data.get_eigenvalues()
        self.assertEqual(ev.dtype, np.complex128)
        self.assertEqual(ev.shape, (4000,))
        np.testing.assert_allclose(ev, 0.1, atol=1e-14)
        self.assertTrue(data.is_stable())

    def test_eigenvalues_1000_filters_of_20_states(self):
        data = SsrFilterData(*chain_filters(1000), target_device_idx=CPU)
        t0 = time.perf_counter()
        ev = data.get_eigenvalues()
        elapsed = time.perf_counter() - t0
        print(f"\nget_eigenvalues, T=1, 20000 states: {elapsed:.3f} s")
        self.assertEqual(ev.dtype, np.complex128)
        self.assertEqual(ev.shape, (20000,))
        np.testing.assert_allclose(ev, 0.1, rtol=1e-12, atol=0)
        self.assertTrue(data.is_stable())

    def periodic_chain(self, scales):
        """1000 filters of 20 states, phase t has A = scales[t] * (0.1 I + 0.5 subdiagonal)."""
        A1, B1, C1, D1 = (m[0] for m in chain_filters(1))
        blk = lambda M: scipy.sparse.block_diag([M] * 1000, format='csr')
        A = [scipy.sparse.csr_matrix(s * blk(A1)) for s in scales]
        return SsrFilterData.from_phases(A, blk(B1), blk(C1), blk(D1), target_device_idx=CPU)

    def check_periodic_eigenvalues(self, scales, label):
        data = self.periodic_chain(scales)
        self.assertEqual(data.n_phases, len(scales))
        self.assertEqual(data.total_states, 20000)
        t0 = time.perf_counter()
        ev = data.get_eigenvalues()
        elapsed = time.perf_counter() - t0
        print(f"\nget_eigenvalues, T={len(scales)} ({label}), 20000 states: {elapsed:.3f} s")
        # Each state is its own block: the monodromy of a 1-state block is the product
        # of the diagonal values 0.1 * scale_t over the period
        expected = np.prod(0.1 * np.asarray(scales))
        self.assertEqual(ev.shape, (20000,))
        np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=0)
        self.assertTrue(data.is_stable())
        self.assertLess(elapsed, 2.0)

    def test_eigenvalues_periodic_T10_all_equal(self):
        self.check_periodic_eigenvalues([1.0] * 10, 'equal phases')  # 0.1**10

    def test_eigenvalues_periodic_T10_alternating(self):
        self.check_periodic_eigenvalues([1.0, 0.5] * 5, 'A, 0.5 A alternating')  # (0.1 * 0.05)**5

    def test_state_blocks_count_1000_filters(self):
        data = SsrFilterData(*chain_filters(1000), target_device_idx=CPU)
        self.assertEqual(len(data.state_blocks()), 20000)


def spectral_radius(ev):
    return np.max(np.abs(ev))


class TestPeriodicStability(unittest.TestCase):

    def periodic(self, A_list):
        n = A_list[0].shape[0]
        return SsrFilterData.from_phases(A_list, np.eye(n), np.eye(n), np.zeros((n, n)),
                                         target_device_idx=CPU)

    def test_stable_phases_unstable_monodromy(self):
        A0 = np.array([[0.5, 2.0], [0.0, 0.5]])
        A1 = np.array([[0.5, 0.0], [2.0, 0.5]])
        for A in (A0, A1):
            np.testing.assert_allclose(np.abs(np.linalg.eigvals(A)), 0.5)
        data = self.periodic([A0, A1])
        np.testing.assert_allclose(A1 @ A0, [[0.25, 1.0], [1.0, 4.25]])
        expected = (4.5 + np.sqrt(4.5 ** 2 - 4 * 0.0625)) / 2  # trace 4.5, det 0.0625
        ev = data.get_eigenvalues()
        self.assertAlmostEqual(spectral_radius(ev), expected, places=12)
        self.assertAlmostEqual(expected, 4.48607, places=5)
        self.assertEqual(len(data.state_blocks()), 1)
        self.assertFalse(data.is_stable())

    def test_unstable_phases_stable_monodromy(self):
        data = self.periodic([np.diag([2.0, 0.0]), np.diag([0.0, 2.0])])
        np.testing.assert_allclose(data.get_eigenvalues(), 0, atol=1e-15)
        blocks = data.state_blocks()
        self.assertEqual(sorted(len(b) for b in blocks), [1, 1])
        self.assertTrue(data.is_stable())

    def test_integrator_strict_test(self):
        pure = SsrFilterData.from_integrator([0.5], ff=1.0, target_device_idx=CPU)
        leaky = SsrFilterData.from_integrator([0.5], ff=0.99, target_device_idx=CPU)
        self.assertFalse(pure.is_stable())
        self.assertTrue(leaky.is_stable())

    def test_blockwise_equals_dense(self):
        n = 80
        rng = np.random.default_rng(1234)
        mats = [2 * scipy.sparse.random(n, n, density=0.015, format='csr', random_state=rng)
                for _ in range(3)]
        data = SsrFilterData.from_phases(mats, np.eye(n), np.eye(n), np.zeros((n, n)),
                                         target_device_idx=CPU)
        self.assertGreater(len(data.state_blocks()), 1)
        dense = [m.toarray() for m in mats]
        phi = dense[2] @ dense[1] @ dense[0]
        ev = data.get_eigenvalues()
        ev_dense = np.linalg.eigvals(phi)
        self.assertEqual(ev.shape, (n,))
        rho = spectral_radius(ev_dense)
        self.assertGreater(rho, 0)
        self.assertAlmostEqual(spectral_radius(ev) / rho, 1.0, delta=1e-10)
        # Sum of the eigenvalues = trace of the monodromy matrix
        trace = np.trace(phi)
        scale = max(abs(trace), 1.0)
        self.assertLess(abs(ev.sum() - trace) / scale, 1e-10)
        self.assertLess(abs(ev_dense.sum() - ev.sum()) / scale, 1e-10)

    def test_chain(self):
        n = 5
        A = 0.9 * np.eye(n) + np.eye(n, k=-1)
        data = SsrFilterData.from_phases(A, np.eye(n), np.eye(n), np.zeros((n, n)),
                                         target_device_idx=CPU)
        self.assertEqual(len(data.state_blocks()), n)
        ev = data.get_eigenvalues()
        self.assertEqual(ev.dtype, np.complex128)
        self.assertEqual(len(ev), data.total_states)
        np.testing.assert_allclose(ev, 0.9, atol=1e-14)
        self.assertTrue(data.is_stable())


class TestSsrFilterChecks(unittest.TestCase):

    def make(self, data, **kwargs):
        from iteras.processing_objects.ssr_filter import SsrFilter
        return SsrFilter(data, target_device_idx=CPU, **kwargs)

    def test_rejects_unsupported_systems(self):
        I, Z = np.eye(1), np.zeros((1, 1))
        periodic = SsrFilterData.from_phases([0.5 * I, 0.4 * I], I, I, Z, target_device_idx=CPU)
        two_sensors = SsrFilterData.from_phases(0.5 * I, np.ones((1, 2)), I, np.zeros((1, 2)),
                                                sensor_inputs=[1, 1], target_device_idx=CPU)
        with_command = SsrFilterData.from_phases(0.5 * I, np.ones((1, 2)), I, np.zeros((1, 2)),
                                                 sensor_inputs=[1], command_inputs=1,
                                                 target_device_idx=CPU)
        for name, data in (('periodic', periodic), ('two sensors', two_sensors),
                           ('command input', with_command)):
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    self.make(data)

    def test_output_uses_new_state_inherited(self):
        legacy = SsrFilterData.from_integrator([0.5], target_device_idx=CPU)
        I, Z = np.eye(1), np.zeros((1, 1))
        general = SsrFilterData.from_phases(0.5 * I, I, I, Z, target_device_idx=CPU)
        with self.assertNoLogs('iteras.SsrFilter', level='WARNING'):
            self.assertTrue(self.make(legacy).output_uses_new_state)
            self.assertFalse(self.make(general).output_uses_new_state)
            # An explicit value equal to the model: no warning
            self.assertTrue(self.make(legacy, output_uses_new_state=True).output_uses_new_state)
            self.assertFalse(self.make(general, output_uses_new_state=False).output_uses_new_state)

    def test_output_uses_new_state_override_warns(self):
        legacy = SsrFilterData.from_integrator([0.5], target_device_idx=CPU)
        with self.assertLogs('iteras.SsrFilter', level='WARNING') as cm:
            filt = self.make(legacy, output_uses_new_state=False)
        self.assertFalse(filt.output_uses_new_state)
        self.assertEqual(len(cm.records), 1)
        self.assertIn('overrides', cm.output[0])
        # The data object is not changed
        self.assertTrue(legacy.output_uses_new_state)

    def test_internal_matrices_writable_double_precision(self):
        one = [np.array([[1.0]])]
        data = SsrFilterData(one * 2, [np.array([[0.5]])] * 2, one * 2, [np.array([[0.0]])] * 2,
                             target_device_idx=CPU, precision=0)
        filt = self.make(data, precision=0)
        self.assertTrue(filt._A.flags.writeable)
        filt._A[0, 0] = 7.0
        self.assertEqual(filt._A[0, 0], 7.0)
        # Own copy: the data object is unchanged
        self.assertEqual(data.A[0, 0], 1.0)


class TestMimoFilter(unittest.TestCase):
    """SsrFilter with n_outputs != n_inputs: u has 2 elements, y and out_comm 3."""

    K = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    D = np.array([[1.0, 0.5], [0.0, -2.0], [3.0, 1.0]])
    U = np.array([0.5, -1.0])

    def integrator(self, **kwargs):
        data = SsrFilterData.from_phases(np.eye(3), self.K, np.eye(3), np.zeros((3, 2)),
                                         output_uses_new_state=kwargs.pop('data_new_state', True),
                                         target_device_idx=CPU)
        return data

    @staticmethod
    def drive(filt, inputs, gain_mod=None):
        """Feed inputs[k] at step k = 1, 2, ...; return out_comm and out_comm_no_delay, one row per step."""
        from iteras.base_value import BaseValue
        inp = BaseValue(value=np.zeros(len(inputs[0])), target_device_idx=CPU)
        filt.inputs['delta_comm'].set(inp)
        if gain_mod is not None:
            gm = BaseValue(value=np.atleast_1d(np.asarray(gain_mod, dtype=float)), target_device_idx=CPU)
            filt.inputs['gain_mod'].set(gm)
        filt.setup()
        out, out_no_delay = [], []
        for k, u in enumerate(inputs, start=1):
            inp.value = np.asarray(u, dtype=float).copy()
            inp.generation_time = k
            if gain_mod is not None:
                gm.generation_time = k
            filt.check_ready(k)
            filt.trigger()
            filt.post_trigger()
            out.append(np.array(filt.out_comm.value))
            out_no_delay.append(np.array(filt.out_comm_no_delay.value))
        return np.array(out), np.array(out_no_delay)

    def make(self, data, **kwargs):
        from iteras.processing_objects.ssr_filter import SsrFilter
        return SsrFilter(data, target_device_idx=CPU, precision=0, **kwargs)

    def test_sizes(self):
        filt = self.make(self.integrator())
        self.assertEqual(filt.out_comm.value.shape, (3,))
        self.assertEqual(filt.out_comm_no_delay.value.shape, (3,))
        self.assertEqual(filt.output_buffer.shape[0], 3)
        out, out_nd = self.drive(filt, [self.U])
        self.assertEqual(out.shape, (1, 3))
        self.assertEqual(filt.delta_comm.shape, (2,))
        self.assertEqual(filt._gain_mod.shape, (2,))

    def test_integrator_new_state(self):
        out, out_nd = self.drive(self.make(self.integrator(), output_uses_new_state=True), [self.U] * 4)
        expected = np.array([k * self.K @ self.U for k in range(1, 5)])
        np.testing.assert_allclose(out, expected, atol=1e-14)
        np.testing.assert_allclose(out_nd, expected, atol=1e-14)

    def test_integrator_old_state(self):
        filt = self.make(self.integrator(data_new_state=False), output_uses_new_state=False)
        out, _ = self.drive(filt, [self.U] * 4)
        expected = np.array([(k - 1) * self.K @ self.U for k in range(1, 5)])
        np.testing.assert_allclose(out, expected, atol=1e-14)

    def test_static_gain_follows_input(self):
        data = SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((3, 0)),
                                         self.D, target_device_idx=CPU)
        inputs = [[0.5, -1.0], [2.0, 0.0], [-1.0, 3.0], [0.0, 0.0]]
        out, _ = self.drive(self.make(data), inputs)
        np.testing.assert_allclose(out, np.array(inputs) @ self.D.T, atol=1e-14)

    def test_integer_delay(self):
        out, out_nd = self.drive(self.make(self.integrator(), delay=2), [self.U] * 5)
        direct = np.array([k * self.K @ self.U for k in range(1, 6)])
        np.testing.assert_allclose(out_nd, direct, atol=1e-14)
        np.testing.assert_array_equal(out[:2], 0)
        for k in range(3, 6):
            np.testing.assert_allclose(out[k - 1], (k - 2) * self.K @ self.U, atol=1e-14)

    def test_gain_mod_acts_on_inputs(self):
        out, _ = self.drive(self.make(self.integrator()), [self.U], gain_mod=[2.0, 0.0])
        np.testing.assert_allclose(out[0], self.K @ (np.array([2.0, 0.0]) * self.U), atol=1e-14)

    def test_scalar_gain_mod(self):
        out, _ = self.drive(self.make(self.integrator()), [self.U], gain_mod=0.5)
        np.testing.assert_allclose(out[0], 0.5 * self.K @ self.U, atol=1e-14)

    def test_gain_mod_of_output_size_rejected(self):
        with self.assertRaisesRegex(ValueError, '2 inputs'):
            self.drive(self.make(self.integrator()), [self.U], gain_mod=[1.0, 1.0, 1.0])

    def test_delta_comm_of_output_size_rejected(self):
        with self.assertRaisesRegex(ValueError, 'delta_comm has size 3.*2 inputs'):
            self.drive(self.make(self.integrator()), [[1.0, 2.0, 3.0]])

    def test_square_filter_equals_explicit_recursion(self):
        gain, ff = np.array([0.5, 0.3]), np.array([0.9, 1.0])
        filt = self.make(SsrFilterData.from_integrator(gain, ff, target_device_idx=CPU))
        rng = np.random.default_rng(0)
        inputs = rng.standard_normal((5, 2))
        out, _ = self.drive(filt, inputs)
        x, expected = np.zeros(2), []
        for u in inputs:
            x = ff * x + gain * u
            expected.append(x.copy())
        np.testing.assert_allclose(out, expected, atol=1e-14)

    def test_square_filter_equals_iir_integrator(self):
        from iteras.processing_objects.iir_filter import IirFilter
        from iteras.data_objects.iir_filter_data import IirFilterData
        gain = 0.5
        rng = np.random.default_rng(1)
        inputs = rng.standard_normal((5, 2))
        iir_data = IirFilterData(ordnum=[2, 2], ordden=[2, 2], num=[[0.0, gain]] * 2,
                                 den=[[-1.0, 1.0]] * 2, target_device_idx=CPU)
        iir = IirFilter(iir_data, target_device_idx=CPU, precision=0)
        ssr = self.make(SsrFilterData.from_integrator([gain, gain], target_device_idx=CPU))
        np.testing.assert_allclose(self.drive(ssr, inputs)[0], self.drive(iir, inputs)[0], atol=1e-14)


class TestPeriodicSparseMatrixValidation(unittest.TestCase):

    def test_indptr_not_starting_at_zero(self):
        with self.assertRaises(ValueError):
            PeriodicSparseMatrix((2, 2), [1, 1, 2], [0, 1], np.ones((1, 2)))

    def test_indptr_decreasing(self):
        with self.assertRaises(ValueError):
            PeriodicSparseMatrix((3, 3), [0, 2, 1, 2], [0, 1], np.ones((1, 2)))

    def test_column_index_out_of_range(self):
        with self.assertRaises(ValueError):
            PeriodicSparseMatrix((2, 2), [0, 1, 2], [0, 2], np.ones((1, 2)))
        with self.assertRaises(ValueError):
            PeriodicSparseMatrix((2, 2), [0, 1, 2], [0, -1], np.ones((1, 2)))

    def test_zero_phases_rejected(self):
        with self.assertRaises(ValueError):
            PeriodicSparseMatrix((2, 2), [0, 1, 2], [0, 1], np.zeros((0, 2)))

    def test_from_matrices_empty_list_rejected(self):
        with self.assertRaises(ValueError):
            PeriodicSparseMatrix.from_matrices([])

    def test_valid(self):
        m = PeriodicSparseMatrix((2, 2), [0, 1, 2], [1, 0], np.array([[1.0, 2.0], [3.0, 4.0]]))
        self.assertEqual(m.n_phases, 2)
        np.testing.assert_array_equal(m.to_dense(1), [[0, 3.0], [4.0, 0]])


if __name__ == '__main__':
    unittest.main()
