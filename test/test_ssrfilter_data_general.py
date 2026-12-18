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
from unittest import mock

import numpy as np
import scipy.linalg
import scipy.sparse
from astropy.io import fits

from iteras.data_objects.ssr_filter_data import SsrFilterData
from iteras.lib.periodic_sparse_matrix import PeriodicSparseMatrix
from iteras.lib import storage
from iteras.lib.graph_matmul import SparseColumns
from specula import cpuArray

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
        ev = data.get_eigenvalues()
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
        # A command input and several sensors (T = 1): basic use, run by the sensors,
        # without simul_params; with dt they need the loop time step
        from iteras.data_objects.sim_params import SimParams
        simul_params = SimParams(time_step=0.001, total_time=1.0)
        for data in (with_command, two_sensors):
            self.assertFalse(self.make(data)._timed)
            with self.assertRaisesRegex(ValueError, 'simul_params'):
                self.make(data, dt=0.001)
            self.assertTrue(self.make(data, simul_params=simul_params, dt=0.001)._timed)
        # A periodic model is supported, but needs the loop time step
        with self.assertRaisesRegex(ValueError, 'simul_params'):
            self.make(periodic)
        self.make(periodic, simul_params=simul_params)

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
        A = filt._matvec['A']._dense    # 2x2 diagonal: dense product (1 of 2 elements per row)
        self.assertTrue(A.flags.writeable)
        A[0, 0] = 7.0
        self.assertEqual(A[0, 0], 7.0)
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


class TestPeriodicTiming(unittest.TestCase):
    """
    Timed SsrFilter (periodic model or dt): one trigger at the end of each model step, strict
    checks of the sensor refreshes against the schedule. Loop time step 1 ms.
    """
    G = 0.5

    @staticmethod
    def sim_params():
        from iteras.data_objects.sim_params import SimParams
        return SimParams(time_step=0.001, total_time=1.0)

    def make(self, data, timed=True, **kwargs):
        from iteras.processing_objects.ssr_filter import SsrFilter
        if timed:
            kwargs.setdefault('simul_params', self.sim_params())
        return SsrFilter(data, target_device_idx=CPU, precision=0, **kwargs)

    def half_rate_data(self, swapped=False):
        """Integrator of gain g fed at every other loop step: B_t = [0, g] (or [g, 0] if swapped)."""
        I, Z, G = np.eye(1), np.zeros((1, 1)), self.G * np.eye(1)
        B = [G, Z] if swapped else [Z, G]
        schedule = [[True], [False]] if swapped else [[False], [True]]
        return SsrFilterData.from_phases(I, B, I, Z, output_uses_new_state=True,
                                         sensor_schedule=schedule, target_device_idx=CPU)

    @staticmethod
    def drive(filt, frame_steps, n_steps, values=None, initial=np.nan, log=None):
        """
        Loop steps 0..n_steps-1 (t in time units of 1 ms steps). At each step in frame_steps the
        input is refreshed with values[step] (default 1 + step). Returns one dict per step:
        ran, out (out_comm), out_nd (out_comm_no_delay). The log is filled step by step, so that
        after an exception its length is the step at which it was raised.
        """
        from iteras.base_value import BaseValue
        log = [] if log is None else log
        values = values or {}
        size = filt.ssr_filter_data.n_inputs
        inp = BaseValue(value=np.full(size, initial), target_device_idx=CPU)
        filt.inputs['delta_comm'].set(inp)
        filt.setup()
        for step in range(n_steps):
            t = filt.seconds_to_t(0.001 * step)
            if step in frame_steps:
                inp.value = np.atleast_1d(np.asarray(values.get(step, 1.0 + step), dtype=float)).copy()
                inp.generation_time = t
            ran = filt.check_ready(t)
            if ran:
                filt.trigger()
                filt.post_trigger()
            log.append(dict(ran=ran, out=np.array(filt.out_comm.value),
                            out_nd=np.array(filt.out_comm_no_delay.value)))
        return log

    def test_half_rate_sensor_model_at_loop_rate(self):
        filt = self.make(self.half_rate_data())
        log = self.drive(filt, {1, 3, 5, 7}, 8)
        self.assertTrue(all(entry['ran'] for entry in log))   # clock at phase 0, frame at phase 1
        out = np.array([entry['out'][0] for entry in log])
        self.assertTrue(np.all(np.isfinite(out)))             # the NaN before the first frame is not used
        # g * cumulative sum of 2, 4, 6, 8, held at the steps without frame
        np.testing.assert_allclose(out, [0, 1, 1, 3, 3, 6, 6, 10], atol=1e-14)

    def test_frames_one_step_early_rejected(self):
        log = []
        with self.assertRaisesRegex(ValueError, 'sensor_schedule'):
            self.drive(self.make(self.half_rate_data()), {0, 2, 4}, 6, log=log)
        self.assertEqual(len(log), 0)    # at t = 0

    def test_missing_frame_rejected(self):
        log = []
        with self.assertRaisesRegex(ValueError, 'sensor_schedule'):
            self.drive(self.make(self.half_rate_data()), {1, 3, 7}, 8, log=log)
        self.assertEqual(len(log), 5)    # at t = 5 ms

    def test_swapped_schedule_rejected(self):
        log = []
        with self.assertRaisesRegex(ValueError, 'sensor_schedule'):
            self.drive(self.make(self.half_rate_data(swapped=True)), {1, 3, 5}, 6, log=log)
        self.assertEqual(len(log), 0)    # at t = 0: phase 0 expects a frame

    def test_swapped_schedule_with_matching_frames_works(self):
        log = self.drive(self.make(self.half_rate_data(swapped=True)), {0, 2, 4, 6}, 8)
        out = np.array([entry['out'][0] for entry in log])
        np.testing.assert_allclose(out, [0.5, 0.5, 2, 2, 4.5, 4.5, 8, 8], atol=1e-14)

    def integrator_at_frame_rate(self, **kwargs):
        data = SsrFilterData.from_integrator([self.G], target_device_idx=CPU)
        return self.make(data, dt=0.002, **kwargs)

    def test_model_at_frame_rate_runs_only_at_frames(self):
        log = self.drive(self.integrator_at_frame_rate(), {1, 3, 5, 7}, 8)
        self.assertEqual([e['ran'] for e in log], [False, True] * 4)
        np.testing.assert_allclose([log[s]['out_nd'][0] for s in (1, 3, 5, 7)], [1, 3, 6, 10], atol=1e-14)

    def test_model_at_frame_rate_delay_in_model_steps(self):
        log = self.drive(self.integrator_at_frame_rate(delay=1), {1, 3, 5, 7}, 8)
        np.testing.assert_allclose([log[s]['out'][0] for s in (1, 3, 5, 7)], [0, 1, 3, 6], atol=1e-14)
        np.testing.assert_allclose([log[s]['out_nd'][0] for s in (1, 3, 5, 7)], [1, 3, 6, 10], atol=1e-14)

    def test_start_time_shifts_model_steps(self):
        # Steps end at t = 2, 4, ...: frames at 1, 3 are not at the end of a model step
        log = []
        with self.assertRaisesRegex(ValueError, 'not the end of a model step'):
            self.drive(self.integrator_at_frame_rate(start_time=0.001), {1, 3, 5}, 6, log=log)
        self.assertEqual(len(log), 1)    # t = 0 did not run, error at t = 1 ms
        self.assertFalse(log[0]['ran'])

    def test_start_time_with_matching_sensor(self):
        log = self.drive(self.integrator_at_frame_rate(start_time=0.001), {2, 4, 6}, 8)
        self.assertEqual([e['ran'] for e in log], [False, False, True, False, True, False, True, False])
        np.testing.assert_allclose([log[s]['out_nd'][0] for s in (2, 4, 6)], [1.5, 4, 7.5], atol=1e-14)

    def test_clock_driven_prediction_advances_state(self):
        # Constant-velocity predictor: the state advances also at the phase without frame
        A = np.array([[1.0, 1.0], [0.0, 1.0]])
        gain = np.array([[0.6], [0.2]])
        Z = np.zeros((2, 1))
        C, D = np.array([[1.0, 0.0]]), np.zeros((1, 1))
        data = SsrFilterData.from_phases([A, A], [Z, gain], [C, C], [D, D], output_uses_new_state=True,
                                         sensor_schedule=[[False], [True]], target_device_idx=CPU)
        frames = {1, 3, 5, 7, 9}
        log = self.drive(self.make(data), frames, 10)
        # Independent recursion with the same phase sequence
        x, expected = np.zeros(2), []
        for step in range(10):
            u = (1.0 + step) if step % 2 == 1 else 0.0
            B = gain[:, 0] if step % 2 == 1 else np.zeros(2)
            x = A @ x + B * u
            expected.append(C @ x)
        self.assertTrue(all(e['ran'] for e in log))
        np.testing.assert_allclose([e['out_nd'][0] for e in log], np.ravel(expected), rtol=0, atol=1e-12)
        # The velocity state makes the output change also at the clock-driven steps
        self.assertNotEqual(log[2]['out_nd'][0], log[1]['out_nd'][0])

    def test_construction_errors(self):
        periodic = self.half_rate_data()
        with self.assertRaisesRegex(ValueError, 'simul_params'):
            self.make(periodic, timed=False)
        legacy = SsrFilterData.from_integrator([self.G], target_device_idx=CPU)
        with self.assertRaisesRegex(ValueError, 'simul_params'):
            self.make(legacy, timed=False, dt=0.002)
        with self.assertRaisesRegex(ValueError, 'multiple'):
            self.make(legacy, dt=0.0015)
        with self.assertRaisesRegex(ValueError, 'multiple'):
            self.make(periodic, dt=0.0015)

    def test_legacy_input_driven_unchanged(self):
        data = SsrFilterData.from_integrator([self.G], target_device_idx=CPU)
        filt = self.make(data, timed=False)
        frames = {3, 6, 9, 12}
        log = self.drive(filt, frames, 13)
        ran = [s for s, e in enumerate(log) if e['ran']]
        self.assertEqual(ran, sorted(frames))
        x, expected = 0.0, []
        for step in sorted(frames):
            x += self.G * (1.0 + step)
            expected.append(x)
        np.testing.assert_allclose([log[s]['out_nd'][0] for s in ran], expected, atol=1e-14)

    def test_can_accelerate(self):
        legacy = SsrFilterData.from_integrator([self.G], target_device_idx=CPU)
        self.assertIs(self.make(self.half_rate_data()).can_accelerate(), True)
        self.assertIs(self.make(legacy, timed=False).can_accelerate(), True)
        self.assertIs(self.make(legacy, dt=0.002).can_accelerate(), True)

    def test_sparse_per_phase(self):
        n = 100
        I, Z = scipy.sparse.identity(n, format='csr'), scipy.sparse.csr_matrix((n, n))
        data = SsrFilterData.from_phases([0.9 * I] * 2, [Z, 0.3 * I], [I] * 2, [Z] * 2,
                                         output_uses_new_state=True, sensor_schedule=[[False], [True]],
                                         target_device_idx=CPU)
        rng = np.random.default_rng(0)
        values = {s: rng.standard_normal(n) for s in (1, 3, 5)}
        outs = {}
        for sparse in (None, True, False):
            filt = self.make(data, sparse=sparse)
            if sparse is None:
                for name in 'ABCD':
                    self.assertTrue(filt._matvec[name].sparse, name)
            log = self.drive(filt, set(values), 6, values=values)
            outs[sparse] = np.array([e['out'] for e in log])
        # Independent recursion: x <- 0.9 x (+ 0.3 u at the frames)
        x, expected = np.zeros(n), []
        for step in range(6):
            x = 0.9 * x + (0.3 * values[step] if step in values else 0.0)
            expected.append(x.copy())
        np.testing.assert_allclose(outs[None], expected, atol=1e-13)
        np.testing.assert_allclose(outs[True], outs[False], atol=1e-13)
        np.testing.assert_allclose(outs[None], outs[True], atol=1e-13)


class TestMultiSensor(unittest.TestCase):
    """
    SsrFilter with several sensors through delta_comm_list (one BaseValue per sensor, each with its
    own generation_time). Loop time step 1 ms. Reference model: three integrators, the first fed by
    a fast sensor (1 input, every step), the other two by a slow sensor (2 inputs, frames at the
    odd steps, CCD dt = 2 ms): x0 += g*fast at every step, x1, x2 += g*slow at the frames only.
    """
    G = 0.5
    SCHEDULE = [[True, False], [True, True]]
    SLOW_FRAMES = {1, 3, 5}

    @staticmethod
    def sim_params():
        from iteras.data_objects.sim_params import SimParams
        return SimParams(time_step=0.001, total_time=1.0)

    def make(self, data, timed=True, **kwargs):
        from iteras.processing_objects.ssr_filter import SsrFilter
        if timed:
            kwargs.setdefault('simul_params', self.sim_params())
        return SsrFilter(data, target_device_idx=CPU, precision=0, **kwargs)

    def two_sensor_data(self):
        """Phase 0: only the fast sensor (columns 1, 2 of B zero); phase 1: both."""
        g = self.G
        B1 = g * np.eye(3)
        B0 = B1.copy()
        B0[:, 1:] = 0
        return SsrFilterData.from_phases(np.eye(3), [B0, B1], np.eye(3), np.zeros((3, 3)),
                                         output_uses_new_state=True, sensor_inputs=[1, 2],
                                         sensor_schedule=self.SCHEDULE, target_device_idx=CPU)

    @staticmethod
    def fast_value(step):
        return np.array([1.0 + step])

    @staticmethod
    def slow_value(step):
        return np.array([10.0 * step, -float(step)])

    def drive(self, filt, slow_frames, n_steps, gain_mod=None, slow_size=2, fast_size=1, log=None):
        """
        Loop steps 0..n_steps-1. The fast value is refreshed at every step, the slow one at the
        steps in slow_frames; it is NaN before the first frame and keeps its previous value (and
        its old generation_time) between frames. Returns the out_comm of each step; log is filled
        step by step, so that after an exception its length is the step at which it was raised.
        """
        from iteras.base_value import BaseValue
        log = [] if log is None else log
        fast = BaseValue(value=np.full(fast_size, np.nan), target_device_idx=CPU)
        slow = BaseValue(value=np.full(slow_size, np.nan), target_device_idx=CPU)
        filt.inputs['delta_comm_list'].set([fast, slow])
        if gain_mod is not None:
            gm = BaseValue(value=np.atleast_1d(np.asarray(gain_mod, dtype=float)), target_device_idx=CPU)
            filt.inputs['gain_mod'].set(gm)
        filt.setup()
        for step in range(n_steps):
            t = filt.seconds_to_t(0.001 * step)
            fast.value = np.resize(self.fast_value(step), fast_size)
            fast.generation_time = t
            if gain_mod is not None:
                gm.generation_time = t
            if step in slow_frames:
                slow.value = np.resize(self.slow_value(step), slow_size)
                slow.generation_time = t
            ran = filt.check_ready(t)
            if ran:
                filt.trigger()
                filt.post_trigger()
            log.append(np.array(filt.out_comm.value))
        return log

    def expected(self, n_steps, slow_frames, gains=(1.0, 1.0, 1.0)):
        """Independent recursion of the three integrators."""
        x, out = np.zeros(3), []
        for step in range(n_steps):
            x[0] += self.G * gains[0] * self.fast_value(step)[0]
            if step in slow_frames:
                x[1:] += self.G * np.asarray(gains[1:]) * self.slow_value(step)
            out.append(x.copy())
        return np.array(out)

    def test_fast_and_slow_sensor(self):
        log = self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7)
        out = np.array(log)
        # The NaN of the slow sensor (before the first frame and held between frames) never enters
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_allclose(out, self.expected(7, self.SLOW_FRAMES), rtol=0, atol=1e-12)
        # The slow integrators are constant between frames, the fast one is not
        np.testing.assert_allclose(out[2, 1:], out[1, 1:], atol=1e-14)
        self.assertNotEqual(out[2, 0], out[1, 0])

    def test_missing_slow_frame_rejected(self):
        log = []
        with self.assertRaisesRegex(ValueError, 'sensor_schedule'):
            self.drive(self.make(self.two_sensor_data()), {1, 5}, 7, log=log)
        self.assertEqual(len(log), 3)    # at t = 3 ms

    def test_early_slow_frame_rejected(self):
        log = []
        with self.assertRaisesRegex(ValueError, 'sensor_schedule'):
            self.drive(self.make(self.two_sensor_data()), {1, 2, 5}, 7, log=log)
        self.assertEqual(len(log), 2)    # at t = 2 ms

    def test_missing_fast_frame_rejected(self):
        # A list input that is never refreshed (generation_time stays at its initial value)
        from iteras.base_value import BaseValue
        filt = self.make(self.two_sensor_data())
        fast = BaseValue(value=np.zeros(1), target_device_idx=CPU)
        slow = BaseValue(value=np.zeros(2), target_device_idx=CPU)
        filt.inputs['delta_comm_list'].set([fast, slow])
        filt.setup()
        with self.assertRaisesRegex(ValueError, 'sensor_schedule'):
            filt.check_ready(0)

    def test_setup_requires_exactly_one_input_kind(self):
        from iteras.base_value import BaseValue
        value = lambda n: BaseValue(value=np.zeros(n), target_device_idx=CPU)
        # Both connected
        filt = self.make(self.two_sensor_data())
        filt.inputs['delta_comm'].set(value(3))
        filt.inputs['delta_comm_list'].set([value(1), value(2)])
        with self.assertRaisesRegex(ValueError, 'delta_comm'):
            filt.setup()
        # Nothing connected
        with self.assertRaisesRegex(ValueError, 'delta_comm'):
            self.make(self.two_sensor_data()).setup()
        # delta_comm for a model with two sensors
        filt = self.make(self.two_sensor_data())
        filt.inputs['delta_comm'].set(value(3))
        with self.assertRaisesRegex(ValueError, 'delta_comm_list'):
            filt.setup()
        # One element for two sensors
        filt = self.make(self.two_sensor_data())
        filt.inputs['delta_comm_list'].set([value(3)])
        with self.assertRaisesRegex(ValueError, 'delta_comm_list has 1 input'):
            filt.setup()
        # Too many elements
        filt = self.make(self.two_sensor_data())
        filt.inputs['delta_comm_list'].set([value(1), value(1), value(1)])
        with self.assertRaisesRegex(ValueError, 'delta_comm_list has 3 input'):
            filt.setup()

    def test_wrong_size_of_slow_input(self):
        log = []
        with self.assertRaisesRegex(ValueError, r'input 1 of delta_comm_list.*size 3'):
            self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7, slow_size=3, log=log)
        self.assertEqual(len(log), 1)    # at its first frame, t = 1 ms

    def test_size_one_is_not_broadcast_in_a_block(self):
        with self.assertRaisesRegex(ValueError, r'input 1 of delta_comm_list.*size 1'):
            self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7, slow_size=1)

    def test_wrong_size_of_fast_input(self):
        log = []
        with self.assertRaisesRegex(ValueError, r'input 0 of delta_comm_list.*size 2'):
            self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7, fast_size=2, log=log)
        self.assertEqual(len(log), 0)    # at t = 0

    def test_gain_mod_of_all_inputs(self):
        gains = [1.0, 2.0, 0.0]
        log = self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7, gain_mod=gains)
        out = np.array(log)
        np.testing.assert_allclose(out, self.expected(7, self.SLOW_FRAMES, gains), rtol=0, atol=1e-12)
        self.assertTrue(np.all(out[:, 2] == 0))                  # x2 never fed
        self.assertNotEqual(out[-1, 1], 0)

    def test_scalar_gain_mod(self):
        log = self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7, gain_mod=2.0)
        np.testing.assert_allclose(np.array(log), self.expected(7, self.SLOW_FRAMES, [2.0] * 3),
                                   rtol=0, atol=1e-12)

    def test_gain_mod_of_one_block_rejected(self):
        # Size 2 is the block of the slow sensor, not the 3 inputs of the model
        with self.assertRaisesRegex(ValueError, 'gain_mod'):
            self.drive(self.make(self.two_sensor_data()), self.SLOW_FRAMES, 7, gain_mod=[1.0, 2.0])

    def test_one_sensor_list_same_as_delta_comm(self):
        from iteras.base_value import BaseValue
        outs = {}
        for kind in ('delta_comm', 'delta_comm_list'):
            data = SsrFilterData.from_integrator([self.G, 2 * self.G], target_device_idx=CPU)
            filt = self.make(data, timed=False)
            inp = BaseValue(value=np.zeros(2), target_device_idx=CPU)
            filt.inputs[kind].set(inp if kind == 'delta_comm' else [inp])
            filt.setup()
            out = []
            for step in range(5):
                inp.value = np.array([1.0 + step, 3.0 - step])
                inp.generation_time = filt.seconds_to_t(0.001 * step)
                self.assertTrue(filt.check_ready(inp.generation_time))   # input-driven: runs at each frame
                filt.trigger()
                filt.post_trigger()
                out.append(np.array(filt.out_comm.value))
            outs[kind] = np.array(out)
        np.testing.assert_array_equal(outs['delta_comm_list'], outs['delta_comm'])
        # Independent: cumulative sums of the inputs, times the gains
        steps = np.arange(5)
        expected = np.stack([self.G * np.cumsum(1.0 + steps), 2 * self.G * np.cumsum(3.0 - steps)], axis=1)
        np.testing.assert_allclose(outs['delta_comm_list'], expected, atol=1e-14)

    def test_one_sensor_list_not_refreshed_is_not_run(self):
        # Legacy input-driven mode: no frame, no trigger
        from iteras.base_value import BaseValue
        filt = self.make(SsrFilterData.from_integrator([self.G], target_device_idx=CPU), timed=False)
        inp = BaseValue(value=np.ones(1), target_device_idx=CPU)
        filt.inputs['delta_comm_list'].set([inp])
        filt.setup()
        inp.generation_time = 1
        self.assertTrue(filt.check_ready(1))
        filt.trigger()
        filt.post_trigger()
        self.assertFalse(filt.check_ready(2))

    def test_two_sensors_without_simul_params_rejected(self):
        with self.assertRaisesRegex(ValueError, 'simul_params'):
            self.make(self.two_sensor_data(), timed=False)

    def test_fusion_of_two_sensors_static_gain(self):
        # Two sensors of the same 1-D quantity, y = 0.25 s0 + 0.75 s1, no state
        from iteras.base_value import BaseValue
        data = SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((1, 0)),
                                         np.array([[0.25, 0.75]]), sensor_inputs=[1, 1],
                                         target_device_idx=CPU)
        filt = self.make(data)
        s0 = BaseValue(value=np.zeros(1), target_device_idx=CPU)
        s1 = BaseValue(value=np.zeros(1), target_device_idx=CPU)
        filt.inputs['delta_comm_list'].set([s0, s1])
        filt.setup()
        for step in range(5):
            t = filt.seconds_to_t(0.001 * step)
            s0.value, s1.value = np.array([1.0 + step]), np.array([10.0 - 2 * step])
            s0.generation_time = s1.generation_time = t
            self.assertTrue(filt.check_ready(t))
            filt.trigger()
            filt.post_trigger()
            expected = 0.25 * (1.0 + step) + 0.75 * (10.0 - 2 * step)
            np.testing.assert_allclose(filt.out_comm.value, [expected], rtol=0, atol=1e-14)

    def test_simul_with_two_generators(self):
        # Whole simulation built from a yml: two WaveGenerator sources (a constant and a ramp)
        # connected to delta_comm_list, model saved in a file and loaded with ssr_filter_data_object
        import textwrap
        from specula.simul import Simul
        g = self.G
        data = SsrFilterData.from_phases(np.eye(2), g * np.eye(2), np.eye(2), np.zeros((2, 2)),
                                         output_uses_new_state=True, sensor_inputs=[1, 1],
                                         target_device_idx=CPU)
        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, 'model.npz')
            data.save(model)
            yml = os.path.join(tmp, 'params.yml')
            with open(yml, 'w') as f:
                f.write(textwrap.dedent(f"""
                    main:
                      class: 'SimulParams'
                      root_dir: '{tmp}'
                      total_time: 0.005
                      time_step: 0.001

                    const:
                      class: 'WaveGenerator'
                      target_device_idx: -1
                      precision: 0
                      wave_type: 'SIN'
                      amp: [0.0]
                      freq: [0.0]
                      constant: [2.0]

                    ramp:
                      class: 'WaveGenerator'
                      target_device_idx: -1
                      precision: 0
                      wave_type: 'SIN'
                      amp: [0.0]
                      freq: [0.0]
                      slope: [1000.0]

                    ssr:
                      class: 'SsrFilter'
                      target_device_idx: -1
                      precision: 0
                      simul_params_ref: 'main'
                      ssr_filter_data_object: '{model}'
                      inputs:
                        delta_comm_list: ['const.output', 'ramp.output']
                """))
            simul = Simul(yml)
            simul.run()
            out = cpuArray(simul.objs['ssr'].out_comm.value)
        # 5 steps, t = 0..4 ms: x0 += g*2 each step; x1 += g*(1000*t) = g*[0, 1, 2, 3, 4]
        np.testing.assert_allclose(out, [g * 2 * 5, g * (0 + 1 + 2 + 3 + 4)], rtol=1e-12)


class TestAppliedCommand(unittest.TestCase):
    """
    SsrFilter of a model with command_inputs > 0: u = [sensor * gain_mod, applied command], the applied
    command read from in_applied_command. The ':-1' connection of a simulation (DM.out_clipped_command
    read at the next step) is emulated by setting the applied BaseValue to the clipped out_comm after
    each step. Loop time step 1 ms, single sensor, CPU, double precision.
    """
    G = 0.5

    @staticmethod
    def sim_params():
        from iteras.data_objects.sim_params import SimParams
        return SimParams(time_step=0.001, total_time=1.0)

    def make(self, data, **kwargs):
        from iteras.processing_objects.ssr_filter import SsrFilter
        kwargs.setdefault('simul_params', self.sim_params())
        return SsrFilter(data, target_device_idx=CPU, precision=0, **kwargs)

    def anti_windup_data(self, gain=None, n_modes=1):
        """x empty, y[k] = applied[k-1] + gain * s[k] for each mode (D = [diag(gain), I])."""
        gain = np.full(n_modes, self.G) if gain is None else np.asarray(gain, dtype=float)
        return SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2 * n_modes)),
                                         np.zeros((n_modes, 0)),
                                         np.hstack([np.diag(gain), np.eye(n_modes)]),
                                         sensor_inputs=[n_modes], command_inputs=n_modes,
                                         target_device_idx=CPU)

    def drive(self, filt, sensor, clip=None, gain_mod=None, applied_start=None, connect_applied=True,
              log=None):
        """
        Run len(sensor) loop steps. The sensor is refreshed at every step. After each step the
        applied command is set to clip(out_comm) (no clipping if clip is None), to be read at the
        next step; before the first step it is applied_start (None: no value yet).
        Returns the out_comm of each step and the applied commands as set after each step.
        """
        from iteras.base_value import BaseValue
        sensor = np.atleast_2d(np.asarray(sensor, dtype=float).T).T      # (n_steps, n_sensor_inputs)
        s = BaseValue(value=sensor[0].copy(), target_device_idx=CPU)
        applied = BaseValue(value=applied_start, target_device_idx=CPU)
        if applied_start is not None:
            # A command already applied (produced): generation_time >= 0. With -1 (never
            # produced) SsrFilter would ignore it, as the uninitialised output of an object
            applied.generation_time = 0
        filt.inputs['delta_comm'].set(s)
        if connect_applied:
            filt.inputs['in_applied_command'].set(applied)
        if gain_mod is not None:
            gm = BaseValue(value=np.atleast_1d(np.asarray(gain_mod, dtype=float)), target_device_idx=CPU)
            filt.inputs['gain_mod'].set(gm)
        filt.setup()
        out, sent = [], []
        for step in range(sensor.shape[0]):
            t = filt.seconds_to_t(0.001 * step)
            s.value = sensor[step].copy()
            s.generation_time = t
            if gain_mod is not None:
                gm.generation_time = t
            ran = filt.check_ready(t)
            self.assertTrue(ran)
            filt.trigger()
            filt.post_trigger()
            y = np.array(filt.out_comm.value)
            out.append(y)
            applied.value = y.copy() if clip is None else clip(y)
            applied.generation_time = t
            sent.append(applied.value.copy())
        return np.array(out), np.array(sent)

    def test_anti_windup_integrator(self):
        sensor = np.array([1.0] * 6 + [-1.0] * 6)
        clip = lambda y: np.clip(y, -1.0, 1.0)
        out, applied = self.drive(self.make(self.anti_windup_data()), sensor, clip=clip)
        expected = [0.5, 1, 1, 1, 1, 1, 0.5, 0, -0.5, -1, -1, -1]
        np.testing.assert_allclose(applied[:, 0], expected, rtol=0, atol=1e-14)
        # Reference: the standard integrator y[k] = y[k-1] + g s[k] with the same clipping winds up
        y, wound_up, standard = 0.0, [], []
        for s_k in sensor:
            y += self.G * s_k
            wound_up.append(y)
            standard.append(np.clip(y, -1.0, 1.0))
        self.assertAlmostEqual(max(wound_up), 3.0, places=12)
        # At step 6 the anti-windup output leaves saturation, the standard one does not (until step 9)
        self.assertLess(applied[6, 0], 1.0)
        self.assertEqual(standard[6], 1.0)
        self.assertEqual(standard[9], 1.0)
        self.assertLess(standard[10], 1.0)

    def test_gain_mod_does_not_multiply_the_applied_command(self):
        sensor = np.array([1.0, 1.0, -1.0, 0.5])
        # gain_mod 0: the sensor is cut, y = applied of the previous step (hold; applied = y here)
        out, _ = self.drive(self.make(self.anti_windup_data()), sensor, gain_mod=0.0, applied_start=np.array([0.7]))
        np.testing.assert_allclose(out[:, 0], 0.7, rtol=0, atol=1e-14)
        # gain_mod 2: y = applied + 2 g s
        out, applied = self.drive(self.make(self.anti_windup_data()), sensor, gain_mod=2.0)
        previous, expected = 0.0, []
        for s_k in sensor:
            previous = previous + 2.0 * self.G * s_k
            expected.append(previous)
        np.testing.assert_allclose(out[:, 0], expected, rtol=0, atol=1e-14)

    def test_dynamic_model_leaking_towards_the_applied_command(self):
        g = 0.3
        data = SsrFilterData.from_phases(np.array([[0.5]]), np.array([[g, 0.5]]), np.eye(1), np.zeros((1, 2)),
                                         output_uses_new_state=True, sensor_inputs=[1], command_inputs=1,
                                         target_device_idx=CPU)
        sensor = np.random.default_rng(3).normal(size=10)
        clip = lambda y: np.clip(y, -0.4, 0.4)
        out, applied = self.drive(self.make(data), sensor, clip=clip)
        x, a, expected_out, expected_applied = 0.0, 0.0, [], []
        for s_k in sensor:
            x = 0.5 * x + 0.5 * a + g * s_k
            a = min(max(x, -0.4), 0.4)
            expected_out.append(x)
            expected_applied.append(a)
        np.testing.assert_allclose(out[:, 0], expected_out, rtol=0, atol=1e-12)
        np.testing.assert_allclose(applied[:, 0], expected_applied, rtol=0, atol=1e-12)
        # The test is meaningful only if the clipping acts
        self.assertTrue(np.any(np.abs(expected_out) > 0.4))

    def test_multi_mode_anti_windup(self):
        gains = np.array([0.5, 1.0, 0.25])
        limits = np.array([0.3, 1.0, 2.0])
        data = self.anti_windup_data(gain=gains, n_modes=3)
        sensor = np.random.default_rng(5).normal(size=(12, 3)) * 3.0 + 2.0
        out, applied = self.drive(self.make(data), sensor, clip=lambda y: np.clip(y, -limits, limits))
        previous, expected_out, expected_applied = np.zeros(3), [], []
        for s_k in sensor:
            y = previous + gains * s_k
            previous = np.clip(y, -limits, limits)
            expected_out.append(y)
            expected_applied.append(previous)
        np.testing.assert_allclose(out, expected_out, rtol=0, atol=1e-12)
        np.testing.assert_allclose(applied, expected_applied, rtol=0, atol=1e-12)
        # Each mode is clipped at its own level at least once
        for m in range(3):
            self.assertTrue(np.any(np.abs(np.array(expected_out)[:, m]) > limits[m]))

    def test_applied_command_none_is_zero(self):
        sensor = np.array([2.0, 1.0])
        filt = self.make(self.anti_windup_data())
        from iteras.base_value import BaseValue
        s = BaseValue(value=np.array([2.0]), target_device_idx=CPU)
        applied = BaseValue(value=None, target_device_idx=CPU)
        filt.inputs['delta_comm'].set(s)
        filt.inputs['in_applied_command'].set(applied)
        filt.setup()
        s.generation_time = 0
        self.assertTrue(filt.check_ready(0))
        filt.trigger()
        filt.post_trigger()
        np.testing.assert_allclose(filt.out_comm.value, [self.G * 2.0], atol=1e-14)

    def test_in_applied_command_not_connected(self):
        from iteras.base_value import BaseValue
        filt = self.make(self.anti_windup_data())
        filt.inputs['delta_comm'].set(BaseValue(value=np.array([1.0]), target_device_idx=CPU))
        with self.assertRaisesRegex(ValueError, 'in_applied_command'):
            filt.setup()

    def test_in_applied_command_connected_without_command_inputs(self):
        from iteras.base_value import BaseValue
        filt = self.make(SsrFilterData.from_integrator([0.5], target_device_idx=CPU))
        filt.inputs['delta_comm'].set(BaseValue(value=np.array([1.0]), target_device_idx=CPU))
        filt.inputs['in_applied_command'].set(BaseValue(value=np.array([0.0]), target_device_idx=CPU))
        with self.assertRaisesRegex(ValueError, 'in_applied_command'):
            filt.setup()

    def test_wrong_size_raises_at_the_first_trigger(self):
        filt = self.make(self.anti_windup_data())
        with self.assertRaisesRegex(ValueError, 'in_applied_command'):
            self.drive(filt, [1.0, 1.0], applied_start=np.array([0.1, 0.2]))

    def test_basic_use_without_simul_params(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        filt = SsrFilter(self.anti_windup_data(), target_device_idx=CPU, precision=0)
        self.assertFalse(filt._timed)
        with self.assertRaisesRegex(ValueError, 'simul_params'):
            SsrFilter(self.anti_windup_data(), dt=0.001, target_device_idx=CPU, precision=0)

    def test_n_inputs_counts_the_sensor_inputs_only(self):
        # gain_mod has one element per sensor input: here 2 sensor inputs + 1 command input
        data = SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 3)), np.zeros((1, 0)),
                                         np.array([[1.0, 2.0, 1.0]]), sensor_inputs=[2], command_inputs=1,
                                         target_device_idx=CPU)
        filt = self.make(data)
        self.assertEqual(filt._n_inputs, 2)
        out, _ = self.drive(filt, [[1.0, 1.0]], gain_mod=[2.0, 3.0], applied_start=np.array([10.0]))
        np.testing.assert_allclose(out[0], [1.0 * 2.0 + 2.0 * 1.0 * 3.0 + 10.0], atol=1e-14)

    def test_applied_command_does_not_trigger(self):
        """Sensor at the odd steps with a 2 ms model step; the applied command is refreshed at every step."""
        from iteras.base_value import BaseValue
        data = self.anti_windup_data()
        filt = self.make(data, dt=0.002)
        s = BaseValue(value=np.array([np.nan]), target_device_idx=CPU)
        applied = BaseValue(value=None, target_device_idx=CPU)
        filt.inputs['delta_comm'].set(s)
        filt.inputs['in_applied_command'].set(applied)
        filt.setup()
        ran_steps, out = [], {}
        for step in range(7):
            t = filt.seconds_to_t(0.001 * step)
            if step % 2 == 1:
                s.value = np.array([1.0])
                s.generation_time = t
            applied.value = np.array([0.1 * step])
            applied.generation_time = t
            if filt.check_ready(t):
                filt.trigger()
                filt.post_trigger()
                ran_steps.append(step)
                out[step] = float(filt.out_comm.value[0])
        self.assertEqual(ran_steps, [1, 3, 5])
        # y = applied value read at the frame (set at the previous step: 0.1 * (step - 1)... here the same
        # step, as the value is set before check_ready) + g * s
        for step in ran_steps:
            self.assertAlmostEqual(out[step], 0.1 * step + self.G, places=12)

    def test_simulation_with_clipping_loop(self):
        """Generator -> SsrFilter -> BaseOperation clip -> SsrFilter.in_applied_command (':-1')."""
        import os
        import tempfile
        import yaml
        from specula.simul import Simul
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'filter'))
            self.anti_windup_data().save(os.path.join(tmp, 'filter', 'aw.fits'))
            params = {
                'main': {'class': 'SimulParams', 'root_dir': tmp, 'total_time': 0.012, 'time_step': 0.001},
                'gen': {'class': 'ScheduleGenerator', 'scheduled_values': [[1.0], [-1.0]],
                        'scheduled_times': [0.006], 'modes_per_group': 1, 'target_device_idx': -1,
                        'precision': 0},
                'filter': {'class': 'SsrFilter', 'ssr_filter_data_object': 'aw', 'simul_params_ref': 'main',
                           'target_device_idx': -1, 'precision': 0,
                           'inputs': {'delta_comm': 'gen.output',
                                      'in_applied_command': 'clip.out_value:-1'}},
                'store': {'class': 'DataStore', 'store_dir': os.path.join(tmp, 'store'),
                          'create_tn': False, 'data_format': 'npy', 'target_device_idx': -1,
                          'inputs': {'input_list': ['applied-clip.out_value']}},
                'clip': {'class': 'BaseOperation', 'constant_max': -1.0, 'constant_min': 1.0,
                         'target_device_idx': -1, 'precision': 0,
                         'inputs': {'in_value1': 'filter.out_comm'}},
            }
            path = os.path.join(tmp, 'params.yml')
            with open(path, 'w') as f:
                yaml.dump(params, f)
            # BaseOperation allocates its output with empty_like(): fill it with a large value.
            # SsrFilter must ignore an applied command never produced (generation_time < 0),
            # which it reads at step 0 through ':-1'
            from iteras.processing_objects.base_operation import BaseOperation
            original_setup = BaseOperation.setup

            def setup_with_garbage_output(operation):
                original_setup(operation)
                operation.out_value.value[:] = 1e6

            sim = Simul(path, speed_report=False)
            with mock.patch.object(BaseOperation, 'setup', setup_with_garbage_output):
                sim.run()
            applied = np.load(os.path.join(tmp, 'store', 'applied.npy', 'data.npy'))
        expected = [0.5, 1, 1, 1, 1, 1, 0.5, 0, -0.5, -1, -1, -1]
        np.testing.assert_allclose(applied.ravel(), expected, rtol=0, atol=1e-14)

    # Filter delay d: delayed back-calculation anti-windup integrator
    # (docs/tutorials/ssr_filter_tutorial.rst):
    #     y[k] = y[k-1] + g s[k] + k_aw (c[k-1] - y[k-1-d]),   c[k-1] = clip(y[k-1-d]),
    # with the states y[k-1], ..., y[k-1-d]. The command read at step k is the one applied by a DM
    # fed by the (delayed) out_comm, i.e. clip(y[k-1-d]). Expected: no clipping -> plain integrator
    # with delay d; d = 0, k_aw = 1 -> the model of anti_windup_data(); constant clipping -> fixed
    # point L + g s / k_aw if the clipped dynamics, z^(d+1) - z^d + k_aw, is stable; otherwise no
    # settling (a bounded limit cycle in the case tested).

    @staticmethod
    def delayed_anti_windup_data(g, k_aw, d):
        n = d + 1
        C = np.zeros((1, n))
        C[0, 0] = 1.0
        C[0, -1] -= k_aw
        A = np.vstack([C, np.eye(n)[:-1]])
        D = np.array([[g, k_aw]])
        B = np.vstack([D, np.zeros((d, 2))])
        return SsrFilterData.from_phases(A, B, C, D, output_uses_new_state=False, sensor_inputs=[1],
                                         command_inputs=1, target_device_idx=CPU)

    @staticmethod
    def clipped_spectral_radius(k_aw, d):
        """Roots of z^(d+1) - z^d + k_aw (command clipped: only the k_aw term acts on the state)."""
        poly = np.zeros(d + 2)
        poly[0], poly[1] = 1.0, -1.0
        poly[-1] += k_aw
        return np.max(np.abs(np.roots(poly)))

    def test_no_clipping_equals_plain_delayed_integrator(self):
        g = self.G
        sensor = np.random.default_rng(11).normal(size=50)
        for d in (1, 2):
            for k_aw in (0.5, 0.3):
                with self.subTest(d=d, k_aw=k_aw):
                    out, _ = self.drive(self.make(self.delayed_anti_windup_data(g, k_aw, d), delay=d), sensor)
                    ref, _ = self.drive(self.make(SsrFilterData.from_integrator([g], target_device_idx=CPU),
                                                  delay=d), sensor, connect_applied=False)
                    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)
                    # Meaningful: the output is not trivially zero
                    self.assertGreater(np.max(np.abs(ref)), 0.1)

    def test_zero_delay_unit_gain_equals_anti_windup_model(self):
        sensor = np.array([1.0] * 6 + [-1.0] * 6)
        clip = lambda y: np.clip(y, -1.0, 1.0)
        out, applied = self.drive(self.make(self.delayed_anti_windup_data(self.G, 1.0, 0)), sensor, clip=clip)
        ref_out, ref_applied = self.drive(self.make(self.anti_windup_data()), sensor, clip=clip)
        np.testing.assert_allclose(out, ref_out, rtol=0, atol=1e-12)
        np.testing.assert_allclose(applied, ref_applied, rtol=0, atol=1e-12)
        self.assertTrue(np.any(np.abs(ref_out) > 1.0))      # the clipping acts

    def saturated_run(self, d, k_aw, n_steps=400, g=0.5, s=2.0, limit=1.0):
        out, applied = self.drive(self.make(self.delayed_anti_windup_data(g, k_aw, d), delay=d),
                                  np.full(n_steps, s), clip=lambda y: np.clip(y, -limit, limit))
        # out_comm[k] = y[k-d]: the undelayed output is the delayed one shifted by d steps
        return out[d:, 0], applied[:, 0]

    def test_saturation_converges_to_fixed_point_when_stable(self):
        g, s, limit = 0.5, 2.0, 1.0
        for d, k_aw in ((1, 0.5), (2, 0.5)):
            with self.subTest(d=d, k_aw=k_aw):
                self.assertLess(self.clipped_spectral_radius(k_aw, d), 1.0)
                y, applied = self.saturated_run(d, k_aw, g=g, s=s, limit=limit)
                # The command really stays clipped at the end
                np.testing.assert_array_equal(applied[-50:], limit)
                self.assertAlmostEqual(y[-1], limit + g * s / k_aw, delta=1e-6)

    def test_saturation_does_not_settle_above_stability_limit(self):
        """
        d = 2, k_aw = 0.7: the clipped loop has spectral radius > 1, so y does not settle at the
        fixed point L + g s / k_aw (= 2.43). It does not diverge to infinity either: as y grows the
        command leaves saturation (y goes below L, the correction term vanishes and the integrator
        is pushed up again), giving a bounded limit cycle. Criteria: over the last 100 steps the
        peak-to-peak of y is large (> 2 L) and the applied command is not stuck at L; y matches an
        independent Python recursion of the same loop.
        """
        g, s, limit, d, k_aw = 0.5, 2.0, 1.0, 2, 0.7
        self.assertGreater(self.clipped_spectral_radius(k_aw, d), 1.0)
        y, applied = self.saturated_run(d, k_aw, g=g, s=s, limit=limit)
        tail = y[-100:]
        self.assertGreater(np.max(tail) - np.min(tail), 2 * limit)
        self.assertTrue(np.any(applied[-100:] < limit))
        self.assertTrue(np.all(np.isfinite(y)))
        # Reference recursion y[k] = y[k-1] + g s + k_aw (clip(y[k-1-d]) - y[k-1-d])
        hist = [0.0] * (d + 1)
        ref = []
        for _ in range(len(y)):
            delayed = hist[-1 - d]
            hist.append(hist[-1] + g * s + k_aw * (np.clip(delayed, -limit, limit) - delayed))
            ref.append(hist[-1])
        np.testing.assert_allclose(y, ref, rtol=0, atol=1e-9)


class TestBasicUseTriggering(unittest.TestCase):
    """
    Basic use (T = 1, no dt): SsrFilter runs only when its sensor inputs are refreshed. The applied
    command (":-1") and gain_mod, refreshed at every loop step, do not trigger it. Loop step 1 ms,
    sensors refreshed at the odd steps (frame of 2 ms). Before this change a model with command
    inputs or several sensors was forced into timed mode (dt = loop time step, simul_params needed),
    and the stricter checks or the extra triggers below did not apply.
    """
    G = 0.5
    N_STEPS = 9
    FRAMES = [1, 3, 5, 7]

    @staticmethod
    def sim_params():
        from iteras.data_objects.sim_params import SimParams
        return SimParams(time_step=0.001, total_time=1.0)

    def make(self, data, timed=False, **kwargs):
        from iteras.processing_objects.ssr_filter import SsrFilter
        if timed:
            kwargs.setdefault('simul_params', self.sim_params())
            kwargs.setdefault('dt', 0.002)
        return SsrFilter(data, target_device_idx=CPU, precision=0, **kwargs)

    @staticmethod
    def sensor_value(step, k=0):
        return (step + 1.0) * (1.0 + k)

    @staticmethod
    def applied_value(step):
        return 0.1 * step + 0.03 * (step % 3)

    def drive(self, filt, n_sensors=1, frames=None, applied=False, gain_mod=None, refreshed_at=None):
        """
        Loop steps 0..N_STEPS-1. Sensor k is refreshed at the steps of refreshed_at[k] (default:
        frames for all), with value sensor_value(step, k); NaN before its first frame. The applied
        command (if any) and gain_mod (if any) are refreshed at every step. Returns the steps at
        which the filter ran and the out_comm values at those steps.
        """
        from iteras.base_value import BaseValue
        frames = self.FRAMES if frames is None else frames
        refreshed_at = [frames] * n_sensors if refreshed_at is None else refreshed_at
        sensors = [BaseValue(value=np.array([np.nan]), target_device_idx=CPU) for _ in range(n_sensors)]
        if n_sensors == 1:
            filt.inputs['delta_comm'].set(sensors[0])
        else:
            filt.inputs['delta_comm_list'].set(sensors)
        if applied:
            ap = BaseValue(value=np.array([0.0]), target_device_idx=CPU)
            filt.inputs['in_applied_command'].set(ap)
        if gain_mod is not None:
            gm = BaseValue(value=np.array([gain_mod]), target_device_idx=CPU)
            filt.inputs['gain_mod'].set(gm)
        filt.setup()
        ran_steps, out = [], []
        for step in range(self.N_STEPS):
            t = filt.seconds_to_t(0.001 * step)
            for k, sensor in enumerate(sensors):
                if step in refreshed_at[k]:
                    sensor.value = np.array([self.sensor_value(step, k)])
                    sensor.generation_time = t
            if applied:
                ap.value = np.array([self.applied_value(step)])
                ap.generation_time = t
            if gain_mod is not None:
                gm.generation_time = t
            if filt.check_ready(t):
                filt.trigger()
                filt.post_trigger()
                # Runs counted by the output time: it changes only when trigger_code() was executed
                self.assertEqual(filt.out_comm.generation_time, t)
                ran_steps.append(step)
                out.append(np.array(filt.out_comm.value))
        return ran_steps, np.array(out)

    def anti_windup_data(self):
        return TestAppliedCommand().anti_windup_data(gain=[self.G])

    def two_sensor_data(self, g1=0.5, g2=0.25):
        """x += g1 s1 + g2 s2, y = x (updated state): the output is the running sum."""
        return SsrFilterData.from_phases(np.eye(1), np.array([[g1, g2]]), np.eye(1), np.zeros((1, 2)),
                                         output_uses_new_state=True, sensor_inputs=[1, 1],
                                         target_device_idx=CPU)

    def test_applied_command_with_slow_sensor_runs_at_sensor_steps(self):
        ran, out = self.drive(self.make(self.anti_windup_data()), applied=True)
        # Before the change: forced into timed mode, error without simul_params
        self.assertEqual(ran, self.FRAMES)
        expected = [self.applied_value(k) + self.G * self.sensor_value(k) for k in self.FRAMES]
        np.testing.assert_allclose(out[:, 0], expected, rtol=0, atol=1e-14)

    def test_applied_command_same_as_timed_with_dt(self):
        ran, out = self.drive(self.make(self.anti_windup_data()), applied=True)
        ran_t, out_t = self.drive(self.make(self.anti_windup_data(), timed=True), applied=True)
        self.assertEqual(ran, ran_t)
        np.testing.assert_allclose(out, out_t, rtol=0, atol=1e-14)

    def test_two_sensors_same_rate_run_at_sensor_steps(self):
        ran, out = self.drive(self.make(self.two_sensor_data()), n_sensors=2)
        # Fails before the change: several sensors forced timed mode (needs simul_params)
        self.assertEqual(ran, self.FRAMES)
        steps = np.array(self.FRAMES)
        increments = 0.5 * self.sensor_value(steps, 0) + 0.25 * self.sensor_value(steps, 1)
        np.testing.assert_allclose(out[:, 0], np.cumsum(increments), rtol=0, atol=1e-14)

    def test_two_sensors_same_as_timed_with_dt(self):
        ran, out = self.drive(self.make(self.two_sensor_data()), n_sensors=2)
        ran_t, out_t = self.drive(self.make(self.two_sensor_data(), timed=True), n_sensors=2)
        self.assertEqual(ran, ran_t)
        np.testing.assert_allclose(out, out_t, rtol=0, atol=1e-14)

    def test_two_sensors_partial_refresh_rejected(self):
        # Sensor 0 at the frames, sensor 1 at other steps: error at the first frame, step 1
        with self.assertRaisesRegex(ValueError, 'only the sensors'):
            self.drive(self.make(self.two_sensor_data()), n_sensors=2,
                       refreshed_at=[self.FRAMES, [2, 4]])

    def test_gain_mod_every_step_does_not_trigger(self):
        g, gm = 0.5, 2.0
        data = SsrFilterData.from_integrator([g], target_device_idx=CPU)
        ran, out = self.drive(self.make(data), gain_mod=gm)
        self.assertEqual(ran, self.FRAMES)
        # Each sensor value integrated once: n * g * s * gain_mod with the sensor values of the frames
        # (before the change gain_mod triggered at every step and the value would be integrated twice)
        expected = np.cumsum([g * gm * self.sensor_value(k) for k in self.FRAMES])
        np.testing.assert_allclose(out[:, 0], expected, rtol=0, atol=1e-14)

    def test_gain_mod_constant_sensor_integrates_n_times(self):
        from iteras.base_value import BaseValue
        g, gm, s_value = 0.5, 2.0, 3.0
        filt = self.make(SsrFilterData.from_integrator([g], target_device_idx=CPU))
        s = BaseValue(value=np.array([s_value]), target_device_idx=CPU)
        mod = BaseValue(value=np.array([gm]), target_device_idx=CPU)
        filt.inputs['delta_comm'].set(s)
        filt.inputs['gain_mod'].set(mod)
        filt.setup()
        n_frames = 0
        for step in range(8):
            t = filt.seconds_to_t(0.001 * step)
            mod.generation_time = t
            if step % 2 == 1:
                s.generation_time = t
            if filt.check_ready(t):
                filt.trigger()
                filt.post_trigger()
                n_frames += 1
        self.assertEqual(n_frames, 4)
        # n g s gain_mod, not 2 n (the old behaviour integrated at every gain_mod refresh)
        self.assertAlmostEqual(float(filt.out_comm.value[0]), n_frames * g * s_value * gm, places=12)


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



# Products of SsrFilter with the model matrices stored sparse (SparseColumns on GPU, scipy on CPU)
A2 = np.array([[0.9, 0.1], [-0.2, 0.7]])
B2 = np.array([[0.5], [0.3]])
C2 = np.array([[1.0, -0.4]])
D2 = np.array([[0.2]])


def coupled_filters(n_filters=200, **kwargs):
    """n_filters identical filters of 2 coupled states, in block-diagonal matrices."""
    return SsrFilterData([A2] * n_filters, [B2] * n_filters, [C2] * n_filters, [D2] * n_filters,
                         **kwargs)


def run_filter(data, inputs, target_device_idx, precision, accelerate=False, **filter_kwargs):
    """Out_comm of an SsrFilter fed with inputs[k] (one row per step), as a float64 array."""
    from iteras.accelerator import Accelerator
    from iteras.data_objects.accelerator import Accelerator as AcceleratorOptions
    from iteras.base_value import BaseValue
    from iteras.processing_objects.ssr_filter import SsrFilter
    dtype = np.float32 if precision == 1 else np.float64
    xp = np if target_device_idx < 0 else specula.cp
    inp = BaseValue(value=np.zeros(inputs.shape[1], dtype=dtype), target_device_idx=target_device_idx)
    filt = SsrFilter(data, target_device_idx=target_device_idx, precision=precision, **filter_kwargs)
    filt.inputs['delta_comm'].set(inp)
    if accelerate:
        Accelerator(AcceleratorOptions(on_error='raise')).apply([filt])
    filt.setup()
    out = []
    for step, u in enumerate(inputs):
        t = filt.seconds_to_t(0.001 * (step + 1))
        inp.value[:] = xp.asarray(u, dtype=dtype)
        inp.generation_time = t
        filt.check_ready(t)
        filt.trigger()
        filt.post_trigger()
        out.append(cpuArray(filt.outputs['out_comm'].value).astype(np.float64))
    return np.array(out), filt


def numpy_recursion(data, inputs):
    """Independent float64 recursion x <- A x + B u, y = C x_new + D u, with dense matrices."""
    A, B, C, D = (data.to_dense(name) for name in 'ABCD')
    x = np.zeros(A.shape[0])
    out = []
    for u in inputs:
        x = A @ x + B @ u
        out.append(C @ x + D @ u)
    return np.array(out)


def cpu_and_gpu_devices():
    """(target_device_idx, precision, rtol) to test: always CPU, GPU only if cupy is available."""
    cases = [(CPU, 0, 1e-12), (CPU, 1, 1e-6)]
    if specula.cp is not None:
        cases += [(0, 0, 1e-12), (0, 1, 1e-6)]
    return cases


class TestSparseProducts(unittest.TestCase):

    # SparseColumns.from_scipy

    @staticmethod
    def random_sparse(seed=3, shape=(30, 40), density=0.1):
        return scipy.sparse.random(*shape, density=density, format='csr',
                                   random_state=np.random.RandomState(seed))

    def check_from_scipy(self, xp, dtype, rtol):
        m = self.random_sparse()
        v = np.random.default_rng(4).standard_normal(m.shape[0])
        w = SparseColumns.from_scipy(m, xp, dtype=dtype)
        self.assertEqual(w.w.dtype, dtype)
        expected = v @ m.toarray()
        y = w.vecmat(xp.asarray(v.astype(dtype)))
        np.testing.assert_allclose(cpuArray(y), expected, rtol=rtol, atol=rtol)

    def test_from_scipy_matches_vecmat_cpu(self):
        self.check_from_scipy(np, np.float64, 1e-12)

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_from_scipy_matches_vecmat_gpu(self):
        self.check_from_scipy(specula.cp, np.float32, 1e-5)

    def test_from_scipy_default_dtype_is_that_of_m(self):
        m = self.random_sparse().astype(np.float32)
        self.assertEqual(SparseColumns.from_scipy(m, np).w.dtype, np.float32)
        self.assertEqual(SparseColumns.from_scipy(m, np, dtype=np.float64).w.dtype, np.float64)

    def test_from_scipy_keeps_explicit_zeros(self):
        # Column 0 has 3 stored elements, one of them an explicit zero
        m = scipy.sparse.csc_matrix((np.array([1.0, 0.0, 2.0, 5.0]),
                                     np.array([0, 1, 3, 2]), np.array([0, 3, 4])), shape=(4, 2))
        self.assertEqual(m.nnz, 4)
        w = SparseColumns.from_scipy(m, np)
        self.assertEqual(w.kmax, 3)
        v = np.array([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(w.vecmat(v), v @ m.toarray(), rtol=1e-12)

    def test_from_scipy_empty_matrix(self):
        m = scipy.sparse.csr_matrix((5, 7))
        w = SparseColumns.from_scipy(m, np)
        self.assertEqual(w.kmax, 1)
        np.testing.assert_array_equal(w.vecmat(np.ones(5)), np.zeros(7))

    # Choice of the sparse or dense products

    def test_automatic_choice_many_filters_is_sparse(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        filt = SsrFilter(coupled_filters(), target_device_idx=CPU, precision=0)
        self.assertEqual({k: v.sparse for k, v in filt._matvec.items()},
                         {'A': True, 'B': True, 'C': True, 'D': True})

    def test_automatic_choice_small_systems_are_dense(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        legacy = SsrFilterData(A2, B2, C2, D2, target_device_idx=CPU)
        filt = SsrFilter(legacy, target_device_idx=CPU, precision=0)
        self.assertFalse(any(v.sparse for v in filt._matvec.values()))

    def test_automatic_choice_integrator(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        data = SsrFilterData.from_integrator([0.5, 0.3], target_device_idx=CPU)
        filt = SsrFilter(data, target_device_idx=CPU, precision=0)
        # D has no stored element (zero per row <= threshold): sparse, an empty product
        self.assertEqual({k: v.sparse for k, v in filt._matvec.items()},
                         {'A': False, 'B': False, 'C': False, 'D': True})

    def test_forced_choice(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        for sparse in (True, False):
            for data in (coupled_filters(), SsrFilterData(A2, B2, C2, D2, target_device_idx=CPU)):
                with self.subTest(sparse=sparse, total_states=data.total_states):
                    filt = SsrFilter(data, sparse=sparse, target_device_idx=CPU, precision=0)
                    self.assertTrue(all(v.sparse is sparse for v in filt._matvec.values()))

    # Sparse = dense

    def test_sparse_equals_dense_and_numpy(self):
        data = coupled_filters(target_device_idx=CPU)
        inputs = np.random.default_rng(11).standard_normal((8, 200))
        expected = numpy_recursion(data, inputs)
        for device, precision, rtol in cpu_and_gpu_devices():
            with self.subTest(device=device, precision=precision):
                data = coupled_filters(target_device_idx=device, precision=precision)
                dense, _ = run_filter(data, inputs, device, precision, sparse=False)
                sparse, filt = run_filter(data, inputs, device, precision, sparse=True)
                self.assertTrue(all(v.sparse for v in filt._matvec.values()))
                np.testing.assert_allclose(sparse, dense, rtol=rtol, atol=rtol)
                np.testing.assert_allclose(sparse, expected, rtol=1e-6, atol=1e-6)

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_sparse_in_cuda_graph(self):
        data = coupled_filters(target_device_idx=0, precision=1)
        inputs = np.random.default_rng(12).standard_normal((8, 200))
        ref, _ = run_filter(data, inputs, 0, 1, sparse=None)
        with self.assertNoLogs('iteras.accelerator', level='WARNING'):
            out, filt = run_filter(data, inputs, 0, 1, accelerate=True, sparse=None)
        self.assertEqual(filt._accel.status, 'accelerated')
        self.assertTrue(all(v.sparse for v in filt._matvec.values()))
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    def test_mimo_sparse(self):
        # 40 states, 2 inputs, 3 outputs; B has one non-zero per row: with sparse=None it is
        # dense (1 > 0.125 * 2), so sparse=True is forced to exercise it
        n = 40
        rng = np.random.default_rng(13)
        A = 0.5 * np.eye(n) + 0.1 * np.eye(n, k=1)
        B = np.zeros((n, 2))
        B[np.arange(n), np.arange(n) % 2] = rng.standard_normal(n)
        C = np.zeros((3, n))
        C[np.arange(3), [0, 17, 39]] = 1.0
        D = rng.standard_normal((3, 2))
        data = SsrFilterData.from_phases(A, B, C, D, output_uses_new_state=True, target_device_idx=CPU)
        inputs = rng.standard_normal((6, 2))
        dense, fd = run_filter(data, inputs, CPU, 0, sparse=False)
        sparse, fs = run_filter(data, inputs, CPU, 0, sparse=True)
        self.assertEqual(sparse.shape, (6, 3))
        self.assertFalse(any(v.sparse for v in fd._matvec.values()))
        self.assertTrue(all(v.sparse for v in fs._matvec.values()))
        self.assertFalse(run_filter(data, inputs, CPU, 0)[1]._matvec['B'].sparse)
        np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sparse, numpy_recursion(data, inputs), rtol=1e-12, atol=1e-12)

    def test_zero_state_system(self):
        D = np.array([[1.0, 2.0], [3.0, 4.0]])
        data = SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0)), D,
                                         target_device_idx=CPU)
        inputs = np.random.default_rng(14).standard_normal((4, 2))
        for sparse in (True, False):
            with self.subTest(sparse=sparse):
                out, _ = run_filter(data, inputs, CPU, 0, sparse=sparse)
                np.testing.assert_allclose(out, inputs @ D.T, rtol=1e-12, atol=1e-12)

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_zero_state_system_gpu(self):
        # A (0, 0), B (0, 2), C (2, 0): no product (the GPU kernels would get 0 rows or columns)
        D = np.array([[1.0, 2.0], [3.0, 4.0]])
        data = SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0)), D,
                                         target_device_idx=0, precision=1)
        inputs = np.random.default_rng(14).standard_normal((4, 2))
        for sparse in (None, True, False):
            for accelerate in (False, True):
                with self.subTest(sparse=sparse, accelerate=accelerate):
                    out, filt = run_filter(data, inputs, 0, 1, accelerate=accelerate, sparse=sparse)
                    if accelerate:
                        self.assertEqual(filt._accel.status, 'accelerated')
                    np.testing.assert_allclose(out, inputs @ D.T, rtol=1e-6, atol=1e-6)

    def test_large_system_is_sparse_and_fast(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        data = SsrFilterData(*chain_filters(1000), target_device_idx=CPU)
        t0 = time.perf_counter()
        filt = SsrFilter(data, sparse=None, target_device_idx=CPU, precision=0)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertTrue(all(v.sparse for v in filt._matvec.values()))
        out, _ = run_filter(data, np.ones((3, 1000)), CPU, 0)
        self.assertEqual(out.shape, (3, 1000))
        self.assertTrue(np.all(np.isfinite(out)))


def random_periodic_model(T, n, sensor_inputs, command_inputs, p, schedule, seed, device=CPU,
                          precision=0, output_uses_new_state=True):
    """
    Periodic model whose A, B, C, D are all different at each phase, with dense random matrices
    (states coupled to each other, so that a wrong phase changes the result). B_t and D_t have
    exact zero columns for the sensors not refreshed at phase t.
    """
    rng = np.random.default_rng(seed)
    m = sum(sensor_inputs) + command_inputs
    schedule = np.asarray(schedule, dtype=bool)
    A, B, C, D = [], [], [], []
    for t in range(T):
        a = rng.standard_normal((n, n))
        A.append(0.7 * a / np.abs(np.linalg.eigvals(a)).max())      # spectral radius 0.7
        b, d = rng.standard_normal((n, m)), rng.standard_normal((p, m))
        for refreshed, a_, b_ in zip(schedule[t], np.cumsum([0] + list(sensor_inputs))[:-1], sensor_inputs):
            if not refreshed:
                b[:, a_:a_ + b_] = 0
                d[:, a_:a_ + b_] = 0
        B.append(b)
        D.append(d)
        C.append(rng.standard_normal((p, n)))
    return SsrFilterData.from_phases(A, B, C, D, output_uses_new_state=output_uses_new_state,
                                     sensor_inputs=list(sensor_inputs), command_inputs=command_inputs,
                                     sensor_schedule=schedule, target_device_idx=device,
                                     precision=precision)


def periodic_recursion(data, u_log):
    """
    Independent float64 recursion with the dense matrices of each phase (model step k has phase
    k mod T): x <- A_t x + B_t u, y = C_t x_new + D_t u (or C_t x + D_t u), u_log[k] is the full u.
    """
    T = data.n_phases
    dense = [{name: data.to_dense(name, t) for name in 'ABCD'} for t in range(T)]
    x = np.zeros(dense[0]['A'].shape[0])
    out = []
    for k, u in enumerate(u_log):
        M = dense[k % T]
        x_new = M['A'] @ x + M['B'] @ u
        out.append(M['C'] @ (x_new if data.output_uses_new_state else x) + M['D'] @ u)
        x = x_new
    return np.array(out)


def drive_periodic(data, n_steps, device, precision, accelerate=False, capture_after=1, seed=0,
                   **filter_kwargs):
    """
    Run an SsrFilter of a periodic model for n_steps loop steps (loop time step 1 ms, one model
    step per loop step, so the phase of step k is k mod T). Each sensor is refreshed with random
    values exactly at the steps of the sensor_schedule; at the other steps its input is NaN (a
    stale value must not be used). The applied command, if any, has new random values at every step.

    Returns (out_comm of each step as float64, the full u of each step as float64, the filter,
    the phase at which the graph was captured, None if not captured).
    """
    from iteras.accelerator import Accelerator
    from iteras.data_objects.accelerator import Accelerator as AcceleratorOptions
    from iteras.data_objects.sim_params import SimParams
    from iteras.base_value import BaseValue
    from iteras.processing_objects.ssr_filter import SsrFilter
    xp = np if device < 0 else specula.cp
    dtype = np.float32 if precision == 1 else np.float64
    T, sizes = data.n_phases, list(data.sensor_inputs)
    rng = np.random.default_rng(seed)
    # Rounded to single precision, so that both precisions see the same input
    values = [rng.standard_normal((n_steps, s)).astype(np.float32).astype(np.float64) for s in sizes]
    commands = rng.standard_normal((n_steps, data.command_inputs)).astype(np.float32).astype(np.float64)

    filt = SsrFilter(data, simul_params=SimParams(time_step=0.001, total_time=1.0),
                     target_device_idx=device, precision=precision, **filter_kwargs)
    sensors = [BaseValue(value=xp.full(s, xp.nan, dtype=dtype), target_device_idx=device) for s in sizes]
    if len(sensors) == 1:
        filt.inputs['delta_comm'].set(sensors[0])
    else:
        filt.inputs['delta_comm_list'].set(sensors)
    command = BaseValue(value=xp.zeros(data.command_inputs, dtype=dtype), target_device_idx=device)
    if data.command_inputs > 0:
        filt.inputs['in_applied_command'].set(command)
    if accelerate:
        Accelerator(AcceleratorOptions(on_error='raise', capture_after=capture_after)).apply([filt])
    filt.setup()

    out, u_log, captured = [], [], None
    for step in range(n_steps):
        t = filt.seconds_to_t(0.001 * step)
        phase = step % T
        u = []
        for s, sensor in enumerate(sensors):
            if data.sensor_schedule[phase, s]:
                sensor.value[:] = xp.asarray(values[s][step], dtype=dtype)
                sensor.generation_time = t
                u.append(values[s][step])
            else:
                sensor.value[:] = xp.nan
                u.append(np.zeros(sizes[s]))
        if data.command_inputs > 0:
            command.value[:] = xp.asarray(commands[step], dtype=dtype)
            command.generation_time = t
        u_log.append(np.concatenate(u + [commands[step]]))
        assert filt.check_ready(t), f'step {step}: not triggered'
        # prepare_trigger() has put the matrices of the phase of this step into the working
        # arrays, before the graph is launched (also at a step driven by the clock)
        assert filt._phase == phase, (step, filt._phase, phase)
        for name in 'ABCD':
            matvec = filt._matvec[name]
            if matvec._dense is not None:
                np.testing.assert_allclose(cpuArray(matvec._work), data.to_dense(name, phase),
                                           rtol=1e-6, atol=1e-6, err_msg=f'step {step}, {name}')
        filt.trigger()
        filt.post_trigger()
        if accelerate and captured is None and filt._accel.status == 'accelerated':
            captured = phase
        out.append(cpuArray(filt.out_comm.value).astype(np.float64))
    return np.array(out), np.array(u_log), filt, captured


class TestPeriodicCudaGraph(unittest.TestCase):
    """
    Periodic models (T > 1) in a CUDA graph: each matrix reads one fixed working array, into which
    SsrFilter.prepare_trigger() copies, in place, the values of the phase of the step (only for the
    matrices that change between phases). The results with and without the graph must be equal, and
    equal to an independent float64 recursion with the dense matrices of each phase.
    """

    @staticmethod
    def tol(precision):
        return 1e-12 if precision == 0 else 1e-6

    def check_graph(self, data, n_steps, precision, capture_after=1, seed=0, expect_capture_phase=None,
                    **kwargs):
        """Graph == no graph == recursion. Returns (accelerated filter)."""
        tol = self.tol(precision)
        ref, u_log, _, _ = drive_periodic(data, n_steps, 0, precision, seed=seed, **kwargs)
        with self.assertNoLogs('iteras.accelerator', level='WARNING'):
            acc, _, filt, captured = drive_periodic(data, n_steps, 0, precision, accelerate=True,
                                                    capture_after=capture_after, seed=seed, **kwargs)
        self.assertEqual(filt._accel.status, 'accelerated')
        self.assertIsNotNone(captured)
        if expect_capture_phase is not None:
            self.assertEqual(captured, expect_capture_phase)
        expected = periodic_recursion(data, u_log)
        self.assertGreater(np.abs(expected).max(), 0.1)     # not a trivial comparison
        np.testing.assert_allclose(acc, ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(ref, expected, rtol=tol, atol=tol)
        np.testing.assert_allclose(acc, expected, rtol=tol, atol=tol)
        # The phases make a difference: the output is not that of the phase 0 at all steps
        T = data.n_phases
        self.assertFalse(np.allclose(expected[T:2 * T], expected[:T], rtol=1e-3, atol=1e-3))
        return filt

    # Accelerated == not accelerated == recursion

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_all_matrices_change_every_phase(self):
        for T in (2, 3):
            for sparse in (True, False):
                for precision in (0, 1):
                    with self.subTest(T=T, sparse=sparse, precision=precision):
                        data = random_periodic_model(T, 4, [2], 0, 3, np.ones((T, 1)), seed=T,
                                                     device=0, precision=precision)
                        filt = self.check_graph(data, 5 * T, precision, sparse=sparse)
                        for name in 'ABCD':
                            self.assertFalse(filt._matvec[name].constant)
                            self.assertEqual(filt._matvec[name].sparse, sparse)

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_automatic_sparse_choice_large_block_diagonal(self):
        # 200 modes of 2 coupled states, a different filter at each of the 2 phases
        rng = np.random.default_rng(5)
        T, n_modes = 2, 200
        shapes = {'A': (2, 2), 'B': (2, 1), 'C': (1, 2), 'D': (1, 1)}
        mats = {}
        for name, shape in shapes.items():
            mats[name] = []
            for _ in range(T):
                blocks = [rng.standard_normal(shape) for _ in range(n_modes)]
                if name == 'A':
                    blocks = [0.4 * np.eye(2) + 0.2 * b for b in blocks]    # stable
                mats[name].append(scipy.sparse.block_diag(blocks).tocsr())
        A = mats['A']
        for precision in (0, 1):
            with self.subTest(precision=precision):
                data = SsrFilterData.from_phases(A, mats['B'], mats['C'], mats['D'],
                                                 output_uses_new_state=True, target_device_idx=0,
                                                 precision=precision)
                filt = self.check_graph(data, 8, precision, sparse=None)
                self.assertTrue(all(v.sparse and not v.constant for v in filt._matvec.values()))

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_multirate_two_sensors_with_applied_command(self):
        # The slow sensor (2 inputs) is refreshed only at phase 1 of 3: zero columns in B_t, D_t at
        # phases 0 and 2. The applied command (last input) has new values at every step.
        schedule = [[True, False], [True, True], [True, False]]
        for output_uses_new_state in (True, False):
            for sparse in (None, True, False):
                for precision in (0, 1):
                    with self.subTest(new_state=output_uses_new_state, sparse=sparse, precision=precision):
                        data = random_periodic_model(3, 4, [1, 2], 2, 3, schedule, seed=7, device=0,
                                                     precision=precision,
                                                     output_uses_new_state=output_uses_new_state)
                        self.check_graph(data, 15, precision, sparse=sparse)

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_clock_driven_steps_use_their_phase(self):
        # T = 2, one sensor refreshed at phase 0 only: at the odd steps no sensor is refreshed
        # (row of the schedule all False) and the filter runs by the clock. B_1 = D_1 = 0, but
        # A_1 and C_1 differ from A_0, C_0: a graph using the phase of the last frame would be wrong
        # (drive_periodic checks that prepare_trigger() sets the phase of the step before each trigger)
        for sparse in (None, True, False):
            for precision in (0, 1):
                with self.subTest(sparse=sparse, precision=precision):
                    data = random_periodic_model(2, 3, [2], 0, 2, [[True], [False]], seed=9,
                                                 device=0, precision=precision)
                    filt = self.check_graph(data, 12, precision, sparse=sparse)
                    self.assertFalse(filt._matvec['A'].constant)
                    self.assertFalse(filt._matvec['C'].constant)
                    self.assertFalse(filt._matvec['B'].constant)   # zero at phase 1 only

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_graph_captured_at_any_phase(self):
        # The graph is captured at the trigger number capture_after + 1, i.e. at the step
        # capture_after (the first step is 0), of phase capture_after mod T; several periods follow
        for T in (2, 3):
            for capture_after in (1, 2, 3, 4):
                for sparse in (True, False):
                    with self.subTest(T=T, capture_after=capture_after, sparse=sparse):
                        data = random_periodic_model(T, 4, [2], 1, 3, np.ones((T, 1)), seed=20 + T,
                                                     device=0, precision=0)
                        self.check_graph(data, capture_after + 4 * T, 0, capture_after=capture_after,
                                         expect_capture_phase=capture_after % T, sparse=sparse)

    # Constant matrices are not copied, the working array is updated in place

    def check_constant_flags(self, device, precision):
        rng = np.random.default_rng(3)
        A, C = rng.standard_normal((3, 3)) * 0.2, rng.standard_normal((2, 3))
        B = [rng.standard_normal((3, 2)) for _ in range(2)]
        D = [rng.standard_normal((2, 2)) for _ in range(2)]
        data = SsrFilterData.from_phases([A, A.copy()], B, [C, C.copy()], D, output_uses_new_state=True,
                                         target_device_idx=device, precision=precision)
        const = SsrFilterData.from_phases(A, B[0], C, D[0], target_device_idx=device, precision=precision)
        for sparse in (None, True, False):
            with self.subTest(device=device, precision=precision, sparse=sparse):
                _, _, filt, _ = drive_periodic(data, 4, device, precision, sparse=sparse)
                for name, constant in zip('ABCD', (True, False, True, False)):
                    matvec = filt._matvec[name]
                    self.assertIs(matvec.constant, constant, name)
                    self.assertEqual(matvec._phases is None, constant, name)
                    if not constant:
                        self.assertEqual(matvec._phases.shape[0], 2)
                _, _, filt, _ = drive_periodic(const, 3, device, precision, sparse=sparse)
                for name in 'ABCD':
                    self.assertTrue(filt._matvec[name].constant)
                    self.assertIsNone(filt._matvec[name]._phases)

    def test_constant_matrices_have_no_copies(self):
        for device, precision, _ in cpu_and_gpu_devices():
            self.check_constant_flags(device, precision)

    def test_working_array_is_updated_in_place(self):
        for device, precision, _ in cpu_and_gpu_devices():
            for sparse in (True, False):
                with self.subTest(device=device, precision=precision, sparse=sparse):
                    data = random_periodic_model(2, 3, [2], 0, 2, [[True], [True]], seed=2,
                                                 device=device, precision=precision)
                    out, u_log, filt, _ = drive_periodic(data, 1, device, precision, sparse=sparse)
                    works = {name: m._work for name, m in filt._matvec.items()}
                    if device >= 0:
                        pointers = {name: w.data.ptr for name, w in works.items()}
                    before = {name: cpuArray(w).copy() for name, w in works.items()}
                    # More steps on the same filter: the phase alternates 0, 1
                    xp = np if device < 0 else specula.cp
                    for phase in (1, 0, 1):
                        filt._phase = phase
                        for matvec in filt._matvec.values():
                            matvec.set_phase(phase)
                        for name, matvec in filt._matvec.items():
                            self.assertIs(matvec._work, works[name])
                            if device >= 0:
                                self.assertEqual(matvec._work.data.ptr, pointers[name])
                            else:
                                self.assertTrue(np.shares_memory(matvec._work, works[name]))
                            # The two phases differ, and the working array holds the current one
                            np.testing.assert_array_equal(cpuArray(matvec._work),
                                                          cpuArray(matvec._phases[phase]))
                            self.assertEqual(np.array_equal(cpuArray(matvec._work), before[name]),
                                             phase == 0)

    def test_can_accelerate_always_true(self):
        from iteras.processing_objects.ssr_filter import SsrFilter
        from iteras.data_objects.sim_params import SimParams
        data = random_periodic_model(2, 3, [2], 0, 2, [[True], [False]], seed=1)
        filt = SsrFilter(data, simul_params=SimParams(time_step=0.001, total_time=1.0),
                         target_device_idx=CPU, precision=0)
        self.assertIs(filt.can_accelerate(), True)

    # CPU

    def test_cpu_periodic_equals_recursion(self):
        models = {
            'all_change': random_periodic_model(3, 4, [2], 0, 3, np.ones((3, 1)), seed=31),
            'multirate_command': random_periodic_model(3, 4, [1, 2], 2, 3,
                                                       [[True, False], [True, True], [True, False]], seed=32),
            'clock_driven': random_periodic_model(2, 3, [2], 0, 2, [[True], [False]], seed=33),
        }
        for label, data in models.items():
            for sparse in (True, False):
                with self.subTest(model=label, sparse=sparse):
                    out, u_log, filt, _ = drive_periodic(data, 4 * data.n_phases, CPU, 0, sparse=sparse)
                    self.assertTrue(all(m.sparse is sparse for m in filt._matvec.values()))
                    np.testing.assert_allclose(out, periodic_recursion(data, u_log), rtol=1e-12, atol=1e-12)

    def test_model_data_not_modified_by_the_filter(self):
        # set_phase() writes the CSR of the filter, which must not be a view of the model
        data = random_periodic_model(3, 4, [1, 2], 1, 3, [[True, False], [True, True], [True, False]],
                                     seed=41)
        snapshot = {(name, t): data.to_sparse(name, t).data.copy() for name in 'ABCD' for t in range(3)}
        for sparse in (True, False):
            with self.subTest(sparse=sparse):
                drive_periodic(data, 12, CPU, 0, sparse=sparse)
                for (name, t), values in snapshot.items():
                    np.testing.assert_array_equal(data.to_sparse(name, t).data, values, err_msg=f'{name}{t}')

    # Same pattern

    @unittest.skipIf(specula.cp is None, 'Cupy not found')
    def test_gpu_sparse_phases_must_share_the_pattern(self):
        # The check is in the GPU sparse path (SparseColumns): the CPU CSR path does not check it.
        # SsrFilterData gives the phases of a matrix the same pattern, so this is for _MatVec used alone
        from types import SimpleNamespace
        from iteras.processing_objects.ssr_filter import _MatVec
        obj = SimpleNamespace(xp=specula.cp, dtype=np.float32)
        a = scipy.sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]]))
        same_nnz = scipy.sparse.csr_matrix(np.array([[0.0, 1.0], [2.0, 0.0]]))
        more_nnz = scipy.sparse.csr_matrix(np.array([[1.0, 1.0], [0.0, 2.0]]))
        for other in (same_nnz, more_nnz):
            with self.subTest(nnz=other.nnz):
                with self.assertRaisesRegex(ValueError, 'same sparsity pattern'):
                    _MatVec([a, other], obj, sparse=True)
        # Same pattern, different values: accepted, and not constant
        scaled = a.copy()
        scaled.data = 3 * scaled.data
        matvec = _MatVec([a, scaled], obj, sparse=True)
        self.assertFalse(matvec.constant)


class TestYamlParameters(unittest.TestCase):
    """Simul checks the YAML keys against getfullargspec(__init__).args: keyword-only parameters are rejected."""

    def test_all_options_from_yaml(self):
        import yaml
        from specula.simul import Simul
        n = 10  # 10 states: a default sparse=None would choose a sparse A (1 entry per row)
        with tempfile.TemporaryDirectory() as tmp:
            params = {
                'main': {'class': 'SimulParams', 'root_dir': tmp, 'total_time': 0.010, 'time_step': 0.001},
                'gen': {'class': 'ScheduleGenerator', 'scheduled_values': [[1.0]], 'scheduled_times': [],
                        'modes_per_group': 1, 'target_device_idx': -1, 'precision': 0},
                'sensor': {'class': 'WindowedIntegration', 'simul_params_ref': 'main', 'n_elem': 1,
                           'dt': 0.002, 'update_time_on_dt': True, 'inputs': {'input': 'gen.output'}},
                'model': {'class': 'SsrFilterData', 'A': np.eye(n).tolist(), 'B': np.full((n, 1), 0.5).tolist(),
                          'C': np.ones((1, n)).tolist(), 'D': [[0.0]], 'output_uses_new_state': False,
                          'target_device_idx': -1, 'precision': 0},
                'filter': {'class': 'SsrFilter', 'ssr_filter_data_ref': 'model', 'simul_params_ref': 'main',
                           'dt': 0.002, 'start_time': 0.0, 'sparse': False, 'delay': 0,
                           'target_device_idx': -1, 'precision': 0,
                           'inputs': {'delta_comm': 'sensor.output'}},
            }
            path = os.path.join(tmp, 'params.yml')
            with open(path, 'w') as f:
                yaml.dump(params, f)
            sim = Simul(path, speed_report=False)
            sim.run()
            filt = sim.objs['filter']
            self.assertIs(sim.objs['model'].output_uses_new_state, False)
            self.assertIs(filt.output_uses_new_state, False)
            self.assertEqual(filt._dt, filt.seconds_to_t(0.002))
            self.assertIs(filt._matvec['A'].sparse, False)


if __name__ == '__main__':
    unittest.main()
