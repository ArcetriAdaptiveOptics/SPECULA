import specula
specula.init(0)  # Default target device

import unittest
from unittest.mock import patch
import numpy as np

from specula.data_objects.intmat import Intmat
from specula.data_objects.ifunc import IFunc
from specula.lib.modal_base_generator import compute_ifs_covmat

from specula import cpuArray
from test.specula_testlib import cpu_and_gpu

NM_PER_RAD = 500.0 / (2 * np.pi)  # rad at 500 nm -> nm
D, R0, L0 = 8.0, 0.15, 25.0
NMODES = 10  # Zernike Noll 2..11


def _covmat(modal_base, oversampling, xp, dtype):
    """Cphi of the modes of modal_base, in rad^2 at 500 nm."""
    return compute_ifs_covmat(modal_base.mask_inf_func, D, modal_base.influence_function,
                              R0, L0, oversampling=oversampling, xp=xp, dtype=dtype)


class TestMmsePriorUnits(unittest.TestCase):
    """Intmat.generate_rec_mmse(): Cphi must be in nm^2 (modes and commands are in nm)."""

    def _modal_base(self, target_device_idx):
        return IFunc(type_str='zernike', npixels=64, nmodes=NMODES, obsratio=0.0,
                     target_device_idx=target_device_idx)

    @cpu_and_gpu
    def test_identity_h_matches_closed_form(self, target_device_idx, xp):
        """With H = I and Cn = sigma^2 I, R = Cphi (Cphi + sigma^2 I)^-1 (Cphi in nm^2)."""
        base = self._modal_base(target_device_idx)
        intmat = Intmat(np.eye(NMODES), target_device_idx=target_device_idx)
        c_nm2 = cpuArray(_covmat(base, 4, xp, base.dtype)).astype(np.float64) * NM_PER_RAD ** 2
        sigma2 = float(np.mean(np.diag(c_nm2)))  # same order as the prior: neither term dominates

        rec = intmat.generate_rec_mmse(R0, L0, D, base, sigma2)
        expected = c_nm2 @ np.linalg.inv(c_nm2 + sigma2 * np.eye(NMODES))
        got = cpuArray(rec.recmat).astype(np.float64)

        np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3 * np.abs(expected).max())

    @cpu_and_gpu
    def test_wiener_gain_is_half_when_noise_equals_signal(self, target_device_idx, xp):
        """Gain = C/(C+sigma^2) = 0.5 for sigma^2 = nm^2 variance of the mode.

        Z5 (oblique astigmatism, index 3 in Z2..Z11) has no covariance with any
        other mode of the set (its partners are Z12, Z13), so the matrix is
        effectively diagonal on that row/column and the gain is the scalar Wiener one.
        """
        base = self._modal_base(target_device_idx)
        j = 3
        intmat = Intmat(np.eye(NMODES), target_device_idx=target_device_idx)
        c_nm2 = cpuArray(_covmat(base, 4, xp, base.dtype)).astype(np.float64) * NM_PER_RAD ** 2

        # Check the assumption: j is uncorrelated with the other modes
        corr = c_nm2[j] / np.sqrt(c_nm2[j, j] * np.diag(c_nm2))
        corr[j] = 0
        self.assertLess(np.abs(corr).max(), 1e-3)

        # Kolmogorov/von Karman sanity: tens of nm rms, not tenths of nm
        self.assertTrue(20 < np.sqrt(c_nm2[j, j]) < 400)

        rec = intmat.generate_rec_mmse(R0, L0, D, base, float(c_nm2[j, j]))
        gain = float(cpuArray(rec.recmat)[j, j])

        self.assertAlmostEqual(gain, 0.5, delta=1e-3)
        # Old, wrong-units prior (rad^2 used as nm^2) would give ~1/(1+NM_PER_RAD^2)
        wrong_gain = 1 / (1 + NM_PER_RAD ** 2)
        self.assertGreater(abs(gain - wrong_gain), 0.4)

    @cpu_and_gpu
    def test_tip_tilt_prior_is_converged(self, target_device_idx, xp):
        """The FFT grid chosen by generate_rec_mmse() is large enough for L0.

        With H = I and sigma^2 = tilt variance, the tilt gain is 0.5 if the
        prior is converged (reference: oversampling 16). On 8 m with
        L0 = 25 m, oversampling 2 loses 15% of the tilt variance: gain 0.46.
        """
        base = self._modal_base(target_device_idx)
        intmat = Intmat(np.eye(NMODES), target_device_idx=target_device_idx)
        for diameter in (8.0, 39.0):
            c_rad2 = compute_ifs_covmat(base.mask_inf_func, diameter, base.influence_function,
                                        R0, L0, oversampling=16, xp=xp, dtype=base.dtype)
            c_nm2 = cpuArray(c_rad2).astype(np.float64) * NM_PER_RAD ** 2
            sigma2 = float(c_nm2[0, 0])
            expected = c_nm2 @ np.linalg.inv(c_nm2 + sigma2 * np.eye(NMODES))

            rec = intmat.generate_rec_mmse(R0, L0, diameter, base, sigma2)
            got = float(cpuArray(rec.recmat)[0, 0])
            self.assertAlmostEqual(got, expected[0, 0], delta=5e-3)

    def test_oversampling_follows_outer_scale(self):
        """Oversampling = 1.25 L0 / D, between 2 (memory on an ELT) and 8 (L0 -> infinity)."""
        base = self._modal_base(-1)
        intmat = Intmat(np.eye(NMODES), target_device_idx=-1)
        for diameter, outer_scale, expected in [(8.0, 25.0, 4), (39.0, 25.0, 2), (8.0, 1e6, 8)]:
            with patch('specula.data_objects.intmat.compute_ifs_covmat',
                       wraps=compute_ifs_covmat) as covmat:
                intmat.generate_rec_mmse(R0, outer_scale, diameter, base, 1e4)
            self.assertEqual(covmat.call_args.kwargs['oversampling'], expected)


if __name__ == '__main__':
    unittest.main()
