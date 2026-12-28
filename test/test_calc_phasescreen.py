import unittest
import numpy as np

import specula
specula.init(0)  # Default target device

from specula import cpuArray
from specula.lib.calc_phasescreen import calc_phasescreen
from test.specula_testlib import cpu_and_gpu

class TestCalcPhasescreen(unittest.TestCase):

    @cpu_and_gpu
    def test_calc_phasescreen_not_finite_first(self, target_device_idx, xp):
        """Test that the non-finite elements are detected."""
        L0 = 25.0
        dimension = 128
        pixel_pitch = 0.01
        precision = 1
        seed = 42

        def mock_sqrt(x):
            nelements = len(x.flat)
            n_10percent = int(0.1 * nelements)+1
            y = x.copy()
            y.flat[:n_10percent] = np.inf
            return y

        original_sqrt = xp.sqrt
        xp.sqrt = mock_sqrt
        try:
            with self.assertRaises(ValueError):
                _ = calc_phasescreen(L0, dimension, pixel_pitch, xp, precision, seed=seed)
        finally:
            xp.sqrt = original_sqrt
        
    @cpu_and_gpu
    def test_calc_phasescreen_not_finite_second(self, target_device_idx, xp):
        """Test that the non-finite elements are detected."""
        L0 = 25.0
        dimension = 128
        pixel_pitch = 0.01
        precision = 1
        seed = 42

        original_sqrt = xp.sqrt

        def mock_sqrt(x):
            '''Return non-finite data on second call'''
            mock_sqrt.counter += 1
            if mock_sqrt.counter == 2:
                nelements = len(x.flat)
                n_10percent = int(0.1 * nelements)+1
                y = x.copy()
                y.flat[:n_10percent] = np.inf
            else:
                y = original_sqrt(x)
            return y
        mock_sqrt.counter = 0

        xp.sqrt = mock_sqrt
        try:
            with self.assertRaises(ValueError):
                _ = calc_phasescreen(L0, dimension, pixel_pitch, xp, precision, seed=seed)
        finally:
            xp.sqrt = original_sqrt
        
    @cpu_and_gpu
    def test_calc_phasescreen_not_finite_overall(self, target_device_idx, xp):
        """Test that the non-finite elements are detected."""
        L0 = 25.0
        dimension = 128
        pixel_pitch = 0.01
        precision = 1
        seed = 42

        phasescreen = calc_phasescreen(L0, dimension, pixel_pitch, xp, precision, seed=seed)

        assert xp.isfinite(phasescreen).all()

    @cpu_and_gpu
    def test_calc_phasescreen_psd_around_zero_frequency(self, target_device_idx, xp):
        """The mean PSD of the rows and columns at k = -1, 0, +1 (in units of
        1/screen side) follows the von Karman spectrum."""
        L0 = 25.0
        r0 = 0.15
        dimension = 64
        pixel_pitch = 0.5
        n_screens = 200

        power = xp.zeros((dimension, dimension))
        for seed in range(n_screens):
            screen = calc_phasescreen(L0, dimension, pixel_pitch, xp, precision=0, seed=seed)
            screen *= (pixel_pitch / r0)**(5./6.)   # to radians
            power += xp.abs(xp.fft.fft2(screen))**2
        power = cpuArray(power) / n_screens / dimension**4

        side = dimension * pixel_pitch
        k = np.fft.fftfreq(dimension, d=pixel_pitch)   # 1/m, in FFT order
        k_squared = k[:, np.newaxis]**2 + k[np.newaxis, :]**2
        theory = 0.0229 * r0**(-5./3.) * (k_squared + L0**-2)**(-11./6.) / side**2

        ratio = power / theory
        # Zeroed by construction: piston and Nyquist row/column
        ratio[0, 0] = np.nan
        ratio[dimension//2, :] = np.nan
        ratio[:, dimension//2] = np.nan

        # Each bin has 100% relative scatter per screen. The worst line is k=0, where
        # k and -k are conjugates: 31 independent bins * 200 screens give a 1.3% std
        # of the mean. 0.1 is more than 6 std, after the known ~1% normalisation offset.
        for n in (-1, 0, 1):   # negative indices are negative frequencies
            with self.subTest(k0=n):
                self.assertAlmostEqual(np.nanmean(ratio[n, :]), 1.0, delta=0.1)
            with self.subTest(k1=n):
                self.assertAlmostEqual(np.nanmean(ratio[:, n]), 1.0, delta=0.1)
