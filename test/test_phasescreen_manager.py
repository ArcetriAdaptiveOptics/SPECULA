import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import specula
specula.init(0)  # Default target device

from specula import cpuArray
from specula.lib.calc_phasescreen import calc_phasescreen
from specula.lib.phasescreen_manager import phasescreens_manager
from test.specula_testlib import cpu_and_gpu


class TestPhasescreenManager(unittest.TestCase):

    @cpu_and_gpu
    def test_old_cache_file_is_not_read(self, target_device_idx, xp):
        """A file saved by an older version is ignored, the new one is reused."""
        args = dict(L0=[25.0], dimension=64, pixel_pitch=0.5, xp=xp, precision=0, seed=[1])
        old_name = 'ps_seed1_dim64_pixpit0.500_L025.0000_double.fits'
        expected = cpuArray(calc_phasescreen(25.0, 64, 0.5, xp, precision=0, seed=1))

        with tempfile.TemporaryDirectory() as directory:
            fits.writeto(os.path.join(directory, old_name), np.full((64, 64), 7.0))

            first = phasescreens_manager(directory=directory, **args)[0]
            np.testing.assert_array_equal(cpuArray(first), expected)

            new_files = [f for f in os.listdir(directory) if f != old_name]
            self.assertEqual(len(new_files), 1)

            # The second call must read the file, not compute the screen again
            with patch('specula.lib.phasescreen_manager.calc_phasescreen') as calc:
                second = phasescreens_manager(directory=directory, **args)[0]
            calc.assert_not_called()
            np.testing.assert_array_equal(second, expected)

            # Memory-mapped file: Windows cannot delete it while the array exists
            del second


if __name__ == '__main__':
    unittest.main()
