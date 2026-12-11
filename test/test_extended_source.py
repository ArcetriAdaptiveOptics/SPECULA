import specula
specula.init(0)

import unittest
import numpy as np
from specula.processing_objects.extended_source import ExtendedSource
from specula.processing_objects.ext_source_pyramid import ExtSourcePyramid
from specula.data_objects.electric_field import ElectricField
from specula.base_value import BaseValue
from specula import cpuArray


from specula.data_objects.simul_params import SimulParams
from test.specula_testlib import cpu_and_gpu


def make_simul_params(pixel_pupil=100, pixel_pitch=0.01, zenith=0.0):
    return SimulParams(
        pixel_pupil=pixel_pupil,
        pixel_pitch=pixel_pitch,
        zenithAngleInDeg=zenith,
    )


class TestExtendedSource(unittest.TestCase):

    debug_plot = False  # Set to True to enable plotting for debugging
    simul_params = SimulParams(
        pixel_pupil=160,
        pixel_pitch=0.05,
        zenithAngleInDeg=30.0
    )
    size_obj = 0.2
    sampling_lambda_over_d = 1.0
    wavelengthInNm = 589.0

    @cpu_and_gpu
    def test_point_source(self, target_device_idx, xp):
        src = ExtendedSource(
            simul_params=self.simul_params,
            wavelengthInNm=self.wavelengthInNm,
            source_type='POINT_SOURCE',
            sampling_lambda_over_d=self.sampling_lambda_over_d,
            size_obj=None,
            sampling_type='CARTESIAN',
            target_device_idx=target_device_idx,
        )
        src.compute()
        if self.debug_plot:
            src.plot_source()
        self.assertEqual(src.npoints, 1)
        self.assertTrue(np.allclose(src.coeff_flux, 1.0))

    @cpu_and_gpu
    def test_tophat_cartesian(self, target_device_idx, xp):
        src = ExtendedSource(
            simul_params=self.simul_params,
            wavelengthInNm=self.wavelengthInNm,
            source_type='TOPHAT',
            sampling_lambda_over_d=self.sampling_lambda_over_d,
            size_obj=self.size_obj,
            sampling_type='CARTESIAN',
            target_device_idx=target_device_idx,
            )
        src.compute()
        if self.debug_plot:
            src.plot_source()
        self.assertGreater(src.npoints, 1)
        self.assertAlmostEqual(float(np.sum(src.coeff_flux)), 1.0, places=6)

    @cpu_and_gpu
    def test_gauss_cartesian(self, target_device_idx, xp):
        src = ExtendedSource(
            simul_params=self.simul_params,
            wavelengthInNm=self.wavelengthInNm,
            source_type='GAUSS',
            sampling_lambda_over_d=self.sampling_lambda_over_d,
            size_obj=self.size_obj,
            sampling_type='CARTESIAN',
            target_device_idx=target_device_idx,
        )
        src.compute()
        if self.debug_plot:
            src.plot_source()
        self.assertGreater(src.npoints, 1)
        self.assertAlmostEqual(float(np.sum(src.coeff_flux)), 1.0, places=6)

    @cpu_and_gpu
    def test_gauss_cartesian_3d(self, target_device_idx, xp):
        src = ExtendedSource(
            simul_params=self.simul_params,
            focus_height=90000.0,
            layer_height=[70000.0, 80000.0, 90000.0, 100000.0, 110000.0],
            intensity_profile=[0.1, 0.23, 0.34, 0.23, 0.1],
            wavelengthInNm=self.wavelengthInNm,
            source_type='GAUSS',
            sampling_lambda_over_d=self.sampling_lambda_over_d,
            size_obj=self.size_obj,
            sampling_type='CARTESIAN',
            target_device_idx=target_device_idx,
        )
        src.compute()
        if self.debug_plot:
            src.plot_source()
        self.assertGreater(src.npoints, 1)
        self.assertAlmostEqual(float(np.sum(src.coeff_flux)), 1.0, places=6)

    @cpu_and_gpu   
    def test_extended_source_in_pyramid(self, target_device_idx, xp):
        pixel_pupil = self.simul_params.pixel_pupil
        pixel_pitch = self.simul_params.pixel_pitch
        output_resolution = 80
        t = 1

        # Create an extended source
        src = ExtendedSource(
            simul_params=self.simul_params,
            wavelengthInNm=self.wavelengthInNm,
            source_type='GAUSS',
            sampling_lambda_over_d=self.sampling_lambda_over_d,
            size_obj=self.size_obj,
            sampling_type='CARTESIAN',
            target_device_idx=target_device_idx,
        )
        src.compute()

        # Pass it to the pyramid
        pyr = ExtSourcePyramid(
            simul_params=self.simul_params,
            wavelengthInNm=self.wavelengthInNm,
            fov=2.0,
            pup_diam=30,
            output_resolution=output_resolution,
            max_batch_size=64,
        )

        # Flat wavefr
        ef = ElectricField(pixel_pupil, pixel_pupil, pixel_pitch, S0=1,
                           target_device_idx=target_device_idx)
        ef.generation_time = t
        pyr.inputs['in_ef'].set(ef)
        pyr.inputs['ext_source_coeff'].set(src.outputs['coeff'])
        pyr.setup()
        pyr.check_ready(t)

        # Check that the extended source is loaded and parameters are consistent
        self.assertEqual(pyr.mod_steps, src.npoints)
        self.assertEqual(pyr.flux_factor_vector.shape[0], src.npoints)
        self.assertAlmostEqual(float(np.sum(specula.cpuArray(pyr.flux_factor_vector))), 1.0, places=6)

        # Optionally, plot for debug
        if self.debug_plot:
            src.plot_source()

        # Set up the electric field and trigger the pyramid computation
        t = 1
        flat_ef = ElectricField(self.simul_params.pixel_pupil,
                                self.simul_params.pixel_pupil,
                                self.simul_params.pixel_pitch,
                                S0=1,
                                target_device_idx=target_device_idx)
        flat_ef.generation_time = t
        pyr.inputs['in_ef'].set(flat_ef)
        pyr.setup()
        pyr.check_ready(t)
        pyr.trigger()
        pyr.post_trigger()

        # pyramid output
        intensity = pyr.outputs['out_i'].i.copy()
        # Check shape of the output intensity
        self.assertEqual(intensity.shape, (output_resolution, output_resolution))
        # Check that the max intensity is non-zero and minimum intensity is non-negative
        self.assertGreater(np.max(intensity), 0)
        self.assertGreaterEqual(np.min(intensity), 0)

    @cpu_and_gpu
    def test_extended_source_psf_update(self, target_device_idx, xp):
        # Create PSF-based extended source
        psf = np.random.random((64, 64))
        psf /= np.sum(psf)  # Normalize

        src = ExtendedSource(
            simul_params=self.simul_params,
            wavelengthInNm=self.wavelengthInNm,
            source_type='FROM_PSF',
            sampling_lambda_over_d=self.sampling_lambda_over_d,
            initial_psf=psf,
            pixel_scale_psf=0.1,
            sampling_type='CARTESIAN',
            target_device_idx=target_device_idx,
        )

        # Create a new PSF to update with
        new_psf = BaseValue(target_device_idx=target_device_idx)
        new_psf.value = xp.random.random((64, 64))
        new_psf.value /= xp.sum(new_psf.value)
        new_psf.generation_time = 1

        # Connect PSF input
        src.inputs['psf'].set(new_psf)

        # Setup and trigger
        src.setup()
        src.check_ready(1)
        original_flux = src.coeff_flux.copy()

        src.trigger()  # This should update the PSF and recompute
        src.post_trigger()

        # Verify the flux coefficients changed
        self.assertFalse(np.allclose(original_flux, src.coeff_flux))

    @cpu_and_gpu
    def test_validate_parameters_success_and_failures(self, target_device_idx, xp):
        simul_params = make_simul_params()

        # Valid POINT_SOURCE
        ExtendedSource(simul_params, 500, 'POINT_SOURCE', target_device_idx=target_device_idx)

        # Missing size_obj for TOPHAT
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'TOPHAT', target_device_idx=target_device_idx)

        # Missing size_obj for GAUSS
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'GAUSS', target_device_idx=target_device_idx)

        # Invalid source_type
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'INVALID', target_device_idx=target_device_idx)

        # Invalid sampling_type
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'POINT_SOURCE', sampling_type='BAD', target_device_idx=target_device_idx)

        # FROM_PSF missing pixel_scale_psf
        psf = xp.ones((5, 5))
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'FROM_PSF', initial_psf=psf, target_device_idx=target_device_idx)

    @cpu_and_gpu
    def test_is_3d(self, target_device_idx, xp):
        simul_params = make_simul_params()
        src = ExtendedSource(simul_params, 500, 'POINT_SOURCE', target_device_idx=target_device_idx)

        # No layers
        self.assertFalse(src._is_3d())

        # One layer, focus height same
        src.layer_height = [10.]
        src.focus_height = 10.
        self.assertFalse(src._is_3d())

        # One layer, different focus height
        src.focus_height = 20.
        self.assertTrue(src._is_3d())

        # Multiple layers
        src.layer_height = [10., 20.]
        self.assertTrue(src._is_3d())

    @cpu_and_gpu
    def test_compute_tophat_cartesian_and_polar_and_rings(self, target_device_idx, xp):
        '''
        Just check that the computation goes through without errors
        Actual results are not checked.
        '''
        simul_params = make_simul_params()

        # Cartesian
        src = ExtendedSource(simul_params, 500, 'TOPHAT', size_obj=1.0,
                             sampling_type='CARTESIAN', target_device_idx=target_device_idx)
        self.assertGreater(len(src.xx_arcsec), 0)

        # Polar
        src = ExtendedSource(simul_params, 500, 'TOPHAT', size_obj=1.0,
                             sampling_type='POLAR', target_device_idx=target_device_idx)
        self.assertGreater(len(src.xx_arcsec), 0)

        # Rings
        src = ExtendedSource(simul_params, 500, 'TOPHAT', size_obj=1.0,
                             sampling_type='RINGS', n_rings=3, target_device_idx=target_device_idx)
        self.assertGreater(len(src.xx_arcsec), 0)

    @cpu_and_gpu
    def test_compute_gauss_cartesian_and_rings(self, target_device_idx, xp):
        '''
        Just check that the computation goes through without errors
        Actual results are not checked.
        '''
        simul_params = make_simul_params()

        # Cartesian
        src = ExtendedSource(simul_params, 500, 'GAUSS', size_obj=1.0,
                             sampling_type='CARTESIAN', target_device_idx=target_device_idx)
        self.assertGreater(len(src.xx_arcsec), 0)

        # Rings
        src = ExtendedSource(simul_params, 500, 'GAUSS', size_obj=1.0,
                             sampling_type='RINGS', n_rings=3, target_device_idx=target_device_idx)
        self.assertGreater(len(src.xx_arcsec), 0)

    @cpu_and_gpu
    def test_compute_from_psf_polar(self, target_device_idx, xp):
        simul_params = make_simul_params()
        psf = xp.ones((7, 7))

        src = ExtendedSource(simul_params, 500, 'FROM_PSF',
                             initial_psf=psf,
                             pixel_scale_psf=0.1,
                             sampling_type='POLAR',
                             target_device_idx=target_device_idx)
        self.assertGreater(len(src.xx_arcsec), 0)

    @cpu_and_gpu
    def test_from_psf_polar_with_sampl_dist_step(self, target_device_idx, xp):
        simul_params = make_simul_params()
        psf = xp.ones((11, 11))
        psf /= xp.sum(psf)
        src = ExtendedSource(
            simul_params=simul_params,
            wavelengthInNm=500,
            source_type='FROM_PSF',
            initial_psf=psf,
            pixel_scale_psf=0.1,
            sampling_type='POLAR',
            target_device_idx=target_device_idx,
        )
        # Set a sampling distance step to reduce points
        src.sampl_dist_step = 2
        src.compute()
        # All arrays must have the same length
        n = len(src.xx_arcsec)
        self.assertEqual(len(src.yy_arcsec), n)
        self.assertEqual(len(src.coeff_tiltx), n)
        self.assertEqual(len(src.coeff_tilty), n)
        self.assertEqual(len(src.coeff_flux), n)
        self.assertAlmostEqual(float(np.sum(src.coeff_flux)), 1.0, places=6)

    @cpu_and_gpu
    def test_apply_flux_threshold(self, target_device_idx, xp):
        simul_params = make_simul_params()

        src = ExtendedSource(simul_params, 500, 'POINT_SOURCE', target_device_idx=target_device_idx)
        src.coeff_flux = xp.array([1.0, 0.5, 0.1])
        src.xx_arcsec = xp.array([0.1, 0.2, 0.3])
        src.yy_arcsec = xp.array([0.1, 0.2, 0.3])
        src.coeff_tiltx = xp.array([0.1, 0.2, 0.3])
        src.coeff_tilty = xp.array([0.1, 0.2, 0.3])
        src.coeff_focus = xp.array([0.1, 0.2, 0.3])

        src.flux_threshold = 0.5
        src._apply_flux_threshold()

        self.assertTrue(xp.all(src.coeff_flux > 0.2))

    @cpu_and_gpu
    def test_compute_3d_errors(self, target_device_idx, xp):
        simul_params = make_simul_params()

        # Missing intensity_profile
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'TOPHAT', size_obj=1.0,
                           layer_height=[1000.], intensity_profile=None,
                           target_device_idx=target_device_idx)

        # Mismatched lengths
        with self.assertRaises(ValueError):
            ExtendedSource(simul_params, 500, 'TOPHAT', size_obj=1.0,
                           layer_height=[1000., 2000.], intensity_profile=[1.0],
                           target_device_idx=target_device_idx)


    @staticmethod
    def _ramp(n, a=1.0, bx=0.03, by=0.011):
        """Positive, non-symmetric linear ramp p[y, x] = a + bx * x + by * y: reproduced exactly by the
        linear interpolation, and different slopes along x and y catch a swapped axis."""
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        return a + bx * xx + by * yy


    def _src(self, target_device_idx, **kwargs):
        simul_params = SimulParams(pixel_pupil=120, pixel_pitch=0.008333, zenithAngleInDeg=0.0)
        pixel_scale = 0.04

        return ExtendedSource(simul_params=simul_params, wavelengthInNm=589.0, source_type='FROM_PSF',
                              pixel_scale_psf=pixel_scale, target_device_idx=target_device_idx, **kwargs)

    def _check_ramp_values(self, src, n, clip):
        pixel_scale = 0.04  # [arcsec] PSF pixel scale of the FROM_PSF value tests

        # pixel coordinates of the points (the PSF centre is pixel n/2)
        x = np.asarray(src.xx_arcsec, dtype=float) / pixel_scale + n / 2
        y = np.asarray(src.yy_arcsec, dtype=float) / pixel_scale + n / 2
        if clip:
            x, y = np.clip(x, 0, n - 1), np.clip(y, 0, n - 1)
        expected = 1.0 + 0.03 * x + 0.011 * y
        expected /= expected.sum()
        np.testing.assert_allclose(cpuArray(src.coeff_flux), expected, rtol=1e-5, atol=0)

        # tip / tilt coefficients follow the point positions
        np.testing.assert_allclose(cpuArray(src.coeff_tiltx), src._angle_to_tip(np.asarray(src.xx_arcsec)),
                                   rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(cpuArray(src.coeff_tilty), src._angle_to_tip(np.asarray(src.yy_arcsec)),
                                   rtol=1e-5, atol=1e-9)

    @cpu_and_gpu
    def test_polar_interpolated_values(self, target_device_idx, xp):
        n = 41
        src = self._src(target_device_idx, initial_psf=xp.asarray(self._ramp(n)), sampling_type='POLAR',
                        sampling_lambda_over_d=0.5)
        self.assertGreater(src.npoints, 100)
        self._check_ramp_values(src, n, clip=True)        # POLAR clamps outside points to the edge

    @cpu_and_gpu
    def test_cartesian_interpolated_values_and_bounds(self, target_device_idx, xp):
        n = 41
        pixel_scale = 0.04  # [arcsec] PSF pixel scale of the FROM_PSF value tests

        src = self._src(target_device_idx, initial_psf=xp.asarray(self._ramp(n)), sampling_type='CARTESIAN',
                        sampling_lambda_over_d=0.5)
        x = np.asarray(src.xx_arcsec) / pixel_scale + n / 2
        y = np.asarray(src.yy_arcsec) / pixel_scale + n / 2
        # CARTESIAN keeps only the points inside the PSF
        self.assertTrue(np.all((x >= 0) & (x < n - 1) & (y >= 0) & (y < n - 1)))
        self.assertGreater(src.npoints, 100)
        self._check_ramp_values(src, n, clip=False)

    @cpu_and_gpu
    def test_3d_is_the_2d_pattern_per_layer(self, target_device_idx, xp):
        n = 41
        heights = [85000., 90000., 95000.]
        profile = [0.3, 0.5, 0.2]
        tt = np.array([[0.1, -0.2], [0.0, 0.0], [-0.05, 0.3]])
        kw = dict(initial_psf=xp.asarray(self._ramp(n)), sampling_type='POLAR', sampling_lambda_over_d=0.5)
        src2d = self._src(target_device_idx, **kw)
        src3d = self._src(target_device_idx, layer_height=heights, intensity_profile=profile,
                          focus_height=90000., tt_profile=tt, **kw)
        n2 = src2d.npoints
        self.assertEqual(src3d.npoints, len(heights) * n2)
        c2 = cpuArray(src2d.outputs['coeff'].value)
        c3 = cpuArray(src3d.outputs['coeff'].value).reshape(len(heights), n2, 4)
        for i, h in enumerate(src3d.layer_height):
            np.testing.assert_allclose(c3[i, :, 0], c2[:, 0] + src3d._angle_to_tip(tt[i, 0]), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(c3[i, :, 1], c2[:, 1] + src3d._angle_to_tip(tt[i, 1]), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(c3[i, :, 2], src3d._compute_focus_coefficient(h), rtol=1e-5)
            np.testing.assert_allclose(c3[i, :, 3], c2[:, 3] * profile[i], rtol=1e-5, atol=0)

    @cpu_and_gpu
    def test_psf_update_with_crop(self, target_device_idx, xp):
        """trigger() with a new, larger PSF: same source as one built directly from the central crop."""
        n_init, n_in = 41, 101
        big = xp.asarray(self._ramp(n_in, a=2.0, bx=0.007, by=0.019))
        src = self._src(target_device_idx, initial_psf=xp.ones((n_init, n_init)), crop_psf=True,
                        sampling_type='POLAR', sampling_lambda_over_d=0.5)
        psf = BaseValue(value=big, target_device_idx=target_device_idx)
        psf.generation_time = 0
        src.inputs['psf'].set(psf)
        src.check_ready(0)
        src.prepare_trigger(0)
        src.trigger()
        d = (n_in - n_init) // 2
        ref = self._src(target_device_idx, initial_psf=big[d:d + n_init, d:d + n_init],
                        sampling_type='POLAR', sampling_lambda_over_d=0.5)
        np.testing.assert_allclose(cpuArray(src.outputs['coeff'].value), cpuArray(ref.outputs['coeff'].value),
                                   rtol=1e-6, atol=0)

    def test_trigger_without_psf_input(self):
        """No 'psf' input connected (e.g. calibrations with inputs: {}): the initial source is kept."""
        src = self._src(-1, initial_psf=self._ramp(21), sampling_type='POLAR', sampling_lambda_over_d=0.5)
        before = cpuArray(src.outputs['coeff'].value).copy()
        src.check_ready(0)
        src.prepare_trigger(0)
        src.trigger()
        np.testing.assert_array_equal(cpuArray(src.outputs['coeff'].value), before)


    # recenter_crop: with crop_psf, the cut is centred on the spot and the spot keeps its absolute position
    RC_PIXEL_SCALE = 0.04   # [arcsec/px] of the input PSF
    RC_N_IN = 161           # input (instantaneous) PSF
    RC_N_CROP = 61          # crop size (size of initial_psf) -> delta = 50 px

    @staticmethod
    def _rc_spot(n, cy, cx, sigma=12.0):
        """Symmetric Gaussian spot centred at (cy, cx) pixels from the array centre n/2. With sigma 12 px it
        reaches beyond the crop (half size 30 px), so a cut that is not centred on the spot biases its
        centroid, but it is fully inside the input PSF (no truncation there)."""
        yy, xx = np.mgrid[0:n, 0:n].astype(float) - n / 2
        return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))

    def _rc_source(self, target_device_idx, psf, recenter, sampling_type='POLAR'):
        """FROM_PSF source with crop_psf, updated once through trigger() with the PSF psf."""
        src = self._src(target_device_idx, sampling_type=sampling_type, sampling_lambda_over_d=0.5,
                        crop_psf=True, recenter_crop=recenter,
                        initial_psf=np.ones((self.RC_N_CROP, self.RC_N_CROP)))
        value = BaseValue(value=src.to_xp(psf), target_device_idx=target_device_idx)
        value.generation_time = 0
        src.inputs['psf'].set(value)
        src.check_ready(0)
        src.prepare_trigger(0)
        src.trigger()
        return src

    @staticmethod
    def _rc_centroid(src):
        """Flux-weighted centroid of the points [arcsec] (x, y)."""
        f = cpuArray(src.coeff_flux).astype(float)
        x = cpuArray(src.xx_arcsec).astype(float)
        y = cpuArray(src.yy_arcsec).astype(float)
        return np.array([f @ x, f @ y]) / f.sum()

    def _rc_check_coeff_follow_points(self, src):
        np.testing.assert_allclose(cpuArray(src.coeff_tiltx), src._angle_to_tip(cpuArray(src.xx_arcsec)),
                                   rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(cpuArray(src.coeff_tilty), src._angle_to_tip(cpuArray(src.yy_arcsec)),
                                   rtol=1e-5, atol=1e-8)

    @cpu_and_gpu
    def test_recenter_crop_polar_rings_centred_on_spot(self, target_device_idx, xp):
        """POLAR: the central point of the rings is exactly at the spot centroid, and the tip/tilt coefficients
        follow the shifted points."""
        for cy, cx in ((7.3, -12.6), (-20.5, 3.25), (0.0, 0.0)):
            psf = self._rc_spot(self.RC_N_IN, cy, cx)
            src = self._rc_source(target_device_idx, psf, recenter=True)
            true_c = np.array(src._spot_centroid(psf))[::-1] * self.RC_PIXEL_SCALE      # (x, y) [arcsec]
            first = np.array([float(cpuArray(src.xx_arcsec)[0]), float(cpuArray(src.yy_arcsec)[0])])
            np.testing.assert_allclose(first, true_c, atol=1e-5,
                                       err_msg=f'ring centre not on the spot for shift ({cy}, {cx})')
            self._rc_check_coeff_follow_points(src)

    @cpu_and_gpu
    def test_recenter_crop_spot_position_kept(self, target_device_idx, xp):
        """The point cloud moves with the spot (CARTESIAN and POLAR); without recenter_crop the off-centre cut pulls
        the centroid towards the array centre."""
        cy, cx = 7.3, -12.6
        psf = self._rc_spot(self.RC_N_IN, cy, cx)
        true_c = np.array([cx, cy]) * self.RC_PIXEL_SCALE
        for sampling_type in ('POLAR', 'CARTESIAN'):
            src = self._rc_source(target_device_idx, psf, recenter=True, sampling_type=sampling_type)
            # the grid is centred on the spot: one sampling point lies exactly on the centroid
            d = np.hypot(cpuArray(src.xx_arcsec) - true_c[0], cpuArray(src.yy_arcsec) - true_c[1])
            self.assertLess(float(d.min()), 1e-5, f'{sampling_type}: no sampling point on the spot centroid')
            err_on = np.abs(self._rc_centroid(src) - true_c)
            np.testing.assert_array_less(err_on, 0.01 * self.RC_PIXEL_SCALE,
                                         err_msg=f'{sampling_type}: centroid not kept with recenter_crop')
            self._rc_check_coeff_follow_points(src)

            src_off = self._rc_source(target_device_idx, psf, recenter=False, sampling_type=sampling_type)
            err_off = np.abs(self._rc_centroid(src_off) - true_c)
            self.assertTrue(np.all(err_off > 5 * err_on),
                            f'{sampling_type}: expected a biased centroid without recenter_crop '
                            f'(off {err_off}, on {err_on})')

    @cpu_and_gpu
    def test_recenter_crop_shape_independent_of_position(self, target_device_idx, xp):
        """The cut is symmetric about the spot: the points relative to the spot do not depend on where it is."""
        ref = None
        inner = None
        for cy, cx in ((0.0, 0.0), (7.3, -12.6), (-20.5, 3.25)):
            psf = self._rc_spot(self.RC_N_IN, cy, cx)
            src = self._rc_source(target_device_idx, psf, recenter=True)
            c = np.array(src._spot_centroid(psf))[::-1] * self.RC_PIXEL_SCALE
            rel = np.column_stack([cpuArray(src.xx_arcsec) - c[0], cpuArray(src.yy_arcsec) - c[1],
                                   cpuArray(src.coeff_flux)])
            if ref is None:
                ref = rel
                inner = np.hypot(ref[:, 0], ref[:, 1]) < (self.RC_N_CROP / 2 - 1) * self.RC_PIXEL_SCALE
            else:
                np.testing.assert_allclose(rel[:, :2], ref[:, :2], atol=1e-5)
                np.testing.assert_allclose(rel[inner, 2], ref[inner, 2], rtol=0.01)

    @cpu_and_gpu
    def test_recenter_crop_window_clipped_at_array_edge(self, target_device_idx, xp):
        """A spot further off-centre than delta: the window stops at the array edge (no error), the integer
        shift is clipped to delta and the rest goes into the sampling grid, so the rings stay on the spot."""
        delta = (self.RC_N_IN - self.RC_N_CROP) // 2
        cy, cx = delta + 6.4, -3.0
        psf = self._rc_spot(self.RC_N_IN, cy, cx, sigma=5.0)
        src = self._rc_source(target_device_idx, psf, recenter=True)
        self.assertEqual(src._crop_shift[0], delta)
        true_c = np.array(src._spot_centroid(psf))[::-1] * self.RC_PIXEL_SCALE
        first = np.array([float(cpuArray(src.xx_arcsec)[0]), float(cpuArray(src.yy_arcsec)[0])])
        np.testing.assert_allclose(first, true_c, atol=1e-5)
        self._rc_check_coeff_follow_points(src)

    @cpu_and_gpu
    def test_recenter_crop_default_is_centre_crop(self, target_device_idx, xp):
        """recenter_crop=False: no shift, the original centre cut."""
        psf = self._rc_spot(self.RC_N_IN, 7.3, -12.6)
        src = self._rc_source(target_device_idx, psf, recenter=False)
        self.assertEqual(src._crop_shift, (0, 0))
        self.assertEqual(src._grid_offset, (0.0, 0.0))

    @cpu_and_gpu
    def test_recenter_crop_cartesian_symmetric_point_set(self, target_device_idx, xp):
        """CARTESIAN: the same number of points for every spot position, and a point set symmetric about the spot."""
        rng = np.random.default_rng(3)
        npoints = set()
        for cy, cx in rng.uniform(-10, 10, (8, 2)):
            psf = self._rc_spot(self.RC_N_IN, cy, cx)
            src = self._rc_source(target_device_idx, psf, recenter=True, sampling_type='CARTESIAN')
            npoints.add(src.npoints)
            c = np.array(src._spot_centroid(psf))[::-1] * self.RC_PIXEL_SCALE
            rel = np.column_stack([cpuArray(src.xx_arcsec) - c[0], cpuArray(src.yy_arcsec) - c[1]])
            rel = np.round(rel / self.RC_PIXEL_SCALE, 4)
            np.testing.assert_array_equal(np.array(sorted(map(tuple, rel))), np.array(sorted(map(tuple, -rel))),
                                          err_msg=f'point set not symmetric about the spot ({cy:.2f}, {cx:.2f})')
        self.assertEqual(len(npoints), 1, f'number of points changes with the spot position: {npoints}')

    @cpu_and_gpu
    def test_recenter_crop_odd_size_difference(self, target_device_idx, xp):
        """Odd N_in - N_crop: the window centre is half a pixel from the input centre, the points must still
        be at their absolute position (ring centre on the spot, centroid kept)."""
        for n_in, n_crop in ((160, 61), (161, 60), (160, 60), (161, 61)):
            psf = self._rc_spot(n_in, 7.3, -12.6)
            true_c = np.array([-12.6, 7.3]) * self.RC_PIXEL_SCALE
            for sampling_type in ('POLAR', 'CARTESIAN'):
                src = self._src(target_device_idx, sampling_type=sampling_type, sampling_lambda_over_d=0.5,
                                crop_psf=True, recenter_crop=True, initial_psf=np.ones((n_crop, n_crop)))
                value = BaseValue(value=src.to_xp(psf), target_device_idx=target_device_idx)
                value.generation_time = 0
                src.inputs['psf'].set(value)
                src.check_ready(0)
                src.prepare_trigger(0)
                src.trigger()
                d = np.hypot(cpuArray(src.xx_arcsec) - true_c[0], cpuArray(src.yy_arcsec) - true_c[1])
                self.assertLess(float(d.min()), 1e-5, f'{n_in}/{n_crop} {sampling_type}: no point on the spot')
                np.testing.assert_array_less(np.abs(self._rc_centroid(src) - true_c), 0.01 * self.RC_PIXEL_SCALE,
                                             err_msg=f'{n_in}/{n_crop} {sampling_type}: centroid not kept')
                self._rc_check_coeff_follow_points(src)
