import specula
specula.init(0)  # Default target device

import unittest

from specula import np
from specula import cpuArray
from specula.base_value import BaseValue
from specula.data_objects.simul_params import SimulParams
from specula.data_objects.pupilstop import Pupilstop
from specula.data_objects.source import Source
from specula.loop_control import LoopControl
from specula.processing_objects.atmo_propagation import AtmoPropagation
from specula.processing_objects.pupilstop_controller import PupilstopController

from test.specula_testlib import cpu_and_gpu


class TestPupilstopController(unittest.TestCase):

    @cpu_and_gpu
    def test_generation_time_is_refreshed_each_iteration(self, target_device_idx, xp):
        simul_params = SimulParams(pixel_pupil=32, pixel_pitch=1.0)
        pupilstop = Pupilstop(simul_params=simul_params, target_device_idx=target_device_idx)

        controller = PupilstopController(
            pupilstop=pupilstop,
            target_device_idx=target_device_idx
        )
        controller.setup()

        self.assertFalse(controller.update_mask)

        t1 = controller.seconds_to_t(0.001)
        self.assertTrue(controller.check_ready(t1))
        controller.trigger()
        controller.post_trigger()
        self.assertEqual(controller.outputs['out_layer'].generation_time, t1)

        t2 = controller.seconds_to_t(0.002)
        self.assertTrue(controller.check_ready(t2))
        controller.trigger()
        controller.post_trigger()
        self.assertEqual(controller.outputs['out_layer'].generation_time, t2)

    @cpu_and_gpu
    def test_optional_inputs_update_geometry_and_mask(self, target_device_idx, xp):
        simul_params = SimulParams(pixel_pupil=40, pixel_pitch=1.0)
        pupilstop = Pupilstop(simul_params=simul_params, target_device_idx=target_device_idx)

        base_mask = cpuArray(pupilstop.A.copy())

        controller = PupilstopController(
            pupilstop=pupilstop,
            target_device_idx=target_device_idx
        )

        rot = BaseValue(value=[15.0], target_device_idx=target_device_idx)
        shift = BaseValue(value=[2.0, -1.0], target_device_idx=target_device_idx)
        magnification = BaseValue(value=[0.95], target_device_idx=target_device_idx)

        controller.inputs['in_rotation_deg'].set(rot)
        controller.inputs['in_shift_xy_px'].set(shift)
        controller.inputs['in_magnification'].set(magnification)

        controller.setup()

        self.assertTrue(controller.update_mask)

        t = controller.seconds_to_t(0.001)
        rot.generation_time = t
        shift.generation_time = t
        magnification.generation_time = t

        self.assertTrue(controller.check_ready(t))
        controller.trigger()
        controller.post_trigger()

        out_layer = controller.outputs['out_layer']

        self.assertAlmostEqual(controller.rot_in_deg, 15.0)
        np.testing.assert_allclose(controller.shift_xy_in_pixel, [2.0, -1.0], atol=1e-6)
        self.assertAlmostEqual(controller.magnification, 0.95)
        # The geometry is in the mask, not in the layer attributes
        self.assertEqual(out_layer.rotInDeg, 0.0)
        np.testing.assert_array_equal(cpuArray(out_layer.shiftXYinPixel), [0.0, 0.0])
        self.assertEqual(out_layer.magnification, 1.0)
        self.assertEqual(out_layer.generation_time, t)
        self.assertFalse(np.array_equal(cpuArray(out_layer.A), base_mask))

        updated_mask = cpuArray(out_layer.A)
        self.assertEqual(updated_mask.shape, base_mask.shape)
        self.assertTrue(np.any(np.not_equal(updated_mask, base_mask)))

    def _propagated_disc(self, target_device_idx, xp, rot, shift, magnification, connect_inputs):
        """
        Off-axis disc in the mask, after controller and propagation. The geometry comes
        from the pupilstop, or from the controller inputs if connect_inputs is True.
        Returns the disc centre (x, y) from the grid centre and its radius, in pixels.
        """
        n = 100
        simul_params = SimulParams(pixel_pupil=n, pixel_pitch=0.1)
        coord = np.arange(n) - (n - 1) / 2
        disc = (np.hypot(coord[np.newaxis, :] - 20, coord[:, np.newaxis]) < 8).astype(float)
        pupilstop = Pupilstop(simul_params, input_mask=xp.asarray(disc), rotInDeg=rot,
                              shiftXYinPixel=shift, magnification=magnification,
                              target_device_idx=target_device_idx)
        controller = PupilstopController(pupilstop, target_device_idx=target_device_idx)
        if connect_inputs:
            for name, value in (('in_rotation_deg', [rot]), ('in_shift_xy_px', shift),
                                ('in_magnification', [magnification])):
                base_value = BaseValue(value=xp.array(value), target_device_idx=target_device_idx)
                base_value.generation_time = 0
                controller.inputs[name].set(base_value)

        source = Source(polar_coordinates=[0.0, 0.0], magnitude=8, wavelengthInNm=750,
                        target_device_idx=target_device_idx)
        prop = AtmoPropagation(simul_params, source_dict={'src': source},
                               target_device_idx=target_device_idx)
        prop.inputs['atmo_layer_list'].set([])
        prop.inputs['common_layer_list'].set([controller.outputs['out_layer']])

        loop = LoopControl()
        loop.add(controller, idx=0)
        loop.add(prop, idx=1)
        loop.run(run_time=1, dt=1, t0=0)
        amp = cpuArray(prop.outputs['out_src_ef'].A)
        x = (coord[np.newaxis, :] * amp).sum() / amp.sum()
        y = (coord[:, np.newaxis] * amp).sum() / amp.sum()
        return x, y, np.sqrt(amp.sum() / np.pi)

    @cpu_and_gpu
    def test_geometry_is_applied_once(self, target_device_idx, xp):
        """
        A point p of the mask goes to M (R p + shift), once, both when the geometry is
        applied by the propagation (no inputs) and when it is in the mask (inputs).
        """
        for rot, shift, mag in ((0.0, (6.0, 3.0), 1.0), (30.0, (0.0, 0.0), 1.0),
                                (0.0, (0.0, 0.0), 1.2), (30.0, (6.0, 3.0), 1.2)):
            x_expected = mag * (20 * np.cos(np.radians(rot)) + shift[0])
            y_expected = mag * (20 * np.sin(np.radians(rot)) + shift[1])
            for connect_inputs in (False, True):
                with self.subTest(rot=rot, shift=shift, mag=mag, connect_inputs=connect_inputs):
                    x, y, radius = self._propagated_disc(target_device_idx, xp, rot, shift,
                                                         mag, connect_inputs)
                    # The mask is binary: the edge pixels limit the accuracy
                    np.testing.assert_allclose([x, y], [x_expected, y_expected], atol=0.1)
                    np.testing.assert_allclose(radius, mag * 8, atol=0.2)
