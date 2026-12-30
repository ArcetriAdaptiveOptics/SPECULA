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
        # The values from the inputs are not mistaken for values of the pupilstop
        controller.setup()
        self.assertEqual(out_layer.generation_time, t)
        self.assertFalse(np.array_equal(cpuArray(out_layer.A), base_mask))

        updated_mask = cpuArray(out_layer.A)
        self.assertEqual(updated_mask.shape, base_mask.shape)
        self.assertTrue(np.any(np.not_equal(updated_mask, base_mask)))

    def _disc_centre_and_radius(self, mask):
        """Centre (x, y) from the grid centre and radius of a disc, in pixels"""
        mask = cpuArray(mask)
        coord = np.arange(mask.shape[0]) - (mask.shape[0] - 1) / 2
        x = (coord[np.newaxis, :] * mask).sum() / mask.sum()
        y = (coord[:, np.newaxis] * mask).sum() / mask.sum()
        return x, y, np.sqrt(mask.sum() / np.pi)

    def _propagated_disc(self, target_device_idx, xp, rot, shift, magnification, input_names):
        """
        Off-axis disc in the mask, after controller and propagation. The quantities in
        input_names come from the controller inputs, the others from the pupilstop.
        Returns the disc centre (x, y) from the grid centre and its radius, in pixels.
        """
        n = 100
        simul_params = SimulParams(pixel_pupil=n, pixel_pitch=0.1)
        coord = np.arange(n) - (n - 1) / 2
        disc = (np.hypot(coord[np.newaxis, :] - 20, coord[:, np.newaxis]) < 8).astype(float)
        pupilstop = Pupilstop(simul_params, input_mask=xp.asarray(disc),
                              rotInDeg=0.0 if 'in_rotation_deg' in input_names else rot,
                              shiftXYinPixel=(0.0, 0.0) if 'in_shift_xy_px' in input_names else shift,
                              magnification=1.0 if 'in_magnification' in input_names else magnification,
                              target_device_idx=target_device_idx)
        controller = PupilstopController(pupilstop, target_device_idx=target_device_idx)
        for name, value in (('in_rotation_deg', [rot]), ('in_shift_xy_px', shift),
                            ('in_magnification', [magnification])):
            if name in input_names:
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
        return self._disc_centre_and_radius(prop.outputs['out_src_ef'].A)

    @cpu_and_gpu
    def test_geometry_is_applied_once(self, target_device_idx, xp):
        """
        A point p of the mask goes to M (R p + shift), once, with the geometry from the
        pupilstop, from the inputs, or part from one and part from the others.
        """
        all_inputs = ('in_rotation_deg', 'in_shift_xy_px', 'in_magnification')
        for rot, shift, mag in ((0.0, (6.0, 3.0), 1.0), (30.0, (0.0, 0.0), 1.0),
                                (0.0, (0.0, 0.0), 1.2), (30.0, (6.0, 3.0), 1.2)):
            x_expected = mag * (20 * np.cos(np.radians(rot)) + shift[0])
            y_expected = mag * (20 * np.sin(np.radians(rot)) + shift[1])
            for input_names in ((), all_inputs, ('in_rotation_deg',), ('in_shift_xy_px',)):
                with self.subTest(rot=rot, shift=shift, mag=mag, input_names=input_names):
                    x, y, radius = self._propagated_disc(target_device_idx, xp, rot, shift,
                                                         mag, input_names)
                    # The mask is binary: the edge pixels limit the accuracy
                    np.testing.assert_allclose([x, y], [x_expected, y_expected], atol=0.1)
                    np.testing.assert_allclose(radius, mag * 8, atol=0.2)

    @cpu_and_gpu
    def test_same_quantity_from_pupilstop_and_input_raises(self, target_device_idx, xp):
        for attribute, own_value, input_name, value in (
                ('rotInDeg', 10.0, 'in_rotation_deg', [10.0]),
                ('shiftXYinPixel', (0.0, 2.0), 'in_shift_xy_px', [0.0, 2.0]),
                ('magnification', 1.1, 'in_magnification', [1.1])):
            with self.subTest(attribute=attribute):
                pupilstop = Pupilstop(SimulParams(pixel_pupil=20, pixel_pitch=1.0),
                                      target_device_idx=target_device_idx, **{attribute: own_value})
                controller = PupilstopController(pupilstop, target_device_idx=target_device_idx)
                controller.inputs[input_name].set(
                    BaseValue(value=value, target_device_idx=target_device_idx))
                with self.assertRaisesRegex(ValueError, f'{input_name} is connected'):
                    controller.setup()

    @cpu_and_gpu
    def test_output_layer_is_ready_before_setup(self, target_device_idx, xp):
        """
        The geometry of the pupilstop is in the mask from the start, and never in the
        layer attributes: the output is right for an object that reads it before the
        setup or the first trigger of the controller (e.g. on another MPI process).
        """
        n = 100
        coord = np.arange(n) - (n - 1) / 2
        disc = (np.hypot(coord[np.newaxis, :] - 20, coord[:, np.newaxis]) < 8).astype(float)
        pupilstop = Pupilstop(SimulParams(pixel_pupil=n, pixel_pitch=0.1),
                              input_mask=xp.asarray(disc), rotInDeg=90.0, magnification=1.2,
                              target_device_idx=target_device_idx)
        controller = PupilstopController(pupilstop, target_device_idx=target_device_idx)
        out_layer = controller.outputs['out_layer']

        x, y, radius = self._disc_centre_and_radius(out_layer.A)
        np.testing.assert_allclose([x, y], [0, 1.2 * 20], atol=0.1)
        np.testing.assert_allclose(radius, 1.2 * 8, atol=0.2)
        self.assertEqual(out_layer.rotInDeg, 0.0)
        self.assertEqual(out_layer.magnification, 1.0)
        np.testing.assert_array_equal(cpuArray(out_layer.shiftXYinPixel), [0.0, 0.0])

    @cpu_and_gpu
    def test_inputs_changing_during_the_run(self, target_device_idx, xp):
        n = 100
        coord = np.arange(n) - (n - 1) / 2
        disc = (np.hypot(coord[np.newaxis, :] - 20, coord[:, np.newaxis]) < 8).astype(float)
        pupilstop = Pupilstop(SimulParams(pixel_pupil=n, pixel_pitch=0.1),
                              input_mask=xp.asarray(disc), target_device_idx=target_device_idx)
        controller = PupilstopController(pupilstop, target_device_idx=target_device_idx)
        inputs = {name: BaseValue(value=xp.array(value), target_device_idx=target_device_idx)
                  for name, value in (('in_rotation_deg', [0.0]), ('in_shift_xy_px', [0.0, 0.0]),
                                      ('in_magnification', [1.0]))}
        for name, value in inputs.items():
            controller.inputs[name].set(value)
        controller.setup()

        for t, (rot, shift, mag) in enumerate(((0.0, (0.0, 0.0), 1.0), (-37.0, (-4.0, 2.0), 1.1),
                                               (123.0, (5.0, -3.0), 0.8), (0.0, (0.0, 0.0), 1.0)), 1):
            with self.subTest(rot=rot, shift=shift, mag=mag):
                inputs['in_rotation_deg'].value[:] = rot
                inputs['in_shift_xy_px'].value[:] = xp.array(shift)
                inputs['in_magnification'].value[:] = mag
                for value in inputs.values():
                    value.generation_time = t
                self.assertTrue(controller.check_ready(t))
                controller.trigger()
                controller.post_trigger()

                x, y, radius = self._disc_centre_and_radius(controller.outputs['out_layer'].A)
                x_expected = mag * (20 * np.cos(np.radians(rot)) + shift[0])
                y_expected = mag * (20 * np.sin(np.radians(rot)) + shift[1])
                np.testing.assert_allclose([x, y], [x_expected, y_expected], atol=0.15)
                np.testing.assert_allclose(radius, mag * 8, atol=0.2)
