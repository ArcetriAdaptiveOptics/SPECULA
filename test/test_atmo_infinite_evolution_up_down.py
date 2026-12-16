import specula
specula.init(0)  # Default target device
from specula.loop_control import LoopControl

import unittest

from specula import cpuArray
from specula import np

from specula.base_time_obj import BaseTimeObj
from specula.processing_objects.wave_generator import WaveGenerator
from specula.processing_objects.atmo_infinite_evolution_up_down import AtmoInfiniteEvolutionUpDown
from specula.data_objects.layer import Layer
from specula.data_objects.simul_params import SimulParams
from specula.base_value import BaseValue

from test.specula_testlib import cpu_and_gpu


class TestAtmoInfiniteEvolutionUpDown(unittest.TestCase):

    @cpu_and_gpu
    def test_two_layer_lists_exist(self, target_device_idx, xp):
        """Test that both layer_list_down and layer_list_up are created"""
        simulParams = SimulParams(pixel_pupil=10, pixel_pitch=0.1, time_step=1)

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=0.0,
            extra_delta_time_up=0.1,
            target_device_idx=target_device_idx
        )

        # Check that both outputs exist
        assert 'layer_list_down' in atmo.outputs
        assert 'layer_list_up' in atmo.outputs
        assert 'layer_list' in atmo.outputs

        # Check that they are lists
        assert isinstance(atmo.outputs['layer_list_down'], list)
        assert isinstance(atmo.outputs['layer_list_up'], list)

        # Check that they have the correct length
        assert len(atmo.outputs['layer_list_down']) == 2
        assert len(atmo.outputs['layer_list_up']) == 2

        # Check that all elements are Layer objects
        for layer in atmo.outputs['layer_list_down'] + atmo.outputs['layer_list_up']:
            assert isinstance(layer, Layer)

        # Check backward compatibility: layer_list points to layer_list_down
        assert atmo.outputs['layer_list'] is atmo.outputs['layer_list_down']

    @cpu_and_gpu
    def test_layer_lists_are_independent(self, target_device_idx, xp):
        """Test that up and down layer lists are independent objects"""
        simulParams = SimulParams(pixel_pupil=10, pixel_pitch=0.1, time_step=1)

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=0.0,
            extra_delta_time_up=0.1,
            target_device_idx=target_device_idx
        )

        # Check that the layer lists are different objects
        assert atmo.outputs['layer_list_down'] is not atmo.outputs['layer_list_up']

        # Check that individual layers are different objects
        for i in range(len(atmo.outputs['layer_list_down'])):
            assert atmo.outputs['layer_list_down'][i] is not atmo.outputs['layer_list_up'][i]

    @cpu_and_gpu
    def test_down_first_vs_up_first(self, target_device_idx, xp):
        """Test that both orderings produce valid but different results"""
        simulParams = SimulParams(pixel_pupil=80, pixel_pitch=0.1, time_step=1)

        seeing = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[5.5, 2.3], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[0, 90], target_device_idx=target_device_idx)

        # Test case 1: down first (down has smaller extra_delta_time)
        atmo1 = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=0.0,
            extra_delta_time_up=0.1,
            target_device_idx=target_device_idx
        )

        atmo1.inputs['seeing'].set(seeing.output)
        atmo1.inputs['wind_direction'].set(wind_direction.output)
        atmo1.inputs['wind_speed'].set(wind_speed.output)

        loop = LoopControl()
        loop.add(seeing, idx=0)
        loop.add(wind_speed, idx=0)
        loop.add(wind_direction, idx=0)
        loop.add(atmo1, idx=1)
        loop.run(run_time=1, dt=1)

        phase_down_1 = cpuArray(atmo1.layer_list_down[0].phaseInNm.copy())
        phase_up_1 = cpuArray(atmo1.layer_list_up[0].phaseInNm.copy())

        # Test case 2: up first (up has smaller extra_delta_time)
        seeing2 = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed2 = WaveGenerator(constant=[5.5, 2.3], target_device_idx=target_device_idx)
        wind_direction2 = WaveGenerator(constant=[0, 90], target_device_idx=target_device_idx)

        atmo2 = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            seed=1,  # Same seed as atmo1
            extra_delta_time_down=0.1,
            extra_delta_time_up=0.0,
            target_device_idx=target_device_idx
        )

        atmo2.inputs['seeing'].set(seeing2.output)
        atmo2.inputs['wind_direction'].set(wind_direction2.output)
        atmo2.inputs['wind_speed'].set(wind_speed2.output)

        loop = LoopControl()
        loop.add(seeing2, idx=0)
        loop.add(wind_speed2, idx=0)
        loop.add(wind_direction2, idx=0)
        loop.add(atmo2, idx=1)
        loop.run(run_time=1, dt=1)

        phase_down_2 = cpuArray(atmo2.layer_list_down[0].phaseInNm.copy())
        phase_up_2 = cpuArray(atmo2.layer_list_up[0].phaseInNm.copy())

        # Both lists are views of the same screen at their own times: with the same
        # seed, swapping the two extra_delta_time values swaps the two lists
        # (down_1 == up_2 and up_1 == down_2). Check the statistics first
        for phase, name in [(phase_down_1, 'down_1'), (phase_up_1, 'up_1'),
                           (phase_down_2, 'down_2'), (phase_up_2, 'up_2')]:
            std = np.std(phase)
            assert std > 0, f"{name}: phase should have non-zero variance"
            assert std < 10000, f"{name}: phase std too large: {std}"

        np.testing.assert_allclose(phase_down_1, phase_up_2, atol=1e-4 * np.std(phase_down_1), rtol=0)
        np.testing.assert_allclose(phase_up_1, phase_down_2, atol=1e-4 * np.std(phase_down_1), rtol=0)

        # The down lists of the two configurations are 0.1 s apart, so they differ
        assert not np.allclose(phase_down_1, phase_down_2, rtol=0.1), \
            "Down lists at different times should differ"

    @cpu_and_gpu
    def test_phase_screens_restored_after_trigger(self, target_device_idx, xp):
        """Test that layers are updated correctly for both up and down"""
        simulParams = SimulParams(pixel_pupil=80, pixel_pitch=0.1, time_step=1)

        seeing = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[30.0, 50.0], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[0, 90], target_device_idx=target_device_idx)

        extra_delta_time_down = 0.0
        extra_delta_time_up = 0.01

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=extra_delta_time_down,
            extra_delta_time_up=extra_delta_time_up,
            target_device_idx=target_device_idx
        )

        atmo.inputs['seeing'].set(seeing.output)
        atmo.inputs['wind_direction'].set(wind_direction.output)
        atmo.inputs['wind_speed'].set(wind_speed.output)

        loop = LoopControl()
        loop.add(seeing, idx=0)
        loop.add(wind_speed, idx=0)
        loop.add(wind_direction, idx=0)
        loop.add(atmo, idx=1)
        loop.start(run_time=0.02, dt=0.01)
        loop.iter()  # First trigger

        # Check that both layer lists have valid data
        for i, _ in enumerate(atmo.layer_list_down):
            phase_down = cpuArray(atmo.layer_list_down[i].phaseInNm)
            phase_up = cpuArray(atmo.layer_list_up[i].phaseInNm)

            # Both should have non-zero variance
            assert np.std(phase_down) > 0, f"Layer {i} down: zero variance"
            assert np.std(phase_up) > 0, f"Layer {i} up: zero variance"

            # They should be different due to extra_delta_time
            assert not np.allclose(phase_down, phase_up), \
                f"Layer {i}: phases should differ with different extra_delta_time"

        # Store phase values after first trigger
        phase_down_1 = cpuArray(atmo.layer_list_down[0].phaseInNm.copy())
        phase_up_1 = cpuArray(atmo.layer_list_up[0].phaseInNm.copy())

        # Second trigger
        loop.iter()

        # Store phase values after second trigger
        phase_down_2 = cpuArray(atmo.layer_list_down[0].phaseInNm.copy())
        phase_up_2 = cpuArray(atmo.layer_list_up[0].phaseInNm.copy())

        # Phases should have evolved between triggers
        # Check that they're not identical (allowing for some numerical tolerance)
        down_diff = np.mean(np.abs(phase_down_2 - phase_down_1))
        up_diff = np.mean(np.abs(phase_up_2 - phase_up_1))

        assert down_diff > 1.0, \
            f"Down phases should change significantly between triggers, got mean diff: {down_diff}"
        assert up_diff > 1.0, \
            f"Up phases should change significantly between triggers, got mean diff: {up_diff}"


    @cpu_and_gpu
    def test_extra_delta_time_difference(self, target_device_idx, xp):
        """Test that different extra_delta_time values produce different phases"""
        simulParams = SimulParams(pixel_pupil=80, pixel_pitch=0.1, time_step=1)

        seeing = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[5.5, 2.3], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[0, 90], target_device_idx=target_device_idx)

        extra_delta_time_down = 0.0
        extra_delta_time_up = 0.5  # Significant difference

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=extra_delta_time_down,
            extra_delta_time_up=extra_delta_time_up,
            target_device_idx=target_device_idx
        )

        atmo.inputs['seeing'].set(seeing.output)
        atmo.inputs['wind_direction'].set(wind_direction.output)
        atmo.inputs['wind_speed'].set(wind_speed.output)

        loop = LoopControl()
        loop.add(seeing, idx=0)
        loop.add(wind_speed, idx=0)
        loop.add(wind_direction, idx=0)
        loop.add(atmo, idx=1)
        loop.run(run_time=1, dt=1)

        # Check that phases are different between up and down
        for i, _ in enumerate(atmo.layer_list_down):
            phase_down = cpuArray(atmo.layer_list_down[i].phaseInNm)
            phase_up = cpuArray(atmo.layer_list_up[i].phaseInNm)

            # Phases should be significantly different
            correlation = np.corrcoef(phase_down.flatten(), phase_up.flatten())[0, 1]
            # With 0.5s offset and wind, correlation should be lower
            assert correlation < 0.95, f"Layer {i}: correlation too high: {correlation}"

    @cpu_and_gpu
    def test_positions_accumulate_independently(self, target_device_idx, xp):
        """Test that up and down positions accumulate independently over time"""
        simulParams = SimulParams(pixel_pupil=80, pixel_pitch=0.1, time_step=1)

        seeing = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[5.5, 2.3], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[0, 90], target_device_idx=target_device_idx)

        delta_time = 1.0
        delta_t = BaseTimeObj().seconds_to_t(delta_time)
        extra_delta_time_down = 0.05
        extra_delta_time_up = 0.15

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=extra_delta_time_down,
            extra_delta_time_up=extra_delta_time_up,
            target_device_idx=target_device_idx
        )

        atmo.inputs['seeing'].set(seeing.output)
        atmo.inputs['wind_direction'].set(wind_direction.output)
        atmo.inputs['wind_speed'].set(wind_speed.output)

        # First trigger at t=0
        for objlist in [[seeing, wind_speed, wind_direction], [atmo]]:
            for obj in objlist:
                obj.setup()
            for obj in objlist:
                obj.check_ready(0)
            for obj in objlist:
                obj.trigger()
            for obj in objlist:
                obj.post_trigger()

        # Second trigger at t=delta_t
        for objlist in [[seeing, wind_speed, wind_direction], [atmo]]:
            for obj in objlist:
                obj.check_ready(delta_t)
            for obj in objlist:
                obj.trigger()
            for obj in objlist:
                obj.post_trigger()

        wind_speed_values = cpuArray(wind_speed.output.value)

        # Both should have accumulated the same delta_position
        expected_position = wind_speed_values * delta_time / atmo.pixel_pitch
        np.testing.assert_allclose(atmo.last_position, expected_position, rtol=1e-6)
        np.testing.assert_allclose(atmo.last_position_up, expected_position, rtol=1e-6)

        # Verify the stored extra_delta_time arrays
        np.testing.assert_allclose(
            atmo.extra_delta_time_down,
            [extra_delta_time_down, extra_delta_time_down],
            rtol=1e-8
        )
        np.testing.assert_allclose(
            atmo.extra_delta_time_up,
            [extra_delta_time_up, extra_delta_time_up],
            rtol=1e-8
        )

    @cpu_and_gpu
    def test_vector_extra_delta_time(self, target_device_idx, xp):
        """Test that vector extra_delta_time works correctly"""
        simulParams = SimulParams(pixel_pupil=10, pixel_pitch=0.1, time_step=1)

        seeing = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[5.5, 2.3, 1.0], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[0, 90, 45], target_device_idx=target_device_idx)

        extra_delta_time_down = [0.01, 0.02, 0.03]
        extra_delta_time_up = [0.11, 0.12, 0.13]

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 7000.0, 26500.0],
            Cn2=[1/3, 1/3, 1/3],
            fov=120.0,
            extra_delta_time_down=extra_delta_time_down,
            extra_delta_time_up=extra_delta_time_up,
            target_device_idx=target_device_idx
        )

        atmo.inputs['seeing'].set(seeing.output)
        atmo.inputs['wind_direction'].set(wind_direction.output)
        atmo.inputs['wind_speed'].set(wind_speed.output)

        loop = LoopControl()
        loop.add(seeing, idx=0)
        loop.add(wind_speed, idx=0)
        loop.add(wind_direction, idx=0)
        loop.add(atmo, idx=1)
        loop.run(run_time=1, dt=1)

        # Check that extra_delta_time arrays are correctly set
        np.testing.assert_allclose(
            atmo.extra_delta_time_down,
            extra_delta_time_down,
            rtol=1e-8
        )
        np.testing.assert_allclose(
            atmo.extra_delta_time_up,
            extra_delta_time_up,
            rtol=1e-8
        )

    @cpu_and_gpu
    def test_layers_not_reallocated(self, target_device_idx, xp):
        """Test that layer objects are not reallocated between triggers"""
        simulParams = SimulParams(pixel_pupil=10, pixel_pitch=0.1, time_step=1)

        seeing = WaveGenerator(constant=0.65, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[5.5, 2.3], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[0, 90], target_device_idx=target_device_idx)

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 26500.0],
            Cn2=[0.5, 0.5],
            fov=120.0,
            extra_delta_time_down=0.0,
            extra_delta_time_up=0.1,
            target_device_idx=target_device_idx
        )

        atmo.inputs['seeing'].set(seeing.output)
        atmo.inputs['wind_direction'].set(wind_direction.output)
        atmo.inputs['wind_speed'].set(wind_speed.output)

        # First trigger
        loop = LoopControl()
        loop.add(seeing, idx=0)
        loop.add(wind_speed, idx=0)
        loop.add(wind_direction, idx=0)
        loop.add(atmo, idx=1)
        loop.start(run_time=2, dt=1)
        loop.iter()

        # Store layer field IDs
        id_down_0_1 = id(atmo.outputs['layer_list_down'][0].field)
        id_down_1_1 = id(atmo.outputs['layer_list_down'][1].field)
        id_up_0_1 = id(atmo.outputs['layer_list_up'][0].field)
        id_up_1_1 = id(atmo.outputs['layer_list_up'][1].field)

        # Second trigger
        loop.iter()

        # Check that IDs haven't changed
        id_down_0_2 = id(atmo.outputs['layer_list_down'][0].field)
        id_down_1_2 = id(atmo.outputs['layer_list_down'][1].field)
        id_up_0_2 = id(atmo.outputs['layer_list_up'][0].field)
        id_up_1_2 = id(atmo.outputs['layer_list_up'][1].field)

        assert id_down_0_1 == id_down_0_2
        assert id_down_1_1 == id_down_1_2
        assert id_up_0_1 == id_up_0_2
        assert id_up_1_1 == id_up_1_2

    @cpu_and_gpu
    def test_satellite_ranging_scenario(self, target_device_idx, xp):
        """Test a realistic satellite laser ranging scenario with significant time difference"""
        simulParams = SimulParams(pixel_pupil=80, pixel_pitch=0.1, time_step=0.01)

        seeing = WaveGenerator(constant=0.8, target_device_idx=target_device_idx)
        wind_speed = WaveGenerator(constant=[10.0, 15.0], target_device_idx=target_device_idx)
        wind_direction = WaveGenerator(constant=[45, 135], target_device_idx=target_device_idx)

        # Satellite at 38,000 km altitude
        # Light travel time ~ 0.127 seconds one way
        light_speed = 299792458  # m/s
        satellite_altitude = 38000000  # m
        light_travel_time = satellite_altitude / light_speed  # ~0.127 s

        # Uplink sees atmosphere first, downlink sees it after round-trip delay
        extra_delta_time_up = 0.0
        extra_delta_time_down = 2 * light_travel_time  # Round trip

        atmo = AtmoInfiniteEvolutionUpDown(
            simulParams,
            L0=23,
            heights=[30.0, 5000.0],  # Lower second layer for faster decorrelation
            Cn2=[0.7, 0.3],
            fov=120.0,
            extra_delta_time_down=extra_delta_time_down,
            extra_delta_time_up=extra_delta_time_up,
            target_device_idx=target_device_idx
        )

        atmo.inputs['seeing'].set(seeing.output)
        atmo.inputs['wind_direction'].set(wind_direction.output)
        atmo.inputs['wind_speed'].set(wind_speed.output)

        loop = LoopControl()
        loop.add(seeing, idx=0)
        loop.add(wind_speed, idx=0)
        loop.add(wind_direction, idx=0)
        loop.add(atmo, idx=1)
        loop.run(run_time=1, dt=1)

        # Verify extra_delta_time values
        np.testing.assert_allclose(
            atmo.extra_delta_time_up[0],
            0.0,
            atol=1e-10
        )
        np.testing.assert_allclose(
            atmo.extra_delta_time_down[0],
            2 * light_travel_time,
            rtol=1e-8
        )

        # Verify that phases are different due to large time offset
        # We check at least one layer shows significant decorrelation
        correlations = []
        for i, _ in enumerate(atmo.layer_list_down):
            phase_down = cpuArray(atmo.layer_list_down[i].phaseInNm)
            phase_up = cpuArray(atmo.layer_list_up[i].phaseInNm)

            # With 0.254s offset, phases should be decorrelated
            correlation = np.corrcoef(phase_down.flatten(), phase_up.flatten())[0, 1]
            correlations.append(abs(correlation))

        # At least one layer should show low correlation
        assert min(correlations) < 0.7, \
            f"At least one layer should show decorrelation, got correlations: {correlations}"



    PITCH, DT, SPEED = 0.02, 0.001, 20.0                    # 1 pixel per step

    def _atmo(self, target_device_idx, directions, extra_delta_time_down, extra_delta_time_up,
              speeds=None, pixel_pupil=32, seed=1):
        n_layers = len(directions)
        if speeds is None:
            speeds = [self.SPEED] * n_layers
        params = SimulParams(pixel_pupil=pixel_pupil, pixel_pitch=self.PITCH, time_step=self.DT)
        atmo = AtmoInfiniteEvolutionUpDown(params, L0=[40.0] * n_layers,
                                           heights=[10.0 * i for i in range(n_layers)],
                                           Cn2=[1.0 / n_layers] * n_layers, seed=seed,
                                           extra_delta_time_down=extra_delta_time_down,
                                           extra_delta_time_up=extra_delta_time_up,
                                           target_device_idx=target_device_idx)
        self.inputs = [BaseValue(value=np.array(v, dtype=float), target_device_idx=target_device_idx)
                       for v in ([1.0], speeds, directions)]
        for name, v in zip(('seeing', 'wind_speed', 'wind_direction'), self.inputs):
            atmo.inputs[name].set(v)
        atmo.setup()
        return atmo

    def _step(self, atmo, k):
        t = atmo.seconds_to_t(k * self.DT)
        for v in self.inputs:
            v.generation_time = t
        atmo.check_ready(t)
        atmo.trigger()
        atmo.post_trigger()

    def _run(self, atmo, n_steps):
        # phase of every layer after every step: arrays (n_layers, n_steps, N, N)
        down, up = [], []
        for k in range(n_steps):
            self._step(atmo, k)
            down.append([np.array(cpuArray(layer.phaseInNm)) for layer in atmo.layer_list_down])
            up.append([np.array(cpuArray(layer.phaseInNm)) for layer in atmo.layer_list_up])
        return np.swapaxes(np.array(down), 0, 1), np.swapaxes(np.array(up), 0, 1)

    def _assert_moved(self, later, earlier, s0, s1, msg=''):
        # frozen flow: later[i, j] == earlier[i + s0, j + s1] on the overlap
        n0, n1 = earlier.shape
        a = earlier[max(s0, 0):n0 + min(s0, 0), max(s1, 0):n1 + min(s1, 0)]
        b = later[max(-s0, 0):n0 + min(-s0, 0), max(-s1, 0):n1 + min(-s1, 0)]
        np.testing.assert_allclose(b, a, atol=1e-4 * np.std(earlier), rtol=0, err_msg=msg)

    @cpu_and_gpu
    def test_wind_speed_not_doubled(self, target_device_idx, xp):
        # Both lists move one pixel per step, with the up list later or earlier.
        # Axis 1 moves with cos(direction), axis 0 with sin(direction)
        shifts = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}
        for direction, (s0, s1) in shifts.items():
            for extra_up in (3 * self.DT, -3 * self.DT):
                atmo = self._atmo(target_device_idx, [direction], 0.0, extra_up)
                down, up = self._run(atmo, 8)
                for name, frames in (('down', down[0]), ('up', up[0])):
                    for k in range(1, 7):
                        self._assert_moved(frames[k + 1], frames[k], s0, s1,
                                           msg=f'{name}, direction {direction}, '
                                               f'extra_delta_time_up {extra_up}, step {k}')

    @cpu_and_gpu
    def test_up_down_offset_kept_every_step(self, target_device_idx, xp):
        # layer_list_up(t) == layer_list_down(t + extra_delta_time_up - extra_delta_time_down) at every step
        n_steps = 12
        for offset in (3, -3, 1, -2):
            atmo = self._atmo(target_device_idx, [0.0], 0.0, offset * self.DT)
            down, up = self._run(atmo, n_steps)
            for k in range(n_steps):
                if 0 <= k + offset < n_steps:
                    np.testing.assert_allclose(up[0][k], down[0][k + offset],
                                               atol=1e-4 * np.std(down), rtol=0,
                                               err_msg=f'offset {offset} steps, step {k}')

    @cpu_and_gpu
    def test_fractional_offsets_both_lists(self, target_device_idx, xp):
        # Sub-pixel extra_delta_time for both lists, 4 steps apart
        n_steps = 12
        atmo = self._atmo(target_device_idx, [90.0], -0.25 * self.DT, -4.25 * self.DT)
        down, up = self._run(atmo, n_steps)
        for k in range(4, n_steps):
            np.testing.assert_allclose(up[0][k], down[0][k - 4], atol=1e-4 * np.std(down), rtol=0, err_msg=f'step {k}')

    @cpu_and_gpu
    def test_equal_offsets_give_identical_lists(self, target_device_idx, xp):
        atmo = self._atmo(target_device_idx, [30.0], 0.4 * self.DT, 0.4 * self.DT)
        down, up = self._run(atmo, 8)
        np.testing.assert_allclose(up, down, atol=1e-4 * np.std(down), rtol=0)

    @cpu_and_gpu
    def test_diagonal_wind(self, target_device_idx, xp):
        # Wind at 45 deg, one pixel per axis per step: speed and up/down offset
        n_steps = 10
        atmo = self._atmo(target_device_idx, [45.0], 0.0, -2 * self.DT, speeds=[self.SPEED * np.sqrt(2)])
        down, up = self._run(atmo, n_steps)
        for k in range(1, n_steps - 1):
            self._assert_moved(down[0][k + 1], down[0][k], 1, 1, msg=f'step {k}')
        for k in range(2, n_steps):
            np.testing.assert_allclose(up[0][k], down[0][k - 2],
                                       atol=1e-4 * np.std(down), rtol=0, err_msg=f'step {k}')

    @cpu_and_gpu
    def test_changing_wind_direction_raises(self, target_device_idx, xp):
        atmo = self._atmo(target_device_idx, [0.0], 0.0, -2 * self.DT)
        for k in range(3):
            self._step(atmo, k)
        self.inputs[2].value[:] = 20.0
        with self.assertRaises(ValueError) as context:
            self._step(atmo, 3)
        self.assertIn('wind_direction must be constant', str(context.exception))

    @cpu_and_gpu
    def test_changing_wind_speed_is_allowed(self, target_device_idx, xp):
        atmo = self._atmo(target_device_idx, [0.0], 0.0, 2 * self.DT)
        self._step(atmo, 0)
        self.inputs[1].value[:] = 2 * self.SPEED
        for k in range(1, 4):
            self._step(atmo, k)

    @cpu_and_gpu
    def test_lists_consistent_when_wind_speed_changes(self, target_device_idx, xp):
        speeds = [self.SPEED] * 6 + [0.4 * self.SPEED] * 6 + [1.6 * self.SPEED] * 8
        results = []
        for extra_down, extra_up in ((0.0, 6 * self.DT), (6 * self.DT, 0.0)):
            atmo = self._atmo(target_device_idx, [0.0], extra_down, extra_up, seed=7)
            down, up = [], []
            for k, speed in enumerate(speeds):
                self.inputs[1].value[:] = speed
                self._step(atmo, k)
                down.append(np.array(cpuArray(atmo.layer_list_down[0].phaseInNm)))
                up.append(np.array(cpuArray(atmo.layer_list_up[0].phaseInNm)))
            results.append((np.array(down), np.array(up)))
        (down_1, up_1), (down_2, up_2) = results
        np.testing.assert_allclose(up_1, down_2, atol=1e-4 * np.std(down_1), rtol=0)
        np.testing.assert_allclose(down_1, up_2, atol=1e-4 * np.std(down_1), rtol=0)

    @cpu_and_gpu
    def test_base_moving_backwards_raises(self, target_device_idx, xp):
        for extra_down, extra_up, factor in ((2 * self.DT, 4 * self.DT, 0.5),
                                             (-2 * self.DT, -4 * self.DT, 2.0)):
            atmo = self._atmo(target_device_idx, [0.0], extra_down, extra_up)
            for k in range(3):
                self._step(atmo, k)
            self.inputs[1].value[:] = factor * self.SPEED
            with self.assertRaises(ValueError) as context:
                self._step(atmo, 3)
            self.assertIn('backwards', str(context.exception))
