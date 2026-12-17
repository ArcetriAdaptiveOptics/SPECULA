import specula
specula.init(0)  # Default target device

import pytest

from specula.data_objects.simul_params import SimulParams
from specula.base_value import BaseValue

from specula.processing_objects.base_filter import BaseFilter
from test.specula_testlib import cpu_and_gpu


class DummyFilter(BaseFilter):
    """Minimal concrete implementation for testing BaseFilter."""

    def trigger_code(self):
        # Simple pass-through behavior
        self.output_buffer[:, 0] = self.delta_comm

    def reset_states(self):
        super().reset_states()


class TestBaseFilter:

    @cpu_and_gpu
    def test_reset_states_resets_output_buffer(self, target_device_idx, xp):
        nfilter = 4
        delay = 2.5

        filt = DummyFilter(nfilter=nfilter, delay=delay,
                           target_device_idx=target_device_idx)

        # Fill buffer with non-zero values
        filt.output_buffer[:] = xp.random.rand(*filt.output_buffer.shape)

        # Ensure buffer is not zero before reset
        assert not xp.allclose(filt.output_buffer, 0)

        # Call reset
        filt.reset_states()

        # Verify buffer reset
        assert xp.allclose(filt.output_buffer, 0)

        # Shape should remain unchanged
        expected_buffer_length = int(xp.ceil(delay)) + 1
        assert filt.output_buffer.shape == (nfilter, expected_buffer_length)

    def test_input_sizes_and_gain_mod(self):
        from specula.base_value import BaseValue
        filt = DummyFilter(nfilter=3, delay=0, target_device_idx=-1)
        filt.local_inputs = {'delta_comm': BaseValue(value=specula.np.ones(2), target_device_idx=-1),
                             'gain_mod': None}
        with pytest.raises(ValueError, match='delta_comm has size 2'):
            filt.prepare_trigger(0)
        # A scalar input is broadcast
        filt.local_inputs['delta_comm'] = BaseValue(value=specula.np.ones(1) * 2, target_device_idx=-1)
        filt.local_inputs['gain_mod'] = BaseValue(value=specula.np.ones(2), target_device_idx=-1)
        with pytest.raises(ValueError, match="gain_mod size 2 doesn't match"):
            filt.prepare_trigger(0)
        filt.local_inputs['gain_mod'] = BaseValue(value=specula.np.ones(1) * 0.5, target_device_idx=-1)
        filt.prepare_trigger(0)
        assert list(filt.delta_comm) == [2, 2, 2]
        assert list(filt._gain_mod) == [0.5, 0.5, 0.5]
        # Without the gain_mod input anymore, the gains go back to 1
        filt.local_inputs['gain_mod'] = None
        filt.prepare_trigger(0)
        assert list(filt._gain_mod) == [1, 1, 1]


    def test_gain_mod_without_value_counts_as_not_connected(self):
        from specula.base_value import BaseValue
        filt = DummyFilter(nfilter=3, delay=0, target_device_idx=-1)
        gain_mod = BaseValue(value=None, target_device_idx=-1)
        filt.local_inputs = {'delta_comm': BaseValue(value=specula.np.ones(3), target_device_idx=-1),
                             'gain_mod': gain_mod}
        # Connected but the source has not produced its first output yet: no NaN
        filt.prepare_trigger(0)
        assert list(filt._gain_mod) == [1, 1, 1]
        assert specula.np.all(specula.np.isfinite(filt._gain_mod))
        # First output of the source arrives
        gain_mod.value = specula.np.ones(1) * 0.5
        filt.prepare_trigger(0)
        assert list(filt._gain_mod) == [0.5, 0.5, 0.5]
        # The value disappears again: back to 1, as with an unconnected input
        gain_mod.value = None
        filt.prepare_trigger(0)
        assert list(filt._gain_mod) == [1, 1, 1]

    def test_n_inputs_default_is_nfilter(self):
        filt = DummyFilter(nfilter=3, target_device_idx=-1)
        assert filt._n_inputs == 3

    def test_n_inputs_different_from_nfilter(self):
        filt = DummyFilter(nfilter=3, n_inputs=2, target_device_idx=-1)
        assert filt.out_comm.value.shape == (3,)
        assert filt.output_buffer.shape[0] == 3
        filt.local_inputs = {'delta_comm': BaseValue(value=specula.np.ones(3), target_device_idx=-1),
                             'gain_mod': None}
        with pytest.raises(ValueError, match='delta_comm has size 3 but filter expects 2 inputs'):
            filt.prepare_trigger(0)
        filt.local_inputs['delta_comm'] = BaseValue(value=specula.np.ones(2), target_device_idx=-1)
        filt.local_inputs['gain_mod'] = BaseValue(value=specula.np.ones(3), target_device_idx=-1)
        with pytest.raises(ValueError, match='the 2 inputs'):
            filt.prepare_trigger(0)
        filt.local_inputs['gain_mod'] = None
        filt.prepare_trigger(0)
        assert filt.delta_comm.shape == (2,)
        assert filt._gain_mod.shape == (2,)

    def test_read_inputs_hook_and_delay_shift(self):
        class HookFilter(BaseFilter):
            """Takes its input from an attribute, with no delta_comm input"""
            source = 0.0

            def _read_inputs(self):
                self.delta_comm = self.xp.full(self._nfilter, self.source, dtype=self.dtype)

            def trigger_code(self):
                self.output_buffer[:, 0] = self.delta_comm

            def reset_states(self):
                super().reset_states()

        filt = HookFilter(nfilter=2, delay=1, target_device_idx=-1)
        outs = []
        for t, value in enumerate([5.0, 7.0, 9.0], start=1):
            filt.source = value
            filt.inputs_changed = True  # no connected inputs to set it
            filt.prepare_trigger(t)
            filt.trigger_code()
            filt.post_trigger()
            outs.append(filt.out_comm.value.copy())
        # delay=1: the output appears one trigger later
        assert [list(o) for o in outs] == [[0, 0], [5, 5], [7, 7]]
        assert list(filt.out_comm_no_delay.value) == [9, 9]
