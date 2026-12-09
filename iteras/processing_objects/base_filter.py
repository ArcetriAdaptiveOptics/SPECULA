from abc import abstractmethod

from iteras import np
from iteras.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from iteras.connections import InputValue
from iteras.base_value import BaseValue


class BaseFilter(BaseProcessingObj):
    """
    Base filter processing object.
    Base class for time-domain filters with delay support.
    """
    def __init__(self,
                 nfilter: int,
                 delay: float = 0,
                 n_inputs: int = None,
                 target_device_idx=None,
                 precision=None):
        """
        Parameters
        ----------
        nfilter : int
            Size of the outputs (out_comm, out_comm_no_delay).
        delay : float
            Output delay, in filter triggers.
        n_inputs : int, optional
            Size of the delta_comm and gain_mod inputs. Default: nfilter (one
            input per output). Different for multi-input, multi-output filters.

        Notes
        -----
        Provides common functionality for:

        - Delay buffer management
        - Interpolation for fractional delays
        - Gain modulation
        - Synchronous (no-delay) outputs for POLC
        """

        super().__init__(target_device_idx=target_device_idx, precision=precision)

        self.delay = delay if delay is not None else 0
        self._nfilter = nfilter
        self._n_inputs = nfilter if n_inputs is None else n_inputs
        self._triggered = False

        # Set up delay buffer
        buffer_length = int(np.ceil(self.delay)) + 1
        self.output_buffer = self.xp.zeros((self._nfilter, buffer_length),
                                           dtype=self.dtype)

        self.delta_comm = None
        self._gain_mod = None
        self._gain_mod_from_input = False

        # Outputs
        self.out_comm = BaseValue(
            value=self.xp.zeros(self._nfilter, dtype=self.dtype),
            target_device_idx=target_device_idx,
            precision=precision)

        self.out_comm_no_delay = BaseValue(
            value=self.xp.zeros(self._nfilter, dtype=self.dtype),
            target_device_idx=target_device_idx,
            precision=precision)

        # Inputs
        self.inputs['delta_comm'] = InputValue(type=BaseValue)
        self.inputs['gain_mod'] = InputValue(type=BaseValue, optional=True)

        # Outputs
        self.outputs['out_comm'] = self.out_comm
        # This output provides the non-delayed command.
        # POLC requires the non-delayed command.
        # Actuators are usually driven with the delayed output.
        self.outputs['out_comm_no_delay'] = self.out_comm_no_delay

    def check_ready(self, t):
        ready = super().check_ready(t)
        # A fractional delay interpolates between the last two triggers: it is the
        # mean over the step of a delayed command only if the filter is triggered
        # at every step. Otherwise it mixes two sensor frames.
        if self.delay % 1 != 0:
            if ready:
                self._triggered = True
            elif self._triggered:
                raise ValueError(
                    f'{self.name}: fractional delay={self.delay} with an input not refreshed at '
                    f'every time step (no refresh at t={self.t_to_seconds(t)} s). The filter delay '
                    f'is counted in filter triggers, and a fractional value would mix two sensor '
                    f'frames instead of delaying the command. Use an integer delay, and a '
                    f'DelayLine object for a delay in seconds.')
        return ready

    def prepare_trigger(self, t):
        super().prepare_trigger(t)
        self._read_inputs()

        # Update delay buffer
        if self.delay > 0:
            self.output_buffer[:, 1:] = self.output_buffer[:, :-1]

    def _read_inputs(self):
        """
        Copy the inputs (delta_comm, gain_mod) into the arrays used by trigger_code().
        Derived classes with other inputs override this method, and keep the delay
        buffer of prepare_trigger().
        """
        self._read_delta_comm()
        self._read_gain_mod()

    def _read_delta_comm(self):
        """Copy delta_comm into self.delta_comm (allocated at the first call)."""
        # Process delta_comm input. The inputs are copied into the same arrays at
        # each step: the CUDA graph of a accelerated object keeps using them
        delta_comm = self.local_inputs['delta_comm'].value
        delta_comm_array = self.xp.atleast_1d(self.xp.asarray(delta_comm, dtype=self.dtype)).ravel()

        # Validate/broadcast delta_comm size
        if delta_comm_array.size != self._n_inputs and delta_comm_array.size != 1:
            raise ValueError(f"Input delta_comm has size {delta_comm_array.size} "
                             f"but filter expects {self._n_inputs} inputs")
        if self.delta_comm is None:
            self.delta_comm = self.xp.empty(self._n_inputs, dtype=self.dtype)
        self.delta_comm[:] = delta_comm_array

    def _read_gain_mod(self):
        """Copy gain_mod into self._gain_mod, or set it to 1 if not connected."""
        if self._gain_mod is None:
            self._gain_mod = self.xp.ones(self._n_inputs, dtype=self.dtype)
        # A gain_mod without a value yet (e.g. connected with ":-1", before the first
        # output of its source) counts as not connected: asarray(None) would give NaN
        gain_mod_input = self.local_inputs['gain_mod']
        if gain_mod_input is not None and gain_mod_input.value is not None:
            gain_mod = gain_mod_input.value
            gain_mod_array = self.xp.atleast_1d(self.xp.asarray(gain_mod, dtype=self.dtype)).ravel()

            # Validate/broadcast gain_mod size
            if gain_mod_array.size != self._n_inputs and gain_mod_array.size != 1:
                raise ValueError(f"gain_mod size {gain_mod_array.size} doesn't match "
                                 f"the {self._n_inputs} inputs")
            self._gain_mod[:] = gain_mod_array
            self._gain_mod_from_input = True
        elif self._gain_mod_from_input:
            self._gain_mod[:] = 1
            self._gain_mod_from_input = False

    @classmethod
    def input_names(cls):
        return {'delta_comm': InputDesc(BaseValue, 'Input delta command vector'),
                'gain_mod': InputDesc(BaseValue, 'Optional gain modulation vector (optional)')}

    @classmethod
    def output_names(cls):
        return {'out_comm': OutputDesc(BaseValue, 'Output command vector with delay applied'),
                'out_comm_no_delay': OutputDesc(BaseValue, 'Output command vector without delay (for POLC)')}

    @abstractmethod
    def trigger_code(self):
        """Implement filter-specific computation.
        
        Must populate self.output_buffer[:, 0] with current output.
        """
        pass

    def post_trigger(self):
        super().post_trigger()

        # Calculate delayed output with interpolation
        if self.delay == 0:
            output = self.output_buffer[:, 0]
        else:
            remainder_delay = self.delay % 1
            delay_idx = int(np.ceil(self.delay))

            if remainder_delay == 0:
                output = self.output_buffer[:, delay_idx]
            else:
                output = (remainder_delay * self.output_buffer[:, delay_idx] +
                         (1 - remainder_delay) * self.output_buffer[:, delay_idx - 1])

        # Copied into the output arrays: their consumers keep using the same arrays
        # (a CUDA graph reads the addresses it was captured with), and they are not
        # views of output_buffer, which prepare_trigger() shifts at the next step
        self.out_comm.value[:] = output
        self.out_comm.generation_time = self.current_time

        # No-delay output (for POLC)
        self.out_comm_no_delay.value[:] = self.output_buffer[:, 0]
        self.out_comm_no_delay.generation_time = self.current_time

    @abstractmethod
    def reset_states(self):
        """Reset filter internal states."""
        self.output_buffer[:] = 0
