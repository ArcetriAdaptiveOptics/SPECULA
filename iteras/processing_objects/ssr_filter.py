from iteras.processing_objects.base_filter import BaseFilter
from iteras.data_objects.ssr_filter_data import SsrFilterData
from iteras.lib.graph_matmul import matmul


class SsrFilter(BaseFilter):
    '''
    State Space Representation filter processing object. 
    Based on Time Control filter, which implements discrete-time state-space filtering.
    
    Discrete-time state-space filtering implementation:
    x[k+1] = A*x[k]  + B*u[k]
    y[k]   = C*x[k'] + D*u[k]
    
    where x[k'] is either x[k] or x[k+1] depending on output_uses_new_state parameter.
    
    All filters are handled simultaneously with single matrix operations.
    
    Parameters
    ----------
    ssr_filter_data : SsrFilterData
        State-space matrices (A, B, C, D) in block-diagonal form
    delay : float [1], optional
        Output delay in frames (default: 0)
    output_uses_new_state : bool, optional
        If True, output equation uses updated state: y[k] = C*x[k+1] + D*u[k]
        If False, output equation uses current state: y[k] = C*x[k] + D*u[k]
        Default (None): the value stored in ssr_filter_data (True for the filters
        built from lists, gains and integrators). A value given here overrides it.
    target_device_idx : int [1], optional
        Target device index
    precision : int [1], optional
        Numerical precision
    '''
    def __init__(self,
                 ssr_filter_data: SsrFilterData,
                 delay: float = 0,
                 output_uses_new_state: bool = None,
                 target_device_idx=None,
                 precision=None):

        # Systems this object cannot run yet (periodic, multi-sensor, with the
        # applied command as input, or with outputs that are not one per input)
        d = ssr_filter_data
        if d.n_phases != 1:
            raise ValueError(f"SsrFilter supports time-invariant systems only, "
                             f"this one has {d.n_phases} phases")
        if d.n_sensors != 1 or d.command_inputs != 0:
            raise ValueError(f"SsrFilter supports one sensor input block and no command input, "
                             f"got sensor_inputs={d.sensor_inputs}, command_inputs={d.command_inputs}")
        if d.n_outputs != d.n_inputs:
            raise ValueError(f"SsrFilter needs as many outputs as inputs, "
                             f"got {d.n_outputs} outputs and {d.n_inputs} inputs")

        self.ssr_filter_data = ssr_filter_data

        super().__init__(
            nfilter=ssr_filter_data.nfilter,
            delay=delay,
            target_device_idx=target_device_idx,
            precision=precision)

        if output_uses_new_state is None:
            output_uses_new_state = ssr_filter_data.output_uses_new_state
        elif bool(output_uses_new_state) != ssr_filter_data.output_uses_new_state:
            # Same matrices, different filter: a convention copied from another case is a likely mistake
            self.logger.warning(f"output_uses_new_state={bool(output_uses_new_state)} overrides the value "
                                f"{ssr_filter_data.output_uses_new_state} stored in ssr_filter_data")
        self.output_uses_new_state = bool(output_uses_new_state)

        # SSR-specific state
        self._x = self.xp.zeros(ssr_filter_data.total_states, dtype=self.dtype)
        # Matrices in the dtype of this object, like the state and the input: the products
        # are then the same with and without a CUDA graph (see graph_matmul.matmul()).
        # Own, writable copies (the properties of ssr_filter_data are read-only)
        self._A, self._B, self._C, self._D = (self.to_xp(m, dtype=self.dtype, force_copy=True) for m in
            (ssr_filter_data.A, ssr_filter_data.B, ssr_filter_data.C, ssr_filter_data.D))

    @classmethod
    def input_names(cls):
        return super().input_names()

    @classmethod
    def output_names(cls):
        return super().output_names()

    def can_accelerate(self):
        # The products use graph_matmul.matmul(), which can be captured,
        # and the state is updated in place
        return True

    def trigger_code(self):
        """State-space filter computation."""
        A, B, C, D = self._A, self._B, self._C, self._D

        # Modulated input
        u = self.delta_comm * self._gain_mod

        # State update
        x_new = matmul(A, self._x, self.xp) + matmul(B, u, self.xp)

        # Output
        x_for_output = x_new if self.output_uses_new_state else self._x
        y = matmul(C, x_for_output, self.xp) + matmul(D, u, self.xp)

        # Update state, in place: the CUDA graph of an accelerated object keeps using it
        self._x[:] = x_new

        # Store in buffer
        self.output_buffer[:, 0] = y

    def reset_states(self):
        """Reset SSR internal states."""
        super().reset_states()
        self._x[:] = 0
