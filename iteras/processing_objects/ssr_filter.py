import numpy as np

from iteras.processing_objects.base_filter import BaseFilter
from iteras.data_objects.sim_params import SimParams
from iteras.data_objects.ssr_filter_data import SsrFilterData
from iteras.lib.graph_matmul import matmul, SparseColumns


class _MatVec:
    """
    y = M v for one matrix of the model, in the dtype of the filter:

    - dense: graph_matmul.matmul(), as before (small or dense matrices);
    - sparse on GPU: SparseColumns of M.T (one thread per row of M, only the stored
      elements are read, can be captured in a CUDA graph);
    - sparse on CPU: scipy.sparse CSR.
    """
    # Same threshold as SparseColumns.from_dense(): above it the dense product is faster
    MAX_FRACTION = 0.125

    def __init__(self, M, obj, sparse=None):
        self.xp = obj.xp
        rows, cols = M.shape
        if sparse is None:
            per_row = np.diff(M.indptr).max() if rows > 0 else 0
            sparse = per_row <= self.MAX_FRACTION * cols
        self.sparse = bool(sparse)
        self._dense = self._columns = self._csr = None
        if not self.sparse:
            self._dense = obj.to_xp(M.toarray(), dtype=obj.dtype, force_copy=True)
        elif self.xp is np:
            self._csr = M.astype(obj.dtype)
        else:
            self._columns = SparseColumns.from_scipy(M.T, self.xp, dtype=obj.dtype)

    def __call__(self, v):
        if self._dense is not None:
            return matmul(self._dense, v, self.xp)
        if self._csr is not None:
            return self._csr @ v
        return self._columns.vecmat(v)


class SsrFilter(BaseFilter):
    '''
    State Space Representation filter processing object. 
    Based on Time Control filter, which implements discrete-time state-space filtering.
    
    Discrete-time state-space filtering implementation:
    x[k+1] = A*x[k]  + B*u[k]
    y[k]   = C*x[k'] + D*u[k]
    
    where x[k'] is either x[k] or x[k+1] depending on output_uses_new_state parameter.
    
    All filters are handled simultaneously with single matrix operations.
    u (delta_comm, multiplied by gain_mod) has the n_inputs of the model, y
    (out_comm) its n_outputs: they differ for a multi-input, multi-output system.
    
    Parameters
    ----------
    ssr_filter_data : SsrFilterData
        State-space model (A, B, C, D)
    delay : float [1], optional
        Output delay in frames (default: 0)
    output_uses_new_state : bool, optional
        If True, output equation uses updated state: y[k] = C*x[k+1] + D*u[k]
        If False, output equation uses current state: y[k] = C*x[k] + D*u[k]
        Default (None): the value stored in ssr_filter_data (True for the filters
        built from lists, gains and integrators). A value given here overrides it.
    simul_params : SimParams, optional
        Main simulation parameters (loop time step). Needed with ``dt`` or a
        periodic model.
    dt : float [s], optional
        Duration of one step of the model (same meaning as the CCD ``dt``): a
        multiple of the loop time step. Model step k ends at the loop step of
        time t such that ``(t + time_step - start_time) % dt == 0``, like a CCD
        frame, and its phase is k mod T. Default: the loop time step if the
        model is periodic (T > 1), otherwise not used.
    start_time : float [s], optional
        Start of the first model step (same meaning as the CCD ``start_time``),
        default 0. The filter does not run before.
    sparse : bool, optional
        Products with the matrices stored sparse (True) or dense (False). Default
        (None): chosen for each matrix, sparse if no row has more than 1/8 of its
        elements non-zero (e.g. the block-diagonal matrices of many modes).
    target_device_idx : int [1], optional
        Target device index
    precision : int [1], optional
        Numerical precision
    '''
    def __init__(self,
                 ssr_filter_data: SsrFilterData,
                 delay: float = 0,
                 output_uses_new_state: bool = None,
                 sparse: bool = None,
                 simul_params: SimParams = None,
                 dt: float = None,
                 start_time: float = 0,
                 target_device_idx=None,
                 precision=None):

        # Systems this object cannot run yet (multi-sensor, or with the applied
        # command as input)
        d = ssr_filter_data
        if d.n_sensors != 1 or d.command_inputs != 0:
            raise ValueError(f"SsrFilter supports one sensor input block and no command input, "
                             f"got sensor_inputs={d.sensor_inputs}, command_inputs={d.command_inputs}")

        self.ssr_filter_data = ssr_filter_data

        super().__init__(
            nfilter=ssr_filter_data.n_outputs,
            delay=delay,
            n_inputs=ssr_filter_data.n_inputs,
            target_device_idx=target_device_idx,
            precision=precision)

        if output_uses_new_state is None:
            output_uses_new_state = ssr_filter_data.output_uses_new_state
        elif bool(output_uses_new_state) != ssr_filter_data.output_uses_new_state:
            # Same matrices, different filter: a convention copied from another case is a likely mistake
            self.logger.warning(f"output_uses_new_state={bool(output_uses_new_state)} overrides the value "
                                f"{ssr_filter_data.output_uses_new_state} stored in ssr_filter_data")
        self.output_uses_new_state = bool(output_uses_new_state)

        # Model time step. "Timed" filter: one trigger per model step, at the end of
        # it, with the strict checks of checkInputTimes(). Otherwise (T = 1 without dt)
        # the filter runs when its input is refreshed, as before
        self._timed = dt is not None or d.n_phases > 1
        if self._timed:
            if simul_params is None:
                raise ValueError("SsrFilter needs simul_params (loop time step) with dt "
                                 "or a periodic model")
            self._loop_dt = self.seconds_to_t(simul_params.time_step)
            self._dt = self._loop_dt if dt is None else self.seconds_to_t(dt)
            self._start_time = self.seconds_to_t(start_time)
            if self._dt <= 0 or self._dt % self._loop_dt != 0:
                raise ValueError(f"dt={dt} must be a positive multiple of the loop "
                                 f"time_step={simul_params.time_step}")
        self._phase = 0
        self._refreshed = np.ones(d.n_sensors, dtype=bool)

        # SSR-specific state
        self._x = self.xp.zeros(ssr_filter_data.total_states, dtype=self.dtype)
        # Products with each matrix, in the dtype of this object like the state and the
        # input: the products are then the same with and without a CUDA graph.
        # Built from the sparse model, without a dense copy of large matrices.
        # One set per phase; self._matvec is the one of the current phase
        self._matvec_phases = [{name: _MatVec(ssr_filter_data.to_sparse(name, t), self, sparse)
                                for name in 'ABCD'} for t in range(d.n_phases)]
        self._matvec = self._matvec_phases[0]

    @classmethod
    def input_names(cls):
        return super().input_names()

    @classmethod
    def output_names(cls):
        return super().output_names()

    def can_accelerate(self):
        # The products use graph_matmul.matmul() or SparseColumns, which can be
        # captured, and the state is updated in place. A periodic model changes
        # matrices at each step: not captured yet
        if self.ssr_filter_data.n_phases > 1:
            return 'periodic model (T > 1): not captured in a CUDA graph yet'
        return True

    def _sensor_refreshed(self):
        """Which sensor inputs were refreshed at this step, (n_sensors,) bool."""
        value = self.local_inputs['delta_comm']
        t = None if value is None else value.generation_time
        return np.array([t is not None and t >= self.current_time])

    def checkInputTimes(self):
        if not self._timed:
            return super().checkInputTimes()
        # Called at every loop step: one trigger at the end of each model step,
        # by a refreshed sensor or, for a phase without sensors, by the clock
        self.get_all_inputs()
        t = self.current_time
        refreshed = self._sensor_refreshed()
        loop_dt, dt, start = self._loop_dt, self._dt, self._start_time
        end_of_step = t >= start and (t + loop_dt - start) % dt == 0
        if not end_of_step:
            if refreshed.any():
                raise ValueError(
                    f'{self.name}: sensor input refreshed at t={self.t_to_seconds(t)} s, which is '
                    f'not the end of a model step (dt={self.t_to_seconds(dt)} s, start_time='
                    f'{self.t_to_seconds(start)} s: steps end at start_time + k*dt - time_step). '
                    f'Check dt and start_time against the sensor; a ":-1" connection or a '
                    f'DelayLine upstream delays the frames, and start_time must be shifted too.')
            return False
        k = (t + loop_dt - start) // dt - 1
        phase = k % self.ssr_filter_data.n_phases
        expected = self.ssr_filter_data.sensor_schedule[phase]
        if not np.array_equal(refreshed, expected):
            raise ValueError(
                f'{self.name}: at t={self.t_to_seconds(t)} s (model step {k}, phase {phase}) '
                f'the sensors refreshed are {refreshed.tolist()}, the sensor_schedule of the '
                f'model expects {expected.tolist()}. Check the sensor rates and start times '
                f'against the model, dt and start_time.')
        self._phase = phase
        self._refreshed = refreshed
        return True

    def prepare_trigger(self, t):
        self._matvec = self._matvec_phases[self._phase]
        super().prepare_trigger(t)

    def _read_inputs(self):
        if self._refreshed[0]:
            self._read_delta_comm()
        else:
            # Sensor not refreshed: its columns of B_t and D_t are zero, but its stale
            # value may be NaN (NaN * 0 = NaN), or None before its first frame
            if self.delta_comm is None:
                self.delta_comm = self.xp.zeros(self._n_inputs, dtype=self.dtype)
            self.delta_comm[:] = 0
        self._read_gain_mod()

    def trigger_code(self):
        """State-space filter computation."""
        A, B, C, D = (self._matvec[name] for name in 'ABCD')

        # Modulated input
        u = self.delta_comm * self._gain_mod

        # State update
        x_new = A(self._x) + B(u)

        # Output
        x_for_output = x_new if self.output_uses_new_state else self._x
        y = C(x_for_output) + D(u)

        # Update state, in place: the CUDA graph of an accelerated object keeps using it
        self._x[:] = x_new

        # Store in buffer
        self.output_buffer[:, 0] = y

    def reset_states(self):
        """Reset SSR internal states."""
        super().reset_states()
        self._x[:] = 0
