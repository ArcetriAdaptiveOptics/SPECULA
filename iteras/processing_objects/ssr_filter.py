import numpy as np

from iteras.base_processing_obj import InputDesc
from iteras.base_value import BaseValue
from iteras.connections import InputList, InputValue
from iteras.processing_objects.base_filter import BaseFilter
from iteras.data_objects.sim_params import SimParams
from iteras.data_objects.ssr_filter_data import SsrFilterData
from iteras.lib.graph_matmul import matmul, SparseColumns


class _MatVec:
    """
    y = M_t v for one matrix of the model at the current phase t, in the dtype of
    the filter:

    - dense: graph_matmul.matmul(), as before (small or dense matrices);
    - sparse on GPU: SparseColumns of M.T (one thread per row of M, only the stored
      elements are read, can be captured in a CUDA graph);
    - sparse on CPU: scipy.sparse CSR.

    The product always reads the same working array (dense matrix, SparseColumns
    weights or CSR data), so that a CUDA graph captured at one phase stays valid:
    set_phase() copies the values of phase t into it, in place, before the step.
    The phases share the sparsity pattern (SsrFilterData), so only the values are
    copied, and only for a matrix that differs between phases (e.g. B and D of a
    multi-rate model, with zero columns of a slow sensor at some phases).
    """
    # Same threshold as SparseColumns.from_dense(): above it the dense product is faster
    MAX_FRACTION = 0.125

    def __init__(self, phases, obj, sparse=None):
        """phases: list of the scipy CSR matrices of the phases (float64, same pattern)."""
        xp = self.xp = obj.xp
        M = phases[0]
        rows, cols = M.shape
        if sparse is None:
            per_row = np.diff(M.indptr).max() if rows > 0 else 0
            sparse = per_row <= self.MAX_FRACTION * cols
        self.sparse = bool(sparse)
        # Compared in float64, as stored: phases equal there are equal in any dtype
        self.constant = all(np.array_equal(P.data, M.data) for P in phases[1:])
        self._dense = self._columns = self._csr = None
        # Empty (no states: A, B, C of y = D u) or always zero (D of an integrator):
        # no product, a fixed zero vector (the GPU kernels do not handle 0 rows or columns)
        self._zeros = None
        if rows == 0 or cols == 0 or (self.constant and not M.data.any()):
            self._zeros = xp.zeros(rows, dtype=obj.dtype)
            self._phases = None
            return
        if not self.sparse:
            self._dense = obj.to_xp(M.toarray(), dtype=obj.dtype, force_copy=True)
            self._work = self._dense
            values = [P.toarray() for P in phases]
        elif xp is np:
            self._csr = M.astype(obj.dtype, copy=True)  # written by set_phase(): not a view of the model
            self._work = self._csr.data
            values = [P.data for P in phases]
        else:
            self._columns = SparseColumns.from_scipy(M.T, xp, dtype=obj.dtype)
            self._work = self._columns.w
            values = [self._columns.w]
            for P in phases[1:]:
                c = SparseColumns.from_scipy(P.T, xp, dtype=obj.dtype)
                if not bool(xp.array_equal(c.idx, self._columns.idx)):
                    raise ValueError('the phases of a matrix must have the same sparsity pattern')
                values.append(c.w)
        # Values of each phase, (T, *shape of the working array), kept only if they change
        self._phases = None
        if not self.constant:
            self._phases = xp.stack([xp.asarray(v, dtype=obj.dtype) for v in values])

    def set_phase(self, t):
        """Copy the values of phase t into the working array (nothing for a constant matrix)."""
        if self._phases is not None:
            self._work[...] = self._phases[t]

    def __call__(self, v):
        # The callers do not write into the result: the same zero vector can be returned
        if self._zeros is not None:
            return self._zeros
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
    u = [sensor inputs * gain_mod, applied command] has the n_inputs of the model,
    y (out_comm) its n_outputs: they differ for a multi-input, multi-output system.
    The sensor inputs come from delta_comm (one sensor) or delta_comm_list (one
    value per sensor); the applied command, for models with command_inputs > 0,
    from in_applied_command, connected with ":-1" (the command applied at the
    previous loop step: with a filter delay d, the output of d + 1 model steps before,
    which the model must take into account). DM.out_clipped_command is in
    actuator space when the DM has an m2c matrix: a modal model needs it
    projected on its modes.

    Basic use (T = 1, no ``dt``): the filter runs when its sensor inputs are
    refreshed, like the other filters; with several sensors, all of them must be
    refreshed at the same loop step. The applied command and gain_mod are read,
    but do not trigger the filter. A periodic model (T > 1), or a given ``dt``,
    runs instead one step per ``dt``, with the sensors checked against the
    sensor_schedule of the model (see ``dt`` and ``start_time``).
    
    Parameters
    ----------
    ssr_filter_data : SsrFilterData
        State-space model (A, B, C, D)
    delay : float [1], optional
        Output delay in model steps (default: 0): sensor frames in the basic use,
        steps of ``dt`` with ``dt`` or a periodic model. It is the latency of the
        system, the one assumed in the design of the controller (see SsrFilterData,
        timing contract). The latency goes here or in a DelayLine after the filter,
        never on the sensor inputs (docs/loop_delay.rst and the SsrFilter periodic
        tutorial, "Delays: after the filter, never on the sensor inputs").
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
        model is periodic (T > 1), otherwise not used (basic use).
    start_time : float [s], optional
        Start of the first model step (same meaning as the CCD ``start_time``),
        default 0. Set it to the ``start_time`` of the sensors. The filter does
        not run before. Do not delay the sensor inputs (":-1", DelayLine) to model a
        latency: add it after the filter (*delay*, or a DelayLine before the DM).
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

        d = ssr_filter_data

        self.ssr_filter_data = ssr_filter_data

        super().__init__(
            nfilter=ssr_filter_data.n_outputs,
            delay=delay,
            # delta_comm and gain_mod: the sensor inputs only, not the applied command
            n_inputs=ssr_filter_data.n_inputs - ssr_filter_data.command_inputs,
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
        # the filter runs when its sensor inputs are refreshed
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

        # Sensor inputs: delta_comm (one sensor) or delta_comm_list (one value per
        # sensor, in the order of sensor_inputs); one of the two, checked in setup()
        self.inputs['delta_comm'] = InputValue(type=BaseValue, optional=True)
        self.inputs['delta_comm_list'] = InputList(type=BaseValue, optional=True)
        self._use_list = False

        # Applied command (e.g. DM.out_clipped_command connected with ":-1"): the last
        # block of u, never multiplied by gain_mod and never a trigger source
        self.inputs['in_applied_command'] = InputValue(type=BaseValue, optional=True)
        self._command = self.xp.zeros(d.command_inputs, dtype=self.dtype)
        self._u = self.xp.zeros(d.n_inputs, dtype=self.dtype)
        bounds = np.concatenate(([0], np.cumsum(d.sensor_inputs)))
        self._sensor_slices = [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]

        # SSR-specific state
        self._x = self.xp.zeros(ssr_filter_data.total_states, dtype=self.dtype)
        # Products with each matrix, in the dtype of this object like the state and the
        # input: the products are then the same with and without a CUDA graph.
        # Built from the sparse model, without a dense copy of large matrices.
        # The values of the current phase are copied in place by prepare_trigger()
        self._matvec = {name: _MatVec([ssr_filter_data.to_sparse(name, t) for t in range(d.n_phases)],
                                      self, sparse)
                        for name in 'ABCD'}

    @classmethod
    def input_names(cls):
        names = super().input_names()
        names['delta_comm'] = InputDesc(BaseValue, 'Input of a model with one sensor (or use delta_comm_list)')
        names['delta_comm_list'] = InputDesc(BaseValue, 'Inputs of the sensors, in the order of '
                                                        'sensor_inputs of the model (or use delta_comm)')
        names['in_applied_command'] = InputDesc(BaseValue, 'Command actually applied, for models with '
                                                           'command_inputs > 0 (connect with ":-1")')
        return names

    def setup(self):
        super().setup()
        d = self.ssr_filter_data
        single = self.local_inputs['delta_comm'] is not None
        values = self.local_inputs['delta_comm_list']
        if single == bool(values):
            raise ValueError(f'{self.name}: connect either delta_comm or delta_comm_list (not both)')
        if single and d.n_sensors != 1:
            raise ValueError(f'{self.name}: the model has {d.n_sensors} sensors: use delta_comm_list')
        if values and len(values) != d.n_sensors:
            raise ValueError(f'{self.name}: delta_comm_list has {len(values)} input(s), '
                             f'the model has {d.n_sensors} sensors')
        self._use_list = bool(values)
        has_command = self.local_inputs['in_applied_command'] is not None
        if has_command != (d.command_inputs > 0):
            raise ValueError(f'{self.name}: in_applied_command must be connected if and only if the '
                             f'model has command inputs (command_inputs={d.command_inputs})')

    @classmethod
    def output_names(cls):
        return super().output_names()

    def can_accelerate(self):
        # The products use graph_matmul.matmul() or SparseColumns, which can be
        # captured; the state, the inputs and the matrices of the current phase
        # (set_phase() in prepare_trigger()) are updated in place
        return True

    def _sensor_values(self):
        """The input value of each sensor (BaseValue or None), in the order of the model."""
        if self._use_list:
            return self.local_inputs['delta_comm_list']
        return [self.local_inputs['delta_comm']]

    def _sensor_refreshed(self):
        """Which sensor inputs were refreshed at this step, (n_sensors,) bool."""
        times = [None if v is None else v.generation_time for v in self._sensor_values()]
        return np.array([t is not None and t >= self.current_time for t in times])

    def checkInputTimes(self):
        if not self._timed:
            return self._check_sensors_refreshed()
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
                    f'Check dt and start_time against those of the sensor. Do not delay the '
                    f'sensor inputs (DelayLine): add the loop latency after the filter.')
            return False
        k = (t + loop_dt - start) // dt - 1
        phase = k % self.ssr_filter_data.n_phases
        expected = self.ssr_filter_data.sensor_schedule[phase]
        if not np.array_equal(refreshed, expected):
            raise ValueError(
                f'{self.name}: at t={self.t_to_seconds(t)} s (model step {k}, phase {phase}) '
                f'the sensors refreshed are {refreshed.tolist()}, the sensor_schedule of the '
                f'model expects {expected.tolist()}. Check the sensor rates and start times '
                f'against the model, dt and start_time. Do not delay the sensor inputs '
                f'(":-1", DelayLine): add the loop latency after the filter.')
        self._phase = phase
        self._refreshed = refreshed
        return True

    def _check_sensors_refreshed(self):
        # Basic use: triggered by the sensors only. The applied command (":-1") and
        # gain_mod may be refreshed at every loop step, between two sensor frames:
        # a trigger then would integrate the same sensor value again
        self.get_all_inputs()
        refreshed = self._sensor_refreshed()
        if not refreshed.any():
            return False
        if not refreshed.all():
            raise ValueError(
                f'{self.name}: at t={self.t_to_seconds(self.current_time)} s only the sensors '
                f'{np.flatnonzero(refreshed).tolist()} were refreshed: without dt, the model '
                f'(T = 1) uses all of them at each step. For sensors at different rates, use a '
                f'periodic model with a sensor_schedule and dt.')
        self._refreshed = refreshed
        return True

    def prepare_trigger(self, t):
        # After super(), which selects the target device; outside the CUDA graph,
        # which reads the working arrays of the matrices
        super().prepare_trigger(t)
        for matvec in self._matvec.values():
            matvec.set_phase(self._phase)

    def _read_inputs(self):
        # A sensor not refreshed has zero columns in B_t and D_t, but its stale value
        # may be NaN (NaN * 0 = NaN), or None before its first frame: its block is set to 0
        if not self._use_list and self._refreshed[0]:
            self._read_delta_comm()     # as BaseFilter (also a size-1 input, broadcast)
        else:
            if self.delta_comm is None:
                self.delta_comm = self.xp.zeros(self._n_inputs, dtype=self.dtype)
            for s, (value, block) in enumerate(zip(self._sensor_values(), self._sensor_slices)):
                if not self._refreshed[s]:
                    self.delta_comm[block] = 0
                    continue
                array = self.xp.atleast_1d(self.xp.asarray(value.value, dtype=self.dtype)).ravel()
                if array.size != block.stop - block.start:
                    raise ValueError(f'{self.name}: input {s} of delta_comm_list has size {array.size}, '
                                     f'sensor_inputs of the model says {block.stop - block.start}')
                self.delta_comm[block] = array
        self._read_gain_mod()
        if self.ssr_filter_data.command_inputs > 0:
            self._read_applied_command()

    def _read_applied_command(self):
        """Copy the applied command into self._command (zero before its first value)."""
        applied = self.local_inputs['in_applied_command']
        # Never produced (generation_time < 0): the output of its object may not be
        # initialised yet (e.g. BaseOperation allocates it with empty_like)
        if applied.value is None or applied.generation_time < 0:
            self._command[:] = 0
            return
        array = self.xp.atleast_1d(self.xp.asarray(applied.value, dtype=self.dtype)).ravel()
        if array.size != self._command.size:
            raise ValueError(f'{self.name}: in_applied_command has size {array.size}, '
                             f'command_inputs of the model says {self._command.size}')
        self._command[:] = array

    def trigger_code(self):
        """State-space filter computation."""
        A, B, C, D = (self._matvec[name] for name in 'ABCD')

        # Modulated sensor inputs, then the applied command (not modulated)
        if self._command.size > 0:
            n_sensor_inputs = self.delta_comm.size
            self._u[:n_sensor_inputs] = self.delta_comm * self._gain_mod
            self._u[n_sensor_inputs:] = self._command
            u = self._u
        else:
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
