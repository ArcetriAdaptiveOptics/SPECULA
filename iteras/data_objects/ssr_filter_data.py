from iteras import cpuArray
from iteras.base_data_obj import BaseDataObj
from astropy.io import fits
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
from iteras.lib import storage


class PeriodicSparseMatrix:
    """
    A matrix with T phases (one value per phase for each element), stored as one
    CSR sparsity pattern shared by all phases and one row of values per phase:

    - indptr (rows + 1,), indices (nnz,): the CSR pattern, as in scipy.sparse;
    - data (T, nnz): the values, float64.

    An element is in the pattern if it is non-zero in at least one phase; it is
    an explicit zero in the other phases. T = 1 for a time-invariant matrix.
    """
    def __init__(self, shape, indptr, indices, data):
        self.shape = tuple(int(n) for n in shape)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.data = np.asarray(data, dtype=np.float64)
        if len(self.shape) != 2 or self.indptr.shape != (self.shape[0] + 1,):
            raise ValueError(f"indptr must have {self.shape[0] + 1} elements for shape {self.shape}, "
                             f"got {self.indptr.shape}")
        if self.data.ndim != 2 or self.data.shape[1] != self.indices.size or self.data.shape[0] < 1:
            raise ValueError(f"data must have shape (T, {self.indices.size}) with T >= 1, "
                             f"got {self.data.shape}")
        if self.indptr[0] != 0 or self.indptr[-1] != self.indices.size or np.any(np.diff(self.indptr) < 0):
            raise ValueError("indptr must start at 0, be non-decreasing and end at the number of elements")
        if self.indices.size and (self.indices.min() < 0 or self.indices.max() >= self.shape[1]):
            raise ValueError(f"indices must be between 0 and {self.shape[1] - 1}")

    @classmethod
    def from_matrices(cls, matrices):
        """From a list of T 2D matrices of equal shape (numpy, cupy or scipy.sparse), one per phase."""
        mats = []
        for m in matrices:
            if not scipy.sparse.issparse(m):
                m = np.asarray(cpuArray(m))
                # csr_matrix() would silently turn a 1D array into a (1, k) matrix
                if m.ndim != 2:
                    raise ValueError(f"Each phase must be a 2D matrix, got an array with {m.ndim} "
                                     f"dimensions. A matrix written as a nested list is read as a "
                                     f"list of phases: pass it as a numpy array.")
            mats.append(scipy.sparse.csr_matrix(m, dtype=np.float64))
        shapes = {m.shape for m in mats}
        if len(shapes) != 1:
            raise ValueError(f"All phases must have the same shape, got {sorted(shapes)}")
        shape = mats[0].shape
        # Common pattern: non-zero in at least one phase (a sum of absolute values cannot cancel)
        union = abs(mats[0])
        for m in mats[1:]:
            union = union + abs(m)
        union = scipy.sparse.csr_matrix(union)
        union.eliminate_zeros()
        union.sort_indices()
        rows = np.repeat(np.arange(shape[0]), np.diff(union.indptr))
        data = np.zeros((len(mats), union.nnz))
        if union.nnz > 0:
            for t, m in enumerate(mats):
                data[t] = np.asarray(m[rows, union.indices]).ravel()
        return cls(shape, union.indptr, union.indices, data)

    @property
    def n_phases(self):
        return self.data.shape[0]

    def phase(self, t):
        """The matrix of phase t, as a scipy.sparse CSR matrix."""
        return scipy.sparse.csr_matrix((self.data[t], self.indices, self.indptr), shape=self.shape)

    def to_dense(self, t):
        """The matrix of phase t, as a dense numpy array."""
        return self.phase(t).toarray()


class SsrFilterData(BaseDataObj):
    """
    Discrete-time linear state-space system, run by
    :class:`~iteras.processing_objects.ssr_filter.SsrFilter`.

    Notes
    -----
    **Model.** One multi-input, multi-output system for all the controlled modes, possibly
    periodic with T phases (T = 1: time-invariant)::

        x[k+1] = A_t x[k] + B_t u[k]
        y[k]   = C_t x[k'] + D_t u[k],      t = phase of step k

    with x[k'] = x[k+1] if ``output_uses_new_state`` is True, x[k] otherwise.
    Shapes: A (n, n), B (n, m), C (p, n), D (p, m).

    - Independent modes give block-diagonal matrices. The matrices are stored
      sparse, so N modes with n states each cost O(N n^2), not O((N n)^2);
      coupled modes only add non-zeros.
    - The matrices are float64 here (design, storage, eigenvalues);
      ``SsrFilter`` converts them to its own precision.
    - ``output_uses_new_state`` belongs to the model: the same matrices give
      different filters with the two conventions. It is True for the filters
      built from lists, :meth:`from_gain`, :meth:`from_integrator` and version-1
      files (an integrator outputs its updated state), and False by default in
      :meth:`from_phases` (the standard form of Kalman and LQG design).

    **Inputs.** u = [sensor 0, sensor 1, ..., applied command], by blocks:

    - ``sensor_inputs``: the size of the block of each sensor (e.g. the slopes
      or modes of one WFS);
    - ``command_inputs``: the size of the last block, the command actually
      applied (after clipping downstream), for controllers whose state
      estimate must follow it. 0 if not used. Not multiplied by ``gain_mod``.
    - ``sensor_schedule`` (T, n_sensors): True where a sensor delivers a new
      measurement at a phase, e.g. a WFS at a lower rate refreshed every T
      steps. B_t and D_t must have exact zeros in the columns of a sensor not
      refreshed at phase t (design functions must write them as zeros).

    **Phases and stability.** Phase t = k mod T, with k counted in loop steps. Stability is decided by
    the eigenvalues of the monodromy matrix A_{T-1} ... A_1 A_0, not of each
    A_t (see :meth:`get_eigenvalues`).

    **Timing contract** (provisional until SsrFilter runs the general case):

    - Delays. With an integrating WFS and an integer ``SsrFilter`` delay d
      (counted in filter triggers, i.e. sensor frames), the command-to-measurement
      model of the loop is z^-(d+1) frames: one frame of WFS integration, the
      DM updated at the start of an exposure. A model that already contains
      delay states in A must be run with d = 0, otherwise the delay is counted
      twice. A fractional d interpolates two consecutive commands, as the mean
      seen by the WFS; the science path also sees the difference between them
      (intra-frame ripple), which this model does not include.
    - Applied command. Connected with ``:-1``, it is at step k the command
      applied at step k-1. ``DM.out_clipped_command`` is in actuator space when
      the DM has an ``m2c`` matrix: a modal controller needs it projected on
      its modes (``SoftLimiter.out_comm`` is already modal).
    - Phase of the first step, and how the sensors refreshed at a step are
      matched to ``sensor_schedule``: defined by ``SsrFilter``, not stored here.

    **Construction:**

    - ``SsrFilterData(A, B, C, D, n_modes=None)``: filters with one input and one
      output each, combined in block-diagonal matrices;
    - :meth:`from_gain`, :meth:`from_integrator`: common cases of the above;
    - :meth:`from_phases`: general (MIMO, periodic) system, from dense or sparse
      matrices.

    Access: :meth:`to_sparse` and :meth:`to_dense` for any phase; the properties
    ``A``, ``B``, ``C``, ``D`` (dense, read-only, T = 1 only) for compatibility.
    """
    def __init__(self,
                 A,
                 B,
                 C,
                 D,
                 n_modes=None,
                 output_uses_new_state: bool=True,
                 target_device_idx: int=None,
                 precision: int=None):
        """
        :class:`~iteras.data_objects.ssr_filter_data.SsrFilterData`

        Filters with one input and one output each, combined in block-diagonal
        matrices. For a general (multi-input, multi-output, periodic) system,
        use :meth:`from_phases`.
        
        Note
        ----
        State Space Representation Filter Data.

        This class stores discrete-time state-space filter coefficients in the format:
        x[k+1] = A*x[k] + B*u[k]
        y[k]   = C*x[k'] + D*u[k]

        where x[k'] is x[k+1] if output_uses_new_state is True (the default here, as
        for a discrete integrator), x[k] otherwise.
        
        All filters are combined into single block-diagonal matrices:
        - A: block-diagonal state transition matrix (total_states x total_states)
        - B: input matrix mapping each input to its states (total_states x nfilter)
        - C: output matrix mapping states to outputs (nfilter x total_states)
        - D: diagonal feedthrough matrix (nfilter x nfilter)
        - x: concatenated state vector (total_states,)
        - u: input vector (nfilter,)
        - y: output vector (nfilter,)
        """
        super().__init__(target_device_idx=target_device_idx, precision=precision)

        # Convert inputs and determine if block-diagonal construction is needed
        A, needs_bd_A = self._ensure_matrix_list(A)
        B, needs_bd_B = self._ensure_matrix_list(B)
        C, needs_bd_C = self._ensure_matrix_list(C)
        D, needs_bd_D = self._ensure_matrix_list(D)

        needs_block_diagonal = needs_bd_A or needs_bd_B or needs_bd_C or needs_bd_D

        # If n_modes is provided, expand and build block-diagonal
        if n_modes is not None:
            A, B, C, D = self._expand_with_n_modes(A, B, C, D, n_modes)
        # Build block-diagonal only if needed
        elif needs_block_diagonal:
            A, B, C, D = self._build_block_diagonal(A, B, C, D)
        else:
            # Single matrix: unwrap from list
            A, B, C, D = A[0], B[0], C[0], D[0]

        # A, B, C, D are now single matrices: dense, or scipy.sparse from the block-diagonal
        # construction. Sparse inputs are not accepted here: use from_phases()
        self._set_matrices(*(PeriodicSparseMatrix.from_matrices([m]) for m in (A, B, C, D)))
        # This constructor describes filters with one input and one output each
        if self.n_outputs != self.n_inputs:
            raise ValueError(f"C must have {self.n_inputs} rows (one output per input), got {self.n_outputs}")
        self._set_inputs(output_uses_new_state, sensor_inputs=None, command_inputs=0, sensor_schedule=None)

    @classmethod
    def from_phases(cls, A, B, C, D,
                    output_uses_new_state: bool=False,
                    sensor_inputs=None,
                    command_inputs: int=0,
                    sensor_schedule=None,
                    target_device_idx: int=None,
                    precision: int=None):
        """
        General state-space system, possibly periodic with T phases:

        x[k+1] = A_t x[k] + B_t u[k],  y[k] = C_t x[k'] + D_t u[k],  t = phase of step k

        Parameters
        ----------
        A, B, C, D : 2D matrix, or list of T 2D matrices
            Dense (numpy, cupy) or scipy.sparse matrices, one per phase. A single
            matrix is used at all phases. Shapes: A (n, n), B (n, m), C (p, n), D (p, m).
        output_uses_new_state : bool
            x[k'] = x[k+1] if True, x[k] if False (default: the standard form
            y[k] = C x[k] + D u[k], used by Kalman and LQG design).
        sensor_inputs : list of int, optional
            Size of the input block of each sensor. The input vector is
            u = [sensor 0, sensor 1, ..., applied command]. Default: one sensor
            with all the inputs that are not command inputs.
        command_inputs : int
            Size of the last input block, the command actually applied (e.g. after
            clipping), for controllers that need it. Default: 0 (none).
        sensor_schedule : array_like of bool, (T, n_sensors), optional
            True where a sensor is refreshed at a phase. B_t and D_t must be zero
            in the columns of a sensor not refreshed at phase t. Default: all True.
        """
        items = [list(M) if isinstance(M, (list, tuple)) else [M] for M in (A, B, C, D)]
        n_phases = max(len(item) for item in items)
        if any(len(item) not in (1, n_phases) for item in items):
            raise ValueError(f"A, B, C, D must have 1 or {n_phases} phases, "
                             f"got {[len(item) for item in items]}")
        items = [item * n_phases if len(item) == 1 else item for item in items]
        return cls._from_periodic(*(PeriodicSparseMatrix.from_matrices(item) for item in items),
                                  output_uses_new_state, sensor_inputs, command_inputs,
                                  sensor_schedule, target_device_idx, precision)

    @classmethod
    def _from_periodic(cls, A, B, C, D, output_uses_new_state, sensor_inputs, command_inputs,
                       sensor_schedule, target_device_idx, precision):
        """Build from four PeriodicSparseMatrix and the metadata (from_phases() and restore())."""
        obj = cls.__new__(cls)
        BaseDataObj.__init__(obj, target_device_idx=target_device_idx, precision=precision)
        obj._set_matrices(A, B, C, D)
        obj._set_inputs(output_uses_new_state, sensor_inputs, command_inputs, sensor_schedule)
        return obj

    def _set_inputs(self, output_uses_new_state, sensor_inputs, command_inputs, sensor_schedule):
        """Store the output convention, the input blocks and the sensor schedule, and check them."""
        self.output_uses_new_state = bool(output_uses_new_state)
        command_inputs = int(command_inputs)
        if command_inputs < 0 or command_inputs > self.n_inputs:
            raise ValueError(f"command_inputs must be between 0 and {self.n_inputs}, got {command_inputs}")
        if sensor_inputs is None:
            sensor_inputs = [self.n_inputs - command_inputs]
        sensor_inputs = [int(n) for n in np.atleast_1d(sensor_inputs)]
        if len(sensor_inputs) == 0 or min(sensor_inputs) < 1:
            raise ValueError(f"There must be at least one sensor, each with at least one input, "
                             f"got sensor_inputs={sensor_inputs}")
        if sum(sensor_inputs) + command_inputs != self.n_inputs:
            raise ValueError(f"sensor_inputs {sensor_inputs} plus command_inputs {command_inputs} "
                             f"must add up to the {self.n_inputs} columns of B")
        self.sensor_inputs = sensor_inputs
        self.command_inputs = command_inputs
        self.n_sensors = len(sensor_inputs)

        shape = (self.n_phases, self.n_sensors)
        if sensor_schedule is None:
            sensor_schedule = np.ones(shape, dtype=bool)
        sensor_schedule = np.asarray(cpuArray(sensor_schedule), dtype=bool)
        if sensor_schedule.shape != shape:
            raise ValueError(f"sensor_schedule must have shape {shape} (phases, sensors), "
                             f"got {sensor_schedule.shape}")
        self.sensor_schedule = sensor_schedule

        # A sensor not refreshed at a phase must not enter the state or the output
        starts = np.concatenate(([0], np.cumsum(sensor_inputs)))
        for name in ('B', 'D'):
            M = self._matrices[name]
            for t, s in zip(*np.nonzero(~sensor_schedule)):
                in_block = (M.indices >= starts[s]) & (M.indices < starts[s + 1])
                if np.any(M.data[t, in_block] != 0):
                    raise ValueError(f"{name} has non-zero columns for sensor {s} at phase {t}, "
                                     f"where the sensor schedule says it is not refreshed")

    def _set_matrices(self, A, B, C, D):
        """Store the four PeriodicSparseMatrix and the dimensions of the system."""
        self._matrices = {'A': A, 'B': B, 'C': C, 'D': D}
        phases = {M.n_phases for M in self._matrices.values()}
        if len(phases) != 1:
            raise ValueError(f"A, B, C, D must have the same number of phases, got {sorted(phases)}")
        self.n_phases = phases.pop()
        self.total_states = A.shape[0]
        self.n_inputs = B.shape[1]
        self.n_outputs = C.shape[0]
        self._validate_dimensions()

    @property
    def nfilter(self):
        """Number of filters with one input and one output each: defined only when there are
        as many outputs as inputs (BaseFilter uses it for both)."""
        if self.n_inputs != self.n_outputs:
            raise ValueError(f"nfilter is defined for as many outputs as inputs, this system has "
                             f"{self.n_inputs} inputs and {self.n_outputs} outputs")
        return self.n_inputs

    def to_sparse(self, name, phase=0):
        """
        One of the system matrices at one phase, as a scipy.sparse CSR matrix (float64).

        Parameters
        ----------
        name : str
            'A', 'B', 'C' or 'D'.
        phase : int
            Phase index, 0 <= phase < n_phases.
        """
        if name not in self._matrices:
            raise ValueError(f"name must be one of {list(self._matrices)}, got {name!r}")
        if not 0 <= phase < self.n_phases:
            raise ValueError(f"phase must be between 0 and {self.n_phases - 1}, got {phase}")
        return self._matrices[name].phase(phase)

    def to_dense(self, name, phase=0):
        """Like :meth:`to_sparse`, as a dense numpy float64 array. Can be large."""
        return self.to_sparse(name, phase).toarray()

    def _dense(self, name):
        """Dense matrix of a time-invariant system (compatibility properties A, B, C, D)."""
        if self.n_phases != 1:
            raise ValueError(f"{name} is defined for a system with one phase, this one has "
                             f"{self.n_phases}: use to_dense({name!r}, phase) or to_sparse()")
        M = self.to_dense(name)
        # A new copy at each call: read-only, so that data.A[i, j] = v raises
        # instead of silently changing a copy
        M.flags.writeable = False
        return M

    # Dense numpy float64 matrices of a time-invariant system, read-only, for
    # compatibility. For large or periodic systems, use to_sparse() / to_dense().
    @property
    def A(self):
        return self._dense('A')

    @property
    def B(self):
        return self._dense('B')

    @property
    def C(self):
        return self._dense('C')

    @property
    def D(self):
        return self._dense('D')

    def _ensure_matrix_list(self, x):
        """Convert input to list of 2D numpy arrays.
        
        Handles:
        - Scalars: 1 -> [[[1]]]
        - 1D lists: [1, 2] -> [[[1]], [[2]]]
        - 2D arrays: [[1]] -> [[[1]]]
        - 2D lists: [[1,2],[3,4]] -> [[[1,2],[3,4]]]
        - Lists of 2D: [[[1]], [[2]]] -> [[[1]], [[2]]]
        - Lists of 0D arrays: [np.array(0.9), np.array(0.8)] -> [[[0.9]], [[0.8]]]

        Returns
        -------
        matrices : list of ndarray
            List of 2D matrices
        needs_block_diagonal : bool
            True if input was multiple filters that need block-diagonal construction
            False if input was already a single matrix or needs no processing
        """
        # Check if it's an array (numpy or cupy)
        if isinstance(x, self.xp.ndarray) or isinstance(x, np.ndarray):
            # Convert to numpy for processing (cpuArray handles both np and cp)
            x_np = cpuArray(x)

            if x_np.ndim == 2:
                return [x_np], False  # Already a complete matrix
            elif x_np.ndim == 0:  # scalar
                return [np.array([[x_np.item()]])], False
            elif x_np.ndim == 1:
                # 1D array of scalars -> multiple filters
                return [np.array([[xi]]) for xi in x_np], True
            else:
                raise ValueError(f"Unexpected array dimension: {x_np.ndim}")

        # Single scalar -> single filter
        if isinstance(x, (int, float, np.number)):
            return [np.array([[x]])], False

        # If list
        if isinstance(x, list):
            # Empty list
            if len(x) == 0:
                raise ValueError("Empty matrix list")

            # Check first element to determine structure
            first = x[0]

            # List of arrays (numpy or cupy)
            if isinstance(first, self.xp.ndarray) or isinstance(first, np.ndarray):
                first_np = cpuArray(first)

                if first_np.ndim == 2:
                    # List of 2D arrays -> convert all to numpy
                    matrices = [cpuArray(xi) for xi in x]
                    return matrices, len(matrices) > 1
                elif first_np.ndim == 0:
                    # List of 0D arrays (scalars) -> treat as list of scalars
                    matrices = [np.array([[cpuArray(xi).item()]]) for xi in x]
                    return matrices, len(matrices) > 1
                elif first_np.ndim == 1:
                    # List of 1D arrays -> unclear intent, raise error
                    raise ValueError("List of 1D arrays is ambiguous. "
                                   "Use list of 2D matrices or flatten to single 1D array.")
                else:
                    raise ValueError(f"Unexpected array dimension in list: {first_np.ndim}")

            # List of lists -> need to determine if single 2D or list of 2D
            if isinstance(first, list):
                # Disallow empty inner lists
                if len(first) == 0:
                    raise ValueError("Empty row in matrix list")

                # Check if first element is also a list (nested structure)
                if isinstance(first[0], list):
                    # Could be:
                    # 1. List of 2D matrices: [[[1]], [[2]]]
                    # 2. Single 3D structure: [[[1,2],[3,4]]]

                    # Check all elements are non-empty lists of lists
                    if all(isinstance(xi, list) and len(xi) > 0 \
                        and isinstance(xi[0], list) for xi in x):
                        # List of 2D matrices -> multiple filters
                        matrices = [np.array(xi) for xi in x]
                        return matrices, len(matrices) > 1
                    else:
                        raise ValueError("Inconsistent nested list structure")
                else:
                    # Single 2D matrix: [[1, 2], [3, 4]]
                    return [np.array(x)], False

            # List of scalars [1, 2, 3] -> [[[1]], [[2]], [[3]]]
            if isinstance(first, (int, float, np.number)):
                matrices = [np.array([[xi]]) for xi in x]
                return matrices, len(matrices) > 1

        raise ValueError(f"Cannot convert {type(x)} to matrix list")

    def _expand_with_n_modes(self, A, B, C, D, n_modes):
        """Expand lists of matrices according to n_modes and build block-diagonal."""
        n_modes = np.atleast_1d(n_modes)

        # Build expanded lists
        A_list = []
        B_list = []
        C_list = []
        D_list = []

        for i, n in enumerate(n_modes):
            for _ in range(n):
                A_list.append(A[i] if isinstance(A, list) else A)
                B_list.append(B[i] if isinstance(B, list) else B)
                C_list.append(C[i] if isinstance(C, list) else C)
                D_list.append(D[i] if isinstance(D, list) else D)

        # Build block-diagonal matrices
        return self._build_block_diagonal(A_list, B_list, C_list, D_list)

    def _build_block_diagonal(self, A_list, B_list, C_list, D_list):
        """Build block-diagonal system matrices from list of individual filter matrices."""
        # Validate individual matrices
        self._validate_individual_matrices(A_list, B_list, C_list, D_list)

        # Sparse block-diagonal matrices (no dense intermediate). Filter i has one input
        # and one output, so B_i (n_i, 1) lands in column i, C_i (1, n_i) in row i and
        # D_i (1, 1) on the diagonal.
        def block(matrices):
            return scipy.sparse.block_diag([cpuArray(m) for m in matrices], format='csr')

        return block(A_list), block(B_list), block(C_list), block(D_list)

    def _validate_individual_matrices(self, A_list, B_list, C_list, D_list):
        """Validate dimensions of individual filter matrices before building block-diagonal."""
        if not len(A_list) == len(B_list) == len(C_list) == len(D_list):
            raise ValueError("All matrix lists must have same length")

        for i, _ in enumerate(A_list):
            A_i = cpuArray(A_list[i])
            B_i = cpuArray(B_list[i])
            C_i = cpuArray(C_list[i])
            D_i = cpuArray(D_list[i])

            A_shape = A_i.shape
            B_shape = B_i.shape
            C_shape = C_i.shape
            D_shape = D_i.shape

            # Check all matrices are 2D
            if len(A_shape) != 2:
                raise ValueError(f"Filter {i}: A must be 2D, got shape {A_shape}")
            if len(B_shape) != 2:
                raise ValueError(f"Filter {i}: B must be 2D, got shape {B_shape}")
            if len(C_shape) != 2:
                raise ValueError(f"Filter {i}: C must be 2D, got shape {C_shape}")
            if len(D_shape) != 2:
                raise ValueError(f"Filter {i}: D must be 2D, got shape {D_shape}")

            # Check A is square
            if A_shape[0] != A_shape[1]:
                raise ValueError(f"Filter {i}: A must be square, got shape {A_shape}")

            n_states = A_shape[0]

            # Check B dimensions (must have single input per filter)
            if B_shape[0] != n_states:
                raise ValueError(f"Filter {i}: B first dimension must match A")
            if B_shape[1] != 1:
                raise ValueError(f"Filter {i}: B must have shape (n_states, 1), got {B_shape}")

            # Check C dimensions (must have single output per filter)
            if C_shape[1] != n_states:
                raise ValueError(f"Filter {i}: C second dimension must match A")
            if C_shape[0] != 1:
                raise ValueError(f"Filter {i}: C must have shape (1, n_states), got {C_shape}")

            # Check D dimensions (must be scalar feedthrough)
            if D_shape != (1, 1):
                raise ValueError(f"Filter {i}: D must be (1,1), got {D_shape}")

    def _validate_dimensions(self):
        """Validate that block-diagonal matrices have consistent dimensions."""
        A_shape, B_shape, C_shape, D_shape = (self._matrices[k].shape for k in 'ABCD')
        n, m, p = A_shape[0], B_shape[1], C_shape[0]

        if A_shape != (n, n):
            raise ValueError(f"A must be square, got shape {A_shape}")
        if B_shape[0] != n:
            raise ValueError(f"B first dimension {B_shape[0]} must match A dimension {n}")
        if C_shape[1] != n:
            raise ValueError(f"C second dimension {C_shape[1]} must match A dimension {n}")
        if D_shape != (p, m):
            raise ValueError(f"D shape {D_shape} must be ({p}, {m})")

    # File format version 2: each matrix M in CSR form, with the pattern shared by all
    # phases: m_indptr (rows + 1,), m_indices (nnz,), m_data (T, nnz) float64
    VERSION = 2

    def save(self, filename):
        """
        Save the system to a file (FITS, npz, npy or HDF5, from the extension).

        Header: VERSION, NPHASES, NSTATES, NINPUTS, NOUTPUTS, NFILTER (= NINPUTS, only if equal to NOUTPUTS), OUTNEW (output_uses_new_state),
        CMDINPUT (command_inputs). Arrays: m_indptr, m_indices, m_data for m = a, b, c, d;
        sensor_inputs (n_sensors,); sensor_schedule (T, n_sensors), uint8.
        """
        hdr = fits.Header()
        hdr['VERSION'] = self.VERSION
        hdr['NPHASES'] = self.n_phases
        hdr['NSTATES'] = self.total_states
        hdr['NINPUTS'] = self.n_inputs
        hdr['NOUTPUTS'] = self.n_outputs
        if self.n_inputs == self.n_outputs:
            hdr['NFILTER'] = (self.nfilter, 'same as NINPUTS, kept from version 1')
        hdr['OUTNEW'] = (self.output_uses_new_state, 'output uses the new state x[k+1]')
        hdr['CMDINPUT'] = (self.command_inputs, 'size of the applied-command input block')
        arrays = {}
        for name in 'ABCD':
            M = self._matrices[name]
            key = name.lower()
            arrays[key + '_indptr'] = M.indptr
            arrays[key + '_indices'] = M.indices
            arrays[key + '_data'] = M.data
        arrays['sensor_inputs'] = np.asarray(self.sensor_inputs, dtype=np.int64)
        # uint8: FITS has no boolean images
        arrays['sensor_schedule'] = self.sensor_schedule.astype(np.uint8)
        storage.write_object(filename, hdr, arrays)

    @staticmethod
    def restore(filename, target_device_idx=None):
        """Restore a system saved by save(); version-1 files (dense block matrices) are also read."""
        with storage.read_object(filename) as f:
            hdr = f.header
            version = hdr.get('VERSION', 1)
            if version == 1:
                # Dense block-diagonal matrices of a time-invariant system
                A, B, C, D = (f.read(name, index) for name, index in zip('abcd', range(1, 5)))
            elif version == 2:
                n, m, p = hdr['NSTATES'], hdr['NINPUTS'], hdr['NOUTPUTS']
                shapes = {'a': (n, n), 'b': (n, m), 'c': (p, n), 'd': (p, m)}
                matrices = [PeriodicSparseMatrix(shapes[k], f.read(k + '_indptr'), f.read(k + '_indices'),
                                                 f.read(k + '_data')) for k in 'abcd']
                sensor_inputs = f.read('sensor_inputs')
                sensor_schedule = f.read('sensor_schedule').astype(bool)
            else:
                raise ValueError(f"Unsupported SSR filter data version: {version}")
        if version == 1:
            return SsrFilterData(A, B, C, D, target_device_idx=target_device_idx)
        obj = SsrFilterData._from_periodic(*matrices, bool(hdr['OUTNEW']), sensor_inputs, hdr['CMDINPUT'],
                                           sensor_schedule, target_device_idx, None)
        if obj.n_phases != hdr['NPHASES']:
            raise ValueError(f"{filename}: NPHASES is {hdr['NPHASES']}, the matrices have {obj.n_phases} phases")
        return obj

    def get_fits_header(self):
        # TODO
        raise NotImplementedError()

    @staticmethod
    def from_header(hdr):
        # TODO
        raise NotImplementedError()

    def get_value(self):
        # TODO
        raise NotImplementedError()

    def set_value(self, v):
        # TODO
        raise NotImplementedError()

    @staticmethod
    def from_gain(gain, target_device_idx=None):
        """Create a simple proportional controller: y[k] = gain * u[k].
        
        Parameters
        ----------
        gain : array_like
            Gains for each filter
            
        Returns
        -------
        SsrFilterData
            Pure gain (no state): y = gain * u
        """
        gain = np.atleast_1d(gain)
        n = len(gain)

        A_list = []
        B_list = []
        C_list = []
        D_list = []

        for i in range(n):
            # No internal state for pure gain (dummy 1x1 zero state)
            A_list.append(np.zeros((1, 1)))
            B_list.append(np.zeros((1, 1)))
            C_list.append(np.zeros((1, 1)))
            D_list.append(np.array([[gain[i]]]))

        # Pass lists directly - __init__ will handle block-diagonal construction
        return SsrFilterData(A_list, B_list, C_list, D_list,
                           target_device_idx=target_device_idx)

    @staticmethod
    def from_integrator(gain, ff=None, target_device_idx=None):
        """Create a discrete integrator with optional forgetting factor.
        
        Parameters
        ----------
        gain : array_like
            Integrator gains
        ff : array_like, optional
            Forgetting factors (leaky integrator). If None, uses 1.0 (pure integrator).
            
        Returns
        -------
        SsrFilterData
            State-space representation: 
            x[k+1] = ff*x[k] + gain*u[k]
            y[k] = x[k+1]
        """
        gain = np.atleast_1d(gain)
        n = len(gain)

        # Handle forgetting factor
        if ff is not None:
            ff = np.atleast_1d(ff)
            if len(ff) == 1:
                ff = np.full(n, ff[0])
            elif len(ff) != n:
                raise ValueError(f"ff length {len(ff)} doesn't match gain length {n}")
        else:
            ff = np.ones(n)  # Pure integrator (no forgetting)

        A_list = []
        B_list = []
        C_list = []
        D_list = []

        for i in range(n):
            # State equation: x[k+1] = ff*x[k] + gain*u[k]
            A_list.append(np.array([[ff[i]]]))
            B_list.append(np.array([[gain[i]]]))
            # Output equation: y[k] = x[k+1]
            C_list.append(np.array([[1.0]]))
            D_list.append(np.array([[0.0]]))

        # Pass lists directly - __init__ will handle block-diagonal construction
        return SsrFilterData(A_list, B_list, C_list, D_list,
                           target_device_idx=target_device_idx)

    def _block_labels(self):
        """Block (strongly connected component) of each state, see state_blocks()."""
        A = self._matrices['A']
        pattern = scipy.sparse.csr_matrix((np.ones(A.indices.size), A.indices, A.indptr), shape=A.shape)
        _, labels = scipy.sparse.csgraph.connected_components(pattern, directed=True, connection='strong')
        return labels

    def state_blocks(self):
        """
        Blocks of states that evolve together: the strongly connected components of the
        graph of the union of the A_t patterns (an edge j -> i where state j enters state i
        at some phase). In an order of the states that respects the edges between blocks,
        every A_t is block-triangular with these diagonal blocks.

        Returns
        -------
        list of ndarray
            State indices of each block (order not specified).
        """
        if self.total_states == 0:
            return []
        labels = self._block_labels()
        order = np.argsort(labels, kind='stable')
        splits = np.flatnonzero(np.diff(labels[order])) + 1
        return np.split(order, splits)

    def get_eigenvalues(self):
        """
        Eigenvalues of the monodromy matrix Phi = A_{T-1} ... A_1 A_0, the evolution of the
        state over one period without input (Phi = A if T = 1).

        Computed block by block (see state_blocks()): Phi is block-triangular, and its
        diagonal block b is A_{T-1}[b, b] ... A_0[b, b]. For T > 1 these are multipliers per
        period: the equivalent per step is lambda ** (1 / T).

        Returns
        -------
        ndarray, complex128
            The total_states eigenvalues, block by block (order not specified).
        """
        n = self.total_states
        if n == 0:
            return np.empty(0, dtype=np.complex128)
        labels = self._block_labels()
        n_blocks = labels.max() + 1
        # Position of each state inside its block (0 ... size-1), and block sizes
        order = np.argsort(labels, kind='stable')
        sizes = np.bincount(labels, minlength=n_blocks)
        first = np.concatenate(([0], np.cumsum(sizes)[:-1]))     # (n_blocks,) start in `order`
        pos = np.empty(n, dtype=np.int64)
        pos[order] = np.arange(n) - first[labels[order]]
        # Blocks of equal size are processed together: slot of each block in its size group
        slot = np.empty(n_blocks, dtype=np.int64)
        for size in np.unique(sizes):
            in_group = np.flatnonzero(sizes == size)
            slot[in_group] = np.arange(in_group.size)

        A = self._matrices['A']
        rows = np.repeat(np.arange(n), np.diff(A.indptr))           # (nnz,) row of each element
        inside = labels[rows] == labels[A.indices]                  # element of a diagonal block
        b = labels[rows[inside]]
        i, j = pos[rows[inside]], pos[A.indices[inside]]

        eigenvalues = []
        for size in np.unique(sizes):
            sel = sizes[b] == size                                  # elements of this size group
            n_group = np.count_nonzero(sizes == size)
            phi = np.broadcast_to(np.eye(size), (n_group, size, size)).copy()
            for t in range(self.n_phases):
                A_t = np.zeros((n_group, size, size))               # diagonal blocks of phase t
                A_t[slot[b[sel]], i[sel], j[sel]] = A.data[t, inside][sel]
                phi = np.matmul(A_t, phi)                           # batched over the blocks
            eigenvalues.append(np.linalg.eigvals(phi).ravel())
        return np.concatenate(eigenvalues).astype(np.complex128)

    def is_stable(self):
        """Asymptotic stability: all eigenvalues of the monodromy matrix strictly inside the unit circle."""
        eigenvalues = self.get_eigenvalues()
        return bool(np.all(np.abs(eigenvalues) < 1.0))
