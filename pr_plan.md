# PR plan: general state-space filter (`SsrFilter` / `SsrFilterData`)

Working notes for this branch; not meant for the final PR.

## Why

Review of #943 (`KalmanFilter`, `KalmanFilterData`): the real-time part of Kalman / LQG
controllers should not be a second, Kalman-specific filter. A stationary (or, with multi-rate
sensors, periodic) Kalman filter, and a Kalman + LQR controller, are linear state-space systems
from measurements (and applied commands) to commands. We extend `SsrFilter` and `SsrFilterData`
to run them; the author of #943 writes the offline design functions (Kalman, LQR) as
constructors of `SsrFilterData`, like `from_gain` and `from_integrator`.

We committed to this in the review: link the PR(s) in #943.

## Decisions

### Model (`SsrFilterData`)
- One class: `SsrFilter` / `SsrFilterData` generalised, no second state-space class.
- One MIMO state-space system (A, B, C, D) for all modes, sparse:
  - independent modes = block-diagonal matrices: memory and cost O(N n²), not O((N n)²);
  - coupled modes (tip-tilt, low-order groups, correlated noise) = more non-zeros.
- Periodic systems: T phases, one set of matrices per phase (T = 1: time-invariant). With
  sensors at different rates, the sensor schedule repeats every T loop steps.
- Inputs by blocks: one block per sensor, plus one for the applied command (keeps the estimate
  right when the command is clipped downstream). A sensor not refreshed at a phase has zero
  columns in B and D at that phase.
- Stored with the model:
  - `output_uses_new_state` (y = C x[k+1] + D u if True, y = C x[k] + D u if False): the
    matrices have no meaning without it. True for `from_integrator`, `from_gain` and version-1
    files (current behaviour, current tests unchanged); False by default for the general
    constructor (standard form, used by Kalman / LQG design);
  - input block sizes; sensor schedule (T, n_sensors) as booleans; optionally the state block
    sizes (block-wise eigenvalues and stability).
- float64 in the data object (design, storage, eigenvalues); `SsrFilter` casts to its own
  precision.
- Stability of a periodic system: eigenvalues of the monodromy matrix A_{T-1} ... A_1 A_0, not of
  each A_t.

### Interface of `SsrFilterData`
- `to_dense(name, phase=0)` -> numpy float64; `to_sparse(name, phase=0)` -> `scipy.sparse` CSR.
- Properties `A`, `B`, `C`, `D` kept for compatibility: T = 1 only (error otherwise, pointing to
  `to_dense`), they call `to_dense`. They now return numpy float64 instead of arrays on the device
  in the object precision (ChangeLog). Not deprecated for now.

### Disk format (`VERSION = 2`, through `iteras.lib.storage`: fits, npz, npy, hdf5)
- Each matrix M in {A, B, C, D}: CSR with a sparsity pattern common to all phases:
  `M_indptr` (rows + 1), `M_indices` (nnz), `M_data` (T, nnz), float64. An element non-zero in at
  least one phase is in the pattern; explicit zeros in the other phases.
- Header: `VERSION = 2`, T, number of states and outputs, `output_uses_new_state`. Arrays: input
  block sizes, sensor schedule, optional state block sizes.
- No GPU layout (ELLPACK, `kmax`) on disk: it is built at load time.
- Version-1 files (dense) are read as T = 1, `output_uses_new_state = True`.

### Runtime (`SsrFilter`, PR 2)
- Sparse products: `SparseColumns` (ELLPACK) on GPU, `scipy.sparse` on CPU (the CPU path of
  `SparseColumns` is a Python loop).
- One CUDA graph: indices shared by all phases, weights (T, kmax, n), phase index in a one-element
  device array updated in `prepare_trigger()`. No fancy indexing with GPU arrays in
  `trigger_code()` (it allocates).
- Inputs by role: a list of sensor inputs (each keeps its `generation_time`), the applied command
  as a separate optional input, `delta_comm` kept as the single-input case.
- Triggering: an input connected with `:-1` carries the previous `generation_time` and never
  triggers `checkInputTimes()`, so the applied command cannot be the trigger source. With T > 1,
  several sensors or an applied-command input, the filter runs at every loop step (clock driven);
  single-input T = 1 filters keep input-driven triggering.
- Phase t = k mod T from the time (`current_time`), not from the trigger count. Step and offset of
  the phase are `SsrFilter` parameters (they depend on the simulation timing, not on the model).
  At each step, the sensors refreshed are checked against the schedule of the model.
- `gain_mod` never multiplies the applied command; its meaning with several sensors to be defined.
- Matrix update: in-place copy when the sparsity pattern is unchanged; otherwise rebuild and
  `invalidate_graph()`.

### Contracts to document (docstring of `SsrFilterData`, needed by the design functions)
- Timeline of one loop step: when the WFS integrates, when the filter runs, what
  `BaseFilter.delay` adds, which command arrives on a `:-1` input. Avoid counting a frame twice
  (delay states in A and `BaseFilter.delay`).
- `DM.out_clipped_command` is in actuator space when the DM has an `m2c` matrix: a modal controller
  needs a projection to modal space for the applied command (`SoftLimiter.out_comm` is modal).

## Open questions

1. Meaning of `gain_mod` with several sensor inputs (scalar, per input, per output?).
2. Inputs of PR 2: names and how the single-input case maps onto the general one.
3. Optional `out_state` output (state estimate) and `reset` input: useful, but outside PR 1.
4. Measure the GPU and CPU timings and the graph re-capture cost, for small dense and large sparse
   filters.

## PR 1: `SsrFilterData` (unblocks the design functions of #943)

One commit per step, each tested:
1. Internal representation: CSR pattern + data (T, nnz), float64; existing constructors build it
   with `scipy.sparse.block_diag` (no dense intermediate); general constructor from T sets of
   (A, B, C, D), dense or sparse.
2. Metadata: `output_uses_new_state`, input blocks, sensor schedule. No state-block metadata:
   step 5 finds the blocks from the pattern of A (strongly connected components over all phases).
   Design functions must write exact zeros in the B, D columns of a sensor not refreshed.
3. `to_dense`, `to_sparse`, compatibility properties; `SsrFilter` reads `output_uses_new_state`
   from the model (its argument becomes None = inherit) and rejects T > 1 or several input blocks
   until PR 2. An explicit `output_uses_new_state` given to `SsrFilter` overrides the model, with a warning
   if different; the compatibility properties are read-only.
4. Save / restore, `VERSION = 2`, four formats; version-1 files readable.
5. Block-wise eigenvalues and stability: strongly connected components of the union pattern
   of A (Phi block-triangular, exact); monodromy Phi = A_{T-1} ... A_0 for T > 1; strict |lambda| < 1.
6. Docstring with the contracts above (timing parts marked provisional until PR 2).
7. Tests: current ones unchanged; sparse constructors = old dense ones; round trip in the four
   formats; version-1 file; 1000 modes x 20 states built in a few MB; periodic stability (each
   A_t stable but monodromy unstable, and the opposite).
8. ChangeLog line; PR opened after approval, linked in #943.

## PR 2: `SsrFilter`

Runtime above; tests: current ones unchanged, sparse = dense, multi-rate with zero columns,
accelerated = not accelerated, and a stationary Kalman designed offline equal to the time-varying
filter of #943 at convergence (run past the settling time, or start from the converged state).

## Out of scope

- Design functions (Kalman, LQR): author of #943, as `SsrFilterData` constructors.
- Intra-frame ripple with a fractional delay: SPECULA applies the mean command over the step,
  so the term (c[k] - c[k-1])² / 4 is missing from the science residual (overestimated SR for
  aggressive controllers). See `docs/scripts/fractional_delay_ripple.py`. Separate issue.
