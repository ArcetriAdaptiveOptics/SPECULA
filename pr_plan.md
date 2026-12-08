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

## Decisions taken

- One class: `SsrFilter` / `SsrFilterData` generalised, no second state-space class.
- One state-space system (A, B, C, D) for all modes, stored and multiplied as sparse matrices
  with the `SparseColumns` format of `iteras/lib/graph_matmul.py` (ELLPACK, used for the DM
  influence functions, #901):
  - independent modes = block-diagonal matrices: memory and cost O(N n²), not O((N n)²);
  - coupled modes (e.g. tip-tilt, low-order groups, correlated noise) = more non-zeros, no
    special case.
- Several sensors = more input columns of B and D, plus one input block for the applied
  command (the estimate stays correct when the command is clipped downstream).
- Multi-rate sensors = one set of matrices per phase of the sensor schedule; a sensor not
  refreshed at a phase has zero columns.
- Existing constructors, configurations and files keep working.

## Open questions (decide before coding)

1. **Inputs.** One input per sensor (`InputList`) plus the applied command, or a single
   concatenated input? A single input loses the per-sensor `generation_time` (no schedule check)
   and `BaseOperation(concat=True)` joins only two values and carries stale (possibly NaN)
   values. Prior art for a schedule check: `MultirateComplementaryFilter`.
2. **Triggering.** The filter must run at every loop step, also when no sensor is refreshed.
   Trigger source: the applied command (refreshed every step)?
3. **Phase.** t = k mod T from the time (`current_time` / loop step), not from the trigger count.
   Phase 0 at t = 0, or a configurable offset?
4. **Output convention.** `output_uses_new_state` defaults to True (y = C x[k+1] + D u). The
   design functions will produce the standard form y = C x[k] + D u: fix one convention and
   document it.
5. **`BaseFilter`.** It assumes as many inputs as outputs (`nfilter` sizes `delta_comm`,
   `gain_mod` and `out_comm`). Split into n_inputs / n_outputs; what does `gain_mod` multiply
   with several inputs? Check `IirFilter` / `Integrator` are unchanged.
6. **Storage in `SsrFilterData`.** Today the matrices are dense (`scipy.linalg.block_diag`):
   1000 modes x 20 states = 20000², 3.2 GB in double precision already at construction. Needs a
   sparse representation in the data object and in the FITS file (new VERSION, old files still
   readable).
7. **Sparse product.** `SparseColumns` computes v @ M only: store the transposes. It falls back
   to dense above `max_fraction` non-zeros per column: fine for small dense filters
   (`Integrator` with few modes); measure both regimes.
8. **In-place matrix update** (gains recomputed at a low rate), compatible with the CUDA graph:
   copy into the same buffers. Same sparsity pattern only, or allow a new pattern (re-capture)?
9. **Precision.** Design in float64; real-time in the object precision. Check that controllers
   with poles near 1 stay accurate in single precision.

## Steps

1. **PR 1: `SsrFilterData`** (unblocks the design functions of #943)
   - sparse, periodic (T phases) A, B, C, D; input blocks and sensor schedule; output convention;
   - FITS save / restore with a new VERSION, old files readable;
   - existing constructors (`from_gain`, `from_integrator`, lists of per-filter matrices) build
     the new form;
   - tests: old vs new format equivalence, round trip, periodic matrices.
2. **PR 2: `SsrFilter`**
   - inputs and triggering (questions 1-3), `BaseFilter` split (question 5);
   - sparse products with `SparseColumns`, phase selection inside the CUDA graph (device-side
     phase index, or one graph per phase);
   - in-place matrix update;
   - tests: all current ones unchanged (`test_ssrfilter`, `test_ssrcontrol`,
     `test_filter_equivalence`, `test_object_file_formats`, `test_iteras_compat`), plus
     sparse = dense, multi-rate with zero columns, accelerated = not accelerated, and a
     stationary Kalman designed offline equal to the time-varying filter of #943 at convergence.

## Out of scope

- Design functions (Kalman, LQR): author of #943, as `SsrFilterData` constructors.
- Intra-frame ripple with a fractional delay: SPECULA applies the mean command over the step,
  so the term (c[k] - c[k-1])² / 4 is missing from the science residual (overestimated SR for
  aggressive controllers). See `docs/scripts/fractional_delay_ripple.py`. Separate issue.
