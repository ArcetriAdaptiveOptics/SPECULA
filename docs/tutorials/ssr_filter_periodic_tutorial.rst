.. _ssr_filter_periodic_tutorial:

Periodic and multi-rate state-space control with SsrFilter
==========================================================

This tutorial is the advanced part of :doc:`ssr_filter_tutorial`, which should be read first. It
covers models that change from step to step with a period of T steps: the typical case is a
controller with sensors at different rates, e.g. a fast LGS wavefront sensor and a slow NGS one.

All the numbers given below are checked in ``test/test_ssr_filter_closed_loop.py``
(``TestMultiRatePeriodicLoop``).

When it is needed
-----------------

In the basic use, one step of the model is one sensor frame, and the filter runs when the frame
arrives. This is not enough when:

- the sensors have different rates: at some steps only the fast sensor has a new measurement,
  and the model must use it without the slow one;
- the model itself changes from step to step (e.g. a gain applied only every second step).

The model then has T phases, :math:`A_t, B_t, C_t, D_t` with :math:`t = k \bmod T`:

.. math::

    x[k+1] = A_t\,x[k] + B_t\,u[k], \qquad y[k] = C_t\,x[k'] + D_t\,u[k]

It is built in Python with ``SsrFilterData.from_phases``, giving lists of T matrices (a single
matrix is used at all phases). Give the matrices as numpy arrays or ``scipy.sparse`` matrices: a
nested list would be read as a list of phases.

The time of the model: ``dt`` and ``start_time``
------------------------------------------------

A periodic filter must know the phase of each step, so it follows a clock instead of its inputs.
The clock has the same parameters, with the same meaning, as the ``CCD``:

- ``dt``: the duration of one step of the model, a multiple of the simulation time step;
- ``start_time``: the start of the first step (default 0).

Step k of the model ends at the end of a sensor frame with the same ``dt`` and ``start_time``,
and its phase is :math:`t = k \bmod T`: phase 0 is the first step after ``start_time``. The filter
also needs ``simul_params_ref`` (the simulation time step). If ``dt`` is not given, it is the
simulation time step.

How to choose ``dt``:

.. list-table::
   :header-rows: 1

   * - Case
     - ``dt``
   * - One step per frame of the fastest sensor (most common)
     - the ``dt`` of the fastest sensor
   * - Steps between two frames (e.g. predictions at a higher rate)
     - smaller than the ``dt`` of the sensor; at the steps without a frame the filter runs on the
       clock
   * - Larger than a sensor frame
     - not allowed: a frame would end in the middle of a step, and the filter raises an error

``dt`` can also be given to a model with T = 1, to run it on the clock with the checks below.

Which sensor at which phase: ``sensor_schedule``
------------------------------------------------

With two sensors, the fast one refreshed at every step and the slow one every second step, the
model has T = 2 and

.. code-block:: python

    sensor_schedule = [[True, False],   # phase 0: only the fast sensor
                       [True, True]]    # phase 1: both

The columns of :math:`B_t` and :math:`D_t` of a sensor not refreshed at phase t must be exactly
zero (``SsrFilterData`` checks it): the filter sets the input of that sensor to zero at that step,
since its last value may be old or not yet defined.

The filter checks at every step that the sensors refreshed are exactly the ones of
``sensor_schedule`` for the phase. A wrong ``dt`` or ``start_time``, a sensor at a different rate
or a missing frame give an error with the time, the step, the phase and what was expected, instead
of a loop that runs with wrong timings.

An example: integrator with a fast and a slow sensor
----------------------------------------------------

With a simulation time step of 1 ms, a fast sensor at 1 ms and a slow one at 2 ms (both
``WindowedIntegration`` with ``update_time_on_dt: True``, or ``CCD`` with these ``dt``), an
integrator of the two measurements with gains :math:`g_f` and :math:`g_s`:

.. math::

    x[k+1] = x[k] + g_f\,s_f[k] + [k \text{ odd}]\; g_s\,s_s[k], \qquad y[k] = x[k+1]

is, in Python:

.. code-block:: python

    import numpy as np
    import iteras
    iteras.init(-1)  # CPU execution
    from iteras.data_objects.ssr_filter_data import SsrFilterData

    gf, gs = 0.4, 1.0
    model = SsrFilterData.from_phases(
        np.eye(1),                                          # A, the same at both phases
        [np.array([[gf, 0.0]]), np.array([[gf, gs]])],      # B_0, B_1: the slow sensor at phase 1 only
        np.eye(1), np.zeros((1, 2)),                        # C, D
        output_uses_new_state=True,
        sensor_inputs=[1, 1],                               # one input per sensor
        sensor_schedule=[[True, False], [True, True]])
    model.save('multirate.fits')    # in the 'filter' directory of the data root_dir

and in the YAML file:

.. code-block:: yaml

    control:
      class:                   'SsrFilter'
      ssr_filter_data_object:  'multirate'
      simul_params_ref:        'main'
      dt:                      0.001          # one step per frame of the fast sensor
      inputs:
        delta_comm_list:       ['fast.output', 'slow.output']

The slow sensor ends its frames at the odd steps (1, 3, 5, ... ms), which are phase 1.

.. _ssr_filter_delays:

Delays: after the filter, never on the sensor inputs
----------------------------------------------------

The latency of the loop is added after the filter, as explained in :doc:`../loop_delay`: with the
*delay* parameter of the filter, counted in model steps (steps of ``dt``), or with a ``DelayLine``
between the filter and the DM. Do not delay the sensor inputs of the filter:

- a ``:-1`` connection is not a delay of one time step: it only changes the order of execution.
  The filter reads the value produced at the previous step, whose ``generation_time`` is that of
  the previous step, and it runs only on inputs refreshed at the current step. So it never sees
  this sensor as refreshed: with ``dt`` or a periodic model it raises an error at the first model
  step where the ``sensor_schedule`` expects this sensor. In the basic use, with other sensors
  refreshed it raises an error; if it is the only sensor (or all the sensors are delayed) the
  filter never runs, without any error, and the loop stays open. No connection
  delays a value by several steps (``:-2`` and longer are rejected).
- a ``DelayLine`` before the filter: with frames longer than the time step and *delay_s* not a
  multiple of the time step, it refreshes its output twice per frame (first a mean of two frames),
  and in the basic use the filter runs twice on the same frame, without any error. With ``dt`` or
  a periodic model, the filter raises an error at its first steps, when no frame has left the
  ``DelayLine`` yet. If ``start_time`` is shifted to skip them, a delay that is not a multiple of
  ``dt`` moves the ends of the frames off the model steps (an error), and with a periodic model a
  delay that is not a multiple of the period (T steps of ``dt``) moves the frames to other phases:
  an error if the ``sensor_schedule`` no longer matches, otherwise the model runs with the wrong
  phases, silently. Even when it works (whole frames in the basic use, whole periods) it gives
  nothing that the delay after the filter does not give.

After the filter, the sensor timing (``dt``, ``start_time``, ``sensor_schedule``) stays that of
the real frames, and the latency is where the design of the controller assumes it: in the *delay*
of the filter or in the ``DelayLine`` after it. If the sensors have different latencies (e.g. a
longer readout of the slow sensor), model the difference inside the state-space model, with delay
states on the input of that sensor: the design of the controller must know it anyway. The
difference must be a whole number of model steps (a smaller ``dt`` if needed), and the latency
common to all the sensors still goes after the filter.

Stability: the monodromy, not the phases
----------------------------------------

The stability of a periodic system is decided by the product of its matrices over one period, the
monodromy matrix :math:`\Phi = A_{T-1} \cdots A_1 A_0`: the loop is stable if all its eigenvalues
are inside the unit circle. **Each** :math:`A_t` **stable is not enough.**

In the example above, with a unit plant response and the loop delays of the simulation, the closed
loop has the state :math:`[x[t], c[t-1], c[t-2]]` and two phase matrices. With :math:`g_f = 0.4`:

.. list-table::
   :header-rows: 1

   * - :math:`g_s`
     - spectral radius of :math:`A_0`
     - of :math:`A_1`
     - of :math:`\Phi = A_1 A_0`
     - closed loop
   * - 1.70 (limit)
     -
     -
     - 1.000
     - stability limit
   * - :math:`1.1 \times 1.70`
     - 0.60
     - 0.967
     - 1.136
     - unstable

At :math:`g_s = 1.1 \times 1.70` both phases are "stable", but the loop diverges, in simulation as
in the monodromy; at :math:`0.9 \times 1.70` it converges.

``SsrFilterData.get_eigenvalues()`` returns the eigenvalues of the monodromy and ``is_stable()``
checks them; for large models they are computed block by block (the independent groups of states),
so a controller of thousands of modes is checked quickly. To check a closed loop, build its
matrices as an ``SsrFilterData`` (B, C, D can be zero matrices of the right size), as done in the
tests.

GPU and CUDA graphs
-------------------

Periodic models run also accelerated in a CUDA graph: at each step the values of the matrices of
the current phase are copied in place, outside the graph, and only for the matrices that change
between phases (e.g. :math:`B_t` and :math:`D_t` of a multi-rate model).
