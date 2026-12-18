.. _ssr_filter_tutorial:

State-space control with SsrFilter
==================================

This tutorial shows how to write a controller in state-space form and run it with ``SsrFilter``.
It covers the basic use: the controller runs once per sensor frame, like ``Integrator`` and
``IirFilter``, and no time parameter is needed. Models that change from step to step, or sensors
at different rates, are covered in :doc:`ssr_filter_periodic_tutorial`.

All the numbers given below are checked by the tests named in each section.

The model
---------

``SsrFilterData`` stores a discrete-time linear system:

.. math::

    x[k+1] = A\,x[k] + B\,u[k], \qquad y[k] = C\,x[k'] + D\,u[k]

- :math:`k` is the sensor frame: ``SsrFilter`` makes one step each time its sensor input is
  refreshed.
- :math:`u` is the input (e.g. the modes measured by the reconstructor), :math:`y` the output
  (``out_comm``), :math:`x` the state.
- :math:`x[k']` is :math:`x[k+1]` if ``output_uses_new_state`` is True, :math:`x[k]` otherwise.
  An integrator outputs its updated state (True); the standard form of Kalman and LQG design
  uses :math:`x[k]` (False). The value is stored in the model, because the same matrices give
  two different controllers with the two conventions.

For several independent modes the matrices are block-diagonal. They are stored sparse, so a
controller of thousands of modes costs little memory, and ``SsrFilter`` chooses for each matrix
whether a sparse or a dense product is faster (parameter ``sparse``, default automatic).

An integrator in state-space form
---------------------------------

An integrator with gain :math:`g` is :math:`A = 1`, :math:`B = g`, :math:`C = 1`, :math:`D = 0`,
with ``output_uses_new_state`` True: :math:`y[k] = x[k+1] = x[k] + g\,u[k]`.

In a YAML file, the model is a data object and the filter refers to it:

.. code-block:: yaml

    control_model:
      class:            'SsrFilterData'
      A:                [1.0, 1.0, 1.0]     # one value per mode: 3 independent integrators
      B:                [0.5, 0.5, 0.3]     # the gains
      C:                [1.0, 1.0, 1.0]
      D:                [0.0, 0.0, 0.0]

    control:
      class:                'SsrFilter'
      ssr_filter_data_ref:  'control_model'
      delay:                1               # latency, see below
      inputs:
        delta_comm:         'rec.out_modes'

This is the same controller as ``Integrator`` with ``int_gain: [0.5, 0.5, 0.3]``, with the same
outputs (``test/test_filter_equivalence.py``). In Python, ``SsrFilterData.from_integrator(gains, ff)``
builds the same model, with optional forgetting factors ``ff`` (leaky integrator); a model can be
saved with ``save()`` and read by the filter with ``ssr_filter_data_object: <file name>``.

A single matrix with several states is written as a nested list, e.g. a mode with two states:

.. code-block:: yaml

    control_model:
      class:  'SsrFilterData'
      A:      [[0.9, 0.1], [0.0, 0.8]]
      B:      [[1.0], [0.5]]
      C:      [[1.0, 0.5]]
      D:      [[0.0]]

For multi-input, multi-output systems (e.g. a Kalman filter, with more states than outputs and
couplings between modes) use ``SsrFilterData.from_phases(A, B, C, D)`` in Python, with dense or
``scipy.sparse`` matrices, and save the result to a file.

The latency
-----------

The *delay* parameter of the filter is the latency of the real-time computer, in steps of the
model (sensor frames in the basic use, steps of ``dt`` in :doc:`ssr_filter_periodic_tutorial`):
the output is held back by *delay* steps. It is set as for the other filters, with the rule of
:doc:`../loop_delay`. The latency goes after the filter, never on the sensor inputs (see
:ref:`ssr_filter_delays`).

**The delay of the model must be the latency assumed in the design of the controller.** For an
integrator with a unit-response plant, the stability limit depends on the total delay of the loop:

.. list-table::
   :header-rows: 1

   * - Filter ``delay``
     - Loop at the frame rate
     - Characteristic polynomial
     - Stability limit of :math:`g`
   * - 1
     - :math:`z^{-2}`
     - :math:`z^2 - z + g`
     - 1.0
   * - 2
     - :math:`z^{-3}`
     - :math:`z^3 - z^2 + g`
     - 0.618

A controller designed for one latency and run with another one is not the controller that was
designed: no error is raised, but its performance and stability margins change.

A model-based controller (e.g. LQG) often has states for the past commands, because the
measurement depends on commands applied before. These states model the plant: they do not delay
the output of the controller, and they do not replace the *delay* parameter. The time units of
the model are checked in ``test/test_ssr_filter_closed_loop.py`` (``TestDelayUnits``): one state
that copies the previous output delays it by exactly one frame, and adds up with the filter
*delay*.

The applied command
-------------------

When the DM clips the command, a controller that integrates its own output keeps growing beyond
the limit (windup), and needs many frames to come back. A controller can instead use the command
that was actually applied. The model then has a second block of inputs, ``command_inputs``, the
last columns of :math:`B` and :math:`D`:

.. math::

    u[k] = \begin{bmatrix} s[k] \\ c_{\rm applied}[k-1] \end{bmatrix}

For example the integrator :math:`y[k] = c_{\rm applied}[k-1] + g\,s[k]` has no state:
:math:`D = [g, 1]`, :math:`B` with zero rows, :math:`C` with zero columns:

.. code-block:: python

    import numpy as np
    import iteras
    iteras.init(-1)  # CPU execution
    from iteras.data_objects.ssr_filter_data import SsrFilterData

    g = 0.5
    model = SsrFilterData.from_phases(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((1, 0)),
                                      np.array([[g, 1.0]]),
                                      sensor_inputs=[1], command_inputs=1)
    model.save('anti_windup.fits')    # in the 'filter' directory of the data root_dir

The applied command is connected with ``:-1``, the command applied at the previous time step:

.. code-block:: yaml

    control:
      class:                   'SsrFilter'
      ssr_filter_data_object:  'anti_windup'
      inputs:
        delta_comm:            'rec.out_modes'
        in_applied_command:    'dm.out_clipped_command:-1'

With a sensor signal of +1 for 6 frames and then -1, a gain of 0.5 and a clipping at ±1, the
applied command is 0.5, 1, 1, 1, 1, 1, then 0.5, 0, -0.5, -1: it leaves the limit at the first
frame of the opposite signal. The standard integrator reaches 3, and leaves the limit only at the
fifth frame of the opposite signal (``test/test_ssrfilter_data_general.py``, ``TestAppliedCommand``).

This example has no filter *delay*. With a delay of :math:`d` model steps between the filter
output and the DM (the filter *delay*, plus a ``DelayLine`` of whole frames if any; :math:`d`
integer), the command applied at step :math:`k-1` is the output of step :math:`k-1-d`:
:math:`c_{\rm applied}[k-1] = {\rm clip}(y[k-1-d])`, as in a real system, where the clipping is
known only after the latency. The model above would then be :math:`y[k] = y[k-1-d] + g\,s[k]`
without clipping: :math:`d+1` interleaved integrators, not the controller that was designed, and no
error is raised. The integrator must instead integrate its own output, and correct it with the
clipping error when this arrives (delayed back-calculation, or tracking, anti-windup):

.. math::

    y[k] = y[k-1] + g\,s[k] + k_{\rm aw}\,\left(c_{\rm applied}[k-1] - y[k-1-d]\right)

Without clipping :math:`c_{\rm applied}[k-1] = y[k-1-d]`, the correction is zero and this is the
integrator; with :math:`d = 0` and :math:`k_{\rm aw} = 1` it is the model above. While the command
stays clipped at a limit :math:`L`, the applied command is constant and the dynamics of :math:`y`
is :math:`z^{d+1} - z^d + k_{\rm aw}`, the polynomial of the table above with :math:`g` replaced by
:math:`k_{\rm aw}`: :math:`k_{\rm aw}` must be positive and smaller than 1 for :math:`d = 1`, than
0.618 for :math:`d = 2`. Otherwise :math:`y` does not settle while clipped: it oscillates or grows, and the
applied command can leave the limit and oscillate, or switch between the two limits. Below these
limits :math:`k_{\rm aw}` is a trade-off: with a constant :math:`s`, :math:`y` settles at
:math:`L + g\,s / k_{\rm aw}`, so a smaller :math:`k_{\rm aw}` is safer but leaves more windup.
This analysis holds while the command stays clipped, not for the steps where it enters or leaves
the limit.

Restarting from the applied command instead, :math:`y[k] = c_{\rm applied}[k-1] + g\,(s[k] + \dots
+ s[k-d])`, is also the integrator without clipping, but it is made of :math:`d+1` interleaved sums
that nothing brings back together: after a clipping, the command keeps an oscillation of period
:math:`d+1` that is never damped. Do not use it.

The model with the correction has the :math:`d+1` past outputs as states:

.. code-block:: python

    g, k_aw, d = 0.5, 0.5, 1
    n = d + 1                                   # states: y[k-1], ..., y[k-1-d]
    C = np.zeros((1, n)); C[0, 0] = 1.0; C[0, -1] -= k_aw
    A = np.vstack([C, np.eye(n)[:-1]])          # x[k+1]: the output y[k], then the past outputs shifted
    D = np.array([[g, k_aw]])
    B = np.vstack([D, np.zeros((d, 2))])
    model = SsrFilterData.from_phases(A, B, C, D, output_uses_new_state=False,  # y[k] = C x[k] + D u[k]
                                      sensor_inputs=[1], command_inputs=1)
    model.save('anti_windup_delay.fits')

and the filter has ``ssr_filter_data_object: 'anti_windup_delay'`` and ``delay: d`` (or a smaller
*delay* and a ``DelayLine``, with a total of :math:`d`), with the same connections. The
equivalence with the integrator without clipping, the fixed point and the limits of
:math:`k_{\rm aw}` are checked in ``test/test_ssrfilter_data_general.py`` (``TestAppliedCommand``,
the tests with a delay).

Notes:

- ``DM.out_clipped_command`` is in actuator space when the DM has an ``m2c`` matrix: a modal
  controller needs it projected on its modes (``SoftLimiter.out_comm`` is already modal).
- The applied command is read but does not trigger the filter: the filter still runs once per
  sensor frame, also if the DM is updated more often.
- Before the first command is applied, the applied command is taken as zero.

Several sensors
---------------

A model can have the inputs of several sensors, e.g. two wavefront sensors at the same rate. Their
sizes are given with ``sensor_inputs`` (one block per sensor, in the order of the columns of
:math:`B` and :math:`D`), and the sensors are connected with ``delta_comm_list``, in the same order:

.. code-block:: yaml

    control:
      class:                   'SsrFilter'
      ssr_filter_data_object:  'two_sensor_model'
      inputs:
        delta_comm_list:       ['rec_lgs.out_modes', 'rec_ngs.out_modes']

The filter runs when the sensors are refreshed. They must all be refreshed at the same time step:
the model uses all of them at each step, and a sensor that is not refreshed would give an old value
again. If only some of them are refreshed, the filter raises an error. For sensors at different
rates, see :doc:`ssr_filter_periodic_tutorial`.

The gain modulation
-------------------

The optional input ``gain_mod`` multiplies the sensor inputs (one value per sensor input, or one
value for all). It does not multiply the applied command, and it does not trigger the filter: a
``gain_mod`` refreshed at every time step, with a sensor at a lower rate, does not make the filter
integrate the same measurement again (``test/test_ssrfilter_data_general.py``,
``TestBasicUseTriggering``). Before its source produces a
first value (e.g. connected with ``:-1``), ``gain_mod`` is taken as 1.

What is next
------------

- :doc:`ssr_filter_periodic_tutorial`: sensors at different rates, models that change from step to
  step, and why their stability must be checked over a whole period.
- :doc:`filters_as_process_models`: ``IirFilter`` and ``SsrFilter`` as models of a process (e.g. the
  dynamics of an actuator).
- :doc:`control_stability_analysis`: frequency analysis of ``IirFilterData`` controllers.
