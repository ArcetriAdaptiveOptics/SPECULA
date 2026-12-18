.. _filters_as_process_models:

Filters as process models
=========================

``IirFilter`` and ``SsrFilter`` are written for controllers, but they are general discrete-time
linear systems: they can also model a physical process, e.g. the dynamics of an actuator, the
resonance of a mount or a coloured disturbance obtained from white noise. This page explains what
changes with respect to a controller. It assumes :doc:`ssr_filter_tutorial`.

Controller and process: the time step
-------------------------------------

A controller makes one step per measurement: it runs when its input is refreshed. A process
evolves in physical time: it must make one step per simulation time step, also when its input does
not change.

Both filters run when their input is refreshed. A process model is therefore correct when its
input is refreshed at every time step, which is the case of all the generators. The model must be
discretized at the simulation time step (``main.time_step``), not at a sensor frame.

Discretization
--------------

A continuous-time model is discretized with a zero-order hold (the input is constant over a time
step), e.g. with ``scipy.signal.cont2discrete``. For an actuator with a second-order response,
resonance at :math:`f_0 = 500` Hz and damping :math:`\zeta = 0.2`, with a time step of 0.1 ms:

.. code-block:: python

    import numpy as np
    import scipy.signal

    dt = 1e-4                                   # main.time_step
    f0, zeta = 500.0, 0.2
    w0 = 2 * np.pi * f0

    # Transfer function w0^2 / (s^2 + 2 zeta w0 s + w0^2), for IirFilterData
    bz, az, _ = scipy.signal.cont2discrete(([w0**2], [1.0, 2 * zeta * w0, w0**2]), dt, method='zoh')
    num = np.ravel(bz)[::-1]                    # IirFilterData: lowest power of z first
    den = np.ravel(az)[::-1]

    # State space, for SsrFilterData: states = position and velocity / w0 (same scale)
    A = w0 * np.array([[0.0, 1.0], [-1.0, -2 * zeta]])
    B = np.array([[0.0], [w0]])
    C = np.array([[1.0, 0.0]])
    D = np.array([[0.0]])
    Ad, Bd, Cd, Dd, _ = scipy.signal.cont2discrete((A, B, C, D), dt, method='zoh')

The two forms are the same model:

.. code-block:: yaml

    actuator_iir_data:
      class:   'IirFilterData'
      ordnum:  [3]
      ordden:  [3]
      num:     [[0.0450270361, 0.0469594453, 0.0]]
      den:     [[0.8819113783, -1.7899248969, 1.0]]

    actuator_iir:
      class:                'IirFilter'
      iir_filter_data_ref:  'actuator_iir_data'
      inputs:
        delta_comm:         'step.output'

    actuator_ss_data:
      class:  'SsrFilterData'
      A:      [[0.9530405547, 0.2903905311], [-0.2903905311, 0.8368843422]]
      B:      [[0.0469594453], [0.2903905311]]
      C:      [[1.0, 0.0]]
      D:      [[0.0]]
      output_uses_new_state: False    # standard form y[k] = C x[k] + D u[k], as cont2discrete

    actuator_ss:
      class:                'SsrFilter'
      ssr_filter_data_ref:  'actuator_ss_data'
      inputs:
        delta_comm:         'step.output'

Note ``output_uses_new_state: False``: a model from ``cont2discrete`` uses the standard form, while
the default of the ``SsrFilterData`` class in YAML is the integrator form (True).

Inputs: the generators
----------------------

The generators are refreshed at every time step, also when their value does not change:

.. list-table::
   :header-rows: 1

   * - Input
     - Generator
   * - Step
     - ``ScheduleGenerator``, ``scheduled_values: [[0.0], [1.0]]``, ``scheduled_times: [t0]``
   * - Impulse of one time step
     - ``ScheduleGenerator``, ``scheduled_values: [[0.0], [a], [0.0]]``,
       ``scheduled_times: [t0, t0 + time_step]`` (unit area: :math:`a = 1/` time_step)
   * - Sine, square or triangle wave
     - ``WaveGenerator``
   * - White noise (e.g. for a coloured disturbance)
     - ``RandomGenerator``
   * - Any time series
     - ``TimeHistoryGenerator``

With a step input, the outputs of the two filters are equal to ``scipy.signal.dstep`` of the
discrete model: to :math:`10^{-15}` with the coefficients computed in full precision, to a relative
:math:`10^{-10}` with the 10 digits written above. The peak is 1.53 (an overshoot of 53%), as
expected for :math:`\zeta = 0.2` (:math:`1 + e^{-\zeta\pi/\sqrt{1-\zeta^2}}`).

Other differences from a controller:

- the *delay* parameter is a pure delay in time steps (the filter makes one step per time step);
- the output is called ``out_comm`` also when it is not a command;
- ``gain_mod`` is not needed.

A process inside a multi-rate loop
----------------------------------

When the process is driven by a controller that runs once per sensor frame (e.g. a sensor with
``update_time_on_dt: True`` and a frame of several time steps), its input is refreshed once per
frame. Connected directly, the process then makes one step per frame instead of one per time step:
its dynamics is wrong, and no error is raised.

The command must be held, and refreshed at every time step: a ``BaseOperation`` that adds a
generator of zeros does it, since it runs when any of its inputs is refreshed:

.. code-block:: yaml

    zero:
      class:             'ScheduleGenerator'
      scheduled_values:  [[0.0]]
      scheduled_times:   []
      modes_per_group:   [1]

    hold:
      class:             'BaseOperation'
      sum:               True
      inputs:
        in_value1:       'control.out_comm'
        in_value2:       'zero.output'

    actuator:
      class:                'SsrFilter'
      ssr_filter_data_ref:  'actuator_ss_data'
      inputs:
        delta_comm:         'hold.out_value'

With a frame of 10 time steps, the actuator connected through ``hold`` is equal to
``scipy.signal.dlsim`` of the held command; connected directly to the controller, it makes 10
steps instead of 100. In a single-rate loop (frame = time step) the controller output is refreshed
at every time step, and the direct connection is correct.

The :doc:`step_response_tutorial` uses a sensor that outputs at every time step (zero between the
ends of the frames): the controller and the actuator model then both run at every time step, and
the actuator dynamics is correct.
