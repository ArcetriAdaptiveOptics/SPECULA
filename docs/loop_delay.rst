Loop delay
==========

This page explains how to set the delay of a closed loop, from the wavefront sensor to the DM. The rule is the
same for single-rate simulations, where the sensor integration time equals the simulation time step
(``main.time_step``), and for multi-rate simulations, where the sensor integrates over several time steps.
It assumes a sensor that refreshes its output once per exposure, as the ``CCD`` or ``WindowedIntegration`` with
``update_time_on_dt: True``; for sensors that refresh their output at every time step, see the last section.
The same rule holds for the *delay* of ``SsrFilter``, which must also be the latency assumed in the design of the
controller (see :doc:`tutorials/ssr_filter_tutorial`).

What the simulation already includes
------------------------------------

Three delays are always present in a loop:

- **the integration**: a sensor that integrates over several time steps (e.g. a ``CCD`` with ``dt`` larger than
  the time step) outputs its measurement at the last time step of the exposure. With respect to the centre of the
  exposure, this is half of the integration time minus half a time step.
- **the** ``:-1``: the DM output is read by the propagation with a ``:-1`` connection, i.e. one time step later.
- **the DM command hold**: the DM command is updated once per sensor frame and held for one frame. With respect to
  the time it is applied, its centre is half of the integration time minus half a time step later.

In total, these three delays are as many time steps as the integration time. In a single-rate loop the two halves
are zero, and only the ``:-1`` is left.

The rule
--------

1. Compute, in time steps, the integration time of the sensor and the total delay of the loop you want (from the
   centre of the exposure to the centre of the DM command hold).
2. The simulation already includes as many time steps as the integration time.
3. The delay to add is the total delay minus the integration time. Add it:

   - with the *delay* parameter of the filter, which is counted in sensor frames (in steps of ``dt`` for an
     ``SsrFilter`` with ``dt`` or a periodic model), or
   - with a ``DelayLine`` after the filter, whose *delay_s* is in seconds, or
   - with both: an integer filter *delay* for the whole frames and a ``DelayLine`` for the rest.

   In a single-rate loop the filter *delay* can be fractional (see `Fractional filter delays`_). In a multi-rate
   loop it must be an integer: a delay to add that is not a multiple of the integration time needs a
   ``DelayLine``, and the DM then changes in the middle of an exposure.

Examples
--------

With a time step of 0.001 s:

.. list-table::
   :header-rows: 1

   * - Case
     - Integration time
     - Total delay
     - Delay to add
     - Setting
   * - Single rate, 2-frame loop
     - 1 time step
     - 2 time steps
     - 1 time step
     - filter ``delay: 1``
   * - Multi-rate, 2-frame loop
     - 4 time steps
     - 8 time steps
     - 4 time steps
     - filter ``delay: 1``, or ``delay: 0`` and ``DelayLine`` with ``delay_s: 0.004``
   * - Multi-rate, 3-frame loop
     - 4 time steps
     - 12 time steps
     - 8 time steps
     - filter ``delay: 2``, or ``delay: 0`` and ``DelayLine`` with ``delay_s: 0.008``

The ``DelayLine`` version of the multi-rate 2-frame loop:

.. code-block:: yaml

    control:
      class:            'Integrator'
      delay:            0
      inputs:
        delta_comm:     'rec.out_modes'

    latency:
      class:            'DelayLine'
      simul_params_ref: 'main'
      delay_s:          0.004          # total delay (8 time steps) minus integration time (4 time steps)
      inputs:
        in_value:       'control.out_comm'

    dm:
      class:            'DM'
      inputs:
        in_command:     'latency.out_value'

A common mistake
----------------

Subtracting only the ``:-1`` from the total delay: in the multi-rate example, ``delay_s: 0.007`` (8 time steps minus
one). The DM then changes at the last time step of an exposure, which sees a mix of two commands: at the frame rate
the loop is :math:`z^{-2}(0.25 + 0.75 z^{-1})` instead of :math:`z^{-2}`, and the stability limit of an integrator
with unit response drops from 1.0 to 0.71.

A related point: the lag between the time of a measurement and the first corrected time step is the delay to add
plus one time step (5 time steps in the multi-rate 2-frame example). It is not the total delay of the loop, and it
should not be used to set it.

Fractional filter delays
------------------------

A fractional *delay* of the filters (``k + r``) outputs ``r`` times the command of ``k + 1`` triggers before plus
``1 - r`` times the command of ``k`` triggers before. When the filter is triggered at every time step (single-rate
loop) this is the mean over the time step of a command delayed by ``k + r`` time steps, an approximation of a
delay that is not a multiple of the time step. When the filter is triggered once per sensor frame it would mix two
frames, which is not a time delay: a filter with a fractional *delay* raises an error if its input is not refreshed
at every time step. Use an integer *delay* and, if needed, a ``DelayLine``.

The ``DelayLine``
-----------------

A ``DelayLine`` is triggered at every time step, and each input value becomes active *delay_s* seconds after its
time, whatever the rate of the input. When this time falls inside a time step, the output of that time step is the
mean over the time step of the previous and of the new value, as for a fractional filter delay in a single-rate
loop. Its output is refreshed only when it changes, so the objects that follow it (e.g. the DM) are triggered at
the rate of the input (twice per input value when *delay_s* is not a multiple of the time step).

Sensors that refresh their output at every time step
----------------------------------------------------

A sensor can also refresh its output at every time step, between the ends of the exposures: for example
``WindowedIntegration`` with ``update_time_on_dt: False``, its default, which outputs zero between the ends of the
exposures. The filter is then triggered at every time step, and its *delay* is counted in time steps, not in
sensor frames. The rule above still holds, with the delay to add in time steps: a 2-frame loop with an
integration time of 4 time steps needs ``delay: 4``. Note that the filter also runs at the time-step rate: an
integrator is not affected by the zeros between the exposures, but other filters (e.g. an IIR filter designed at
the frame rate) are.

Tests
-----

The tests ``test/test_loop_latency_frame_model.py`` check the rule: the filter and the ``DelayLine`` versions give
the same loop, and the stability limits of an integrator are the expected ones (1.0 for a 2-frame loop, 0.62 for a
3-frame loop, 0.71 and 0.49 for the common mistake above with 2 and 3 frames).
