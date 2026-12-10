from specula import cpuArray, np
from specula.processing_objects.atmo_infinite_evolution import AtmoInfiniteEvolution
from specula.base_processing_obj import OutputDesc
from specula.data_objects.layer import Layer
from specula.data_objects.simul_params import SimulParams


class AtmoInfiniteEvolutionUpDown(AtmoInfiniteEvolution):
    """
    Atmospheric infinite phase screens evolution processing object
    with separate layer lists for upward and downward propagation.
    This class extends AtmoInfiniteEvolution to provide two layer lists,
    time-shifted views of the same screens, with different extra_delta_time
    values.

    Notes
    -----
    * ``layer_list_down`` and ``layer_list_up`` are views of the same
      frozen-flow screen at times ``t + extra_delta_time_down`` and
      ``t + extra_delta_time_up``. With the same seed, swapping the two
      values swaps the two lists.
    * ``wind_direction`` must be constant. The direction is stored at the
      first trigger, and a later change raises a ``ValueError``, because the
      two lists are exact time-shifted views of one screen only for a
      constant direction.
    * The wind speed can vary freely only if the smaller ``extra_delta_time``
      of each layer is 0 (subtract it from both values if needed: this shifts
      both lists in time by the same amount, which matters only if their
      absolute time must match other objects of the simulation). Otherwise
      a speed change of ``delta_v`` moves the earliest view by
      ``delta_v * min(extra_delta_time_down, extra_delta_time_up)``, and a
      change that would move it backwards along the wind path raises a
      ``ValueError``.

    Scheme: each list keeps its own persistent screen, which is advanced line
    by line along the wind path. The random vectors for new lines come from a
    shared queue per layer and axis, indexed by line number, so both lists
    receive the same vector for the same line, whatever order they reach it
    in. A persistent base state follows the earliest view; if a list's view
    would move backwards (behind its own screen or behind the base), that
    list's screen is re-synced from the base and advanced again from there.
    """
    def __init__(self,
                 simul_params: SimulParams,
                 L0: list = [1.0],
                 heights: list = [0.0],
                 Cn2: list = [1.0],
                 extra_delta_time_down: float = 0,
                 extra_delta_time_up: float = 0,
                 fov: float = 0.0,
                 seed: int = 1,
                 fov_in_m: float = None,
                 pupil_position: list = [0, 0],
                 target_device_idx: int = None,
                 precision: int = None):
        """
        Parameters
        ----------
        simul_params : SimulParams
            Simulation parameters object containing global simulation settings.
        L0 : list [m]
            Outer scale(s) of turbulence for each layer in meters.
        heights : list [m]
            Heights of the atmospheric layers in meters (at zenith).
        Cn2 : list [1]
            Fractional Cn2 values for each layer (must sum to 1.0).
        extra_delta_time_down : float or list [s], optional
            Extra time offset for downward propagation in seconds. Default is 0.
        extra_delta_time_up : float or list [s], optional
            Extra time offset for upward propagation in seconds. Default is 0.
        fov : float [arcsec], optional
            Field of view in arcseconds. Default is 0.0.
        seed : int [1], optional
            Seed for random number generation. Must be >0. Default is 1.
        fov_in_m : float [m], optional
            Field of view in meters. If provided, overrides fov parameter. Default is None.
        pupil_position : list [m], optional
            [x, y] position of the pupil in meters. Default is [0, 0].
        target_device_idx : int [1], optional
            Target device index for computation (CPU/GPU). Default is None (uses global setting).
        precision : int [1], optional
            Precision for computation (0 for double, 1 for single). Default is None
            (uses global setting).
        """
        # Initialize with down extra_delta_time
        super().__init__(
            simul_params=simul_params,
            L0=L0,
            heights=heights,
            Cn2=Cn2,
            fov=fov,
            seed=seed,
            extra_delta_time=extra_delta_time_down,
            fov_in_m=fov_in_m,
            pupil_position=pupil_position,
            target_device_idx=target_device_idx,
            precision=precision
        )

        # Store both extra_delta_time arrays
        if not hasattr(extra_delta_time_down, "__len__"):
            self.extra_delta_time_down = cpuArray(
                self.n_infinite_phasescreens * [extra_delta_time_down]
            )
        else:
            self.extra_delta_time_down = cpuArray(extra_delta_time_down)

        if not hasattr(extra_delta_time_up, "__len__"):
            self.extra_delta_time_up = cpuArray(
                self.n_infinite_phasescreens * [extra_delta_time_up]
            )
        else:
            self.extra_delta_time_up = cpuArray(extra_delta_time_up)

        # Set parent's extra_delta_time to down
        self.extra_delta_time = self.extra_delta_time_down

        # Create separate layer lists
        self.layer_list_down = self.layer_list
        self.layer_list_up = []

        for i in range(self.n_infinite_phasescreens):
            layer = Layer(
                self.pixel_layer_size[i],
                self.pixel_layer_size[i],
                self.pixel_pitch,
                heights[i],
                precision=self.precision,
                target_device_idx=self.target_device_idx
            )
            self.layer_list_up.append(layer)

        # Update outputs
        self.outputs['layer_list_down'] = self.layer_list_down
        self.outputs['layer_list_up'] = self.layer_list_up

        # Path travelled by the up list [pixels], for diagnostics (float64 as last_position)
        self.last_position_up = np.zeros(self.n_infinite_phasescreens, dtype=np.float64)

    @classmethod
    def output_names(cls):
        result = super().output_names()
        result.update({'layer_list_down': OutputDesc(list, 'List of atmospheric phase screen layers for downward propagation'),
                'layer_list_up': OutputDesc(list, 'List of atmospheric phase screen layers for upward propagation')})
        return result

    _AX_EPS = 1e-4

    def _init_consistent_state(self, n):
        from collections import deque
        self._path = np.zeros(n)                     # integrated wind path [pixels]
        self._s0 = None                              # path offset of the base at t0
        self._m_base = np.zeros((n, 2), dtype=int)   # lines added by the base per axis
        self._sign = np.zeros((n, 2), dtype=int)     # direction of motion per axis
        self._queues = [[deque(), deque()] for _ in range(n)]
        self._view_scrn = [[None, None] for _ in range(n)]           # persistent screen per list
        self._view_m = np.zeros((n, 2, 2), dtype=int)                # its lines per axis
        self._wind_direction0 = None                 # [deg] fixed at the first trigger
        self._s_base_prev = None                     # path of the earliest view at the last step

    @staticmethod
    def _axis_components(wind_direction_deg):
        # same convention as AtmoInfiniteEvolution: array axis 1 moves with cos(dir)
        # (add_line(1, ...)), array axis 0 with sin(dir) (add_line(0, ...))
        d = np.radians(wind_direction_deg)
        return np.sin(d), np.cos(d)

    def _counts(self, a):
        """Lines to add (from the t0 window) so that the window starts at floor(a)."""
        return int(np.floor(a)) if a >= 0 else int(np.ceil(-a))

    def _event_keys(self, comp, m_from, m_to, positive):
        # path length s at which the j-th line of this axis is crossed
        c = abs(comp)
        js = np.arange(m_from + 1, m_to + 1)
        return (js if positive else js - 1) / c

    def _events(self, comps, a_from_counts, a_to_counts, signs):
        ev = []
        for k in (1, 0):            # axis 1 first on ties, as in the original code
            if abs(comps[k]) < self._AX_EPS:
                continue
            keys = self._event_keys(comps[k], a_from_counts[k], a_to_counts[k], signs[k] > 0)
            ev += [(key, 0 if k == 1 else 1, k, j) for key, j in
                   zip(keys, range(a_from_counts[k] + 1, a_to_counts[k] + 1))]
        ev.sort()
        return [(k, j) for _, _, k, j in ev]

    def _random_vector(self, ii, k, idx):
        ps = self.infinite_phasescreens[ii]
        q = self._queues[ii][k]
        while len(q) <= idx:
            q.append(ps.rng.standard_normal(size=ps.stencil_size))
        return q[idx]

    def _add(self, ii, k, vec, after):
        ps = self.infinite_phasescreens[ii]
        if k == 1:
            ps.random_data_row = vec
        else:
            ps.random_data_col = vec
        ps.add_line(k, after)       # flush=True: the vector is consumed

    def _view(self, ps, frac):
        n = ps.requested_mx_size
        W = ps.full_scrn
        f0, f1 = frac
        return ((1 - f0) * (1 - f1) * W[0:n, 0:n] + f0 * (1 - f1) * W[1:n + 1, 0:n]
                + (1 - f0) * f1 * W[0:n, 1:n + 1] + f0 * f1 * W[1:n + 1, 1:n + 1])

    def _check_constant_wind_direction(self, wind_direction):
        """Store the wind direction at the first trigger; raise if it changes later..
        """
        if self._wind_direction0 is None:
            self._wind_direction0 = wind_direction.copy()
            return
        diff = (wind_direction - self._wind_direction0 + 180.0) % 360.0 - 180.0   # 0 == 360
        changed = np.abs(diff) > 1e-6
        if np.any(changed):
            ii = int(np.argmax(changed))
            raise ValueError(
                f'{type(self).__name__}: wind_direction must be constant, but layer {ii} '
                f'changed from {self._wind_direction0[ii]} to {wind_direction[ii]} deg. '
                'layer_list_down and layer_list_up are views of the same frozen-flow screen '
                'at different times, which is exact only for a constant direction. '
                'The wind speed may change (see the class docstring).')

    def _check_base_not_backwards(self, s_base, lists):
        """Raise if the earliest view moves backwards along the wind path.
        """
        if self._s_base_prev is not None:
            back = s_base < self._s_base_prev - 1e-9
            if np.any(back):
                ii = int(np.argmax(back))
                ext_min = min(float(np.asarray(ext)[ii]) for _, ext in lists)
                raise ValueError(
                    f'{type(self).__name__}: the earliest view of layer {ii} would move '
                    f'backwards along the wind path (from {self._s_base_prev[ii]:.3f} to '
                    f'{s_base[ii]:.3f} pixels). With min(extra_delta_time_down, '
                    f'extra_delta_time_up) = {ext_min} s, a change of the wind speed moves it '
                    'by delta_v * min(extra_delta_time). Use a constant wind speed, or make the '
                    'smaller extra_delta_time of each layer 0 (subtract it from both: this '
                    'shifts both lists in time by the same amount, which matters only if '
                    'their absolute time must match other objects of the simulation).')
        self._s_base_prev = s_base.copy()

    def trigger_code(self):
        """Update all layer lists as time-shifted views of the same screens."""
        wind_speed = cpuArray(self.local_inputs['wind_speed'].value).astype(float)
        wind_direction = cpuArray(self.local_inputs['wind_direction'].value).astype(float)
        n = self.n_infinite_phasescreens
        if not hasattr(self, '_path'):
            self._init_consistent_state(n)
        self._check_constant_wind_direction(wind_direction)

        lists = [(self.layer_list_down, np.asarray(self.extra_delta_time_down, dtype=float)),
                 (self.layer_list_up, np.asarray(self.extra_delta_time_up, dtype=float))]

        delta_position = wind_speed * np.asarray(self.delta_time, dtype=float) / self.pixel_pitch
        self._path += delta_position

        self.last_position[:] = self.last_position + delta_position
        self.last_position_up[:] = self.last_position_up + delta_position
        s_lists = np.array([self._path + wind_speed * ext / self.pixel_pitch for _, ext in lists])
        s_base = s_lists.min(axis=0)
        self._check_base_not_backwards(s_base, lists)
        if self._s0 is None:
            self._s0 = s_base.copy()

        for ii, ps in enumerate(self.infinite_phasescreens):
            comps = self._axis_components(wind_direction[ii])
            signs = [1 if comps[k] >= 0 else -1 for k in (0, 1)]
            for k in (0, 1):
                if signs[k] != self._sign[ii, k]:      # first trigger only (direction is constant)
                    self._queues[ii][k].clear()
                    self._sign[ii, k] = signs[k]

            def counts_at(s):
                a = [(s - self._s0[ii]) * comps[k] if abs(comps[k]) >= self._AX_EPS else 0.0
                     for k in (0, 1)]
                return [self._counts(a[k]) for k in (0, 1)], a

            # 1) advance the persistent base state (earliest view)
            m_new, _ = counts_at(s_base[ii])
            m_old = list(self._m_base[ii])
            for k, _j in self._events(comps, m_old, [max(m_new[q], m_old[q]) for q in (0, 1)], signs):
                self._add(ii, k, self._queues[ii][k].popleft() if self._queues[ii][k]
                          else ps.rng.standard_normal(size=ps.stencil_size), 1 if signs[k] > 0 else 0)
                self._m_base[ii, k] += 1

            # 2) every list: advance its own screen (lines from the shared queue)
            base_scrn = ps.full_scrn
            m_base = list(self._m_base[ii])
            for l, ((layer_list, _), s_l) in enumerate(zip(lists, s_lists[:, ii])):
                m_l, a = counts_at(s_l)
                m_to = [max(m_l[q], m_base[q]) for q in (0, 1)]
                m_from = list(self._view_m[ii, l])
                if (self._view_scrn[ii][l] is None
                        or any(m_from[q] < m_base[q] or m_to[q] < m_from[q] for q in (0, 1))):
                    self._view_scrn[ii][l] = base_scrn     # re-sync from the base
                    m_from = m_base
                ps.full_scrn = self._view_scrn[ii][l]
                for k, j in self._events(comps, m_from, m_to, signs):
                    # random vector of line j (1-based) of axis k, base at line m_base[k]
                    self._add(ii, k, self._random_vector(ii, k, j - 1 - m_base[k]),
                              1 if signs[k] > 0 else 0)
                self._view_scrn[ii][l] = ps.full_scrn
                self._view_m[ii, l] = m_to
                frac = [a[k] - np.floor(a[k]) for k in (0, 1)]
                layer_phase = self._view(ps, frac)
                ps.full_scrn = base_scrn           # restore the base state
                ps.random_data_row = None
                ps.random_data_col = None

                layer = layer_list[ii]
                layer.field[:] = self.xp.stack((layer_phase, layer_phase))
                layer.phaseInNm *= self.scale_coeff * self.xp.sqrt(self.Cn2[ii])
                layer.A = 1
                layer.generation_time = self.current_time

        self.outputs['layer_list_down'] = self.layer_list_down
        self.outputs['layer_list_up'] = self.layer_list_up
        self.last_t = self.current_time
