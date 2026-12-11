from typing import Optional, List

from scipy.interpolate import RectBivariateSpline

from specula import cpuArray, ASEC2RAD, np
from specula.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from specula.data_objects.simul_params import SimulParams
from specula.base_value import BaseValue
from specula.connections import InputValue

class ExtendedSource(BaseProcessingObj):
    """
    Extended source processing object. Computes extended sources (list of 3D points)
    for pyramid wavefront sensing.

    The output "coeff" is constant, unless source_type is set to 'FROM_PSF',
    in which case it can be updated by providing a new PSF through the 'psf' input.

    Args:
        simul_params (SimulParams): Simulation parameters.
        wavelengthInNm (float): Wavelength in nanometers.
        source_type (str): Type of source ('POINT_SOURCE', 'TOPHAT', 'GAUSS', 'FROM_PSF').
        sampling_lambda_over_d (float): Sampling factor in units of λ/D.
                                        Larger values mean less points.
        size_obj (Optional[float]): Size of the object in arcseconds. Required for 'TOPHAT'
                                    and 'GAUSS' sources.
        sampling_type (str): Sampling type ('CARTESIAN', 'POLAR', 'RINGS').
        layer_height (Optional[List[float]]): Heights of layers in meters.
                                              Used for 3D sources (sodium beacon).
        intensity_profile (Optional[List[float]]): Intensity profile for each layer.
                                                   Used for 3D sources (sodium beacon).
        focus_height (Optional[float]): Height of the focus in meters. Used for 3D sources
                                        (sodium beacon).
        tt_profile (Optional[np.ndarray]): Tip/tilt profile for each layer.
                                           Used for 3D sources (sodium beacon).
        n_rings (Optional[int]): Number of rings for 'RINGS' sampling. Default is 0.
        flux_threshold (float): Threshold for flux. Points with flux below this value
                                are discarded.
        initial_psf (Optional[np.ndarray]): PSF array for 'FROM_PSF' source type to be
                                            used for initialization.
        pixel_scale_psf (Optional[float]): Pixel scale of the PSF in arcseconds.
                                           Required for 'FROM_PSF' source type.
        crop_psf (bool): Whether to crop the PSF to relevant parts defined by initial_psf size.
                         Default is False.
        recenter_crop (bool): With crop_psf, centre the cut on the spot instead of on the array centre:
                              the window is cut around the spot centroid and the sampling grid is shifted by the
                              remaining fraction of a pixel, so the cut is symmetric about the spot for every spot
                              position. Default is False.
        target_device_idx (int): Index of the target device for computation.
                                 0 is first GPU, -1 is CPU.
        precision (int): Precision for computation (e.g., 32 or 64 bits).
                         1 is single precision, 0 is double precision.
    """
    def __init__(self,
                 simul_params: SimulParams,
                 wavelengthInNm: float,
                 source_type: str,                      # 'POINT_SOURCE', 'TOPHAT', 'GAUSS', 'FROM_PSF'
                 sampling_lambda_over_d: float = 1.0,   # Sampling factor in units of λ/D
                 size_obj: Optional[float] = None,      # size in arcsec
                 sampling_type: str = 'CARTESIAN',      # 'CARTESIAN', 'POLAR', 'RINGS'
                 layer_height: Optional[List[float]] = None,
                 intensity_profile: Optional[List[float]] = None,
                 focus_height: Optional[float] = None,
                 tt_profile: Optional[np.ndarray] = None,
                 n_rings: Optional[int] = None,
                 flux_threshold: float = 0.0,
                 initial_psf: Optional[np.ndarray] = None,
                 pixel_scale_psf: Optional[float] = None,
                 crop_psf: bool = False,
                 recenter_crop: bool = False,
                 target_device_idx: int = None,
                 precision: int = None):

        super().__init__(target_device_idx=target_device_idx, precision=precision)

        airmass = 1. / np.cos(np.radians(simul_params.zenithAngleInDeg), dtype=self.dtype)

        self.wavelengthInNm = wavelengthInNm
        self.sampling_lambda_over_d = sampling_lambda_over_d
        self.d_tel = simul_params.pixel_pupil * simul_params.pixel_pitch
        self.source_type = source_type
        self.size_obj = size_obj
        self.sampling_type = sampling_type
        if layer_height is not None:
            layer_height = [h * airmass for h in layer_height]
        self.layer_height = layer_height or []
        self.intensity_profile = intensity_profile or []
        if focus_height is not None:
            focus_height = focus_height * airmass
        else:
            focus_height = np.inf
        self.focus_height = focus_height
        self.tt_profile = tt_profile
        self.n_rings = n_rings or 0
        self.flux_threshold = flux_threshold

        self.psf = BaseValue(target_device_idx=self.target_device_idx, precision=precision)
        if initial_psf is not None:
            self.psf.value = self.to_xp(initial_psf, dtype=self.dtype)
        else:
            self.psf.value = self.xp.zeros((3, 3), dtype=self.dtype)
            self.psf.value[1, 1] = 1.0  # Default initial PSF is a delta function
        self.pixel_scale_psf = pixel_scale_psf
        self.crop_psf = crop_psf
        self.recenter_crop = recenter_crop
        self._crop_shift = (0, 0)           # (y, x) integer pixel shift of the crop window
        self._grid_offset = (0.0, 0.0)      # (y, x) sub-pixel shift of the sampling grid [pixels]
        self._clip_warned = False           # the crop window reached the array edge (warned once)

        # Validate parameters
        self._validate_parameters()

        # Output arrays
        self.npoints = 0
        self.coeff_tiltx = None
        self.coeff_tilty = None
        self.coeff_focus = None
        self.coeff_flux = None
        self.xx_arcsec = None
        self.yy_arcsec = None

        # Add input for PSF updates
        self.inputs['psf'] = InputValue(type=BaseValue, optional=True)

        # Outputs
        self.outputs['coeff'] = BaseValue(target_device_idx=self.target_device_idx)

        # Compute coefficients
        self.compute()

    def _validate_parameters(self):
        """Validate input parameters"""
        if self.source_type not in ['POINT_SOURCE', 'TOPHAT', 'GAUSS', 'FROM_PSF']:
            raise ValueError(f"Invalid source_type: {self.source_type}")

        if self.sampling_type not in ['CARTESIAN', 'POLAR', 'RINGS']:
            raise ValueError(f"Invalid sampling_type: {self.sampling_type}")

        if self.source_type in ['TOPHAT', 'GAUSS'] and self.size_obj is None:
            raise ValueError(f"{self.source_type} requires size_obj parameter")

        if self.source_type == 'FROM_PSF':
            if self.pixel_scale_psf is None:
                raise ValueError("FROM_PSF requires pixel_scale_psf parameter")

        if self.recenter_crop and not (self.source_type == 'FROM_PSF' and self.crop_psf):
            self.logger.warning("recenter_crop has no effect: it needs source_type 'FROM_PSF' and crop_psf True")

    def _is_3d(self) -> bool:
        """Check if this is a 3D extended source"""
        if len(self.layer_height) == 1:
            return self.layer_height[0] != self.focus_height
        return len(self.layer_height) > 1

    def compute(self):
        """Main computation method"""
        if self._is_3d():
            result = self._compute_3d()
        else:
            result = self._compute_2d()

        # Store results
        self.xx_arcsec = result['xx_arcsec'].astype(self.dtype)
        self.yy_arcsec = result['yy_arcsec'].astype(self.dtype)
        self.coeff_tiltx = self.to_xp(result['coeff_tiltx'], dtype=self.dtype)
        self.coeff_tilty = self.to_xp(result['coeff_tilty'], dtype=self.dtype)
        self.coeff_focus = self.to_xp(result['coeff_focus'], dtype=self.dtype)
        self.coeff_flux = self.to_xp(result['coeff_flux'], dtype=self.dtype)
        self.npoints = len(self.coeff_tiltx)

        # Recentred crop: put the points back to their position in the full PSF
        if self.source_type == 'FROM_PSF' and self._crop_shift != (0, 0):
            dy = self._crop_shift[0] * self.pixel_scale_psf
            dx = self._crop_shift[1] * self.pixel_scale_psf
            self.xx_arcsec = (self.xx_arcsec + dx).astype(self.dtype)
            self.yy_arcsec = (self.yy_arcsec + dy).astype(self.dtype)
            self.coeff_tiltx = self.coeff_tiltx + self._angle_to_tip(dx)
            self.coeff_tilty = self.coeff_tilty + self._angle_to_tip(dy)

        # Apply flux threshold if needed
        if self.flux_threshold > 0:
            self._apply_flux_threshold()

        # Update outputs
        self.outputs['coeff'].value = self.xp.column_stack([
                                                    self.coeff_tiltx,
                                                    self.coeff_tilty,
                                                    self.coeff_focus,
                                                    self.coeff_flux
                                                ])

    def _compute_2d(self) -> dict:
        """Compute 2D extended source"""
        # Object sampling in arcsec
        sec2rad = 4.848e-6
        obj_sampling = self.sampling_lambda_over_d * \
            (self.wavelengthInNm/1e9) / self.d_tel / sec2rad

        if self.source_type == 'POINT_SOURCE':
            return self._compute_point_source()
        elif self.source_type == 'TOPHAT':
            return self._compute_tophat(obj_sampling)
        elif self.source_type == 'GAUSS':
            return self._compute_gauss(obj_sampling)
        elif self.source_type == 'FROM_PSF':
            return self._compute_from_psf(obj_sampling)
        else:
            raise ValueError(f"Unknown source type: {self.source_type}")

    def _compute_point_source(self) -> dict:
        """Compute point source"""
        return {
            'xx_arcsec': np.array([0.0]),
            'yy_arcsec': np.array([0.0]),
            'coeff_tiltx': np.array([0.0]),
            'coeff_tilty': np.array([0.0]),
            'coeff_focus': np.array([0.0]),
            'coeff_flux': np.array([1.0])
        }

    def _compute_tophat(self, obj_sampling: float) -> dict:
        """Compute TOPHAT extended source"""
        if self.size_obj is None:
            raise ValueError("TOPHAT source requires size_obj parameter")

        if self.sampling_type == 'CARTESIAN':
            return self._compute_tophat_cartesian(obj_sampling)
        elif self.sampling_type == 'POLAR':
            return self._compute_tophat_polar(obj_sampling)
        elif self.sampling_type == 'RINGS':
            return self._compute_tophat_rings(obj_sampling)
        else:
            raise ValueError(f"Unknown sampling type: {self.sampling_type}")

    def _compute_tophat_cartesian(self, obj_sampling: float) -> dict:
        """Compute TOPHAT with Cartesian sampling"""
        n_point_diam = int(np.round(self.size_obj / obj_sampling / 2)) * 2
        half_size = self.size_obj / 2.0

        # Create coordinate grid
        coords = np.linspace(-half_size, half_size, n_point_diam)
        xx, yy = np.meshgrid(coords, coords)
        xx = xx.flatten()
        yy = yy.flatten()

        # Keep only points inside circle
        rr = np.sqrt(xx**2 + yy**2)
        valid_mask = rr <= half_size

        xx_arcsec = xx[valid_mask]
        yy_arcsec = yy[valid_mask]
        n_points = len(xx_arcsec)

        # Convert to tip/tilt coefficients
        coeff_tiltx = self._angle_to_tip(xx_arcsec)
        coeff_tilty = self._angle_to_tip(yy_arcsec)
        coeff_focus = np.zeros(n_points)
        coeff_flux = np.ones(n_points) / n_points

        return {
            'xx_arcsec': xx_arcsec,
            'yy_arcsec': yy_arcsec,
            'coeff_tiltx': coeff_tiltx,
            'coeff_tilty': coeff_tilty,
            'coeff_focus': coeff_focus,
            'coeff_flux': coeff_flux
        }

    def _compute_tophat_polar(self, obj_sampling: float) -> dict:
        """Compute TOPHAT with polar sampling"""
        if self.size_obj is None:
            raise ValueError("TOPHAT source requires size_obj parameter")

        # Number of radial points along radius of extended object
        n_radial_points = int(np.round(self.size_obj / obj_sampling / 2))
        rr_arcsec = np.linspace(0, self.size_obj/2, n_radial_points)

        # Central Point
        xx_arcsec = [0.0]
        yy_arcsec = [0.0]

        # Points in concentric rings
        for jj in range(1, n_radial_points):
            perim = 2 * np.pi * rr_arcsec[jj]
            n_ring_points = int(np.round(perim / obj_sampling))

            if n_ring_points > 0:
                # Create angles for this ring, excluding redundant point
                theta_ring = np.linspace(0, 2*np.pi, n_ring_points + 1)[:-1]

                # Convert to cartesian coordinates
                xx_ring = rr_arcsec[jj] * np.cos(theta_ring)
                yy_ring = rr_arcsec[jj] * np.sin(theta_ring)

                # Add to total arrays
                xx_arcsec.extend(xx_ring)
                yy_arcsec.extend(yy_ring)

        # Convert to numpy arrays
        xx_arcsec = np.array(xx_arcsec)
        yy_arcsec = np.array(yy_arcsec)
        n_points = len(xx_arcsec)

        # Convert to tip/tilt coefficients
        coeff_tiltx = self._angle_to_tip(xx_arcsec)
        coeff_tilty = self._angle_to_tip(yy_arcsec)
        coeff_focus = np.zeros(n_points)
        coeff_flux = np.ones(n_points) / n_points

        return {
            'xx_arcsec': xx_arcsec,
            'yy_arcsec': yy_arcsec,
            'coeff_tiltx': coeff_tiltx,
            'coeff_tilty': coeff_tilty,
            'coeff_focus': coeff_focus,
            'coeff_flux': coeff_flux
        }

    def _compute_tophat_rings(self, obj_sampling: float) -> dict:
        """Compute TOPHAT with rings sampling"""
        if self.size_obj is None:
            raise ValueError("TOPHAT source requires size_obj parameter")

        # Number of rings
        if self.n_rings > 0:
            n_rings = self.n_rings
        else:
            # Default: based on diffraction-limited resolution
            n_rings = int(
                np.round(self.size_obj/2 / (5 * (self.wavelengthInNm/1e9) / self.d_tel / 4.848e-6))
            )

        # Ring geometry
        size_ring = (self.size_obj/2) / n_rings
        radius_rings = size_ring/2 + np.arange(n_rings) * size_ring

        # Number of points per ring (based on circumference)
        np_rings = np.ceil(2 * np.pi * radius_rings / obj_sampling).astype(int)

        # Initialize arrays
        if n_rings > 1:
            xx_arcsec = [0.0]  # Central point
            yy_arcsec = [0.0]
        else:
            xx_arcsec = []
            yy_arcsec = []

        # Generate points for each ring
        for j in range(n_rings):
            if np_rings[j] > 0:
                # Angles for this ring
                angles = 2 * np.pi / np_rings[j] * np.arange(np_rings[j])

                # Convert to cartesian coordinates
                xx_ring = radius_rings[j] * np.cos(angles)
                yy_ring = radius_rings[j] * np.sin(angles)

                # Add to arrays
                xx_arcsec.extend(xx_ring)
                yy_arcsec.extend(yy_ring)

        # Convert to numpy arrays
        xx_arcsec = np.array(xx_arcsec)
        yy_arcsec = np.array(yy_arcsec)
        n_points = len(xx_arcsec)

        # Convert to tip/tilt coefficients
        coeff_tiltx = self._angle_to_tip(xx_arcsec)
        coeff_tilty = self._angle_to_tip(yy_arcsec)
        coeff_focus = np.zeros(n_points)
        coeff_flux = np.ones(n_points) / n_points  # Equal flux per point

        return {
            'xx_arcsec': xx_arcsec,
            'yy_arcsec': yy_arcsec,
            'coeff_tiltx': coeff_tiltx,
            'coeff_tilty': coeff_tilty,
            'coeff_focus': coeff_focus,
            'coeff_flux': coeff_flux
        }

    def _compute_gauss(self, obj_sampling: float) -> dict:
        """Compute Gaussian extended source"""
        if self.size_obj is None:
            raise ValueError("GAUSS source requires size_obj parameter (FWHM)")

        if self.sampling_type == 'CARTESIAN':
            return self._compute_gauss_cartesian(obj_sampling)
        elif self.sampling_type == 'RINGS':
            return self._compute_gauss_rings(obj_sampling)
        else:
            raise ValueError(f"GAUSS sampling type {self.sampling_type} not implemented")

    def _compute_gauss_cartesian(self, obj_sampling: float) -> dict:
        """Compute Gaussian with Cartesian sampling"""
        # Convert FWHM to sigma
        sigma_arcsec = self.size_obj / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        # Compute up to 3 sigma
        max_extent = 3.0 * sigma_arcsec
        max_pix = max_extent / obj_sampling

        # Create grid
        dim_tab = int(np.round(2.0 * max_pix / 2)) * 2
        coords = (np.arange(dim_tab) - dim_tab/2 + 0.5) * obj_sampling
        xx, yy = np.meshgrid(coords, coords)

        # Compute Gaussian
        gaussian = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_arcsec**2))

        # Select points that contribute significantly
        valid_mask = gaussian >= 0.1 * np.max(gaussian)

        xx_arcsec = xx[valid_mask]
        yy_arcsec = yy[valid_mask]
        flux_weights = gaussian[valid_mask]
        flux_weights /= np.sum(flux_weights)  # Normalize

        coeff_tiltx = self._angle_to_tip(xx_arcsec)
        coeff_tilty = self._angle_to_tip(yy_arcsec)
        coeff_focus = np.zeros(len(xx_arcsec))

        return {
            'xx_arcsec': xx_arcsec,
            'yy_arcsec': yy_arcsec,
            'coeff_tiltx': coeff_tiltx,
            'coeff_tilty': coeff_tilty,
            'coeff_focus': coeff_focus,
            'coeff_flux': flux_weights
        }

    def _compute_gauss_rings(self, obj_sampling: float) -> dict:
        """Compute Gaussian with rings sampling"""
        if self.size_obj is None:
            raise ValueError("GAUSS source requires size_obj parameter (FWHM)")

        # Convert FWHM to sigma
        sigma_arcsec = self.size_obj / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        # Compute up to 3 sigma
        max_extent = 3.0 * sigma_arcsec

        # Number of rings
        if self.n_rings > 0:
            n_rings = self.n_rings
        else:
            # Default: based on diffraction-limited resolution
            n_rings = int(
                np.round(max_extent / (5 * (self.wavelengthInNm/1e9) / self.d_tel / 4.848e-6))
            )

        # Ring geometry
        size_ring = max_extent / n_rings
        radius_rings = size_ring/2 + np.arange(n_rings) * size_ring

        # Gaussian intensity profile at each ring radius
        gauss_prof = np.exp(-radius_rings**2 / (2 * sigma_arcsec**2))

        # Number of points per ring (based on circumference)
        np_rings = np.ceil(2 * np.pi * radius_rings / obj_sampling).astype(int)

        # Initialize arrays
        xx_arcsec = [0.0]  # Central point
        yy_arcsec = [0.0]
        flux_percent = [1.0]  # Central point has exp(0) = 1

        # Generate points for each ring
        for j in range(n_rings):
            if np_rings[j] > 0:
                # Angles for this ring
                angles = 2 * np.pi / np_rings[j] * np.arange(np_rings[j])

                # Convert to cartesian coordinates
                xx_ring = radius_rings[j] * np.cos(angles)
                yy_ring = radius_rings[j] * np.sin(angles)

                # Add to arrays
                xx_arcsec.extend(xx_ring)
                yy_arcsec.extend(yy_ring)

                # All points in this ring have the same Gaussian intensity
                flux_percent.extend([gauss_prof[j]] * np_rings[j])

        # Convert to numpy arrays
        xx_arcsec = np.array(xx_arcsec)
        yy_arcsec = np.array(yy_arcsec)
        flux_percent = np.array(flux_percent)

        # Normalize flux
        flux_percent = flux_percent / np.sum(flux_percent)

        # Convert to tip/tilt coefficients
        coeff_tiltx = self._angle_to_tip(xx_arcsec)
        coeff_tilty = self._angle_to_tip(yy_arcsec)
        coeff_focus = np.zeros(len(xx_arcsec))

        return {
            'xx_arcsec': xx_arcsec,
            'yy_arcsec': yy_arcsec,
            'coeff_tiltx': coeff_tiltx,
            'coeff_tilty': coeff_tilty,
            'coeff_focus': coeff_focus,
            'coeff_flux': flux_percent
        }

    def _compute_from_psf(self, obj_sampling: float) -> dict:
        """Compute extended source from PSF"""

        psf = self.psf.value
        s_psf = psf.shape
        s_psf_arcsec = np.array(s_psf) * self.pixel_scale_psf

        extobj_maxpix = int(np.round(s_psf_arcsec[0] / obj_sampling))
        extobj_maxarcsec = extobj_maxpix * obj_sampling

        if self.sampling_type == 'CARTESIAN':
            # Make odd if even for proper centering
            if extobj_maxpix % 2 == 0:
                extobj_maxpix += 1

            # Create coordinate grids
            half_size = extobj_maxarcsec / 2
            coords = np.linspace(-half_size, half_size, extobj_maxpix)
            xx, yy = np.meshgrid(coords, coords)

            # Flatten for interpolation
            xx_arcsec = xx.flatten()
            yy_arcsec = yy.flatten()

            # Convert to PSF pixel coordinates for interpolation
            # Sub-pixel recentring (recenter_crop): grid centred on the spot
            xx_arcsec = xx_arcsec + self._grid_offset[1] * self.pixel_scale_psf
            yy_arcsec = yy_arcsec + self._grid_offset[0] * self.pixel_scale_psf

            xx_psf = xx_arcsec / self.pixel_scale_psf + s_psf[0]/2
            yy_psf = yy_arcsec / self.pixel_scale_psf + s_psf[0]/2

            # Interpolate PSF values
            # Create interpolation function
            x_psf = np.arange(s_psf[1])
            y_psf = np.arange(s_psf[0])
            interp_func = RectBivariateSpline(y_psf, x_psf, cpuArray(psf), kx=1, ky=1)

            # Interpolate at desired points (with boundary check), all points in one call
            if self.recenter_crop:
                # Points chosen on the unshifted grid, symmetric about the centre s/2 and 0.5 px inside the
                # array, so that the grid shifted by the sub-pixel offset (<= 0.5 px) stays inside. The bounds check
                # on the shifted grid only matters when the window could not follow the spot (offset > 0.5 px).
                bx = s_psf[1] / 2 - 1.5
                by = s_psf[0] / 2 - 1.5
                valid = (np.abs(xx_psf - self._grid_offset[1] - s_psf[1] / 2) <= bx + 1e-9) & \
                        (np.abs(yy_psf - self._grid_offset[0] - s_psf[0] / 2) <= by + 1e-9) & \
                        (xx_psf >= 0) & (xx_psf <= s_psf[1] - 1) & (yy_psf >= 0) & (yy_psf <= s_psf[0] - 1)
            else:
                valid = (xx_psf >= 0) & (xx_psf < s_psf[1] - 1) & (yy_psf >= 0) & (yy_psf < s_psf[0] - 1)
            flux_percent = interp_func.ev(yy_psf[valid], xx_psf[valid])
            xx_arcsec = xx_arcsec[valid]
            yy_arcsec = yy_arcsec[valid]

        elif self.sampling_type == 'POLAR':
            # Polar sampling similar to IDL version
            r_pol = np.arange(int(np.round((extobj_maxpix + 1) / 2)))
            na_pol = r_pol * 6
            na_pol[0] = 1  # Central point

            # Handle sampling distance step if specified
            sampl_dist_step = getattr(self, 'sampl_dist_step', 1)
            if sampl_dist_step > 1:
                idx_rings = np.where(r_pol % sampl_dist_step == 0)[0]
            else:
                idx_rings = np.arange(len(r_pol))

            # Ring by ring: na_pol[ia] points at angles 360 / na_pol[ia] * ja, radius ia * s / (2 n - 1)
            na_sel = na_pol[idx_rings]
            ring = np.repeat(idx_rings, na_sel)
            ja = np.concatenate([np.arange(n) for n in na_sel])
            angles_deg = 360.0 / np.repeat(na_sel, na_sel) * ja
            radii = ring * s_psf[0] / (2 * len(na_pol) - 1)

            # Convert polar to rectangular coordinates
            angles_rad = np.deg2rad(angles_deg)

            # Sub-pixel recentring (recenter_crop): rings centred on the spot
            xx_interpol = radii * np.cos(angles_rad) + self._grid_offset[1]
            yy_interpol = radii * np.sin(angles_rad) + self._grid_offset[0]

            # Convert to arcsec
            xx_arcsec = xx_interpol * self.pixel_scale_psf
            yy_arcsec = yy_interpol * self.pixel_scale_psf

            # Adjust for PSF indexing
            xx_interpol += s_psf[0] / 2
            yy_interpol += s_psf[0] / 2

            # Interpolate PSF values, clamping out-of-bounds to nearest edge
            x_psf = np.arange(s_psf[1])
            y_psf = np.arange(s_psf[0])
            interp_func = RectBivariateSpline(y_psf, x_psf, cpuArray(psf), kx=1, ky=1)

            x_clipped = np.clip(xx_interpol, 0, s_psf[1] - 1)
            y_clipped = np.clip(yy_interpol, 0, s_psf[0] - 1)

            flux_percent = interp_func.ev(y_clipped, x_clipped)

        else:
            raise ValueError(f"FROM_PSF sampling type {self.sampling_type} not implemented")

        # Normalize flux
        flux_percent = flux_percent / np.sum(flux_percent)

        # Convert to tip/tilt coefficients
        coeff_tiltx = self._angle_to_tip(xx_arcsec)
        coeff_tilty = self._angle_to_tip(yy_arcsec)
        coeff_focus = np.zeros(len(xx_arcsec))

        return {
            'xx_arcsec': xx_arcsec,
            'yy_arcsec': yy_arcsec,
            'coeff_tiltx': coeff_tiltx,
            'coeff_tilty': coeff_tilty,
            'coeff_focus': coeff_focus,
            'coeff_flux': flux_percent
        }

    def _compute_3d(self) -> dict:
        """Compute 3D extended source"""
        if not self.layer_height or not self.intensity_profile:
            raise ValueError("3D source requires layer_height and intensity_profile")

        n_layers = len(self.layer_height)
        if len(self.intensity_profile) != n_layers:
            raise ValueError("layer_height and intensity_profile must have same length")

        # Initialize arrays
        xx_arcsec_all = []
        yy_arcsec_all = []
        coeff_tiltx_all = []
        coeff_tilty_all = []
        coeff_focus_all = []
        coeff_flux_all = []

        # The 2D pattern does not depend on the layer: compute it once
        layer_result = {k: np.asarray(v, dtype=float) for k, v in self._compute_2d().items()}

        # Process each layer
        for i in range(n_layers):
            # Compute focus coefficient for this layer
            focus_coeff = self._compute_focus_coefficient(self.layer_height[i])

            # Add tip/tilt offset if specified
            tt_offset = self.tt_profile[i] if self.tt_profile is not None else [0.0, 0.0]

            # Accumulate results
            xx_arcsec_all.append(layer_result['xx_arcsec'] + tt_offset[0])
            yy_arcsec_all.append(layer_result['yy_arcsec'] + tt_offset[1])
            coeff_tiltx_all.append(layer_result['coeff_tiltx'] + self._angle_to_tip(tt_offset[0]))
            coeff_tilty_all.append(layer_result['coeff_tilty'] + self._angle_to_tip(tt_offset[1]))
            coeff_focus_all.append(np.full(len(layer_result['coeff_focus']), focus_coeff))
            coeff_flux_all.append(layer_result['coeff_flux'] * self.intensity_profile[i])

        return {
            'xx_arcsec': np.concatenate(xx_arcsec_all),
            'yy_arcsec': np.concatenate(yy_arcsec_all),
            'coeff_tiltx': np.concatenate(coeff_tiltx_all),
            'coeff_tilty': np.concatenate(coeff_tilty_all),
            'coeff_focus': np.concatenate(coeff_focus_all),
            'coeff_flux': np.concatenate(coeff_flux_all)
        }

    def _angle_to_tip(self, angle_arcsec: float | np.ndarray) -> float | np.ndarray:
        """Convert angle in arcsec to tip/tilt coefficient in rad RMS @ wavelength"""
        # From IDL: angle2tip function
        angle_rad = angle_arcsec * ASEC2RAD
        opd = angle_rad * self.d_tel
        phase_difference = opd * 2.0 * np.pi / (self.wavelengthInNm * 1e-9)
        tip_coefficient = phase_difference / 4.0
        return tip_coefficient

    def _compute_focus_coefficient(self, layer_height: float) -> float:
        """Compute focus coefficient for a layer at given height"""

        delta_height = layer_height - self.focus_height
        focal_ratio = layer_height / self.d_tel

        # From IDL formula
        focus_coeff = delta_height / (2.0 * np.sqrt(3.0) * 8.0 * focal_ratio**2)
        focus_coeff *= (2.0 * np.pi) / (self.wavelengthInNm * 1e-9)

        return focus_coeff

    def _apply_flux_threshold(self):
        """Apply flux threshold to remove low-intensity points"""
        mean_flux = np.mean(self.coeff_flux)
        threshold = mean_flux * self.flux_threshold
        valid_mask = self.coeff_flux > threshold

        self.xx_arcsec = self.xx_arcsec[valid_mask]
        self.yy_arcsec = self.yy_arcsec[valid_mask]
        self.coeff_tiltx = self.coeff_tiltx[valid_mask]
        self.coeff_tilty = self.coeff_tilty[valid_mask]
        self.coeff_focus = self.coeff_focus[valid_mask]
        self.coeff_flux = self.coeff_flux[valid_mask]

        self.npoints = len(self.coeff_flux)

    @classmethod
    def input_names(cls):
        return {'psf': InputDesc(BaseValue, 'PSF data for extended source modeling from PSF (optional)')}

    @classmethod
    def output_names(cls):
        return {'coeff': OutputDesc(BaseValue, 'Extended source coefficients as a column-stacked array')}

    def trigger(self):
        """Update PSF if new data is available and recompute if needed"""
        if self.source_type == 'FROM_PSF':
            psf = self.local_inputs.get('psf')
            # no 'psf' input connected (e.g. calibration with inputs: {}): static source from initial_psf
            if psf is not None and np.sum(self.xp.abs(psf.value)) > 0:
                if self.crop_psf:
                    npsf_input = psf.value.shape[0]
                    npsf_target = self.psf.value.shape[0]

                    if npsf_input == npsf_target:
                        psf_temp = psf.value
                    elif npsf_target < npsf_input:
                        # Crop PSF (center region, or around the spot with recenter_crop)
                        delta = (npsf_input - npsf_target) // 2
                        if self.recenter_crop:
                            # The window starting at delta + k has its centre at k + h pixels from the input
                            # centre, h = -0.5 for an odd npsf_input - npsf_target, 0 otherwise
                            h = delta - (npsf_input - npsf_target) / 2
                            k_max = npsf_input - npsf_target - delta     # window inside the input array
                            cy, cx = self._spot_centroid(psf.value)
                            ky_free, kx_free = int(np.round(cy - h)), int(np.round(cx - h))
                            ky = int(np.clip(ky_free, -delta, k_max))
                            kx = int(np.clip(kx_free, -delta, k_max))
                            if not self._clip_warned and (ky, kx) != (ky_free, kx_free):
                                # the window stops at the array edge: the cut is no longer symmetric
                                self.logger.warning(
                                    f'recenter_crop: spot centroid ({cy:.1f}, {cx:.1f}) px is further from the centre '
                                    f'than the crop window can move ({-delta}..{k_max} px): the cut is not symmetric '
                                    f'about the spot (warned once)')
                                self._clip_warned = True
                            self._crop_shift = (ky + h, kx + h)              # window centre - input centre [px]
                            self._grid_offset = (cy - ky - h, cx - kx - h)   # spot - window centre [px]
                        else:
                            ky, kx = 0, 0
                            self._crop_shift = (0, 0)
                        psf_temp = psf.value[delta + ky:delta + ky + npsf_target,
                                             delta + kx:delta + kx + npsf_target]
                    else:
                        # Pad PSF with zeros
                        psf_temp = self.xp.zeros((npsf_target, npsf_target), dtype=self.dtype)
                        delta = (npsf_target - npsf_input) // 2
                        psf_temp[delta:delta+npsf_input, delta:delta+npsf_input] = psf.value
                else:
                    psf_temp = psf.value

                self.psf.set_value(psf_temp)
                self.compute()  # Recompute all coefficients with new PSF
                self.outputs['coeff'].generation_time = self.current_time

    def _spot_centroid(self, psf):
        """Spot centroid [pixels] relative to the array centre (pixel n/2)."""
        p = self.xp.asarray(psf, dtype=self.xp.float64)
        n = p.shape[0]
        idx = self.xp.arange(n, dtype=self.xp.float64)
        tot = p.sum()
        return (float(p.sum(axis=1) @ idx / tot) - n / 2,
                float(p.sum(axis=0) @ idx / tot) - n / 2)

    def plot_source(self):
        """Plot the extended source distribution"""
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(12, 4))

            # Spatial distribution
            plt.subplot(131)
            scatter = plt.scatter(self.xx_arcsec, self.yy_arcsec, 
                                c=self.coeff_flux, s=50, cmap='viridis')
            plt.colorbar(scatter, label='Flux')
            plt.xlabel('X [arcsec]')
            plt.ylabel('Y [arcsec]')
            plt.title(f'{self.source_type} - {self.sampling_type}\n{self.npoints} points')
            plt.axis('equal')

            # Tip coefficients
            plt.subplot(132)
            plt.scatter(self.coeff_tiltx, self.coeff_tilty, 
                    c=self.coeff_flux, s=50, cmap='viridis')
            plt.xlabel('Tip coefficient [rad]')
            plt.ylabel('Tilt coefficient [rad]')
            plt.title('Tip/Tilt coefficients')

            # Focus distribution
            plt.subplot(133)
            plt.hist(self.coeff_focus, bins=20, alpha=0.7)
            plt.xlabel('Focus coefficient [rad]')
            plt.ylabel('Count')
            plt.title('Focus distribution')

            plt.tight_layout()
            plt.show()

        except ImportError:
            self.logger.error("Matplotlib not available for plotting")
