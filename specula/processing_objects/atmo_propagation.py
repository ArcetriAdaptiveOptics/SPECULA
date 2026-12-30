from specula.lib.make_xy import make_xy
from specula.lib.utils import local_mean_rebin
from specula.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from specula.lib.interp2d import Interp2D
from specula.lib.geometric_propagation import GeometricPropagation, footprint
from specula.data_objects.electric_field import ElectricField
from specula.connections import InputList
from specula.data_objects.layer import Layer
from specula.lib.air_refraction import MatharAirRefraction
from specula import cpuArray, xp_fft
from specula.data_objects.simul_params import SimulParams

import numpy as np

degree2rad = np.pi / 180.

class AtmoPropagation(BaseProcessingObj):
    """
    Atmospheric propagation processing object.
    This processing object simulates the propagation of light through atmospheric turbulence
    layers. It can perform both geometric and physical (Fresnel) propagation, depending on the
    configuration.

    Physical propagation (doFresnel=True) is computed on the padded grid of padding_factor x pixel_pupil pixels.
    The atmospheric layers act on the whole padded grid (not only on the pupil footprint), and downwards the field
    starts as a wave filling the whole padded grid. With the field on the full grid, the FFT propagation is periodic:
    a phase screen that is not periodic over the padded grid has a jump at the grid edge, which diffracts.
    """
    # On GPU, the geometric propagation with one field per source computes all the
    # sources in a single kernel (see specula.lib.geometric_propagation)
    fused_kernel = True

    def __init__(self,
                 simul_params: SimulParams,
                 source_dict: dict,
                 doFresnel: bool=False,
                 wavelengthInNm: float=500.0,
                 telescope_altitude_m: float=None,
                 enable_chromatic_effect: bool=False,
                 chromatic_reference_wavelengthInNm: float=None,
                 pupil_position=None,
                 mergeLayersContrib: bool=True,
                 upwards: bool=False,
                 padding_factor: int=1,
                 beam_center=None,
                 power_loss_warning_threshold: float=0.01,
                 target_device_idx=None,
                 precision=None):
        """
        Notes
        -----
        - By default, all atmospheric phase screens are referenced to a wavelength of 500 nm.
        - Layer heights are always defined at zenith and projected according to the simulation
          zenith angle (coming from simul_params).

        Parameters
        ----------
        simul_params : SimulParams
            Simulation parameters object containing global settings.
        source_dict : dict
            Dictionary of source objects (e.g., stars, LGS) to be propagated.
        doFresnel : bool
            If True, physical Fresnel propagation is performed. Default is False
            (geometric propagation). The lowest layer is the pupil plane: there is no
            propagation between it and the ground, so a layer at 0 m (e.g. the pupilstop)
            is normally expected.
        wavelengthInNm : float [nm], optional
            Wavelength in nanometers for Fresnel propagation. Required if doFresnel is True.
            Default is 500.0 nm.
        telescope_altitude_m : float [m], optional
            Telescope altitude above sea level in meters used by chromatic
            anisoplanatism calculations (default: None).
        enable_chromatic_effect : bool
            If True, compute and apply chromatic anisoplanatism shifts for atmospheric layers
            (default: False).
            From Devaney et al. "Chromatic Anisoplanatism in Adaptive Optics" SPIE, 2024 
        chromatic_reference_wavelengthInNm : float [nm], optional
            Reference wavelength in nanometers used for chromatic
            anisoplanatism calculations, typically the WFS wavelength.
            Required when ``enable_chromatic_effect`` is True.
        pupil_position : array-like [m], optional
            Position of the pupil in pixels. Default is None (centered).
        mergeLayersContrib : bool
            If True, contributions from all layers are merged into a single output per source.
            Default is True.
        upwards : bool
            If True, propagation is performed upwards (from ground to source). Default is False
            (downwards).
        padding_factor : int [1], optional
            Factor for zero padding in Fresnel propagation to avoid numerical issues with FFTs.
        beam_center : float [1], optional
            Center of Gaussian uplink beam in pixel. Used for Fraunhofer propagation.
        power_loss_warning_threshold : float [1], optional
            Only used when doFresnel=True. Long propagation steps  used above the angular spectrum limit
            N * pixel_pitch**2 / wavelength) compute the field only on the padded grid: light that
            diffracts outside is lost. If the fraction of power lost in one step exceeds
            this threshold, a warning is logged. Default is 1%. Set to None to disable the check.
        target_device_idx : int [1], optional
            Target device index for computation (CPU/GPU). Default is None (uses global setting).
        precision : int [1], optional
            Precision for computation (0 for double, 1 for single). Default is None
            (uses global setting).
        """
        super().__init__(target_device_idx=target_device_idx, precision=precision)

        self.simul_params = simul_params

        self.pixel_pupil = self.simul_params.pixel_pupil
        self.pixel_pitch = self.simul_params.pixel_pitch

        if not (len(source_dict) > 0):
            raise ValueError('No sources have been set')

        if not (self.pixel_pupil > 0):
            raise ValueError('Pixel pupil must be >0')

        if doFresnel and wavelengthInNm is None:
            raise ValueError('get_atmo_propagation: wavelengthInNm is required when doFresnel key'
                             ' is set to correctly simulate physical propagation.')
        if padding_factor < 1:
            raise ValueError('get_atmo_propagation: padding_factor must be greater than 1.')
        self.padding_factor = padding_factor
        if power_loss_warning_threshold is not None and not 0 <= power_loss_warning_threshold < 1:
            raise ValueError('power_loss_warning_threshold must be in [0, 1) or None.')
        self.power_loss_warning_threshold = power_loss_warning_threshold
        self._power_loss_warned = set()
        self.mergeLayersContrib = mergeLayersContrib
        self.prop_sign = -1 if upwards else 1
        self.beam_center = self.xp.array(beam_center if beam_center is not None else [0,0])
        self.wavelengthInNm = wavelengthInNm
        self.source_dict = source_dict
        if pupil_position is not None:
            self.pupil_position = np.array(pupil_position, dtype=self.dtype)
            if self.pupil_position.size != 2:
                raise ValueError('Pupil position must be an array with 2 elements')
        else:
            self.pupil_position = None

        self.telescope_altitude_m = telescope_altitude_m
        self.enable_chromatic_effect = enable_chromatic_effect
        self.chromatic_reference_wavelengthInNm = chromatic_reference_wavelengthInNm
        self._air_refraction_model = None
        self._block_size = {}

        self.ef_temp = ElectricField(
                    self.pixel_pupil,
                    self.pixel_pupil,
                    self.pixel_pitch,
                    target_device_idx=self.target_device_idx,
                    precision=self.precision,
                )

        self.doFresnel = doFresnel
        self.geometric_propagation = None     # see setup_geometric_propagation()
        if self.doFresnel:
            self.ef_size_padded = self.pixel_pupil * padding_factor
            self.propagators = None
            self.ef_fresnel = self.xp.zeros([self.ef_size_padded, self.ef_size_padded], dtype=self.complex_dtype)
            self.ft_ef1 = self.xp.zeros([self.ef_size_padded, self.ef_size_padded], dtype=self.complex_dtype)

        if self.enable_chromatic_effect:
            if self.chromatic_reference_wavelengthInNm is None:
                raise ValueError('chromatic_reference_wavelengthInNm is required when'
                                 ' enable_chromatic_effect is True.')
            if self.telescope_altitude_m is None:
                raise ValueError('telescope_altitude_m is required when'
                                 ' enable_chromatic_effect is True.')
            self._air_refraction_model = MatharAirRefraction()

        if self.mergeLayersContrib:
            for name, source in self.source_dict.items():
                ef = ElectricField(
                    self.pixel_pupil,
                    self.pixel_pupil,
                    self.pixel_pitch,
                    target_device_idx=self.target_device_idx,
                    precision=self.precision,
                )
                ef.S0 = source.phot_density()
                self.outputs['out_'+name+'_ef'] = ef

        # atmo_layer_list is optional because it can be empty during calibration of
        # an AO system while the common_layer_list is not optional because at least a
        # pupilstop is needed
        self.inputs['atmo_layer_list'] = InputList(type=Layer,optional=True)
        self.inputs['common_layer_list'] = InputList(type=Layer)

        self.airmass = 1. / np.cos(np.radians(self.simul_params.zenithAngleInDeg), dtype=self.dtype)


    def fraunhofer_propagator(self, distanceInM):
        """
       Jason D. Schmidt, Numerical Simulation of Optical Wave Propagation with Examples in MATLAB
       Computes the propagators for the single-step Fresnel transform, evaluated as a direct
       (matrix) DFT onto an output grid with the same pixel pitch as the input grid.

       Both the input and the output quadratic phase factors are applied, so this is the full
       Fresnel integral (not only its Fraunhofer limit). It is accurate whenever
       distanceInM >= N * pixel_pitch**2 / wavelength (N = padded grid size).
       This is exactly the range where the angular spectrum method is no longer valid.

       Parameters
       ----------
       distanceInM : float [m]
           Propagation distance in meter.
       """
        k = 2 * np.pi / (self.wavelengthInNm * 1e-9)

        spatial_in_out = (self.xp.arange(-self.ef_size_padded // 2, self.ef_size_padded // 2) + 0.5) * self.pixel_pitch
        x_in_out, y_in_out = self.xp.meshgrid(spatial_in_out, spatial_in_out)

        # Fraunhofer propagator
        H_FR = (self.pixel_pitch ** 2 / (1j * self.wavelengthInNm * 1e-9 * distanceInM)) * self.xp.exp(
            1j * (k / (2 * distanceInM)) * (x_in_out ** 2 + y_in_out ** 2))

        # Chirp Z-transform for performing DFT
        row_idx = self.xp.arange(self.ef_size_padded) - (self.ef_size_padded // 2) + 0.5
        col_idx = self.xp.arange(self.ef_size_padded) - (self.ef_size_padded // 2) + 0.5
        H_FR_kernel = self.xp.exp(
            -1j * k / distanceInM * self.xp.outer(row_idx * self.pixel_pitch, col_idx * self.pixel_pitch))
        H_FR_in = self.xp.exp(1j * k / (2 * distanceInM) * (x_in_out ** 2 + y_in_out ** 2))

        return [H_FR, H_FR_in, H_FR_kernel], x_in_out, y_in_out

    def asm_propagator(self, distanceInM, d_in, d_out):
        """
        Jason D. Schmidt, Numerical Simulation of Optical Wave Propagation with Examples in MATLAB
        Computes the propagators used for the Angular Spectrum Propagation Method.
        Applies an automatic scaling if the input grid spacing d_in is not equal to the output grid spacing d_out.

        Parameters
        ----------
        distanceInM : float [m]
            Propagation distance in meter.
        d_in : float [m]
            Grid spacing in the source plane
        d_out : float [m]
            Grid spacing in the destination plane
        """
        k = 2 * np.pi / (self.wavelengthInNm * 1e-9)
        df = 1 / (self.ef_size_padded * d_in)

        # spatial coordinates: pixel centres, symmetric about the grid centre
        coord = self.xp.arange(-self.ef_size_padded // 2, self.ef_size_padded // 2) + 0.5
        x, y = self.xp.meshgrid(coord, coord)
        fcoord = self.xp.asarray(np.fft.ifftshift(np.fft.fftfreq(self.ef_size_padded) * self.ef_size_padded),
                                 dtype=self.dtype)
        fx, fy = self.xp.meshgrid(fcoord, fcoord)

        mag = 1
        if d_out != d_in:
            mag = d_out / d_in
            H_in = self.xp.exp(1j * k / 2 * (1 - mag) / distanceInM * ((x * d_in) ** 2 + (y * d_in) ** 2)) / mag
            H_out = self.xp.exp(1j * k / 2 * (mag - 1) / (mag * distanceInM) * ((x * d_out) ** 2 + (y * d_out) ** 2))
        else:
            H_in = None
            H_out = None

        H_ASM = self.xp.exp(-1j * np.pi ** 2 * 2 * distanceInM / mag / k * ((fx * df) ** 2 + (fy * df) ** 2))

        return [H_in, H_ASM, H_out]

    def _build_layer_heights(self):
        """Build a dict mapping each layer to its projected height.

        Atmospheric layers are scaled by airmass (their turbulence screens are
        in the atmosphere and are observed at a slant path). Common layers
        (pupil stops, DMs, ...) are physical optics whose conjugation altitude
        is set by the instrument and does not depend on the zenith angle.
        """
        self.layer_height = {}
        for layer in self.atmo_layer_list:
            self.layer_height[layer] = float(layer.height) * self.airmass
        for layer in self.common_layer_list:
            self.layer_height[layer] = float(layer.height)

    def _build_source_heights(self):
        """Build a dict mapping each source to its projected height.

        For finite-height sources (e.g. LGS), slant path length is
        height * airmass. For infinite sources (NGS), height remains infinite.
        """
        self.source_height = {}
        for source in self.source_dict.values():
            if np.isinf(source.height):
                self.source_height[source] = source.height
            else:
                self.source_height[source] = float(source.height) * self.airmass

    def calc_propagators(self, z):
        """Calculate propagators based on distance.

        The method is chosen by the sampling limit z_max_ASM = N * pixel_pitch**2 / wavelength (N = padded grid size):

        - z <= z_max_ASM: angular spectrum method (ASM), whose transfer function is adequately
          sampled in this range;
        - z >  z_max_ASM: single-step Fresnel transform (direct DFT),
          which is adequately sampled in this range. This includes the far field
          (z >= 2 D**2 / wavelength), where it reduces to Fraunhofer propagation.

        Note that in the second case light that diffracts outside the padded grid is lost
        (it is not wrapped around); increase padding_factor if the beam at the destination
        plane is larger than the padded grid.
        """
        far_field = False
        if z in (0, self.xp.inf):
            return None, far_field

        z_max_ASM = self.ef_size_padded * self.pixel_pitch ** 2 / (self.wavelengthInNm * 1e-9)
        if z <= z_max_ASM:
            propagator = self.asm_propagator(z, self.pixel_pitch, self.pixel_pitch)
        else:
            if self.xp.any(self.beam_center + self.pixel_pupil > self.ef_size_padded):
                raise ValueError(
                    "For Fresnel transform propagation the beam center is too far off-axis."
                    " Please increase zero padding.")
            propagator, _, _ = self.fraunhofer_propagator(z)
            far_field = True
            self.logger.info(
                f"Propagation over {z:.1f} m exceeds the angular spectrum limit ({z_max_ASM:.1f} m):"
                " single-step Fresnel transform is used. If the propagated beam is off-axis,"
                " please specify the beam center.")

        # Phases are computed in float64 (they can be large); only the result is stored
        # in the object precision, so that the per-step FFTs and products are not in double.
        propagator = [None if p is None else p.astype(self.complex_dtype) for p in propagator]

        return propagator, far_field

    def doFresnel_setup(self):
        layer_list = self.common_layer_list + self.atmo_layer_list
        height_layers = np.array([self.layer_height[layer] for layer in layer_list], dtype=self.dtype)

        source_height = self.source_height[self.source_dict[list(self.source_dict)[0]]]
        if np.isinf(source_height) and self.prop_sign == -1:
            raise ValueError('Fresnel upwards propagation to infinity not supported.')

        sorted_heights = np.sort(height_layers)
        if not np.allclose(height_layers, sorted_heights):
            raise ValueError('Layers must be sorted from lowest to highest')

        height_diffs = np.diff(height_layers, append=source_height)
        self.propagators, self.far_field_propagation = map(list,
                                                           zip(*[self.calc_propagators(diff) for diff in height_diffs]))
        self.propagation_distances = [float(d) for d in height_diffs]

        # adapt for downwards propagation
        if self.prop_sign == 1:
            self.propagators = self.propagators[::-1]
            self.far_field_propagation = self.far_field_propagation[::-1]
            self.propagation_distances = self.propagation_distances[::-1]

            # no propagation from the source downwards
            self.propagators.pop(0)
            self.propagators.append(None)
            self.far_field_propagation.pop(0)
            self.far_field_propagation.append(None)
            self.propagation_distances.pop(0)
            self.propagation_distances.append(0.0)

        log = self.logger.warning if self.prop_sign == 1 else self.logger.info
        if not self.atmo_layer_list:
            if self.fresnel_full_grid:
                self.logger.info('Fresnel propagation in the pupil window only: no atmospheric layers.')
            self.fresnel_full_grid = False
        for layer in self.common_layer_list:
            if self.layer_height[layer] != 0:
                # common layers act on the pupil window only: at altitude that would cut the field
                if self.fresnel_full_grid:
                    log(f'Fresnel propagation in the pupil window only: common layer at'
                        f' {self.layer_height[layer]:.0f} m (common layers act on the pupil window only).')
                self.fresnel_full_grid = False
        if self.prop_sign == 1:
            far_steps = [d for d, far in zip(self.propagation_distances, self.far_field_propagation) if far]
            if far_steps:
                if self.fresnel_full_grid:
                    z_max = self.ef_size_padded * self.pixel_pitch ** 2 / (self.wavelengthInNm * 1e-9)
                    log(f'Fresnel propagation in the pupil window only: the downwards step of {far_steps[0]:.0f} m'
                        f' exceeds the angular spectrum limit of the padded grid ({z_max:.0f} m);'
                        f' increase padding_factor.')
                self.fresnel_full_grid = False

        # index of the last propagation step: light lost there only limits the extent of the
        # output plane, light lost in earlier steps is also missing from all later planes
        steps = [i for i, p in enumerate(self.propagators) if p is not None]
        self._last_propagation_step = steps[-1] if steps else None

        # set wavelengthInNm field for all output EFs
        for source_name in self.source_dict.keys():
            self.outputs['out_'+source_name+'_ef'].wavelength_in_nm = self.wavelengthInNm

    @classmethod
    def input_names(cls):
        return {'atmo_layer_list': InputDesc(Layer, 'List of atmospheric turbulence layers (optional). Altitudes will be scaled by airmass.'),
                'common_layer_list': InputDesc(Layer, 'List of common layers shared across sources. Altitudes not scaled.')}

    @classmethod
    def output_names(cls):
        return {
            'out_{source_name}_ef': OutputDesc(
                ElectricField,
                'Output electric field for source channel [source_name]',
            ),
        }

    def prepare_trigger(self, t):
        super().prepare_trigger(t)

        layer_list = self.common_layer_list + self.atmo_layer_list

        for layer in layer_list:
            if self.magnification_list[layer] is not None and self.magnification_list[layer] != 1:
                # update layer phase filling the missing values to avoid artifacts during interpolation
                mask_valid = layer.A != 0
                local_mean = local_mean_rebin(
                    layer.phaseInNm,
                    mask_valid,
                    self.xp,
                    block_size=self._block_size[layer]
                )
                layer.phaseInNm[~mask_valid] = local_mean[~mask_valid]

    def propagation_layers(self):
        '''The layers in the order they are crossed'''
        layer_list = self.common_layer_list + self.atmo_layer_list
        if self.prop_sign == 1:  # reverse layers for downwards propagation
            layer_list = layer_list[::-1]
        return layer_list

    def can_accelerate(self):
        # The Fresnel propagation is not captured
        return not self.doFresnel

    def trigger_code(self):
        if self.geometric_propagation is not None:  # pragma: gpu
            self.geometric_propagation.run()
            return

        layer_list = self.propagation_layers()

        for source_name, source in self.source_dict.items():

            # reset field
            if self.doFresnel:
                s = (self.ef_size_padded - self.pixel_pupil) // 2
                s_shifted = [s, s]

                if self.prop_sign == 1 and self.fresnel_full_grid:
                    # downwards: the field of a distant source fills the whole grid
                    self.ef_fresnel[:] = 1 + 0j
                else:
                    # upwards: the field starts in the transmitter aperture (pupil window)
                    self.ef_fresnel[:] *= 0
                    self.ef_fresnel[s:s + self.pixel_pupil, s:s +  self.pixel_pupil] = 1 + 0j

            if self.mergeLayersContrib:
                output_ef = self.outputs['out_' + source_name + '_ef']
                output_ef.reset()
            else:
                output_ef_list = self.outputs['out_' + source_name + '_ef']

            for li, layer in enumerate(layer_list):
                if not self.mergeLayersContrib:
                    output_ef = output_ef_list[li]
                    output_ef.reset()

                full_grid_layer = self.doFresnel and self.fresnel_full_grid and id(layer) in self._atmo_layer_ids

                interpolator = self.interpolators[source][layer]
                if full_grid_layer:
                    # atmospheric layer on the whole padded grid
                    self._interpolate_padded(source, layer)
                elif interpolator is None:
                    topleft = [(layer.size[0] - self.pixel_pupil) // 2, \
                               (layer.size[1] - self.pixel_pupil) // 2]
                    x2 = topleft[0] + output_ef.size[0]
                    y2 = topleft[1] + output_ef.size[1]
                    self.ef_temp.A[:] = layer.A[topleft[0]: x2, topleft[1]: y2]
                    self.ef_temp.phaseInNm[:] = layer.phaseInNm[topleft[0]: x2, topleft[1]: y2]
                else:
                    interpolator.interpolate(layer.A, out=self.ef_temp.A)
                    interpolator.interpolate(layer.phaseInNm, out=self.ef_temp.phaseInNm)

                if self.doFresnel:
                    # Same phase sign in both directions (reciprocity): conjugating the field
                    # upwards would propagate it backwards, mirroring beam wander and scintillation
                    if full_grid_layer:
                        self.ef_fresnel[:] *= self.ef_temp_pad.ef_at_lambda(self.wavelengthInNm)
                    else:
                        # common layers (pupil stop, DMs) act on the pupil window only
                        self.ef_fresnel[s:s + self.pixel_pupil, s:s + self.pixel_pupil] *= self.ef_temp.ef_at_lambda(
                            self.wavelengthInNm)
                    if self.propagators[li] is not None:
                        if not self.far_field_propagation[li]:
                            angular_spectrum_propagation(self.ef_fresnel, self.propagators[li], self.ft_ef1, self.xp)
                        else:
                            check_loss = self.power_loss_warning_threshold is not None and (source_name, li) not in self._power_loss_warned
                            if check_loss:
                                power_in = float((self.ef_fresnel.real ** 2 + self.ef_fresnel.imag ** 2).sum())
                            fraunhofer_far_field_propagation(self.ef_fresnel, self.propagators[li], self.ft_ef1)
                            s_shifted = s + self.beam_center

                            if check_loss:
                                power_out = float((self.ef_fresnel.real ** 2 + self.ef_fresnel.imag ** 2).sum())
                                self._check_power_loss(source_name, li, layer, power_in, power_out)

                else:
                    output_ef.A *= self.ef_temp.A
                    # The geometric phase does not depend on the propagation direction
                    # (reciprocity): the same phase map is accumulated upwards and downwards
                    output_ef.phaseInNm += self.ef_temp.phaseInNm

            if self.doFresnel:
                output_ef.phaseInNm[:] = (self.xp.angle(
                    self.ef_fresnel[s_shifted[0]:s_shifted[0] + self.pixel_pupil, s_shifted[1]:s_shifted[1] + self.pixel_pupil]) * self.wavelengthInNm / (
                                                  2 * self.xp.pi))
                output_ef.A[:] = (abs(self.ef_fresnel[s_shifted[0]:s_shifted[0] + self.pixel_pupil, s_shifted[1]:s_shifted[1] + self.pixel_pupil]))


    def _interpolate_padded(self, source, layer):
        interpolator = self.interpolators_fresnel[source][layer]
        if interpolator is None:
            n = self.ef_size_padded
            x1 = (layer.size[0] - n) // 2
            y1 = (layer.size[1] - n) // 2
            self.ef_temp_pad.A[:] = layer.A[x1:x1 + n, y1:y1 + n]
            self.ef_temp_pad.phaseInNm[:] = layer.phaseInNm[x1:x1 + n, y1:y1 + n]
        else:
            interpolator.interpolate(layer.A, out=self.ef_temp_pad.A)
            interpolator.interpolate(layer.phaseInNm, out=self.ef_temp_pad.phaseInNm)

    def _check_power_loss(self, source_name, step_idx, layer, power_in, power_out):
        """Warn (once per source and step) if a Fresnel-transform step lost too much light.
        The single-step Fresnel transform conserves power on an unbounded output plane, so
        any deficit on the padded grid is light that diffracted outside it.
        """
        if not power_in > 0:
            return
        loss = 1.0 - power_out / power_in
        if loss <= self.power_loss_warning_threshold:
            return
        self._power_loss_warned.add((source_name, step_idx))

        distance = self.propagation_distances[step_idx]
        grid_m = self.ef_size_padded * self.pixel_pitch
        where = (f"source '{source_name}': propagation over {distance:.1f} m from the"
                 f" layer at {self.layer_height[layer]:.1f} m")
        if step_idx == self._last_propagation_step:
            self.logger.warning(
                f"{where} (last step): {100 * loss:.1f}% of the light falls outside the padded"
                f" grid ({grid_m:.2f} m = padding_factor {self.padding_factor} x pupil). The field"
                f" on the grid is still correct, but the beam at the target plane is larger than"
                f" the grid and only its central part is represented. Increase padding_factor if"
                f" you need the whole beam.)")
        else:
            self.logger.warning(
                f"{where}: {100 * loss:.1f}% of the light falls outside the padded grid"
                f" ({grid_m:.2f} m = padding_factor {self.padding_factor} x pupil) and is lost:"
                f" it is missing from all subsequent planes, so the output field is not"
                f" accurate. Increase padding_factor.")

    def post_trigger(self):
        super().post_trigger()

        for source_name in self.source_dict.keys():
            out = self.outputs['out_'+source_name+'_ef']
            # A list of fields, one per atmo layer, if mergeLayersContrib is False
            for ef in (out if isinstance(out, list) else [out]):
                ef.generation_time = self.current_time

    @staticmethod
    def _pressure_nasa(h_asl):
        if h_asl < 11000.0:
            T_h = 288.08 - 0.00649 * h_asl
            return 1012.9 * (T_h / 288.08)**5.256
        elif h_asl < 25000.0:
            return 226.5 * np.exp(1.73 - 0.000157 * h_asl)
        else:
            T_h = 141.94 + 0.00299 * h_asl
            return 24.88 * (T_h / 216.6)**-11.388

    def compute_chromatic_shifts(self, source, atmo_layer_list):
        """
        Pre-compute the chromatic lateral displacement for each *atmospheric* layer.

        Uses the MatharAirRefraction (Ciddor+Mathar) model to calculate precise 
        refractivity across Visible and Mid-IR bands. Then applies the NASA standard 
        atmospheric pressure profile to compute the exact lateral shift using the 
        Devaney 2024 plane-parallel equations (Eq. 1 and Eq. 6).

        The result is stored in self.chromatic_shifts_m as a **dict keyed by
        Source and Layer objects**, containing the signed lateral displacement in metres.
        Common layers (pupil stop, DM, etc.) are not included and will
        implicitly receive a zero shift in the propagation code.

        This method must be called before the interpolators are built.

        Parameters
        ----------
        atmo_layer_list : list of Layer
            Atmospheric turbulence layers only (not common layers such as
            pupil stops or DMs).
        zenith_angle_deg : float [deg]
            Observation zenith angle in degrees.

        Notes
        -----
        If enable_chromatic_effect is False or the two wavelengths are identical,
        all shifts are zero.
        """

        if not self.enable_chromatic_effect:
            return
        if self._air_refraction_model is None:
            self._air_refraction_model = MatharAirRefraction()
        if source.wavelengthInNm == self.chromatic_reference_wavelengthInNm:
            return

        # 1. Compute delta refractivity using Standard Conditions (15 C, 101325 Pa, 0% RH)
        n_minus_1_ref = self._air_refraction_model.get_refractive_index(
            self.chromatic_reference_wavelengthInNm * 1e-9)
        n_minus_1_src = self._air_refraction_model.get_refractive_index(source.wavelengthInNm * 1e-9)
        delta_N = n_minus_1_ref - n_minus_1_src

        # 2. Parameters for Devaney 2024 Eq. 1
        zeta_rad = np.radians(self.simul_params.zenithAngleInDeg)
        sec_z = 1.0 / np.cos(zeta_rad)
        tan_z = np.tan(zeta_rad)

        g = 9.8 # m/s^2
        rho_s = 1.225 # kg/m^3

        # Pressure at telescope altitude (P0 in mbar)
        P_0_mbar = self._pressure_nasa(self.telescope_altitude_m)
        # Lateral separation of two rays at the telescope aperture (Devaney Eq 1)
        # Note: Convert mbar to Pascal (1 mbar = 100 Pa)
        delta_b0 = delta_N * sec_z * tan_z * ((P_0_mbar * 100.0) / (g * rho_s))

        for layer in atmo_layer_list:
            # Assuming layer.height is the distance above the telescope
            h_asl = self.telescope_altitude_m + float(layer.height)
            P_h_mbar = self._pressure_nasa(h_asl)

            # Lateral separation at altitude h (Devaney Eq 6)
            self.chromatic_shifts_m[source][layer] = delta_b0 * (1.0 - (P_h_mbar / P_0_mbar))

    def setup_interpolators(self):

        self.interpolators = {}
        self.interpolators_fresnel = {}     # atmospheric layers on the padded Fresnel grid
        self.chromatic_shifts_m = {}
        self._footprints = {source: {} for source in self.source_dict.values()}
        layer_list = self.common_layer_list + self.atmo_layer_list
        for source in self.source_dict.values():
            self.interpolators[source] = {}
            self.chromatic_shifts_m[source] = {}

            self.compute_chromatic_shifts(source, self.atmo_layer_list)

            if self.doFresnel:
                self.interpolators_fresnel[source] = {}

            for layer in layer_list:
                diff_height = self.source_height[source] - self.layer_height[layer]
                chromatic_shift_m = self.chromatic_shifts_m[source].get(layer, 0.0)
                if (self.layer_height[layer] == 0 or (np.isinf(source.height) and source.r == 0)) and \
                                chromatic_shift_m == 0.0 and \
                                not self.shiftXY_cond[layer] and \
                                self.pupil_position is None and \
                                layer.rotInDeg == 0 and \
                                self.magnification_list[layer] == 1:
                    self.interpolators[source][layer] = None

                elif diff_height > 0:
                    li = self.layer_interpolator(source, layer)
                    if li is None:
                        magnification = self.magnification_list[layer]
                        hint = ''
                        if magnification < 1:
                            hint = (f' The layer magnification is {magnification}: the footprint is 1/magnification'
                                    f' times larger, so the layer must be larger too. For a pupilstop, use'
                                    f' PupilstopController, which applies the magnification to the mask.')
                        raise ValueError(f'FATAL ERROR, the source [{source.polar_coordinates[0]},'
                                         f'{source.polar_coordinates[1]}] is not inside'
                                         f' the selected FoV for atmosphere layers generation.'
                                         f' Layer height: {layer.height} m, size: {layer.size}.{hint}')
                    else:
                        self.interpolators[source][layer] = li
                        if self._fused_propagation():  # pragma: gpu
                            self._footprints[source][layer] = footprint(li, layer, self.pixel_pupil)
                            li.xx = li.yy = None
                else:
                    raise ValueError('Invalid layer/source geometry')

                if self.doFresnel and id(layer) in self._atmo_layer_ids:
                    self.interpolators_fresnel[source][layer] = self._fresnel_interpolator(source, layer)

    def _fresnel_interpolator(self, source, layer):
        n = self.ef_size_padded
        log = self.logger.warning if self.prop_sign == 1 else self.logger.info
        if self.interpolators[source][layer] is None:
            if layer.size[0] < n or layer.size[1] < n:
                if self.fresnel_full_grid:
                    log(f'Fresnel propagation in the pupil window only: the layer at {layer.height} m'
                        f' ({layer.size[0]} x {layer.size[1]} px) is smaller than the padded grid ({n} px);'
                        f' increase the atmosphere fov or reduce padding_factor.')
                self.fresnel_full_grid = False
            return None
        li = self.layer_interpolator(source, layer, npix=n, warn=False)
        if li is None:
            if self.fresnel_full_grid:
                log(f'Fresnel propagation in the pupil window only: the padded grid ({n} px) does not fit in'
                    f' the layer at {layer.height} m ({layer.size[0]} x {layer.size[1]} px) for the source'
                    f' [{source.polar_coordinates[0]}, {source.polar_coordinates[1]}]; increase the atmosphere'
                    f' fov or reduce padding_factor.')
            self.fresnel_full_grid = False
        return li

    def layer_interpolator(self, source, layer, npix=None, warn=True):
        if npix is None:
            npix = self.pixel_pupil
        # Positions and sizes are (x, y); layer.size is (rows, columns), i.e. (y, x)
        n_rows, n_cols = layer.size
        pixel_layer = max(n_rows, n_cols)
        half_pixel_layer = np.array([(n_cols - 1) / 2., (n_rows - 1) / 2.])
        cos_sin_phi = np.array([np.cos(source.phi), np.sin(source.phi)])
        half_pixel_layer -= cpuArray(layer.shiftXYinPixel)

        lh = self.layer_height[layer]            # projected layer height
        sh = self.source_height[source]         # projected source height

        if self.pupil_position is not None and pixel_layer > self.pixel_pupil and np.isinf(source.height):
            # Off-axis NGS (infinite height): rays from infinity are parallel.
            # The lateral offset at layer height lh is simply θ * lh (plane-wave geometry).
            # pupil_position shifts the reference point on the layer for off-pupil-centre pointings
            # (e.g. field-conjugated DMs or off-axis sub-apertures).
            pixel_position_s = source.r * lh / layer.pixel_pitch
            pixel_position = pixel_position_s * cos_sin_phi + self.pupil_position / layer.pixel_pitch
        elif self.pupil_position is not None and pixel_layer > self.pixel_pupil and not np.isinf(source.height):
            # Finite-height source (LGS) with a non-centred pupil.
            # The ray goes from the source at projected height sh (sky_pixel_position)
            # to the pupil centre at pupil_pixel_position (on the ground plane).
            # At height lh, linear interpolation along the ray gives:
            #   position(lh) = sky_pos + (pupil_pos - sky_pos) * (1 - lh/sh)
            #                = (sky_pos - pupil_pos) * lh/sh + pupil_pos
            # This correctly handles the cone effect: for lh -> 0 the position
            # approaches the pupil centre; for lh -> sh it approaches the source.
            pixel_position_s = source.r * sh / layer.pixel_pitch
            sky_pixel_position = pixel_position_s * cos_sin_phi
            pupil_pixel_position = self.pupil_position / layer.pixel_pitch
            pixel_position = (sky_pixel_position - pupil_pixel_position) * lh / sh + pupil_pixel_position
        else:
            # Centred-pupil case (pupil_position is None) or layer not larger than pupil.
            # For an NGS the offset at height lh is θ * lh (plane-wave geometry).
            # For an LGS the same formula is a valid approximation when the pupil is
            # centred: the ray from (θ*sh, sh) to (0, 0) crosses height lh at θ * lh.
            pixel_position_s = source.r * lh / layer.pixel_pitch
            pixel_position = pixel_position_s * cos_sin_phi

        # Apply pre-computed chromatic lateral displacement.
        # Dispersion always occurs along the elevation axis (typically the Y-axis).
        # We assume the zenith-pointing direction maps to [0, 1] in pixel coordinates.
        chromatic_shift_px = self.chromatic_shifts_m[source].get(layer, 0.0) / layer.pixel_pitch
        if chromatic_shift_px != 0.0:
            elevation_vector = np.array([0.0, 1.0])
            pixel_position = pixel_position + chromatic_shift_px * elevation_vector

        if np.isinf(source.height):
            pixel_pupmeta = npix
        else:
            cone_coeff = abs(sh - abs(lh)) / sh
            pixel_pupmeta = npix * cone_coeff

        # The magnification is a scale error of the whole layer: a point at distance x from
        # the layer centre is found at x/M, so both footprint size and position are scaled
        # (shiftXYinPixel is already in layer pixels).
        if self.magnification_list[layer] != 1.0:
            pixel_pupmeta /= self.magnification_list[layer]
            pixel_position = pixel_position / self.magnification_list[layer]

        angle = -layer.rotInDeg % 360
        xx, yy = make_xy(npix, pixel_pupmeta/2., xp=self.xp)
        xx1 = xx + half_pixel_layer[0] + pixel_position[0]
        yy1 = yy + half_pixel_layer[1] + pixel_position[1]

        # Check that the source falls within the usable FoV of the layer.
        # Use pixel_pupmeta (effective footprint after cone/magnification) rather than
        # pixel_pupil so the check is correct for LGS (cone effect) and magnified layers.
        limit0 = (n_cols - pixel_pupmeta) / 2
        limit1 = (n_rows - pixel_pupmeta) / 2
        isInside = abs(pixel_position[0]) <= limit0 and abs(pixel_position[1]) <= limit1
        if not isInside:
            if not warn:
                return None
            self.logger.warning(f'Warning: Source at [r={source.r}, phi={source.phi}]'
                  f' is outside the FoV of the layer (layer size: {layer.size},'
                  f' pixel position: {pixel_position}). limits: [{-limit0}, {limit0}] x'
                  f'[{-limit1}, {limit1}]. No interpolation will be applied to this layer,'
                  f' which may lead to artifacts if the layer has significant shift or rotation.')  
            return None

        return Interp2D(layer.size, (npix, npix), xx=xx1, yy=yy1,
                        rotInDeg=angle, xp=self.xp, dtype=self.dtype)

    def setup(self):
        super().setup()

        self.atmo_layer_list = self.local_inputs['atmo_layer_list']
        self.common_layer_list = self.local_inputs['common_layer_list']

        if self.atmo_layer_list is None:
            self.atmo_layer_list = []

        if self.common_layer_list is None:
            self.common_layer_list = []

        self.nAtmoLayers = len(self.atmo_layer_list)

        if len(self.atmo_layer_list) + len(self.common_layer_list) < 1:
            raise ValueError('At least one layer must be set')

        if not self.mergeLayersContrib:
            for name, source in self.source_dict.items():
                self.outputs['out_'+name+'_ef'] = []
                for _ in range(self.nAtmoLayers):
                    ef = ElectricField(self.pixel_pupil,
                                       self.pixel_pupil,
                                       self.pixel_pitch,
                                       target_device_idx=self.target_device_idx,
                                       precision=self.precision)
                    ef.S0 = source.phot_density()
                    self.outputs['out_'+name+'_ef'].append(ef)

        self.shiftXY_cond = {layer: np.any(layer.shiftXYinPixel) for layer in self.atmo_layer_list + self.common_layer_list}
        self.magnification_list = {layer: layer.magnification for layer in self.atmo_layer_list + self.common_layer_list}
        for layer, magnification in self.magnification_list.items():
            if magnification <= 0:
                raise ValueError(f'Layer magnification must be > 0, got {magnification}'
                                 f' (layer height: {layer.height} m)')
        self._build_layer_heights()
        self._build_source_heights()

        self._block_size = {}
        for layer in self.atmo_layer_list + self.common_layer_list:
            # 5 if no divisor is found: the last blocks of local_mean_rebin() are smaller
            divisors = [div for div in [5, 4, 3, 2] if layer.size[0] % div == 0]
            self._block_size[layer] = divisors[0] if divisors else 5

        self._atmo_layer_ids = {id(layer) for layer in self.atmo_layer_list}
        self.fresnel_full_grid = self.doFresnel
        if self.doFresnel:
            self.ef_temp_pad = ElectricField(self.ef_size_padded, self.ef_size_padded, self.pixel_pitch,
                                             target_device_idx=self.target_device_idx,
                                             precision=self.precision)
        self.setup_interpolators()
        if self.doFresnel:
            self.doFresnel_setup()
        else:
            self.setup_geometric_propagation()

    def setup_geometric_propagation(self):
        '''
        On GPU, with one field per source (mergeLayersContrib), all the sources
        are computed by a single kernel, from the coordinates of the interpolators.
        The interpolators then release their coordinates, which take as much
        memory as the fields of all the sources on all the layers.
        '''
        if self._fused_propagation():  # pragma: gpu
            layer_list = self.propagation_layers()
            footprints = [[self._footprints[source].get(layer) or
                           footprint(self.interpolators[source][layer], layer, self.pixel_pupil)
                           for layer in layer_list]
                          for source in self.source_dict.values()]
            outputs = [self.outputs['out_' + name + '_ef'] for name in self.source_dict]
            self.geometric_propagation = GeometricPropagation(layer_list, outputs, footprints, self.dtype)
            for interpolators in self.interpolators.values():
                for interpolator in interpolators.values():
                    if interpolator is not None:
                        interpolator.xx = interpolator.yy = None
        # GeometricPropagation keeps its own copy of the coordinates
        self._footprints = None

    def _fused_propagation(self):
        return (self.fused_kernel and self.target_device_idx >= 0 and self.mergeLayersContrib
                and not self.doFresnel)

    def check_output_names(self):
        # With mergeLayersContrib=False each output is a list of fields, one per
        # atmospheric layer, created in setup() when the layers are known: the
        # static check does not apply.
        if self.mergeLayersContrib:
            super().check_output_names()


def fraunhofer_far_field_propagation(ef, propagator, buffer):
    buffer[:] = propagator[2] @ (ef * propagator[1]) @ propagator[2].T
    ef[:] = propagator[0] * buffer[:]


def angular_spectrum_propagation(ef, propagator, buffer, xp):
    if propagator[0] is not None:
        ef[:] *= propagator[0]
    buffer[:] = xp_fft(xp).fft2(xp_fft(xp).fftshift(ef, axes=(-2, -1)), axes=(-2, -1),
                            norm="ortho")
    ef[:] = xp_fft(xp).ifftshift(
        xp_fft(xp).ifft2(buffer * xp_fft(xp).fftshift(propagator[1], axes=(-2, -1)), norm="ortho",
                     axes=(-2, -1)), axes=(-2, -1))
    if propagator[2] is not None:
        ef[:] *= propagator[2]
