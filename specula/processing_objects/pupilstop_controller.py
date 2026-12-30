from specula import cpuArray, np
from specula.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from specula.base_value import BaseValue
from specula.connections import InputValue
from specula.data_objects.layer import Layer
from specula.data_objects.pupilstop import Pupilstop
from specula.lib.extrapolation_2d import EFInterpolator


class PupilstopController(BaseProcessingObj):
    """
    Processing object that updates a Pupilstop object over time.

    With no input connected the object triggers at each iteration, so that the
    generation_time of the output layer is refreshed regularly. With inputs connected
    it triggers when at least one of them is refreshed.

    Optional BaseValue inputs can drive geometry updates:
      - in_rotation_deg: scalar rotation angle [deg]
      - in_shift_xy_px: 2-element shift [x, y] in pixels, with the same convention as
        shiftXYinPixel of Layer and Pupilstop
      - in_magnification: scalar magnification factor (>0)

    The geometry is always applied to the amplitude mask: once in the constructor, with
    the rotation, shift and magnification of the pupilstop, and then at every trigger
    if there are inputs connected. The output layer itself has no rotation, shift or
    magnification, otherwise the propagation would apply them a second time.
    A mask point p, from the centre, goes to magnification * (R p + shift).

    Each quantity must have one source only: an error is raised if an input is connected
    and the pupilstop already has its own value for the same quantity.
    """

    def __init__(self,
                 pupilstop: Pupilstop,
                 threshold_mask: bool = True,
                 mask_threshold: float = 0.5,
                 target_device_idx: int = None,
                 precision: int = None):
        """
        Parameters
        ----------
        
        pupilstop: Pupilstop
            The Pupilstop object to be controlled and updated.
        threshold_mask: bool, optional
            If True, the updated mask will be thresholded to binary values based on mask_threshold 
            (default: True).
        mask_threshold: float [1], optional
            Threshold value for binarizing the mask if threshold_mask is True (default: 0.5).
        target_device_idx : int [1], optional
            Target device index for computation (CPU/GPU). Default is None
            (uses global setting).
        precision : int [1], optional
            Precision for computation (0 for double, 1 for single). Default is None
            (uses global setting).  
        """
        super().__init__(target_device_idx=target_device_idx, precision=precision)

        # Original mask (on this object's device: the input pupilstop is never changed)
        # and output mask, both without geometry. The phase is zero for a pupilstop.
        self._in_layer = self._layer_from_mask(pupilstop)
        self._out_layer = self._layer_from_mask(pupilstop)
        self.outputs['out_layer'] = self._out_layer

        # Current geometry
        self.rot_in_deg = float(pupilstop.rotInDeg)
        self.shift_xy_in_pixel = cpuArray(pupilstop.shiftXYinPixel).astype(float)
        self.magnification = float(pupilstop.magnification)

        # Inputs that cannot be connected, because the pupilstop has its own value
        self._set_by_pupilstop = {
            'in_rotation_deg': self.rot_in_deg != 0,
            'in_shift_xy_px': bool(np.any(self.shift_xy_in_pixel != 0)),
            'in_magnification': self.magnification != 1,
        }

        self.inputs['in_rotation_deg'] = InputValue(type=BaseValue, optional=True)
        self.inputs['in_shift_xy_px'] = InputValue(type=BaseValue, optional=True)
        self.inputs['in_magnification'] = InputValue(type=BaseValue, optional=True)

        self.update_mask = False
        self.threshold_mask = threshold_mask
        self.mask_threshold = mask_threshold

        # Without geometry the output keeps the original mask, not thresholded
        self._ef_interpolator = None
        if any(self._set_by_pupilstop.values()):
            self._apply_geometry()

    def _layer_from_mask(self, pupilstop):
        """Layer at the ground with the mask of the pupilstop, without its geometry"""
        layer = Layer(
            dimx=pupilstop.size[1],
            dimy=pupilstop.size[0],
            pixel_pitch=pupilstop.pixel_pitch,
            height=0,
            target_device_idx=self.target_device_idx,
            precision=self.precision,
        )
        layer.A[:] = self.to_xp(pupilstop.A)
        return layer

    @classmethod
    def input_names(cls):
        return {
            'in_rotation_deg': InputDesc(BaseValue, 'Scalar rotation angle [deg] (optional)'),
            'in_shift_xy_px': InputDesc(BaseValue, '[x, y] shift in pixels (optional)'),
            'in_magnification': InputDesc(BaseValue, 'Scalar magnification factor (>0) (optional)'),
        }

    @classmethod
    def output_names(cls):
        return {
            'out_layer': OutputDesc(Layer, 'Updated pupilstop layer'),
        }


    def setup(self):
        super().setup()
        # Do not silently replace a value of the pupilstop with an input
        for input_name, set_by_pupilstop in self._set_by_pupilstop.items():
            if self.local_inputs[input_name] is not None and set_by_pupilstop:
                raise ValueError(f'{input_name} is connected, but the pupilstop already has its own'
                                 f' value for it: set only one of the two')

        self.update_mask = any(self.local_inputs[name] is not None for name in self._set_by_pupilstop)

    def _interpolator_shift(self):
        """
        Shift to give to EFInterpolator to move the mask by shift_xy_in_pixel.

        A point p of the mask must go to M (R p + shift), as in the propagation of a
        Layer. EFInterpolator gives M R (p - d), where d is the shift of the sampling
        grid as (row, column): so d = -R^-1 shift, with the axes in the order (y, x).
        """
        rot = np.radians(self.rot_in_deg)
        shift_x, shift_y = self.shift_xy_in_pixel
        d_x = -(np.cos(rot) * shift_x + np.sin(rot) * shift_y)
        d_y = -(-np.sin(rot) * shift_x + np.cos(rot) * shift_y)
        return float(d_y), float(d_x)

    def prepare_trigger(self, t):
        super().prepare_trigger(t)
        in_rot = self.local_inputs['in_rotation_deg']
        if in_rot is not None and in_rot.value is not None:
            arr = cpuArray(in_rot.value).ravel()
            if arr.size != 1:
                raise ValueError(f"in_rotation_deg must be scalar, got size={arr.size}")
            self.rot_in_deg = float(arr[0])

        in_shift = self.local_inputs['in_shift_xy_px']
        if in_shift is not None and in_shift.value is not None:
            arr = cpuArray(in_shift.value).ravel()
            if arr.size != 2:
                raise ValueError(f"in_shift_xy_px must contain exactly 2 values [x, y],"
                                 f" got size={arr.size}")
            self.shift_xy_in_pixel = arr.astype(float)

        in_mag = self.local_inputs['in_magnification']
        if in_mag is not None and in_mag.value is not None:
            arr = cpuArray(in_mag.value).ravel()
            if arr.size != 1:
                raise ValueError(f"in_magnification must be scalar, got size={arr.size}")
            value = float(arr[0])
            if value <= 0:
                raise ValueError(f"in_magnification must be > 0, got {value}")
            self.magnification = value


    def trigger_code(self):
        if self.update_mask:
            self._apply_geometry()

    def _apply_geometry(self):
        """Write in the output layer the original mask with the current geometry"""
        if self._ef_interpolator is None:
            self._ef_interpolator = EFInterpolator(
                in_ef=self._in_layer,
                out_shape=self._in_layer.size,
                mask_threshold=self.mask_threshold,
                force_extrapolation=True,
                use_out_ef_cache=False,
                target_device_idx=self.target_device_idx,
                precision=self.precision,
            )
        row_shift, col_shift = self._interpolator_shift()
        self._ef_interpolator.update_parameters(
            xShiftPhInPixel=row_shift,
            yShiftPhInPixel=col_shift,
            rotAnglePhInDeg=self.rot_in_deg,
            magnification=self.magnification,
        )
        self._ef_interpolator.interpolate()
        mask = self._ef_interpolator.interpolated_ef().A

        if self.threshold_mask:
            mask = mask >= self.mask_threshold

        self._out_layer.A[:] = mask

    def post_trigger(self):
        super().post_trigger()
        self._out_layer.generation_time = self.current_time
