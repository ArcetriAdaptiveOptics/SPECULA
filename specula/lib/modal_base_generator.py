import numpy as np
import specula
from specula import xp_fft
from specula.lib.utils import make_orto_modes
from specula.lib.zernike_generator import ZernikeGenerator
from specula.log import get_specula_logger

def generate_phase_spectrum(f, r0, L0, xp=np, dtype=np.float32):
    """
    Generate the phase spectrum of the turbulence

    Parameters:
    -----------
    f : 2D array
        Frequency grid
    r0 : float
        Fried parameter
    L0 : float
        Outer scale
    xp : module, optional
        Array processing module (numpy or cupy)
    dtype : data type, optional
        Data type for arrays

    Returns:
    --------
    out : 2D array
        Phase spectrum
    """

    if xp == specula.cp:
        from cupyx.scipy.special import gamma
    else:
        from scipy.special import gamma

    cst = (gamma(11.0/6.0)**2/(2.0*np.pi**(11.0/3.0)))*(24.0*gamma(6.0/5.0)/5.0)**(5.0/6.0)
    out = cst * r0**(-5.0/3.0)*(f**2+(1.0/L0)**2)**(-11.0/6.0)
    return xp.asarray(out, dtype=dtype)

def generate_distance_grid(N, M=None, xp=np, dtype=np.float32):
    """
    Generate a 2D distance grid

    Parameters:
    -----------
    N : int
        Size of the grid
    M : int
        Size of the grid
    xp : module, optional
        Array processing module (numpy or cupy)
    dtype : data type, optional
        Data type for arrays

    Returns:
    --------
    R : 2D array
        Distance grid
    """

    if M is None:
        M = N

    # "wrap" style indices like FFT: 0..N/2, -(N/2-1)..-1
    kx = xp.abs(xp_fft(xp).fftfreq(N) * N).astype(dtype)  # (N,)
    ky = xp.abs(xp_fft(xp).fftfreq(M) * M).astype(dtype)  # (M,)

    KX, KY = xp.meshgrid(kx, ky, indexing='xy')
    R = xp.sqrt(KX*KX + KY*KY, dtype=dtype)

    return R

def compute_ifs_covmat(pupil_mask, diameter, influence_functions, r0, L0,
                       oversampling=2, xp=np, dtype=np.float32, log_level=None):
    """
    Compute the covariance matrix of the influence functions

    Parameters:
    -----------
    pupil_mask : 2D array
        Pupil mask
    diameter : float
        Telescope diameter in meters
    influence_functions : 2D array
        Influence functions (n_actuators, npupil)
    r0 : float
        Fried parameter in meters
    L0 : float
        Outer scale in meters
    oversampling : int
        Oversampling factor
    log_level : int, optional
        Logging level (e.g., logging.DEBUG, logging.INFO)
    xp : module, optional
        Array processing module (numpy or cupy)
    dtype : data type, optional
        Data type for arrays

    Returns:
    --------
    ifft_covariance : 2D array
        Covariance matrix (n_actuators, n_actuators), in rad^2 at the
        wavelength where r0 is defined (500 nm by convention). Multiply by
        (500 / (2 * pi))**2 to get nm^2, e.g. when it is combined with
        quantities in nm.
    """
    logger = get_specula_logger(__name__)
    if log_level is not None:
        logger.setLevel(log_level)
        
    logger.debug("Computing turbulence covariance matrix...")

    if oversampling < 2:
        raise ValueError("Oversampling factor must be at least 2"
                         " to avoid errors in FFT computations.")

    idx_mask = xp.where(pupil_mask.ravel())[0]
    npupil_mask = int(xp.sum(pupil_mask))
    n_actuators = influence_functions.shape[0]
    mask_shape = pupil_mask.shape
    mask_size = max(mask_shape)

    # -------------------------------------------------------------------
    # OPTIMIZATION: RFFT2 Grid Definition
    # -------------------------------------------------------------------
    M = oversampling * mask_size
    # rfft2 halves the last dimension: shape becomes (M, M // 2 + 1)
    rfft_shape = (M, M // 2 + 1)
    prod_ft_shape = rfft_shape[0] * rfft_shape[1]

    logger.debug("Step 1: Generating RFFT2 distance grid and phase spectrum...")

    # Generate Distance Grid strictly for the RFFT2 shape
    freq_x = xp.abs(xp_fft(xp).rfftfreq(M) * M).astype(dtype)
    freq_y = xp.abs(xp_fft(xp).fftfreq(M) * M).astype(dtype)
    FX, FY = xp.meshgrid(freq_x, freq_y, indexing='xy')
    sp_freq_rfft = xp.sqrt(FX*FX + FY*FY) / (oversampling * diameter)

    # Generate Phase Spectrum
    phase_spectrum_rfft = generate_phase_spectrum(sp_freq_rfft, r0, L0, xp=xp, dtype=dtype)

    # -------------------------------------------------------------------
    # OPTIMIZATION: RFFT Weighting
    # Because we dropped half the spectrum, internal frequencies must be
    # multiplied by 2 to perfectly match the full FFT energy integral.
    # -------------------------------------------------------------------
    rfft_weights = xp.ones(rfft_shape, dtype=dtype)
    if M % 2 == 0:
        rfft_weights[:, 1:-1] = 2.0  # Even: DC and Nyquist are unique (not mirrored)
    else:
        rfft_weights[:, 1:] = 2.0    # Odd: Only DC is unique, all others are mirrored

    phase_spectrum_weighted = phase_spectrum_rfft * rfft_weights

    # Precompute sqrt(Phi) to absorb it directly into the real/imag parts
    sqrt_phi = xp.sqrt(phase_spectrum_weighted.ravel())

    # Weighted spectra of the influence functions, one row per actuator:
    # [Re | Im]. Rows are written contiguously, so that the covariance is a
    # single real product F F^T.
    # Mathematically: Re(A * B^H) = Re(A)*Re(B)^T + Im(A)*Im(B)^T
    spectra = xp.empty((n_actuators, 2 * prod_ft_shape), dtype=dtype)

    # Position of the pupil pixels in the zero-padded (M, M) support
    idx_support = (idx_mask // mask_shape[1]) * M + idx_mask % mask_shape[1]

    # Influence functions are transformed in batches (about 8M support
    # elements per batch). Only the pupil pixels are written in the support
    # buffer, so the padding stays zero across batches.
    batch_size = max(1, min(n_actuators, (8 * 2**20) // (M * M)))
    support = xp.zeros((batch_size, M * M), dtype=dtype)

    logger.debug("Step 2: Computing RFFT of influence functions...")

    for start in range(0, n_actuators, batch_size):
        stop = min(start + batch_size, n_actuators)
        nb = stop - start
        support[:nb, idx_support] = influence_functions[start:stop]

        # Use rfft2 instead of fft2
        ft_support = xp_fft(xp).rfft2(support[:nb].reshape(nb, M, M)).reshape(nb, -1)

        xp.multiply(ft_support.real, sqrt_phi, out=spectra[start:stop, :prod_ft_shape])
        xp.multiply(ft_support.imag, sqrt_phi, out=spectra[start:stop, prod_ft_shape:])

    logger.debug("Step 3: Computing covariance matrix (Real arithmetic)...")

    norm_factor = npupil_mask**2 * (oversampling * diameter)**2

    ifft_covariance = _symmetric_product(spectra, xp)
    ifft_covariance /= norm_factor

    return ifft_covariance


def _symmetric_product(f, xp):
    """
    F F^T, computing only the tiles on and below the diagonal (one product
    per block row) and mirroring them into the upper ones.

    With 8 x 8 tiles this is 36 of 64 tiles of work: about 1.7x faster than a
    single matmul for the covariance of thousands of modes. With cuBLAS it is
    also more accurate: for a 5000 x 923k float32 F, the single product has a
    relative error of 4e-4 against float64, the tiles 1.4e-5.
    """
    n = f.shape[0]
    n_tiles = min(8, n // 512)
    if n_tiles < 2:
        return xp.matmul(f, f.T)
    out = xp.empty((n, n), dtype=f.dtype)
    bounds = [i * n // n_tiles for i in range(n_tiles + 1)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        xp.matmul(f[lo:hi], f[:hi].T, out=out[lo:hi, :hi])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        out[lo:hi, hi:] = out[hi:, lo:hi].T
        # the diagonal tiles too, so that the result is exactly symmetric
        diag = out[lo:hi, lo:hi]
        diag[...] = xp.tril(diag) + xp.tril(diag, -1).T
    return out

def _orthogonalize_filt_modes(filt_proj, filt_norms, ref_modes, rel_tol, xp=np):
    """
    Gram-Schmidt of filt_proj against ref_modes and among themselves.

    Two kinds of degenerate modes are dropped:
    - outside the IF span: the projection norm is below rel_tol times the norm
      of the original mode (*filt_norms*). The projection is then numerical
      noise, and comparing it with its own norm would not detect it;
    - in the span of ref_modes or of the previous modes: the residual norm is
      below rel_tol times the projection norm.

    Returns:
    --------
    kept : 2D array
        Orthogonalized modes, normalized to unit RMS, shape (n_kept, n_pix)
    dropped : list of (int, str)
        Index and reason of each dropped mode
    """
    q, _ = xp.linalg.qr(ref_modes.T)
    kept = []
    dropped = []
    for i, mode in enumerate(filt_proj):
        mode_norm = xp.linalg.norm(mode)
        if mode_norm <= rel_tol * filt_norms[i]:
            dropped.append((i, 'outside the IF span'))
            continue
        res = mode.copy()
        # Two passes: classical Gram-Schmidt loses orthogonality in float32
        for _ in range(2):
            res -= xp.matmul(q, xp.matmul(q.T, res))
        res_norm = xp.linalg.norm(res)
        if res_norm <= rel_tol * mode_norm:
            dropped.append((i, 'in the span of piston/Zernike/previous filt_modes'))
            continue
        q = xp.hstack((q, (res / res_norm)[:, None]))
        kept.append(res / xp.sqrt(xp.mean(res**2)))
    if len(kept) == 0:
        return xp.zeros((0, filt_proj.shape[1]), dtype=filt_proj.dtype), dropped
    return xp.stack(kept), dropped

def make_modal_base_from_ifs_fft(pupil_mask, diameter, influence_functions, r0, L0,
                            zern_modes=0, oversampling=2, filt_modes=None,
                            if_max_condition_number=None, log_level=None,
                            xp=np, dtype=np.float32):
    """
    Generate a modal basis from the influence functions

    Parameters:
    -----------
    pupil_mask : 2D array
        Pupil mask
    diameter : float
        Telescope diameter in meters
    influence_functions : 2D array
        Influence functions
    r0 : float
        Fried parameter in meters
    L0 : float
        Outer scale in meters
    zern_modes : int
        Number of Zernike modes to be used as first modes
    oversampling : int
        Oversampling factor
    filt_modes : 2D array, optional
        Modes to be removed from the influence functions (and hence from the
        KL basis), shape (n_modes, n_pupil_pixels). They are not returned in the
        basis. Only their projection on the influence functions span is removed,
        orthogonalized against piston and the Zernike modes. Modes outside the
        influence functions span, or degenerate (e.g. duplicating a Zernike mode),
        are discarded with a warning.
    if_max_condition_number : float
        Maximum condition number for the influence functions
    log_level : int, optional
        Logging level (e.g., logging.DEBUG, logging.INFO)
    xp : module, optional
        Array processing module (numpy or cupy)
    dtype : data type, optional
        Data type for arrays

    Returns:
    --------
    kl_basis : 2D array
        Modal basis
    m2c : 2D array
        Modes-to-command matrix: influence_functions.T @ m2c gives the modes
        of kl_basis, with no piston
    singular_values : dict
        Singular values of the covariance matrices
    """

    if xp == specula.cp:  # pragma: gpu
        from cupy.linalg import svd
        from cupy.linalg import pinv as cupy_pinv

        def pinv(a):
            # Same cut of the small singular values as scipy.linalg.pinv on CPU
            # (max(M, N) * eps relative to the largest one): with the cupy default
            # (1e-15), in single precision, badly conditioned IFs (e.g. actuators
            # under the spiders) got commands amplified by orders of magnitude
            # on GPU only. The cut depends on dtype: it is CPU/GPU parity, not a
            # physical threshold
            return cupy_pinv(a, rcond=float(max(a.shape) * xp.finfo(a.dtype).eps))
    else:
        from scipy.linalg import svd, pinv

    logger = get_specula_logger(__name__)
    if log_level is not None:
        logger.setLevel(log_level)

    logger.debug("Starting modal basis generation...")
    logger.debug(f"Input shapes: pupil_mask={pupil_mask.shape},"
                    f" influence_functions={influence_functions.shape}")

    idx_mask = xp.where(pupil_mask.ravel())[0]
    npupil_mask = int(xp.sum(pupil_mask))
    mask_shape = pupil_mask.shape

    if influence_functions.shape[1] != npupil_mask:
        raise ValueError(f"influence_functions should have shape (n_actuators, {npupil_mask})")

    n_actuators = influence_functions.shape[0]

    logger.debug("Step 1: Removing modes from influence functions...")

    if filt_modes is not None:
        filt_modes = xp.asarray(filt_modes, dtype=dtype)
        if filt_modes.ndim != 2 or filt_modes.shape[1] != npupil_mask:
            raise ValueError(f"filt_modes should have shape (n_modes, {npupil_mask})")
        if filt_modes.shape[0] == 0:
            filt_modes = None

    number_of_modes_to_be_removed = 1 + zern_modes

    modes_to_be_removed = xp.zeros((number_of_modes_to_be_removed, npupil_mask), dtype=dtype)
    modes_to_be_removed[0, :] = 1.0

    if zern_modes > 0:
        zg = ZernikeGenerator(mask_shape[0], xp=xp, dtype=dtype)
        zern_modes_cube = xp.stack([zg.getZernike(z) for z in range(2, zern_modes + 2)])

        logger.debug(f"Generated Zernike modes shape: {zern_modes_cube.shape}")

        for i in range(zern_modes):
            modes_to_be_removed[i+1, :] = zern_modes_cube[i].ravel()[idx_mask]

        # Orthonormalize Zernike modes
        modes_to_be_removed = make_orto_modes(modes_to_be_removed, xp=xp, dtype=dtype)
        # Normalize Zernike modes
        for i in range(zern_modes):
            modes_to_be_removed[i+1, :] -= xp.mean(modes_to_be_removed[i+1, :])
            modes_to_be_removed[i+1, :] /= xp.sqrt(xp.mean(modes_to_be_removed[i+1, :]**2))

    # Project on the IF span, so that removed modes are reproducible by commands
    # (coef_proj) and m2c stays consistent with the KL shapes
    project_on_ifs = zern_modes > 0 or filt_modes is not None
    if project_on_ifs:
        pinv_ifs = pinv(influence_functions)
        coef_proj = xp.matmul(modes_to_be_removed, pinv_ifs)
        modes_to_be_removed = xp.matmul(coef_proj, influence_functions)

    if filt_modes is not None:
        filt_proj = xp.matmul(xp.matmul(filt_modes, pinv_ifs), influence_functions)
        # Orthogonalized against piston/Zernike so that these keep their definition
        filt_orth, dropped = _orthogonalize_filt_modes(
            filt_proj, xp.linalg.norm(filt_modes, axis=1), modes_to_be_removed,
            rel_tol=1e-3, xp=xp)
        for i, reason in dropped:
            logger.warning(f"filt_modes[{i}] is {reason} and is discarded")
        coef_proj = xp.vstack((coef_proj, xp.matmul(filt_orth, pinv_ifs)))
        modes_to_be_removed = xp.vstack((modes_to_be_removed, filt_orth))
        number_of_modes_to_be_removed += filt_orth.shape[0]

    coef = xp.zeros((number_of_modes_to_be_removed, n_actuators), dtype=dtype)
    filtered_ifs = influence_functions.copy()

    for mode_idx in range(number_of_modes_to_be_removed):
        mode = modes_to_be_removed[mode_idx, :]
        mode_norm = xp.sum(mode * mode)

        if mode_norm > 0:
            for act_idx in range(n_actuators):
                coef[mode_idx, act_idx] = xp.sum(filtered_ifs[act_idx, :] * mode) / mode_norm
                filtered_ifs[act_idx, :] -= mode * coef[mode_idx, act_idx]

    logger.debug("Step 2: Calculating geometric covariance matrix...")

    if_covariance = xp.matmul(filtered_ifs, filtered_ifs.T) / npupil_mask

    logger.debug("Step 3: SVD decomposition of covariance matrix...")

    U1, S1, Vt1 = svd(if_covariance, full_matrices=True)
    V1 = Vt1.T

    S1 = xp.real(S1)
    U1 = xp.real(U1)
    V1 = xp.real(V1)

    cond_number = S1[0] / S1[n_actuators-number_of_modes_to_be_removed-1]

    logger.debug("-- IF covariance matrix SVD ---")
    logger.debug(f"    initial condition number is: {cond_number}")

    if if_max_condition_number is not None:
        if cond_number > if_max_condition_number:
            min_cond_number = S1[0] / if_max_condition_number
            idx_cond_number = xp.where(S1[:n_actuators-number_of_modes_to_be_removed] \
                              < min_cond_number)[0]
            count_cond_number = len(idx_cond_number)

            if count_cond_number > 0:
                number_of_modes_to_be_removed += count_cond_number
                final_cond = S1[0] / S1[n_actuators-number_of_modes_to_be_removed-1]
                logger.debug(f"    final condition number is: {final_cond}")
                logger.debug(f"    no. of cut modes: {count_cond_number}")

    M = xp.zeros((n_actuators, n_actuators), dtype=dtype)
    for i in range(n_actuators):
        if i < n_actuators - number_of_modes_to_be_removed:
            M[:, i] = U1[:, i] / xp.sqrt(S1[i])

    logger.debug("Step 4: Calculating turbulence covariance matrix...")

    ifft_covariance = compute_ifs_covmat(pupil_mask, diameter, filtered_ifs, r0, L0,
                                         oversampling, log_level=log_level, xp=xp, dtype=dtype)

    logger.debug("Step 5: Calculating modal basis...")

    hp = xp.matmul(xp.matmul(M.T, ifft_covariance), M)

    U2, S2, Vt2 = svd(hp, full_matrices=True)
    V2 = Vt2.T

    S2 = xp.real(S2)
    U2 = xp.real(U2)
    V2 = xp.real(V2)

    Bp = xp.matmul(M, U2)

    kl_modes = xp.matmul(filtered_ifs.T, Bp[:, :n_actuators-number_of_modes_to_be_removed])

    # m2c_kl = K @ Bp must give the KL shapes filtered_ifs.T @ Bp, piston included:
    # otherwise each KL command also applies a (WFS-invisible) piston.
    # With c the commands reproducing the removed modes (modes_to_be_removed = c @ IF),
    # filtered_ifs = (I - coef.T @ c) @ IF, so K = I - c.T @ coef.
    K = xp.eye(n_actuators, dtype=dtype)
    if project_on_ifs:
        # Removed modes are in the IF span: c = coef_proj, exact
        K -= xp.matmul(coef_proj.T, coef)
    else:
        # Exact piston was removed, to keep the KL shapes unchanged: its command
        # is the least-squares one, exact up to the part of piston outside the IF span
        piston_command = xp.matmul(xp.ones(npupil_mask, dtype=dtype), pinv(influence_functions))
        K -= xp.outer(piston_command, coef[0, :])
    m2c_kl = xp.matmul(K, Bp[:, :n_actuators-number_of_modes_to_be_removed])

    if zern_modes > 0:
        logger.debug("Step 6: Adding Zernike modes to basis...")

        zern_basis = modes_to_be_removed[1:zern_modes+1, :]
        kl_basis = xp.vstack((zern_basis, kl_modes.T))

        m2c_zern = coef_proj[1:zern_modes+1, :].T
        m2c = xp.hstack((m2c_zern, m2c_kl))
    else:
        kl_basis = kl_modes.T
        m2c = m2c_kl

    singular_values = {"S1": S1, "S2": S2}

    logger.debug(f"Final shapes: kl_basis={kl_basis.shape}, m2c={m2c.shape}")

    return kl_basis, m2c, singular_values
