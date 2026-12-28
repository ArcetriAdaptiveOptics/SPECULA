from specula.log import get_specula_logger
import specula
from specula import cpuArray, xp_fft
from specula.lib.calc_spatialfrequency import calc_spatialfrequency


def calc_phasescreen(L0, dimension, pixel_pitch, xp, precision, seed=0):

    logger = get_specula_logger(__name__)

    logger.debug("Phase-screen computation")

    # Ensure that the dimension is a multiple of 2
    n = int(xp.ceil(xp.log2(float(dimension))))
    if dimension != 2**n:
        # Force dimension to be a multiple of 2^n
        dimension = 2**n
        logger.info(f"Dimension is not a multiple of 2, it has been set to {dimension}")

    # Data type based on precision
    dtype = specula.float_dtype_list[precision]
    complex_dtype = specula.complex_dtype_list[precision]

    # Dimension in meters
    m_dimension = dimension * pixel_pitch

    # Create random Gaussian matrices for the real and imaginary parts
    half_dim = dimension // 2

    logger.debug("Compute random matrices")

    # "seed" must be a numpy array even when using CuPY 
    rng = xp.random.RandomState(cpuArray(seed))
    u1 = rng.random((half_dim + 1, 2 * half_dim + 1))
    v1 = rng.random((half_dim + 1, 2 * half_dim + 1))
    # Box-Muller transform method
    re_gauss = (xp.sqrt(-2.0 * xp.log(u1)) * xp.cos(2.0 * xp.pi * v1)).astype(dtype=dtype)
    u2 = rng.random((half_dim + 1, 2 * half_dim + 1))
    v2 = rng.random((half_dim + 1, 2 * half_dim + 1))
    # Box-Muller transform method
    im_gauss = (xp.sqrt(-2.0 * xp.log(u2)) * xp.cos(2.0 * xp.pi * v2)).astype(dtype=dtype)

    # Check for non-finite elements and handle them
    if not xp.isfinite(re_gauss).all():
        temp = xp.isfinite(re_gauss)
        idx_inf = xp.where(~temp)
        idx_fin = xp.where(temp)
        if len(idx_inf[0]) > 0.01 * temp.size:
            raise ValueError("Not finite elements are more than 1% of the total!")
        logger.info(f"Not finite elements: {len(idx_inf[0])}")
        re_gauss[idx_inf] = xp.mean(re_gauss[idx_fin])

    if not xp.isfinite(im_gauss).all():
        temp = xp.isfinite(im_gauss)
        idx_inf = xp.where(~temp)
        idx_fin = xp.where(temp)
        if len(idx_inf[0]) > 0.01 * temp.size:
            raise ValueError("Not finite elements are more than 1% of the total!")
        logger.info(f"Not finite elements: {len(idx_inf[0])}")
        im_gauss[idx_inf] = xp.mean(im_gauss[idx_fin])

    # Initialize the phasescreen
    phasescreen = xp.zeros((dimension, dimension), dtype=complex_dtype)
    iu = complex_dtype(1j)

    logger.debug("Compute noise matrix")

    # Fill in the noise matrix
    phasescreen[half_dim:2 * half_dim, 0:2 * half_dim] = re_gauss[1:half_dim + 1, 1:2 * half_dim + 1] \
        + iu * im_gauss[1:half_dim + 1, 1:2 * half_dim + 1]
    phasescreen[0:half_dim-1, 0:2 * half_dim] = xp.rot90(re_gauss,2)[1:half_dim, 1:2 * half_dim + 1] \
        - iu * xp.rot90(im_gauss,2)[1:half_dim, 1:2 * half_dim + 1]
    # The null frequency is at [half_dim-1, half_dim-1] (left at zero: piston).
    # Row half_dim-1 is its own mirror: draw one half, the other half is C(-k) = conj(C(k))
    row = re_gauss[0, 1:half_dim] + iu * im_gauss[0, 1:half_dim]
    phasescreen[half_dim-1, 0:half_dim-1] = row
    phasescreen[half_dim-1, half_dim:2 * half_dim - 1] = xp.conj(xp.flip(row))
    phasescreen[2*half_dim-1, :] = 0
    phasescreen[:, 2*half_dim-1] = 0

    logger.debug("Compute spatial frequency matrix")

    # Compute spatial frequency matrix
    spatial_frequency = calc_spatialfrequency(dimension, xp=xp, precision=precision)
    spatial_frequency = spatial_frequency / m_dimension**2

    # Apply spatial frequency
    phasescreen *= (spatial_frequency + 1. / L0**2)**(-11./12.)
    phasescreen *= xp.sqrt(0.033/2./m_dimension**2) * (2 * xp.pi)**(2./3.) * xp.sqrt(0.06) * (1 / pixel_pitch)**(5./6.)

    phasescreen = xp.roll(phasescreen, (-half_dim+1, -half_dim+1), axis=(0, 1))
    phasescreen = xp_fft(xp).ifft2(phasescreen, norm='forward')
    phasescreen = xp.roll(phasescreen, (half_dim-1, half_dim-1), axis=(0, 1))

    phasescreen = xp.real(phasescreen)

    return phasescreen
