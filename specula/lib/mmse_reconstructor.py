from specula.log import get_specula_logger

def compute_mmse_reconstructor(interaction_matrix, c_atm, xp, dtype,
                               noise_variance=None, c_noise=None,
                               c_inverse=False, log_level=None):
    """
    Compute the Minimum Mean Square Error (MMSE) reconstructor.
    
    W_mmse = (A' Cz^(-1) A + Cx^(-1))^(-1) A' Cz^(-1)
    
    Args:
        interaction_matrix (numpy.ndarray): Interaction matrix A relating modes to slopes
        c_atm (numpy.ndarray): Covariance matrix of atmospheric modes (Cx)
        noise_variance (list, optional): List of noise variances per WFS (all with the same
                                        number of slopes). Used if c_noise is None.
        c_noise (numpy.ndarray, optional): Covariance of the measurement noise (Cz): full matrix,
                                         or 1D vector with its diagonal (one variance per slope).
                                         If noise_variance is also None, Cz is the identity.
        c_inverse (bool, optional): If True, c_atm and c_noise are already inverted.
        verbose (bool, optional): Whether to print detailed information during computation.
        
    Returns:
        numpy.ndarray: MMSE reconstructor matrix
    """
    logger = get_specula_logger(__name__)
    if log_level is not None:
        logger.setLevel(log_level)
    logger.info("Starting MMSE reconstructor computation")

    # Setup matrices
    A = interaction_matrix
    n_slopes, n_modes = A.shape

    # Noise covariance: 1D (its diagonal) or 2D (full matrix). A diagonal one is
    # never expanded to (n_slopes, n_slopes), that is several GB on an ELT.
    if c_noise is None:
        if noise_variance is None:
            logger.debug("No c_noise provided, using identity matrix")
            c_noise = xp.ones(n_slopes, dtype=dtype)
        else:
            n_wfs = len(noise_variance)
            if n_slopes % n_wfs != 0:
                raise ValueError(f"{n_slopes} slopes cannot be split equally among {n_wfs} WFSs:"
                                 f" use c_noise with one variance per slope")
            c_noise = xp.repeat(xp.asarray(noise_variance, dtype=dtype), n_slopes // n_wfs)
            if c_inverse:
                c_noise = 1.0 / c_noise
    elif c_noise.ndim == 2 and c_noise.shape[0] == c_noise.shape[1]:
        # Exact comparison with zero: small covariances must not be neglected
        c_noise_diag = xp.diag(c_noise)
        if xp.count_nonzero(c_noise) == xp.count_nonzero(c_noise_diag):
            logger.debug("c_noise is diagonal, using its diagonal only")
            c_noise = c_noise_diag

    # Check dimensions
    if A.shape[1] != c_atm.shape[0]:
        raise ValueError(f"A ({A.shape}) and c_atm ({c_atm.shape})"
                         f" must have compatible dimensions")

    if any(n != n_slopes for n in c_noise.shape):
        raise ValueError(f"A ({A.shape}) and c_noise ({c_noise.shape})"
                         f" must have compatible dimensions")

    # Compute inverses if needed
    if not c_inverse:
        if c_noise.ndim == 1:
            c_noise_inv = 1.0 / c_noise
        else:
            logger.debug("Inverting c_noise matrix")
            try:
                c_noise_inv = xp.linalg.inv(c_noise)
            except xp.linalg.LinAlgError:
                logger.debug("Warning: c_noise inversion failed, using pseudo-inverse")
                c_noise_inv = xp.linalg.pinv(c_noise)

        # Exact comparison with zero, as for c_noise
        is_diag_atm = xp.count_nonzero(c_atm) == xp.count_nonzero(xp.diag(c_atm))

        if is_diag_atm:
            logger.debug("c_atm is diagonal, using optimized inversion")
            c_atm_inv = xp.diag(1.0 / xp.diag(c_atm))
        else:
            logger.debug("Inverting c_atm matrix")
            try:
                c_atm_inv = xp.linalg.inv(c_atm)
            except xp.linalg.LinAlgError:
                logger.debug("Warning: c_atm inversion failed, using pseudo-inverse")
                c_atm_inv = xp.linalg.pinv(c_atm)
    else:
        # Matrices are already inverted
        c_atm_inv = c_atm
        c_noise_inv = c_noise

    # At_Czinv = A' Cz^(-1), shape (n_modes, n_slopes)
    if c_noise_inv.ndim == 1:
        At_Czinv = A.T * c_noise_inv    # column i (slope i) times its weight 1/sigma_i^2
    else:
        At_Czinv = xp.dot(A.T, c_noise_inv)

    # Compute H = A' Cz^(-1) A + Cx^(-1)
    logger.debug("Computing H = A' Cz^(-1) A + Cx^(-1)")
    H = xp.dot(At_Czinv, A) + c_atm_inv

    # Compute H^(-1)
    logger.debug("Inverting H")
    try:
        H_inv = xp.linalg.inv(H)
    except xp.linalg.LinAlgError:
        logger.warning("H inversion failed, using pseudo-inverse")
        H_inv = xp.linalg.pinv(H)

    # Compute W = H^(-1) A' Cz^(-1)
    logger.debug("Computing W = H^(-1) A' Cz^(-1)")

    W_mmse = xp.dot(H_inv, At_Czinv)

    logger.info("MMSE reconstruction matrix computed")
    logger.info(f"Matrix shape: {W_mmse.shape}")

    return W_mmse
