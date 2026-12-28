import os
from specula.log import get_specula_logger

from specula import cpuArray
from astropy.io import fits

from specula.lib.calc_phasescreen import calc_phasescreen

# Part of the file name: increase it when calc_phasescreen() gives different screens
# for the same parameters, so that files saved by older versions are not read.
PHASESCREEN_VERSION = 2


def phasescreen_filename(seed, dimension, pixel_pitch, L0, precision):
    """Name of the FITS file where phasescreens_manager() saves a phase screen."""
    precision_str = 'single' if precision == 1 else 'double'
    return (f'ps_seed{cpuArray(seed)}_dim{dimension}_pixpit{pixel_pitch:.3f}'
            f'_L0{float(L0):.4f}_{precision_str}_v{PHASESCREEN_VERSION}.fits')


def phasescreens_manager(L0, dimension, pixel_pitch, directory, xp, precision, seed=None):
    if seed is None:
        seed = [0]

    logger = get_specula_logger(__name__)
    
    # Ensure the directory exists
    if not os.path.exists(directory):
        os.makedirs(directory)

    # List to store phase screens
    phasescreens = []

    for i, element in enumerate(seed):
        if len(L0) == len(seed):
            L0i = L0[i]
        elif len(L0) == 1:
            L0i = L0[0]
        else:
            raise ValueError("The number of elements in L0 must be 1 or the same as the number of seeds!")

        filename = os.path.join(directory, phasescreen_filename(element, dimension, pixel_pitch,
                                                                L0i, precision))

        if os.path.exists(filename):
            phasescreen = fits.getdata(filename, memmap=True)
        else:
            # Calculate the phase screen if it does not exist
            logger.info('Calculating phasescreen...')
            phasescreen = calc_phasescreen(L0i, dimension, pixel_pitch, seed=element, precision=precision, xp=xp)
            # Write to a temporary file and rename it, so that concurrent
            # processes never read a partially written file
            tmp_filename = f'{filename}.{os.getpid()}.tmp'
            fits.writeto(tmp_filename, cpuArray(phasescreen), overwrite=True)
            os.replace(tmp_filename, filename)
            logger.info('Done')
        
        # Add the phase screen to the list
        phasescreens.append(phasescreen)

    return phasescreens
