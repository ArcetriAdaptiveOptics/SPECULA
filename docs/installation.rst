.. _installation:

Installation
============

SPECULA requires Python 3.10 or higher and we strongly recommend using conda for package management.
Any conda distribution works (Anaconda, Miniconda or Miniforge): the ``conda`` commands below are the same.

Prerequisites
-------------

**System Requirements:**
   * Python 3.10 or higher (tested on 3.10 to 3.14)
   * Linux, macOS or Windows
   * Git (for repository cloning)
   * NVIDIA GPU with CUDA (optional, for acceleration; Linux or Windows only)

**Recommended Setup:**
   * Anaconda, Miniconda or Miniforge
   * 16GB+ RAM
   * 12GB+ GPU memory (if using GPU acceleration)

Step 1: Create Conda Environment
--------------------------------

Create a dedicated conda environment for SPECULA (here with python 3.11):

.. code-block:: bash

   # Create environment with Python 3.11
   conda create --name specula python=3.11
   
   # Activate the environment
   conda activate specula

Step 2: GPU Support (Optional but Recommended)
----------------------------------------------

If you have a CUDA-compatible GPU and want to benefit from GPU acceleration, install CuPy.

First check your NVIDIA driver version with ``nvidia-smi`` (top right, "Driver Version")
and choose the matching CuPy package:

* driver 580 or newer: ``cupy-cuda13x``
* driver 525 or newer: ``cupy-cuda12x``

Then install it with pip:

.. code-block:: bash

   # CUDA 13.x (driver >= 580)
   pip install "cupy-cuda13x[ctk]"

   # or CUDA 12.x (driver >= 525)
   pip install "cupy-cuda12x[ctk]"

The ``[ctk]`` extra also installs the CUDA libraries (cuBLAS, cuFFT, NVRTC, ...)
as pip packages, so no system-wide CUDA Toolkit is needed.

.. note::

   * Do **not** use ``pip install cupy``: it builds CuPy from source, which is slow
     and requires a local CUDA Toolkit with ``nvcc``.
   * Install only one CuPy package per environment (e.g. not both ``cupy-cuda12x``
     and ``cupy-cuda13x``), and do not mix a pip CuPy with a conda CuPy.
   * CuPy is not a dependency of SPECULA and is never installed automatically:
     it must always be installed manually as shown here.

**Alternative: conda.** CuPy can also be installed from conda-forge, which selects the
CUDA version automatically:

.. code-block:: bash

   conda install -c conda-forge cupy

If you use conda for CuPy, install it *before* SPECULA: conda silently replaces
packages previously installed by pip (e.g. numpy), which can leave the environment
in an inconsistent state.

**GPU Benefits:**
   * Much faster simulations, especially for large systems (e.g. ELT-size pupils
     and many sub-apertures)

**Without GPU:**
   SPECULA will automatically fall back to CPU computation using NumPy. Performance will be slower but all functionality remains available.

Step 3: Install SPECULA
-----------------------

You can install SPECULA in two ways:

**A) Install from PyPI (recommended for most users):**

.. code-block:: bash

   # Install SPECULA from PyPI
   pip install specula

**B) Install from source (for development or latest features):**

Clone the SPECULA repository from GitHub:

.. code-block:: bash

   # Clone the repository
   git clone https://github.com/ArcetriAdaptiveOptics/SPECULA.git

   # Navigate to the directory
   cd SPECULA

Then install in development mode:

.. code-block:: bash

   pip install -e .

This installs SPECULA in "editable" mode, allowing you to modify the code and see changes immediately.

Both ways accept the optional extras described in `Optional Libraries`_, e.g.
``pip install "specula[control]"`` or ``pip install -e ".[control]"``.

**Required Dependencies:**
All required dependencies are installed automatically by pip. The main ones are:

* **numpy**, **scipy**: numerical computing
* **astropy**: FITS I/O
* **h5py**: HDF5 data files
* **matplotlib**: plotting
* **flask-socketio**, **python-socketio**: web display server
* **astro-seeing**, **symao**: symbolic expressions for Adaptive Optics, evaluated on the GPU
* **synim**: synthetic interaction matrices

The full list is in ``requirements.txt``.

Optional Libraries
^^^^^^^^^^^^^^^^^^

Some features need extra packages, which pip installs with these extras:

* ``specula[control]``: transfer function tools (``control``)
* ``specula[diagrams]``: block diagrams of the simulation (``orthogram``), see below
  for the steps needed *before* this extra
* ``specula[nn]``: neural network training and testing (``torch``)
* ``specula[all]``: all of the above

**MPI:** to split a simulation among several processes or nodes, install ``mpi4py``
(``pip install mpi4py``, it needs an MPI library such as MPICH or Open MPI). See
:ref:`running_with_mpi`.

Block Diagram Generation
""""""""""""""""""""""""

* **pycairo**: Graphics library for rendering diagrams
* **orthogram**: Automatic block diagram creation from SPECULA configurations

orthogram requires exactly ``pycairo==1.21.0``. On Linux and macOS pip has no
precompiled package of this version and must build it from source, so install it
with conda first, together with pkg-config and cairo:

.. code-block:: bash

   # Install dependencies for optional diagram tools
   conda install -c conda-forge pkg-config cairo pycairo=1.21.0

and then install orthogram with pip:

.. code-block:: bash

   # Install optional diagram tools
   pip install orthogram        # or: pip install "specula[diagrams]"

.. note::

   conda-forge provides ``pycairo=1.21.0`` only up to Python 3.11. With a newer
   Python, pip builds it from source (pkg-config and cairo above are needed).

Transfer function system management
"""""""""""""""""""""""""""""""""""

* **control**: Library for control system analysis and design

.. code-block:: bash

   # Install control library
   pip install control          # or: pip install "specula[control]"

Environment Management
----------------------

**Useful conda commands:**

.. code-block:: bash

   # List environments
   conda env list
   
   # Activate SPECULA environment
   conda activate specula
   
   # Deactivate environment
   conda deactivate
   
   # Remove environment (if needed)
   conda env remove --name specula

Do not use ``conda update --all`` in an environment where SPECULA and CuPy were
installed with pip: conda may replace pip packages (e.g. numpy) and leave the
environment inconsistent.

**Updating SPECULA:**

If installed from PyPI:

.. code-block:: bash

   pip install --upgrade specula

If installed from source:

.. code-block:: bash

   # Navigate to SPECULA directory
   cd SPECULA

   # Pull latest changes (use "upstream" instead of "origin" if you work on a fork)
   git pull origin main
