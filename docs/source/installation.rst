Installation
============

You can run spDecon on a **CPU or an NVIDIA GPU**. A CPU is usually sufficient for
small datasets, including synthetic spots and bulk samples without spatial coordinates.
A GPU can speed up larger analyses and image feature extraction. The study used GPUs
for the reference-free and joint analyses. The same models run on a CPU, although
numerical results may differ across devices.

The study environment used **Python 3.10.14 on Linux x86_64**, PyTorch 2.10.0, NumPy
1.26.4, and SciPy 1.13.1. The GPU installation uses CUDA 12.8. The CPU installation
uses a CPU-only build of PyTorch and requires no CUDA installation.

Install the pinned analysis environment
---------------------------------------

Choose one set of dependencies. The commands below install the GPU version by default.
For a CPU-only installation, comment out the line that installs
``requirements.lock.txt`` and uncomment the line for ``requirements-cpu.txt``.

.. code-block:: bash

   git clone https://github.com/dsong-lab/spDecon.git
   cd spDecon
   python3.10 -m venv .venv
   source .venv/bin/activate
   unset PYTHONPATH
   export PYTHONNOUSERSITE=1
   # Choose one dependency set:
   python -m pip install -r requirements.lock.txt       # NVIDIA GPU, CUDA 12.8
   # python -m pip install -r requirements-cpu.txt      # CPU only
   python -m pip install --no-deps --no-build-isolation -e .
   python -m pip install -r requirements-notebooks.txt

If you prefer Conda, use the environment file to install Python and the GPU
dependencies at the versions used in the study. Activate ``spdecon-public`` before
installing spDecon and the notebook dependencies.

.. code-block:: bash

   git clone https://github.com/dsong-lab/spDecon.git
   cd spDecon
   unset PYTHONPATH
   export PYTHONNOUSERSITE=1
   conda env create -f environment.yml
   conda activate spdecon-public
   python -m pip install --no-deps --no-build-isolation -e .
   python -m pip install -r requirements-notebooks.txt

Open a notebook from ``tutorials/`` in Jupyter or VS Code and select the Python kernel
for the environment you just created. Each notebook fits a new model to your ``.h5ad``
files. Set ``DATA_DIR`` to your input folder and update the filenames and model
settings. See :doc:`prepare_data` for the required fields. Set ``VERBOSE=True`` to
monitor fitting and convergence.

**Choosing a device.** Use ``--device auto`` on the command line or ``DEVICE="auto"``
in a notebook to use CUDA when available and the CPU otherwise. To choose a device
yourself, use ``cpu``, ``cuda``, or a GPU identifier such as ``cuda:0``.

Tutorial 02 uses a CPU solver. The reference determines the number of cell types
(``K``), and ``MAX_STEPS`` sets the upper limit on optimization steps.

Verify the environment
----------------------

Run the following check to verify that the full fitting procedure works on your CPU.

.. code-block:: bash

   python tests/check_cpu_workflow.py

The check fits two synthetic datasets. For the spatial example, it calibrates the
strength of spatial regularization on simulated spots. For the bulk example, it fits
mixtures without coordinates. Both examples run all three initializations, combine them
into a consensus, and refine the fit.

Continue to :doc:`quickstart` to save and explore your first result, or go to
:doc:`prepare_data` to work with your own measurements.

Optional H&E feature extraction
-------------------------------

If you already have a morphology matrix in the format described in :doc:`prepare_data`,
you can skip this step. To extract features from a registered H&E image in the GPU
environment, install the image dependencies.

.. code-block:: bash

   python -m pip install -r requirements-histology.lock.txt

For the CPU-only environment, use the following two commands instead.

.. code-block:: bash

   python -m pip install torchvision==0.25.0+cpu --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -r requirements-histology.txt

spDecon includes the code for both image encoders, HIPT and UNI. Obtain the pretrained
weights separately under their respective licenses. The :doc:`histology notebook
<notebooks/03_histology>` explains how to request access to UNI and where to place the
two HIPT checkpoints in ``checkpoints/hipt/``.

Call ``spDecon.image_features.extract_histology`` with
``checkpoint_dir="checkpoints/hipt"``. Supply the registered H&E image, spot centers,
image resolution, and capture radius. The function converts the image features into a
morphology matrix with one row per spot.

Build the website locally
-------------------------

Use a separate environment to build the documentation. The build renders the notebook
text and code without running the models, so you can build the site without a GPU,
analysis dependencies, or study data.

.. code-block:: bash

   python3.10 -m venv .docs-venv
   .docs-venv/bin/python -m pip install -r docs/requirements.txt
   .docs-venv/bin/python tools/build_docs.py
   .docs-venv/bin/python -m http.server --directory docs/build/html 8000

Open ``http://localhost:8000`` to preview the site. GitHub Actions runs the same build
command and publishes ``docs/build/html`` to GitHub Pages.
