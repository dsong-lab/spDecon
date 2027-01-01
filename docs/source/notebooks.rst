Notebooks
=========

Open a notebook to see the code and its output together. To run a new analysis
with your own data, see :doc:`tutorial`.

.. toctree::
   :maxdepth: 1

   01 Reference-free · Cerebellum <results/01_reference_free>
   02 Reference-based · Xenium <results/02_reference_based>
   03 Histology-guided · HER2ST G2 <results/03_histology>
   04 Cross-modality · RCC <results/04_cross_modality>
   05 Joint multi-sample · CRC <results/05_multisample>
   06 Joint multi-omics · Tonsil <results/06_joint_multiomics>

Rerun a study notebook
----------------------

The study notebooks ran with ``RUN_FIT=False``. They load the fitted parameters,
report the original convergence diagnostics and generate the tables and figures.
You can read every output here without installing spDecon.

To run these examples locally, use a separate copy of the
`study version <https://github.com/dsong-lab/spDecon/tree/96590b558b7d9a4fbcf31f301129596ed9a71c45>`_.
It includes the matching code, prepared inputs and saved fits.

.. code-block:: bash

   git clone https://github.com/dsong-lab/spDecon.git spDecon-study
   cd spDecon-study
   git switch --detach 96590b558b7d9a4fbcf31f301129596ed9a71c45

Follow the :doc:`installation steps <installation>` in that directory, starting
with environment creation. Open the notebook in ``tutorials/`` and run the cells
in order. Leave ``RUN_FIT=False`` to regenerate the outputs from saved fits.
Set it to ``True`` to train the model again.
