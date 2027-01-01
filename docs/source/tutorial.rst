Tutorials
=========

Open a **notebook with results** to see the code, printed output, tables and figures
together. Each example loads saved fits from the study. To fit a new model to your
own data, open the corresponding guide or its Jupyter notebook on GitHub.

.. raw:: html

   <span id="anndata-input"></span>
   <span id="prepare-input-data-with-anndata"></span>
   <span id="joint-design-tutorial"></span>
   <span id="choose-a-multi-sample-design"></span>

.. list-table:: Workflows
   :header-rows: 1
   :widths: 28 46 26
   :class: tutorial-workflows

   * - Workflow
     - Notebook with results
     - Use your own data
   * - 01 · Reference-free
     - :doc:`Mouse cerebellum <results/01_reference_free>`

       Known and inferred compositions
     - :doc:`Guide <notebooks/01_reference_free>` ·
       `Notebook <https://github.com/dsong-lab/spDecon/blob/main/tutorials/01_reference_free.ipynb>`__
   * - 02 · Reference-based
     - :doc:`Xenium lymph node <results/02_reference_based>`

       Cell fractions for 12 reference types
     - :doc:`Guide <notebooks/02_reference_based>` ·
       `Notebook <https://github.com/dsong-lab/spDecon/blob/main/tutorials/02_reference_based.ipynb>`__
   * - 03 · Histology-guided
     - :doc:`HER2ST G2 <results/03_histology>`

       RNA-only and RNA + H&E maps
     - :doc:`Guide <notebooks/03_histology>` ·
       `Notebook <https://github.com/dsong-lab/spDecon/blob/main/tutorials/03_histology.ipynb>`__
   * - 04 · Cross-modality
     - :doc:`Renal cell carcinoma <results/04_cross_modality>`

       Independent RNA and protein maps
     - :doc:`Guide <notebooks/04_cross_modality>` ·
       `Notebook <https://github.com/dsong-lab/spDecon/blob/main/tutorials/04_cross_modality.ipynb>`__
   * - 05 · Joint multi-sample
     - :doc:`Colorectal cancer <results/05_multisample>`

       Shared profiles across 12 sections
     - :doc:`Guide <notebooks/05_multisample>` ·
       `Notebook <https://github.com/dsong-lab/spDecon/blob/main/tutorials/05_multisample.ipynb>`__
   * - 06 · Joint multi-omics
     - :doc:`Visium tonsil <results/06_joint_multiomics>`

       Joint RNA and protein maps
     - :doc:`Guide <notebooks/06_joint_multiomics>` ·
       `Notebook <https://github.com/dsong-lab/spDecon/blob/main/tutorials/06_joint_multiomics.ipynb>`__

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

Run a notebook with your data
-----------------------------

To try spDecon on a small synthetic dataset, see :doc:`quickstart`. For help choosing
a workflow, see the :doc:`index`.

Before you begin, check the :ref:`AnnData fields <anndata-input>` and, if you are
working with multiple sections, the :ref:`design examples <joint-design-tutorial>` in
:doc:`prepare_data`. The :doc:`api` page lists function arguments, default settings,
and return values.

1. :doc:`Install spDecon <installation>`. Open the notebook in the cloned repository
   and select the Python environment you created during installation.
2. Set ``DATA_DIR`` and the input filenames. Specify any design columns or feature
   links your workflow requires. Choose the number of components (``K``) for all
   workflows except Tutorial 02, where the number of cell types in the reference
   determines ``K``. Run the loading cells and check the inputs before fitting.
3. Run the fitting cells and check whether the model converged. If the notebook offers
   a ``DEVICE`` setting, leave it at ``"auto"`` or choose ``"cpu"`` or ``"cuda"``.
   Tutorial 02 uses a CPU solver and lets you set the maximum number of optimization
   steps with ``MAX_STEPS``.
4. Run the plotting and export cells. Look in ``outputs/`` for the figures, result
   tables, and fitted weights or fractions. If you build a reference in Tutorial 02,
   the notebook saves the reference and marker table in ``DATA_DIR``.

You can complete each analysis without known spot compositions or pathology
annotations. If you supply these labels, the relevant notebooks use them only to
evaluate the fitted results. Any component matching for evaluation takes place after
fitting.

The figures at the beginning of each guide illustrate an analysis from the study.
Running the cells generates new results from your data. For the diagnostics and
evaluation tables that accompany the study figures, see the `reproduction record
<https://github.com/dsong-lab/spDecon/blob/main/reproduction/README.md>`_.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Notebooks with results

   Results 01 · Mouse cerebellum <results/01_reference_free>
   Results 02 · Xenium lymph node <results/02_reference_based>
   Results 03 · HER2ST G2 <results/03_histology>
   Results 04 · Renal cell carcinoma <results/04_cross_modality>
   Results 05 · Colorectal cancer <results/05_multisample>
   Results 06 · Visium tonsil <results/06_joint_multiomics>

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Use your own data

   Guide 01 · Reference-free <notebooks/01_reference_free>
   Guide 02 · Reference-based <notebooks/02_reference_based>
   Guide 03 · Histology-guided <notebooks/03_histology>
   Guide 04 · Cross-modality <notebooks/04_cross_modality>
   Guide 05 · Joint multi-sample <notebooks/05_multisample>
   Guide 06 · Joint multi-omics <notebooks/06_joint_multiomics>
