Tutorials
=========

Each tutorial walks you through an analysis with your own AnnData files, from loading
the data to interpreting and saving the results. If you would like to try spDecon
without preparing any files, start with :doc:`quickstart`. For help choosing a
workflow, see the :doc:`index`.

.. raw:: html

   <span id="anndata-input"></span>
   <span id="rerun-a-study-notebook"></span>
   <span id="prepare-input-data-with-anndata"></span>
   <span id="joint-design-tutorial"></span>
   <span id="choose-a-multi-sample-design"></span>

For examples with code, tables and figures from the study, see :doc:`notebooks`.

Before you begin, check the :ref:`AnnData fields <anndata-input>` and, if you are
working with multiple sections, the :ref:`design examples <joint-design-tutorial>` in
:doc:`prepare_data`. The :doc:`api` page lists function arguments, default settings,
and return values.

.. list-table:: Workflows
   :header-rows: 1
   :widths: 24 43 33

   * - Workflow
     - Read the guide
     - View the notebook on GitHub
   * - Reference-free
     - :doc:`Discover expression patterns and map them across tissue
       <notebooks/01_reference_free>`
     - `01_reference_free.ipynb
       <https://github.com/dsong-lab/spDecon/blob/main/tutorials/01_reference_free.ipynb>`_
   * - Reference-based
     - :doc:`Estimate cell-type contributions and convert them to cell fractions
       <notebooks/02_reference_based>`
     - `02_reference_based.ipynb
       <https://github.com/dsong-lab/spDecon/blob/main/tutorials/02_reference_based.ipynb>`_
   * - Histology-guided
     - :doc:`Compare RNA maps with and without H&E guidance <notebooks/03_histology>`
     - `03_histology.ipynb
       <https://github.com/dsong-lab/spDecon/blob/main/tutorials/03_histology.ipynb>`_
   * - Cross-modality comparison
     - :doc:`Fit RNA and protein separately and compare their spatial patterns
       <notebooks/04_cross_modality>`
     - `04_cross_modality.ipynb
       <https://github.com/dsong-lab/spDecon/blob/main/tutorials/04_cross_modality.ipynb>`_
   * - Joint multi-sample
     - :doc:`Estimate shared profiles and group-specific differences
       <notebooks/05_multisample>`
     - `05_multisample.ipynb
       <https://github.com/dsong-lab/spDecon/blob/main/tutorials/05_multisample.ipynb>`_
   * - Joint multi-omics
     - :doc:`Estimate shared component weights from RNA and protein together
       <notebooks/06_joint_multiomics>`
     - `06_joint_multiomics.ipynb
       <https://github.com/dsong-lab/spDecon/blob/main/tutorials/06_joint_multiomics.ipynb>`_

Run a notebook with your data
-----------------------------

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

The figures at the beginning of each notebook illustrate an analysis from the study.
Running the cells generates new results from your data. For the diagnostics and
evaluation tables that accompany the study figures, see the `reproduction record
<https://github.com/dsong-lab/spDecon/blob/main/reproduction/README.md>`_.

.. toctree::
   :hidden:
   :maxdepth: 1

   01 Reference-free <notebooks/01_reference_free>
   02 Reference-based <notebooks/02_reference_based>
   03 Histology-guided <notebooks/03_histology>
   04 Cross-modality <notebooks/04_cross_modality>
   05 Joint multi-sample <notebooks/05_multisample>
   06 Joint multi-omics <notebooks/06_joint_multiomics>
