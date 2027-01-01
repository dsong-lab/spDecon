Overview
========

spDecon identifies recurring patterns of gene expression or protein abundance across a
tissue. At each spot, it estimates how much each pattern contributes to the measured
signal.

.. container:: hero

   **Do you have a single-cell reference?**

   With a reference, you can estimate how much of the RNA signal at each spot comes from
   each known cell type. Without a reference, spDecon learns the expression patterns
   directly from your data and maps where each pattern is most prominent.

   You can also use tissue images to guide the analysis, study several sections together,
   or compare and integrate paired RNA and protein data.

.. figure:: _static/figures/Figure_1_decon.png
   :alt: Overview of spDecon: reference-free, reference-based, histology-guided, multi-sample and multi-omics deconvolution.
   :width: 100%
   :target: _static/figures/Figure_1_decon.png

   Click the figure to view it at full resolution.

The workflows share a Poisson model that describes each spot as a mixture of molecular
profiles. Generalized Kullback–Leibler (KL) divergence measures how well the mixture
fits the data. Spatial regularization encourages nearby spots to have similar component
weights.

To try spDecon, follow the :doc:`installation instructions <installation>` and run the
example in :doc:`quickstart`. To analyze your own data, start with :doc:`prepare_data`
and choose one of the six workflows in :doc:`tutorial`.

.. list-table:: Choose an analysis
   :header-rows: 1
   :widths: 25 43 32

   * - Analysis
     - Analysis goal
     - Tutorial
   * - Reference-free
     - Discover expression patterns without a reference and map their contributions
       across the tissue.
     - :doc:`Discover spatial components <notebooks/01_reference_free>`
   * - Reference-based
     - Estimate how much signal each cell type contributes using annotated reference
       cells or cell-type profiles.
     - :doc:`Use a fixed reference <notebooks/02_reference_based>`
   * - Histology-guided
     - Use a registered H&E image to guide the RNA fit and see how the resulting maps
       change.
     - :doc:`Incorporate tissue morphology <notebooks/03_histology>`
   * - Cross-modality comparison
     - Find out whether RNA and protein measurements reveal similar spatial patterns
       when analyzed separately.
     - :doc:`Compare independent fits <notebooks/04_cross_modality>`
   * - Joint multi-sample
     - Identify profiles shared across tissue sections and estimate how they vary among
       samples or within donors.
     - :doc:`Analyze multiple sections <notebooks/05_multisample>`
   * - Joint multi-omics
     - Use paired RNA and protein measurements to estimate a single set of component
       weights at each spot.
     - :doc:`Fit paired assays jointly <notebooks/06_joint_multiomics>`

The source code and notebooks are available at `dsong-lab/spDecon
<https://github.com/dsong-lab/spDecon>`_ under the `MIT License
<https://github.com/dsong-lab/spDecon/blob/main/LICENSE>`_.

.. toctree::
   :hidden:
   :maxdepth: 2

   Overview <self>
   installation
   quickstart
   prepare_data
   tutorial
   notebooks
   model
   api
