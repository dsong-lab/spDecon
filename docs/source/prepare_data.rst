Prepare your data
=================

Start by checking where your counts, spot coordinates, and sample labels are stored.
The six notebooks in :doc:`tutorial` show how to load these inputs and fit each model.
To try spDecon before preparing your own files, start with :doc:`quickstart`.

.. _anndata-input:

AnnData fields
--------------

Use one ``AnnData`` object per assay, with **one row per spatial location and one
column per feature**. A location can be a measured capture spot or a pseudo-spot
constructed by pooling cells. Give each spot and each feature a unique ID. In the table
below, ``N`` is the number of locations and ``G`` is the number of features.

.. list-table:: Input fields
   :header-rows: 1
   :widths: 32 18 50

   * - Field
     - Shape
     - Contents
   * - ``adata.X``
     - ``N × G``
     - Raw RNA counts or the nonnegative measurements specified for your assay. Every
       spot must have a positive total signal.
   * - ``adata.obs_names`` / ``adata.var_names``
     - ``N`` / ``G``
     - Spot IDs in row order and gene or protein names in column order.
   * - ``adata.obsm["spatial"]``
     - ``N × 2``
     - Coordinates used to identify neighboring spots. Use a consistent coordinate
       system within each section.
   * - ``adata.obs["section_id"]``
     - ``N``
     - A distinct ID for each physical section. All spots in one section share its ID
       so that the graph connects neighbors only within that section.
   * - Design columns in ``adata.obs``
     - ``N`` each
     - For multi-sample analyses, the categorical labels specified in ``effects``, such
       as sample, donor, or visit. The colorectal cancer (CRC) example uses
       ``subject_id`` and ``condition``.
   * - ``adata.obsm["morphology"]``
     - ``N × 32``
     - For histology-guided analyses, the frequencies of 16 visual words from each of
       the HIPT and UNI encoders. Each 16-column block sums to 0.5.

**Read an existing file**

The example below assumes that ``adata.X`` contains raw counts. If you have already
normalized or log-transformed ``X``, read the original counts from the layer where you
saved them. For a layer named ``counts``, use ``counts = adata.to_df(layer="counts")``
in place of ``counts = adata.to_df()``.

.. code-block:: python

   import anndata as ad
   import numpy as np

   adata = ad.read_h5ad("sample.h5ad")
   counts = adata.to_df()  # labeled spots × features, from adata.X
   y = np.array(counts, dtype=float, order="F")
   xy = adata.obsm["spatial"]

Fit the RNA model to raw counts. The ``to_df`` method preserves the order of spots and
features and converts sparse input to a dense DataFrame. For large datasets, check that
you have enough memory for the dense matrix before converting it. See the `AnnData
conversion documentation
<https://anndata.readthedocs.io/en/stable/generated/anndata.AnnData.to_df.html>`_.

**Create an object from CSV files**

If you are starting from CSV files, list spot IDs in the first column of both files.
The remaining columns of ``counts.csv`` contain one gene each, and ``coordinates.csv``
contains the ``x`` and ``y`` coordinates. The example reorders the coordinates to match
the count matrix.

.. code-block:: python

   import anndata as ad
   import pandas as pd

   counts = pd.read_csv("counts.csv", index_col=0)
   coordinates = pd.read_csv("coordinates.csv", index_col=0).loc[counts.index]
   adata = ad.AnnData(counts)
   adata.obsm["spatial"] = coordinates[["x", "y"]].to_numpy()
   adata.obs["section_id"] = "section_1"
   adata.write_h5ad("sample.h5ad")

This example saves the result as ``sample.h5ad``. Use that filename when you open the
file in a tutorial, or rename it to match the notebook's input.

Reference profiles
------------------

If you have annotated single cells, start with a cells-by-genes AnnData object
containing raw counts and a cell-type label for every cell in ``obs``. The
:doc:`reference-based tutorial <notebooks/02_reference_based>` builds one profile per
cell type, selects up to 50 markers per type with COSG, and combines the selected genes
into a single panel. It orders the genes to match the target and saves the profiles in
``reference.h5ad``.

By default, each cell contributes equally to the shape of its cell-type profile, as in
the study. To use the arithmetic mean of the raw counts instead, set
``BALANCE_REFERENCE=False``. Both methods preserve the per-cell signal needed to
estimate cell fractions. If you already have a reference with cell types in rows and
genes in columns, set ``BUILD_REFERENCE=False`` to load it directly.

Registered images and morphology
--------------------------------

To extract morphology features, pass a registered H&E image and the spot centers to
``extract_histology``. Express the centers and capture radius (``radius_pixels``) in
pixels of the original image. Specify the image resolution in micrometers per pixel
(``microns_per_pixel``).

The array coordinates used to build the spatial graph may differ from the pixel
coordinates used to extract image patches. You can store the latter separately in
``adata.obsm["spatial_image"]``. Once you have aligned the extracted features by spot
ID, store them in ``adata.obsm["morphology"]``. The :doc:`histology tutorial
<notebooks/03_histology>` shows how to run both encoders.

Multiple sections
-----------------

Use the same gene panel for every section and make spot IDs unique across sections.
Combine the sections by stacking their rows. In ``adata.obs``, record the physical
section for each spot in ``section_id`` and add a column for each grouping variable in
your design.

Pass ``adata.obs`` as ``metadata`` and use ``effects`` to specify which groups can have
different profiles. For example, the CRC study allows profiles to vary across patients
and across conditions within each patient. See :ref:`Choose a multi-sample design
<joint-design-tutorial>` for examples of both single-level and nested designs.

Paired assays and feature links
-------------------------------

Paired assays can measure different features, but each row must refer to the same spot
in both assays. Check that the two objects have the same set of unique spot IDs. Then
reorder the protein measurements to match the RNA measurements with ``protein_adata =
protein_adata[rna_adata.obs_names].copy()``.

Store the aligned objects together, for example as ``assays = {"RNA": rna_adata,
"protein": protein_adata}``. For a joint fit, ``links`` identifies the RNA and protein
features that correspond to one another. Features without a match still contribute to
the fit. In :doc:`Tutorial 06 <notebooks/06_joint_multiomics>`, set ``ETA=0`` to skip
``feature_links.csv`` and estimate shared spot weights without feature links.

.. _joint-design-tutorial:

Choose a multi-sample design
----------------------------

Use ``effects`` to describe how you expect molecular profiles to vary across groups. To
estimate a separate deviation from the shared profile for each sample, specify a single
effect.

.. code-block:: python

   effects = {"sample": {"column": "sample_id", "penalty": 10.}}

If the same donors were measured at several visits, use two nested effects. The first
captures differences among donors. The second captures differences among visits within
each donor.

.. code-block:: python

   effects = {
       "donor": {"column": "donor_id", "penalty": 10.},
       "visit": {"column": "timepoint", "parent": "donor", "penalty": 20.},
   }

Pass the dictionary to ``fit_multisample(..., effects=effects)``. Each ``column``
refers to a field in your metadata. The ``parent`` value names another effect in the
dictionary. In this example, visits labeled ``early`` in two donors have separate
deviations because each visit belongs to a different donor.

spDecon supports one grouping level or two nested levels. The :doc:`multi-sample
notebook <notebooks/05_multisample>` shows how to fit the model to your own sections.
See :doc:`api` for output labels, centering constraints, and the JSON format for
command-line analyses.

Once your data are ready, choose a workflow in :doc:`tutorial`.
