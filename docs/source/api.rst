API / CLI
=========

Inputs
------

The tutorials use AnnData to keep measurements, coordinates and metadata in the same
spot order. See :ref:`AnnData fields <anndata-input>` for the required fields and
instructions for loading ``.h5ad`` files or converting CSV files.

If ``adata.X`` contains raw counts, read them with ``adata.to_df()``. If the raw counts
are in a layer, use ``adata.to_df(layer="counts")``. For reference-free fitting,
convert the DataFrame to a NumPy array with ``.to_numpy(dtype=float)`` before
calibration. Read coordinates from ``adata.obsm["spatial"]`` and sample metadata
from ``adata.obs``.

Use one row per spot and one column per feature. Supply raw RNA counts or the
nonnegative measurements prepared for your assay. Each spot must have a positive total
signal. Keep log-transformed RNA values out of the fit.

For CSV input, put spot IDs in the first column of both the count and coordinate
tables. The coordinate table must contain the same spot IDs and coordinate columns
``x,y``. A reference table has one row per cell type. Align its feature columns to the
count table by name and order before fitting.

When you supply pandas objects, keep spot IDs unique and in the same order across
measurements, coordinates, section labels and initial weights. For fixed-reference
fits, the columns of any initial weight DataFrame must also follow the cell types
in the reference index. If you supply gene IDs explicitly to ``fit_reference``,
they must match the corresponding DataFrame columns in order.

Core reference-free command
---------------------------

.. code-block:: bash

   python run_spdecon.py core \
     --counts X.csv --coordinates coords.csv \
     --k 11 --device auto --seeds 1 3 5 --deterministic --output runs/example

Choose an output directory that does not yet exist. For multiple sections, include the
physical section ID in the ``block`` column of the coordinate CSV to keep neighbors
within each section.

The command fits three initial models, aligns their components and averages the weights
and profiles to form a consensus. It then refines both matrices using generalized
Kullback–Leibler (KL) divergence and a spatial total variation (TV) penalty.

The CLI saves the fitted matrices, the settings, the optimization history and
convergence diagnostics for each run.

By default, spDecon calibrates the spatial penalty using the consensus from seed 1. Use
``--spatial-weight 0`` to fit the model using counts alone. With ``--device auto``,
spDecon uses CUDA when available and falls back to the CPU. Set ``--device cpu`` to run
initialization, calibration and refinement on the CPU.

Bulk deconvolution without coordinates
--------------------------------------

For bulk RNA data, supply a CSV of raw counts with one row per sample and one column
per gene. Set ``--spatial-weight 0`` and omit the coordinates to skip graph
construction.

.. code-block:: bash

   python run_spdecon.py core \
     --counts bulk_counts.csv --k 3 --spatial-weight 0 \
     --device cpu --seeds 1 --output runs/bulk_cpu

The reference-free model uses the same three initialization branches and estimates each
component's share of the fitted signal in each sample. Assigning cell-type labels to
these components requires additional evidence.

If you already have a reference, supply a CSV with one row per cell type and the same
genes in the same order as the bulk count table.

.. code-block:: bash

   python run_spdecon.py reference \
     --counts bulk_counts.csv --reference reference.csv \
     --device cpu --output runs/bulk_reference_cpu

The ``reference`` command saves the fitted signal weights in ``P.csv``. To estimate
cell fractions, use the per-cell yields from the original reference as described under
`Fixed-reference RNA`_.

Model entry points
------------------

.. list-table:: Public functions
   :header-rows: 1
   :widths: 42 58

   * - Function
     - Purpose
   * - ``spDecon.consensus.build_consensus``
     - Fit three initial models, align their profiles and average them equally
   * - ``spDecon.spatial.spatial_graph`` / ``calibrate`` / ``refine``
     - Build the graph, calibrate the spatial penalty without labels and refine the fit
   * - ``spDecon.reference_spatial.fit``
     - Estimate RNA contributions from fixed cell-type profiles on the CPU
   * - ``spDecon.reference.fit_reference`` / ``cell_fractions``
     - Estimate weights for fixed profiles and convert them to cell fractions using
       reference yields
   * - ``spDecon.reference.fit_reference_consensus``
     - Fit the fixed-reference ATAC model from three initializations
   * - ``spDecon.image_features.extract_histology``
     - Convert registered H&E images to 32 morphology features per spot using HIPT and
       UNI
   * - ``spDecon.histology.fit_histology``
     - Fit RNA and morphology jointly and use image similarity to guide smoothing
   * - ``spDecon.multisample.fit_multisample``
     - Estimate shared profiles and deviations for one grouping level or two nested
       levels
   * - ``spDecon.multiomics.fit_multiomics``
     - Estimate shared component weights across assays with learned or fixed profiles
   * - ``spDecon.reproducibility.set_seed``
     - Set random seeds and optionally request deterministic execution

The :doc:`tutorials <tutorial>` show how to arrange your inputs, choose model settings,
and interpret the results. Histology, multi-sample and multi-omics fits return a
``JointFit`` object. Its ``proportions`` and ``profiles`` fields contain the fitted
matrices. Use ``history`` and ``diagnostics`` to assess convergence and ``extra`` to
access outputs specific to each model.

Reference-free fitting
----------------------

Choose the number of components ``K`` and prepare an AnnData object with counts,
coordinates and section labels. This example assumes raw counts in ``adata.X``. For
counts stored in a layer, use ``adata.to_df(layer="counts")`` instead of
``adata.to_df()``.

.. code-block:: python

   from spDecon.config import SolverConfig
   from spDecon.consensus import build_consensus
   from spDecon.spatial import spatial_graph, calibrate, refine

   y = adata.to_df().to_numpy(dtype=float)
   xy = adata.obsm["spatial"]
   sections = adata.obs["section_id"].to_numpy()

   device = "auto"  # or "cpu" / "cuda"
   initial = build_consensus(y, n_components=K, random_state=1,
                             solver_config=SolverConfig(device=device, random_state=1))
   i, j, weights, info = spatial_graph(xy, sections)
   calibration = calibrate(
       y, initial.consensus_proportions, initial.consensus_profiles,
       i, j, weights, device=device)
   result = refine(
       y, initial.consensus_proportions, initial.consensus_profiles,
       i, j, weights, strength=calibration["spatial_weight"], seed=1, device=device)

The :doc:`reference-free tutorial <notebooks/01_reference_free>` gives a complete
AnnData example. See :doc:`prepare_data` for input requirements.

``y``, ``n_components``
   Supply a dense ``N × G`` matrix of raw measurements, with one row per spot and one
   column per feature. Set ``n_components`` to the number of components to learn
   (``K``).
``random_state``, ``solver_config``
   Use ``random_state`` to set the initialization seed. An optional
   ``spDecon.config.SolverConfig`` controls the three initial fits. The defaults allow
   up to 500 outer iterations, with a relative tolerance of ``1e-6`` and KKT tolerances
   of ``1e-4`` for both weights and profiles. The refinement step has its own settings.
``device``
   Set ``SolverConfig.device`` for the initial fits and pass the same value to
   ``calibrate`` and ``refine``. All three default to ``"auto"``.
``xy``, ``sections``
   Supply an ``N × 2`` coordinate matrix and one physical section ID per spot.
   ``spatial_graph`` returns two arrays of edge endpoints, the edge weights and a
   summary of the graph.
``strength``, ``seed``
   Set the spatial penalty coefficient and the seed for refinement. A strength of zero
   disables TV. To compare seeds, run ``calibrate`` once on the unrefined consensus
   from seed 1 and reuse that coefficient for every fit. Calibration requires no
   labels.

``build_consensus`` returns the initial spot weights (``consensus_proportions``, ``N ×
K``), component profiles (``consensus_profiles``, ``K × G``), individual fits and
diagnostics. ``refine`` returns an object with ``proportions``, ``profiles``,
``history`` and ``diagnostics``. For the independent RNA and protein comparison in the
RCC study, fit each assay separately, then match components across assays.

For a single assay, save the weights and profiles in the input AnnData object.

.. code-block:: python

   adata.obsm["spDecon"] = result.proportions     # N × K molecular weights
   adata.varm["spDecon_profiles"] = result.profiles.T  # G × K
   adata.uns["spDecon_components"] = [
       f"C{k+1}" for k in range(result.proportions.shape[1])]
   adata.write_h5ad("sample_spdecon.h5ad")

Each row of the weight matrix sums to one. Each entry gives a component's share of the
fitted signal at that spot. If you also estimate cell fractions from a reference, store
them separately in ``adata.obsm["spDecon_cell_fractions"]``. The sections below
describe how to store profiles for multiple samples or paired assays, where the
dimensions differ from the single-assay example.

Fixed-reference RNA
-------------------

This example assumes that ``adata.X`` contains raw counts for the genes selected for
fitting and that every selected gene occurs in ``reference_adata``. The slice below
puts the reference genes in the same order as the target genes. Build the graph
using the target coordinates and section labels in that same spot order.

.. code-block:: python

   import pandas as pd
   from spDecon.reference_spatial import fit
   from spDecon.reference import cell_fractions
   from spDecon.spatial import spatial_graph

   x = adata.to_df()
   reference = reference_adata[:, adata.var_names].to_df()
   i, j, weights, _ = spatial_graph(adata.obsm["spatial"], adata.obs["section_id"])
   p, b, history, diagnostics = fit(
       x, reference, i, j, weights, strength=0.,
       max_steps=100000, tolerance=1e-10, verbose=True)
   signal = pd.DataFrame(p, index=x.index, columns=reference.index)
   yields = reference.sum(axis=1)
   fractions = cell_fractions(signal, yields)

``reference``
   Supply a ``K × G`` matrix of unnormalized per-cell signals, with one row per cell
   type. Use arithmetic means of raw counts or the cell-balanced profiles from the
   study. The solver normalizes each row internally. Retain the original row sums on
   the fitted gene panel for conversion to cell fractions.
``i``, ``j``, ``weights``, ``strength``
   The arrays ``i`` and ``j`` specify the endpoints of each edge. The array ``weights``
   gives the edge weights. The main RNA reference analysis sets ``strength=0``, which
   disables the spatial penalty.
``max_steps``, ``tolerance``
   These set the iteration limit and conditional KKT tolerance. The defaults are
   ``3000`` and ``1e-6``. To match the reference-based tutorial, use ``100000`` and
   ``1e-10`` as shown above.

The CPU solver returns ``(p, b, history, diagnostics)``. Each entry in ``p`` estimates
a cell type's share of the fitted RNA signal at a spot. The rows of ``b`` are the
normalized reference profiles. To estimate cell fractions, ``cell_fractions`` divides
each weight by the corresponding per-cell yield and rescales the fractions at each spot
to sum to one. Save the two estimates separately with ``adata.obsm["spDecon"] = p`` and
``adata.obsm["spDecon_cell_fractions"] = fractions``.

With a weight DataFrame and a yield Series, ``cell_fractions`` checks that the
column labels and Series index contain the same unique cell types in the same
order. A mismatch raises ``ValueError``. If the types agree but their order
differs, use ``yields.loc[signal.columns]`` to put the yields in weight order.
If either input is an unlabeled array, the function pairs values by position.
It returns a NumPy array in the original spot and cell-type order.

The :doc:`reference-based tutorial <notebooks/02_reference_based>` shows how to build
and export ``reference_adata`` from annotated single-cell counts. Compute profiles on
the full set of shared genes using ``prepare_reference(..., balanced=True)`` for
cell-balanced profiles or ``False`` for arithmetic means. Then restrict both matrices
to the union of up to 50 COSG markers per cell type.

Histology-guided fitting
------------------------

Use ``extract_histology`` to convert a registered H&E image into a matrix of morphology
features (``Q``), with one row per spot. The function uses both HIPT and UNI
embeddings. Pass ``Q``, raw RNA counts and spatial coordinates to ``fit_histology`` to
estimate component weights jointly.

Prepare the encoders
~~~~~~~~~~~~~~~~~~~~

spDecon includes the feature extraction code. For the GPU setup, run the following
commands from the repository root to install the optional image dependencies, create a
directory for HIPT weights and sign in to Hugging Face.

.. code-block:: bash

   python -m pip install -r requirements-histology.lock.txt
   mkdir -p checkpoints/hipt
   hf auth login

For CPU-only installations, follow the image dependency instructions in
:doc:`installation`.

Download ``vit256_small_dino.pth`` and ``vit4k_xs_dino.pth`` from the `official HIPT
repository <https://github.com/mahmoodlab/HIPT>`_ and save both files in
``checkpoints/hipt/``. Request access to `UNI <https://huggingface.co/MahmoodLab/UNI>`_
with the same account you use for ``hf auth login``. The extractor reads the HIPT
checkpoints and uses the Hugging Face cache, so you can keep access tokens out of the
notebook.

Extract embeddings and build Q
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For one section, store raw RNA counts in ``adata.X`` and the coordinates used to build
the spatial graph in ``adata.obsm["spatial"]``.

For image extraction, put spot IDs in the first column of ``image_spots.csv`` and spot
centers in columns ``x`` and ``y``. Use pixel coordinates on the original RGB H&E
image, with x increasing to the right and y increasing downward. Save the image
resolution in ``microns_per_pixel.txt`` and the capture radius in
``radius_pixels.txt``. Each file should contain a single number measured at the
original image resolution.

.. code-block:: python

   from pathlib import Path
   import anndata as ad
   import pandas as pd
   from spDecon.image_features import extract_histology

   adata = ad.read_h5ad("sample_counts.h5ad")
   image_spots = pd.read_csv("image_spots.csv", index_col=0).loc[adata.obs_names]
   q_frame = extract_histology(
       "he.jpg", image_spots,
       microns_per_pixel=float(Path("microns_per_pixel.txt").read_text()),
       radius_pixels=float(Path("radius_pixels.txt").read_text()),
       checkpoint_dir="checkpoints/hipt",
       output="outputs/sample_features", device="auto")
   adata.obsm["morphology"] = q_frame.loc[adata.obs_names].to_numpy()
   adata.obs["section_id"] = "sample"

Choose a new output directory. The extractor rescales the image and capture geometry to
0.5 µm per pixel and saves the HIPT and UNI embedding maps. For each encoder, it uses
principal component analysis (PCA) to retain 99% of the variance and learns a
dictionary of 16 visual words. It then computes the frequency of each word within each
spot's capture area.

The two sets of frequencies contribute equally to ``Q``. This nonnegative ``N × 32``
matrix has rows that sum to one. Use it for deconvolution because the intermediate
embeddings and PCA scores can contain negative values. Only image features enter the
calculation of ``Q``. RNA counts and pathology labels play no role in this step.

The extractor saves the following files in the output directory.

* ``embeddings-hist-vit.pickle`` and ``embeddings-hist-uni.pickle`` contain the two
  embedding maps.
* ``hipt_pca99.npy`` and ``uni_pca99.npy`` contain the PCA scores. The corresponding
  ``*_pca_transform.npz`` and ``*_dictionary.npz`` files store the transformations and
  visual dictionaries.
* ``morphology.npz`` stores ``Q`` and spot IDs (``spots``). ``morphology.csv`` contains
  the same features in tabular form. ``provenance.json`` records the image geometry and
  extraction settings.

To reuse the features in a later session, load the saved matrix and align its rows to
the AnnData object by spot ID.

.. code-block:: python

   import numpy as np

   with np.load("outputs/sample_features/morphology.npz") as features:
       q_frame = pd.DataFrame(features["Q"], index=features["spots"])
   adata.obsm["morphology"] = q_frame.loc[adata.obs_names].to_numpy()

Fit and save the paired models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same AnnData object for both fits. The G2 study used ``K=6``. Choose a
component count appropriate for your data.

.. code-block:: python

   from spDecon.histology import fit_histology
   from spDecon.consensus import build_consensus

   K = 6
   counts = adata.to_df()
   initial = build_consensus(counts.to_numpy(), K, random_state=0)
   shared = dict(
       initial_proportions=initial.consensus_proportions,
       initial_profiles=initial.consensus_profiles,
       sections=adata.obs["section_id"].to_numpy(), random_state=0,
       device="auto", max_iter=20000)
   result = fit_histology(
       counts, adata.obsm["morphology"], adata.obsm["spatial"], K,
       image_weight=None, spatial_weight=None,
       **shared)
   rna_only = fit_histology(
       counts, None, adata.obsm["spatial"], K,
       spatial_weight=result.diagnostics["spatial_weight"], **shared)
   adata.obsm["spDecon_HE"] = result.proportions
   adata.obsm["spDecon_RNA"] = rna_only.proportions
   adata.varm["spDecon_HE_profiles"] = result.profiles.T
   adata.write_h5ad("sample_spdecon.h5ad")

Both fits start from the same RNA consensus before spatial refinement. The H&E fit
calibrates its coefficients using the supplied morphology features. The RNA-only fit
reuses the same spatial coefficient. Only the H&E fit adjusts the edge weights for
image similarity. Recalibrate if you replace ``Q``. Check ``result.diagnostics`` and
``rna_only.diagnostics`` for convergence and the final objective value of each fit.

``morphology``
   Supply an ``N × 32`` matrix of HIPT and UNI frequencies. Each block of 16 features
   sums to 0.5 per spot. Passing ``None`` selects the RNA-only control and sets the
   image reconstruction weight to zero.
``image_weight``, ``spatial_weight``
   These coefficients control morphology reconstruction and spatial TV, respectively.
   Set either to ``None`` to calibrate it near the initial RNA consensus at ``0.9 P0 +
   0.1/K``. Calibration weights both image reconstruction and coordinate TV by
   exposure, with multipliers of 0.30 and 0.05, respectively. The H&E fit uses the same
   morphology matrix for calibration, reconstruction and the image similarity gate.
``image_gate``
   With the default setting (``True``), smoothing is weaker between spots with
   dissimilar morphology. Set ``False`` to smooth by coordinates alone.
``initial_proportions``, ``initial_profiles``
   Supply the same initial weights (``N × K``) and profiles (``K × G``) from the
   unrefined consensus for both fits. If you omit both arguments, the function computes
   the consensus internally.

The H&E fit returns component weights (``N × K``) and RNA profiles (``K × G``). The
morphology profiles (``K × 32``) are available in
``result.extra["morphology_profiles"]``.

The :doc:`histology tutorial <notebooks/03_histology>` shows how to fit both models
using a registered H&E image or precomputed morphology features. It pairs components
by RNA profile similarity and plots RNA-only and RNA + H&E maps side by side on a
shared scale. Both weight matrices retain their original column order. The G2 figures
illustrate a previous analysis. Running the notebook generates new results from your
own inputs.

Joint multi-sample fitting
--------------------------

Use ``fit_multisample`` when several sections share a feature panel and you want to
estimate both shared and group-specific component profiles. The ``effects`` dictionary
defines how profiles can vary. Each key names an effect, ``column`` identifies its
labels in ``adata.obs``, and ``penalty`` controls how strongly the model shrinks
deviations toward the shared profile or the profile of the parent group.

Use **one grouping level** to let each sample deviate from the shared profile.

.. code-block:: python

   effects = {
       "sample": {"column": "sample_id", "penalty": 10.},
   }

Use **two nested levels** to model visits within donors. In this example, ``visit`` is
the name of the effect and ``timepoint`` is the column in ``adata.obs``. Adjust the
column names to match your metadata before fitting.

.. code-block:: python

   from spDecon.multisample import fit_multisample

   effects = {
       "donor": {"column": "donor_id", "penalty": 10.},
       "visit": {"column": "timepoint", "parent": "donor", "penalty": 20.},
   }
   result = fit_multisample(
       adata.to_df(), adata.obs, K, effects=effects,
       coordinates=adata.obsm["spatial"], spatial_weight=.05,
       random_state=0, device="auto", max_iter=40000)

``metadata``
   Supply a table with one row per spot in the same order as the count matrix. Include
   ``section_id`` and every column named in ``effects``. Each physical section must
   belong to one profile group. Sections in the same group share profiles and retain
   separate spatial graphs.
``effects``
   Specify one effect or a parent and a nested child. Each effect name must begin with
   a letter and contain only letters, digits or underscores. Each entry requires a
   nonempty metadata column name (``column``) and a finite, nonnegative ``penalty``.
   For a nested design, use two distinct columns and set ``parent`` to the key of the
   parent effect. You can list the effects in either order.
``penalty``
   A larger penalty shrinks deviations more strongly. Zero removes the penalty for that
   level. The model scales penalties by the numbers of features and components and
   weights parents equally. The CRC study used 10 and 20. Choose penalties appropriate
   for your own data.
``parent``
   Each combination of parent and child labels defines a group. For example, visit
   ``early`` in donor D1 and visit ``early`` in donor D2 have separate deviations.
   Child deviations average to zero within each parent. A donor with only one observed
   visit therefore has a visit deviation of zero by construction. The interface
   supports up to two nested levels. Crossed effects, continuous covariates and deeper
   hierarchies are unsupported.
``edges``, ``coordinates``, ``spatial_weight``
   For spatial smoothing, pass an ``E × 2`` array of integer edge indices or provide
   coordinates to build a graph within each section. Indices refer to the current spot
   order. Both endpoints of each edge must have the same ``section_id``. Set
   ``spatial_weight`` to control smoothing.

The same approach applies to samples nested within batches or conditions nested within
patients. The CRC study used the following patient and condition effects.

.. code-block:: python

   effects = {
       "patient": {"column": "subject_id", "penalty": 10.},
       "condition": {"column": "condition", "parent": "patient", "penalty": 20.},
   }

The :doc:`multi-sample tutorial <notebooks/05_multisample>` shows how to adapt the
design to your sections. For paired assays with different feature panels,
``fit_multiomics`` estimates shared spot weights and uses ``links`` to couple the
profiles of corresponding features across assays.

Outputs and effect labels
~~~~~~~~~~~~~~~~~~~~~~~~~

``result.proportions`` contains one vector of component weights per spot (``N × K``).
``result.profiles`` contains the fitted profiles for each group (``n_groups × K × G``),
and ``result.extra["shared_profiles"]`` contains the shared profiles (``K × G``).

For each effect, use the following fields in ``result.extra`` to match the deviations
to the input metadata.

* ``effect_delta_<name>`` gives the profile deviations for each level of the effect
  (``n_levels × K × G``).
* ``effect_labels_<name>`` and ``effect_columns_<name>`` identify the labels and column
  names in the same order as the deviations. Each nested group has both a parent and a
  child label.
* ``effect_index_<name>`` maps each input spot to a row of the deviation array.

The loop below reads the effects from parent to child in the order given by
``effect_names``. It works with any effect names.

.. code-block:: python

   import pandas as pd

   deviations = {
       name: result.extra[f"effect_delta_{name}"]
       for name in result.extra["effect_names"]
   }
   for name, delta in deviations.items():
       levels = pd.DataFrame(
           result.extra[f"effect_labels_{name}"],
           columns=result.extra[f"effect_columns_{name}"])
       print(name, delta.shape)
       print(levels)

Check ``result.diagnostics["effects"]`` for the design used in the fit and
``result.diagnostics["effect_penalties"]`` for each effect's contribution to the
objective. To store shared profiles in AnnData, assign ``adata.varm["spDecon_profiles"]
= result.extra["shared_profiles"].T``.

Command line
~~~~~~~~~~~~

Save the donor and visit design as ``effects.json``. JSON requires a digit after the
decimal point, so write Python's ``10.`` as ``10.0``.

.. code-block:: json

   {
     "donor": {"column": "donor_id", "penalty": 10.0},
     "visit": {"column": "timepoint", "parent": "donor", "penalty": 20.0}
   }

.. code-block:: bash

   python run_spdecon.py multisample \
     --counts counts.csv --metadata metadata.csv --effects effects.json \
     --k 10 --device auto --output runs/joint

Put spot IDs in the first column of the metadata CSV. Include ``section_id``, the
design columns and coordinates ``x`` and ``y``. You can omit coordinates if you supply
an edge file with ``--edges`` or set ``--spatial-weight 0``.

The CLI writes the spot weights to ``P.csv`` and saves a profile table for each group.
It also saves the deviations in ``fit.npz`` and their labels in
``effect_<name>_levels.csv``. Load the arrays with ``allow_pickle=False``.

Compatibility
~~~~~~~~~~~~~

Existing calls using ``group_by``, ``subject_column``, ``eta_subject`` and
``eta_condition`` still work. Use either these arguments or ``effects`` in a given
call. The CRC design above gives the same objective and updates as
``group_by=["subject_id", "condition"]``, ``subject_column="subject_id"``,
``eta_subject=10.`` and ``eta_condition=20.``. The output aliases ``delta_subject`` and
``delta_condition`` remain available. New code can use the named outputs described
above.

Joint multi-omics fitting
-------------------------

Use ``fit_multiomics`` to estimate one set of component weights for paired assays
measured at the same spots. This example assumes that ``assays`` maps ``"RNA"`` and
``"protein"`` to AnnData objects with matching spot order and the prepared measurements
in ``X``. Choose ``K`` for your data. Supply ``feature_links.csv`` when ``eta > 0``
or set ``eta=0`` to skip the file.

.. code-block:: python

   import pandas as pd
   from spDecon.multiomics import fit_multiomics

   modalities = {name: assay.to_df() for name, assay in assays.items()}
   eta = 10.
   links = None
   if eta > 0:
       pairs = pd.read_csv("feature_links.csv", dtype=str)
       links = {name: pairs[name].tolist() for name in assays}
   result = fit_multiomics(
       modalities, n_components=K, links=links,
       coordinates=assays["RNA"].obsm["spatial"],
       sections=assays["RNA"].obs["section_id"].to_numpy(),
       eta=eta, spatial_weight=.05, random_state=0, device="auto")

``modalities``
   Supply one ``N × G_assay`` matrix per assay in a dictionary. The assays may have
   different features but must have identical spot IDs in the same order. DataFrames
   preserve both the spot IDs and the feature names.
``links``
   Provide a list of corresponding features for each assay. The lists must have equal
   lengths and follow the same order. Use column names for DataFrames and zero-based
   column indices for NumPy arrays. Each row of ``feature_links.csv`` pairs one RNA
   feature with one protein feature. Each linked feature must have a positive total
   signal and may occur in only one pair. Unlinked features still contribute to the
   fit.
``eta``
   This penalty controls how closely the profiles of linked features agree across
   assays. The default is ``10`` when the model learns the profiles. Larger values
   encourage closer agreement. With ``eta=0``, you can omit the links. The assays still
   share component weights.
``assay_weights``
   If supplied, list positive weights in the order of the assays in the dictionary. By
   default, the model rescales the measurements so that each assay contributes the same
   total signal. A pandas Series must use the assay names as its index in dictionary
   order.
``references``
   To use fixed profiles, supply one reference table per assay in a dictionary. Keep
   the same cell types in the same order across tables and align each table's features
   to its assay. Set ``eta`` to ``0`` or ``None`` because the model estimates no
   profile deviations in this mode.

``result.proportions`` contains the shared spot weights (``N × K``).
``result.profiles`` contains the profiles for all assays side by side. Use
``result.extra["assays"]`` and ``result.extra["feature_offsets"]`` to identify each
block and save it in the corresponding AnnData object.

.. code-block:: python

   offsets = result.extra["feature_offsets"]
   for m, name in enumerate(result.extra["assays"]):
       assays[name].obsm["spDecon"] = result.proportions
       assays[name].varm["spDecon_profiles"] = result.profiles[:, offsets[m]:offsets[m+1]].T

Each profile sums to one across all assays combined. The sum within one block gives
that assay's share of the component profile. If you supply spatial edges, index them
using the common spot order. Otherwise, the model builds the graph from ``coordinates``
and ``sections``.

Joint optimization controls
---------------------------

The following settings control initialization and optimization in ``fit_histology``,
``fit_multisample`` and ``fit_multiomics``.

.. list-table:: Optimization parameters
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Default
     - Meaning
   * - ``max_iter``
     - ``20000``
     - Maximum number of iterations. The CRC study allowed up to ``40000``.
   * - ``tolerance``
     - ``1e-4``
     - Upper limit on the KKT residual for convergence.
   * - ``relative_tolerance``
     - ``1e-7``
     - Tolerance for relative changes in the objective. Histology uses ``1e-6`` by
       default.
   * - ``check_every``
     - ``25``
     - Iterations between convergence checks. Histology uses ``10`` by default.
   * - ``minimum_iterations``
     - ``25``
     - Earliest iteration at which the fit can converge. Histology uses ``20`` by
       default.
   * - ``random_state``
     - ``1``
     - Random seed for initialization.
   * - ``device``
     - ``"auto"``
     - Use a CUDA GPU when available and the CPU otherwise. The reference-free workflow
       also supports either device for initialization, calibration and refinement.

Progress output
---------------

By default, spDecon identifies each initialization branch as it starts. During fitting,
it reports the objective, KKT residuals and elapsed time at regular intervals. The
final message indicates whether the solver converged or reached the iteration limit.
The separate ATAC reference wrapper reports when fitting starts and how it ends.

Set ``verbose=False`` to silence a fitting call or use ``SolverConfig(verbose=False)``
for the low-level core solver. The ``log_every`` setting controls how often progress
appears. The default is 10 outer iterations for the core solver, 1,000 steps for the
strict reference solver and 500 iterations for joint optimization. The joint solver
prints at the first convergence check at or after each scheduled interval. Changing the
print interval leaves convergence checks and the recorded history unchanged.

``objective`` is the normalized loss including all active penalties. The
Karush–Kuhn–Tucker (KKT) residuals measure how closely the solution satisfies the
conditions for a stationary point under the model constraints. When comparing fits with
different data or penalties, the total loss alone cannot establish which fit is better.

The notebooks display diagnostics for the model you fit to your data. Set
``VERBOSE=True`` to follow the optimization as it runs.
