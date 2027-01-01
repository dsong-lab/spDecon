Model
=====

spDecon models each spot as a mixture of molecular components. A component's
**profile** describes how its signal is distributed across genes or proteins. Its
**weight** tells you what fraction of the fitted signal it contributes at a given spot.
Each workflow specifies how to estimate these profiles and weights and which of them to
share across samples or assays.

For worked examples, see :doc:`tutorial`. For function arguments and return values, see
:doc:`api`.

Molecular reconstruction
------------------------

Each row of :math:`Y` contains the raw, nonnegative measurements for one spot. The
total signal at spot :math:`i` is :math:`s_i=\sum_gY_{ig}`. In the weight matrix
:math:`P`, rows represent spots and columns represent components. In the profile matrix
:math:`B`, rows represent components and columns represent features.

For count data, spDecon uses a Poisson model. The expected count for feature :math:`g`
at spot :math:`i` is the spot's total signal multiplied by the share assigned to that
feature by the mixture.

.. math::

   Y_{ig}\sim\operatorname{Poisson}\{s_i(PB)_{ig}\},\qquad
   P_{ik}\geq0,\quad B_{kg}\geq0,\quad
   \sum_kP_{ik}=\sum_gB_{kg}=1.

Each row of :math:`P` and :math:`B` sums to one. For example, if :math:`P_{ik}=0.4`,
component :math:`k` accounts for 40% of the fitted molecular signal at spot :math:`i`.
Estimating a cell fraction from this weight also requires information about the signal
contributed by a single cell of each type. The :doc:`reference-based RNA tutorial
<notebooks/02_reference_based>` shows this conversion.

The reconstruction loss is the generalized Kullback–Leibler (KL) divergence between the
observed and fitted measurements, divided by the total observed signal. For noninteger
measurements, spDecon uses the same divergence as a loss for reconstructing nonnegative
values.

Spatial structure
-----------------

A spatial graph connects nearby spots within each physical section. A smoothed total
variation (TV) penalty encourages neighboring spots to have similar component weights.
For a set of edges :math:`E` with weights :math:`w_{ij}` and normalization factor
:math:`Z`, the penalty is

.. math::

   \operatorname{TV}_{\epsilon}(P)
   =\frac{1}{Z}\sum_{(i,j)\in E}w_{ij}
      \left(\sqrt{\|P_i-P_j\|_2^2+\epsilon^2}-\epsilon\right),
   \qquad \epsilon=0.02.

For reference-free RNA analysis, spDecon builds a symmetric graph from the four nearest
neighbors of each spot. It excludes edges longer than 1.5 times the median
nearest-neighbor distance within the section and assigns Gaussian weights based on
distance. To set the strength of the spatial penalty, spDecon compares gradients near
the consensus fit obtained with seed 1. This calibration requires no ground-truth
labels.

The histology-guided model also accounts for the total signal at each spot and reduces
the weight of edges between spots that differ in appearance. It retains the
normalization factor from the coordinate graph. The multi-sample and paired-assay
tutorials construct edges within sections from the supplied coordinates and use a
spatial coefficient of 0.05.

Reference-free initialization
-----------------------------

Three independent fits provide starting points for the reference-free model. The first
uses all features, the second focuses on variable features, and the third groups spots
with similar expression patterns. Each approach uses the full set of selected features
for the subsequent count-based fit.

Component numbers can differ across fits. spDecon matches components by the cosine
similarity of their profiles, then averages the aligned weights and profiles across the
three fits. Each fit contributes equally. This consensus provides the starting point
for joint refinement of the weights and profiles with the spatial penalty.

Initialization uses only the molecular measurements. In each initial fit and in
the final refinement, the reference-free solver alternates between two updates.
With the profiles :math:`B` fixed, it updates the spot weights :math:`P` by
projected gradient descent with an Armijo line search. With :math:`P` fixed, it
updates :math:`B` by expectation–maximization (EM). Both updates keep each row
nonnegative and normalized to sum to one.

By default, the solver declares convergence when the projected Karush–Kuhn–Tucker
(KKT) residuals for both matrices and the relative change in the objective stay
within their tolerances for five consecutive outer iterations.

Fixed references
----------------

When you supply a fixed RNA reference, spDecon estimates only the weights. Each row of
the reference gives the expected signal per cell for one cell type across the genes in
the fitted panel. The solver normalizes each row to obtain a profile. The original row
sum gives the signal per cell, or yield, for that type on that panel. To estimate cell
fractions, divide each type's weight by its yield and rescale the values within each
spot to sum to one. This conversion assumes that the relative yields in the reference
apply to the target.

The study used cell-balanced profiles. First, divide each cell's counts by its total
count across all genes shared with the target. Average the resulting proportions within
each cell type, then multiply by that type's mean total count. Finally, restrict the
profiles to the union of up to 50 markers per type selected by COSG. You can also use
arithmetic means of the raw counts. The :doc:`reference-based tutorial
<notebooks/02_reference_based>` shows both options.

The main RNA analysis used ``reference_spatial.fit(..., tolerance=1e-10,
max_steps=100000)`` with a spatial weight of zero. The independent STARmap analysis
used different settings. The ATAC reference workflow uses its own three initialization
methods.

Histology-guided fitting
------------------------

For each image encoder, spDecon groups features into 16 recurring visual patterns,
called visual words. It then counts how often each pattern occurs within each spot. The
histograms from HIPT and UNI contribute equally to a 32-column morphology matrix. The
model reconstructs this matrix as :math:`PH`, where :math:`P` contains the same spot
weights used for RNA and :math:`H` contains the morphology profiles. Within each
profile, the 16 values for each encoder sum to 0.5.

Histology influences the fit in two ways. An additional KL term measures how well the
model reconstructs morphology, weighting each spot by its total RNA signal. The spatial
penalty also allows neighboring spots with different morphology to have more distinct
component weights.

Principal component analysis and the construction of the visual-word dictionaries use
image features alone. Pathology annotations enter only during evaluation. The
:doc:`histology tutorial <notebooks/03_histology>` shows how to extract the features
from your own images and illustrates the results with section G2 from the study.

Joint samples with design effects
---------------------------------

Several sections can share a molecular profile while retaining separate spatial graphs.
In a single-level design, the profile for each group is the sum of a shared profile and
a group-specific deviation. In a nested design, the effective profile for group
:math:`r` also includes a deviation for its parent group.

.. math::

   B^{(r)}=B_0+\Delta^{(1)}_{a(r)}+\Delta^{(2)}_r.

Here :math:`a(r)` identifies the parent of group :math:`r`. The ``effects`` dictionary
names the grouping levels and links them to metadata columns. For example, visits can
be nested within donors, or samples within batches. In the CRC study, each group
represented a condition within a patient.

Each parent profile is the mean of its observed child profiles, with equal weight for
each child. The shared profile :math:`B_0` is the mean of the parent profiles, with
equal weight for each parent. Parent deviations therefore sum to zero across parents,
and child deviations sum to zero within each parent. If a parent has only one observed
child, that child's deviation is zero by construction. With one grouping level,
:math:`B_0` is simply the mean of the group profiles.

spDecon estimates the effective profiles and spot weights jointly. Each level has a
separate quadratic penalty that shrinks deviations toward zero. Within a parent, the
penalty averages over its child groups. Deviations can be positive or negative. Each
effective profile must remain nonnegative and sum to one across features.

The interface supports one grouping level or two nested levels. It uses the same
objective and five-cycle auxiliary update for profiles as the patient and condition
analysis in the CRC study. See :doc:`api` for model settings and outputs. The
:doc:`multi-sample tutorial <notebooks/05_multisample>` shows how to specify a design,
fit your sections, and plot and export the results.

Paired multi-omics
------------------

By default, spDecon rescales paired assays so that each contributes the same total
signal, then combines their features into one matrix. All assays share a single matrix
of spot weights, :math:`P`. Every measured feature contributes to the reconstruction,
including features with no counterpart in another assay.

For linked features, spDecon divides each fitted profile value by the observed
abundance of that feature. A quadratic penalty draws these scaled values toward their
mean across assays while allowing differences between assays. The tonsil analysis used
20 feature links and a penalty coefficient of 10. With fixed reference profiles,
spDecon disables this penalty.

In the renal cell carcinoma (RCC) study, the aim was to assess whether the two assays
revealed similar patterns independently. The RNA and protein models each estimated
their own spot weights, with no cross-assay penalty. The analysis then compared the
resulting maps.
