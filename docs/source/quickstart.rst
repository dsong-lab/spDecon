Quick start
===========

In this example, you will fit a reference-free model and see how three components
contribute to the RNA signal at each spot. The script generates **72 synthetic spots**
on a grid by pooling simulated single-cell counts for **60 genes**. The example runs on
a CPU and requires no data download.

Run the example
---------------

:doc:`Install spDecon <installation>` and activate the environment you created. Run the
following command from the root of the cloned repository.

.. code-block:: bash

   python examples/quick_start.py

The script writes the counts and coordinates to CSV files and calls the command-line
interface with ``--k 3 --device cpu --seeds 1 --deterministic``. spDecon fits three
initial models, aligns their components, and averages the results. It uses this
consensus to calibrate the spatial penalty and then refines the weights and profiles
together.

The terminal shows the progress of each fit. At the end, the script checks convergence,
matrix dimensions, and row sums. If all checks pass, it prints ``PASS: 72 spots, 60
genes, 3 learned components`` and shows the weights for the first five spots. If a fit
fails to converge, the script stops and leaves the diagnostic files in the output
directory.

To run the example again, choose a new output directory so that the previous results
remain available.

.. code-block:: bash

   python examples/quick_start.py --output outputs/quick_start_2

Inspect the result
------------------

By default, the script saves the following files in ``outputs/quick_start/``.

.. list-table:: Files to open first
   :header-rows: 1
   :widths: 42 58

   * - File
     - Contents
   * - ``counts.csv``, ``coordinates.csv``
     - The simulated counts and grid coordinates, indexed by the same spot IDs.
   * - ``fit/seed_1/P.csv``
     - A 72 × 3 matrix of component weights. Each row describes one spot and sums to
       one.
   * - ``fit/seed_1/B.csv``
     - A 3 × 60 matrix of gene profiles. Each row describes one component and sums to
       one.
   * - ``fit/seed_1/diagnostics.json``
     - The convergence status, objective value, and KKT residuals for the final fit,
       along with diagnostics for each initialization.
   * - ``fit/COMPLETE.json``
     - The overall run status. A status of ``passed`` means that all three initial fits
       and the final refinement converged.
   * - ``fit/config.json``, ``fit/calibration.json``
     - The settings used for this run and the calibrated spatial penalty coefficient.

Read the first five rows of ``P.csv`` in Python and check their sums.

.. code-block:: python

   import pandas as pd

   weights = pd.read_csv("outputs/quick_start/fit/seed_1/P.csv", index_col=0)
   print(weights.head())
   print(weights.sum(axis=1).head())

Read across a row to see how the three components share the fitted RNA signal at one
spot. For example, a weight of 0.40 means that the model attributes 40% of the RNA
signal at that spot to the component. To see which genes contribute most to that
component, find its row in ``B.csv``.

Component numbers can change between runs. Compare gene profiles before matching
components across fits. Assigning cell-type labels or estimating cell fractions
requires additional evidence. See :doc:`model` for details.

Continue with your data
-----------------------

Use the :doc:`data preparation guide <prepare_data>` to organize your inputs, then
choose a workflow in :doc:`tutorial`. The :doc:`api` page describes the command-line
options and the values returned by the Python functions.

The full example is available in `examples/quick_start.py
<https://github.com/dsong-lab/spDecon/blob/main/examples/quick_start.py>`_.
