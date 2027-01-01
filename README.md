# spDecon

**spDecon** is a Python package for deconvolving spatial omics data. It
identifies recurring molecular profiles and estimates how much each profile
contributes to the signal at each spot. If you have a reference, you can
estimate the contributions of known cell types. You can also use histology
to guide the analysis, fit multiple tissue sections together, or combine
paired RNA and protein measurements.

The core model, `Y ≈ diag(exposure) @ P @ B`, describes each spot as a mixture
of profiles (`B`) with spot-specific weights (`P`). It combines a Poisson
reconstruction loss, expressed as generalized KL divergence, with a spatial
penalty that encourages nearby spots to have similar weights.

[Documentation](https://dsong-lab.github.io/spDecon/) ·
[Tutorials](https://dsong-lab.github.io/spDecon/tutorial.html)

[![Overview of spDecon: reference-free, reference-based, histology-guided, multi-sample and multi-omics deconvolution.](docs/source/_static/figures/Figure_1_decon.png)](docs/source/_static/figures/Figure_1_decon.png)

## Installation

Use Python 3.10. The commands below install the NVIDIA GPU environment used
for the reference-free and joint analyses in the study. For a CPU-only
installation, comment out the GPU line and uncomment the CPU line.

```bash
git clone https://github.com/dsong-lab/spDecon.git
cd spDecon
python3.10 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH
export PYTHONNOUSERSITE=1
# Choose one: GPU (CUDA 12.8) or CPU-only.
python -m pip install -r requirements.lock.txt       # GPU
# python -m pip install -r requirements-cpu.txt      # CPU
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install -r requirements-notebooks.txt
```

The [installation guide](https://dsong-lab.github.io/spDecon/installation.html)
also covers Conda and the optional dependencies for extracting image features
with HIPT and UNI.

## Quick start

Run the example from the repository root. It generates a small synthetic
dataset and fits the model on a CPU, so you can try spDecon without
downloading data.

```bash
python examples/quick_start.py
```

The [quick start guide](https://dsong-lab.github.io/spDecon/quickstart.html)
explains how to check convergence and interpret the fitted weights and profiles.

To run a reference-free analysis on your own data, prepare two CSV files.
In `X.csv`, each row represents a spot and each column a gene. In `coords.csv`,
the columns `x` and `y` give the location of each spot. Use the first column
of both files for the same set of spot IDs.

```bash
python run_spdecon.py core \
  --counts X.csv --coordinates coords.csv \
  --k 11 --device auto --seeds 1 3 5 --deterministic --output runs/example
```

With `--device auto`, spDecon uses CUDA when available and falls back to
the CPU. To select a device explicitly, use `--device cpu` or `--device cuda`.

During fitting, spDecon reports the objective value and KKT residuals so you
can monitor progress. It reports whether the fit converged and saves the
component weights, profiles, and optimization history. For other analyses,
see the [model description](https://dsong-lab.github.io/spDecon/model.html)
and [Python API](https://dsong-lab.github.io/spDecon/api.html).

## Tutorials

Open a study notebook to see code, tables and figures from saved fits. To run
a new analysis, use the last column and supply your own AnnData (`.h5ad`) files.
Check the
[input guide](https://dsong-lab.github.io/spDecon/prepare_data.html#anndata-input)
for the required counts, coordinates, and metadata. Then update the file paths
and model settings in the notebook you choose.

| Workflow | Notebook with results | Use your own data |
|---|---|---|
| Reference-free | [Mouse cerebellum](https://dsong-lab.github.io/spDecon/results/01_reference_free.html) | [01](tutorials/01_reference_free.ipynb) |
| Reference-based | [Xenium lymph node](https://dsong-lab.github.io/spDecon/results/02_reference_based.html) | [02](tutorials/02_reference_based.ipynb) |
| Histology-guided | [HER2ST G2](https://dsong-lab.github.io/spDecon/results/03_histology.html) | [03](tutorials/03_histology.ipynb) |
| Cross-modality | [Renal cell carcinoma](https://dsong-lab.github.io/spDecon/results/04_cross_modality.html) | [04](tutorials/04_cross_modality.ipynb) |
| Joint multi-sample | [Colorectal cancer](https://dsong-lab.github.io/spDecon/results/05_multisample.html) | [05](tutorials/05_multisample.ipynb) |
| Joint multi-omics | [Visium tonsil](https://dsong-lab.github.io/spDecon/results/06_joint_multiomics.html) | [06](tutorials/06_joint_multiomics.ipynb) |

The [H&E tutorial](tutorials/03_histology.ipynb) also shows how to extract
HIPT and UNI embeddings from a registered image and convert them into
morphology features for spDecon.

## Citation

If you use **spDecon** in your research, please cite the following preprint.

Su Xu, Shuaiqi Li, Shaoyu Li, Dongyuan Song (2026). **spDecon: a simple, unified model for spatial omics deconvolution.** *bioRxiv*. [doi:10.64898/2026.12.03.771269](https://doi.org/10.64898/2026.12.03.771269)

## License

[MIT License](LICENSE). Copyright © 2026 Su Xu.
Bundled third-party code retains its original license.
