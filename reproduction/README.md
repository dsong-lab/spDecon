# Complete-data reproduction record

Baseline campaign: 30 October 2026. Histology tutorial updated 31 October 2026.

The [six study notebooks with results](https://dsong-lab.github.io/spDecon/notebooks.html)
show the original code, printed summaries, tables and plots from
[the study version](https://github.com/dsong-lab/spDecon/tree/96590b558b7d9a4fbcf31f301129596ed9a71c45).
They ran with `RUN_FIT=False` and loaded eight saved fits. The copies under
`docs/source/results/` include updated navigation and setup instructions and
omit environment-specific import warnings. Use `tutorials/` on the main branch
to fit new data.

## Current histology protocol

The G2 tutorial calibrates and fits with the same HIPT/UNI morphology matrix.
Both calibration losses use the fitting exposure weights. Spatial calibration
uses coordinate TV before morphology gating, and the RNA-only control reuses
the same consensus and spatial coefficient. Replacing the morphology features
therefore requires recalibration.

`histology_uniform_metrics.csv` contains the updated manuscript scores for
MOB, G2 and H1. `tutorial_metrics.csv` and `training_summary.csv` contain the
recorded G2 readouts and saved-fit diagnostics. These
updates supersede the histology values in the
30 October campaign tables below; those tables retain their original record.

The calibration and notebook workflow checks can be run with
`python tests/check_histology.py` and `python tests/check_user_data_tutorials.py`.

## Baseline campaign

The preceding reproduction campaign completed 262 planned final fits, all with
converged final solutions, and independently recalculated their objective values.
This count excludes internal initialization/calibration fits and diagnostic repeats.
It comprises 67 primary fits, 48 controls, 84 random-initialization candidates,
30 deterministic final-environment fits and 33 RCC rank-selection fits. One
internal RCC K=2 protein initialization branch reached its cap; its final consensus
refinement converged. Competitors and the 12-section CRC/DLPFC models were not
retrained in that campaign.

The tables below retain archived and rerun values separately. They are evidence
for the reported analyses, not a claim of bitwise equality or a review of every
sentence in every later manuscript revision.

- `rna_metrics.csv`: reference-free RNA scores by dataset and seed.
- `reference_rna_metrics.csv`: fixed-reference RNA scores on frozen supports.
- `histology_metrics.csv`: full-support and frozen-common-support histology scores.
- `rcc_metrics.csv`: ordinary rerun, archive and deterministic replay comparisons.
- `tonsil_gc_metrics.csv`: profile-aligned pathology readouts for three complete fits.
- `manuscript_number_checks.csv`: 89 printed claims compared with archived numerical
  sources; the `evidence` column names source tables in the earlier reproduction
  workspace. This is a campaign record, not a new complete manuscript audit.
- `crc_full_data_model_check.json`: the published hierarchical objective and
  five-cycle auxiliary update evaluated on the complete 102,544-spot, 480-gene
  CRC data. The full optimizer was not retrained.
- `tutorial_metrics.csv`: metrics recalculated directly by the executed notebooks,
  including G2 region-wise PCC and Tonsil joint-component display limits.
- `training_summary.csv`: convergence status, iteration count, final objective
  and recorded runtime from the diagnostics of the eight saved tutorial fits.
  These describe the corresponding saved fits, not a fresh notebook execution.

The main RNA fixed-reference recipe uses 100,000 steps and KKT 1e-10. The reviewed
manuscript draft's 3,000 / 1e-6 entry in that paragraph needs correction; those
latter settings remain valid for the independent STARmap sensitivity analysis.

The code now includes the original five-cycle profile auxiliary update for the
hierarchical model. Group-index order may differ from archived files and is
aligned by patient/condition identity before comparisons. Restoring this update
and checking the full-data objective do not establish an identical full training
trajectory; the study illustrations show the archived CRC results.

Pinned dependencies, explicit seeds and optional deterministic kernels support
repeatable new analyses. Cross-device or cross-version bitwise equality is not
assumed. No manuscript source files or raw encoder weights are distributed here.

The current G2 figures use the updated paired fits on the same 402-spot support
and a 40-spot enlargement. The Tonsil maps use the Visium hexagonal coordinate transform,
verified against all 4,908 original spot records. The eleven displayed components
come only from the joint fit, with labelled per-component 99th-percentile color
limits. These Tonsil display changes leave its fitted weights unchanged.
