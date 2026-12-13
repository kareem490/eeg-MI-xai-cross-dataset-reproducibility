# Cross-Dataset Reproducibility of Gradient-Based Attributions in Motor-Imagery EEG

Code for evaluating whether post-hoc attribution methods remain model-faithful,
neurophysiologically concordant and reproducible when a motor-imagery classifier trained
on one EEG dataset is applied zero-shot to an independently collected dataset.

- **Datasets:** BCI Competition IV-2a (BNCI2014_001), OpenBMI (Lee2019_MI) and PhysioNet EEGMMIDB, loaded through MOABB.
- **Task:** left- versus right-hand motor imagery.
- **Architectures:** EEGNet, ShallowFBCSPNet and EEGConformer (braindecode).
- **Explainers:** Saliency, Gradient x Input, Integrated Gradients and SmoothGrad.

## Pipeline

| Step | Script | Content |
|---|---|---|
| 0 | `scripts/00_prepare_data.py` | Preprocessing cache, exclusion manifest, independent ERD reference, population physiology check |
| 1 | `scripts/01_within_dataset_loso.py` | Experiment A: within-dataset leave-one-subject-out reference |
| 2 | `scripts/02_train_source_models.py` | Experiment B: frozen source models as subject-level k-fold replicates, shuffled-label control |
| 3 | `scripts/03_evaluate_transfer.py` | Within-domain and zero-shot evaluation, functional-transfer gate |
| 4 | `scripts/04_run_xai.py` | Experiment C: attributions, faithfulness, lateralization, attribution maps, parameter randomization |
| 5 | `scripts/05_statistics.py` | Subject-level statistics and hypothesis tests |
| 6 | `scripts/06_figures.py` | Figures 2-5 of the paper from the frozen outputs of steps 0-5 |
| 7 | `scripts/07_supplementary.py` | Sensitivity analyses and descriptive summaries of the Supplementary Material |

Two checks run outside the pipeline: `scripts/check_ig_baseline.py` (Integrated Gradients with a zero against a noise baseline; needs the source models and a GPU) and `scripts/check_physionet_subjects.py` (the PhysioNet subjects often excluded in the literature; downloads 20 raw files from PhysioNet and verifies them against PhysioNet's checksums).

Run everything with:

```bash
python run_pipeline.py --workers 4
```

Or run selected steps, for example `python run_pipeline.py --steps xai stats figures --workers 2`.

Step 6 redraws Figures 2-5 of the paper (see [Figures](#figures)); `python scripts/06_figures.py --only 5` draws a single figure. Each figure warns if a frozen result no longer matches the value reported in the paper.

Every step can be resumed. Training runs and XAI jobs each write their own output files, and completed ones are skipped.

`--workers` sets how many GPU processes share the device. Every process holds its own copy of the preprocessed datasets, about 2 GB of RAM.

A functional check on tiny budgets:

```bash
python run_pipeline.py --smoke-test
```

Smoke-test outputs, including model checkpoints, go to `results_smoke/` and `figures_smoke/` unless other directories are given. They are not valid results and are never reused by a full run.

## Installation

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA build used for the published results
pip install -r requirements.txt
pytest tests
```

MOABB downloads the raw datasets on first use; OpenBMI is by far the largest download.

## Common representation

All three datasets are brought into one representation:

- **Channels:** the 21-channel physical intersection (Fz, FC3–FC4, C5–C6, CP3–CP4, P1, Pz, P2, POz). It is asserted in code; missing channels are never interpolated.
- **Reference:** common-average reference over the retained channels.
- **Filtering:** zero-phase FIR band-pass, 4–40 Hz.
- **Resampling:** to 160 Hz with MNE's anti-aliased resampler.
- **Epochs:** one epoch per trial from −1 to 3 s around MI onset. It is split into a 1-s ERD baseline and the 3-s classification segment of 480 samples. MOABB places t = 0 at the cue for all three datasets.
- **Quality control:** non-finite values, peak-to-peak amplitude above 1000 µV, flat channels (peak-to-peak below 1 µV) and subjects lacking one class are excluded. Every exclusion is logged with its reason in `data/exclusions/<dataset>.csv`.
- **Scaling:** per-channel standardization estimated from the model-training subjects only and stored with every checkpoint.

## Experimental design

**Experiment A (LOSO):**
- Each held-out subject is predicted by 5 models (seeds 42, 123, 456, 789, 1024).
- Each model is trained with AdamW and cross-entropy.
- Early stopping (patience 30, at most 300 epochs) uses the loss on validation subjects: 20% of the remaining subjects, split at subject level. The weights from the best epoch are restored.
- Metrics are computed per seed and then averaged per subject.

**Experiment B (zero-shot transfer):**
- Each source dataset is split into 5 subject-level folds.
- Replicate k is trained with seed k on the other folds, again with subject-level validation and early stopping.
- Its held-out fold provides the within-domain reference, so every source subject is explained in-domain exactly once.
- The same frozen replicate is then applied to all subjects of the two target datasets.
- Balanced accuracy is computed per subject and replicate, then averaged over replicates.
- The gate requires the lower bound of the subject-bootstrap 95% CI to exceed 0.5.

**Two analyses:**
- `primary` is strict zero-shot: target trials are standardized with source-training statistics.
- `target_norm` is a sensitivity analysis: target trials are standardized with the unlabeled target dataset's channel statistics. The model is unchanged; only the amplitude-scale mismatch between datasets is removed. Euclidean alignment is deliberately not used, because channel whitening would move attributions out of electrode space.

**Experiment C (explanations):**
- Attributions are computed for every trial with respect to the predicted-class logit. Correctly classified trials form the primary selection; misclassified and high-confidence misclassified trials (predicted-class probability ≥ 0.8) are secondary selections.
- Integrated Gradients uses the zero baseline (the source-training mean) and Gauss–Legendre quadrature with a per-trial number of steps. Every trial starts with 50 steps. A trial whose attributions do not sum to within 5% of the change of the target logit from the baseline (the completeness check of Sundararajan et al., 2017) is recomputed with 100, 300, 1000, 2000 and then 4000 steps, and keeps the map of the first number of steps that passes. The steps used and the final completeness gap are stored for every Integrated Gradients map, including the maps of the parameter-randomization test and of the fully randomized networks. Maps that still fail after 4000 steps are listed in `results/statistics/ig_incomplete_maps.csv`.
- SmoothGrad averages 25 gradients with Gaussian noise of standard deviation 1.3 × the trial's own standard deviation. This equals 13–15% of the median trial range in every dataset, within the 10–20% of the input range recommended by Smilkov et al. (2017). Scaling by the standard deviation rather than the range keeps the noise level independent of single extreme samples, whose frequency differs between datasets.

## Endpoints

**Structured-perturbation faithfulness:**
- Trials are divided into channel × 100-ms blocks (630 blocks).
- Blocks are ranked by summed |A| and removed most-relevant-first (MoRF), least-relevant-first (LeRF), and in 20 random orders, at 5–50% of blocks.
- The scores are F1 = AUC_random − AUC_MoRF and F2 = AUC_LeRF − AUC_MoRF of the predicted-class probability.
- All orders are nested across fractions, and both operators use identical block selections:
  - **P1** replaces removed samples by linear interpolation between the nearest retained samples.
  - **P2** replaces them with Gaussian noise whose power spectrum equals the source-training mean spectrum of each channel. This matches the source channel variance without injecting power outside the band the model was trained on.
- A random pseudo-explainer is evaluated identically, as the random-attribution sanity check.
- The GPU implementation is verified against a loop-based reference in `tests/test_faithfulness.py`.

**ERD concordance and lateralization:**
- ERD% is computed per subject and class from band power averaged over all quality-controlled trials, independently of any classifier. Averaging single-trial ratios would be biased upward by noisy one-second baselines.
- The ERD magnitude map is E_c = max(−(ERD_mu + ERD_beta)/2, 0), normalized to unit mass.
- N_ERD is the Spearman correlation between a subject-class attribution profile Σ_t |Ã| and E.
- The split-half reliability of every subject's ERD map (random halves of the subject's trials, 100 splits, Spearman–Brown corrected) gives the noise ceiling of every comparison against ERD maps.
- The lateralization index L is computed per trial with respect to the imagined hand, then averaged within each class and over the two classes. The class-balanced mean isolates contralateral emphasis; half the difference between classes is reported as a hemispheric bias.

**Reproducibility:**
- R_space (Spearman), cosine similarity and R_time compare subject profiles with a source template. The template is the mean within-domain profile of the source subjects; within-domain comparisons leave the subject out.
- Two references are reported alongside R_space:
  - the same comparison for attribution maps of the fully randomized networks, against a template built from randomized-network maps. It measures the reproducibility that architecture and input statistics produce without learning;
  - the same comparison applied to ERD maps, raw and corrected for the noise ceiling of the ERD maps.

**Parameter randomization:**
- Modules are re-initialized cumulatively from the classification head to the first temporal convolution, following the architecture-specific stages in `src/randomization.py`.
- Normalization layers are reset to identity affine parameters while their running statistics are kept.
- Similarity to the original attribution is reported as Spearman correlation of both signed and absolute maps. The full trajectory, the terminal value and the normalized area under the trajectory are reported, with no pass/fail threshold.
- The test uses 10 correctly classified trials per class for every replicate and condition.

## Statistics

All inference uses subject-level values.
- Trial values are averaged within each subject, then over replicates.
- Uncertainty comes from subject-bootstrap percentile intervals with 2000 resamples.
- Holm correction is applied within each hypothesis family.

The four explainers of one subject, architecture and condition are evaluated on the same trials, and most of the variance of every explanation endpoint is shared within such a cell. The mixed models of the explanation endpoints therefore contain, nested in each subject, a random intercept per subject × architecture × condition cell and a random explainer profile per subject (overall and per domain), fitted by REML with `statsmodels`. The H1 model has a random intercept per subject × architecture.

A single optimizer can stop below the maximum of the REML criterion and still report convergence. Every mixed model is therefore fitted with L-BFGS, Powell and Nelder–Mead, and the fit with the highest likelihood is refined with L-BFGS from its solution. `mixed_model_fits.csv` lists, for every model, the selected optimizer, the likelihood each optimizer reached, the gradient norm at the solution and the variance components.

| Hypothesis | Test |
|---|---|
| H1 | Mixed model of subject balanced accuracy, zero-shot versus the same subject's LOSO result; per-condition Wilcoxon tests with Holm correction |
| H2 | Wald tests of Domain × Explainer and Dataset × Explainer in the main mixed model `Y ~ Domain + Explainer + Architecture + Dataset + Domain:Explainer + Domain:Architecture + Dataset:Explainer`, for F1 and F2 under both operators (8 tests, Holm). A term counts as supported when a test on one explainer-profile vector per subject confirms it: Hotelling's T² with a sign-flip permutation test for Domain × Explainer, and a permutation MANOVA (Pillai's trace) across target datasets for Dataset × Explainer |
| H3 | Paired comparison of cross-dataset R_space of attribution maps with R_space of ERD maps for the same target subjects, with the randomized-network and noise-corrected ERD references |
| H4 | Spearman correlation of N_ERD with standardized F2, split into a between-cell part (subjects, architectures and conditions) and a within-cell part (explainers on the same trials), with subject-cluster bootstrap 95% intervals: related when the interval excludes zero, negligible when it lies within ±0.1. A mixed model of N_ERD on both parts gives their slopes adjusted for explainer, architecture and domain |
| H5 | Per condition, architecture and criterion: paired Wilcoxon tests between all pairs of explainers, Holm-corrected over all pairwise tests of all cells. An explainer wins a cell when it is significantly better than every other explainer. Supported when the winners include more than one explainer. Friedman tests per cell are also computed but not reported in the paper |
| Ranking stability (Section 2.7.5) | Kendall's W and pairwise Kendall's τ of explainer ranks across the 27 architecture–condition combinations, reported descriptively (Table S11) |
| RQ | Mixed model of each same-subject explanation delta (F1 and F2 under P1 and P2, N_ERD, L) on the accuracy change ΔP, with explainer, architecture and condition as fixed effects (Holm over six endpoints), and the Spearman ρ between ΔP and each delta per explainer (Table 7). Condition-level ΔP–ΔF and ΔP–ΔN correlations (one point per condition) are also computed but not reported in the paper |

For RQ, the deltas are the zero-shot result minus the within-domain result of the same target subject, e.g. ΔP_j = BAcc_s→t(j) − BAcc_t,within(j).

Output files prefixed rq4_ (and rq5_) come from an earlier numbering of the analyses. They hold the ranking-stability results (Section 2.7.5) and the RQ results (Section 3.8).

A directed model with a Condition × Explainer term keeps source→target directions separate. `results/statistics/sanity_checks.csv` collects the sanity checks, and `results/statistics/ig_steps_summary.csv` gives the number of Integrated Gradients maps per final number of steps.

## Outputs

```
data/preprocessed/        preprocessed caches (versioned)
data/exclusions/          exclusion manifests
results/checkpoints/      LOSO and source-replicate weights with scaling and noise statistics
results/loso/             per-run predictions and learning curves, subject and dataset summaries
results/source_models/    training log and shuffled-label control
results/transfer/         trial predictions, subject and condition metrics, gate
results/xai/jobs/         per-job trial table, attribution profiles, randomization records, curves,
                          completeness checks of the Integrated Gradients null maps
results/erd/              ERD per subject, class, band and channel; physiology summary
results/statistics/       subject endpoints, bootstrap CIs, mixed models, hypothesis summary
results/supplementary/    supplementary analyses (step 7 and the PhysioNet check)
results/provenance/       software, hardware and git state of every step
figures/                  Figures 2-5 of the paper (600 dpi PNG, vector PDF)
```

## Figures

The four data figures of the paper are in `figures/`, each as a 600 dpi PNG and a vector PDF drawn at the double-column width (180 mm). In the PDFs, text and lines are vector graphics; the scalp maps and colour fills are embedded as 600 dpi images.

| Figure | Content | Code | Files |
|---|---|---|---|
| 2 | Zero-shot against LOSO balanced accuracy (H1) | `src/figures/fig2_accuracy.py` | `figures/Fig2_accuracy_H1.pdf`, `.png` |
| 3 | Faithfulness F2 within domain and after transfer (H2) | `src/figures/fig3_faithfulness.py` | `figures/Fig3_faithfulness_F2.pdf`, `.png` |
| 4 | Cascading parameter randomization | `src/figures/fig4_randomization.py` | `figures/Fig4_parameter_randomization.pdf`, `.png` |
| 5 | ERD reference, spatial attribution maps and temporal profiles | `src/figures/fig5_erd_concordance.py` | `figures/Fig5_erd_concordance.pdf`, `.png` |

Style, colours, saving and scalp maps shared by the figures are in `src/figures/common.py`. Figure 1 (study design) is a schematic and is not generated from the results.

## Supplementary Material

Every supplementary table is computed by the code in this repository.

| Table | Content | Step | Files |
|---|---|---|---|
| S1 | LOSO balanced accuracy | 1 | `results/loso/loso_summary.csv` |
| S2 | Within-domain references, shuffled-label control | 2, 3 | `results/transfer/condition_metrics.csv`, `subject_replicate_metrics.csv`; `results/source_models/sanity_shuffled_labels.csv` |
| S3 | Zero-shot against LOSO accuracy (H1) | 3, 5 | `results/transfer/condition_metrics.csv`; `statistics/h1_condition_contrasts.csv`, `h1_mixed_model.csv` |
| S4 | Integrated Gradients: integration points; zero against noise baseline | 5; check | `statistics/ig_steps_summary.csv`; `results/xai/ig_baseline_check.csv` |
| S5 | Random pseudo-explainer | 5 | `statistics/sanity_checks.csv`, `endpoint_bootstrap_ci.csv` |
| S6 | Cascading parameter randomization | 5 | `statistics/randomization_summary.csv` |
| S7 | Population ERD | 0 | `results/erd/physiology_summary.csv` |
| S8 | ERD reliability and noise ceilings | 5 | `statistics/erd_reliability_summary.csv`, `erd_reliability_templates.csv` |
| S9 | Map reproducibility | 5 | `statistics/subject_endpoints.csv` |
| S10 | Faithfulness against ERD concordance (H4), with F2 and F1 | 5, 7 | `statistics/h4_faithfulness_vs_erd_*.csv`; `supplementary/h4_by_score.csv` |
| S11 | Stability of the explainer ranking | 5 | `statistics/rq4_kendall_w.csv`, `rq4_pairwise_tau.csv` |
| S12 | Winning explainers (H5) | 5 | `statistics/h5_explainer_cells.csv`, `h5_pairwise_tests.csv`, `h5_best_explainer_counts.csv` |
| S13 | Target-normalized scaling | 5 | `statistics/sensitivity_prediction.csv` and the `*_target_norm` files |
| S14 | Without the failed source replicate | 5 | `statistics/sensitivity_replicate_exclusion/` |
| S15 | Same trials in both domains; all-trials maps | 7 | `supplementary/same_trials_*.csv`, `all_trial_maps_*.csv` |
| S16 | Subjects with reliable ERD maps | 7 | `supplementary/reliable_erd_*.csv` |
| S17 | Band-pass filter | 7 | `supplementary/filter_parameters.csv` |
| S18 | Exclusions and retained trials | 0 | `data/exclusions/*.csv`, `results/dataset_summary.csv` |
| S19 | PhysioNet subjects often excluded; annotations of subject 89 | check | `supplementary/physionet_*.csv` |
| S20 | Stages of the cascading randomization | 7 | `supplementary/randomization_stages.csv` |
| S21 | Mixed-model fits; shared variance of the faithfulness scores | 5, 7 | `statistics/mixed_model_fits.csv`; `supplementary/variance_shares.csv` |
| S22 | Within domain against after transfer | 7 | `supplementary/domain_comparison.csv` |
| S23 | Attribution mass over channels and time; input lateralization | 7 | `supplementary/channel_shares.csv`, `time_shares.csv`, `input_lateralization.csv` |
| S24 | Faithfulness per architecture, condition and explainer | 5 | `statistics/endpoint_bootstrap_ci.csv` |

`statistics/` and `supplementary/` are folders of `results/`.

Step 7 also repeats every L result without the subject × replicate values whose correct trials cover one class only (Methods, lateralization index): `supplementary/single_class_l_share.csv` gives their share and `supplementary/single_class_l_sensitivity.csv` the results with all values and without them.

## Compute

On an RTX 3090:
- Training (Experiment A and the source replicates) dominates the first half of the pipeline.
- Faithfulness evaluation is fully vectorized on the GPU. For each trial, explainer and operator it evaluates 7 perturbation fractions × 30 orders.
- The XAI step covers every trial of every transfer condition under both analyses.

Throughput depends on the architecture; EEGConformer is the slowest. `--workers 2` to `4` keeps the GPU saturated.

## Reproducibility

- Seeds, subject splits and job-level random generators are fixed.
- cuDNN runs in deterministic mode (`DETERMINISTIC` in `src/config.py`). Mixed-precision training can still produce small run-to-run differences on different hardware.
- Random draws on the GPU (SmoothGrad noise, random block orders, P2 noise, parameter re-initialization) repeat exactly only on the same GPU model and software. The published results were computed on an NVIDIA RTX 3090 with Python 3.12, PyTorch 2.11.0 (CUDA 12.8, cuDNN 9.19) and the package versions in `requirements.txt`.
- Every step writes a provenance record with package versions and the git commit.

## Repository layout

```
src/                 library code (data, preprocessing, models, training, XAI, faithfulness, ERD, statistics)
src/experiments/     resumable runners for each experiment
src/analysis/        endpoint aggregation, hypothesis tests and supplementary analyses
src/figures/         Figures 2-5 of the paper
scripts/             command-line entry points for each step
tests/               unit tests, including equivalence of the vectorized faithfulness evaluator
```

## License

The code and figures are released under the MIT License (see [LICENSE](LICENSE)). The EEG datasets are not part of this repository and remain under the terms of their providers.
