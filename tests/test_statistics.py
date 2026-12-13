import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src import config as cfg
from src.explanation_metrics import MapAccumulator, lateralization_index, rowwise_spearman
from src.metrics import bootstrap_mean_ci, expected_calibration_error, functional_gate
from src.stats import (MIXED_OPTIMIZERS, cluster_bootstrap_spearman, fit_diagnostics, fit_mixed_model, holm,
                       hotelling_one_sample, kendall_w, pillai_permutation_test, sign_flip_test, wald_term_test,
                       wilcoxon_rank_biserial)


def test_kendall_w_extremes():
    perfect = np.tile(np.arange(1, 5), (6, 1))
    assert np.isclose(kendall_w(perfect)[0], 1.0)
    rng = np.random.default_rng(0)
    random = np.array([rng.permutation(4) + 1 for _ in range(200)])
    assert kendall_w(random)[0] < 0.05


def test_wilcoxon_rank_biserial_sign():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    res = wilcoxon_rank_biserial(y + 1.0, y)
    assert res["rank_biserial"] == 1.0 and res["p_value"] < 1e-6


def test_holm_monotone_and_ignores_nan():
    p = holm([0.01, 0.04, np.nan, 0.03])
    assert np.isnan(p[2])
    assert np.all(p[[0, 1, 3]] >= [0.01, 0.04, 0.03])


def test_bootstrap_and_gate():
    lo, hi, dist = bootstrap_mean_ci(np.full(20, 0.7) + np.linspace(-0.05, 0.05, 20))
    assert lo < 0.7 < hi and len(dist) == cfg.BOOTSTRAP_RESAMPLES
    assert functional_gate(np.full(10, 0.8))["gate_passed"]
    assert not functional_gate(np.array([0.3, 0.7, 0.5, 0.55, 0.45]))["gate_passed"]


def test_ece_zero_for_calibrated_predictions():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01


def test_wald_interaction_detected_and_absent():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(60):
        u = rng.normal()
        for transfer in (0, 1):
            for e, effect in (("a", 0.0), ("b", 0.8)):
                rows.append({"y": u + transfer * effect + rng.normal(scale=0.3), "transfer": transfer,
                             "explainer": e, "subject_uid": f"s{s}"})
    df = pd.DataFrame(rows)
    result, _ = fit_mixed_model(df, "y ~ transfer + C(explainer) + transfer:C(explainer)", "subject_uid")
    assert wald_term_test(result, "transfer:C(explainer)")["p_value"] < 1e-6
    df["y"] = df["y"] - df["transfer"] * np.where(df["explainer"] == "b", 0.8, 0.0)
    result, _ = fit_mixed_model(df, "y ~ transfer + C(explainer) + transfer:C(explainer)", "subject_uid")
    assert wald_term_test(result, "transfer:C(explainer)")["p_value"] > 0.01


def test_cell_variance_component_recovers_paired_interaction():
    """Explainers share a large cell effect; only a model with the cell component sees their interaction."""
    rng = np.random.default_rng(0)
    rows = []
    for s in range(40):
        for transfer in (0, 1):
            cell = rng.normal()
            for e, effect in (("a", 0.0), ("b", 0.15)):
                rows.append({"y": cell + transfer * effect + rng.normal(scale=0.1), "transfer": transfer,
                             "explainer": e, "subject_uid": f"s{s}", "cell": str(transfer)})
    df = pd.DataFrame(rows)
    formula = "y ~ transfer + C(explainer) + transfer:C(explainer)"
    plain, _ = fit_mixed_model(df, formula, "subject_uid")
    nested, _ = fit_mixed_model(df, formula, "subject_uid", {"cell": "0 + C(cell)"})
    assert wald_term_test(plain, "transfer:C(explainer)")["p_value"] > 0.05
    assert wald_term_test(nested, "transfer:C(explainer)")["p_value"] < 1e-3


def test_mixed_model_keeps_the_highest_likelihood_and_records_it():
    rng = np.random.default_rng(1)
    rows = []
    for s in range(30):
        subject = rng.normal()
        for c in range(3):
            cell = rng.normal(scale=0.5)
            for e in ("a", "b", "c"):
                rows.append({"y": subject + cell + 0.3 * (e == "b") + rng.normal(scale=0.2), "explainer": e,
                             "subject_uid": f"s{s}", "cell": str(c)})
    df = pd.DataFrame(rows)
    vc = {"cell": "0 + C(cell)", "subject_explainer": "0 + C(explainer)"}
    result, _ = fit_mixed_model(df, "y ~ C(explainer)", "subject_uid", vc)
    diagnostics = fit_diagnostics(result)
    assert diagnostics["reml_llf"] >= max(diagnostics[f"llf_{m}"] for m in MIXED_OPTIMIZERS) - 1e-8
    assert diagnostics["grad_norm"] < 1e-2
    assert diagnostics["optimizer"].endswith("+lbfgs")


def test_subject_level_tests_detect_effects_and_hold_level():
    rng = np.random.default_rng(0)
    null = rng.normal(size=(120, 3))
    shifted = null + np.array([0.6, 0.0, -0.3])
    assert hotelling_one_sample(shifted)[1] < 1e-3
    assert sign_flip_test(shifted, n_perm=2000) < 0.01
    assert sign_flip_test(null, n_perm=2000) > 0.05
    groups = np.repeat(["a", "b", "c"], 40)
    assert pillai_permutation_test(null, groups, n_perm=2000)[1] > 0.05
    shifted_group = null + (groups == "c")[:, None] * np.array([1.0, 0.0, 0.0])
    assert pillai_permutation_test(shifted_group, groups, n_perm=2000)[1] < 0.01


def test_cluster_bootstrap_spearman_interval():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(50), 4)
    x = rng.normal(size=200)
    res = cluster_bootstrap_spearman(x, x + rng.normal(size=200), clusters, n_boot=500)
    assert res["rho_ci_lower"] < res["rho"] < res["rho_ci_upper"] and res["rho_ci_lower"] > 0.4
    assert res["n_clusters"] == 50


def test_lateralization_sign_follows_imagined_hand():
    attr = torch.zeros(2, cfg.N_CHANNELS, cfg.N_TIMES)
    attr[:, cfg.HARMONIZED_CHANNELS.index("C3")] = 1.0
    L = lateralization_index(attr, torch.tensor([1, 0]))
    assert L[0] > 0.99 and L[1] < -0.99


def test_rowwise_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 21))
    B = np.round(rng.normal(size=(5, 21)), 1)
    B[:, :5] = 0.0
    expected = [spearmanr(a, b).statistic for a, b in zip(A, B)]
    np.testing.assert_allclose(rowwise_spearman(A, B), expected)


def test_map_accumulator_means():
    acc = MapAccumulator()
    attr = torch.rand(4, cfg.N_CHANNELS, cfg.N_TIMES)
    acc.add("saliency", attr, np.array([1, 1, 2, 2]), np.array([0, 0, 1, 1]), np.array([True, True, True, False]))
    rows, spatial, _ = acc.export()
    assert [r["n_trials"] for r in rows] == [2, 1, 1]
    np.testing.assert_allclose(spatial[0], attr[:2].sum(-1).mean(0).numpy(), rtol=1e-5)


def test_replicate_exclusion_removes_only_listed_replicates():
    from src.analysis.statistics import exclude_replicate_outputs

    frame = pd.DataFrame({"source": ["A", "A", "A", "B"], "model": ["m", "m", "n", "m"],
                          "replicate": [1, 2, 2, 2], "row": [0, 1, 2, 3]})
    excluded = pd.DataFrame({"source": ["A"], "model": ["m"], "replicate": [2], "held_out_balanced_accuracy": [0.5]})
    outputs = {"faithfulness": frame, "map_index": frame, "randomization": pd.DataFrame(),
               "ig_completeness": frame, "null_map_ig": frame, "ig_incomplete": frame, "spatial": np.zeros((4, 2))}
    kept = exclude_replicate_outputs(outputs, excluded)
    for key in ("map_index", "faithfulness", "ig_completeness", "null_map_ig", "ig_incomplete"):
        assert kept[key]["row"].tolist() == [0, 2, 3]
    assert kept["randomization"].empty
    assert kept["spatial"] is outputs["spatial"]


def test_h5_winner_must_beat_every_other_explainer():
    from src.analysis.statistics import test_h5

    rng = np.random.default_rng(0)
    subjects = [f"S_{i}" for i in range(30)]
    cells = {("F1_P1", "A"): {"saliency": 0.0, "gradient_input": 0.0, "integrated_gradients": 1.0, "smoothgrad": 0.0},
             ("F1_P1", "B"): {"saliency": 0.0, "gradient_input": 1.0, "integrated_gradients": 1.0, "smoothgrad": 0.0},
             ("parameter_sensitivity", "C"): {"saliency": 0.0, "gradient_input": 0.0, "integrated_gradients": 0.0,
                                              "smoothgrad": -1.0}}
    rows = []
    for (criterion, condition), offsets in cells.items():
        base = rng.normal(size=len(subjects))
        noise = {e: rng.normal(scale=0.1, size=len(subjects)) for e in offsets}
        noise["integrated_gradients"] = noise["gradient_input"] if condition == "B" else noise["integrated_gradients"]
        for e, offset in offsets.items():
            rows += [{"criterion": criterion, "model": "m", "condition": condition, "explainer": e,
                      "subject_uid": s, "value": v} for s, v in zip(subjects, base + offset + noise[e])]
    h5 = test_h5(pd.DataFrame(rows))
    winners = h5["cells"].set_index("condition")["winner"]
    assert winners["A"] == "integrated_gradients"
    assert winners["B"] == ""
    assert winners["C"] == "smoothgrad"
    assert h5["n_pairwise_tests"] == 17
    assert h5["supported"]
