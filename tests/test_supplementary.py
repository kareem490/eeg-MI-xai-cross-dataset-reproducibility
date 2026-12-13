import numpy as np
import pandas as pd

from src import config as cfg
from src.analysis.endpoints import aggregate_replicates
from src.analysis.supplementary import (_subject_profiles, domain_comparison, randomization_stages,
                                        single_class_share, two_class_lateralization)


def test_randomization_stages_cover_every_parameter():
    stages = randomization_stages()
    last = stages.groupby("model").tail(1)
    assert set(last["model"]) == set(cfg.MODELS)
    assert np.allclose(last["cumulative_share"], 1.0)


def test_subject_profiles_weight_by_trial_count():
    index = pd.DataFrame({"domain": "Within", "source": "A", "target": "A", "model": "m", "replicate": 0,
                          "explainer": "saliency", "subject": [1, 1, 2], "class": 0,
                          "correct": [True, False, True], "n_trials": [3, 1, 2], "row": [0, 1, 2]})
    spatial = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    profiles = _subject_profiles(index, spatial).set_index("subject")["profile"]
    assert np.allclose(profiles[1], [0.75, 0.25])
    assert np.allclose(profiles[2], [0.5, 0.5])


def test_domain_comparison_holm_families():
    rng = np.random.default_rng(0)
    rows = []
    for subject in range(30):
        for domain, shift in (("Within", 0.0), ("Transfer", 0.05)):
            for explainer in cfg.EXPLAINERS:
                values = {c: rng.normal(0.05 + shift, 0.01) for c in ("F1_P1", "F2_P1", "F1_P2", "F2_P2")}
                rows.append({"analysis": cfg.PRIMARY_ANALYSIS, "selection": "correct", "domain": domain,
                             "target": "A", "subject": subject, "explainer": explainer, **values,
                             "N_ERD": rng.normal(0.1, 0.05), "L": rng.normal(0.0, 0.01)})
    out = domain_comparison(pd.DataFrame(rows)).set_index("endpoint")
    assert (out.loc[["F1_P1", "F2_P1", "F1_P2", "F2_P2"], "rank_biserial"] == 1.0).all()
    faithfulness = out.loc[["F1_P1", "F2_P1", "F1_P2", "F2_P2"]]
    assert (faithfulness["p_holm"] >= faithfulness["p_value"]).all()
    family = out.loc[["N_ERD", "L"]]
    smallest = family["p_value"].idxmin()
    assert np.isclose(family.loc[smallest, "p_holm"], min(1.0, 2 * family.loc[smallest, "p_value"]))


def _replicate_rows(l_values, bias_values):
    """Subject x replicate L values of one subject, explainer and condition, one row per replicate."""
    n = len(l_values)
    return pd.DataFrame({"analysis": cfg.PRIMARY_ANALYSIS, "domain": "Transfer", "source": "A", "target": "B",
                         "model": "m", "replicate": range(n), "explainer": "saliency", "subject": 1,
                         "selection": "correct", "n_trials": 10, "L": l_values, "L_hemisphere_bias": bias_values})


def test_two_class_lateralization_drops_only_one_class_values():
    rows = _replicate_rows([0.1, 0.5, np.nan], [0.05, np.nan, np.nan])
    out = two_class_lateralization(rows)
    assert np.isclose(out["L"].iloc[0], 0.1)
    assert out["L"].iloc[1:].isna().all()
    assert np.isclose(rows["L"].iloc[1], 0.5)


def test_replicate_mean_of_l_without_one_class_values():
    rows = _replicate_rows([0.1, 0.5], [0.05, np.nan])
    assert np.isclose(aggregate_replicates(rows)["L"].iloc[0], 0.3)
    assert np.isclose(aggregate_replicates(two_class_lateralization(rows))["L"].iloc[0], 0.1)


def test_single_class_share():
    rows = _replicate_rows([0.1, 0.5, 0.2, np.nan], [0.05, np.nan, -0.1, np.nan])
    share = single_class_share(rows).set_index("domain")
    assert share.loc["all", "n_values"] == 3
    assert np.isclose(share.loc["all", "single_class_share"], 1 / 3)
