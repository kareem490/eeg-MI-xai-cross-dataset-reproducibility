"""Supplementary analyses: descriptive summaries and sensitivity analyses of the main results.

Everything here reads the outputs of steps 0-5; nothing is trained or explained again.

Design and preprocessing
  filter_parameters       band-pass filter applied to every recording
  randomization_stages    stages of the cascading parameter randomization
Sensitivity analyses
  same_trial_comparison   within domain against after transfer when both domains use the same trials
  all_trial_maps          N_ERD, R_space and H3 from maps of all trials instead of the correct ones
  reliable_erd_subjects   the ERD-based results in subjects with reliable ERD maps
  h4_by_score             H4 with F1 in place of F2
  single_class_lateralization
                          the L results without the L values computed from the trials of one class only
Descriptive analyses
  domain_comparison       within domain against after transfer, pooled over architectures and explainers
  variance_shares         share of the faithfulness variance that lies between cells
  channel_shares          attribution mass on the sensorimotor and parietal channels
  time_shares             attribution mass early and late in the trial
  input_lateralization    lateralization index of the input amplitude itself
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src import config as cfg
from src.analysis.endpoints import FAITH_COLS, aggregate_replicates
from src.analysis.statistics import (CELL_VC, analysis_frame, coupling_subject_level, criterion_means,
                                     criterion_values, erd_ceilings, fit_protocol_models, prediction_tables,
                                     randomization_summary, rank_stability, test_h3, test_h4, test_h5)
from src.erd import erd_maps
from src.experiments.xai_pipeline import completed_jobs
from src.explanation_metrics import rowwise_spearman
from src.io_utils import write_csv
from src.stats import (cluster_bootstrap_spearman, fit_mixed_model, fixed_effects_table, holm, sign_flip_test,
                       wilcoxon_rank_biserial)

PRIMARY = cfg.PRIMARY_ANALYSIS
STATS_DIR = cfg.RESULTS_DIR / "statistics"
OUT_DIR = cfg.RESULTS_DIR / "supplementary"
EXPLAINERS = sorted(cfg.EXPLAINERS)
ONE_EXPLAINER = cfg.EXPLAINERS[0]
ROI = cfg.ROI_LEFT_SENSORIMOTOR + cfg.ROI_RIGHT_SENSORIMOTOR
PARIETAL = ["P1", "P2", "POz"]
NATIVE_RATES = {"BCI2a": 250.0, "OpenBMI": 1000.0, "Physionet": 160.0}
RELIABILITY_THRESHOLDS = [None, 0.5, 0.7]
SAME_TRIAL_PERMUTATIONS = 5000
TRIAL_ENDPOINTS = FAITH_COLS + ["lateralization"]
TRIAL_KEYS = ["target", "model", "subject", "trial_index"]


def _primary_jobs() -> List[Path]:
    return [d for d in completed_jobs() if d.parent.name == PRIMARY]


def _primary_correct(endpoints: pd.DataFrame) -> pd.DataFrame:
    d = endpoints[(endpoints["analysis"] == PRIMARY) & (endpoints["selection"] == "correct")
                  & (endpoints["explainer"] != cfg.RANDOM_EXPLAINER)].copy()
    d["subject_uid"] = d["target"] + "_" + d["subject"].astype(str)
    return d


def _paired_domain_test(per_subject: pd.DataFrame, column: str = None) -> dict:
    """Transfer against within domain on subject means; `per_subject` has Within and Transfer columns."""
    within = per_subject["Within"] if column is None else per_subject[(column, "Within")]
    transfer = per_subject["Transfer"] if column is None else per_subject[(column, "Transfer")]
    res = wilcoxon_rank_biserial(transfer.to_numpy(), within.to_numpy())
    return {"within": within.mean(), "transfer": transfer.mean(), "n_subjects": len(per_subject),
            "median_difference": res["median_difference"], "rank_biserial": res["rank_biserial"],
            "p_value": res["p_value"]}


# ---------------------------------------------------------------- design and preprocessing

def filter_parameters() -> pd.DataFrame:
    """The zero-phase FIR band-pass filter that MNE designs for each native sampling rate.

    The transition bandwidths follow MNE's automatic rule, min(max(0.25 f, 2), f) below the passband
    and min(max(0.25 f, 2), fs / 2 - f) above it; the -6 dB points lie in the middle of the transitions.
    """
    import mne

    rows = []
    low, high = cfg.FILTER_L_FREQ, cfg.FILTER_H_FREQ
    for name, sfreq in NATIVE_RATES.items():
        h = mne.filter.create_filter(None, sfreq, low, high, method="fir", phase="zero", verbose=False)
        low_trans = min(max(0.25 * low, 2.0), low)
        high_trans = min(max(0.25 * high, 2.0), sfreq / 2.0 - high)
        rows.append({"dataset": name, "native_rate_hz": sfreq, "filter_length": len(h),
                     "filter_length_s": len(h) / sfreq, "passband_low_hz": low, "passband_high_hz": high,
                     "lower_transition_hz": low_trans, "lower_minus_6db_hz": low - low_trans / 2.0,
                     "upper_transition_hz": high_trans, "upper_minus_6db_hz": high + high_trans / 2.0,
                     "resampled": bool(sfreq != cfg.SAMPLING_RATE), "mne_version": mne.__version__})
    return pd.DataFrame(rows)


def randomization_stages() -> pd.DataFrame:
    """Modules, layer types and parameter counts of every stage of the cascading randomization."""
    import torch.nn as nn

    from src.models import get_model
    from src.randomization import CASCADE_STAGES

    layers = (nn.Conv1d, nn.Conv2d, nn.Linear, nn.modules.batchnorm._BatchNorm, nn.LayerNorm)
    rows = []
    for model_name in cfg.MODELS:
        net = get_model(model_name)
        modules = dict(net.named_modules())
        total = sum(p.numel() for p in net.parameters())
        done = 0
        for stage, names in enumerate(CASCADE_STAGES[model_name], start=1):
            n = sum(p.numel() for name in names for p in modules[name].parameters())
            done += n
            kinds = sorted({type(sub).__name__ for name in names for sub in modules[name].modules()
                            if isinstance(sub, layers)})
            rows.append({"model": model_name, "stage": stage, "modules": ", ".join(names),
                         "layer_types": ", ".join(kinds), "n_parameters": n, "cumulative_share": done / total,
                         "total_parameters": total})
        if done != total:
            raise AssertionError(f"The randomization stages of {model_name} do not cover every parameter.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- same trials in both domains

def _primary_trials() -> pd.DataFrame:
    columns = ["domain", "source", "target", "model", "replicate", "subject", "trial_index", "correct",
               "explainer"] + TRIAL_ENDPOINTS
    frames = []
    for job in _primary_jobs():
        t = pd.read_parquet(job / "trials.parquet", columns=columns)
        frames.append(t[t["explainer"] != cfg.RANDOM_EXPLAINER])
    t = pd.concat(frames, ignore_index=True)
    for c in ("domain", "source", "target", "model", "explainer"):
        t[c] = t[c].astype(str)
    return t


def _trial_sets(trials: pd.DataFrame) -> Dict[str, tuple]:
    """Within-domain and transfer trials of the three trial sets, with a weight per within-domain trial.

    correct       the correctly classified trials of each model (the trial sets differ between domains);
    same_correct  the trials classified correctly by the within-domain model and by the transfer replicate;
                  each within-domain trial is weighted by the number of transfer replicates that share it;
    all           every trial, the same set in both domains.
    """
    within = trials[trials["domain"] == "Within"].copy()
    transfer = trials[trials["domain"] == "Transfer"]
    correct_within = within.loc[within["explainer"] == ONE_EXPLAINER, TRIAL_KEYS + ["correct"]]
    transfer = transfer.merge(correct_within.rename(columns={"correct": "correct_within"}), on=TRIAL_KEYS,
                              how="left")
    within["w"] = 1.0
    shared = transfer[transfer["correct"] & transfer["correct_within"].fillna(False).astype(bool)]
    counts = shared[shared["explainer"] == ONE_EXPLAINER].groupby(TRIAL_KEYS).size().rename("w").reset_index()
    same_within = within[within["correct"]].drop(columns="w").merge(counts, on=TRIAL_KEYS)
    return {"correct": (within[within["correct"]], transfer[transfer["correct"]]),
            "same_correct": (same_within, shared),
            "all": (within, transfer)}


def same_trial_comparison(trials: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Within domain against after transfer on the same trials of the same subjects.

    Trial values are averaged per target subject, architecture and explainer (after transfer over the
    trials of all replicates and both source datasets), then per subject over architectures and
    explainers, and compared with paired Wilcoxon tests (Holm over the faithfulness scores and L of
    each trial set). The Domain x Explainer term of H2 is tested on one vector per subject: the
    transfer-minus-within difference, centered over the explainers of each architecture, with a
    sign-flip permutation test.
    """
    keys = ["target", "model", "explainer", "subject"]
    domain_rows, explainer_rows = [], []
    for selection, (within, transfer) in _trial_sets(trials).items():
        weighted = within[TRIAL_ENDPOINTS].mul(within["w"], axis=0).assign(w=within["w"])
        sums = weighted.groupby([within[k] for k in keys]).sum()
        mean_within = sums[TRIAL_ENDPOINTS].div(sums["w"], axis=0)
        mean_transfer = transfer.groupby(keys)[TRIAL_ENDPOINTS].mean()
        both = mean_within.join(mean_transfer, lsuffix="_within", rsuffix="_transfer", how="inner").reset_index()
        both["subject_uid"] = both["target"] + "_" + both["subject"].astype(str)
        per = both.groupby("subject_uid")[[f"{c}_{d}" for c in TRIAL_ENDPOINTS
                                           for d in ("within", "transfer")]].mean()
        rows = []
        for c in TRIAL_ENDPOINTS:
            pair = per[[f"{c}_within", f"{c}_transfer"]].set_axis(["Within", "Transfer"], axis=1)
            rows.append({"trials": selection, "endpoint": "L" if c == "lateralization" else c,
                         **_paired_domain_test(pair),
                         "within_evaluations": int((within["explainer"] == ONE_EXPLAINER).sum()),
                         "transfer_evaluations": int((transfer["explainer"] == ONE_EXPLAINER).sum())})
        rows = pd.DataFrame(rows)
        rows["p_holm"] = holm(rows["p_value"])
        domain_rows.append(rows)

        for c in FAITH_COLS:
            means = both.groupby("explainer")[[f"{c}_within", f"{c}_transfer"]].mean()
            diff = both.assign(d=both[f"{c}_transfer"] - both[f"{c}_within"])
            diff["d"] = diff["d"] - diff.groupby(["subject_uid", "model"])["d"].transform("mean")
            vectors = diff.pivot_table(index="subject_uid", columns="explainer", values="d",
                                       aggfunc="mean").dropna()[EXPLAINERS[1:]]
            p = sign_flip_test(vectors.to_numpy(), n_perm=SAME_TRIAL_PERMUTATIONS)
            for e, m in means.iterrows():
                explainer_rows.append({"trials": selection, "score": c, "explainer": e,
                                       "within": m[f"{c}_within"], "transfer": m[f"{c}_transfer"],
                                       "domain_x_explainer_p": p, "n_subjects": len(vectors)})
    return {"domain": pd.concat(domain_rows, ignore_index=True), "explainers": pd.DataFrame(explainer_rows)}


def _primary_maps():
    frames, spatial, offset = [], [], 0
    for job in _primary_jobs():
        index = pd.read_parquet(job / "maps.parquet")
        with np.load(job / "maps.npz") as z:
            spatial.append(z["spatial"])
        index["row"] = np.arange(offset, offset + len(index))
        offset += len(index)
        frames.append(index)
    index = pd.concat(frames, ignore_index=True)
    for c in ("domain", "source", "target", "model", "explainer", "network"):
        index[c] = index[c].astype(str)
    return index, np.concatenate(spatial)


def _subject_profiles(index: pd.DataFrame, spatial: np.ndarray) -> pd.DataFrame:
    """Trial-weighted mean spatial profile per replicate, explainer, subject and class."""
    keys = ["domain", "source", "target", "model", "replicate", "explainer", "subject", "class"]
    grouped = index.groupby(keys, sort=True)
    codes = grouped.ngroup().to_numpy()
    weights = index["n_trials"].to_numpy(dtype=np.float64)
    sums = np.zeros((grouped.ngroups, spatial.shape[1]))
    np.add.at(sums, codes, spatial[index["row"].to_numpy()] * weights[:, None])
    groups = grouped.size().reset_index()[keys]
    groups["profile"] = list(sums / np.bincount(codes, weights=weights)[:, None])
    return groups


def _map_endpoints(profiles: pd.DataFrame, erd: dict) -> pd.DataFrame:
    """N_ERD and R_space of each profile; templates average the within-domain profiles of the source dataset,
    leaving the subject out within domain. Values are averaged over replicates and classes per subject."""
    prof = np.stack(profiles["profile"].to_numpy())
    erd_rows = np.stack([erd.get((t, int(s), int(c)), np.full(cfg.N_CHANNELS, np.nan))
                         for t, s, c in zip(profiles["target"], profiles["subject"], profiles["class"])])
    out = profiles.drop(columns="profile").copy()
    templates = {}
    for key, g in out[out["domain"] == "Within"].groupby(["target", "model", "explainer", "class"]):
        per_subject = dict(zip(g["subject"], prof[g.index]))
        templates[key] = (np.sum(list(per_subject.values()), axis=0), per_subject, len(per_subject))
    tpl = []
    for source, model, explainer, cls, domain, subject in zip(out["source"], out["model"], out["explainer"],
                                                              out["class"], out["domain"], out["subject"]):
        total, per_subject, n = templates[(source, model, explainer, cls)]
        tpl.append((total - per_subject[subject]) / (n - 1) if domain == "Within" else total / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["N_ERD"] = rowwise_spearman(prof, erd_rows)
        out["R_space"] = rowwise_spearman(np.stack(tpl), prof)
    out["subject_uid"] = out["target"] + "_" + out["subject"].astype(str)
    return out.groupby(["domain", "source", "target", "model", "explainer", "subject_uid"],
                       as_index=False)[["N_ERD", "R_space"]].mean()


def all_trial_maps(endpoints: pd.DataFrame, erd_table: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """N_ERD, R_space and H3 from maps of all trials, the same trial set in both domains.

    Per-trial maps are not stored. The stored subject profiles of the correctly and incorrectly
    classified trials are therefore combined, weighted by their trial counts, into all-trials
    profiles. The profiles of the correct trials are processed in the same way for comparison.
    """
    index, spatial = _primary_maps()
    index = index[(index["network"] == "trained") & (index["explainer"] != cfg.RANDOM_EXPLAINER)]
    erd = erd_maps(erd_table)
    erd_reproducibility = _primary_correct(endpoints)
    erd_reproducibility = erd_reproducibility[erd_reproducibility["domain"] == "Transfer"].drop_duplicates(
        ["source", "target", "subject_uid"])[["source", "target", "subject_uid", "R_space_ERD"]]
    domain_rows, h3_rows = [], []
    for trials, selection in (("correct", index["correct"].astype(bool)), ("all", pd.Series(True, index.index))):
        maps = _map_endpoints(_subject_profiles(index[selection], spatial), erd)
        per = maps.groupby(["subject_uid", "domain"])[["N_ERD", "R_space"]].mean().unstack("domain").dropna()
        for c in ("N_ERD", "R_space"):
            domain_rows.append({"trials": trials, "endpoint": c, **_paired_domain_test(per, c)})
        x = maps[maps["domain"] == "Transfer"].merge(erd_reproducibility, on=["source", "target", "subject_uid"])
        cells = []
        for (s, t, m, e), g in x.groupby(["source", "target", "model", "explainer"]):
            res = wilcoxon_rank_biserial(g["R_space"].to_numpy(), g["R_space_ERD"].to_numpy())
            cells.append({"trials": trials, "source": s, "target": t, "model": m, "explainer": e,
                          "R_space_xai": g["R_space"].mean(), "R_space_erd": g["R_space_ERD"].mean(),
                          "rank_biserial": res["rank_biserial"], "p_value": res["p_value"]})
        cells = pd.DataFrame(cells)
        cells["p_holm"] = holm(cells["p_value"])
        h3_rows.append(cells)
    return {"domain": pd.DataFrame(domain_rows), "h3": pd.concat(h3_rows, ignore_index=True)}


# ---------------------------------------------------------------- reliable ERD maps

def reliable_erd_subjects(endpoints: pd.DataFrame, reliability_subjects: pd.DataFrame,
                          reliability_templates: pd.DataFrame, deltas: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The ERD-based results repeated in the subjects whose ERD maps are reliable.

    A subject is kept when the split-half reliability of its ERD maps, averaged over the two classes,
    reaches the threshold; the selection uses only the EEG. For every subset: N_ERD per domain and
    explainer, the transfer-minus-within test of N_ERD, H3 and H4 as in the main analysis (primary
    scaling), and the slope of the change in N_ERD on the change in accuracy (RQ).
    """
    per_subject = reliability_subjects.groupby(["dataset", "subject"], as_index=False)["reliability"].mean()
    per_subject["subject_uid"] = per_subject["dataset"] + "_" + per_subject["subject"].astype(str)
    ceilings = erd_ceilings(reliability_subjects, reliability_templates)
    deltas = deltas.dropna(subset=["d_N_ERD"])
    summary, n_erd, h4_rows = [], [], []
    for threshold in RELIABILITY_THRESHOLDS:
        subset = "all subjects" if threshold is None else f"reliability >= {threshold}"
        keep = per_subject if threshold is None else per_subject[per_subject["reliability"] >= threshold]
        e = endpoints.merge(keep[["dataset", "subject"]].rename(columns={"dataset": "target"}),
                            on=["target", "subject"])
        df = analysis_frame(e, PRIMARY)
        if df.empty:
            continue
        means = df.groupby(["domain", "explainer", "subject_uid"])["N_ERD"].mean()
        means = means.groupby(level=["domain", "explainer"]).mean().rename("N_ERD").reset_index()
        n_erd.append(means.assign(subset=subset))
        domain = df.groupby(["subject_uid", "domain"])["N_ERD"].mean().unstack("domain").dropna()
        test = _paired_domain_test(domain)
        h3 = test_h3(e, PRIMARY, ceilings)
        h4 = test_h4(e, PRIMARY)["pooled"]
        h4_rows.append(h4.drop(columns="messages").assign(subset=subset))
        d = deltas[deltas["subject_uid"].isin(keep["subject_uid"])]
        result, _ = fit_mixed_model(d, "d_N_ERD ~ dP + C(explainer) + C(model) + C(condition)", "subject_uid",
                                    CELL_VC)
        slope = fixed_effects_table(result).set_index("term").loc["dP"] if result is not None else {}
        summary.append({
            "subset": subset, "n_subjects": df["subject_uid"].nunique(),
            **{f"n_{d}": int((keep["dataset"] == d).sum()) for d in cfg.DATASETS},
            "N_ERD_within": test["within"], "N_ERD_transfer": test["transfer"],
            "N_ERD_median_difference": test["median_difference"], "N_ERD_rank_biserial": test["rank_biserial"],
            "N_ERD_p_value": test["p_value"], "N_ERD_n_subjects": test["n_subjects"],
            "h3_xai_more_reproducible": int(((h3["p_holm"] < cfg.ALPHA) & (h3["rank_biserial"] > 0)).sum()),
            "h3_xai_less_reproducible": int(((h3["p_holm"] < cfg.ALPHA) & (h3["rank_biserial"] < 0)).sum()),
            "h3_xai_above_corrected_erd": int((h3["R_space_xai"] > h3["R_space_erd_disattenuated"]).sum()),
            "h3_cells": len(h3), "R_space_xai": h3["R_space_xai"].mean(), "R_space_erd": h3["R_space_erd"].mean(),
            "R_space_erd_corrected": h3["R_space_erd_disattenuated"].mean(),
            "rq_slope": slope.get("estimate", np.nan), "rq_ci_lower": slope.get("ci_lower", np.nan),
            "rq_ci_upper": slope.get("ci_upper", np.nan), "rq_p_value": slope.get("p_value", np.nan),
            "rq_n_subjects": d["subject_uid"].nunique()})
    return {"summary": pd.DataFrame(summary), "n_erd": pd.concat(n_erd, ignore_index=True),
            "h4": pd.concat(h4_rows, ignore_index=True)}


def h4_by_score(endpoints: pd.DataFrame) -> pd.DataFrame:
    """The H4 correlations of src.analysis.statistics.test_h4 with F2 (the H4 score) and with F1.

    The F2 rows reproduce h4_faithfulness_vs_erd_pooled_<analysis>.csv; the mixed-model slopes are
    not refitted.
    """
    rows = []
    for analysis in cfg.ANALYSES:
        df = analysis_frame(endpoints, analysis)
        for score in ("F2", "F1"):
            for op in cfg.PERTURBATION_OPERATORS:
                d = df.copy()
                d["z"] = d.groupby(["model", "explainer"])[f"{score}_{op}"].transform(
                    lambda v: (v - v.mean()) / v.std(ddof=0))
                d = d.dropna(subset=["z", "N_ERD"])
                cell = d.groupby(["subject_uid", "cell"])
                d["z_between"] = cell["z"].transform("mean")
                d["z_within"] = d["z"] - d["z_between"]
                means = cell[["z", "N_ERD"]].mean().reset_index()
                parts = {"within_cell": (d["z_within"], d["N_ERD"] - cell["N_ERD"].transform("mean"),
                                         d["subject_uid"]),
                         "between_cell": (means["z"], means["N_ERD"], means["subject_uid"])}
                for part, (x, y, clusters) in parts.items():
                    rho = cluster_bootstrap_spearman(x.to_numpy(), y.to_numpy(), clusters.to_numpy())
                    lo, hi = rho["rho_ci_lower"], rho["rho_ci_upper"]
                    rows.append({"analysis": analysis, "score": score, "operator": op, "component": part, **rho,
                                 "related": bool(lo > 0 or hi < 0),
                                 "negligible": bool(lo > -cfg.NEGLIGIBLE_CORRELATION
                                                    and hi < cfg.NEGLIGIBLE_CORRELATION)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- lateralization from one class

def two_class_lateralization(by_replicate: pd.DataFrame) -> pd.DataFrame:
    """Sets L to missing where the correct trials of a subject x replicate cover one class only.

    L is the mean of the two class means. When one class has no correct trials, step 5 keeps the mean of
    the other class; L_hemisphere_bias, half the difference of the two class means, is then missing.
    """
    out = by_replicate.copy()
    one_class = out["L"].notna() & out["L_hemisphere_bias"].isna()
    out.loc[one_class, "L"] = np.nan
    return out


def single_class_share(by_replicate: pd.DataFrame) -> pd.DataFrame:
    """Share of the subject x replicate L values (primary analysis, correct trials) that rest on one class."""
    d = by_replicate[(by_replicate["analysis"] == PRIMARY) & (by_replicate["selection"] == "correct")
                     & by_replicate["L"].notna()]
    d = d.assign(one_class=d["L_hemisphere_bias"].isna())
    rows = [{"domain": "all", "target": "all", "n_values": len(d), "single_class_share": d["one_class"].mean()}]
    for (domain, target), g in d.groupby(["domain", "target"]):
        rows.append({"domain": domain, "target": target, "n_values": len(g),
                     "single_class_share": g["one_class"].mean()})
    return pd.DataFrame(rows)


def _l_results(endpoints: pd.DataFrame, rand_subject: pd.DataFrame) -> list:
    """The L results that are cheap to recompute: means, the domain test, rank stability and H5 winners."""
    rows = []
    means = analysis_frame(endpoints, PRIMARY).groupby(["domain", "explainer"])["L"].mean()
    rows += [("mean L", PRIMARY, f"{domain} | {explainer}", "mean", v) for (domain, explainer), v in means.items()]
    test = domain_comparison(endpoints).set_index("endpoint").loc["L"]
    rows += [("within against transfer (Table S22)", PRIMARY, "all", s, test[s])
             for s in ("within", "transfer", "rank_biserial", "p_value")]
    kendall = rank_stability(criterion_means(endpoints, pd.DataFrame()))["kendall_w"]
    rows += [("Kendall W of the L ranks", PRIMARY, r.model, "kendall_w", r.kendall_w)
             for r in kendall[kendall["criterion"] == "L"].itertuples()]
    cells = test_h5(criterion_values(endpoints, rand_subject))["cells"]
    won = cells[(cells["criterion"] == "L") & (cells["winner"] != "")]["winner"].value_counts()
    rows += [("H5 cells won on L", PRIMARY, e, "n_cells", int(won.get(e, 0))) for e in cfg.EXPLAINERS]
    rows.append(("H5 cells won, all criteria", PRIMARY, "all", "n_cells", int((cells["winner"] != "").sum())))
    return rows


def _l_model_results(terms: pd.DataFrame, slopes: pd.DataFrame) -> list:
    """The L rows of the mixed-model terms (Eq. 7 and directed) and of the RQ slopes."""
    rows = []
    for r in terms[terms["endpoint"] == "L"].itertuples():
        rows += [("mixed-model term", r.analysis, r.term, s, getattr(r, s)) for s in ("p_value", "p_holm")]
    for r in slopes[slopes["endpoint"] == "L"].itertuples():
        rows += [("RQ slope of L", r.analysis, "dP", s, getattr(r, s)) for s in ("slope", "p_value", "p_holm")]
    return rows


def single_class_lateralization(by_replicate: pd.DataFrame, endpoints: pd.DataFrame, terms: pd.DataFrame,
                                slopes: pd.DataFrame, rand_subject: pd.DataFrame,
                                pred: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Every L result of step 5 repeated without the L values that rest on one class only.

    `endpoints`, `terms` and `slopes` are the step-5 outputs (all L values); the mixed models of the
    physiology family (N_ERD and L, Holm as in step 5) and the RQ slopes are refitted on the subject
    endpoints rebuilt from `by_replicate` after `two_class_lateralization`.
    """
    two_class = aggregate_replicates(two_class_lateralization(by_replicate))
    refit_terms = pd.concat([fit_protocol_models(two_class, a, {"physiology": ["N_ERD", "L"]})["terms"]
                             for a in cfg.ANALYSES], ignore_index=True)
    refit_slopes = pd.concat([coupling_subject_level(two_class, pred, a)["slopes"] for a in cfg.ANALYSES],
                             ignore_index=True)
    columns = ["result", "analysis", "item", "statistic"]
    variants = {
        "all_values": _l_results(endpoints, rand_subject) + _l_model_results(terms, slopes),
        "two_class_values": _l_results(two_class, rand_subject) + _l_model_results(refit_terms, refit_slopes),
    }
    frames = [pd.DataFrame(rows, columns=columns + [name]).set_index(columns) for name, rows in variants.items()]
    return {"share": single_class_share(by_replicate), "comparison": pd.concat(frames, axis=1).reset_index()}


def _randomization_subjects() -> pd.DataFrame:
    frames = [pd.read_parquet(d / "randomization.parquet") for d in completed_jobs()]
    frames = [f for f in frames if len(f)]
    return randomization_summary(pd.concat(frames, ignore_index=True))["subject"] if frames else pd.DataFrame()


# ---------------------------------------------------------------- descriptive analyses

def domain_comparison(endpoints: pd.DataFrame) -> pd.DataFrame:
    """Within domain against after transfer on subject means over architectures, conditions and the
    four explainers (primary analysis, correct trials); Holm over the four faithfulness scores and,
    separately, over N_ERD and L."""
    d = _primary_correct(endpoints)
    rows = []
    for y in FAITH_COLS + ["N_ERD", "L"]:
        per = d.groupby(["subject_uid", "domain"])[y].mean().unstack("domain").dropna()
        rows.append({"endpoint": y, **_paired_domain_test(per)})
    out = pd.DataFrame(rows)
    faithfulness = out["endpoint"].isin(FAITH_COLS)
    out.loc[faithfulness, "p_holm"] = holm(out.loc[faithfulness, "p_value"])
    out.loc[~faithfulness, "p_holm"] = holm(out.loc[~faithfulness, "p_value"])
    return out


def variance_shares(endpoints: pd.DataFrame, fits: pd.DataFrame) -> pd.DataFrame:
    """Share of the variance of each faithfulness score between subject x architecture x condition cells,
    and the variance components of the main H2 mixed model as shares of their sum."""
    components = ["subject_variance", "cell_variance", "subject_explainer_variance",
                  "subject_domain_explainer_variance", "residual_variance"]
    rows = []
    for analysis in cfg.ANALYSES:
        d = endpoints[(endpoints["analysis"] == analysis) & (endpoints["selection"] == "correct")
                      & (endpoints["explainer"] != cfg.RANDOM_EXPLAINER)]
        cell = d["target"] + "_" + d["subject"].astype(str) + "_" + d["model"] + "_" + d["source"]
        for score in FAITH_COLS:
            fit = fits[(fits["analysis"] == analysis) & (fits["endpoint"] == score)
                       & (fits["model_type"] == "protocol")].iloc[0]
            total = sum(fit[c] for c in components)
            rows.append({"analysis": analysis, "score": score,
                         "between_cell_share": np.var(d.groupby(cell)[score].transform("mean")) / np.var(d[score]),
                         **{f"{c}_share": fit[c] / total for c in components}})
    return pd.DataFrame(rows)


def channel_shares(population_maps: pd.DataFrame) -> pd.DataFrame:
    """Share of the population spatial profile (primary analysis, all conditions) on the sensorimotor
    region of interest and on P1, P2 and POz, and the three channels with the largest share."""
    maps = population_maps[population_maps["analysis"] == PRIMARY]
    mean = maps.groupby(["model", "explainer"])[cfg.HARMONIZED_CHANNELS].mean()
    mean = mean.div(mean.sum(axis=1), axis=0)
    out = pd.DataFrame({
        "roi_share": mean[ROI].sum(axis=1),
        "parietal_share": mean[PARIETAL].sum(axis=1),
        "top_channels": mean.apply(lambda r: ", ".join(r.sort_values(ascending=False).index[:3]), axis=1)})
    out["roi_share_flat_map"] = len(ROI) / cfg.N_CHANNELS
    out["parietal_share_flat_map"] = len(PARIETAL) / cfg.N_CHANNELS
    return out.reset_index()


def time_shares() -> pd.DataFrame:
    """Share of the subject temporal profiles (all channels summed, trained networks, correct trials)
    in the first 0.5 s and in the last second after the cue, per architecture, explainer and domain."""
    early, late = int(0.5 * cfg.SAMPLING_RATE), int(cfg.SAMPLING_RATE)
    frames = []
    for job in _primary_jobs():
        index = pd.read_parquet(job / "maps.parquet")
        with np.load(job / "maps.npz") as z:
            temporal = z["temporal"]
        total = temporal.sum(axis=1)
        index["early_share"] = temporal[:, :early].sum(axis=1) / total
        index["late_share"] = temporal[:, -late:].sum(axis=1) / total
        frames.append(index[index["correct"] & (index["network"] == "trained")])
    d = pd.concat(frames, ignore_index=True)
    for c in ("domain", "target", "model", "explainer"):
        d[c] = d[c].astype(str)
    per_subject = d.groupby(["model", "explainer", "domain", "target", "subject"])[["early_share", "late_share"]].mean()
    out = per_subject.groupby(["model", "explainer", "domain"]).mean().reset_index()
    out["early_share_flat_profile"] = early / cfg.N_TIMES
    out["late_share_flat_profile"] = late / cfg.N_TIMES
    return out


def input_lateralization() -> pd.DataFrame:
    """Lateralization index L of the absolute input amplitude over the sensorimotor ROI, in the
    motor-imagery window and in the baseline; per trial, averaged per class, then over the two
    classes of each subject."""
    from src.data import load_dataset

    channels = cfg.HARMONIZED_CHANNELS
    left = [channels.index(c) for c in cfg.ROI_LEFT_SENSORIMOTOR]
    right = [channels.index(c) for c in cfg.ROI_RIGHT_SENSORIMOTOR]
    rows = []
    for name in cfg.DATASETS:
        ds = load_dataset(name)
        for window, X in (("motor_imagery", ds.X), ("baseline", ds.X_baseline)):
            mass = np.abs(X).sum(axis=-1)
            left_mass, right_mass = mass[:, left].sum(axis=1), mass[:, right].sum(axis=1)
            contra = np.where(ds.y == 1, left_mass, right_mass)
            ipsi = np.where(ds.y == 1, right_mass, left_mass)
            trials = pd.DataFrame({"subject": ds.subjects, "cls": ds.y, "L": (contra - ipsi) / (contra + ipsi)})
            per_subject = trials.groupby(["subject", "cls"])["L"].mean().groupby("subject").mean()
            rows.append({"dataset": name, "window": window, "L_input": per_subject.mean(),
                         "sd": per_subject.std(), "n_subjects": len(per_subject)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- runner

def run_supplementary() -> None:
    endpoints = pd.read_csv(STATS_DIR / "subject_endpoints.csv")
    erd_table = pd.read_csv(cfg.RESULTS_DIR / "erd" / "erd_subject_class.csv")
    tables = {
        "filter_parameters": filter_parameters,
        "randomization_stages": randomization_stages,
        "domain_comparison": lambda: domain_comparison(endpoints),
        "variance_shares": lambda: variance_shares(endpoints, pd.read_csv(STATS_DIR / "mixed_model_fits.csv")),
        "channel_shares": lambda: channel_shares(pd.read_csv(STATS_DIR / "population_maps.csv")),
        "time_shares": time_shares,
        "input_lateralization": input_lateralization,
        "h4_by_score": lambda: h4_by_score(endpoints),
    }
    for name, build in tables.items():
        print(f"{name} ...", flush=True)
        write_csv(build(), OUT_DIR / f"{name}.csv")

    print("same_trials ...", flush=True)
    same = same_trial_comparison(_primary_trials())
    write_csv(same["domain"], OUT_DIR / "same_trials_domain.csv")
    write_csv(same["explainers"], OUT_DIR / "same_trials_explainers.csv")

    print("all_trial_maps ...", flush=True)
    maps = all_trial_maps(endpoints, erd_table)
    write_csv(maps["domain"], OUT_DIR / "all_trial_maps_domain.csv")
    write_csv(maps["h3"], OUT_DIR / "all_trial_maps_h3.csv")

    print("reliable_erd ...", flush=True)
    reliable = reliable_erd_subjects(endpoints, pd.read_csv(STATS_DIR / "erd_reliability_subjects.csv"),
                                     pd.read_csv(STATS_DIR / "erd_reliability_templates.csv"),
                                     pd.read_parquet(STATS_DIR / f"rq5_subject_deltas_{PRIMARY}.parquet"))
    for key, table in reliable.items():
        write_csv(table, OUT_DIR / f"reliable_erd_{key}.csv")

    print("single_class_lateralization ...", flush=True)
    run_single_class_lateralization(endpoints)
    print(f"Supplementary tables written to {OUT_DIR}")


def run_single_class_lateralization(endpoints: pd.DataFrame) -> None:
    by_replicate = pd.read_parquet(STATS_DIR / "subject_endpoints_by_replicate.parquet")
    for c in ("analysis", "domain", "source", "target", "model", "explainer", "selection"):
        by_replicate[c] = by_replicate[c].astype(str)
    slopes = pd.concat([pd.read_csv(STATS_DIR / f"rq5_subject_slopes_{a}.csv") for a in cfg.ANALYSES],
                       ignore_index=True)
    result = single_class_lateralization(by_replicate, endpoints, pd.read_csv(STATS_DIR / "mixed_model_terms.csv"),
                                         slopes, _randomization_subjects(), prediction_tables())
    write_csv(result["share"], OUT_DIR / "single_class_l_share.csv")
    write_csv(result["comparison"], OUT_DIR / "single_class_l_sensitivity.csv")
