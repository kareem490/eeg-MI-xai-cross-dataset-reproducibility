"""Aggregation of raw experiment outputs into subject-level endpoint tables.

The inferential unit is the subject. Trial-level values are averaged within each
subject before any statistic is computed, and replicate models are averaged per
subject afterwards (seed aggregation).

Trial selections:
  correct          - correctly classified trials (primary analyses);
  incorrect        - misclassified trials (secondary);
  high_conf_error  - misclassified trials with predicted-class probability >= HIGH_CONFIDENCE_THRESHOLD.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src import config as cfg
from src.erd import erd_maps
from src.experiments.xai_pipeline import completed_jobs
from src.explanation_metrics import rowwise_cosine, rowwise_spearman

META = ["analysis", "domain", "source", "target", "model", "replicate"]
OPS = cfg.PERTURBATION_OPERATORS
FAITH_COLS = [f"{f}_{op}" for op in OPS for f in ("F1", "F2")]
REL_COLS = [f"{f}_rel_{op}" for op in OPS for f in ("F1", "F2")]
RANDOM_AUC_COLS = [f"auc_random_{op}" for op in OPS]


def _subject_trial_endpoints(trials: pd.DataFrame) -> pd.DataFrame:
    for op in OPS:
        for f in ("F1", "F2"):
            trials[f"{f}_rel_{op}"] = trials[f"{f}_{op}"] / trials["p_pred"]
    selections = {
        "correct": trials["correct"],
        "incorrect": ~trials["correct"],
        "high_conf_error": (~trials["correct"]) & (trials["p_pred"] >= cfg.HIGH_CONFIDENCE_THRESHOLD),
    }
    keys = META + ["explainer", "subject"]
    out = []
    for name, mask in selections.items():
        t = trials[mask]
        if t.empty:
            continue
        g = t.groupby(keys, observed=True)
        faith = g[FAITH_COLS + REL_COLS + RANDOM_AUC_COLS].mean()
        faith["n_trials"] = g.size()
        lat = (t[t["explainer"] != cfg.RANDOM_EXPLAINER]
               .groupby(keys + ["true_class"], observed=True)["lateralization"].mean().unstack("true_class"))
        lat = lat.reindex(columns=range(cfg.N_CLASSES))
        faith = faith.join(pd.DataFrame({"L": lat.mean(axis=1), "L_hemisphere_bias": (lat[1] - lat[0]) / 2.0}))
        faith["selection"] = name
        out.append(faith.reset_index())
    return pd.concat(out, ignore_index=True)


def ig_relative_gap(frame: pd.DataFrame) -> pd.Series:
    """|sum(A) - (F(x) - F(0))| / |F(x) - F(0)| of every Integrated Gradients map in `frame`.

    Computed in single precision, as in the step schedule of src.xai.adaptive_integrated_gradients.
    """
    gap = frame["ig_completeness_gap"].astype(np.float32).abs()
    return gap / frame["ig_output_change"].astype(np.float32).abs().clip(lower=np.float32(cfg.EPSILON))


def _ig_completeness_summary(trials: pd.DataFrame) -> dict:
    """Per-job summary of the Integrated Gradients completeness check and the steps used."""
    if "ig_completeness_gap" not in trials:
        return {}
    ig = trials[trials["explainer"] == "integrated_gradients"]
    relative = ig_relative_gap(ig)
    row = {k: ig[k].iloc[0] for k in META}
    row.update({"n_trials": len(ig), "median_relative_gap": relative.median(), "max_relative_gap": relative.max(),
                "share_incomplete": (relative > cfg.IG_COMPLETENESS_TOLERANCE).mean(),
                "median_baseline_p_pred": ig["ig_baseline_p_pred"].median()})
    if "ig_steps" in ig:
        row.update({f"n_steps_{n}": int((ig["ig_steps"] == n).sum()) for n in cfg.IG_STEP_SCHEDULE})
    return row


def _incomplete_ig_maps(frame: pd.DataFrame, maps: str, columns: list) -> pd.DataFrame:
    """Integrated Gradients maps whose completeness gap still exceeds the tolerance after the step schedule."""
    if "ig_completeness_gap" not in frame:
        return pd.DataFrame()
    ig = frame[frame["ig_completeness_gap"].notna()]
    relative = ig_relative_gap(ig)
    failing = relative > cfg.IG_COMPLETENESS_TOLERANCE
    keep = [c for c in META + columns + ["ig_steps", "ig_output_change", "ig_completeness_gap"] if c in ig]
    out = ig.loc[failing, keep].copy()
    out["relative_gap"] = relative[failing]
    out.insert(0, "maps", maps)
    return out


def load_job_outputs() -> Dict[str, object]:
    """Reads every completed XAI job and returns subject-level faithfulness, maps and randomization data,
    and the Integrated Gradients completeness records."""
    faith, map_index, spatial, temporal, randomization, completeness = [], [], [], [], [], []
    null_ig, incomplete = [], []
    offset = 0
    for d in completed_jobs():
        trials = pd.read_parquet(d / "trials.parquet")
        for c in ("analysis", "domain", "source", "target", "model", "explainer"):
            trials[c] = trials[c].astype(str)
        faith.append(_subject_trial_endpoints(trials))
        completeness.append(_ig_completeness_summary(trials))
        incomplete.append(_incomplete_ig_maps(trials, "explained trials",
                                              ["subject", "trial_index", "true_class", "pred_class", "correct"]))
        idx = pd.read_parquet(d / "maps.parquet")
        with np.load(d / "maps.npz") as z:
            spatial.append(z["spatial"])
            temporal.append(z["temporal"])
        idx["row"] = np.arange(offset, offset + len(idx))
        offset += len(idx)
        map_index.append(idx)
        rand = pd.read_parquet(d / "randomization.parquet")
        if len(rand):
            randomization.append(rand)
            incomplete.append(_incomplete_ig_maps(rand, "randomization test", ["subject", "trial_index", "stage_name"]))
        null_path = d / "null_map_ig.parquet"
        if null_path.exists():
            null = pd.read_parquet(null_path)
            if len(null):
                null_ig.append(null)
                incomplete.append(_incomplete_ig_maps(null, "null maps", ["subject", "trial_index", "true_class"]))
    if not faith:
        raise RuntimeError("No completed XAI jobs found. Run scripts/04_run_xai.py first.")
    incomplete = [f for f in incomplete if len(f)]
    return {
        "faithfulness": pd.concat(faith, ignore_index=True),
        "map_index": pd.concat(map_index, ignore_index=True),
        "spatial": np.concatenate(spatial),
        "temporal": np.concatenate(temporal),
        "randomization": pd.concat(randomization, ignore_index=True) if randomization else pd.DataFrame(),
        "ig_completeness": pd.DataFrame([c for c in completeness if c]),
        "null_map_ig": pd.concat(null_ig, ignore_index=True) if null_ig else pd.DataFrame(),
        "ig_incomplete": (pd.concat(incomplete, ignore_index=True) if incomplete else
                          pd.DataFrame(columns=["maps", *META, "subject", "trial_index", "ig_steps",
                                                "ig_output_change", "ig_completeness_gap", "relative_gap"])),
    }


def _templates(index: pd.DataFrame, spatial: np.ndarray, temporal: np.ndarray):
    """Source-domain templates: mean within-domain subject profile per (dataset, model, explainer, class, network).

    Only profiles of correctly classified trials enter a template. Trained-network profiles
    form the templates of the trained networks, and profiles of the fully randomized networks
    form separate templates, so that the reproducibility of randomized-network maps measures
    what architecture and input statistics produce without learning. The per-subject
    contributions are kept so that within-domain comparisons can use a leave-one-subject-out
    template.
    """
    src = index[(index["domain"] == "Within") & index["correct"]]
    templates = {}
    for key, g in src.groupby(["target", "model", "explainer", "class", "network"]):
        rows = g["row"].to_numpy()
        templates[key] = {
            "subjects": g["subject"].to_numpy(),
            "spatial_sum": spatial[rows].sum(axis=0), "temporal_sum": temporal[rows].sum(axis=0),
            "spatial": dict(zip(g["subject"], spatial[rows])), "temporal": dict(zip(g["subject"], temporal[rows])),
            "n": len(rows),
        }
    return templates


def map_endpoints(outputs: Dict[str, object], erd_table: pd.DataFrame) -> pd.DataFrame:
    """N_ERD, R_space, cosine and R_time for every subject-level profile, then averaged over classes."""
    index = outputs["map_index"].copy()
    spatial, temporal = outputs["spatial"], outputs["temporal"]
    erd = erd_maps(erd_table)

    erd_rows = np.stack([erd.get((t, s, c), np.full(cfg.N_CHANNELS, np.nan))
                         for t, s, c in zip(index["target"], index["subject"], index["class"])])
    index["N_ERD"] = rowwise_spearman(spatial[index["row"]], erd_rows)
    index.loc[np.isnan(erd_rows).any(axis=1), "N_ERD"] = np.nan

    templates = _templates(index, spatial, temporal)
    tpl_s = np.full((len(index), cfg.N_CHANNELS), np.nan)
    tpl_t = np.full((len(index), cfg.N_TIMES), np.nan)
    columns = zip(index["source"], index["model"], index["explainer"], index["class"], index["network"],
                  index["domain"], index["subject"])
    for i, (source, model, explainer, cls, network, domain, subject) in enumerate(columns):
        tpl = templates.get((source, model, explainer, cls, network))
        if tpl is None:
            continue
        if domain == "Within":
            if subject not in tpl["spatial"] or tpl["n"] < 2:
                continue
            tpl_s[i] = (tpl["spatial_sum"] - tpl["spatial"][subject]) / (tpl["n"] - 1)
            tpl_t[i] = (tpl["temporal_sum"] - tpl["temporal"][subject]) / (tpl["n"] - 1)
        else:
            tpl_s[i] = tpl["spatial_sum"] / tpl["n"]
            tpl_t[i] = tpl["temporal_sum"] / tpl["n"]
    has = ~np.isnan(tpl_s).any(axis=1)
    rows = index["row"].to_numpy()
    for col in ("R_space", "cosine_space", "R_time"):
        index[col] = np.nan
    index.loc[has, "R_space"] = rowwise_spearman(tpl_s[has], spatial[rows[has]])
    index.loc[has, "cosine_space"] = rowwise_cosine(tpl_s[has], spatial[rows[has]])
    index.loc[has, "R_time"] = rowwise_spearman(tpl_t[has], temporal[rows[has]])

    keys = META + ["explainer", "subject", "network", "correct"]
    per_subject = index.groupby(keys, observed=True)[["N_ERD", "R_space", "cosine_space", "R_time"]].mean().reset_index()
    trained = per_subject[per_subject["network"] == "trained"].drop(columns="network")
    null = per_subject[per_subject["network"] == "randomized"].drop(columns="network")
    null = null.rename(columns={c: f"{c}_null" for c in ["N_ERD", "R_space", "cosine_space", "R_time"]})
    merged = trained.merge(null, on=keys[:-2] + ["correct"], how="left")
    merged["selection"] = np.where(merged["correct"], "correct", "incorrect")
    return merged.drop(columns="correct")


def erd_reproducibility(erd_table: pd.DataFrame, pairs) -> pd.DataFrame:
    """Spearman similarity of ERD maps between a source-dataset template and each subject.

    Within a dataset the template leaves the subject out; across datasets the template
    averages all subjects of the source dataset. Values are averaged over classes.
    """
    erd = erd_maps(erd_table)
    rows = []
    for source, target in pairs:
        for cls in range(cfg.N_CLASSES):
            src = {s: m for (d, s, c), m in erd.items() if d == source and c == cls}
            tgt = {s: m for (d, s, c), m in erd.items() if d == target and c == cls}
            if len(src) < 2:
                continue
            total = np.sum(list(src.values()), axis=0)
            for s, m in tgt.items():
                tpl = (total - src[s]) / (len(src) - 1) if source == target else total / len(src)
                rho = rowwise_spearman(tpl[None], m[None])[0]
                rows.append({"source": source, "target": target, "subject": s, "class": cls, "R_space_ERD": rho})
    df = pd.DataFrame(rows)
    return df.groupby(["source", "target", "subject"], as_index=False)["R_space_ERD"].mean()


def population_maps(outputs: Dict[str, object]) -> pd.DataFrame:
    """Mean spatial profile per condition, architecture and explainer (trained network, correct trials).

    Profiles are averaged over classes and replicates within each subject first, then over subjects.
    """
    idx = outputs["map_index"]
    sel = idx[(idx["network"] == "trained") & idx["correct"]]
    values = pd.DataFrame(outputs["spatial"][sel["row"].to_numpy()], columns=cfg.HARMONIZED_CHANNELS)
    keys = ["analysis", "domain", "source", "target", "model", "explainer"]
    frame = pd.concat([sel[keys + ["subject"]].reset_index(drop=True), values], axis=1)
    per_subject = frame.groupby(keys + ["subject"])[cfg.HARMONIZED_CHANNELS].mean()
    out = per_subject.groupby(level=keys)[cfg.HARMONIZED_CHANNELS].mean()
    out["n_subjects"] = per_subject.groupby(level=keys).size()
    return out.reset_index()


def build_endpoints(outputs: Dict[str, object], erd_table: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Subject-level endpoints per replicate and aggregated over replicates."""
    faith = outputs["faithfulness"]
    maps = map_endpoints(outputs, erd_table)
    keys = META + ["explainer", "subject", "selection"]
    by_replicate = faith.merge(maps, on=keys, how="left")
    pairs = by_replicate[["source", "target"]].drop_duplicates().itertuples(index=False)
    erd_rep = erd_reproducibility(erd_table, list(pairs))
    by_replicate = by_replicate.merge(erd_rep, on=["source", "target", "subject"], how="left")
    return by_replicate, aggregate_replicates(by_replicate)


def aggregate_replicates(by_replicate: pd.DataFrame) -> pd.DataFrame:
    """Subject-level endpoints: the mean over the replicates that explained each subject."""
    keys = META + ["explainer", "subject", "selection"]
    value_cols = [c for c in by_replicate.columns if c not in keys + ["n_trials"]]
    agg = by_replicate.groupby([k for k in keys if k != "replicate"], observed=True)
    subject = agg[value_cols].mean()
    subject["n_trials"] = agg["n_trials"].sum()
    subject["n_replicates"] = agg.size()
    return subject.reset_index()
