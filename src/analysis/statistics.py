"""Subject-level statistical analysis mapped one-to-one onto the study hypotheses.

H1  Zero-shot balanced accuracy is lower than within-dataset LOSO performance.
H2  Faithfulness shows Domain x Explainer and/or Dataset x Explainer effects.
H3  Exact attribution maps are less reproducible across datasets than the broad
    sensorimotor ERD organization (same similarity metric applied to both maps).
H4  Faithfulness and ERD concordance are related but non-equivalent.
H5  No single explainer is best for every dataset, architecture and criterion.
RQ4 Explainer-rank stability (Kendall's W and pairwise tau).
RQ5 Coupling between prediction degradation and explanation degradation.

Every test uses subject-level values. Holm correction is applied within each
hypothesis family. No pass/fail thresholds are applied to faithfulness or
parameter-randomization similarity.

Random effects follow the design. All explainers of one subject, architecture and
condition are computed on the same trials, so the mixed models of the explanation
endpoints give every subject a random intercept, every subject x architecture x
condition cell a nested random intercept, and every subject a random explainer profile
(overall and per domain). The H2 terms are confirmed with tests on one vector per
subject: a sign-flip permutation test of the transfer-minus-within explainer profile
(Domain x Explainer) and a permutation MANOVA of the explainer profile across target
datasets (Dataset x Explainer). Every mixed model is fitted with several optimizers and the
fit with the highest REML likelihood is kept (src.stats.fit_mixed_model); the optimizer, the
likelihoods and the gradient norm at the solution are written to mixed_model_fits.csv.

H4 separates the association of faithfulness and ERD concordance between cells from
the association between explainers within a cell. Its main result is the Spearman
correlation of each part with a subject-cluster bootstrap interval, which makes no
assumption about the dependence between the rows of a subject; a mixed model adds the
slopes adjusted for explainer, architecture and domain. H5 counts an explainer as the winner of
a cell only when it is significantly better than every other explainer on the same subjects,
with the Holm correction over all pairwise tests of all cells.
The split-half reliability of the subjects' ERD maps gives the noise ceiling of every
comparison against ERD maps (H3 and N_ERD).

Sensitivity analysis: the full analysis is repeated without the source replicates
whose held-out balanced accuracy does not exceed cfg.REPLICATE_EXCLUSION_BACC,
removing their predictions, attributions and templates, and written to
statistics/sensitivity_replicate_exclusion.
"""

import itertools
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src import config as cfg
from src.analysis.endpoints import FAITH_COLS, build_endpoints, load_job_outputs, population_maps
from src.erd import split_half_reliability
from src.io_utils import write_csv, write_parquet
from src.metrics import bootstrap_mean_ci, functional_gate
from src.stats import (cluster_bootstrap_spearman, fit_diagnostics, fit_mixed_model, fixed_effects_table,
                       friedman_test, holm, hotelling_one_sample, kendall_tau, kendall_w, pillai_permutation_test,
                       sign_flip_test, spearman_with_ci, variance_components, wald_term_test, wilcoxon_rank_biserial)

STATS_DIR = cfg.RESULTS_DIR / "statistics"
PRIMARY = cfg.PRIMARY_ANALYSIS
ENDPOINT_FAMILIES = {
    "faithfulness": FAITH_COLS,
    "physiology": ["N_ERD", "L"],
    "reproducibility": ["R_space", "R_time"],
}
MIXED_TERMS = {
    "Domain x Explainer": "transfer:C(explainer)",
    "Dataset x Explainer": "C(dataset):C(explainer)",
    "Domain x Architecture": "transfer:C(model)",
}
H2_TERMS = ["Domain x Explainer", "Dataset x Explainer"]
MIXED_FORMULA = ("{y} ~ transfer + C(explainer) + C(model) + C(dataset) + transfer:C(explainer) "
                 "+ transfer:C(model) + C(dataset):C(explainer)")
DIRECTED_FORMULA = "{y} ~ C(condition) + C(explainer) + C(model) + C(condition):C(explainer)"
# Variance components nested in subjects (see the module docstring)
CELL_VC = {"cell": "0 + C(cell)", "subject_explainer": "0 + C(explainer)"}
ENDPOINT_VC = {**CELL_VC, "subject_domain_explainer": "0 + C(domain_explainer)"}
H4_FORMULA = "N_ERD ~ F2z_within + F2z_between + C(explainer) + C(model) + transfer"


def fit_record(result, messages, **keys) -> dict:
    """One row of mixed_model_fits.csv: design, convergence diagnostics and variance components."""
    if result is None:
        return {**keys, "converged": False, "messages": " | ".join(messages)}
    return {**keys, "n_obs": int(result.nobs), "n_subjects": int(result.model.n_groups),
            "converged": bool(result.converged), **fit_diagnostics(result), **variance_components(result),
            "messages": " | ".join(messages)}


def condition_label(domain: pd.Series, source: pd.Series, target: pd.Series) -> pd.Series:
    return pd.Series(np.where(domain == "Within", "Within-" + target, source + "->" + target), index=domain.index)


def analysis_frame(endpoints: pd.DataFrame, analysis: str, selection: str = "correct",
                   include_random: bool = False) -> pd.DataFrame:
    """Within-domain rows (always primary scaling) plus transfer rows of the requested analysis."""
    e = endpoints[endpoints["selection"] == selection]
    within = e[(e["analysis"] == PRIMARY) & (e["domain"] == "Within")]
    transfer = e[(e["analysis"] == analysis) & (e["domain"] == "Transfer")]
    df = pd.concat([within, transfer], ignore_index=True)
    if not include_random:
        df = df[df["explainer"] != cfg.RANDOM_EXPLAINER]
    df = df.copy()
    df["transfer"] = (df["domain"] == "Transfer").astype(int)
    df["dataset"] = df["target"]
    df["subject_uid"] = df["target"] + "_" + df["subject"].astype(str)
    df["condition"] = condition_label(df["domain"], df["source"], df["target"])
    df["cell"] = df["model"] + "|" + df["condition"]
    df["domain_explainer"] = df["domain"] + "|" + df["explainer"]
    return df


# ---------------------------------------------------------------- prediction and H1

def prediction_tables() -> Dict[str, pd.DataFrame]:
    loso_subject = pd.read_csv(cfg.RESULTS_DIR / "loso" / "loso_subject_metrics.csv")
    transfer_subject = pd.read_csv(cfg.RESULTS_DIR / "transfer" / "subject_metrics.csv")
    conditions = pd.read_csv(cfg.RESULTS_DIR / "transfer" / "condition_metrics.csv")
    return {"loso_subject": loso_subject, "transfer_subject": transfer_subject, "conditions": conditions}


def test_h1(pred: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Same-subject comparison of in-domain LOSO and zero-shot balanced accuracy."""
    loso = pred["loso_subject"].rename(columns={"dataset": "target", "balanced_accuracy": "bacc_loso"})
    zs = pred["transfer_subject"]
    zs = zs[(zs["analysis"] == PRIMARY) & (zs["domain"] == "Transfer")]
    paired = zs.merge(loso[["target", "model", "subject", "bacc_loso"]], on=["target", "model", "subject"])
    rows = []
    for (s, t, m), g in paired.groupby(["source", "target", "model"]):
        res = wilcoxon_rank_biserial(g["balanced_accuracy"].to_numpy(), g["bacc_loso"].to_numpy())
        rows.append({"source": s, "target": t, "model": m, "bacc_zero_shot": g["balanced_accuracy"].mean(),
                     "bacc_loso": g["bacc_loso"].mean(), **res})
    contrasts = pd.DataFrame(rows)
    contrasts["p_holm"] = holm(contrasts["p_value"])

    long = pd.concat([
        pd.DataFrame({"bacc": paired["bacc_loso"], "transfer": 0, "model": paired["model"],
                      "dataset": paired["target"], "subject_uid": paired["target"] + "_" + paired["subject"].astype(str)})
        .drop_duplicates(["model", "subject_uid"]),
        pd.DataFrame({"bacc": paired["balanced_accuracy"], "transfer": 1, "model": paired["model"],
                      "dataset": paired["target"], "subject_uid": paired["target"] + "_" + paired["subject"].astype(str)}),
    ], ignore_index=True)
    result, messages = fit_mixed_model(long, "bacc ~ transfer + C(model) + C(dataset)", "subject_uid",
                                       {"subject_model": "0 + C(model)"})
    coef = fixed_effects_table(result) if result is not None else pd.DataFrame()
    fit = fit_record(result, messages, analysis=PRIMARY, endpoint="balanced_accuracy", model_type="h1",
                     family="prediction")
    return {"contrasts": contrasts, "model": coef, "messages": messages, "fits": pd.DataFrame([fit])}


# ---------------------------------------------------------------- mixed models and H2

def fit_protocol_models(endpoints: pd.DataFrame, analysis: str,
                        families: Dict[str, list] = None) -> Dict[str, pd.DataFrame]:
    df = analysis_frame(endpoints, analysis)
    terms, coefs, fits = [], [], []
    for family, cols in (families or ENDPOINT_FAMILIES).items():
        for y in cols:
            for kind, formula in (("protocol", MIXED_FORMULA), ("directed", DIRECTED_FORMULA)):
                result, messages = fit_mixed_model(df, formula.format(y=y), "subject_uid", ENDPOINT_VC)
                fits.append(fit_record(result, messages, analysis=analysis, endpoint=y, model_type=kind,
                                       family=family))
                if result is None:
                    continue
                table = fixed_effects_table(result)
                table.insert(0, "endpoint", y)
                table.insert(0, "model_type", kind)
                table.insert(0, "analysis", analysis)
                coefs.append(table)
                if kind == "protocol":
                    for label, prefix in MIXED_TERMS.items():
                        terms.append({"analysis": analysis,
                                      "family": family if label in H2_TERMS else f"{family}_architecture",
                                      "endpoint": y, "term": label, **wald_term_test(result, prefix)})
                else:
                    terms.append({"analysis": analysis, "family": f"{family}_directed", "endpoint": y,
                                  "term": "Condition x Explainer (directed)",
                                  **wald_term_test(result, "C(condition):C(explainer)")})
    terms = pd.DataFrame(terms)
    terms["p_holm"] = np.nan
    for family, g in terms.groupby("family"):
        terms.loc[g.index, "p_holm"] = holm(g["p_value"])
    return {"terms": terms, "coefficients": pd.concat(coefs, ignore_index=True) if coefs else pd.DataFrame(),
            "fits": pd.DataFrame(fits)}


def subject_explainer_profiles(df: pd.DataFrame, y: str) -> Dict[str, pd.DataFrame]:
    """One explainer profile per subject for the subject-level H2 tests.

    Scores are centered on the mean of the four explainers within each subject x
    architecture x condition cell, which removes everything the explainers share, then
    averaged over transfer conditions and architectures. Returned are the transfer-minus-
    within profile and the mean of the within and transfer profiles, both without the
    first explainer (the centered profile sums to zero).
    """
    d = df.dropna(subset=[y]).copy()
    d["centered"] = d[y] - d.groupby(["subject_uid", "cell"])[y].transform("mean")
    per_cell = d.pivot_table(index=["subject_uid", "dataset", "model", "transfer"], columns="explainer",
                             values="centered").dropna()
    per_domain = per_cell.groupby(level=["subject_uid", "dataset", "transfer"]).mean()
    within = per_domain.xs(0, level="transfer")
    transfer = per_domain.xs(1, level="transfer")
    within, transfer = within.align(transfer, join="inner", axis=0)
    keep = list(within.columns[1:])
    return {"domain": (transfer - within)[keep], "profile": ((transfer + within) / 2.0)[keep]}


def h2_subject_level(endpoints: pd.DataFrame, analysis: str) -> pd.DataFrame:
    """Tests of the H2 terms on one explainer-profile vector per subject."""
    df = analysis_frame(endpoints, analysis)
    rows = []
    for y in FAITH_COLS:
        profiles = subject_explainer_profiles(df, y)
        domain = profiles["domain"].to_numpy()
        t2, p_f = hotelling_one_sample(domain)
        rows.append({"analysis": analysis, "endpoint": y, "term": "Domain x Explainer",
                     "test": "Hotelling T2, sign-flip permutation", "statistic": t2, "p_parametric": p_f,
                     "p_value": sign_flip_test(domain), "n_subjects": len(domain)})
        profile = profiles["profile"]
        groups = profile.index.get_level_values("dataset").to_numpy()
        pillai, p_perm = pillai_permutation_test(profile.to_numpy(), groups)
        rows.append({"analysis": analysis, "endpoint": y, "term": "Dataset x Explainer",
                     "test": "Pillai trace, label permutation", "statistic": pillai, "p_parametric": np.nan,
                     "p_value": p_perm, "n_subjects": len(profile)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    return out


def decide_h2(terms: pd.DataFrame, subject_level: pd.DataFrame) -> dict:
    """H2 is supported by a term that is significant in the mixed model and in the subject-level test."""
    t = terms[(terms["family"] == "faithfulness") & terms["term"].isin(H2_TERMS)]
    t = t.merge(subject_level[["endpoint", "term", "p_holm"]].rename(columns={"p_holm": "p_holm_subject"}),
                on=["endpoint", "term"], how="left")
    t["mixed"] = t["p_holm"] < cfg.ALPHA
    t["confirmed"] = t["mixed"] & (t["p_holm_subject"] < cfg.ALPHA)
    counts = "; ".join(f"{term} {int(g['mixed'].sum())}/{len(g)} (confirmed {int(g['confirmed'].sum())})"
                       for term, g in t.groupby("term"))
    return {"n_tests": len(t), "n_significant": int(t["mixed"].sum()), "n_confirmed": int(t["confirmed"].sum()),
            "detail": counts, "min_p_holm": float(t["p_holm"].min()) if len(t) else np.nan,
            "supported": bool(t["confirmed"].any())}


# ---------------------------------------------------------------- H3

def erd_ceilings(subjects: pd.DataFrame, templates: pd.DataFrame) -> pd.DataFrame:
    """Noise ceilings of the comparisons against ERD maps per source dataset and target subject.

    The ceiling is the correlation expected between two maps with identical true patterns
    given their reliabilities: sqrt(r_subject * r_template) for R_space_ERD and sqrt(r_subject)
    for N_ERD, where attribution profiles are treated as noise-free. Reliabilities are
    clipped to [0, 1] and ceilings averaged over classes.
    """
    s = subjects.assign(r=subjects["reliability"].clip(0.0, 1.0)).rename(columns={"dataset": "target"})
    t = templates.assign(r_template=templates["reliability"].clip(0.0, 1.0)).rename(columns={"dataset": "source"})
    pairs = s[["target", "subject", "class", "r"]].merge(t[["source", "class", "r_template"]], on="class")
    pairs["R_space_ERD_ceiling"] = np.sqrt(pairs["r"] * pairs["r_template"])
    pairs["N_ERD_ceiling"] = np.sqrt(pairs["r"])
    return pairs.groupby(["source", "target", "subject"], as_index=False)[["R_space_ERD_ceiling", "N_ERD_ceiling"]].mean()


def erd_reliability_summary(subjects: pd.DataFrame, templates: pd.DataFrame) -> pd.DataFrame:
    per_subject = subjects.groupby(["dataset", "subject"]).agg(n_trials=("n_trials", "sum"),
                                                               split_half_rho=("split_half_rho", "mean"),
                                                               reliability=("reliability", "mean"))
    per_subject["N_ERD_ceiling"] = subjects.assign(c=np.sqrt(subjects["reliability"].clip(0.0, 1.0))).groupby(
        ["dataset", "subject"])["c"].mean()
    out = per_subject.groupby(level="dataset").agg(
        n_subjects=("reliability", "size"), median_trials=("n_trials", "median"),
        mean_split_half_rho=("split_half_rho", "mean"), mean_reliability=("reliability", "mean"),
        median_reliability=("reliability", "median"), mean_N_ERD_ceiling=("N_ERD_ceiling", "mean"))
    out["template_reliability"] = templates.groupby("dataset")["reliability"].mean()
    return out.reset_index()


def test_h3(endpoints: pd.DataFrame, analysis: str, ceilings: pd.DataFrame) -> pd.DataFrame:
    """Transfer reproducibility of attribution maps versus ERD maps for the same target subjects.

    References per condition: maps of the fully randomized networks against their own
    template, and the ERD value corrected for the noise ceiling of the ERD maps.
    """
    df = analysis_frame(endpoints, analysis)
    df = df[df["domain"] == "Transfer"].merge(ceilings[["source", "target", "subject", "R_space_ERD_ceiling"]],
                                              on=["source", "target", "subject"], how="left")
    rows = []
    for (s, t, m, e), g in df.groupby(["source", "target", "model", "explainer"]):
        res = wilcoxon_rank_biserial(g["R_space"].to_numpy(), g["R_space_ERD"].to_numpy())
        ceiling = g["R_space_ERD_ceiling"].mean()
        rows.append({"analysis": analysis, "source": s, "target": t, "model": m, "explainer": e,
                     "R_space_xai": g["R_space"].mean(), "R_space_erd": g["R_space_ERD"].mean(),
                     "erd_noise_ceiling": ceiling,
                     "R_space_erd_disattenuated": g["R_space_ERD"].mean() / ceiling if ceiling > 0 else np.nan,
                     "R_space_randomized_network": g["R_space_null"].mean(), **res})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    return out


def decide_h3(h3: pd.DataFrame) -> dict:
    sig_lower = h3[(h3["p_holm"] < cfg.ALPHA) & (h3["rank_biserial"] < 0)]
    sig_higher = h3[(h3["p_holm"] < cfg.ALPHA) & (h3["rank_biserial"] > 0)]
    above_ceiling = int((h3["R_space_xai"] > h3["R_space_erd_disattenuated"]).sum())
    return {"n_tests": len(h3), "n_xai_less_reproducible": len(sig_lower), "n_xai_more_reproducible": len(sig_higher),
            "n_xai_above_disattenuated_erd": above_ceiling, "supported": bool(len(sig_lower) > len(h3) / 2)}


# ---------------------------------------------------------------- H4

def test_h4(endpoints: pd.DataFrame, analysis: str) -> Dict[str, pd.DataFrame]:
    """Association between faithfulness (F2) and ERD concordance, split into two parts.

    F2 is standardized within architecture and explainer. Its mean over the explainers of
    a subject x architecture x condition cell (between-cell part) and each explainer's
    deviation from that mean (within-cell part) are related to N_ERD separately: the
    between-cell part compares subjects, architectures and conditions, the within-cell part
    compares explainers on the same trials. The main result is the Spearman correlation of
    each part with a subject-cluster bootstrap interval (whole subjects are resampled, so
    no dependence structure within a subject is assumed): an interval that excludes zero
    marks a related part, an interval inside +/- cfg.NEGLIGIBLE_CORRELATION a negligible
    one. Both parts also enter one mixed model, which gives their slopes adjusted for
    explainer, architecture and domain. The cell table gives one correlation across
    subjects per domain, architecture and explainer (transfer conditions averaged per subject).
    """
    df = analysis_frame(endpoints, analysis)
    f2 = [f"F2_{op}" for op in cfg.PERTURBATION_OPERATORS]
    per_subject = df.groupby(["domain", "model", "explainer", "subject_uid"], as_index=False)[f2 + ["N_ERD"]].mean()
    rows = []
    for (dom, m, e), g in per_subject.groupby(["domain", "model", "explainer"]):
        for op in cfg.PERTURBATION_OPERATORS:
            res = spearman_with_ci(g[f"F2_{op}"].to_numpy(), g["N_ERD"].to_numpy())
            rows.append({"analysis": analysis, "domain": dom, "model": m, "explainer": e, "operator": op, **res})
    cells = pd.DataFrame(rows)
    cells["p_holm"] = holm(cells["p_value"])

    pooled, fits = [], []
    for op in cfg.PERTURBATION_OPERATORS:
        d = df.copy()
        d["F2z"] = d.groupby(["model", "explainer"])[f"F2_{op}"].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
        d = d.dropna(subset=["F2z", "N_ERD"])
        cell = d.groupby(["subject_uid", "cell"])
        d["F2z_between"] = cell["F2z"].transform("mean")
        d["F2z_within"] = d["F2z"] - d["F2z_between"]
        result, messages = fit_mixed_model(d, H4_FORMULA, "subject_uid", ENDPOINT_VC)
        fits.append(fit_record(result, messages, analysis=analysis, endpoint="N_ERD", model_type=f"h4_F2_{op}",
                               family="h4"))
        table = fixed_effects_table(result).set_index("term") if result is not None else None
        means = cell[["F2z", "N_ERD"]].mean().reset_index()
        parts = {"within_cell": (d["F2z_within"], d["N_ERD"] - cell["N_ERD"].transform("mean"), d["subject_uid"]),
                 "between_cell": (means["F2z"], means["N_ERD"], means["subject_uid"])}
        for component, (x, y, clusters) in parts.items():
            rho = cluster_bootstrap_spearman(x.to_numpy(), y.to_numpy(), clusters.to_numpy())
            row = {"analysis": analysis, "operator": op, "component": component, **rho,
                   "related": bool(rho["rho_ci_lower"] > 0 or rho["rho_ci_upper"] < 0),
                   "negligible": bool(rho["rho_ci_lower"] > -cfg.NEGLIGIBLE_CORRELATION
                                      and rho["rho_ci_upper"] < cfg.NEGLIGIBLE_CORRELATION),
                   "slope_per_sd": np.nan, "slope_ci_lower": np.nan, "slope_ci_upper": np.nan, "p_value": np.nan}
            if table is not None:
                slope = table.loc[f"F2z_{component.split('_')[0]}"]
                row.update({"slope_per_sd": slope["estimate"], "slope_ci_lower": slope["ci_lower"],
                            "slope_ci_upper": slope["ci_upper"], "p_value": slope["p_value"]})
            row["messages"] = " | ".join(messages)
            pooled.append(row)
    pooled = pd.DataFrame(pooled)
    if len(pooled):
        pooled.insert(pooled.columns.get_loc("p_value") + 1, "p_holm", holm(pooled["p_value"]))
    return {"cells": cells, "pooled": pooled, "fits": pd.DataFrame(fits)}


# ---------------------------------------------------------------- parameter randomization

def randomization_summary(randomization: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if randomization.empty:
        return {"trajectories": pd.DataFrame(), "summary": pd.DataFrame()}
    keys = ["analysis", "domain", "source", "target", "model", "explainer"]
    per_subject = (randomization.groupby(keys + ["subject", "stage", "stage_name"], observed=True)
                   [["rho_signed", "rho_abs"]].mean().reset_index())
    trajectories = per_subject.groupby(keys + ["stage", "stage_name"], observed=True)[
        ["rho_signed", "rho_abs"]].mean().reset_index()
    rows = []
    for key, g in per_subject.groupby(keys + ["subject"], observed=True):
        g = g.sort_values("stage")
        pos = g["stage"].to_numpy() / max(g["stage"].max(), 1)
        rows.append({**dict(zip(keys + ["subject"], key)),
                     "terminal_rho_signed": g["rho_signed"].iloc[-1], "terminal_rho_abs": g["rho_abs"].iloc[-1],
                     "auc_rho_signed": float(np.trapezoid(g["rho_signed"], pos)),
                     "auc_rho_abs": float(np.trapezoid(g["rho_abs"], pos))})
    subject = pd.DataFrame(rows)
    summary = subject.groupby(keys, observed=True)[["terminal_rho_signed", "terminal_rho_abs", "auc_rho_signed",
                                                    "auc_rho_abs"]].mean().reset_index()
    return {"trajectories": trajectories, "subject": subject, "summary": summary}


# ---------------------------------------------------------------- RQ4 and H5

CRITERIA = {f"{f}_{op}": True for op in cfg.PERTURBATION_OPERATORS for f in ("F1", "F2")}
CRITERIA.update({"N_ERD": True, "L": True, "parameter_sensitivity": False})


def criterion_means(endpoints: pd.DataFrame, rand_subject: pd.DataFrame) -> pd.DataFrame:
    df = analysis_frame(endpoints, PRIMARY)
    cols = [c for c in CRITERIA if c != "parameter_sensitivity"]
    means = df.groupby(["condition", "model", "explainer"])[cols].mean().reset_index()
    if len(rand_subject):
        r = rand_subject[rand_subject["analysis"] == PRIMARY].copy()
        r["condition"] = condition_label(r["domain"], r["source"], r["target"])
        sens = r.groupby(["condition", "model", "explainer"])["auc_rho_abs"].mean().rename("parameter_sensitivity")
        means = means.merge(sens.reset_index(), on=["condition", "model", "explainer"], how="left")
    return means


def rank_stability(means: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Kendall's W and pairwise tau of explainer ranks across conditions.

    Reported descriptively: the rank lists share architectures and subjects, so the
    independence behind the textbook p-values of W and tau does not hold.
    """
    ranks, w_rows, tau_rows = [], [], []
    for crit, higher in CRITERIA.items():
        if crit not in means.columns:
            continue
        wide = means.pivot_table(index=["model", "condition"], columns="explainer", values=crit)
        r = wide.rank(axis=1, ascending=not higher, method="average")
        ranks.append(r.reset_index().melt(id_vars=["model", "condition"], var_name="explainer",
                                          value_name="rank").assign(criterion=crit))
        for model, rm in list(r.groupby(level="model")) + [("all", r)]:
            rm = rm.dropna()
            w_rows.append({"criterion": crit, "model": model, "n_rank_lists": len(rm),
                           "kendall_w": kendall_w(rm.to_numpy())[0]})
            if model == "all":
                continue
            conds = rm.index.get_level_values("condition")
            for a, b in itertools.combinations(range(len(rm)), 2):
                tau_rows.append({"criterion": crit, "model": model, "condition_a": conds[a], "condition_b": conds[b],
                                 "kendall_tau": kendall_tau(rm.iloc[a].to_numpy(), rm.iloc[b].to_numpy())[0]})
    return {"ranks": pd.concat(ranks, ignore_index=True), "kendall_w": pd.DataFrame(w_rows),
            "pairwise_tau": pd.DataFrame(tau_rows)}


def criterion_values(endpoints: pd.DataFrame, rand_subject: pd.DataFrame) -> pd.DataFrame:
    """Subject-level value of every H5 criterion per condition, architecture and explainer (primary analysis)."""
    df = analysis_frame(endpoints, PRIMARY)
    cols = [c for c in CRITERIA if c != "parameter_sensitivity"]
    values = df.melt(id_vars=["condition", "model", "explainer", "subject_uid"], value_vars=cols,
                     var_name="criterion")
    if len(rand_subject):
        r = rand_subject[rand_subject["analysis"] == PRIMARY]
        r = pd.DataFrame({"condition": condition_label(r["domain"].astype(str), r["source"].astype(str),
                                                       r["target"].astype(str)),
                          "model": r["model"].astype(str), "explainer": r["explainer"].astype(str),
                          "subject_uid": r["target"].astype(str) + "_" + r["subject"].astype(str),
                          "criterion": "parameter_sensitivity", "value": r["auc_rho_abs"]})
        r = r.groupby(["condition", "model", "explainer", "subject_uid", "criterion"], as_index=False)["value"].mean()
        values = pd.concat([values, r], ignore_index=True)
    return values


def test_h5(values: pd.DataFrame) -> Dict[str, object]:
    """Winning explainer per condition x architecture x criterion, tested on the same subjects.

    In every cell all pairs of explainers are compared with paired Wilcoxon tests, and the Holm
    correction is applied over all pairwise tests of all cells. An explainer wins a cell when it
    is significantly better than every other explainer of the cell, the direction being that of
    the test (matched-pairs rank-biserial correlation). The Friedman test of every cell (Holm over
    cells) is reported descriptively. H5 is supported when the winners include more than one
    explainer.
    """
    cell_rows, pair_rows = [], []
    for (crit, model, cond), g in values.groupby(["criterion", "model", "condition"]):
        wide = g.pivot_table(index="subject_uid", columns="explainer", values="value").dropna()
        if len(wide) < 5 or wide.shape[1] < 3:
            continue
        names = list(wide.columns)
        x = wide.to_numpy() * (1.0 if CRITERIA[crit] else -1.0)
        cell_rows.append({"criterion": crit, "model": model, "condition": cond, "n_subjects": len(wide),
                          "n_explainers": len(names), "best": names[int(np.argmax(x.mean(axis=0)))],
                          "friedman_p": friedman_test(x)})
        for i, j in itertools.combinations(range(len(names)), 2):
            res = wilcoxon_rank_biserial(x[:, i], x[:, j])
            pair_rows.append({"criterion": crit, "model": model, "condition": cond,
                              "explainer_a": names[i], "explainer_b": names[j],
                              "mean_difference": float(np.mean(wide.iloc[:, i] - wide.iloc[:, j])),
                              "rank_biserial_a_better": res["rank_biserial"], "p_value": res["p_value"]})
    cells, pairs = pd.DataFrame(cell_rows), pd.DataFrame(pair_rows)
    cells["friedman_p_holm"] = holm(cells["friedman_p"])
    pairs["higher_is_better"] = pairs["criterion"].map(CRITERIA)
    pairs["p_holm"] = holm(pairs["p_value"])
    significant = pairs["p_holm"] < cfg.ALPHA
    pairs["significantly_better"] = np.where(~significant, "",
                                             np.where(pairs["rank_biserial_a_better"] > 0, pairs["explainer_a"],
                                                      pairs["explainer_b"]))
    key = ["criterion", "model", "condition"]
    beaten = pairs[pairs["significantly_better"] != ""].groupby(key + ["significantly_better"]).size()
    cells["winner"] = [next((e for e in cfg.EXPLAINERS if beaten.get((*k, e), 0) == n - 1), "")
                       for *k, n in cells[key + ["n_explainers"]].itertuples(index=False)]
    wins = pd.DataFrame({"n_cells_best": cells.groupby("best").size(),
                         "n_cells_won": cells[cells["winner"] != ""].groupby("winner").size()})
    wins = wins.reindex(cfg.EXPLAINERS).fillna(0).astype(int).rename_axis("explainer").reset_index()
    wins["n_cells"] = len(cells)
    n_winners = cells.loc[cells["winner"] != "", "winner"].nunique()
    return {"cells": cells, "pairs": pairs, "wins": wins, "n_pairwise_tests": int(pairs["p_value"].notna().sum()),
            "n_explainers_winning": int(n_winners), "supported": bool(n_winners > 1)}


# ---------------------------------------------------------------- RQ5

def coupling_condition_level(endpoints: pd.DataFrame, pred: Dict[str, pd.DataFrame], analysis: str) -> pd.DataFrame:
    """Degradation deltas per transfer condition (descriptive; one point per condition)."""
    cond = pred["conditions"]
    df = analysis_frame(endpoints, analysis)
    cols = FAITH_COLS + ["N_ERD", "R_space", "R_time"]
    means = df.groupby(["domain", "source", "target", "model", "explainer"])[cols].mean().reset_index()
    within = means[means["domain"] == "Within"].drop(columns=["domain", "target"])
    transfer = means[means["domain"] == "Transfer"].drop(columns="domain")
    merged = transfer.merge(within, on=["source", "model", "explainer"], suffixes=("_target", "_source"))
    p_src = cond[(cond["analysis"] == PRIMARY) & (cond["domain"] == "Within")][["source", "model", "bacc_mean"]]
    p_tgt = cond[(cond["analysis"] == analysis) & (cond["domain"] == "Transfer")][["source", "target", "model", "bacc_mean"]]
    merged = merged.merge(p_src.rename(columns={"bacc_mean": "P_source"}), on=["source", "model"])
    merged = merged.merge(p_tgt.rename(columns={"bacc_mean": "P_target"}), on=["source", "target", "model"])
    merged["delta_P"] = merged["P_target"] - merged["P_source"]
    for c in cols:
        merged[f"delta_{c}"] = merged[f"{c}_target"] - merged[f"{c}_source"]
    return merged


def coupling_correlations(deltas: pd.DataFrame, analysis: str) -> pd.DataFrame:
    rows = []
    for e, g in deltas.groupby("explainer"):
        for c in [c for c in deltas.columns if c.startswith("delta_") and c != "delta_P"]:
            res = spearman_with_ci(g["delta_P"].to_numpy(), g[c].to_numpy())
            rows.append({"analysis": analysis, "explainer": e, "delta": c, **res})
    return pd.DataFrame(rows)


def coupling_subject_level(endpoints: pd.DataFrame, pred: Dict[str, pd.DataFrame], analysis: str) -> Dict[str, pd.DataFrame]:
    """Same-subject deltas: out-of-domain replicate models minus the in-domain held-out-fold model.

    For target subject j under condition s->t: dP_j = BAcc_{s->t}(j) - BAcc_{t,in}(j), and
    the analogous deltas for faithfulness and ERD concordance. Mixed models regress each
    explanation delta on dP with the random effects of the explanation endpoints; dP is
    shared by the explainers of a cell, so its slope rests on the cells, not on the rows.
    """
    df = analysis_frame(endpoints, analysis)
    subj = pred["transfer_subject"]
    b_in = subj[(subj["analysis"] == PRIMARY) & (subj["domain"] == "Within")][["target", "model", "subject", "balanced_accuracy"]]
    b_out = subj[(subj["analysis"] == analysis) & (subj["domain"] == "Transfer")][
        ["source", "target", "model", "subject", "balanced_accuracy"]]
    cols = FAITH_COLS + ["N_ERD", "L"]
    within = df[df["domain"] == "Within"][["target", "model", "explainer", "subject"] + cols]
    transfer = df[df["domain"] == "Transfer"][["source", "target", "model", "explainer", "subject", "subject_uid"] + cols]
    d = transfer.merge(within, on=["target", "model", "explainer", "subject"], suffixes=("_out", "_in"))
    d = d.merge(b_out, on=["source", "target", "model", "subject"]).rename(columns={"balanced_accuracy": "bacc_out"})
    d = d.merge(b_in, on=["target", "model", "subject"]).rename(columns={"balanced_accuracy": "bacc_in"})
    d["dP"] = d["bacc_out"] - d["bacc_in"]
    d["condition"] = d["source"] + "->" + d["target"]
    d["cell"] = d["model"] + "|" + d["condition"]
    for c in cols:
        d[f"d_{c}"] = d[f"{c}_out"] - d[f"{c}_in"]
    slopes, per_explainer, fits = [], [], []
    for c in cols:
        y = f"d_{c}"
        result, messages = fit_mixed_model(d, f"{y} ~ dP + C(explainer) + C(model) + C(condition)", "subject_uid",
                                           CELL_VC)
        fits.append(fit_record(result, messages, analysis=analysis, endpoint=y, model_type="rq5", family="rq5"))
        if result is not None:
            row = fixed_effects_table(result).set_index("term").loc["dP"]
            slopes.append({"analysis": analysis, "endpoint": c, "slope": row["estimate"], "ci_lower": row["ci_lower"],
                           "ci_upper": row["ci_upper"], "p_value": row["p_value"], "n_obs": int(result.nobs),
                           "n_subjects": int(d["subject_uid"].nunique()), "messages": " | ".join(messages)})
        for e, g in d.groupby("explainer"):
            per_explainer.append({"analysis": analysis, "endpoint": c, "explainer": e,
                                  **spearman_with_ci(g["dP"].to_numpy(), g[y].to_numpy())})
    slopes = pd.DataFrame(slopes)
    if len(slopes):
        slopes["p_holm"] = holm(slopes["p_value"])
    return {"deltas": d, "slopes": slopes, "per_explainer": pd.DataFrame(per_explainer), "fits": pd.DataFrame(fits)}


# ---------------------------------------------------------------- descriptive tables

def bootstrap_table(endpoints: pd.DataFrame) -> pd.DataFrame:
    keys = ["analysis", "selection", "domain", "source", "target", "model", "explainer"]
    value_cols = [c for c in endpoints.columns if c not in keys + ["subject", "n_trials", "n_replicates"]]
    rows = []
    for key, g in endpoints.groupby(keys, observed=True):
        for c in value_cols:
            v = g[c].to_numpy(dtype=np.float64)
            if not np.isfinite(v).any():
                continue
            lo, hi, _ = bootstrap_mean_ci(v)
            rows.append({**dict(zip(keys, key)), "endpoint": c, "n_subjects": int(np.isfinite(v).sum()),
                         "mean": float(np.nanmean(v)), "ci_lower": lo, "ci_upper": hi})
    return pd.DataFrame(rows)


def sensitivity_comparison(endpoints: pd.DataFrame, pred: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Paired subject-level comparison of the primary and target-normalized analyses."""
    subj = pred["transfer_subject"]
    subj = subj[subj["domain"] == "Transfer"]
    wide = subj.pivot_table(index=["source", "target", "model", "subject"], columns="analysis",
                            values="balanced_accuracy").dropna().reset_index()
    rows = []
    for (s, t, m), g in wide.groupby(["source", "target", "model"]):
        res = wilcoxon_rank_biserial(g[cfg.SENSITIVITY_ANALYSIS].to_numpy(), g[PRIMARY].to_numpy())
        rows.append({"source": s, "target": t, "model": m, "bacc_primary": g[PRIMARY].mean(),
                     "bacc_target_norm": g[cfg.SENSITIVITY_ANALYSIS].mean(), **res})
    prediction = pd.DataFrame(rows)
    if len(prediction):
        prediction["p_holm"] = holm(prediction["p_value"])

    e = endpoints[(endpoints["domain"] == "Transfer") & (endpoints["selection"] == "correct")
                  & (endpoints["explainer"] != cfg.RANDOM_EXPLAINER)]
    rows = []
    for c in FAITH_COLS + ["N_ERD", "L", "R_space", "R_time"]:
        w = e.pivot_table(index=["source", "target", "model", "explainer", "subject"], columns="analysis",
                          values=c).dropna().reset_index()
        if PRIMARY not in w or cfg.SENSITIVITY_ANALYSIS not in w:
            continue
        for (s, t, m, x), g in w.groupby(["source", "target", "model", "explainer"]):
            res = wilcoxon_rank_biserial(g[cfg.SENSITIVITY_ANALYSIS].to_numpy(), g[PRIMARY].to_numpy())
            rows.append({"endpoint": c, "source": s, "target": t, "model": m, "explainer": x,
                         "mean_primary": g[PRIMARY].mean(), "mean_target_norm": g[cfg.SENSITIVITY_ANALYSIS].mean(),
                         **res})
    explanation = pd.DataFrame(rows)
    if len(explanation):
        explanation["p_holm"] = explanation.groupby("endpoint")["p_value"].transform(lambda p: holm(p))
    return {"prediction": prediction, "explanation": explanation}


def ig_step_summary(outputs: Dict[str, object]) -> pd.DataFrame:
    """Steps used by Integrated Gradients per analysis and architecture.

    Reported for the maps of the explained trials, of the cascading randomization test (all
    stages) and of the fully randomized networks (null maps), with the number of maps whose
    completeness gap still exceeds the tolerance after the last entry of the schedule.
    """
    counts = [f"n_steps_{n}" for n in cfg.IG_STEP_SCHEDULE]
    rows = []
    jobs = outputs["ig_completeness"]
    if len(jobs) and all(c in jobs for c in counts):
        for (analysis, model), g in jobs.groupby(["analysis", "model"]):
            rows.append({"maps": "explained trials", "analysis": analysis, "model": model,
                         "n_maps": int(g["n_trials"].sum()), **{c: int(g[c].sum()) for c in counts}})
    for label, frame in (("randomization test", outputs["randomization"]), ("null maps", outputs["null_map_ig"])):
        if "ig_steps" not in frame:
            continue
        ig = frame[frame["ig_steps"].notna()]
        for (analysis, model), g in ig.groupby(["analysis", "model"]):
            rows.append({"maps": label, "analysis": analysis, "model": model, "n_maps": len(g),
                         **{f"n_steps_{n}": int((g["ig_steps"] == n).sum()) for n in cfg.IG_STEP_SCHEDULE}})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    incomplete = outputs["ig_incomplete"]
    n_incomplete = incomplete.groupby(["maps", "analysis", "model"]).size() if len(incomplete) else pd.Series(dtype=int)
    table["n_incomplete"] = [int(n_incomplete.get((r.maps, r.analysis, r.model), 0)) for r in table.itertuples()]
    for c in counts:
        table[c.replace("n_steps", "share_steps")] = table[c] / table["n_maps"]
    return table


def sanity_checks(endpoints: pd.DataFrame, rand_summary: pd.DataFrame, ig_completeness: pd.DataFrame = None,
                  erd_reliability: pd.DataFrame = None) -> pd.DataFrame:
    rows = []
    if erd_reliability is not None:
        for r in erd_reliability.to_dict("records"):
            rows.append({"check": "erd_map_split_half_reliability", "group": r["dataset"],
                         "metric": "mean_spearman_brown_reliability", "value": r["mean_reliability"],
                         "expectation": "reported as the noise ceiling of comparisons with ERD maps"})
    if ig_completeness is not None and len(ig_completeness):
        primary = ig_completeness[ig_completeness["analysis"] == PRIMARY]
        first = f"n_steps_{cfg.IG_STEP_SCHEDULE[0]}"
        for m, g in primary.groupby("model"):
            rows.append({"check": "integrated_gradients_completeness", "group": m, "metric": "median_relative_gap",
                         "value": g["median_relative_gap"].median(),
                         "expectation": f"below {cfg.IG_COMPLETENESS_TOLERANCE} (Sundararajan et al., 2017)"})
            rows.append({"check": "integrated_gradients_completeness", "group": m, "metric": "share_incomplete",
                         "value": (g["share_incomplete"] * g["n_trials"]).sum() / g["n_trials"].sum(),
                         "expectation": "0 after the step schedule; remaining maps in ig_incomplete_maps.csv"})
            if first in g:
                rows.append({"check": "integrated_gradients_completeness", "group": m,
                             "metric": f"share_more_than_{cfg.IG_STEP_SCHEDULE[0]}_steps",
                             "value": 1.0 - g[first].sum() / g["n_trials"].sum(),
                             "expectation": "reported (steps per trial in ig_steps_summary.csv)"})
            rows.append({"check": "integrated_gradients_baseline", "group": m, "metric": "median_baseline_p_pred",
                         "value": g["median_baseline_p_pred"].median(),
                         "expectation": "near 0.5 (uninformative baseline)"})
    rnd = endpoints[(endpoints["explainer"] == cfg.RANDOM_EXPLAINER) & (endpoints["selection"] == "correct")
                    & (endpoints["analysis"] == PRIMARY)]
    for dom, g in rnd.groupby("domain"):
        for c in FAITH_COLS:
            lo, hi, _ = bootstrap_mean_ci(g[c].to_numpy())
            rows.append({"check": "random_attribution_faithfulness", "group": dom, "metric": c,
                         "value": g[c].mean(), "ci_lower": lo, "ci_upper": hi,
                         "expectation": "confidence interval should include 0"})
    shuffled = cfg.RESULTS_DIR / "source_models" / "sanity_shuffled_labels.csv"
    if shuffled.exists():
        s = pd.read_csv(shuffled)
        for (d, m), g in s.groupby(["dataset", "model"]):
            rows.append({"check": "shuffled_label_training", "group": f"{d} {m}", "metric": "held_out_balanced_accuracy",
                         "value": g["held_out_balanced_accuracy"].mean(), "expectation": "near chance (0.5)"})
    if len(rand_summary):
        for (m, e), g in rand_summary[rand_summary["analysis"] == PRIMARY].groupby(["model", "explainer"]):
            for c in ("terminal_rho_signed", "terminal_rho_abs"):
                rows.append({"check": "full_network_randomization", "group": f"{m} {e}", "metric": c,
                             "value": g[c].mean(), "expectation": "substantially below 1"})
    physiology = cfg.RESULTS_DIR / "erd" / "physiology_summary.csv"
    if physiology.exists():
        for r in pd.read_csv(physiology).to_dict("records"):
            rows.append({"check": "population_erd_lateralization",
                         "group": f"{r['dataset']} {r['band']} class {r['class']}",
                         "metric": "contra_minus_ipsi_erd_percent", "value": r["contra_minus_ipsi"],
                         "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
                         "expectation": "negative (stronger contralateral desynchronization)"})
    exclusions = sorted(cfg.EXCLUSION_DIR.glob("*.csv"))
    for path in exclusions:
        ex = pd.read_csv(path)
        for reason, g in ex.groupby(ex["reason"].str.split(":").str[0]):
            rows.append({"check": "exclusion_manifest", "group": path.stem, "metric": reason, "value": len(g),
                         "expectation": "every exclusion has a data-integrity reason"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- replicate-exclusion sensitivity analysis

REPLICATE_KEYS = ["source", "model", "replicate"]
PREDICTION_METRICS = ["balanced_accuracy", "accuracy", "macro_f1", "auroc", "brier", "ece"]


def weak_source_replicates() -> pd.DataFrame:
    log = pd.read_csv(cfg.RESULTS_DIR / "source_models" / "training_log.csv")
    log = log[~log["shuffled_labels"].astype(bool)]
    weak = log[log["held_out_balanced_accuracy"] <= cfg.REPLICATE_EXCLUSION_BACC]
    return weak.rename(columns={"dataset": "source"})[REPLICATE_KEYS + ["held_out_balanced_accuracy", "best_epoch"]]


def _drop_replicates(frame: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    marked = frame.merge(excluded[REPLICATE_KEYS].drop_duplicates(), on=REPLICATE_KEYS, how="left", indicator=True)
    return frame[(marked["_merge"] == "left_only").to_numpy()].reset_index(drop=True)


def exclude_replicate_outputs(outputs: Dict[str, object], excluded: pd.DataFrame) -> Dict[str, object]:
    """Removes the excluded replicates from every per-job table; map rows keep their array indices."""
    kept = dict(outputs)
    for key in ("faithfulness", "map_index", "randomization", "ig_completeness", "null_map_ig", "ig_incomplete"):
        kept[key] = _drop_replicates(outputs[key], excluded)
    return kept


def exclude_replicate_predictions(pred: Dict[str, pd.DataFrame], excluded: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Recomputes the subject and condition prediction tables of step 3 without the excluded replicates."""
    per_replicate = _drop_replicates(pd.read_csv(cfg.RESULTS_DIR / "transfer" / "subject_replicate_metrics.csv"),
                                     excluded)
    keys = ["analysis", "domain", "source", "target", "model"]
    subject = per_replicate.groupby(keys + ["subject"], as_index=False)[PREDICTION_METRICS].mean()
    conditions = []
    for key, g in subject.groupby(keys):
        conditions.append({**dict(zip(keys, key)), "n_subjects": len(g),
                           **functional_gate(g["balanced_accuracy"].to_numpy())})
    return {"loso_subject": pred["loso_subject"], "transfer_subject": subject, "conditions": pd.DataFrame(conditions)}


# ---------------------------------------------------------------- orchestration

def erd_reliability() -> Dict[str, pd.DataFrame]:
    """Split-half reliability of the ERD maps of every dataset in the preprocessing cache."""
    from src.data import load_dataset

    subjects, templates = [], []
    for name in cfg.DATASETS:
        s, t = split_half_reliability(load_dataset(name))
        subjects.append(s)
        templates.append(t)
    subjects, templates = pd.concat(subjects, ignore_index=True), pd.concat(templates, ignore_index=True)
    return {"subjects": subjects, "templates": templates, "summary": erd_reliability_summary(subjects, templates),
            "ceilings": erd_ceilings(subjects, templates)}


def run_statistics() -> None:
    pred = prediction_tables()
    erd_table = pd.read_csv(cfg.RESULTS_DIR / "erd" / "erd_subject_class.csv")
    reliability = erd_reliability()
    write_csv(reliability["subjects"], STATS_DIR / "erd_reliability_subjects.csv")
    write_csv(reliability["templates"], STATS_DIR / "erd_reliability_templates.csv")
    write_csv(reliability["summary"], STATS_DIR / "erd_reliability_summary.csv")
    print(reliability["summary"].round(3).to_string(index=False))
    outputs = load_job_outputs()
    run_analysis(outputs, pred, erd_table, reliability, STATS_DIR)

    excluded = weak_source_replicates()
    if len(excluded):
        out_dir = STATS_DIR / "sensitivity_replicate_exclusion"
        print(f"\nSensitivity analysis without {len(excluded)} source replicate(s) with held-out BAcc "
              f"<= {cfg.REPLICATE_EXCLUSION_BACC}:")
        print(excluded.to_string(index=False))
        write_csv(excluded, out_dir / "excluded_replicates.csv")
        run_analysis(exclude_replicate_outputs(outputs, excluded), exclude_replicate_predictions(pred, excluded),
                     erd_table, reliability, out_dir)


def run_analysis(outputs: Dict[str, object], pred: Dict[str, pd.DataFrame], erd_table: pd.DataFrame,
                 reliability: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_replicate, endpoints = build_endpoints(outputs, erd_table)
    write_csv(population_maps(outputs), out_dir / "population_maps.csv")
    write_parquet(by_replicate, out_dir / "subject_endpoints_by_replicate.parquet")
    write_csv(endpoints, out_dir / "subject_endpoints.csv")
    write_csv(bootstrap_table(endpoints), out_dir / "endpoint_bootstrap_ci.csv")

    rand = randomization_summary(outputs["randomization"])
    for k in ("trajectories", "summary"):
        if len(rand[k]):
            write_csv(rand[k], out_dir / f"randomization_{k}.csv")
    rand_subject = rand.get("subject", pd.DataFrame())

    h1 = test_h1(pred)
    write_csv(h1["contrasts"], out_dir / "h1_condition_contrasts.csv")
    write_csv(h1["model"], out_dir / "h1_mixed_model.csv")

    decisions = []
    h1_row = h1["model"].set_index("term").loc["transfer"] if len(h1["model"]) else None
    if h1_row is not None:
        decisions.append({"hypothesis": "H1", "analysis": PRIMARY,
                          "test": "Mixed model on subject BAcc: zero-shot vs same-subject LOSO",
                          "estimate": h1_row["estimate"], "ci_lower": h1_row["ci_lower"], "ci_upper": h1_row["ci_upper"],
                          "p_value": h1_row["p_value"],
                          "detail": f"{int((h1['contrasts']['p_holm'] < cfg.ALPHA).sum())}/{len(h1['contrasts'])} "
                                    "conditions significantly different after Holm",
                          "supported": bool(h1_row["estimate"] < 0 and h1_row["p_value"] < cfg.ALPHA)})

    all_terms, all_coefs, all_fits, all_subject_level = [], [], [h1["fits"]], []
    for analysis in cfg.ANALYSES:
        models = fit_protocol_models(endpoints, analysis)
        all_terms.append(models["terms"])
        all_coefs.append(models["coefficients"])
        all_fits.append(models["fits"])
        subject_level = h2_subject_level(endpoints, analysis)
        all_subject_level.append(subject_level)
        h2 = decide_h2(models["terms"], subject_level)
        decisions.append({"hypothesis": "H2", "analysis": analysis,
                          "test": "Wald tests of Domain x Explainer and Dataset x Explainer on F1/F2 (P1, P2), Holm; "
                                  "confirmed by subject-level permutation tests",
                          "p_value": h2["min_p_holm"],
                          "detail": f"{h2['n_significant']}/{h2['n_tests']} significant, {h2['n_confirmed']} confirmed; "
                                    f"{h2['detail']}",
                          "supported": h2["supported"]})

        h3 = test_h3(endpoints, analysis, reliability["ceilings"])
        write_csv(h3, out_dir / f"h3_reproducibility_vs_erd_{analysis}.csv")
        d3 = decide_h3(h3)
        decisions.append({"hypothesis": "H3", "analysis": analysis,
                          "test": "Paired Wilcoxon: transfer R_space of attribution maps vs ERD maps, Holm",
                          "detail": f"XAI less reproducible in {d3['n_xai_less_reproducible']}/{d3['n_tests']}, "
                                    f"more reproducible in {d3['n_xai_more_reproducible']}; above the "
                                    f"noise-corrected ERD value in {d3['n_xai_above_disattenuated_erd']}",
                          "supported": d3["supported"]})

        h4 = test_h4(endpoints, analysis)
        write_csv(h4["cells"], out_dir / f"h4_faithfulness_vs_erd_cells_{analysis}.csv")
        write_csv(h4["pooled"], out_dir / f"h4_faithfulness_vs_erd_pooled_{analysis}.csv")
        all_fits.append(h4["fits"])
        for r in h4["pooled"].itertuples():
            decisions.append({"hypothesis": "H4", "analysis": analysis,
                              "test": f"Spearman rho of N_ERD and standardized F2_{r.operator}, {r.component} part, "
                                      "subject-cluster bootstrap 95% CI",
                              "estimate": r.rho, "ci_lower": r.rho_ci_lower, "ci_upper": r.rho_ci_upper,
                              "detail": f"{'negligible; ' if r.negligible else ''}mixed-model slope "
                                        f"{r.slope_per_sd:+.4f} per SD [{r.slope_ci_lower:+.4f}, {r.slope_ci_upper:+.4f}], "
                                        f"p_holm = {r.p_holm:.2g}",
                              "supported": bool(r.rho_ci_lower > 0 and not r.negligible)})

        deltas = coupling_condition_level(endpoints, pred, analysis)
        write_csv(deltas, out_dir / f"rq5_condition_deltas_{analysis}.csv")
        write_csv(coupling_correlations(deltas, analysis), out_dir / f"rq5_condition_correlations_{analysis}.csv")
        coupling = coupling_subject_level(endpoints, pred, analysis)
        all_fits.append(coupling["fits"])
        write_parquet(coupling["deltas"], out_dir / f"rq5_subject_deltas_{analysis}.parquet")
        write_csv(coupling["slopes"], out_dir / f"rq5_subject_slopes_{analysis}.csv")
        write_csv(coupling["per_explainer"], out_dir / f"rq5_subject_correlations_{analysis}.csv")

    write_csv(pd.concat(all_terms, ignore_index=True), out_dir / "mixed_model_terms.csv")
    write_csv(pd.concat(all_coefs, ignore_index=True), out_dir / "mixed_model_coefficients.csv")
    write_csv(pd.concat(all_fits, ignore_index=True), out_dir / "mixed_model_fits.csv")
    write_csv(pd.concat(all_subject_level, ignore_index=True), out_dir / "h2_subject_level_tests.csv")

    means = criterion_means(endpoints, rand_subject)
    stability = rank_stability(means)
    write_csv(means, out_dir / "rq4_criterion_means.csv")
    write_csv(stability["ranks"], out_dir / "rq4_explainer_ranks.csv")
    write_csv(stability["kendall_w"], out_dir / "rq4_kendall_w.csv")
    write_csv(stability["pairwise_tau"], out_dir / "rq4_pairwise_tau.csv")
    h5 = test_h5(criterion_values(endpoints, rand_subject))
    write_csv(h5["cells"], out_dir / "h5_explainer_cells.csv")
    write_csv(h5["pairs"], out_dir / "h5_pairwise_tests.csv")
    write_csv(h5["wins"], out_dir / "h5_best_explainer_counts.csv")
    decisions.append({"hypothesis": "H5", "analysis": PRIMARY,
                      "test": "Winner per condition x architecture x criterion: significantly better than every "
                              f"other explainer (paired Wilcoxon, Holm over {h5['n_pairwise_tests']} pairwise tests)",
                      "detail": "winners: " + "; ".join(
                          f"{r.explainer} {r.n_cells_won}/{r.n_cells}" for r in h5["wins"].itertuples()),
                      "supported": h5["supported"]})

    sens = sensitivity_comparison(endpoints, pred)
    write_csv(sens["prediction"], out_dir / "sensitivity_prediction.csv")
    write_csv(sens["explanation"], out_dir / "sensitivity_explanation.csv")
    if len(outputs["ig_completeness"]):
        write_csv(outputs["ig_completeness"], out_dir / "ig_completeness_by_job.csv")
    ig_steps = ig_step_summary(outputs)
    if len(ig_steps):
        write_csv(ig_steps, out_dir / "ig_steps_summary.csv")
    write_csv(outputs["ig_incomplete"], out_dir / "ig_incomplete_maps.csv")
    write_csv(sanity_checks(endpoints, rand.get("summary", pd.DataFrame()), outputs["ig_completeness"],
                            reliability["summary"]), out_dir / "sanity_checks.csv")
    write_csv(pd.DataFrame(decisions), out_dir / "hypothesis_summary.csv")
    print(pd.DataFrame(decisions)[["hypothesis", "analysis", "supported", "detail"]].to_string(index=False))
