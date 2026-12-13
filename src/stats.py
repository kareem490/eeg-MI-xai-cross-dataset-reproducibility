"""Statistical helpers for subject-level inference."""

import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src import config as cfg


def holm(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def wilcoxon_rank_biserial(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test with matched-pairs rank-biserial correlation.

    r_rb = (W+ - W-) / (W+ + W-); positive when x tends to exceed y.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    d = x[ok] - y[ok]
    nz = d[d != 0]
    out = {"n_pairs": int(ok.sum()), "median_difference": float(np.median(d)) if len(d) else np.nan,
           "mean_difference": float(np.mean(d)) if len(d) else np.nan, "p_value": np.nan, "rank_biserial": np.nan}
    if len(nz) < 2:
        return out
    ranks = stats.rankdata(np.abs(nz))
    w_pos, w_neg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    out["rank_biserial"] = float((w_pos - w_neg) / (w_pos + w_neg))
    out["p_value"] = float(stats.wilcoxon(nz).pvalue)
    return out


def kendall_w(ranks: np.ndarray) -> Tuple[float, float]:
    """Kendall's W with tie correction. ranks: (m rank lists, n items), rank 1 = best."""
    ranks = np.asarray(ranks, dtype=np.float64)
    m, n = ranks.shape
    if m < 2 or n < 2:
        return np.nan, np.nan
    r = ranks.sum(axis=0)
    s = ((r - r.mean()) ** 2).sum()
    ties = 0.0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        ties += (counts ** 3 - counts).sum()
    denom = m ** 2 * (n ** 3 - n) - m * ties
    w = 12.0 * s / denom if denom > 0 else np.nan
    chi2 = m * (n - 1) * w
    return float(w), float(stats.chi2.sf(chi2, n - 1))


def friedman_test(x: np.ndarray) -> float:
    """Friedman test p-value across the columns (treatments) of x, rows being matched units."""
    return float(stats.friedmanchisquare(*np.asarray(x, dtype=np.float64).T).pvalue)


def kendall_tau(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    res = stats.kendalltau(a, b)
    return float(res.statistic), float(res.pvalue)


def spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = None, seed: int = 0) -> Dict[str, float]:
    """Spearman correlation across units (subjects) with a percentile bootstrap CI over units."""
    n_boot = cfg.BOOTSTRAP_RESAMPLES if n_boot is None else n_boot
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out = {"n": int(len(x)), "rho": np.nan, "p_value": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}
    if len(x) < 4:
        return out
    res = stats.spearmanr(x, y)
    out["rho"], out["p_value"] = float(res.statistic), float(res.pvalue)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0:
            boots.append(stats.spearmanr(x[idx], y[idx]).statistic)
    if boots:
        out["ci_lower"], out["ci_upper"] = np.percentile(boots, [100 * cfg.ALPHA / 2, 100 * (1 - cfg.ALPHA / 2)])
    return out


MIXED_OPTIMIZERS = ("lbfgs", "powell", "nm")


def _reml_fit(model, method: str, start=None):
    """One REML fit and the warnings it raised, or None when the optimizer fails numerically."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = model.fit(reml=True, method=method, start_params=start)
        except Exception:
            return None
    return result, sorted({str(w.message).splitlines()[0] for w in caught})


def gradient_norm(result) -> float:
    """Norm of the gradient of the profile REML log-likelihood at the solution (zero at the maximum)."""
    model = result.model
    packed = result.params_object.get_packed(use_sqrt=model.use_sqrt, has_fe=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.sqrt(np.sum(model.score(packed, profile_fe=True) ** 2)))


def fit_mixed_model(df: pd.DataFrame, formula: str, group: str, vc_formula: Dict[str, str] = None):
    """Linear mixed model with a random intercept per group, fitted by REML.

    `vc_formula` adds variance components nested in the groups, e.g. {"cell": "0 + C(cell)"}
    gives every level of `cell` within a group its own random intercept. A single optimizer can
    stop below the maximum of the REML criterion and still report convergence, so the model is
    fitted with L-BFGS, Powell and Nelder-Mead, and the fit with the highest log-likelihood is
    refined with L-BFGS from its solution. The result carries the selected optimizer, the
    log-likelihood reached by every optimizer and the gradient norm at the solution (see
    `fit_diagnostics`); the messages are the warnings of the selected fit.
    """
    data = df.dropna(subset=[formula.split("~")[0].strip()]).copy()
    model = smf.mixedlm(formula, data, groups=data[group], re_formula="1", vc_formula=vc_formula)
    fits = {method: _reml_fit(model, method) for method in MIXED_OPTIMIZERS}
    fits = {method: fit for method, fit in fits.items() if fit is not None}
    if not fits:
        return None, ["every optimizer failed"]
    selected = max(fits, key=lambda method: fits[method][0].llf)
    result, messages = fits[selected]
    refined = _reml_fit(model, "lbfgs", start=result.params_object)
    if refined is not None and refined[0].llf >= result.llf:
        result, messages = refined
        selected = f"{selected}+lbfgs"
    result.optimizer = selected
    result.optimizer_llf = {method: float(fit[0].llf) for method, fit in fits.items()}
    result.grad_norm = gradient_norm(result)
    return result, messages


def fit_diagnostics(result) -> Dict[str, object]:
    """Selected optimizer, REML log-likelihood and gradient norm of a `fit_mixed_model` result, and the
    log-likelihood reached by every optimizer from the default start."""
    return {"optimizer": result.optimizer, "reml_llf": float(result.llf), "grad_norm": result.grad_norm,
            **{f"llf_{method}": result.optimizer_llf.get(method, np.nan) for method in MIXED_OPTIMIZERS}}


def wald_term_test(result, term_prefix: str) -> Dict[str, float]:
    """Joint Wald chi-square test that all fixed-effect coefficients of a model term are zero.

    `term_prefix` is matched against the coefficient names produced by patsy, e.g.
    'C(domain)[T.Transfer]:C(explainer)' for the domain-by-explainer interaction.
    """
    fe_names = list(result.fe_params.index)
    parts = term_prefix.split(":")
    idx = [i for i, name in enumerate(fe_names)
           if len(name.split(":")) == len(parts) and all(seg.startswith(p) for seg, p in zip(name.split(":"), parts))]
    if not idx:
        return {"chi2": np.nan, "df": 0, "p_value": np.nan}
    beta = result.fe_params.to_numpy()[idx]
    cov = result.cov_params().iloc[: len(fe_names), : len(fe_names)].to_numpy()[np.ix_(idx, idx)]
    try:
        chi2 = float(beta @ np.linalg.solve(cov, beta))
    except np.linalg.LinAlgError:
        chi2 = float(beta @ np.linalg.pinv(cov) @ beta)
    return {"chi2": chi2, "df": len(idx), "p_value": float(stats.chi2.sf(chi2, len(idx)))}


def variance_components(result) -> Dict[str, float]:
    """Estimated variances of the group intercept, the nested components and the residual."""
    out = {"subject_variance": float(result.cov_re.iloc[0, 0])}
    if result.model.exog_vc is not None:
        out.update({f"{name}_variance": float(v) for name, v in zip(result.model.exog_vc.names, result.vcomp)})
    out["residual_variance"] = float(result.scale)
    return out


def hotelling_one_sample(X: np.ndarray) -> Tuple[float, float]:
    """Hotelling's T^2 test that the mean vector of the rows of X is zero, with its F approximation."""
    n, p = X.shape
    mean = X.mean(axis=0)
    t2 = float(n * mean @ np.linalg.solve(np.cov(X, rowvar=False), mean))
    f = (n - p) / (p * (n - 1)) * t2
    return t2, float(stats.f.sf(f, p, n - p))


def sign_flip_test(X: np.ndarray, n_perm: int = None, seed: int = 0) -> float:
    """Permutation p-value of Hotelling's T^2 under random sign flips of whole rows.

    Under the null hypothesis each unit's vector is symmetric around zero. Sign flips
    leave X'X unchanged, so T^2 of every permutation follows from its mean vector alone.
    """
    n_perm = cfg.N_PERMUTATIONS if n_perm is None else n_perm
    n = len(X)
    a_inv = np.linalg.inv(X.T @ X / (n - 1))
    c = n / (n - 1)

    def t2(means):
        q = np.einsum("ij,jk,ik->i", means, a_inv, means)
        return n * q / (1 - c * q)

    observed = t2(X.mean(axis=0, keepdims=True))[0]
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, n))
    count = int(np.sum(t2(signs @ X / n) >= observed - 1e-12))
    return (count + 1) / (n_perm + 1)


def pillai_permutation_test(X: np.ndarray, groups: np.ndarray, n_perm: int = None,
                            seed: int = 0) -> Tuple[float, float]:
    """One-way MANOVA with Pillai's trace, the statistic most robust to unequal covariances,
    and a permutation p-value from relabelling the units."""
    n_perm = cfg.N_PERMUTATIONS if n_perm is None else n_perm
    centered = X - X.mean(axis=0)
    t_inv = np.linalg.inv(centered.T @ centered)
    labels, codes = np.unique(groups, return_inverse=True)
    counts = np.bincount(codes, minlength=len(labels))

    def pillai(c):
        sums = np.zeros((len(labels), X.shape[1]))
        np.add.at(sums, c, centered)
        means = sums / counts[:, None]
        return float(np.einsum("g,gi,ij,gj->", counts, means, t_inv, means))

    observed = pillai(codes)
    rng = np.random.default_rng(seed)
    count = sum(pillai(rng.permutation(codes)) >= observed - 1e-12 for _ in range(n_perm))
    return observed, (count + 1) / (n_perm + 1)


def cluster_bootstrap_spearman(x: np.ndarray, y: np.ndarray, clusters: np.ndarray, n_boot: int = None,
                               seed: int = 0) -> Dict[str, float]:
    """Spearman correlation over all rows with a percentile CI from resampling whole clusters."""
    n_boot = cfg.BOOTSTRAP_RESAMPLES if n_boot is None else n_boot
    x, y, clusters = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(clusters)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, clusters = x[ok], y[ok], clusters[ok]
    rows = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        boots.append(stats.spearmanr(x[idx], y[idx]).statistic)
    lo, hi = np.nanpercentile(boots, [100 * cfg.ALPHA / 2, 100 * (1 - cfg.ALPHA / 2)])
    return {"rho": float(stats.spearmanr(x, y).statistic), "rho_ci_lower": float(lo), "rho_ci_upper": float(hi),
            "n_clusters": len(rows)}


def fixed_effects_table(result) -> pd.DataFrame:
    fe = result.fe_params.index
    ci = result.conf_int().loc[fe]
    return pd.DataFrame({
        "term": fe,
        "estimate": result.fe_params.to_numpy(),
        "std_error": result.bse_fe.to_numpy(),
        "z": result.tvalues.loc[fe].to_numpy(),
        "p_value": result.pvalues.loc[fe].to_numpy(),
        "ci_lower": ci.iloc[:, 0].to_numpy(),
        "ci_upper": ci.iloc[:, 1].to_numpy(),
    })


def rank_explainers(means: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Average ranks of explainers, 1 = best."""
    return means.rank(ascending=not higher_is_better, method="average")


def summarize(values: np.ndarray) -> Dict[str, float]:
    from src.metrics import bootstrap_mean_ci

    lo, hi, _ = bootstrap_mean_ci(values)
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return {"n_subjects": int(len(values)), "mean": float(values.mean()) if len(values) else np.nan,
            "sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan, "ci_lower": lo, "ci_upper": hi}


def columns_present(df: pd.DataFrame, columns: List[str]) -> List[str]:
    return [c for c in columns if c in df.columns]
