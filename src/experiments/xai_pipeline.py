"""Experiment C: explanation generation and trial-level explanation endpoints.

One job explains the trials of one evaluation set with one frozen source replicate:
  Within   - the replicate's held-out source subjects (primary analysis only);
  Transfer - every trial of a target dataset, under the primary and sensitivity scaling.

Attributions target the predicted-class logit. For every trial and explainer the job
records structured-perturbation faithfulness under both operators, the full MoRF,
LeRF and mean-random perturbation curves, and the lateralization index, and accumulates absolute-mass-normalized spatial and temporal
profiles per subject, class and correctness. Each job also runs the cascading
parameter-randomization test on a class-stratified subset of correctly classified
trials and stores attribution profiles of the fully randomized network, which serve
as the null reference for map reproducibility and ERD concordance.

Integrated Gradients takes its number of steps per trial from the completeness check
(src.xai.adaptive_integrated_gradients). The check and the steps used are stored for
every Integrated Gradients map: in trials.parquet, in randomization.parquet and, for
the null maps, in null_map_ig.parquet.
"""

import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src import config as cfg
from src.experiments.source_models import checkpoint_path, load_source_model
from src.experiments.transfer import evaluation_scaling
from src.explanation_metrics import MapAccumulator, lateralization_index
from src.faithfulness import FaithfulnessEvaluator
from src.io_utils import read_json, write_json, write_npz, write_parquet
from src.jobs import run_jobs, worker_dataset
from src.randomization import cascading_randomization
from src.training import apply_scaling, get_device, predict_proba, set_seed
from src.xai import absolute_mass_normalize, compute_attributions_with_checks

XAI_DIR = cfg.RESULTS_DIR / "xai"
# Column suffix per perturbation fraction, e.g. 0.05 -> "05"; the unperturbed point is p_pred.
CURVE_TAGS = [f"{round(f * 100):02d}" for f in cfg.PERTURBATION_FRACTIONS]


def job_name(job: dict) -> str:
    return f"{job['domain']}_{job['source']}-to-{job['target']}_{job['model']}_rep-{job['replicate']}"


def job_dir(job: dict) -> Path:
    return XAI_DIR / "jobs" / job["analysis"] / job_name(job)


def job_seed(job: dict) -> int:
    return zlib.crc32(f"{job['analysis']}|{job_name(job)}".encode()) % (2 ** 31)


def _stratified_subset(rng: np.random.Generator, eligible: np.ndarray, groups: np.ndarray, per_group: int) -> np.ndarray:
    chosen = []
    for g in np.unique(groups[eligible]):
        idx = eligible[groups[eligible] == g]
        chosen.append(rng.choice(idx, size=min(per_group, len(idx)), replace=False))
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)


def _explain_fixed_noise(seed: int):
    """Explainer for the randomization test and the null maps: SmoothGrad draws the same noise in every call."""
    def explain(model, x, targets, explainer):
        generator = torch.Generator(device=x.device).manual_seed(seed)
        return compute_attributions_with_checks(model, x, targets, explainer, generator=generator)
    return explain


def xai_job(job: dict) -> dict:
    device = get_device()
    seed = job_seed(job)
    set_seed(seed)
    out_dir = job_dir(job)
    model, ckpt = load_source_model(checkpoint_path(job["source"], job["model"], job["replicate"]), device)
    ds = worker_dataset(job["target"])
    if job["domain"] == "Within":
        rows_mask = np.isin(ds.subjects, ckpt["held_out_subjects"])
    else:
        rows_mask = np.ones(len(ds), dtype=bool)
    mean, std = evaluation_scaling(ckpt, ds, job["analysis"])
    trial_index = np.flatnonzero(rows_mask)
    X = apply_scaling(ds.X[rows_mask], mean, std)
    y = ds.y[rows_mask]
    subjects = ds.subjects[rows_mask]

    prob = predict_proba(model, X, device)
    pred = prob.argmax(axis=1)
    p_pred = prob[np.arange(len(pred)), pred]
    correct = pred == y
    selected = np.arange(len(y)) if cfg.XAI_TRIAL_SELECTION == "all" else np.flatnonzero(correct)
    if cfg.XAI_MAX_TRIALS_PER_SUBJECT is not None:
        selected = np.concatenate([selected[subjects[selected] == s][:cfg.XAI_MAX_TRIALS_PER_SUBJECT]
                                   for s in np.unique(subjects[selected])])

    generator = torch.Generator(device=device).manual_seed(seed)
    evaluator = FaithfulnessEvaluator(model, ckpt["noise_amplitude"], device, generator)
    maps = MapAccumulator()
    names = cfg.EXPLAINERS + [cfg.RANDOM_EXPLAINER]
    curve_sums = {}
    n_correct_curves = 0
    records: Dict[str, List[np.ndarray]] = {k: [] for k in ["row", "explainer"]}
    columns: Dict[str, List[np.ndarray]] = {}

    for start in range(0, len(selected), cfg.XAI_BATCH_SIZE):
        idx = selected[start:start + cfg.XAI_BATCH_SIZE]
        xb = torch.as_tensor(X[idx], device=device)
        tb = torch.as_tensor(pred[idx], device=device)
        cb = torch.as_tensor(y[idx], device=device)
        attributions, completeness = {}, {}
        for e in cfg.EXPLAINERS:
            attributions[e], checks = compute_attributions_with_checks(model, xb, tb, e, generator=generator)
            completeness.update(checks)
        faith = evaluator.evaluate(xb, attributions, tb)
        lateralization = {e: lateralization_index(a, cb).cpu().numpy() for e, a in attributions.items()}
        for e, a in attributions.items():
            maps.add(e, absolute_mass_normalize(a), subjects[idx], y[idx], correct[idx])

        for e in names:
            records["row"].append(idx)
            records["explainer"].append(np.full(len(idx), e))
            values = {"lateralization": lateralization.get(e, np.full(len(idx), np.nan))}
            for k, v in completeness.items():
                values[k] = v if e == "integrated_gradients" else np.full(len(idx), np.nan)
            for op, res in faith.items():
                values[f"auc_morf_{op}"] = res[e]["auc_morf"]
                values[f"auc_lerf_{op}"] = res[e]["auc_lerf"]
                values[f"auc_random_{op}"] = res["auc_random"]
                values[f"F1_{op}"] = res[e]["F1"]
                values[f"F2_{op}"] = res[e]["F2"]
                for j, tag in enumerate(CURVE_TAGS, start=1):
                    values[f"morf_{op}_{tag}"] = res[e]["morf_curve"][:, j]
                    values[f"lerf_{op}_{tag}"] = res[e]["lerf_curve"][:, j]
                    values[f"random_{op}_{tag}"] = res["random_curve"][:, j]
            for k, v in values.items():
                columns.setdefault(k, []).append(np.asarray(v, dtype=np.float32))

        ok = correct[idx]
        n_correct_curves += int(ok.sum())
        for op, res in faith.items():
            curve_sums[f"{op}_random"] = curve_sums.get(f"{op}_random", 0) + res["random_curve"][ok].sum(axis=0)
            for e in names:
                for kind in ("morf", "lerf"):
                    key = f"{op}_{e}_{kind}"
                    curve_sums[key] = curve_sums.get(key, 0) + res[e][f"{kind}_curve"][ok].sum(axis=0)

    rows = np.concatenate(records["row"])
    trials = pd.DataFrame({
        **{k: pd.Categorical([job[k]] * len(rows)) for k in ("analysis", "domain", "source", "target", "model")},
        "replicate": np.full(len(rows), job["replicate"], dtype=np.int8),
        "subject": subjects[rows].astype(np.int32),
        "trial_index": trial_index[rows].astype(np.int32),
        "true_class": y[rows].astype(np.int8),
        "pred_class": pred[rows].astype(np.int8),
        "p_pred": p_pred[rows].astype(np.float32),
        "correct": correct[rows],
        "explainer": pd.Categorical(np.concatenate(records["explainer"]), categories=names),
        **{k: np.concatenate(v) for k, v in columns.items()},
    })

    map_rows, spatial, temporal = maps.export()
    map_index = pd.DataFrame(map_rows)
    map_index["network"] = "trained"

    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(correct)
    subset = _stratified_subset(rng, eligible, y, cfg.RANDOMIZATION_TRIALS_PER_CLASS)
    randomization, null_ig = pd.DataFrame(), pd.DataFrame()
    if len(subset) > 0:
        explain = _explain_fixed_noise(seed)
        xs = torch.as_tensor(X[subset], device=device)
        ts = torch.as_tensor(pred[subset], device=device)
        rand_records, randomized = cascading_randomization(model, job["model"], xs, ts, explain, cfg.EXPLAINERS, seed)
        randomization = pd.DataFrame(rand_records)
        randomization["subject"] = subjects[subset][randomization["trial"].to_numpy()]
        randomization["trial_index"] = trial_index[subset][randomization["trial"].to_numpy()]
        randomization = randomization.drop(columns="trial")

        null_maps = MapAccumulator()
        subject_class = subjects.astype(np.int64) * cfg.N_CLASSES + y
        null_trials = _stratified_subset(rng, eligible, subject_class, cfg.NULL_MAP_TRIALS_PER_CLASS)
        null_checks = []
        for start in range(0, len(null_trials), cfg.XAI_BATCH_SIZE):
            idx = null_trials[start:start + cfg.XAI_BATCH_SIZE]
            xb = torch.as_tensor(X[idx], device=device)
            tb = torch.as_tensor(pred[idx], device=device)
            for e in cfg.EXPLAINERS:
                a, checks = explain(randomized, xb, tb, e)
                null_maps.add(e, absolute_mass_normalize(a), subjects[idx], y[idx], correct[idx])
                if checks:
                    null_checks.append(pd.DataFrame({
                        "subject": subjects[idx].astype(np.int32), "trial_index": trial_index[idx].astype(np.int32),
                        "true_class": y[idx].astype(np.int8),
                        **{k: np.asarray(v, dtype=np.float32) for k, v in checks.items()}}))
        if null_checks:
            null_ig = pd.concat(null_checks, ignore_index=True)
        if null_maps.count:
            null_rows, null_spatial, null_temporal = null_maps.export()
            null_index = pd.DataFrame(null_rows)
            null_index["network"] = "randomized"
            map_index = pd.concat([map_index, null_index], ignore_index=True)
            spatial = np.concatenate([spatial, null_spatial])
            temporal = np.concatenate([temporal, null_temporal])

    meta = {k: job[k] for k in ("analysis", "domain", "source", "target", "model", "replicate")}
    for k, v in meta.items():
        map_index[k] = v
        for frame in (randomization, null_ig):
            if len(frame):
                frame[k] = v
    write_parquet(trials, out_dir / "trials.parquet")
    write_parquet(map_index, out_dir / "maps.parquet")
    write_npz(out_dir / "maps.npz", spatial=spatial, temporal=temporal)
    write_parquet(randomization, out_dir / "randomization.parquet")
    write_parquet(null_ig, out_dir / "null_map_ig.parquet")
    denom = max(n_correct_curves, 1)
    write_npz(out_dir / "curves.npz", steps=evaluator.steps,
              **{k: np.asarray(v, dtype=np.float64) / denom for k, v in curve_sums.items()})
    write_json({**meta, "seed": seed, "ig_step_schedule": list(cfg.IG_STEP_SCHEDULE),
                "ig_completeness_tolerance": cfg.IG_COMPLETENESS_TOLERANCE,
                "n_trials": int(len(selected)), "n_correct": int(correct.sum()),
                "balanced_accuracy": float(np.mean([np.mean(correct[y == c]) for c in np.unique(y)]))},
               out_dir / "done.json")
    return {**meta, "n_trials": int(len(selected))}


def build_jobs(datasets: List[str], models: List[str], include_failed: bool = False) -> List[dict]:
    gate = pd.read_csv(cfg.RESULTS_DIR / "transfer" / "gate.csv")
    passed = {(r.source, r.target, r.model) for r in gate.itertuples() if r.gate_passed or include_failed}
    jobs = []
    for source in datasets:
        for model in models:
            for k in range(cfg.N_SOURCE_FOLDS):
                candidates = [{"analysis": cfg.PRIMARY_ANALYSIS, "domain": "Within", "source": source,
                               "target": source, "model": model, "replicate": k}]
                for target in datasets:
                    if target != source and (source, target, model) in passed:
                        for analysis in cfg.ANALYSES:
                            candidates.append({"analysis": analysis, "domain": "Transfer", "source": source,
                                               "target": target, "model": model, "replicate": k})
                jobs.extend(j for j in candidates if not (job_dir(j) / "done.json").exists())
    return jobs


def run_xai(datasets: List[str], models: List[str], n_workers: int, include_failed: bool = False) -> None:
    jobs = build_jobs(datasets, models, include_failed)
    order = {m: i for i, m in enumerate(["eegconformer", "shallowfbcspnet", "eegnet"])}
    jobs.sort(key=lambda j: order.get(j["model"], 0))
    print(f"XAI: {len(jobs)} jobs pending.")
    done = {"n": 0}

    def report(result):
        done["n"] += 1
        print(f"  [{done['n']}/{len(jobs)}] {result['analysis']} {result['domain']} {result['source']}->"
              f"{result['target']} {result['model']} rep {result['replicate']} ({result['n_trials']} trials)")

    run_jobs(xai_job, jobs, n_workers, datasets, on_result=report)


def completed_jobs() -> List[Path]:
    return sorted(p.parent for p in (XAI_DIR / "jobs").glob("*/*/done.json"))


def load_job_meta(path: Path) -> dict:
    return read_json(path / "done.json")
