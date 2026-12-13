"""Experiment B, part 2: within-domain and zero-shot evaluation of the frozen source replicates.

Primary analysis: target trials are standardized with the source-training
statistics stored in each checkpoint (strict zero-shot). Sensitivity analysis
("target_norm"): target trials are standardized with the channel statistics of
the unlabeled target dataset, which removes the amplitude-scale mismatch between
datasets while leaving the frozen model unchanged.

Balanced accuracy is computed per subject and replicate, averaged over replicates
per subject, and the functional-transfer gate is applied to the subject-level
bootstrap CI of that seed-aggregated balanced accuracy.
"""

from typing import List

import numpy as np
import pandas as pd

from src import config as cfg
from src.data import load_dataset
from src.experiments.source_models import checkpoint_path, load_source_model
from src.io_utils import write_csv, write_parquet
from src.metrics import classification_metrics, functional_gate
from src.training import apply_scaling, compute_scaling, get_device, predict_proba

TRANSFER_DIR = cfg.RESULTS_DIR / "transfer"


def evaluation_scaling(ckpt: dict, target, analysis: str):
    if analysis == cfg.PRIMARY_ANALYSIS:
        return ckpt["scale_mean"].numpy(), ckpt["scale_std"].numpy()
    if analysis == cfg.SENSITIVITY_ANALYSIS:
        return compute_scaling(target.X)
    raise ValueError(f"Unknown analysis '{analysis}'.")


def evaluate_transfer(datasets: List[str], models: List[str]) -> None:
    device = get_device()
    data = {name: load_dataset(name) for name in datasets}
    rows = []
    for source in datasets:
        for model_name in models:
            for k in range(cfg.N_SOURCE_FOLDS):
                model, ckpt = load_source_model(checkpoint_path(source, model_name, k), device)
                src = data[source]
                held = np.isin(src.subjects, ckpt["held_out_subjects"])
                mean, std = ckpt["scale_mean"].numpy(), ckpt["scale_std"].numpy()
                prob = predict_proba(model, apply_scaling(src.X[held], mean, std), device)
                rows.append(_frame(cfg.PRIMARY_ANALYSIS, "Within", source, source, model_name, k,
                                   src.subjects[held], np.flatnonzero(held), src.y[held], prob[:, 1]))
                for target in datasets:
                    if target == source:
                        continue
                    tgt = data[target]
                    for analysis in cfg.ANALYSES:
                        m, s = evaluation_scaling(ckpt, tgt, analysis)
                        prob = predict_proba(model, apply_scaling(tgt.X, m, s), device)
                        rows.append(_frame(analysis, "Transfer", source, target, model_name, k,
                                           tgt.subjects, np.arange(len(tgt)), tgt.y, prob[:, 1]))
            print(f"Evaluated {source} {model_name}")
    predictions = pd.concat(rows, ignore_index=True)
    write_parquet(predictions, TRANSFER_DIR / "predictions.parquet")
    summarize_predictions(predictions)


def _frame(analysis, domain, source, target, model, replicate, subjects, trial_index, y, prob1) -> pd.DataFrame:
    return pd.DataFrame({"analysis": analysis, "domain": domain, "source": source, "target": target,
                         "model": model, "replicate": replicate, "subject": subjects.astype(int),
                         "trial_index": trial_index, "y": y, "prob1": prob1})


def summarize_predictions(predictions: pd.DataFrame) -> None:
    keys = ["analysis", "domain", "source", "target", "model", "replicate", "subject"]
    per_replicate = []
    for key, g in predictions.groupby(keys):
        row = dict(zip(keys, key))
        row.update(classification_metrics(g["y"].to_numpy(), g["prob1"].to_numpy()))
        row["n_trials"] = len(g)
        per_replicate.append(row)
    per_replicate = pd.DataFrame(per_replicate)
    write_csv(per_replicate, TRANSFER_DIR / "subject_replicate_metrics.csv")

    metrics = ["balanced_accuracy", "accuracy", "macro_f1", "auroc", "brier", "ece"]
    subject = per_replicate.groupby(keys[:-2] + ["subject"], as_index=False)[metrics].mean()
    write_csv(subject, TRANSFER_DIR / "subject_metrics.csv")

    conditions = []
    for key, g in subject.groupby(["analysis", "domain", "source", "target", "model"]):
        row = dict(zip(["analysis", "domain", "source", "target", "model"], key))
        row["n_subjects"] = len(g)
        row.update(functional_gate(g["balanced_accuracy"].to_numpy()))
        row.update({f"mean_{m}": g[m].mean() for m in metrics if m != "balanced_accuracy"})
        conditions.append(row)
    conditions = pd.DataFrame(conditions)
    write_csv(conditions, TRANSFER_DIR / "condition_metrics.csv")
    gate = conditions[(conditions["analysis"] == cfg.PRIMARY_ANALYSIS) & (conditions["domain"] == "Transfer")]
    write_csv(gate[["source", "target", "model", "n_subjects", "bacc_mean", "bacc_ci_lower",
                    "bacc_ci_upper", "gate_passed"]], TRANSFER_DIR / "gate.csv")
    for _, r in gate.iterrows():
        status = "passed" if r["gate_passed"] else "failed"
        print(f"  {r['source']:>9} -> {r['target']:<9} {r['model']:<16} BAcc {r['bacc_mean']:.3f} "
              f"[{r['bacc_ci_lower']:.3f}, {r['bacc_ci_upper']:.3f}] gate {status}")
