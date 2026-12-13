"""Experiment A: within-dataset leave-one-subject-out reference."""

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src import config as cfg
from src.data import load_subjects
from src.io_utils import torch_save, write_csv, write_npz, write_parquet
from src.jobs import run_jobs, worker_dataset
from src.metrics import bootstrap_mean_ci, classification_metrics
from src.models import get_model
from src.splits import loso_split
from src.training import apply_scaling, compute_scaling, predict_proba, train_model

LOSO_DIR = cfg.RESULTS_DIR / "loso"


def run_path(dataset: str, model: str, subject: int, seed: int) -> Path:
    return LOSO_DIR / "runs" / dataset / model / f"sub-{subject:03d}_seed-{seed}.npz"


def checkpoint_path(dataset: str, model: str, subject: int, seed: int) -> Path:
    return cfg.CHECKPOINT_DIR / "loso" / dataset / model / f"sub-{subject:03d}_seed-{seed}.pt"


def loso_job(job: dict) -> dict:
    ds = worker_dataset(job["dataset"])
    test_subject = job["subject"]
    train_subjects, val_subjects = loso_split(ds.subjects, test_subject)
    train = np.isin(ds.subjects, train_subjects)
    val = np.isin(ds.subjects, val_subjects)
    test = ds.subjects == test_subject

    mean, std = compute_scaling(ds.X[train])
    result = train_model(
        get_model(job["model"]),
        apply_scaling(ds.X[train], mean, std), ds.y[train],
        apply_scaling(ds.X[val], mean, std), ds.y[val],
        seed=job["seed"],
    )
    prob = predict_proba(result.model, apply_scaling(ds.X[test], mean, std))
    write_npz(
        run_path(job["dataset"], job["model"], test_subject, job["seed"]),
        prob1=prob[:, 1], y=ds.y[test], trial_index=np.flatnonzero(test),
        train_subjects=train_subjects, validation_subjects=val_subjects,
        best_epoch=result.best_epoch, n_epochs=result.n_epochs,
        train_loss=np.asarray(result.train_loss), val_loss=np.asarray(result.val_loss),
        scale_mean=mean, scale_std=std,
    )
    if job["save_checkpoint"]:
        torch_save({"state_dict": result.model.state_dict(), "scale_mean": mean, "scale_std": std,
                    "best_epoch": result.best_epoch},
                   checkpoint_path(job["dataset"], job["model"], test_subject, job["seed"]))
    return job


def build_jobs(datasets: List[str], models: List[str], seeds: List[int], save_checkpoints: bool,
               max_subjects: int = None) -> List[dict]:
    jobs = []
    for name in datasets:
        subjects = load_subjects(name)
        if max_subjects is not None:
            subjects = subjects[:max_subjects]
        for model in models:
            for subject in subjects:
                for seed in seeds:
                    if not run_path(name, model, int(subject), seed).exists():
                        jobs.append({"dataset": name, "model": model, "subject": int(subject), "seed": seed,
                                     "save_checkpoint": save_checkpoints})
    return jobs


def summarize(datasets: List[str], models: List[str]) -> None:
    """Collects all LOSO runs into prediction, per-seed and seed-aggregated subject tables."""
    predictions, per_seed = [], []
    for name in datasets:
        for model in models:
            for path in sorted((LOSO_DIR / "runs" / name / model).glob("*.npz")):
                subject = int(path.stem.split("_")[0].split("-")[1])
                seed = int(path.stem.split("_")[1].split("-")[1])
                with np.load(path) as r:
                    predictions.append(pd.DataFrame({
                        "dataset": name, "model": model, "seed": seed, "subject": subject,
                        "trial_index": r["trial_index"], "y": r["y"], "prob1": r["prob1"]}))
                    row = {"dataset": name, "model": model, "subject": subject, "seed": seed,
                           "best_epoch": int(r["best_epoch"]), "n_epochs": int(r["n_epochs"])}
                    row.update(classification_metrics(r["y"], r["prob1"]))
                    per_seed.append(row)
    if not per_seed:
        return
    per_seed = pd.DataFrame(per_seed)
    write_parquet(pd.concat(predictions, ignore_index=True), LOSO_DIR / "loso_predictions.parquet")
    write_csv(per_seed, LOSO_DIR / "loso_subject_seed_metrics.csv")
    metric_cols = ["balanced_accuracy", "accuracy", "macro_f1", "auroc", "brier", "ece", "best_epoch"]
    subject = per_seed.groupby(["dataset", "model", "subject"], as_index=False)[metric_cols].mean()
    write_csv(subject, LOSO_DIR / "loso_subject_metrics.csv")
    rows = []
    for (name, model), g in subject.groupby(["dataset", "model"]):
        lo, hi, _ = bootstrap_mean_ci(g["balanced_accuracy"].to_numpy())
        row = {"dataset": name, "model": model, "n_subjects": len(g),
               "bacc_ci_lower": lo, "bacc_ci_upper": hi}
        row.update({c: g[c].mean() for c in metric_cols})
        rows.append(row)
    write_csv(pd.DataFrame(rows), LOSO_DIR / "loso_summary.csv")


def run_loso(datasets: List[str], models: List[str], seeds: List[int], n_workers: int,
             save_checkpoints: bool = True, max_subjects: int = None) -> None:
    jobs = build_jobs(datasets, models, seeds, save_checkpoints, max_subjects)
    print(f"LOSO: {len(jobs)} training runs pending.")
    done = {"n": 0}

    def report(job):
        done["n"] += 1
        print(f"  [{done['n']}/{len(jobs)}] {job['dataset']} {job['model']} subject {job['subject']} seed {job['seed']}")

    run_jobs(loso_job, jobs, n_workers, datasets, on_result=report)
    summarize(datasets, models)
