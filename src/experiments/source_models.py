"""Experiment B, part 1: frozen source models trained as subject-level k-fold replicates.

Replicate k of a source dataset holds out fold k of its subjects, splits the
remaining subjects into model-training and validation subjects, and is trained
with seed SEEDS[k] and early stopping on validation-subject loss. The held-out
fold provides the within-domain reference for that replicate, so every source
subject is explained in-domain exactly once. Scaling statistics and the source
noise spectrum used by perturbation operator P2 are estimated from the
model-training subjects only and stored with the checkpoint.

A shuffled-label replicate per source dataset and architecture implements the
sanity check that training on permuted labels destroys classification performance.
"""

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from src import config as cfg
from src.faithfulness import source_power_amplitude
from src.io_utils import torch_save, write_csv
from src.jobs import run_jobs, worker_dataset
from src.metrics import classification_metrics
from src.models import get_model
from src.splits import replicate_split
from src.training import apply_scaling, compute_scaling, predict_proba, train_model

SOURCE_RESULTS = cfg.RESULTS_DIR / "source_models"


def checkpoint_path(dataset: str, model: str, replicate: int, shuffled: bool = False) -> Path:
    prefix = "shuffled_" if shuffled else ""
    return cfg.CHECKPOINT_DIR / "source" / dataset / model / f"{prefix}rep-{replicate}.pt"


def load_source_model(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = get_model(ckpt["architecture"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def source_job(job: dict) -> dict:
    ds = worker_dataset(job["dataset"])
    k = job["replicate"]
    seed = cfg.SEEDS[k]
    split = replicate_split(ds.subjects, k)
    train = np.isin(ds.subjects, split["train"])
    val = np.isin(ds.subjects, split["validation"])
    held = np.isin(ds.subjects, split["held_out"])

    y_train, y_val = ds.y[train].copy(), ds.y[val].copy()
    if job["shuffled"]:
        rng = np.random.default_rng([cfg.SPLIT_SEED, k, 7])
        y_train, y_val = rng.permutation(y_train), rng.permutation(y_val)

    mean, std = compute_scaling(ds.X[train])
    X_train = apply_scaling(ds.X[train], mean, std)
    result = train_model(get_model(job["model"]), X_train, y_train,
                         apply_scaling(ds.X[val], mean, std), y_val, seed=seed)
    held_prob = predict_proba(result.model, apply_scaling(ds.X[held], mean, std))

    torch_save({
        "architecture": job["model"],
        "dataset": job["dataset"],
        "replicate": k,
        "seed": seed,
        "shuffled_labels": job["shuffled"],
        "state_dict": result.model.state_dict(),
        "scale_mean": torch.from_numpy(mean),
        "scale_std": torch.from_numpy(std),
        "noise_amplitude": torch.from_numpy(source_power_amplitude(X_train)),
        "train_subjects": [int(s) for s in split["train"]],
        "validation_subjects": [int(s) for s in split["validation"]],
        "held_out_subjects": [int(s) for s in split["held_out"]],
        "best_epoch": result.best_epoch,
        "n_epochs": result.n_epochs,
        "train_loss": result.train_loss,
        "val_loss": result.val_loss,
    }, checkpoint_path(job["dataset"], job["model"], k, job["shuffled"]))

    out = {"dataset": job["dataset"], "model": job["model"], "replicate": k, "seed": seed,
           "shuffled_labels": job["shuffled"], "best_epoch": result.best_epoch, "n_epochs": result.n_epochs,
           "n_train_subjects": len(split["train"]), "n_validation_subjects": len(split["validation"]),
           "n_held_out_subjects": len(split["held_out"])}
    out.update({f"held_out_{k2}": v for k2, v in classification_metrics(ds.y[held], held_prob[:, 1]).items()})
    return out


def run_source_training(datasets: List[str], models: List[str], n_workers: int) -> None:
    jobs = []
    for name in datasets:
        for model in models:
            for k in range(cfg.N_SOURCE_FOLDS):
                if not checkpoint_path(name, model, k).exists():
                    jobs.append({"dataset": name, "model": model, "replicate": k, "shuffled": False})
            if not checkpoint_path(name, model, 0, shuffled=True).exists():
                jobs.append({"dataset": name, "model": model, "replicate": 0, "shuffled": True})
    print(f"Source models: {len(jobs)} training runs pending.")
    log_path = SOURCE_RESULTS / "training_log.csv"
    records = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []

    def collect(row):
        records.append(row)
        write_csv(pd.DataFrame(records), log_path)
        tag = " (shuffled labels)" if row["shuffled_labels"] else ""
        print(f"  {row['dataset']} {row['model']} replicate {row['replicate']}{tag}: "
              f"held-out BAcc {row['held_out_balanced_accuracy']:.3f}, best epoch {row['best_epoch']}")

    run_jobs(source_job, jobs, n_workers, datasets, on_result=collect)
    if records:
        log = pd.DataFrame(records).drop_duplicates(["dataset", "model", "replicate", "shuffled_labels"], keep="last")
        write_csv(log, log_path)
        write_csv(log[log["shuffled_labels"]], SOURCE_RESULTS / "sanity_shuffled_labels.csv")
