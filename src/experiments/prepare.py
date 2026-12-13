"""Data preparation: preprocessing caches, dataset summary and the independent ERD reference."""

from typing import List

import numpy as np
import pandas as pd

from src import config as cfg
from src.data import build_dataset_cache, cache_path, load_dataset
from src.erd import physiology_summary, subject_class_erd
from src.io_utils import write_csv

ERD_DIR = cfg.RESULTS_DIR / "erd"


def prepare_data(datasets: List[str], rebuild: bool = False) -> None:
    for name in datasets:
        if rebuild or not cache_path(name).exists():
            print(f"Preprocessing {name} from MOABB...")
            build_dataset_cache(name)

    summaries, erd_tables = [], []
    for name in datasets:
        ds = load_dataset(name)
        per_subject = pd.Series(ds.subjects).value_counts()
        summaries.append({
            "dataset": name, "n_subjects": len(per_subject), "n_trials": len(ds),
            "n_left_hand": int((ds.y == 0).sum()), "n_right_hand": int((ds.y == 1).sum()),
            "trials_per_subject_min": int(per_subject.min()), "trials_per_subject_max": int(per_subject.max()),
            "amplitude_sd_microvolts": float(ds.X.std(dtype=np.float64) * 1e6),
        })
        erd_tables.append(subject_class_erd(ds))
        print(f"{name}: {len(per_subject)} subjects, {len(ds)} trials")
    erd_table = pd.concat(erd_tables, ignore_index=True)
    write_csv(pd.DataFrame(summaries), cfg.RESULTS_DIR / "dataset_summary.csv")
    write_csv(erd_table, ERD_DIR / "erd_subject_class.csv")
    physiology = physiology_summary(erd_table)
    write_csv(physiology, ERD_DIR / "physiology_summary.csv")
    print(physiology[["dataset", "band", "class", "erd_C3", "erd_C4", "contra_minus_ipsi", "ci_lower",
                      "ci_upper"]].round(2).to_string(index=False))
