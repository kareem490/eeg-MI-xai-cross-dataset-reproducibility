"""Process-pool execution of independent GPU jobs.

Each worker process loads the preprocessed datasets once through the initializer,
so job descriptions stay small. With one worker the jobs run in the calling process.
"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Dict, Iterable, List, Optional

import torch

from src.data import EEGDataset, load_dataset

_DATASETS: Dict[str, EEGDataset] = {}


def init_worker(dataset_names: Iterable[str], cache_dir=None, n_threads: int = 2) -> None:
    torch.set_num_threads(n_threads)
    for name in dataset_names:
        if name not in _DATASETS:
            _DATASETS[name] = load_dataset(name, cache_dir)


def worker_dataset(name: str) -> EEGDataset:
    return _DATASETS[name]


def run_jobs(
    job_fn: Callable[[dict], dict],
    jobs: List[dict],
    n_workers: int,
    dataset_names: Iterable[str],
    on_result: Optional[Callable[[dict], None]] = None,
    cache_dir=None,
) -> None:
    """Runs `job_fn` on every job and passes each result to `on_result` as it completes."""
    dataset_names = list(dataset_names)
    if not jobs:
        return
    if n_workers <= 1:
        init_worker(dataset_names, cache_dir, n_threads=torch.get_num_threads())
        for job in jobs:
            result = job_fn(job)
            if on_result is not None:
                on_result(result)
        return
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=context,
        initializer=init_worker,
        initargs=(dataset_names, cache_dir),
    ) as pool:
        futures = [pool.submit(job_fn, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            if on_result is not None:
                on_result(result)
