"""Measures XAI throughput per architecture and projects the duration of step 4.

Untrained networks are used. Run time depends on the weights only through the trials for which
Integrated Gradients needs more steps than the first entry of cfg.IG_STEP_SCHEDULE, so the
projection is a lower bound.
"""

import time

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__, models=True)
    parser.add_argument("--batches", type=int, default=3, help="Timed batches per architecture.")
    args = parser.parse_args(argv)
    configure(args)
    import numpy as np
    import torch

    from src import config as cfg
    from src.data import cache_path
    from src.faithfulness import FaithfulnessEvaluator
    from src.models import get_model
    from src.training import get_device
    from src.xai import compute_attributions

    device = get_device()
    sizes = {}
    for name in args.datasets:
        with np.load(cache_path(name)) as d:
            sizes[name] = len(d["y"])
    within = sum(sizes.values())
    transfer = sum(sizes[t] for s in sizes for t in sizes if s != t) * len(cfg.ANALYSES) * cfg.N_SOURCE_FOLDS
    trials_per_model = within + transfer
    print(f"Device: {device}. Trials to explain per architecture: {trials_per_model:,}")

    projected = 0.0
    for model_name in args.models:
        model = get_model(model_name).to(device).eval()
        generator = torch.Generator(device=device).manual_seed(0)
        amplitude = torch.ones(cfg.N_CHANNELS, cfg.N_TIMES // 2 + 1)
        evaluator = FaithfulnessEvaluator(model, amplitude, device, generator)
        x = torch.randn(cfg.XAI_BATCH_SIZE, cfg.N_CHANNELS, cfg.N_TIMES, device=device)
        t = torch.randint(0, 2, (cfg.XAI_BATCH_SIZE,), device=device)

        def one_batch():
            attrs = {e: compute_attributions(model, x, t, e, generator=generator)
                     for e in cfg.EXPLAINERS}
            evaluator.evaluate(x, attrs, t)

        one_batch()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.batches):
            one_batch()
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_trial = (time.perf_counter() - start) / (args.batches * cfg.XAI_BATCH_SIZE)
        hours = per_trial * trials_per_model / 3600
        projected += hours
        print(f"{model_name:<16} {per_trial * 1000:7.1f} ms/trial  ->  {hours:6.1f} h with one worker")
    print(f"Projected step 4 total with one worker: {projected:.1f} h")


if __name__ == "__main__":
    main()
