"""Checks the sensitivity of Integrated Gradients to the choice of baseline.

The all-zero baseline (a flat signal at the source-training channel means) is not
class-neutral for every architecture. For replicate 0 of every source dataset and
architecture, a random sample of held-out source trials and of trials from each
target dataset (primary scaling) is explained from the zero baseline and from noise
baselines: Gaussian noise shaped to the power spectrum of the source-training trials,
the signal used by perturbation operator P2. Noise-baseline attributions are averaged
over several draws per trial. Every map, from either baseline, uses the per-trial step
schedule of step 4 (src.xai.adaptive_integrated_gradients).

Reported per architecture: the predicted-class probability at each baseline, the
completeness gap of the noise-baseline attributions, and the agreement between the
zero- and noise-baseline maps on the absolute-mass-normalized representation used by
the analysis (per-trial Spearman correlation of the channel x time map and of the
spatial profile, and Spearman correlation of the mean spatial profile per evaluation
set). The same agreement between two disjoint halves of the noise draws is the
reference level expected from the randomness of the noise baseline alone.
"""

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__, models=True)
    parser.add_argument("--trials", type=int, default=128, help="Trials sampled per evaluation set.")
    parser.add_argument("--noise-draws", type=int, default=8, help="Noise baselines averaged per trial (even).")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args(argv)
    if args.noise_draws < 2 or args.noise_draws % 2:
        parser.error("--noise-draws must be an even number >= 2.")
    configure(args)
    import numpy as np
    import pandas as pd
    import torch

    from src import config as cfg
    from src.data import load_dataset
    from src.experiments.source_models import checkpoint_path, load_source_model
    from src.explanation_metrics import rowwise_spearman, spearman
    from src.faithfulness import source_noise
    from src.io_utils import write_csv
    from src.training import apply_scaling, get_device
    from src.xai import absolute_mass_normalize, adaptive_integrated_gradients

    device = get_device()
    data = {name: load_dataset(name) for name in args.datasets}
    rng = np.random.default_rng(0)
    generator = torch.Generator(device=device).manual_seed(0)
    half = args.noise_draws // 2
    rows = []

    def agreement(a, b):
        na, nb = absolute_mass_normalize(a), absolute_mass_normalize(b)
        full = rowwise_spearman(na.flatten(1).cpu().numpy(), nb.flatten(1).cpu().numpy())
        sa, sb = na.sum(dim=-1).double().cpu().numpy(), nb.sum(dim=-1).double().cpu().numpy()
        return np.median(full), np.median(rowwise_spearman(sa, sb)), spearman(sa.mean(0), sb.mean(0))

    for source in args.datasets:
        for model_name in args.models:
            model, ckpt = load_source_model(checkpoint_path(source, model_name, 0), device)
            mean, std = ckpt["scale_mean"].numpy(), ckpt["scale_std"].numpy()
            amplitude = ckpt["noise_amplitude"].to(device)

            def attribute(x, t, base):
                return adaptive_integrated_gradients(model, x, t, baselines=base)[0]

            def predicted(logits, t):
                return logits.float().gather(1, t.view(-1, 1)).squeeze(1)

            for target in args.datasets:
                ds = data[target]
                pool = np.flatnonzero(np.isin(ds.subjects, ckpt["held_out_subjects"])) if target == source \
                    else np.arange(len(ds))
                idx = np.sort(rng.choice(pool, size=min(args.trials, len(pool)), replace=False))
                x_all = torch.as_tensor(apply_scaling(ds.X[idx], mean, std), device=device)
                zero, noise_a, noise_b, p_zero, p_noise, change_noise = [], [], [], [], [], []
                for i in range(0, len(x_all), args.batch):
                    x = x_all[i:i + args.batch]
                    with torch.no_grad():
                        t = model(x).argmax(dim=1)
                        logit_x = predicted(model(x), t)
                        zero_logits = model(torch.zeros_like(x))
                    zero.append(attribute(x, t, torch.zeros_like(x)))
                    p_zero.append(zero_logits.float().softmax(dim=1).gather(1, t.view(-1, 1)).squeeze(1))
                    draws, p_base, logit_base = [], torch.zeros(len(x), device=device), torch.zeros(len(x), device=device)
                    for _ in range(args.noise_draws):
                        base = source_noise(len(x), amplitude, cfg.N_TIMES, generator).to(x.dtype)
                        draws.append(attribute(x, t, base))
                        with torch.no_grad():
                            logits = model(base)
                        p_base += logits.float().softmax(dim=1).gather(1, t.view(-1, 1)).squeeze(1)
                        logit_base += predicted(logits, t)
                    noise_a.append(torch.stack(draws[:half]).mean(0))
                    noise_b.append(torch.stack(draws[half:]).mean(0))
                    p_noise.append(p_base / args.noise_draws)
                    change_noise.append(logit_x - logit_base / args.noise_draws)
                zero, noise_a, noise_b = torch.cat(zero), torch.cat(noise_a), torch.cat(noise_b)
                noise = (noise_a + noise_b) / 2
                change = torch.cat(change_noise)
                gap = (noise.float().sum(dim=(1, 2)) - change).abs() / change.abs().clamp_min(cfg.EPSILON)
                rho_full, rho_spatial, rho_mean_spatial = agreement(zero, noise)
                ref_full, ref_spatial, ref_mean_spatial = agreement(noise_a, noise_b)
                rows.append({"model": model_name, "source": source, "target": target, "n_trials": len(idx),
                             "median_p_pred_zero": torch.cat(p_zero).median().item(),
                             "median_p_pred_noise": torch.cat(p_noise).median().item(),
                             "median_relative_gap_noise": gap.median().item(),
                             "rho_full_zero_vs_noise": rho_full, "rho_spatial_zero_vs_noise": rho_spatial,
                             "rho_mean_spatial_zero_vs_noise": rho_mean_spatial,
                             "rho_full_noise_halves": ref_full, "rho_spatial_noise_halves": ref_spatial,
                             "rho_mean_spatial_noise_halves": ref_mean_spatial})
            print(f"Checked {source} {model_name}", flush=True)

    table = pd.DataFrame(rows)
    write_csv(table, cfg.RESULTS_DIR / "xai" / "ig_baseline_check.csv")
    summary = table.drop(columns=["source", "target", "n_trials"]).groupby("model").median()
    with pd.option_context("display.width", 200):
        print(summary.T.round(3).to_string())


if __name__ == "__main__":
    main()
