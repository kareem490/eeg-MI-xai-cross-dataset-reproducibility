"""Step 1 (Experiment A): within-dataset leave-one-subject-out reference for all architectures and seeds."""

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__, models=True, workers=True)
    parser.add_argument("--no-checkpoints", action="store_true", help="Do not store LOSO model weights.")
    parser.add_argument("--max-subjects", type=int, default=None, help="Limit test subjects (functional checks only).")
    args = parser.parse_args(argv)
    configure(args)
    from src import config as cfg
    from src.experiments.loso import run_loso
    from src.provenance import save_provenance

    save_provenance("01_within_dataset_loso")
    run_loso(args.datasets, args.models, cfg.SEEDS, args.workers,
             save_checkpoints=not args.no_checkpoints, max_subjects=args.max_subjects)


if __name__ == "__main__":
    main()
