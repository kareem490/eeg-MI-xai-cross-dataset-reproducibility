"""Step 2 (Experiment B): train frozen source models as subject-level k-fold replicates."""

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__, models=True, workers=True)
    args = parser.parse_args(argv)
    configure(args)
    from src.experiments.source_models import run_source_training
    from src.provenance import save_provenance

    save_provenance("02_train_source_models")
    run_source_training(args.datasets, args.models, args.workers)


if __name__ == "__main__":
    main()
