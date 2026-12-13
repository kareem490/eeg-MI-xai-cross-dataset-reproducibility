"""Step 3 (Experiment B): within-domain and zero-shot evaluation and the functional-transfer gate."""

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__, models=True)
    args = parser.parse_args(argv)
    configure(args)
    from src.experiments.transfer import evaluate_transfer
    from src.provenance import save_provenance

    save_provenance("03_evaluate_transfer")
    evaluate_transfer(args.datasets, args.models)


if __name__ == "__main__":
    main()
