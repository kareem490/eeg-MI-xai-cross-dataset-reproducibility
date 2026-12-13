"""Step 4 (Experiment C): attributions, faithfulness, lateralization, maps and parameter randomization."""

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__, models=True, workers=True)
    parser.add_argument("--include-failed", action="store_true",
                        help="Also explain conditions that failed the functional gate (supplementary analysis).")
    args = parser.parse_args(argv)
    configure(args)
    from src.experiments.xai_pipeline import run_xai
    from src.provenance import save_provenance

    save_provenance("04_run_xai")
    run_xai(args.datasets, args.models, args.workers, include_failed=args.include_failed)


if __name__ == "__main__":
    main()
