"""Step 0: preprocess the three datasets and compute the independent ERD reference."""

from _cli import configure, make_parser


def main(argv=None):
    parser = make_parser(__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild caches even if they exist.")
    args = parser.parse_args(argv)
    configure(args)
    from src.experiments.prepare import prepare_data
    from src.provenance import save_provenance

    save_provenance("00_prepare_data")
    prepare_data(args.datasets, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
