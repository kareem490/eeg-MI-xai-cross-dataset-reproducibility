"""Step 5: subject-level statistical analysis of all endpoints and hypotheses."""

from _cli import configure, make_parser


def main(argv=None):
    args = make_parser(__doc__, datasets=False).parse_args(argv)
    configure(args)
    from src.analysis.statistics import run_statistics
    from src.provenance import save_provenance

    save_provenance("05_statistics")
    run_statistics()


if __name__ == "__main__":
    main()
