"""Step 7: supplementary analyses (sensitivity analyses and descriptive summaries) from the outputs of steps 0-5."""

from _cli import configure, make_parser


def main(argv=None):
    args = make_parser(__doc__, datasets=False).parse_args(argv)
    configure(args)
    from src.analysis.supplementary import run_supplementary
    from src.provenance import save_provenance

    save_provenance("07_supplementary")
    run_supplementary()


if __name__ == "__main__":
    main()
