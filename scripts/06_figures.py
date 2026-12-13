"""Step 6: Figures 2-5 of the paper from the frozen outputs of steps 0-5, as 600 dpi PNG and vector PDF."""

from _cli import configure, make_parser

FIGURES = ["2", "3", "4", "5"]


def main(argv=None):
    parser = make_parser(__doc__, datasets=False)
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=FIGURES, help="Figure numbers to draw.")
    args = parser.parse_args(argv)
    configure(args)
    from src.figures import fig2_accuracy, fig3_faithfulness, fig4_randomization, fig5_erd_concordance

    modules = {"2": fig2_accuracy, "3": fig3_faithfulness, "4": fig4_randomization, "5": fig5_erd_concordance}
    for number in args.only:
        modules[number].make()


if __name__ == "__main__":
    main()
