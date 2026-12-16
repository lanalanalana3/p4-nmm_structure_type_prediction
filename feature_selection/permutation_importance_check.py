"""
permutation_importance_check.py

Pre-step for --method hybrid/permutation in select_boruta_confirmed_features.py (engineered)
and select_top_raw_features.py (raw) -- the "boruta_check.py of permutation ranking".

Both "hybrid" and "permutation" pick their features from the exact same expensive
computation: conditional permutation importance (Strobl et al. 2008), averaged across
--seeds, each seed a full independent train/test split + cross-validated Random Forest fit
+ permutation-shuffle run over every Boruta-confirmed column. That's the slow part of
either method -- "hybrid" just also clusters by correlation afterward and keeps the
best-ranked member per cluster, instead of "permutation"'s plain sort of the whole ranked
pool. Run standalone, --method hybrid and --method permutation each redo that full
computation from scratch, even run back to back on the same --input/--boruta-csv/--seeds.

This script runs that computation ONCE and saves it, the same way boruta_check.py runs
Boruta once and saves boruta_results_*.csv for every later step to read rather than
re-deriving. Point select_boruta_confirmed_features.py/select_top_raw_features.py's
--ranking-csv at this script's --output and --method hybrid/permutation both load it
instead of recomputing -- a quick run, called separately, same as any other --method.

--method dendrogram never touches this at all (it's pure correlation clustering, nothing
to share here) -- this pre-step is specific to hybrid/permutation.

Usage:
    # Engineered (matches boruta_check.py --all-columns's output/pool):
    python3 permutation_importance_check.py \\
        --input ternary_plus_ml_matrix_dedup.csv \\
        --boruta-csv boruta_results_all_columns.csv --all-columns

    # Raw (matches boruta_check.py --raw-only's output/pool):
    python3 permutation_importance_check.py \\
        --input ternary_plus_ml_matrix_raw_only.csv \\
        --boruta-csv boruta_results_raw_only.csv --raw-only

    # Then, either feature space -- both load the same ranking instead of recomputing it:
    python3 select_boruta_confirmed_features.py --method hybrid ... --ranking-csv permutation_ranking_all_columns.csv
    python3 select_boruta_confirmed_features.py --method permutation ... --ranking-csv permutation_ranking_all_columns.csv

Run with --help for the full option list.
"""
import argparse

from boruta_confirmed_selection import (
    DEFAULT_SEEDS, VALIDATION_SPLIT_HELP, load_confirmed, rank_confirmed_by_permutation_importance,
    save_permutation_ranking,
)


def _parse_seeds(raw):
    try:
        seeds = tuple(int(s) for s in raw.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--seeds must be comma-separated integers, e.g. 42,43,44 (got {raw!r})")
    if not seeds:
        raise argparse.ArgumentTypeError("--seeds must list at least one seed")
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="The SAME ml_matrix csv the --boruta-csv run used -- "
                              "ternary_plus_ml_matrix_dedup.csv for --all-columns, "
                              "ternary_plus_ml_matrix_raw_only.csv for --raw-only.")
    parser.add_argument("--boruta-csv", required=True,
                         help="boruta_check.py's output csv -- only its 'confirmed' rows "
                              "become the pool ranked here, exactly like "
                              "select_boruta_confirmed_features.py/"
                              "select_top_raw_features.py's own --boruta-csv.")
    parser.add_argument("--min-class-size", type=int, default=30,
                         help="Must match whatever --min-class-size the --method hybrid/"
                              "permutation run(s) that load this ranking will use "
                              "(default 30 everywhere in this pipeline, so usually nothing "
                              "to change here).")
    parser.add_argument("--all-columns", action="store_true",
                         help="Cosmetic only, matching boruta_check.py's own flag of the "
                              "same name -- labels console output as 'engineered' and "
                              "defaults --output to permutation_ranking_all_columns.csv. "
                              "Mutually exclusive with --raw-only. Use this when "
                              "--boruta-csv is boruta_check.py --all-columns's output.")
    parser.add_argument("--raw-only", action="store_true",
                         help="Cosmetic only, matching boruta_check.py's own flag of the "
                              "same name -- labels console output as 'raw' and defaults "
                              "--output to permutation_ranking_raw_only.csv. Mutually "
                              "exclusive with --all-columns. Use this when --boruta-csv is "
                              "boruta_check.py --raw-only's output.")
    parser.add_argument("--seeds", type=_parse_seeds, default=DEFAULT_SEEDS,
                         help="Comma-separated random seeds (default: 42-46) -- each gets "
                              "its own CV + RF-fit + permutation-importance run on the same "
                              "outer-training compounds; results combine by averaging each feature's "
                              "RANK across seeds. This MUST match the --seeds you plan to "
                              "pass (or not pass -- the default is the same 42-46) to "
                              "--method hybrid/permutation when you later use "
                              "--ranking-csv, since a ranking computed over a different "
                              "--seeds set is a different computation, not just a subset. "
                              "Runtime scales linearly with seed count; pass fewer (e.g. "
                              "--seeds 42,43) to go faster/noisier while iterating.")
    parser.add_argument("--validation-split-csv", default=None, help=VALIDATION_SPLIT_HELP)
    parser.add_argument("--output", default=None,
                         help="Where to save the ranking. If omitted, defaults to "
                              "permutation_ranking_all_columns.csv (--all-columns), "
                              "permutation_ranking_raw_only.csv (--raw-only), or "
                              "permutation_ranking.csv (neither flag given).")
    args = parser.parse_args(argv)

    if args.raw_only and args.all_columns:
        parser.error("--raw-only and --all-columns are mutually exclusive.")

    label = "raw" if args.raw_only else "engineered" if args.all_columns else "input"
    default_output = ("permutation_ranking_raw_only.csv" if args.raw_only else
                       "permutation_ranking_all_columns.csv" if args.all_columns else
                       "permutation_ranking.csv")
    output = args.output or default_output

    df, confirmed = load_confirmed(args.input, args.boruta_csv, args.min_class_size)
    print(f"\nRanking {len(confirmed)} Boruta-confirmed {label} feature(s) by conditional "
          f"permutation importance across {len(args.seeds)} seed(s) {args.seeds} -- this "
          f"is the slow part of --method hybrid/permutation, run once here so both can "
          f"just load it back via --ranking-csv afterward.")
    stats = rank_confirmed_by_permutation_importance(df, confirmed, label, args.seeds, args.validation_split_csv)
    save_permutation_ranking(stats, output)

    preview = stats.sort_values("mean_rank", ascending=True)
    print(f"\nTop 20 by mean_rank (of {len(preview)} ranked):")
    print(preview.head(20).to_string())


if __name__ == "__main__":
    main()
