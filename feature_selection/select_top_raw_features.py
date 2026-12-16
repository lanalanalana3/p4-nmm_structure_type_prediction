"""
select_top_raw_features.py

Feature-selection step for the RAW (non-engineered) descriptor set: takes
build_raw_only_matrix.py's output, restricts to just the columns
boruta_check.py --raw-only confirmed, and picks an inputable number of them down to
--n-features. Three selection methods (--method), all implemented in
boruta_confirmed_selection.py (shared with select_boruta_confirmed_features.py, which
runs the same three methods on the full pairwise-engineered set instead):

  "dendrogram" (default) -- correlation-cluster selection, the method
  plot_correlation_map.py already visualizes (raw_features_dendrogram.png /
  raw_features_correlation_heatmap.png) but never turns into an actual feature list:
  hierarchical clustering of the confirmed features on correlation distance (1 -
  |Pearson r|), average linkage -- SAME method/linkage as plot_correlation_map.py, same
  full-pool (no train/test split) correlation estimate, so the dendrogram that script
  draws and the clusters this script cuts are the exact same tree. The tree is cut to
  exactly --n-features clusters (scipy's fcluster, criterion="maxclust"), then ONE
  representative is kept per cluster: its medoid, i.e. whichever member has the highest
  average |correlation| with the OTHER features in its own cluster -- the one most
  representative of whatever that cluster of mutually-correlated features is actually
  measuring. This also writes raw_features_avg_correlation_matrix.csv, the file
  plot_correlation_map.py takes as input, so that script is runnable straight from this
  same run.

  "hybrid" -- the SAME clustering as "dendrogram" (identical tree for a given
  --n-features/--linkage), but each cluster's representative is picked by predictive
  importance instead of correlation centrality: whichever member has the best mean_rank
  by conditional permutation importance, averaged across --seeds (cross-validated on the
  outer training split for each seed -- same computation "permutation" below uses)
  survives its cluster, rather than whichever member is most correlation-central to it.
  Decorrelates like "dendrogram" (one feature per cluster) while still
  favouring predictive features within each cluster, at the cost of also running the full
  permutation-importance CV once per seed.

  "permutation" -- ranks the confirmed features by mean_rank of conditional permutation
  importance (Strobl et al. 2008, via conditional_permutation_importance.py -- the same
  method select_top100_conditional.py uses for the full pairwise-engineered set),
  averaged across --seeds, and saves the FULL ranked pool rather than a fixed top-N, so
  any --n-features can be sliced later via classifier_training_and_evaluation.py's own
  --load-top-features/--n-features without re-running this script. Unlike
  "dendrogram"/"hybrid", this does NOT decorrelate its picks -- several highly-correlated
  columns can all rank highly and all get kept.

--seeds (--method hybrid/permutation only; default: 42,43,44,45,46) -- comma-
separated random seeds, each driving a full CV + RF-fit + permutation-importance run on the
same outer-training compounds; results are combined by averaging each feature's RANK across
seeds (not its raw importance value, which isn't directly comparable seed to seed).
Runtime scales linearly with how many seeds you pass -- use fewer (e.g. --seeds 42,43) for
a quicker, noisier result.

--ranking-csv (--method hybrid/permutation only) -- points at a
permutation_importance_check.py --output csv computed ahead of time against the same
--input/--boruta-csv/--seeds, so the slow multi-seed permutation-importance CV runs once
there instead of once per --method hybrid/permutation call here. See that script's own
docstring -- it's the "boruta_check.py of permutation ranking".

Important difference in how --n-features is used across the three methods: "permutation"
only uses it for the console preview (the saved file always has the full pool, sliceable
at training time); "dendrogram"/"hybrid" use it as the actual number of clusters to cut
to -- choosing a different --n-features changes WHICH features are picked, not just how
many, since a different cut point merges/splits clusters differently. So re-run this
script itself (not just re-slice at training time) for each raw feature-set size you want
to try with --method dendrogram or --method hybrid.

--cutoff-mode (--method dendrogram/hybrid only; default: n_features) -- how the tree is
cut. "n_features" (default) cuts to exactly --n-features clusters, as above. "r_cutoff"
instead cuts at a fixed |Pearson r| threshold (--r-cutoff, required in this mode): two
features merge into the same cluster if their correlation is at least this strong. This is
how the original pruned 15-feature set was actually cut (|r| >= 0.50) -- with --r-cutoff,
the number of resulting features falls out of the tree at that cutoff height, it isn't
chosen directly, so it won't necessarily be exactly what --n-features would have given you.

--force-include (default: none) -- comma-separated feature name(s) always added to
--output regardless of what --method actually picks, as extra row(s) with a
`forced_include=True` flag and every method-specific column left blank. Empty by default:
a column only ends up here if Boruta confirmed it (see boruta_check.py's META_COLS for
what isn't a candidate) and --method then picked it. Use --force-include if you separately want a
specific column guaranteed into the final feature set regardless of what the statistical
selection picked.

There is no stage-1 Gini prune in any method, unlike select_top100_conditional.py: the
raw-only matrix already has at most ~165 columns (33 base elemental properties x up to 5
roles), and boruta_check.py --raw-only has already cut that down further to just the
statistically-confirmed ones -- typically a few dozen -- so there is nothing left worth
pruning first.

Usage:
    python3 select_top_raw_features.py \\
        --input ternary_plus_ml_matrix_raw_only.csv \\
        --boruta-csv boruta_results_raw_only.csv \\
        --n-features 15 --output top_raw_features.csv

    python3 select_top_raw_features.py \\
        --input ternary_plus_ml_matrix_raw_only.csv \\
        --boruta-csv boruta_results_raw_only.csv \\
        --method dendrogram --cutoff-mode r_cutoff --r-cutoff 0.55 \\
        --output top_raw_features_r055.csv

    python3 select_top_raw_features.py \\
        --input ternary_plus_ml_matrix_raw_only.csv \\
        --boruta-csv boruta_results_raw_only.csv \\
        --method permutation --output top_raw_features_permutation.csv
"""
import argparse

from boruta_confirmed_selection import (
    DEFAULT_SEEDS, LINKAGE_METHOD, VALIDATION_SPLIT_HELP, apply_force_include, load_confirmed,
    load_permutation_ranking,
    select_by_dendrogram, select_by_hybrid, select_by_permutation,
)

MIN_CLASS_SIZE = 30

# --corr-matrix-output default, suffixed by --method so a dendrogram run and a hybrid run
# on the same input never overwrite each other's correlation matrix.
CORR_MATRIX_SUFFIX = {"dendrogram": "dendro", "hybrid": "hybrid"}


def _parse_seeds(raw):
    try:
        seeds = tuple(int(s) for s in raw.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--seeds must be comma-separated integers, e.g. 42,43,44 (got {raw!r})")
    if not seeds:
        raise argparse.ArgumentTypeError("--seeds must list at least one seed")
    return seeds


def _parse_force_include(raw):
    return [f.strip() for f in raw.split(",") if f.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="build_raw_only_matrix.py's output csv")
    parser.add_argument("--boruta-csv", required=True,
                         help="boruta_check.py --raw-only's output csv "
                              "(boruta_results_raw_only.csv) -- only its 'confirmed' rows "
                              "are used as the candidate pool")
    parser.add_argument("--method", choices=["dendrogram", "hybrid", "permutation"], default="dendrogram",
                         help="Selection method (default: %(default)s). See the module "
                              "docstring for the difference.")
    parser.add_argument("--min-class-size", type=int, default=MIN_CLASS_SIZE)
    parser.add_argument("--n-features", type=int, default=15,
                         help="--method dendrogram: the actual number of clusters to cut "
                              "the dendrogram to (default: %(default)s) -- one feature is "
                              "kept per cluster, so --output has exactly this many rows "
                              "(fewer if the tree can't be cut that finely). --method "
                              "permutation: only affects the console preview -- the full "
                              "ranked pool is always saved, see the module docstring.")
    parser.add_argument("--cutoff-mode", choices=["n_features", "r_cutoff"], default="n_features",
                         help="--method dendrogram/hybrid only (default: %(default)s): cut "
                              "to exactly --n-features clusters, or instead at a fixed "
                              "|Pearson r| threshold via --r-cutoff. See the module "
                              "docstring for the difference.")
    parser.add_argument("--r-cutoff", type=float, default=None,
                         help="--cutoff-mode r_cutoff only: the |Pearson r| threshold "
                              "(e.g. 0.55) -- required when --cutoff-mode r_cutoff is set.")
    parser.add_argument("--force-include", type=_parse_force_include, default=[],
                         help="Comma-separated feature name(s) always added to --output "
                              "regardless of what --method picks (default: none). "
                              "Pass an empty string to disable. See the module docstring.")
    parser.add_argument("--corr-matrix-output", default=None,
                         help="--method dendrogram/hybrid only: where to save the "
                              "correlation matrix. If omitted, defaults to "
                              "raw_features_avg_correlation_matrix_dendro.csv or "
                              "_hybrid.csv depending on --method, so running both back to "
                              "back on the same input never overwrites one with the other.")
    parser.add_argument("--linkage", default=LINKAGE_METHOD,
                         help="--method dendrogram only: scipy linkage method (default: "
                              "%(default)s, matching plot_correlation_map.py).")
    parser.add_argument("--seeds", type=_parse_seeds, default=DEFAULT_SEEDS,
                         help="--method hybrid/permutation only: comma-separated random "
                              "seeds (default: %(default)s) -- each gets its own full "
                              "train/test split + CV + RF-fit + permutation-importance "
                              "run; results combine by averaging each feature's RANK "
                              "across seeds. Runtime scales linearly with seed count; "
                              "pass fewer seeds (e.g. --seeds 42,43) to go faster/noisier. "
                              "Ignored (and must match what it was computed with) if "
                              "--ranking-csv is given.")
    parser.add_argument("--validation-split-csv", default=None, help=VALIDATION_SPLIT_HELP)
    parser.add_argument("--ranking-csv", default=None,
                         help="--method hybrid/permutation only: a "
                              "permutation_importance_check.py --output csv, computed "
                              "ahead of time against the SAME --input/--boruta-csv/--seeds "
                              "-- skips the slow permutation-importance CV here entirely "
                              "and just loads that ranking instead, so --method hybrid and "
                              "--method permutation each become a quick run rather than "
                              "redoing that computation from scratch. Run "
                              "permutation_importance_check.py once first if you want "
                              "this; omit to compute the ranking here as before.")
    parser.add_argument("--output", default="top_raw_features.csv")
    args = parser.parse_args(argv)

    if args.cutoff_mode == "r_cutoff" and args.r_cutoff is None:
        parser.error("--cutoff-mode r_cutoff requires --r-cutoff")
    if args.ranking_csv and args.method == "dendrogram":
        parser.error("--ranking-csv has no effect on --method dendrogram (pure "
                      "correlation clustering, no permutation-importance ranking "
                      "involved) -- remove it.")

    df, confirmed = load_confirmed(args.input, args.boruta_csv, args.min_class_size)
    precomputed_ranking = load_permutation_ranking(args.ranking_csv) if args.ranking_csv else None
    corr_matrix_output = args.corr_matrix_output or (
        f"raw_features_avg_correlation_matrix_{CORR_MATRIX_SUFFIX.get(args.method, args.method)}.csv")

    if args.method == "dendrogram":
        result = select_by_dendrogram(df, confirmed, args.n_features,
                                       corr_matrix_output, args.linkage,
                                       cutoff_mode=args.cutoff_mode, r_cutoff=args.r_cutoff,
                                       validation_split_csv=args.validation_split_csv)
        result = apply_force_include(result, df, args.force_include)
        result.to_csv(args.output, index=False)
        print(f"\nSaved {args.output} ({len(result)} cluster-representative raw features, "
              f"one per cluster, each cluster's representative chosen by correlation "
              f"centrality -- pass this file to classifier_training_and_evaluation.py's "
              f"--load-top-features with --n-features {len(result)} to use all of them; "
              f"re-run THIS script with a different --n-features to get a different cut, "
              f"rather than slicing this file at training time)")
        print(result.to_string(index=False))
    elif args.method == "hybrid":
        result = select_by_hybrid(df, confirmed, args.n_features,
                                   corr_matrix_output, args.linkage, label="raw",
                                   seeds=args.seeds,
                                   cutoff_mode=args.cutoff_mode, r_cutoff=args.r_cutoff,
                                   precomputed_ranking=precomputed_ranking,
                                   validation_split_csv=args.validation_split_csv)
        result = apply_force_include(result, df, args.force_include)
        result.to_csv(args.output, index=False)
        print(f"\nSaved {args.output} ({len(result)} cluster-representative raw features, "
              f"one per cluster, each cluster's representative chosen by mean_rank of "
              f"permutation importance across {len(args.seeds)} seed(s) {args.seeds} "
              f"rather than correlation centrality -- pass this file to "
              f"classifier_training_and_evaluation.py's --load-top-features with "
              f"--n-features {len(result)} to use all of them; re-run THIS script with a "
              f"different --n-features to get a different cut, rather than slicing this "
              f"file at training time)")
        print(result.to_string(index=False))
    else:
        result = select_by_permutation(df, confirmed, label="raw", seeds=args.seeds,
                                        precomputed_ranking=precomputed_ranking,
                                        validation_split_csv=args.validation_split_csv)
        result = apply_force_include(result, df, args.force_include)
        result.to_csv(args.output, index=False)
        print(f"\nSaved {args.output} ({len(result)} ranked Boruta-confirmed raw features, "
              f"ranked by mean_rank of permutation importance across {len(args.seeds)} "
              f"seed(s) {args.seeds} -- pass any --n-features to "
              f"classifier_training_and_evaluation.py's --load-top-features to train on "
              f"however many of these you want)")
        preview_n = args.n_features or len(result)
        print(result.head(preview_n).to_string(index=False))


if __name__ == "__main__":
    main()
