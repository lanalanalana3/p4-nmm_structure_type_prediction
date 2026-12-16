"""
select_features.py

Pick a --feature-space and --method; this forwards to whichever existing script actually
implements that combination (no selection logic of its own). Output is auto-named
top_features_<feature-space>_<method-suffix>.csv unless you pass --output, so you can run
several methods back to back on the same input and compare the results side by side
instead of overwriting one file each time. For --method dendrogram/hybrid, where
--n-features actually caps how many rows land in the file (a real cluster cut, not just a
console preview), the auto-name also includes it --
top_features_<feature-space>_<method-suffix>_<n-features>.csv -- using whichever value was
effective (yours if you passed --n-features, otherwise the same default that method would
otherwise apply: 15 for raw, 100 for engineered) -- so two different --n-features runs
never collide either.

--feature-space:
  raw        -- per-site elemental-property columns only (build_raw_only_matrix.py output).
  engineered -- adds every pairwise arithmetic-combination column too (the full matrix).

--method:
  dendrogram       -- correlation-cluster, medoid representative per cluster.
  hybrid           -- same clustering, but the representative is picked by predictive
                       importance instead of correlation centrality.
  permutation      -- ranks all confirmed columns by permutation importance, no clustering.
  gini_permutation -- Gini-prune to 200 candidates, then permutation-rank those. Engineered
                       only -- the raw pool is already small enough that pruning first has
                       nothing left to do.

dendrogram/hybrid/permutation need --boruta-csv; gini_permutation doesn't. --cutoff-mode/
--r-cutoff (dendrogram/hybrid only) and --force-include (all methods, empty by default)
work as documented in --help.

Examples (output filename is automatic):
    python3 select_features.py --feature-space raw --method dendrogram \\
        --input ternary_plus_ml_matrix_raw_only.csv --boruta-csv boruta_results_raw_only.csv

    python3 select_features.py --feature-space engineered --method gini_permutation \\
        --input ternary_plus_ml_matrix_dedup_borutaconfirmed.csv

Run with --help for the full option list.
"""
import argparse
import sys

import select_boruta_confirmed_features
import select_top100_conditional
import select_top_raw_features

CLUSTERING_METHODS = ("dendrogram", "hybrid", "permutation")
ALL_METHODS = CLUSTERING_METHODS + ("gini_permutation",)

# Short, filename-safe tag per --method, used to auto-name --output when it's not given
# explicitly -- e.g. top_features_raw_dendro_15.csv, top_features_engineered_giniperm.csv.
METHOD_SUFFIX = {
    "dendrogram": "dendro",
    "hybrid": "hybrid",
    "permutation": "permrank",
    "gini_permutation": "giniperm",
}

# Effective --n-features per --feature-space when the user doesn't pass one -- matches
# each underlying script's own default (see --n-features's help text below).
DEFAULT_N_FEATURES = {"raw": 15, "engineered": 100}

# --method values where --n-features actually caps how many rows land in --output (a real
# cluster cut) rather than only changing the console preview -- only these get an
# n-features suffix in the auto-name. permutation/gini_permutation always save the full
# ranked pool regardless of --n-features, so a suffix there would misdescribe the file.
N_FEATURES_IN_FILENAME = {"dendrogram", "hybrid"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-space", required=True, choices=["raw", "engineered"])
    parser.add_argument("--method", required=True, choices=list(ALL_METHODS))

    # ---- shared by every combination ----
    parser.add_argument("--input", required=True)
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--force-include", default="",
                         help="Comma-separated feature name(s) always added to --output "
                              "regardless of what the method picks (default: none). All "
                              "methods support this.")
    parser.add_argument("--output", default=None,
                         help="Where to save the selected feature list. If omitted, "
                              "defaults to top_features_<feature-space>_<method-suffix>.csv "
                              "-- e.g. top_features_engineered_giniperm.csv -- or, for "
                              "--method dendrogram/hybrid, "
                              "top_features_<feature-space>_<method-suffix>_<n-features>.csv "
                              "-- e.g. top_features_raw_dendro_15.csv -- so running more "
                              "than one --method, or the same method at a different "
                              "--n-features, back to back in the same directory always "
                              "produces distinct, self-describing files instead of "
                              "overwriting each other, ready to compare side by side.")

    parser.add_argument("--boruta-csv", default=None,
                         help="Required for --method dendrogram/hybrid/permutation. "
                              "Optional for --method gini_permutation: if given, restricts "
                              "its candidate pool to just the 'confirmed' columns directly "
                              "from --input; if omitted, gini_permutation candidate-prunes "
                              "whatever columns --input already has (e.g. a pre-subsetted "
                              "file).")
    parser.add_argument("--n-features", type=int, default=None,
                         help="dendrogram/hybrid: the number of clusters to cut to (each "
                              "script's own default applies if omitted: 15 for raw, 100 "
                              "for engineered). permutation/gini_permutation: only affects "
                              "the console preview, the full ranked pool is always saved.")
    parser.add_argument("--cutoff-mode", choices=["n_features", "r_cutoff"], default=None,
                         help="dendrogram/hybrid only: cut to exactly --n-features "
                              "clusters (default), or at a fixed |Pearson r| threshold "
                              "via --r-cutoff instead.")
    parser.add_argument("--r-cutoff", type=float, default=None,
                         help="--cutoff-mode r_cutoff only: the |Pearson r| threshold.")
    parser.add_argument("--corr-matrix-output", default=None,
                         help="dendrogram/hybrid only: where to save the correlation "
                              "matrix (each script's own default filename applies if "
                              "omitted).")
    parser.add_argument("--linkage", default=None,
                         help="dendrogram/hybrid only: scipy linkage method (default: "
                              "average, matching plot_correlation_map.py).")
    parser.add_argument("--seeds", default=None,
                         help="hybrid/permutation/gini_permutation: comma-separated random "
                              "seeds (default 42-46). "
                              "Ignored (and must match what it was computed with) if "
                              "--ranking-csv is given.")
    parser.add_argument("--validation-split-csv", default=None,
                        help="Hold out the validation compounds of this per_compound_predictions_*.csv "
                             "instead of a fresh random split (see boruta_check.py --help).")
    parser.add_argument("--ranking-csv", default=None,
                         help="hybrid/permutation only: a permutation_importance_check.py "
                              "--output csv, computed ahead of time against the SAME "
                              "--input/--boruta-csv/--seeds -- skips the slow permutation-"
                              "importance CV here entirely and just loads that ranking "
                              "instead, so --method hybrid/permutation each become a quick "
                              "run rather than redoing that computation from scratch. Run "
                              "permutation_importance_check.py once first if you want this; "
                              "omit to compute the ranking here as before.")

    args = parser.parse_args(argv)

    if args.feature_space == "raw" and args.method == "gini_permutation":
        parser.error(
            "--feature-space raw has no --method gini_permutation: the raw-only pool is "
            "already small enough that a Gini pre-prune has nothing left worth pruning -- "
            "see select_top_raw_features.py's own docstring. Use --method dendrogram, "
            "hybrid, or permutation instead.")

    if args.method in CLUSTERING_METHODS and not args.boruta_csv:
        parser.error(f"--method {args.method} requires --boruta-csv")
    if args.method == "gini_permutation":
        # These flags exist for the clustering methods' shared argparse surface but do
        # nothing for gini_permutation (select_top100_conditional.py has no such options)
        # -- fail loudly rather than silently ignoring a flag the user thought was doing
        # something.
        inapplicable = {
            "--cutoff-mode": args.cutoff_mode,
            "--r-cutoff": args.r_cutoff, "--corr-matrix-output": args.corr_matrix_output,
            "--linkage": args.linkage,
            "--ranking-csv": args.ranking_csv,
        }
        set_but_inapplicable = [name for name, val in inapplicable.items() if val is not None]
        # --min-class-size isn't in `inapplicable` above because it has a default (30)
        # rather than None, so it needs its own check: select_top100_conditional.py has no
        # --min-class-size flag at all -- it hardcodes the same value (MIN_CLASS_SIZE = 30)
        # as a module constant -- so only complain if the user actually asked for something
        # different, which this dispatcher would otherwise have no way to honor.
        if args.min_class_size != 30:
            set_but_inapplicable.append("--min-class-size")
        if set_but_inapplicable:
            parser.error(
                f"--method gini_permutation doesn't use {', '.join(set_but_inapplicable)} "
                f"(select_top100_conditional.py has no such option{'s' if len(set_but_inapplicable) > 1 else ''}"
                f", it hardcodes min-class-size=30) -- remove "
                f"{'them' if len(set_but_inapplicable) > 1 else 'it'} from the command.")
    if args.cutoff_mode == "r_cutoff" and args.r_cutoff is None:
        parser.error("--cutoff-mode r_cutoff requires --r-cutoff")
    if args.ranking_csv and args.method == "dendrogram":
        parser.error("--ranking-csv has no effect on --method dendrogram (pure "
                      "correlation clustering, no permutation-importance ranking "
                      "involved) -- remove it.")

    # ---- build the forwarded argv: only pass along what was actually set, so each
    # underlying script's own defaults (which differ raw vs. engineered, e.g. --n-features
    # 15 vs 100) still apply when the user didn't override them here ----
    # --min-class-size is NOT included here -- select_top100_conditional.py (gini_permutation)
    # has no such flag, so it's added below only for the other three scripts, which do.
    # --output IS always resolved and forwarded (never left to the underlying script's own
    # generic default), so running two different --method values back to back never
    # collides -- each gets its own self-describing filename to compare side by side.
    if args.output:
        output = args.output
    else:
        output = f"top_features_{args.feature_space}_{METHOD_SUFFIX[args.method]}"
        if args.method in N_FEATURES_IN_FILENAME:
            effective_n_features = (args.n_features if args.n_features is not None
                                     else DEFAULT_N_FEATURES[args.feature_space])
            output += f"_{effective_n_features}"
        output += ".csv"
    forwarded = ["--input", args.input, "--force-include", args.force_include,
                 "--output", output]
    if args.validation_split_csv:
        forwarded += ["--validation-split-csv", args.validation_split_csv]

    if args.method == "gini_permutation":
        if args.boruta_csv:
            forwarded += ["--boruta-csv", args.boruta_csv]
        if args.n_features is not None:
            forwarded += ["--n-features", str(args.n_features)]
        if args.seeds:
            forwarded += ["--seeds", args.seeds]
        print(f"[select_features] engineered/gini_permutation -> {output}", file=sys.stderr)
        return select_top100_conditional.main(forwarded)

    # dendrogram / hybrid / permutation, either feature space -- these three scripts DO
    # have --min-class-size (default 30), unlike gini_permutation above.
    forwarded += ["--min-class-size", str(args.min_class_size)]
    forwarded += ["--method", args.method, "--boruta-csv", args.boruta_csv]
    if args.n_features is not None:
        forwarded += ["--n-features", str(args.n_features)]
    if args.cutoff_mode is not None:
        forwarded += ["--cutoff-mode", args.cutoff_mode]
    if args.r_cutoff is not None:
        forwarded += ["--r-cutoff", str(args.r_cutoff)]
    if args.corr_matrix_output:
        forwarded += ["--corr-matrix-output", args.corr_matrix_output]
    if args.linkage:
        forwarded += ["--linkage", args.linkage]
    if args.seeds:
        forwarded += ["--seeds", args.seeds]
    if args.ranking_csv:
        forwarded += ["--ranking-csv", args.ranking_csv]

    if args.feature_space == "raw":
        print(f"[select_features] raw/{args.method} -> {output}", file=sys.stderr)
        return select_top_raw_features.main(forwarded)
    else:
        print(f"[select_features] engineered/{args.method} -> {output}", file=sys.stderr)
        return select_boruta_confirmed_features.main(forwarded)


if __name__ == "__main__":
    main()
