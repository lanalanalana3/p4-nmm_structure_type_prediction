"""
check_seed_convergence.py

One-off diagnostics for the permutation-importance ranking behind --method hybrid/permutation/
gini_permutation: does it still change with more seeds (--check seeds, the default), or with
more shuffles per feature (--check shuffles)? --check grid saves the ranking at every
seed-count x shuffle-count combination, to train models on and see how much the settings
change the final model.

--check grid runs the 5-fold CV once per seed (42 .. 41+--max-seed) with --max-shuffles
shuffles per feature per fold, keeping every shuffle, then writes one ranking per
--seed-counts x --shuffle-counts combination to --rankings-dir, as
permutation_ranking_<N>seeds_<M>shuffles.csv in permutation_importance_check.py's format
(pass it to select_features.py's --ranking-csv). Each is built from the first N seeds and
first M shuffles, so it is exactly the ranking a run with those settings would give.

--check shuffles runs the 5-fold CV for --n-seeds seeds (42 upwards, default 1) with
--max-shuffles shuffles of each feature per fold (default 30), keeping every shuffle's score,
then rebuilds the ranking (mean rank over the seeds) from only the first N shuffles for each
--shuffle-counts value (default 1,3,5,10,15,30) -- the first N of a longer run are exactly the
shuffles an N-shuffle run would make -- and compares each with the full ranking, and shuffles
1-N with N+1-2N. --check seeds uses --shuffles per feature per fold (default: the pipeline's).

--check seeds: how much does the ranking (mean_rank of conditional permutation importance)
actually change as --seeds grows? Answers this WITHOUT
re-running the expensive per-seed CV once per seed count you want to compare -- the CV
(boruta_confirmed_selection.py's `_rank_confirmed_by_permutation_importance_single_seed`)
runs exactly once per seed, for --max-seed seeds 42, 43, ... (default 10: 42-51). Each
--seed-counts value (default 1,3,5,8,10) is then just a re-aggregation of the first N of
those already-computed per-seed results (`_aggregate_seed_importances`, the same
aggregation step rank_confirmed_by_permutation_importance itself uses), which is cheap
pandas ranking/averaging, not another CV run. Total cost: --max-seed CV runs, the same as
one ordinary permutation_importance_check.py run at that many seeds -- not
len(--seed-counts) of them.

For each seed count, reports:
  - Spearman rank correlation between that seed count's mean_rank and the full --max-seed
    run's mean_rank (1.0 = identical ordering, lower = still moving).
  - Top-K overlap: how many of the --top-k features by mean_rank at this seed count are
    also in the top-K at --max-seed seeds (--top-k, default 100 -- set this to whatever
    --n-features you actually plan to use, since that's the set that actually matters).

--check gini tests gini_permutation's Gini stage: it fits the Random Forest once per seed
(42 .. 41+--max-seed) on the Boruta-confirmed columns, compares the mean Gini importance from
the first N seeds with all of them and between the two halves, and reports how many of the
top --pool-size candidates agree. It also saves the pool gini_permutation would build (seeds
42-46) to --pool-output, for --check seeds/shuffles to test the ranking stage on.

Both checks also compare the rankings from the first and second half of the runs (seeds
42-46 vs 47-51, or shuffles 1-15 vs 16-30). The halves share no runs, so this is the
fairer test of whether a ranking from that many runs is reproducible.

Also saves every feature's mean_rank at every --seed-counts value (plus the full
--max-seed run) to --output, in case a summary number isn't enough and you want to look at
which particular features move.

Usage:
    python3 check_seed_convergence.py \\
        --input ternary_plus_ml_matrix_dedup.csv \\
        --boruta-csv boruta_results_all_columns.csv --all-columns --top-k 100

    python3 check_seed_convergence.py \\
        --input ternary_plus_ml_matrix_raw_only.csv \\
        --boruta-csv boruta_results_raw_only.csv --raw-only --top-k 15

    python3 check_seed_convergence.py --check shuffles \\
        --input ternary_plus_ml_matrix_raw_only.csv \\
        --boruta-csv boruta_results_raw_only.csv --raw-only --top-k 15
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from boruta_confirmed_selection import (
    PERMUTATION_REPEATS, RANDOM_STATE, STAGE2_CV_FOLDS, _aggregate_seed_importances,
    _rank_confirmed_by_permutation_importance_single_seed, load_confirmed, outer_split,
)
from conditional_permutation_importance import conditional_permutation_importance, neg_log_loss_scorer


def per_shuffle_importances(df, confirmed, max_shuffles, seed, validation_split_csv):
    """The ranking CV of _rank_confirmed_by_permutation_importance_single_seed (same split,
    folds, model and conditional permutation importance) at one seed, keeping every shuffle:
    returns an array (folds, features, shuffles) and the feature names."""
    y_enc = LabelEncoder().fit_transform(df["folder"].values)
    X_train, _, y_train, _ = outer_split(df, df[confirmed], y_enc, RANDOM_STATE, validation_split_csv)
    cols = [c for c in confirmed if not X_train[c].isna().all()]
    X_train = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X_train[cols]),
                           columns=cols, index=X_train.index)
    skf = StratifiedKFold(n_splits=STAGE2_CV_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for i, (fit_idx, hold_idx) in enumerate(skf.split(X_train, y_train)):
        model = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
        model.fit(X_train.iloc[fit_idx], y_train[fit_idx])
        res = conditional_permutation_importance(
            model, X_train.iloc[hold_idx], y_train[hold_idx], scoring=neg_log_loss_scorer,
            n_repeats=max_shuffles, corr_threshold=0.2, random_state=seed,
            also_compute_unconditional=False, n_jobs=-1, verbose=0, return_repeats=True,
        ).set_index("feature").reindex(cols)
        folds.append(np.vstack(res["repeat_importances"].to_numpy()))
        print(f"  fold {i + 1}/{STAGE2_CV_FOLDS} done ({len(cols)} features x {max_shuffles} shuffles)")
    return np.stack(folds), cols


def report(rankings, full_label, top_k, unit):
    """Spearman correlation and top-K overlap of each ranking (a Series of importance, higher =
    more important) with rankings[full_label]."""
    full = rankings[full_label]
    full_top = set(full.sort_values(ascending=False).head(top_k).index)
    print(f"\n{unit:>9}  {'spearman vs ' + full_label:>24}  {'top-' + str(top_k) + ' overlap':>16}")
    for label, imp in rankings.items():
        rho, _ = spearmanr(imp, full)
        overlap = len(set(imp.sort_values(ascending=False).head(top_k).index) & full_top)
        print(f"{label:>9}  {rho:>24.4f}  {overlap:>13}/{top_k}")


def report_split_half(first, second, top_k, what):
    """Agreement between two rankings built from separate halves of the runs (Series of
    importance, higher = more important). Unlike the comparisons with the full run, which
    contains them, the two halves share nothing, so this is the reproducibility of a
    ranking built from that many runs."""
    rho, _ = spearmanr(first, second)
    overlap = len(set(first.nlargest(top_k).index) & set(second.nlargest(top_k).index))
    print(f"\nSplit half ({what}): spearman {rho:.4f}, top-{top_k} overlap {overlap}/{top_k}")


def run_gini(args):
    """--check gini (see the module docstring)."""
    df, confirmed = load_confirmed(args.input, args.boruta_csv, args.min_class_size)
    y_enc = LabelEncoder().fit_transform(df["folder"].values)
    X_train, _, y_train, _ = outer_split(df, df[confirmed], y_enc, RANDOM_STATE, args.validation_split_csv)
    cols = [c for c in confirmed if not X_train[c].isna().all()]
    X_train = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X_train[cols]), columns=cols)
    seeds = list(range(RANDOM_STATE, RANDOM_STATE + args.max_seed))
    gini = {}
    for i, seed in enumerate(seeds, 1):
        model = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1).fit(X_train, y_train)
        gini[seed] = pd.Series(model.feature_importances_, index=cols)
        print(f"  Gini fit {i}/{len(seeds)} (seed {seed}) done")
    gini = pd.DataFrame(gini)
    k = args.pool_size
    in_pool = lambda s: set(s.nlargest(k).index)
    full = gini.mean(axis=1)
    print(f"\n{'seeds':>6}  {'spearman vs ' + str(len(seeds)) + '-seed':>22}  {'top-' + str(k) + ' pool overlap':>21}")
    means = {}
    for n in args.seed_counts:
        means[n] = gini[seeds[:n]].mean(axis=1)
        print(f"{n:>6}  {spearmanr(means[n], full)[0]:>22.4f}  {len(in_pool(means[n]) & in_pool(full)):>18}/{k}")
    half = len(seeds) // 2
    report_split_half(gini[seeds[:half]].mean(axis=1), gini[seeds[half:2 * half]].mean(axis=1), k,
                      f"seeds {seeds[0]}-{seeds[half - 1]} vs {seeds[half]}-{seeds[2 * half - 1]}")
    pd.DataFrame({f"gini_{n}seed": v for n, v in means.items()}).rename_axis("feature").reset_index().to_csv(
        args.output, index=False)
    pool_seeds = seeds[:5]
    pool = gini[pool_seeds].mean(axis=1).nlargest(k).index
    pd.DataFrame({"feature": pool, "boruta_verdict": "confirmed"}).to_csv(args.pool_output, index=False)
    print(f"\nSaved {args.output} (mean Gini importance at every --seed-counts value) and "
          f"{args.pool_output} (the top-{k} pool from seeds {pool_seeds[0]}-{pool_seeds[-1]}, as gini_permutation "
          f"builds it, in --boruta-csv format: pass it as --boruta-csv to --check seeds/shuffles to "
          f"test gini_permutation's own ranking stage).")


def run_grid(args):
    """--check grid (see the module docstring)."""
    if max(args.shuffle_counts) > args.max_shuffles or max(args.seed_counts) > args.max_seed:
        raise SystemExit("--seed-counts/--shuffle-counts can't exceed --max-seed/--max-shuffles.")
    df, confirmed = load_confirmed(args.input, args.boruta_csv, args.min_class_size)
    seeds = list(range(42, 42 + args.max_seed))
    reps = {}
    for i, seed in enumerate(seeds, 1):
        print(f"\nSeed {seed} ({i}/{len(seeds)}): {args.max_shuffles} shuffles per feature per fold")
        reps[seed], cols = per_shuffle_importances(df, confirmed, args.max_shuffles, seed,
                                                   args.validation_split_csv)
    os.makedirs(args.rankings_dir, exist_ok=True)
    full = None
    table = {}
    for m in sorted(args.shuffle_counts, reverse=True):
        per_seed = pd.DataFrame({s: r[:, :, :m].mean(axis=(0, 2)) for s, r in reps.items()}, index=cols)
        for n in sorted(args.seed_counts, reverse=True):
            stats = _aggregate_seed_importances(per_seed[seeds[:n]])
            stats.rename_axis("feature").reset_index().to_csv(
                os.path.join(args.rankings_dir, f"permutation_ranking_{n}seeds_{m}shuffles.csv"), index=False)
            if full is None:
                full = stats["mean_rank"]
            table[(n, m)] = spearmanr(stats["mean_rank"], full[stats.index])[0]
    grid = pd.Series(table).unstack().sort_index().sort_index(axis=1)
    grid.index.name, grid.columns.name = "seeds", "shuffles"
    print(f"\nSpearman correlation of each ranking with the {max(args.seed_counts)}-seed, "
          f"{max(args.shuffle_counts)}-shuffle one:\n{grid.round(4).to_string()}")
    print(f"\nSaved {grid.size} rankings to {args.rankings_dir}/")


def _parse_int_list(raw):
    try:
        values = tuple(sorted(set(int(s) for s in raw.split(","))))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be comma-separated integers, e.g. 1,3,5,8,10 (got {raw!r})")
    if not values:
        raise argparse.ArgumentTypeError("must list at least one value")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="Same ml_matrix csv you'd pass select_features.py/"
                              "permutation_importance_check.py.")
    parser.add_argument("--boruta-csv", required=True,
                         help="boruta_check.py's output csv -- only its 'confirmed' rows "
                              "become the pool ranked here.")
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--all-columns", action="store_true",
                         help="Cosmetic only, matching permutation_importance_check.py's "
                              "own flag -- labels console output as 'engineered'. Mutually "
                              "exclusive with --raw-only.")
    parser.add_argument("--raw-only", action="store_true",
                         help="Cosmetic only, matching permutation_importance_check.py's "
                              "own flag -- labels console output as 'raw'. Mutually "
                              "exclusive with --all-columns.")
    parser.add_argument("--max-seed", type=int, default=10,
                         help="Run the expensive per-seed CV once for each of --max-seed seeds, 42 upwards "
                              "(default: %(default)s) -- every --seed-counts value must be "
                              "<= this.")
    parser.add_argument("--seed-counts", type=_parse_int_list, default=(1, 3, 5, 8, 10),
                         help="Comma-separated seed counts to compare (default: "
                              "%(default)s) -- each is aggregated from the first N of the "
                              "already-computed seeds (i.e. seeds 42..41+N, as the default --seeds 42-46 for N=5), not "
                              "re-run from scratch.")
    parser.add_argument("--top-k", type=int, default=100,
                         help="Report top-K overlap between each seed count and the full "
                              "--max-seed run (default: %(default)s) -- set this to "
                              "whatever --n-features you actually plan to use.")
    parser.add_argument("--pool-size", type=int, default=200,
                         help="--check gini: candidate pool size (default: %(default)s, as gini_permutation).")
    parser.add_argument("--pool-output", default="gini_pool.csv",
                         help="--check gini: where to save the pool (default: %(default)s).")
    parser.add_argument("--rankings-dir", default="ranking_grid",
                         help="--check grid: folder for the rankings (default: %(default)s).")
    parser.add_argument("--check", choices=["seeds", "shuffles", "grid", "gini"], default="seeds",
                         help="What to vary: the number of seeds (default) or the number of "
                              "shuffles per feature per fold (one seed).")
    parser.add_argument("--shuffles", type=int, default=PERMUTATION_REPEATS,
                         help="--check seeds: shuffles per feature per fold in every seed's run "
                              "(default: %(default)s, the pipeline's setting).")
    parser.add_argument("--n-seeds", type=int, default=1,
                         help="--check shuffles: average the rankings over this many seeds, 42 "
                              "upwards, as the pipeline does (default: %(default)s).")
    parser.add_argument("--max-shuffles", type=int, default=30,
                         help="--check shuffles: shuffles per feature per fold in the full run "
                              "(default: %(default)s).")
    parser.add_argument("--shuffle-counts", type=_parse_int_list, default=(1, 3, 5, 10, 15, 30),
                         help="--check shuffles: shuffle counts to compare (default: %(default)s).")
    parser.add_argument("--validation-split-csv", default=None,
                         help="The same split file as permutation_importance_check.py's run.")
    parser.add_argument("--output", default="seed_convergence.csv",
                         help="Where to save every feature's mean_rank at each "
                              "--seed-counts value (default: %(default)s).")
    args = parser.parse_args(argv)

    if args.raw_only and args.all_columns:
        parser.error("--raw-only and --all-columns are mutually exclusive.")
    if args.check == "gini":
        run_gini(args)
        return
    if args.check == "grid":
        run_grid(args)
        return
    if args.check == "shuffles":
        if max(args.shuffle_counts) > args.max_shuffles:
            parser.error("--shuffle-counts can't exceed --max-shuffles.")
        df, confirmed = load_confirmed(args.input, args.boruta_csv, args.min_class_size)
        seeds = list(range(RANDOM_STATE, RANDOM_STATE + args.n_seeds))
        reps = {}
        for i, seed in enumerate(seeds, 1):
            print(f"\nSeed {seed} ({i}/{len(seeds)}): {args.max_shuffles} shuffles per feature per fold...")
            reps[seed], cols = per_shuffle_importances(df, confirmed, args.max_shuffles, seed,
                                                       args.validation_split_csv)

        def ranking(lo, hi):
            """Pipeline ranking (mean rank over the seeds) from shuffles lo+1..hi of every seed,
            as a Series where higher = more important."""
            per_seed = pd.DataFrame({s: r[:, :, lo:hi].mean(axis=(0, 2)) for s, r in reps.items()}, index=cols)
            return -_aggregate_seed_importances(per_seed)["mean_rank"]

        rankings = {f"{n}": ranking(0, n) for n in args.shuffle_counts}
        print(f"\nRankings averaged over {len(seeds)} seed(s) ({seeds[0]}-{seeds[-1]}):")
        report(rankings, f"{max(args.shuffle_counts)}", args.top_k, "shuffles")
        print("\nIndependent halves (shuffles 1-N vs N+1-2N, sharing no shuffles):")
        print(f"{'N':>5}  {'spearman':>9}  {'top-' + str(args.top_k) + ' overlap':>16}")
        for n in [n for n in args.shuffle_counts if 2 * n <= args.max_shuffles]:
            a, b = ranking(0, n), ranking(n, 2 * n)
            overlap = len(set(a.nlargest(args.top_k).index) & set(b.nlargest(args.top_k).index))
            print(f"{n:>5}  {spearmanr(a, b)[0]:>9.4f}  {overlap:>13}/{args.top_k}")
        output = args.output if args.output != "seed_convergence.csv" else "shuffle_convergence.csv"
        pd.DataFrame({f"mean_rank_{k}shuffles": -v for k, v in rankings.items()}).rename_axis(
            "feature").reset_index().to_csv(output, index=False)
        print(f"\nSaved {output} (each feature's mean rank at every --shuffle-counts value).")
        return

    too_big = [n for n in args.seed_counts if n > args.max_seed]
    if too_big:
        parser.error(f"--seed-counts can't exceed --max-seed ({args.max_seed}) -- "
                      f"{too_big} would need seeds this run never computes.")

    label = "raw" if args.raw_only else "engineered" if args.all_columns else "input"

    df, confirmed = load_confirmed(args.input, args.boruta_csv, args.min_class_size)

    seeds = list(range(42, 42 + args.max_seed))
    print(f"\nRunning the permutation-importance CV once per seed, seeds {seeds[0]}-{seeds[-1]} "
          f"({args.max_seed} run(s) total, not {len(args.seed_counts)}x) -- each "
          f"--seed-counts value below then just re-aggregates the first N of these, no "
          f"extra CV cost.")
    per_seed_importance = {}
    for seed in seeds:
        print(f"\nConditional permutation importance (seed {seed}, {seeds.index(seed) + 1}/{args.max_seed}): scoring "
              f"{len(confirmed)} confirmed {label} feature(s)...")
        per_seed_importance[seed] = _rank_confirmed_by_permutation_importance_single_seed(
            df, confirmed, label, seed, args.validation_split_csv, n_repeats=args.shuffles)
    importance_df = pd.DataFrame(per_seed_importance)  # columns = seeds, index = feature

    full_stats = _aggregate_seed_importances(importance_df)
    full_rank = full_stats["mean_rank"]
    full_top_k = set(full_rank.sort_values().head(args.top_k).index)

    comparison = pd.DataFrame({f"mean_rank_{args.max_seed}seed": full_rank})
    rows = []
    for n in args.seed_counts:
        stats_n = _aggregate_seed_importances(importance_df[seeds[:n]])
        rank_n = stats_n["mean_rank"]
        comparison[f"mean_rank_{n}seed"] = rank_n
        common = rank_n.index.intersection(full_rank.index)
        rho, _ = spearmanr(rank_n[common], full_rank[common])
        top_k_n = set(rank_n.sort_values().head(args.top_k).index)
        overlap = len(top_k_n & full_top_k)
        rows.append((n, rho, overlap))

    print(f"\n{'seeds':>6}  {'spearman vs ' + str(args.max_seed) + '-seed':>22}  "
          f"{'top-' + str(args.top_k) + ' overlap':>16}")
    for n, rho, overlap in rows:
        print(f"{n:>6}  {rho:>22.4f}  {overlap:>13}/{args.top_k}")
    half = args.max_seed // 2
    if half:
        halves = [-_aggregate_seed_importances(importance_df[s])["mean_rank"]
                  for s in (seeds[:half], seeds[half:2 * half])]
        report_split_half(*halves, args.top_k, f"seeds {seeds[0]}-{seeds[half - 1]} vs "
                                                f"{seeds[half]}-{seeds[2 * half - 1]}")

    comparison.rename_axis("feature").reset_index().to_csv(args.output, index=False)
    print(f"\nSaved {args.output} ({len(comparison)} feature(s), mean_rank at every "
          f"--seed-counts value plus the full {args.max_seed}-seed run) for a closer look "
          f"at which particular features move.")


if __name__ == "__main__":
    main()
