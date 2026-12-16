"""
select_top100_conditional.py

Standalone Stage-1 (Gini prune to 200) + Stage-2 (conditional permutation
importance, properly implemented) feature selector for the full pairwise-
engineered feature set: 100 features chosen from the full pairwise-engineered
matrix, restricted to the Boruta-confirmed columns.

classifier_training_and_evaluation.py's own select_top_features() only offers
plain (unconditional) permutation importance -- there is no --stage2-method
flag there. This script fills that gap by calling
conditional_permutation_importance.py directly and correctly (passing the
FULL held-out fold to the estimator, with `features=` used only to say
which columns to report on -- not subsetting X itself, which would silently
produce incorrect importance scores).

Mirrors classifier_training_and_evaluation.py's own preprocessing exactly (same
train_test_split, same drop-all-NaN-columns step, same median imputation,
same RANDOM_STATE=42) so the resulting feature list is usable with
--load-top-features against the SAME --input file.

--boruta-csv (optional) -- boruta_check.py --all-columns's output csv. When given, the
candidate pool is restricted to just its 'confirmed' columns directly from the full
--input matrix (reusing boruta_confirmed_selection.py's own load_confirmed()), so you
don't need to pre-build a Boruta-confirmed-only subset csv yourself first. When omitted,
every column already in --input (other than META_COLS below) is the candidate pool, as
before -- for a pre-subsetted --input, or any other candidate set you've already built.

--force-include (default: none) -- comma-separated feature name(s) always added to
--output regardless of what the Gini-prune + conditional-permutation-importance ranking
actually picks, as extra row(s) at the end with `rank` continuing on and every other
column left blank. For features you want guaranteed in the final feature set independent
of this statistical ranking -- empty by default, since every candidate column lives or dies
on this script's own ranking.

Usage:
    python3 select_top100_conditional.py \\
        --input ternary_plus_ml_matrix_dedup.csv \\
        --boruta-csv boruta_results_all_columns.csv \\
        --output top100_features.csv
"""
import argparse

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from conditional_permutation_importance import conditional_permutation_importance, neg_log_loss_scorer
from boruta_confirmed_selection import DEFAULT_SEEDS, _aggregate_seed_importances  # noqa: E402
from boruta_confirmed_selection import VALIDATION_SPLIT_HELP, apply_force_include, load_confirmed, outer_split

META_COLS = ["folder", "filename", "formula_sum", "n_elements", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E",
             "measurement_temperature_k", "measurement_pressure_kpa", "publication_year",
             "icsd_collection_code"]  # dedup_dataset.py's tie-break metadata, not descriptors --
             # n_elements is metadata as well, as in boruta_check.py (see its META_COLS).

MIN_CLASS_SIZE = 30
CANDIDATE_POOL_SIZE = 200
STAGE1_SEED_REPEATS = 5
STAGE2_CV_FOLDS = 5
PERMUTATION_REPEATS = 5  # shuffles per feature per fold (see check_seed_convergence.py)
TEST_SIZE = 1 / 3
RANDOM_STATE = 42


def _parse_force_include(raw):
    return [f.strip() for f in raw.split(",") if f.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--boruta-csv", default=None,
                         help="Optional -- boruta_check.py --all-columns's output csv. If "
                              "given, restricts the candidate pool to just its 'confirmed' "
                              "columns directly from --input. If omitted, every column "
                              "already in --input (other than META_COLS) is the candidate "
                              "pool, as before. See the module docstring.")
    parser.add_argument("--n-features", type=int, default=100,
                         help="Only affects the console preview printed at the end -- the "
                              "full ranked candidate pool is always saved to --output "
                              "regardless of this value, so you can pick any --n-features "
                              "later via classifier_training_and_evaluation.py's "
                              "--load-top-features/--n-features without re-running this "
                              "script.")
    parser.add_argument("--force-include", type=_parse_force_include, default=[],
                         help="Comma-separated feature name(s) always added to --output "
                              "regardless of the ranking (default: none). Pass an "
                              "empty string to disable. See the module docstring.")
    parser.add_argument("--output", default="top100_features.csv")
    parser.add_argument("--validation-split-csv", default=None, help=VALIDATION_SPLIT_HELP)
    parser.add_argument("--seeds", type=lambda s: tuple(int(x) for x in s.split(",") if x.strip()),
                         default=DEFAULT_SEEDS,
                         help="Comma-separated seeds for Stage 2 (default 42-46, as for --method "
                              "permutation/hybrid): each runs the 5-fold permutation-importance CV on "
                              "the same outer-training compounds; ranks are averaged across seeds.")
    args = parser.parse_args(argv)

    if args.boruta_csv:
        df, confirmed = load_confirmed(args.input, args.boruta_csv, MIN_CLASS_SIZE)
        X = df[confirmed]
    else:
        df = pd.read_csv(args.input)
        counts = df["folder"].value_counts()
        keep_classes = counts[counts >= MIN_CLASS_SIZE].index.tolist()
        print(f"Keeping {len(keep_classes)} structure types with >= {MIN_CLASS_SIZE} examples "
              f"({df['folder'].isin(keep_classes).sum()} / {len(df)} compounds).")
        df = df[df["folder"].isin(keep_classes)].reset_index(drop=True)
        # errors="ignore": META_COLS is a defensive "drop these if present" list (they're
        # tie-break metadata, not descriptors) -- without --boruta-csv, --input is assumed
        # to already be a Boruta-confirmed-only subset, which was never given the 4
        # measurement_*/publication_year/icsd_collection_code columns in the first place,
        # so they're legitimately absent here, not a sign the subset was built wrong.
        X = df.drop(columns=META_COLS, errors="ignore")
    y = df["folder"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train_enc, y_test_enc = outer_split(df, X, y_enc, RANDOM_STATE, args.validation_split_csv)

    all_nan_cols = X_train.columns[X_train.isna().all()]
    if len(all_nan_cols) > 0:
        print(f"Dropping {len(all_nan_cols)} descriptor columns 100% missing for this class subset.")
    usable_cols = [c for c in X.columns if c not in all_nan_cols]
    X_train = X_train[usable_cols]

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=usable_cols, index=X_train.index)
    print(f"{len(usable_cols)} usable descriptor columns, {len(X_train_imp)} outer-training compounds")

    # ---- Stage 1: Gini prune to CANDIDATE_POOL_SIZE ----
    gini_by_seed = []
    for seed_i in range(STAGE1_SEED_REPEATS):
        seed = RANDOM_STATE + seed_i
        m = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
        m.fit(X_train_imp, y_train_enc)
        gini_by_seed.append(pd.Series(m.feature_importances_, index=X_train_imp.columns))
    gini_importances = pd.concat(gini_by_seed, axis=1).mean(axis=1)
    pool = gini_importances.sort_values(ascending=False).head(CANDIDATE_POOL_SIZE).index.tolist()
    print(f"Stage 1 (Gini prune): {len(usable_cols)} usable columns -> top {len(pool)} candidates")

    # ---- Stage 2: cross-validated CONDITIONAL permutation importance ----
    print(f"Stage 2 (conditional permutation importance): scoring {len(pool)} candidates "
          f"x {PERMUTATION_REPEATS} repeats across {STAGE2_CV_FOLDS} stratified folds, for each "
          f"of {len(args.seeds)} seed(s) {args.seeds} (this is the slow part -- fits a conditioning "
          f"tree per feature, per fold)...")
    per_seed = {}
    for seed in args.seeds:
        skf = StratifiedKFold(n_splits=STAGE2_CV_FOLDS, shuffle=True, random_state=seed)
        fold_importances = []
        for fold_i, (fit_idx, hold_idx) in enumerate(skf.split(X_train_imp, y_train_enc)):
            X_fit, X_hold = X_train_imp.iloc[fit_idx], X_train_imp.iloc[hold_idx]
            y_fit, y_hold = y_train_enc[fit_idx], y_train_enc[hold_idx]
            pool_model = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
            pool_model.fit(X_fit[pool], y_fit)
            print(f"  [seed {seed}] fold {fold_i + 1}/{STAGE2_CV_FOLDS}: model fit, scoring "
                  f"{len(hold_idx)} held-out compounds against {len(pool)} candidates now...")
            # IMPORTANT: pass the full held-out fold (all pool columns) -- `features=` just
            # says which ones to report on. Subsetting X_hold to a smaller list before calling
            # gives incorrect importance scores.
            cpi_result = conditional_permutation_importance(
                pool_model, X_hold[pool], y_hold, scoring=neg_log_loss_scorer, n_repeats=PERMUTATION_REPEATS,
                corr_threshold=0.2, random_state=seed,
                also_compute_unconditional=False, n_jobs=-1, verbose=0,
            ).set_index("feature").reindex(pool)
            fold_importances.append(cpi_result["importance_mean"])
        per_seed[seed] = pd.concat(fold_importances, axis=1).mean(axis=1)
        print(f"  [seed {seed}] done")

    stats = _aggregate_seed_importances(pd.DataFrame(per_seed))
    stats = stats.sort_values(["mean_rank", "mean_importance"], ascending=[True, False])
    ranked = stats["mean_importance"]

    # Saves the FULL ranked candidate pool (all of Stage 1's top-CANDIDATE_POOL_SIZE, not
    # just --n-features of them), so you can try a different --n-features later in
    # classifier_training_and_evaluation.py's --load-top-features (which already truncates
    # to whatever --n-features you pass there) without ever re-running this slow script
    # again. --n-features here only controls how many rows the console preview below shows.
    out = pd.DataFrame({"rank": range(1, len(stats) + 1), "feature": stats.index,
                        "mean_rank": stats["mean_rank"].values,
                        "mean_permutation_importance": stats["mean_importance"].values,
                        "n_seeds": stats["n_seeds"].values})
    out = apply_force_include(out, df, args.force_include)
    out.to_csv(args.output, index=False)
    print(f"\nSaved {args.output} ({len(out)} ranked candidates -- pass a smaller or larger "
          f"--n-features to classifier_training_and_evaluation.py's --load-top-features to "
          f"try a different feature-set size without re-running this script)")
    print(ranked.head(args.n_features).to_string())


if __name__ == "__main__":
    main()
