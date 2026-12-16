"""
rank_confirmed_features.py

Ranks an already-selected feature list -- most usefully a Boruta-confirmed list like
boruta_confirmed_engineered_features.csv -- by classifier_training_and_evaluation.py's own
stage-2 cross-validated permutation importance, restricted so the "candidate pool" for that
ranking IS the feature list (nothing gets pruned out first). Saves a rank,feature,... csv in
the same shape as classifier_training_and_evaluation.py's own feature_importance_ranking.csv.

Why this exists: --load-top-features (in classifier_training_and_evaluation.py) is a shortcut
specifically so you don't pay for the full multi-fold permutation-importance computation every
time you rerun -- it just fits/evaluates models on whatever feature list you hand it, AS-IS,
unranked. That's fine for training, but a Boruta-confirmed list has no fine-grained order to
begin with -- boruta_check.py's own boruta_ranking column just bands features into
confirmed/tentative/rejected, not a within-"confirmed" order. So if a Boruta-confirmed run
turns out to be the best-performing one and you want to know which of its ~500+ features are
actually doing the work (for a results table or figure), this fills that gap -- using the SAME
methodology (Gini-prune-then-cross-validated-permutation-importance), SAME RandomForest
hyperparameters, and SAME train/test split (RANDOM_STATE=42) as every other ranking in this
pipeline, so the numbers this produces are directly comparable to a
feature_importance_ranking*.csv from any other run, not a different, one-off metric.

The output is itself a valid --load-top-features input, so you can also use it to take a
smaller top-N slice of the best set later, e.g.:
    python3 classifier_training_and_evaluation.py --load-top-features
        feature_importance_ranking_boruta_confirmed_engineered_features.csv --n-features 50 ...

Usage:
    python3 rank_confirmed_features.py --input ternary_plus_ml_matrix_dedup.csv \\
        --features-csv boruta_confirmed_engineered_features.csv

Runs noticeably slower than a --load-top-features training run: it's doing the full
cross-validated permutation importance computation classifier_training_and_evaluation.py
normally skips in that mode, across the whole feature list rather than the usual 200-feature
candidate pool (5-fold CV x 5 shuffles x every one of the features, by default). There's no
shortcut here -- this cost is what a real cross-validated per-feature ranking actually requires.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier_training_and_evaluation import (  # noqa: E402
    load_and_filter, involves_role_c, select_top_features,
    RANDOM_STATE, TEST_SIZE, MIN_CLASS_SIZE, STAGE2_CV_FOLDS,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="Same descriptor matrix csv the feature list was selected/confirmed "
                              "on (e.g. ternary_plus_ml_matrix_dedup.csv for engineered, "
                              "ternary_plus_ml_matrix_raw_only.csv for raw).")
    parser.add_argument("--features-csv", required=True,
                         help="The feature list to rank -- only its 'feature' column is used, "
                              "every row (no head/truncation): this ranks the WHOLE list, it "
                              "doesn't select a smaller one.")
    parser.add_argument("--min-class-size", type=int, default=MIN_CLASS_SIZE)
    parser.add_argument("--min-coverage", type=float, default=0.5,
                         help="Same role_C-exempt coverage filter as "
                              "classifier_training_and_evaluation.py -- use the SAME value here "
                              "as whatever produced --features-csv, or a column it expects could "
                              "get dropped before ranking. Pass 0 to disable.")
    parser.add_argument("--cv-folds", type=int, default=STAGE2_CV_FOLDS)
    parser.add_argument("--stage2-method", choices=["permutation", "conditional"], default="permutation")
    parser.add_argument("--output", default=None,
                         help="Output csv path (default: derived from --features-csv, e.g. "
                              "boruta_confirmed_engineered_features.csv -> "
                              "feature_importance_ranking_boruta_confirmed_engineered_features.csv)")
    args = parser.parse_args()

    output = args.output or f"feature_importance_ranking_{Path(args.features_csv).stem}.csv"

    X, y, df = load_and_filter(args.input, args.min_class_size)

    features_df = pd.read_csv(args.features_csv)
    requested = features_df["feature"].tolist()
    missing_upfront = [f for f in requested if f not in X.columns]
    if missing_upfront:
        print(f"[warning] {len(missing_upfront)} feature(s) in {args.features_csv} aren't "
              f"columns in {args.input} at all (e.g. {missing_upfront[:5]}) -- dropping them "
              f"before ranking the rest. Double check --input matches the run that produced "
              f"--features-csv.")
        requested = [f for f in requested if f not in missing_upfront]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    if args.min_coverage > 0:
        coverage = X.notna().mean()
        role_c_exempt = {c for c in X.columns if involves_role_c(c)}
        low_coverage_cols = [c for c in X.columns
                              if coverage[c] < args.min_coverage and c not in role_c_exempt]
        if low_coverage_cols:
            dropped_requested = [f for f in requested if f in low_coverage_cols]
            if dropped_requested:
                print(f"[coverage filter] {len(dropped_requested)} requested feature(s) fall "
                      f"below --min-coverage={args.min_coverage:.0%} and aren't role_C-exempt "
                      f"-- dropping them too (e.g. {dropped_requested[:5]}). Use the same "
                      f"--min-coverage as whatever produced --features-csv to avoid this.")
            X = X.drop(columns=low_coverage_cols)
            requested = [f for f in requested if f not in low_coverage_cols]

    X_train, X_test, y_train_enc, y_test_enc = train_test_split(
        X, y_enc, test_size=TEST_SIZE, stratify=y_enc, random_state=RANDOM_STATE
    )
    all_nan_cols = X_train.columns[X_train.isna().all()]
    usable_cols = [c for c in X.columns if c not in all_nan_cols]
    dropped_all_nan = [f for f in requested if f not in usable_cols]
    if dropped_all_nan:
        print(f"[warning] {len(dropped_all_nan)} requested feature(s) are 100% missing in this "
              f"training split (e.g. {dropped_all_nan[:5]}) -- dropping before ranking.")
    requested = [f for f in requested if f in usable_cols]
    if not requested:
        raise SystemExit("No requested features survived filtering -- nothing to rank.")

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train[usable_cols]),
                                columns=usable_cols, index=X_train.index)

    print(f"Ranking {len(requested)} features from {args.features_csv} by "
          f"{args.cv_folds}-fold cross-validated {args.stage2_method} importance (candidate "
          f"pool = the whole feature list -- nothing gets pruned out first)...")

    _top_cols, importances, importances_std, _gini = select_top_features(
        X_train_imp[requested], y_train_enc,
        n_features=len(requested), candidate_pool_size=len(requested),
        cv_folds=args.cv_folds, stage2_method=args.stage2_method,
    )

    ranking_df = pd.DataFrame({
        "feature": importances.index,
        "permutation_importance_mean": importances.values,
        "permutation_importance_std": importances_std.values,
    }).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)
    ranking_df.insert(0, "rank", range(1, len(ranking_df) + 1))
    ranking_df.to_csv(output, index=False)
    print(f"\nSaved {output} ({len(ranking_df)} features, ranked by cross-validated "
          f"permutation importance, highest first -- also a valid --load-top-features input "
          f"if you want a smaller top-N slice of this set later)")
    print(ranking_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
