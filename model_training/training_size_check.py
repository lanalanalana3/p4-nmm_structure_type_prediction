"""
training_size_check.py

Tells apart the two reasons cross-validated accuracy can sit below held-out accuracy:
fewer training compounds (each CV fold model learns from 80% of the training set), or a
held-out set that happens to be easier than the training compounds.

Each model is refitted -- exactly as classifier_training_and_evaluation.py fits it
(class-balanced sample weights, median imputation from the compounds it is trained on) --
on stratified random subsets of the training compounds, for each --fractions value and
each of --n-seeds subsets. Every fit is scored on two sets:

  heldout    the held-out compounds from --validation-split-csv (the same 404 every time)
  remainder  the training compounds left out of that subset (none at fraction 1.0) --
             scored exactly the way a cross-validation fold is

Reading the result at fraction 0.8 (the CV training size):
  heldout ~= remainder, both below the fraction-1.0 held-out score
      -> the CV/held-out gap comes from training size; the held-out score stands
  heldout stays near the fraction-1.0 score while remainder is lower
      -> the held-out compounds are easier than the training compounds

Usage:
    python3 training_size_check.py --input ternary_plus_ml_matrix_raw_only.csv \\
        --validation-split-csv split.csv --load-top-features top_features_raw_dendro_15.csv \\
        --n-features 15 --output training_size_raw_dendro15.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from classifier_training_and_evaluation import (MIN_CLASS_SIZE, RANDOM_STATE, fit_model, get_models,
                                                load_and_filter, read_feature_list, validation_mask)


def score(model, X_fit, y_fit, X_eval, y_eval):
    med = X_fit.median().fillna(0.0)
    return accuracy_score(y_eval, model.predict(X_eval.fillna(med)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--validation-split-csv", required=True)
    p.add_argument("--load-top-features", required=True)
    p.add_argument("--n-features", type=int, default=None)
    p.add_argument("--min-class-size", type=int, default=MIN_CLASS_SIZE)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9, 1.0],
                   help="Shares of the training compounds to fit on (default: %(default)s).")
    p.add_argument("--n-seeds", type=int, default=5,
                   help="Random subsets per fraction below 1.0, seeds 42 upwards (default: %(default)s).")
    p.add_argument("--models", nargs="+", default=["TabPFN"],
                   choices=["RandomForest", "XGBoost", "TabPFN"])
    p.add_argument("--output", default="training_size_check.csv")
    args = p.parse_args()

    X, y, df = load_and_filter(args.input, args.min_class_size)
    y_enc = LabelEncoder().fit_transform(y)
    cols = read_feature_list(args.load_top_features, args.n_features)
    is_val = validation_mask(df, y_enc, args.validation_split_csv)
    X_train, y_train = X.loc[~is_val, cols], y_enc[~is_val]
    X_held, y_held = X.loc[is_val, cols], y_enc[is_val]
    print(f"{len(cols)} features; {len(X_train)} training and {len(X_held)} held-out compounds.")

    rows = []
    for frac in sorted(args.fractions):
        seeds = [RANDOM_STATE] if frac >= 1.0 else range(RANDOM_STATE, RANDOM_STATE + args.n_seeds)
        for seed in seeds:
            if frac >= 1.0:
                fit_idx, rest_idx = np.arange(len(X_train)), np.array([], dtype=int)
            else:
                fit_idx, rest_idx = train_test_split(np.arange(len(X_train)), train_size=frac,
                                                     stratify=y_train, random_state=seed)
            X_fit, y_fit = X_train.iloc[fit_idx], y_train[fit_idx]
            X_fit_imp = X_fit.fillna(X_fit.median().fillna(0.0))
            models = get_models(tabpfn="TabPFN" in args.models)
            for name in args.models:
                model = fit_model(name, models[name], X_fit_imp, y_fit)
                row = {"model": name, "fraction": frac, "seed": seed, "n_fit": len(fit_idx),
                       "heldout": score(model, X_fit, y_fit, X_held, y_held),
                       "remainder": (score(model, X_fit, y_fit, X_train.iloc[rest_idx], y_train[rest_idx])
                                     if len(rest_idx) else np.nan)}
                rows.append(row)
                print(f"  {name:<12s} fraction {frac:.2f} seed {seed}: held-out {row['heldout']:.3f}"
                      + (f", remainder {row['remainder']:.3f}" if len(rest_idx) else ""))

    res = pd.DataFrame(rows)
    res.to_csv(args.output, index=False)
    summary = res.groupby(["model", "fraction", "n_fit"]).agg(
        heldout_mean=("heldout", "mean"), heldout_sd=("heldout", "std"),
        remainder_mean=("remainder", "mean"), remainder_sd=("remainder", "std")).round(4)
    print("\nAccuracy by training-set size (mean and SD over subsets):")
    print(summary.to_string())
    print(f"\nSaved {args.output} (one row per model per subset)")


if __name__ == "__main__":
    main()
