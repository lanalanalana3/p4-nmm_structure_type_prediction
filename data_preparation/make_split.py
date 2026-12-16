"""
Writes the training/held-out split as a file, for --validation-split-csv in every later script
(boruta_check.py, permutation_importance_check.py, select_features.py,
classifier_training_and_evaluation.py, ood_detection_test.py, shap_analysis.py, ...).

The split is the one classifier_training_and_evaluation.py makes by default: structure types
with at least --min-class-size compounds, a stratified third held out (random_state 42, or --seed).
Passing the file everywhere keeps the held-out compounds out of every feature-selection step
-- including the ones that refit on several seeds -- and fixes the P4/nmm compounds a larger
model (e.g. one with reference classes added) is tested on: give that model's scripts this
same file, and each class not in it gets its own stratified third held out.

Usage:
    python3 make_split.py --input ternary_plus_ml_matrix_dedup.csv --output split.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model_training"))
from classifier_training_and_evaluation import RANDOM_STATE, TEST_SIZE  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="The descriptor matrix (e.g. ternary_plus_ml_matrix_dedup.csv)")
    p.add_argument("--min-class-size", type=int, default=30)
    p.add_argument("--seed", type=int, default=RANDOM_STATE,
                   help="random_state for the held-out draw (default: %(default)s). A different seed "
                        "gives a different held-out third, e.g. to check how much the held-out "
                        "accuracy depends on which compounds were held out.")
    p.add_argument("--output", default="split.csv")
    args = p.parse_args()

    df = pd.read_csv(args.input, usecols=["folder", "filename", "formula_sum"])
    counts = df["folder"].value_counts()
    df = df[df["folder"].isin(counts[counts >= args.min_class_size].index)].reset_index(drop=True)
    y = LabelEncoder().fit_transform(df["folder"])
    _, held = train_test_split(np.arange(len(df)), test_size=TEST_SIZE, stratify=y, random_state=args.seed)
    df["split"] = "training"
    df.loc[held, "split"] = "validation"
    df.to_csv(args.output, index=False)
    print(f"{df['folder'].nunique()} structure types, {len(df)} compounds: "
          f"{(df['split'] == 'training').sum()} training, {(df['split'] == 'validation').sum()} held out")
    print(pd.crosstab(df["folder"], df["split"]).to_string())
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
