"""
Builds the candidate shortlist from combine_model_verdicts.py's output: a candidate is kept only
if every model accepted it as P4/nmm (combined_rejected is False). Its predicted structure type is
the --primary model's label; models_agree says whether every model predicted that same type.

Each kept candidate is also checked against the known compounds (--known-matrix, e.g.
ternary_plus_ml_matrix_dedup.csv): composition_in_training if a known compound has the same
composition (element fractions, so the nominal formula of a candidate matches e.g. Cu2Sb), and
elements_in_training if a known compound has the same set of elements in any ratio.
already_in_training_data (composition_in_training is set) is what check_candidates_against_mp.py
--new-only skips.

Several combined files (e.g. one per chunk of a large candidate set) can be passed together.

Usage:
    python3 build_two_model_shortlist.py --repo $REPO \\
        --combined combined_external_candidates3_rf_tabpfn.csv \\
        --known-matrix ternary_plus_ml_matrix_dedup.csv --primary RF \\
        --output shortlist_3element.csv

Rows are sorted with agreeing, new compositions first, then by the lower of the models'
confidences.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="Pipeline repo root (imports composition_key from data_preparation/)")
    parser.add_argument("--combined", nargs="+", required=True, help="combined_external_*.csv file(s) from combine_model_verdicts.py")
    parser.add_argument("--known-matrix", required=True, help="Known compounds' matrix with folder, formula_sum and elements columns")
    parser.add_argument("--primary", default="RF", help="The --labels name whose prediction gives the structure type (default RF)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.repo) / "data_preparation"))
    from merge_reference_classes import composition_key

    df = pd.concat([pd.read_csv(p) for p in args.combined], ignore_index=True)
    labels = [c[:-len("_label")] for c in df.columns if c.endswith("_label")]
    if args.primary not in labels:
        sys.exit(f"--primary {args.primary!r} isn't one of the models in --combined ({', '.join(labels)}).")
    if "filename" in df.columns and df["filename"].notna().all() and df["filename"].duplicated().any():
        sys.exit("The same candidate appears in more than one --combined file -- pass each chunk once.")

    kept = df[~df["combined_rejected"].astype(bool)].copy()
    kept["predicted_structure_type"] = kept[f"{args.primary}_label"]
    kept["models_agree"] = (kept[[f"{l}_label" for l in labels]].nunique(axis=1) == 1).astype(bool)
    kept["min_confidence"] = kept[[f"{l}_confidence" for l in labels]].min(axis=1)

    known = pd.read_csv(args.known_matrix, usecols=["folder", "formula_sum", "elements"])
    comp_to_type = {}
    for key, folder in zip(known["formula_sum"].map(composition_key), known["folder"]):
        if key:
            comp_to_type.setdefault(key, set()).add(folder)
    known_element_sets = set(known["elements"].dropna().map(lambda e: frozenset(e.split("|"))))
    kept_keys = kept["formula_sum"].map(composition_key)
    kept["composition_in_training"] = kept_keys.map(lambda k: ";".join(sorted(comp_to_type.get(k, []))))
    kept["elements_in_training"] = kept["elements"].map(lambda e: frozenset(str(e).split("|")) in known_element_sets).astype(bool)

    kept["already_in_training_data"] = kept["composition_in_training"] != ""  # read by check_candidates_against_mp.py --new-only
    kept["_new"] = ~kept["already_in_training_data"]
    kept = kept.sort_values(["models_agree", "_new", "min_confidence"], ascending=[False, False, False]).drop(columns="_new")
    front = ["filename", "formula_sum", "elements", "predicted_structure_type", "models_agree", "min_confidence",
             "already_in_training_data", "composition_in_training", "elements_in_training"]
    front = [c for c in front if c in kept.columns]
    kept = kept[front + [c for c in kept.columns if c not in front and c not in ("combined_rejected", "n_runs_rejecting")]]
    kept.to_csv(args.output, index=False)

    new = ~kept["already_in_training_data"]
    print(f"{len(df)} candidates scored; {len(kept)} accepted as P4/nmm by every model ({', '.join(labels)}).")
    print(f"  models agree on the structure type: {int(kept['models_agree'].sum())}; disagree: {int((~kept['models_agree']).sum())}")
    print(f"  composition already a known compound: {int((~new).sum())}; new compositions: {int(new.sum())}")
    print(f"  new compositions whose element set is known (other ratio): {int((new & kept['elements_in_training']).sum())}")
    print("\nNew compositions by predicted structure type (models agreeing):")
    print(kept.loc[new & kept["models_agree"], "predicted_structure_type"].value_counts().to_string())
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
