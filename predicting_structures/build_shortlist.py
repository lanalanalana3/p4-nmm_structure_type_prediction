"""
Applies the validated confidence gate on top of combined_rejected, then cross-references
against the training compositions to flag genuinely-new candidates (the logic used for the
2- and 3-element shortlists), from a single model's ood_detection_external_*.csv.

Usage:
    python3 build_shortlist.py --external ood_detection_external_candidate4elem_knn15_entropy2_seed42.csv --roles candidate_4element_roles.csv --cif-scan cif_scan.csv --output candidate4elem_knn15_entropy2_shortlist.csv

    # Change the confidence gate (default 0.90, matching the validated config):
    python3 build_shortlist.py --external ... --roles ... --cif-scan ... --output ... --gate 0.90
"""
import argparse
import sys

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--external", required=True, help="ood_detection_external_*.csv from ood_detection_test.py")
    parser.add_argument("--roles", required=True, help="The matching candidate_Nelement_roles.csv (same row order/count)")
    parser.add_argument("--cif-scan", required=True, help="The original cif_scan.csv, to check which candidates are already real training compositions")
    parser.add_argument("--output", default="shortlist.csv")
    parser.add_argument("--gate", type=float, default=0.90, help="Confidence gate. Default: 0.90 (the validated config)")
    args = parser.parse_args()

    print("Loading files...")
    ext = pd.read_csv(args.external)
    roles = pd.read_csv(args.roles)
    cif_scan = pd.read_csv(args.cif_scan)

    if len(ext) != len(roles):
        sys.exit(f"Row count mismatch: --external has {len(ext)} rows, --roles has {len(roles)} rows. "
                  f"These must be the exact same candidate set, in the same order (i.e. --external must "
                  f"have been produced by scoring the ml_matrix built from THIS --roles file).")

    if "combined_rejected" not in ext.columns or "plain_argmax_confidence" not in ext.columns:
        sys.exit("--external is missing 'combined_rejected' or 'plain_argmax_confidence' -- "
                  "is this really an ood_detection_external_*.csv file?")

    final_novel = ext["combined_rejected"] & (ext["plain_argmax_confidence"] <= args.gate)
    # A reject-class prediction (ood_detection_test.py --reject-classes) is never gated back in --
    # a confident "ThCr2Si2" call means "not a P4/nmm type", not "confidently P4/nmm".
    if "reject_class_predicted" in ext.columns:
        n_reject = int(ext["reject_class_predicted"].sum())
        final_novel = final_novel | ext["reject_class_predicted"].astype(bool)
        print(f"{n_reject} candidate(s) predicted a --reject-classes type -- always counted as novel.")
    final_not_novel = ~final_novel

    print(f"Of {len(ext)} candidates:")
    print(f"  Flagged NOVEL (final, gated at {args.gate}): {final_novel.sum()}")
    print(f"  Flagged NOT NOVEL: {final_not_novel.sum()}")

    shortlist = roles.loc[final_not_novel, ["elements"]].copy()
    shortlist["predicted_structure_type"] = ext.loc[final_not_novel, "plain_argmax_label"].values
    shortlist["confidence"] = ext.loc[final_not_novel, "plain_argmax_confidence"].values
    shortlist = shortlist.sort_values("confidence", ascending=False)

    print(f"\nPredicted class distribution among not-novel:")
    print(shortlist["predicted_structure_type"].value_counts().to_string())

    # cross-reference against real training compositions of the SAME element count
    n_elements = roles["n_elements"].iloc[0]
    real_subset = cif_scan[cif_scan["n_elements"] == n_elements]
    real_compositions = set(frozenset(e.split("|")) for e in real_subset["elements"])
    shortlist["already_in_training_data"] = shortlist["elements"].apply(
        lambda e: frozenset(e.split("|")) in real_compositions
    )

    n_new = (~shortlist["already_in_training_data"]).sum()
    print(f"\nOf {len(shortlist)} not-novel candidates: "
          f"{shortlist['already_in_training_data'].sum()} already in training data, "
          f"{n_new} genuinely new")

    shortlist.to_csv(args.output, index=False)
    print(f"\nSaved {len(shortlist)} rows to {args.output}")


if __name__ == "__main__":
    main()
