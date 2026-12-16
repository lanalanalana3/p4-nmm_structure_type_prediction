"""
Appends one or more extra "reference" structure-type classes (e.g. ThCr2Si2) to an existing
deduplicated descriptor matrix without changing any of its existing rows.

A reference class is trained into the classifier only to give it the nearest non-P4/nmm
neighbour to separate from -- ood_detection_test.py --reject-classes then treats a prediction
of that class as "not one of the target structure types". Build the reference matrix from its
own CIF folder with the usual stage-1 scripts (scan.py -> assign_roles.py -> build_final_csv.py
-> dedup_dataset.py, same options as the original run), then run this. Building it
separately matters because dedup_dataset.py keeps one row per formula ACROSS classes, so
putting the new CIFs in with the original ones could replace an existing CaBe2Ge2 compound
with a ThCr2Si2 polymorph of the same formula.

Reference rows are dropped (and logged to --manifest with the reason) when:
  - composition_in_base: its composition already exists anywhere in --base (polymorphs of
    a compound you already have -- keeping both would put the same composition under two
    labels). How many, and which --base class each matches, is printed; the manifest lists
    the matching --base formula and filename;
  - composition_in_<file>: its composition appears in an --exclude-compositions-from file
    (optional). ood_detection_test.py --reject-classes already sets aside any external compound
    whose composition is in the reference class, whenever the external set was made -- this
    flag is for when an evaluation set already exists and you'd rather keep it at full size
    (e.g. to compare against earlier runs on exactly the same compounds), dropping the
    overlapping compound from training instead;
  - filename_in_base: its filename is already used in --base (--validation-split-csv matches
    compounds by filename, so a collision could pull a reference compound into the held-out
    P4/nmm calibration set).
Compositions are compared as element fractions, so "Ce1 Pd2 Si2" and "Ce2 Pd4 Si4" match.

--max-per-class N keeps at most N compounds of each reference class (after the drops above)
so it can't dominate training -- the class counts in --base are printed alongside for
comparison. By default (--subsample diverse) the compounds are clustered into N groups by their
raw per-site element properties (every {property}_A/_C/_E column, standardised within the
class; k-means with --seed) and the compound nearest each cluster centre is kept, so the N span
the class's chemistry; the manifest names, for every compound left out, the kept compound that
represents its cluster. --subsample random draws N at random instead.

Usage:
    python3 merge_reference_classes.py \\
        --base ternary_plus_ml_matrix_dedup.csv \\
        --reference thcr2si2_ml_matrix_dedup.csv \\
        --classes ThCr2Si2 \\
        --exclude-compositions-from mp_other_spacegroups_ml_matrix.csv \\
        --max-per-class 300 --seed 42
    # -> ternary_plus_ml_matrix_dedup_plus_ThCr2Si2.csv
    #    ternary_plus_ml_matrix_dedup_plus_ThCr2Si2_dropped.csv (manifest)
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd


def composition_key(raw):
    """Element fractions (sorted by element, 4 d.p.) -- stoichiometry-scale independent, so a
    formula written per formula unit and one written per unit cell compare equal."""
    if not isinstance(raw, str):
        return None
    counts = {}
    for tok in raw.replace("'", "").split():
        m = re.match(r"([A-Z][a-z]?)([\d.]*)$", tok)
        if not m:
            continue
        counts[m.group(1)] = counts.get(m.group(1), 0.0) + float(m.group(2) or "1")
    total = sum(counts.values())
    if not counts or total <= 0:
        return None
    return " ".join(f"{el}{counts[el] / total:.4f}" for el in sorted(counts))


def diverse_subsample(group, n, seed):
    """Indices of n compounds of `group` spanning its chemistry -- k-means (k = n) on the raw
    per-site property columns, standardised within the group, keeping the compound nearest
    each cluster centre -- and, for every other compound, the filename of the kept compound
    in its cluster."""
    from sklearn.cluster import KMeans
    cols = [c for c in group.columns if re.match(r".+_[ACE]$", c) and pd.api.types.is_numeric_dtype(group[c])]
    X = group[cols].astype(float)
    X = X.loc[:, X.notna().any()]
    X = X.fillna(X.median())
    sd = X.std(ddof=0).replace(0, 1)
    Z = ((X - X.mean()) / sd).to_numpy()
    km = KMeans(n_clusters=n, n_init=10, random_state=seed).fit(Z)
    dist = np.linalg.norm(Z - km.cluster_centers_[km.labels_], axis=1)
    keep, rep_of = [], {}
    for k in range(n):
        members = np.flatnonzero(km.labels_ == k)
        centre = members[np.argmin(dist[members])]
        keep.append(group.index[centre])
        for m in members:
            if m != centre:
                rep_of[group.index[m]] = group["filename"].iloc[centre]
    return pd.Index(sorted(keep)), pd.Series(rep_of, dtype=object)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True,
                         help="The existing deduplicated matrix (e.g. ternary_plus_ml_matrix_dedup.csv). "
                              "Its rows are written out unchanged, in the same order.")
    parser.add_argument("--reference", required=True,
                         help="The reference class(es)' own deduplicated matrix, built with the same "
                              "stage-1 options as --base.")
    parser.add_argument("--classes", default=None,
                         help="Comma-separated folder labels to take from --reference (default: every "
                              "label in it). Check scan.py's per-class printout for the exact tag string.")
    parser.add_argument("--exclude-compositions-from", nargs="*", default=[],
                         help="Optional CSV(s) with a formula_sum column (evaluation sets you already "
                              "have). Reference rows sharing a composition with any of them are "
                              "dropped, so those sets keep their full size.")
    parser.add_argument("--max-per-class", type=int, default=None,
                         help="Keep at most this many rows of each reference class (see --subsample).")
    parser.add_argument("--subsample", choices=["diverse", "random"], default="diverse",
                         help="How --max-per-class picks: one compound per k-means cluster of the raw "
                              "per-site properties (default), or at random.")
    parser.add_argument("--seed", type=int, default=42, help="For --max-per-class subsampling.")
    parser.add_argument("--output", default=None,
                         help="Default: <base stem>_plus_<classes>.csv")
    parser.add_argument("--manifest", default=None,
                         help="Every dropped reference row and why. Default: <output stem>_dropped.csv")
    args = parser.parse_args()

    # round_trip parsing keeps every float exactly as written, so --base's rows come out unchanged.
    base = pd.read_csv(args.base, float_precision="round_trip")
    ref = pd.read_csv(args.reference, float_precision="round_trip")

    missing_in_ref = [c for c in base.columns if c not in ref.columns]
    extra_in_ref = [c for c in ref.columns if c not in base.columns]
    if missing_in_ref or extra_in_ref:
        sys.exit(f"--reference's columns don't match --base's.\n"
                 f"  In --base but not --reference: {missing_in_ref}\n"
                 f"  In --reference but not --base: {extra_in_ref}\n"
                 f"Build --reference with the same build_final_csv.py options (e.g. "
                 f"--exclude-properties) and run it through dedup_dataset.py, as for --base.")
    ref = ref[base.columns]

    ref_labels = ref["folder"].value_counts()
    if args.classes:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        absent = [c for c in classes if c not in ref_labels.index]
        if absent:
            sys.exit(f"--classes {absent} not found in --reference. Its labels: {ref_labels.to_dict()}")
        other = ref_labels.drop(classes, errors="ignore")
        if len(other):
            print(f"[note] Ignoring {other.sum()} --reference row(s) with other labels: {other.to_dict()}")
        ref = ref[ref["folder"].isin(classes)].reset_index(drop=True)
    else:
        classes = ref_labels.index.tolist()

    clashing = sorted(set(classes) & set(base["folder"]))
    if clashing:
        sys.exit(f"Label(s) {clashing} already exist in --base -- merging would add rows to an "
                 f"existing class rather than create a separate reference class.")

    output = args.output or f"{os.path.splitext(os.path.basename(args.base))[0]}_plus_{'_'.join(classes)}.csv"
    if os.path.abspath(output) in {os.path.abspath(args.base), os.path.abspath(args.reference)}:
        sys.exit(f"--output {output} would overwrite one of the input files -- pick another name.")
    manifest = args.manifest or f"{os.path.splitext(output)[0]}_dropped.csv"

    print(f"--base: {len(base)} rows, {base['folder'].nunique()} labels")
    print(f"--reference: {len(ref)} row(s) with label(s) {classes}\n")

    ref["_key"] = ref["formula_sum"].apply(composition_key)
    ref["_drop_reason"] = ""

    def mark(mask, reason):
        newly = mask & (ref["_drop_reason"] == "")
        ref.loc[newly, "_drop_reason"] = reason
        print(f"  {reason}: {int(newly.sum())}")

    # Which --base class(es)/formula(s)/file(s) each reference composition matches -- these are
    # compositions reported in BOTH structure types (polymorphs), worth knowing in their own right.
    base_by_key = base.assign(_key=base["formula_sum"].apply(composition_key)).dropna(subset=["_key"])
    match_info = base_by_key.groupby("_key").agg(
        matched_base_folder=("folder", lambda s: "|".join(sorted(set(s)))),
        matched_base_formula=("formula_sum", lambda s: "|".join(sorted(set(s)))),
        matched_base_filename=("filename", lambda s: "|".join(sorted(set(s)))))
    ref = ref.join(match_info, on="_key")
    in_base = ref["matched_base_folder"].notna()

    n_ref_keys = ref["_key"].nunique()
    n_shared_keys = ref.loc[in_base, "_key"].nunique()
    print(f"{n_shared_keys} of {n_ref_keys} {'/'.join(classes)} composition(s) "
          f"({n_shared_keys / max(n_ref_keys, 1):.1%}) are already in --base, by --base class:")
    per_class = (ref.loc[in_base, ["_key", "matched_base_folder"]].drop_duplicates()
                 .assign(matched_base_folder=lambda d: d["matched_base_folder"].str.split("|"))
                 .explode("matched_base_folder")["matched_base_folder"].value_counts())
    for label, n in per_class.items():
        print(f"    {label:<20s} {n:>5d}")
    if per_class.sum() > n_shared_keys:
        print(f"  ({per_class.sum() - n_shared_keys} of these match more than one --base class and "
              f"are counted under each)")
    if n_shared_keys:
        print(f"  (listed with the matching --base formula/filename in the --manifest, "
              f"drop_reason composition_in_base)")
    print()

    print("Dropped reference rows:")
    mark(in_base, "composition_in_base")
    for path in args.exclude_compositions_from:
        ext = pd.read_csv(path, usecols=["formula_sum"])
        ext_keys = set(ext["formula_sum"].apply(composition_key).dropna())
        mark(ref["_key"].isin(ext_keys), f"composition_in_{os.path.basename(path)}")
    mark(ref["filename"].isin(set(base["filename"])), "filename_in_base")
    mark(ref["_key"].isna(), "unparseable_formula")

    kept = ref[ref["_drop_reason"] == ""]
    ref["represented_by"] = ""
    if args.max_per_class:
        sampled = []
        for label, group in kept.groupby("folder", sort=False):
            if len(group) > args.max_per_class:
                if args.subsample == "diverse":
                    keep_idx, rep_of = diverse_subsample(group, args.max_per_class, args.seed)
                    ref.loc[rep_of.index, "represented_by"] = rep_of.values
                else:
                    keep_idx = group.sample(n=args.max_per_class, random_state=args.seed).index
                ref.loc[group.index.difference(keep_idx), "_drop_reason"] = "subsampled_max_per_class"
                sampled.append(group.loc[keep_idx])
            else:
                sampled.append(group)
        kept = pd.concat(sampled) if sampled else kept
        print(f"  subsampled_max_per_class: {int((ref['_drop_reason'] == 'subsampled_max_per_class').sum())}")
    kept = kept.sort_index()

    merged = pd.concat([base, kept[base.columns]], ignore_index=True)
    merged.to_csv(output, index=False)

    dropped = ref[ref["_drop_reason"] != ""]
    dropped[["folder", "filename", "formula_sum", "_drop_reason", "represented_by", "matched_base_folder",
             "matched_base_formula", "matched_base_filename"]].rename(
        columns={"_drop_reason": "drop_reason"}).to_csv(manifest, index=False)

    print(f"\nClass sizes in {output} (reference classes marked *):")
    counts = merged["folder"].value_counts()
    for label, n in counts.items():
        print(f"  {'*' if label in classes else ' '} {label:<20s} {n:>5d}")
    largest_base = base["folder"].value_counts().max()
    for label in classes:
        n = int(counts.get(label, 0))
        if n < 30:
            print(f"\n[warning] {label} has only {n} rows -- below the default --min-class-size 30, so "
                  f"ood_detection_test.py would treat it as a novel class, not a trained one.")
        elif n > largest_base:
            print(f"\n[note] {label} ({n}) is larger than the largest --base class ({largest_base}). "
                  f"Consider --max-per-class {largest_base} so it doesn't dominate training.")

    print(f"\nSaved {output} ({len(base)} --base rows unchanged + {len(kept)} reference rows)")
    print(f"Saved {manifest} ({len(dropped)} dropped reference rows, with reasons)")


if __name__ == "__main__":
    main()
