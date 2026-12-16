"""
Checks each candidate 3-element composition in the shortlist against Materials Project to
see whether a real entry already exists with EXACTLY those elements (not just "contains
them" -- num_elements is pinned to match the element count, so a result can't have any
extra elements beyond the ones named).

For each composition, reports:
  - whether ANY MP entry exists with exactly those elements
  - how many entries, and their material_id(s)
  - each entry's formula, space group, and theoretical/experimental status
  - whether any entry is specifically space group 129 (P4/nmm) -- a quick, rough signal for
    "worth a closer look", though matching the actual predicted structure type would need
    real isostructural comparison (StructureMatcher against a reference CIF), not just the
    space group number -- see fetch_mp_structures.py's own docstring on why space group
    alone isn't enough for that stronger claim.

This does NOT need --reference-cif-root or any structure-matching setup -- it's a simpler
existence check, not the isostructural-exclusion logic fetch_mp_structures.py uses.

Setup (same as fetch_mp_structures.py):
    pip install mp-api
    export MP_API_KEY="<key>"

Usage:
    python3 check_candidates_against_mp.py --input candidate3elem_knn15_entropy2_shortlist.csv --output mp_existence_check.csv

    # Only check the top 200 by confidence (much faster, good for a first pass):
    python3 check_candidates_against_mp.py --input candidate3elem_knn15_entropy2_shortlist.csv --output mp_existence_check_top200.csv --top-n 200

    # Only check genuinely-new ones (skip anything already in the training data):
    python3 check_candidates_against_mp.py --input candidate3elem_knn15_entropy2_shortlist.csv --output mp_existence_check_new.csv --new-only
"""
import argparse
import os
import sys
import time

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="The shortlist CSV -- must have an 'elements' column "
                              "(pipe-separated, e.g. 'Gd|F|Cl'), same format as this "
                              "pipeline's other CSVs.")
    parser.add_argument("--output", default="mp_existence_check.csv")
    parser.add_argument("--api-key", default=os.environ.get("MP_API_KEY"),
                         help="Or set the MP_API_KEY environment variable instead")
    parser.add_argument("--top-n", type=int, default=None,
                         help="Only check the first N rows of --input (as given -- sort "
                              "the CSV by confidence first if you want top-N-by-confidence).")
    parser.add_argument("--new-only", action="store_true",
                         help="Skip rows where 'already_in_training_data' is True, if that "
                              "column is present in --input.")
    parser.add_argument("--sleep", type=float, default=0.2,
                         help="Seconds to wait between queries, be polite to the API. Default 0.2.")
    args = parser.parse_args()

    if not args.api_key:
        sys.exit("No API key found. Pass --api-key or set the MP_API_KEY environment variable "
                  "(get one free at materialsproject.org -> Dashboard -> API key).")

    try:
        from mp_api.client import MPRester
    except ImportError:
        sys.exit("Missing dependency. Run: pip install mp-api")

    df = pd.read_csv(args.input)
    if "elements" not in df.columns:
        sys.exit(f"{args.input} has no 'elements' column -- is this the right file?")

    if args.new_only:
        if "already_in_training_data" not in df.columns:
            sys.exit("--new-only was passed but 'already_in_training_data' isn't a column "
                      "in --input.")
        before = len(df)
        df = df[~df["already_in_training_data"]].reset_index(drop=True)
        print(f"--new-only: kept {len(df)} / {before} rows.")

    if args.top_n:
        df = df.head(args.top_n)
        print(f"--top-n {args.top_n}: checking the first {len(df)} rows of the (possibly "
              f"already-filtered) input.")

    print(f"Checking {len(df)} compositions against Materials Project...\n")

    rows = []
    with MPRester(args.api_key) as mpr:
        for i, r in df.iterrows():
            elements = sorted(r["elements"].split("|"))
            n = len(elements)
            print(f"[{i + 1}/{len(df)}] {'-'.join(elements)}...", end=" ", flush=True)
            try:
                docs = mpr.materials.summary.search(
                    elements=elements,
                    num_elements=(n, n),
                    fields=["material_id", "formula_pretty", "symmetry", "theoretical"],
                )
            except Exception as e:
                print(f"query failed: {e}")
                rows.append({
                    "elements": r["elements"],
                    "predicted_structure_type": r.get("predicted_structure_type"),
                    "confidence": r.get("confidence"),
                    "mp_query_failed": True,
                    "n_mp_entries": None, "mp_material_ids": None, "mp_formulas": None,
                    "mp_spacegroups": None, "any_experimental": None, "any_spacegroup_129": None,
                })
                time.sleep(args.sleep)
                continue

            # Note: unlike fetch_mp_structures.py's fuller isostructural-exclusion pass, this
            # keeps every result from the query as-is -- elements=[...] + num_elements=(n,n)
            # together already guarantee an exact element-set match (a compound "containing"
            # all n named elements while having exactly n elements total can't contain any
            # other element), so no further local filtering is needed for correctness here.
            exact = list(docs)

            n_found = len(exact)
            mids = [d.material_id for d in exact]
            formulas = [d.formula_pretty for d in exact]
            spacegroups = [d.symmetry.number if d.symmetry else None for d in exact]
            theoretical_flags = [d.theoretical for d in exact]
            any_experimental = any(t is False for t in theoretical_flags) if exact else None
            any_129 = any(sg == 129 for sg in spacegroups) if exact else None

            print(f"{n_found} entr{'y' if n_found == 1 else 'ies'} found"
                  + (f" (incl. space group 129!)" if any_129 else ""))

            rows.append({
                "elements": r["elements"],
                "predicted_structure_type": r.get("predicted_structure_type"),
                "confidence": r.get("confidence"),
                "mp_query_failed": False,
                "n_mp_entries": n_found,
                "mp_material_ids": ";".join(mids) if mids else "",
                "mp_formulas": ";".join(formulas) if formulas else "",
                "mp_spacegroups": ";".join(str(s) for s in spacegroups) if spacegroups else "",
                "any_experimental": any_experimental,
                "any_spacegroup_129": any_129,
            })
            time.sleep(args.sleep)

    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"\nSaved {args.output}")
    print(f"\n{out['n_mp_entries'].gt(0).sum()} / {len(out)} compositions have at least one "
          f"existing MP entry (of any structure type -- this doesn't confirm it matches the "
          f"predicted structure, just that the same elements exist in SOME real compound).")
    if "any_spacegroup_129" in out.columns:
        print(f"{out['any_spacegroup_129'].fillna(False).sum()} / {len(out)} have at least one "
              f"entry specifically in space group 129 (P4/nmm) -- these are the most worth a "
              f"manual look first.")


if __name__ == "__main__":
    main()
