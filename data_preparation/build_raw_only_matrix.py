"""
Strips the full descriptor matrix down to just the raw per-role element property values --
i.e. only the {property}_{role} columns for roles that are actually populated in the data
(compute_matrix.py's final descriptor roles are A/C/E -- role_A and role_E are populated for
every compound with >=2 elements/sites, role_C only for compounds with >=3, since it's the
average of whatever raw role_B/role_C/role_D populated -- see assign_roles.py/compute_matrix.py
-- this detects that directly from the role_A/role_C/role_E columns rather than assuming
both are populated, so the reported column count reflects what's actually usable), dropping
every derived column: avg_all, the 3 pairwise sum/diff/ratio/avg combinations, the 12
extremes-based combinations (2 largest/2 smallest/extremes), and min/max.

This is a much smaller, far less mutually-redundant descriptor set than the full ~990-column
scheme (which is built by taking those raw values and expanding each property into 30
derived columns). Because feature-selection instability can trace back to that redundancy, this checks what happens -- both to feature-importance
stability and to classification performance -- if the pairwise/extremes machinery is removed
entirely and the model only ever sees "what is element A's melting point" rather than every
possible sum/ratio/average of it against every other role.

Doesn't touch compute_matrix.py -- just filters columns out of an already-built matrix csv,
so no need to re-run the CIF pipeline.

Usage:
    python3 build_raw_only_matrix.py --input ternary_plus_ml_matrix_dedup.csv \\
        --output ternary_plus_ml_matrix_raw_only.csv
"""
import argparse
import re

import pandas as pd

META_COLS = ["folder", "filename", "formula_sum", "n_elements", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E",
             "measurement_temperature_k", "measurement_pressure_kpa", "publication_year",
             "icsd_collection_code"]  # dedup_dataset.py's tie-break metadata, not descriptors --
             # role_B/role_D are the RAW assign_roles.py columns (kept for audit -- see its
             # docstring), not real descriptor roles anymore -- only role_A/role_C/role_E
             # (compute_matrix.py's collapsed final roles) have actual {property}_{role}
             # descriptor columns; already excluded from raw_cols by the _[ACE]-suffix regex
             # below, listed here too so kept_meta/dropped-column accounting stays explicit.
ROLES = ["A", "C", "E"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="The full deduplicated ml_matrix csv")
    parser.add_argument("--output", default="ml_matrix_raw_only.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    # Detect which of the 3 final roles are actually populated for at least one compound,
    # rather than assuming both A/E and C all are -- e.g. if every compound in the dataset
    # has exactly 2 elements/sites, role_C is never populated (it's the average of raw
    # role_B/role_C/role_D, which only exist for >=3-element compounds) and every
    # {property}_C column would be entirely blank -- excluded here rather than kept and
    # silently dropped later as all-NaN.
    populated_roles = [r for r in ROLES if f"role_{r}" in df.columns and df[f"role_{r}"].notna().any()]
    unpopulated_roles = [r for r in ROLES if r not in populated_roles]
    if unpopulated_roles:
        print(f"Role(s) {unpopulated_roles} are never populated in this dataset -- excluding "
              f"their columns entirely.")

    # A raw per-role column looks like "{property}_{role}" with nothing else after it -- e.g.
    # "melting_point_C" matches, but "melting_point_AC_sum" and "melting_point_avg_all" and
    # "melting_point_min" don't. Match by suffix against the populated-role set.
    raw_cols = [c for c in df.columns if c not in META_COLS and re.match(r".+_[ACE]$", c)
                and c.rsplit("_", 1)[-1] in populated_roles]

    kept_meta = [c for c in META_COLS if c in df.columns]
    out_df = df[kept_meta + raw_cols]
    out_df.to_csv(args.output, index=False)

    print(f"Kept {len(raw_cols)} raw per-role property columns (out of {len(df.columns) - len(kept_meta)} "
          f"total descriptor columns in the input)")
    print(f"Wrote {len(out_df)} rows x {len(out_df.columns)} columns to {args.output}")


if __name__ == "__main__":
    main()
