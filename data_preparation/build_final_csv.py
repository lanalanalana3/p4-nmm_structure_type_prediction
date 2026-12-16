"""
Step 4 of 4 in the CIF -> descriptor-matrix pipeline (see the README).

Combines compounds_with_roles.csv (from assign_roles.py) with the descriptor computation
in compute_matrix.py, using the element property lookup table from
element_reference_values.csv (from build_reference2.py -- usually reusable as-is across
projects; you only need to rebuild it if the compounds contain elements it doesn't cover).
Output is the core deliverable: one row per compound, ready to feed into
classifier_training_and_evaluation.py.

Must be run from the same folder as compute_matrix.py (imports it directly, no path tricks).

Usage:
    python3 build_final_csv.py --roles-csv compounds_with_roles.csv \\
        --element-table element_reference_values.csv --output ml_matrix.csv

assign_roles.py assigns RAW roles A-E (A/E always the lowest/highest-ranked element or
site; whatever's in between fills B/C/D -- see its docstring). This script reads all five
raw role_A..role_E columns and passes them straight to compute_matrix.compute_row_descriptors(),
which collapses role_B/role_C/role_D into a single averaged final role_C internally (see
compute_matrix.collapse_to_final_roles()) before computing any descriptor column -- so
every descriptor column here (role_A_*, role_C_*, role_E_*, and the AC/AE/CE pairwise ones)
is already in terms of the 3 FINAL roles, never the raw ones. The raw role_A..role_E values
are still written out as META_COLS below, unchanged, purely for audit -- so you can always
see exactly which elements/sites fed into a compound's final role_C average.
"""
import argparse
import csv

import compute_matrix
from compute_matrix import load_element_table, compute_row_descriptors, descriptor_column_names, RAW_ROLES

META_COLS = ["folder", "filename", "formula_sum", "n_elements", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E"]


def missing_elements_for_role(v, elem_table):
    """Which of a role value's element symbol(s) aren't in elem_table -- an ordinary bare
    symbol ("Cu") checks itself directly, same as always; a mixed-site composition string
    from an --allow-multi-occupancy assign_roles.py run ("Cl:0.3000,I:0.7000") checks each
    member symbol individually, so the warning below names the actual missing element(s)
    rather than flagging the whole composition string as if it were one unrecognized
    "element" (it never resolves to a lookup key at all, composite or not)."""
    if ":" not in v:
        return {v} if v not in elem_table else set()
    return {part.split(":")[0] for part in v.split(",") if part.split(":")[0] not in elem_table}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roles-csv", default="compounds_with_roles.csv", help="Output of assign_roles.py")
    parser.add_argument("--element-table", default="element_reference_values.csv",
                         help="Output of build_reference2.py -- an element (row) x property (column) "
                              "lookup table, reusable across projects unless the compounds contain "
                              "elements it doesn't cover.")
    parser.add_argument("--output", default="ml_matrix.csv")
    parser.add_argument("--exclude-properties", default=None,
                         help="Comma-separated property names (must match compute_matrix.PROP_ORDER "
                              "exactly) to leave out of the descriptor matrix entirely -- e.g. to test "
                              "whether the model still performs well without the bulk/thermodynamic "
                              "properties: --exclude-properties melting_point,boiling_point,density,"
                              "first_ionization_energy,electrical_conductivity,specific_heat,"
                              "heat_of_fusion,heat_of_vaporization,thermal_conductivity,"
                              "heat_of_atomization,polarizability")
    args = parser.parse_args()

    if args.exclude_properties:
        exclude = [p.strip() for p in args.exclude_properties.split(",") if p.strip()]
        unknown = set(exclude) - set(compute_matrix.PROP_ORDER)
        if unknown:
            raise SystemExit(f"--exclude-properties contains unknown name(s) not in PROP_ORDER: "
                              f"{sorted(unknown)}")
        # Mutate the list IN PLACE (not a rebind) -- load_element_table/compute_row_descriptors/
        # descriptor_column_names all read the module-level PROP_ORDER at call time, so this is
        # picked up by every function below without needing to touch compute_matrix.py itself.
        compute_matrix.PROP_ORDER[:] = [p for p in compute_matrix.PROP_ORDER if p not in exclude]
        print(f"Excluding {len(exclude)} properties -- {len(compute_matrix.PROP_ORDER)} remain:")
        print(f"  {compute_matrix.PROP_ORDER}")

    elem_table = load_element_table(args.element_table)
    compounds = list(csv.DictReader(open(args.roles_csv)))
    missing_role_cols = [f"role_{r}" for r in RAW_ROLES if f"role_{r}" not in compounds[0]]
    if missing_role_cols:
        raise SystemExit(f"{args.roles_csv} is missing column(s) {missing_role_cols} -- it "
                          f"looks like it was written by an older (pre-A-E) version of "
                          f"assign_roles.py. Re-run assign_roles.py (this repo's current "
                          f"version) first.")

    desc_cols = descriptor_column_names()

    n_missing_element_lookup = set()
    with open(args.output, "w", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=META_COLS + desc_cols)
        writer.writeheader()
        for c in compounds:
            role_elements = {}
            for r in RAW_ROLES:
                v = c.get(f"role_{r}", "")
                if v:
                    role_elements[r] = v
                    n_missing_element_lookup |= missing_elements_for_role(v, elem_table)
            desc = compute_row_descriptors(role_elements, elem_table)
            row = {
                "folder": c["folder"], "filename": c["filename"], "formula_sum": c["formula_sum"],
                "n_elements": c["n_elements"], "elements": c["elements"],
            }
            for r in RAW_ROLES:
                row[f"role_{r}"] = role_elements.get(r, "")
            row.update(desc)
            writer.writerow(row)

    print(f"Wrote {len(compounds)} rows x {len(META_COLS) + len(desc_cols)} columns to {args.output}")
    if n_missing_element_lookup:
        print(f"[warning] {len(n_missing_element_lookup)} elements referenced in the CIFs are "
              f"MISSING from {args.element_table}, so every descriptor column for those roles came "
              f"out blank for the affected compounds: {sorted(n_missing_element_lookup)}")
        print("  Fix: add these elements to build_reference2.py's ELEMENTS list and re-run it "
              "to regenerate element_reference_values.csv, then re-run this script.")
    else:
        print("All elements referenced in the CIFs were found in the element reference table.")


if __name__ == "__main__":
    main()
