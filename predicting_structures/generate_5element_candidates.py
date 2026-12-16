"""
Generates the k=5 candidate roles CSV (25,818,484 rows expected).

Usage:
    python3 generate_5element_candidates.py --repo $REPO --output candidate_5element_roles.csv

Expect this to take a few minutes; writing 25.8M rows to disk dominates the run time.

Output is >1 GB -- make sure you have the disk space before running.
"""
import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="Path to the repository root (so this can import compute_matrix.py)")
    parser.add_argument("--mendeleev-scale", choices=["glawe", "pettifor", "mendeleev"], default="glawe",
                        help="Element ordering scale used to rank elements into roles (default: glawe)")
    parser.add_argument("--element-table", default="element_reference_values.csv")
    parser.add_argument("--output", default="candidate_5element_roles.csv")
    parser.add_argument("--a-range", default="1,35", help="Comma-separated min,max for role A. Default: 1,35")
    parser.add_argument("--c-range", default="35,95", help="Comma-separated min,max for role C (averaged middle roles). Default: 35,95")
    parser.add_argument("--e-range", default="70,max", help="Comma-separated min,max for role E, 'max' allowed for the upper bound. Default: 70,max")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.repo) / "data_preparation"))
    try:
        from compute_matrix import load_element_table
    except ImportError:
        sys.exit(f"Couldn't import compute_matrix.py from {args.repo}/data_preparation -- "
                  f"check --repo points at the repository root.")
    try:
        from mendeleev import element as mendeleev_element
    except ImportError:
        sys.exit("Missing dependency. Run: pip install mendeleev")

    elem_table = load_element_table(args.element_table)
    elements = sorted(e for e in elem_table.keys() if e != 'D')  # exclude deuterium duplicate
    print(f"Candidate element pool: {len(elements)}")

    scale_attr = {"glawe": "glawe_number", "pettifor": "pettifor_number", "mendeleev": "mendeleev_number"}[args.mendeleev_scale]
    rank = {e: getattr(mendeleev_element(e), scale_attr) for e in elements}
    desc = {e: elem_table[e]['mendeleev_number'] for e in elements}
    max_desc = max(desc.values())

    def parse_range(s, max_val):
        lo, hi = s.split(",")
        return float(lo), (max_val if hi.strip().lower() == "max" else float(hi))

    a_range = parse_range(args.a_range, max_desc)
    c_range = parse_range(args.c_range, max_desc)
    e_range = parse_range(args.e_range, max_desc)
    print(f"Filters: A={a_range}, C={c_range}, E={e_range} (max descriptor value = {max_desc})")

    RAW_ROLES = ["A", "B", "C", "D", "E"]
    MIDDLE_LETTERS = ["B", "C", "D"]
    fieldnames = ["folder", "filename", "formula_sum", "n_elements", "elements",
                  "role_A", "role_B", "role_C", "role_D", "role_E"]

    k = 5
    n_written = 0
    n_checked = 0
    total_combos = 1
    for i in range(k):
        total_combos = total_combos * (len(elements) - i) // (i + 1)

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for combo in combinations(elements, k):
            n_checked += 1
            if n_checked % 2_000_000 == 0:
                print(f"  ...{n_checked:,} / {total_combos:,} checked, {n_written:,} kept so far")

            ranked = sorted(combo, key=lambda e: (rank[e], e))
            a_el, e_el = ranked[0], ranked[-1]
            middle = ranked[1:-1]  # 3 elements for k=5
            a_v, e_v = desc[a_el], desc[e_el]

            if not (a_range[0] <= a_v <= a_range[1]):
                continue
            if not (e_range[0] <= e_v <= e_range[1]):
                continue

            c_v = sum(desc[m] for m in middle) / len(middle)
            if not (c_range[0] <= c_v <= c_range[1]):
                continue
            if not (a_v < c_v < e_v):
                continue

            raw_roles = {"A": a_el, "E": e_el}
            for letter, el in zip(MIDDLE_LETTERS, middle):
                raw_roles[letter] = el

            label = "-".join(ranked)
            formula = " ".join(f"{el}1" for el in ranked)
            w.writerow({
                "folder": "candidate_5element",
                "filename": f"candidate_{label}.cif",
                "formula_sum": f"'{formula}'",
                "n_elements": k,
                "elements": "|".join(ranked),
                "role_A": raw_roles.get("A", ""),
                "role_B": raw_roles.get("B", ""),
                "role_C": raw_roles.get("C", ""),
                "role_D": raw_roles.get("D", ""),
                "role_E": raw_roles.get("E", ""),
            })
            n_written += 1

    print(f"\nDone. Checked {n_checked:,} combinations, wrote {n_written:,} rows to {args.output}")


if __name__ == "__main__":
    main()
