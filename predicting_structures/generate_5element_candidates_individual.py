"""
Generates the k=5 candidate roles CSV using INDIVIDUAL range filters on each raw role
(A, B, C, D, E separately -- not an averaged middle role like
generate_5element_candidates.py), plus a strict ascending ordering check
(A < B < C < D < E on the actual descriptor values).

Expected output: 17,159,244 rows (~196 GB) with the default ranges below.

Usage:
    python3 generate_5element_candidates_individual.py --repo $REPO --output candidate_5element_roles_v2.csv

Expect this to take a few minutes.
"""
import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="Path to the repository root")
    parser.add_argument("--mendeleev-scale", choices=["glawe", "pettifor", "mendeleev"], default="glawe",
                        help="Element ordering scale used to rank elements into roles (default: glawe)")
    parser.add_argument("--element-table", default="element_reference_values.csv")
    parser.add_argument("--output", default="candidate_5element_roles_v2.csv")
    parser.add_argument("--a-range", default="1,35")
    parser.add_argument("--b-range", default="2,75")
    parser.add_argument("--c-range", default="37,92")
    parser.add_argument("--d-range", default="65,95")
    parser.add_argument("--e-range", default="70,max")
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
    elements = sorted(e for e in elem_table.keys() if e != 'D')
    print(f"Candidate element pool: {len(elements)}")

    scale_attr = {"glawe": "glawe_number", "pettifor": "pettifor_number", "mendeleev": "mendeleev_number"}[args.mendeleev_scale]
    rank = {e: getattr(mendeleev_element(e), scale_attr) for e in elements}
    desc = {e: elem_table[e]['mendeleev_number'] for e in elements}
    max_desc = max(desc.values())

    def parse_range(s, max_val):
        lo, hi = s.split(",")
        return float(lo), (max_val if hi.strip().lower() == "max" else float(hi))

    ranges = {
        "A": parse_range(args.a_range, max_desc),
        "B": parse_range(args.b_range, max_desc),
        "C": parse_range(args.c_range, max_desc),
        "D": parse_range(args.d_range, max_desc),
        "E": parse_range(args.e_range, max_desc),
    }
    print(f"Filters: {ranges}  (max descriptor value = {max_desc})")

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
            role_map = {"A": ranked[0], "B": ranked[1], "C": ranked[2], "D": ranked[3], "E": ranked[4]}
            vals = {letter: desc[el] for letter, el in role_map.items()}

            if not all(ranges[letter][0] <= vals[letter] <= ranges[letter][1] for letter in "ABCDE"):
                continue
            if not (vals["A"] < vals["B"] < vals["C"] < vals["D"] < vals["E"]):
                continue

            label = "-".join(ranked)
            formula = " ".join(f"{el}1" for el in ranked)
            w.writerow({
                "folder": "candidate_5element",
                "filename": f"candidate_{label}.cif",
                "formula_sum": f"'{formula}'",
                "n_elements": k,
                "elements": "|".join(ranked),
                "role_A": role_map["A"], "role_B": role_map["B"], "role_C": role_map["C"],
                "role_D": role_map["D"], "role_E": role_map["E"],
            })
            n_written += 1

    print(f"\nDone. Checked {n_checked:,} combinations, wrote {n_written:,} rows to {args.output}")


if __name__ == "__main__":
    main()
