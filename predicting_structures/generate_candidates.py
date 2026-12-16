"""
Generates candidate compositions with --n-elements elements (2-5) as a roles CSV, restricted
to the Mendeleev-number ranges of the known compounds and labelled with a confidence tier.

Each candidate is a set of elements plus a position pattern: how many crystallographic
positions each element occupies, with elements ranked by Mendeleev number exactly as
assign_roles.py ranks them. "1-2-2" means the lowest-ranked element on one position and the
other two on two positions each (CaBe2Ge2-like: A=Ca, B=Be, C=Be, D=Ge, E=Ge); "1-1-1" is one
element per position. At most 5 positions, as in the rest of the pipeline.

--patterns chooses which patterns are generated:
  one-per-position   only the 1-1-...-1 pattern
  known              every pattern found among the fully ordered known compounds with this many
                     elements (none for 5 elements, where every known compound has a mixed site)
  1-2-2,2-1-2        an explicit comma-separated list

Ranges. For each pattern, the A, C (average of the middle B/C/D positions, as
build_final_csv.py computes it) and E Mendeleev numbers of the known compounds with that
element count and pattern set the range, widened by --margin on each side (default 0). Known compounds
are the structure types with at least --min-class-size compounds in --known-csv (the classes
the model is trained on), and only fully ordered compounds (no mixed sites) define patterns.
A pattern with no ordered known example -- e.g. one-per-position with 5 elements, where every
known compound has a mixed site -- uses the range of all known compounds with that many
elements instead, and says so. --a-range/--c-range/--e-range replace the derived range for
every pattern. The ranges used are saved to <output stem>_ranges.csv.

Tiers (site_tiers.py). Each position's element is looked up among the known compounds' elements
at the same position (role A-E, single-element positions only, any element count or pattern):
  tier 1  every element occupies its position in at least --tier1-min-count known compounds
  tier 2  at most one element never occupies its position in a known compound, and its
          Mendeleev number lies inside the range of the elements that do there
Candidates in neither tier are not written. The tier is in the folder column
(candidate_<k>element_tier1 / _tier2), which build_final_csv.py and ood_detection_test.py
carry through (as true_folder in the OOD output), and in the tier and unseen_position columns
of the roles CSV. Every element's count per position is saved to <output stem>_sites.csv.

Usage:
    python3 generate_candidates.py --repo $REPO --n-elements 2 --patterns one-per-position
    python3 generate_candidates.py --repo $REPO --n-elements 3 --patterns known

Output: a roles CSV (same columns as assign_roles.py) to pass to build_final_csv.py.
formula_sum is the nominal formula from the position counts (Ce1 Cu2 Sn2 for Ce-Cu-Sn with
1-2-2). Default output name: candidate_<k>element_<patterns>_roles.csv. 5 elements gives
tens of millions of rows (GBs on disk).
"""
import argparse
import csv
import re
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_tiers import ROLES, site_counts, tier  # noqa: E402
BARE = re.compile(r"[A-Z][a-z]?")


def parse_pattern(s, k):
    try:
        p = tuple(int(x) for x in s.strip().split("-"))
    except ValueError:
        sys.exit(f"Can't read pattern {s!r} -- use e.g. 1-2-2.")
    if len(p) != k or min(p) < 1 or sum(p) > 5:
        sys.exit(f"Pattern {s!r} needs {k} counts of at least 1, adding up to at most 5 positions.")
    return p


def pattern_str(p):
    return "-".join(map(str, p))


def known_patterns(known, k):
    """(pattern -> rows) for the fully ordered known compounds with k elements."""
    rows = known[known["n_elements"] == k]
    ordered = rows[rows[[f"role_{r}" for r in ROLES]].apply(
        lambda s: s.map(lambda v: not isinstance(v, str) or bool(BARE.fullmatch(v)))).all(axis=1)]

    def pattern(r):
        seq = [r[f"role_{x}"] for x in ROLES if isinstance(r[f"role_{x}"], str)]
        out, prev = [], None
        for el in seq:
            if el == prev:
                out[-1] += 1
            else:
                out.append(1)
                prev = el
        return tuple(out)

    if ordered.empty:
        return {}
    return {p: g for p, g in ordered.groupby(ordered.apply(pattern, axis=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="The repository root (imports compute_matrix.py and assign_roles.py)")
    parser.add_argument("--n-elements", type=int, required=True, choices=[2, 3, 4, 5])
    parser.add_argument("--mendeleev-scale", choices=["glawe", "pettifor", "mendeleev"], default="glawe",
                        help="Element ordering scale (default: glawe); must match the one used to build --known-csv")
    parser.add_argument("--patterns", default="known", help="one-per-position, known (default), or e.g. 1-2-2,2-1-2")
    parser.add_argument("--known-csv", default="ternary_plus_ml_matrix_dedup.csv")
    parser.add_argument("--element-table", default="element_reference_values.csv")
    parser.add_argument("--min-class-size", type=int, default=30,
                        help="Structure types with at least this many compounds in --known-csv count as known (default 30, as in training)")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="Mendeleev-number units added to each end of every derived range (default 0)")
    parser.add_argument("--tier1-min-count", type=int, default=2,
                        help="Tier 1: known compounds each element must occupy its position in (default 2)")
    parser.add_argument("--a-range", default=None, help="min,max for A, replacing the derived range ('max' allowed)")
    parser.add_argument("--c-range", default=None, help="min,max for C, replacing the derived range ('max' allowed)")
    parser.add_argument("--e-range", default=None, help="min,max for E, replacing the derived range ('max' allowed)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    k = args.n_elements

    sys.path.insert(0, str(Path(args.repo) / "data_preparation"))
    try:
        from compute_matrix import load_element_table
        from assign_roles import mnum, build_role_map, set_scale
    except ImportError as e:
        sys.exit(f"Couldn't import from {args.repo}/data_preparation ({e}) -- check --repo points at the repository root "
                 f"and that the mendeleev package is installed (pip install mendeleev).")

    set_scale(args.mendeleev_scale)
    elem_table = load_element_table(args.element_table)
    elements = sorted(e for e in elem_table if e != "D")  # D duplicates H
    desc = {e: elem_table[e]["mendeleev_number"] for e in elements}
    lo_all, hi_all = min(desc.values()), max(desc.values())

    known = pd.read_csv(args.known_csv, low_memory=False)
    need = {"folder", "n_elements", "mendeleev_number_A", "mendeleev_number_C", "mendeleev_number_E"} | {f"role_{r}" for r in ROLES}
    if need - set(known.columns):
        sys.exit(f"{args.known_csv} is missing column(s) {sorted(need - set(known.columns))} -- pass the deduplicated ML matrix.")
    counts = known["folder"].value_counts()
    classes = counts[counts >= args.min_class_size].index.tolist()
    known = known[known["folder"].isin(classes)]
    print(f"Known structure types ({len(classes)}, >= {args.min_class_size} compounds): {', '.join(classes)}")
    site_n, site_range = site_counts(known, mnum)

    by_pattern = known_patterns(known, k)
    one = tuple([1] * k)
    if args.patterns == "known":
        patterns = sorted(by_pattern)
        if not patterns:
            n_all = int((known["n_elements"] == k).sum())
            sys.exit(f"No fully ordered known compound has {k} elements ({n_all} known {k}-element "
                     f"compound(s), all with a mixed site), so there is no known pattern to generate. "
                     f"--patterns one-per-position generates one element per position anyway, with "
                     f"ranges taken from those {n_all} compounds.")
    elif args.patterns == "one-per-position":
        patterns = [one]
    else:
        patterns = [parse_pattern(s, k) for s in args.patterns.split(",")]

    def override(s):
        if s is None:
            return None
        a, b = s.split(",")
        return float(a), (hi_all if b.strip().lower() == "max" else float(b))

    overrides = {"A": override(args.a_range), "C": override(args.c_range), "E": override(args.e_range)}
    all_k = known[known["n_elements"] == k]
    ranges, range_rows = {}, []
    print(f"\nRanges for {k}-element candidates (known range +/- {args.margin:g}, clipped to {lo_all:g}-{hi_all:g}):")
    for p in patterns:
        src = by_pattern.get(p)
        if src is not None:
            source = f"{len(src)} ordered known compounds with pattern {pattern_str(p)}"
        else:
            src = all_k
            source = (f"no ordered known compound has pattern {pattern_str(p)} -- using all {len(src)} known "
                      f"{k}-element compounds, mixed sites included")
            if src.empty:
                sys.exit(f"No known compounds with {k} elements to take a range from -- pass --a-range, --c-range and --e-range.")
        r = {}
        for role in ["A", "C", "E"]:
            if overrides[role] is not None:
                r[role] = overrides[role]
                continue
            vals = src[f"mendeleev_number_{role}"].dropna()
            if vals.empty:
                r[role] = None  # no middle positions in this pattern
                continue
            r[role] = (max(lo_all, vals.min() - args.margin), min(hi_all, vals.max() + args.margin))
        ranges[p] = r
        types = ", ".join(f"{t} {n}" for t, n in src["folder"].value_counts().items())
        fmt = lambda v: "-" if v is None else f"{v[0]:.4g}-{v[1]:.4g}"
        print(f"  {pattern_str(p):11s} A {fmt(r['A']):13s} C {fmt(r['C']):13s} E {fmt(r['E']):13s} [{source}; {types}]")
        range_rows.append({"n_elements": k, "pattern": pattern_str(p), "n_positions": sum(p),
                           **{f"{x}_{end}": (None if r[x] is None else round(r[x][i], 4))
                              for x in ["A", "C", "E"] for i, end in enumerate(["min", "max"])},
                           "source": source, "structure_types": types})

    tag = args.patterns if args.patterns in ("known", "one-per-position") else "p" + args.patterns.replace(",", "_")
    output = args.output or f"candidate_{k}element_{tag.replace('one-per-position', 'oneperpos')}_roles.csv"
    ranges_out = str(Path(output).with_name(Path(output).stem + "_ranges.csv"))
    pd.DataFrame(range_rows).to_csv(ranges_out, index=False)
    sites_out = str(Path(output).with_name(Path(output).stem + "_sites.csv"))
    pd.DataFrame([{"position": r, "element": el, "mendeleev_number": mnum(el), "n_known": n}
                  for r in ROLES for el, n in sorted(site_n[r].items(), key=lambda x: mnum(x[0]))]).to_csv(sites_out, index=False)

    fieldnames = (["folder", "filename", "formula_sum", "n_elements", "elements"] + [f"role_{r}" for r in ROLES]
                  + ["tier", "unseen_position"])
    total = comb(len(elements), k)
    print(f"\nChecking {total:,} {k}-element combinations of {len(elements)} elements x {len(patterns)} pattern(s)...")
    kept = {p: {1: 0, 2: 0} for p in patterns}
    outside = 0
    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, combo in enumerate(combinations(elements, k), 1):
            if i % 2_000_000 == 0:
                print(f"  ...{i:,} / {total:,} checked, {sum(sum(t.values()) for t in kept.values()):,} kept so far")
            ranked = sorted(combo, key=lambda e: (mnum(e), e))
            for p in patterns:
                positions = [el for el, m in zip(ranked, p) for _ in range(m)]
                role_map = build_role_map(positions)
                r = ranges[p]
                a_v, e_v = desc[role_map["A"]], desc[role_map["E"]]
                if not (r["A"][0] <= a_v <= r["A"][1] and r["E"][0] <= e_v <= r["E"][1]):
                    continue
                middle = [role_map[x] for x in ["B", "C", "D"] if x in role_map]
                if middle and r["C"] is not None:
                    c_v = sum(desc[m] for m in middle) / len(middle)
                    if not (r["C"][0] <= c_v <= r["C"][1]):
                        continue
                t, unseen = tier(role_map, site_n, site_range, mnum, args.tier1_min_count)
                if t is None:
                    outside += 1
                    continue
                formula = " ".join(f"{el}{m}" for el, m in zip(ranked, p))
                w.writerow({
                    "folder": f"candidate_{k}element_tier{t}",
                    "filename": f"candidate_{formula.replace(' ', '')}.cif",
                    "formula_sum": formula,
                    "n_elements": k,
                    "elements": "|".join(ranked),
                    **{f"role_{x}": role_map.get(x, "") for x in ROLES},
                    "tier": t, "unseen_position": unseen,
                })
                kept[p][t] += 1

    n1, n2 = sum(t[1] for t in kept.values()), sum(t[2] for t in kept.values())
    print(f"\nDone. Wrote {n1 + n2:,} candidates to {output} (tier 1: {n1:,}, tier 2 only: {n2:,}); "
          f"{outside:,} inside the ranges but in neither tier were left out:")
    for p, t in kept.items():
        print(f"  {pattern_str(p):11s} tier 1 {t[1]:,}   tier 2 only {t[2]:,}")
    print(f"Ranges used: {ranges_out}; element counts per position: {sites_out}")


if __name__ == "__main__":
    main()
