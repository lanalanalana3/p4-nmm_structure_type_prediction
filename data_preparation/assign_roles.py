"""
Step 2 of 4 in the CIF -> descriptor-matrix pipeline (see the README).

Filters scan.py's output down to clean compounds (element/position count in range, every
CIF's position count consistent with its own structure type, and -- optionally -- specific
required elements), then ranks each compound's TRUE crystallographic positions by Mendeleev
number (low to high) and assigns roles A (lowest) through E (highest), leaving unused
middle roles (B/C/D) blank.

Roles are assigned from TRUE crystallographic positions (`position_compositions`/
`n_true_distinct_positions`, from scan.py), not element-deduplicated sites. A compound where
the SAME element occupies two or more symmetry-inequivalent positions with no disorder (e.g.
CaBe2Ge2 -- Ge on two distinct, fully-ordered tetrahedral layers) gets a separate ranked entry
per position: CaBe2Ge2 resolves to A=Ca, B=Be, C=Be, D=Ge, E=Ge, so its final C (after
build_final_csv.py/compute_matrix.py's B/C/D collapse) is a real average, weighted 2:1 toward
Be. A compound where every position holds a distinct element is unaffected. Requires a
`position_compositions` column in --scan-csv (written by scan.py).

Usage (default -- multi-occupancy resolved, disordered compounds kept):
    python3 assign_roles.py --scan-csv cif_scan.csv --output compounds_with_roles.csv

    # Oxyhalides: exactly 3 elements, must contain O, must contain exactly one halide
    python3 assign_roles.py --scan-csv cif_scan.csv --output compounds_with_roles.csv \\
        --min-elements 3 --max-elements 3 --require-element O --require-one-of F,Cl,Br,I

    # Old strict behaviour: drop every CIF with any site disorder instead of resolving it
    python3 assign_roles.py --scan-csv cif_scan.csv --exclude-multi-occupancy \\
        --output compounds_with_roles_standard.csv

Role assignment (A-E): true crystallographic positions are ranked by Mendeleev number
ascending, then mapped onto role letters by ANCHORING the two ends -- role_A always gets the
LOWEST-ranked position and role_E always gets the HIGHEST-ranked one, regardless of how many
total positions a compound has (2 to 5; this pipeline doesn't go beyond 5) -- and whatever's
left over in between (0-3 positions) fills role_B, role_C, role_D in ascending order, leaving
any letters beyond that blank. So a 2-position compound is A/E; a 3-position compound is
A/B/E; a 4-position compound is A/B/C/E; a 5-position compound (the max) is A/B/C/D/E.
build_final_csv.py/compute_matrix.py collapse role_B/role_C/role_D into a single averaged
final "C" slot, so every compound's final descriptor width ends up exactly 3 (A, C, E)
regardless of how many positions it actually has, with A and E always meaningful, populated
values -- two (or more) positions of the SAME element (e.g. Be/Be in CaBe2Ge2) both landing
in that average is exactly the point, not a bug: it's what makes final C comparable across
structure types with different position counts and different elements repeating at them.

Per-structure-type position-count consistency: scan.py records, for every CIF, whether its
own `n_true_distinct_positions` matches its structure type's CANONICAL position count (the
majority value across every CIF sharing that `_chemical_name_structure_type` tag -- see
scan.py's `compute_canonical_site_counts()`). This script requires that match
(`n_distinct_sites_matches_canonical == True`) for EVERY compound it keeps, in BOTH modes
below -- a CIF whose position count doesn't match the rest of its structure type is excluded
and reported by name, since a mismatch usually means either a genuinely different local
structure hiding under the same tag or a data-quality issue with that specific CIF.

By default this script KEEPS disordered compounds -- e.g. a PrOI structure whose I site is
actually a mixed I/Cl or I/Br site -- resolving them instead of dropping every CIF scan.py
flagged has_partial_occupancy/has_shared_coord_site. It reads scan.py's per-POSITION
`position_compositions` column (see scan.py's own docstring): --min-sites/--max-sites
(default to --min-elements/--max-elements if not given) are checked against the compound's
TRUE POSITION count (n_true_distinct_positions) rather than its raw element count -- note
this can now legitimately EXCEED the element count (unlike the old n_distinct_sites, which
never did), for exactly the repeated-element-position case above -- and role_A..role_E get
filled with whatever position_compositions wrote for that position: a bare symbol ("Pr") for
an ordinary single-element position, or "Sym:frac,Sym:frac,..." (e.g. "Cl:0.3000,I:0.7000")
for a genuinely mixed one -- compute_matrix.py resolves either format, taking an
occupancy-weighted average of each mixed position's elemental properties. A compound scan.py
could only PARTIALLY resolve (disorder_unusable=True -- unparseable or implausible position
occupancies) is dropped either way, multi-occupancy or not. Also dropped in this default
mode: any compound with a PURE (single-element) position more than 10% vacant (scan.py's
has_excess_vacancy=True, VACANCY_TOLERANCE) -- a position vacant by up to 10% is still
treated as fully that element's position, same as before; pass --allow-excess-vacancy to
keep these compounds instead.

Pass --exclude-multi-occupancy to go back to the OLD default instead: drop every CIF scan.py
flagged has_partial_occupancy/has_shared_coord_site and keep only fully-ordered compounds,
using scan.py's per-element `elements` column rather than `position_compositions` --
this mode still element-deduplicates (unaffected by the change above), since it's meant as
the simple/strict fallback, not a second true-position path. Mutually exclusive with the
(deprecated, now-default, no-op) --allow-multi-occupancy flag.

Usage (multi-occupancy oxyhalides, same shape as the example above -- multi-occupancy
resolution needs no flag now, it's the default):
    python3 assign_roles.py --scan-csv cif_scan.csv --output compounds_with_roles.csv \\
        --min-elements 3 --max-elements 3 \\
        --require-element O --require-one-of F,Cl,Br,I
"""
import argparse
import csv
from collections import Counter

from mendeleev import element

# Element ordering scale used to rank sites into roles A-E. All three are attributes of
# mendeleev.element: Glawe et al. (2016) modified Pettifor scale (default), Pettifor's
# chemical scale, or the original Mendeleev number. Use the same scale in every step
# (build_reference2.py, assign_roles.py and the predicting_structures/ scripts).
MENDELEEV_SCALES = {"glawe": "glawe_number", "pettifor": "pettifor_number", "mendeleev": "mendeleev_number"}
DEFAULT_SCALE = "glawe"
_scale_attr = MENDELEEV_SCALES[DEFAULT_SCALE]
mendeleev_num_cache = {}


def set_scale(name):
    """Select the element ordering scale used by mnum() (one of MENDELEEV_SCALES)."""
    global _scale_attr
    _scale_attr = MENDELEEV_SCALES[name]
    mendeleev_num_cache.clear()

ROLE_LETTERS = ["A", "B", "C", "D", "E"]
MIDDLE_LETTERS = ["B", "C", "D"]


def mnum(sym):
    lookup = "H" if sym == "D" else sym
    if lookup not in mendeleev_num_cache:
        value = getattr(element(lookup), _scale_attr)
        if value is None:
            raise ValueError(f"{lookup} has no {_scale_attr} in the mendeleev package")
        mendeleev_num_cache[lookup] = value
    return mendeleev_num_cache[lookup]


def parse_site(site_str):
    """Inverse of scan.py's build_site_compositions() per-site format: a bare symbol
    ("Pr") becomes [("Pr", 1.0)]; a mixed site ("Cl:0.3000,I:0.7000") becomes
    [("Cl", 0.3), ("I", 0.7)]."""
    if ":" not in site_str:
        return [(site_str, 1.0)]
    pairs = []
    for part in site_str.split(","):
        sym, frac = part.split(":")
        pairs.append((sym, float(frac)))
    return pairs


def mnum_weighted(site_str):
    """A site's Mendeleev number for role-ranking purposes: mnum() directly for an
    ordinary single-element site (identical to the non-multi-occupancy path), or the
    occupancy-weighted average across a mixed site's elements -- consistent with how
    compute_matrix.py will later average that same site's actual elemental properties."""
    pairs = parse_site(site_str)
    total_w = sum(w for _, w in pairs)
    return sum(mnum(sym) * w for sym, w in pairs) / total_w


def site_elements(site_str):
    """Just the element symbols at a site, ignoring fractions -- {"Cl", "I"} for a mixed
    site, {"Pr"} for an ordinary one."""
    return {sym for sym, _ in parse_site(site_str)}


def build_role_map(ranked):
    """Maps a Mendeleev-ascending-ranked list of elements/sites (2-5 items) onto role
    letters A-E: role_A always gets the LOWEST-ranked item, role_E always gets the
    HIGHEST-ranked item, and whatever's left over in between (0-3 items) fills role_B,
    role_C, role_D in ascending order -- see this module's docstring ("Role assignment")
    for the full rationale. `ranked` must have at least 1 item; this pipeline's minimum is
    2 (enforced by --min-elements/--min-sites), but a lone item is handled defensively by
    putting it in role_A alone rather than raising."""
    n = len(ranked)
    role_map = {}
    if n == 0:
        return role_map
    if n == 1:
        role_map["A"] = ranked[0]
        return role_map
    role_map["A"] = ranked[0]
    role_map["E"] = ranked[-1]
    for letter, val in zip(MIDDLE_LETTERS, ranked[1:-1]):
        role_map[letter] = val
    return role_map


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan-csv", default="cif_scan.csv", help="Output of scan.py")
    parser.add_argument("--output", default=None,
                         help="Output csv path. Default: compounds_with_roles.csv (the "
                              "default multi-occupancy-resolved run), or "
                              "compounds_with_roles_standard.csv if --exclude-multi-occupancy "
                              "is set -- so the two modes never silently overwrite each "
                              "other's output file even if you forget to pass --output "
                              "yourself. Pass --output explicitly to use any other name.")
    parser.add_argument("--mendeleev-scale", choices=list(MENDELEEV_SCALES), default=DEFAULT_SCALE,
                        help="Element ordering scale used to rank sites into roles (default: glawe)")
    parser.add_argument("--min-elements", type=int, default=2)
    parser.add_argument("--max-elements", type=int, default=5,
                         help="Default 5 -- roles now go up to E (see this script's "
                              "docstring), specifically so structure types like CaBe2Ge2 "
                              "(a genuine 5-distinct-site structure type) can be used.")
    parser.add_argument("--min-sites", type=int, default=None,
                         help="Only used in the default multi-occupancy-resolved mode (not "
                              "with --exclude-multi-occupancy): minimum TRUE distinct "
                              "crystallographic positions (n_true_distinct_positions, see "
                              "scan.py's docstring) a compound must have. Defaults to "
                              "--min-elements if not given -- note n_true_distinct_positions "
                              "CAN now exceed n_elements (an element repeating across "
                              "symmetry-inequivalent positions, e.g. CaBe2Ge2), unlike the "
                              "old element-deduplicated n_distinct_sites, which never did; "
                              "--min-sites/--min-elements CAN diverge on purpose if you want "
                              "that.")
    parser.add_argument("--max-sites", type=int, default=None,
                         help="Only used in the default multi-occupancy-resolved mode (not "
                              "with --exclude-multi-occupancy): maximum true distinct "
                              "positions (see --min-sites above). Defaults to --max-elements "
                              "if not given -- same rationale. Capped at 5 (ROLE_LETTERS) "
                              "regardless -- this script's role scheme can't represent more.")
    parser.add_argument("--require-element", action="append", default=[],
                         help="Element symbol that MUST be present in every kept compound "
                              "(repeatable, e.g. --require-element O --require-element Na "
                              "requires both). Checked against every element scan.py saw "
                              "anywhere in the structure -- pure positions and, in the "
                              "default multi-occupancy-resolved mode, elements inside a "
                              "mixed position too.")
    parser.add_argument("--require-one-of", default=None,
                         help="Comma-separated element symbols (e.g. F,Cl,Br,I) of which "
                              "EXACTLY ONE must be present in each kept compound -- zero "
                              "matches or two-or-more matches (e.g. a compound with both Cl "
                              "and F) are both excluded. Use this for 'exactly one halide' "
                              "style constraints. In the default multi-occupancy-resolved "
                              "mode, this is checked per POSITION, not per element: a mixed "
                              "Cl/Br anion position still counts as exactly one match (one "
                              "position, entirely drawn from the set), but a compound with "
                              "two SEPARATE halide positions (e.g. a pure-F position and a "
                              "pure-Cl position) is still excluded, same as with "
                              "--exclude-multi-occupancy.")
    parser.add_argument("--allow-multi-occupancy", action="store_true",
                         dest="allow_multi_occupancy_legacy_flag",
                         help="Deprecated, now a no-op: multi-occupancy resolution (keeping "
                              "disordered compounds -- mixed-occupancy sites and/or plain "
                              "vacancies -- instead of dropping every CIF scan.py flagged "
                              "has_partial_occupancy/has_shared_coord_site) is the DEFAULT "
                              "now, so this flag has nothing left to enable. Kept only so "
                              "old commands that still pass it don't break. Pass "
                              "--exclude-multi-occupancy if you want the OLD default "
                              "(disorder dropped) behaviour instead.")
    parser.add_argument("--exclude-multi-occupancy", action="store_true",
                         help="Drop every CIF scan.py flagged has_partial_occupancy/"
                              "has_shared_coord_site instead of resolving them -- the OLD "
                              "default behaviour, from before multi-occupancy resolution "
                              "became the default. See this script's docstring for exactly "
                              "what changes.")
    parser.add_argument("--allow-excess-vacancy", action="store_true",
                         help="Only used in the default multi-occupancy-resolved mode (not "
                              "with --exclude-multi-occupancy, which already drops any "
                              "vacancy regardless of size): keep compounds scan.py flagged "
                              "has_excess_vacancy=True -- a PURE (single-element) site "
                              "vacant beyond scan.py's VACANCY_TOLERANCE (default 10%%) -- "
                              "instead of excluding them. Off by default, i.e. a site vacant "
                              "by more than 10%% now excludes the whole compound; up to 10%% "
                              "vacant is unaffected either way, always treated as that "
                              "element's site. The threshold itself is fixed at scan-time "
                              "(see VACANCY_TOLERANCE in scan.py), not something this flag "
                              "can change -- it only decides whether to honor scan.py's "
                              "verdict.")
    args = parser.parse_args()
    set_scale(args.mendeleev_scale)

    if args.allow_multi_occupancy_legacy_flag:
        print("[deprecated] --allow-multi-occupancy no longer does anything -- multi-"
              "occupancy resolution is the default. Pass --exclude-multi-occupancy to drop "
              "disordered compounds instead.")
    args.allow_multi_occupancy = not args.exclude_multi_occupancy

    if args.output is None:
        args.output = ("compounds_with_roles_standard.csv" if args.exclude_multi_occupancy
                        else "compounds_with_roles.csv")

    if args.min_sites is None:
        args.min_sites = args.min_elements
    if args.max_sites is None:
        args.max_sites = args.max_elements

    if args.max_elements > len(ROLE_LETTERS) or args.max_sites > len(ROLE_LETTERS):
        which = "--max-sites" if args.max_sites > len(ROLE_LETTERS) else "--max-elements"
        val = args.max_sites if which == "--max-sites" else args.max_elements
        raise SystemExit(f"{which}={val} exceeds the {len(ROLE_LETTERS)} role letters "
                          f"(A-E) this pipeline supports; extend ROLE_LETTERS/MIDDLE_LETTERS "
                          f"in this script (and ROLES in compute_matrix.py) if you genuinely "
                          f"need more than {len(ROLE_LETTERS)}.")

    require_one_of = set(args.require_one_of.split(",")) if args.require_one_of else None

    rows = list(csv.DictReader(open(args.scan_csv)))
    if not rows:
        raise SystemExit(f"{args.scan_csv} has no rows -- nothing to filter.")
    required_cols = {"n_distinct_sites_matches_canonical", "struct_type_canonical_sites",
                      "has_excess_vacancy", "position_compositions", "n_true_distinct_positions"}
    missing_cols = required_cols - set(rows[0].keys())
    if missing_cols:
        raise SystemExit(f"{args.scan_csv} is missing column(s) {sorted(missing_cols)} -- "
                          f"it looks like it was written by an older version of scan.py, "
                          f"before per-structure-type position-count consistency checking, "
                          f"the excess-vacancy check, and/or position_compositions (true "
                          f"crystallographic positions, not element-deduplicated) existed. "
                          f"Re-run scan.py (this repo's current version) against the CIFs "
                          f"first -- this is a pure re-parse, no ML involved.")

    if args.allow_multi_occupancy:
        step1 = [r for r in rows if r['disorder_unusable'] == 'False' and r['position_compositions']]
        print(f"{len(step1)} / {len(rows)} CIFs have resolvable position occupancies "
              f"(multi-occupancy resolution, the default).")
        if args.allow_excess_vacancy:
            step1b = step1
        else:
            step1b = [r for r in step1 if r['has_excess_vacancy'] == 'False']
            n_vacancy_excluded = len(step1) - len(step1b)
            print(f"{len(step1b)} / {len(step1)} of those have no pure position vacant "
                  f"beyond scan.py's VACANCY_TOLERANCE (has_excess_vacancy=False) -- "
                  f"{n_vacancy_excluded} excluded for having at least one position that's "
                  f"too vacant to trust as representative of that element's role. This "
                  f"threshold is fixed at scan-time (see VACANCY_TOLERANCE in scan.py -- "
                  f"re-run scan.py with a different value there and rescan to change it); "
                  f"pass --allow-excess-vacancy here to keep these compounds instead of "
                  f"excluding them.")
        step2 = [r for r in step1b
                 if args.min_sites <= int(r['n_true_distinct_positions']) <= args.max_sites]
        clean = [r for r in step2 if r['n_distinct_sites_matches_canonical'] == 'True']
        print(f"{len(step2)} / {len(step1b)} of those have {args.min_sites}-{args.max_sites} "
              f"true distinct positions.")
        print(f"{len(clean)} / {len(step2)} of those have a position count matching their "
              f"structure type's canonical (majority) value -- {len(step2) - len(clean)} "
              f"excluded for disagreeing with the rest of their own structure type.")
        n_disordered_kept = sum(
            1 for r in clean
            if r['has_partial_occupancy'] == 'True' or r['has_shared_coord_site'] == 'True')
        print(f"  {n_disordered_kept} of the {len(clean)} kept are disordered "
              f"(mixed-occupancy and/or vacancy positions) that would have been excluded "
              f"with --exclude-multi-occupancy.")
    else:
        step1 = [r for r in rows if r['has_partial_occupancy'] == 'False'
                 and r['has_shared_coord_site'] == 'False']
        step2 = [r for r in step1 if args.min_elements <= int(r['n_elements']) <= args.max_elements]
        clean = [r for r in step2 if r['n_distinct_sites_matches_canonical'] == 'True']
        print(f"{len(step1)} / {len(rows)} CIFs are clean (no disorder).")
        print(f"{len(step2)} / {len(step1)} of those have {args.min_elements}-"
              f"{args.max_elements} elements.")
        print(f"{len(clean)} / {len(step2)} of those have a site count matching their "
              f"structure type's canonical (majority) value -- {len(step2) - len(clean)} "
              f"excluded for disagreeing with the rest of their own structure type.")

    if args.require_element:
        before = len(clean)
        clean = [r for r in clean
                 if set(args.require_element) <= set(r['elements'].split('|'))]
        print(f"{len(clean)} / {before} also contain every required element "
              f"({', '.join(args.require_element)}).")

    if require_one_of:
        before = len(clean)
        if args.allow_multi_occupancy:
            def matches_one_of(r):
                positions = r['position_compositions'].split('|')
                matching = [p for p in positions if site_elements(p) <= require_one_of]
                return len(matching) == 1
            clean = [r for r in clean if matches_one_of(r)]
        else:
            clean = [r for r in clean
                     if len(require_one_of & set(r['elements'].split('|'))) == 1]
        print(f"{len(clean)} / {before} also contain EXACTLY ONE of "
              f"{sorted(require_one_of)}" +
              (" (position-level: a mixed position entirely drawn from this set still "
               "counts as one match)" if args.allow_multi_occupancy else "") + ".")

    out_rows, ties = [], []
    if args.allow_multi_occupancy:
        for r in clean:
            positions = r['position_compositions'].split('|')
            try:
                ranked = sorted(positions, key=lambda p: (mnum_weighted(p), p))
            except Exception as e:
                print(f"  [warning] skipping {r['folder']}/{r['filename']}: couldn't look "
                      f"up Mendeleev number for one of {positions} ({e!r}) -- is every "
                      f"element in it in the `mendeleev` package's database? If a real "
                      f"element is missing valid data there, it'll also be missing from "
                      f"element_reference_values.csv and needs adding via "
                      f"build_reference2.py before this compound can be used.")
                continue
            nums = [round(mnum_weighted(p), 6) for p in ranked]
            if len(set(nums)) != len(nums):
                ties.append((r['folder'], r['filename'], positions, nums))
            role_map = build_role_map(ranked)
            out = dict(r)
            for letter in ROLE_LETTERS:
                out[f"role_{letter}"] = role_map.get(letter, "")
            out_rows.append(out)
    else:
        for r in clean:
            elems = r['elements'].split('|')
            try:
                ranked = sorted(elems, key=lambda e: (mnum(e), e))
            except Exception as e:
                print(f"  [warning] skipping {r['folder']}/{r['filename']}: couldn't look up "
                      f"Mendeleev number for one of {elems} ({e!r}) -- is this element in the "
                      f"`mendeleev` package's database? If it's a real element missing valid "
                      f"data there, it'll also be missing from element_reference_values.csv and "
                      f"needs adding via build_reference2.py before this compound can be used.")
                continue
            nums = [mnum(e) for e in ranked]
            if len(set(nums)) != len(nums):
                ties.append((r['folder'], r['filename'], elems, nums))
            role_map = build_role_map(ranked)
            out = dict(r)
            for letter in ROLE_LETTERS:
                out[f"role_{letter}"] = role_map.get(letter, "")
            out_rows.append(out)

    if not out_rows:
        raise SystemExit("No compounds survived filtering -- nothing to write.")

    fieldnames = list(out_rows[0].keys())
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(f"{len(out_rows)} compounds assigned roles. Saved {args.output}")
    print(f"{len(ties)} compounds have a Mendeleev-number TIE among their "
          f"{'positions' if args.allow_multi_occupancy else 'elements'} (broken by "
          f"{'their own composition string' if args.allow_multi_occupancy else 'alphabetical order'} "
          f"as a tie-break)." +
          (" Expect this count to include compounds where the SAME element occupies two-or-"
           "more inequivalent positions (e.g. Be/Be in CaBe2Ge2) -- those are always tied by "
           "construction and it's fine: which one is labeled B vs C is arbitrary, since they "
           "have identical elemental properties. A tie between two DIFFERENT elements is the "
           "only kind worth a closer look." if args.allow_multi_occupancy else
           " Fine unless you see a lot of these."))
    for t in ties[:15]:
        print("  ", t)


if __name__ == "__main__":
    main()
