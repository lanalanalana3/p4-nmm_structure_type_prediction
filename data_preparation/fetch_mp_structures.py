"""
Queries the Materials Project API for real, experimentally-known inorganic compounds to use as
external "novel" test cases for ood_detection_test.py.

Filters applied:
  - theoretical=False -- EXCLUDES purely computationally-hypothesized structures, keeping only
    entries Materials Project has linked to a real, experimentally-observed compound. NOTE: the
    atomic coordinates in the downloaded CIF are still DFT-relaxed (computationally optimized),
    not the original raw experimental coordinates -- if you need the literal experimental
    structure, that's ICSD, not Materials Project. For composition/role-based descriptors like
    yours this distinction almost certainly doesn't matter, but worth knowing. Requested from
    the API AND re-checked locally on every candidate before it's kept (belt and braces -- if
    MP's returned metadata ever disagreed with what the query parameter asked for, this catches
    it instead of silently trusting the API call).
  - --min-elements/--max-elements (default 2-4) -- matches the dataset's compositional range.
  - restricted to an element pool: either every element that appears in one of the existing
    role_A..role_E columns (via --elements-csv, pointing at any of the matrix csvs), a manual
    comma-separated --elements list, or a built-in default pool of rare-earth/alkali/alkaline-
    earth/transition-metal/anion elements typical of intermetallic structure-type work.
  - by default EXCLUDES space group 129 (P4/nmm) locally, since you already have that covered --
    pass --include-spacegroup 129 to instead pull ONLY other P4/nmm structure types (the harder,
    more meaningful novelty test).
  - --reference-cif-root (strongly recommended with --include-spacegroup 129 -- see below):
    excludes any candidate that's geometrically ISOSTRUCTURAL with one of an already-
    trained structure types, not just filtered by space group number. Space group 129 alone
    doesn't mean "one of the trained structure types" -- P4/nmm hosts many mutually-unrelated
    prototypes -- so an --include-spacegroup 129 fetch with no reference structures could hand
    you MP entries that secretly ARE e.g. CaBe2Ge2-type under a different chemistry. Those would
    silently count as a "caught" novel compound in ood_detection_test.py even though the model
    correctly recognising them wouldn't be novelty detection at all -- point this at the
    original flat CIF folder (the one --cif-root points scan.py at) and this builds one
    reference pymatgen Structure per structure type found there (via each CIF's own
    _chemical_name_structure_type tag, same as scan.py), then runs pymatgen's StructureMatcher
    with a FrameworkComparator -- which compares the site FRAMEWORK/geometry only, ignoring
    which chemical species sit where, i.e. genuine isotypism, not a coincidental space-group
    match -- against every candidate, dropping any match. Every exclusion is logged to
    --excluded-manifest so you can audit exactly what got dropped and which of the types it
    matched, rather than this happening invisibly. Costs one StructureMatcher comparison per
    (candidate, known type) pair -- fine at --limit-scale candidate pools, but can take a few
    minutes with a large pool and many known types.
  - --min-true-positions/--max-true-positions (default 2-5), applied via filter_by_pipeline_
    criteria() BEFORE --limit sampling: every candidate is written to a scratch CIF and run
    through scan.py's own parse_one_cif(), and only kept if it has 2-5 n_true_distinct_positions
    and isn't disorder_unusable/has_excess_vacancy -- i.e. the SAME criteria scan.py itself
    would apply if you ran these CIFs through the main pipeline. So --limit caps FINAL,
    pipeline-passing compounds, not raw API candidates. Pass --skip-pipeline-filter for raw
    sampling with no pre-check.
  - Symmetrised CIFs (--symprec, default 0.1): every CIF -- the scratch one checked above and
    the one saved -- lists one _atom_site row per crystallographic position, as ICSD does, so
    scan.py counts positions rather than atoms in the cell and assign_roles.py roles each
    compound the same way it would the ICSD CIF of that structure.
  - Space-group check: a candidate is excluded (--keep-spacegroup-mismatches to keep it) if the
    space group found at --symprec differs from the one Materials Project reports, since its
    position count may then not match an ICSD CIF of the same compound.
  - --exclude-compositions-from: excludes candidates whose composition is already in the
    training matrix (pass the one including any reference classes), before sampling.
  - P4/nmm polymorph check (skip with --no-polymorph-check; never applied with
    --include-spacegroup): candidates are taken in random order and each formula is looked up
    in Materials Project, the P4/nmm polymorph test -- a candidate with ANY
    P4/nmm entry for its formula is excluded -- until --limit pass. So --limit compounds are
    saved without needing ood_detection_test.py's --exclude-formulas-csv afterwards.
Every exclusion from these checks and --reference-cif-root is logged, with its reason, to
--excluded-manifest.

Queries go through mp-api ONE element at a time (documented "contains this element"
semantics) and the results are unioned; the remaining filtering (strict subset of the chosen
element pool, element count range, space group) is applied locally in Python.

Setup:
    pip install mp-api
    export MP_API_KEY="<key>"   # from materialsproject.org -> Dashboard -> API key

IMPORTANT -- what --limit means: --limit is the number of FINAL compounds saved, i.e. ones that
already pass scan.py's own 2-5-true-distinct-position/disorder_unusable/has_excess_vacancy
criteria (filter_by_pipeline_criteria(), run before sampling) -- NOT the number of raw API
candidates. If fewer than
--limit candidates pass filtering across the whole element pool, you get all of them plus a
printed [warning] telling you exactly how many -- broaden --elements/--min-elements/
--max-elements to fetch more raw candidates first, then rerun.

Usage:
    # other space groups, excluding P4/nmm (129) -- the easier cross-space-group test
    # --limit 1000 here means 1000 FINAL compounds that pass every check above
    python3 fetch_mp_structures.py --elements-csv ternary_plus_ml_matrix_dedup.csv \\
        --exclude-compositions-from ternary_plus_ml_matrix_dedup_plus_ThCr2Si2.csv \\
        --output-dir mp_other_spacegroups --output-manifest mp_other_spacegroups_manifest.csv \\
        --limit 1000

    # ONLY P4/nmm (129), other structure types -- the harder, more meaningful test --
    # --reference-cif-root excludes anything isostructural with the trained types
    python3 fetch_mp_structures.py --elements-csv ternary_plus_ml_matrix_dedup.csv \\
        --output-dir mp_p4nmm_novel --limit 1000 --include-spacegroup 129 \\
        --reference-cif-root all_cifs

    # restore the OLD behaviour (--limit caps raw candidates, no scan.py pre-check) if you
    # specifically want an unfiltered external set for some other purpose
    python3 fetch_mp_structures.py --elements-csv ternary_plus_ml_matrix_dedup.csv \\
        --output-dir mp_other_spacegroups --limit 1000 --skip-pipeline-filter
"""
import argparse
import os
import random
import re
import sys
import time
from pathlib import Path

import gemmi
import pandas as pd

import scan  # sibling module (data_preparation/scan.py) -- reused directly by
              # filter_by_pipeline_criteria() below so the 2-5-position/disorder pre-filter
              # can never drift out of sync with what scan.py itself would say later.
from merge_reference_classes import composition_key  # same composition matching everywhere

TARGET_SPACEGROUP = 129  # P4/nmm
POLYMORPH_CACHE_COLUMNS = ["formula_pretty", "n_mp_entries", "has_p4nmm_polymorph",
                           "p4nmm_experimentally_observed", "p4nmm_material_ids"]

DEFAULT_ELEMENTS = [
    # rare earths / actinides
    "Y", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Th", "U",
    # alkali / alkaline earth
    "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba",
    # transition metals
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Zr", "Nb", "Mo", "Hf", "Ta", "W",
    "Ag", "Cd", "Au", "Hg", "Ru", "Rh", "Pd", "Os", "Ir", "Pt",
    # p-block metals/metalloids
    "Al", "Ga", "In", "Tl", "Ge", "Sn", "Pb", "Sb", "Bi",
    # anions
    "O", "S", "Se", "Te", "N", "P", "As", "F", "Cl", "Br", "I", "Si", "B", "C",
]


def symmetrise(doc, symprec):
    """The CIF this script saves for a candidate, plus the space group found for it.

    Written with symmetry (CifWriter(symprec=...)), so each crystallographic position is one
    _atom_site row, exactly as in an ICSD CIF -- scan.py counts distinct atom_site coordinates
    as positions, and a symmetry-free CIF would give it one per ATOM in the cell instead (e.g.
    ThCr2Si2-type CePd2Si2: 5 atoms but 3 positions, which assign_roles.py would then role like
    a CaBe2Ge2-type compound). _chemical_formula_sum is rewritten per formula unit, as ICSD
    writes it, rather than per conventional cell."""
    from pymatgen.io.cif import CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    sg_found = SpacegroupAnalyzer(doc.structure, symprec=symprec).get_space_group_number()
    cif = str(CifWriter(doc.structure, symprec=symprec))
    reduced = doc.structure.composition.reduced_composition.formula
    cif = re.sub(r"^_chemical_formula_sum\s+.*$", f"_chemical_formula_sum   '{reduced}'", cif,
                 count=1, flags=re.M)
    return cif, sg_found


def structure_composition_key(structure):
    amounts = structure.composition.get_el_amt_dict()
    return composition_key(" ".join(f"{el}{amt:g}" for el, amt in amounts.items()))


def is_p4nmm(symmetry):
    """P4/nmm polymorph test: space group number 129, or an
    'P4/nmm...' symbol for responses without a number. Handles object or dict responses."""
    if symmetry is None:
        return False
    if isinstance(symmetry, dict):
        number, symbol = symmetry.get("number"), symmetry.get("symbol")
    else:
        number, symbol = getattr(symmetry, "number", None), getattr(symmetry, "symbol", None)
    if number == TARGET_SPACEGROUP:
        return True
    return bool(symbol) and symbol.replace(" ", "").startswith("P4/nmm")


def check_p4nmm_polymorph(mpr, formula_pretty, cache, cache_path, sleep_s):
    """Whether ANY Materials Project entry with this formula -- theoretical or experimental --
    is in P4/nmm. Results are appended to cache_path
    as they're found, so an interrupted run resumes without re-querying. Returns the cache row,
    or None if the query failed (not cached, so a rerun retries it)."""
    if formula_pretty in cache:
        return cache[formula_pretty]
    try:
        results = mpr.materials.summary.search(
            formula=formula_pretty, fields=["material_id", "formula_pretty", "symmetry", "theoretical"])
    except Exception as e:
        print(f"  [polymorph check] {formula_pretty}: query failed ({e})")
        time.sleep(sleep_s)
        return None
    matches = [r for r in results if is_p4nmm(getattr(r, "symmetry", None))]
    theoretical = [bool(getattr(r, "theoretical", True)) for r in matches]
    row = {
        "formula_pretty": formula_pretty,
        "n_mp_entries": len(results),
        "has_p4nmm_polymorph": bool(matches),
        "p4nmm_experimentally_observed": any(not t for t in theoretical),
        "p4nmm_material_ids": ", ".join(f"{r.material_id} ({'theoretical' if t else 'experimental'})"
                                        for r, t in zip(matches, theoretical)),
    }
    cache[formula_pretty] = row
    pd.DataFrame([row], columns=POLYMORPH_CACHE_COLUMNS).to_csv(
        cache_path, mode="a", header=not os.path.exists(cache_path), index=False)
    time.sleep(sleep_s)
    return row


def load_reference_structures(cif_root):
    """One representative pymatgen Structure per known structure type found in cif_root (the
    ORIGINAL flat CIF folder -- the one you pass scan.py as --cif-root) -- keyed by each type's
    own _chemical_name_structure_type tag, read via gemmi exactly like scan.py itself does, so
    "known structure type" here means the same thing it means everywhere else in this pipeline.
    Picks the first CIF (alphabetically) that both carries the tag and parses cleanly as a
    structure for each type -- doesn't attempt to pick the "best"/most-ordered example of a
    type, since FrameworkComparator matching (see exclude_known_structure_types()) only cares
    about the site geometry, not which specific compound provided it. Skips (with a printed
    warning) any CIF that fails to parse rather than aborting the whole run over one bad file."""
    from pymatgen.io.cif import CifParser

    by_type = {}
    skipped = 0
    for fn in sorted(os.listdir(cif_root)):
        if not fn.endswith(".cif"):
            continue
        path = os.path.join(cif_root, fn)
        try:
            raw_tag = gemmi.cif.read(path).sole_block().find_value("_chemical_name_structure_type")
            # gemmi's find_value() leaves quote marks in place for a quoted CIF value (unlike
            # scan.py's own struct_type_tag, which uses the raw value directly -- fine there
            # since it's only ever compared against itself, but this tag also ends up in
            # printed output/--excluded-manifest for a human to read, so clean it up here)
            tag = gemmi.cif.as_string(raw_tag) if raw_tag else raw_tag
        except Exception:
            continue
        if not tag or tag in by_type:
            continue
        try:
            by_type[tag] = CifParser(path).parse_structures(primitive=False)[0]
        except Exception as e:
            skipped += 1
            print(f"  [reference] couldn't parse {fn} (structure type {tag!r}) as a structure "
                  f"-- skipping it as a reference ({e})")
    if skipped:
        print(f"  {skipped} candidate reference CIF(s) skipped for parse errors.")
    return by_type


def exclude_known_structure_types(candidates, reference_structures):
    """Drops any candidate whose structure is geometrically ISOSTRUCTURAL with one of the
    already-trained structure types -- same site framework, ignoring which chemical species sit
    where (see the module docstring for why space group number alone isn't enough for this).
    Returns (kept, excluded) -- excluded entries carry the matched structure-type name so
    main() can write them to --excluded-manifest for audit rather than just silently dropping
    them."""
    from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher

    matcher = StructureMatcher(comparator=FrameworkComparator(), primitive_cell=True, scale=True)
    kept, excluded = [], []
    for cand in candidates:
        matched_type = None
        for type_name, ref_structure in reference_structures.items():
            try:
                if matcher.fit(cand["doc"].structure, ref_structure):
                    matched_type = type_name
                    break
            except Exception:
                continue  # a structure pymatgen's matcher itself chokes on -- treat as no match
                          # rather than aborting the whole fetch over one candidate
        if matched_type:
            excluded.append((cand, matched_type))
        else:
            kept.append(cand)
    return kept, excluded


def filter_by_pipeline_criteria(candidates, min_positions, max_positions):
    """Pre-filters candidates against the SAME criteria scan.py applies to the main ICSD
    dataset -- 2-5 true distinct crystallographic positions (n_true_distinct_positions),
    disorder_unusable=False, has_excess_vacancy=False (see scan.py's module docstring for what
    these mean) -- by writing each candidate's
    symmetrised CIF (cand["cif"], from symmetrise()) to a scratch file and running it through
    scan.py's own parse_one_cif(), not a
    reimplementation, so this can never drift out of sync with what scan.py would say about the
    same CIF later in the main pipeline.

    Runs BEFORE the random --limit sampling in main(), so --limit caps the number of
    candidates that already pass scan.py's criteria: --limit CIFs saved means --limit rows in
    the final ml_matrix.

    (MP entries are almost always ordered -- disorder_unusable/has_excess_vacancy essentially
    never fire on them in practice -- but this checks rather than assumes that, since nothing
    guarantees every candidate the API returns stays that clean.)"""
    import tempfile

    kept = []
    n_unparseable = n_disorder = n_position_count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, cand in enumerate(candidates):
            cif_path = os.path.join(tmp, f"{i}.cif")
            with open(cif_path, "w") as f:
                f.write(cand["cif"])
            parsed, _err = scan.parse_one_cif(cif_path)
            if parsed is None:
                n_unparseable += 1
                continue
            if parsed["disorder_unusable"] or parsed["has_excess_vacancy"]:
                n_disorder += 1
                continue
            if not (min_positions <= parsed["n_true_distinct_positions"] <= max_positions):
                n_position_count += 1
                continue
            cand["n_positions"] = parsed["n_true_distinct_positions"]
            kept.append(cand)

    print(f"  {n_unparseable} candidate(s) didn't parse as a scan.py-style CIF, {n_disorder} "
          f"dropped for disorder_unusable/has_excess_vacancy, {n_position_count} dropped for "
          f"having outside {min_positions}-{max_positions} true distinct crystallographic "
          f"positions -- {len(kept)}/{len(candidates)} pass all of scan.py's criteria.")
    return kept


def role_value_elements(v):
    """A role_* cell's element symbol(s) -- an ordinary bare symbol ("Cu") is just itself;
    a mixed-site composition string from an --allow-multi-occupancy assign_roles.py run
    ("Cl:0.3000,I:0.7000") is its member symbols, fractions dropped -- so a matrix file
    with disordered compounds still contributes real element symbols to the query pool
    below, not the composition string itself (which isn't a valid MP element filter)."""
    if ":" not in v:
        return [v]
    return [part.split(":")[0] for part in v.split(",")]


def get_element_pool(args):
    if args.elements:
        return sorted({e.strip() for e in args.elements.split(",")})
    if args.elements_csv:
        df = pd.read_csv(args.elements_csv)
        role_cols = [c for c in df.columns if c.startswith("role_")]
        if not role_cols:
            sys.exit(f"No role_* columns found in {args.elements_csv} -- is this the right file?")
        elements = set()
        for c in role_cols:
            for v in df[c].dropna().unique().tolist():
                elements.update(role_value_elements(v))
        return sorted(elements)
    return sorted(DEFAULT_ELEMENTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api-key", default=os.environ.get("MP_API_KEY"),
                         help="Or set the MP_API_KEY environment variable instead")
    parser.add_argument("--elements", default=None,
                         help="Comma-separated element symbols to restrict to (overrides --elements-csv/default)")
    parser.add_argument("--elements-csv", default=None,
                         help="One of the matrix csvs (with role_A..role_E columns) to auto-derive the element pool from")
    parser.add_argument("--min-elements", type=int, default=2)
    parser.add_argument("--max-elements", type=int, default=4)
    parser.add_argument("--exclude-spacegroup", type=int, default=TARGET_SPACEGROUP)
    parser.add_argument("--include-spacegroup", type=int, default=None,
                         help="If set, keep ONLY this space group instead of excluding --exclude-spacegroup")
    parser.add_argument("--reference-cif-root", default=None,
                         help="The original flat CIF folder (the one you pass scan.py as "
                              "--cif-root). When given, excludes any candidate that's "
                              "geometrically isostructural with one of an already-trained "
                              "structure types (see the module docstring) -- strongly "
                              "recommended with --include-spacegroup 129, since a shared space "
                              "group number does not mean a shared structure type. Every "
                              "exclusion this causes is logged to --excluded-manifest. Omit to "
                              "skip this check entirely (matches this script's previous "
                              "behaviour -- only the space-group filter applies).")
    parser.add_argument("--limit", type=int, default=1000,
                         help="Max FINAL compounds to save -- i.e. the number that already pass "
                              "--min-true-positions/--max-true-positions and aren't "
                              "disorder_unusable/has_excess_vacancy (see filter_by_pipeline_"
                              "criteria()'s docstring), not the number of raw API candidates. "
                              "Sampled from whatever passes those criteria, so if fewer than "
                              "--limit candidates pass, you get all of them and a printed "
                              "warning telling you exactly how many -- broaden --elements/"
                              "--min-elements/--max-elements to fetch more raw candidates first.")
    parser.add_argument("--min-true-positions", type=int, default=2,
                         help="Lower bound on n_true_distinct_positions (scan.py's crystallographic "
                              "position count) a candidate must have to be kept -- matches the "
                              "main dataset's own (a) inclusion criterion. Default: 2.")
    parser.add_argument("--max-true-positions", type=int, default=5,
                         help="Upper bound on n_true_distinct_positions -- default: 5, matching "
                              "the main dataset's own (a) inclusion criterion.")
    parser.add_argument("--skip-pipeline-filter", action="store_true",
                         help="Skip filter_by_pipeline_criteria() entirely and sample --limit "
                              "straight from the raw local-filter-passing candidates, so --limit "
                              "caps RAW candidates rather than ones that pass scan.py's criteria. "
                              "Leave this off for an ood_detection_test.py external set.")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed for sampling which --limit entries to keep out of all "
                              "filtered candidates (kept reproducible so a rerun gives the same set)")
    parser.add_argument("--output-dir", default="mp_structures")
    parser.add_argument("--output-manifest", default="mp_structures_manifest.csv")
    parser.add_argument("--excluded-manifest", default=None,
                         help="Every candidate excluded by the checks below, with the reason "
                              "(spacegroup_mismatch, composition_in_<file>, known_structure_type, "
                              "p4nmm_polymorph, polymorph_check_failed). Default: derived from "
                              "--output-manifest, e.g. mp_structures_manifest.csv -> "
                              "mp_structures_manifest_excluded.csv.")
    parser.add_argument("--symprec", type=float, default=0.1,
                         help="Symmetry tolerance (Angstrom) for writing symmetrised CIFs and "
                              "finding each candidate's space group. Default: 0.1.")
    parser.add_argument("--keep-spacegroup-mismatches", action="store_true",
                         help="Keep candidates whose space group found at --symprec differs from "
                              "the one Materials Project reports (logged either way). By default "
                              "they're excluded, since their position count -- and so their "
                              "roles -- may not match what an ICSD CIF of the same compound gives.")
    parser.add_argument("--exclude-compositions-from", nargs="*", default=[],
                         help="CSV(s) with a formula_sum column -- normally the training matrix, "
                              "including any reference classes (e.g. "
                              "ternary_plus_ml_matrix_dedup_plus_ThCr2Si2.csv). Candidates with a "
                              "composition in any of them (element fractions, so any "
                              "stoichiometry scaling matches) are excluded before sampling.")
    parser.add_argument("--no-polymorph-check", action="store_true",
                         help="Skip the P4/nmm polymorph check. By default (and never with "
                              "--include-spacegroup), each sampled candidate's formula is looked up "
                              "in Materials Project and the candidate is excluded if ANY entry "
                              "with that formula is P4/nmm, theoretical or experimental -- the "
                              "see check_p4nmm_polymorph() -- and sampling continues "
                              "until --limit candidates pass.")
    parser.add_argument("--polymorph-experimental-only", action="store_true",
                         help="Only exclude when the P4/nmm polymorph is experimentally observed "
                              "(like ood_detection_test.py --exclude-only-experimental).")
    parser.add_argument("--polymorph-cache", default=None,
                         help="Where polymorph-check results are saved as they're found, so a "
                              "rerun doesn't re-query. Default: derived from --output-manifest, "
                              "e.g. mp_structures_manifest_polymorph_cache.csv.")
    parser.add_argument("--sleep", type=float, default=0.2,
                         help="Seconds between polymorph-check API calls. Default: 0.2.")
    args = parser.parse_args()

    if not args.api_key:
        sys.exit("No API key found. Pass --api-key or set the MP_API_KEY environment variable "
                  "(get one free at materialsproject.org -> Dashboard -> API key).")

    for path in args.exclude_compositions_from:
        if not os.path.isfile(path):
            sys.exit(f"--exclude-compositions-from {path!r} doesn't exist (checked before querying "
                      f"Materials Project, so nothing has been fetched yet).")
        if "formula_sum" not in pd.read_csv(path, nrows=0).columns:
            sys.exit(f"--exclude-compositions-from {path!r} has no formula_sum column.")

    if args.reference_cif_root and not os.path.isdir(args.reference_cif_root):
        sys.exit(f"--reference-cif-root {args.reference_cif_root!r} isn't a directory -- point "
                  f"it at the original flat CIF folder (the one you pass scan.py as --cif-root).")

    try:
        from mp_api.client import MPRester
    except ImportError:
        sys.exit("Missing dependency. Run: pip install mp-api")
    try:
        import pymatgen  # noqa: F401 -- symmetrised CIFs, space groups, --reference-cif-root
    except ImportError:
        sys.exit("Missing dependency. Run: pip install pymatgen (normally already present as an "
                  "mp-api dependency -- this only fires if the mp-api install is unusually minimal).")

    polymorph_check = not args.no_polymorph_check and args.include_spacegroup is None
    manifest_stem = Path(args.output_manifest).stem
    excluded_manifest_path = args.excluded_manifest or f"{manifest_stem}_excluded.csv"
    polymorph_cache_path = args.polymorph_cache or f"{manifest_stem}_polymorph_cache.csv"
    exclusions = []  # one row per excluded candidate, written to excluded_manifest_path

    def log_exclusion(cand, reason, detail=""):
        exclusions.append({
            "material_id": cand["doc"].material_id,
            "formula_pretty": cand["doc"].formula_pretty,
            "mp_spacegroup_number": cand["sg"],
            "found_spacegroup_number": cand.get("sg_found"),
            "reason": reason,
            "detail": detail,
        })

    element_pool = set(get_element_pool(args))
    print(f"Restricting to {len(element_pool)} elements: {sorted(element_pool)}\n")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_ids = set()
    all_docs = []

    with MPRester(args.api_key) as mpr:
        for i, el in enumerate(sorted(element_pool)):
            print(f"[{i + 1}/{len(element_pool)}] querying compounds containing {el}...")
            try:
                docs = mpr.materials.summary.search(
                    elements=[el],
                    num_elements=(args.min_elements, args.max_elements),
                    theoretical=False,
                    fields=["material_id", "formula_pretty", "structure", "nelements", "symmetry", "theoretical"],
                )
            except Exception as e:
                print(f"  query for {el} failed: {e} -- skipping")
                continue
            new_count = 0
            for doc in docs:
                if doc.material_id in seen_ids:
                    continue
                seen_ids.add(doc.material_id)
                all_docs.append(doc)
                new_count += 1
            print(f"  {len(docs)} results, {new_count} new")
            time.sleep(0.2)  # be polite to the API

    print(f"\n{len(all_docs)} unique candidate entries fetched across all elements. Applying local filters...")

    # IMPORTANT: apply every local filter first to build the FULL pool of valid candidates, then
    # randomly sample down to --limit. Elements queried earlier (alphabetically) tend to dominate
    # all_docs' ordering -- e.g. Ag's huge single-element result set can fill the entire limit
    # before elements later in the alphabet ever get a look-in -- so slicing the first N candidates
    # in fetch order instead of sampling produces a lopsided, non-representative set.
    candidates = []
    n_theoretical_dropped = 0
    for doc in all_docs:
        # Defense in depth: theoretical=False was already requested from the API (see the
        # query above), but don't just trust that silently -- re-check the metadata MP actually
        # returned on every candidate too, in case the two ever disagree.
        if doc.theoretical:
            n_theoretical_dropped += 1
            continue
        struct_elements = {el.symbol for el in doc.structure.composition.elements}
        if not struct_elements.issubset(element_pool):
            continue
        sg_number = doc.symmetry.number if doc.symmetry else None
        if args.include_spacegroup is not None:
            if sg_number != args.include_spacegroup:
                continue
        else:
            if sg_number == args.exclude_spacegroup:
                continue
        candidates.append({"doc": doc, "sg": sg_number})

    if n_theoretical_dropped:
        print(f"[experimental-only check] {n_theoretical_dropped} candidate(s) had "
              f"theoretical=True despite the API query asking for theoretical=False -- dropped "
              f"locally too, not just relied on the query parameter.")

    print(f"{len(candidates)} candidates pass the local filters (subset of pool, element-count range, space group, "
          f"experimentally-known).")

    # Symmetrised CIF + space-group check, once per candidate (the CIF is reused below for the
    # position-count filter and for the saved file).
    print(f"\nWriting symmetrised CIFs (symprec={args.symprec}) and checking each candidate's "
          f"space group against Materials Project's...")
    checked = []
    n_mismatch = 0
    for cand in candidates:
        try:
            cand["cif"], cand["sg_found"] = symmetrise(cand["doc"], args.symprec)
        except Exception as e:
            log_exclusion(cand, "symmetrise_failed", str(e))
            continue
        if cand["sg_found"] != cand["sg"]:
            n_mismatch += 1
            log_exclusion(cand, "spacegroup_mismatch",
                          "kept (--keep-spacegroup-mismatches)" if args.keep_spacegroup_mismatches else "")
            if not args.keep_spacegroup_mismatches:
                continue
            # kept, so the space-group filter has to hold for the space group found here too
            if args.include_spacegroup is not None and cand["sg_found"] != args.include_spacegroup:
                continue
            if args.include_spacegroup is None and cand["sg_found"] == args.exclude_spacegroup:
                continue
        checked.append(cand)
    candidates = checked
    print(f"  {n_mismatch} candidate(s) where the space group found differs from Materials "
          f"Project's -- {'kept' if args.keep_spacegroup_mismatches else 'excluded'} and logged. "
          f"{len(candidates)} remain.")

    for path in args.exclude_compositions_from:
        keys = set(pd.read_csv(path, usecols=["formula_sum"])["formula_sum"].apply(composition_key).dropna())
        kept = []
        for cand in candidates:
            if structure_composition_key(cand["doc"].structure) in keys:
                log_exclusion(cand, f"composition_in_{os.path.basename(path)}")
            else:
                kept.append(cand)
        print(f"  {len(candidates) - len(kept)} candidate(s) excluded: composition already in "
              f"{path}. {len(kept)} remain.")
        candidates = kept

    if args.skip_pipeline_filter:
        print("\n--skip-pipeline-filter set -- NOT checking candidates against scan.py's own "
              "2-5-position/disorder criteria before sampling --limit. --limit will cap the "
              "RAW candidate count, not the number that will actually survive scan.py once you "
              "run these CIFs through the main pipeline.")
    else:
        print(f"\nChecking {len(candidates)} candidates against scan.py's own criteria "
              f"({args.min_true_positions}-{args.max_true_positions} true distinct positions, "
              f"not disorder_unusable, not has_excess_vacancy) so --limit ends up meaning FINAL "
              f"passing compounds, not raw candidates...")
        candidates = filter_by_pipeline_criteria(candidates, args.min_true_positions, args.max_true_positions)

    if args.reference_cif_root:
        print(f"\nLoading known structure-type reference structures from {args.reference_cif_root}...")
        reference_structures = load_reference_structures(args.reference_cif_root)
        print(f"  {len(reference_structures)} known structure type(s) loaded: "
              f"{sorted(reference_structures)}")
        print(f"Checking {len(candidates)} candidates for isostructural matches against them "
              f"(this can take a few minutes)...")
        candidates, excluded = exclude_known_structure_types(candidates, reference_structures)
        for cand, matched_type in excluded:
            log_exclusion(cand, "known_structure_type", matched_type)
        print(f"  {len(excluded)} candidate(s) excluded as isostructural with one of the known "
              f"types; {len(candidates)} remain as genuinely novel-structure-type candidates.")

    # Random order, then take candidates until --limit pass the polymorph check -- so --limit
    # compounds are saved even though some sampled ones turn out to have a P4/nmm polymorph.
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    selected = []
    if polymorph_check:
        print(f"\nSampling in random order (seed={args.seed}) and checking each candidate's "
              f"formula for a P4/nmm polymorph in Materials Project "
              f"({'experimentally observed only' if args.polymorph_experimental_only else 'theoretical or experimental'})"
              f" until {args.limit} pass. Results cached in {polymorph_cache_path}.")
        cache = {}
        if os.path.exists(polymorph_cache_path):
            prior = pd.read_csv(polymorph_cache_path).drop_duplicates("formula_pretty", keep="last")
            cache = {r["formula_pretty"]: r for r in prior.to_dict("records")}
            print(f"  {len(cache)} formula(s) already in the cache.")
        n_polymorph = n_failed = 0
        with MPRester(args.api_key) as mpr:
            for cand in candidates:
                if len(selected) >= args.limit:
                    break
                row = check_p4nmm_polymorph(mpr, cand["doc"].formula_pretty, cache,
                                            polymorph_cache_path, args.sleep)
                if row is None:
                    n_failed += 1
                    log_exclusion(cand, "polymorph_check_failed")
                    continue
                flagged = (row["p4nmm_experimentally_observed"] if args.polymorph_experimental_only
                           else row["has_p4nmm_polymorph"])
                if str(flagged) == "True":
                    n_polymorph += 1
                    log_exclusion(cand, "p4nmm_polymorph", row["p4nmm_material_ids"])
                    continue
                selected.append(cand)
        print(f"  {n_polymorph} sampled candidate(s) excluded for a P4/nmm polymorph, {n_failed} "
              f"for a failed query (rerun to retry those).")
    else:
        selected = candidates[:args.limit]
        if len(candidates) > args.limit:
            print(f"Randomly sampling {args.limit} of them (seed={args.seed}) for a representative spread "
                  f"across the element pool rather than just taking the first {args.limit} fetched.")
    if len(selected) < args.limit:
        print(f"[warning] Only {len(selected)} candidates are available after filtering -- "
              f"fewer than --limit ({args.limit}), so all {len(selected)} are being saved "
              f"instead. To get closer to {args.limit}, broaden --elements/--min-elements/"
              f"--max-elements so more raw candidates are queried from the API in the first "
              f"place (this filtering step can't manufacture compounds that were never fetched).")

    manifest_rows = []
    for cand in selected:
        doc = cand["doc"]
        safe_formula = doc.formula_pretty.replace(" ", "").replace("/", "-")
        cif_path = out_dir / f"{doc.material_id}_{safe_formula}.cif"
        cif_path.write_text(cand["cif"])

        manifest_rows.append({
            "material_id": doc.material_id,
            "formula_pretty": doc.formula_pretty,
            "nelements": doc.nelements,
            "spacegroup_number": cand["sg"],
            "spacegroup_symbol": doc.symmetry.symbol if doc.symmetry else None,
            "found_spacegroup_number": cand["sg_found"],
            "n_positions": cand.get("n_positions"),
            "theoretical": doc.theoretical,
            "cif_path": str(cif_path),
        })

    n_saved = len(manifest_rows)
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(args.output_manifest, index=False)
    print(f"\nSaved {n_saved} CIFs to {out_dir}/")
    print(f"Manifest written to {args.output_manifest}")
    pd.DataFrame(exclusions, columns=["material_id", "formula_pretty", "mp_spacegroup_number",
                                      "found_spacegroup_number", "reason", "detail"]
                 ).to_csv(excluded_manifest_path, index=False)
    by_reason = pd.Series([e["reason"] for e in exclusions]).value_counts().to_dict() if exclusions else {}
    print(f"Exclusions written to {excluded_manifest_path}: {by_reason or 'none'}")
    print(f"\nNext: run these CIFs through scan.py / assign_roles.py / build_final_csv.py the same "
          f"way as the original dataset (see the README, stage 4) and point --external-csv at "
          f"the resulting matrix csv.")

if __name__ == "__main__":
    main()
