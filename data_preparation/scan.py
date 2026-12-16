"""
Step 1 of 4 in the CIF -> descriptor-matrix pipeline (see the README).

Parses CIFs and flags site disorder (partial occupancy, or two-or-more atom labels sharing
the same fractional coordinates -- a mixed/substitutionally-disordered site, e.g. an anion
site that's 70% I / 30% Cl), and counts distinct elements per compound.

Expected input, and the default: ONE FLAT FOLDER of .cif files, no subfolders -- e.g.
whatever batch of CIFs you pulled from a database export or gathered together, all in the
same place. The class label comes from each CIF's own `_chemical_name_structure_type`
field (a standard ICSD tag) -- --label-source cif-tag, the default. CIFs missing that tag
can't be used for training and are dropped, with a warning naming each one.

  --label-source folder    (legacy alternative, for a folder-of-folders: one subfolder per
                             structure type, each holding that type's .cif files -- an
                             older, manually-curated layout that predates the flat-folder
                             default above). The subfolder NAME becomes the class label
                             instead of the CIF tag. This is NOT auto-detected -- pass it
                             explicitly if that's genuinely the layout; otherwise every
                             CIF is assumed to sit directly under --cif-root.

Either way, the class label becomes what every downstream step uses, all the way through
to what classifier_training_and_evaluation.py trains on.

A CIF that fails to parse at all is dropped as a "parse error", separately from one that
parses fine but is missing the structure-type tag (a "missing tag" drop, above). In
practice most parse errors turn out to be a specific, recoverable ICSD-export pattern: a
value containing a non-ASCII character (an unquoted Greek-letter structure-type name like
`γ−CuTi`, an unquoted accented author name) that was never wrapped in quotes, which
gemmi's strict CIF tokenizer refuses to read unquoted even though the underlying text is
perfectly valid UTF-8. By default, a CIF that fails gemmi's normal parse gets ONE retry
against a repaired copy with those values quoted (see repair_unquoted_unicode() and
parse_one_cif() below) before being counted as a genuine parse error -- pass
--no-repair-unicode-quoting to disable this and see the original, stricter counts. A CIF
recovered this way is flagged `quote_repaired=True` in the output csv, so you can always
find and spot-check exactly which rows depend on the repair.

Multiple-occupancy sites (e.g. a PrOI structure whose I site is actually mixed I/Cl or
I/Br): this script groups atom_site rows into distinct crystallographic SITES by
shared fractional coordinates (the same signal has_shared_coord_site already flagged),
and records each site's element:occupancy composition in the `site_compositions`
column (one site per `|`-separated entry, e.g. "Pr|O|Cl:0.3000,I:0.7000"), plus
`n_distinct_sites` (the compound's real site count -- 3 for that example) and
`disorder_unusable` (True only when a shared-coordinate site's occupancies can't be turned
into sensible weights at all -- unparseable, or summing to something implausible -- see
parse_one_cif()). `has_partial_occupancy`/`has_shared_coord_site` are kept exactly as
before, unchanged, so nothing about the default pipeline behaviour changes --
assign_roles.py's new --allow-multi-occupancy flag is what actually opts a run INTO using
`site_compositions`/`n_distinct_sites` instead of excluding every disordered CIF outright;
omit it and every downstream script behaves exactly as it did before this column existed.

Also new, and now REQUIRED by assign_roles.py's default mode: `position_compositions` --
same per-entry format as `site_compositions`, but keyed on TRUE crystallographic positions
(`n_true_distinct_positions` below) rather than deduplicated elements, so a compound like
CaBe2Ge2 (Ge on two symmetry-inequivalent, fully-ordered positions) gets "Ca|Be|Be|Ge|Ge"
(5 entries) instead of site_compositions's "Ca|Be|Ge" (3, collapsed). assign_roles.py's
default (multi-occupancy-resolved) mode ranks this, not site_compositions, so its role
assignment now reflects true position counts -- see assign_roles.py's own docstring.
`site_compositions`/`n_distinct_sites` themselves are no longer read by anything
downstream -- kept only for audit -- though `build_site_compositions()` is still called
internally (disorder_unusable/has_excess_vacancy still come from it; those two flags are
identical either way, see build_position_compositions()'s own docstring).
`--exclude-multi-occupancy` mode is unaffected by any of this either way -- it filters on
plain `elements`, never site_compositions/position_compositions.

Also new: `has_excess_vacancy` (True if any PURE, single-element site is vacant beyond
VACANCY_TOLERANCE -- occupancy < 0.90 at the default 0.10 tolerance). A pure site vacant by
up to 10% is still treated as fully that element's site (unchanged from before); beyond
that, the whole compound is flagged so assign_roles.py's default multi-occupancy-resolved
mode can exclude it -- see build_site_compositions()'s docstring for the exact rule and
VACANCY_TOLERANCE's comment for why this is a separate check from OCC_SUM_TOLERANCE (which
governs MIXED-site occupancy sums, a different thing).

`n_distinct_sites` deliberately tracks the SAME element-deduplication `n_elements`/
`elements` already does, not raw atom_site-row count: when the SAME element occupies two
(or more) symmetry-INEQUIVALENT positions with no disorder involved at either one -- e.g.
the CaBe2Ge2 structure type, an ordered subgroup of ThCr2Si2 where the two tetrahedral
layers that are symmetry-equivalent in ThCr2Si2 become crystallographically distinct, so
one element needs two separate atom_site rows despite the compound being fully ordered --
those rows collapse into ONE `site_compositions` entry, exactly like `elements` (a plain
set of symbols) already collapses them into one entry. `n_distinct_sites` only ever departs
from `n_elements` in the other direction, going LOWER, when a genuinely mixed/disordered
site merges two-or-more distinct elements into a single occupancy-weighted entry (the PrOI
example above: n_elements=4 -- Pr, O, Cl, I -- but n_distinct_sites=3, since the mixed
anion site is still one site). It never goes higher than n_elements, so a compound clean
and in-range by element count is always clean and in the same range by site count too.

Per-structure-type site-count consistency: every structure type (the `folder`/`struct_type`
label -- each CIF's own `_chemical_name_structure_type` tag by default) is expected to be
made up of the SAME number of distinct crystallographic sites across every CIF that carries
that label -- that's what makes it one structure type rather than several. This script now
votes on that number per label -- the CANONICAL site count for a structure type is whichever
`n_distinct_sites` value is most common among that label's CIFs with a reliable count (i.e.
`disorder_unusable=False` -- a CIF where a mixed site's occupancies couldn't be resolved has
an unreliable, likely undercounted `n_distinct_sites`, so it doesn't get a vote; ties broken
by the smaller site count) -- and records it in two new columns: `struct_type_canonical_sites`
(that label's voted-on site count, blank if the label has no reliable CIFs to vote with at
all) and `n_distinct_sites_matches_canonical` (True/False, blank if either the row itself is
disorder_unusable or its label has no canonical count). assign_roles.py's role-assignment
step (both with and without --allow-multi-occupancy) requires this to be True -- a CIF whose
own site count doesn't match the rest of its structure type is excluded and reported by
name, on the reasoning that a mismatch usually means either a genuinely different local
structure hiding under the same tag, or a parsing/data-quality issue with that specific CIF,
neither of which you want silently blended into one structure type's training examples. This
script prints a full diagnostic of how often this actually happens in the dataset (see
`compute_canonical_site_counts()` and the per-label breakdown near the end of `main()`) --
worth checking once and deciding whether it needs a closer look, since it's the data's own
answer to "how often is this an issue?", not a fixed assumption.

Usage:
    python3 scan.py --cif-root all_cifs --output cif_scan.csv
    python3 scan.py --cif-root my_old_nested_cifs --label-source folder --output cif_scan.csv
"""
import argparse
import csv
import os
import re
from collections import defaultdict, Counter

import gemmi


def parse_occ(o):
    try:
        # strip uncertainty like 0.500(3)
        return float(o.split('(')[0])
    except Exception:
        return None


def repair_unquoted_unicode(text):
    """Quotes bare (unquoted) CIF values that contain a non-ASCII character, so gemmi's
    strict CIF tokenizer -- which raises a parse error on a non-ASCII byte inside an
    UNQUOTED token -- can read them. This is a real, common ICSD-export pattern, not a
    corrupted file: e.g. `_chemical_name_structure_type γ−CuTi` (a valid, meaningful
    Greek-letter structure-type name) or a loop row like `primary Tencé, Sophie` (an
    accented author name) -- both perfectly valid UTF-8 text, just missing the quote marks
    CIF1.1 grammar requires around any value containing non-ASCII or embedded whitespace.

    Only ever called as a FALLBACK, after gemmi has already failed to parse the file as-is
    (see parse_one_cif) -- so this can only rescue a CIF that was previously a hard parse
    failure; it never changes anything for a file that already parses cleanly.

    Line-by-line: skips `;`-delimited multi-line text blocks entirely (already legally
    quoted, left untouched), skips any line that already contains a quote character
    (assumed already valid -- gemmi's failure is coming from elsewhere on that file), and
    for every other line containing a non-ASCII character, splits on the FIRST run of
    whitespace and wraps everything after it -- the value -- in single quotes. This
    correctly handles both a single unquoted non-ASCII token (`tag value` -> `tag
    'value'`) and a loop-body row whose value itself contains an embedded space (`primary
    Tencé, Sophie` -> `primary 'Tencé, Sophie'`), which is exactly the two patterns
    seen in this dataset's affected files.

    Returns (repaired_text, n_lines_repaired). Callers should re-parse the repaired text
    via gemmi.cif.read_string() and use gemmi.cif.as_string() (not find_value() directly)
    to extract any value that might have come from a repaired line, so the added quote
    marks don't end up baked into the extracted string -- see parse_one_cif()."""
    out_lines = []
    in_text_block = False
    n_repaired = 0
    for line in text.split('\n'):
        if line.strip().startswith(';'):
            in_text_block = not in_text_block
            out_lines.append(line)
            continue
        if in_text_block:
            out_lines.append(line)
            continue
        if any(ord(c) > 127 for c in line) and "'" not in line and '"' not in line:
            m = re.match(r'^(\s*\S+)(\s+)(\S.*\S|\S)\s*$', line)
            if m:
                head, _, value = m.groups()
                line = f"{head} '{value}'"
                n_repaired += 1
        out_lines.append(line)
    return '\n'.join(out_lines), n_repaired


# How far a shared-coordinate site's occupancies are allowed to sum from 1.0 and still be
# renormalized (ordinary refinement rounding, e.g. 0.69/0.30) rather than treated as
# unparseable/implausible data (disorder_unusable=True).
OCC_SUM_TOLERANCE = 0.05

# Maximum fraction of a PURE (single-element) site allowed to be vacant (1 - occupancy)
# before the whole compound gets excluded -- see build_site_compositions()'s "excess
# vacancy" handling below. A site up to this vacant (occupancy >= 1 - VACANCY_TOLERANCE,
# e.g. occupancy 0.90 at the default 0.10) is still treated as that element's site, same
# as full occupancy; anything vacant beyond this is judged too incomplete to trust as
# representative of that element's role and flags the whole compound via
# has_excess_vacancy, for assign_roles.py to exclude in its default (multi-occupancy-
# resolved) mode. This is a SEPARATE, independent check from OCC_SUM_TOLERANCE above --
# that one governs how far a MIXED site's several occupancies are allowed to sum from 1.0
# (refinement-rounding noise on an otherwise fully-occupied site); this one governs how
# empty a SINGLE-element site is allowed to be before it no longer counts as occupied at
# all.
VACANCY_TOLERANCE = 0.10


def build_site_compositions(sites):
    """Groups atom_site rows into distinct crystallographic SITES by shared fractional
    coordinates -- the same signal has_shared_coord_site (below) already flags -- and
    resolves each site's element:occupancy composition, for --allow-multi-occupancy runs
    (see assign_roles.py) to assign roles/compute descriptors from directly, instead of
    excluding every disordered CIF the way the default pipeline still does.

    A site with just one element resolves to that bare symbol -- a plain vacancy
    (occupancy < 1, nothing else sharing its coordinates) doesn't change which element's
    properties apply, only how "complete" the site is -- PROVIDED it's not vacant beyond
    VACANCY_TOLERANCE (occupancy >= 1 - VACANCY_TOLERANCE, e.g. >= 0.90 at the default
    0.10): a pure site vacant beyond that sets has_excess_vacancy=True for the whole
    compound (see below) rather than being silently accepted at any vacancy level. An
    unparseable occupancy value (parse_occ() returned None) is NOT treated as excess
    vacancy here -- there's nothing to compare against the threshold -- consistent with
    how a pure site's occupancy was never checked against anything before this existed. If
    that same bare symbol already showed up at an EARLIER coordinate -- i.e. this element
    occupies two (or more) symmetry-
    inequivalent positions, ordering rather than disorder (e.g. Ge1/Ge2 in the CaBe2Ge2
    structure type, both 100% Ge) -- it's skipped rather than added again, so it doesn't get
    a second role/site entry: this mirrors how `elements` (parse_one_cif's plain set of
    symbols) already collapses exactly this case down to one occurrence of that element.
    A site with two-or-more DIFFERENT elements sharing one coordinate is a genuine
    mixed/disordered site (e.g. I 0.7 / Cl 0.3): every member needs a parseable occupancy,
    and they must sum to within OCC_SUM_TOLERANCE of 1.0 (then get renormalized to sum
    exactly 1.0) -- anything else marks disorder_unusable rather than guessing at weights.
    A mixed site is always its own entry regardless of whether its member elements also
    appear elsewhere as pure sites -- only same-symbol PURE (single-element) coordinate
    groups get deduplicated against each other.

    Returns (site_compositions_str, n_distinct_sites, disorder_unusable, has_excess_vacancy).
    site_compositions_str is a `|`-joined list of per-site entries, each either a bare
    symbol ("Pr") or, for a mixed site, "Sym:frac,Sym:frac,..." with elements sorted
    alphabetically and fractions to 4dp (e.g. "Cl:0.3000,I:0.7000") -- e.g. a PrOI structure
    with a mixed I/Cl anion site becomes "Pr|O|Cl:0.3000,I:0.7000": n_distinct_sites=3, not
    4, because the mixed anion site is still a single site. Entries are ordered by first
    occurrence in `sites` (the CIF's own atom_site row order)."""
    coord_groups = defaultdict(list)
    order = []
    for s in sites:
        key = (s['x'], s['y'], s['z'])
        if key not in coord_groups:
            order.append(key)
        coord_groups[key].append(s)

    site_entries = []
    seen_pure_symbols = set()
    disorder_unusable = False
    has_excess_vacancy = False
    for key in order:
        elem_occs = []  # (symbol, occ_or_None), one per atom_site row at this coordinate
        for m in coord_groups[key]:
            match = re.match(r"([A-Z][a-z]?)", m['type_symbol'])
            if not match:
                disorder_unusable = True
                continue
            elem_occs.append((match.group(1), parse_occ(m['occ'])))
        if not elem_occs:
            continue

        if len(elem_occs) == 1:
            sym, occ = elem_occs[0]
            if occ is not None and occ < 1.0 - VACANCY_TOLERANCE:
                has_excess_vacancy = True
            if sym in seen_pure_symbols:
                continue  # same element, a different (symmetry-inequivalent) position -- not disorder
            seen_pure_symbols.add(sym)
            site_entries.append(sym)
            continue

        if any(occ is None for _, occ in elem_occs):
            disorder_unusable = True
            continue
        total = sum(occ for _, occ in elem_occs)
        if total <= 0 or abs(total - 1.0) > OCC_SUM_TOLERANCE:
            disorder_unusable = True
            continue
        merged = defaultdict(float)
        for sym, occ in elem_occs:
            merged[sym] += occ / total  # renormalize so the site's weights sum to exactly 1
        site_entries.append(",".join(f"{sym}:{frac:.4f}" for sym, frac in sorted(merged.items())))

    return "|".join(site_entries), len(site_entries), disorder_unusable, has_excess_vacancy


def build_position_compositions(sites):
    """Feeds assign_roles.py's default (multi-occupancy-resolved) mode role assignment --
    see its own docstring. Same coordinate-grouping and occupancy-weighting as
    build_site_compositions() above, but WITHOUT that function's
    same-symbol pure-element dedup: every distinct coordinate group gets its own entry,
    even when its element is identical to another group's. That's the difference between
    n_distinct_sites (build_site_compositions()'s count, element-deduplicated, e.g. 3 for
    CaBe2Ge2 -- Ca, Be, Ge) and n_true_distinct_positions (this function's count, e.g. 5 for
    CaBe2Ge2 -- Ca, Be, Be, Ge, Ge, since the two Be positions and two Ge positions are
    genuinely symmetry-inequivalent, not disorder). See n_true_distinct_positions's own
    comment in parse_one_cif() below for the CaBe2Ge2 example in full.

    Returns just the `|`-joined position_compositions string, same per-entry format as
    site_compositions ("Pr", or "Cl:0.3000,I:0.7000" for a genuinely mixed position) --
    disorder_unusable/has_excess_vacancy are identical to build_site_compositions()'s own
    (the pure-element dedup this skips never affects either flag) and the entry count is
    always n_true_distinct_positions by construction, so neither needs re-deriving here;
    callers that need those still call build_site_compositions() as before."""
    coord_groups = defaultdict(list)
    order = []
    for s in sites:
        key = (s['x'], s['y'], s['z'])
        if key not in coord_groups:
            order.append(key)
        coord_groups[key].append(s)

    position_entries = []
    for key in order:
        elem_occs = []
        for m in coord_groups[key]:
            match = re.match(r"([A-Z][a-z]?)", m['type_symbol'])
            if not match:
                continue  # disorder_unusable already flagged by build_site_compositions()
            elem_occs.append((match.group(1), parse_occ(m['occ'])))
        if not elem_occs:
            continue

        if len(elem_occs) == 1:
            sym, _occ = elem_occs[0]
            position_entries.append(sym)  # kept even if `sym` already appeared -- the
                                           # whole point, unlike build_site_compositions()
            continue

        if any(occ is None for _, occ in elem_occs):
            continue  # disorder_unusable
        total = sum(occ for _, occ in elem_occs)
        if total <= 0 or abs(total - 1.0) > OCC_SUM_TOLERANCE:
            continue  # disorder_unusable
        merged = defaultdict(float)
        for sym, occ in elem_occs:
            merged[sym] += occ / total
        position_entries.append(",".join(f"{sym}:{frac:.4f}" for sym, frac in sorted(merged.items())))

    return "|".join(position_entries)


def compute_canonical_site_counts(rows):
    """For each structure-type label (`folder`), determines the CANONICAL number of distinct
    crystallographic sites for that structure type by majority vote across every CIF of that
    label with a reliable `n_distinct_sites` (disorder_unusable=False -- see this module's
    docstring for why an unresolvable mixed site makes the count unreliable). Ties are broken
    by the SMALLEST tied site count (arbitrary but deterministic).

    Returns (canonical, votes):
      canonical: {label: n_sites}, only for labels with at least one reliable CIF -- a label
        with none (every one of its CIFs is disorder_unusable) is simply absent, since there's
        nothing to vote with.
      votes: {label: Counter({n_distinct_sites: count, ...})}, the raw tally behind each
        decision, for diagnostics (see main())."""
    votes = defaultdict(Counter)
    for r in rows:
        if not r['disorder_unusable']:
            votes[r['folder']][r['n_true_distinct_positions']] += 1

    canonical = {}
    for label, tally in votes.items():
        best_count = max(tally.values())
        tied = sorted(n for n, c in tally.items() if c == best_count)
        canonical[label] = tied[0]
    return canonical, votes


def parse_one_cif(path, repair_unicode_quoting=True):
    """Returns (row_dict_without_folder_or_label_fields, error_or_None).

    `repair_unicode_quoting` (default True): if gemmi's normal, strict parse fails, retry
    once against a repaired copy of the file's text (see repair_unquoted_unicode() above)
    before giving up -- rescues CIFs whose only problem is a bare non-ASCII value gemmi's
    CIF1.1 tokenizer refuses to accept unquoted. Purely a fallback: a file that already
    parses on the first attempt never goes through this at all, so this can only recover
    previously-lost CIFs, never change anything about one that already worked. Pass False
    to disable and get the old, strict-only behaviour (e.g. to reproduce results from
    before this existed, or to double check what fraction of "not readable" CIFs this
    specific fix accounts for)."""
    quote_repaired = False
    try:
        doc = gemmi.cif.read(path)
        block = doc.sole_block()
    except Exception as e:
        if not repair_unicode_quoting:
            return None, str(e)
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
            repaired_text, n_repaired = repair_unquoted_unicode(text)
            if n_repaired == 0:
                return None, str(e)  # nothing this repair pass could even attempt to fix
            doc = gemmi.cif.read_string(repaired_text)
            block = doc.sole_block()
            quote_repaired = True
        except Exception:
            return None, str(e)  # repair attempt itself failed -- report the ORIGINAL error

    # find_value() returns the raw token, quote marks and all, for anything that was
    # actually quoted in the source (repaired lines always are, by construction -- see
    # repair_unquoted_unicode()) -- as_string() strips them. This is a no-op for a plain
    # unquoted token, so it changes nothing for the overwhelming majority of files that
    # never go through repair.
    formula_sum = gemmi.cif.as_string(block.find_value("_chemical_formula_sum") or "") or None
    struct_type_tag = gemmi.cif.as_string(block.find_value("_chemical_name_structure_type") or "") or None

    # _atom_site_Wyckoff_symbol is present in database-sourced CIFs (e.g. ICSD) but pymatgen's
    # default CIF writer (Structure.to(fmt="cif"), no symmetry refinement -- what
    # fetch_mp_structures.py uses) omits it entirely. gemmi's block.find() requires every listed
    # tag to be present in the same loop, so try with Wyckoff first and fall back without it --
    # it isn't used anywhere below (disorder check, role assignment, descriptor matrix), only
    # carried in `sites` for informational purposes.
    tags_with_wyckoff = ["_atom_site_label", "_atom_site_type_symbol",
                          "_atom_site_symmetry_multiplicity", "_atom_site_Wyckoff_symbol",
                          "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
                          "_atom_site_occupancy"]
    tags_no_wyckoff = ["_atom_site_label", "_atom_site_type_symbol",
                        "_atom_site_symmetry_multiplicity",
                        "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
                        "_atom_site_occupancy"]

    table = block.find(tags_with_wyckoff)
    has_wyckoff = bool(table)
    if not table:
        table = block.find(tags_no_wyckoff)

    sites = []
    if table:
        for r in table:
            if has_wyckoff:
                sites.append(dict(label=r[0], type_symbol=r[1], mult=r[2], wyckoff=r[3],
                                   x=r[4], y=r[5], z=r[6], occ=r[7]))
            else:
                sites.append(dict(label=r[0], type_symbol=r[1], mult=r[2], wyckoff=None,
                                   x=r[3], y=r[4], z=r[5], occ=r[6]))
    else:
        return None, "no atom_site loop"

    occ_vals = [parse_occ(s['occ']) for s in sites]
    has_partial_occ = any(v is not None and abs(v - 1.0) > 1e-6 for v in occ_vals)

    coord_groups = defaultdict(list)
    for s in sites:
        coord_groups[(s['x'], s['y'], s['z'])].append(s['label'])
    has_shared_coord = any(len(v) > 1 for v in coord_groups.values())

    elems = set()
    for s in sites:
        m = re.match(r"([A-Z][a-z]?)", s['type_symbol'])
        if m:
            elems.add(m.group(1))

    site_compositions, n_distinct_sites, disorder_unusable, has_excess_vacancy = build_site_compositions(sites)

    # The TRUE number of distinct crystallographic positions -- unlike n_distinct_sites,
    # this does NOT collapse a genuinely-repeated pure element (e.g. Ge on two distinct,
    # fully-ordered positions) down to one entry. Used for canonical-position-count matching
    # (see compute_canonical_site_counts() and its call site below) AND, via
    # position_compositions just below, by assign_roles.py's default-mode role assignment.
    n_true_distinct_positions = len(coord_groups)

    # See build_position_compositions()'s own docstring. Read by assign_roles.py's default
    # (multi-occupancy-resolved) mode instead of site_compositions -- see its docstring.
    position_compositions = build_position_compositions(sites)

    return dict(
        struct_type_tag=struct_type_tag,
        formula_sum=formula_sum,
        n_sites=len(sites),
        n_elements=len(elems),
        elements="|".join(sorted(elems)),
        has_partial_occupancy=has_partial_occ,
        has_shared_coord_site=has_shared_coord,
        site_compositions=site_compositions,
        position_compositions=position_compositions,
        n_distinct_sites=n_distinct_sites,
        n_true_distinct_positions=n_true_distinct_positions,
        disorder_unusable=disorder_unusable,
        has_excess_vacancy=has_excess_vacancy,
        quote_repaired=quote_repaired,
    ), None


def scan(cif_root, label_source, repair_unicode_quoting=True):
    rows, errors, missing_tag = [], [], []

    if label_source == "folder":
        for struct_dir in sorted(os.listdir(cif_root)):
            sdir = os.path.join(cif_root, struct_dir)
            if not os.path.isdir(sdir):
                continue
            for fn in sorted(os.listdir(sdir)):
                if not fn.endswith(".cif"):
                    continue
                parsed, err = parse_one_cif(os.path.join(sdir, fn), repair_unicode_quoting)
                if err:
                    errors.append((struct_dir, fn, err))
                    continue
                rows.append(dict(folder=struct_dir, filename=fn,
                                  struct_type=parsed["struct_type_tag"] or struct_dir,
                                  **{k: v for k, v in parsed.items() if k != "struct_type_tag"}))
    else:  # cif-tag
        for fn in sorted(os.listdir(cif_root)):
            if not fn.endswith(".cif"):
                continue
            parsed, err = parse_one_cif(os.path.join(cif_root, fn), repair_unicode_quoting)
            if err:
                errors.append(("", fn, err))
                continue
            tag = parsed["struct_type_tag"]
            if not tag:
                missing_tag.append(fn)
                continue
            rows.append(dict(folder=tag, filename=fn, struct_type=tag,
                              **{k: v for k, v in parsed.items() if k != "struct_type_tag"}))

    return rows, errors, missing_tag


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cif-root", required=True)
    parser.add_argument("--output", default="cif_scan.csv")
    parser.add_argument("--min-elements", type=int, default=2)
    parser.add_argument("--max-elements", type=int, default=5,
                         help="Default 5 -- this pipeline's role system now covers A-E "
                              "(5 roles), up from A-D, specifically so structure types like "
                              "CaBe2Ge2 (a genuine 5-distinct-site structure type) can be "
                              "used. See assign_roles.py's docstring.")
    parser.add_argument("--label-source", choices=["folder", "cif-tag"], default="cif-tag",
                         help="Default: cif-tag -- one flat folder of .cif files, labeled "
                              "by each CIF's own _chemical_name_structure_type tag (see "
                              "this script's docstring). Pass --label-source folder only "
                              "for an older folder-of-folders dataset -- this is never "
                              "auto-detected, so pass it explicitly if that's the layout.")
    parser.add_argument("--no-repair-unicode-quoting", action="store_true",
                         help="Disable the unquoted-non-ASCII repair fallback (see "
                              "repair_unquoted_unicode()'s docstring) and go back to gemmi's "
                              "strict-only parse: a CIF whose only problem is a bare "
                              "non-ASCII value (e.g. an unquoted Greek-letter structure-type "
                              "name, or an unquoted accented author name) will count as a "
                              "parse error again instead of being recovered. On by default "
                              "-- this only ever rescues files that were previously hard "
                              "parse failures, it never changes anything for a file that "
                              "already parsed. Pass this flag to reproduce pre-fix results, "
                              "or to see how many of the 'not readable' CIFs this specific "
                              "fix accounts for (diff --output between two runs).")
    args = parser.parse_args()
    repair_unicode_quoting = not args.no_repair_unicode_quoting

    label_source = args.label_source
    print(f"Using --label-source={label_source}.")
    if label_source == "cif-tag":
        print("  (flat folder: class label = each CIF's own _chemical_name_structure_type tag)")
    else:
        print("  (folder-of-folders: class label = subfolder name)")
    print(f"  (unquoted-non-ASCII repair fallback: "
          f"{'ON' if repair_unicode_quoting else 'OFF (--no-repair-unicode-quoting)'})")

    rows, errors, missing_tag = scan(args.cif_root, label_source, repair_unicode_quoting)
    n_quote_repaired = sum(1 for r in rows if r.get('quote_repaired'))
    print(f"\nParsed {len(rows)} usable CIFs, {len(errors)} parse errors"
          + (f", {len(missing_tag)} skipped for missing structure-type tag" if label_source == "cif-tag" else ""))
    if n_quote_repaired:
        print(f"  ({n_quote_repaired} of those {len(rows)} only parsed because of the "
              f"unquoted-non-ASCII repair fallback -- see 'quote_repaired' in the output csv "
              f"to find them again; they'd otherwise have landed in the {len(errors)} parse "
              f"errors above)")
    if errors:
        for e in errors[:20]:
            print("ERR", e)
    if missing_tag:
        print(f"\n[warning] {len(missing_tag)} CIFs had no _chemical_name_structure_type tag "
              f"and were DROPPED (can't be used for training without a label):")
        for fn in missing_tag[:20]:
            print("  ", fn)
        if len(missing_tag) > 20:
            print(f"  ... and {len(missing_tag) - 20} more")

    if not rows:
        raise SystemExit("No usable CIFs found -- nothing to write.")

    canonical_sites, vote_info = compute_canonical_site_counts(rows)
    for r in rows:
        c = canonical_sites.get(r['folder'])
        r['struct_type_canonical_sites'] = c if c is not None else ''
        if c is None or r['disorder_unusable']:
            r['n_distinct_sites_matches_canonical'] = ''
        else:
            r['n_distinct_sites_matches_canonical'] = (r['n_true_distinct_positions'] == c)

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {args.output}")

    labels_with_disagreement = {label: tally for label, tally in vote_info.items() if len(tally) > 1}
    labels_with_no_reliable_cif = sorted(set(r['folder'] for r in rows) - set(vote_info.keys()))
    reliable_rows = [r for r in rows if not r['disorder_unusable'] and r['folder'] in canonical_sites]
    outlier_rows = [r for r in reliable_rows if r['n_true_distinct_positions'] != canonical_sites[r['folder']]]
    print(f"\nStructure-type site-count consistency (every CIF under one structure-type "
          f"label is expected to have the SAME n_distinct_sites): {len(labels_with_disagreement)} "
          f"/ {len(vote_info)} labels with a reliable count have internal disagreement; "
          f"{len(outlier_rows)} / {len(reliable_rows)} reliable CIFs don't match their own "
          f"label's canonical (majority-vote) site count -- these will be excluded once "
          f"assign_roles.py filters on n_distinct_sites_matches_canonical.")
    if labels_with_disagreement:
        print("  Labels with disagreement (canonical <- vote breakdown, worst first):")
        for label, tally in sorted(labels_with_disagreement.items(),
                                    key=lambda kv: -sum(kv[1].values()))[:20]:
            print(f"    {label}: canonical={canonical_sites[label]} <- {dict(sorted(tally.items()))}")
    if labels_with_no_reliable_cif:
        print(f"  {len(labels_with_no_reliable_cif)} label(s) have NO reliable CIF to vote "
              f"with at all (every CIF under that label is disorder_unusable) -- every CIF "
              f"under these labels is excluded regardless of --allow-multi-occupancy, since "
              f"there's nothing to compare against: {labels_with_no_reliable_cif[:20]}"
              + (f" ... and {len(labels_with_no_reliable_cif) - 20} more" if len(labels_with_no_reliable_cif) > 20 else ""))

    n_elem_counter = Counter(r['n_elements'] for r in rows)
    print("\nDistinct-element-count distribution:", dict(sorted(n_elem_counter.items())))

    clean = [r for r in rows if not r['has_partial_occupancy'] and not r['has_shared_coord_site']]
    print(f"\nCIFs with NO partial occupancy and NO shared-coordinate sites: {len(clean)} / {len(rows)}")

    disordered = [r for r in rows if r not in clean]
    multi_occ_usable = [r for r in disordered if not r['disorder_unusable'] and not r['has_excess_vacancy']]
    if disordered:
        n_vacancy_excluded = sum(1 for r in disordered if not r['disorder_unusable'] and r['has_excess_vacancy'])
        print(f"  Of the {len(disordered)} disordered CIFs, {len(multi_occ_usable)} have "
              f"resolvable site occupancies and are usable in assign_roles.py's default "
              f"multi-occupancy-resolved mode (pass --exclude-multi-occupancy there to drop "
              f"them instead); "
              f"{len(disordered) - len(multi_occ_usable) - n_vacancy_excluded} have "
              f"unparseable/implausible occupancies (disorder_unusable=True) and are dropped "
              f"either way; {n_vacancy_excluded} have a pure site vacant beyond "
              f"VACANCY_TOLERANCE ({VACANCY_TOLERANCE:.0%}, has_excess_vacancy=True) and are "
              f"excluded from the default multi-occupancy-resolved mode for that reason "
              f"(also dropped either way, since --exclude-multi-occupancy drops any "
              f"disordered CIF regardless of vacancy fraction).")

    lo, hi = args.min_elements, args.max_elements
    clean_range = [r for r in clean if lo <= r['n_elements'] <= hi]
    print(f"\nClean CIFs with {lo}-{hi} distinct elements: {len(clean_range)}")

    by_struct = Counter(r['folder'] for r in clean_range)
    print(f"\nPer structure-type class (clean, {lo}-{hi} elements) -- {len(by_struct)} distinct classes found:")
    for k, v in sorted(by_struct.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
