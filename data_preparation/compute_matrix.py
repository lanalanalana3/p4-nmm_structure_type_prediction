import csv
from itertools import combinations

PROP_ORDER = [
    "atomic_number","atomic_weight","atomic_radius","covalent_radius","metallic_radius",
    "single_bond_radius","zunger_radii_sum","ionic_radius","crystal_radius",
    "en_pauling","en_martynov_batsanov","en_gordy","en_mulliken","en_allred_rochow",
    "metallic_valence","n_valence_electrons","n_outer_shell_electrons","period_number",
    "group_number","family_number","l_quantum_number","melting_point","boiling_point",
    "density","first_ionization_energy","electrical_conductivity","specific_heat",
    "heat_of_fusion","heat_of_vaporization","thermal_conductivity","heat_of_atomization",
    "polarizability","mendeleev_number",
]
# assign_roles.py ranks a compound's 2-5 elements/sites by Mendeleev number and assigns
# raw roles A (lowest) through E (highest), anchoring A/E to the extremes and filling
# whatever's left over in the middle (0-3 elements/sites) into B/C/D -- see its docstring.
# The descriptor matrix, though, always has exactly 3 role slots: A, C, E. B/C/D (however
# many are actually populated for a given compound) get averaged together into that single
# final "C" -- see collapse_to_final_roles() -- so a compound's descriptor width never
# depends on how many raw elements/sites it had beyond the fact that A and E are always
# populated (>=2 elements) and C is populated only when there was something in the middle
# (>=3 elements). This is what ROLES/PAIRS below describe: the FINAL, collapsed roles, not
# the raw A-E assign_roles.py writes to compounds_with_roles.csv.
RAW_ROLES = ["A", "B", "C", "D", "E"]
MIDDLE_RAW_ROLES = ["B", "C", "D"]
ROLES = ["A", "C", "E"]
PAIRS = list(combinations(ROLES, 2))  # 3 pairs, AC AE CE

def load_element_table(path):
    table = {}
    with open(path) as f:
        r = csv.DictReader(f)
        # build_reference2.py drops any property missing for more than its 20% threshold
        # before ever writing this file, so a property in PROP_ORDER (e.g. metallic_radius,
        # missing for 37% of elements) may simply not be a column here. Rather than KeyError
        # on the first row, drop it from PROP_ORDER in place -- same mutate-the-module-list
        # pattern build_final_csv.py's --exclude-properties already uses -- so every function
        # that reads PROP_ORDER downstream (compute_row_descriptors, descriptor_column_names)
        # picks up the reduced set automatically and no {property}_* columns get generated
        # for a property this reference table doesn't have.
        available = set(r.fieldnames or [])
        missing_from_table = [p for p in PROP_ORDER if p not in available]
        if missing_from_table:
            print(f"[load_element_table] {path} doesn't have column(s) {missing_from_table} "
                  f"(likely dropped by build_reference2.py's missing-value threshold) -- "
                  f"excluding {'it' if len(missing_from_table) == 1 else 'them'} from every "
                  f"descriptor column rather than failing.")
            PROP_ORDER[:] = [p for p in PROP_ORDER if p in available]
        for row in r:
            el = row["element"]
            vals = {}
            for p in PROP_ORDER:
                v = row[p]
                vals[p] = float(v) if v not in (None, "") else None
            table[el] = vals
    return table

def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float) and x.is_integer():
        return repr(x)
    return repr(x)

def resolve_site_values(site_value, elem_table):
    """site_value is whatever assign_roles.py wrote for one role: an ordinary bare element
    symbol ("Cu"), OR, from an --allow-multi-occupancy run, a mixed-site composition string
    ("Cl:0.3000,I:0.7000" -- see scan.py's build_site_compositions()). A bare symbol is
    resolved exactly as before -- a single elem_table lookup, unchanged. A composite string
    is resolved as the OCCUPANCY-WEIGHTED AVERAGE of each member element's value, per
    property -- e.g. 0.3 x Cl's ionic_radius + 0.7 x I's ionic_radius -- matching the same
    weights assign_roles.py used to rank that site's Mendeleev number in the first place.
    Weights are renormalized here too (defensive; they should already sum to 1). A property
    missing for ANY member element makes that whole {property, site} value None rather than
    silently averaging over fewer terms, same as any other missing-value case in this
    pipeline."""
    if ":" not in site_value:
        return elem_table.get(site_value, {p: None for p in PROP_ORDER})
    pairs = []
    for part in site_value.split(","):
        sym, frac = part.split(":")
        pairs.append((sym, float(frac)))
    total_w = sum(w for _, w in pairs)
    out = {}
    for p in PROP_ORDER:
        weighted, ok = 0.0, True
        for sym, w in pairs:
            v = elem_table.get(sym, {}).get(p)
            if v is None:
                ok = False
                break
            weighted += v * w
        out[p] = (weighted / total_w) if ok else None
    return out

def collapse_to_final_roles(role_elements, elem_table):
    """role_elements: dict of RAW roles as assign_roles.py wrote them, e.g. {'A': 'Cu',
    'B': 'As', 'E': 'O'} (only populated roles present; up to all of RAW_ROLES) -- a role's
    value may be an ordinary bare symbol or, from an --allow-multi-occupancy run, a
    mixed-site composition string like "Cl:0.3000,I:0.7000" (see resolve_site_values()).

    Resolves each raw role to its per-property values, then collapses down to the 3 FINAL
    roles this matrix actually has columns for: role_A and role_E pass through unchanged
    (each is always either the single lowest- or highest-ranked element/site, or absent for
    a compound with fewer than 2 elements, which shouldn't happen); role_C becomes the
    UNWEIGHTED per-property average across whichever of role_B/role_C/role_D are actually
    populated (0 to 3 of them) -- e.g. a 4-element compound's raw B and C average together
    into the final C, a 5-element compound's raw B/C/D all three average together, and a
    2-element compound (no middle roles at all) simply has no final C. A property missing
    for ANY populated middle role makes that whole {property, final-C} value None, same as
    every other missing-value case in this pipeline, rather than silently averaging over
    fewer terms.

    Returns {role: {prop: value_or_None}} using only keys from ROLES ('A', 'C', 'E') that
    are actually populated for this compound."""
    raw_values = {r: resolve_site_values(role_elements[r], elem_table)
                  for r in RAW_ROLES if role_elements.get(r)}

    final = {}
    if "A" in raw_values:
        final["A"] = raw_values["A"]
    if "E" in raw_values:
        final["E"] = raw_values["E"]
    middle_present = [r for r in MIDDLE_RAW_ROLES if r in raw_values]
    if middle_present:
        combined = {}
        for p in PROP_ORDER:
            vals = [raw_values[r][p] for r in middle_present]
            combined[p] = (sum(vals) / len(vals)) if all(v is not None for v in vals) else None
        final["C"] = combined
    return final


def compute_row_descriptors(role_elements, elem_table):
    """role_elements: dict of RAW roles A-E as assign_roles.py wrote them (see
    collapse_to_final_roles()). Internally collapses B/C/D into a single final C before
    computing anything -- every descriptor column below is in terms of the 3 final roles
    (A, C, E), never the raw ones.
    Returns dict of {column_name: value_or_None} for all descriptor columns."""
    out = {}
    values_by_role = collapse_to_final_roles(role_elements, elem_table)  # role -> {prop: value_or_None}
    present_roles = [r for r in ROLES if r in values_by_role]

    for prop in PROP_ORDER:
        # individual A/C/E
        prop_vals = {}  # role -> value (may be None)
        for r in ROLES:
            key = f"{prop}_{r}"
            if r in values_by_role:
                v = values_by_role[r][prop]
                out[key] = v
                prop_vals[r] = v
            else:
                out[key] = None

        present_vals = [prop_vals[r] for r in present_roles]
        all_present_have_value = all(v is not None for v in present_vals) and len(present_vals) > 0

        # average of all present
        out[f"{prop}_avg_all"] = (sum(present_vals) / len(present_vals)) if all_present_have_value else None
        # standalone smallest / largest
        out[f"{prop}_min"] = min(present_vals) if all_present_have_value else None
        out[f"{prop}_max"] = max(present_vals) if all_present_have_value else None

        # two largest / two smallest / extremes (need >=2 present elements, all with values)
        if all_present_have_value and len(present_vals) >= 2:
            s_desc = sorted(present_vals, reverse=True)
            top2 = s_desc[:2]
            bot2 = sorted(present_vals)[:2]
            lo, hi = min(present_vals), max(present_vals)

            out[f"{prop}_sum_2largest"] = top2[0] + top2[1]
            out[f"{prop}_diff_2largest"] = top2[0] - top2[1]
            out[f"{prop}_ratio_2largest"] = (top2[0] / top2[1]) if top2[1] != 0 else None
            out[f"{prop}_avg_2largest"] = (top2[0] + top2[1]) / 2

            out[f"{prop}_sum_2smallest"] = bot2[0] + bot2[1]
            out[f"{prop}_diff_2smallest"] = bot2[1] - bot2[0]
            out[f"{prop}_ratio_2smallest"] = (bot2[1] / bot2[0]) if bot2[0] != 0 else None
            out[f"{prop}_avg_2smallest"] = (bot2[0] + bot2[1]) / 2

            out[f"{prop}_sum_extremes"] = hi + lo
            out[f"{prop}_diff_extremes"] = hi - lo
            out[f"{prop}_ratio_extremes"] = (hi / lo) if lo != 0 else None
            out[f"{prop}_avg_extremes"] = (hi + lo) / 2
        else:
            for suffix in ["sum_2largest","diff_2largest","ratio_2largest","avg_2largest",
                           "sum_2smallest","diff_2smallest","ratio_2smallest","avg_2smallest",
                           "sum_extremes","diff_extremes","ratio_extremes","avg_extremes"]:
                out[f"{prop}_{suffix}"] = None

        # all pairwise combinations (identity-based, directional A/B not magnitude-sorted)
        for r1, r2 in PAIRS:
            v1 = prop_vals.get(r1)
            v2 = prop_vals.get(r2)
            base = f"{prop}_{r1}{r2}"
            if v1 is not None and v2 is not None:
                out[f"{base}_sum"] = v1 + v2
                out[f"{base}_diff"] = v1 - v2
                out[f"{base}_ratio"] = (v1 / v2) if v2 != 0 else None
                out[f"{base}_avg"] = (v1 + v2) / 2
            else:
                out[f"{base}_sum"] = None
                out[f"{base}_diff"] = None
                out[f"{base}_ratio"] = None
                out[f"{base}_avg"] = None
    return out

def descriptor_column_names():
    cols = []
    for prop in PROP_ORDER:
        cols.append(f"{prop}_avg_all")
        for r in ROLES:
            cols.append(f"{prop}_{r}")
        for r1, r2 in PAIRS:
            base = f"{prop}_{r1}{r2}"
            cols += [f"{base}_sum", f"{base}_diff", f"{base}_ratio", f"{base}_avg"]
        for suffix in ["sum_2largest","diff_2largest","ratio_2largest","avg_2largest",
                       "sum_2smallest","diff_2smallest","ratio_2smallest","avg_2smallest",
                       "sum_extremes","diff_extremes","ratio_extremes","avg_extremes"]:
            cols.append(f"{prop}_{suffix}")
        cols.append(f"{prop}_min")
        cols.append(f"{prop}_max")
    return cols

if __name__ == "__main__":
    cols = descriptor_column_names()
    print(f"{len(cols)} descriptor columns per compound ({len(PROP_ORDER)} properties x {len(cols)//len(PROP_ORDER)} formulas)")
