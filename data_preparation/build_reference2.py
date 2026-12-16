"""
Step 3 of 4 in the CIF -> descriptor-matrix pipeline (see the README) -- and the one
step you usually DON'T need to re-run for a new project. This builds an element (row) x
property (column) lookup table that's purely about individual elements, not about any
particular compound or structure type, so the existing element_reference_values.csv already
covers any new CIFs whose elements are all in the ELEMENTS list below. Only re-run this if
build_final_csv.py warns that some elements referenced in the CIFs are missing -- add them
to ELEMENTS below (and to ELECTRICAL_CONDUCTIVITY_S_PER_M if you have a source for that
property; it's left as None otherwise) and re-run.

Any property missing for more than MISSING_THRESHOLD (default 20%) of the elements below is
dropped entirely -- not written to either output file -- rather than being carried forward and
median-imputed per class subset all the way down in feature_selection/. A property that isn't
even defined for most elements (e.g. metallic_radius, which mendeleev only populates for
metals) would otherwise silently get a filled-in value for the majority of elements it was
never actually measured for. Dropping it here, once, means it never becomes a raw descriptor
column in the first place, so it also can't appear in any pairwise-engineered column built from
it later -- one place to enforce this, not one per downstream script. This is a DIFFERENT axis
of missingness from a compound's role_C columns being empty because that compound only has 2
elements/sites -- that's expected by construction and is not affected by this filter at all,
since it happens later, per-compound, when build_final_csv.py looks up these per-element values
for each site role.

SINGLE SOURCE PER PROPERTY. Every property is taken from exactly ONE source (see
PROPERTY_SOURCE below) -- values from different sources are never mixed within a property, so
each property has one consistent set of units and one definition. Where the chosen source has
no value for an element, the value is left missing (and median-imputed downstream) rather than
filled in from another source. The source for each property is the Oliynyk dataset (shipped
with the CBFV package), the mendeleev package, or periodictable.com, chosen as follows:
  - Oliynyk: all five electronegativity scales (mendeleev's Pauling values mix two compilations
    and its other scales are computed by formulas that don't reproduce the published scales),
    valence electrons (mendeleev counts f electrons, e.g. Lu = 17), and the properties mendeleev
    lacks or covers poorly (group, family number, metallic valence, Zunger radii sum, heat of
    fusion, specific heat, thermal conductivity).
  - periodictable.com: electrical conductivity (hand-transcribed below).
  - mendeleev: everything else. Covalent radius uses Cordero et al. (2008) and single-bond radius
    Pyykko & Atsumi (2009), so the two are different compilations rather than identical columns.
    Outer-shell electrons = electrons in the ns and np subshells, where n is the period (so Pd,
    [Kr] 4d10, has 0).

Requires: pip install mendeleev CBFV

Usage:
    python3 build_reference2.py --output-dir .
"""
import argparse
import csv
import os
import re

from mendeleev import element

ELEMENTS = ['Ac','Ag','Al','Am','As','Au','B','Ba','Be','Bi','Br','C','Ca','Cd','Ce','Cf','Cl','Cm','Co','Cr','Cs','Cu',
            'Dy','Er','Es','Eu','F','Fe','Ga','Gd','Ge','H','Hf','Hg','Ho','I','In','Ir','K','La','Li','Lu','Mg','Mn',
            'Mo','N','Na','Nb','Nd','Ni','Np','O','Os','P','Pa','Pb','Pd','Pr','Pt','Pu','Rb','Re','Rh','Ru','S',
            'Sb','Sc','Se','Si','Sm','Sn','Sr','Ta','Tb','Tc','Te','Th','Ti','Tl','Tm','U','V','W','Xe','Y','Yb','Zn','Zr']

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

MISSING_THRESHOLD = 0.20  # drop any property missing for MORE than this fraction of elements

# ---- the ONE source used for each property (never mixed within a property) ----
OLIYNYK_PROPS = {
    "n_valence_electrons", "en_pauling", "en_martynov_batsanov", "en_gordy", "en_mulliken",
    "en_allred_rochow", "group_number", "family_number", "metallic_valence", "zunger_radii_sum",
    "heat_of_fusion", "specific_heat", "thermal_conductivity",
}
PROPERTY_SOURCE = {p: ("oliynyk" if p in OLIYNYK_PROPS else
                       "periodictable.com" if p == "electrical_conductivity" else "mendeleev")
                   for p in PROP_ORDER}

# ---- source 1: oliynyk.csv (primary; from the Oliynyk elemental-property compilation) ----
# Locate it via the installed CBFV package itself rather than a hardcoded dist-packages path,
# so this works regardless of which machine/conda-env/Python version it's installed under.
import CBFV
_oliynyk_path = os.path.join(os.path.dirname(CBFV.__file__), "element_properties", "oliynyk.csv")
if not os.path.exists(_oliynyk_path):
    raise SystemExit(f"Couldn't find oliynyk.csv where expected ({_oliynyk_path}) -- the CBFV "
                      f"package install may be laid out differently. Find it with: "
                      f"python3 -c \"import CBFV, os; print(os.path.dirname(CBFV.__file__))\" "
                      f"and adjust _oliynyk_path above.")
oliynyk_rows = {r['element']: r for r in csv.DictReader(open(_oliynyk_path))}

def f(v):
    if v is None or v == '':
        return None
    try:
        return float(v)
    except ValueError:
        return None

OLIYNYK_MAP = {
    "atomic_number": "Atomic_Number", "atomic_weight": "Atomic_Weight",
    "atomic_radius": "Atomic_Radius", "covalent_radius": "Covalent_Radius",
    "zunger_radii_sum": "Zunger_radii_sum", "ionic_radius": "ionic_radius",
    "crystal_radius": "crystal_radius", "en_pauling": "Pauling_Electronegativity",
    "en_martynov_batsanov": "MB_electonegativity", "en_gordy": "Gordy_electonegativity",
    "en_mulliken": "Mulliken_EN", "en_allred_rochow": "Allred-Rockow_electronegativity",
    "metallic_valence": "metallic_valence", "n_valence_electrons": "number_of_valence_electrons",
    "n_outer_shell_electrons": "outer_shell_electrons", "period_number": "Period",
    "group_number": "group", "family_number": "families", "l_quantum_number": "l_quantum_number",
    "melting_point": "Melting_point_(K)", "boiling_point": "Boiling_Point_(K)",
    "density": "Density_(g/mL)", "first_ionization_energy": "1st_ionization_potential_(kJ/mol)",
    "specific_heat": "specific_heat_(J/g_K)_", "heat_of_fusion": "heat_of_fusion_(kJ/mol)_",
    "heat_of_vaporization": "heat_of_vaporization_(kJ/mol)_",
    "thermal_conductivity": "thermal_conductivity_(W/(m_K))_",
    "heat_of_atomization": "heat_atomization(kJ/mol)", "polarizability": "polarizability(A^3)",
    "mendeleev_number": "Mendeleev_Number",
}

# ---- source 2: mendeleev (the properties not assigned to Oliynyk or periodictable.com) ----
BLOCK_TO_L = {"s": 0, "p": 1, "d": 2, "f": 3}

def outer_shell_electrons(econf_str, period):
    """Number of electrons in the ns and np subshells, where n is the element's period.
    (The ns/np subshells of the period's own shell are never inside the noble-gas core, so
    reading the written configuration is enough. Pd, [Kr] 4d10, correctly gives 0.)"""
    if not econf_str or period is None:
        return None
    total = 0
    for tok in econf_str.replace("]", "] ").split():
        m = re.match(r"(\d+)([spdfg])(\d*)", tok)
        if m and int(m.group(1)) == period and m.group(2) in "sp":
            total += int(m.group(3)) if m.group(3) else 1
    return total

def _safe_call(bound_method):
    try:
        return bound_method()
    except Exception:
        return None

def pick_ionic_crystal_radius(el):
    if not el.ionic_radii:
        return None, None
    candidates = [r for r in el.ionic_radii if r.coordination == "VI"] or list(el.ionic_radii)
    reliable = [r for r in candidates if r.most_reliable]
    pool = reliable or candidates
    pool_sorted = sorted(pool, key=lambda r: abs(r.charge))
    best = pool_sorted[0]
    return best.ionic_radius, best.crystal_radius

def mendeleev_properties(symbol):
    lookup_symbol = "H" if symbol == "D" else symbol
    el = element(lookup_symbol)
    ion_r, cryst_r = pick_ionic_crystal_radius(el)
    grp = el.group
    group_id = grp.group_id if grp is not None else None
    try:
        first_ie = el.ionenergies.get(1)
    except Exception:
        first_ie = None
    return {
        "atomic_number": el.atomic_number,
        "atomic_weight": (2.014 if symbol == "D" else el.atomic_weight),
        "atomic_radius": el.atomic_radius,
        "covalent_radius": el.covalent_radius_cordero,
        "metallic_radius": el.metallic_radius,
        "single_bond_radius": el.covalent_radius_pyykko,
        "zunger_radii_sum": None,
        "ionic_radius": ion_r,
        "crystal_radius": cryst_r,
        "en_pauling": el.en_pauling,
        "en_martynov_batsanov": _safe_call(el.electronegativity_martynov_batsanov),
        "en_gordy": _safe_call(el.electronegativity_gordy),
        "en_mulliken": _safe_call(el.electronegativity_mulliken),
        "en_allred_rochow": _safe_call(el.electronegativity_allred_rochow),
        "metallic_valence": None,
        "n_valence_electrons": el.nvalence(),
        "n_outer_shell_electrons": outer_shell_electrons(el.econf, el.period),
        "period_number": el.period,
        "group_number": group_id,
        "family_number": None,   # taken from Oliynyk only
        "l_quantum_number": BLOCK_TO_L.get(el.block),
        "melting_point": el.melting_point,
        "boiling_point": el.boiling_point,
        "density": el.density,
        "first_ionization_energy": first_ie,
        "electrical_conductivity": None,
        "specific_heat": el.specific_heat_capacity,
        "heat_of_fusion": el.fusion_heat,
        "heat_of_vaporization": el.evaporation_heat,
        "thermal_conductivity": el.thermal_conductivity,
        "heat_of_atomization": el.heat_of_formation,
        "polarizability": el.dipole_polarizability,
        "mendeleev_number": getattr(el, SCALE_ATTR),
    }

# ---- source 3: periodictable.com electrical conductivity (S/m), hand-transcribed from fetch ----
ELECTRICAL_CONDUCTIVITY_S_PER_M = {
    "Li": 1.1e7, "Be": 2.5e7, "B": 1e-4, "C": 1e5, "Na": 2.1e7, "Mg": 2.3e7, "Al": 3.8e7,
    "Si": 1e3, "P": 1e7, "S": 1e-15, "Cl": 1e-2, "K": 1.4e7, "Ca": 2.9e7, "Sc": 1.8e6,
    "Ti": 2.5e6, "V": 5e6, "Cr": 7.9e6, "Mn": 6.2e5, "Fe": 1e7, "Co": 1.7e7, "Ni": 1.4e7,
    "Cu": 5.9e7, "Zn": 1.7e7, "Ga": 7.1e6, "Ge": 2e3, "As": 3.3e6, "Se": None, "Br": 1e-10,
    "Rb": 8.3e6, "Sr": 7.7e6, "Y": 1.8e6, "Zr": 2.4e6, "Nb": 6.7e6, "Mo": 2e7, "Tc": 5e6,
    "Ru": 1.4e7, "Rh": 2.3e7, "Pd": 1e7, "Ag": 6.2e7, "Cd": 1.4e7, "In": 1.2e7, "Sn": 9.1e6,
    "Sb": 2.5e6, "Te": 1e4, "I": 1e-7, "Cs": 5e6, "Ba": 2.9e6, "La": 1.6e6, "Ce": 1.4e6,
    "Pr": 1.4e6, "Nd": 1.6e6, "Pm": 1.3e6, "Sm": 1.1e6, "Eu": 1.1e6, "Gd": 7.7e5, "Tb": 8.3e5,
    "Dy": 1.1e6, "Ho": 1.1e6, "Er": 1.2e6, "Tm": 1.4e6, "Yb": 3.6e6, "Lu": 1.8e6, "Hf": 3.3e6,
    "Ta": 7.7e6, "W": 2e7, "Re": 5.6e6, "Os": 1.2e7, "Ir": 2.1e7, "Pt": 9.4e6, "Au": 4.5e7,
    "Hg": 1e6, "Tl": 6.7e6, "Pb": 4.8e6, "Bi": 7.7e5, "Po": 2.3e6, "Ra": 1e6, "Th": 6.7e6,
    "Pa": 5.6e6, "U": 3.6e6, "Np": 8.3e5, "Pu": 6.7e5,
    # non-metals / noble gases / not applicable / not measured -> left out (None by default below)
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output-dir", default=".", help="Where to write element_reference_v2.csv "
                     "and element_reference_values.csv")
parser.add_argument("--mendeleev-scale", choices=["glawe", "pettifor", "mendeleev"], default="glawe",
                     help="Element ordering scale written to the mendeleev_number column (default: glawe, "
                          "the Glawe et al. 2016 modified Pettifor scale). Use the same scale as assign_roles.py.")
args = parser.parse_args()
SCALE_ATTR = {"glawe": "glawe_number", "pettifor": "pettifor_number", "mendeleev": "mendeleev_number"}[args.mendeleev_scale]

rows = []
for sym in ELEMENTS + ["D"]:
    lookup = "H" if sym == "D" else sym
    oli = oliynyk_rows.get(lookup)
    men = mendeleev_properties(sym)

    row = {"element": sym}
    for prop in PROP_ORDER:
        source = PROPERTY_SOURCE[prop]
        if source == "oliynyk":
            col = OLIYNYK_MAP.get(prop)
            val = f(oli.get(col)) if (oli is not None and col is not None) else None
        elif source == "periodictable.com":
            val = ELECTRICAL_CONDUCTIVITY_S_PER_M.get(lookup)
        else:
            val = men.get(prop)
        row[prop] = val
        row[prop + "__source"] = source if val is not None else ""
    rows.append(row)

# ---- drop any property missing for more than MISSING_THRESHOLD of the elements ----
# See the module docstring: this is a per-element-property coverage check, separate from
# (and computed before) any per-compound/per-role missingness like role_C sparsity.
n_total = len(rows)
dropped_props = []
kept_props = []
for p in PROP_ORDER:
    n_missing = sum(1 for r in rows if r[p] is None)
    if n_missing / n_total > MISSING_THRESHOLD:
        dropped_props.append((p, n_missing))
    else:
        kept_props.append(p)

fieldnames = ["element"] + [c for p in kept_props for c in (p, p + "__source")]
v2_path = os.path.join(args.output_dir, "element_reference_v2.csv")
values_path = os.path.join(args.output_dir, "element_reference_values.csv")
with open(v2_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fieldnames)
    w.writeheader()
    w.writerows({k: r[k] for k in fieldnames} for r in rows)

# also a clean values-only version (no source columns) for the descriptor computation step
with open(values_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["element"] + kept_props)
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in ["element"] + kept_props})

print(f"{len(rows)} elements written.")

if dropped_props:
    print(f"\nDropped {len(dropped_props)} propert{'y' if len(dropped_props) == 1 else 'ies'} "
          f"missing for more than {MISSING_THRESHOLD:.0%} of elements (never written to "
          f"element_reference_v2.csv / element_reference_values.csv, so they can't reach the "
          f"raw or engineered descriptor matrix downstream):")
    for p, n_missing in dropped_props:
        print(f"  {p:28s} missing {n_missing:3d}/{n_total} ({n_missing / n_total:.0%})")
else:
    print(f"\nNo properties exceeded the {MISSING_THRESHOLD:.0%} missing threshold -- all "
          f"{len(PROP_ORDER)} kept.")

print("\nCoverage (kept properties; each property comes from a single source):")
for p in kept_props:
    n_missing = sum(1 for r in rows if r[p] is None)
    print(f"  {p:28s} {PROPERTY_SOURCE[p]:18s} {n_total - n_missing:3d}/{n_total}   missing {n_missing:3d}")
