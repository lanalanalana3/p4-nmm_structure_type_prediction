"""
Builds a P4/nmm structure for each predicted candidate, relaxes it with a universal
machine-learned interatomic potential (MLIP), and reports its energy above the convex hull and
its square-net geometry (a, c, d_sq, d_nn). Relaxed structures are saved as CIFs.

Starting structures come from the CIFs. A candidate predicted as type T is built from the
ordered known compounds of type T with the same number of crystallographic positions, by
putting the candidate's elements on the template's positions in Mendeleev-number order -- the
same A..E ranking the descriptors use, so the structure is the one the model's prediction
means. Templates with the candidate's own position pattern (e.g. 1-2-2) come first, nearest
in (A, C, E) Mendeleev numbers; if a template repeats an element over several positions and
the candidate doesn't, every distinct assignment is tried (--all-assignments tries every
assignment, including ones that break Mendeleev order -- slower, but catches templates whose
elements rank differently, e.g. LaOCuS vs LaOFeAs). The volume is scaled by covalent radii.
Each start is relaxed (cell and positions, P4/nmm symmetry kept) and the lowest-energy result
is reported, with the energy spread over the starts.

--fix-positions relaxes only a and c and keeps the template's fractional coordinates, so d_nn
comes from the template's atomic heights scaled to the relaxed cell -- a structural-analogy
prediction to compare with the full relaxation. Its energies are not minima (max_atom_force
shows how far from equilibrium the atoms are), so its hull energies are upper bounds and
shouldn't be compared with the cutoff from a full-relaxation benchmark.

Energy above hull (needs a Materials Project API key; --no-hull skips it). The hull is
self-consistent: the competing phases in the candidate's chemical system -- every MP entry
within --competing-ehull-max of MP's own GGA/GGA+U hull -- are relaxed with the same MLIP,
so systematic MLIP errors largely cancel. MP-trained MACE models (e.g. medium-mpa-0) get MP2020
corrections; CHGNet (already corrected) and the MatPES models (one functional, no +U) need
none. Negative e_above_hull_mlip means the candidate lies below the hull of the known phases by that much.
MP's own GGA/GGA+U values are reported alongside when MP has the same composition.

Square-net geometry. For each flat square net (Wyckoff 2a/2b, the centre layer of the
PbO-type slab): d_sq = nearest distance to a same-net atom at the same height (a/sqrt2), and
d_nn = nearest distance to an atom at a different height (nn_element names it). Nets are
listed in the Mendeleev order of their element. The relaxed CIFs can also be run through any
other geometry script.

--benchmark-per-class N instead rebuilds N known compounds per structure type from OTHER
templates (never one with the same composition) and compares with the experimental CIF;
each is also relaxed from its experimental structure, which separates MLIP error from
template error. With a key, the e_above_hull_mlip of the experimentally relaxed known
compounds shows how far above the MLIP hull real, made compounds sit -- use it to choose a
cutoff for candidates.

Models: --model is a MACE foundation model (default mace-matpes-r2scan-0, r2SCAN-trained; also
medium-mpa-0, medium-0b3, mace-matpes-pbe-0) or chgnet; --d3 adds D3 dispersion. Run the
benchmark with each and pick by its errors on the compounds.

Setup:
    pip install mace-torch mp-api        (CHGNet: pip install chgnet; --d3: pip install torch-dftd)
    export MP_API_KEY="<key>"

Usage:
    python3 mlip_relax_candidates.py --repo $REPO --cif-root all_cifs \\
        --known-matrix ternary_plus_ml_matrix_dedup.csv --benchmark-per-class 10

    python3 mlip_relax_candidates.py --repo $REPO --cif-root all_cifs \\
        --known-matrix ternary_plus_ml_matrix_dedup.csv \\
        --candidates predicted_p4nmm_candidates.csv --n-elements 2

--part 2/4 runs the second quarter (rows sorted by chemical system), so parts can run at once;
they share --cache (MP downloads and relaxed competing phases), and a rerun skips candidates
already in --output.
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import time
import warnings
from itertools import combinations, groupby, permutations, product
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ["A", "B", "C", "D", "E"]
BARE = re.compile(r"[A-Z][a-z]?")
RADIOACTIVE = {"Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
               "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"}
MAX_NETS = 2
# the candidate-relaxation results, which a rerun can reuse from a failed row
RELAX_COLS = (["n_starts", "templates", "best_template", "pattern_match", "energy_per_atom", "energy_spread_meV",
               "converged", "max_atom_force", "spacegroup_after", "min_contact_ratio", "a", "c", "c_over_a",
               "volume_per_atom", "cif"]
              + [f"net{i}_{k}" for i in range(1, MAX_NETS + 1) for k in ("element", "d_sq", "d_nn", "nn_element")])
OUT_COLS = (
    ["candidate_id", "formula_sum", "elements", "predicted_structure_type", "status",
     "n_starts", "templates", "best_template", "pattern_match", "energy_per_atom",
     "energy_spread_meV", "converged", "max_atom_force", "spacegroup_after", "min_contact_ratio",
     "e_above_hull_mlip", "e_vs_other_compositions_mlip", "e_vs_same_composition_mlip", "decomposition_mlip", "n_competing",
     "competing_skipped", "mp_same_composition", "mp_min_ehull_same_composition", "mp_sg129_id",
     "mp_sg129_ehull", "mp_sg129_e_vs_other_compositions",
     "a", "c", "c_over_a", "volume_per_atom"]
    + [f"net{i}_{k}" for i in range(1, MAX_NETS + 1) for k in ("element", "d_sq", "d_nn", "nn_element")]
    + ["cif"])


# ----------------------------------------------------------------------------- MLIP
def load_calculator(model, device, dtype, d3=False):
    """(ASE calculator, energy correction scheme for the hull):
    'mp2020'  MP-trained MACE models predict raw MP PBE/PBE+U energies -> MP2020 corrections
    'none'    CHGNet already predicts MP2020-corrected energies; MatPES models are trained on one
              functional without +U, so a hull of phases all relaxed with the model needs none."""
    if model == "chgnet":
        if d3:
            sys.exit("--d3 is only wired up for MACE models.")
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(use_device=device), "none"
    if "omat" in model or model.startswith("mh-"):
        sys.exit(f"{model} isn't supported here: OMat/multi-head models use DFT settings whose energies "
                 f"can't be put on one hull with these corrections. Use e.g. mace-matpes-r2scan-0, "
                 f"medium-mpa-0 or chgnet.")
    from mace.calculators import mace_mp
    xc = "r2scan" if "r2scan" in model else "pbe"
    calc = mace_mp(model=model, device=device, default_dtype=dtype, dispersion=d3, dispersion_xc=xc)
    return calc, ("none" if "matpes" in model else "mp2020")


def relax(structure, calc, fmax, steps, fix_positions=False):
    """Relaxes cell and positions with the starting symmetry kept -- or, with fix_positions,
    only the cell, with the fractional coordinates held. Returns (structure, total energy eV,
    converged, {"n_steps", "max_atom_force"}); max_atom_force (eV/A) is the largest force left on
    an atom, near zero after a full relaxation."""
    from ase.constraints import FixAtoms, FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    constraints = [FixSymmetry(atoms, symprec=0.01)]
    if fix_positions:
        # atoms fixed inside the cell filter move with the cell, i.e. keep their fractional coordinates
        constraints.append(FixAtoms(indices=list(range(len(atoms)))))
    atoms.set_constraint(constraints)
    opt = FIRE(FrechetCellFilter(atoms), logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    energy = float(atoms.get_potential_energy())
    max_force = float(np.linalg.norm(atoms.get_forces(apply_constraint=False), axis=1).max())
    atoms.set_constraint()
    atoms.calc = None
    out = AseAtomsAdaptor.get_structure(atoms)
    out.remove_oxidation_states()
    return out, energy, converged, {"n_steps": opt.nsteps, "max_atom_force": max_force}


def min_contact_ratio(structure):
    """Shortest interatomic distance over the sum of covalent radii (a value well below ~0.7
    means atoms were pushed together -- an unphysical relaxation)."""
    from ase.data import covalent_radii
    z = [site.specie.Z for site in structure]
    dm = structure.distance_matrix + np.eye(len(structure)) * 1e9
    r = np.array([covalent_radii[i] for i in z])
    ratio = dm / (r[:, None] + r[None, :])
    return float(ratio.min())


# ----------------------------------------------------------------------------- geometry
def square_net_geometry(structure, symprec=0.1, z_tol=0.05):
    """a, c, c/a, volume per atom, and d_sq/d_nn for every flat square net (2a/2b)."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    conv = SpacegroupAnalyzer(structure, symprec=symprec).get_conventional_standard_structure()
    sga = SpacegroupAnalyzer(conv, symprec=symprec)
    out = {"a": conv.lattice.a, "c": conv.lattice.c, "c_over_a": conv.lattice.c / conv.lattice.a,
           "volume_per_atom": conv.volume / len(conv), "spacegroup_after": sga.get_space_group_number()}
    if out["spacegroup_after"] != 129:
        return out
    sym = sga.get_symmetrized_structure()
    nets = []
    for idx, wyck in zip(sym.equivalent_indices, sym.wyckoff_symbols):
        if wyck[-1] not in "ab":
            continue
        site = sym[idx[0]]
        z0 = site.coords[2]
        same, other = [], []
        for nb in sym.get_neighbors(site, 6.0):
            (same if abs(nb.coords[2] - z0) < z_tol else other).append(nb)
        same = [nb for nb in same if nb.index in idx]
        if not same or not other:
            continue
        nn = min(other, key=lambda nb: nb.nn_distance)
        nets.append({"element": site.specie.symbol, "d_sq": min(nb.nn_distance for nb in same),
                     "d_nn": nn.nn_distance, "nn_element": nn.specie.symbol})
    nets.sort(key=lambda n: (MNUM(n["element"]), n["element"]))
    for i, n in enumerate(nets[:MAX_NETS], 1):
        for k, v in n.items():
            out[f"net{i}_{k}"] = v
    return out


# ----------------------------------------------------------------------------- templates
def parse_formula(formula):
    """'Ce1 Cu2 Sn2' -> ranked position list ['Ce', 'Cu', 'Cu', 'Sn', 'Sn']."""
    counts = []
    for tok in str(formula).split():
        m = re.fullmatch(r"([A-Z][a-z]?)(\d*)", tok)
        if not m:
            return None
        counts.append((m.group(1), int(m.group(2) or 1)))
    ranked = sorted(counts, key=lambda t: (MNUM(t[0]), t[0]))
    return [el for el, n in ranked for _ in range(n)]


def pattern(positions):
    return tuple(len(list(g)) for _, g in groupby(positions))


def ace(positions):
    """(A, C, E) Mendeleev numbers of a ranked position list (C = mean of the middle ones)."""
    m = [MNUM(e) for e in positions]
    return np.array([m[0], np.mean(m[1:-1]) if len(m) > 2 else np.nan, m[-1]])


class TemplateLibrary:
    def __init__(self, matrix_csv, cif_root, min_class_size):
        known = pd.read_csv(matrix_csv, low_memory=False)
        need = {"folder", "filename", "formula_sum"} | {f"role_{r}" for r in ROLES}
        if need - set(known.columns):
            sys.exit(f"{matrix_csv} is missing column(s) {sorted(need - set(known.columns))}.")
        counts = known["folder"].value_counts()
        known = known[known["folder"].isin(counts[counts >= min_class_size].index)]
        roles = known[[f"role_{r}" for r in ROLES]]
        ordered = roles.apply(lambda s: s.map(lambda v: not isinstance(v, str) or bool(BARE.fullmatch(v)))).all(axis=1)
        known = known[ordered].copy()
        known["positions"] = roles[ordered].apply(lambda r: [v for v in r if isinstance(v, str)], axis=1)
        known = known[known["positions"].map(lambda p: "D" not in p and len(p) >= 2)]
        known["n_positions"] = known["positions"].map(len)
        known["pattern"] = known["positions"].map(pattern)
        known["comp_key"] = known["formula_sum"].map(COMPOSITION_KEY)
        self.known = known.reset_index(drop=True)
        self.cif_root = Path(cif_root)
        self._cache = {}

    def load(self, filename):
        """(structure, orbits ranked by Mendeleev number) or (None, reason). Each orbit is
        (element, [site indices])."""
        if filename in self._cache:
            return self._cache[filename]
        from pymatgen.core import Structure
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        path = self.cif_root / filename
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = Structure.from_file(path)
            if not s.is_ordered:
                raise ValueError("CIF has partial occupancy")
            sga = SpacegroupAnalyzer(s, symprec=0.1)
            if sga.get_space_group_number() != 129:
                raise ValueError(f"space group {sga.get_space_group_number()} at symprec 0.1")
            sym = sga.get_symmetrized_structure()
            s = sym.copy()
            s.remove_oxidation_states()
            orbits = sorted(((sym[idx[0]].specie.symbol, list(idx)) for idx in sym.equivalent_indices),
                            key=lambda o: (MNUM(o[0]), o[0]))
            result = (s, orbits)
        except Exception as e:
            result = (None, f"{filename}: {e}")
        self._cache[filename] = result
        return result

    def choose(self, structure_type, positions, n, exclude_comp=None):
        """Up to n usable templates [(row, structure, orbits)], same pattern first, then
        nearest in (A, C, E) Mendeleev numbers."""
        pool = self.known[(self.known["folder"] == structure_type) & (self.known["n_positions"] == len(positions))]
        if exclude_comp is not None:
            pool = pool[pool["comp_key"] != exclude_comp]
        if pool.empty:
            return []
        target, pat = ace(positions), pattern(positions)
        dist = pool["positions"].map(lambda p: float(np.nansum((ace(p) - target) ** 2)) ** 0.5)
        order = pool.assign(_mismatch=pool["pattern"] != pat, _d=dist).sort_values(["_mismatch", "_d"])
        chosen = []
        for _, row in order.iterrows():
            s, orbits = self.load(row["filename"])
            if s is None or len(orbits) != len(positions):
                continue
            chosen.append((row, s, orbits))
            if len(chosen) == n:
                break
        return chosen


def decorations(orbits, positions, all_assignments=False):
    """Every distinct orbit -> element assignment that keeps Mendeleev order (orbits of the
    same template element can be taken in either order), or with all_assignments every
    distinct assignment at all."""
    groups = [list(g) for _, g in groupby(range(len(orbits)), key=lambda i: orbits[i][0])]
    orders = (permutations(range(len(orbits))) if all_assignments
              else ([i for g in perm for i in g] for perm in product(*[permutations(g) for g in groups])))
    seen, out = set(), []
    for order in orders:
        assign = tuple(sorted(zip(order, positions)))
        if assign not in seen:
            seen.add(assign)
            out.append(dict(assign))
    return out


def build_start(template, orbits, assignment):
    from ase.data import covalent_radii
    from pymatgen.core import Element
    s = template.copy()
    old = sum(covalent_radii[site.specie.Z] ** 3 for site in s)
    for orbit_i, el in assignment.items():
        for idx in orbits[orbit_i][1]:
            s.replace(idx, el)
    new = sum(covalent_radii[Element(site.specie.symbol).Z] ** 3 for site in s)
    s.scale_lattice(s.volume * new / old)
    return s


# ----------------------------------------------------------------------------- MP + hull
def entry_id_str(eid):
    """MP entry IDs as plain strings ('mp-149-GGA'). mp-api returns EntryID objects, which
    can't be compared with the dicts they turn into when saved and read back."""
    if isinstance(eid, str) or eid is None:
        return eid
    if isinstance(eid, dict):
        try:
            from emmet.core.types.pymatgen_types.computed_entries_adapter import EntryID
            return str(EntryID.model_validate({k: v for k, v in eid.items() if not k.startswith("@")}))
        except Exception:
            ident = eid.get("identifier")
            ident = ident.get("string", ident) if isinstance(ident, dict) else ident
            return f"{ident}{eid.get('separator', '-')}{eid.get('suffix')}"
    return str(eid)


def material_id(entry_id):
    m = re.match(r"((?:mp|mvc)-[A-Za-z0-9]+)", entry_id_str(entry_id))
    return m.group(1) if m else entry_id_str(entry_id)


def chemsys_of(elements):
    return "-".join(sorted(elements))


def subsystems(elements):
    els = sorted(set(elements))
    return ["-".join(c) for k in range(1, len(els) + 1) for c in combinations(els, k)]


def str_keys(obj):
    """Dict keys as strings (MP entry data can be keyed by Element, which JSON can't store)."""
    if isinstance(obj, dict):
        return {k if isinstance(k, str) else str(k): str_keys(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [str_keys(v) for v in obj]
    return obj


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=300)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS mp_chemsys (chemsys TEXT PRIMARY KEY, entries TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS relaxed (key TEXT PRIMARY KEY, energy REAL, structure TEXT, converged INTEGER)")
        self.db.commit()

    def get(self, table, key_col, key, cols):
        row = self.db.execute(f"SELECT {cols} FROM {table} WHERE {key_col}=?", (key,)).fetchone()
        return row

    def put(self, table, values):
        q = ",".join("?" * len(values))
        self.db.execute(f"INSERT OR REPLACE INTO {table} VALUES ({q})", values)
        self.db.commit()


class Hull:
    def __init__(self, api_key, cache, calc, correction, model, fmax, steps, ehull_max, max_atoms, sleep):
        from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
        self.api_key, self.cache, self.calc, self.correction = api_key, cache, calc, correction
        self.model, self.fmax, self.steps = model, fmax, steps
        self.ehull_max, self.max_atoms, self.sleep = ehull_max, max_atoms, sleep
        self.compat = MaterialsProject2020Compatibility(check_potcar=False)
        self._mpr = None

    def fetch(self, chemsyses):
        """MP GGA/GGA+U entries (ComputedStructureEntry, MP2020-corrected) for exactly these
        chemical systems, as {chemsys: [entries]}."""
        from mp_api.client import MPRester
        if self._mpr is None:
            self._mpr = MPRester(self.api_key)
        entries = self._mpr.get_entries(chemsyses, additional_criteria={"thermo_types": ["GGA_GGA+U"]})
        time.sleep(self.sleep)
        out = {c: [] for c in chemsyses}
        for e in entries:
            cs = e.composition.chemical_system
            if cs in out:
                out[cs].append(e)
        return out

    def mp_entries(self, elements):
        from monty.json import MontyEncoder
        from pymatgen.entries.computed_entries import ComputedStructureEntry
        subs = subsystems(elements)
        have, missing = {}, []
        for cs in subs:
            row = self.cache.get("mp_chemsys", "chemsys", cs, "entries")
            if row is None:
                missing.append(cs)
            else:
                have[cs] = [ComputedStructureEntry.from_dict(d) for d in json.loads(row[0])]
                for e in have[cs]:
                    e.entry_id = entry_id_str(e.entry_id)
        if missing:
            for cs, entries in self.fetch(missing).items():
                for e in entries:
                    e.data = str_keys(e.data)
                    e.entry_id = entry_id_str(e.entry_id)
                self.cache.put("mp_chemsys", (cs, json.dumps([e.as_dict() for e in entries], cls=MontyEncoder)))
                have[cs] = entries
        return [e for cs in subs for e in have[cs]]

    def make_entry(self, structure, energy, entry_id):
        from pymatgen.entries.computed_entries import ComputedStructureEntry
        comp = structure.composition
        most_neg = max(comp.elements, key=lambda el: el.X).symbol
        u = self.compat.u_settings.get(most_neg, {})
        hubbards = {el.symbol: u[el.symbol] for el in comp.elements if el.symbol in u}
        return ComputedStructureEntry(structure, energy, entry_id=entry_id, parameters={
            "run_type": "GGA+U" if hubbards else "GGA", "hubbards": hubbards})

    def correct(self, entries):
        if self.correction == "none":
            return entries
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.compat.process_entries(entries, inplace=False, on_error="ignore")

    def relaxed_energy(self, mp_entry):
        from pymatgen.core import Structure
        mid = material_id(mp_entry.entry_id)
        key = f"{self.model}|fmax{self.fmax}|{mid}"
        row = self.cache.get("relaxed", "key", key, "energy, structure, converged")
        if row is not None:
            return row[0], Structure.from_dict(json.loads(row[1])), bool(row[2])
        s, e, conv, _ = relax(mp_entry.structure, self.calc, self.fmax, self.steps)
        self.cache.put("relaxed", (key, e, json.dumps(s.as_dict()), int(conv)))
        return e, s, conv

    def evaluate(self, structure, energy, elements):
        """MLIP e_above_hull of a relaxed structure plus MP's own values for its composition."""
        from pymatgen.analysis.phase_diagram import PhaseDiagram
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        mp = self.mp_entries(elements)
        out = {}
        if not mp:
            return {"status_note": "no MP entries"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mp_pd = PhaseDiagram(mp)
        mp_ehull = {}
        for e in mp:
            mid = material_id(e.entry_id)
            mp_ehull[mid] = min(mp_ehull.get(mid, np.inf), mp_pd.get_e_above_hull(e, allow_negative=True))
        red = structure.composition.reduced_composition
        same = [e for e in mp if e.composition.reduced_composition == red]
        others_mp = [e for e in mp if e.composition.reduced_composition != red]
        if same:
            ids = sorted({material_id(e.entry_id) for e in same})
            out["mp_same_composition"] = ";".join(ids)
            out["mp_min_ehull_same_composition"] = min(mp_ehull[i] for i in ids)
            for e in same:
                try:
                    if SpacegroupAnalyzer(e.structure, symprec=0.1).get_space_group_number() == 129:
                        mid = material_id(e.entry_id)
                        if "mp_sg129_id" not in out or mp_ehull[mid] < out["mp_sg129_ehull"]:
                            out["mp_sg129_id"], out["mp_sg129_ehull"] = mid, mp_ehull[mid]
                            out["mp_sg129_e_vs_other_compositions"] = self.hull_distance(others_mp, e)[1]
                except Exception:
                    pass

        # competing phases: near MP's hull, plus the lowest MP entry of each element and every MP
        # polymorph of the candidate's own composition (MP's GGA ordering of polymorphs isn't
        # necessarily the model's)
        lowest_el = {}
        for e in mp:
            if len(e.composition.elements) == 1:
                el = e.composition.elements[0].symbol
                if el not in lowest_el or e.energy_per_atom < lowest_el[el].energy_per_atom:
                    lowest_el[el] = e
        keep, skipped, seen = [], [], set()
        for e in mp:
            mid = material_id(e.entry_id)
            if mid in seen:
                continue
            element_ref = any(e is v for v in lowest_el.values())
            if not element_ref and e.composition.reduced_composition != red and mp_ehull[mid] > self.ehull_max:
                continue
            seen.add(mid)
            if not element_ref and len(e.structure) > self.max_atoms:
                skipped.append(f"{e.composition.reduced_formula}({mid},{len(e.structure)} atoms)")
                continue
            keep.append(e)
        competing = []
        for e in keep:
            try:
                en, s, _ = self.relaxed_energy(e)
                competing.append(self.make_entry(s, en, material_id(e.entry_id)))
            except Exception as ex:
                skipped.append(f"{e.composition.reduced_formula}({material_id(e.entry_id)}, relax failed: {ex})")
        structure = structure.copy()
        structure.remove_oxidation_states()
        cand = self.make_entry(structure, energy, "candidate")
        processed = self.correct(competing + [cand])
        cand_p = [e for e in processed if e.entry_id == "candidate"]
        comp_p = [e for e in processed if e.entry_id != "candidate"]
        out["n_competing"], out["competing_skipped"] = len(comp_p), ";".join(skipped)
        if not cand_p:
            out["status_note"] = "MP2020 correction rejected the candidate"
            return out
        present = {el.symbol for e in comp_p for el in e.composition.elements if len(e.composition.elements) == 1}
        if set(elements) - present:
            out["status_note"] = f"no elemental reference for {sorted(set(elements) - present)}"
            return out
        notes = []
        for key, pool in [("e_above_hull_mlip", comp_p),
                          ("e_vs_other_compositions_mlip", [e for e in comp_p if e.composition.reduced_composition != red])]:
            decomp, ehull, note = self.hull_distance(pool, cand_p[0])
            out[key] = ehull
            if key == "e_above_hull_mlip" and decomp:
                out["decomposition_mlip"] = " + ".join(f"{e.composition.reduced_formula}({e.entry_id})"
                                                      for e in sorted(decomp, key=lambda e: -decomp[e]))
            if note:
                notes.append(f"{key}: {note}")
        same_p = [e for e in comp_p if e.composition.reduced_composition == red]
        if same_p:
            out["e_vs_same_composition_mlip"] = cand_p[0].energy_per_atom - min(e.energy_per_atom for e in same_p)
        if notes:
            out["status_note"] = "; ".join(notes)
        return out

    @staticmethod
    def hull_distance(pool, entry):
        """(decomposition, energy per atom relative to the hull of `pool`, note). Negative when
        the entry lies below that hull. If pymatgen can't find the decomposition directly, the
        entry is added to the hull and the distance read from there."""
        from pymatgen.analysis.phase_diagram import PhaseDiagram
        pool = [e for e in pool if np.isfinite(e.energy)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                decomp, ehull = PhaseDiagram(pool).get_decomp_and_e_above_hull(entry, allow_negative=True, check_stable=False)
                return decomp, ehull, None
            except Exception as ex:
                cause = repr(ex.__cause__ or ex)[:200]
            try:
                pd2 = PhaseDiagram(pool + [entry])
                if entry in pd2.stable_entries:
                    return None, pd2.get_equilibrium_reaction_energy(entry), f"fallback used ({cause})"
                decomp, ehull = pd2.get_decomp_and_e_above_hull(entry, allow_negative=True)
                return decomp, ehull, f"fallback used ({cause})"
            except Exception as ex2:
                return None, None, f"failed ({cause}; {repr(ex2)[:200]})"


# ----------------------------------------------------------------------------- one compound
def predict(positions, structure_type, lib, calc, args, exclude_comp=None):
    """Relaxes every start for one compound. Returns (result dict, best relaxed structure)."""
    templates = lib.choose(structure_type, positions, args.n_templates, exclude_comp)
    if not templates:
        return {"status": f"no usable ordered {structure_type} template with {len(positions)} positions"}, None
    runs = []
    for row, s, orbits in templates:
        for dec in decorations(orbits, positions, args.all_assignments):
            start = build_start(s, orbits, dec)
            try:
                rs, e, conv, info = relax(start, calc, args.fmax, args.steps, args.fix_positions)
                runs.append((e / len(rs), rs, conv, row, info["max_atom_force"]))
            except Exception as ex:
                print(f"    relaxation from {row['filename']} failed: {ex}")
    if not runs:
        return {"status": "every relaxation failed"}, None
    best = min(runs, key=lambda r: r[0])
    e_pa, rs, conv, row, max_force = best
    res = {"status": "ok", "n_starts": len(runs),
           "templates": ";".join(dict.fromkeys(f"{r[3]['filename']}({r[3]['formula_sum']})" for r in runs)),
           "best_template": f"{row['filename']}({row['formula_sum']})",
           "pattern_match": row["pattern"] == pattern(positions),
           "energy_per_atom": e_pa, "energy_spread_meV": 1000 * (max(r[0] for r in runs) - e_pa),
           "converged": conv, "max_atom_force": max_force, "min_contact_ratio": min_contact_ratio(rs)}
    res.update(square_net_geometry(rs))
    return res, rs


def write_cif(structure, path):
    from pymatgen.io.cif import CifWriter
    try:
        CifWriter(structure, symprec=0.01).write_file(path)
    except Exception:
        CifWriter(structure).write_file(path)


def read_rows(path, cols):
    """A results CSV, tolerating rows appended under a different header: a row that doesn't
    fit the file's header is read against `cols` (the current output columns)."""
    import csv
    import io
    with open(path, newline="") as f:
        lines = list(csv.reader(f))
    if not lines:
        return pd.DataFrame(columns=cols)
    header, recs = lines[0], []
    for r in lines[1:]:
        if len(r) == len(header):
            recs.append(dict(zip(header, r)))
        elif len(r) == len(cols):
            recs.append(dict(zip(cols, r)))
    names = list(dict.fromkeys(c for rec in recs for c in rec)) or cols
    return pd.read_csv(io.StringIO(pd.DataFrame(recs, columns=names).to_csv(index=False)), low_memory=False)


def append_row(path, row, cols):
    pd.DataFrame([{c: row.get(c) for c in cols}], columns=cols).to_csv(
        path, mode="a", header=not os.path.exists(path), index=False)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="Pipeline repo root (imports from data_preparation/)")
    parser.add_argument("--cif-root", required=True, help="The flat folder of known CIFs (scan.py's --cif-root)")
    parser.add_argument("--known-matrix", required=True, help="e.g. ternary_plus_ml_matrix_dedup.csv (templates)")
    parser.add_argument("--candidates", default=None,
                        help="CSV with formula_sum and predicted_structure_type (a shortlist or predicted_p4nmm_candidates.csv)")
    parser.add_argument("--benchmark-per-class", type=int, default=None,
                        help="Instead of --candidates: rebuild this many known compounds per structure type")
    parser.add_argument("--n-elements", type=int, nargs="+", default=None, help="Only candidates with these element counts")
    parser.add_argument("--exclude-radioactive", action="store_true")
    parser.add_argument("--query", default=None, help='A pandas query on --candidates, e.g. "min_confidence >= 0.9"')
    parser.add_argument("--top-n", type=int, default=None, help="Only the first N candidates (after the filters)")
    parser.add_argument("--part", default=None, help="k/N: run the k-th of N parts")
    parser.add_argument("--model", default="mace-matpes-r2scan-0",
                        help="A MACE foundation model (default mace-matpes-r2scan-0; also medium-mpa-0, medium-0b3, "
                             "mace-matpes-pbe-0) or chgnet")
    parser.add_argument("--d3", action="store_true", help="Add D3(BJ) dispersion (MACE models; helps van der Waals gaps)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64", help="MACE precision (float64 is recommended for relaxations)")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (lower it when running parts at once)")
    parser.add_argument("--n-templates", type=int, default=3)
    parser.add_argument("--all-assignments", action="store_true",
                        help="Also try element-to-site assignments that break Mendeleev order (up to 5! starts per template)")
    parser.add_argument("--fmax", type=float, default=0.02, help="Force convergence, eV/A (default 0.02)")
    parser.add_argument("--fix-positions", action="store_true",
                        help="Relax only a and c, keeping the template's fractional coordinates (competing "
                             "phases are still fully relaxed, so hull energies are upper bounds)")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--no-hull", action="store_true", help="Geometry only; no MP key needed")
    parser.add_argument("--api-key", default=os.environ.get("MP_API_KEY"))
    parser.add_argument("--competing-ehull-max", type=float, default=0.1,
                        help="Relax MP entries up to this far above MP's hull, eV/atom (default 0.1)")
    parser.add_argument("--max-competing-atoms", type=int, default=120,
                        help="Skip (and list) competing phases with more atoms than this; elements are always kept")
    parser.add_argument("--cache", default="mlip_cache.sqlite")
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--redo-hull", action="store_true",
                        help="Recompute the hull columns of rows already in --output, reusing their relaxed structures")
    parser.add_argument("--mendeleev-scale", choices=["glawe", "pettifor", "mendeleev"], default="glawe",
                        help="Element ordering scale used to place elements on template positions (default: glawe)")
    args = parser.parse_args()

    if (args.candidates is None) == (args.benchmark_per_class is None):
        sys.exit("Give either --candidates or --benchmark-per-class.")
    if not args.no_hull and not args.api_key:
        sys.exit("No MP API key: set MP_API_KEY (or pass --api-key), or use --no-hull for geometry only.")

    sys.path.insert(0, str(Path(args.repo) / "data_preparation"))
    global MNUM, COMPOSITION_KEY
    from assign_roles import mnum as MNUM, set_scale
    set_scale(args.mendeleev_scale)
    from merge_reference_classes import composition_key as COMPOSITION_KEY

    lib = TemplateLibrary(args.known_matrix, args.cif_root, args.min_class_size)
    print(f"{len(lib.known)} ordered known compounds available as templates "
          f"({', '.join(f'{t} {n}' for t, n in lib.known['folder'].value_counts().items())})")

    # ---- the compounds to run
    if args.candidates:
        df = pd.read_csv(args.candidates)
        need = {"formula_sum", "predicted_structure_type"} - set(df.columns)
        if need:
            sys.exit(f"{args.candidates} is missing column(s) {sorted(need)}.")
        df["positions"] = df["formula_sum"].map(parse_formula)
        if df["positions"].isna().any():
            sys.exit(f"Couldn't read formula_sum for {int(df['positions'].isna().sum())} row(s), e.g. "
                     f"{df.loc[df['positions'].isna(), 'formula_sum'].iloc[0]!r}.")
        df["n_el"] = df["positions"].map(lambda p: len(set(p)))
        if args.n_elements:
            df = df[df["n_el"].isin(args.n_elements)]
        if args.exclude_radioactive:
            df = df[~df["positions"].map(lambda p: bool(set(p) & RADIOACTIVE))]
        if args.query:
            df = df.query(args.query)
        if args.top_n:
            df = df.head(args.top_n)
        df["candidate_id"] = df["formula_sum"].str.replace(" ", "") + "_" + df["predicted_structure_type"]
        jobs = df.assign(exp_filename=None)
        stem = Path(args.candidates).stem
    else:
        rows = []
        for t, g in lib.known.groupby("folder"):
            g = g.sample(frac=1, random_state=args.seed)
            n = 0
            for _, r in g.iterrows():
                if args.exclude_radioactive and set(r["positions"]) & RADIOACTIVE:
                    continue
                if lib.load(r["filename"])[0] is None:
                    continue
                rows.append({"formula_sum": r["formula_sum"], "predicted_structure_type": t,
                             "positions": r["positions"], "exp_filename": r["filename"],
                             "comp_key": r["comp_key"], "candidate_id": f"{r['filename']}_{t}"})
                n += 1
                if n == args.benchmark_per_class:
                    break
        jobs = pd.DataFrame(rows)
        stem = f"benchmark{args.benchmark_per_class}"
    jobs["chemsys"] = jobs["positions"].map(lambda p: chemsys_of(set(p)))
    jobs = jobs.sort_values(["chemsys", "candidate_id"], kind="stable").reset_index(drop=True)
    part_tag = ""
    if args.part:
        k, n = (int(x) for x in args.part.split("/"))
        if not 1 <= k <= n:
            sys.exit("--part must be k/N with 1 <= k <= N.")
        # cut at chemical-system boundaries, so parts don't relax the same competing phases
        starts = np.flatnonzero(jobs["chemsys"].ne(jobs["chemsys"].shift()).to_numpy())
        cuts = [0] + [int(starts[starts >= b].min()) if (starts >= b).any() else len(jobs)
                      for b in np.linspace(0, len(jobs), n + 1)[1:-1]] + [len(jobs)]
        jobs = jobs.iloc[cuts[k - 1]:cuts[k]]
        part_tag = f"_part{k}of{n}"
    model_tag = args.model + ("+d3" if args.d3 else "")
    tag = (model_tag.replace("+", "_") + ("_allassign" if args.all_assignments else "")
           + ("_fixpos" if args.fix_positions else "") + ("_nohull" if args.no_hull else ""))
    output = args.output or f"mlip_{stem}_{tag}{part_tag}.csv"
    cif_dir = Path(output).with_suffix("")
    cif_dir = cif_dir.parent / (cif_dir.name + "_cifs")
    cif_dir.mkdir(exist_ok=True)

    bench = args.benchmark_per_class is not None
    cols = OUT_COLS if not bench else (
        ["candidate_id", "formula_sum", "predicted_structure_type", "exp_filename"]
        + [f"exp_{c}" for c in ["a", "c", "c_over_a", "volume_per_atom"] + [f"net{i}_{k}" for i in range(1, MAX_NETS + 1) for k in ("element", "d_sq", "d_nn", "nn_element")]]
        + [f"exprelax_{c}" for c in ["energy_per_atom", "converged", "max_atom_force", "a", "c", "c_over_a", "volume_per_atom", "min_contact_ratio",
                                      "e_above_hull_mlip", "e_vs_other_compositions_mlip", "mp_min_ehull_same_composition"] + [f"net{i}_{k}" for i in range(1, MAX_NETS + 1) for k in ("element", "d_sq", "d_nn")]]
        + [c for c in OUT_COLS if c not in ("candidate_id", "formula_sum", "elements", "predicted_structure_type")])

    done, reuse = set(), {}
    reuse_file = Path(output).with_name(Path(output).stem + "_reuse.csv")
    if os.path.exists(output):
        prev = pd.read_csv(output, low_memory=False)
        status = prev["status"].astype(str)
        redo = status.str.startswith("error") | status.str.contains("failed")
        if args.redo_hull:
            redo = pd.Series(True, index=prev.index)
        if redo.any():
            # rows to redo move to the side file first, so their relaxed structures stay reusable
            old = read_rows(reuse_file, cols) if reuse_file.exists() else pd.DataFrame(columns=cols)
            pd.concat([old, prev[redo]], ignore_index=True).to_csv(reuse_file, index=False)
        if redo.any() or list(prev.columns) != cols:
            prev[~redo].reindex(columns=cols).to_csv(output, index=False)
        done = set(prev.loc[~redo, "candidate_id"])
        print(f"{output} exists: {len(done)} compound(s) already done are skipped"
              + (f"; {int(redo.sum())} " + ("have their hull recomputed." if args.redo_hull else "that ended in an error are redone.")
               if redo.any() else "."))
    if reuse_file.exists():
        # a compound whose candidate structure was already relaxed and saved keeps it; only the
        # steps after that are redone
        for _, r in read_rows(reuse_file, cols).iterrows():
            if (r["candidate_id"] not in done and pd.notna(r.get("energy_per_atom"))
                    and isinstance(r.get("cif"), str) and os.path.exists(r["cif"])):
                reuse[r["candidate_id"]] = {k: v for k, v in r.items() if k in RELAX_COLS and pd.notna(v)}
        print(f"{len(reuse)} compound(s) reuse their saved relaxed structure ({reuse_file}).")
    todo = jobs[~jobs["candidate_id"].isin(done)]
    print(f"{len(jobs)} compound(s) in this run, {len(todo)} to do. Output: {output}; relaxed CIFs in {cif_dir}/")
    if todo.empty:
        return

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    calc, correction = load_calculator(args.model, args.device, args.dtype, args.d3)
    hull = None if args.no_hull else Hull(args.api_key, Cache(args.cache), calc, correction, model_tag,
                                          args.fmax, args.steps, args.competing_ehull_max, args.max_competing_atoms, args.sleep)

    t0 = time.time()
    for i, (_, job) in enumerate(todo.iterrows(), 1):
        positions, st = job["positions"], job["predicted_structure_type"]
        els = sorted(set(positions), key=lambda e: (MNUM(e), e))
        row = {"candidate_id": job["candidate_id"], "formula_sum": job["formula_sum"],
               "elements": "|".join(els), "predicted_structure_type": st}
        try:
            if job["candidate_id"] in reuse:
                from pymatgen.core import Structure
                row.update(reuse[job["candidate_id"]])
                row["status"] = "ok"
                rs = Structure.from_file(row["cif"])
            else:
                res, rs = predict(positions, st, lib, calc, args, exclude_comp=job.get("comp_key") if bench else None)
                row.update(res)
                if rs is not None:
                    path = cif_dir / f"{job['candidate_id']}.cif"
                    write_cif(rs, path)
                    row["cif"] = str(path)
            ers = None
            if bench:
                exp = lib.load(job["exp_filename"])[0]
                for k, v in square_net_geometry(exp).items():
                    row[f"exp_{k}"] = v
                ers, ee, econv, einfo = relax(exp, calc, args.fmax, args.steps, args.fix_positions)
                row.update({"exprelax_energy_per_atom": ee / len(ers), "exprelax_converged": econv,
                            "exprelax_max_atom_force": einfo["max_atom_force"],
                            "exprelax_min_contact_ratio": min_contact_ratio(ers)})
                for k, v in square_net_geometry(ers).items():
                    row[f"exprelax_{k}"] = v
            if hull is not None and rs is not None:
                # a failure here keeps the relaxations and geometry already in the row
                notes = []
                try:
                    h = hull.evaluate(rs, row["energy_per_atom"] * len(rs), els)
                    if h.get("status_note"):
                        notes.append(h.pop("status_note"))
                    row.update(h)
                    if ers is not None:
                        h = hull.evaluate(ers, ee, els)
                        if h.get("status_note"):
                            notes.append("exp-relaxed: " + h.pop("status_note"))
                        for k in ("e_above_hull_mlip", "e_vs_other_compositions_mlip", "mp_min_ehull_same_composition"):
                            row[f"exprelax_{k}"] = h.get(k)
                except Exception as ex:
                    notes.append(f"hull failed: {type(ex).__name__}: {ex}")
                if notes:
                    row["status"] = "ok (" + "; ".join(notes)[:500] + ")"
        except Exception as ex:
            row["status"] = f"error: {type(ex).__name__}: {ex}"
        append_row(output, row, cols)
        el = time.time() - t0
        eh = row.get("e_above_hull_mlip")
        print(f"[{i}/{len(todo)}] {job['formula_sum']:18s} {st:10s} {row.get('status')}"
              + (f"  E_hull {1000 * eh:+.0f} meV/atom" if isinstance(eh, float) else "")
              + (f"  d_sq {row['net1_d_sq']:.3f} d_nn {row['net1_d_nn']:.3f}" if isinstance(row.get("net1_d_sq"), float) else "")
              + f"  ({el / i:.0f} s/compound)", flush=True)

    if bench:
        summarise_benchmark(output)
    print(f"\nSaved {output}")


def summarise_benchmark(output):
    b = pd.read_csv(output)
    b = b[b["status"].astype(str).str.startswith("ok")]
    if b.empty:
        return
    print("\nMean absolute error vs the experimental CIF (templated = the candidate procedure; "
          "exp-relaxed = MLIP relaxation of the experimental structure):")
    rows = []
    for t, g in list(b.groupby("predicted_structure_type")) + [("ALL", b)]:
        r = {"type": t, "n": len(g)}
        for q in ["a", "c", "net1_d_sq", "net1_d_nn"]:
            r[f"{q} templ"] = (g[q] - g[f"exp_{q}"]).abs().mean()
            r[f"{q} exprel"] = (g[f"exprelax_{q}"] - g[f"exp_{q}"]).abs().mean()
        r["templ within 5 meV of exprel"] = ((g["energy_per_atom"] - g["exprelax_energy_per_atom"]) * 1000 < 5).mean()
        rows.append(r)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for col, what in [("exprelax_e_vs_other_compositions_mlip", "relative to the other compositions in their chemical system"),
                      ("exprelax_e_above_hull_mlip", "above the full hull (includes their own MP entry, so near 0 by construction)")]:
        if col in b and b[col].notna().any():
            q = b[col].dropna() * 1000
            print(f"\nKnown compounds, MLIP energy {what} (meV/atom, n={len(q)}): median {q.median():.0f}, "
                  f"90th percentile {q.quantile(0.9):.0f}, 95th {q.quantile(0.95):.0f}, max {q.max():.0f}")


MNUM = None
COMPOSITION_KEY = None

if __name__ == "__main__":
    main()
