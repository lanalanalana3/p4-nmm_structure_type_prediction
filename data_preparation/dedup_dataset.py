"""
Deduplicates a descriptor matrix (the output of build_final_csv.py) down to one row per
distinct chemical formula, using the following tie-break rule:
  1. measurement temperature closest to room temperature (298.15 K) -- ICSD only writes
     _diffrn_ambient_temperature when the measurement was NOT taken at ambient conditions,
     so a missing value is treated as room temperature, not "unknown"
  2. same tie-break for pressure vs. 101.325 kPa (1 atm)
  3. if still tied: most recent publication year
  4. if still tied: lowest ICSD collection code

This runs BEFORE the >=30-examples-per-class filter (which every downstream script applies),
because duplicate rows can artificially inflate a class's count above/below that threshold --
dedup first, then let the downstream filtering decide which classes still qualify on the
deduplicated counts.

CIF layout: matches scan.py's own default -- one flat folder of .cif files
(--cif-root/<filename> directly). If some rows came from an older folder-per-structure-type
dataset (scan.py --label-source folder), --cif-root/<folder>/<filename> is tried as a
fallback for those, so a single --cif-root still works even against a mixed/legacy dataset.
Either way, temperature/pressure/year/ICSD-code metadata is read straight from the original
CIF, so --cif-root must still point at wherever those CIFs actually are.

Output: same columns as --input, plus measurement_temperature_k, measurement_pressure_kpa,
publication_year, and icsd_collection_code -- the four fields this script's own tie-break
rule reads out of each CIF, kept here rather than discarded so the metadata that actually
decided which duplicate survived is visible and auditable afterwards, not just used
in-memory and thrown away. (These four are metadata, not descriptors -- every script
downstream that selects/trains on real features excludes them by name, the same way it
already excludes folder/filename/formula_sum/etc.)

Usage:
    python3 dedup_dataset.py --input ternary_plus_ml_matrix.csv --cif-root all_cifs \\
        --output ternary_plus_ml_matrix_dedup.csv
"""
import argparse
import os
import re

import gemmi
import pandas as pd

ROOM_T = 298.15
STD_P = 101.325


def normalize_formula(raw):
    if not isinstance(raw, str):
        return None
    tokens = raw.replace("'", "").split()
    pairs = []
    for tok in tokens:
        m = re.match(r"([A-Z][a-z]?)([\d.]*)", tok)
        if not m or not m.group(1):
            continue
        pairs.append((m.group(1), float(m.group(2) or "1")))
    if not pairs:
        return None
    pairs.sort(key=lambda p: p[0])
    return " ".join(f"{e}{c:g}" for e, c in pairs)


def parse_float(v):
    if v is None:
        return None
    try:
        return float(str(v).split('(')[0])
    except Exception:
        return None


def resolve_cif_path(cif_root, folder, filename):
    """Try the flat layout first (--cif-root/<filename> directly) -- scan.py's own default
    now -- then fall back to the legacy folder-per-structure-type layout
    (--cif-root/<folder>/<filename>) for anything sourced from an older, manually-organized
    dataset. Returns None if neither exists, rather than raising, so a mismatched
    --cif-root degrades to the room-T/std-P/filename-only tie-break instead of crashing."""
    flat = os.path.join(cif_root, filename)
    if os.path.exists(flat):
        return flat
    nested = os.path.join(cif_root, str(folder), filename)
    if os.path.exists(nested):
        return nested
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="ternary_plus_ml_matrix.csv", help="Output of build_final_csv.py")
    parser.add_argument("--cif-root", default="all_cifs",
                         help="Where the original CIFs live -- one flat folder is the "
                              "expected/default layout (see this script's docstring)")
    parser.add_argument("--output", default="ternary_plus_ml_matrix_dedup.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} compounds from {args.input}")

    temps, presses, years, icsd_codes = [], [], [], []
    n_cif_found, n_cif_missing = 0, 0
    for _, row in df.iterrows():
        temp = press = year = icsd = None
        cif_path = resolve_cif_path(args.cif_root, row["folder"], row["filename"])
        if cif_path is None:
            n_cif_missing += 1
        else:
            n_cif_found += 1
            try:
                doc = gemmi.cif.read(cif_path)
                block = doc.sole_block()
                temp = parse_float(block.find_value("_diffrn_ambient_temperature"))
                if temp is None:
                    temp = parse_float(block.find_value("_cell_measurement_temperature"))
                press = parse_float(block.find_value("_diffrn_ambient_pressure"))
                if press is None:
                    press = parse_float(block.find_value("_cell_measurement_pressure"))
                icsd_raw = block.find_value("_database_code_ICSD")
                if icsd_raw:
                    try:
                        icsd = int(icsd_raw)
                    except Exception:
                        icsd = None
                ytbl = block.find(["_citation_id", "_citation_year"])
                if ytbl and len(ytbl):
                    primary_year, first_year = None, None
                    for r in ytbl:
                        if first_year is None:
                            first_year = r[1]
                        if r[0] == "primary":
                            primary_year = r[1]
                            break
                    yraw = primary_year or first_year
                    try:
                        year = int(yraw)
                    except Exception:
                        year = None
            except Exception:
                pass
        if icsd is None:
            m = re.search(r"CollCode(\d+)", row["filename"])
            icsd = int(m.group(1)) if m else None
        temps.append(temp); presses.append(press); years.append(year); icsd_codes.append(icsd)

    if n_cif_missing:
        print(f"[warning] {n_cif_missing}/{len(df)} compounds' CIFs were not found under "
              f"--cif-root={args.cif_root} (tried both <folder>/<filename> and <filename> "
              f"directly) -- those rows fall back to room temperature/standard pressure/"
              f"filename-derived ICSD code for the tie-break, same as a CIF with no metadata "
              f"at all. Found {n_cif_found}/{len(df)}.")

    df["_temperature"] = temps
    df["_pressure"] = presses
    df["_year"] = years
    df["_icsd_code"] = icsd_codes
    df["_formula_norm"] = df["formula_sum"].apply(normalize_formula)

    def rank_key(row):
        t = row["_temperature"] if pd.notna(row["_temperature"]) else ROOM_T
        p = row["_pressure"] if pd.notna(row["_pressure"]) else STD_P
        year_key = -(row["_year"] if pd.notna(row["_year"]) else -99999)
        icsd_key = row["_icsd_code"] if pd.notna(row["_icsd_code"]) else 10**12
        return (abs(t - ROOM_T), abs(p - STD_P), year_key, icsd_key)

    df["_rank_key"] = df.apply(rank_key, axis=1)

    n_before = len(df)
    n_formulas = df["_formula_norm"].nunique()
    n_dupe_groups = (df.groupby("_formula_norm").size() > 1).sum()
    print(f"{n_formulas} unique formulas among {n_before} compounds; {n_dupe_groups} formulas have >1 entry")

    by_class_before = df["folder"].value_counts()

    dedup_idx = df.sort_values("_rank_key").groupby("_formula_norm", sort=False).head(1).index
    df_dedup = df.loc[dedup_idx].sort_index().reset_index(drop=True)

    print(f"\nDeduplicated: {n_before} -> {len(df_dedup)} compounds")

    by_class_after = df_dedup["folder"].value_counts()
    print("\nPer structure-type-label counts, before -> after dedup (sorted by after-dedup count):")
    all_folders = sorted(set(by_class_before.index) | set(by_class_after.index),
                          key=lambda f: -by_class_after.get(f, 0))
    for f in all_folders:
        b = by_class_before.get(f, 0)
        a = by_class_after.get(f, 0)
        flag = "  <-- drops below 30" if b >= 30 and a < 30 else ("  <-- now >= 30" if b < 30 and a >= 30 else "")
        print(f"  {f:<20s} {b:>4d} -> {a:>4d}{flag}")

    # _formula_norm and _rank_key are pure bookkeeping (a normalized formula string and a
    # combined sort key) with no independent meaning, so those two are dropped. The actual
    # tie-break metadata (temperature/pressure/year/ICSD code) is kept, renamed out of its
    # internal "_"-prefixed form into permanent column names.
    df_dedup_out = df_dedup.drop(columns=["_formula_norm", "_rank_key"]).rename(columns={
        "_temperature": "measurement_temperature_k",
        "_pressure": "measurement_pressure_kpa",
        "_year": "publication_year",
        "_icsd_code": "icsd_collection_code",
    })
    df_dedup_out.to_csv(args.output, index=False)
    print(f"\nSaved {args.output} ({len(df_dedup_out)} rows, "
          f"{len(df_dedup_out.columns)} columns -- same schema as the input plus "
          f"measurement_temperature_k/measurement_pressure_kpa/publication_year/"
          f"icsd_collection_code, the metadata this script's own tie-break rule used. "
          f"These four are metadata, not descriptors -- every downstream feature-selection/"
          f"training script excludes them by name, same as folder/filename/formula_sum.)")


if __name__ == "__main__":
    main()
