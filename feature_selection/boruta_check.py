"""
Boruta feature-selection check: a statistically rigorous version of comparing each feature
against a single synthetic noise column.

Instead of comparing real features against ONE synthetic noise column, Boruta duplicates
EVERY real feature, shuffles each duplicate ("shadow" feature) independently so it carries
no information about the target, and fits a Random Forest on the combined real+shadow set.
A real feature only "wins" a round if its importance beats the single highest-scoring shadow
feature that round. This is repeated for many rounds (default up to 100), and a binomial
test decides, feature by feature, whether the number of wins is more than would be expected
by chance -- giving each feature a formal significant / tentative / rejected verdict rather
than a single importance number to eyeball against a null baseline.

This runs on the SAME candidate pool the pipeline used (the 200 columns that survived
the Gini prune) for a direct, apples-to-apples comparison against feature_importance_ranking
(permutation importance). Use --all-columns to instead run it on every usable descriptor
column, skipping the Gini prune entirely (much slower -- Boruta itself does many RF refits,
on top of running against ~7x as many columns).

--min-coverage (default 0.5) drops any column populated for less than that fraction of the
class-filtered compounds before Gini pruning or Boruta ever sees it -- see its own --help
text for why a mostly-missing, mostly-median-imputed column is worth excluding outright.

Requires the `boruta` package: pip install boruta

Usage:
    python3 boruta_check.py --input ternary_plus_ml_matrix_dedup.csv \\
        --gini-csv gini_importance_ranking_cv15_final.csv
    python3 boruta_check.py --input ternary_plus_ml_matrix_dedup.csv --all-columns
    python3 boruta_check.py --input ternary_plus_ml_matrix_dedup.csv --all-columns --min-coverage 0.7
"""
import argparse
import re

import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from boruta_confirmed_selection import VALIDATION_SPLIT_HELP, outer_split

TEST_SIZE = 1 / 3
CANDIDATE_POOL_SIZE = 200
STAGE1_SEED_REPEATS = 5
MAX_ITER = 100  # Boruta's default number of shadow-comparison rounds

META_COLS = ["folder", "filename", "formula_sum", "n_elements", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E",
             "measurement_temperature_k", "measurement_pressure_kpa", "publication_year",
             "icsd_collection_code"]  # dedup_dataset.py's tie-break metadata, not descriptors --
             # excluded here so Boruta never gets a chance to "confirm" an ICSD collection
             # code or publication year as if it were a real predictive feature. role_B/
             # role_D are assign_roles.py's RAW audit columns, not real descriptor roles --
             # only role_A/role_C/role_E (compute_matrix.py's collapsed final roles) have
             # actual {property}_{role} descriptor columns. n_elements (the number of
             # distinct elements in the CIF) is metadata too: it counts dopants and
             # substituents on mixed sites and collapses an element repeated over two
             # positions, so it isn't a property of the structure, and ordered candidates
             # never carry a dopant-inflated value. Excluding it here keeps it out of every
             # feature list built from these verdicts.

# The 33 base elemental properties (copied from compute_matrix.py's PROP_ORDER, kept in
# sync there -- see that file if this list ever changes), used only by
# --raw-only below to build each property's raw per-site column names (density_A, density_C,
# density_E), as opposed to the ~27 arithmetic-combination columns (ratios, diffs, sums,
# avgs, extremes, pairwise AC/AE/CE) each property also has.
PROP_ORDER = [
    "atomic_number", "atomic_weight", "atomic_radius", "covalent_radius", "metallic_radius",
    "single_bond_radius", "zunger_radii_sum", "ionic_radius", "crystal_radius",
    "en_pauling", "en_martynov_batsanov", "en_gordy", "en_mulliken", "en_allred_rochow",
    "metallic_valence", "n_valence_electrons", "n_outer_shell_electrons", "period_number",
    "group_number", "family_number", "l_quantum_number", "melting_point", "boiling_point",
    "density", "first_ionization_energy", "electrical_conductivity", "specific_heat",
    "heat_of_fusion", "heat_of_vaporization", "thermal_conductivity", "heat_of_atomization",
    "polarizability", "mendeleev_number",
]
ROLES = ["A", "C", "E"]  # compute_matrix.py's 3 FINAL descriptor roles -- role_A/role_E
                          # are each compound's lowest-/highest-Mendeleev-ranked element or
                          # site, role_C is the average of whatever raw role_B/role_C/role_D
                          # assign_roles.py populated (see its docstring and
                          # compute_matrix.collapse_to_final_roles()).


def involves_role_c(col):
    """True if this column's value structurally depends on the final role C being present
    at all -- a raw {property}_C column, or a pairwise-combination column
    ({property}_{r1}{r2}_{sum,diff,ratio,avg}, e.g. melting_point_AC_ratio) involving C (see
    compute_matrix.py's own PAIRS/compute_row_descriptors). role_C is only populated for
    compounds with >=3 distinct elements/sites (it's the average of whatever raw
    role_B/role_C/role_D assign_roles.py populated -- always empty for a 2-element/site
    compound) -- compute_matrix.py writes None for every 2-element/site compound by
    construction, not because of any gap in the element-property lookup table -- so
    --min-coverage's filter (below) exempts them: a role_C column being "mostly missing"
    doesn't mean the same thing a role_A/E column being mostly missing does. Aggregate
    columns (avg_all/min/max/extremes/2largest/2smallest) are NOT role-specific --
    compute_row_descriptors computes them over however many roles a compound actually has,
    so their coverage tracks "at least 2 elements present" (true for virtually every
    compound), not "has a 3rd element" -- these are correctly NOT exempted, same as any
    role_A/E column."""
    for prop in PROP_ORDER:
        prefix = prop + "_"
        if not col.startswith(prefix):
            continue
        suffix = col[len(prefix):]
        if suffix in ROLES:
            return suffix == "C"
        m = re.match(r"^([ACE]{2})_(sum|diff|ratio|avg)$", suffix)
        if m:
            return "C" in m.group(1)
        return False  # avg_all / min / max / extremes / 2largest / 2smallest / etc.
    return False  # not a recognized {property}_... column (e.g. n_elements) -- never exempt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="The deduplicated ml_matrix csv")
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--validation-split-csv", default=None, help=VALIDATION_SPLIT_HELP)
    parser.add_argument("--gini-csv", default=None,
                         help="The gini_importance_ranking csv (optional -- only used to "
                              "merge Gini rank into the output for reference)")
    parser.add_argument("--perm-csv", default=None,
                         help="The feature_importance_ranking csv (optional, same as above)")
    parser.add_argument("--all-columns", action="store_true",
                         help="Skip the stage-1 Gini prune and run Boruta directly on every "
                              "usable column (~990) instead of just the 200-column pool. "
                              "Much slower.")
    parser.add_argument("--raw-only", action="store_true",
                         help="Restrict to just the RAW per-site values of each of the 33 "
                              "base elemental properties (e.g. density_A, density_C, "
                              "density_E -- not density_AC_ratio, density_avg_2largest, "
                              "etc.). Skips the stage-1 Gini prune AND every arithmetic-"
                              "combination column -- a much smaller, far less internally "
                              "correlated pool than --all-columns or the default 200-column "
                              "pool, since it drops the ~27 derived variants each property "
                              "has and keeps only its up-to-3 raw A/C/E columns. "
                              "Mutually exclusive with --all-columns.")
    parser.add_argument("--max-iter", type=int, default=MAX_ITER,
                         help=f"Number of Boruta shadow-comparison rounds (default {MAX_ITER})")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed controlling the train/validation split, the stage-1 "
                              "Gini prune, and Boruta itself. Rerun with a different value to "
                              "check whether the confirmed/rejected verdicts are stable.")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                         help="Drop any descriptor column populated for less than this "
                              "fraction of the class-filtered compounds (default 0.5, i.e. "
                              "more than half missing) before Gini pruning or Boruta ever "
                              "sees it. Every script here median-imputes what's left "
                              "missing, so a column that's mostly missing gets mostly the "
                              "same imputed value across compounds -- if Boruta then rates "
                              "it important, that risks reflecting a missingness-vs-class "
                              "correlation rather than real chemistry, not a data problem "
                              "you'd actually want to rely on. EXEMPT from this: any "
                              "role_C column (raw or pairwise, e.g. mendeleev_number_C, "
                              "melting_point_AC_ratio) -- those are only populated for "
                              "compounds with a 3rd element/site by construction, which is "
                              "structural, not a data gap, so they stay eligible "
                              "regardless of --min-coverage (see involves_role_c()). Pass "
                              "0 to disable entirely. If you "
                              "later run classifier_training_and_evaluation.py with "
                              "--load-top-features against this run's output, use the same "
                              "--min-coverage there too, the same way --min-class-size "
                              "already has to match.")
    args = parser.parse_args()
    RANDOM_STATE = args.seed
    seed_suffix = "" if args.seed == 42 else f"_seed{args.seed}"

    df = pd.read_csv(args.input)
    counts = df["folder"].value_counts()
    keep_classes = counts[counts >= args.min_class_size].index.tolist()
    df = df[df["folder"].isin(keep_classes)].reset_index(drop=True)
    print(f"{len(df)} compounds across {len(keep_classes)} structure types "
          f"(>= {args.min_class_size} each)")

    X = df.drop(columns=META_COLS)
    y = df["folder"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # ---- coverage filter: drop any column below --min-coverage of the FULL class-filtered
    # pool (not just the outer-training split, so the cutoff doesn't shift with --seed) --
    # before the train/test split or any importance ranking sees it. See --min-coverage's
    # own help text for why a mostly-missing column is worth excluding outright rather than
    # just letting Boruta judge it on the same footing as everything else.
    if args.min_coverage > 0:
        coverage = X.notna().mean()
        role_c_exempt = {c for c in X.columns if involves_role_c(c)}
        low_coverage_cols = [c for c in X.columns
                              if coverage[c] < args.min_coverage and c not in role_c_exempt]
        if low_coverage_cols:
            print(f"\n[coverage filter] Dropping {len(low_coverage_cols)} column(s) below "
                  f"--min-coverage={args.min_coverage:.0%} of the {len(X)} class-filtered "
                  f"compounds, before any importance ranking sees them:")
            for c in sorted(low_coverage_cols, key=lambda c: coverage[c]):
                print(f"    {c:<35s} {coverage[c]:6.1%} populated")
            X = X.drop(columns=low_coverage_cols)
        exempted_but_low = sorted((c for c in role_c_exempt if coverage[c] < args.min_coverage),
                                   key=lambda c: coverage[c])
        if exempted_but_low:
            print(f"\n[coverage filter] NOT dropping {len(exempted_but_low)} role_C "
                  f"column(s) despite being below --min-coverage -- their sparsity is "
                  f"structural (only compounds with a 3rd distinct element/site get a real "
                  f"value at all), not a data gap, so they stay eligible for Boruta to "
                  f"judge on their own merits, e.g. {exempted_but_low[:5]}"
                  f"{'...' if len(exempted_but_low) > 5 else ''}")

    # Same outer train/validation split as the real pipeline.
    X_train, X_test, y_train_enc, y_test_enc = outer_split(df, X, y_enc, RANDOM_STATE, args.validation_split_csv)
    all_nan_cols = X_train.columns[X_train.isna().all()]  # can still happen within just the
    # outer-training split even after the full-pool coverage filter above -- e.g. a column
    # that clears --min-coverage overall but happens to land entirely in the validation rows
    # this particular --seed put aside
    usable_cols = [c for c in X.columns if c not in all_nan_cols]
    X_train = X_train[usable_cols]
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=usable_cols, index=X_train.index)
    print(f"{len(usable_cols)} usable descriptor columns, {len(X_train_imp)} outer-training compounds")

    if args.raw_only and args.all_columns:
        raise SystemExit("--raw-only and --all-columns are mutually exclusive.")

    if args.raw_only:
        candidate_names = [f"{prop}_{role}" for prop in PROP_ORDER for role in ROLES]
        pool = [c for c in usable_cols if c in candidate_names]
        found_props = {c.rsplit("_", 1)[0] for c in pool}
        missing_props = [p for p in PROP_ORDER if p not in found_props]
        print(f"--raw-only set: restricting to raw per-site values of the {len(PROP_ORDER)} "
              f"base properties (e.g. density_A, NOT density_AB_ratio) -- {len(pool)} usable "
              f"raw columns found (out of up to {len(candidate_names)} possible across "
              f"{len(ROLES)} roles). Running Boruta directly on this pool -- no stage-1 Gini "
              f"prune needed, it's already small.")
        if missing_props:
            print(f"  ({len(missing_props)} properties have NO usable raw column at all in "
                  f"this class subset, e.g. all roles 100%-missing: {missing_props[:5]}"
                  f"{'...' if len(missing_props) > 5 else ''})")
    elif args.all_columns:
        pool = usable_cols
        print(f"--all-columns set: running Boruta directly on all {len(pool)} usable columns "
              f"-- this will take substantially longer than the pruned 200-column version.")
    else:
        # ---- Stage 1: Gini prune ----
        gini_by_seed = []
        for seed_i in range(STAGE1_SEED_REPEATS):
            seed = RANDOM_STATE + seed_i
            m = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
            m.fit(X_train_imp, y_train_enc)
            gini_by_seed.append(pd.Series(m.feature_importances_, index=X_train_imp.columns))
        gini_importances = pd.concat(gini_by_seed, axis=1).mean(axis=1)
        pool = gini_importances.sort_values(ascending=False).head(CANDIDATE_POOL_SIZE).index.tolist()
        print(f"Stage 1 done: {len(pool)}-column candidate pool")

    X_pool = X_train_imp[pool].values

    # ---- Boruta ----
    # n_estimators='auto' lets Boruta pick a tree count scaled to the number of features each
    # round (recommended default); max_depth capped to keep runtime reasonable given the
    # repeated refits -- the underlying RF here is only used to RANK features each round, not
    # as the final classifier.
    rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, max_depth=7)
    boruta = BorutaPy(
        rf, n_estimators="auto", max_iter=args.max_iter, random_state=RANDOM_STATE, verbose=1
    )
    print(f"\nRunning Boruta ({args.max_iter} max rounds) on {len(pool)} columns...")
    boruta.fit(X_pool, y_train_enc)

    verdict = np.where(boruta.support_, "confirmed",
               np.where(boruta.support_weak_, "tentative", "rejected"))
    result = pd.DataFrame({
        "feature": pool,
        "boruta_verdict": verdict,
        "boruta_ranking": boruta.ranking_,  # 1 = confirmed; higher = rejected earlier
    }).sort_values("boruta_ranking").reset_index(drop=True)

    if args.gini_csv:
        gini_df = pd.read_csv(args.gini_csv).rename(columns={"rank": "gini_rank"})
        result = result.merge(gini_df[["feature", "gini_rank"]], on="feature", how="left")
    if args.perm_csv:
        perm_df = pd.read_csv(args.perm_csv).rename(columns={"rank": "perm_rank"})
        result = result.merge(perm_df[["feature", "perm_rank"]], on="feature", how="left")

    base_name = ("boruta_results_raw_only" if args.raw_only else
                 "boruta_results_all_columns" if args.all_columns else "boruta_results")
    out_name = f"{base_name}{seed_suffix}.csv"
    result.to_csv(out_name, index=False)

    n_confirmed = (verdict == "confirmed").sum()
    n_tentative = (verdict == "tentative").sum()
    n_rejected = (verdict == "rejected").sum()
    print(f"\n=== Boruta verdicts across {len(pool)} columns ===")
    print(f"Confirmed:  {n_confirmed}")
    print(f"Tentative:  {n_tentative}")
    print(f"Rejected:   {n_rejected}")
    print(f"\nFor comparison: the fixed pipeline currently keeps the top 100 of this pool by "
          f"permutation importance. Boruta confirmed {n_confirmed} as significant on its own "
          f"binomial test, independent of any fixed count.")

    print(f"\nSaved {out_name} (every column in the pool, with its verdict + ranking, "
          f"merged against Gini/permutation rank where provided)")
    print("\nConfirmed features:")
    print(result[result["boruta_verdict"] == "confirmed"]["feature"].to_string(index=False))


if __name__ == "__main__":
    main()
