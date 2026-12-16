"""
Trains and evaluates classifiers on the P4/nmm dataset, comparing three classifiers:
Random Forest, XGBoost, and TabPFN.

Per-model probability panel: for the two most common structure types, the model's
predicted probability of each compound belonging to that structure type, plotted against
an arbitrary sample index, split into training and validation sets, colored by the
compound's TRUE structure type.

This script:
  - covers however many structure types have enough examples to be statistically
    meaningful (>=30 by default -- see MIN_CLASS_SIZE)
  - runs three modern classifiers, so you can compare them side by side
  - uses plain argmax classification throughout (whichever class wins the highest
    predicted probability) -- no per-class decision threshold. Each panel is annotated to
    show, per compound, whether argmax got it right (a filled ring in that class's own
    colour), missed it (a bold red X), or wrongly gave a stolen compound to this class
    (a filled ring in the OTHER class's true colour).

Outputs per model: `predicted_probability_panel_<Model>.png` (the panel figure described above),
`model_metrics_by_structure_type.csv` (correct rate/sensitivity/specificity per class per
model per split, argmax-based, plus overall multiclass accuracy), `per_compound_predictions.csv`
(row-level detail), `confusion_breakdown.csv` (long-format true x predicted counts), and
`model_metrics_report.docx` -- a Word document rendering the same accuracy/correct-rate/
sensitivity/specificity numbers as report-ready tables, one section per model. The .docx
step needs `pip install python-docx`; if that's not installed, everything else in this
script still runs and it just prints a warning and skips the Word file.

Requirements
------------
    pip install pandas numpy scikit-learn xgboost tabpfn matplotlib python-docx

TabPFN needs a (free) Prior Labs account the first time you run it -- despite the error
message below mentioning Hugging Face, the actual license/auth gate now lives at Prior
Labs' own portal, not on the Hugging Face model page:
    1. Just running the script should pop open a browser window pointing you to
       https://ux.priorlabs.ai the first time TabPFNClassifier() is used. Log in, accept
       the license under the "Licenses" tab, and you're done (cached locally after that).
    2. If no browser opens automatically (e.g. remote/headless setups), log in at
       https://ux.priorlabs.ai yourself, accept the license under "Licenses", then copy a
       key from the "API Keys" tab and set it before running: `export TABPFN_TOKEN=<key>`.
  Without this, the TABPFN block below will raise a TabPFNHuggingFaceGatedRepoError (the
  error text is out of date -- accepting terms on the Hugging Face page it links to won't
  actually fix it) -- RF and XGBoost will still run fine on their own either way.

Usage
-----
    python3 classifier_training_and_evaluation.py --input ternary_plus_ml_matrix_dedup.csv \\
        --load-top-features top100_features.csv --output-suffix _engineered100
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to file without opening a window
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

META_COLS = ["folder", "filename", "formula_sum", "n_elements", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E",
             "measurement_temperature_k", "measurement_pressure_kpa", "publication_year",
             "icsd_collection_code"]  # dedup_dataset.py's tie-break metadata, not descriptors --
             # excluded so these can't get pulled in as features when this script runs its
             # own internal selection (i.e. whenever --load-top-features isn't passed).
             # role_B/role_D are assign_roles.py's RAW audit columns, not real descriptor
             # roles -- only role_A/role_C/role_E (compute_matrix.py's collapsed final
             # roles) have actual {property}_{role} descriptor columns. n_elements is
             # metadata, as in feature_selection/boruta_check.py (see its META_COLS).

# The 33 base elemental properties (copied from compute_matrix.py's PROP_ORDER, kept in sync
# there -- see that file if this list ever changes) and the 3 FINAL compound element-site
# roles (role_A/role_E are each compound's lowest-/highest-Mendeleev-ranked element or site;
# role_C is the average of whatever raw role_B/role_C/role_D assign_roles.py populated --
# see its docstring and compute_matrix.collapse_to_final_roles()), used by
# involves_role_c() below so this script's own --min-coverage filter exempts role_C columns
# the same way boruta_check.py's does (kept in sync with that file's identical function).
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
ROLES = ["A", "C", "E"]


def involves_role_c(col):
    """True if this column's value structurally depends on the final role C being present
    at all -- a raw {property}_C column, or a pairwise-combination column
    ({property}_{r1}{r2}_{sum,diff,ratio,avg}, e.g. melting_point_AC_ratio) involving C (see
    compute_matrix.py's own PAIRS/compute_row_descriptors). role_C is only populated for
    compounds with >=3 distinct elements/sites -- compute_matrix.py writes None for every
    2-element/site compound by construction, not because of any gap in the element-property
    lookup table -- so --min-coverage's filter (below) exempts them: a role_C column being
    "mostly missing" doesn't mean the same thing a role_A/E column being mostly missing
    does. Aggregate columns (avg_all/min/max/extremes/2largest/2smallest) are NOT
    role-specific -- compute_row_descriptors computes them over however many roles a
    compound actually has, so their coverage tracks "at least 2 elements present" (true for
    virtually every compound), not "has a 3rd element" -- these are correctly NOT exempted,
    same as any role_A/E column. (Kept in sync with boruta_check.py's identical function --
    see that file if this ever changes.)"""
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


MIN_CLASS_SIZE = 30      # minimum examples per structure type for a statistically reliable class
N_FEATURES = 100         # default engineered feature-set size
CANDIDATE_POOL_SIZE = 200  # stage-1 prune size before permutation importance (see below)
PERMUTATION_REPEATS = 5  # shuffles per feature per fold (see check_seed_convergence.py)
STAGE2_CV_FOLDS = 5      # folds for cross-validated stage-2 permutation importance --
                          # every outer-training compound is held out (and scored) once,
                          # instead of only a fixed 25% subset ever being evaluated
STAGE1_SEED_REPEATS = 5  # independent refits (different random seeds, same full training
                          # set) averaged for stage-1 Gini importance, so the pool isn't
                          # decided by one particular Random Forest's internal randomness
                          # (bootstrap sampling / feature subsampling per split)
TEST_SIZE = 1 / 3        # paper's training:validation split was ~1037:519, close to 2:1
RANDOM_STATE = 42


import string

# Colour-blind-safe qualitative palette, distinguishable under the common forms of colour
# vision deficiency (deuteranopia, protanopia, tritanopia) -- unlike matplotlib's default
# "tab10" cycle, which relies on red/green and blue/purple contrasts many colour-blind
# viewers can't tell apart. This started from the standard Okabe & Ito (2008) 8-colour set,
# but that set uses two blues (blue + sky blue) and two oranges (orange + vermillion) that,
# while technically distinguishable for CVD viewers via lightness, read as "the same
# colour" at a glance for most people at small marker sizes -- exactly the mix-ups flagged
# on this dataset's PrOI/Cu2Sb and CaBe2Ge2/UAs2 panels. This palette (based on IBM's
# colour-blind-safe design set, plus one teal from Okabe-Ito) instead uses
# one colour per hue family -- blue, purple, magenta, orange, gold, teal -- so no two
# classes share a hue even before accounting for colour-blindness. Black is left out
# (reserved for the train/validation divider line).
COLORBLIND_PALETTE = [
    "#FE6100",  # orange
    "#648FFF",  # blue
    "#009E73",  # teal
    "#785EF0",  # purple
    "#FFB000",  # gold
    "#DC267F",  # magenta
]


# display-only names for figure titles/docx headings (internal dict keys stay as-is
# everywhere else -- filenames, console output, DataFrame "model" columns)
MODEL_DISPLAY_NAMES = {
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "TabPFN": "TabPFN",
}


def format_structure_type(name):
    """Render a structure-type label with any digits (e.g. the '2' in Cu2Sb or the two
    '2's in CaBe2Ge2) as a proper subscript, using matplotlib mathtext -- so titles,
    legends etc. show 'Cu₂Sb' / 'CaBe₂Ge₂' style formatting instead of the
    plain-text digits used internally as class labels."""
    return re.sub(r"(\d+)", r"$_{\1}$", name)



def validation_mask(df, y_enc, validation_split_csv):
    """Boolean array over df's rows, True for held-out (validation) compounds: every compound
    validation_split_csv lists with split == "validation" (matched by filename), plus a
    stratified TEST_SIZE share (RANDOM_STATE) of each class with no compound in that file --
    the same rule as feature_selection/boruta_confirmed_selection.py's validation_mask()."""
    split_df = pd.read_csv(validation_split_csv)
    missing = {"filename", "split"} - set(split_df.columns)
    if missing:
        raise SystemExit(f"{validation_split_csv} is missing column(s) {sorted(missing)}.")
    listed = df["filename"].isin(set(split_df["filename"])).to_numpy()
    is_val = df["filename"].isin(set(split_df.loc[split_df["split"] == "validation", "filename"])).to_numpy(copy=True)
    if not is_val.any():
        raise SystemExit(f"None of {validation_split_csv}'s validation filenames are in --input.")
    y_enc = np.asarray(y_enc)
    new_rows = np.flatnonzero(np.isin(y_enc, sorted(set(y_enc) - set(y_enc[listed]))))
    if len(new_rows):
        _, held = train_test_split(new_rows, test_size=TEST_SIZE, stratify=y_enc[new_rows],
                                   random_state=RANDOM_STATE)
        is_val[held] = True
    names = sorted(df["folder"].iloc[new_rows].unique()) if len(new_rows) else []
    print(f"[--validation-split-csv] holding out {int(is_val.sum())} of {len(df)} compounds: "
          f"{int(is_val[listed].sum())} listed as validation in {validation_split_csv}"
          + (f", plus {int(is_val[new_rows].sum())} of {len(new_rows)} from classes not in it "
             f"({', '.join(names)})" if len(new_rows) else ""))
    return is_val


def load_and_filter(path, min_class_size=MIN_CLASS_SIZE):
    df = pd.read_csv(path)
    counts = df["folder"].value_counts()
    keep_classes = counts[counts >= min_class_size].index.tolist()
    dropped = counts[counts < min_class_size]
    print(f"Keeping {len(keep_classes)} structure types with >= {min_class_size} examples "
          f"({df['folder'].isin(keep_classes).sum()} / {len(df)} compounds).")
    print(f"Dropped {len(dropped)} smaller structure types (too few examples for a "
          f"statistically meaningful class): {dict(dropped)}")
    df = df[df["folder"].isin(keep_classes)].reset_index(drop=True)
    X = df.drop(columns=META_COLS)
    y = df["folder"].values
    return X, y, df


def select_top_features(X_train, y_train_enc, n_features=N_FEATURES,
                         candidate_pool_size=CANDIDATE_POOL_SIZE,
                         n_repeats=PERMUTATION_REPEATS, random_state=RANDOM_STATE,
                         cv_folds=STAGE2_CV_FOLDS, seed_repeats=STAGE1_SEED_REPEATS,
                         stage2_method="permutation"):
    """Select the top-N most important columns using permutation importance, in two
    stages (this is what actually answers "how were the top features selected", and is
    a more rigorous alternative to plain Gini/impurity importance -- see the note below
    on why).

    Stage 1 (fast prune): fit a Random Forest on the FULL outer-training set and rank
    features by the standard built-in Gini/impurity importance. Gini importance is an
    in-sample statistic by construction (it comes from how the trees actually split, not
    from evaluating on unseen data), so there's no accuracy benefit to reserving a
    hold-out split here -- using all of X_train just means every compound is put to use.
    This step is cheap but has a known bias -- it can inflate features that merely offer
    many possible split points -- so it's used ONLY to cut the ~1400 usable columns down
    to a manageable candidate pool, not for the final ranking. To keep the pool itself
    from depending on one particular Random Forest's internal randomness (which rows each
    tree bootstraps, which features it considers at each split), the fit is repeated
    `seed_repeats` times with different random seeds on the SAME full training set, and
    the resulting Gini importances are averaged -- unlike stage 2, this is seed-averaging,
    not cross-validation: there's no held-out data involved in computing Gini importance
    at all, so there's nothing to fold: every repeat still uses all of X_train.

    Stage 2 (cross-validated permutation importance): refit a fresh Random Forest on just
    that candidate pool, using `cv_folds`-fold stratified cross-validation instead of a
    single fixed hold-out split. In each fold, the model is fit on the other folds and
    then, on that fold's held-out compounds, each feature's values are shuffled one at a
    time to measure how much the model's log-loss actually rises. Every compound in
    X_train ends up held-out (and so contributes to the importance estimate) in exactly
    one fold, instead of a single fixed ~25% subset being the only data that ever gets to
    "vote" -- this is `cv_folds` times the compute of a single split, but the resulting
    per-feature importance is the average across folds (and the spread across folds is a
    more honest uncertainty estimate than the within-fold shuffle spread alone, since it
    also captures fold-to-fold variability, not just shuffle-to-shuffle noise within one
    fixed split). A feature that matters a lot will hurt badly when scrambled, on average
    across folds; a feature the model wasn't really using won't move the score much
    either way. The two-stage split (prune first, then rank) is purely a speed
    compromise -- running cross-validated permutation importance on all ~1400 columns
    directly was impractically slow in testing; pruning first with the cheap method keeps
    this feasible."""
    gini_by_seed = []
    for seed_i in range(seed_repeats):
        seed = random_state + seed_i
        prune_model = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
        prune_model.fit(X_train, y_train_enc)
        gini_by_seed.append(pd.Series(prune_model.feature_importances_, index=X_train.columns))
    gini_importances = pd.concat(gini_by_seed, axis=1).mean(axis=1)
    pool = gini_importances.sort_values(ascending=False).head(candidate_pool_size).index.tolist()
    print(f"  Stage 1 (Gini prune): {len(X_train.columns)} usable columns -> "
          f"top {len(pool)} candidates (averaged over {seed_repeats} refits on the full "
          f"{len(X_train)}-compound outer-training set, different random seeds each time)")

    method_label = {
        "permutation": "standard (unconditional) permutation importance",
        "conditional": "conditional permutation importance (Strobl et al. 2008-style, "
                       "practical adaptation -- see conditional_permutation_importance.py)",
    }[stage2_method]
    print(f"  Stage 2 ({method_label}): scoring {len(pool)} "
          f"candidates x {n_repeats} shuffles across {cv_folds} stratified folds -- every "
          f"one of the {len(X_train)} outer-training compounds is held out (and scored) "
          f"in exactly one fold...")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "feature_selection"))
    from conditional_permutation_importance import conditional_permutation_importance, neg_log_loss_scorer
    if stage2_method == "conditional":
        import time
        print("    (conditional importance also fits a small conditioning-partition tree per "
              "feature and can't reuse sklearn's C-level internals the way standard permutation "
              "importance does, so expect this to run noticeably slower per fold even with all "
              "cores in use -- progress prints below as each feature in the pool finishes.)")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    X_pool = X_train[pool]
    fold_importances, fold_stds = [], []
    for fold_i, (fit_idx, hold_idx) in enumerate(skf.split(X_pool, y_train_enc)):
        X_fit, X_hold = X_pool.iloc[fit_idx], X_pool.iloc[hold_idx]
        y_fit, y_hold = y_train_enc[fit_idx], y_train_enc[hold_idx]
        pool_model = RandomForestClassifier(n_estimators=400, random_state=random_state, n_jobs=-1)
        pool_model.fit(X_fit, y_fit)
        print(f"    fold {fold_i + 1}/{cv_folds}: model fit, scoring {len(hold_idx)} held-out "
              f"compounds against {len(pool)} candidates now...")

        fold_t0 = time.time() if stage2_method == "conditional" else None
        if stage2_method == "permutation":
            perm = permutation_importance(
                pool_model, X_hold, y_hold, n_repeats=n_repeats,
                scoring=neg_log_loss_scorer, random_state=random_state, n_jobs=-1
            )
            fold_mean = pd.Series(perm.importances_mean, index=pool)
            fold_std = pd.Series(perm.importances_std, index=pool)
        else:
            cpi_result = conditional_permutation_importance(
                pool_model, X_hold, y_hold, scoring=neg_log_loss_scorer, n_repeats=n_repeats,
                corr_threshold=0.2, random_state=random_state,
                also_compute_unconditional=False,  # you already get the real unconditional
                                                     # ranking from the "permutation" method --
                                                     # no need to pay for it twice here
                n_jobs=-1, verbose=10,
            ).set_index("feature").reindex(pool)
            fold_mean = cpi_result["importance_mean"]
            fold_std = cpi_result["importance_std"]

        fold_importances.append(fold_mean)
        fold_stds.append(fold_std)
        elapsed = f" ({time.time() - fold_t0:.0f}s)" if fold_t0 is not None else ""
        print(f"    fold {fold_i + 1}/{cv_folds}: {len(hold_idx)} compounds held out and scored{elapsed}")

    importances_by_fold = pd.concat(fold_importances, axis=1)
    importances = importances_by_fold.mean(axis=1)
    importances_std = importances_by_fold.std(axis=1)
    top_cols = importances.sort_values(ascending=False).head(n_features).index.tolist()
    return top_cols, importances, importances_std, gini_importances


def get_models(random_state=RANDOM_STATE, rf_max_depth=None, rf_min_samples_leaf=1,
               xgb_learning_rate=0.1, xgb_max_depth=6, tabpfn=True):
    """rf_max_depth/rf_min_samples_leaf default to sklearn's own defaults (unlimited depth,
    leaves of 1) -- i.e. unconstrained trees. Pass tighter values (e.g. --rf-max-depth 12 --rf-min-samples-leaf 2) to test
    whether constraining tree growth reduces overfitting and improves held-out accuracy on
    this dataset's smaller classes.

    xgb_learning_rate/xgb_max_depth default to 0.1 / 6."""
    from xgboost import XGBClassifier
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=500, max_depth=rf_max_depth, min_samples_leaf=rf_min_samples_leaf,
            random_state=random_state, n_jobs=-1
        ),
        # subsample/colsample_bytree: without row/column stochasticity, XGBoost's
        # class-balanced-weighted boosting can saturate into a handful of near-
        # identical predicted-probability "plateaus" for a large class. Row/column
        # subsampling decorrelates the boosting rounds across different training
        # subsets and keeps predictions more stable.
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=xgb_max_depth, learning_rate=xgb_learning_rate,
            subsample=0.8, colsample_bytree=0.8,
            random_state=random_state, eval_metric="mlogloss", n_jobs=-1
        ),
    }
    if not tabpfn:
        return models
    try:
        from tabpfn import TabPFNClassifier
        # device="cpu" pinned explicitly (rather than "auto") -- on Apple Silicon "auto"
        # picks the MPS/Metal backend, whose first-ever use on a given machine can trigger
        # a slow, blocking one-time shader compile inside model construction itself (before
        # TabPFNClassifier.fit() ever touches the data) that looks like a hang: near-zero
        # CPU in the python process (the compile happens outside it) and no open network
        # socket. CPU is plenty fast for TabPFN at this dataset's scale (order 100 features,
        # ~1000 compounds), so there's no real accuracy/speed cost to skipping MPS entirely.
        models["TabPFN"] = TabPFNClassifier(random_state=random_state, device="cpu")
    except Exception as e:
        print(f"[warning] TabPFN unavailable ({e}); continuing with RF + XGBoost only. "
              f"See the docstring at the top of this file for TabPFN's Prior Labs setup step.")
    return models


def print_class_weight_diagnostic(y_train_enc, classes):
    """Prints the actual per-class sample weight compute_sample_weight('balanced', ...)
    hands to model.fit() in fit_predict_all -- makes the class-balancing something you can
    audit directly (does the smallest class really get the highest weight? by how much?)
    instead of just trusting the code does what its comment says. weight = n_train_total /
    (n_classes * n_class_i), so every compound in a small class counts for proportionally
    more during training than one in a large class; sorted smallest class first, since
    that's where a weighting bug (or a weighting scheme that's correct but insufficient --
    see the OOD/n-features experiments' notes on Cu2Sb/UAs2) would show up first."""
    sample_weight = compute_sample_weight("balanced", y_train_enc)
    rows = []
    for i, cls in enumerate(classes):
        cls_mask = (y_train_enc == i)
        n = int(cls_mask.sum())
        w = float(sample_weight[cls_mask][0]) if n > 0 else np.nan
        rows.append({"structure_type": cls, "n_train": n, "balanced_sample_weight": w})
    diag_df = pd.DataFrame(rows).sort_values("n_train").reset_index(drop=True)
    print("\nClass-balanced sample weight actually applied per structure type during "
          "training (compute_sample_weight('balanced', ...) -- every compound in a given "
          "class receives this same weight in model.fit(..., sample_weight=...), confirming "
          "smaller classes are weighted up rather than the balancing silently doing nothing):")
    print(diag_df.to_string(index=False))
    return diag_df


def read_feature_list(path, n_features=None):
    """A feature-list csv's first n_features features (all when None): in rank order when it
    has a rank column, otherwise in file order. Column order matters to the tree models;
    ood_detection_test.py reads feature lists with this same function."""
    fdf = pd.read_csv(path)
    if "feature" not in fdf.columns:
        raise SystemExit(f"{path} has no 'feature' column.")
    if "rank" in fdf.columns:
        fdf = fdf.sort_values("rank", kind="stable")
    return fdf["feature"].head(n_features).tolist() if n_features else fdf["feature"].tolist()


def fit_model(name, model, X_train, y_train_enc):
    """Fits one model the way this pipeline always trains: class-balanced sample weights
    (each compound weighted inversely to how common its structure type is in the training
    set), or unweighted for a model whose fit() takes no sample_weight (TabPFN).
    ood_detection_test.py imports this, so both stages fit identically."""
    sample_weight = compute_sample_weight("balanced", y_train_enc)
    try:
        model.fit(X_train, y_train_enc, sample_weight=sample_weight)
    except TypeError:
        print(f"  [note] {name}.fit() doesn't accept sample_weight; "
              f"fitting without class balancing for this model.")
        model.fit(X_train, y_train_enc)
    return model


def fit_predict_all(models, X_train, y_train_enc, X_test, y_test_enc, classes):
    """Returns {model_name: (train_proba_df, test_proba_df)}. Fits every model with
    class-balanced sample weights (each compound weighted inversely to how common its
    structure type is in the training set) so the model itself is pushed to pay equal
    attention to small classes like CeBiOS2/Fe1+xTe during training."""
    results = {}
    for name, model in models.items():
        print(f"Fitting {name} (with class-balanced sample weights)...")
        try:
            fit_model(name, model, X_train, y_train_enc)
            train_proba = model.predict_proba(X_train)
            test_proba = model.predict_proba(X_test)
        except Exception as e:
            print(f"  [warning] {name} failed to fit/predict ({e!r}); skipping it. "
                  f"(If this is TabPFN, see the Prior Labs login/TABPFN_TOKEN setup step "
                  f"in the docstring at the top of this file.)")
            continue
        train_proba_df = pd.DataFrame(train_proba, columns=classes)
        test_proba_df = pd.DataFrame(test_proba, columns=classes)
        results[name] = (train_proba_df, test_proba_df)

        train_pred = train_proba.argmax(axis=1)
        test_pred = test_proba.argmax(axis=1)
        print(f"  {name}: train accuracy = {accuracy_score(y_train_enc, train_pred):.3f}, "
              f"test accuracy = {accuracy_score(y_test_enc, test_pred):.3f}")
    return results


def cv_fold_splits(X_train_raw, y_train_enc, folds, repeats, groups=None, loco_clusters=0):
    """The (repeat, fold, fit_idx, val_idx) splits cross_validate_models scores.

    groups=None, loco_clusters=0: stratified k-fold, repeated with new fold assignments.
    groups (one label per compound, e.g. its chemical system): stratified group k-fold, so
        compounds sharing a label always land in the same fold.
    loco_clusters=k: leave-one-cluster-out -- k-means (k clusters) on the standardised,
        median-imputed features, each cluster held out once in turn."""
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
    if loco_clusters:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        Z = StandardScaler().fit_transform(X_train_raw.fillna(X_train_raw.median().fillna(0.0)))
        labels = KMeans(n_clusters=loco_clusters, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)
        return [(1, c + 1, np.flatnonzero(labels != c), np.flatnonzero(labels == c))
                for c in range(loco_clusters)]
    if groups is not None:
        return [(r + 1, f + 1, fit_idx, val_idx) for r in range(repeats)
                for f, (fit_idx, val_idx) in enumerate(StratifiedGroupKFold(
                    n_splits=folds, shuffle=True, random_state=RANDOM_STATE + r
                ).split(X_train_raw, y_train_enc, groups))]
    rskf = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE)
    return [(i // folds + 1, i % folds + 1, fit_idx, val_idx)
            for i, (fit_idx, val_idx) in enumerate(rskf.split(X_train_raw, y_train_enc))]


def cross_validate_models(model_names, X_train_raw, y_train_enc, classes, folds, repeats, model_kwargs,
                          groups=None, loco_clusters=0):
    """Cross-validation on the training compounds only, for choosing the feature set/method/
    number of features without touching the held-out compounds (fold schemes: see
    cv_fold_splits). Each fold refits median imputation and the model (built and fitted
    exactly as the final model) on the other folds and scores the left-out fold. Returns one
    row per model per fold: its size, overall accuracy and macro-averaged correct rate/
    sensitivity/specificity."""
    splits = cv_fold_splits(X_train_raw, y_train_enc, folds, repeats, groups, loco_clusters)
    if loco_clusters:
        names = np.array(classes)
        comp = pd.DataFrame({f"cluster {f}": pd.Series(names[y_train_enc[v]]).value_counts()
                             for _, f, _, v in splits}).fillna(0).astype(int)
        print("Compounds per structure type in each held-out cluster:")
        print(comp.to_string())
    rows = []
    for i, (rep, fold, fit_idx, val_idx) in enumerate(splits):
        X_fit, X_val = X_train_raw.iloc[fit_idx], X_train_raw.iloc[val_idx]
        med = X_fit.median().fillna(0.0)
        X_fit, X_val = X_fit.fillna(med), X_val.fillna(med)
        y_fit, y_val = y_train_enc[fit_idx], y_train_enc[val_idx]
        models = get_models(**model_kwargs)
        for name in model_names:
            try:
                model = fit_model(name, models[name], X_fit, y_fit)
                proba = pd.DataFrame(model.predict_proba(X_val), columns=classes)
            except Exception as e:
                print(f"  [warning] {name} failed in CV fold {i + 1} ({e!r}); skipped.")
                continue
            metrics, acc = compute_class_metrics(np.array(classes)[y_val], proba, classes)
            rows.append({"model": name, "repeat": rep, "fold": fold, "n_val": len(val_idx),
                         "accuracy": acc, "correct_rate": metrics["correct_rate"].mean(),
                         "sensitivity": metrics["sensitivity"].mean(),
                         "specificity": metrics["specificity"].mean()})
        print(f"  CV fold {i + 1}/{len(splits)} done")
    return pd.DataFrame(rows)


def add_overall_row(metrics_df):
    """Appends a headline "OVERALL (macro avg)" row: the simple, unweighted mean of
    correct_rate/sensitivity/specificity across the per-class rows above. It is a
    macro-average (mean of per-class rates), not a class-size-weighted or micro-average
    (pooled-count) one, which matters here since the kept structure types range from 17 to
    76 validation compounds -- a macro-average weights CaBe2Ge2/Cu2Sb/PrOI/UAs2 equally
    with the much larger PbClF/ZrCuSiAs classes rather than letting the big classes
    dominate."""
    overall = {
        "structure_type": "OVERALL (macro avg)",
        "n_true": int(metrics_df["n_true"].sum()),
        "correct_rate": metrics_df["correct_rate"].mean(),
        "sensitivity": metrics_df["sensitivity"].mean(),
        "specificity": metrics_df["specificity"].mean(),
        "TP": np.nan, "FN": np.nan, "TN": np.nan, "FP": np.nan,
    }
    return pd.concat([metrics_df, pd.DataFrame([overall])], ignore_index=True)


def compute_class_metrics(y_true, proba_df, classes):
    """Per-class correct rate / sensitivity / specificity, argmax-based: a compound is
    "predicted positive" for exactly one class -- whichever one won the highest predicted
    probability, full stop, with no threshold anywhere. Each class is scored one-vs-rest
    ("this class vs every other class"), using argmax as the decision rule, since that's
    the decision rule actually used everywhere else in this project. Returns
    (metrics_df, overall_multiclass_accuracy)."""
    pred_labels = np.array(classes)[proba_df.values.argmax(axis=1)]
    y_true = np.asarray(y_true)
    rows = []
    for cls in classes:
        is_cls = (y_true == cls)
        predicted_cls = (pred_labels == cls)
        tp = int(np.sum(is_cls & predicted_cls))
        fn = int(np.sum(is_cls & ~predicted_cls))
        tn = int(np.sum(~is_cls & ~predicted_cls))
        fp = int(np.sum(~is_cls & predicted_cls))
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        correct_rate = (tp + tn) / (tp + fn + tn + fp)
        rows.append({
            "structure_type": cls, "n_true": int(is_cls.sum()),
            "correct_rate": correct_rate, "sensitivity": sensitivity,
            "specificity": specificity, "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        })
    overall_acc = (pred_labels == y_true).mean()
    return pd.DataFrame(rows), overall_acc


def build_per_compound_table(model_name, split_name, df_subset, y_true, proba_df, classes):
    """Row-level detail: for every compound, its true structure type, the model's argmax
    prediction, whether that was correct, and the predicted probability assigned to the
    TRUE class (a low value here means the model was confidently wrong, not just wrong)."""
    pred_labels = np.array(classes)[proba_df.values.argmax(axis=1)]
    class_index = {c: j for j, c in enumerate(classes)}
    proba_values = proba_df.values
    prob_of_true_class = np.array(
        [proba_values[i, class_index[y_true[i]]] for i in range(len(y_true))]
    )
    out = pd.DataFrame({
        "model": model_name,
        "split": split_name,
        "folder": df_subset["folder"].values,
        "filename": df_subset["filename"].values,
        "formula_sum": df_subset["formula_sum"].values,
        "true_structure_type": y_true,
        "predicted_structure_type": pred_labels,
        "correct": y_true == pred_labels,
        "predicted_probability_of_true_class": prob_of_true_class,
    })
    return out


def build_confusion_breakdown(model_name, split_name, y_true, proba_df, classes):
    """Long-format confusion breakdown (true structure type x predicted structure type,
    argmax-based). Only non-zero cells are kept, one row per (true, predicted) pair, so
    it's easy to sort by count and see e.g. 'how many Cu2Sb compounds got called PbFCl'
    at a glance, rather than reading a full class x class grid."""
    pred_labels = np.array(classes)[proba_df.values.argmax(axis=1)]
    cm = confusion_matrix(y_true, pred_labels, labels=classes)
    rows = []
    for i, true_cls in enumerate(classes):
        for j, pred_cls in enumerate(classes):
            count = int(cm[i, j])
            if count > 0:
                rows.append({
                    "model": model_name, "split": split_name,
                    "true_structure_type": true_cls,
                    "predicted_structure_type": pred_cls,
                    "count": count,
                    "is_correct": true_cls == pred_cls,
                })
    return pd.DataFrame(rows)


def print_top_confusions(confusion_df, model_name, split_name, top_n=10):
    """Console summary: the most common ways this model gets it WRONG on this split,
    sorted by how many compounds were involved -- e.g. 'Cu2Sb -> UAs2: 4 compounds' tells
    you those two classes are being mixed up with each other, which is exactly what a flat
    sensitivity/specificity table can't show you (it tells you THAT Cu2Sb has low
    specificity, not WHICH other class is stealing its predictions)."""
    sub = confusion_df[
        (confusion_df["model"] == model_name) & (confusion_df["split"] == split_name)
        & (~confusion_df["is_correct"])
    ].sort_values("count", ascending=False)
    if sub.empty:
        print(f"  {model_name} ({split_name}): no misclassifications.")
        return
    print(f"  {model_name} ({split_name}) -- top misclassifications:")
    for _, r in sub.head(top_n).iterrows():
        print(f"    {r['true_structure_type']:>10s} true -> predicted "
              f"{r['predicted_structure_type']:<10s}  ({r['count']} compound"
              f"{'s' if r['count'] != 1 else ''})")


def plot_predicted_probability_panel(model_name, train_proba_df, test_proba_df, y_train,
                                      y_test, classes, outfile=None):
    """One figure per model: a grid of panels, one per structure type, each showing that
    type's predicted probability across all samples (train block, then test block),
    argmax-scored -- one panel per class we kept, but with no decision-threshold line
    (there isn't a single-class cutoff under argmax: a compound's fate in this panel's
    class depends on how ITS probability compares to the same compound's probability in
    every OTHER panel, not on any fixed line).

    Every point gets a visual argmax verdict, and the four confusion-matrix categories are
    deliberately NOT all drawn the same way -- the one that's easy to miss (a real member
    of this panel's own class that argmax gave away to someone else) gets its own loud
    marker rather than relying on the subtle presence/absence of a thin ring:
      - true positive (really this class, argmax agrees): filled circle in this panel's
        own colour, black ring.
      - false negative (really this class, argmax picked something else instead): a bold
        red X, drawn on top of everything else in the panel -- this is the "missed" case,
        and it's the one this view exists to make impossible to overlook.
      - false positive (some other true class, argmax wrongly gave it to this one): filled
        circle in ITS OWN true colour (not this panel's colour), black ring -- reads as
        "a stolen compound," since ring + wrong colour is unambiguous.
      - true negative (some other true class, argmax correctly didn't pick this one): small
        faint dot, no ring -- background."""
    n_classes = len(classes)
    n_cols = 3
    n_rows = int(np.ceil(n_classes / n_cols))

    y_all = np.concatenate([y_train, y_test])
    proba_all = pd.concat([train_proba_df, test_proba_df], axis=0).reset_index(drop=True)
    n_train = len(y_train)
    x = np.arange(len(y_all))
    argmax_label = np.array(classes)[proba_all[classes].values.argmax(axis=1)]
    MISS_COLOR = "#D62728"  # a red distinct from every entry in COLORBLIND_PALETTE
    x_tick_max = max(800, int(np.ceil(len(y_all) / 200.0)) * 200)

    color_map = {c: COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)] for i, c in enumerate(classes)}
    panel_labels = string.ascii_lowercase

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    for i, cls in enumerate(classes):
        ax = axes[i // n_cols][i % n_cols]
        won_argmax = (argmax_label == cls)
        is_cls = (y_all == cls)
        for true_cls in classes:
            if true_cls == cls:
                continue
            true_mask = (y_all == true_cls)
            ax.scatter(x[true_mask & ~won_argmax], proba_all[cls].values[true_mask & ~won_argmax],
                       s=14, color=color_map[true_cls], label=format_structure_type(true_cls),
                       alpha=0.55, edgecolors="none", zorder=2)
            ax.scatter(x[true_mask & won_argmax], proba_all[cls].values[true_mask & won_argmax],
                       s=32, color=color_map[true_cls], label="_nolegend_",
                       alpha=0.95, edgecolors="black", linewidths=0.7, zorder=3)
        ax.scatter(x[is_cls & won_argmax], proba_all[cls].values[is_cls & won_argmax],
                   s=32, color=color_map[cls], label=format_structure_type(cls),
                   alpha=0.95, edgecolors="black", linewidths=0.7, zorder=4)
        ax.scatter(x[is_cls & ~won_argmax], proba_all[cls].values[is_cls & ~won_argmax],
                   s=90, color=MISS_COLOR, marker="X", label="_nolegend_",
                   alpha=0.95, edgecolors="black", linewidths=0.6, zorder=5)
        ax.axvline(n_train, color="black", linewidth=1, label="_nolegend_")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(np.arange(0, x_tick_max + 1, 200))
        ax.set_xlim(-0.02 * x_tick_max, x_tick_max * 1.02)
        ax.set_title(f"({panel_labels[i]}) {format_structure_type(cls)}", fontsize=16, fontweight="bold")
        ax.set_xlabel("Sample Number", fontsize=13)
        ax.set_ylabel("Prediction Probability", fontsize=13)
        ax.tick_params(axis="both", labelsize=12)

    for j in range(n_classes, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    class_handles = [plt.scatter([], [], s=14, color=color_map[c], alpha=0.55, edgecolors="none",
                                  label=format_structure_type(c)) for c in classes]
    class_labels = [h.get_label() for h in class_handles]
    ring_handle = plt.scatter([], [], s=48, color="white", edgecolors="black", linewidths=1.1,
                               label="Sample labelled this structure-type")
    plain_handle = plt.scatter([], [], s=22, color="white", edgecolors="#888888", linewidths=1.0,
                                label="Sample correctly labelled a different structure-type")
    miss_handle = plt.scatter([], [], s=73, color=MISS_COLOR, marker="X", edgecolors="black", linewidths=0.8,
                               label="Sample incorrectly labelled a different structure-type")
    handles = class_handles + [ring_handle, plain_handle, miss_handle]
    labels = class_labels + [ring_handle.get_label(), plain_handle.get_label(), miss_handle.get_label()]
    fig_h = fig.get_size_inches()[1]
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.66 / fig_h), markerscale=2.0, fontsize=14)
    fig.tight_layout(rect=[0, 0.54 / fig_h, 1, 0.99])
    if outfile:
        fig.savefig(outfile, dpi=150, bbox_inches="tight")
        print(f"Saved {outfile}")
    plt.close(fig)


def write_word_report(class_metrics_df, model_names, out):
    """Writes model_metrics_report.docx: one section per model, each with two tables
    (validation set, then training set) of correct rate/sensitivity/specificity per
    structure type plus the overall multiclass argmax accuracy -- a report-ready rendering
    of model_metrics_by_structure_type.csv. Needs `pip install python-docx`; if that's not
    installed, prints a warning and skips this step (everything else in the script still
    runs and the CSVs are still written)."""
    try:
        from docx import Document
    except ImportError:
        print("\n[warning] python-docx not installed -- skipping model_metrics_report.docx. "
              "Run: pip install python-docx")
        return

    doc = Document()
    doc.add_heading("Classifier training results", level=0)
    doc.add_paragraph(
        "Correct rate, sensitivity and specificity are argmax-based (whichever class wins "
        "the highest predicted probability, one-vs-rest per structure type, no decision "
        "threshold). Overall accuracy is the single-number multiclass argmax accuracy for "
        "the split as a whole."
    )

    for model_name in model_names:
        doc.add_heading(MODEL_DISPLAY_NAMES.get(model_name, model_name), level=1)
        model_df = class_metrics_df[class_metrics_df["model"] == model_name]
        cv = model_df[model_df["split"] == "cv"]
        if not cv.empty:
            r = cv.iloc[0]
            doc.add_paragraph(
                f"Cross-validated on the training compounds ({r['cv_scheme']}): accuracy "
                f"{r['overall_multiclass_accuracy']:.3f} ± {r['cv_sd_accuracy']:.3f}, macro-avg "
                f"sensitivity {r['sensitivity']:.3f}, specificity {r['specificity']:.3f}. Use this to "
                f"choose between feature sets; the validation set below is the held-out test.")
        for split_name, split_label in [("validation", "Validation set"), ("training", "Training set")]:
            split_df = model_df[model_df["split"] == split_name]
            if split_df.empty:
                continue
            overall_acc = split_df["overall_multiclass_accuracy"].iloc[0]
            doc.add_heading(split_label, level=2)
            doc.add_paragraph(f"Overall multiclass accuracy (argmax): {overall_acc:.3f}")

            table = doc.add_table(rows=1, cols=5)
            table.style = "Light Grid Accent 1"
            hdr_cells = table.rows[0].cells
            for i, col in enumerate(["Structure type", "N", "Correct rate", "Sensitivity", "Specificity"]):
                hdr_cells[i].text = col
                for p in hdr_cells[i].paragraphs:
                    for r in p.runs:
                        r.font.bold = True

            for _, row in split_df.iterrows():
                cells = table.add_row().cells
                cells[0].text = format_structure_type_plain(str(row["structure_type"]))
                cells[1].text = "" if pd.isna(row["n_true"]) else str(int(row["n_true"]))
                cells[2].text = f"{row['correct_rate']:.3f}" if pd.notna(row["correct_rate"]) else ""
                cells[3].text = f"{row['sensitivity']:.3f}" if pd.notna(row["sensitivity"]) else ""
                cells[4].text = f"{row['specificity']:.3f}" if pd.notna(row["specificity"]) else ""
                if row["structure_type"] == "OVERALL (macro avg)":
                    for c in cells:
                        for p in c.paragraphs:
                            for r in p.runs:
                                r.font.bold = True
            doc.add_paragraph("")

    outfile = out("model_metrics_report.docx")
    doc.save(outfile)
    print(f"Saved {outfile}")


def format_structure_type_plain(name):
    """Word doesn't render matplotlib mathtext subscripts -- plain digits are fine in a
    table cell, so this is deliberately NOT format_structure_type (which wraps digits in
    '$_{...}$' for the matplotlib figure titles/legend)."""
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ternary_plus_ml_matrix.csv")
    parser.add_argument("--min-class-size", type=int, default=MIN_CLASS_SIZE)
    parser.add_argument("--validation-split-csv", default=None,
                        help="per_compound_predictions_*.csv from an earlier run: hold out its "
                             "validation compounds (by filename) instead of a fresh random split, "
                             "so a matrix with extra classes keeps the same held-out compounds. A "
                             "class with no compound in the file gets its own stratified 1/3 held out.")
    parser.add_argument("--n-features", type=int, default=N_FEATURES)
    parser.add_argument("--rf-max-depth", type=int, default=None,
                         help="Caps RandomForest's tree depth (default: None -- sklearn's "
                              "own default, unlimited depth, same as before this flag "
                              "existed). Trees currently grow fully, which risks "
                              "overfitting given some structure types have as few as "
                              "--min-class-size examples; try e.g. 10-15 to test whether "
                              "constraining depth improves held-out accuracy.")
    parser.add_argument("--rf-min-samples-leaf", type=int, default=1,
                         help="Minimum samples per RandomForest leaf (default: %(default)s "
                              "-- sklearn's own default). "
                              "Try e.g. 2-5 alongside or instead of --rf-max-depth.")
    parser.add_argument("--xgb-learning-rate", type=float, default=0.1,
                         help="Manual override for XGBoost's learning_rate (default: "
                              "%(default)s).")
    parser.add_argument("--models", nargs="+", default=["TabPFN"],
                         choices=["RandomForest", "XGBoost", "TabPFN"],
                         help="Models to train (default: TabPFN). Pass e.g. RandomForest XGBoost TabPFN "
                              "to compare all three.")
    parser.add_argument("--xgb-max-depth", type=int, default=6,
                         help="Manual override for XGBoost's max_depth (default: %(default)s).")
    parser.add_argument("--stage2-cv-folds", type=int, default=STAGE2_CV_FOLDS,
                         help="Number of folds for stage-2 cross-validated permutation "
                              "importance (default: %(default)s). More folds = every "
                              "compound held out on a smaller slice each time; roughly "
                              "linear in runtime (each fold refits a 400-tree Random "
                              "Forest and runs 5-repeat permutation importance).")
    parser.add_argument("--stage2-method", choices=["permutation", "conditional"], default="permutation",
                         help="Ranking method used in stage 2 to actually select the final "
                              "--n-features columns (default: %(default)s). 'permutation' is "
                              "the original standard/unconditional method. 'conditional' uses "
                              "conditional_permutation_importance.py instead (see that file's "
                              "docstring) -- shuffles each feature only within groups of samples "
                              "that share similar values of its correlated partners, instead of "
                              "shuffling completely at random, which matters a lot given how "
                              "many columns here are arithmetic rewrites of the same underlying "
                              "property. Noticeably slower than 'permutation' (a conditioning-"
                              "partition tree has to be fit per feature, per fold, and it can't "
                              "use sklearn's C-level internals) -- use --output-suffix so it "
                              "doesn't overwrite a 'permutation' run's rankings.")
    parser.add_argument("--cv-folds", type=int, default=5,
                         help="Also cross-validate each model on the training compounds only, with "
                              "this many stratified folds (default: %(default)s; 0 turns it off). "
                              "Its mean accuracy is the score to compare feature sets/methods/"
                              "numbers of features by, so the held-out compounds are used only "
                              "once, for the final model.")
    parser.add_argument("--cv-repeats", type=int, default=1,
                         help="Repeat the cross-validation with this many different fold "
                              "assignments and average (default: %(default)s).")
    parser.add_argument("--cv-groups", choices=["none", "chemical_system", "a_element", "loco"], default="none",
                         help="How the cross-validation folds are drawn (default: none = stratified "
                              "random folds). chemical_system: compounds with the same set of "
                              "elements always share a fold, so stoichiometry variants of one "
                              "system (e.g. the FeSe1-xTex series) are never split between "
                              "training and test. a_element: compounds with the same element on "
                              "site A always share a fold, so each fold's A-site elements are "
                              "new to its training compounds. loco: leave-one-cluster-out -- "
                              "k-means on the model's standardised features into --loco-clusters clusters, each "
                              "held out once; tests prediction for chemistry unlike anything in "
                              "training. Its accuracy is pooled over clusters (each compound is "
                              "predicted once).")
    parser.add_argument("--loco-clusters", type=int, default=5,
                         help="Number of k-means clusters for --cv-groups loco (default: %(default)s).")
    parser.add_argument("--output-suffix", default="",
                         help="Appended to every output filename (CSVs, PNGs, and the .docx) "
                              "so runs with different settings (e.g. different feature sets) "
                              "don't overwrite each other. Example: --output-suffix _cv10 "
                              "-> feature_importance_ranking_cv10.csv. If omitted AND "
                              "--load-top-features is given, this is auto-derived from that "
                              "file's own name instead (e.g. top_features_raw_dendro_15.csv "
                              "-> _raw_dendro_15) -- see the note printed at runtime. Pass "
                              "this explicitly to override the auto-derived name.")
    parser.add_argument("--load-top-features", default=None,
                         help="Path to a previously-saved feature_importance_ranking*.csv "
                              "(from an earlier run on the SAME --input file). When given, "
                              "SKIPS the expensive stage-1 Gini prune / stage-2 cross-"
                              "validated permutation importance entirely and just reuses "
                              "that file's top --n-features features (by rank). Use this to "
                              "re-run only the downstream model-fitting / plotting steps "
                              "quickly (seconds, not the full multi-fold CV) once you've "
                              "already picked a feature set you're happy with.")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                         help="Drop any descriptor column populated for less than this "
                              "fraction of the class-filtered compounds (default 0.5) "
                              "before this script's own stage-1 Gini prune / stage-2 "
                              "permutation importance -- same rationale, default, and "
                              "role_C exemption (see involves_role_c()) as boruta_check.py's "
                              "own --min-coverage. If --load-top-features came from a "
                              "boruta_check.py run, use the SAME --min-coverage here too, "
                              "the way --min-class-size already has to match, or this can "
                              "drop a column that run's feature list still expects -- this "
                              "matters most for role_C columns specifically, since a "
                              "mismatched --min-coverage is the only way their exemption "
                              "could disagree between the two scripts. Pass 0 to disable.")
    args = parser.parse_args()
    suffix = args.output_suffix
    if not suffix and args.load_top_features:
        # No --output-suffix given -- auto-derive one from --load-top-features's own
        # filename, so e.g. top_features_raw_dendro_15.csv's outputs are tagged
        # _raw_dendro_15 without you having to type a matching --output-suffix by hand
        # (and risk a typo that overwrites a different method's run). select_features.py's
        # own auto-naming already encodes feature-space/method/n-features/force-include
        # into this filename (top_features_<feature-space>_<method>[_nofi]_<n>.csv), so
        # stripping the generic "top_features_" prefix and keeping the rest is enough to
        # tell runs apart at a glance. Pass --output-suffix explicitly to override this.
        stem = Path(args.load_top_features).stem
        if stem.startswith("top_features_"):
            stem = stem[len("top_features_"):]
        suffix = f"_{stem}"
        print(f"[auto-suffix] No --output-suffix given -- using '{suffix}' (derived from "
              f"--load-top-features={args.load_top_features}) so these outputs don't "
              f"collide with a different method's run. Pass --output-suffix explicitly to "
              f"override.")

    def out(name):
        """Insert --output-suffix before a filename's extension, e.g.
        out('feature_importance_ranking.csv') -> 'feature_importance_ranking_cv10.csv'
        when --output-suffix=_cv10, or the name unchanged when no suffix was given."""
        if not suffix:
            return name
        stem, dot, ext = name.rpartition(".")
        return f"{stem}{suffix}.{ext}" if dot else f"{name}{suffix}"

    X, y, df = load_and_filter(args.input, args.min_class_size)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = list(le.classes_)

    # Most-to-least-populous ordering, used only for panel/legend layout in the figures --
    # `classes` above stays alphabetical since that's what LabelEncoder/model class columns
    # are keyed to; this is a separate, purely-cosmetic ordering for plot_predicted_probability_panel.
    plot_order = df["folder"].value_counts().index.tolist()

    # ---- coverage filter: drop any column below --min-coverage of the FULL class-filtered
    # pool, before the train/test split. See --min-coverage's own help text -- a column
    # that's mostly missing gets mostly the same median-imputed value below, so letting it
    # into stage-1/stage-2 selection risks a missingness-vs-class artifact rather than real
    # chemistry. Skipped entirely when --load-top-features is given and this run doesn't do
    # its own selection anyway, but left in either way for consistent column bookkeeping.
    # role_C columns are exempt (see involves_role_c()), same as boruta_check.py's own
    # --min-coverage filter -- without this exemption here too, a role_C column that Boruta/
    # select_features.py legitimately confirmed as a feature (because THAT script exempted
    # it) would get dropped again by THIS script's own filter, and --load-top-features would
    # then hard-fail with "features not present in this run's usable columns" even though
    # the feature list and --input file are perfectly consistent with each other.
    if args.min_coverage > 0:
        coverage = X.notna().mean()
        role_c_exempt = {c for c in X.columns if involves_role_c(c)}
        low_coverage_cols = [c for c in X.columns
                              if coverage[c] < args.min_coverage and c not in role_c_exempt]
        if low_coverage_cols:
            print(f"\n[coverage filter] Dropping {len(low_coverage_cols)} column(s) below "
                  f"--min-coverage={args.min_coverage:.0%} of the {len(X)} class-filtered "
                  f"compounds:")
            for c in sorted(low_coverage_cols, key=lambda c: coverage[c]):
                print(f"    {c:<35s} {coverage[c]:6.1%} populated")
            X = X.drop(columns=low_coverage_cols)
        exempted_but_low = sorted((c for c in role_c_exempt if coverage[c] < args.min_coverage),
                                   key=lambda c: coverage[c])
        if exempted_but_low:
            print(f"\n[coverage filter] NOT dropping {len(exempted_but_low)} role_C "
                  f"column(s) despite being below --min-coverage -- their sparsity is "
                  f"structural (only compounds with a 3rd distinct element/site get a real "
                  f"value at all), not a data gap, so they stay eligible, e.g. "
                  f"{exempted_but_low[:5]}{'...' if len(exempted_but_low) > 5 else ''}")

    if args.validation_split_csv:
        is_val = validation_mask(df, y_enc, args.validation_split_csv)
        X_train, X_test, y_train_enc, y_test_enc = X.loc[~is_val], X.loc[is_val], y_enc[~is_val], y_enc[is_val]
    else:
        X_train, X_test, y_train_enc, y_test_enc = train_test_split(
            X, y_enc, test_size=TEST_SIZE, stratify=y_enc, random_state=RANDOM_STATE
        )

    # Drop columns that are entirely NaN just in this outer-training split (e.g. "_D"-role
    # columns when none of the kept structure types have 4-element compounds, or a column
    # that cleared --min-coverage overall but landed entirely in the validation rows this
    # --seed put aside) -- SimpleImputer silently drops these itself, so we do it explicitly
    # first to keep column bookkeeping correct.
    all_nan_cols = X_train.columns[X_train.isna().all()]
    if len(all_nan_cols) > 0:
        print(f"Dropping {len(all_nan_cols)} descriptor columns that are 100% missing for "
              f"this class subset (e.g. roles/pairs never present, such as D when no kept "
              f"structure type has 4-element compounds).")
    usable_cols = [c for c in X.columns if c not in all_nan_cols]
    X_train, X_test = X_train[usable_cols], X_test[usable_cols]

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=usable_cols, index=X_train.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=usable_cols, index=X_test.index)

    print("\nSelecting features by permutation importance...")
    if args.load_top_features:
        top_cols = read_feature_list(args.load_top_features, args.n_features)
        missing = [c for c in top_cols if c not in X_train_imp.columns]
        if missing:
            raise SystemExit(
                f"--load-top-features gave {len(missing)} features not present in this run's "
                f"usable columns (e.g. {missing[:5]}) -- make sure --input/--min-class-size "
                f"match the run that produced {args.load_top_features}.")
        print(f"Loaded top {len(top_cols)} features from {args.load_top_features} -- "
              f"SKIPPING stage-1 Gini prune / stage-2 permutation importance entirely.")
    else:
        top_cols, importances, importances_std, gini_importances = select_top_features(
            X_train_imp, y_train_enc, args.n_features, cv_folds=args.stage2_cv_folds,
            stage2_method=args.stage2_method)
        feature_ranking_df = pd.DataFrame({
            "feature": importances.index,
            "permutation_importance_mean": importances.values,
            "permutation_importance_std": importances_std.values,
        }).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)
        feature_ranking_df.insert(0, "rank", np.arange(1, len(feature_ranking_df) + 1))
        feature_ranking_df.to_csv(out("feature_importance_ranking.csv"), index=False)
        print(f"Saved {out('feature_importance_ranking.csv')} (all {len(feature_ranking_df)} candidate "
              f"features considered in stage 2, ranked by permutation importance; top "
              f"{args.n_features} of these were kept for modeling)")

        gini_ranking_df = pd.DataFrame({
            "feature": gini_importances.index,
            "gini_importance": gini_importances.values,
        }).sort_values("gini_importance", ascending=False).reset_index(drop=True)
        gini_ranking_df.insert(0, "rank", np.arange(1, len(gini_ranking_df) + 1))
        gini_ranking_df.to_csv(out("gini_importance_ranking.csv"), index=False)
        print(f"Saved {out('gini_importance_ranking.csv')} (Gini/impurity importance for all "
              f"{len(gini_ranking_df)} usable columns from the stage-1 prune fit, before any "
              f"candidate pool was cut down)")

        top20_gini = gini_ranking_df.head(20)["feature"].tolist()
        top20_perm = feature_ranking_df.head(20)["feature"].tolist()
        n_common = len(set(top20_gini) & set(top20_perm))
        print(f"\nTop 20 features by Gini/impurity importance (stage-1 prune fit):")
        print(gini_ranking_df.head(20)[["rank", "feature", "gini_importance"]].to_string(index=False))
        print(f"\nTop 20 features by permutation importance (stage-2, held-out inner split, "
              f"mean +/- std over {PERMUTATION_REPEATS} shuffles):")
        print(feature_ranking_df.head(20)[
            ["rank", "feature", "permutation_importance_mean", "permutation_importance_std"]
        ].to_string(index=False))
        print(f"\n{n_common} of these 20 features appear in BOTH top-20 lists ({n_common}/20 "
              f"overlap) -- Gini importance is cheap but biased toward features with many "
              f"possible split points and isn't evaluated on held-out data, so some disagreement "
              f"with the more rigorous permutation-importance ranking (used for the actual "
              f"feature selection below) is expected; large disagreement here is exactly the "
              f"kind of thing Figure 3 of the original paper highlights about F-ratio vs CR-FS.")

    X_train_sel = X_train_imp[top_cols]
    X_test_sel = X_test_imp[top_cols]

    print_class_weight_diagnostic(y_train_enc, classes)

    xgb_learning_rate, xgb_max_depth = args.xgb_learning_rate, args.xgb_max_depth
    if args.xgb_learning_rate != 0.1 or args.xgb_max_depth != 6:
        print(f"\nXGBoost manual override: learning_rate={xgb_learning_rate}, "
              f"max_depth={xgb_max_depth}")

    if args.rf_max_depth is not None or args.rf_min_samples_leaf != 1:
        print(f"\nRandomForest tree constraints: max_depth={args.rf_max_depth}, "
              f"min_samples_leaf={args.rf_min_samples_leaf}")
    models = get_models(rf_max_depth=args.rf_max_depth, rf_min_samples_leaf=args.rf_min_samples_leaf,
                         xgb_learning_rate=xgb_learning_rate, xgb_max_depth=xgb_max_depth,
                         tabpfn="TabPFN" in args.models)
    models = {name: m for name, m in models.items() if name in args.models}
    results = fit_predict_all(models, X_train_sel, y_train_enc, X_test_sel, y_test_enc, classes)

    y_train_labels = le.inverse_transform(y_train_enc)
    y_test_labels = le.inverse_transform(y_test_enc)

    cv_summary = None
    if args.cv_folds and args.cv_folds > 1:
        groups = None
        if args.cv_groups == "loco":
            scheme = f"leave-one-cluster-out ({args.loco_clusters} k-means clusters)"
        else:
            scheme = f"{args.cv_folds}-fold" + (f" x {args.cv_repeats} repeats" if args.cv_repeats > 1 else "")
            if args.cv_groups == "chemical_system":
                scheme += ", grouped by chemical system"
                groups = df.loc[X_train.index, "elements"].astype(str).map(
                    lambda e: "-".join(sorted(e.split("|")))).to_numpy()
            elif args.cv_groups == "a_element":
                scheme += ", grouped by A-site element"
                groups = df.loc[X_train.index, "role_A"].astype(str).to_numpy()
            if groups is not None:
                print(f"\n{len(set(groups))} groups among the {len(X_train)} training compounds.")
        print(f"\nCross-validating on the {len(X_train)} training compounds ({scheme})...")
        cv_folds = cross_validate_models(
            list(results), X_train[top_cols], y_train_enc, classes, args.cv_folds, args.cv_repeats,
            dict(rf_max_depth=args.rf_max_depth, rf_min_samples_leaf=args.rf_min_samples_leaf,
                 xgb_learning_rate=xgb_learning_rate, xgb_max_depth=xgb_max_depth,
                 tabpfn="TabPFN" in args.models),
            groups=groups, loco_clusters=args.loco_clusters if args.cv_groups == "loco" else 0)
        if not cv_folds.empty:
            cv_folds.to_csv(out("cv_folds.csv"), index=False)
            weighted = args.cv_groups == "loco"

            def wmean(col):
                return lambda v: np.average(v, weights=cv_folds.loc[v.index, "n_val"]) if weighted else v.mean()
            cv_summary = cv_folds.groupby("model").agg(
                overall_multiclass_accuracy=("accuracy", wmean("accuracy")), cv_sd_accuracy=("accuracy", "std"),
                correct_rate=("correct_rate", wmean("correct_rate")),
                sensitivity=("sensitivity", wmean("sensitivity")),
                specificity=("specificity", wmean("specificity")), n_folds=("accuracy", "size")).reset_index()
            cv_summary["cv_scheme"] = scheme
            print("\nCross-validated accuracy on the training compounds (mean ± sd over folds):")
            for _, r in cv_summary.iterrows():
                print(f"  {r['model']}: {r['overall_multiclass_accuracy']:.3f} ± {r['cv_sd_accuracy']:.3f}  "
                      f"(macro sensitivity {r['sensitivity']:.3f})")
            print(f"Saved {out('cv_folds.csv')} (every fold's scores)")

    df_train = df.loc[X_train.index].reset_index(drop=True)
    df_test = df.loc[X_test.index].reset_index(drop=True)

    all_class_metrics = []
    all_per_compound = []
    all_confusions = []
    for model_name, (train_proba_df, test_proba_df) in results.items():
        plot_predicted_probability_panel(
            model_name, train_proba_df, test_proba_df, y_train_labels, y_test_labels,
            plot_order, outfile=out(f"predicted_probability_panel_{model_name}.png"),
        )
        print(f"\n=== {model_name} classification report (validation set) ===")
        test_pred_labels = le.inverse_transform(test_proba_df.values.argmax(axis=1))
        print(classification_report(y_test_labels, test_pred_labels, zero_division=0))

        train_metrics, train_acc = compute_class_metrics(y_train_labels, train_proba_df, classes)
        train_metrics = add_overall_row(train_metrics)
        train_metrics.insert(0, "split", "training")
        test_metrics, test_acc = compute_class_metrics(y_test_labels, test_proba_df, classes)
        test_metrics = add_overall_row(test_metrics)
        test_metrics.insert(0, "split", "validation")
        overall_row = test_metrics[test_metrics["structure_type"] == "OVERALL (macro avg)"].iloc[0]
        print(f"\n{model_name} OVERALL (macro avg across the {len(classes)} structure types):")
        print(f"  validation: overall multiclass accuracy (argmax) = {test_acc:.3f}, "
              f"macro-avg correct rate = {overall_row['correct_rate']:.3f}, "
              f"macro-avg sensitivity = {overall_row['sensitivity']:.3f}, "
              f"macro-avg specificity = {overall_row['specificity']:.3f}")
        model_metrics = pd.concat([train_metrics, test_metrics], ignore_index=True)
        model_metrics.insert(0, "model", model_name)
        model_metrics.insert(1, "overall_multiclass_accuracy",
                              [train_acc] * len(train_metrics) + [test_acc] * len(test_metrics))
        all_class_metrics.append(model_metrics)

        all_per_compound.append(build_per_compound_table(
            model_name, "training", df_train, y_train_labels, train_proba_df, classes))
        all_per_compound.append(build_per_compound_table(
            model_name, "validation", df_test, y_test_labels, test_proba_df, classes))

        all_confusions.append(build_confusion_breakdown(
            model_name, "training", y_train_labels, train_proba_df, classes))
        all_confusions.append(build_confusion_breakdown(
            model_name, "validation", y_test_labels, test_proba_df, classes))

    class_metrics_df = pd.concat(all_class_metrics, ignore_index=True)
    if cv_summary is not None:
        cv_rows = cv_summary.assign(split="cv", structure_type="OVERALL (macro avg)",
                                    n_true=len(X_train)).drop(columns="n_folds")
        class_metrics_df = pd.concat([class_metrics_df, cv_rows], ignore_index=True)
    class_metrics_df.to_csv(out("model_metrics_by_structure_type.csv"), index=False)
    print(f"\nSaved model_metrics_by_structure_type.csv "
          f"(argmax-based correct rate / sensitivity / specificity per structure type, per "
          f"model, train + validation, plus overall_multiclass_accuracy -- cf. paper's "
          f"Table S3)")
    print(class_metrics_df.round(3).to_string(index=False))

    per_compound_df = pd.concat(all_per_compound, ignore_index=True)
    per_compound_df.to_csv(out("per_compound_predictions.csv"), index=False)
    n_wrong = (~per_compound_df["correct"]).sum()
    print(f"\nSaved per_compound_predictions.csv "
          f"({len(per_compound_df)} rows = {len(df_train) + len(df_test)} compounds x "
          f"{len(results)} models; {n_wrong} misclassifications across all models/splits)")

    confusion_df = pd.concat(all_confusions, ignore_index=True)
    confusion_df.to_csv(out("confusion_breakdown.csv"), index=False)
    print(f"\nSaved confusion_breakdown.csv (long-format true x predicted structure-type "
          f"counts, per model, train + validation; only non-zero cells kept)")
    print("\nTop misclassifications on the VALIDATION set (this is what's actually eating "
          "specificity for the weak classes -- which OTHER class is a false positive/"
          "negative being confused with):")
    for model_name in results:
        print_top_confusions(confusion_df, model_name, "validation")

    write_word_report(class_metrics_df, list(results.keys()), out)


if __name__ == "__main__":
    main()
