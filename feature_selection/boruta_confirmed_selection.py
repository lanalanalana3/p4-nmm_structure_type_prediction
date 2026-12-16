"""
boruta_confirmed_selection.py

Shared selection logic used by both select_top_raw_features.py (the raw-only descriptor
set) and select_boruta_confirmed_features.py (the full pairwise-engineered set). Nothing
in here is specific to either domain -- both callers just point it at a --input matrix and
a --boruta-csv verdicts file, and it clusters or ranks whatever "confirmed" columns it's
given. Not meant to be run standalone -- see either of those two scripts' own docstrings
for what they do and how their defaults differ.

load_confirmed(): loads a Boruta results csv, keeps only "confirmed" rows, checks those
columns are all present in --input, and applies the same class-size filter used everywhere
else in this pipeline.

select_by_dendrogram(): correlation-cluster selection -- Pearson correlation over the
outer-training compounds,
hierarchical clustering on 1-|r| distance (average linkage, matching
plot_correlation_map.py), cut to exactly `n_features` clusters, one representative kept per
cluster: its medoid (highest average |correlation| with the cluster's OTHER members).
Also writes the correlation matrix in the format plot_correlation_map.py reads.

select_by_hybrid(): the SAME correlation clustering as select_by_dendrogram (shares the
`_cluster_confirmed` clustering step, so a given --n-features/--linkage cuts the tree
identically either way), but each cluster's representative is picked by predictive
importance instead of correlation centrality: whichever member has the best mean_rank by
conditional permutation importance, averaged across `seeds` (default five: 42-46 -- see
`rank_confirmed_by_permutation_importance` below), cross-validated on the outer training
split, same computation select_by_permutation uses.
Decorrelates like select_by_dendrogram (one feature per cluster) while still favouring
predictive features within each cluster, at the cost of also running the full
permutation-importance CV once per seed (same cost as select_by_permutation, times
len(seeds)).

select_by_permutation(): ranks confirmed columns by mean_rank of conditional permutation
importance, averaged across `seeds` (default five: 42-46), each cross-validated on
the SAME outer train/test split used elsewhere in this pipeline (this one DOES use the
labels and a fitted model's performance, so -- unlike the dendrogram method -- it must
respect the held-out split to avoid leaking into whatever validation accuracy gets
reported later).

Both `seeds` parameters accept any iterable of ints; pass a single-element tuple (e.g.
`(42,)`) for a single-seed run at 1/len(seeds) of the runtime.

select_by_hybrid() and select_by_permutation() both accept an optional
`precomputed_ranking=` -- a rank_confirmed_by_permutation_importance()-shaped DataFrame --
to skip the slow permutation-importance CV entirely and just reuse an already-computed
ranking instead. permutation_importance_check.py is the pre-step that computes and saves
one (the "boruta_check.py of permutation ranking"): run it once against a given
--input/--boruta-csv/--seeds, then --method hybrid/permutation in
select_boruta_confirmed_features.py/select_top_raw_features.py both load it via
--ranking-csv and run fast, called separately, same as any other --method.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from conditional_permutation_importance import conditional_permutation_importance, neg_log_loss_scorer

STAGE2_CV_FOLDS = 5
PERMUTATION_REPEATS = 5  # shuffles per feature per fold (see check_seed_convergence.py)
TEST_SIZE = 1 / 3
RANDOM_STATE = 42
LINKAGE_METHOD = "average"  # matches plot_correlation_map.py exactly
DEFAULT_SEEDS = tuple(range(42, 47))  # 42-46: five CV/RF-fit/permutation-importance runs
                                       # on the same outer-training compounds, averaged by rank


VALIDATION_SPLIT_HELP = (
    "per_compound_predictions_*.csv from an earlier classifier_training_and_evaluation.py run "
    "(needs filename and split columns). Compounds it lists as split == 'validation' are held "
    "out, matched by filename, instead of a fresh random split -- so a matrix with extra "
    "classes (e.g. reference classes) keeps the same held-out compounds as that run. A class "
    "with no compound in the file gets its own stratified 1/3 held out (seed 42).")

_validation_masks = {}


def validation_mask(df, y_enc, validation_split_csv):
    """Boolean array over df's rows, True for held-out (validation) compounds: every compound
    validation_split_csv lists with split == "validation" (matched by filename), plus a
    stratified TEST_SIZE share (RANDOM_STATE) of each class with no compound in that file."""
    key = (validation_split_csv, len(df))
    if key in _validation_masks:
        return _validation_masks[key]
    split_df = pd.read_csv(validation_split_csv)
    missing = {"filename", "split"} - set(split_df.columns)
    if missing:
        raise SystemExit(f"{validation_split_csv} is missing column(s) {sorted(missing)}.")
    if "filename" not in df.columns:
        raise SystemExit("--validation-split-csv needs a filename column in --input.")
    listed = df["filename"].isin(set(split_df["filename"])).to_numpy()
    is_val = df["filename"].isin(set(split_df.loc[split_df["split"] == "validation", "filename"])).to_numpy(copy=True)
    if not is_val.any():
        raise SystemExit(f"None of {validation_split_csv}'s validation filenames are in --input.")
    y_enc = np.asarray(y_enc)
    new_classes = sorted(set(y_enc) - set(y_enc[listed]))
    new_rows = np.flatnonzero(np.isin(y_enc, new_classes))
    if len(new_rows):
        _, held = train_test_split(new_rows, test_size=TEST_SIZE, stratify=y_enc[new_rows],
                                   random_state=RANDOM_STATE)
        is_val[held] = True
    names = sorted(df["folder"].iloc[new_rows].unique()) if len(new_rows) else []
    print(f"[--validation-split-csv] holding out {int(is_val.sum())} of {len(df)} compounds: "
          f"{int(is_val[listed].sum())} listed as validation in {validation_split_csv}"
          + (f", plus {int(is_val[new_rows].sum())} of {len(new_rows)} from classes not in it "
             f"({', '.join(names)})" if len(new_rows) else ""))
    _validation_masks[key] = is_val
    return is_val


def outer_split(df, X, y_enc, seed, validation_split_csv=None):
    """The outer training/validation split: a stratified TEST_SIZE split at `seed`, or the
    held-out compounds of validation_split_csv (see validation_mask) when it's given."""
    if not validation_split_csv:
        return train_test_split(X, y_enc, test_size=TEST_SIZE, stratify=y_enc, random_state=seed)
    is_val = validation_mask(df, y_enc, validation_split_csv)
    return X.loc[~is_val], X.loc[is_val], np.asarray(y_enc)[~is_val], np.asarray(y_enc)[is_val]


def load_confirmed(input_csv, boruta_csv, min_class_size):
    boruta_df = pd.read_csv(boruta_csv)
    if "boruta_verdict" not in boruta_df.columns:
        raise SystemExit(f"{boruta_csv} has no 'boruta_verdict' column -- pass "
                          f"boruta_check.py's own output csv.")
    confirmed = boruta_df.loc[boruta_df["boruta_verdict"] == "confirmed", "feature"].tolist()
    if not confirmed:
        raise SystemExit(f"No 'confirmed' rows found in {boruta_csv} -- nothing to select from.")
    print(f"{len(confirmed)} Boruta-confirmed feature(s) loaded from {boruta_csv}")

    df = pd.read_csv(input_csv)
    counts = df["folder"].value_counts()
    keep_classes = counts[counts >= min_class_size].index.tolist()
    print(f"Keeping {len(keep_classes)} structure types with >= {min_class_size} examples "
          f"({df['folder'].isin(keep_classes).sum()} / {len(df)} compounds).")
    df = df[df["folder"].isin(keep_classes)].reset_index(drop=True)

    missing = [c for c in confirmed if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{len(missing)} Boruta-confirmed feature(s) from {boruta_csv} are not "
            f"present in --input (e.g. {missing[:5]}) -- make sure --input is the SAME "
            f"matrix the boruta_check.py run that produced {boruta_csv} was given.")
    return df, confirmed


def _cluster_confirmed(df, confirmed, n_features, corr_matrix_out,
                        linkage_method=LINKAGE_METHOD, cutoff_mode="n_features", r_cutoff=None,
                        validation_split_csv=None):
    """Shared clustering step behind both select_by_dendrogram (correlation-medoid
    representative) and select_by_hybrid (importance-rank representative), so a given
    --n-features/--linkage (or --r-cutoff/--linkage) cuts an identical tree either way --
    only the per-cluster representative rule differs between the two. Builds the Pearson
    correlation matrix of the outer-training compounds (the held-out ones never enter
    feature selection), writes it to `corr_matrix_out` in the exact format
    plot_correlation_map.py reads (index_col=0), then cuts a `linkage_method`-linkage
    dendrogram (1 - |r| distance).

    `cutoff_mode` picks how the tree is cut:
      "n_features" (default) -- cut to exactly `n_features` clusters (scipy fcluster,
      criterion="maxclust"). The number of clusters is chosen directly; the correlation
      strength at which any two given features end up in the same cluster falls out of
      wherever the tree happens to split.
      "r_cutoff" -- cut at a fixed |Pearson r| threshold instead (`r_cutoff`, required in
      this mode): two features merge into the same cluster if their correlation is at
      least this strong (scipy fcluster, criterion="distance", t = 1 - r_cutoff). This is
      how the original pruned feature set was actually cut (|r| >= 0.50) -- the number of
      resulting clusters is whatever falls out of the tree at that height, not something
      you choose directly.
    Returns (corr, features, cluster_ids, n_clusters_found)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform

    if cutoff_mode not in ("n_features", "r_cutoff"):
        raise ValueError(f"cutoff_mode must be 'n_features' or 'r_cutoff', got {cutoff_mode!r}")
    if cutoff_mode == "r_cutoff" and r_cutoff is None:
        raise ValueError("cutoff_mode='r_cutoff' requires r_cutoff to be set")

    y_enc = LabelEncoder().fit_transform(df["folder"].values)
    X = outer_split(df, df[confirmed], y_enc, RANDOM_STATE, validation_split_csv)[0]
    corr = X.corr()  # pandas: pairwise-complete, NaN-tolerant Pearson correlation

    const_or_allnan = corr.columns[corr.isna().all()].tolist()
    if const_or_allnan:
        print(f"Dropping {len(const_or_allnan)} confirmed column(s) with no usable "
              f"correlation (all-missing or zero-variance in this class subset): "
              f"{const_or_allnan[:5]}{'...' if len(const_or_allnan) > 5 else ''}")
        keep = [c for c in corr.columns if c not in const_or_allnan]
        corr = corr.loc[keep, keep]
    corr = corr.fillna(0.0)  # any remaining NaN (too few overlapping rows for a pair)
                              # is treated as "no measurable relationship", i.e. maximal
                              # (1 - |0| = 1) cluster distance between that pair
    corr.to_csv(corr_matrix_out)
    print(f"Saved {corr_matrix_out} ({len(corr)} x {len(corr)}) -- the same file "
          f"plot_correlation_map.py reads, so that script's heatmap/dendrogram figures "
          f"can now be generated directly from this run.")

    features = corr.columns.tolist()
    # clip before subtracting: with a small element pool (few structure types / few
    # compounds), two different property columns for the same role can be functionally
    # identical for whichever elements actually appear, and float64 correlation on
    # near-duplicate columns can round to fractionally OVER 1.0 (e.g. 1.0000000000000002)
    # -- 1 - |r| then goes slightly negative, which scipy's linkage() rejects outright
    # ("Linkage 'Z' contains negative distances"). Clamping |r| to [0, 1] first (and the
    # resulting distance to >= 0 as a second belt-and-braces clip) keeps this numerically
    # safe without changing anything for the overwhelming majority of pairs that were
    # never close to the edge.
    dist = 1 - corr.abs().clip(upper=1.0).values
    np.clip(dist, 0, None, out=dist)
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2  # enforce exact symmetry against float rounding
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method=linkage_method)

    if cutoff_mode == "n_features":
        n_features = min(n_features, len(features))
        cluster_ids = fcluster(Z, t=n_features, criterion="maxclust")
        n_clusters_found = len(set(cluster_ids))
        print(f"\nCut the {linkage_method}-linkage dendrogram over {len(features)} confirmed "
              f"features to {n_features} clusters (got {n_clusters_found} -- fcluster can "
              f"return fewer than requested if the tree doesn't split that finely at any "
              f"single cut height).")
    else:
        dist_cutoff = 1 - r_cutoff
        cluster_ids = fcluster(Z, t=dist_cutoff, criterion="distance")
        n_clusters_found = len(set(cluster_ids))
        print(f"\nCut the {linkage_method}-linkage dendrogram over {len(features)} confirmed "
              f"features at |r| >= {r_cutoff} (distance <= {dist_cutoff}): {n_clusters_found} "
              f"cluster(s)/feature(s) result -- this count falls out of the tree at this "
              f"cutoff, it isn't chosen directly.")
    return corr, features, cluster_ids, n_clusters_found


def select_by_dendrogram(df, confirmed, n_features, corr_matrix_out,
                          linkage_method=LINKAGE_METHOD, cutoff_mode="n_features", r_cutoff=None,
                          validation_split_csv=None):
    """Correlation-cluster selection matching plot_correlation_map.py's own method
    exactly: Pearson correlation over the outer-training compounds. Cuts the resulting tree to exactly `n_features` clusters (via
    `_cluster_confirmed`) and keeps each cluster's medoid (highest mean |correlation| with
    its own cluster's other members) as that cluster's representative -- a concrete,
    reproducible stand-in for "picked by inspection of the dendrogram", favouring whichever
    member is most representative of its cluster's correlation structure. See
    select_by_hybrid for the alternative rule (pick by predictive importance instead)."""
    corr, features, cluster_ids, _ = _cluster_confirmed(
        df, confirmed, n_features, corr_matrix_out, linkage_method, cutoff_mode, r_cutoff,
        validation_split_csv)

    rows = []
    for cid in sorted(set(cluster_ids)):
        members = [f for f, c in zip(features, cluster_ids) if c == cid]
        if len(members) == 1:
            medoid, medoid_avg_corr = members[0], np.nan
        else:
            sub = corr.loc[members, members].abs()
            avg_corr = (sub.sum(axis=1) - 1) / (len(members) - 1)  # exclude self-correlation
            medoid = avg_corr.idxmax()
            medoid_avg_corr = avg_corr[medoid]
        rows.append({
            "feature": medoid, "cluster_id": int(cid), "cluster_size": len(members),
            "medoid_avg_intra_cluster_abs_corr": medoid_avg_corr,
            "other_cluster_members": ";".join(m for m in members if m != medoid),
        })
    result = pd.DataFrame(rows).sort_values(
        "cluster_size", ascending=False).reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def select_by_hybrid(df, confirmed, n_features, corr_matrix_out,
                      linkage_method=LINKAGE_METHOD, label="confirmed", seeds=DEFAULT_SEEDS,
                      cutoff_mode="n_features", r_cutoff=None, precomputed_ranking=None,
                      validation_split_csv=None):
    """Same clustering as select_by_dendrogram (shares `_cluster_confirmed`, so an
    identical --n-features/--linkage cuts an identical tree either way), but each
    cluster's representative is picked by predictive importance instead of correlation
    centrality: whichever member has the best (lowest) mean_rank by conditional
    permutation importance, averaged across `seeds` (cross-validated on the outer training
    split for each seed -- same computation and same TEST_SIZE as select_by_permutation,
    via `rank_confirmed_by_permutation_importance`, so it respects the held-out split for
    the same reason select_by_permutation does: this DOES use the class labels and a
    fitted model's performance). Decorrelates
    like select_by_dendrogram (one feature kept per cluster) while still favouring
    predictive features within each cluster, at the cost of also running the full
    permutation-importance CV once per seed (same cost as select_by_permutation).

    `precomputed_ranking`: pass a rank_confirmed_by_permutation_importance()-shaped
    DataFrame (e.g. from load_permutation_ranking(), the output of
    permutation_importance_check.py -- see that script) to skip recomputing the ranking
    here entirely and just reuse it, the same way select_by_dendrogram never needed to
    recompute a shared step select_by_permutation also happens to use. Left as None (the
    default), this computes the ranking itself."""
    corr, features, cluster_ids, _ = _cluster_confirmed(
        df, confirmed, n_features, corr_matrix_out, linkage_method, cutoff_mode, r_cutoff,
        validation_split_csv)
    if precomputed_ranking is not None:
        stats = precomputed_ranking
        missing = [f for f in features if f not in stats.index]
        if missing:
            print(f"[note] --ranking-csv has no row for {len(missing)} of this run's "
                  f"{len(features)} clustered feature(s) (e.g. {missing[:5]}) -- probably "
                  f"from a different --boruta-csv/--input than this ranking was computed "
                  f"against. Those cluster(s) fall back to their first member below.")
    else:
        stats = rank_confirmed_by_permutation_importance(df, features, label, seeds, validation_split_csv)

    rows = []
    for cid in sorted(set(cluster_ids)):
        members = [f for f, c in zip(features, cluster_ids) if c == cid]
        member_stats = stats.reindex(members)
        if member_stats["mean_rank"].isna().all():
            # every member of this cluster lacked a usable importance score in ANY seed
            # (100% missing for this class subset on the training split) -- fall back to
            # the first member rather than crashing; flagged here so it's visible, not
            # silent.
            rep, rep_mean_rank, rep_mean_importance, rep_n_seeds = members[0], np.nan, np.nan, 0
            print(f"[note] cluster {cid}'s {len(members)} member(s) all lacked a usable "
                  f"importance score in every seed (100% missing for this class subset on "
                  f"the training split) -- keeping {rep} as a fallback.")
        else:
            rep = member_stats["mean_rank"].idxmin()  # lowest mean_rank = best
            rep_mean_rank = member_stats.loc[rep, "mean_rank"]
            rep_mean_importance = member_stats.loc[rep, "mean_importance"]
            rep_n_seeds = int(member_stats.loc[rep, "n_seeds"])
        rows.append({
            "feature": rep, "cluster_id": int(cid), "cluster_size": len(members),
            "representative_mean_rank": rep_mean_rank,
            "representative_mean_permutation_importance": rep_mean_importance,
            "representative_n_seeds_used": rep_n_seeds,
            "other_cluster_members": ";".join(m for m in members if m != rep),
        })
    result = pd.DataFrame(rows).sort_values(
        "cluster_size", ascending=False).reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def _rank_confirmed_by_permutation_importance_single_seed(df, confirmed, label, seed, validation_split_csv=None,
                                                           n_repeats=PERMUTATION_REPEATS):
    """One seed's worth of the computation behind `rank_confirmed_by_permutation_
    importance` below -- see that function for why multiple seeds get averaged at all.
    `seed` drives the StratifiedKFold shuffling, the RandomForestClassifier fits AND the
    permutation shuffling inside conditional_permutation_importance, so it re-does the whole
    CV; the outer train/test split is the same for every seed (seed 42, or
    validation_split_csv), so held-out compounds never enter the ranking. `label` only changes wording in the printed progress
    messages (e.g. "raw" vs "engineered"). Returns a pandas Series indexed by feature
    name, NOT sorted -- only the columns actually usable for THIS seed's class subset (see
    the "Dropping ..." note below; a column 100% missing here is simply absent from the
    returned Series, not given a placeholder value -- this can in principle differ very
    slightly seed to seed if a class-size filter interacts with a stratified split, though
    in practice it rarely does for real elemental-property data)."""
    y = df["folder"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X = df[confirmed]

    X_train, X_test, y_train_enc, y_test_enc = outer_split(df, X, y_enc, RANDOM_STATE, validation_split_csv)

    all_nan_cols = X_train.columns[X_train.isna().all()]
    if len(all_nan_cols) > 0:
        print(f"  [seed {seed}] Dropping {len(all_nan_cols)} confirmed columns 100% missing for this class subset.")
    usable_cols = [c for c in confirmed if c not in all_nan_cols]
    X_train = X_train[usable_cols]

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=usable_cols, index=X_train.index)
    print(f"  [seed {seed}] Ranking {len(usable_cols)} confirmed {label} features, "
          f"{len(X_train_imp)} outer-training compounds")

    skf = StratifiedKFold(n_splits=STAGE2_CV_FOLDS, shuffle=True, random_state=seed)
    fold_importances = []
    for fold_i, (fit_idx, hold_idx) in enumerate(skf.split(X_train_imp, y_train_enc)):
        X_fit, X_hold = X_train_imp.iloc[fit_idx], X_train_imp.iloc[hold_idx]
        y_fit, y_hold = y_train_enc[fit_idx], y_train_enc[hold_idx]
        pool_model = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
        pool_model.fit(X_fit, y_fit)
        print(f"  [seed {seed}] fold {fold_i + 1}/{STAGE2_CV_FOLDS}: model fit, scoring "
              f"{len(hold_idx)} held-out compounds against {len(usable_cols)} confirmed "
              f"features now...")
        # Same warning as select_top100_conditional.py: pass the FULL held-out fold --
        # `features=` just says which columns to report on, not which ones to subset X to.
        cpi_result = conditional_permutation_importance(
            pool_model, X_hold, y_hold, scoring=neg_log_loss_scorer, n_repeats=n_repeats,
            corr_threshold=0.2, random_state=seed,
            also_compute_unconditional=False, n_jobs=-1, verbose=0,
        ).set_index("feature").reindex(usable_cols)
        fold_importances.append(cpi_result["importance_mean"])
        print(f"  [seed {seed}] fold {fold_i + 1}/{STAGE2_CV_FOLDS}: done")

    importances_by_fold = pd.concat(fold_importances, axis=1)
    return importances_by_fold.mean(axis=1)


def rank_confirmed_by_permutation_importance(df, confirmed, label="confirmed", seeds=DEFAULT_SEEDS,
                                             validation_split_csv=None):
    """Shared importance computation behind select_by_permutation (ranks the full
    confirmed pool) and select_by_hybrid (uses these same per-feature stats to pick a
    representative within each correlation cluster instead) -- also the computation
    permutation_importance_check.py runs and saves, as a pre-step, so both of those can
    load it back via `precomputed_ranking=`/`--ranking-csv` instead of re-running this.
    Runs the FULL permutation-importance CV once per seed in `seeds` (default five: 42-46 --
    a single seed's importance ranking can wobble from one unlucky fold assignment or RF
    initialization, so this reports the MEAN RANK across seeds as the primary criterion,
    not the mean raw importance value, since rank is what's comparable across seeds even
    when the underlying importance scale shifts a bit). This is the slow part of both select_by_hybrid and
    select_by_permutation -- see permutation_importance_check.py to run it once and reuse
    the result instead of paying this cost on every --method hybrid/permutation run.

    Returns a pandas DataFrame indexed by feature name (union of every seed's usable
    columns; NOT sorted) with columns:
      mean_rank        -- average of this feature's per-seed rank (1 = most important
                           that seed), averaged only over the seeds where it was usable;
                           lower is better. This is what select_by_permutation sorts by
                           and what select_by_hybrid picks each cluster's representative
                           by.
      mean_importance   -- average of this feature's per-seed importance_mean, same
                           seed-subset caveat as mean_rank; informational, secondary to
                           mean_rank.
      n_seeds           -- how many of `seeds` this feature had a usable score in (out of
                           len(seeds)); less than len(seeds) means it was 100% missing for
                           this class subset in at least one seed's train split -- rare,
                           but flagged here rather than silently averaging over fewer
                           seeds than the others got."""
    seeds = tuple(seeds)
    per_seed_importance = {}
    for seed in seeds:
        print(f"\nConditional permutation importance (seed {seed}/{len(seeds)}): scoring "
              f"confirmed {label} features x {PERMUTATION_REPEATS} repeats across "
              f"{STAGE2_CV_FOLDS} stratified folds (no stage-1 prune -- ranking every "
              f"Boruta-confirmed column directly)...")
        per_seed_importance[seed] = _rank_confirmed_by_permutation_importance_single_seed(
            df, confirmed, label, seed, validation_split_csv)

    importance_df = pd.DataFrame(per_seed_importance)  # columns = seeds, index = feature
    return _aggregate_seed_importances(importance_df)


def _aggregate_seed_importances(importance_df):
    """The aggregation half of rank_confirmed_by_permutation_importance, split out so
    check_seed_convergence.py can re-run just this (cheap) step over different subsets of
    an already-computed per-seed importance_df (columns = seeds, index = feature, values =
    that seed's importance_mean) without re-paying the CV cost per subset -- see that
    script for why. Ranks each seed column independently (1 = most important that seed),
    then averages rank (not raw importance -- not comparable seed to seed) across columns,
    skipping NaN (feature unusable that seed) rather than giving it an artificial rank."""
    rank_df = importance_df.rank(axis=0, ascending=False, method="average")
    stats = pd.DataFrame({
        "mean_rank": rank_df.mean(axis=1, skipna=True),
        "mean_importance": importance_df.mean(axis=1, skipna=True),
        "n_seeds": importance_df.notna().sum(axis=1),
    })
    n_seeds = importance_df.shape[1]
    incomplete = stats[stats["n_seeds"] < n_seeds]
    if len(incomplete) > 0:
        print(f"\n[note] {len(incomplete)} feature(s) were usable in fewer than all "
              f"{n_seeds} seeds (100% missing for this class subset in at least one "
              f"seed's train split) -- their mean_rank/mean_importance average over "
              f"however many seeds they WERE usable in, e.g. {incomplete.index[:5].tolist()}.")
    return stats


def save_permutation_ranking(stats, path):
    """Saves a rank_confirmed_by_permutation_importance() result to `path`, in the format
    load_permutation_ranking() reads back -- this is what permutation_importance_check.py
    calls to write its pre-step output, the "boruta_check.py of permutation ranking"."""
    stats.rename_axis("feature").reset_index().to_csv(path, index=False)
    print(f"Saved {path} ({len(stats)} ranked feature(s)) -- pass this to "
          f"select_boruta_confirmed_features.py/select_top_raw_features.py's "
          f"--ranking-csv (--method hybrid/permutation) to reuse this ranking instead of "
          f"recomputing it.")


def load_permutation_ranking(path):
    """Loads a save_permutation_ranking() csv back into the same shape
    rank_confirmed_by_permutation_importance() returns (indexed by feature, with
    mean_rank/mean_importance/n_seeds columns) -- for select_by_hybrid()/
    select_by_permutation()'s `precomputed_ranking=` parameter."""
    stats = pd.read_csv(path)
    if "feature" not in stats.columns:
        raise SystemExit(f"{path} has no 'feature' column -- pass "
                          f"permutation_importance_check.py's own output csv.")
    return stats.set_index("feature")


def apply_force_include(result, df, force_include):
    """Appends any --force-include feature not already present in `result` as its own
    extra row, with every method-specific column (cluster stats, importance, whatever this
    particular `result` happens to have) left NaN except a new `forced_include` boolean
    flag. Ranks continue on from whatever's already there, in the order `force_include`
    lists them.

    --force-include defaults to empty across this pipeline: every candidate column (see
    boruta_check.py's META_COLS for what isn't one) lives or dies on its own Boruta verdict and its own rank from whichever selection
    method you run, the same as any elemental-property descriptor. This function still
    exists as a manual override for
    the rare case you want a specific column guaranteed into --output regardless of what
    the statistical selection actually picked -- it bypasses Boruta/clustering/ranking for
    exactly the features you name via --force-include and guarantees they survive to
    --output. Silently no-ops for a feature already present in `result` (so re-running with
    the same --force-include doesn't duplicate it), and raises if a requested feature isn't
    even a column in --input (almost certainly a typo, since this is meant for guaranteed
    inclusion, not a best-effort request)."""
    result = result.copy()
    if "forced_include" not in result.columns:
        result["forced_include"] = False

    already = set(result["feature"]) if len(result) else set()
    next_rank = int(result["rank"].max()) + 1 if len(result) else 1
    new_rows = []
    for feat in force_include:
        if feat in already:
            continue
        if feat not in df.columns:
            raise SystemExit(
                f"--force-include feature {feat!r} is not a column in --input -- check "
                f"the spelling, or that this is the same --input the rest of this run used.")
        row = {col: np.nan for col in result.columns}
        row["feature"] = feat
        row["rank"] = next_rank
        row["forced_include"] = True
        if "other_cluster_members" in row:
            row["other_cluster_members"] = ""
        new_rows.append(row)
        already.add(feat)
        next_rank += 1

    if new_rows:
        print(f"\n[force-include] Adding {len(new_rows)} feature(s) not picked by the "
              f"selection method itself: {[r['feature'] for r in new_rows]}")
        result = pd.concat([result, pd.DataFrame(new_rows)], ignore_index=True)
    return result


def select_by_permutation(df, confirmed, label="confirmed", seeds=DEFAULT_SEEDS, precomputed_ranking=None,
                          validation_split_csv=None):
    """Ranks the confirmed features by mean_rank of conditional permutation importance,
    averaged across `seeds` -- see `rank_confirmed_by_permutation_importance` for the
    actual computation, shared with select_by_hybrid. This wrapper just sorts the full
    pool by mean_rank (ascending -- lower mean_rank is more important) into a ranked
    DataFrame.

    `precomputed_ranking`: pass a rank_confirmed_by_permutation_importance()-shaped
    DataFrame (e.g. from load_permutation_ranking(), the output of
    permutation_importance_check.py -- see that script) to skip recomputing the ranking
    here entirely and just sort/reuse it. Left as None (the default), this computes the
    ranking itself."""
    if precomputed_ranking is not None:
        stats = precomputed_ranking.reindex(confirmed).dropna(how="all")
        missing = [f for f in confirmed if f not in precomputed_ranking.index]
        if missing:
            print(f"[note] --ranking-csv has no row for {len(missing)} of this run's "
                  f"{len(confirmed)} confirmed feature(s) (e.g. {missing[:5]}) -- probably "
                  f"from a different --boruta-csv/--input than this ranking was computed "
                  f"against. Those feature(s) are left out of the ranked output below.")
    else:
        stats = rank_confirmed_by_permutation_importance(df, confirmed, label, seeds, validation_split_csv)
    ranked = stats.sort_values("mean_rank", ascending=True)
    return pd.DataFrame({
        "rank": range(1, len(ranked) + 1), "feature": ranked.index,
        "mean_permutation_rank": ranked["mean_rank"].values,
        "mean_permutation_importance": ranked["mean_importance"].values,
        "n_seeds_used": ranked["n_seeds"].values,
    })
