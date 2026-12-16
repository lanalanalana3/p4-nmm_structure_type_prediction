"""
conditional_permutation_importance.py

A practical implementation of conditional permutation importance, following
the idea in:

    Strobl, C., Boulesteix, A.-L., Kneib, T., Augustin, T., & Zeileis, A.
    (2008). "Conditional Variable Importance for Random Forests."
    BMC Bioinformatics, 9, 307.

WHAT PROBLEM THIS SOLVES
-------------------------
Standard permutation importance shuffles a feature's values completely at
random across all samples. When that feature is correlated with others
(true here for essentially the whole descriptor set -- lots of columns are
just arithmetic rewrites of the same underlying elemental property), a
fully random shuffle manufactures combinations of values that never occur
together in real compounds. That pushes the model into extrapolation and
gives a noisy, sometimes near-meaningless importance estimate -- almost
certainly a big part of why permutation importance ranks barely correlate
with SHAP/Gini in these results (Spearman rho ~ -0.08).

Conditional permutation importance fixes this by NOT shuffling completely
at random. For a given feature X_j:
  1. Find the other features most strongly correlated with X_j.
  2. Partition the samples into groups within which those correlated
     partners are roughly constant (Strobl et al. do this using the
     recursive-partitioning structure of a conditional inference tree,
     via R's `party`/`cforest`).
  3. Shuffle X_j's values *within* each group only.

This keeps X_j's relationship with its correlated partners intact, so the
only thing actually being destroyed is X_j's own direct, independent
relationship with the outcome -- it stops crediting (or penalising) a
feature for information it merely shares with correlated siblings.

IMPORTANT HONESTY NOTE
-----------------------
The original algorithm is built around conditional inference forests
(`party::cforest` in R), which is NOT what RandomForestClassifier /
RandomForestRegressor / XGBoost / TabPFN are. There is no drop-in
"conditional permutation importance" for standard CART-style sklearn
estimators. This module is a well-established PRACTICAL APPROXIMATION of
the same idea (define the conditioning partition with a shallow decision
tree fit on the correlated partners, instead of pulling it out of a
conditional-inference-tree's own split structure), used here because it
plugs directly into the existing sklearn / XGBoost / TabPFN pipeline
without needing R at all. It captures the essential mechanism (permute
within, not across, the joint distribution of correlated features) but is
not a byte-for-byte reproduction of Strobl et al.'s original algorithm: it is
a practical adaptation of conditional permutation importance (Strobl et al.
2008), using a decision-tree-defined conditioning partition in place of
the conditional-inference-forest structure the original method relies on.

If you want the literal original algorithm instead, it's implemented in R:
    - https://github.com/andrealtmann/PIMP  (Altmann's own group's related work)
    - CRAN `party` (cforest(..., controls = cforest_control(...)))
    - CRAN `permimp` (actively maintained, faster reimplementation)

USAGE
-----
    from conditional_permutation_importance import conditional_permutation_importance

    result = conditional_permutation_importance(
        estimator=fitted_rf,          # any fitted sklearn-compatible estimator
        X=X_valid,                    # pandas DataFrame, held-out fold
        y=y_valid,
        n_repeats=5,                  # match the existing permutation_importance calls
        corr_threshold=0.2,           # Strobl et al.'s own recommended cutoff
        random_state=42,
    )
    print(result.sort_values("importance_mean", ascending=False).head(20))

`result` is a pandas DataFrame with one row per feature in X, giving both
the conditional importance and (for direct comparison) sklearn's standard
unconditional permutation importance side by side, plus how many
correlated partners each feature was conditioned on.

Dependencies: numpy, pandas, scikit-learn only (no R needed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.metrics import check_scoring


PROBABILITY_FLOOR = 0.01


def neg_log_loss_scorer(estimator, X, y):
    """Negative log-loss of the predicted probability of each compound's true class (higher =
    better), with that probability floored at PROBABILITY_FLOOR. The score the pipeline's
    permutation rankings use: unlike accuracy or macro-F1 it moves whenever a shuffle lowers a
    compound's probability for its true class, not only when the predicted class flips, so
    small importances are resolved rather than tied at zero. The floor caps any one compound's
    loss at -log(0.01) = 4.6: without it, a compound no tree votes for (probability 0, loss
    ~35 after sklearn's clipping) swings a feature's importance by far more than any real
    effect whenever a shuffle moves a single tree's vote for it."""
    proba = estimator.predict_proba(X)
    classes, y = estimator.classes_, np.asarray(y)
    col = np.minimum(np.searchsorted(classes, y), len(classes) - 1)
    p_true = np.where(classes[col] == y, proba[np.arange(len(y)), col], 0.0)
    return np.mean(np.log(np.maximum(p_true, PROBABILITY_FLOOR)))


def _get_scorer(estimator, scoring):
    """Resolve `scoring` the same way sklearn's own permutation_importance does."""
    return check_scoring(estimator, scoring=scoring)


def _correlated_partners(corr_matrix, feature, threshold, max_vars):
    row = corr_matrix[feature].drop(index=feature).abs()
    row = row[row >= threshold].sort_values(ascending=False)
    return list(row.index[:max_vars])


def _conditioning_groups(X, feature, partners, n_bins, min_leaf_size, random_state):
    """
    Partition samples into groups within which `partners` are roughly
    constant, using a shallow regression tree predicting `feature` from
    `partners`. Returns an array of group ids (small/degenerate leaves are
    pooled into a single fallback group rather than left unpermuted, so
    every sample still gets shuffled).
    """
    Z = X[partners].to_numpy()
    target = X[feature].to_numpy()

    tree = DecisionTreeRegressor(
        max_leaf_nodes=max(2, n_bins),
        min_samples_leaf=max(2, min_leaf_size),
        random_state=random_state,
    )
    tree.fit(Z, target)
    leaf_ids = tree.apply(Z)

    # Pool any leaf smaller than min_leaf_size into one fallback group so
    # every sample still participates in the within-group shuffle.
    counts = pd.Series(leaf_ids).value_counts()
    small_leaves = set(counts[counts < min_leaf_size].index)
    if small_leaves:
        leaf_ids = np.where(np.isin(leaf_ids, list(small_leaves)), -1, leaf_ids)

    return leaf_ids


def _conditional_shuffle(X, feature, group_ids, rng):
    """Shuffle X[feature] within each group defined by group_ids, in place on a copy."""
    values = X[feature].to_numpy().copy()
    for gid in np.unique(group_ids):
        idx = np.flatnonzero(group_ids == gid)
        if len(idx) > 1:
            shuffled = values[idx].copy()
            rng.shuffle(shuffled)
            values[idx] = shuffled
    out = X.copy()
    out[feature] = values
    return out


def _score_one_feature(estimator, X, y, feature, scorer, baseline_score, corr_matrix,
                        corr_threshold, max_conditioning_vars, n_bins, min_leaf_size,
                        n_repeats, seed):
    """
    Compute one feature's conditional-importance row. Pulled out as its own
    top-level function (rather than inlined in a loop) so it can be handed
    to joblib.Parallel(delayed(...)) -- each call is fully self-contained
    (gets its own `seed`, derived upstream via np.random.SeedSequence so
    features get independent, reproducible shuffle streams instead of all
    racing over one shared mutable RandomState) and does its own permute
    + score work, which is the actual expensive part.
    """
    rng = check_random_state(seed)
    partners = _correlated_partners(corr_matrix, feature, corr_threshold, max_conditioning_vars)

    repeat_scores = np.empty(n_repeats)
    if not partners:
        # No correlated partners above threshold -> conditional and
        # unconditional permutation coincide (this matches the
        # original method's own behaviour).
        for r in range(n_repeats):
            permuted = X.copy()
            shuffled_col = X[feature].to_numpy().copy()
            rng.shuffle(shuffled_col)
            permuted[feature] = shuffled_col
            repeat_scores[r] = scorer(estimator, permuted, y)
    else:
        group_ids = _conditioning_groups(X, feature, partners, n_bins, min_leaf_size, seed)
        for r in range(n_repeats):
            permuted = _conditional_shuffle(X, feature, group_ids, rng)
            repeat_scores[r] = scorer(estimator, permuted, y)

    importances = baseline_score - repeat_scores
    return {
        "feature": feature,
        "importance_mean": importances.mean(),
        "importance_std": importances.std(),
        "n_conditioning_vars": len(partners),
        "conditioning_vars": ", ".join(partners) if partners else "",
        "repeat_importances": importances,
    }


def conditional_permutation_importance(
    estimator,
    X: pd.DataFrame,
    y,
    scoring=None,
    n_repeats: int = 5,
    corr_threshold: float = 0.2,
    max_conditioning_vars: int = 5,
    n_bins: int = 5,
    min_leaf_size: int = 5,
    random_state=None,
    also_compute_unconditional: bool = True,
    features: list | None = None,
    n_jobs: int | None = None,
    verbose: int = 0,
    return_repeats: bool = False,
) -> pd.DataFrame:
    """
    Conditional permutation importance for a fitted estimator, evaluated on
    a held-out (X, y) -- same usage pattern as
    sklearn.inspection.permutation_importance, so it drops into an existing
    cross-validated permutation-importance loop with minimal changes.

    IMPORTANT: `X` must always contain every column the estimator was fit
    on, even if you only want importance for some of them -- prediction
    needs the full feature set regardless. Use `features` (below) to
    restrict which columns get scored/reported; do NOT subset X's columns
    yourself before calling this, or estimator.predict will fail with a
    "feature names should match those that were passed during fit" error.

    Parameters
    ----------
    estimator : fitted sklearn-compatible estimator (RandomForest, XGBoost
        via its sklearn wrapper, etc. -- anything with .predict/.score and
        that check_scoring can wrap)
    X : pd.DataFrame
        Held-out feature matrix (e.g. one CV validation fold). Must be a
        DataFrame (not a bare array) so columns can be named/indexed.
    y : array-like
        Held-out targets matching X.
    scoring : str or callable, optional
        Same meaning as in sklearn.inspection.permutation_importance.
        Defaults to the estimator's own .score().
    n_repeats : int
        Number of repeated shuffles per feature (mirrors the existing
        PERMUTATION_REPEATS convention).
    corr_threshold : float
        |Pearson correlation| above which another feature is treated as a
        "correlated partner" to condition on. 0.2 is Strobl et al.'s own
        recommended default.
    max_conditioning_vars : int
        Cap on how many correlated partners to condition on per feature --
        needed for tractability (too many conditioning variables shatters
        the partition into cells with almost no samples each).
    n_bins : int
        Max leaf nodes in the shallow tree used to build the conditioning
        partition. Larger = finer conditioning, but smaller groups to
        shuffle within.
    min_leaf_size : int
        Minimum samples required in a partition cell before it's shuffled
        on its own; smaller cells get pooled into one fallback group.
    random_state : int or np.random.RandomState, optional
    also_compute_unconditional : bool
        If True, also computes sklearn's standard (unconditional)
        permutation importance for the same features, for direct
        side-by-side comparison in the output.
    features : list of str, optional
        Which columns of X to compute/report importance for. X itself must
        still contain ALL of the estimator's fit-time columns (needed for
        valid predictions) -- this only restricts which ones are shuffled
        and reported, so you can e.g. test a 30-feature shortlist out of a
        200-column model without paying to permute all 200. Defaults to
        every column in X.
    n_jobs : int, optional
        Features are scored independently, so this parallelizes across them
        with joblib -- same meaning as sklearn's own n_jobs (e.g. -1 = all
        cores). Defaults to None (sequential);
        pass -1 to match the n_jobs=-1 you're already using elsewhere in
        the pipeline's permutation_importance calls. Each feature still
        gets its own independent, reproducible shuffle stream regardless of
        n_jobs (derived from `random_state` via np.random.SeedSequence), so
        results don't depend on how many workers you use.
    return_repeats : bool
        If True, also return each feature's importance from every individual
        shuffle (column repeat_importances, an array of length n_repeats; the
        first k entries are exactly what a run with n_repeats=k would give).
    verbose : int
        Forwarded to joblib.Parallel -- 0 (default) is silent; 10 prints a
        line as each feature finishes (e.g. "[Parallel(n_jobs=8)]: Done  42
        out of 200 | elapsed:  1.2min remaining:  4.4min"), which is the
        easiest way to see live progress when scoring the full ~200-column
        pool instead of a small shortlist.

    Returns
    -------
    pd.DataFrame with columns:
        feature, importance_mean, importance_std,
        n_conditioning_vars, conditioning_vars,
        [unconditional_importance_mean, unconditional_importance_std]
    """
    scorer = _get_scorer(estimator, scoring)
    baseline_score = scorer(estimator, X, y)

    target_features = list(features) if features is not None else list(X.columns)
    missing = [f for f in target_features if f not in X.columns]
    if missing:
        raise ValueError(
            f"`features` contains columns not present in X: {missing[:5]}"
            f"{'...' if len(missing) > 5 else ''}. X must still contain every "
            f"column the estimator was fit on -- `features` only restricts "
            f"which ones get scored/reported, it doesn't let you drop columns "
            f"from X itself."
        )

    # correlation matrix is computed over ALL of X (not just target_features),
    # so a target feature can still be conditioned on a correlated partner
    # that isn't itself one of the features being reported on.
    corr_matrix = X.corr(numeric_only=True).fillna(0.0)

    # one independent, reproducible seed per feature (rather than every
    # feature/worker sharing -- and racing over -- a single mutable
    # RandomState), so results don't depend on n_jobs or task ordering.
    child_seeds = np.random.SeedSequence(random_state).spawn(len(target_features))
    feature_seeds = [s.generate_state(1)[0] for s in child_seeds]

    rows = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_score_one_feature)(
            estimator, X, y, feature, scorer, baseline_score, corr_matrix,
            corr_threshold, max_conditioning_vars, n_bins, min_leaf_size,
            n_repeats, seed,
        )
        for feature, seed in zip(target_features, feature_seeds)
    )

    result = pd.DataFrame(rows)
    if not return_repeats:
        result = result.drop(columns="repeat_importances")

    if also_compute_unconditional:
        from sklearn.inspection import permutation_importance
        uncond = permutation_importance(
            estimator, X, y, scoring=scoring, n_repeats=n_repeats,
            random_state=random_state, n_jobs=n_jobs,
        )
        uncond_df = pd.DataFrame({
            "feature": X.columns,
            "unconditional_importance_mean": uncond.importances_mean,
            "unconditional_importance_std": uncond.importances_std,
        })
        result = result.merge(uncond_df, on="feature", how="left")

    return result.sort_values("importance_mean", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Demo on synthetic data, so you can sanity-check the implementation runs
# correctly before wiring in the ternary_plus_ml_matrix / RF pipeline.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    rng = np.random.RandomState(0)
    n = 2000

    # one genuinely, uniquely informative feature
    x_true = rng.normal(size=n)
    # a noise feature, uncorrelated with anything
    x_noise = rng.normal(size=n)
    # a cluster of 4 near-duplicate "arithmetic variants" of the SAME
    # informative signal (like the AB_ratio / AB_diff / AB_avg families) --
    # each one individually carries the real signal, but they're ~95%
    # redundant with each other
    cluster_base = rng.normal(size=n)
    x_dup1 = cluster_base + rng.normal(scale=0.1, size=n)
    x_dup2 = cluster_base + rng.normal(scale=0.1, size=n)
    x_dup3 = cluster_base + rng.normal(scale=0.1, size=n)
    x_dup4 = cluster_base + rng.normal(scale=0.1, size=n)

    X = pd.DataFrame({
        "true_signal": x_true,
        "noise": x_noise,
        "cluster_dup1": x_dup1,
        "cluster_dup2": x_dup2,
        "cluster_dup3": x_dup3,
        "cluster_dup4": x_dup4,
    })
    logit = 1.5 * x_true + 1.2 * cluster_base
    y = (logit + rng.normal(scale=0.5, size=n) > 0).astype(int)

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=0)

    clf = RandomForestClassifier(n_estimators=300, random_state=0)
    clf.fit(X_train, y_train)

    result = conditional_permutation_importance(
        clf, X_valid, y_valid, scoring="accuracy", n_repeats=20,
        corr_threshold=0.2, random_state=0,
    )

    pd.set_option("display.width", 120)
    print("\nSynthetic demo: 'true_signal' and the cluster_dup1-4 features are all genuinely")
    print("informative; 'noise' is not. The cluster members are ~95% redundant with each other.\n")
    print(result.to_string(index=False))
    print("\nWatch how 'noise' scores near zero on both measures (correctly), while the")
    print("cluster_dup* features' unconditional vs. conditional importance can diverge --")
    print("that divergence is the whole point of the conditional version.")
