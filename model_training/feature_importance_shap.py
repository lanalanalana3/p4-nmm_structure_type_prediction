"""
SHAP values and permutation importance for RandomForest and XGBoost, using the splits and
feature lists already saved by split_sweep.py. Nothing is reselected: each model is trained
exactly as classifier_training_and_evaluation.py trains it (same data filtering, held-out
split, median imputation, class-balanced weights and model settings -- imported from that
script), then explained on that seed's held-out compounds.

One process handles one seed and one model, for each requested selection method:
    python3 feature_importance_shap.py --seed 42 --model RandomForest
Results go to <out-dir>/: one CSV per (seed, model) with per-feature importances, and one
.npz per (seed, model, method) holding the raw SHAP values for later beeswarm plots.
When every process has finished, combine the CSVs into one file:
    python3 feature_importance_shap.py --combine

Default feature counts are each method's optimum from the 9-class sweep (one-standard-error
rule on chemical-system-grouped cross-validation). Override with e.g.
    --n RandomForest:dendrogram=30 XGBoost:hybrid=10

TabPFN (--model TabPFN): permutation importance only by default, computed in batches (all
shuffled copies of one feature predicted in a single TabPFN call), since TabPFN predictions are
slow. TabPFN has no tree structure, so exact SHAP isn't possible; --tabpfn-shap-samples N adds
APPROXIMATE SHAP (shap's PermutationExplainer) for N randomly chosen held-out compounds --
noisy and slow, and not in the same units/method as the tree models' exact TreeSHAP.

Units:
  permutation importance -- mean drop in held-out accuracy when the feature is shuffled
    (20 shuffles), comparable across models.
  SHAP -- RandomForest: contribution to the predicted class PROBABILITY; XGBoost: contribution
    to the class LOG-ODDS (XGBoost's raw output). Rankings are comparable across models;
    absolute SHAP sizes are not (different units).
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_N = {
    ("RandomForest", "dendrogram"): 30, ("RandomForest", "hybrid"): 15, ("RandomForest", "permutation"): 45,
    ("XGBoost", "dendrogram"): 30, ("XGBoost", "hybrid"): 10, ("XGBoost", "permutation"): 45,
}
METHOD_TAGS = {"dendrogram": "dendro", "hybrid": "hybrid", "permutation": "permrank",
               "gini_permutation": "giniperm"}
RANKED_LIST_METHODS = {"permutation", "gini_permutation"}


def feature_list_path(seed_dir, space, method, n):
    mtag = METHOD_TAGS[method]
    if method in RANKED_LIST_METHODS:
        return seed_dir / f"top_features_{space}_{mtag}.csv"
    return seed_dir / f"top_features_{space}_{mtag}_{n}.csv"


def shap_as_array(sv, n_samples, n_features, n_classes):
    """shap returns a list of per-class arrays (older versions) or one (samples, features,
    classes) array (newer versions); normalise to the latter."""
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.shape == (n_samples, n_features, n_classes):
        return sv
    if sv.shape == (n_samples, n_classes, n_features):
        return np.transpose(sv, (0, 2, 1))
    raise SystemExit(f"Unexpected SHAP array shape {sv.shape}")


def batched_permutation_importance(model, X, y, n_repeats, seed, label=""):
    """Same estimate as sklearn's permutation_importance (drop in accuracy when one feature is
    shuffled, averaged over n_repeats shuffles), but all shuffled copies of a feature go to the
    model in ONE predict call -- much faster for TabPFN, whose per-call overhead is large."""
    rng = np.random.default_rng(seed)
    Xv = X.to_numpy()
    base = (model.predict(X) == y).mean()
    n = len(Xv)
    means, sds = [], []
    for j in range(Xv.shape[1]):
        stacked = np.tile(Xv, (n_repeats, 1))
        for r in range(n_repeats):
            stacked[r * n:(r + 1) * n, j] = rng.permutation(Xv[:, j])
        pred = model.predict(pd.DataFrame(stacked, columns=X.columns))
        accs = (pred.reshape(n_repeats, n) == y[None, :]).mean(axis=1)
        drops = base - accs
        means.append(drops.mean()); sds.append(drops.std())
        print(f"  {label} permutation importance: feature {j + 1}/{Xv.shape[1]} done "
              f"({100 * (j + 1) / Xv.shape[1]:.0f}%)", flush=True)
    return np.array(means), np.array(sds)


def combine(out_dir):
    files = sorted(glob.glob(str(Path(out_dir) / "importance_seed*_*.csv")))
    if not files:
        raise SystemExit(f"No importance_seed*_*.csv files in {out_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = Path(out_dir) / "feature_importance_all.csv"
    df.to_csv(out, index=False)
    print(f"Combined {len(files)} files ({len(df)} rows) into {out}")
    print(df.groupby(["model", "method"]).seed.nunique().rename("seeds").to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=os.environ.get("REPO"), help="Pipeline root (default: $REPO)")
    p.add_argument("--input", default="ternary_plus_ml_matrix_raw_only.csv", help="Matrix the sweep used for this feature space")
    p.add_argument("--sweep-dir", default="split_sweep")
    p.add_argument("--space", default="raw", choices=["raw", "engineered"])
    p.add_argument("--seed", type=int)
    p.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"])
    p.add_argument("--methods", nargs="+", default=["dendrogram", "hybrid", "permutation"])
    p.add_argument("--n", nargs="*", default=[], help="Overrides, e.g. RandomForest:dendrogram=30")
    p.add_argument("--counts", type=int, nargs="+", default=None,
                   help="Run every method at each of these feature counts instead of its single optimum, "
                        "e.g. --counts 5 10 15 20 25 30 35 40 45 50 60 70 80 95")
    p.add_argument("--min-class-size", type=int, default=None, help="Default: the classifier's own default (30)")
    p.add_argument("--perm-repeats", type=int, default=None, help="Shuffles per feature (default 20; 10 for TabPFN)")
    p.add_argument("--skip-permutation", action="store_true",
                   help="Skip permutation importance (e.g. a TabPFN SHAP-only run; it's the slow part)")
    p.add_argument("--tabpfn-shap-samples", type=int, default=0,
                   help="TabPFN only: approximate SHAP for this many held-out compounds (default 0 = off)")
    p.add_argument("--tabpfn-shap-background", type=int, default=30,
                   help="TabPFN only: training compounds used as the SHAP reference set (default 30)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out-dir", default="feature_importance")
    p.add_argument("--combine", action="store_true", help="Merge all per-seed CSVs in --out-dir and exit")
    args = p.parse_args()

    if args.combine:
        combine(args.out_dir)
        return
    if args.seed is None or args.model is None:
        p.error("--seed and --model are required (unless --combine)")
    if not args.repo:
        p.error("set --repo or export REPO")

    sys.path.insert(0, str(Path(args.repo) / "model_training"))
    import classifier_training_and_evaluation as cte
    import shap
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.preprocessing import LabelEncoder

    n_map = dict(DEFAULT_N)
    for item in args.n:
        key, val = item.split("=")
        m, meth = key.split(":")
        n_map[(m, meth)] = int(val)

    if args.model == "TabPFN":
        try:
            import torch
            torch.set_num_threads(args.threads)
        except ImportError:
            pass

    seed_dir = Path(args.sweep_dir) / f"seed{args.seed}"
    split_csv = seed_dir / "split.csv"
    if not split_csv.exists():
        raise SystemExit(f"{split_csv} not found -- check --sweep-dir and --seed")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, df = cte.load_and_filter(args.input, args.min_class_size or cte.MIN_CLASS_SIZE)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = list(le.classes_)
    is_val = cte.validation_mask(df, y_enc, str(split_csv))
    X_train, X_test = X.loc[~is_val], X.loc[is_val]
    y_train, y_test = y_enc[~is_val], y_enc[is_val]

    jobs = []
    for method in args.methods:
        if args.counts:
            jobs += [(method, n) for n in args.counts]
        else:
            n = n_map.get((args.model, method))
            if n is None:
                raise SystemExit(f"No feature count for {args.model}/{method}; pass --n {args.model}:{method}=N")
            jobs.append((method, n))

    out = out_dir / f"importance_seed{args.seed}_{args.model}_{args.space}.csv"
    rows = []
    if out.exists():                      # resume: keep finished configurations, skip them below
        prev = pd.read_csv(out)
        if "n_requested" in prev.columns:
            rows = prev.to_dict("records")
            done = set(zip(prev.method, prev.n_requested))
            skipped = [j for j in jobs if j in done]
            jobs = [j for j in jobs if j not in done]
            if skipped:
                print(f"Resuming: {len(skipped)} configuration(s) already in {out}, {len(jobs)} to go", flush=True)
    for method, n in jobs:
        flist = feature_list_path(seed_dir, args.space, method, n)
        if not flist.exists():
            raise SystemExit(f"{flist} not found")
        feats = cte.read_feature_list(str(flist), n)
        missing = [f for f in feats if f not in X.columns]
        if missing:
            raise SystemExit(f"{flist}: features not in {args.input}: {missing[:5]}")
        t0 = time.time()

        imputer = SimpleImputer(strategy="median")
        Xtr = pd.DataFrame(imputer.fit_transform(X_train[feats]), columns=feats, index=X_train.index)
        Xte = pd.DataFrame(imputer.transform(X_test[feats]), columns=feats, index=X_test.index)

        is_tabpfn = args.model == "TabPFN"
        models = cte.get_models(random_state=cte.RANDOM_STATE, tabpfn=is_tabpfn)
        if args.model not in models:
            raise SystemExit("TabPFN could not be loaded -- see the warning above")
        model = models[args.model]
        if not is_tabpfn:
            model.set_params(n_jobs=args.threads)
        cte.fit_model(args.model, model, Xtr, y_train)
        acc = float((model.predict(Xte) == y_test).mean())

        repeats = args.perm_repeats or (10 if is_tabpfn else 20)
        if args.skip_permutation:
            pi_mean, pi_sd, repeats = np.full(len(feats), np.nan), np.full(len(feats), np.nan), 0
        elif is_tabpfn:
            print(f"seed {args.seed} {args.model} {args.space} {method} n={len(feats)}: model fitted "
                  f"(held-out acc {acc:.3f}), starting permutation importance", flush=True)
            pi_mean, pi_sd = batched_permutation_importance(model, Xte, y_test, repeats, args.seed,
                                                            label=f"seed {args.seed}")
        else:
            pi = permutation_importance(model, Xte, y_test, n_repeats=repeats, scoring="accuracy",
                                        random_state=args.seed, n_jobs=1)
            pi_mean, pi_sd = pi.importances_mean, pi.importances_std

        sv, shap_rows = None, None
        if not is_tabpfn:
            explainer = shap.TreeExplainer(model)
            sv = shap_as_array(explainer.shap_values(Xte, check_additivity=False), len(Xte), len(feats), len(classes))
            shap_rows = np.arange(len(Xte))
        elif args.tabpfn_shap_samples > 0:
            rng = np.random.default_rng(args.seed)
            shap_rows = np.sort(rng.choice(len(Xte), size=min(args.tabpfn_shap_samples, len(Xte)), replace=False))
            bg = Xtr.sample(min(args.tabpfn_shap_background, len(Xtr)), random_state=args.seed)
            f = lambda A: model.predict_proba(pd.DataFrame(A, columns=feats))
            explainer = shap.PermutationExplainer(f, shap.maskers.Independent(bg.to_numpy(), max_samples=len(bg)))
            print(f"seed {args.seed}: approximate SHAP for {len(shap_rows)} compounds "
                  f"(reference set {len(bg)}), this can take a while", flush=True)
            sv = shap_as_array(explainer(Xte.iloc[shap_rows].to_numpy(), silent=True).values,
                               len(shap_rows), len(feats), len(classes))
        if sv is not None:
            np.savez_compressed(out_dir / f"shap_seed{args.seed}_{args.model}_{args.space}_{method}{n}.npz",
                                shap_values=sv, X=Xte.iloc[shap_rows].to_numpy(), y=y_test[shap_rows],
                                features=np.array(feats), classes=np.array(classes),
                                filenames=df.loc[is_val, "filename"].to_numpy()[shap_rows],
                                approximate=np.array(is_tabpfn))
            mean_abs = np.abs(sv).mean(axis=0)                   # (features, classes)
        else:
            mean_abs = np.full((len(feats), len(classes)), np.nan)
        for i, f in enumerate(feats):
            row = {"seed": args.seed, "model": args.model, "space": args.space, "method": method,
                   "n_requested": n, "n_features": len(feats), "heldout_accuracy": acc, "feature": f, "list_rank": i + 1,
                   "perm_importance_mean": pi_mean[i], "perm_importance_sd": pi_sd[i], "perm_repeats": repeats,
                   "mean_abs_shap": mean_abs[i].sum(),
                   "shap_method": ("none" if sv is None else ("approximate_permutation" if is_tabpfn else "exact_tree")),
                   "shap_n_compounds": 0 if sv is None else len(shap_rows)}
            for k, c in enumerate(classes):
                row[f"mean_abs_shap__{c}"] = mean_abs[i, k]
            rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)          # saved after every configuration
        print(f"seed {args.seed} {args.model} {args.space} {method} n={len(feats)}: held-out acc {acc:.3f}, "
              f"{time.time() - t0:.0f} s", flush=True)

    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
