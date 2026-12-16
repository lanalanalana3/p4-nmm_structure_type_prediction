"""
shap_analysis.py -- SHAP explanation of the stage-3 classifier.

Refits the Random Forest (or XGBoost) exactly as classifier_training_and_evaluation.py does
(same --input, feature list, held-out split, class-balanced weights and seed; --check-against
confirms it compound by compound) and explains its predictions with TreeSHAP (Lundberg et al.,
Nat. Mach. Intell. 2020). For every compound and every structure type, a feature's SHAP value
is how much it moves the predicted probability of that type (Random Forest; log-odds for
XGBoost) away from the average prediction; the values of all features add up exactly to the
prediction minus that average.

By default the held-out compounds are explained, so the importances describe predictions on
compounds the model did not see. SHAP values are additive, so they are also summed over groups
of related (and strongly correlated) descriptors: by elemental property, by property category
and by site. That grouped view is the one to interpret, because correlated descriptors share
credit between them and each looks small on its own.

Outputs (in --out-dir):
  shap_feature_importance.csv   per feature: mean |SHAP| overall and per structure type, with
                                the Random Forest's Gini importance alongside for comparison
  shap_grouped_importance.csv   the same summed by property, property category and site
  shap_per_compound.csv         per compound: prediction, the features pushing hardest towards
                                and against it, and each property category's contribution
  shap_values.npz               the full SHAP array (compounds x features x structure types)
  figures: top features, structure type x feature heatmap, property-category shares, one
           beeswarm per structure type, and dependence plots

Examples (use the same data flags as the model-training run being explained):
    python3 shap_analysis.py --input ternary_plus_ml_matrix_dedup.csv \\
        --features-csv top_features_engineered_borutaconfirmed_full.csv \\
        --validation-split-csv split.csv --check-against per_compound_predictions_engineered_borutaconfirmed_full.csv

    # also explain the candidates, and a dependence plot of one feature for every structure type
    python3 shap_analysis.py ... --explain-csv candidates_ml_matrix.csv --dependence covalent_radius_AE_ratio

Needs `pip install shap`.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ood_detection"))
from classifier_training_and_evaluation import (  # noqa: E402
    META_COLS, PROP_ORDER, RANDOM_STATE, TEST_SIZE, fit_model, get_models, read_feature_list, validation_mask)

# Property categories for the grouped importances -- edit to regroup.
PROPERTY_CATEGORIES = {
    "Size": ["atomic_radius", "covalent_radius", "metallic_radius", "single_bond_radius",
             "zunger_radii_sum", "ionic_radius", "crystal_radius", "polarizability"],
    "Electronegativity & ionisation": ["en_pauling", "en_martynov_batsanov", "en_gordy", "en_mulliken",
                                       "en_allred_rochow", "first_ionization_energy"],
    "Valence electrons": ["metallic_valence", "n_valence_electrons", "n_outer_shell_electrons",
                          "l_quantum_number"],
    "Periodic-table position": ["atomic_number", "atomic_weight", "period_number", "group_number",
                                "family_number", "mendeleev_number"],
    "Cohesive & thermal": ["melting_point", "boiling_point", "heat_of_fusion", "heat_of_vaporization",
                           "heat_of_atomization", "specific_heat", "thermal_conductivity",
                           "electrical_conductivity", "density"],
}
CATEGORY_OF = {p: c for c, props in PROPERTY_CATEGORIES.items() for p in props}
SITE_NAMES = {"A": "Site A", "C": "Site C", "E": "Site E",
              "AC": "A-C pair", "AE": "A-E pair", "CE": "C-E pair"}

# figure style: one blue for magnitude, a light-to-dark blue ramp for sequential values
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
BLUE, OTHER_GREY = "#2a78d6", "#b3b2ac"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def describe_feature(col):
    """(property, property category, site) of a descriptor column."""
    for prop in sorted(PROP_ORDER, key=len, reverse=True):
        if col.startswith(prop + "_"):
            suffix = col[len(prop) + 1:]
            m = re.match(r"^([ACE]{1,2})(?:_(?:sum|diff|ratio|avg))?$", suffix)
            site = SITE_NAMES.get(m.group(1), "Whole composition") if m else "Whole composition"
            return prop, CATEGORY_OF.get(prop, "Other"), site
    return col, "Composition", "Whole composition"


def check_against_training_run(path, model_name, filenames, predicted):
    from ood_detection_test import check_against_training_run as check
    check(path, model_name, filenames, predicted)


def shap_array(explainer, X, n_classes):
    """SHAP values as (compounds, features, classes), whichever layout this shap version returns."""
    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:  # binary models give one array
        sv = np.stack([-sv, sv], axis=-1)
    if sv.shape[-1] != n_classes:
        raise SystemExit(f"Unexpected SHAP array shape {sv.shape} for {n_classes} classes.")
    return sv


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


# ----------------------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def fig_top_features(imp, unit, path, n=20):
    import matplotlib.pyplot as plt
    top = imp.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(top) + 1.2), facecolor=SURFACE)
    ax.barh(top["feature"], top["mean_abs_shap"], color=BLUE, height=0.7)
    ax.set_xlabel(f"Mean |SHAP value| ({unit}), averaged over structure types")
    ax.set_title(f"Top {len(top)} features by mean |SHAP|", loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _heatmap(values, rows, cols, title, cbar_label, path, annotate=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(0.62 * len(cols) + 3.2, 0.3 * len(rows) + 1.8), facecolor=SURFACE)
    im = ax.imshow(values, cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    if annotate is not None:
        vmax = np.nanmax(values)
        for i in range(len(rows)):
            for j in range(len(cols)):
                ax.text(j, i, annotate[i][j], ha="center", va="center", fontsize=7,
                        color="#ffffff" if values[i, j] > 0.55 * vmax else INK)
    ax.set_title(title, loc="left", fontsize=10)
    _style(ax)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label, color=INK_2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_beeswarm(sv_k, Xv, missing, features, cls, unit, path, n=15, seed=0):
    """One structure type: each dot a compound, x = SHAP value for this type, colour = the
    feature's value (percentile among the explained compounds; grey = originally missing, so
    the model saw the training median)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    order = np.argsort(-np.abs(sv_k).mean(axis=0))[:n]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(order) + 1.4), facecolor=SURFACE)
    ax.axvline(0, color=GRID, linewidth=1, zorder=0)
    for row, j in enumerate(order[::-1]):
        x = sv_k[:, j]
        y = row + rng.uniform(-0.3, 0.3, len(x))
        pct = pd.Series(Xv[:, j]).rank(pct=True).to_numpy()
        miss = missing[:, j]
        ax.scatter(x[miss], y[miss], s=7, color=OTHER_GREY, linewidths=0, zorder=1)
        sc = ax.scatter(x[~miss], y[~miss], s=7, c=pct[~miss], cmap=cmap, vmin=0, vmax=1,
                        linewidths=0, zorder=2)
    ax.set_yticks(range(len(order)), [features[j] for j in order[::-1]])
    ax.set_xlabel(f"SHAP value for {cls} ({unit})")
    ax.set_title(f"{cls}: features that move the prediction most", loc="left", fontsize=10)
    _style(ax)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value (grey: missing)", color=INK_2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_dependence(panels, unit, title, path):
    """Small multiples; each panel = (panel title, feature values, SHAP values, in-class mask)."""
    import matplotlib.pyplot as plt
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.9 * nrow), facecolor=SURFACE, squeeze=False)
    for ax, (ptitle, x, y, in_cls, xlabel) in zip(axes.flat, panels):
        ax.axhline(0, color=GRID, linewidth=1, zorder=0)
        ax.scatter(x[~in_cls], y[~in_cls], s=9, color=OTHER_GREY, linewidths=0, label="Other structure types")
        ax.scatter(x[in_cls], y[in_cls], s=9, color=BLUE, linewidths=0, label="This structure type")
        ax.set_title(ptitle, loc="left", fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(f"SHAP ({unit})", fontsize=8)
        _style(ax)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, markerscale=2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="The model-training --input matrix")
    p.add_argument("--features-csv", required=True, help="The feature list the model was trained on")
    p.add_argument("--n-features", type=int, default=None)
    p.add_argument("--validation-split-csv", default=None)
    p.add_argument("--min-class-size", type=int, default=30)
    p.add_argument("--seed", type=int, default=RANDOM_STATE)
    p.add_argument("--model", choices=["RandomForest", "XGBoost"], default="RandomForest",
                   help="TreeSHAP needs a tree model; TabPFN isn't supported")
    p.add_argument("--rf-max-depth", type=int, default=None)
    p.add_argument("--rf-min-samples-leaf", type=int, default=1)
    p.add_argument("--xgb-learning-rate", type=float, default=0.1)
    p.add_argument("--xgb-max-depth", type=int, default=6)
    p.add_argument("--check-against", default=None,
                   help="per_compound_predictions_*.csv of the model-training run: stop unless every "
                        "held-out prediction matches it")
    p.add_argument("--explain", choices=["validation", "training", "all"], default="validation",
                   help="Which known compounds to explain (default: the held-out ones)")
    p.add_argument("--explain-csv", default=None,
                   help="Also explain these rows (e.g. candidates) -- a matrix with the same descriptor columns")
    p.add_argument("--compare-csv", default=None,
                   help="Another ranking of the same features to compare with (e.g. rank_confirmed_features.py's "
                        "feature_importance_ranking_*.csv): its importance column is added and the Spearman "
                        "correlation printed")
    p.add_argument("--dependence", default=None,
                   help="Comma-separated feature(s): one dependence figure each, a panel per structure type")
    p.add_argument("--top-n", type=int, default=20, help="Features shown in the ranking figures")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    import shap

    # ---- data, split and model: as in classifier_training_and_evaluation.py
    df = pd.read_csv(args.input)
    counts = df["folder"].value_counts()
    known = counts[counts >= args.min_class_size].index
    known_df = df[df["folder"].isin(known)].reset_index(drop=True)
    X = known_df.drop(columns=[c for c in META_COLS if c in known_df.columns])
    le = LabelEncoder()
    y_enc = le.fit_transform(known_df["folder"].values)
    classes = list(le.classes_)
    if args.validation_split_csv:
        is_val = validation_mask(known_df, y_enc, args.validation_split_csv)
        X_train, X_test = X.loc[~is_val], X.loc[is_val]
        y_train, y_test = y_enc[~is_val], y_enc[is_val]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=TEST_SIZE, stratify=y_enc, random_state=args.seed)
    usable = [c for c in X.columns if not X_train[c].isna().all()]
    features = read_feature_list(args.features_csv, args.n_features)
    missing_cols = [f for f in features if f not in usable]
    if missing_cols:
        raise SystemExit(f"{len(missing_cols)} feature(s) in --features-csv aren't usable descriptor columns of --input (metadata such as n_elements is never a feature) "
                         f"(e.g. {missing_cols[:5]}) -- use the --input the model-training run used.")
    imputer = SimpleImputer(strategy="median").fit(X_train[usable])

    def impute(frame):
        frame = frame.reindex(columns=usable)
        return pd.DataFrame(imputer.transform(frame), columns=usable, index=frame.index)[features]

    Xtr, Xte = impute(X_train), impute(X_test)
    print(f"{len(classes)} structure types, {len(features)} features, {len(Xtr)} training / {len(Xte)} "
          f"held-out compounds. Fitting {args.model}...")
    models = get_models(args.seed, rf_max_depth=args.rf_max_depth, rf_min_samples_leaf=args.rf_min_samples_leaf,
                        xgb_learning_rate=args.xgb_learning_rate, xgb_max_depth=args.xgb_max_depth)
    model = fit_model(args.model, models[args.model], Xtr, y_train)
    pred_te = model.predict_proba(Xte).argmax(axis=1)
    print(f"Held-out accuracy: {(pred_te == y_test).mean():.4f}")
    if args.check_against:
        check_against_training_run(args.check_against, args.model,
                                   known_df.loc[X_test.index, "filename"].values, np.array(classes)[pred_te])

    # ---- rows to explain
    parts = []
    if args.explain in ("validation", "all"):
        parts.append((X_test.index, Xte, y_test, "validation"))
    if args.explain in ("training", "all"):
        parts.append((X_train.index, Xtr, y_train, "training"))
    rows = [pd.DataFrame({"split": split, "filename": known_df.loc[idx, "filename"].values,
                          "formula_sum": known_df.loc[idx, "formula_sum"].values,
                          "true_structure_type": np.array(classes)[yy]}) for idx, _, yy, split in parts]
    Xs = [Xe for _, Xe, _, _ in parts]
    raw = [X_test if s == "validation" else X_train for _, _, _, s in parts]
    if args.explain_csv:
        ext = pd.read_csv(args.explain_csv)
        Xs.append(impute(ext))
        raw.append(ext.reindex(columns=usable))
        ident = {c: ext[c].values for c in ("filename", "formula_sum", "candidate_id") if c in ext.columns}
        rows.append(pd.DataFrame({"split": "explain_csv", **ident, "true_structure_type": np.nan}))
    info = pd.concat(rows, ignore_index=True)
    Xe = pd.concat(Xs, ignore_index=True)
    was_missing = pd.concat(raw, ignore_index=True)[features].isna().to_numpy()
    is_known = (info["split"] != "explain_csv").to_numpy()

    # ---- SHAP
    t0 = time.time()
    explainer = shap.TreeExplainer(model)
    print(f"TreeSHAP on {len(Xe)} compounds x {len(features)} features x {len(classes)} structure types...")
    sv = shap_array(explainer, Xe, len(classes))
    base = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))
    proba = model.predict_proba(Xe)
    unit = "probability" if args.model == "RandomForest" else "log-odds"
    if args.model == "RandomForest":
        err = np.abs(sv.sum(axis=1) + base - proba).max()
        print(f"Done in {time.time() - t0:.0f} s. Additivity check: SHAP values + base value reproduce "
              f"predict_proba to within {err:.1e}.")
        if err > 1e-3:
            print("  [warning] additivity error is larger than expected; check the shap version.")
    else:
        print(f"Done in {time.time() - t0:.0f} s. XGBoost SHAP values are in log-odds (softmax margin) units.")

    tag = args.model + "_" + Path(args.features_csv).stem + ("" if args.explain == "validation" else f"_{args.explain}")
    out = Path(args.out_dir or f"shap_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "shap_values.npz", shap_values=sv, base_values=base, features=np.array(features),
                        classes=np.array(classes), filename=info.get("filename", pd.Series(dtype=str)).astype(str).values,
                        formula_sum=info.get("formula_sum", pd.Series(dtype=str)).astype(str).values,
                        split=info["split"].values, feature_values=Xe.to_numpy())

    # ---- feature-level importance (known compounds only)
    svk = sv[is_known]
    per_class = np.abs(svk).mean(axis=0)  # features x classes
    desc = pd.DataFrame([describe_feature(f) for f in features], columns=["property", "property_category", "site"])
    imp = pd.DataFrame({"feature": features, **desc, "mean_abs_shap": per_class.mean(axis=1)})
    for k, c in enumerate(classes):
        imp[f"mean_abs_shap_{c}"] = per_class[:, k]
    if hasattr(model, "feature_importances_"):
        imp["gini_importance" if args.model == "RandomForest" else "xgb_gain_importance"] = model.feature_importances_
    if args.compare_csv:
        cmp = pd.read_csv(args.compare_csv)
        num = [c for c in cmp.columns if c != "feature" and pd.api.types.is_numeric_dtype(cmp[c])]
        pick = next((c for c in num if c == "permutation_importance_mean"), None) or \
            next((c for c in num if "importance" in c), None)
        if "feature" not in cmp.columns or (pick is None and "rank" not in cmp.columns):
            raise SystemExit(f"--compare-csv {args.compare_csv} needs a 'feature' column and an importance or rank column.")
        vals = cmp.set_index("feature")[pick] if pick else -cmp.set_index("feature")["rank"]
        name = f"compare_{pick}" if pick else "compare_minus_rank"
        imp[name] = imp["feature"].map(vals)
        print(f"--compare-csv: {int(imp[name].notna().sum())} of {len(imp)} features found in {args.compare_csv} "
              f"(column {pick or '-rank'}).")
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp.insert(0, "rank", np.arange(1, len(imp) + 1))
    imp.to_csv(out / "shap_feature_importance.csv", index=False)
    print(f"\nTop 15 features by mean |SHAP| ({unit}):")
    print(imp.head(15)[["rank", "feature", "mean_abs_shap"]].to_string(index=False))
    other = [c for c in imp.columns if c in ("gini_importance", "xgb_gain_importance") or c.startswith("compare_")]
    for col in other:
        top50 = imp.head(50).dropna(subset=[col])
        print(f"Spearman rank correlation of mean |SHAP| with {col}: {spearman(imp['mean_abs_shap'], imp[col]):.2f} "
              f"(all features), {spearman(top50['mean_abs_shap'], top50[col]):.2f} (SHAP top 50)")

    # ---- grouped importance: sum SHAP within a group first, then take |.|
    grouped = []
    for gtype, key in [("property", "property"), ("property_category", "property_category"), ("site", "site")]:
        labels = desc[key].to_numpy()
        for g in pd.unique(labels):
            summed = svk[:, labels == g, :].sum(axis=1)  # compounds x classes
            vals = np.abs(summed).mean(axis=0)
            for k, c in enumerate(classes):
                grouped.append({"grouping": gtype, "group": g, "n_features": int((labels == g).sum()),
                                "structure_type": c, "mean_abs_summed_shap": vals[k]})
    grouped = pd.DataFrame(grouped)
    grouped["share_percent"] = 100 * grouped["mean_abs_summed_shap"] / grouped.groupby(
        ["grouping", "structure_type"])["mean_abs_summed_shap"].transform("sum")
    overall = (grouped.groupby(["grouping", "group", "n_features"], as_index=False)
               [["mean_abs_summed_shap", "share_percent"]].mean().assign(structure_type="ALL (mean over types)"))
    grouped = pd.concat([grouped, overall], ignore_index=True).sort_values(
        ["grouping", "structure_type", "share_percent"], ascending=[True, True, False])
    grouped.to_csv(out / "shap_grouped_importance.csv", index=False)
    for gtype in ("property_category", "site"):
        g = overall[overall["grouping"] == gtype].sort_values("share_percent", ascending=False)
        print(f"\nShare of |SHAP| by {gtype.replace('_', ' ')} (mean over structure types):")
        print(g[["group", "n_features", "share_percent"]].round(1).to_string(index=False))

    # ---- per compound: what drives each prediction
    pred = proba.argmax(axis=1)
    cat_labels = desc["property_category"].to_numpy()
    cats = list(PROPERTY_CATEGORIES) + [c for c in pd.unique(cat_labels) if c not in PROPERTY_CATEGORIES]
    recs = []
    for i in range(len(Xe)):
        k = pred[i]
        phi = sv[i, :, k]
        order = np.argsort(-phi)
        fmt = lambda j: f"{features[j]}={Xe.iat[i, j]:.4g} ({phi[j]:+.3f})"  # noqa: E731
        r = {"predicted_structure_type": classes[k], "predicted_probability": proba[i, k],
             "base_value": base[k],
             "top_features_for": "; ".join(fmt(j) for j in order[:5] if phi[j] > 0),
             "top_features_against": "; ".join(fmt(j) for j in order[::-1][:3] if phi[j] < 0)}
        for c in cats:
            r[f"{c} contribution"] = phi[cat_labels == c].sum()
        recs.append(r)
    per = pd.concat([info, pd.DataFrame(recs)], axis=1)
    if "true_structure_type" in per:
        per.insert(per.columns.get_loc("predicted_structure_type") + 1, "correct",
                   [t == pr if isinstance(t, str) else None
                    for t, pr in zip(per["true_structure_type"], per["predicted_structure_type"])])
    per.to_csv(out / "shap_per_compound.csv", index=False)

    # ---- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib not installed; skipping figures.")
        return
    fig_top_features(imp, unit, out / "fig_top_features.png", n=args.top_n)
    top = imp.head(args.top_n)
    _heatmap(top[[f"mean_abs_shap_{c}" for c in classes]].to_numpy(), top["feature"].tolist(), classes,
             f"Mean |SHAP| of the top {len(top)} features for each structure type", f"Mean |SHAP| ({unit})",
             out / "fig_feature_by_structure_type.png")
    cat = grouped[(grouped["grouping"] == "property_category") & (grouped["structure_type"].isin(classes))]
    mat = cat.pivot(index="group", columns="structure_type", values="share_percent").reindex(
        index=[c for c in cats if c in set(cat["group"])], columns=classes)
    _heatmap(mat.to_numpy(), mat.index.tolist(), classes,
             "Share of |SHAP| by property category (descriptors summed within each category)",
             "Share of |SHAP| (%)", out / "fig_property_categories.png",
             annotate=[[f"{v:.0f}" for v in r] for r in mat.to_numpy()])
    Xk = Xe.to_numpy()[is_known]
    for k, c in enumerate(classes):
        safe = re.sub(r"[^A-Za-z0-9]+", "_", c)
        fig_beeswarm(svk[:, :, k], Xk, was_missing[is_known], features, c, unit, out / f"fig_beeswarm_{safe}.png")
    true_known = info.loc[is_known, "true_structure_type"].to_numpy()
    panels = []
    for k, c in enumerate(classes):
        j = int(np.argmax(per_class[:, k]))
        panels.append((f"{c}: {features[j]}", Xk[:, j], svk[:, j, k], true_known == c, features[j]))
    fig_dependence(panels, unit, "Top feature of each structure type: feature value vs SHAP value",
                   out / "fig_dependence_top_feature_per_type.png")
    for f in (args.dependence.split(",") if args.dependence else []):
        f = f.strip()
        if f not in features:
            print(f"[warning] --dependence {f!r} isn't one of the model's features; skipped.")
            continue
        j = features.index(f)
        panels = [(c, Xk[:, j], svk[:, j, k], true_known == c, f) for k, c in enumerate(classes)]
        fig_dependence(panels, unit, f"{f}: feature value vs SHAP value for each structure type",
                       out / f"fig_dependence_{re.sub(r'[^A-Za-z0-9]+', '_', f)}.png")
    print(f"\nSaved tables, SHAP values and figures in {out}/")


if __name__ == "__main__":
    main()
