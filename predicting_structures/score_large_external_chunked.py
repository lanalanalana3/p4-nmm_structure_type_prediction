"""
Scores a huge --external-csv (too large to load into memory in one go, unlike
ood_detection_test.py's own pd.read_csv(args.external_csv)) against the trained model and
validated novelty rule, streaming through it in memory-safe chunks and keeping only the
rows that pass the confidence gate as "not novel" -- i.e. this directly produces the
shortlist, skipping the intermediate huge ood_detection_external_*.csv entirely.

This replicates ood_detection_test.py's setup EXACTLY (same train/test split via
--validation-split-csv, same imputer/scaler/model/KNN/isolation-forest fitting, same
per-signal threshold calibration) -- only the external-scoring step is chunked. Every
result should be identical to what ood_detection_test.py would produce on the same file,
if it could load it all at once.

Usage:
    python3 score_large_external_chunked.py \\
        --input ternary_plus_ml_matrix_multiocc_dedup.csv \\
        --features-csv top_features_engineered_hybrid_multiocc.csv \\
        --validation-split-csv per_compound_predictions_engineered_hybrid_multiocc.csv \\
        --external-csv candidate_5element_ml_matrix_v2.csv \\
        --model RandomForest --seed 42 \\
        --combine-signals novelty_knn_distance,novelty_entropy \\
        --combine-fpr novelty_knn_distance:0.15,novelty_entropy:0.02 \\
        --gate 0.90 \\
        --output candidate5elem_knn15_entropy2_shortlist.csv \\
        --chunksize 500000
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler

TEST_SIZE = 1 / 3
META_COLS = ["folder", "filename", "formula_sum", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E"]
ALL_NOVELTY_SIGNALS = ["novelty_low_confidence", "novelty_entropy", "novelty_low_margin",
                        "novelty_knn_distance", "novelty_isolation_forest"]


def get_model(name, random_state):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=400, random_state=random_state, n_jobs=-1)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8,
                              random_state=random_state, eval_metric="mlogloss", n_jobs=-1)
    if name == "TabPFN":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(random_state=random_state)
    raise ValueError(f"Unknown --model {name!r}")


def pick_feature_list(features_csv, n_features):
    fdf = pd.read_csv(features_csv)
    if n_features:
        if "rank" in fdf.columns:
            fdf = fdf.sort_values("rank")
        return fdf["feature"].head(n_features).tolist()
    if "selected_top_n" in fdf.columns:
        return fdf[fdf["selected_top_n"] == True]["feature"].tolist()  # noqa: E712
    return fdf["feature"].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--features-csv", default=None)
    parser.add_argument("--n-features", type=int, default=None)
    parser.add_argument("--k-neighbors", type=int, default=5)
    parser.add_argument("--external-csv", required=True)
    parser.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN")
    parser.add_argument("--validation-split-csv", default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--combine-signals", default=None)
    parser.add_argument("--combine-fpr", default="0.05",
                         help="Plain float, or 'signal:value,signal:value' for per-signal targets.")
    parser.add_argument("--gate", type=float, default=0.90,
                         help="Confidence gate: candidates with combined_rejected=True but "
                              "confidence > this are still kept as not-novel.")
    parser.add_argument("--reject-classes", default=None,
                         help="Same as ood_detection_test.py --reject-classes: trained classes a "
                              "prediction of which counts as novel (never gated back in); their "
                              "held-out compounds are left out of threshold calibration.")
    parser.add_argument("--output", default="shortlist.csv")
    parser.add_argument("--chunksize", type=int, default=500_000,
                         help="Rows per chunk read from --external-csv at once. Lower this if "
                              "you still run out of memory; raise it for speed if you have "
                              "plenty of RAM to spare.")
    args = parser.parse_args()

    RANDOM_STATE = args.seed
    ALL_novelty = ALL_NOVELTY_SIGNALS
    combine_signals = ([s.strip() for s in args.combine_signals.split(",")]
                        if args.combine_signals else ["novelty_entropy", "novelty_knn_distance"])
    unknown = [s for s in combine_signals if s not in ALL_novelty]
    if unknown:
        sys.exit(f"--combine-signals has unrecognized signal(s) {unknown}")

    if ":" in args.combine_fpr:
        combine_fpr_map = {}
        for part in args.combine_fpr.split(","):
            sig, val = part.split(":")
            combine_fpr_map[sig.strip()] = float(val)
        missing = [s for s in combine_signals if s not in combine_fpr_map]
        if missing:
            sys.exit(f"--combine-fpr per-signal syntax must cover every --combine-signals entry, missing {missing}")
    else:
        uniform = float(args.combine_fpr)
        combine_fpr_map = {s: uniform for s in combine_signals}
    print(f"Combined rule: {', '.join(f'{s}@{combine_fpr_map[s]:.0%}' for s in combine_signals)}, gate={args.gate:.0%}")

    # ---- Replicate ood_detection_test.py's exact setup ----
    print("\nLoading --input and setting up train/test split (same logic as ood_detection_test.py)...")
    df = pd.read_csv(args.input)
    counts = df["folder"].value_counts()
    known_classes = counts[counts >= args.min_class_size].index.tolist()
    known_df = df[df["folder"].isin(known_classes)].reset_index(drop=True)
    print(f"Known classes: {len(known_classes)} types, {len(known_df)} compounds")
    reject_classes = ([c.strip() for c in args.reject_classes.split(",") if c.strip()]
                      if args.reject_classes else [])
    not_known = [c for c in reject_classes if c not in known_classes]
    if not_known:
        sys.exit(f"--reject-classes {not_known} aren't trained classes in --input "
                 f"(known classes: {known_classes})")
    if reject_classes:
        print(f"Reject classes: {reject_classes}")

    X = known_df.drop(columns=[c for c in META_COLS if c in known_df.columns])
    y = known_df["folder"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    if args.validation_split_csv:
        split_df = pd.read_csv(args.validation_split_csv)
        val_filenames = set(split_df.loc[split_df["split"] == "validation", "filename"].unique())
        is_val = known_df["filename"].isin(val_filenames).to_numpy()
        print(f"Aligning with reported validation set: {int(is_val.sum())}/{len(known_df)} held out")
        X_train, X_test = X.loc[~is_val], X.loc[is_val]
        y_train_enc, y_test_enc = y_enc[~is_val], y_enc[is_val]
    else:
        X_train, X_test, y_train_enc, y_test_enc = train_test_split(
            X, y_enc, test_size=TEST_SIZE, stratify=y_enc, random_state=RANDOM_STATE
        )

    all_nan_cols = X_train.columns[X_train.isna().all()]
    usable_cols = [c for c in X.columns if c not in all_nan_cols]

    if args.features_csv:
        requested = pick_feature_list(args.features_csv, args.n_features)
        final_features = [f for f in requested if f in usable_cols]
    else:
        final_features = usable_cols
    print(f"Using {len(final_features)} features")

    X_train = X_train[usable_cols]
    X_test = X_test[usable_cols]
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=usable_cols, index=X_train.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=usable_cols, index=X_test.index)

    print(f"Fitting {args.model}...")
    final_model = get_model(args.model, RANDOM_STATE)
    final_model.fit(X_train_imp[final_features], y_train_enc)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp[final_features])
    nn_model = NearestNeighbors(n_neighbors=args.k_neighbors).fit(X_train_scaled)
    iso_forest = IsolationForest(n_estimators=200, random_state=RANDOM_STATE).fit(X_train_scaled)

    def compute_signals(target_df):
        Xt = target_df.reindex(columns=usable_cols)
        Xt_imp = pd.DataFrame(imputer.transform(Xt), columns=usable_cols, index=Xt.index)
        proba = final_model.predict_proba(Xt_imp[final_features])
        plain_conf = proba.max(axis=1)
        eps = 1e-12
        entropy = -(proba * np.log(proba + eps)).sum(axis=1) / np.log(n_classes)
        sorted_proba = np.sort(proba, axis=1)
        margin = sorted_proba[:, -1] - sorted_proba[:, -2]

        Xt_scaled = scaler.transform(Xt_imp[final_features])
        knn_dist, _ = nn_model.kneighbors(Xt_scaled)
        knn_mean_dist = knn_dist.mean(axis=1)
        iso_anomaly = -iso_forest.decision_function(Xt_scaled)

        return pd.DataFrame({
            "plain_argmax_label": le.inverse_transform(proba.argmax(axis=1)),
            "plain_argmax_confidence": plain_conf,
            "novelty_low_confidence": 1 - plain_conf,
            "novelty_entropy": entropy,
            "novelty_low_margin": 1 - margin,
            "novelty_knn_distance": knn_mean_dist,
            "novelty_isolation_forest": iso_anomaly,
        }, index=target_df.index)

    # ---- Calibrate thresholds on the known-test set, exactly as ood_detection_test.py does ----
    print("\nCalibrating thresholds on known-test set...")
    is_target_test = ~np.isin(le.classes_[y_test_enc], reject_classes)
    known_test_signals = compute_signals(X_test_imp.loc[is_target_test].assign(folder="_known_test_"))
    thresholds = {}
    for sig in combine_signals:
        thresholds[sig] = np.percentile(known_test_signals[sig], 100 * (1 - combine_fpr_map[sig]))
        actual_fpr = (known_test_signals[sig] > thresholds[sig]).mean()
        print(f"  {sig}: threshold={thresholds[sig]:.4f} (target {combine_fpr_map[sig]:.1%} FPR, actual {actual_fpr:.1%})")

    # ---- Stream through the external CSV in memory-safe chunks ----
    print(f"\nStreaming --external-csv in chunks of {args.chunksize:,} rows...")
    first_write = True
    n_total = 0
    n_not_novel = 0
    for chunk_i, chunk in enumerate(pd.read_csv(args.external_csv, chunksize=args.chunksize)):
        n_total += len(chunk)
        sig_df = compute_signals(chunk)

        combined_rejected = pd.Series(False, index=chunk.index)
        for sig in combine_signals:
            combined_rejected |= (sig_df[sig] > thresholds[sig])

        final_novel = combined_rejected & (sig_df["plain_argmax_confidence"] <= args.gate)
        final_novel |= sig_df["plain_argmax_label"].isin(reject_classes)
        final_not_novel = ~final_novel

        out = pd.DataFrame({
            "elements": chunk["elements"].values if "elements" in chunk.columns else np.nan,
            "predicted_structure_type": sig_df["plain_argmax_label"].values,
            "confidence": sig_df["plain_argmax_confidence"].values,
        })[final_not_novel.values]

        out.to_csv(args.output, mode="w" if first_write else "a", header=first_write, index=False)
        first_write = False
        n_not_novel += len(out)

        print(f"  chunk {chunk_i + 1}: {n_total:,} rows processed so far, "
              f"{n_not_novel:,} not-novel so far")

    print(f"\nDone. {n_total:,} candidates scored, {n_not_novel:,} passed as not-novel.")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
