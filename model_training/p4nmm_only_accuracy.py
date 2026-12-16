"""
Held-out accuracy of the 13-class sweep counted on the 9 P4/nmm structure types only, next to
its usual 13-class accuracy and the 9-class sweep's accuracy, for every model, method and
feature count. Reads the per_compound_predictions CSVs the sweeps already saved.

For each split and configuration (13-class sweep):
  acc_13_all        all held-out compounds, all 13 types (the number reported so far)
  acc_13_p4nmm      held-out compounds whose true type is one of the 9 P4/nmm types
  p4nmm_to_ref      of those, the share predicted as a reference type
  p4nmm_to_p4nmm    of those, the share predicted as the wrong P4/nmm type
  ref_acc           held-out reference-type compounds predicted correctly
and acc_9 from the 9-class sweep (a different random split, so compare means, not splits).

Run from final_results:
    python3 p4nmm_only_accuracy.py
Writes p4nmm_only_accuracy_by_split.csv and p4nmm_only_accuracy_summary.csv.
"""
import glob
import re

import numpy as np
import pandas as pd

REF = {"MgSrSi", "ThCr2Si2", "Pr3Rh4Sn13", "Ce2Ni17Si9"}
SWEEPS = {13: "run_13class/split_sweep_13class", 9: "run_9class/split_sweep"}
NAME = re.compile(r"per_compound_predictions_(raw|engineered)_(dendro|hybrid|permrank|giniperm)(\d+)_(.+)\.csv$")

rows, seen = [], set()
for classes, sweep in SWEEPS.items():
    for f in sorted(glob.glob(f"{sweep}/seed*/per_compound_predictions_*.csv"), key=len):
        m = NAME.search(f)
        if not m:
            continue
        seed = int(re.search(r"seed(\d+)", f).group(1))
        p = pd.read_csv(f, usecols=["model", "split", "true_structure_type", "predicted_structure_type"])
        p = p[p.split == "validation"]
        for model, q in p.groupby("model"):
            key = (classes, seed, m.group(1), m.group(2), int(m.group(3)), model)
            if key in seen:  # same model's predictions saved again under another suffix
                continue
            seen.add(key)
            t, pr = q.true_structure_type, q.predicted_structure_type
            tgt = ~t.isin(REF)
            row = dict(zip(["classes", "seed", "feature_space", "method", "n_features", "model"], key))
            if classes == 9:
                row["acc_9"] = (t == pr).mean()
            else:
                row.update(acc_13_all=(t == pr).mean(), acc_13_p4nmm=(t[tgt] == pr[tgt]).mean(),
                           p4nmm_to_ref=pr[tgt].isin(REF).mean(),
                           p4nmm_to_p4nmm=((t[tgt] != pr[tgt]) & ~pr[tgt].isin(REF)).mean(),
                           ref_acc=(t[~tgt] == pr[~tgt]).mean() if (~tgt).any() else np.nan,
                           n_p4nmm=int(tgt.sum()), n_ref=int((~tgt).sum()))
            rows.append(row)

if not rows:
    raise SystemExit("No per_compound_predictions_*.csv found -- run this from final_results.")
res = pd.DataFrame(rows)
res.to_csv("p4nmm_only_accuracy_by_split.csv", index=False)

key = ["feature_space", "method", "n_features", "model"]
cols = ["acc_9", "acc_13_all", "acc_13_p4nmm", "p4nmm_to_ref", "p4nmm_to_p4nmm", "ref_acc"]
g = res.groupby(key)
summ = (g[cols].mean() * 100).round(2)
for c in cols:
    summ[c + "_se"] = (g[c].std() / np.sqrt(g[c].count()) * 100).round(2)
summ["splits_13"] = g["acc_13_all"].count()
summ["splits_9"] = g["acc_9"].count()
summ.reset_index().to_csv("p4nmm_only_accuracy_summary.csv", index=False)

pd.set_option("display.width", 250)
show = summ[cols].round(1)
print("Held-out accuracy (%), mean over splits -- acc_13_p4nmm is the 13-class model on P4/nmm compounds only:")
for model in ["TabPFN", "RandomForest", "XGBoost"]:
    if model in show.index.get_level_values("model"):
        print(f"\n{model}")
        print(show.xs(model, level="model").to_string())
print("\nOverall, mean over every configuration (%):")
print((res.groupby("model")[cols].mean() * 100).round(1).to_string())
print("\nSaved p4nmm_only_accuracy_by_split.csv and p4nmm_only_accuracy_summary.csv")
