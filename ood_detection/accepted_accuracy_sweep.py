"""
accepted_accuracy_sweep.py

Accuracy on held-out P4/nmm compounds before and after the OOD reject rule, for every model,
method and feature count of a finished ood_sweep.py run, from files already saved (nothing
is refitted): the classifier stage's per_compound_predictions (true and predicted structure
type) joined by filename to the reject rule's verdicts, recalculated from the saved novelty
signals with the same rule options as rescore_ood_sweep.py.

Per split and configuration:
  acc_all       accuracy on all held-out P4/nmm compounds (no reject rule)
  accepted      share of them the rule accepts (1 - known-compound FPR)
  acc_accepted  accuracy on the accepted ones
  wrong_kept    share of all held-out P4/nmm compounds accepted with the wrong type

With --input (the matrix the OOD runs used), the true types come from it and the predictions
from the OOD runs themselves, so no classifier-stage files are needed -- for OOD runs trained
on a different matrix from the sweep (e.g. more reference compounds). It then also scores the
held-out reference-type compounds: ref_acc (predicted as the right reference type),
ref_as_p4nmm (predicted as a P4/nmm type) and ref_slipped (predicted as a P4/nmm type and
accepted by the rule).

Writes <sweep-dir>/accepted_accuracy_<--name>.csv (per split) and
accepted_accuracy_<--name>_summary.csv (mean ± SE), and prints the summary.

Usage (from final_results; the final rule, 13-class):
    python3 accepted_accuracy_sweep.py --sweep-dir run_13class/split_sweep_13class \\
        --from-tag ent2_ANDknn15entropy15_rejref4 --name knn1rule --k 1 \\
        --combine-signals novelty_knn_distance --combine-fpr 0.03 \\
        --and-signals novelty_knn_distance,novelty_entropy --and-fpr 0.15 \\
        --reject-classes MgSrSi,ThCr2Si2,Pr3Rh4Sn13,Ce2Ni17Si9
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_ood_sweep import METHOD_TAGS, OOD_SEED, build_rule, verdict, with_k  # noqa: E402

MODEL_SUFFIX = {"RandomForest": "", "XGBoost": "_XGBoost", "TabPFN": "_TabPFN"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--from-tag", required=True, help="the --tag of the finished ood_sweep.py runs")
    p.add_argument("--name", required=True, help="names the output files")
    p.add_argument("--k", type=int, default=None, help="use novelty_knn_distance_k<k> in place of novelty_knn_distance")
    p.add_argument("--base-k", type=int, default=5)
    p.add_argument("--combine-signals", default="novelty_entropy,novelty_knn_distance")
    p.add_argument("--combine-fpr", type=float, default=0.05)
    p.add_argument("--combine-fpr-per-signal", default=None)
    p.add_argument("--confidence-fpr", type=float, default=0.01)
    p.add_argument("--combine-min-count", type=int, default=1)
    p.add_argument("--and-signals", default=None)
    p.add_argument("--and-fpr", default="0.05")
    p.add_argument("--and-fpr-per-signal", default=None)
    p.add_argument("--and-min-count", default=None)
    p.add_argument("--confidence-gate", type=float, default=None)
    p.add_argument("--reject-classes", default=None)
    p.add_argument("--input", default=None,
                   help="the matrix the OOD runs used: take true types from it and predictions from the runs")
    args = p.parse_args()
    rule = build_rule(args, p)
    if args.k is not None:
        rule = with_k(rule, args.k, args.base_k)
    ref = set(rule["reject"])
    truth = (pd.read_csv(args.input, usecols=["filename", "folder"]).drop_duplicates("filename")
             .set_index("filename")["folder"] if args.input else None)

    sweep = Path(args.sweep_dir).resolve()
    tags = "|".join(METHOD_TAGS.values())
    known_re = re.compile(rf"ood_known_test_signals_(raw|engineered)_({tags})(\d+)_{re.escape(args.from_tag)}"
                          rf"(_XGBoost|_TabPFN)?_seed{OOD_SEED}\.csv$")
    rows = []
    for d in sorted(sweep.glob("seed*")):
        if not d.name[4:].isdigit():
            continue
        for f in sorted(d.glob("ood_known_test_signals_*.csv")):
            m = known_re.match(f.name)
            if not m:
                continue
            space, mtag, n, suffix = m.group(1), m.group(2), int(m.group(3)), m.group(4) or ""
            model = {v: k for k, v in MODEL_SUFFIX.items()}[suffix]
            known = pd.read_csv(f)
            used = set(rule["or_fpr"]) | {s for c in rule["and"] for s in c["fpr"]}
            if used - set(known.columns):
                raise SystemExit(f"{sorted(used - set(known.columns))} not in {f.name} -- runs need "
                                 f"--extra-k-neighbors with that k.")
            rejected = pd.Series(verdict(known, known, rule), index=known["filename"].values)
            preds = None
            if truth is not None:
                preds = pd.DataFrame({"filename": known["filename"].values,
                                      "true_structure_type": known["filename"].map(truth).values,
                                      "predicted_structure_type": known["plain_argmax_label"].values})
            else:
                for pf in sorted(d.glob(f"per_compound_predictions_{space}_{mtag}{n}_*.csv"), key=lambda x: len(x.name)):
                    q = pd.read_csv(pf, usecols=["model", "split", "filename", "true_structure_type",
                                                 "predicted_structure_type"])
                    q = q[(q.model == model) & (q.split == "validation")]
                    if len(q):
                        preds = q
                        break
            if preds is None:
                print(f"  [skipped] no {model} predictions for {space} {mtag}{n} in {d.name}")
                continue
            q = preds[~preds.true_structure_type.isin(ref)].set_index("filename")
            common = q.index.intersection(rejected.index)
            q, acc = q.loc[common], ~rejected.loc[common].to_numpy()
            right = (q.true_structure_type == q.predicted_structure_type).to_numpy()
            row = {"seed": int(d.name[4:]), "feature_space": space, "method": mtag, "n_features": n,
                   "model": model, "n_p4nmm": len(q), "acc_all": right.mean(), "accepted": acc.mean(),
                   "acc_accepted": right[acc].mean(), "wrong_kept": (~right & acc).mean()}
            hr = d / f.name.replace("ood_known_test_signals_", "ood_detection_heldout_reject_")
            if truth is not None and hr.exists():
                h = pd.read_csv(hr)
                slipped = ~verdict(known, h, rule)
                as_p4 = ~h["plain_argmax_label"].isin(ref).to_numpy()
                row.update(n_ref=len(h), ref_acc=(h["plain_argmax_label"] == h["true_folder"]).mean(),
                           ref_as_p4nmm=as_p4.mean(), ref_slipped=(as_p4 & slipped).mean())
            rows.append(row)
    if not rows:
        raise SystemExit(f"No finished runs tagged {args.from_tag!r} in {sweep}.")
    res = pd.DataFrame(rows)
    res.to_csv(sweep / f"accepted_accuracy_{args.name}.csv", index=False)

    cols = [c for c in ["acc_all", "accepted", "acc_accepted", "wrong_kept", "ref_acc", "ref_as_p4nmm", "ref_slipped"]
            if c in res.columns]
    g = res.groupby(["model", "feature_space", "method", "n_features"])
    summ = (g[cols].mean() * 100).round(1)
    for c in cols:
        summ[c + "_se"] = (g[c].std() / np.sqrt(g[c].count()) * 100).round(1)
    summ["splits"] = g.size()
    summ.reset_index().to_csv(sweep / f"accepted_accuracy_{args.name}_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print("Held-out P4/nmm compounds, mean over splits (%): accuracy before the rule, share accepted, "
          "accuracy of the accepted, and share accepted with the wrong type")
    for model in ["TabPFN", "RandomForest", "XGBoost"]:
        if model in summ.index.get_level_values("model"):
            print(f"\n{model}")
            print(summ.loc[model, cols + ["splits"]].to_string())
    print(f"\nSaved {sweep / f'accepted_accuracy_{args.name}.csv'} and _summary.csv")


if __name__ == "__main__":
    main()
