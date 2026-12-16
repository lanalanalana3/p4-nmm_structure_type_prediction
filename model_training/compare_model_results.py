"""
compare_model_results.py

Collects the "OVERALL (macro avg)" row that classifier_training_and_evaluation.py already
writes into every model_metrics_by_structure_type*.csv it produces, across as many of those
files as you point it at, and lines them up side by side -- one row per (run, model, split)
-- so you can compare overall accuracy across different feature sets/methods (e.g. engineered
vs raw, dendrogram vs permutation, with/without --force-include) without opening each
model_metrics_report.docx one at a time.

Doesn't re-run anything or touch the models -- purely reads the CSVs
classifier_training_and_evaluation.py already saved from earlier runs.

"run" (which version each row came from) is taken directly from each input file's own
--output-suffix, by stripping the shared "model_metrics_by_structure_type" prefix and the
".csv" extension off its filename -- e.g. model_metrics_by_structure_type_raw_dendro_15.csv
becomes the run "raw_dendro_15" (matches classifier_training_and_evaluation.py's own
auto-derived --output-suffix naming, so if you used that, the runs are already
self-describing here for free).

Usage:
    # everything matching the default pattern in the current directory
    python3 compare_model_results.py

    # explicit list, if the files live in different directories or don't match the pattern
    python3 compare_model_results.py --inputs model_metrics_by_structure_type_engineered_dendro_100.csv model_metrics_by_structure_type_raw_dendro_15.csv

    # only the validation-split view (default shows both splits in the saved CSV, but the
    # console pivot table is validation-only either way -- see below)
    python3 compare_model_results.py --split validation
"""
import argparse
import glob
import re

import pandas as pd

DEFAULT_PATTERN = "model_metrics_by_structure_type*.csv"
FILENAME_RE = re.compile(r"^model_metrics_by_structure_type(.*)\.csv$")


def run_label_from_filename(path):
    """Strip the shared prefix/extension off a model_metrics_by_structure_type*.csv path to
    get just the --output-suffix part, e.g. ".../model_metrics_by_structure_type_raw_dendro_15.csv"
    -> "raw_dendro_15". Falls back to the bare filename (extension stripped) if it doesn't
    match the expected naming, so an oddly-renamed file still gets a usable (if less tidy)
    label instead of silently being skipped."""
    name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    m = FILENAME_RE.match(name)
    if m:
        suffix = m.group(1)
        return suffix[1:] if suffix.startswith("_") else (suffix or "default")
    return name[:-4] if name.endswith(".csv") else name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", default=None,
                         help="Explicit list of model_metrics_by_structure_type*.csv files "
                              "to compare. If omitted, uses --pattern to glob instead.")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN,
                         help="Glob pattern used when --inputs isn't given (default: "
                              "%(default)s, matched in the current directory).")
    parser.add_argument("--split", choices=["training", "validation", "cv", "both"], default="both",
                         help="Which split(s) to include in the saved long-format CSV "
                              "(default: %(default)s = all of them). The console shows the "
                              "cross-validated accuracy (the one to choose a feature set by) "
                              "and the validation accuracy, run x model.")
    parser.add_argument("--output", default="model_comparison_summary.csv")
    args = parser.parse_args(argv)

    paths = args.inputs if args.inputs else sorted(glob.glob(args.pattern))
    if not paths:
        raise SystemExit(
            f"No files found ({'given via --inputs' if args.inputs else f'matching --pattern {args.pattern!r}'})"
            f" -- run classifier_training_and_evaluation.py first (once per feature set/method "
            f"you want to compare), or point --inputs/--pattern at wherever those csvs actually are.")

    rows = []
    for path in paths:
        run = run_label_from_filename(path)
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[warning] couldn't read {path} ({e!r}); skipping.")
            continue
        missing_cols = {"structure_type", "model", "split", "overall_multiclass_accuracy",
                         "correct_rate", "sensitivity", "specificity"} - set(df.columns)
        if missing_cols:
            print(f"[warning] {path} is missing column(s) {sorted(missing_cols)} -- doesn't "
                  f"look like a model_metrics_by_structure_type.csv from this pipeline; skipping.")
            continue
        overall = df[df["structure_type"] == "OVERALL (macro avg)"].copy()
        if overall.empty:
            print(f"[warning] {path} has no 'OVERALL (macro avg)' row; skipping.")
            continue
        overall.insert(0, "run", run)
        overall.insert(1, "source_file", path)
        if "cv_sd_accuracy" not in overall.columns:
            overall["cv_sd_accuracy"] = float("nan")
        rows.append(overall[["run", "source_file", "model", "split",
                              "overall_multiclass_accuracy", "cv_sd_accuracy", "correct_rate",
                              "sensitivity", "specificity", "n_true"]])

    if not rows:
        raise SystemExit("None of the matched files had a usable 'OVERALL (macro avg)' row -- nothing to compare.")

    summary = pd.concat(rows, ignore_index=True)
    summary = summary.rename(columns={
        "correct_rate": "macro_avg_correct_rate",
        "sensitivity": "macro_avg_sensitivity",
        "specificity": "macro_avg_specificity",
        "n_true": "n_compounds",
    })

    if args.split != "both":
        summary = summary[summary["split"] == args.split].reset_index(drop=True)

    summary = summary.sort_values(
        ["split", "overall_multiclass_accuracy"], ascending=[True, False]
    ).reset_index(drop=True)
    summary.to_csv(args.output, index=False)
    print(f"Saved {args.output} ({len(summary)} rows = {summary['run'].nunique()} run(s) x "
          f"{summary['model'].nunique()} model(s) x {summary['split'].nunique()} split(s))")

    # Quick-view pivot: validation-set overall multiclass accuracy, run x model -- the
    # headline number for "which version actually did best", read straight off the console
    # without opening the CSV. Training accuracy isn't pivoted here since a high train
    # number alone doesn't tell you anything (that's what the full CSV's training rows are
    # for -- comparing train vs validation per run to spot overfitting).
    cv = summary[summary["split"] == "cv"]
    if not cv.empty:
        mean = cv.pivot_table(index="run", columns="model", values="overall_multiclass_accuracy")
        sd = cv.pivot_table(index="run", columns="model", values="cv_sd_accuracy")
        order = mean.mean(axis=1).sort_values(ascending=False).index
        shown = mean.loc[order].round(3).astype(str) + " ± " + sd.loc[order].round(3).astype(str)
        shown["mean_across_models"] = mean.loc[order].mean(axis=1).round(3)
        print("\nCross-validated accuracy on the training compounds (mean ± sd over folds), run x "
              "model, best first -- choose the feature set/method/number of features by this:")
        print(shown.to_string())
    val = summary[summary["split"] == "validation"]
    if not val.empty:
        pivot = val.pivot_table(index="run", columns="model", values="overall_multiclass_accuracy")
        pivot["mean_across_models"] = pivot.mean(axis=1)
        pivot = pivot.sort_values("mean_across_models", ascending=False)
        print("\nValidation-set overall multiclass accuracy (argmax), run x model, best first:")
        print(pivot.round(3).to_string())
    else:
        print("\n(No validation-split rows to show in the quick-view pivot -- pass --split "
              "validation or both, or check --split filtering.)")


if __name__ == "__main__":
    main()
