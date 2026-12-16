"""
Tests several out-of-distribution (OOD) / novelty-detection signals for their ability to flag
compounds that are NOT one of the trained structure types.

A decision rule optimized purely to balance sensitivity and specificity AMONG the known
classes has no real notion of "unlike anything in the training data," since it's never calibrated against
anything that isn't one of them -- the specific weakness this script addresses. It instead tries
6 signals that measure novelty directly:

  1. novelty_low_confidence (1 - top1 proba) -- how far the model's best guess is from being
     sure. A genuinely novel compound often doesn't strongly match any of the known classes. Unlike
     the other 5, this one ALWAYS feeds the combined rule (see --confidence-fpr below) -- it's
     not optional via --combine-signals, since the classifier's own confidence is too direct a
     signal to be opt-in.
  2. novelty_entropy -- how spread out the model's probability is across all known classes.
     A confident-but-wrong call concentrates probability on one (wrong) class; a genuinely
     uncertain one spreads it out more evenly across several.
  3. novelty_low_margin (1 - top1-vs-top2 margin) -- how close the two best-matching classes'
     probabilities are. This measures ambiguity between known classes specifically, which is a
     related but different thing from novelty -- included for completeness, not expected to be
     the strongest signal.
  4. novelty_knn_distance -- k-nearest-neighbor distance in (standardized) descriptor space to
     the nearest training compounds, regardless of what the classifier predicts. A compound
     whose raw descriptors just don't resemble anything in training, independent of the RF's
     own probability output.
  5. novelty_isolation_forest -- Isolation Forest anomaly score, fit on the same standardized
     training descriptors -- a second, differently-built opinion on the same "does this belong
     in the training cloud" question as (4).
  6. novelty_mahalanobis -- Mahalanobis distance (pooled within-class covariance across all
     known classes, via sklearn's LedoitWolf shrinkage estimator for numerical stability at
     high descriptor counts) to the NEAREST known class's centroid, minimum over all classes.
     A genuinely different geometry from (4): (4) asks "are there individual training POINTS
     near this compound," this asks "is this compound outside the typical covariance-aware
     spread of its nearest class" -- catches a compound sitting in a sparse-but-legitimate
     corner of one class's cloud differently than one sitting equidistant between two classes'
     centroids in a direction neither class actually varies in. Unlike every other signal here,
     this one is informed by class IDENTITY (via the per-class centroids) rather than being
     purely unsupervised (4, 5) or classifier-output-derived (1-3) -- but it still doesn't use
     the trained classifier's own predictions/probabilities, so it's classifier-agnostic the
     same way (4) and (5) are.

All 6 are always computed and individually reported (ROC-AUC, own threshold, a per-compound
*_flagged column). novelty_low_confidence always feeds the combined "reject if ANY signal
exceeds its own threshold" rule (combined_rejected column), calibrated to its own FPR target
(--confidence-fpr, default 1%) independent of the other 5. Of those other 5, only
novelty_entropy and novelty_knn_distance feed the combined rule by default -- earlier empirical
testing found the remaining three added little beyond those two (see the comment above
COMBINE_SIGNALS in the source for the numbers). Pass --combine-signals to change which of THOSE
5 also feed the combined rule (novelty_low_confidence isn't one of the choices -- it's always
in), e.g. to test all 5 back in together; use a different --out-tag when you do, so the two
runs' CSVs/.docx sections don't overwrite each other.

For each signal, thresholds are calibrated using the real held-out known-class test compounds
(never training data, and never the novel compounds themselves) at a couple of target false-
positive rates -- by default 5% and 10% (--fpr-targets to add/change these), e.g. "what
threshold rejects at most 5% of compounds that genuinely belong to one of the known classes" --
then that same threshold is applied to the genuinely novel compounds to measure what fraction
it actually catches (TPR at that FPR). That's the standard, honest way to evaluate a reject
rule: calibrate on data you know is legitimate, measure catch rate on data you know isn't.
ONE of those targets also calibrates the combined rule for the optional signals in
--combine-signals (default 5%, --combine-fpr to change it, e.g. --combine-fpr 0.02 for a
stricter 2% target) -- it's always included in the per-signal report even if you don't also
list it in --fpr-targets. novelty_low_confidence uses its own separate target instead
(--confidence-fpr, default 1%), also always included in the report. Use a different --out-tag
whenever you change --combine-fpr or --confidence-fpr, same reason as --combine-signals.

Works on either descriptor scheme (raw or pairwise-engineered).

Besides its CSV outputs, this script also appends its catch-rate/false-positive-rate
numbers to model_metrics_report.docx -- the same Word document
classifier_training_and_evaluation.py writes -- as an "Out-of-distribution (OOD)
detection results" section, one table per --model run. It finds that file by matching
--out-tag against classifier_training_and_evaluation.py's --output-suffix (e.g. --out-tag
engineered100 here matches --output-suffix _engineered100 there); if no matching .docx
exists yet, it creates one with just this section. Needs python-docx, same as that script.

--model lets you swap out the classifier that predict_proba/entropy/margin are computed
from (novelty_knn_distance, novelty_isolation_forest, and novelty_mahalanobis are
classifier-agnostic already, since they work directly on descriptors -- and, for
novelty_mahalanobis, class labels -- not on any model's output). The classifier is built
and trained by classifier_training_and_evaluation.py's own get_models()/fit_model()
(same hyperparameters, class-balanced sample weights), and the held-out compounds come
from its validation_mask(), so with the same --input, feature list, --validation-split-csv
and --rf-*/--xgb-* settings it is the same model as that stage's. --check-against (that
stage's per_compound_predictions_*.csv for the same run) confirms it compound by compound.
  - TabPFN (default): pip install tabpfn, then either let it open a browser to ux.priorlabs.ai
    on first use, or log in there, accept the license under "Licenses", copy an API key from
    the Account page, and set TABPFN_TOKEN="<key>" in the shell before running this script.
  - RandomForest: no extra setup.
  - XGBoost: pip install xgboost

When --exclude-formulas-csv excludes compounds from --external-csv (compositions with a real
P4/nmm polymorph elsewhere in Materials Project), those excluded
compounds are also scored separately -- not folded back into the main external comparison -- as
their own "external compounds (confirmed p4/nmm polymorph)" row in the .docx table and a
dedicated ood_detection_external_p4nmmpoly_<out-tag><model-tag>_seed<seed>.csv, calibrated
against the exact same known-test thresholds as everything else. That gives you each excluded
compound's plain_argmax_label/confidence and whether the combined rule still flags it as novel,
rather than only knowing it was left out of the main external set.

--reject-classes names classes in --input that the classifier is trained on but that aren't
target structure types -- e.g. ThCr2Si2, the closest non-P4/nmm relative of CaBe2Ge2, added
with data_preparation/merge_reference_classes.py so the model has that boundary to learn. A
compound predicted as a reject class counts as rejected (reject_class_predicted column): caught
if it's a novel/external compound, a false positive if it's a held-out target-class compound.
Thresholds are calibrated on held-out target-class compounds only; any held-out reject-class
compounds are scored as their own "held-out reject-class compounds" set. --external-csv
compounds whose composition (element fractions, so any stoichiometry scaling matches) is in a
reject class's rows are set aside and scored separately, in
ood_detection_external_rejectoverlap_<out-tag><model-tag>_seed<seed>.csv.

Every scored compound also gets an element_combo_in_original_dataset column: True if its element
set (the "elements" column, e.g. "Bi|O|I") matches some compound already in --input, False
otherwise. A compound can be False on formula (never trained on that exact composition) while
still True here, if the same elements just combine differently elsewhere in the dataset -- a
different, weaker sense of "not really novel" than sharing the exact formula.

Usage:
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_raw_only.csv --seed 42
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --features-csv three_stage_pipeline_cv5_seed42.csv --seed 42
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --external-csv mp_external_ml_matrix.csv --model XGBoost --seed 42

    # Calibrate against the actual reported validation set (e.g. for the novelty-decision-
    # mechanism figure) instead of an independently-drawn same-size stand-in:
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --external-csv mp_external_ml_matrix.csv --model RandomForest --seed 42 \\
        --validation-split-csv per_compound_predictions_cv15_final.csv

    # Test the combined reject rule with all 6 signals instead of the entropy+knn_distance
    # default (use a distinct --out-tag so it doesn't overwrite the default-rule results):
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --external-csv mp_external_ml_matrix.csv --model RandomForest --seed 42 \\
        --combine-signals novelty_low_confidence,novelty_entropy,novelty_low_margin,\\
novelty_knn_distance,novelty_isolation_forest,novelty_mahalanobis --out-tag engineered100_6signal

    # Calibrate the combined rule to a stricter 2% known-compound false-positive rate instead
    # of the 5% default (use a distinct --out-tag so it doesn't overwrite the 5%-rule results):
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --external-csv mp_external_ml_matrix.csv --model RandomForest --seed 42 \\
        --combine-fpr 0.02 --out-tag engineered100_2pctfpr

    # Train with a ThCr2Si2 reference class (from merge_reference_classes.py) and count a
    # ThCr2Si2 prediction as rejected -- keep the ORIGINAL --validation-split-csv so the
    # held-out target-class compounds (and therefore the calibration) are unchanged:
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup_plus_ThCr2Si2.csv \\
        --validation-split-csv per_compound_predictions_engineered_borutaconfirmed_full.csv \\
        --external-csv mp_other_spacegroups_ml_matrix.csv --model RandomForest --seed 42 \\
        --reject-classes ThCr2Si2 --out-tag engineered_borutaconfirmed_full_rejThCr2Si2

    # Rescue a compound from combined_rejected whenever the classifier is itself >=95%
    # confident, trusting it over the other signals that fired anyway (reduces known-compound
    # false positives; use a distinct --out-tag so it doesn't overwrite the ungated results).
    # Layers on top of the combined rule, which already always includes novelty_low_confidence:
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --external-csv mp_external_ml_matrix.csv --model RandomForest --seed 42 \\
        --confidence-gate 0.95 --out-tag engineered100_gate95

    # Confidence-only rule -- no geometric/statistical signal at all, just the always-on
    # novelty_low_confidence signal (--combine-signals none turns off the optional 5, leaving
    # just novelty_low_confidence), calibrated to a stricter 1% known-compound FPR:
    python3 ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \\
        --external-csv mp_external_ml_matrix.csv --model RandomForest --seed 42 \\
        --combine-signals none --confidence-fpr 0.01 --out-tag engineered100_confonly1pct
"""
import argparse
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler

# The classifier, its training and the held-out split come from the model-training stage
# itself, so the model scored here is the model whose accuracy that stage reports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model_training"))
from classifier_training_and_evaluation import fit_model, get_models, read_feature_list, validation_mask  # noqa: E402

TEST_SIZE = 1 / 3

META_COLS = ["folder", "filename", "formula_sum", "elements",
             "role_A", "role_B", "role_C", "role_D", "role_E"]

# display-only names for the .docx heading (internal dict keys stay as-is everywhere else --
# filenames, console output, the --model argument itself)
MODEL_DISPLAY_NAMES = {
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "TabPFN": "TabPFN",
}


def composition_key(raw):
    """Element fractions (sorted by element, 4 d.p.) -- stoichiometry-scale independent, so
    "Ce1 Pd2 Si2" and "Ce2 Pd4 Si4" compare equal. Same definition as
    data_preparation/merge_reference_classes.py's composition_key()."""
    if not isinstance(raw, str):
        return None
    counts = {}
    for tok in raw.replace("'", "").split():
        m = re.match(r"([A-Z][a-z]?)([\d.]*)$", tok)
        if not m:
            continue
        counts[m.group(1)] = counts.get(m.group(1), 0.0) + float(m.group(2) or "1")
    total = sum(counts.values())
    if not counts or total <= 0:
        return None
    return " ".join(f"{el}{counts[el] / total:.4f}" for el in sorted(counts))


def check_against_training_run(path, model_name, filenames, predicted):
    """Compares this run's held-out predictions with the model-training stage's, compound by
    compound; stops on any disagreement, so the accuracy quoted from that stage is the
    accuracy of the model used here."""
    ref = pd.read_csv(path)
    need = {"model", "split", "filename", "predicted_structure_type"} - set(ref.columns)
    if need:
        raise SystemExit(f"--check-against {path} is missing column(s) {sorted(need)} -- pass a "
                         f"per_compound_predictions_*.csv from classifier_training_and_evaluation.py.")
    ref = ref[(ref["model"] == model_name) & (ref["split"] == "validation")].set_index("filename")
    if ref.empty:
        raise SystemExit(f"--check-against {path} has no {model_name} validation rows.")
    here = pd.Series(predicted, index=filenames)
    if set(here.index) != set(ref.index):
        raise SystemExit(f"--check-against: held-out compounds differ ({len(set(here.index) - set(ref.index))} "
                         f"only here, {len(set(ref.index) - set(here.index))} only in {path}) -- use the same "
                         f"--input and --validation-split-csv as that run.")
    differ = (here != ref.loc[here.index, "predicted_structure_type"])
    if differ.any():
        ex = here[differ].index[:5].tolist()
        raise SystemExit(f"--check-against: {int(differ.sum())} of {len(here)} held-out compounds are predicted "
                         f"differently from {path}'s {model_name} (e.g. {ex}) -- check the feature list and "
                         f"--rf-*/--xgb-* options match that run.")
    print(f"--check-against: all {len(here)} held-out compounds predicted exactly as in {path} "
          f"({model_name}) -- same model as the reported one.\n")


def resolve_docx_path(fold_tag):
    """Finds the .docx report this run's OOD results should be appended to: the one
    classifier_training_and_evaluation.py would have written for the SAME --output-suffix
    (e.g. --out-tag engineered100 here matches --output-suffix _engineered100 there, both
    landing on model_metrics_report_engineered100.docx). Falls back to the untagged
    model_metrics_report.docx if that's what exists instead, or to the tagged filename (to
    be created fresh) if neither is found yet."""
    tagged = f"model_metrics_report_{fold_tag}.docx"
    bare = "model_metrics_report.docx"
    if os.path.exists(tagged):
        return tagged
    if os.path.exists(bare):
        return bare
    return tagged


def append_ood_results_to_docx(model_name, ood_summaries, docx_path, combine_signals_effective,
                                effective_fpr_map, confidence_gate=None, exclusion_note=None,
                                and_clauses_info=None, combine_min_count=1,
                                reject_classes=None, n_target_classes=7):
    """Adds an "Out-of-distribution (OOD) detection results" section to the same .docx
    report classifier_training_and_evaluation.py writes, with one table per model this
    script has been run for so far -- opens docx_path if it already exists (so results from
    separate --model runs accumulate in one document instead of overwriting each other), or
    starts a fresh document if it doesn't. Needs python-docx -- if that's missing, prints a
    warning and skips, same as the training script's own .docx step.

    combine_signals_effective is the full set of signals actually feeding the combined rule --
    novelty_low_confidence plus whichever optional --combine-signals were passed --
    effective_fpr_map gives each one's own FPR target (only used the first time this heading is
    added to a given docx_path -- if you rerun with different values under the SAME --out-tag,
    the description paragraph reflects whichever run created the section first, not this one;
    use a different --out-tag to avoid that). confidence_gate (--confidence-gate) is an
    optional float -- when given, the description also notes that a compound is rescued back
    out of the reject rule above this plain-argmax confidence. exclusion_note (from
    --exclude-formulas-csv) is an optional string -- when given, it's added as its own
    paragraph under THIS model's heading (so it shows for every model run, unlike the shared
    rule-description paragraph above, which is only written once per docx_path).
    and_clauses_info (from --and-signals/--and-fpr/--and-fpr-per-signal/--and-min-count) is an
    optional list of {"signals": [...], "fpr_map": {signal: fpr}, "min_count": int} dicts, one
    per AND-clause -- when given, the shared rule-description paragraph gets one extra sentence
    per clause describing it, same once-per-docx_path caveat as the rest of that paragraph.
    reject_classes (--reject-classes) adds a sentence saying a prediction of one of them also
    counts as caught; n_target_classes is how many structure types the false-positive rate is
    measured on (the known classes minus reject_classes)."""
    try:
        from docx import Document
    except ImportError:
        print(f"\n[warning] python-docx not installed -- skipping the OOD section of "
              f"{docx_path}. Run: pip install python-docx")
        return

    if os.path.exists(docx_path):
        doc = Document(docx_path)
    else:
        doc = Document()
        doc.add_heading("Classifier training results", level=0)
        print(f"\n[note] {docx_path} didn't exist yet -- creating it with just the OOD "
              f"section below. Run classifier_training_and_evaluation.py with a matching "
              f"--output-suffix first to also get the accuracy/correct-rate/sensitivity/"
              f"specificity tables in this same document.")

    has_ood_heading = any(
        p.style.name.startswith("Heading") and p.text == "Out-of-distribution (OOD) detection results"
        for p in doc.paragraphs
    )
    if not has_ood_heading:
        doc.add_heading("Out-of-distribution (OOD) detection results", level=1)
        signals_text = " or ".join(
            f"{s.replace('novelty_', '').replace('_', ' ')} (@ {effective_fpr_map[s]:.0%} FPR)"
            for s in combine_signals_effective)
        gate_clause = (
            f" A compound is then rescued back out of this rule if the classifier's own "
            f"predicted-class probability exceeds {confidence_gate:.0%} (--confidence-gate)."
            if confidence_gate is not None else ""
        )
        and_clause = ""
        for i, clause_info in enumerate(and_clauses_info or []):
            signals, fpr_map, min_count = clause_info["signals"], clause_info["fpr_map"], clause_info["min_count"]
            is_strict = min_count == len(signals)
            joiner = " AND " if is_strict else ", "
            text = joiner.join(
                f"{s.replace('novelty_', '').replace('_', ' ')} (@ {fpr_map[s]:.0%} FPR)"
                for s in signals)
            count_clause = "every one of" if is_strict else f"at least {min_count} of these {len(signals)}:"
            clause_num = f" (and{i + 1}_rejected)" if len(and_clauses_info) > 1 else " (and_rejected)"
            and_clause += (
                f" A compound is ALSO flagged as novel if {count_clause} {text} exceeds its own "
                f"threshold{clause_num}, even if the OR rule and any other AND-clause above "
                f"didn't fire on their own -- every clause here OR's into the same "
                f"combined_rejected (--and-signals/--and-fpr/--and-fpr-per-signal/--and-min-count)."
            )
        count_clause = ("any" if combine_min_count == 1
                        else f"at least {combine_min_count} of")
        reject_clause = (
            f" A compound is also flagged as novel whenever the classifier predicts "
            f"{' or '.join(reject_classes)} -- structure type(s) trained only as a reference "
            f"boundary, not target types (--reject-classes); the confidence gate never rescues "
            f"these."
            if reject_classes else ""
        )
        type_word = "target" if reject_classes else "trained"
        doc.add_paragraph(
            f"Combined reject rule: flags a compound as novel if {count_clause} "
            f"{len(combine_signals_effective)} signal(s) -- {signals_text} -- exceeds a "
            f"threshold calibrated to that known-compound false-positive rate (see "
            f"ood_detection_test.py, run with --combine-signals/--combine-fpr/--combine-fpr-per-"
            f"signal/--confidence-fpr/--combine-min-count); "
            f"low confidence is always included in this rule.{gate_clause}{and_clause}{reject_clause} "
            f"\"Caught\" below means flagged as novel by this rule; the false-positive rate is how "
            f"often it wrongly flags a compound that actually IS one of the {n_target_classes} "
            f"{type_word} structure types."
        )

    doc.add_heading(MODEL_DISPLAY_NAMES.get(model_name, model_name), level=2)
    if exclusion_note:
        doc.add_paragraph(exclusion_note)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for i, col in enumerate(["Test set", "Caught", "Known-compound false-positive rate"]):
        hdr_cells[i].text = col
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.font.bold = True
    for s in ood_summaries:
        cells = table.add_row().cells
        cells[0].text = s["target_name"].capitalize()
        cells[1].text = f"{s['catch_rate'] * 100:.1f}% ({s['catch_n']}/{s['catch_total']})"
        cells[2].text = f"{s['known_fpr'] * 100:.1f}% ({s['known_fpr_n']}/{s['known_fpr_total']})"
    doc.add_paragraph("")

    doc.save(docx_path)
    print(f"\nAppended {model_name} OOD results to {docx_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--min-class-size", type=int, default=30)
    parser.add_argument("--rf-max-depth", type=int, default=None,
                        help="Same option as classifier_training_and_evaluation.py -- use the same value")
    parser.add_argument("--rf-min-samples-leaf", type=int, default=1,
                        help="Same option as classifier_training_and_evaluation.py -- use the same value")
    parser.add_argument("--xgb-learning-rate", type=float, default=0.1,
                        help="Same option as classifier_training_and_evaluation.py -- use the same value")
    parser.add_argument("--xgb-max-depth", type=int, default=6,
                        help="Same option as classifier_training_and_evaluation.py -- use the same value")
    parser.add_argument("--check-against", default=None,
                        help="classifier_training_and_evaluation.py's per_compound_predictions_*.csv for the "
                             "same feature set: stops unless this run's model predicts every held-out "
                             "compound exactly as that run's --model did")
    parser.add_argument("--features-csv", default=None)
    parser.add_argument("--n-features", type=int, default=None)
    parser.add_argument("--k-neighbors", type=int, default=5,
                        help="Neighbours averaged in novelty_knn_distance (default: %(default)s).")
    parser.add_argument("--extra-k-neighbors", type=int, nargs="+", default=[],
                        help="Also save the k-nearest-neighbour distance for each of these k, as "
                             "novelty_knn_distance_k<k> columns in every output CSV (e.g. 1 2 3 10 20). "
                             "They don't enter the reject rule here; rescore_ood_sweep.py can use them "
                             "in place of novelty_knn_distance without rerunning.")
    parser.add_argument("--external-csv", default=None,
                         help="Optional: genuinely new compounds to also score (no true label needed)")
    parser.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN",
                         help="Classifier the probability-based signals are computed from (default: TabPFN)")
    parser.add_argument("--validation-split-csv", default=None,
                         help="Optional: align the known-class held-out split with the actual "
                              "REPORTED validation set (e.g. per_compound_predictions_cv15_final.csv) "
                              "instead of drawing a fresh, independent random split. Must have "
                              "'filename' and 'split' columns; rows with split=='validation' become "
                              "the held-out/calibration set here too, matched by filename against "
                              "--input. Without this, --seed controls an independent 1/3 split that "
                              "is the same SIZE as the reported validation set but not necessarily "
                              "the same compounds.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-tag", default=None,
                         help="Overrides the auto filename tag (default: input file stem) -- "
                              "use this to avoid clobbering an earlier run's output files "
                              "when rerunning with a different feature set / validation split.")
    parser.add_argument("--combine-signals", default=None,
                         help="Comma-separated subset of novelty_entropy, novelty_low_margin, "
                              "novelty_knn_distance, novelty_isolation_forest, "
                              "novelty_mahalanobis -- which of these OPTIONAL signals go into "
                              "the combined 'reject if ANY signal exceeds its own threshold' "
                              "rule, on top of novelty_low_confidence, which always feeds it "
                              "(see --confidence-fpr) and isn't one of the choices here. "
                              "Default: novelty_entropy,novelty_knn_distance (the 2-signal rule "
                              "this script settled on after empirical testing -- see the "
                              "comment above COMBINE_SIGNALS in the source for those numbers; "
                              "novelty_mahalanobis is a newer addition not yet covered by that "
                              "testing, so it's opt-in via this flag rather than in the default). "
                              "All 6 signals are always computed and individually reported "
                              "(ROC-AUC, threshold, per-compound *_flagged column) regardless of "
                              "this flag -- it only changes which of the 5 optional ones feed "
                              "combined_rejected, so you can test e.g. all 5 back in with "
                              "--combine-signals novelty_entropy,novelty_low_margin,"
                              "novelty_knn_distance,novelty_isolation_forest,novelty_mahalanobis "
                              "and compare against the default via --out-tag (use a different "
                              "tag so the two don't overwrite each other's ood_* files/.docx "
                              "section -- e.g. --out-tag engineered_dendro_5signal). Pass the "
                              "literal value 'none' to feed none of these 5 into the combined "
                              "rule, leaving just the always-on novelty_low_confidence signal.")
    parser.add_argument("--combine-fpr", type=float, default=0.05,
                         help="The known-test false-positive-rate target (as a fraction, e.g. "
                              "0.02 for 2%%) that calibrates the combined reject rule for the "
                              "OPTIONAL signals in --combine-signals -- i.e. combined_rejected "
                              "fires if any of THOSE signals exceeds the threshold that rejects "
                              "at most this fraction of real known-class held-out compounds. "
                              "Doesn't affect novelty_low_confidence, which always uses "
                              "--confidence-fpr instead (default 1%%) regardless of this value. "
                              "Default: 0.05 (5%%), this script's original target. This value is "
                              "always computed and reported even if you don't change it; "
                              "--fpr-targets below only adds MORE targets to the individual "
                              "per-signal report, it doesn't change which one drives "
                              "combined_rejected -- that's this flag. Use a different --out-tag "
                              "when you change this, same reason as --combine-signals.")
    parser.add_argument("--confidence-fpr", type=float, default=0.01,
                         help="The known-test false-positive-rate target (as a fraction, e.g. "
                              "0.01 for 1%%) for novelty_low_confidence's own reject threshold. "
                              "Independent of --combine-fpr/--combine-fpr-per-signal, which only "
                              "govern the OPTIONAL signals in --combine-signals -- "
                              "novelty_low_confidence always feeds the combined rule at this "
                              "target, regardless of what you pass to --combine-signals (you "
                              "can't turn it off). Defaults to a stricter 1%% than --combine-"
                              "fpr's 5%%, since low_confidence alone tends to be noisier than "
                              "the geometric/statistical signals at a shared target (see the "
                              "comment above COMBINE_SIGNALS in the source). Use a different "
                              "--out-tag when you change this, same reason as --combine-signals/"
                              "--combine-fpr.")
    parser.add_argument("--combine-fpr-per-signal", default=None,
                         help="Comma-separated signal:fpr overrides (e.g. "
                              "novelty_knn_distance:0.15,novelty_entropy:0.03) letting "
                              "different --combine-signals members be calibrated to DIFFERENT "
                              "known-test false-positive targets within the same combined rule, "
                              "instead of every one of them sharing --combine-fpr. A signal not "
                              "named here still falls back to --combine-fpr. Only makes sense "
                              "for signals actually in --combine-signals -- naming one that "
                              "isn't is an error, since the override would have no effect. "
                              "novelty_low_confidence isn't a valid name here either -- its FPR "
                              "target is always --confidence-fpr, since it's not part of "
                              "--combine-signals. Use a different --out-tag when you use this, "
                              "same reason as --combine-signals/--combine-fpr.")
    parser.add_argument("--combine-min-count", type=int, default=1,
                         help="How many of the OR-rule's signals (novelty_low_confidence plus "
                              "whichever --combine-signals were selected) must EACH individually "
                              "exceed their own threshold for the OR-rule to fire on a compound. "
                              "Default: 1 -- the original 'ANY signal' behavior, unchanged. Pass "
                              "e.g. 2 for an 'at least 2 of N signals agree' rule instead of just "
                              "one being enough -- e.g. --combine-signals novelty_entropy,"
                              "novelty_low_margin,novelty_knn_distance,novelty_isolation_forest,"
                              "novelty_mahalanobis --combine-fpr 0.05 --combine-min-count 2 flags "
                              "a compound novel only when at least 2 of the 6 signals (5 optional "
                              "+ confidence) individually clear their 5%% threshold, not just any "
                              "one of them. Must be between 1 and the number of signals in the "
                              "OR-rule (1 + however many --combine-signals named). Adds a "
                              "combine_signals_fired_count column to the output CSV (how many of "
                              "the OR-rule's signals fired on each compound) so you can see how "
                              "close a compound was to the threshold either way. Independent of "
                              "--and-signals -- combined_rejected is still (this OR-rule) OR (the "
                              "AND-clause, if any). Use a different --out-tag when you change "
                              "this, same reason as --combine-signals.")
    parser.add_argument("--and-signals", default=None,
                         help="One or more AND-clauses that each add a second (third, fourth...) "
                              "path into combined_rejected, ALL OR'd together with the existing "
                              "--combine-signals OR-rule -- i.e. combined_rejected fires if the "
                              "OR-rule fires, OR ANY of these AND-clauses does. A single clause is "
                              "a comma-separated subset of ALL_NOVELTY_SIGNALS (same names as "
                              "--combine-signals, but novelty_low_confidence IS a valid choice "
                              "here) that must ALL exceed their own threshold together; multiple "
                              "clauses are semicolon-separated, e.g. --and-signals 'novelty_knn_"
                              "distance,novelty_entropy;novelty_knn_distance,novelty_low_"
                              "confidence' defines TWO independent AND-clauses (knn+entropy, and "
                              "knn+low_confidence), each OR'd in on its own. --and-fpr/--and-fpr-"
                              "per-signal/--and-min-count each take a matching semicolon-"
                              "separated value per clause (or a single value to broadcast to "
                              "every clause -- see their own help text). Each clause needs at "
                              "least 2 signals to mean anything as an AND -- a single signal is "
                              "just another OR-rule member and --combine-signals already covers "
                              "that. Omit to disable (default: no AND-clause, combined_rejected "
                              "is exactly the existing OR-rule, unchanged). Adds 'and_rejected' "
                              "(true if ANY AND-clause caught this compound) plus 'and1_rejected', "
                              "'and2_rejected', ... (one per clause, 1-indexed in the order given) "
                              "columns to the output CSV. Use a different --out-tag when you use "
                              "this, same reason as --combine-signals.")
    parser.add_argument("--and-fpr", default="0.05",
                         help="Known-test FPR target(s) (as a fraction) used to calibrate each "
                              "AND-clause's signals, shared across a clause's own members unless "
                              "overridden per-signal by --and-fpr-per-signal. One value broadcasts "
                              "to every --and-signals clause; semicolon-separated values (one per "
                              "clause, e.g. '0.10;0.20' for two clauses) set them independently. "
                              "Independent of --combine-fpr/--confidence-fpr, which only govern "
                              "the existing OR-rule. Ignored if --and-signals isn't given. "
                              "Default: 0.05 (5%%).")
    parser.add_argument("--and-fpr-per-signal", default=None,
                         help="Comma-separated signal:fpr overrides within an AND-clause (e.g. "
                              "novelty_knn_distance:0.15,novelty_entropy:0.08), same syntax/rules "
                              "as --combine-fpr-per-signal. With multiple --and-signals clauses, "
                              "semicolon-separate one override group per clause (an empty group "
                              "between semicolons, e.g. ';novelty_low_confidence:0.10', means no "
                              "override for that clause) -- a single group with no semicolons "
                              "applies only to a single clause (it's an error with more than one "
                              "clause, since it wouldn't be clear which clause it targets). A "
                              "signal not named for its clause still falls back to that clause's "
                              "--and-fpr, and naming a signal not in that clause is an error.")
    parser.add_argument("--and-min-count", default=None,
                         help="How many of an AND-clause's signals must EACH individually exceed "
                              "their own threshold for that clause to fire -- relaxes it from a "
                              "strict ALL (the default: every member of that clause, same as "
                              "--combine-min-count's relationship to the OR-rule) to an 'at least "
                              "N of M' rule. One value broadcasts to every --and-signals clause; "
                              "semicolon-separated values set them independently per clause (an "
                              "empty entry between semicolons means that clause stays a strict "
                              "ALL). E.g. --and-signals 'novelty_knn_distance,novelty_entropy,"
                              "novelty_low_margin,novelty_low_confidence' --and-fpr 0.15 --and-"
                              "min-count 3 fires that AND-clause when at least 3 of those 4 "
                              "signals individually clear 15%%, not all 4. Must be between 1 and "
                              "that clause's signal count; ignored (and an error) if --and-"
                              "signals isn't given.")
    parser.add_argument("--fpr-targets", default="0.05,0.10",
                         help="Comma-separated FPR fractions to calibrate and report EVERY "
                              "signal against individually (ROC-AUC is unaffected; this just "
                              "controls which thresholds get printed/considered). Default: "
                              "0.05,0.10. --combine-fpr's value is always included even if you "
                              "don't list it here.")
    parser.add_argument("--confidence-gate", type=float, default=None,
                         help="Rescues a compound from combined_rejected when the classifier's "
                              "OWN plain-argmax confidence (plain_argmax_confidence, i.e. its "
                              "predicted-class probability) exceeds this gate -- the final rule "
                              "becomes 'combined_rejected AND plain_argmax_confidence <= gate' "
                              "instead of combined_rejected alone. Optional and separate from "
                              "novelty_low_confidence, which already always feeds "
                              "combined_rejected on its own (see --confidence-fpr) -- this gate "
                              "is a second, independent use of confidence, working in the "
                              "opposite direction (rescuing high-confidence compounds after the "
                              "fact, rather than rejecting low-confidence ones upfront). The "
                              "idea: a signal (novelty_knn_distance, novelty_isolation_forest, "
                              "novelty_mahalanobis, or even novelty_low_confidence's own "
                              "threshold on a borderline compound) can fire on a known compound "
                              "the classifier is nonetheless completely confident and correct "
                              "about -- above the gate, this trusts the classifier over those "
                              "flags and pulls that compound back out of 'novel'. Applied "
                              "identically to known-test compounds (this is what actually "
                              "reduces known-compound false positives) and to whichever target "
                              "set (novel/external) is being scored. A HIGH gate (e.g. 0.98) "
                              "only rescues compounds the model is nearly certain about; a LOW "
                              "gate (e.g. 0.5) rescues much more readily and risks pulling out "
                              "genuinely novel compounds that just happen to resemble a known "
                              "class at moderate confidence (seen with e.g. YOF(P4/NMM) being "
                              "called PbClF at 92%% confidence -- a 0.90 gate wrongly rescues it, "
                              "0.95 does not). Adds a 'gate_rescued' column to the output CSV "
                              "marking exactly which compounds the gate pulled out that the raw "
                              "combined rule would otherwise have flagged. Omit to disable "
                              "(default behavior, combined_rejected alone).")
    parser.add_argument("--exclude-formulas-csv", default=None,
                         help="Path to a polymorph-check CSV (columns formula, has_p4nmm_polymorph "
                              "and p4nmm_experimentally_observed, covering every compound in "
                              "this --external-csv) -- drops any --external-csv compound whose "
                              "formula_sum is marked has_p4nmm_polymorph there BEFORE scoring, "
                              "so it's reflected in catch rate/ROC-AUC/thresholds directly, not "
                              "just a plotting filter. These are compounds that might not "
                              "really belong in a genuinely-not-P4/nmm evaluation set, since MP "
                              "itself lists a (possibly theoretical-only) P4/nmm structure for "
                              "that composition. Only affects --external-csv, not the "
                              "within-dataset novel classes. Use a different --out-tag when you "
                              "use this, since it changes the external set being scored. The "
                              "excluded compounds aren't just dropped -- they're scored separately "
                              "against the same thresholds (see module docstring).")
    parser.add_argument("--exclude-only-experimental", action="store_true",
                         help="With --exclude-formulas-csv, only exclude formulas whose P4/nmm "
                              "polymorph is experimentally observed "
                              "(p4nmm_experimentally_observed == True), leaving theoretical-"
                              "only matches in the external set. Default: exclude any "
                              "has_p4nmm_polymorph == True formula, theoretical or not.")
    parser.add_argument("--reject-classes", default=None,
                         help="Comma-separated --input class labels (e.g. ThCr2Si2, added with "
                              "merge_reference_classes.py) that the classifier is trained on but "
                              "that aren't target structure types: a compound PREDICTED as one of "
                              "them counts as rejected -- caught, for a novel/external compound; a "
                              "false positive, for a held-out target-class compound. Their own "
                              "held-out compounds are kept out of threshold calibration and the "
                              "known-compound FPR (scored as a separate test set instead, if the "
                              "split leaves any out). Applied after --confidence-gate, so the gate "
                              "can't rescue a confident reject-class prediction. --external-csv "
                              "compounds whose composition is in a reject class's rows are set "
                              "aside and scored separately, since catching them would be "
                              "recognition, not novelty detection. Each must have at least "
                              "--min-class-size compounds. Use a different --out-tag.")
    args = parser.parse_args()

    if not (0 < args.combine_fpr < 1):
        parser.error(f"--combine-fpr must be between 0 and 1 (exclusive), got {args.combine_fpr}")
    if not (0 < args.confidence_fpr < 1):
        parser.error(f"--confidence-fpr must be between 0 and 1 (exclusive), got {args.confidence_fpr}")
    if args.exclude_only_experimental and not args.exclude_formulas_csv:
        parser.error("--exclude-only-experimental requires --exclude-formulas-csv")
    if args.confidence_gate is not None and not (0 < args.confidence_gate <= 1):
        parser.error(f"--confidence-gate must be between 0 (exclusive) and 1 (inclusive), "
                      f"got {args.confidence_gate}")

    ALL_NOVELTY_SIGNALS = ["novelty_low_confidence", "novelty_entropy", "novelty_low_margin",
                            "novelty_knn_distance", "novelty_isolation_forest",
                            "novelty_mahalanobis"]
    # novelty_low_confidence always feeds the combined rule (see --confidence-fpr) -- it isn't
    # one of the choices for --combine-signals/--combine-fpr-per-signal, which only cover the
    # other, optional 5.
    OPTIONAL_NOVELTY_SIGNALS = [s for s in ALL_NOVELTY_SIGNALS if s != "novelty_low_confidence"]
    if args.combine_signals is not None and args.combine_signals.strip().lower() == "none":
        # No OPTIONAL signal feeds the combined rule -- novelty_low_confidence still always
        # does (see COMBINE_SIGNALS_EFFECTIVE below), so this is a valid, meaningful
        # "confidence-only" mode on its own, not a special case requiring --confidence-gate.
        combine_signals = []
    elif args.combine_signals:
        combine_signals = [s.strip() for s in args.combine_signals.split(",")]
        if "novelty_low_confidence" in combine_signals:
            parser.error("novelty_low_confidence always feeds the combined rule now -- remove "
                          "it from --combine-signals and use --confidence-fpr to set its FPR "
                          "target instead.")
        unknown = [s for s in combine_signals if s not in OPTIONAL_NOVELTY_SIGNALS]
        if unknown:
            parser.error(f"--combine-signals has unrecognized signal name(s) {unknown} -- "
                         f"must be a subset of {OPTIONAL_NOVELTY_SIGNALS} (novelty_low_confidence "
                         f"is always included automatically -- see --confidence-fpr)")
    else:
        combine_signals = ["novelty_entropy", "novelty_knn_distance"]

    # Per-signal FPR overrides for the combined rule -- e.g. --combine-fpr-per-signal
    # novelty_knn_distance:0.15,novelty_entropy:0.03 calibrates those two signals to
    # DIFFERENT known-test FPR targets within the same OR-together combined rule, instead of
    # every --combine-signals member sharing one --combine-fpr value. A --combine-signals
    # member with no override here still uses --combine-fpr, so this is purely additive over
    # the old single-target behaviour.
    combine_fpr_overrides = {}
    if args.combine_fpr_per_signal:
        for part in args.combine_fpr_per_signal.split(","):
            part = part.strip()
            if ":" not in part:
                parser.error(f"--combine-fpr-per-signal entries must be signal:fpr, got {part!r}")
            sig, _, fpr_str = part.partition(":")
            sig = sig.strip()
            try:
                fpr = float(fpr_str)
            except ValueError:
                parser.error(f"--combine-fpr-per-signal has a non-numeric fpr in {part!r}")
            if sig == "novelty_low_confidence":
                parser.error("novelty_low_confidence's FPR target is set via --confidence-fpr, "
                              "not --combine-fpr-per-signal -- it's always active, independent "
                              "of --combine-signals.")
            if sig not in OPTIONAL_NOVELTY_SIGNALS:
                parser.error(f"--combine-fpr-per-signal names unrecognized signal {sig!r} -- "
                              f"must be one of {OPTIONAL_NOVELTY_SIGNALS}")
            if sig not in combine_signals:
                parser.error(f"--combine-fpr-per-signal names {sig!r}, which isn't in "
                              f"--combine-signals ({combine_signals}) -- the override would "
                              f"have no effect on the combined rule. Add it to "
                              f"--combine-signals or remove the override.")
            if not (0 < fpr < 1):
                parser.error(f"--combine-fpr-per-signal's fpr for {sig!r} must be between 0 "
                              f"and 1 (exclusive), got {fpr}")
            combine_fpr_overrides[sig] = fpr

    # --and-signals: one or more AND-together clauses that OR into combined_rejected alongside
    # the existing OR-rule above (see --and-signals help text for the worked example). Unlike
    # --combine-signals, novelty_low_confidence IS a valid member here -- these clauses don't
    # share --combine-signals' "always in the OR-rule automatically" special-casing. Each clause
    # is independent: its own signals, its own --and-fpr/--and-fpr-per-signal/--and-min-count.
    def broadcast_per_clause(raw, n_clauses, flag_name):
        """Splits a semicolon-separated --and-* value into exactly n_clauses entries -- a single
        entry (no semicolons) broadcasts to every clause, otherwise the count must match exactly
        (an empty entry between semicolons, e.g. ';foo', is a valid 'nothing for this clause')."""
        if raw is None:
            return [None] * n_clauses
        parts = raw.split(";")
        if len(parts) == 1:
            return parts * n_clauses
        if len(parts) != n_clauses:
            parser.error(f"{flag_name} has {len(parts)} semicolon-separated entr"
                         f"{'y' if len(parts) == 1 else 'ies'} but --and-signals defines "
                         f"{n_clauses} clause(s) -- give either 1 (broadcasts to every clause) "
                         f"or exactly {n_clauses} (one per clause, in order).")
        return parts

    AND_CLAUSES = []  # each: {"signals": [...], "fpr": float, "overrides": {sig: fpr}, "min_count": int}
    if args.and_signals:
        clause_specs = args.and_signals.split(";")
        n_clauses = len(clause_specs)
        fpr_parts = broadcast_per_clause(args.and_fpr, n_clauses, "--and-fpr")
        overrides_parts = broadcast_per_clause(args.and_fpr_per_signal, n_clauses, "--and-fpr-per-signal")
        mincount_parts = broadcast_per_clause(args.and_min_count, n_clauses, "--and-min-count")

        for i, spec in enumerate(clause_specs):
            clause_label = f"--and-signals clause {i + 1}" if n_clauses > 1 else "--and-signals"
            signals = [s.strip() for s in spec.split(",")]
            unknown = [s for s in signals if s not in ALL_NOVELTY_SIGNALS]
            if unknown:
                parser.error(f"{clause_label} has unrecognized signal name(s) {unknown} -- must "
                             f"be a subset of {ALL_NOVELTY_SIGNALS}")
            if len(signals) < 2:
                parser.error(f"{clause_label} has only {len(signals)} signal(s) -- an AND clause "
                             f"needs at least 2 to mean anything (a single signal is just "
                             f"another OR-rule member; use --combine-signals for that instead).")

            try:
                fpr = float(fpr_parts[i])
            except (TypeError, ValueError):
                parser.error(f"--and-fpr entry {fpr_parts[i]!r} ({clause_label}) isn't a number")
            if not (0 < fpr < 1):
                parser.error(f"--and-fpr entry for {clause_label} must be between 0 and 1 "
                             f"(exclusive), got {fpr}")

            overrides = {}
            if overrides_parts[i]:
                for part in overrides_parts[i].split(","):
                    part = part.strip()
                    if ":" not in part:
                        parser.error(f"--and-fpr-per-signal entries must be signal:fpr, got "
                                     f"{part!r} ({clause_label})")
                    sig, _, fpr_str = part.partition(":")
                    sig = sig.strip()
                    try:
                        override_fpr = float(fpr_str)
                    except ValueError:
                        parser.error(f"--and-fpr-per-signal has a non-numeric fpr in {part!r} "
                                     f"({clause_label})")
                    if sig not in signals:
                        parser.error(f"--and-fpr-per-signal names {sig!r} for {clause_label}, "
                                     f"which isn't in that clause's signals ({signals}) -- the "
                                     f"override would have no effect.")
                    if not (0 < override_fpr < 1):
                        parser.error(f"--and-fpr-per-signal's fpr for {sig!r} ({clause_label}) "
                                     f"must be between 0 and 1 (exclusive), got {override_fpr}")
                    overrides[sig] = override_fpr

            min_count_raw = mincount_parts[i]
            if min_count_raw:
                try:
                    min_count = int(min_count_raw)
                except ValueError:
                    parser.error(f"--and-min-count entry {min_count_raw!r} ({clause_label}) "
                                 f"isn't an integer")
                if not (1 <= min_count <= len(signals)):
                    parser.error(f"--and-min-count entry for {clause_label} must be between 1 "
                                 f"and {len(signals)} (that clause's signal count), got "
                                 f"{min_count}")
            else:
                min_count = len(signals)  # strict AND, the default

            AND_CLAUSES.append({"signals": signals, "fpr": fpr, "overrides": overrides,
                                 "min_count": min_count})
    else:
        for flag_name, val in [("--and-fpr-per-signal", args.and_fpr_per_signal),
                               ("--and-min-count", args.and_min_count)]:
            if val:
                parser.error(f"{flag_name} was given without --and-signals -- it has nothing to "
                             f"apply to.")

    def and_clause_effective_fpr(clause, col):
        return clause["overrides"].get(col, clause["fpr"])

    try:
        FPR_TARGETS = sorted(set(float(x.strip()) for x in args.fpr_targets.split(",")) |
                              {and_clause_effective_fpr(c, s) for c in AND_CLAUSES for s in c["signals"]} |
                              {args.combine_fpr, args.confidence_fpr} | set(combine_fpr_overrides.values()))
    except ValueError:
        parser.error(f"--fpr-targets must be comma-separated numbers, got {args.fpr_targets!r}")
    if any(not (0 < f < 1) for f in FPR_TARGETS):
        parser.error(f"--fpr-targets must all be between 0 and 1 (exclusive), got {args.fpr_targets}")

    RANDOM_STATE = args.seed

    df = pd.read_csv(args.input)
    # Element-combination lookup for the element_combo_in_original_dataset column compute_signals
    # adds below -- every distinct element SET (order-independent, ignoring stoichiometry) that
    # appears anywhere in --input, known or novel class alike. "elements" is pipe-delimited
    # (e.g. "Bi|O|I"), matching every other script in this project that reads it.
    known_element_combos = (
        {frozenset(str(e).split("|")) for e in df["elements"].dropna()}
        if "elements" in df.columns else set()
    )
    counts = df["folder"].value_counts()
    known_classes = counts[counts >= args.min_class_size].index.tolist()
    novel_classes = counts[counts < args.min_class_size].index.tolist()
    known_df = df[df["folder"].isin(known_classes)].reset_index(drop=True)
    novel_df = df[df["folder"].isin(novel_classes)].reset_index(drop=True)
    print(f"Known classes: {len(known_classes)} types, {len(known_df)} compounds")
    print(f"Novel classes: {len(novel_classes)} types, {len(novel_df)} compounds\n")

    REJECT_CLASSES = ([c.strip() for c in args.reject_classes.split(",") if c.strip()]
                      if args.reject_classes else [])
    not_known = [c for c in REJECT_CLASSES if c not in known_classes]
    if not_known:
        sizes = {c: int(counts.get(c, 0)) for c in not_known}
        parser.error(f"--reject-classes {not_known} aren't trained classes in --input (compound "
                     f"counts: {sizes}; each needs >= --min-class-size {args.min_class_size}). "
                     f"Known classes: {known_classes}")
    target_classes = [c for c in known_classes if c not in REJECT_CLASSES]
    if REJECT_CLASSES:
        if not target_classes:
            parser.error("--reject-classes names every known class -- nothing left to calibrate on.")
        print(f"Reject classes (trained, but a prediction of one counts as rejected): "
              f"{REJECT_CLASSES}")
        print(f"Target classes (calibrate thresholds and define the known-compound FPR): "
              f"{len(target_classes)} types\n")

    X = known_df.drop(columns=[c for c in META_COLS if c in known_df.columns])
    y = known_df["folder"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = le.classes_
    n_classes = len(class_names)

    if args.validation_split_csv:
        is_val = validation_mask(known_df, y_enc, args.validation_split_csv)
        X_train, X_test = X.loc[~is_val], X.loc[is_val]
        y_train_enc, y_test_enc = y_enc[~is_val], y_enc[is_val]
    else:
        X_train, X_test, y_train_enc, y_test_enc = train_test_split(
            X, y_enc, test_size=TEST_SIZE, stratify=y_enc, random_state=RANDOM_STATE
        )
    all_nan_cols = X_train.columns[X_train.isna().all()]
    usable_cols = [c for c in X.columns if c not in all_nan_cols]

    if args.features_csv:
        final_features = read_feature_list(args.features_csv, args.n_features)
        missing = [f for f in final_features if f not in usable_cols]
        if missing:
            raise SystemExit(f"{len(missing)} feature(s) in --features-csv aren't usable descriptor columns of --input (metadata such as n_elements is never a feature) "
                             f"(e.g. {missing[:5]}) -- use the --input the model-training run used.")
    else:
        final_features = usable_cols
    print(f"Using {len(final_features)} features\n")

    X_train = X_train[usable_cols]
    X_test = X_test[usable_cols]
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=usable_cols, index=X_train.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=usable_cols, index=X_test.index)

    print(f"Fitting {args.model}...")
    models = get_models(RANDOM_STATE, rf_max_depth=args.rf_max_depth,
                        rf_min_samples_leaf=args.rf_min_samples_leaf,
                        xgb_learning_rate=args.xgb_learning_rate, xgb_max_depth=args.xgb_max_depth)
    if args.model not in models:
        raise SystemExit(f"{args.model} couldn't be built (see the warning above).")
    final_model = fit_model(args.model, models[args.model], X_train_imp[final_features], y_train_enc)
    test_pred = final_model.predict_proba(X_test_imp[final_features]).argmax(axis=1)
    print(f"Known-class held-out accuracy (plain argmax): {(test_pred == y_test_enc).mean():.4f}\n")
    if args.check_against:
        check_against_training_run(args.check_against, args.model, known_df.loc[X_test.index, "filename"].values,
                                   class_names[test_pred])

    # ---- Feature-space novelty detectors, fit on scaled TRAINING descriptors only ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp[final_features])
    extra_k = sorted(k for k in set(args.extra_k_neighbors) if k != args.k_neighbors)
    if any(k < 1 or k > len(X_train_scaled) for k in extra_k + [args.k_neighbors]):
        parser.error(f"--k-neighbors/--extra-k-neighbors must be between 1 and the number of training "
                     f"compounds ({len(X_train_scaled)})")
    nn_model = NearestNeighbors(n_neighbors=max([args.k_neighbors] + extra_k)).fit(X_train_scaled)
    iso_forest = IsolationForest(n_estimators=200, random_state=RANDOM_STATE).fit(X_train_scaled)

    # novelty_mahalanobis: distance to the nearest known class's centroid, using ONE pooled
    # (shared) within-class covariance across all known classes rather than a separate
    # covariance per class -- a single class can have as few as --min-class-size (default 30)
    # training compounds, nowhere near enough to invert a full covariance over --n-features
    # (often 100-200) descriptors. LedoitWolf shrinkage keeps the pooled estimate
    # well-conditioned even so (a plain empirical covariance would likely be near-singular
    # here), and its .precision_ gives the inverse covariance directly, skipping a separate,
    # numerically dicier matrix inversion step.
    class_centroids = {}
    centered_rows = []
    for cls_idx in np.unique(y_train_enc):
        mask = y_train_enc == cls_idx
        centroid = X_train_scaled[mask].mean(axis=0)
        class_centroids[cls_idx] = centroid
        centered_rows.append(X_train_scaled[mask] - centroid)
    maha_precision = LedoitWolf().fit(np.vstack(centered_rows)).precision_
    maha_centroids = np.vstack([class_centroids[c] for c in sorted(class_centroids)])

    def mahalanobis_to_nearest_centroid(Xt_scaled):
        """Per row, the minimum Mahalanobis distance (pooled within-class covariance) to any
        known class's centroid -- same 'how novel is this, regardless of which class it's
        nearest to' spirit as the knn_distance/isolation_forest signals above, just a
        covariance-aware geometry instead of raw Euclidean/tree-partition distance. Loops over
        the (small, fixed) number of known classes rather than building one big 3D tensor --
        plenty fast at these row/class counts, and easier to follow."""
        dists = np.empty((Xt_scaled.shape[0], maha_centroids.shape[0]))
        for i, centroid in enumerate(maha_centroids):
            diff = Xt_scaled - centroid
            dists[:, i] = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", diff, maha_precision, diff), 0, None))
        return dists.min(axis=1)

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
        knn_dist, _ = nn_model.kneighbors(Xt_scaled)  # sorted nearest first
        knn_mean_dist = knn_dist[:, :args.k_neighbors].mean(axis=1)
        iso_anomaly = -iso_forest.decision_function(Xt_scaled)  # flip sign: higher = more anomalous
        maha_dist = mahalanobis_to_nearest_centroid(Xt_scaled)

        if "elements" in target_df.columns:
            elements_col = target_df["elements"]
            element_combo_seen = elements_col.apply(
                lambda e: frozenset(str(e).split("|")) in known_element_combos if pd.notna(e) else False
            ).values
        else:
            elements_col, element_combo_seen = np.nan, np.nan

        # Every class's probability, plus (with --reject-classes) novelty_reference_proba: the
        # summed probability of the reject classes. Saved for rescore_ood_sweep.py and
        # reference_proba_scan.py; not part of this script's own reject rule.
        extra = {f"proba_{c}": proba[:, i] for i, c in enumerate(class_names)}
        if REJECT_CLASSES:
            extra["novelty_reference_proba"] = proba[:, np.isin(class_names, REJECT_CLASSES)].sum(axis=1)
        return pd.DataFrame({
            "filename": target_df["filename"].values if "filename" in target_df.columns else np.nan,
            "formula_sum": target_df["formula_sum"].values if "formula_sum" in target_df.columns else np.nan,
            "elements": elements_col.values if hasattr(elements_col, "values") else elements_col,
            "element_combo_in_original_dataset": element_combo_seen,
            "true_folder": target_df["folder"].values if "folder" in target_df.columns else "unknown",
            "plain_argmax_label": class_names[np.argmax(proba, axis=1)],
            "plain_argmax_confidence": plain_conf,
            "novelty_low_confidence": 1 - plain_conf,
            "novelty_entropy": entropy,
            "novelty_low_margin": 1 - margin,
            "novelty_knn_distance": knn_mean_dist,
            "novelty_isolation_forest": iso_anomaly,
            "novelty_mahalanobis": maha_dist,
            **{f"novelty_knn_distance_k{k}": knn_dist[:, :k].mean(axis=1) for k in extra_k},
            **extra,
        })

    # X_test/X_train have already had META_COLS (including "elements") dropped for the feature
    # matrix -- reattach "elements" from known_df (same index) so known_test_signals gets the
    # element_combo_in_original_dataset column too, same as every other compute_signals() call.
    # --reject-classes: only held-out TARGET-class compounds calibrate thresholds and define the
    # known-compound FPR. Held-out reject-class compounds (if the split left any out) are
    # scored separately further down, as their own test set.
    is_target_test = ~np.isin(class_names[y_test_enc], REJECT_CLASSES)
    X_test_target = X_test.loc[is_target_test]
    X_test_reject = X_test.loc[~is_target_test]
    known_test_extra = {"folder": "_known_test_"}
    if "elements" in known_df.columns:
        known_test_extra["elements"] = known_df.loc[X_test_target.index, "elements"]
    known_test_signals = compute_signals(X_test_target.assign(**known_test_extra))
    known_test_signals["reject_class_predicted"] = (
        known_test_signals["plain_argmax_label"].isin(REJECT_CLASSES).values)
    if "filename" in known_df.columns:
        known_test_signals["filename"] = known_df.loc[X_test_target.index, "filename"].values
    # Each known-test compound's final verdict under the rule (the same whichever target set is
    # scored, since every threshold is calibrated on known_test_signals) -- saved as
    # combined_rejected in the known-test CSV, so verdicts from several models can be combined.
    known_verdict = {}
    novel_signals = compute_signals(novel_df) if len(novel_df) else None

    novelty_cols = ALL_NOVELTY_SIGNALS
    # novelty_low_confidence always feeds the combined reject rule (see --confidence-fpr,
    # independent of this flag). Of the other 5, by default (no --combine-signals) only
    # novelty_entropy + novelty_knn_distance additionally feed it. The remaining three are
    # still always computed and reported (ROC-AUC, own threshold, per-compound flag) for
    # reference/plotting either way -- --combine-signals only changes which of THOSE OR
    # together into combined_rejected alongside novelty_low_confidence. Earlier empirical
    # testing (seed 42, RandomForest/XGBoost/TabPFN, an earlier/smaller external set) is why
    # Default optional signals: entropy + knn_distance. In testing, isolation forest added
    # nearly as many false positives as genuine catches, and low_confidence/low_margin added
    # few unique catches on top of these two. Use --combine-signals to test other sets.
    COMBINE_SIGNALS = combine_signals
    # The full set that actually ORs together into combined_rejected: novelty_low_confidence
    # always, plus whichever optional signals --combine-signals selected. COMBINE_SIGNALS
    # itself stays as just the optional part (e.g. for the .docx description ordering).
    COMBINE_SIGNALS_EFFECTIVE = ["novelty_low_confidence"] + COMBINE_SIGNALS

    if not (1 <= args.combine_min_count <= len(COMBINE_SIGNALS_EFFECTIVE)):
        parser.error(f"--combine-min-count must be between 1 and {len(COMBINE_SIGNALS_EFFECTIVE)} "
                     f"(the number of signals in the OR-rule: novelty_low_confidence + "
                     f"{len(COMBINE_SIGNALS)} from --combine-signals), got {args.combine_min_count}")

    fold_tag = args.out_tag or Path(args.input).stem

    def effective_fpr(col):
        """This signal's own FPR target for the combined rule. novelty_low_confidence always
        uses --confidence-fpr, independent of the rest; everything else uses
        combine_fpr_overrides[col] if --combine-fpr-per-signal named it, otherwise the shared
        --combine-fpr."""
        if col == "novelty_low_confidence":
            return args.confidence_fpr
        return combine_fpr_overrides.get(col, args.combine_fpr)

    def evaluate_against_known_test(target_signals, target_name, out_path, thresholds_out=None):
        """Calibrates each signal's reject threshold on known_test_signals (never on
        target_signals itself), reports catch rate at FPR_TARGETS, applies the combined rule
        (over COMBINE_SIGNALS_EFFECTIVE -- novelty_low_confidence always, plus whichever
        optional signals --combine-signals selected), adds a combined_rejected
        column, and saves target_signals to out_path. Shared by both the within-dataset
        novel-class set and the --external-csv set so they get identical, honest treatment --
        calibrate on legitimate data, measure catch rate on data you know isn't. Returns a
        small summary dict (catch rate and known-test false-positive rate, with counts) used
        to add this run's numbers to model_metrics_report.docx.

        Also records, per signal (including ones excluded from the combined rule, for
        reference), the exact --combine-fpr threshold used and a boolean "<signal>_flagged"
        column on target_signals showing whether THAT SPECIFIC signal crossed its threshold
        for each compound -- so a plot can show exactly which signal(s) drove each rejection,
        not just the final combined_rejected verdict."""
        print(f"=== Signal separation: known-test vs. {target_name} ===")
        # Per-signal masks for the OR-rule (COMBINE_SIGNALS_EFFECTIVE) -- populated in the
        # FPR_TARGETS loop below (each signal's own threshold, at its own effective_fpr), then
        # combined by COUNT (>= --combine-min-count, default 1 -- i.e. plain OR) once all of
        # them are in hand, rather than OR'd in directly, so --combine-min-count > 1 ("at least
        # N of these signals must agree") is just a stricter count threshold on the same masks.
        combine_target_masks = {}
        combine_known_masks = {}
        # Per-signal masks for each optional --and-signals clause -- one dict per AND_CLAUSES
        # entry, populated in the FPR_TARGETS loop below (each clause member's own threshold, at
        # that clause's own and_clause_effective_fpr), then combined by count (>= that clause's
        # min_count) once all of a clause's members are in hand.
        and_target_masks = [{} for _ in AND_CLAUSES]
        and_known_masks = [{} for _ in AND_CLAUSES]
        # One row per signal, one column per FPR_TARGETS value (threshold_Xpct_fpr) --
        # every FPR_TARGETS threshold gets its own column, not just each signal's "effective"
        # (combined-rule) one.
        threshold_rows = {col: {"signal": col, "in_combined_rule": col in COMBINE_SIGNALS_EFFECTIVE,
                                 "effective_fpr_target": effective_fpr(col)}
                           for col in novelty_cols}

        for col in novelty_cols:
            y_true = np.concatenate([np.zeros(len(known_test_signals)), np.ones(len(target_signals))])
            y_score = np.concatenate([known_test_signals[col].values, target_signals[col].values])
            auc = roc_auc_score(y_true, y_score)
            threshold_rows[col]["roc_auc"] = auc
            print(f"\n{col}: ROC-AUC (separating known-test from {target_name}) = {auc:.3f} "
                  f"(0.5 = no separation, 1.0 = perfect)"
                  + ("" if col in COMBINE_SIGNALS_EFFECTIVE else "  [excluded from combined rule]"))
            for fpr in FPR_TARGETS:
                threshold = np.percentile(known_test_signals[col], 100 * (1 - fpr))
                actual_fpr = (known_test_signals[col] > threshold).mean()
                tpr = (target_signals[col] > threshold).mean()
                print(f"  threshold calibrated for {fpr:.0%} FPR on known-test "
                      f"(actual: {actual_fpr:.1%}): catches {tpr:.1%} of {target_name}")
                threshold_rows[col][f"threshold_{fpr * 100:g}pct_fpr"] = threshold
                threshold_rows[col][f"actual_fpr_{fpr * 100:g}pct_fpr"] = actual_fpr
                threshold_rows[col][f"catch_rate_{fpr * 100:g}pct_fpr"] = tpr
                if math.isclose(fpr, effective_fpr(col), rel_tol=1e-9, abs_tol=1e-12):
                    flag = target_signals[col] > threshold
                    target_signals[f"{col}_flagged"] = flag.values
                    if col in COMBINE_SIGNALS_EFFECTIVE:
                        combine_target_masks[col] = flag
                        combine_known_masks[col] = known_test_signals[col] > threshold
                for i, clause in enumerate(AND_CLAUSES):
                    if col in clause["signals"] and math.isclose(
                            fpr, and_clause_effective_fpr(clause, col), rel_tol=1e-9, abs_tol=1e-12):
                        # A signal can be in COMBINE_SIGNALS_EFFECTIVE and/or several AND_CLAUSES
                        # at different FPR targets (e.g. entropy @ 2% for the OR-rule, @ 10% for
                        # clause 1, @ 20% for clause 2) -- each is a second, independent
                        # threshold/flag for the SAME signal, not a conflict with the "_flagged"
                        # column above (tied to effective_fpr(), not this clause's own FPR).
                        and_flag = target_signals[col] > threshold
                        clause_suffix = f"and{i + 1}" if len(AND_CLAUSES) > 1 else "and"
                        target_signals[f"{col}_{clause_suffix}_flagged"] = and_flag.values
                        and_target_masks[i][col] = and_flag
                        and_known_masks[i][col] = known_test_signals[col] > threshold

        # novelty_low_confidence always feeds this count above (it's in COMBINE_SIGNALS_EFFECTIVE
        # unconditionally), so there's always at least one active signal here -- no more special-
        # cased "--combine-signals none needs --confidence-gate" branch. combine_target_count/
        # combine_known_count is how many of COMBINE_SIGNALS_EFFECTIVE fired on each compound;
        # combined_target_flag/combined_known_flag is that count reaching --combine-min-count
        # (default 1, i.e. plain "ANY signal" OR -- count-based combining with a threshold of 1
        # IS an OR, so this doesn't change default behavior at all).
        combine_target_count = pd.concat(combine_target_masks, axis=1).sum(axis=1)
        combine_known_count = pd.concat(combine_known_masks, axis=1).sum(axis=1)
        combined_target_flag = combine_target_count >= args.combine_min_count
        combined_known_flag = combine_known_count >= args.combine_min_count

        gate_rescued = pd.Series(False, index=target_signals.index)
        rule_desc = ", ".join(f"{s} @ {effective_fpr(s):.0%}" for s in COMBINE_SIGNALS_EFFECTIVE)
        count_desc = ("ANY signal exceeds" if args.combine_min_count == 1
                      else f"at least {args.combine_min_count} of these signals exceed")
        print(f"\n=== OR-rule{' (clause 1)' if AND_CLAUSES else ''}: reject if {count_desc} {rule_desc} ===")
        print(f"Catches {combined_target_flag.mean():.1%} of {target_name} "
              f"({combined_target_flag.sum()}/{len(target_signals)})")
        print(f"False-positive rate on known-test compounds: {combined_known_flag.mean():.1%} "
              f"({combined_known_flag.sum()}/{len(known_test_signals)}) "
              f"-- note this is higher than any single signal's own FPR target since OR-ing "
              f"detectors compounds false positives")

        # Each --and-signals clause ORs into the same combined_rejected as the OR-rule above --
        # by default a strict AND within the clause (every member has to individually exceed ITS
        # OWN threshold, from and_target_masks/and_known_masks populated per-signal above),
        # relaxed to an "at least min_count of them" count threshold when that clause's --and-
        # min-count entry is given (min_count == len(signals) is exactly a strict AND -- same
        # count-vs-.all() equivalence as the OR-rule's --combine-min-count above). Clauses are
        # independent of each other and all OR into the same final combined_rejected.
        # and_clause_target_flags[i]/and_clause_known_flags[i] is clause i's own verdict;
        # and_target_flag/and_known_flag is the union (ANY clause fired) -- and_rejected/
        # and{i}_rejected record these (always added, all-False when --and-signals isn't used).
        and_clause_target_flags = []
        and_clause_known_flags = []
        and_clause_target_counts = []
        for i, clause in enumerate(AND_CLAUSES):
            clause_target_count = pd.concat(and_target_masks[i], axis=1).sum(axis=1)
            clause_known_count = pd.concat(and_known_masks[i], axis=1).sum(axis=1)
            clause_target_flag = clause_target_count >= clause["min_count"]
            clause_known_flag = clause_known_count >= clause["min_count"]
            and_clause_target_flags.append(clause_target_flag)
            and_clause_known_flags.append(clause_known_flag)
            and_clause_target_counts.append(clause_target_count)

            clause_label = f"AND-clause {i + 1} (clause {i + 2})" if len(AND_CLAUSES) > 1 else "AND-clause (clause 2)"
            joiner = " AND " if clause["min_count"] == len(clause["signals"]) else ", "
            rule_text = joiner.join(f"{s} @ {and_clause_effective_fpr(clause, s):.0%}" for s in clause["signals"])
            count_text = ("ALL of" if clause["min_count"] == len(clause["signals"])
                          else f"at least {clause['min_count']} of these {len(clause['signals'])}:")
            print(f"\n=== {clause_label}: reject if {count_text} {rule_text} ===")
            print(f"Catches {clause_target_flag.mean():.1%} of {target_name} "
                  f"({clause_target_flag.sum()}/{len(target_signals)})")
            print(f"False-positive rate on known-test compounds: {clause_known_flag.mean():.1%} "
                  f"({clause_known_flag.sum()}/{len(known_test_signals)})")

        and_target_flag = pd.Series(False, index=target_signals.index)
        and_known_flag = pd.Series(False, index=known_test_signals.index)
        if AND_CLAUSES:
            for flag in and_clause_target_flags:
                and_target_flag = and_target_flag | flag
            for flag in and_clause_known_flags:
                and_known_flag = and_known_flag | flag

            combined_target_flag = combined_target_flag | and_target_flag
            combined_known_flag = combined_known_flag | and_known_flag
            clause_names = ["OR-rule"] + [
                f"AND-clause {i + 1}" if len(AND_CLAUSES) > 1 else "AND-clause"
                for i in range(len(AND_CLAUSES))
            ]
            print(f"\n=== Combined rule: {' OR '.join(clause_names)} ===")
            print(f"Catches {combined_target_flag.mean():.1%} of {target_name} "
                  f"({combined_target_flag.sum()}/{len(target_signals)})")
            print(f"False-positive rate on known-test compounds: {combined_known_flag.mean():.1%} "
                  f"({combined_known_flag.sum()}/{len(known_test_signals)})")

        # --confidence-gate: pull a compound back out of the reject bucket if the classifier's
        # own plain-argmax confidence exceeds the gate -- trust the classifier over whichever
        # signal(s) above (including novelty_low_confidence itself, on a borderline compound)
        # fired anyway. Applied to both target_signals (what we're scoring) and
        # known_test_signals (this is what actually lowers the known-FPR) using the exact same
        # rule. gate_rescued marks compounds the raw combined rule flagged that the gate then
        # pulled back out, so you can inspect exactly what it changed.
        if args.confidence_gate is not None:
            pre_gate_target_flag = combined_target_flag.copy()
            confident_enough_target = target_signals["plain_argmax_confidence"] > args.confidence_gate
            confident_enough_known = known_test_signals["plain_argmax_confidence"] > args.confidence_gate
            combined_target_flag = combined_target_flag & ~confident_enough_target
            combined_known_flag = combined_known_flag & ~confident_enough_known
            gate_rescued = pre_gate_target_flag & ~combined_target_flag
            print(f"\n=== Confidence gate: rescue if plain_argmax_confidence > "
                  f"{args.confidence_gate:.0%} ===")
            print(f"Rescued {gate_rescued.sum()} of {target_name} that the raw combined rule "
                  f"flagged ({gate_rescued.sum()}/{pre_gate_target_flag.sum()} of its catches)")
            print(f"After gating: catches {combined_target_flag.mean():.1%} of {target_name} "
                  f"({combined_target_flag.sum()}/{len(target_signals)})")
            print(f"After gating: false-positive rate on known-test compounds: "
                  f"{combined_known_flag.mean():.1%} ({combined_known_flag.sum()}/"
                  f"{len(known_test_signals)})")

        # --reject-classes: a prediction of a reject class is itself a rejection. Applied after
        # the confidence gate, so a confident reject-class prediction is never rescued.
        reject_class_target = target_signals["plain_argmax_label"].isin(REJECT_CLASSES)
        if REJECT_CLASSES:
            reject_class_known = known_test_signals["reject_class_predicted"]
            newly_caught = reject_class_target & ~combined_target_flag
            newly_fp = reject_class_known & ~combined_known_flag
            combined_target_flag = combined_target_flag | reject_class_target
            combined_known_flag = combined_known_flag | reject_class_known
            print(f"\n=== Reject classes: also reject if predicted {' or '.join(REJECT_CLASSES)} ===")
            print(f"Predicted a reject class: {reject_class_target.sum()}/{len(target_signals)} of "
                  f"{target_name} ({newly_caught.sum()} not already rejected by the signals); "
                  f"{reject_class_known.sum()}/{len(known_test_signals)} known-test compounds "
                  f"({newly_fp.sum()} extra false positives)")
            print(f"Final: catches {combined_target_flag.mean():.1%} of {target_name} "
                  f"({combined_target_flag.sum()}/{len(target_signals)})")
            print(f"Final: false-positive rate on known-test compounds: "
                  f"{combined_known_flag.mean():.1%} ({combined_known_flag.sum()}/"
                  f"{len(known_test_signals)})")

        known_verdict["combined_rejected"] = combined_known_flag.values
        target_signals["combine_signals_fired_count"] = combine_target_count.values
        target_signals["combined_rejected"] = combined_target_flag.values
        # Per-clause columns (and1_rejected, and2_rejected, ... -- 1-indexed) plus the aggregate
        # and_rejected (True if ANY AND-clause caught this compound). With exactly one clause,
        # and1_rejected and and_rejected are identical -- both are still written for consistency.
        for i, (clause_flag, clause_count) in enumerate(zip(and_clause_target_flags, and_clause_target_counts)):
            target_signals[f"and{i + 1}_rejected"] = clause_flag.values
            target_signals[f"and{i + 1}_signals_fired_count"] = clause_count.values
        target_signals["and_rejected"] = and_target_flag.values
        target_signals["gate_rescued"] = gate_rescued.values
        target_signals["reject_class_predicted"] = reject_class_target.values
        target_signals.to_csv(out_path, index=False)
        print(f"\nSaved {out_path}\n")

        if thresholds_out:
            pd.DataFrame(list(threshold_rows.values())).to_csv(thresholds_out, index=False)
            print(f"Saved {thresholds_out}\n")

        return {
            "target_name": target_name,
            "catch_rate": float(combined_target_flag.mean()),
            "catch_n": int(combined_target_flag.sum()),
            "catch_total": int(len(target_signals)),
            "known_fpr": float(combined_known_flag.mean()),
            "known_fpr_n": int(combined_known_flag.sum()),
            "known_fpr_total": int(len(known_test_signals)),
        }

    model_tag = f"_{args.model}" if args.model != "RandomForest" else ""

    known_test_out = f"ood_known_test_signals_{fold_tag}{model_tag}_seed{args.seed}.csv"

    ood_summaries = []

    if novel_signals is not None and len(novel_signals):
        out = f"ood_detection_results_{fold_tag}{model_tag}_seed{args.seed}.csv"
        thresh_out = f"ood_thresholds_novel_{fold_tag}{model_tag}_seed{args.seed}.csv"
        ood_summaries.append(evaluate_against_known_test(novel_signals, "novel compounds", out, thresh_out))

    if len(X_test_reject):
        reject_extra = {"folder": class_names[y_test_enc[~is_target_test]]}
        for col in ["formula_sum", "elements"]:
            if col in known_df.columns:
                reject_extra[col] = known_df.loc[X_test_reject.index, col]
        heldout_reject_signals = compute_signals(X_test_reject.assign(**reject_extra))
        out = f"ood_detection_heldout_reject_{fold_tag}{model_tag}_seed{args.seed}.csv"
        ood_summaries.append(evaluate_against_known_test(
            heldout_reject_signals, "held-out reject-class compounds", out))
    elif REJECT_CLASSES:
        print("[note] No held-out reject-class compounds to score -- the split put all of them "
              "in training (expected with a --validation-split-csv from before they were added).\n")

    exclusion_note = None
    if args.external_csv:
        ext_df = pd.read_csv(args.external_csv)
        poly_confirmed_df = None
        if args.exclude_formulas_csv:
            if "formula_sum" not in ext_df.columns:
                raise SystemExit(f"--exclude-formulas-csv needs a formula_sum column in "
                                  f"--external-csv ({args.external_csv}) to match against -- "
                                  f"none found.")
            poly = pd.read_csv(args.exclude_formulas_csv)
            poly_col = "p4nmm_experimentally_observed" if args.exclude_only_experimental else "has_p4nmm_polymorph"
            if poly_col not in poly.columns:
                raise SystemExit(f"--exclude-formulas-csv ({args.exclude_formulas_csv}) has no "
                                  f"{poly_col!r} column -- is this a polymorph-check file?")
            exclude_formulas = set(poly.loc[poly[poly_col] == True, "formula"])  # noqa: E712
            before = len(ext_df)
            poly_confirmed_df = ext_df[ext_df["formula_sum"].isin(exclude_formulas)].reset_index(drop=True)
            ext_df = ext_df[~ext_df["formula_sum"].isin(exclude_formulas)].reset_index(drop=True)
            removed = before - len(ext_df)
            basis = "experimentally observed only" if args.exclude_only_experimental else "theoretical or experimental"
            print(f"Excluded {removed}/{before} --external-csv compound(s) belonging to "
                  f"{len(exclude_formulas)} formula(s) flagged has_p4nmm_polymorph in "
                  f"{args.exclude_formulas_csv} ({basis})\n")
            exclusion_note = (
                f"{removed} compound(s) were excluded from the external/MP set before scoring "
                f"(formulas with a real P4/nmm polymorph in Materials Project, {basis} -- see "
                f"--exclude-formulas-csv, {os.path.basename(args.exclude_formulas_csv)}). They're "
                f"scored separately below instead of just being dropped."
            )
        # --reject-classes: an external compound whose composition is already in a reject
        # class's rows in --input would be "caught" by recognition, not novelty detection --
        # set aside and scored separately, whenever --external-csv was put together.
        reject_overlap_df = None
        if REJECT_CLASSES:
            if "formula_sum" not in ext_df.columns:
                raise SystemExit(f"--reject-classes needs a formula_sum column in --external-csv "
                                  f"({args.external_csv}) to check it against the reject classes' "
                                  f"compositions -- none found.")
            reject_keys = set(known_df.loc[known_df["folder"].isin(REJECT_CLASSES), "formula_sum"]
                              .apply(composition_key).dropna())
            in_reject = ext_df["formula_sum"].apply(composition_key).isin(reject_keys)
            reject_overlap_df = ext_df[in_reject].reset_index(drop=True)
            ext_df = ext_df[~in_reject].reset_index(drop=True)
            print(f"Set aside {len(reject_overlap_df)} --external-csv compound(s) whose composition "
                  f"is in a --reject-classes class in --input -- scored separately.\n")
            if len(reject_overlap_df):
                overlap_note = (
                    f"{len(reject_overlap_df)} compound(s) were excluded from the external/MP set "
                    f"because their composition is in the {'/'.join(REJECT_CLASSES)} training data "
                    f"(--reject-classes). They're scored separately below instead of just being "
                    f"dropped.")
                exclusion_note = f"{exclusion_note} {overlap_note}" if exclusion_note else overlap_note
        ext_signals = compute_signals(ext_df)
        ext_out = f"ood_detection_external_{fold_tag}{model_tag}_seed{args.seed}.csv"
        thresh_out = f"ood_thresholds_external_{fold_tag}{model_tag}_seed{args.seed}.csv"
        ood_summaries.append(evaluate_against_known_test(ext_signals, "external compounds", ext_out, thresh_out))

        if poly_confirmed_df is not None and len(poly_confirmed_df):
            poly_signals = compute_signals(poly_confirmed_df)
            poly_out = f"ood_detection_external_p4nmmpoly_{fold_tag}{model_tag}_seed{args.seed}.csv"
            poly_thresh_out = f"ood_thresholds_external_p4nmmpoly_{fold_tag}{model_tag}_seed{args.seed}.csv"
            ood_summaries.append(evaluate_against_known_test(
                poly_signals, "external compounds (confirmed p4/nmm polymorph)", poly_out, poly_thresh_out))
            print(f"Scored the {len(poly_confirmed_df)} excluded compound(s) separately against "
                  f"the same known-test thresholds -- see {poly_out} for each one's "
                  f"plain_argmax_label/confidence and whether the combined rule still flags it "
                  f"as novel.\n")
        elif args.exclude_formulas_csv:
            print("[note] --exclude-formulas-csv was given but none of --external-csv's "
                  "compounds matched an excluded formula -- nothing to score separately.\n")

        if reject_overlap_df is not None and len(reject_overlap_df):
            overlap_out = f"ood_detection_external_rejectoverlap_{fold_tag}{model_tag}_seed{args.seed}.csv"
            ood_summaries.append(evaluate_against_known_test(
                compute_signals(reject_overlap_df),
                "external compounds (composition in reject-class training data)", overlap_out))

    if known_verdict:
        known_test_signals["combined_rejected"] = known_verdict["combined_rejected"]
    known_test_signals.to_csv(known_test_out, index=False)
    print(f"Saved {known_test_out} (the known-class held-out signal distribution used to "
          f"calibrate every threshold, with each compound's combined_rejected verdict)\n")

    if ood_summaries:
        docx_path = resolve_docx_path(fold_tag)
        effective_fpr_map = {s: effective_fpr(s) for s in COMBINE_SIGNALS_EFFECTIVE}
        and_clauses_info = [
            {"signals": clause["signals"],
             "fpr_map": {s: and_clause_effective_fpr(clause, s) for s in clause["signals"]},
             "min_count": clause["min_count"]}
            for clause in AND_CLAUSES
        ] or None
        append_ood_results_to_docx(args.model, ood_summaries, docx_path, COMBINE_SIGNALS_EFFECTIVE,
                                    effective_fpr_map, args.confidence_gate, exclusion_note,
                                    and_clauses_info, args.combine_min_count,
                                    REJECT_CLASSES, len(target_classes))


if __name__ == "__main__":
    main()
