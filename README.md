# P4/nmm structure-type prediction

Machine-learning pipeline for predicting new layered compounds in space group *P*4/*nmm*.
Elemental-property descriptors are built from known crystal structures; a classifier
(TabPFN by default) assigns a composition to one of the trained structure types; an
out-of-distribution (OOD) test rejects compositions unlike the training data; and the
accepted candidates are built, relaxed with a machine-learned interatomic potential and
screened for stability.

| Stage | Folder | What it does |
|---|---|---|
| 1 | `data_preparation/` | CIFs → descriptor matrix, deduplicated, with a fixed train/held-out split |
| 2 | `feature_selection/` | Boruta screening, then a final feature list |
| 3 | `model_training/` | Trains and evaluates the classifier |
| 4 | `ood_detection/` | Calibrates the reject rule on known compounds, tests it on external ones |
| 5 | `predicting_structures/` | Generates, scores, shortlists and relaxes candidate compositions |

## Data

No data are included. The known structures come from the ICSD, whose licence does not
allow redistribution, so you need your own CIFs: one flat folder, each CIF carrying its
`_chemical_name_structure_type` tag. Steps that query Materials Project (stage 4
external compounds, stage 5 checks and hull energies) need a free API key, set as
`MP_API_KEY`.

## Installation

```
conda create -n p4nmm python=3.11 -y
conda activate p4nmm
pip install -r requirements.txt
```

- **TabPFN:** the first run opens a browser to ux.priorlabs.ai to accept the licence. On a
  headless machine, accept it there, copy an API key from the Account page and
  `export TABPFN_TOKEN=<key>`.
- **macOS (Apple Silicon):** if XGBoost fails to load (`libomp.dylib`), replace it with
  the conda-forge build (`pip uninstall xgboost -y && conda install -c conda-forge py-xgboost -y`).
  If TabPFN then aborts with `OMP: Error #15`, `export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`.

## Defaults

- **Element ordering scale:** sites are ranked into roles A–E, and candidate ranges are
  set, using the Glawe et al. modified Pettifor scale. `--mendeleev-scale pettifor` or
  `mendeleev` switches scale; use the same choice in `build_reference2.py`,
  `assign_roles.py` and every `predicting_structures/` script. The scale's values are
  stored in the `mendeleev_number` descriptor column.
- **Classifier:** TabPFN. `--model`/`--models` also accept `RandomForest` and `XGBoost`.

## Usage

Run every script from a separate workspace folder (outputs are written to the current
directory), with `REPO` pointing at this repository:

```
export REPO=/path/to/this/repo
cd /path/to/workspace
```

Every script documents its options with `--help`.

### 1. Data preparation

```
python3 $REPO/data_preparation/scan.py --cif-root all_cifs --output cif_scan.csv
python3 $REPO/data_preparation/build_reference2.py --output-dir .
python3 $REPO/data_preparation/assign_roles.py --scan-csv cif_scan.csv --output compounds_with_roles.csv
python3 $REPO/data_preparation/build_final_csv.py --roles-csv compounds_with_roles.csv \
    --element-table element_reference_values.csv --output ternary_plus_ml_matrix.csv
python3 $REPO/data_preparation/dedup_dataset.py --input ternary_plus_ml_matrix.csv \
    --cif-root all_cifs --output ternary_plus_ml_matrix_dedup.csv
python3 $REPO/data_preparation/make_split.py --input ternary_plus_ml_matrix_dedup.csv --output split.csv
```

`scan.py` flags disorder and counts crystallographic positions; `assign_roles.py` ranks
each compound's positions into roles A–E; `build_final_csv.py` turns roles into the
pairwise-engineered descriptors; `dedup_dataset.py` keeps one entry per formula
(closest to ambient conditions, then most recent, then lowest ICSD code); `make_split.py`
holds out a stratified third of each structure type. Pass `--validation-split-csv split.csv`
to every later script so the held-out compounds never take part in feature selection.
`build_raw_only_matrix.py` makes the smaller, non-engineered descriptor set.

### 2. Feature selection

```
python3 $REPO/feature_selection/boruta_check.py --input ternary_plus_ml_matrix_dedup.csv \
    --all-columns --validation-split-csv split.csv
python3 $REPO/feature_selection/permutation_importance_check.py --input ternary_plus_ml_matrix_dedup.csv \
    --boruta-csv boruta_results_all_columns.csv --all-columns --validation-split-csv split.csv
python3 $REPO/feature_selection/select_features.py --feature-space engineered --method dendrogram \
    --input ternary_plus_ml_matrix_dedup.csv --boruta-csv boruta_results_all_columns.csv \
    --n-features 100 --validation-split-csv split.csv
```

`--method` is `dendrogram` (one feature per correlated cluster), `hybrid` (cluster, then
keep the best permutation-ranked member), `permutation` or `gini_permutation`; the
output is named `top_features_<space>_<method>[_<n>].csv`. Use `--raw-only` /
`--feature-space raw` with the raw matrix instead.

### 3. Model training

```
python3 $REPO/model_training/classifier_training_and_evaluation.py --input ternary_plus_ml_matrix_dedup.csv \
    --load-top-features top_features_engineered_dendro_100.csv --n-features 100 \
    --validation-split-csv split.csv --output-suffix _engineered_dendro100
```

Writes `model_metrics_report*.docx` (accuracy and per-structure-type sensitivity and
specificity), per-compound predictions and cross-validation scores.
`compare_model_results.py` ranks several runs by cross-validated accuracy;
`split_sweep.py` repeats stages 2–3 over several train/held-out splits.

### 4. OOD detection

Fetch external Materials Project compounds and convert them with the stage 1 scripts
(one subfolder per CIF, so each is its own class):

```
python3 $REPO/data_preparation/fetch_mp_structures.py --elements-csv ternary_plus_ml_matrix_dedup.csv \
    --exclude-compositions-from ternary_plus_ml_matrix_dedup.csv --output-dir mp_structures --limit 1000
mkdir -p mp_external_root
for f in mp_structures/*.cif; do b="$(basename "$f" .cif)"; mkdir -p "mp_external_root/$b"; cp "$f" "mp_external_root/$b/"; done
python3 $REPO/data_preparation/scan.py --cif-root mp_external_root --label-source folder --output mp_external_scan.csv
python3 $REPO/data_preparation/assign_roles.py --scan-csv mp_external_scan.csv --output mp_external_with_roles.csv
python3 $REPO/data_preparation/build_final_csv.py --roles-csv mp_external_with_roles.csv \
    --element-table element_reference_values.csv --output mp_external_ml_matrix.csv
```

Then calibrate and test the reject rule:

```
python3 $REPO/ood_detection/ood_detection_test.py --input ternary_plus_ml_matrix_dedup.csv \
    --features-csv top_features_engineered_dendro_100.csv --n-features 100 \
    --validation-split-csv split.csv --external-csv mp_external_ml_matrix.csv \
    --seed 42 --out-tag engineered_dendro100
```

Thresholds are calibrated on the held-out known compounds at a target false-positive
rate (`--combine-fpr`, default 5%); the catch rate is measured on the external
compounds. `ood_sweep.py`, `rescore_ood_sweep.py` and `search_ood_rules.py` evaluate reject
rules across the splits of a `split_sweep.py` run.

### 5. Predicting structures

```
python3 $REPO/predicting_structures/generate_candidates.py --repo $REPO --n-elements 3 \
    --patterns known --output candidate_3element_roles.csv
python3 $REPO/data_preparation/build_final_csv.py --roles-csv candidate_3element_roles.csv \
    --element-table element_reference_values.csv --output candidate_3element_ml_matrix.csv
python3 $REPO/ood_detection/ood_detection_test.py <stage 4 options> \
    --external-csv candidate_3element_ml_matrix.csv --out-tag cand3
python3 $REPO/predicting_structures/build_shortlist.py --external ood_detection_external_cand3_TabPFN_seed42.csv \
    --roles candidate_3element_roles.csv --cif-scan cif_scan.csv --output shortlist_3element.csv
python3 $REPO/predicting_structures/check_candidates_against_mp.py --input shortlist_3element.csv \
    --output mp_existence_check.csv --new-only
python3 $REPO/predicting_structures/mlip_relax_candidates.py --repo $REPO --cif-root all_cifs \
    --known-matrix ternary_plus_ml_matrix_dedup.csv --benchmark-per-class 10
python3 $REPO/predicting_structures/mlip_relax_candidates.py --repo $REPO --cif-root all_cifs \
    --known-matrix ternary_plus_ml_matrix_dedup.csv --candidates candidates.csv --n-elements 3
```

`--candidates` takes a CSV with `formula_sum` and `predicted_structure_type` columns.

`generate_candidates.py` keeps compositions whose elements fall within the role ranges of
known compounds and labels each with a confidence tier. `mlip_relax_candidates.py` builds
each candidate from CIFs of its predicted type, relaxes it with MACE-MATPES-r2SCAN-0 by
default, and reports energy above the hull and the square-net geometry (a, c, d_sq,
d_nn); the benchmark run rebuilds known compounds to set a stability cut-off.

## Licence

MIT — see `LICENSE`.

## Citation

If you use this code, please cite: L. Rawlings and R. Palgrave, *Machine-learning
prediction of new P4/nmm layered compounds and their properties*,
https://github.com/lanalanalana3/p4-nmm_structure_type_prediction.

Methods used: TabPFN (Hollmann *et al.*, *Nature* 2025, 637, 319); Boruta (Kursa and
Rudnicki, *J. Stat. Softw.* 2010, 36, 1); conditional permutation importance (Strobl *et
al.*, *BMC Bioinformatics* 2008, 9, 307); modified Pettifor scale (Glawe *et al.*, *New J.
Phys.* 2016, 18, 093011); MACE (Batatia *et al.*, *NeurIPS* 2022) with MatPES (Kaplan *et
al.*, arXiv:2503.04070); Materials Project (Jain *et al.*, *APL Mater.* 2013, 1, 011002).
