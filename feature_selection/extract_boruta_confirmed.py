"""
extract_boruta_confirmed.py

Pulls just the Boruta-CONFIRMED features out of boruta_check.py's raw output (which lists
every column in the pool -- confirmed, tentative, and rejected -- side by side with a
boruta_verdict column) into a clean features CSV that ood_detection_test.py's
pick_feature_list() will use correctly: a "feature" column plus a "selected_top_n" column
(all True here, since this IS the full confirmed set, not a further-reduced top-N cut).

Passing boruta_results.csv straight to --features-csv without this step would silently
include the REJECTED features too, since pick_feature_list() only filters on selected_top_n
and falls back to using every row in the file when that column is missing (which
boruta_check.py's own output never has).

Only "confirmed" rows are kept -- "tentative" is excluded, matching boruta_check.py's own
n_confirmed count (which also only counts "confirmed", not "confirmed" + "tentative").

Usage:
    python3 extract_boruta_confirmed.py --input boruta_results.csv \\
        --output top_features_engineered_borutaconfirmed_full.csv
    python3 extract_boruta_confirmed.py --input boruta_results_raw_only.csv \\
        --output top_features_raw_borutaconfirmed_full.csv
"""
import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="boruta_check.py's raw output (e.g. boruta_results.csv or "
                              "boruta_results_raw_only.csv) -- every column in the pool, "
                              "with a boruta_verdict column marking confirmed/tentative/rejected.")
    parser.add_argument("--output", required=True,
                         help="Where to save the confirmed-only features CSV, ready for "
                              "ood_detection_test.py's --features-csv (no --n-features needed "
                              "-- the selected_top_n column here already marks the full "
                              "confirmed set).")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    missing = {"feature", "boruta_verdict"} - set(df.columns)
    if missing:
        raise SystemExit(f"{args.input} is missing column(s) {sorted(missing)} -- doesn't look "
                          f"like boruta_check.py's output. Found columns: {list(df.columns)}")

    confirmed = df[df["boruta_verdict"] == "confirmed"][["feature"]].reset_index(drop=True)
    if confirmed.empty:
        raise SystemExit(f"No rows with boruta_verdict == 'confirmed' in {args.input} -- "
                          f"verdict counts were: {df['boruta_verdict'].value_counts().to_dict()}")
    confirmed["selected_top_n"] = True
    confirmed.to_csv(args.output, index=False)
    print(f"Saved {args.output} ({len(confirmed)} Boruta-confirmed features, out of "
          f"{len(df)} total in the pool)")


if __name__ == "__main__":
    main()
