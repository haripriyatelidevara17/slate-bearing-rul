"""
load_ims_data.py

WHAT THIS FILE DOES:
Converts the REAL NASA IMS bearing dataset (raw ASCII vibration files) into
the same CSV format that generate_synthetic_data.py produces, so train.py
can be run UNCHANGED on real data. This is a template -- you'll need to
point RAW_DATA_DIR at wherever you unzip the dataset (see README.md for the
download link and instructions).

DATASET LAYOUT (once downloaded and unzipped):
Each "Set" (e.g. "1st_test", "2nd_test", "3rd_test") is a folder containing
thousands of small text files, one per snapshot, named by timestamp, e.g.:
    2003.10.22.12.06.24
Each file is a plain text table where each column is one accelerometer
channel and each row is one sample point (20,480 rows for Set 1 & 2 style
files, 20,480 or 32,768 depending on set).

WHAT THIS SCRIPT DOES WITH THAT:
    1. Lists all snapshot files in chronological order (the filenames sort
       correctly as strings since they're timestamp-formatted).
    2. Reads each snapshot, extracts features (via features.py) for ONE
       chosen channel (one bearing).
    3. Bins consecutive snapshots into "domains" (time steps t) -- e.g.
       every 10 snapshots = 1 domain, so each domain has multiple samples
       (matching the paper's D_t = {multiple samples at one time}).
    4. Builds a regression target y = Remaining Useful Life (RUL): the
       number of snapshots remaining until the LAST file in the folder
       (a simple, standard proxy for "time until failure").
    5. Writes data/ims_domains.csv in the same schema as the synthetic data.

NOTE: This script is provided as a working template -- it has NOT been run
against the actual dataset in this environment (the dataset must be
downloaded manually, see README.md), so double check column counts / file
formats against whichever Set you download, since formats differ slightly
between Set 1 (8 channels) and Sets 2 & 3 (4 channels).
"""

import os
import glob
import numpy as np
import pandas as pd

import sys
sys.path.append(os.path.dirname(__file__))
from features import extract_features, FEATURE_NAMES

RAW_DATA_DIR = os.path.join("data", "raw", "1st_test")  # <-- point this at your unzipped folder
CHANNEL_INDEX = 0        # which accelerometer column to use (0-indexed)
SNAPSHOTS_PER_DOMAIN = 10  # how many consecutive snapshot files = one domain
OUT_PATH = os.path.join("data", "ims_domains.csv")


def load_snapshot_files(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "*")))
    if not files:
        raise FileNotFoundError(
            f"No files found in {raw_dir}. Did you download and unzip the "
            f"dataset there? See README.md for the download link."
        )
    return files


def main():
    files = load_snapshot_files(RAW_DATA_DIR)
    n_files = len(files)
    print(f"Found {n_files} snapshot files in {RAW_DATA_DIR}")

    rows = []
    for file_idx, fpath in enumerate(files):
        raw = np.loadtxt(fpath)  # shape: (num_samples, num_channels)
        signal = raw[:, CHANNEL_INDEX]
        feats = extract_features(signal)

        rul = n_files - file_idx  # snapshots remaining until failure
        domain_t = file_idx // SNAPSHOTS_PER_DOMAIN

        row = {"t": domain_t, "sample_idx": file_idx}
        for i, name in enumerate(FEATURE_NAMES):
            row[f"x{i}"] = feats[name]
        row["y"] = rul
        rows.append(row)

        if file_idx % 200 == 0:
            print(f"  processed {file_idx}/{n_files}")

    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows across {df['t'].nunique()} domains to {OUT_PATH}")


if __name__ == "__main__":
    main()
