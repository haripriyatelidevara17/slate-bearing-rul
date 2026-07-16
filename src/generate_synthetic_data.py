"""
generate_synthetic_data.py

WHAT THIS FILE DOES:
Creates a FAKE bearing degradation dataset that looks statistically similar
to what you'd get from real vibration data -- without needing to download
anything. Run this first.

WHY THIS EXISTS (and why "synthetic data" is a completely normal step):
When you're building a new model architecture, you don't want your first
debugging session to also involve a 3GB real dataset with messy file
formats. Standard ML practice is: build a small synthetic version of the
problem with a KNOWN ground truth, get your code fully working and your
plots looking sane on that, THEN swap in the real data loader (see
load_ims_data.py) without touching any of the model code. If something
breaks with real data, you already know your model itself isn't the bug.

WHAT THE FAKE DATA LOOKS LIKE:
We simulate T "domains" (time windows across a run-to-failure test).
For each domain t we generate N_t samples of a feature vector x, and a
target y that is a NON-STATIONARY function of x -- the true relationship
between x and y smoothly rotates/shifts as t increases, mimicking how a
bearing's failure signature evolves as it degrades. This gives us
something with the SAME core property as the real dataset (smooth concept
drift over time) so the SLATE machinery has something real to chew on.

OUTPUT:
Writes data/synthetic_domains.csv with columns:
    t, sample_idx, x0, x1, x2, x3, y
"""

import numpy as np
import pandas as pd
import os

RNG = np.random.default_rng(42)

T = 100          # number of time steps ("domains"), like the paper's T
N_PER_STEP = 30  # samples per domain -- deliberately smallish, like sparse
                 # real-world snapshots, so SLATE's data-efficiency advantage
                 # (Section IV-C of the paper) actually shows up
INPUT_DIM = 4    # size of feature vector x (in the real project this would
                 # be your extracted vibration features, e.g. rms/kurtosis/etc.)


def true_beta(t: float, T: int) -> np.ndarray:
    """
    The TRUE (hidden) rule generating y from x at time t.
    beta(t) is a unit vector that rotates smoothly within the first two
    input dimensions as t goes from 0 to T, monotonic drift (no repeating
    cycle) -- mirrors the paper's Section IV-D "monotonic drift" experiment,
    and mirrors a bearing that just gets worse and worse, never resets.
    """
    angle = (t / T) * (np.pi / 2)  # rotate 0 -> 90 degrees over the run
    beta = np.zeros(INPUT_DIM)
    beta[0] = np.cos(angle)
    beta[1] = np.sin(angle)
    return beta


def generate():
    rows = []
    for t in range(T):
        beta = true_beta(t, T)
        X = RNG.normal(size=(N_PER_STEP, INPUT_DIM))
        noise = RNG.normal(scale=0.1, size=N_PER_STEP)
        y = X @ beta + noise
        for i in range(N_PER_STEP):
            row = {"t": t, "sample_idx": i}
            for d in range(INPUT_DIM):
                row[f"x{d}"] = X[i, d]
            row["y"] = y[i]
            rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "synthetic_domains.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows across T={T} domains to {out_path}")


if __name__ == "__main__":
    generate()
