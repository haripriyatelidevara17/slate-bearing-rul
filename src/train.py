"""
train.py

WHAT THIS FILE DOES (this is the "main" script -- the one you actually run):
    1. Loads a CSV of features (one row per sample, with a "t" column saying
       which time step/domain it belongs to).
    2. Splits each time step's data into train/test.
    3. Trains SLATE-lite (Section: SLATE-lite training loop below).
    4. Trains the three baselines for comparison.
    5. Evaluates every method's test error PER TIME STEP.
    6. Saves a comparison plot to results/comparison.png -- this is the
       plot you'd put in your README / LinkedIn post.

HOW TO RUN:
    # first, from the project root:
    python src/generate_synthetic_data.py     # makes data/synthetic_domains.csv
    python src/train.py                       # trains everything, makes the plot

Once you've swapped in real data (see load_ims_data.py), you run the exact
same train.py unchanged, just pointing DATA_PATH at the real features CSV --
that's the whole point of keeping data loading separate from modeling.
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from slate_lite import SlateLite
from baselines import (
    run_per_step_retrained,
    run_rolling_finetune,
    run_static_pooled,
)

DATA_PATH = os.path.join("data", "synthetic_domains.csv")
RESULTS_DIR = "results"
TRAIN_FRACTION = 0.7  # per-domain train/test split


def load_domains(csv_path):
    """
    Reads the CSV and groups rows by time step t.
    Returns two lists of (X, y) tensors: one for training, one for testing,
    plus the input dimension (how many x columns there are).
    """
    df = pd.read_csv(csv_path)
    x_cols = [c for c in df.columns if c.startswith("x")]
    input_dim = len(x_cols)

    train_domains, test_domains = [], []
    for t, group in df.groupby("t"):
        X = torch.tensor(group[x_cols].values, dtype=torch.float32)
        y = torch.tensor(group["y"].values, dtype=torch.float32)
        n = len(X)
        n_train = max(1, int(n * TRAIN_FRACTION))
        idx = torch.randperm(n)
        train_idx, test_idx = idx[:n_train], idx[n_train:]
        train_domains.append((X[train_idx], y[train_idx]))
        test_domains.append((X[test_idx], y[test_idx]) if len(test_idx) > 0
                             else (X[train_idx], y[train_idx]))
    return train_domains, test_domains, input_dim


def train_slate_lite(train_domains, input_dim, hidden_dim=4, output_dim=1,
                      G=5, k=10, epochs=800, lr=0.02, ar1_weight=1.0):
    """
    The SLATE-lite training loop -- this is the direct analogue of Eq. (3)
    in the paper: minimize prediction error across ALL domains simultaneously
    PLUS the AR(1) smoothness penalty, in one joint optimization.
    """
    T = len(train_domains)
    model = SlateLite(input_dim, hidden_dim, output_dim, T=T, G=G, k=k)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(epochs):
        opt.zero_grad()
        data_loss = 0.0
        for t_idx, (X, y) in enumerate(train_domains):
            pred = model(X, t_idx).squeeze(-1)
            data_loss = data_loss + loss_fn(pred, y)
        reg_loss = model.ar1_loss()
        total_loss = data_loss + ar1_weight * reg_loss
        total_loss.backward()
        opt.step()

        if epoch % 200 == 0:
            print(f"  [SLATE-lite] epoch {epoch:4d}  data_loss={data_loss.item():.4f}  "
                  f"ar1_loss={reg_loss.item():.4f}")

    return model


def evaluate_slate_lite(model, test_domains):
    errors = []
    with torch.no_grad():
        for t_idx, (X, y) in enumerate(test_domains):
            pred = model(X, t_idx).squeeze(-1)
            mse = torch.mean((pred - y) ** 2).item()
            errors.append(mse)
    return errors


def evaluate_models_per_step(models, test_domains):
    errors = []
    with torch.no_grad():
        for m, (X, y) in zip(models, test_domains):
            pred = m(X).squeeze(-1)
            mse = torch.mean((pred - y) ** 2).item()
            errors.append(mse)
    return errors


def main():
    print(f"Loading data from {DATA_PATH} ...")
    train_domains, test_domains, input_dim = load_domains(DATA_PATH)
    T = len(train_domains)
    print(f"Loaded T={T} domains, input_dim={input_dim}")

    print("\nTraining SLATE-lite (joint, all domains at once)...")
    slate_model = train_slate_lite(train_domains, input_dim)
    slate_errors = evaluate_slate_lite(slate_model, test_domains)

    print("\nTraining baseline: per-step retrained...")
    per_step_models = run_per_step_retrained(train_domains, input_dim, 4, 1)
    per_step_errors = evaluate_models_per_step(per_step_models, test_domains)

    print("\nTraining baseline: rolling fine-tune...")
    rolling_models = run_rolling_finetune(train_domains, input_dim, 4, 1)
    rolling_errors = evaluate_models_per_step(rolling_models, test_domains)

    print("\nTraining baseline: static pooled...")
    static_models = run_static_pooled(train_domains, input_dim, 4, 1)
    static_errors = evaluate_models_per_step(static_models, test_domains)

    # ---- summary ----
    print("\n=== Mean test MSE across all T domains ===")
    print(f"SLATE-lite       : {np.mean(slate_errors):.4f}")
    print(f"Per-step retrain : {np.mean(per_step_errors):.4f}")
    print(f"Rolling fine-tune: {np.mean(rolling_errors):.4f}")
    print(f"Static pooled    : {np.mean(static_errors):.4f}")

    # ---- plot: error per time step for every method ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.plot(slate_errors, label="SLATE-lite", linewidth=2)
    plt.plot(per_step_errors, label="Per-step retrained", alpha=0.7)
    plt.plot(rolling_errors, label="Rolling fine-tune", alpha=0.7)
    plt.plot(static_errors, label="Static pooled", alpha=0.7)
    plt.xlabel("Time step (domain)")
    plt.ylabel("Test MSE")
    plt.title("SLATE-lite vs. baselines across drifting domains")
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "comparison.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved comparison plot to {out_path}")


if __name__ == "__main__":
    main()
