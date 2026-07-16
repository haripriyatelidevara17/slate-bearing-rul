"""
features.py

WHAT THIS FILE DOES:
Turns one raw vibration "snapshot" (a short burst of accelerometer readings,
e.g. 20,480 numbers sampled at 20kHz for the NASA IMS dataset) into a small
handful of numbers that summarize its condition. This is standard vibration
analysis / condition-monitoring practice -- these are the same features an
EE would compute by hand when looking at a bearing health report.

WHY WE DO THIS:
The raw signal is 20,480 numbers long -- far too much and far too noisy to
feed straight into a tiny model as-is. Instead we compute a few well-known
summary statistics per snapshot. These become the model's input x_t. As the
bearing degrades, these numbers drift upward/change shape -- that drift is
exactly the "concept drift" SLATE is built to track.
"""

import numpy as np


def extract_features(signal: np.ndarray) -> dict:
    """
    Compute standard time-domain vibration features from one raw snapshot.

    Parameters
    ----------
    signal : 1-D numpy array of raw accelerometer readings for one snapshot.

    Returns
    -------
    dict of feature_name -> value
    """
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()  # remove DC offset

    rms = np.sqrt(np.mean(x ** 2))                     # overall vibration energy
    peak = np.max(np.abs(x))                           # largest single spike
    peak_to_peak = np.max(x) - np.min(x)                # full swing of the signal
    std = np.std(x)
    kurtosis = np.mean((x - x.mean()) ** 4) / (std ** 4 + 1e-12)   # "spikiness";
    # rises sharply when a bearing starts developing impact-like defects
    skewness = np.mean((x - x.mean()) ** 3) / (std ** 3 + 1e-12)  # asymmetry
    crest_factor = peak / (rms + 1e-12)                 # peak vs. average energy;
    # a classic early-warning indicator in bearing diagnostics

    return {
        "rms": rms,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "kurtosis": kurtosis,
        "skewness": skewness,
        "crest_factor": crest_factor,
    }


FEATURE_NAMES = ["rms", "peak", "peak_to_peak", "kurtosis", "skewness", "crest_factor"]


def features_to_vector(feat_dict: dict) -> np.ndarray:
    """Convert the feature dict into a fixed-order numpy vector (model input)."""
    return np.array([feat_dict[name] for name in FEATURE_NAMES], dtype=np.float32)
