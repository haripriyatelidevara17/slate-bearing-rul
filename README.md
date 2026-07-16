# SLATE-lite: Tracking Bearing Degradation as a Smooth Parameter Trajectory


access at : https://haripriyatelidevara17.github.io/slate-bearing-rul/

A from-scratch, simplified implementation of **SLATE** (Smooth Latent
Adaptive Trajectory Estimator) applied to bearing run-to-failure vibration
data, comparing it against standard baselines (per-step retraining, rolling
fine-tune, static pooling).

## The idea in one paragraph

As a bearing wears out, the statistical relationship between its vibration
signature and its true health state **drifts smoothly over time** — this is
a textbook case of *concept drift*. Instead of retraining a fresh model at
every point in the bearing's life (noisy, since each snapshot alone is
sparse data) or training one static model that ignores the wear process
entirely (inaccurate), this project fits **one smooth trajectory through
weight space** that tracks how the model should change as the bearing
degrades — the SLATE idea from Cai et al.-style temporal domain
generalization research, reimplemented here in ~250 lines of PyTorch.

## Project structure

```
slate-bearing-rul/
├── README.md                     <- you are here
├── requirements.txt               <- pip install -r requirements.txt
├── data/
│   └── (synthetic_domains.csv / ims_domains.csv get created here)
├── results/
│   └── (comparison.png gets saved here after training)
└── src/
    ├── generate_synthetic_data.py <- makes fake data to test the pipeline
    ├── features.py                <- turns raw vibration -> feature vector
    ├── load_ims_data.py            <- turns REAL dataset -> feature CSV
    ├── slate_lite.py               <- the actual SLATE model
    ├── baselines.py                <- the 3 comparison methods
    └── train.py                    <- run this: trains everything + plots
```

## How to run it (synthetic data first — no download needed)

```bash
pip install -r requirements.txt
cd src
python generate_synthetic_data.py   # creates data/synthetic_domains.csv
python train.py                     # trains SLATE-lite + 3 baselines, saves results/comparison.png
```

This should finish in under a minute on a laptop CPU and print a mean test
MSE for each method — SLATE-lite should come out ahead of all three
baselines, since the synthetic data is deliberately built with small
samples-per-domain, the regime where SLATE's advantage is strongest.

## Getting the real dataset

**Dataset: NASA IMS Bearing Data Set** (Center for Intelligent Maintenance
Systems, University of Cincinnati / NASA Ames Prognostics Data Repository).

- Official source: NASA Prognostics Center of Excellence Data Set
  Repository — https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
  (look for "Bearing Data Set")
- Easier mirror: Kaggle — https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset

**Yes, you have to download it yourself** — it's hosted on NASA's own file
server / Kaggle, both of which require going through their normal
site/download flow (not something that can be auto-fetched into this
project). It's free, no special access request needed, just an account for
the Kaggle mirror if you use that route.

What you're downloading: 3 zipped folders (`1st_test`, `2nd_test`,
`3rd_test`), each containing thousands of small ASCII text files — one file
per ~10-minute vibration snapshot, for a shaft with 4 bearings, run
continuously until one bearing fails. Unzip whichever set you want into
`data/raw/1st_test/` (or `2nd_test`, `3rd_test`), matching the path at the
top of `load_ims_data.py`, then run:

```bash
python src/load_ims_data.py   # creates data/ims_domains.csv
```

and edit `DATA_PATH` at the top of `train.py` to point at `ims_domains.csv`
instead of the synthetic file. Nothing else in `train.py`, `slate_lite.py`,
or `baselines.py` needs to change — that's the reason data-loading is kept
in its own file, separate from the model.

## What "domains" means for this dataset

Each bearing's run-to-failure test is one long time series of ~1000-4000
snapshots. We bin consecutive snapshots into domains (default: every 10
snapshots = one domain), so each domain has a handful of samples, matching
the paper's setup where each time step has its own small dataset D_t. The
target `y` used here is Remaining Useful Life (RUL) — how many snapshots are
left until the recorded failure — a standard target in bearing prognostics
research.

## Result to expect / what to put in your writeup

`results/comparison.png` plots test error over time for every method. The
plot to highlight: SLATE-lite's error should stay lower and more stable
across time steps than per-step retraining, especially early in the
bearing's life when you have the fewest samples per domain — this mirrors
Figure 2 / Section IV-C of the original SLATE paper (small-sample regime).

## Credit / inspiration

This project reimplements ideas from a 2026 SLATE-style paper on temporal
domain generalization via smooth low-rank parameter trajectories, applied
here to a new domain (bearing prognostics) not covered in the original
work.
