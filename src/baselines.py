"""
baselines.py

WHAT THIS FILE DOES:
Implements the three comparison methods used throughout the SLATE paper, so
your results have something honest to be compared against. Without
baselines, "my model got 0.02 MSE" means nothing -- you need to show it's
better than the obvious simpler alternatives.

    - PerStepMLP:    a fresh, independently-trained tiny network for EACH
                      time step. No information shared across time at all.
    - rolling fine-tune: same architecture, but each new time step's model
                      STARTS from the previous step's trained weights,
                      instead of starting from scratch.
    - static pooled: ONE model trained on ALL time steps' data mixed
                      together, completely ignoring which time step is which.
"""

import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    """A plain, ordinary neural network -- this is what "backbone" means.
    Same shape as SLATE-lite's generated network, but here the weights are
    normal trainable nn.Linear parameters (nothing generated/dynamic)."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_one_model(model, X, y, epochs=200, lr=0.01):
    """Simple full-batch gradient descent training loop for a TinyMLP."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred.squeeze(-1), y)
        loss.backward()
        opt.step()
    return model


def run_per_step_retrained(domains, input_dim, hidden_dim, output_dim, epochs=200):
    """Train ONE separate model per time step, from scratch every time."""
    models = []
    for (X, y) in domains:
        m = TinyMLP(input_dim, hidden_dim, output_dim)
        train_one_model(m, X, y, epochs=epochs)
        models.append(m)
    return models


def run_rolling_finetune(domains, input_dim, hidden_dim, output_dim, epochs=60):
    """Warm-start each time step's model from the previous step's weights."""
    models = []
    prev_model = TinyMLP(input_dim, hidden_dim, output_dim)
    for (X, y) in domains:
        m = TinyMLP(input_dim, hidden_dim, output_dim)
        m.load_state_dict(prev_model.state_dict())  # inherit previous weights
        train_one_model(m, X, y, epochs=epochs)
        models.append(m)
        prev_model = m
    return models


def run_static_pooled(domains, input_dim, hidden_dim, output_dim, epochs=300):
    """Train ONE model on every domain's data pooled together, time ignored."""
    all_X = torch.cat([X for X, y in domains], dim=0)
    all_y = torch.cat([y for X, y in domains], dim=0)
    m = TinyMLP(input_dim, hidden_dim, output_dim)
    train_one_model(m, all_X, all_y, epochs=epochs)
    return [m for _ in domains]  # same model reused as "prediction" for every t
