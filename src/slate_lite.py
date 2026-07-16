"""
slate_lite.py

WHAT THIS FILE DOES:
This is the actual SLATE model. It's called "lite" because it simplifies a
few things from the full paper (no strict LDL-transpose parameterization by
default, simpler B-spline construction) while keeping the three core ideas
completely intact:

    1. theta_t = A @ Theta @ b_t      (low-rank trajectory through weight space)
    2. an AR(1) smoothness penalty on Theta (don't let the trajectory jump)
    3. a frozen-A re-adaptation mode (reuse A, refit only Theta on new data)

WHY IT'S BUILT THIS WAY:
Instead of a normal neural network with FIXED weights, this network's
weights are *generated* fresh for every time step t from a small set of
learnable "trajectory" parameters (A and Theta). PyTorch's autograd doesn't
care whether weights are nn.Linear parameters or numbers we computed
ourselves on the fly -- as long as we build the forward pass with
differentiable operations (F.linear, matrix multiplies), gradients flow
back through A and Theta correctly. That's the whole trick.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import BSpline


# ---------------------------------------------------------------------------
# 1. B-spline basis: this is b_t (FIXED, precomputed once, never trained)
# ---------------------------------------------------------------------------
def make_bspline_basis(T: int, k: int, degree: int = 3) -> torch.Tensor:
    """
    Builds the fixed cubic B-spline basis matrix B of shape (T, k).
    Row t of B is b_t: a small vector describing "how to mix the k knot
    control points to get the curve's value at time t."

    This never changes during training -- it's pure precomputed math, exactly
    like the paper describes ("b_t is a fixed cubic B-spline basis vector").
    """
    x = np.linspace(0, 1, T)
    # Uniform clamped knot vector for a degree-3 (cubic) B-spline with k basis functions
    n_knots = k - degree + 1
    interior_knots = np.linspace(0, 1, n_knots)
    knots = np.concatenate((
        np.repeat(interior_knots[0], degree),
        interior_knots,
        np.repeat(interior_knots[-1], degree),
    ))
    design = BSpline.design_matrix(x, knots, degree).toarray()  # shape (T, k)
    return torch.tensor(design, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 2. The low-rank, identifiable A matrix (the "directions of drift")
# ---------------------------------------------------------------------------
class LowRankA(nn.Module):
    """
    Builds A in R^{P x G} using the LDL-transpose trick from the paper so
    there's only one valid A for a given AA^T (identifiability -- see the
    glossary doc, section on "LDL transpose").

    P = total number of weights in the generated backbone network
    G = latent dimension (how many independent "directions of drift" we allow)
    """
    def __init__(self, P: int, G: int):
        super().__init__()
        self.P, self.G = P, G
        # free lower-triangular-ish matrix; we'll mask the top GxG block
        self.L_raw = nn.Parameter(torch.randn(P, G) * 0.05)
        self.d_raw = nn.Parameter(torch.zeros(G))  # -> softplus -> positive diagonal

        # mask that fixes the top GxG block to unit-lower-triangular
        mask = torch.tril(torch.ones(G, G), diagonal=-1)  # strictly-below-diagonal = free
        self.register_buffer("top_block_mask", mask)

    def forward(self) -> torch.Tensor:
        L = self.L_raw.clone()
        top = L[: self.G, :] * self.top_block_mask + torch.eye(self.G, device=L.device)
        L = torch.cat([top, L[self.G :, :]], dim=0)
        d = F.softplus(self.d_raw) + 1e-4  # ensure strictly positive
        A = L * torch.sqrt(d)  # column-wise scale -> A A^T has LDL^T structure
        return A  # shape (P, G)


# ---------------------------------------------------------------------------
# 3. AR(1) Gauss-Markov smoothness penalty on Theta
# ---------------------------------------------------------------------------
class AR1Prior(nn.Module):
    """
    Implements the closed-form negative log-likelihood from Eq. (4) of the
    paper. This is the piece that says "don't let consecutive knot values
    jump around" -- it gets ADDED to the normal prediction loss.
    """
    def __init__(self, T: int, k: int):
        super().__init__()
        self.T, self.k = T, k
        self.mu = nn.Parameter(torch.zeros(1))
        self.tau_raw = nn.Parameter(torch.zeros(1))   # -> softplus -> noise scale
        self.phi_raw = nn.Parameter(torch.zeros(1) + 1.0)  # -> softplus -> length-scale

    def forward(self, Theta: torch.Tensor) -> torch.Tensor:
        # Theta: shape (G, k)
        tau = F.softplus(self.tau_raw) + 1e-3
        phi = F.softplus(self.phi_raw) + 1e-3
        h = self.T / self.k
        rho = torch.exp(-h / phi)

        centered = Theta - self.mu  # (G, k)
        first_term = (1 - rho ** 2) * centered[:, 0] ** 2
        diffs = centered[:, 1:] - rho * centered[:, :-1]
        rest_term = (diffs ** 2).sum(dim=1)

        nll = 0.5 / (tau ** 2) * (first_term + rest_term).sum()
        return nll


# ---------------------------------------------------------------------------
# 4. The full SLATE-lite model
# ---------------------------------------------------------------------------
class SlateLite(nn.Module):
    """
    Ties everything together. The "backbone" is a tiny 1-hidden-layer MLP:
        x (input_dim) -> hidden (hidden_dim) -> y (output_dim)
    but instead of nn.Linear layers with their own trainable weights, the
    weights for this MLP are GENERATED at every forward call from
    A @ Theta @ b_t.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, T, G=5, k=10):
        super().__init__()
        self.input_dim, self.hidden_dim, self.output_dim = input_dim, hidden_dim, output_dim
        self.T, self.G, self.k = T, G, k

        # total number of generated backbone weights (P in the paper)
        self.P = (input_dim * hidden_dim + hidden_dim) + (hidden_dim * output_dim + output_dim)

        self.A_module = LowRankA(self.P, G)
        self.Theta = nn.Parameter(torch.randn(G, k) * 0.05)
        self.ar1_prior = AR1Prior(T, k)

        B = make_bspline_basis(T, k)  # (T, k), FIXED (not a Parameter)
        self.register_buffer("B", B)

    def get_theta_t(self, t_idx: int) -> torch.Tensor:
        """Returns the full P-dimensional generated weight vector for time t_idx."""
        A = self.A_module()                 # (P, G)
        b_t = self.B[t_idx]                 # (k,)
        latent = self.Theta @ b_t           # (G,)   <- Theta * b_t
        theta_t = A @ latent                # (P,)   <- A * (Theta * b_t)
        return theta_t

    def unpack_weights(self, theta_flat: torch.Tensor):
        """Slice the flat P-vector into actual MLP weight matrices/biases."""
        i = 0
        n = self.input_dim * self.hidden_dim
        W1 = theta_flat[i : i + n].view(self.hidden_dim, self.input_dim); i += n
        n = self.hidden_dim
        b1 = theta_flat[i : i + n]; i += n
        n = self.hidden_dim * self.output_dim
        W2 = theta_flat[i : i + n].view(self.output_dim, self.hidden_dim); i += n
        n = self.output_dim
        b2 = theta_flat[i : i + n]; i += n
        return W1, b1, W2, b2

    def forward(self, x: torch.Tensor, t_idx: int) -> torch.Tensor:
        """
        x: (batch, input_dim) features at time t_idx
        Returns predictions (batch, output_dim) using the weights generated
        for this specific time step.
        """
        theta_flat = self.get_theta_t(t_idx)
        W1, b1, W2, b2 = self.unpack_weights(theta_flat)
        h = torch.tanh(F.linear(x, W1, b1))
        out = F.linear(h, W2, b2)
        return out

    def ar1_loss(self) -> torch.Tensor:
        return self.ar1_prior(self.Theta)

    def freeze_A(self):
        """Frozen-A protocol: lock A (and the backbone-shape params), leave
        only Theta trainable for fast re-adaptation to new data."""
        for p in self.A_module.parameters():
            p.requires_grad = False
