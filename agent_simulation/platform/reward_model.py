"""Shared linear reward heads with the ridge/UCB equations of Li et al. (2010).

State is JSON data owned by the market transaction, never mutable model internals.
The bounded means are reward estimates, not a claim of calibrated probabilities.
"""

import numpy as np
from agent_simulation.data.common import require


class LinearRewards:
    def __init__(self, prior, ridge):
        self.prior = np.asarray(prior, dtype=float)
        require(self.prior.ndim == 2 and np.isfinite(self.prior).all(), "Invalid reward prior")
        require(np.isfinite(ridge) and ridge > 0, "Positive ridge required")
        self.ridge = float(ridge)

    def initial_state(self):
        dimensions, heads = self.prior.shape
        return dict(
            gram=(np.eye(dimensions) * self.ridge).tolist(),
            residual=np.zeros((dimensions, heads)).tolist(),
            observations=0,
        )

    def predict(self, state, features):
        x = np.asarray(features, dtype=float)
        gram = np.asarray(state["gram"], dtype=float)
        residual = np.asarray(state["residual"], dtype=float)
        weights = self.prior + np.linalg.solve(gram, residual)
        means = np.clip(x @ weights, 0.0, 1.0)
        variance = np.einsum("ij,ji->i", x, np.linalg.solve(gram, x.T))
        require(
            np.isfinite(means).all() and np.isfinite(variance).all() and np.all(variance >= -1e-12),
            "Invalid reward model state",
        )
        return means, np.sqrt(np.maximum(variance, 0.0))

    def update(self, state, features, labels):
        x, y = np.asarray(features, dtype=float), np.asarray(labels, dtype=float)
        require(
            x.ndim == 2
            and x.shape[1] == self.prior.shape[0]
            and y.shape == (len(x), self.prior.shape[1])
            and np.isfinite(x).all()
            and np.isin(y, [0.0, 1.0]).all(),
            "Invalid frozen feature/feedback batch",
        )
        gram = np.asarray(state["gram"]) + x.T @ x
        residual = np.asarray(state["residual"]) + x.T @ (y - x @ self.prior)
        return dict(
            gram=gram.tolist(),
            residual=residual.tolist(),
            observations=state["observations"] + len(x),
        )
