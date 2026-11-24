"""Frozen-feature probes and controlled finite-budget adaptation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ..config import ConfigurationError
from .contracts import FeaturePartition, TextClassifier, array_hash, content_hash
from .sampling import ShotSample, training_arrays


class FitError(RuntimeError):
    """A candidate that must not be selected, with an actionable diagnostic."""


@dataclass(frozen=True)
class LinearHead:
    weights: np.ndarray
    bias: np.ndarray
    class_names: tuple[str, ...]
    method: str
    settings: dict[str, Any]
    diagnostics: dict[str, Any]

    def scores(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features)
        if values.ndim != 2 or values.shape[1] != 512 or not np.isfinite(values).all():
            raise ConfigurationError("Classifier inputs must be finite [N, 512] features")
        result = values @ self.weights.T + self.bias
        if not np.isfinite(result).all():
            raise FitError("Classifier produced non-finite scores")
        return result

    @property
    def identity(self) -> str:
        return content_hash({"weights": array_hash(self.weights), "bias": array_hash(self.bias),
                             "classes": self.class_names, "method": self.method, "settings": self.settings})

    def record(self) -> dict[str, Any]:
        return {"identity": self.identity, "method": self.method, "class_names": list(self.class_names),
                "settings": self.settings, "diagnostics": self.diagnostics}


def fit_linear_probe(partition: FeaturePartition, sample: ShotSample, class_names: tuple[str, ...],
                     *, c: float, tolerance: float = 1e-6, max_iterations: int = 5000) -> LinearHead:
    partition.validate(len(class_names), "train_pool")
    if not np.isfinite(c) or c <= 0 or tolerance <= 0 or max_iterations < 1:
        raise ConfigurationError("Invalid linear-probe regularization or solver settings")
    x, y = training_arrays(partition, sample)
    estimator = LogisticRegression(C=c, solver="lbfgs", fit_intercept=True, tol=tolerance,
                                   max_iter=max_iterations, random_state=sample.seed)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(x, y)
    except ConvergenceWarning as exc:
        raise FitError(f"Linear probe did not converge for C={c}, seed={sample.seed}, k={sample.k}: {exc}") from exc
    if not np.array_equal(estimator.classes_, np.arange(len(class_names))):
        raise FitError("Linear-probe class order differs from the configured mapping")
    weights = estimator.coef_.astype(np.float64)
    bias = estimator.intercept_.astype(np.float64)
    if len(class_names) == 2:
        # sklearn's binary margin is log P(1)/P(0); preserve it as a 2-column score difference.
        weights = np.concatenate([-weights / 2, weights / 2])
        bias = np.concatenate([-bias / 2, bias / 2])
    if not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise FitError("Linear probe returned non-finite coefficients")
    return LinearHead(weights, bias, class_names, "linear_probe",
                      {"C": float(c), "solver": "lbfgs", "fit_intercept": True,
                       "tolerance": tolerance, "max_iterations": max_iterations,
                       "sample_identity": sample.identity, "seed": sample.seed},
                      {"converged": True, "iterations": estimator.n_iter_.astype(int).tolist()})


def fit_sgd(partition: FeaturePartition, sample: ShotSample, text: TextClassifier, *,
            initialization: str, learning_rate: float, regularization: float, steps: int = 200) -> LinearHead:
    text.validate()
    partition.validate(len(text.class_names), "train_pool")
    if initialization not in {"text", "random"}:
        raise ConfigurationError("Initialization must be text or random")
    if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(regularization) or regularization < 0:
        raise ConfigurationError("Invalid SGD learning rate or regularization")
    if type(steps) is not int or steps < 0:
        raise ConfigurationError("SGD update count must be a nonnegative integer")
    features, labels = training_arrays(partition, sample)
    if initialization == "text":
        initial = text.weights.astype(np.float64).copy()
    else:
        rng = np.random.default_rng(sample.seed)
        initial = rng.normal(size=text.weights.shape)
        initial /= np.linalg.norm(initial, axis=1, keepdims=True)
    x = torch.from_numpy(features)
    y = torch.from_numpy(labels.astype(np.int64))
    weights = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(len(text.class_names), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([weights, bias], lr=learning_rate, momentum=0)
    trace = []

    def objective() -> torch.Tensor:
        return torch.nn.functional.cross_entropy(x @ weights.T + bias, y) + regularization / 2 * weights.square().sum()

    for step in range(steps):
        optimizer.zero_grad()
        loss = objective()
        if not bool(torch.isfinite(loss)):
            raise FitError(f"Non-finite SGD loss at update {step}")
        if step == 0 or step % 20 == 0:
            trace.append({"step": step, "loss": float(loss.detach())})
        loss.backward()
        if not all(bool(torch.isfinite(value.grad).all()) for value in (weights, bias)):
            raise FitError(f"Non-finite SGD gradient at update {step}")
        optimizer.step()
    final_loss = float(objective().detach())
    if not np.isfinite(final_loss):
        raise FitError("Non-finite final SGD objective")
    trace.append({"step": steps, "loss": final_loss})
    return LinearHead(weights.detach().numpy().copy(), bias.detach().numpy().copy(), text.class_names,
                      f"{initialization}_init_sgd",
                      {"initialization": initialization, "learning_rate": float(learning_rate),
                       "lambda": float(regularization), "steps": steps, "momentum": 0,
                       "fit_intercept": True, "regularize_bias": False, "dtype": "float64", "device": "cpu",
                       "sample_identity": sample.identity, "seed": sample.seed},
                      {"finite_budget_complete": True, "initial_weights_sha256": array_hash(initial),
                       "initial_bias_sha256": array_hash(np.zeros(len(text.class_names), dtype=np.float64)),
                       "loss_trace": trace, "text_identity": text.identity})


def mix_logits(zero_shot_cosines: np.ndarray, linear_probe_logits: np.ndarray, *,
               alpha: float, beta: float) -> np.ndarray:
    left, right = np.asarray(zero_shot_cosines), np.asarray(linear_probe_logits)
    if left.ndim != 2 or left.shape != right.shape or left.shape[1] < 2 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ConfigurationError("Mixture requires finite class-aligned [N, C] score matrices")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1 or not np.isfinite(beta) or beta <= 0:
        raise ConfigurationError("Mixture requires alpha in [0, 1] and finite beta > 0")
    result = (1 - alpha) * beta * left + alpha * right
    if not np.isfinite(result).all():
        raise ConfigurationError("Mixture scores overflowed")
    return result
