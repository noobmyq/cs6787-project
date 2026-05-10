from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np


Array = np.ndarray
if TYPE_CHECKING:
    from scipy.sparse import csr_matrix as CSRMatrix
else:
    CSRMatrix = Any


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = float(np.exp(-value))
        return 1.0 / (1.0 + z)
    z = float(np.exp(value))
    return z / (1.0 + z)


def _sigmoid_neg(values: Array) -> Array:
    positive = values >= 0.0
    out = np.empty_like(values, dtype=float)
    exp_neg_values = np.exp(-values[positive])
    out[positive] = exp_neg_values / (1.0 + exp_neg_values)
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


@dataclass(frozen=True)
class SpikedCovarianceData:
    samples: Array
    spike: Array
    rho: float
    sigma: float


@dataclass(frozen=True)
class BinaryClassificationData:
    features: CSRMatrix
    labels: Array
    positive_class: str
    subset: str


@dataclass(frozen=True)
class ComponentGradientStep:
    dense_grad: Array | None = None
    dense_scale: float = 0.0
    sparse_indices: Array | None = None
    sparse_values: Array | None = None


def generate_spiked_covariance_data(
    n: int,
    d: int,
    rho: float,
    sigma: float,
    seed: int,
) -> SpikedCovarianceData:
    """Generate a rank-1 spiked covariance dataset."""
    rng = np.random.default_rng(seed)
    spike = rng.standard_normal(d)
    spike /= np.linalg.norm(spike)

    z = rng.standard_normal(size=n)
    noise = rng.normal(loc=0.0, scale=sigma, size=(n, d))
    samples = np.sqrt(rho) * z[:, None] * spike[None, :] + noise
    return SpikedCovarianceData(samples=samples, spike=spike, rho=rho, sigma=sigma)


def sample_unit_vector(d: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(d)
    norm = np.linalg.norm(w)
    if norm == 0.0:
        raise ValueError("failed to sample nonzero vector")
    return w / norm


def sample_frobenius_unit_matrix(rows: int, cols: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal(size=(rows, cols))
    norm = np.linalg.norm(matrix)
    if norm == 0.0:
        raise ValueError("failed to sample nonzero matrix")
    return matrix / norm


def empirical_second_moment(samples: Array) -> Array:
    return (samples.T @ samples) / float(samples.shape[0])


@dataclass(frozen=True)
class MatrixPCAObjective:
    samples: Array
    lam: float

    @property
    def n(self) -> int:
        return int(self.samples.shape[0])

    @property
    def d(self) -> int:
        return int(self.samples.shape[1])

    def value(self, w: Array) -> float:
        proj = self.samples @ w
        data_term = -0.5 / self.n * float(np.dot(proj, proj))
        penalty = 0.25 * self.lam * float((np.dot(w, w) - 1.0) ** 2)
        return data_term + penalty

    def component_value(self, i: int, w: Array) -> float:
        a = self.samples[i]
        data_term = -0.5 / self.n * float(np.dot(a, w) ** 2)
        penalty = 0.25 * self.lam / self.n * float((np.dot(w, w) - 1.0) ** 2)
        return data_term + penalty

    def component_grad(self, i: int, w: Array) -> Array:
        a = self.samples[i]
        return -(np.dot(a, w) / self.n) * a + (self.lam / self.n) * (np.dot(w, w) - 1.0) * w

    def full_grad(self, w: Array) -> Array:
        return -(self.samples.T @ (self.samples @ w)) / self.n + self.lam * (np.dot(w, w) - 1.0) * w

    def component_step(self, i: int, w: Array) -> ComponentGradientStep:
        return ComponentGradientStep(dense_grad=self.component_grad(i, w))


@dataclass(frozen=True)
class SymmetricMatrixFactorizationObjective:
    samples: Array
    target: Array

    @property
    def n(self) -> int:
        return int(self.samples.shape[0])

    @property
    def d(self) -> int:
        return int(self.target.shape[0])

    def value(self, u: Array) -> float:
        residual = u @ u.T - self.target
        return 0.25 * float(np.linalg.norm(residual, ord="fro") ** 2)

    def component_value(self, i: int, u: Array) -> float:
        sample_outer = np.outer(self.samples[i], self.samples[i])
        residual = u @ u.T - sample_outer
        return 0.25 / self.n * float(np.linalg.norm(residual, ord="fro") ** 2)

    def component_grad(self, i: int, u: Array) -> Array:
        sample_outer = np.outer(self.samples[i], self.samples[i])
        return ((u @ u.T - sample_outer) @ u) / self.n

    def full_grad(self, u: Array) -> Array:
        return (u @ u.T - self.target) @ u

    def component_step(self, i: int, u: Array) -> ComponentGradientStep:
        return ComponentGradientStep(dense_grad=self.component_grad(i, u))


def derive_symmetric_factorization_l0(target: Array, rank: int, l1: float) -> float:
    if rank <= 0:
        raise ValueError("rank must be positive")
    if l1 <= 0.0:
        raise ValueError("l1 must be positive")

    target_norm = float(np.linalg.norm(target, ord=2))
    radius = max(
        np.sqrt(max(2.0 * target_norm * rank, 0.0)),
        6.0 * rank / l1,
        ((2.0 * target_norm * rank) / l1) ** (1.0 / 3.0) if target_norm > 0.0 else 0.0,
    )
    return target_norm + 3.0 * (radius**2)


def load_rcv1_binary_classification_data(
    *,
    positive_class: str = "CCAT",
    subset: str = "all",
    max_examples: int = 50_000,
    data_home: str | None = None,
    download_if_missing: bool = True,
) -> BinaryClassificationData:
    from sklearn.datasets import fetch_rcv1

    dataset = fetch_rcv1(
        data_home=data_home,
        subset=subset,
        shuffle=False,
        download_if_missing=download_if_missing,
    )
    features = dataset.data.tocsr()
    if features.shape[0] < max_examples:
        raise ValueError(
            f"RCV1 subset '{subset}' has only {features.shape[0]} examples, cannot keep the first {max_examples}"
        )
    try:
        positive_index = list(dataset.target_names).index(positive_class)
    except ValueError as exc:
        raise ValueError(f"RCV1 target '{positive_class}' not found") from exc

    target_column = np.asarray(dataset.target[:max_examples, positive_index].toarray()).ravel()
    labels = np.where(target_column != 0, 1.0, -1.0)
    return BinaryClassificationData(
        features=features[:max_examples].tocsr(),
        labels=labels.astype(np.float64, copy=False),
        positive_class=positive_class,
        subset=subset,
    )


@dataclass(frozen=True)
class L2LogisticRegressionObjective:
    features: CSRMatrix
    labels: Array
    lam: float

    def __post_init__(self) -> None:
        from scipy import sparse

        if self.features.shape[0] != self.labels.shape[0]:
            raise ValueError("features and labels must have the same number of rows")
        if not sparse.isspmatrix_csr(self.features):
            object.__setattr__(self, "features", self.features.tocsr())

    @property
    def n(self) -> int:
        return int(self.features.shape[0])

    @property
    def d(self) -> int:
        return int(self.features.shape[1])

    def _row_slice(self, i: int) -> tuple[Array, Array]:
        start = int(self.features.indptr[i])
        end = int(self.features.indptr[i + 1])
        return self.features.indices[start:end], self.features.data[start:end]

    def value(self, w: Array) -> float:
        margins = self.labels * (self.features @ w)
        loss = np.logaddexp(0.0, -margins).mean()
        penalty = 0.5 * self.lam * float(np.dot(w, w))
        return float(loss + penalty)

    def component_value(self, i: int, w: Array) -> float:
        indices, values = self._row_slice(i)
        margin = self.labels[i] * float(values @ w[indices])
        loss = float(np.logaddexp(0.0, -margin)) / self.n
        penalty = 0.5 * self.lam / self.n * float(np.dot(w, w))
        return loss + penalty

    def component_grad(self, i: int, w: Array) -> Array:
        grad = (self.lam / self.n) * w.copy()
        indices, values = self._row_slice(i)
        margin = self.labels[i] * float(values @ w[indices])
        scale = -self.labels[i] * _sigmoid(-margin) / self.n
        grad[indices] += scale * values
        return grad

    def component_step(self, i: int, w: Array) -> ComponentGradientStep:
        indices, values = self._row_slice(i)
        margin = self.labels[i] * float(values @ w[indices])
        scale = -self.labels[i] * _sigmoid(-margin) / self.n
        return ComponentGradientStep(
            sparse_indices=indices,
            sparse_values=scale * values,
        )

    def regularization_decay(self, alpha: float) -> float:
        return 1.0 - alpha * self.lam / self.n

    def full_grad(self, w: Array) -> Array:
        margins = self.labels * (self.features @ w)
        coeff = -self.labels * _sigmoid_neg(margins) / self.n
        return np.asarray(self.features.T @ coeff).ravel() + self.lam * w


def finite_difference_grad(
    objective,
    w: Array,
    eps: float = 1e-6,
) -> Array:
    grad = np.zeros_like(w, dtype=float)
    for i in range(w.size):
        e = np.zeros_like(w)
        e.flat[i] = eps
        grad.flat[i] = (objective.value(w + e) - objective.value(w - e)) / (2.0 * eps)
    return grad
