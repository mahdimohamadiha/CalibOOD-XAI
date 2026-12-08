"""Calibration (Temperature Scaling, ECE) and Feature-Space OOD Distance utilities."""

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(in_bin.sum())
        if count > 0:
            ece += (count / n) * abs(accuracies[in_bin].mean() - confidences[in_bin].mean())
    return float(ece)


def predictive_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Shannon entropy (nats) of categorical probability distributions."""
    p = torch.clamp(probs, min=eps, max=1.0)
    return -(p * torch.log(p)).sum(dim=-1)


class TemperatureScaler:
    """Post-hoc temperature scaling fitted on a held-out calibration split."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> float:
        device = logits.device
        log_t = nn.Parameter(torch.zeros(1, device=device))
        optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            t = torch.exp(log_t).clamp(min=0.05, max=20.0)
            loss = F.cross_entropy(logits / t, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(torch.exp(log_t).clamp(min=0.05, max=20.0).item())
        return self.temperature

    def calibrate_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


class FeatureOODScorer:
    """Measures feature-space OOD shift via shrinkage Mahalanobis & Cosine distance."""

    def __init__(self) -> None:
        self.class_means: Dict[int, np.ndarray] = {}
        self.class_unit_means: Dict[int, np.ndarray] = {}
        self.precision: np.ndarray = np.empty(0)
        self.global_mean: np.ndarray = np.empty(0)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "FeatureOODScorer":
        """Fit class-conditional means and shared Ledoit-Wolf shrinkage precision matrix."""
        self.global_mean = features.mean(axis=0)
        centered_list = []
        for cls in np.unique(labels):
            cls_feats = features[labels == cls]
            mu = cls_feats.mean(axis=0)
            self.class_means[int(cls)] = mu
            norm = np.linalg.norm(mu) + 1e-12
            self.class_unit_means[int(cls)] = mu / norm
            centered_list.append(cls_feats - mu)

        centered = np.concatenate(centered_list, axis=0)
        lw = LedoitWolf(assume_centered=True).fit(centered)
        self.precision = lw.precision_.astype(np.float32)
        return self

    def score_batch(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (min_mahalanobis_dist, min_cosine_dist) for each feature vector."""
        n = features.shape[0]
        maha_all = []
        cos_all = []

        norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-12
        unit_feats = features / norms

        for cls, mu in self.class_means.items():
            diff = features - mu[None, :]
            # sqrt((x - mu)^T Sigma^-1 (x - mu))
            md2 = np.einsum("ij,jk,ik->i", diff, self.precision, diff)
            maha_all.append(np.sqrt(np.maximum(md2, 0.0)))

            unit_mu = self.class_unit_means[cls]
            cos_sim = np.clip(unit_feats @ unit_mu, -1.0, 1.0)
            cos_all.append(1.0 - cos_sim)

        min_maha = np.min(np.stack(maha_all, axis=0), axis=0)
        min_cos = np.min(np.stack(cos_all, axis=0), axis=0)
        assert min_maha.shape == (n,) and min_cos.shape == (n,)
        return min_maha, min_cos


@torch.no_grad()
def forward_with_features(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, pooled_features) for any timm vision backbone."""
    feats = model.forward_features(x)
    pooled = model.forward_head(feats, pre_logits=True)
    logits = model.forward_head(feats, pre_logits=False)
    if pooled.ndim > 2:
        pooled = pooled.mean(dim=tuple(range(2, pooled.ndim)))
    return logits, pooled
