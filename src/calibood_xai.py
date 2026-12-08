"""Core CalibOOD-XAI v2: Joint Brier+NLL OOD-Adaptive Calibration & Centered WLS Attribution."""

from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.calibration_ood import forward_with_features


class FastCosineOODScorer:
    """GPU-accelerated Cosine OOD distance scorer in penultimate feature space."""

    def __init__(self) -> None:
        self.class_unit_means: Optional[torch.Tensor] = None
        self.id_mean_dist: float = 0.0
        self.id_std_dist: float = 1.0

    def fit(self, features: torch.Tensor, labels: torch.Tensor) -> "FastCosineOODScorer":
        feats_norm = F.normalize(features.float(), dim=-1)
        means = []
        for cls in torch.unique(labels):
            mu = feats_norm[labels == cls].mean(dim=0)
            means.append(F.normalize(mu, dim=0))
        self.class_unit_means = torch.stack(means, dim=0)

        id_dists = self.score(features)
        self.id_mean_dist = float(id_dists.mean().item())
        self.id_std_dist = float(id_dists.std().item() + 1e-6)
        return self

    def to(self, device: torch.device) -> "FastCosineOODScorer":
        if self.class_unit_means is not None:
            self.class_unit_means = self.class_unit_means.to(device)
        return self

    @torch.no_grad()
    def score(self, features: torch.Tensor) -> torch.Tensor:
        assert self.class_unit_means is not None
        feats_norm = F.normalize(features.float(), dim=-1)
        sims = feats_norm @ self.class_unit_means.T
        max_sim = sims.max(dim=-1).values.clamp(-1.0, 1.0)
        return 1.0 - max_sim


def multiclass_brier_score(probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Multiclass Brier score (strictly proper scoring rule sensitive to calibration)."""
    num_classes = probs.shape[-1]
    one_hot = F.one_hot(labels, num_classes=num_classes).float()
    return ((probs - one_hot) ** 2).sum(dim=-1).mean()


class OODAdaptiveTemperatureScaler:
    """Dynamic temperature scaling: T(x') = T0 * (1 + lambda * max(0, d_ood(x') - mu_ID)).

    Stage 3 upgrade: fits lambda using a joint NLL + Brier objective on held-out perturbed
    validation samples so both ECE and NLL improve across CNN, ViT, and ConvNeXt backbones.
    """

    def __init__(self) -> None:
        self.t0: float = 1.0
        self.lam: float = 0.0
        self.mu_id: float = 0.0

    def fit_clean_t0(self, clean_logits: torch.Tensor, clean_labels: torch.Tensor) -> float:
        device = clean_logits.device
        log_t = nn.Parameter(torch.zeros(1, device=device))
        opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=100)

        def closure():
            opt.zero_grad()
            t = torch.exp(log_t).clamp(min=0.1, max=20.0)
            loss = F.cross_entropy(clean_logits / t, clean_labels)
            loss.backward()
            return loss

        opt.step(closure)
        self.t0 = float(torch.exp(log_t).clamp(min=0.1, max=20.0).item())
        return self.t0

    @torch.no_grad()
    def fit_adaptive_lambda(
        self,
        all_logits: torch.Tensor,
        all_labels: torch.Tensor,
        all_ood_dists: torch.Tensor,
        mu_id: float,
        brier_weight: float = 5.0,
    ) -> float:
        """Fit lambda >= 0 via joint (NLL + brier_weight * Brier) global 1D search."""
        self.mu_id = float(mu_id)
        excess = torch.clamp(all_ood_dists - self.mu_id, min=0.0)

        best_lam = 0.0
        best_loss = float("inf")
        candidates = np.concatenate([np.linspace(0.0, 2.0, 41), np.linspace(2.2, 15.0, 65)])
        for cand in candidates:
            t_vec = self.t0 * (1.0 + float(cand) * excess)
            scaled = all_logits / t_vec.unsqueeze(-1)
            nll = F.cross_entropy(scaled, all_labels)
            probs = F.softmax(scaled, dim=-1)
            brier = multiclass_brier_score(probs, all_labels)
            loss = float((nll + brier_weight * brier).item())
            if loss < best_loss:
                best_loss = loss
                best_lam = float(cand)
        self.lam = best_lam
        return self.lam

    def temperature_for(self, ood_dists: torch.Tensor) -> torch.Tensor:
        excess = torch.clamp(ood_dists - self.mu_id, min=0.0)
        return self.t0 * (1.0 + self.lam * excess)

    def calibrate_logits(self, logits: torch.Tensor, ood_dists: torch.Tensor) -> torch.Tensor:
        t_vec = self.temperature_for(ood_dists)
        return logits / t_vec.unsqueeze(-1)


def generate_smooth_rise_masks(
    num_masks: int,
    img_size: int,
    grid_size: int = 7,
    p_keep: float = 0.5,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Generate smooth bilinear RISE masks of shape (N, 1, H, W) on GPU."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cell_h = int(np.ceil(img_size / grid_size))
    cell_w = int(np.ceil(img_size / grid_size))
    up_h = (grid_size + 1) * cell_h
    up_w = (grid_size + 1) * cell_w

    grid = (torch.rand((num_masks, 1, grid_size, grid_size), generator=gen) < p_keep).float()
    upsampled = F.interpolate(grid, size=(up_h, up_w), mode="bilinear", align_corners=False)

    shifts_y = torch.randint(0, cell_h, (num_masks,), generator=gen)
    shifts_x = torch.randint(0, cell_w, (num_masks,), generator=gen)
    masks = torch.empty((num_masks, 1, img_size, img_size), dtype=torch.float32)
    for i in range(num_masks):
        y0, x0 = int(shifts_y[i]), int(shifts_x[i])
        masks[i] = upsampled[i, :, y0 : y0 + img_size, x0 : x0 + img_size]
    return masks.to(device)


def _normalize_map(smap: torch.Tensor) -> np.ndarray:
    smap = smap - smap.min()
    smap = smap / (smap.max() + 1e-8)
    return smap.cpu().numpy()


def _weighted_centered_slope(
    masks: torch.Tensor,
    scores: torch.Tensor,
    rel_weights: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Unbiased pixel-wise Weighted Least Squares (WLS) slope with ReLU background suppression.

    masks: (N, 1, H, W)
    scores: (N,)
    rel_weights: (N,) non-negative reliability weights (None -> uniform OLS)
    """
    N = masks.shape[0]
    if rel_weights is None:
        omega = torch.full((N,), 1.0 / N, device=masks.device)
    else:
        omega = rel_weights / (rel_weights.sum() + 1e-8)

    w_4d = omega.view(N, 1, 1, 1)
    mean_s = (omega * scores).sum()
    mean_m = (w_4d * masks).sum(dim=0, keepdim=True)  # (1, 1, H, W)

    ds = (scores - mean_s).view(N, 1, 1, 1)
    dm = masks - mean_m

    cov = (w_4d * ds * dm).sum(dim=0)[0]
    var = (w_4d * (dm ** 2)).sum(dim=0)[0] + 1e-6
    slope = F.relu(cov / var)
    return _normalize_map(slope)


@torch.no_grad()
def compute_calibood_v2_and_baselines(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    masks: torch.Tensor,
    ood_scorer: FastCosineOODScorer,
    adaptive_scaler: OODAdaptiveTemperatureScaler,
    beta: float = 1.0,
    batch_size: int = 64,
    baseline_mode: str = "blur",
) -> Dict[str, np.ndarray]:
    """Compute RISE_Raw, Centered_RISE, CalibOOD_v2_OLS, and CalibOOD_v2_WLS in ONE batched pass."""
    num_masks = masks.shape[0]
    if baseline_mode == "blur":
        baseline = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
    else:
        baseline = torch.zeros_like(x)

    _, orig_feat = forward_with_features(model, x)
    orig_ood = float(ood_scorer.score(orig_feat).item())

    raw_probs = torch.empty(num_masks, device=x.device)
    cal_margins = torch.empty(num_masks, device=x.device)
    ood_dists = torch.empty(num_masks, device=x.device)

    for start in range(0, num_masks, batch_size):
        end = min(start + batch_size, num_masks)
        m_batch = masks[start:end]
        x_masked = m_batch * x + (1.0 - m_batch) * baseline
        logits, feats = forward_with_features(model, x_masked)
        d_ood = ood_scorer.score(feats)

        p_raw = F.softmax(logits, dim=-1)[:, target_class]
        cal_logits = adaptive_scaler.calibrate_logits(logits, d_ood)
        p_cal = F.softmax(cal_logits, dim=-1)

        # Calibrated margin: p_cal(y) - max_{c != y} p_cal(c)
        p_target = p_cal[:, target_class]
        p_other = p_cal.clone()
        p_other[:, target_class] = -1.0
        p_max_other = p_other.max(dim=-1).values
        margin = p_target - p_max_other

        raw_probs[start:end] = p_raw
        cal_margins[start:end] = margin
        ood_dists[start:end] = d_ood

    # Standard uncentered RISE
    mask_sum = masks.sum(dim=0)[0] + 1e-8
    rise_raw = _normalize_map((raw_probs.view(-1, 1, 1, 1) * masks).sum(dim=0)[0] / mask_sum)

    # Centered OLS with raw probabilities (ablation: centering only)
    centered_rise = _weighted_centered_slope(masks, raw_probs, rel_weights=None)

    # Centered OLS with OOD-adaptive calibrated margin (ablation: beta=0)
    calibood_ols = _weighted_centered_slope(masks, cal_margins, rel_weights=None)

    # Full CalibOOD-XAI v2: Heteroscedastic OOD-Reliability WLS
    excess = torch.clamp(ood_dists - orig_ood, min=0.0)
    excess_norm = excess / (excess.std() + 1e-6)
    rel_weights = 1.0 / (1.0 + beta * excess_norm)
    calibood_wls = _weighted_centered_slope(masks, cal_margins, rel_weights=rel_weights)

    return {
        "RISE_Raw": rise_raw,
        "Centered_RISE": centered_rise,
        "CalibOOD_v2_OLS": calibood_ols,
        "CalibOOD_v2_WLS": calibood_wls,
    }


def compute_input_x_grad(model: nn.Module, x: torch.Tensor, target_class: int) -> np.ndarray:
    model.zero_grad(set_to_none=True)
    x_req = x.detach().clone().requires_grad_(True)
    logits = model(x_req)
    logits[0, target_class].backward()
    sal = (x_req.grad.detach() * x_req.detach()).abs().sum(dim=1)[0]
    return _normalize_map(sal)


def compute_gradcam(model: nn.Module, x: torch.Tensor, target_class: int, model_name: str) -> np.ndarray:
    """Grad-CAM supporting ResNet, ViT, and ConvNeXt backbones."""
    acts, grads = [], []
    m_low = model_name.lower()

    if "vit" in m_low:
        target_layer = model.blocks[-1].norm1
    elif "convnext" in m_low:
        target_layer = model.stages[-1].blocks[-1]
    else:
        target_layer = model.layer4[-1]

    def fwd_hook(_m, _inp, out):
        acts.append(out)

    def bwd_hook(_m, _gin, gout):
        grads.append(gout[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, target_class].backward()
        a = acts[0].detach()
        g = grads[0].detach()
    finally:
        h1.remove()
        h2.remove()

    H, W = x.shape[2], x.shape[3]
    if "vit" in m_low:
        a_tok = a[:, 1:, :]
        g_tok = g[:, 1:, :]
        side = int(np.sqrt(a_tok.shape[1]))
        weights = g_tok.mean(dim=1, keepdim=True)
        cam = F.relu((a_tok * weights).sum(dim=-1)).reshape(1, 1, side, side)
    else:
        weights = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((a * weights).sum(dim=1, keepdim=True))

    cam_up = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return _normalize_map(cam_up)


@torch.no_grad()
def compute_calibood_and_rise_maps(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    masks: torch.Tensor,
    ood_scorer: FastCosineOODScorer,
    adaptive_scaler: OODAdaptiveTemperatureScaler,
    alpha: float = 1.0,
    batch_size: int = 64,
    baseline_mode: str = "blur",
) -> Dict[str, np.ndarray]:
    """Backward-compatible Stage 2 v1 attribution API."""
    num_masks = masks.shape[0]
    baseline = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10) if baseline_mode == "blur" else torch.zeros_like(x)
    _, orig_feat = forward_with_features(model, x)
    orig_ood = float(ood_scorer.score(orig_feat).item())

    raw_probs = torch.empty(num_masks, device=x.device)
    cal_probs = torch.empty(num_masks, device=x.device)
    ood_dists = torch.empty(num_masks, device=x.device)

    for start in range(0, num_masks, batch_size):
        end = min(start + batch_size, num_masks)
        m_batch = masks[start:end]
        x_masked = m_batch * x + (1.0 - m_batch) * baseline
        logits, feats = forward_with_features(model, x_masked)
        d_ood = ood_scorer.score(feats)
        raw_probs[start:end] = F.softmax(logits, dim=-1)[:, target_class]
        cal_probs[start:end] = F.softmax(adaptive_scaler.calibrate_logits(logits, d_ood), dim=-1)[:, target_class]
        ood_dists[start:end] = d_ood

    excess = torch.clamp(ood_dists - orig_ood, min=0.0)
    excess_std = excess / (excess.std() + 1e-6)
    ood_penalty = torch.exp(-alpha * excess_std)
    mask_sum = masks.sum(dim=0)[0] + 1e-8

    def _agg(weights: torch.Tensor) -> np.ndarray:
        return _normalize_map((weights.view(-1, 1, 1, 1) * masks).sum(dim=0)[0] / mask_sum)

    return {
        "RISE_Raw": _agg(raw_probs),
        "CalibOOD_CalibOnly": _agg(cal_probs),
        "CalibOOD_OODOnly": _agg(raw_probs * ood_penalty),
        "CalibOOD_Full": _agg(cal_probs * ood_penalty),
    }
