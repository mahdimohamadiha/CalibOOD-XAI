"""Stage 6 Supervisor-Revision Experiments for CalibOOD-XAI (Q1 Readiness).

Addresses all empirical items in the Step-by-Step Improvement Plan in a single fast GPU run (~5 min on T4):
  1. C2 — Adaptive-ECE (equal-mass 15-bin) & Reliability Diagram bin data across all 3 backbones
          on ImageNette held-out perturbed probes (matching Stage 3 split identically).
  2. H1 — Computational Cost Profiling: exact FLOPs/image (forward + backward via PyTorch FlopCounterMode),
          GPU wall-clock ms/image for GradCAM, RISE_Raw, and CalibOOD-XAI, prototype bank memory (KB),
          and wall-clock validation fitting time for (T0, lambda*).
  3. H3 — Zero-Shot Transfer Sensitivity Analysis on held-out Oxford-IIIT Pet (N=100) across all 3 backbones:
          sweeps lambda in [0, 15] and T0 in [0.5, 2.0] with precomputed forward passes, reporting EBPG,
          Top-k Mask IoU, PG, and Gini, plus penultimate feature geometry statistics (ImageNette vs. Pet).
  4. L1 — Single-Backbone Empirical Comparison vs. MCal (output-space affine calibration heads:
          MCal_Diag and MCal_Linear) on ResNet-50 / ImageNette: ECE, AdaECE, Brier, NLL, clean argmax
          flip rate (%), and N=200 attribution faithfulness/sparsity.
  5. H4 — Holm-Bonferroni & Benjamini-Hochberg multiple-comparisons correction on Stage 3 & Stage 5
          paired Wilcoxon p-values.
  6. M2 — Reproducibility environment metadata dump (torch, timm, torchvision, scipy, GPU, layer names).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from timm.data import resolve_data_config
from tqdm import tqdm

from src.calibration_ood import compute_ece, forward_with_features
from src.calibood_xai import (
    FastCosineOODScorer,
    OODAdaptiveTemperatureScaler,
    _weighted_centered_slope,
    compute_calibood_v2_and_baselines,
    compute_gradcam,
    generate_smooth_rise_masks,
    multiclass_brier_score,
)
from src.stage1_diagnostic import (
    collect_val_samples,
    download_imagenette,
    preprocess_uint8_to_tensor,
)
from src.stage2_benchmark import evaluate_deletion_insertion_batched
from src.stage4_localization import (
    compute_localization_metrics,
    fit_pet_ood_prototypes,
    load_stage3_calibration_params,
    trimap_to_fg_mask,
)


# ---------------------------------------------------------------------------
# C2: Adaptive-ECE & Reliability Diagram Utilities
# ---------------------------------------------------------------------------

def compute_adaptive_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, List[Dict[str, float]]]:
    """Compute equal-mass (quantile) Adaptive-ECE and return per-bin reliability statistics."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    order = np.argsort(confidences)
    conf_sorted = confidences[order]
    acc_sorted = accuracies[order]
    n = len(labels)

    bins_idx = np.array_split(np.arange(n), n_bins)
    ada_ece = 0.0
    bin_rows: List[Dict[str, float]] = []
    for b_id, idx in enumerate(bins_idx):
        if len(idx) == 0:
            continue
        c_mean = float(conf_sorted[idx].mean())
        a_mean = float(acc_sorted[idx].mean())
        cnt = int(len(idx))
        ada_ece += (cnt / n) * abs(a_mean - c_mean)
        bin_rows.append({
            "bin_id": b_id,
            "bin_type": "equal_mass",
            "count": cnt,
            "mean_conf": c_mean,
            "mean_acc": a_mean,
            "gap": abs(a_mean - c_mean),
            "conf_min": float(conf_sorted[idx[0]]),
            "conf_max": float(conf_sorted[idx[-1]]),
        })
    return float(ada_ece), bin_rows


def compute_equal_width_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> List[Dict[str, float]]:
    """Return per-bin reliability statistics for standard 15-bin equal-width ECE."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            c_mean = float(confidences[in_bin].mean())
            a_mean = float(accuracies[in_bin].mean())
            rows.append({
                "bin_id": i,
                "bin_type": "equal_width",
                "count": cnt,
                "mean_conf": c_mean,
                "mean_acc": a_mean,
                "gap": abs(a_mean - c_mean),
                "conf_min": lo,
                "conf_max": hi,
            })
    return rows


# ---------------------------------------------------------------------------
# H1: Computational Cost (FLOPs, Wall-Clock Latency, Prototype Memory)
# ---------------------------------------------------------------------------

def measure_single_pass_gflops(model: nn.Module, img_size: int, device: torch.device) -> Tuple[float, float]:
    """Measure exact forward and forward+backward GFLOPs for batch_size=1 via PyTorch FlopCounterMode."""
    x = torch.randn(1, 3, img_size, img_size, device=device)
    fwd_gflops = float("nan")
    fwd_bwd_gflops = float("nan")
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad():
            with FlopCounterMode(display=False) as fc_fwd:
                _ = model(x)
            fwd_gflops = fc_fwd.get_total_flops() / 1e9

        model.zero_grad(set_to_none=True)
        x_req = x.detach().clone().requires_grad_(True)
        with FlopCounterMode(display=False) as fc_fb:
            out = model(x_req)
            out[0, 0].backward()
        fwd_bwd_gflops = fc_fb.get_total_flops() / 1e9
        model.zero_grad(set_to_none=True)
    except Exception as exc:
        print(f"[Warn] FlopCounterMode failed ({exc}); falling back to NaN.")
    return float(fwd_gflops), float(fwd_bwd_gflops)


def profile_method_latencies(
    model: nn.Module,
    model_name: str,
    img_size: int,
    ood_scorer: FastCosineOODScorer,
    scaler: OODAdaptiveTemperatureScaler,
    device: torch.device,
    num_masks: int = 256,
    batch_size: int = 64,
    n_warmup: int = 3,
    n_trials: int = 12,
) -> Dict[str, float]:
    """Measure warmed-up GPU wall-clock ms/image for GradCAM, RISE_Raw, and CalibOOD-XAI."""
    x = torch.randn(1, 3, img_size, img_size, device=device)
    masks = generate_smooth_rise_masks(num_masks=num_masks, img_size=img_size, seed=42, device=device)
    baseline = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # 1. GradCAM
    for _ in range(n_warmup):
        _ = compute_gradcam(model, x, 0, model_name)
    _sync()
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = compute_gradcam(model, x, 0, model_name)
    _sync()
    gradcam_ms = (time.perf_counter() - t0) * 1000.0 / n_trials

    # 2. RISE_Raw (N=256 forward passes only)
    def _run_rise_raw():
        raw_probs = torch.empty(num_masks, device=device)
        with torch.no_grad():
            for start in range(0, num_masks, batch_size):
                end = min(start + batch_size, num_masks)
                xm = masks[start:end] * x + (1.0 - masks[start:end]) * baseline
                lg = model(xm)
                raw_probs[start:end] = F.softmax(lg, dim=-1)[:, 0]
            mask_sum = masks.sum(dim=0)[0] + 1e-8
            _ = (raw_probs.view(-1, 1, 1, 1) * masks).sum(dim=0)[0] / mask_sum

    for _ in range(n_warmup):
        _run_rise_raw()
    _sync()
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _run_rise_raw()
    _sync()
    rise_ms = (time.perf_counter() - t0) * 1000.0 / n_trials

    # 3. CalibOOD-XAI (clean pass + N=256 passes + OOD scoring + adaptive temp + centered OLS)
    def _run_calibood():
        with torch.no_grad():
            _, _ = forward_with_features(model, x)
            cal_margins = torch.empty(num_masks, device=device)
            for start in range(0, num_masks, batch_size):
                end = min(start + batch_size, num_masks)
                xm = masks[start:end] * x + (1.0 - masks[start:end]) * baseline
                lg, ft = forward_with_features(model, xm)
                d_ood = ood_scorer.score(ft)
                p_cal = F.softmax(scaler.calibrate_logits(lg, d_ood), dim=-1)
                p_t = p_cal[:, 0]
                p_o = p_cal.clone()
                p_o[:, 0] = -1.0
                cal_margins[start:end] = p_t - p_o.max(dim=-1).values
            _ = _weighted_centered_slope(masks, cal_margins, rel_weights=None)

    for _ in range(n_warmup):
        _run_calibood()
    _sync()
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _run_calibood()
    _sync()
    calibood_ms = (time.perf_counter() - t0) * 1000.0 / n_trials

    return {
        "gradcam_ms": float(gradcam_ms),
        "rise_raw_ms": float(rise_ms),
        "calibood_ms": float(calibood_ms),
    }


# ---------------------------------------------------------------------------
# L1: MCal Output-Space Calibration Heads (ResNet-50 on ImageNette)
# ---------------------------------------------------------------------------

class MCalDiagonalHead(nn.Module):
    """Per-class affine output-space calibration: z_cal = a * z + b (initialized to a=1, b=0)."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits * self.scale + self.bias


class MCalLinearHead(nn.Module):
    """Residual low-rank/full linear output-space calibration: z_cal = z + W z + b (MCal-style head)."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.delta_w = nn.Parameter(torch.zeros(num_classes, num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits + F.linear(logits, self.delta_w, self.bias)


def fit_mcal_head(
    head: nn.Module,
    train_logits: torch.Tensor,
    train_labels: torch.Tensor,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    steps: int = 250,
) -> nn.Module:
    head = head.to(train_logits.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        out = head(train_logits)
        loss = F.cross_entropy(out, train_labels)
        loss.backward()
        opt.step()
    head.eval()
    return head


def compute_gini(smap: np.ndarray) -> float:
    v = np.sort(np.maximum(smap.reshape(-1).astype(np.float64), 0.0))
    n = v.size
    tot = v.sum()
    if tot <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(((2.0 * idx - n - 1.0) * v).sum() / (n * tot))


@torch.no_grad()
def compute_mcal_attribution_map(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    masks: torch.Tensor,
    head: nn.Module,
    batch_size: int = 64,
) -> np.ndarray:
    num_masks = masks.shape[0]
    baseline = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
    cal_margins = torch.empty(num_masks, device=x.device)
    for start in range(0, num_masks, batch_size):
        end = min(start + batch_size, num_masks)
        xm = masks[start:end] * x + (1.0 - masks[start:end]) * baseline
        lg = model(xm)
        p_cal = F.softmax(head(lg), dim=-1)
        p_t = p_cal[:, target_class]
        p_o = p_cal.clone()
        p_o[:, target_class] = -1.0
        cal_margins[start:end] = p_t - p_o.max(dim=-1).values
    return _weighted_centered_slope(masks, cal_margins, rel_weights=None)


# ---------------------------------------------------------------------------
# H4: Multiple-Comparisons Correction (Holm-Bonferroni & Benjamini-Hochberg)
# ---------------------------------------------------------------------------

def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = (m / (rank + 1.0)) * p[idx]
        running_min = min(running_min, val)
        adj[idx] = min(1.0, running_min)
    return adj


def apply_multiple_comparisons_correction(out_dir: Path) -> None:
    """Apply Holm-Bonferroni & BH-FDR corrections to existing Stage 3 & Stage 5 significance CSVs."""
    for name, src_path in [
        ("stage3", Path("results/stage3/stage3_significance.csv")),
        ("stage5_partA", Path("results/stage5/stage5_partA_significance.csv")),
    ]:
        if not src_path.exists():
            print(f"[Info] {src_path} not found; skipping H4 correction for {name}.")
            continue
        df = pd.read_csv(src_path)
        # Family-wise correction across all tests in the table, and also per-model family
        df["p_holm_global"] = holm_bonferroni(df["p_value"].values)
        df["p_bh_global"] = benjamini_hochberg(df["p_value"].values)
        df["p_holm_per_model"] = 1.0
        df["p_bh_per_model"] = 1.0
        for m in df["model"].unique():
            mask = df["model"] == m
            df.loc[mask, "p_holm_per_model"] = holm_bonferroni(df.loc[mask, "p_value"].values)
            df.loc[mask, "p_bh_per_model"] = benjamini_hochberg(df.loc[mask, "p_value"].values)
        dest = out_dir / f"stage6_{name}_significance_corrected.csv"
        df.to_csv(dest, index=False)
        print(f"Saved H4 multiple-comparisons table: {dest} ({len(df)} tests)")


# ---------------------------------------------------------------------------
# Plotting Helper
# ---------------------------------------------------------------------------

def plot_stage6_previews(
    rel_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reliability Diagram (equal-mass bins) across 3 backbones
    models = list(rel_df["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 4.0), sharey=True)
    if len(models) == 1:
        axes = [axes]
    colors = {"Raw": "#94A3B8", "Static": "#DC2626", "Ours": "#2563EB"}
    for ax, m in zip(axes, models):
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect")
        for setting in ["Raw", "Static", "Ours"]:
            sub = rel_df[(rel_df["model"] == m) & (rel_df["setting"] == setting) & (rel_df["bin_type"] == "equal_mass")]
            ax.plot(sub["mean_conf"], sub["mean_acc"], marker="o", ms=4, lw=1.6, color=colors[setting], label=setting)
        ax.set_title(f"{m} (Equal-Mass Bins)", fontweight="bold")
        ax.set_xlabel("Mean Confidence")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Empirical Accuracy")
    axes[-1].legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_stage6_reliability.png", dpi=220)
    plt.close()

    # 2. Zero-Shot Transfer Sensitivity over lambda (EBPG & Mask IoU)
    sub_lam = sens_df[sens_df["sweep_type"] == "lambda_sweep"]
    if not sub_lam.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
        m_colors = {"resnet50": "#2563EB", "vit_base_patch16_224": "#0D9488", "convnext_tiny": "#D97706"}
        for m in models:
            sm = sub_lam[sub_lam["model"] == m].sort_values("lambda_val")
            axes[0].plot(sm["lambda_val"], sm["ebpg"], marker="o", lw=1.8, color=m_colors.get(m, "#333"), label=m)
            axes[1].plot(sm["lambda_val"], sm["mask_iou"], marker="s", lw=1.8, color=m_colors.get(m, "#333"), label=m)
        axes[0].set_title("Zero-Shot Pet Sensitivity: EBPG vs. λ", fontweight="bold")
        axes[0].set_xlabel("OOD Sensitivity λ")
        axes[0].set_ylabel("EBPG ↑")
        axes[0].grid(alpha=0.25)
        axes[1].set_title("Zero-Shot Pet Sensitivity: Top-k Mask IoU vs. λ", fontweight="bold")
        axes[1].set_xlabel("OOD Sensitivity λ")
        axes[1].set_ylabel("Top-k Mask IoU ↑")
        axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=False, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig_stage6_transfer_sensitivity.png", dpi=220)
        plt.close()


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_stage6(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # H4: Multiple-comparisons correction on existing Stage 3 & Stage 5 CSVs
    apply_multiple_comparisons_correction(out_dir)

    # Load ImageNette (exact Stage 3 split)
    dataset_root = download_imagenette(Path(args.data_dir))
    all_samples = collect_val_samples(dataset_root)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(all_samples))
    shuffled = [all_samples[i] for i in perm]

    calib_n = min(args.calib_images, len(shuffled) // 2)
    eval_n = min(args.mcal_eval_images, len(shuffled) - calib_n)
    calib_samples = shuffled[:calib_n]
    eval_samples = shuffled[calib_n : calib_n + eval_n]

    # Load Oxford-IIIT Pet (exact Stage 4/5 split)
    pet_root = Path(args.pet_dir)
    ds_trainval = torchvision.datasets.OxfordIIITPet(
        root=str(pet_root), split="trainval", target_types=("category", "segmentation"), download=True
    )
    ds_test = torchvision.datasets.OxfordIIITPet(
        root=str(pet_root), split="test", target_types=("category", "segmentation"), download=True
    )
    pet_rng = np.random.default_rng(args.seed)
    proto_indices = pet_rng.choice(len(ds_trainval), size=min(args.proto_images, len(ds_trainval)), replace=False).tolist()
    pet_eval_indices = pet_rng.choice(len(ds_test), size=min(args.pet_sens_images, len(ds_test)), replace=False).tolist()

    stage3_params = load_stage3_calibration_params(Path("results/stage3/stage3_calibration_comparison.csv"))

    ada_rows: List[Dict] = []
    rel_rows: List[Dict] = []
    cost_rows: List[Dict] = []
    sens_rows: List[Dict] = []
    geom_rows: List[Dict] = []
    mcal_calib_rows: List[Dict] = []
    mcal_attr_rows: List[Dict] = []

    layer_info = {
        "resnet50": {"penultimate": "global_pool (avgpool after layer4, D=2048)", "cam_target": "layer4[-1]"},
        "vit_base_patch16_224": {"penultimate": "norm (CLS token after blocks[-1], D=768)", "cam_target": "blocks[-1].norm1"},
        "convnext_tiny": {"penultimate": "head.norm (global avg pool after stages[-1], D=768)", "cam_target": "stages[-1].blocks[-1]"},
    }

    for model_name in args.models:
        print(f"\n================ Stage 6: {model_name} ================")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        # ---------------------------------------------------------------
        # Part 1 (C2 + H1 fitting time): ImageNette calibration + AdaECE
        # ---------------------------------------------------------------
        tensors, labels = [], []
        for path, cls_idx in calib_samples:
            img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
            tensors.append(preprocess_uint8_to_tensor(np.array(img), mean, std))
            labels.append(cls_idx)
        x_all = torch.cat(tensors, dim=0)
        y_all = torch.tensor(labels, dtype=torch.long)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_fit_start = time.perf_counter()

        clean_logits_list, clean_feats_list = [], []
        with torch.no_grad():
            for i in range(0, len(x_all), args.batch_size):
                xb = x_all[i : i + args.batch_size].to(device)
                lg, ft = forward_with_features(model, xb)
                clean_logits_list.append(lg.cpu())
                clean_feats_list.append(ft.cpu())
        clean_logits = torch.cat(clean_logits_list, dim=0)
        clean_feats = torch.cat(clean_feats_list, dim=0)
        feat_dim = int(clean_feats.shape[1])

        ood_scorer = FastCosineOODScorer().fit(clean_feats, y_all).to(device)
        clean_ood = ood_scorer.score(clean_feats.to(device)).cpu()

        scaler = OODAdaptiveTemperatureScaler()
        t0 = scaler.fit_clean_t0(clean_logits.to(device), y_all.to(device))

        pert_logits_list, pert_ood_list, pert_labels_list = [], [], []
        p_rng = torch.Generator().manual_seed(123)
        with torch.no_grad():
            for frac in [0.25, 0.50, 0.75]:
                for i in range(0, len(x_all), args.batch_size):
                    xb = x_all[i : i + args.batch_size].to(device)
                    blur_b = F.avg_pool2d(xb, kernel_size=21, stride=1, padding=10)
                    m = (torch.rand((xb.shape[0], 1, 14, 14), generator=p_rng) > frac).float().to(device)
                    m = F.interpolate(m, size=(img_size, img_size), mode="nearest")
                    xp = m * xb + (1.0 - m) * blur_b
                    lg, ft = forward_with_features(model, xp)
                    pert_logits_list.append(lg.cpu())
                    pert_ood_list.append(ood_scorer.score(ft).cpu())
                    pert_labels_list.append(y_all[i : i + args.batch_size])

        p_lg_all = torch.cat(pert_logits_list, dim=0)
        p_ood_all = torch.cat(pert_ood_list, dim=0)
        p_y_all = torch.cat(pert_labels_list, dim=0)

        half = len(p_lg_all) // 2
        fit_lg = torch.cat([clean_logits, p_lg_all[:half]], dim=0).to(device)
        fit_ood = torch.cat([clean_ood, p_ood_all[:half]], dim=0).to(device)
        fit_y = torch.cat([y_all, p_y_all[:half]], dim=0).to(device)

        lam = scaler.fit_adaptive_lambda(fit_lg, fit_y, fit_ood, ood_scorer.id_mean_dist, brier_weight=5.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fit_wall_sec = time.perf_counter() - t_fit_start

        # Held-out perturbed evaluation
        ev_lg = p_lg_all[half:].to(device)
        ev_ood = p_ood_all[half:].to(device)
        ev_y = p_y_all[half:].to(device)
        ev_y_np = ev_y.cpu().numpy()

        raw_p = F.softmax(ev_lg, dim=-1)
        stat_p = F.softmax(ev_lg / t0, dim=-1)
        adap_p = F.softmax(scaler.calibrate_logits(ev_lg, ev_ood), dim=-1)

        for setting, p_t, lg_t in [
            ("Raw", raw_p, ev_lg),
            ("Static", stat_p, ev_lg / t0),
            ("Ours", adap_p, scaler.calibrate_logits(ev_lg, ev_ood)),
        ]:
            p_np = p_t.cpu().numpy()
            ece = compute_ece(p_np, ev_y_np, n_bins=15)
            ada_ece, em_bins = compute_adaptive_ece(p_np, ev_y_np, n_bins=15)
            ew_bins = compute_equal_width_bins(p_np, ev_y_np, n_bins=15)
            brier = float(multiclass_brier_score(p_t, ev_y).item())
            nll = float(F.cross_entropy(lg_t, ev_y).item())
            ada_rows.append({
                "model": model_name,
                "setting": setting,
                "n_eval_probes": int(len(ev_y_np)),
                "t0": t0,
                "lambda": lam,
                "ece_15": ece,
                "ada_ece_15": ada_ece,
                "brier": brier,
                "nll": nll,
            })
            for br in em_bins + ew_bins:
                br["model"] = model_name
                br["setting"] = setting
                rel_rows.append(br)

        print(f"  [C2] {model_name}: AdaECE Raw={ada_rows[-3]['ada_ece_15']:.4f}, Static={ada_rows[-2]['ada_ece_15']:.4f}, Ours={ada_rows[-1]['ada_ece_15']:.4f}")

        # Record ImageNette feature geometry
        geom_rows.append({
            "model": model_name,
            "dataset": "ImageNette (10 cls)",
            "feat_dim": feat_dim,
            "clean_ood_mean": float(clean_ood.mean().item()),
            "clean_ood_std": float(clean_ood.std().item()),
            "pert_ood_mean": float(ev_ood.mean().item()),
            "pert_ood_std": float(ev_ood.std().item()),
            "ood_shift_delta": float(ev_ood.mean().item() - clean_ood.mean().item()),
        })

        # ---------------------------------------------------------------
        # Part 2 (H1): FLOPs, Latency, Prototype Memory
        # ---------------------------------------------------------------
        fwd_gflops, fb_gflops = measure_single_pass_gflops(model, img_size, device)
        lat = profile_method_latencies(
            model, model_name, img_size, ood_scorer, scaler, device,
            num_masks=args.num_masks, batch_size=args.batch_size,
        )
        # Analytical overhead of cosine OOD + OLS over RISE_Raw
        # 1 extra clean pass + 256 * (C * D * 2 FLOPs) + OLS (256 * H * W * 5 FLOPs)
        ood_proto_gflops_10 = (args.num_masks * 10 * feat_dim * 2) / 1e9
        ood_proto_gflops_37 = (args.num_masks * 37 * feat_dim * 2) / 1e9
        ols_gflops = (args.num_masks * img_size * img_size * 5) / 1e9
        rise_gflops = args.num_masks * fwd_gflops
        calibood_gflops = (args.num_masks + 1) * fwd_gflops + ood_proto_gflops_37 + ols_gflops

        cost_rows.append({
            "model": model_name,
            "feat_dim": feat_dim,
            "fwd_gflops_1img": fwd_gflops,
            "gradcam_gflops": fb_gflops,
            "rise_raw_gflops_256": rise_gflops,
            "calibood_gflops_256": calibood_gflops,
            "ood_ols_overhead_gflops": ood_proto_gflops_37 + ols_gflops,
            "gradcam_ms": lat["gradcam_ms"],
            "rise_raw_ms": lat["rise_raw_ms"],
            "calibood_ms": lat["calibood_ms"],
            "proto_mem_kb_10cls": (10 * feat_dim * 4) / 1024.0,
            "proto_mem_kb_37cls": (37 * feat_dim * 4) / 1024.0,
            "val_fit_wall_sec": fit_wall_sec,
        })
        print(f"  [H1] {model_name}: 1-fwd={fwd_gflops:.2f} GFLOPs, GradCAM={fb_gflops:.2f} GFLOPs ({lat['gradcam_ms']:.1f}ms), "
              f"RISE={rise_gflops:.1f} GFLOPs ({lat['rise_raw_ms']:.1f}ms), CalibOOD={calibood_gflops:.1f} GFLOPs ({lat['calibood_ms']:.1f}ms), fit={fit_wall_sec:.1f}s")

        # ---------------------------------------------------------------
        # Part 3 (L1): Single-Backbone MCal Comparison on ResNet-50
        # ---------------------------------------------------------------
        if model_name == "resnet50":
            print("  [L1] Running MCal (Diag & Linear) comparison on ResNet-50 / ImageNette...")
            mcal_diag = fit_mcal_head(MCalDiagonalHead(1000), fit_lg.detach(), fit_y.detach(), lr=5e-2, weight_decay=1e-3, steps=300)
            mcal_lin = fit_mcal_head(MCalLinearHead(1000), fit_lg.detach(), fit_y.detach(), lr=2e-3, weight_decay=5e-2, steps=200)

            clean_lg_dev = clean_logits.to(device)
            clean_pred_orig = clean_lg_dev.argmax(dim=-1)

            with torch.no_grad():
                mcal_methods = [
                    ("Raw", ev_lg, clean_lg_dev),
                    ("Static_TS", ev_lg / t0, clean_lg_dev / t0),
                    ("MCal_Diag", mcal_diag(ev_lg), mcal_diag(clean_lg_dev)),
                    ("MCal_Linear", mcal_lin(ev_lg), mcal_lin(clean_lg_dev)),
                    ("CalibOOD_XAI", scaler.calibrate_logits(ev_lg, ev_ood), scaler.calibrate_logits(clean_lg_dev, clean_ood.to(device))),
                ]
                for m_label, ev_out, cl_out in mcal_methods:
                    p_ev = F.softmax(ev_out, dim=-1)
                    p_ev_np = p_ev.cpu().numpy()
                    ece_v = compute_ece(p_ev_np, ev_y_np, n_bins=15)
                    ada_v, _ = compute_adaptive_ece(p_ev_np, ev_y_np, n_bins=15)
                    br_v = float(multiclass_brier_score(p_ev, ev_y).item())
                    nll_v = float(F.cross_entropy(ev_out, ev_y).item())
                    flip_pct = float((cl_out.argmax(dim=-1) != clean_pred_orig).float().mean().item() * 100.0)
                    pert_flip_pct = float((ev_out.argmax(dim=-1) != ev_lg.argmax(dim=-1)).float().mean().item() * 100.0)
                    mcal_calib_rows.append({
                        "model": model_name,
                        "method": m_label,
                        "ece_15": ece_v,
                        "ada_ece_15": ada_v,
                        "brier": br_v,
                        "nll": nll_v,
                        "clean_argmax_flip_pct": flip_pct,
                        "pert_argmax_flip_pct": pert_flip_pct,
                    })

            # Attribution evaluation on N=200 ImageNette images
            masks_eval = generate_smooth_rise_masks(num_masks=args.num_masks, img_size=img_size, seed=42, device=device)
            for idx, (path, _gt) in enumerate(tqdm(eval_samples, desc="L1 MCal Attr (ResNet-50)")):
                img_rgb = np.array(Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR))
                x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
                with torch.no_grad():
                    target_cls = int(model(x).argmax(dim=-1).item())
                base_maps = compute_calibood_v2_and_baselines(
                    model, x, target_cls, masks_eval, ood_scorer, scaler, beta=1.0, batch_size=args.batch_size
                )
                maps_to_eval = {
                    "Centered_RISE": base_maps["Centered_RISE"],
                    "MCal_Diag": compute_mcal_attribution_map(model, x, target_cls, masks_eval, mcal_diag, batch_size=args.batch_size),
                    "MCal_Linear": compute_mcal_attribution_map(model, x, target_cls, masks_eval, mcal_lin, batch_size=args.batch_size),
                    "CalibOOD_XAI": base_maps["CalibOOD_v2_OLS"],
                }
                for m_label, smap in maps_to_eval.items():
                    ev = evaluate_deletion_insertion_batched(
                        model, x, target_cls, smap, ood_scorer, scaler, steps=11
                    )
                    mcal_attr_rows.append({
                        "img_id": idx,
                        "method": m_label,
                        "del_auc_raw": ev["del_auc_raw"],
                        "ins_auc_raw": ev["ins_auc_raw"],
                        "margin_raw": ev["ins_auc_raw"] - ev["del_auc_raw"],
                        "del_auc_cal": ev["del_auc_cal"],
                        "ins_auc_cal": ev["ins_auc_cal"],
                        "margin_cal": ev["ins_auc_cal"] - ev["del_auc_cal"],
                        "sparsity_gini": compute_gini(smap),
                    })

        # ---------------------------------------------------------------
        # Part 4 (H3): Zero-Shot Transfer Sensitivity on Oxford-IIIT Pet
        # ---------------------------------------------------------------
        print(f"  [H3] Running Pet zero-shot (lambda, T0) sensitivity on N={len(pet_eval_indices)} images...")
        pet_ood_scorer = fit_pet_ood_prototypes(
            model, ds_trainval, proto_indices, img_size, mean, std, device, batch_size=args.batch_size
        )
        t0_zs, lam_zs = stage3_params[model_name]
        masks_pet = generate_smooth_rise_masks(num_masks=args.num_masks, img_size=img_size, seed=42, device=device)

        lambda_grid = [0.0, 0.1, 0.25, 0.35, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]
        t0_grid = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
        if round(t0_zs, 4) not in [round(v, 4) for v in t0_grid]:
            t0_grid = sorted(t0_grid + [round(t0_zs, 4)])

        # Accumulators: (sweep_type, lam_val, t0_val) -> list of metric dicts
        sweep_acc: Dict[Tuple[str, float, float], List[Dict[str, float]]] = {}
        for lv in lambda_grid:
            sweep_acc[("lambda_sweep", lv, t0_zs)] = []
        for tv in t0_grid:
            sweep_acc[("t0_sweep", lam_zs, tv)] = []

        pet_clean_oods, pet_pert_oods = [], []

        for idx in tqdm(pet_eval_indices, desc=f"H3 Pet Sens ({model_name})"):
            img_pil, (_cat_id, seg_pil) = ds_test[idx]
            fg_mask = trimap_to_fg_mask(seg_pil, img_size)
            if fg_mask.sum() < 50:
                continue
            img_rgb = np.array(img_pil.convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
            baseline = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)

            with torch.no_grad():
                orig_lg, orig_ft = forward_with_features(model, x)
                target_cls = int(orig_lg.argmax(dim=-1).item())
                pet_clean_oods.append(float(pet_ood_scorer.score(orig_ft).item()))

                # Run forward passes ONCE for all N=256 masks
                all_lg = torch.empty((args.num_masks, orig_lg.shape[-1]), device=device)
                all_ood = torch.empty(args.num_masks, device=device)
                for start in range(0, args.num_masks, args.batch_size):
                    end = min(start + args.batch_size, args.num_masks)
                    xm = masks_pet[start:end] * x + (1.0 - masks_pet[start:end]) * baseline
                    lg, ft = forward_with_features(model, xm)
                    all_lg[start:end] = lg
                    all_ood[start:end] = pet_ood_scorer.score(ft)
                pet_pert_oods.append(float(all_ood.mean().item()))

                excess = torch.clamp(all_ood - pet_ood_scorer.id_mean_dist, min=0.0)

                def _eval_pair(lv: float, tv: float) -> Dict[str, float]:
                    t_vec = tv * (1.0 + lv * excess)
                    p_cal = F.softmax(all_lg / t_vec.unsqueeze(-1), dim=-1)
                    p_t = p_cal[:, target_cls]
                    p_o = p_cal.clone()
                    p_o[:, target_cls] = -1.0
                    margins = p_t - p_o.max(dim=-1).values
                    smap = _weighted_centered_slope(masks_pet, margins, rel_weights=None)
                    loc = compute_localization_metrics(smap, fg_mask)
                    loc["gini"] = compute_gini(smap)
                    return loc

                for lv in lambda_grid:
                    sweep_acc[("lambda_sweep", lv, t0_zs)].append(_eval_pair(lv, t0_zs))
                for tv in t0_grid:
                    sweep_acc[("t0_sweep", lam_zs, tv)].append(_eval_pair(lam_zs, tv))

        geom_rows.append({
            "model": model_name,
            "dataset": "Oxford-IIIT Pet (37 cls)",
            "feat_dim": feat_dim,
            "clean_ood_mean": float(np.mean(pet_clean_oods)),
            "clean_ood_std": float(np.std(pet_clean_oods)),
            "pert_ood_mean": float(np.mean(pet_pert_oods)),
            "pert_ood_std": float(np.std(pet_pert_oods)),
            "ood_shift_delta": float(np.mean(pet_pert_oods) - np.mean(pet_clean_oods)),
        })

        for (stype, lv, tv), recs in sweep_acc.items():
            if not recs:
                continue
            df_r = pd.DataFrame(recs)
            sens_rows.append({
                "model": model_name,
                "sweep_type": stype,
                "lambda_val": lv,
                "t0_val": tv,
                "is_zero_shot_default": (abs(lv - lam_zs) < 1e-4) and (abs(tv - t0_zs) < 1e-4),
                "n_valid": len(df_r),
                "ebpg": float(df_r["ebpg"].mean()),
                "ebpg_std": float(df_r["ebpg"].std()),
                "mask_iou": float(df_r["mask_iou"].mean()),
                "mask_iou_std": float(df_r["mask_iou"].std()),
                "pointing_game": float(df_r["pointing_game"].mean()),
                "gini": float(df_r["gini"].mean()),
            })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save all CSVs
    ada_df = pd.DataFrame(ada_rows)
    rel_df = pd.DataFrame(rel_rows)
    cost_df = pd.DataFrame(cost_rows)
    sens_df = pd.DataFrame(sens_rows)
    geom_df = pd.DataFrame(geom_rows)

    ada_df.to_csv(out_dir / "stage6_adaptive_ece_summary.csv", index=False)
    rel_df.to_csv(out_dir / "stage6_reliability_bins.csv", index=False)
    cost_df.to_csv(out_dir / "stage6_compute_cost.csv", index=False)
    sens_df.to_csv(out_dir / "stage6_transfer_sensitivity.csv", index=False)
    geom_df.to_csv(out_dir / "stage6_feature_geometry.csv", index=False)

    if mcal_calib_rows:
        pd.DataFrame(mcal_calib_rows).to_csv(out_dir / "stage6_mcal_calibration.csv", index=False)
    if mcal_attr_rows:
        df_ma = pd.DataFrame(mcal_attr_rows)
        df_ma.to_csv(out_dir / "stage6_mcal_attribution_raw.csv", index=False)
        df_ma_sum = df_ma.groupby("method", as_index=False).agg(
            del_auc_raw=("del_auc_raw", "mean"),
            ins_auc_raw=("ins_auc_raw", "mean"),
            margin_raw=("margin_raw", "mean"),
            del_auc_cal=("del_auc_cal", "mean"),
            ins_auc_cal=("ins_auc_cal", "mean"),
            margin_cal=("margin_cal", "mean"),
            sparsity_gini=("sparsity_gini", "mean"),
        )
        df_ma_sum.to_csv(out_dir / "stage6_mcal_attribution_summary.csv", index=False)

    # Save reproducibility metadata (M2)
    meta = {
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timm_version": timm.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seed": args.seed,
        "num_masks": args.num_masks,
        "batch_size": args.batch_size,
        "layer_specs": layer_info,
    }
    with open(out_dir / "stage6_reproducibility_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    plot_stage6_previews(rel_df, sens_df, out_dir / "figures")
    print(f"\nStage 6 complete! All outputs saved under {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 Supervisor-Revision Experiments for CalibOOD-XAI")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224", "convnext_tiny"])
    p.add_argument("--data-dir", type=str, default="data/imagenette")
    p.add_argument("--pet-dir", type=str, default="data/oxford_pet")
    p.add_argument("--calib-images", type=int, default=400)
    p.add_argument("--mcal-eval-images", type=int, default=200)
    p.add_argument("--proto-images", type=int, default=400)
    p.add_argument("--pet-sens-images", type=int, default=100)
    p.add_argument("--num-masks", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="results/stage6")
    return p.parse_args()


if __name__ == "__main__":
    run_stage6(parse_args())
