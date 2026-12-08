"""Stage 1 Diagnostic Failure Experiment for CalibOOD-XAI.

Quantifies how standard occlusion perturbations (zero, blur, inpainting) induce:
1. Feature-space OOD shift (Mahalanobis & Cosine distance to in-distribution embeddings), and
2. Calibration divergence (raw vs. temperature-scaled confidence & predictive entropy).
"""

import argparse
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from tqdm import tqdm

from src.calibration_ood import (
    FeatureOODScorer,
    TemperatureScaler,
    compute_ece,
    forward_with_features,
    predictive_entropy,
)
from src.perturbations import apply_perturbation, build_patch_mask

# Exact ImageNet-1k class indices for ImageNette's 10 WordNet synsets
IMAGENETTE_SYNSET_TO_IDX: Dict[str, int] = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"


def download_imagenette(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = data_dir / "imagenette2-320"
    if (extracted / "val").exists():
        return extracted

    archive = data_dir / "imagenette2-320.tgz"
    if not archive.exists():
        print(f"Downloading ImageNette from {IMAGENETTE_URL} ...")
        urllib.request.urlretrieve(IMAGENETTE_URL, archive)

    print("Extracting ImageNette ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=data_dir)
    return extracted


def collect_val_samples(dataset_root: Path) -> List[Tuple[Path, int]]:
    val_dir = dataset_root / "val"
    samples: List[Tuple[Path, int]] = []
    for synset, cls_idx in sorted(IMAGENETTE_SYNSET_TO_IDX.items()):
        cls_dir = val_dir / synset
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.JPEG")):
            samples.append((img_path, cls_idx))
    return samples


def compute_input_grad_patch_grid(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    target_class: int,
    grid_size: int = 14,
) -> np.ndarray:
    """Fast model-agnostic gradient saliency aggregated to a (grid_size x grid_size) patch map."""
    model.zero_grad(set_to_none=True)
    x_req = x_tensor.detach().clone().requires_grad_(True)
    logits = model(x_req)
    score = logits[0, target_class]
    score.backward()
    grad_abs = (x_req.grad.detach().abs() * x_req.detach().abs()).sum(dim=1, keepdim=True)
    pooled = F.adaptive_avg_pool2d(grad_abs, (grid_size, grid_size))
    return pooled[0, 0].cpu().numpy()


def preprocess_uint8_to_tensor(img_uint8: np.ndarray, mean: Tuple[float, ...], std: Tuple[float, ...]) -> torch.Tensor:
    arr = img_uint8.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return ((t - mean_t) / std_t).unsqueeze(0)


def fit_calibration_and_ood(
    model: torch.nn.Module,
    samples: List[Tuple[Path, int]],
    img_size: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    device: torch.device,
) -> Tuple[TemperatureScaler, FeatureOODScorer, Dict[str, float]]:
    logits_list = []
    feats_list = []
    labels_list = []

    for path, cls_idx in tqdm(samples, desc="Fitting calibration & OOD stats", leave=False):
        img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        x = preprocess_uint8_to_tensor(np.array(img), mean, std).to(device)
        logits, feats = forward_with_features(model, x)
        logits_list.append(logits.cpu())
        feats_list.append(feats.cpu().numpy())
        labels_list.append(cls_idx)

    logits_all = torch.cat(logits_list, dim=0)
    feats_all = np.concatenate(feats_list, axis=0)
    labels_all = torch.tensor(labels_list, dtype=torch.long)

    # Fit temperature scaling on the 10-class subset logits for clean calibration
    subset_indices = sorted(IMAGENETTE_SYNSET_TO_IDX.values())
    idx_to_local = {idx: i for i, idx in enumerate(subset_indices)}
    local_labels = torch.tensor([idx_to_local[y] for y in labels_list], dtype=torch.long)
    subset_logits = logits_all[:, subset_indices]

    raw_probs = F.softmax(subset_logits, dim=-1).numpy()
    ece_before = compute_ece(raw_probs, local_labels.numpy())

    scaler = TemperatureScaler()
    temp = scaler.fit(subset_logits.to(device), local_labels.to(device))

    cal_probs = F.softmax(scaler.calibrate_logits(subset_logits), dim=-1).numpy()
    ece_after = compute_ece(cal_probs, local_labels.numpy())
    acc = float((raw_probs.argmax(axis=1) == local_labels.numpy()).mean())

    ood_scorer = FeatureOODScorer().fit(feats_all, np.array(labels_list))
    stats = {
        "val_acc_10class": acc,
        "temperature": temp,
        "ece_before": ece_before,
        "ece_after": ece_after,
    }
    return scaler, ood_scorer, stats


def plot_diagnostics(df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = df["model"].unique()
    methods = df["perturbation"].unique()
    colors = {
        "zero": "#DC2626",
        "blur": "#D97706",
        "inpaint_telea": "#2563EB",
        "inpaint_lama": "#0D9488",
    }

    # Figure 1: Feature-Space OOD Shift (Mahalanobis) vs Deletion Fraction
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.6), sharey=False)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        sub = df[(df["model"] == m) & (df["mask_mode"] == "morf")]
        for meth in methods:
            g = sub[sub["perturbation"] == meth].groupby("deletion_frac")["maha_ood_dist"].mean()
            ax.plot(g.index * 100, g.values, marker="o", linewidth=2.2, label=meth, color=colors.get(meth, None))
        ax.set_title(f"{m} — Feature-Space OOD Shift (MoRF)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Deleted Image Area (%)")
        ax.set_ylabel("Min Mahalanobis OOD Distance")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_ood_shift_vs_deletion.png", dpi=220)
    plt.close()

    # Figure 2: Raw vs Calibrated Confidence & Entropy under Perturbation
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.6), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        sub = df[(df["model"] == m) & (df["mask_mode"] == "morf")]
        for meth in methods:
            g_raw = sub[sub["perturbation"] == meth].groupby("deletion_frac")["raw_target_prob"].mean()
            g_cal = sub[sub["perturbation"] == meth].groupby("deletion_frac")["calib_target_prob"].mean()
            c = colors.get(meth, None)
            ax.plot(g_raw.index * 100, g_raw.values, marker="o", linewidth=2.0, label=f"{meth} (raw)", color=c)
            ax.plot(g_cal.index * 100, g_cal.values, marker="s", linestyle="--", linewidth=1.8, label=f"{meth} (calib)", color=c, alpha=0.75)
        ax.set_title(f"{m} — Raw vs. Calibrated Deletion Curve", fontsize=12, fontweight="bold")
        ax.set_xlabel("Deleted Image Area (%)")
        ax.set_ylabel("Target Class Probability")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_calibration_overconfidence.png", dpi=220)
    plt.close()


def run_stage1(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset_root = download_imagenette(Path(args.data_dir))
    all_samples = collect_val_samples(dataset_root)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(all_samples))
    shuffled = [all_samples[i] for i in perm]

    calib_n = min(args.calib_images, len(shuffled) // 2)
    eval_n = min(args.num_images, len(shuffled) - calib_n)
    calib_samples = shuffled[:calib_n]
    eval_samples = shuffled[calib_n : calib_n + eval_n]
    print(f"Split: {len(calib_samples)} calibration/OOD-fit images | {len(eval_samples)} evaluation images")

    fractions = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
    perturbations = args.perturbations
    subset_indices = sorted(IMAGENETTE_SYNSET_TO_IDX.values())
    idx_to_local = {idx: i for i, idx in enumerate(subset_indices)}

    records = []
    calib_report = []

    for model_name in args.models:
        print(f"\n=== Evaluating model: {model_name} ===")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        scaler, ood_scorer, stats = fit_calibration_and_ood(
            model, calib_samples, img_size, mean, std, device
        )
        stats["model"] = model_name
        calib_report.append(stats)
        print(
            f"  10-class Acc={stats['val_acc_10class']:.3f} | "
            f"Temp={stats['temperature']:.3f} | "
            f"ECE: {stats['ece_before']:.4f} -> {stats['ece_after']:.4f}"
        )

        for img_id, (path, cls_idx) in enumerate(tqdm(eval_samples, desc=f"Diagnostic ({model_name})")):
            img_rgb = np.array(Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            x_orig = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)

            with torch.no_grad():
                logits_orig, _ = forward_with_features(model, x_orig)
                orig_pred = int(logits_orig[0, subset_indices].argmax().item())
            target_global = subset_indices[orig_pred]
            target_local = orig_pred

            imp_grid = compute_input_grad_patch_grid(model, x_orig, target_global, grid_size=14)

            for mask_mode in ["morf", "random"]:
                for meth in perturbations:
                    for frac in fractions:
                        mask = build_patch_mask(imp_grid, frac, img_size, img_size, mode=mask_mode, rng=rng)
                        pert_rgb = apply_perturbation(img_rgb, mask, method=meth)
                        x_pert = preprocess_uint8_to_tensor(pert_rgb, mean, std).to(device)

                        with torch.no_grad():
                            logits_p, feats_p = forward_with_features(model, x_pert)
                            sub_logits = logits_p[:, subset_indices]
                            raw_p = F.softmax(sub_logits, dim=-1)
                            cal_p = F.softmax(scaler.calibrate_logits(sub_logits), dim=-1)

                            raw_ent = float(predictive_entropy(raw_p).item())
                            cal_ent = float(predictive_entropy(cal_p).item())
                            raw_tprob = float(raw_p[0, target_local].item())
                            cal_tprob = float(cal_p[0, target_local].item())
                            raw_max = float(raw_p.max().item())
                            cal_max = float(cal_p.max().item())
                            pred_changed = int(int(raw_p.argmax(dim=-1).item()) != target_local)

                        maha, cosd = ood_scorer.score_batch(feats_p.cpu().numpy())
                        records.append({
                            "model": model_name,
                            "img_id": img_id,
                            "true_local": idx_to_local[cls_idx],
                            "mask_mode": mask_mode,
                            "perturbation": meth,
                            "deletion_frac": frac,
                            "raw_target_prob": raw_tprob,
                            "calib_target_prob": cal_tprob,
                            "raw_max_conf": raw_max,
                            "calib_max_conf": cal_max,
                            "raw_entropy": raw_ent,
                            "calib_entropy": cal_ent,
                            "maha_ood_dist": float(maha[0]),
                            "cosine_ood_dist": float(cosd[0]),
                            "pred_changed": pred_changed,
                        })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "stage1_metrics.csv", index=False)

    summary = (
        df.groupby(["model", "mask_mode", "perturbation", "deletion_frac"])
        .agg(
            raw_target_prob=("raw_target_prob", "mean"),
            calib_target_prob=("calib_target_prob", "mean"),
            raw_entropy=("raw_entropy", "mean"),
            calib_entropy=("calib_entropy", "mean"),
            maha_ood_dist=("maha_ood_dist", "mean"),
            cosine_ood_dist=("cosine_ood_dist", "mean"),
            flip_rate=("pred_changed", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "stage1_summary.csv", index=False)
    pd.DataFrame(calib_report).to_csv(out_dir / "stage1_calibration_stats.csv", index=False)

    plot_diagnostics(df, out_dir / "figures")
    print(f"\nSaved Stage 1 results to: {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalibOOD-XAI Stage 1 Diagnostic Experiment")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224"])
    p.add_argument("--perturbations", nargs="+", default=["zero", "blur", "inpaint_telea"])
    p.add_argument("--calib-images", type=int, default=400)
    p.add_argument("--num-images", type=int, default=200)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_stage1(parse_args())
