"""Stage 4 Cross-Dataset Validation: Ground-Truth Segmentation Localization on Oxford-IIIT Pet.

Evaluates CalibOOD-XAI (final clean OLS formulation from Stage 3) vs. RISE_Raw, Centered_RISE,
GradCAM, and InputxGrad on Oxford-IIIT Pet (37 fine-grained breeds with pixel-accurate trimap masks)
using ZERO-SHOT calibration transfer (T0, lambda*) from Stage 3 ImageNette calibration!

Metrics:
- EBPG (Energy-Based Pointing Game): fraction of saliency energy inside ground-truth object mask.
- PG (Pointing Game Accuracy): whether argmax saliency pixel lies inside foreground mask.
- Mask IoU: IoU between top-k saliency pixels (k = foreground area) and ground-truth mask.
- Deletion / Insertion AUC (Raw & Calibrated) and Gini Sparsity.
"""

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torchvision
from PIL import Image
from scipy.stats import wilcoxon
from timm.data import resolve_data_config
from tqdm import tqdm

from src.calibration_ood import forward_with_features
from src.calibood_xai import (
    FastCosineOODScorer,
    OODAdaptiveTemperatureScaler,
    compute_calibood_v2_and_baselines,
    compute_gradcam,
    compute_input_x_grad,
    generate_smooth_rise_masks,
)
from src.stage1_diagnostic import preprocess_uint8_to_tensor
from src.stage2_benchmark import evaluate_deletion_insertion_batched

# Verified Stage 3 (T0, lambda*) values fitted on ImageNette for zero-shot transfer
STAGE3_ZERO_SHOT_PARAMS: Dict[str, Tuple[float, float]] = {
    "resnet50": (1.043500, 0.50),
    "vit_base_patch16_224": (0.750288, 0.10),
    "convnext_tiny": (0.744369, 0.35),
}


def load_stage3_calibration_params(stage3_csv: Path) -> Dict[str, Tuple[float, float]]:
    params = dict(STAGE3_ZERO_SHOT_PARAMS)
    if stage3_csv.exists():
        df = pd.read_csv(stage3_csv)
        for _, row in df.iterrows():
            params[str(row["model"])] = (float(row["t0_static"]), float(row["lambda_adaptive"]))
    return params


def trimap_to_fg_mask(trimap_pil: Image.Image, img_size: int) -> np.ndarray:
    """Convert Oxford-IIIT Pet trimap (1=FG, 2=BG, 3=Border) to boolean foreground mask (H, W)."""
    tri = np.array(trimap_pil.resize((img_size, img_size), Image.NEAREST))
    fg = (tri == 1) | (tri == 3)
    return fg


def compute_localization_metrics(smap: np.ndarray, fg_mask: np.ndarray) -> Dict[str, float]:
    """Compute Energy-Based Pointing Game (EBPG), Pointing Game (PG), and Top-k Mask IoU."""
    s = np.maximum(smap.astype(np.float64), 0.0)
    total_energy = float(s.sum()) + 1e-12
    fg_energy = float(s[fg_mask].sum())
    ebpg = fg_energy / total_energy

    # Pointing Game: does peak saliency pixel land inside foreground?
    max_idx = int(np.argmax(s))
    r, c = divmod(max_idx, s.shape[1])
    pg = 1.0 if bool(fg_mask[r, c]) else 0.0

    # Top-k Mask IoU where k = ground-truth foreground pixel count
    k = int(fg_mask.sum())
    if k <= 0 or k >= s.size:
        iou = 0.0
    else:
        flat = s.reshape(-1)
        thresh = np.partition(flat, -k)[-k]
        pred_mask = s >= thresh
        inter = float(np.logical_and(pred_mask, fg_mask).sum())
        union = float(np.logical_or(pred_mask, fg_mask).sum()) + 1e-12
        iou = inter / union

    return {"ebpg": ebpg, "pointing_game": pg, "mask_iou": iou}


def fit_pet_ood_prototypes(
    model: torch.nn.Module,
    ds_trainval,
    indices: List[int],
    img_size: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    device: torch.device,
    batch_size: int = 64,
) -> FastCosineOODScorer:
    tensors, labels = [], []
    for idx in indices:
        img_pil, (cat_id, _seg) = ds_trainval[idx]
        img_rgb = np.array(img_pil.convert("RGB").resize((img_size, img_size), Image.BILINEAR))
        tensors.append(preprocess_uint8_to_tensor(img_rgb, mean, std))
        labels.append(int(cat_id))

    x_all = torch.cat(tensors, dim=0)
    y_all = torch.tensor(labels, dtype=torch.long)

    feats_list = []
    with torch.no_grad():
        for i in range(0, len(x_all), batch_size):
            xb = x_all[i : i + batch_size].to(device)
            _, ft = forward_with_features(model, xb)
            feats_list.append(ft.cpu())

    feats_all = torch.cat(feats_list, dim=0)
    return FastCosineOODScorer().fit(feats_all, y_all).to(device)


def compute_stage4_significance(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["margin_raw"] = df["ins_auc_raw"] - df["del_auc_raw"]
    df["margin_cal"] = df["ins_auc_cal"] - df["del_auc_cal"]
    rows = []
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        ours = sub[sub["method"] == "CalibOOD_XAI"].sort_values("img_id")
        for base_m in ["RISE_Raw", "Centered_RISE", "GradCAM", "InputxGrad"]:
            base = sub[sub["method"] == base_m].sort_values("img_id")
            for col in ["ebpg", "mask_iou", "pointing_game", "del_auc_raw", "margin_raw", "margin_cal", "sparsity_gini"]:
                diff = ours[col].values - base[col].values
                _, pval = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
                win = (diff < 0).mean() * 100.0 if "del_" in col else (diff > 0).mean() * 100.0
                rows.append({
                    "model": model,
                    "vs_baseline": base_m,
                    "metric": col,
                    "delta_mean": float(diff.mean()),
                    "win_rate_pct": float(win),
                    "p_value": float(pval),
                })
    return pd.DataFrame(rows)


def plot_stage4_figures(summary_df: pd.DataFrame, vis_items: List[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = summary_df["model"].unique()
    method_order = ["InputxGrad", "GradCAM", "RISE_Raw", "Centered_RISE", "CalibOOD_XAI"]
    colors = ["#94A3B8", "#64748B", "#D97706", "#0D9488", "#2563EB"]

    # Fig 1: Ground-Truth Localization (EBPG & Mask IoU) across 3 backbones
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(models))
    w = 0.15
    for metric_idx, (col, title) in enumerate([
        ("ebpg", "Energy-Based Pointing Game (EBPG ↑)"),
        ("mask_iou", "Top-k Ground-Truth Mask IoU ↑"),
    ]):
        ax = axes[metric_idx]
        for i, meth in enumerate(method_order):
            vals = [
                float(summary_df[(summary_df["model"] == m) & (summary_df["method"] == meth)][col].iloc[0])
                for m in models
            ]
            ax.bar(x + (i - 2) * w, vals, width=w, label=meth, color=colors[i])
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10)
        ax.set_ylabel(title)
        ax.set_title(f"Oxford-IIIT Pet — {title}", fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if metric_idx == 1:
            ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_stage4_localization_ebpg_iou.png", dpi=220)
    plt.close()

    # Fig 2: Qualitative Localization Grid with Ground-Truth Contour
    if vis_items:
        methods = ["GradCAM", "RISE_Raw", "Centered_RISE", "CalibOOD_XAI"]
        nrows = len(vis_items)
        ncols = 2 + len(methods)
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.7 * nrows))
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, item in enumerate(vis_items):
            axes[r, 0].imshow(item["img_rgb"])
            axes[r, 0].set_title(f"{item['model']} #{item['img_id']}", fontsize=9, fontweight="bold")
            axes[r, 0].axis("off")

            axes[r, 1].imshow(item["img_rgb"])
            axes[r, 1].contour(item["fg_mask"].astype(float), levels=[0.5], colors=["#22C55E"], linewidths=1.8)
            if r == 0:
                axes[r, 1].set_title("GT Mask", fontsize=10, fontweight="bold")
            axes[r, 1].axis("off")

            for c, m in enumerate(methods, start=2):
                axes[r, c].imshow(item["img_rgb"])
                axes[r, c].imshow(item["maps"][m], cmap="jet", alpha=0.46)
                axes[r, c].contour(item["fg_mask"].astype(float), levels=[0.5], colors=["white"], linewidths=1.0, alpha=0.7)
                if r == 0:
                    axes[r, c].set_title(m, fontsize=10, fontweight="bold")
                axes[r, c].axis("off")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig2_stage4_qualitative_masks.png", dpi=220)
        plt.close()


def run_stage4(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    pet_root = Path(args.data_dir) / "oxford_pet"
    print("Downloading/loading Oxford-IIIT Pet (trainval & test)...")
    ds_train = torchvision.datasets.OxfordIIITPet(
        root=str(pet_root), split="trainval", target_types=("category", "segmentation"), download=True
    )
    ds_test = torchvision.datasets.OxfordIIITPet(
        root=str(pet_root), split="test", target_types=("category", "segmentation"), download=True
    )

    rng = np.random.default_rng(args.seed)
    fit_indices = rng.choice(len(ds_train), size=min(args.proto_images, len(ds_train)), replace=False).tolist()
    eval_indices = rng.choice(len(ds_test), size=min(args.num_images, len(ds_test)), replace=False).tolist()

    stage3_params = load_stage3_calibration_params(Path("results/stage3/stage3_calibration_comparison.csv"))
    rows, vis_items = [], []

    for model_name in args.models:
        print(f"\n=== Stage 4 Localization Benchmark (Oxford-IIIT Pet): {model_name} ===")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        ood_scorer = fit_pet_ood_prototypes(
            model, ds_train, fit_indices, img_size, mean, std, device, batch_size=args.batch_size
        )

        # Zero-shot transfer of Stage 3 OOD-Adaptive Temperature parameters!
        t0, lam = stage3_params.get(model_name, (1.0, 0.3))
        adaptive_scaler = OODAdaptiveTemperatureScaler()
        adaptive_scaler.t0 = t0
        adaptive_scaler.lam = lam
        adaptive_scaler.mu_id = ood_scorer.id_mean_dist
        print(f"  Zero-shot transferred calibration: T0={t0:.4f}, lambda={lam:.2f}, mu_ID={ood_scorer.id_mean_dist:.4f}")

        masks = generate_smooth_rise_masks(
            num_masks=args.num_masks, img_size=img_size, grid_size=7, p_keep=0.5, seed=args.seed, device=device
        )

        for img_id, ds_idx in enumerate(tqdm(eval_indices, desc=f"Pet-Loc ({model_name})")):
            img_pil, (_cat_id, seg_pil) = ds_test[ds_idx]
            img_rgb = np.array(img_pil.convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            fg_mask = trimap_to_fg_mask(seg_pil, img_size)
            if fg_mask.sum() < 50:
                continue

            x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
            with torch.no_grad():
                target_cls = int(model(x).argmax(dim=-1).item())

            s_ig = compute_input_x_grad(model, x, target_cls)
            s_gc = compute_gradcam(model, x, target_cls, model_name)
            pert_maps = compute_calibood_v2_and_baselines(
                model=model,
                x=x,
                target_class=target_cls,
                masks=masks,
                ood_scorer=ood_scorer,
                adaptive_scaler=adaptive_scaler,
                beta=0.0,
                batch_size=args.batch_size,
                baseline_mode="blur",
            )

            all_maps = {
                "InputxGrad": s_ig,
                "GradCAM": s_gc,
                "RISE_Raw": pert_maps["RISE_Raw"],
                "Centered_RISE": pert_maps["Centered_RISE"],
                "CalibOOD_XAI": pert_maps["CalibOOD_v2_OLS"],
            }

            if img_id < 2:
                vis_items.append({
                    "model": model_name,
                    "img_id": img_id,
                    "img_rgb": img_rgb,
                    "fg_mask": fg_mask,
                    "maps": all_maps,
                })

            for m_name, smap in all_maps.items():
                loc = compute_localization_metrics(smap, fg_mask)
                faith = evaluate_deletion_insertion_batched(
                    model, x, target_cls, smap, ood_scorer, adaptive_scaler, steps=11
                )
                rec = {"model": model_name, "img_id": img_id, "method": m_name}
                rec.update(loc)
                rec.update(faith)
                rows.append(rec)

        del model, masks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    summary_df = (
        df.groupby(["model", "method"])
        .agg(
            ebpg=("ebpg", "mean"),
            pointing_game=("pointing_game", "mean"),
            mask_iou=("mask_iou", "mean"),
            del_auc_raw=("del_auc_raw", "mean"),
            ins_auc_raw=("ins_auc_raw", "mean"),
            del_auc_cal=("del_auc_cal", "mean"),
            ins_auc_cal=("ins_auc_cal", "mean"),
            sparsity_gini=("sparsity_gini", "mean"),
        )
        .reset_index()
    )
    summary_df["margin_raw"] = summary_df["ins_auc_raw"] - summary_df["del_auc_raw"]
    summary_df["margin_cal"] = summary_df["ins_auc_cal"] - summary_df["del_auc_cal"]
    sig_df = compute_stage4_significance(df)

    df.to_csv(out_dir / "stage4_metrics.csv", index=False)
    summary_df.to_csv(out_dir / "stage4_summary.csv", index=False)
    sig_df.to_csv(out_dir / "stage4_significance.csv", index=False)

    plot_stage4_figures(summary_df, vis_items, fig_dir)
    print(f"\nSaved Stage 4 localization results to: {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalibOOD-XAI Stage 4 Oxford-IIIT Pet Localization Benchmark")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224", "convnext_tiny"])
    p.add_argument("--proto-images", type=int, default=400)
    p.add_argument("--num-images", type=int, default=200)
    p.add_argument("--num-masks", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="results/stage4")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_stage4(parse_args())
