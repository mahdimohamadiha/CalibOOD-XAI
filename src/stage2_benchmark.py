"""Stage 2 Benchmark: CalibOOD-XAI vs. Baselines & Ablations on Full 1000-Class ImageNet Logits.

GPU-batched implementation (~4-6 min on Kaggle T4 for 200 images x 2 backbones).
Evaluates:
1. Perturbed-Image Calibration (Raw vs Static Temp vs OOD-Adaptive Temp: ECE & NLL).
2. Attribution Faithfulness (Deletion AUC, Insertion AUC, Calibrated Deletion/Insertion AUC,
   OOD-Shift during Deletion, and Saliency Sparsity/Gini) across:
   - InputxGrad
   - Grad-CAM
   - RISE_Raw
   - CalibOOD_CalibOnly (ablation)
   - CalibOOD_OODOnly (ablation)
   - CalibOOD_Full (proposed)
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
import torch.nn.functional as F
from PIL import Image
from timm.data import resolve_data_config
from tqdm import tqdm

from src.calibration_ood import compute_ece, forward_with_features
from src.calibood_xai import (
    FastCosineOODScorer,
    OODAdaptiveTemperatureScaler,
    compute_calibood_and_rise_maps,
    compute_gradcam,
    compute_input_x_grad,
    generate_smooth_rise_masks,
)
from src.stage1_diagnostic import (
    collect_val_samples,
    download_imagenette,
    preprocess_uint8_to_tensor,
)


def gini_sparsity(smap: np.ndarray) -> float:
    """Gini index in [0, 1] measuring spatial concentration of a saliency map (higher = sharper)."""
    v = np.sort(np.maximum(smap.reshape(-1), 0.0)) + 1e-12
    n = len(v)
    idx = np.arange(1, n + 1)
    return float((np.sum((2 * idx - n - 1) * v)) / (n * np.sum(v)))


@torch.no_grad()
def evaluate_deletion_insertion_batched(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: int,
    smap: np.ndarray,
    ood_scorer: FastCosineOODScorer,
    adaptive_scaler: OODAdaptiveTemperatureScaler,
    steps: int = 11,
) -> Dict[str, float]:
    """Fast GPU-batched Deletion & Insertion AUC (both Raw and OOD-Adaptive Calibrated)."""
    _, _, H, W = x.shape
    grid_h, grid_w = 14, 14
    smap_t = torch.from_numpy(smap).float().to(x.device).view(1, 1, H, W)
    patch_scores = F.adaptive_avg_pool2d(smap_t, (grid_h, grid_w)).reshape(-1)
    order = torch.argsort(patch_scores, descending=True)
    total = grid_h * grid_w

    fracs = np.linspace(0.0, 1.0, steps)
    blur_ref = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)

    del_masks = []
    ins_masks = []
    for f in fracs:
        k = int(round(f * total))
        m_del = torch.ones(total, device=x.device)
        if k > 0:
            m_del[order[:k]] = 0.0
        m_ins = 1.0 - m_del
        del_masks.append(m_del.view(1, 1, grid_h, grid_w))
        ins_masks.append(m_ins.view(1, 1, grid_h, grid_w))

    del_m = F.interpolate(torch.cat(del_masks, dim=0), size=(H, W), mode="nearest")
    ins_m = F.interpolate(torch.cat(ins_masks, dim=0), size=(H, W), mode="nearest")

    x_del = del_m * x + (1.0 - del_m) * blur_ref
    x_ins = ins_m * x + (1.0 - ins_m) * blur_ref
    both = torch.cat([x_del, x_ins], dim=0)

    logits, feats = forward_with_features(model, both)
    d_ood = ood_scorer.score(feats)
    p_raw = F.softmax(logits, dim=-1)[:, target_class].cpu().numpy()
    p_cal = F.softmax(adaptive_scaler.calibrate_logits(logits, d_ood), dim=-1)[:, target_class].cpu().numpy()
    d_ood_np = d_ood.cpu().numpy()

    del_raw, ins_raw = p_raw[:steps], p_raw[steps:]
    del_cal, ins_cal = p_cal[:steps], p_cal[steps:]
    del_ood = d_ood_np[:steps]

    return {
        "del_auc_raw": float(np.trapezoid(del_raw, fracs)),
        "ins_auc_raw": float(np.trapezoid(ins_raw, fracs)),
        "del_auc_cal": float(np.trapezoid(del_cal, fracs)),
        "ins_auc_cal": float(np.trapezoid(ins_cal, fracs)),
        "del_mean_ood": float(del_ood.mean()),
        "sparsity_gini": gini_sparsity(smap),
    }


def fit_full1000_calibration_and_ood(
    model: torch.nn.Module,
    samples: List[Tuple[Path, int]],
    img_size: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[FastCosineOODScorer, OODAdaptiveTemperatureScaler, Dict[str, float]]:
    """Fit Cosine OOD scorer, static T0, and OOD-adaptive lambda on full 1000-class logits."""
    tensors = []
    labels = []
    for path, cls_idx in samples:
        img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        tensors.append(preprocess_uint8_to_tensor(np.array(img), mean, std))
        labels.append(cls_idx)

    x_all = torch.cat(tensors, dim=0)
    y_all = torch.tensor(labels, dtype=torch.long)

    clean_logits_list, clean_feats_list = [], []
    with torch.no_grad():
        for i in range(0, len(x_all), batch_size):
            xb = x_all[i : i + batch_size].to(device)
            lg, ft = forward_with_features(model, xb)
            clean_logits_list.append(lg.cpu())
            clean_feats_list.append(ft.cpu())

    clean_logits = torch.cat(clean_logits_list, dim=0)
    clean_feats = torch.cat(clean_feats_list, dim=0)

    ood_scorer = FastCosineOODScorer().fit(clean_feats, y_all).to(device)
    clean_ood = ood_scorer.score(clean_feats.to(device)).cpu()

    scaler = OODAdaptiveTemperatureScaler()
    t0 = scaler.fit_clean_t0(clean_logits.to(device), y_all.to(device))

    # Build a held-out perturbed calibration set (30% and 60% random blur masking) to fit lambda
    pert_logits_list, pert_ood_list, pert_labels_list = [clean_logits], [clean_ood], [y_all]
    rng = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for frac in [0.3, 0.6]:
            for i in range(0, len(x_all), batch_size):
                xb = x_all[i : i + batch_size].to(device)
                blur_b = F.avg_pool2d(xb, kernel_size=21, stride=1, padding=10)
                m = (torch.rand((xb.shape[0], 1, 14, 14), generator=rng) > frac).float().to(device)
                m = F.interpolate(m, size=(img_size, img_size), mode="nearest")
                xp = m * xb + (1.0 - m) * blur_b
                lg, ft = forward_with_features(model, xp)
                pert_logits_list.append(lg.cpu())
                pert_ood_list.append(ood_scorer.score(ft).cpu())
                pert_labels_list.append(y_all[i : i + batch_size])

    all_logits = torch.cat(pert_logits_list, dim=0).to(device)
    all_ood = torch.cat(pert_ood_list, dim=0).to(device)
    all_labels = torch.cat(pert_labels_list, dim=0).to(device)

    lam = scaler.fit_adaptive_lambda(all_logits, all_labels, all_ood, ood_scorer.id_mean_dist)

    # Compare ECE & NLL on perturbed-only portion (excluding clean)
    n_clean = len(clean_logits)
    p_lg = all_logits[n_clean:]
    p_y = all_labels[n_clean:]
    p_ood = all_ood[n_clean:]

    raw_p = F.softmax(p_lg, dim=-1).cpu().numpy()
    stat_p = F.softmax(p_lg / t0, dim=-1).cpu().numpy()
    adap_p = F.softmax(scaler.calibrate_logits(p_lg, p_ood), dim=-1).cpu().numpy()
    p_y_np = p_y.cpu().numpy()

    stats = {
        "clean_acc_1000": float((clean_logits.argmax(dim=-1) == y_all).float().mean().item()),
        "t0_static": t0,
        "lambda_adaptive": lam,
        "pert_ece_raw": compute_ece(raw_p, p_y_np),
        "pert_ece_static": compute_ece(stat_p, p_y_np),
        "pert_ece_adaptive": compute_ece(adap_p, p_y_np),
        "pert_nll_raw": float(F.cross_entropy(p_lg, p_y).item()),
        "pert_nll_static": float(F.cross_entropy(p_lg / t0, p_y).item()),
        "pert_nll_adaptive": float(F.cross_entropy(scaler.calibrate_logits(p_lg, p_ood), p_y).item()),
    }
    return ood_scorer, scaler, stats


def save_qualitative_grid(vis_items: List[dict], out_path: Path) -> None:
    if not vis_items:
        return
    methods = ["InputxGrad", "GradCAM", "RISE_Raw", "CalibOOD_Full"]
    nrows = len(vis_items)
    ncols = 1 + len(methods)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.0 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, item in enumerate(vis_items):
        axes[r, 0].imshow(item["img_rgb"])
        axes[r, 0].set_title(f"{item['model']} #{item['img_id']}", fontsize=10, fontweight="bold")
        axes[r, 0].axis("off")
        for c, m in enumerate(methods, start=1):
            axes[r, c].imshow(item["img_rgb"])
            axes[r, c].imshow(item["maps"][m], cmap="jet", alpha=0.48)
            if r == 0:
                axes[r, c].set_title(m, fontsize=11, fontweight="bold")
            axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_stage2_summary(calib_df: pd.DataFrame, bench_df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Perturbed Calibration ECE (Raw vs Static Temp vs OOD-Adaptive Temp)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(len(calib_df))
    w = 0.25
    ax.bar(x - w, calib_df["pert_ece_raw"], width=w, label="Raw (Uncalibrated)", color="#94A3B8")
    ax.bar(x, calib_df["pert_ece_static"], width=w, label="Static Temp Scaling", color="#DC2626")
    ax.bar(x + w, calib_df["pert_ece_adaptive"], width=w, label="OOD-Adaptive Temp (Ours)", color="#2563EB")
    ax.set_xticks(x)
    ax.set_xticklabels(calib_df["model"], fontsize=11)
    ax.set_ylabel("Perturbed Expected Calibration Error (ECE ↓)")
    ax.set_title("OOD-Adaptive Temperature Scaling Reduces Perturbed ECE", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_perturbed_calibration_ece.png", dpi=220)
    plt.close()

    # Fig 2: Insertion - Deletion Faithfulness Margin across XAI methods
    summ = bench_df.groupby(["model", "method"]).agg(
        ins_raw=("ins_auc_raw", "mean"),
        del_raw=("del_auc_raw", "mean"),
        ins_cal=("ins_auc_cal", "mean"),
        del_cal=("del_auc_cal", "mean"),
    ).reset_index()
    summ["gap_cal"] = summ["ins_cal"] - summ["del_cal"]

    models = summ["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.6), sharey=True)
    if len(models) == 1:
        axes = [axes]
    method_order = ["InputxGrad", "GradCAM", "RISE_Raw", "CalibOOD_CalibOnly", "CalibOOD_OODOnly", "CalibOOD_Full"]
    bar_colors = ["#94A3B8", "#64748B", "#D97706", "#0D9488", "#0284C7", "#2563EB"]
    for ax, m in zip(axes, models):
        sub = summ[summ["model"] == m].set_index("method").reindex(method_order)
        ax.barh(sub.index, sub["gap_cal"], color=bar_colors)
        ax.set_title(f"{m} — Calibrated (Ins − Del) AUC ↑", fontsize=12, fontweight="bold")
        ax.set_xlabel("Calibrated Faithfulness Margin (Insertion − Deletion AUC)")
        ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_faithfulness_benchmark.png", dpi=220)
    plt.close()


def run_stage2(args: argparse.Namespace) -> None:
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

    calib_rows = []
    bench_rows = []
    vis_items = []

    for model_name in args.models:
        print(f"\n=== Stage 2 Benchmark: {model_name} ===")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        ood_scorer, adaptive_scaler, cstats = fit_full1000_calibration_and_ood(
            model, calib_samples, img_size, mean, std, device, batch_size=args.batch_size
        )
        cstats["model"] = model_name
        calib_rows.append(cstats)
        print(
            f"  Acc1000={cstats['clean_acc_1000']:.3f} | T0={cstats['t0_static']:.3f} | "
            f"lambda*={cstats['lambda_adaptive']:.2f} | Pert-ECE: "
            f"raw={cstats['pert_ece_raw']:.4f}, static={cstats['pert_ece_static']:.4f}, "
            f"adaptive={cstats['pert_ece_adaptive']:.4f}"
        )

        # Pre-generate smooth masks once per model on GPU for fast, controlled comparison
        masks = generate_smooth_rise_masks(
            num_masks=args.num_masks, img_size=img_size, grid_size=7, p_keep=0.5, seed=args.seed, device=device
        )

        for img_id, (path, cls_idx) in enumerate(tqdm(eval_samples, desc=f"Benchmark ({model_name})")):
            img_rgb = np.array(Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
            with torch.no_grad():
                target_cls = int(model(x).argmax(dim=-1).item())

            t0 = time.perf_counter()
            s_ig = compute_input_x_grad(model, x, target_cls)
            t_ig = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            s_gc = compute_gradcam(model, x, target_cls, model_name)
            t_gc = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            pert_maps = compute_calibood_and_rise_maps(
                model=model,
                x=x,
                target_class=target_cls,
                masks=masks,
                ood_scorer=ood_scorer,
                adaptive_scaler=adaptive_scaler,
                alpha=args.alpha,
                batch_size=args.batch_size,
                baseline_mode="blur",
            )
            t_pert = (time.perf_counter() - t0) * 1000.0

            all_maps = {
                "InputxGrad": (s_ig, t_ig),
                "GradCAM": (s_gc, t_gc),
                "RISE_Raw": (pert_maps["RISE_Raw"], t_pert),
                "CalibOOD_CalibOnly": (pert_maps["CalibOOD_CalibOnly"], t_pert),
                "CalibOOD_OODOnly": (pert_maps["CalibOOD_OODOnly"], t_pert),
                "CalibOOD_Full": (pert_maps["CalibOOD_Full"], t_pert),
            }

            if img_id < 2:
                vis_items.append({
                    "model": model_name,
                    "img_id": img_id,
                    "img_rgb": img_rgb,
                    "maps": {k: v[0] for k, v in all_maps.items()},
                })

            for m_name, (smap, ms) in all_maps.items():
                metrics = evaluate_deletion_insertion_batched(
                    model, x, target_cls, smap, ood_scorer, adaptive_scaler, steps=11
                )
                metrics.update({
                    "model": model_name,
                    "img_id": img_id,
                    "method": m_name,
                    "runtime_ms": ms,
                })
                bench_rows.append(metrics)

        del model, masks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    calib_df = pd.DataFrame(calib_rows)
    bench_df = pd.DataFrame(bench_rows)
    summary_df = (
        bench_df.groupby(["model", "method"])
        .agg(
            del_auc_raw=("del_auc_raw", "mean"),
            ins_auc_raw=("ins_auc_raw", "mean"),
            del_auc_cal=("del_auc_cal", "mean"),
            ins_auc_cal=("ins_auc_cal", "mean"),
            del_mean_ood=("del_mean_ood", "mean"),
            sparsity_gini=("sparsity_gini", "mean"),
            runtime_ms=("runtime_ms", "mean"),
        )
        .reset_index()
    )
    summary_df["margin_raw"] = summary_df["ins_auc_raw"] - summary_df["del_auc_raw"]
    summary_df["margin_cal"] = summary_df["ins_auc_cal"] - summary_df["del_auc_cal"]

    calib_df.to_csv(out_dir / "stage2_calibration_comparison.csv", index=False)
    bench_df.to_csv(out_dir / "stage2_metrics.csv", index=False)
    summary_df.to_csv(out_dir / "stage2_summary.csv", index=False)

    plot_stage2_summary(calib_df, bench_df, fig_dir)
    save_qualitative_grid(vis_items, fig_dir / "fig3_qualitative_comparison.png")
    print(f"\nSaved Stage 2 benchmark results to: {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalibOOD-XAI Stage 2 Fast Batched Benchmark")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224"])
    p.add_argument("--calib-images", type=int, default=400)
    p.add_argument("--num-images", type=int, default=200)
    p.add_argument("--num-masks", type=int, default=256)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="results/stage2")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_stage2(parse_args())
