"""Stage 3 Benchmark: CalibOOD-XAI v2 (WLS + Joint Brier/NLL Adaptive Temp) across 3 Backbones.

Evaluates ResNet-50 (CNN), ViT-B/16 (Transformer), and ConvNeXt-Tiny (Modern ConvNet)
on full 1000-class ImageNet logits with paired Wilcoxon significance tests.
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
from scipy.stats import wilcoxon
from timm.data import resolve_data_config
from tqdm import tqdm

from src.calibration_ood import compute_ece, forward_with_features
from src.calibood_xai import (
    FastCosineOODScorer,
    OODAdaptiveTemperatureScaler,
    compute_calibood_v2_and_baselines,
    compute_gradcam,
    compute_input_x_grad,
    generate_smooth_rise_masks,
    multiclass_brier_score,
)
from src.stage1_diagnostic import (
    collect_val_samples,
    download_imagenette,
    preprocess_uint8_to_tensor,
)
from src.stage2_benchmark import evaluate_deletion_insertion_batched


def fit_stage3_calibration_and_ood(
    model: torch.nn.Module,
    samples: List[Tuple[Path, int]],
    img_size: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    device: torch.device,
    batch_size: int = 64,
    brier_weight: float = 5.0,
) -> Tuple[FastCosineOODScorer, OODAdaptiveTemperatureScaler, Dict[str, float]]:
    tensors, labels = [], []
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

    # Build perturbed calibration set (25%, 50%, 75% random blur masking)
    pert_logits_list, pert_ood_list, pert_labels_list = [], [], []
    rng = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for frac in [0.25, 0.50, 0.75]:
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

    # Split perturbed set 50/50 into lambda-fit and held-out calibration test (no leakage!)
    p_lg_all = torch.cat(pert_logits_list, dim=0)
    p_ood_all = torch.cat(pert_ood_list, dim=0)
    p_y_all = torch.cat(pert_labels_list, dim=0)

    half = len(p_lg_all) // 2
    fit_lg = torch.cat([clean_logits, p_lg_all[:half]], dim=0).to(device)
    fit_ood = torch.cat([clean_ood, p_ood_all[:half]], dim=0).to(device)
    fit_y = torch.cat([y_all, p_y_all[:half]], dim=0).to(device)

    lam = scaler.fit_adaptive_lambda(fit_lg, fit_y, fit_ood, ood_scorer.id_mean_dist, brier_weight=brier_weight)

    # Evaluate on strictly held-out perturbed half
    ev_lg = p_lg_all[half:].to(device)
    ev_ood = p_ood_all[half:].to(device)
    ev_y = p_y_all[half:].to(device)
    ev_y_np = ev_y.cpu().numpy()

    raw_p = F.softmax(ev_lg, dim=-1)
    stat_p = F.softmax(ev_lg / t0, dim=-1)
    adap_p = F.softmax(scaler.calibrate_logits(ev_lg, ev_ood), dim=-1)

    stats = {
        "clean_acc_1000": float((clean_logits.argmax(dim=-1) == y_all).float().mean().item()),
        "t0_static": t0,
        "lambda_adaptive": lam,
        "pert_ece_raw": compute_ece(raw_p.cpu().numpy(), ev_y_np),
        "pert_ece_static": compute_ece(stat_p.cpu().numpy(), ev_y_np),
        "pert_ece_adaptive": compute_ece(adap_p.cpu().numpy(), ev_y_np),
        "pert_brier_raw": float(multiclass_brier_score(raw_p, ev_y).item()),
        "pert_brier_static": float(multiclass_brier_score(stat_p, ev_y).item()),
        "pert_brier_adaptive": float(multiclass_brier_score(adap_p, ev_y).item()),
        "pert_nll_raw": float(F.cross_entropy(ev_lg, ev_y).item()),
        "pert_nll_static": float(F.cross_entropy(ev_lg / t0, ev_y).item()),
        "pert_nll_adaptive": float(F.cross_entropy(scaler.calibrate_logits(ev_lg, ev_ood), ev_y).item()),
    }
    return ood_scorer, scaler, stats


def compute_significance_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["margin_raw"] = df["ins_auc_raw"] - df["del_auc_raw"]
    df["margin_cal"] = df["ins_auc_cal"] - df["del_auc_cal"]
    rows = []
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        ours = sub[sub["method"] == "CalibOOD_v2_WLS"].sort_values("img_id")
        for base_m in ["RISE_Raw", "Centered_RISE", "CalibOOD_v2_OLS", "GradCAM", "InputxGrad"]:
            base = sub[sub["method"] == base_m].sort_values("img_id")
            for col in ["del_auc_raw", "ins_auc_raw", "margin_raw", "margin_cal", "sparsity_gini"]:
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


def plot_stage3_figures(calib_df: pd.DataFrame, bench_df: pd.DataFrame, vis_items: List[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Held-out Perturbed Calibration ECE across 3 backbones
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    x = np.arange(len(calib_df))
    w = 0.25
    ax.bar(x - w, calib_df["pert_ece_raw"], width=w, label="Raw (Uncalibrated)", color="#94A3B8")
    ax.bar(x, calib_df["pert_ece_static"], width=w, label="Static Temp Scaling", color="#DC2626")
    ax.bar(x + w, calib_df["pert_ece_adaptive"], width=w, label="OOD-Adaptive Temp (Ours)", color="#2563EB")
    ax.set_xticks(x)
    ax.set_xticklabels(calib_df["model"], fontsize=10.5)
    ax.set_ylabel("Held-Out Perturbed ECE ↓")
    ax.set_title("Stage 3: Joint Brier+NLL OOD-Adaptive Calibration Across 3 Backbones", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_stage3_calibration_ece.png", dpi=220)
    plt.close()

    # Fig 2: Faithfulness Margin (Raw & Calibrated) + Sparsity comparison
    summ = bench_df.groupby(["model", "method"]).agg(
        ins_raw=("ins_auc_raw", "mean"),
        del_raw=("del_auc_raw", "mean"),
        ins_cal=("ins_auc_cal", "mean"),
        del_cal=("del_auc_cal", "mean"),
        gini=("sparsity_gini", "mean"),
    ).reset_index()
    summ["margin_raw"] = summ["ins_raw"] - summ["del_raw"]

    models = summ["model"].unique()
    method_order = ["InputxGrad", "GradCAM", "RISE_Raw", "Centered_RISE", "CalibOOD_v2_OLS", "CalibOOD_v2_WLS"]
    bar_colors = ["#94A3B8", "#64748B", "#D97706", "#0D9488", "#0284C7", "#2563EB"]
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.6), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        sub = summ[summ["model"] == m].set_index("method").reindex(method_order)
        ax.barh(sub.index, sub["margin_raw"], color=bar_colors)
        ax.set_title(f"{m} — (Ins − Del) AUC ↑", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Raw Faithfulness Margin (Ins − Del)")
        ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_stage3_faithfulness_benchmark.png", dpi=220)
    plt.close()

    # Fig 3: Qualitative comparison (InputxGrad, GradCAM, RISE_Raw, Centered_RISE, CalibOOD_v2_WLS)
    if vis_items:
        methods = ["GradCAM", "RISE_Raw", "Centered_RISE", "CalibOOD_v2_WLS"]
        nrows = len(vis_items)
        ncols = 1 + len(methods)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.9 * nrows))
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, item in enumerate(vis_items):
            axes[r, 0].imshow(item["img_rgb"])
            axes[r, 0].set_title(f"{item['model']} #{item['img_id']}", fontsize=9.5, fontweight="bold")
            axes[r, 0].axis("off")
            for c, m in enumerate(methods, start=1):
                axes[r, c].imshow(item["img_rgb"])
                axes[r, c].imshow(item["maps"][m], cmap="jet", alpha=0.48)
                if r == 0:
                    axes[r, c].set_title(m, fontsize=10.5, fontweight="bold")
                axes[r, c].axis("off")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig3_stage3_qualitative.png", dpi=220)
        plt.close()


def run_stage3(args: argparse.Namespace) -> None:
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

    calib_rows, bench_rows, vis_items = [], [], []

    for model_name in args.models:
        print(f"\n=== Stage 3 Benchmark: {model_name} ===")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        ood_scorer, adaptive_scaler, cstats = fit_stage3_calibration_and_ood(
            model, calib_samples, img_size, mean, std, device,
            batch_size=args.batch_size, brier_weight=args.brier_weight
        )
        cstats["model"] = model_name
        calib_rows.append(cstats)
        print(
            f"  Acc1000={cstats['clean_acc_1000']:.3f} | T0={cstats['t0_static']:.3f} | "
            f"lambda*={cstats['lambda_adaptive']:.2f} | Held-out Pert-ECE: "
            f"raw={cstats['pert_ece_raw']:.4f}, static={cstats['pert_ece_static']:.4f}, "
            f"adaptive={cstats['pert_ece_adaptive']:.4f}"
        )

        masks = generate_smooth_rise_masks(
            num_masks=args.num_masks, img_size=img_size, grid_size=7, p_keep=0.5, seed=args.seed, device=device
        )

        for img_id, (path, cls_idx) in enumerate(tqdm(eval_samples, desc=f"Stage 3 ({model_name})")):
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
            pert_maps = compute_calibood_v2_and_baselines(
                model=model,
                x=x,
                target_class=target_cls,
                masks=masks,
                ood_scorer=ood_scorer,
                adaptive_scaler=adaptive_scaler,
                beta=args.beta,
                batch_size=args.batch_size,
                baseline_mode="blur",
            )
            t_pert = (time.perf_counter() - t0) * 1000.0

            all_maps = {
                "InputxGrad": (s_ig, t_ig),
                "GradCAM": (s_gc, t_gc),
                "RISE_Raw": (pert_maps["RISE_Raw"], t_pert),
                "Centered_RISE": (pert_maps["Centered_RISE"], t_pert),
                "CalibOOD_v2_OLS": (pert_maps["CalibOOD_v2_OLS"], t_pert),
                "CalibOOD_v2_WLS": (pert_maps["CalibOOD_v2_WLS"], t_pert),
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
    sig_df = compute_significance_table(bench_df)

    calib_df.to_csv(out_dir / "stage3_calibration_comparison.csv", index=False)
    bench_df.to_csv(out_dir / "stage3_metrics.csv", index=False)
    summary_df.to_csv(out_dir / "stage3_summary.csv", index=False)
    sig_df.to_csv(out_dir / "stage3_significance.csv", index=False)

    plot_stage3_figures(calib_df, bench_df, vis_items, fig_dir)
    print(f"\nSaved Stage 3 benchmark results to: {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalibOOD-XAI Stage 3 Benchmark (v2 WLS)")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224", "convnext_tiny"])
    p.add_argument("--calib-images", type=int, default=400)
    p.add_argument("--num-images", type=int, default=200)
    p.add_argument("--num-masks", type=int, default=256)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--brier-weight", type=float, default=5.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="results/stage3")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_stage3(parse_args())
