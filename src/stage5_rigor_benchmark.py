"""Stage 5 Peer-Review Rigor Benchmark for CalibOOD-XAI.

Directly addresses three major peer-review dimensions in a single Kaggle GPU run:
  Part A: Scaled 7-method benchmark on Oxford-IIIT Pet (N=500, zero-shot calibration transfer)
          adding Integrated Gradients (Sundararajan et al., 2017) and Score-CAM (Wang et al., 2020)
          alongside InputxGrad, GradCAM, RISE_Raw, Centered_RISE, and CalibOOD_XAI.
  Part B: Sensitivity analysis (N=100) across mask count N_masks in {64, 128, 256, 512}
          and replacement baseline in {"blur", "zero"}.
  Part C: Cascading Model Parameter Randomization Sanity Check (Adebayo et al., NeurIPS 2018)
          on N=50 images across all three backbones (head_only -> last_block -> full_model).
"""

import argparse
import copy
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy.stats import pearsonr, spearmanr, wilcoxon
from timm.data import resolve_data_config
from tqdm import tqdm

from src.calibood_xai import (
    OODAdaptiveTemperatureScaler,
    _normalize_map,
    compute_calibood_v2_and_baselines,
    compute_gradcam,
    compute_input_x_grad,
    generate_smooth_rise_masks,
)
from src.stage1_diagnostic import preprocess_uint8_to_tensor
from src.stage2_benchmark import evaluate_deletion_insertion_batched
from src.stage4_localization import (
    compute_localization_metrics,
    fit_pet_ood_prototypes,
    load_stage3_calibration_params,
    trimap_to_fg_mask,
)


def compute_integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    steps: int = 24,
) -> np.ndarray:
    """Batched Integrated Gradients (Sundararajan et al., ICML 2017) with zero baseline."""
    baseline = torch.zeros_like(x)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=x.device)[1:].view(-1, 1, 1, 1)
    scaled = (baseline + alphas * (x - baseline)).detach().requires_grad_(True)

    model.zero_grad(set_to_none=True)
    logits = model(scaled)
    score = logits[:, target_class].sum()
    grads = torch.autograd.grad(score, scaled)[0].detach()
    avg_grads = grads.mean(dim=0, keepdim=True)
    ig = ((x - baseline) * avg_grads).abs().sum(dim=1)[0]
    return _normalize_map(ig)


@torch.no_grad()
def compute_scorecam(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    model_name: str,
    top_k_channels: int = 64,
    batch_size: int = 64,
) -> np.ndarray:
    """Batched Score-CAM (Wang et al., CVPRW 2020) for ResNet, ConvNeXt, and ViT.

    Selects top-k highest-energy activation channels (k=64) to keep runtime practical
    across 500 images x 3 backbones while preserving Score-CAM's forward-pass formulation.
    """
    acts: List[torch.Tensor] = []
    m_low = model_name.lower()
    if "vit" in m_low:
        target_layer = model.blocks[-1].norm1
    elif "convnext" in m_low:
        target_layer = model.stages[-1].blocks[-1]
    else:
        target_layer = model.layer4[-1]

    def fwd_hook(_m, _inp, out):
        acts.append(out.detach())

    h = target_layer.register_forward_hook(fwd_hook)
    try:
        _ = model(x)
    finally:
        h.remove()

    a = acts[0]
    H, W = x.shape[2], x.shape[3]

    if "vit" in m_low:
        # (1, 1+N_tok, C) -> (1, C, side, side)
        a_tok = a[:, 1:, :]
        side = int(np.sqrt(a_tok.shape[1]))
        fmap = F.relu(a_tok.transpose(1, 2).reshape(1, -1, side, side))
    else:
        fmap = F.relu(a)

    # Select top-k channels by mean spatial energy
    ch_energy = fmap.mean(dim=(0, 2, 3))
    k = min(top_k_channels, int(ch_energy.numel()))
    top_idx = torch.topk(ch_energy, k=k).indices
    sel_maps = fmap[0, top_idx]  # (k, h, w)

    up = F.interpolate(sel_maps.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)  # (k, 1, H, W)
    up_min = up.amin(dim=(2, 3), keepdim=True)
    up_max = up.amax(dim=(2, 3), keepdim=True)
    valid = (up_max - up_min) > 1e-7
    norm_masks = torch.where(valid, (up - up_min) / (up_max - up_min + 1e-8), torch.zeros_like(up))

    weights = torch.empty(k, device=x.device)
    for start in range(0, k, batch_size):
        end = min(start + batch_size, k)
        masked_x = norm_masks[start:end] * x
        with torch.amp.autocast("cuda", enabled=x.is_cuda):
            logits = model(masked_x)
        probs = F.softmax(logits.float(), dim=-1)[:, target_class]
        weights[start:end] = probs

    cam = F.relu((weights.view(-1, 1, 1) * up[:, 0]).sum(dim=0))
    return _normalize_map(cam)


def compute_part_a_significance(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["margin_raw"] = df["ins_auc_raw"] - df["del_auc_raw"]
    df["margin_cal"] = df["ins_auc_cal"] - df["del_auc_cal"]
    baselines = [m for m in df["method"].unique() if m != "CalibOOD_XAI"]
    rows = []
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        ours = sub[sub["method"] == "CalibOOD_XAI"].sort_values("img_id")
        for base_m in baselines:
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


def _reset_module_weights(module: nn.Module) -> None:
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()


def apply_cascading_randomization(model: nn.Module, model_name: str, level: str) -> nn.Module:
    """Return a copy of `model` with cascading parameter randomization (Adebayo et al., 2018)."""
    m_copy = copy.deepcopy(model).eval()
    m_low = model_name.lower()
    if level == "head_only":
        if "vit" in m_low:
            _reset_module_weights(m_copy.head)
        elif "convnext" in m_low:
            _reset_module_weights(m_copy.head)
        else:
            _reset_module_weights(m_copy.fc)
    elif level == "last_block":
        if "vit" in m_low:
            _reset_module_weights(m_copy.head)
            _reset_module_weights(m_copy.blocks[-1])
        elif "convnext" in m_low:
            _reset_module_weights(m_copy.head)
            _reset_module_weights(m_copy.stages[-1])
        else:
            _reset_module_weights(m_copy.fc)
            _reset_module_weights(m_copy.layer4)
    elif level == "full_model":
        _reset_module_weights(m_copy)
    return m_copy


def _map_correlation(s_orig: np.ndarray, s_rand: np.ndarray) -> Tuple[float, float]:
    a = s_orig.reshape(-1)
    b = s_rand.reshape(-1)
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0, 0.0
    rho, _ = spearmanr(a, b)
    r, _ = pearsonr(a, b)
    return float(0.0 if np.isnan(rho) else rho), float(0.0 if np.isnan(r) else r)


def plot_stage5_figures(
    summary_a: pd.DataFrame,
    sens_df: pd.DataFrame,
    sanity_summary: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = list(summary_a["model"].unique())
    method_order = [
        "InputxGrad", "IntegratedGradients", "GradCAM", "ScoreCAM",
        "RISE_Raw", "Centered_RISE", "CalibOOD_XAI",
    ]
    colors = ["#CBD5E1", "#94A3B8", "#64748B", "#475569", "#D97706", "#0D9488", "#1E40AF"]

    # Fig 1: 7-method EBPG & Calibrated Margin
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    x = np.arange(len(models))
    w = 0.115
    for ax, (col, title) in zip(axes, [
        ("ebpg", "Oxford-IIIT Pet (N=500) — EBPG (↑)"),
        ("margin_cal", "Oxford-IIIT Pet (N=500) — Calibrated Margin (↑)"),
    ]):
        for i, m_key in enumerate(method_order):
            vals = [
                float(summary_a[(summary_a["model"] == m) & (summary_a["method"] == m_key)][col].iloc[0])
                for m in models
            ]
            ax.bar(x + (i - 3) * w, vals, width=w, label=m_key, color=colors[i])
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9.5)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_stage5_7methods_ebpg_margin.png", dpi=220)
    plt.close()

    # Fig 2: Sensitivity to Mask Count (blur baseline)
    sub_b = sens_df[sens_df["baseline_mode"] == "blur"]
    if not sub_b.empty:
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True)
        if len(models) == 1:
            axes = [axes]
        for ax, m in zip(axes, models):
            sm = sub_b[sub_b["model"] == m]
            for meth, col_c in [("RISE_Raw", "#D97706"), ("Centered_RISE", "#0D9488"), ("CalibOOD_XAI", "#1E40AF")]:
                g = sm[sm["method"] == meth].groupby("num_masks")["ebpg"].mean().sort_index()
                ax.plot(g.index.values, g.values, marker="o", lw=2.0, label=meth, color=col_c)
            ax.set_title(m, fontweight="bold")
            ax.set_xlabel("Number of Masks ($N$)")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("EBPG (↑)")
        axes[-1].legend(frameon=False, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig2_stage5_sensitivity.png", dpi=220)
        plt.close()

    # Fig 3: Adebayo Cascading Sanity Check (Spearman rho drop)
    if not sanity_summary.empty:
        levels = ["head_only", "last_block", "full_model"]
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True)
        if len(models) == 1:
            axes = [axes]
        for ax, m in zip(axes, models):
            sm = sanity_summary[sanity_summary["model"] == m]
            for meth, col_c in [
                ("InputxGrad", "#94A3B8"),
                ("IntegratedGradients", "#64748B"),
                ("GradCAM", "#475569"),
                ("ScoreCAM", "#7C3AED"),
                ("RISE_Raw", "#D97706"),
                ("CalibOOD_XAI", "#1E40AF"),
            ]:
                sub_m = sm[sm["method"] == meth].set_index("rand_level")
                vals = [float(sub_m.loc[lv, "spearman_rho"]) if lv in sub_m.index else np.nan for lv in levels]
                ax.plot(levels, vals, marker="o", lw=1.9, label=meth, color=col_c)
            ax.set_title(f"Sanity Check: {m}", fontweight="bold")
            ax.set_xlabel("Randomization Level")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Spearman $\\rho$ vs. Original (Lower = Better)")
        axes[-1].legend(frameon=False, fontsize=7.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig3_stage5_adebayo_sanity.png", dpi=220)
        plt.close()


def run_stage5(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    pet_root = Path(args.data_dir) / "oxford_pet"
    ds_train = torchvision.datasets.OxfordIIITPet(
        root=str(pet_root), split="trainval", target_types=("category", "segmentation"), download=True
    )
    ds_test = torchvision.datasets.OxfordIIITPet(
        root=str(pet_root), split="test", target_types=("category", "segmentation"), download=True
    )

    rng = np.random.default_rng(args.seed)
    fit_indices = rng.choice(len(ds_train), size=min(args.proto_images, len(ds_train)), replace=False).tolist()
    eval_indices = rng.choice(len(ds_test), size=min(args.num_images, len(ds_test)), replace=False).tolist()
    sens_indices = eval_indices[: min(args.sens_images, len(eval_indices))]
    sanity_indices = eval_indices[: min(args.sanity_images, len(eval_indices))]

    stage3_params = load_stage3_calibration_params(Path("results/stage3/stage3_calibration_comparison.csv"))
    rows_a, rows_b, rows_c = [], [], []

    for model_name in args.models:
        print(f"\n================ Stage 5 Rigor Benchmark: {model_name} ================")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        ood_scorer = fit_pet_ood_prototypes(
            model, ds_train, fit_indices, img_size, mean, std, device, batch_size=args.batch_size
        )
        t0, lam = stage3_params.get(model_name, (1.0, 0.3))
        adaptive_scaler = OODAdaptiveTemperatureScaler()
        adaptive_scaler.t0 = t0
        adaptive_scaler.lam = lam
        adaptive_scaler.mu_id = ood_scorer.id_mean_dist
        print(f"  Zero-shot calibration: T0={t0:.4f}, lambda={lam:.2f}, mu_ID={ood_scorer.id_mean_dist:.4f}")

        # --- PART A: Scaled 7-Method Benchmark (N=500) ---
        masks_256 = generate_smooth_rise_masks(
            num_masks=args.num_masks, img_size=img_size, grid_size=7, p_keep=0.5, seed=args.seed, device=device
        )
        for img_id, ds_idx in enumerate(tqdm(eval_indices, desc=f"PartA-7Methods ({model_name})")):
            img_pil, (_cat_id, seg_pil) = ds_test[ds_idx]
            img_rgb = np.array(img_pil.convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            fg_mask = trimap_to_fg_mask(seg_pil, img_size)
            if fg_mask.sum() < 50:
                continue

            x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
            with torch.no_grad():
                target_cls = int(model(x).argmax(dim=-1).item())

            t_s = time.perf_counter()
            s_ixg = compute_input_x_grad(model, x, target_cls)
            t_ixg = (time.perf_counter() - t_s) * 1000.0

            t_s = time.perf_counter()
            s_ig = compute_integrated_gradients(model, x, target_cls, steps=args.ig_steps)
            t_ig = (time.perf_counter() - t_s) * 1000.0

            t_s = time.perf_counter()
            s_gc = compute_gradcam(model, x, target_cls, model_name)
            t_gc = (time.perf_counter() - t_s) * 1000.0

            t_s = time.perf_counter()
            s_sc = compute_scorecam(
                model, x, target_cls, model_name, top_k_channels=args.scorecam_k, batch_size=args.batch_size
            )
            t_sc = (time.perf_counter() - t_s) * 1000.0

            t_s = time.perf_counter()
            pert_maps = compute_calibood_v2_and_baselines(
                model=model,
                x=x,
                target_class=target_cls,
                masks=masks_256,
                ood_scorer=ood_scorer,
                adaptive_scaler=adaptive_scaler,
                beta=0.0,
                batch_size=args.batch_size,
                baseline_mode="blur",
            )
            t_pert = (time.perf_counter() - t_s) * 1000.0

            all_maps = [
                ("InputxGrad", s_ixg, t_ixg),
                ("IntegratedGradients", s_ig, t_ig),
                ("GradCAM", s_gc, t_gc),
                ("ScoreCAM", s_sc, t_sc),
                ("RISE_Raw", pert_maps["RISE_Raw"], t_pert),
                ("Centered_RISE", pert_maps["Centered_RISE"], t_pert),
                ("CalibOOD_XAI", pert_maps["CalibOOD_v2_OLS"], t_pert),
            ]

            for m_name, smap, r_ms in all_maps:
                loc = compute_localization_metrics(smap, fg_mask)
                faith = evaluate_deletion_insertion_batched(
                    model, x, target_cls, smap, ood_scorer, adaptive_scaler, steps=11
                )
                rec = {"model": model_name, "img_id": img_id, "method": m_name, "runtime_ms": r_ms}
                rec.update(loc)
                rec.update(faith)
                rows_a.append(rec)

        # --- PART B: Mask Count & Baseline Mode Sensitivity (N=100) ---
        mask_counts = [64, 128, 256, 512]
        masks_512 = generate_smooth_rise_masks(
            num_masks=max(mask_counts), img_size=img_size, grid_size=7, p_keep=0.5, seed=args.seed + 7, device=device
        )
        for img_id, ds_idx in enumerate(tqdm(sens_indices, desc=f"PartB-Sensitivity ({model_name})")):
            img_pil, (_cat_id, seg_pil) = ds_test[ds_idx]
            img_rgb = np.array(img_pil.convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            fg_mask = trimap_to_fg_mask(seg_pil, img_size)
            if fg_mask.sum() < 50:
                continue
            x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
            with torch.no_grad():
                target_cls = int(model(x).argmax(dim=-1).item())

            # Sweep mask counts under blur baseline, plus zero baseline at N=256
            configs = [(nm, "blur") for nm in mask_counts] + [(256, "zero")]
            for nm, b_mode in configs:
                t_s = time.perf_counter()
                pm = compute_calibood_v2_and_baselines(
                    model=model,
                    x=x,
                    target_class=target_cls,
                    masks=masks_512[:nm],
                    ood_scorer=ood_scorer,
                    adaptive_scaler=adaptive_scaler,
                    beta=0.0,
                    batch_size=args.batch_size,
                    baseline_mode=b_mode,
                )
                r_ms = (time.perf_counter() - t_s) * 1000.0
                for m_name, key in [("RISE_Raw", "RISE_Raw"), ("Centered_RISE", "Centered_RISE"), ("CalibOOD_XAI", "CalibOOD_v2_OLS")]:
                    loc = compute_localization_metrics(pm[key], fg_mask)
                    faith = evaluate_deletion_insertion_batched(
                        model, x, target_cls, pm[key], ood_scorer, adaptive_scaler, steps=11
                    )
                    rows_b.append({
                        "model": model_name,
                        "img_id": img_id,
                        "num_masks": nm,
                        "baseline_mode": b_mode,
                        "method": m_name,
                        "ebpg": loc["ebpg"],
                        "pointing_game": loc["pointing_game"],
                        "mask_iou": loc["mask_iou"],
                        "margin_cal": faith["ins_auc_cal"] - faith["del_auc_cal"],
                        "sparsity_gini": faith["sparsity_gini"],
                        "runtime_ms": r_ms,
                    })

        # --- PART C: Adebayo et al. (2018) Cascading Parameter Randomization Sanity Check (N=50) ---
        rand_models = {
            lv: apply_cascading_randomization(model, model_name, lv).to(device)
            for lv in ["head_only", "last_block", "full_model"]
        }
        for img_id, ds_idx in enumerate(tqdm(sanity_indices, desc=f"PartC-Sanity ({model_name})")):
            img_pil, (_cat_id, seg_pil) = ds_test[ds_idx]
            img_rgb = np.array(img_pil.convert("RGB").resize((img_size, img_size), Image.BILINEAR))
            x = preprocess_uint8_to_tensor(img_rgb, mean, std).to(device)
            with torch.no_grad():
                target_cls = int(model(x).argmax(dim=-1).item())

            def _get_six_maps(mdl: nn.Module) -> Dict[str, np.ndarray]:
                pm_s = compute_calibood_v2_and_baselines(
                    model=mdl, x=x, target_class=target_cls, masks=masks_256,
                    ood_scorer=ood_scorer, adaptive_scaler=adaptive_scaler,
                    beta=0.0, batch_size=args.batch_size, baseline_mode="blur",
                )
                return {
                    "InputxGrad": compute_input_x_grad(mdl, x, target_cls),
                    "IntegratedGradients": compute_integrated_gradients(mdl, x, target_cls, steps=args.ig_steps),
                    "GradCAM": compute_gradcam(mdl, x, target_cls, model_name),
                    "ScoreCAM": compute_scorecam(mdl, x, target_cls, model_name, top_k_channels=args.scorecam_k, batch_size=args.batch_size),
                    "RISE_Raw": pm_s["RISE_Raw"],
                    "CalibOOD_XAI": pm_s["CalibOOD_v2_OLS"],
                }

            orig_maps = _get_six_maps(model)
            for lv, r_mdl in rand_models.items():
                r_maps = _get_six_maps(r_mdl)
                for m_name in orig_maps:
                    rho, r_val = _map_correlation(orig_maps[m_name], r_maps[m_name])
                    rows_c.append({
                        "model": model_name,
                        "img_id": img_id,
                        "rand_level": lv,
                        "method": m_name,
                        "spearman_rho": rho,
                        "pearson_r": r_val,
                    })

        del model, rand_models, masks_256, masks_512
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_a = pd.DataFrame(rows_a)
    summary_a = (
        df_a.groupby(["model", "method"])
        .agg(
            ebpg=("ebpg", "mean"),
            pointing_game=("pointing_game", "mean"),
            mask_iou=("mask_iou", "mean"),
            del_auc_raw=("del_auc_raw", "mean"),
            ins_auc_raw=("ins_auc_raw", "mean"),
            del_auc_cal=("del_auc_cal", "mean"),
            ins_auc_cal=("ins_auc_cal", "mean"),
            sparsity_gini=("sparsity_gini", "mean"),
            runtime_ms=("runtime_ms", "mean"),
        )
        .reset_index()
    )
    summary_a["margin_raw"] = summary_a["ins_auc_raw"] - summary_a["del_auc_raw"]
    summary_a["margin_cal"] = summary_a["ins_auc_cal"] - summary_a["del_auc_cal"]
    sig_a = compute_part_a_significance(df_a)

    df_b = pd.DataFrame(rows_b)
    summary_b = (
        df_b.groupby(["model", "baseline_mode", "num_masks", "method"])
        .agg(
            ebpg=("ebpg", "mean"),
            pointing_game=("pointing_game", "mean"),
            mask_iou=("mask_iou", "mean"),
            margin_cal=("margin_cal", "mean"),
            sparsity_gini=("sparsity_gini", "mean"),
            runtime_ms=("runtime_ms", "mean"),
        )
        .reset_index()
    )

    df_c = pd.DataFrame(rows_c)
    summary_c = (
        df_c.groupby(["model", "rand_level", "method"])
        .agg(spearman_rho=("spearman_rho", "mean"), pearson_r=("pearson_r", "mean"))
        .reset_index()
    )

    df_a.to_csv(out_dir / "stage5_partA_metrics.csv", index=False)
    summary_a.to_csv(out_dir / "stage5_partA_summary.csv", index=False)
    sig_a.to_csv(out_dir / "stage5_partA_significance.csv", index=False)
    df_b.to_csv(out_dir / "stage5_partB_sensitivity_raw.csv", index=False)
    summary_b.to_csv(out_dir / "stage5_partB_sensitivity_summary.csv", index=False)
    df_c.to_csv(out_dir / "stage5_partC_sanity_raw.csv", index=False)
    summary_c.to_csv(out_dir / "stage5_partC_sanity_summary.csv", index=False)

    plot_stage5_figures(summary_a, summary_b, summary_c, fig_dir)
    print(f"\nSaved all Stage 5 results to: {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalibOOD-XAI Stage 5 Peer-Review Rigor Benchmark")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224", "convnext_tiny"])
    p.add_argument("--proto-images", type=int, default=400)
    p.add_argument("--num-images", type=int, default=500, help="Part A scaled test size")
    p.add_argument("--sens-images", type=int, default=100, help="Part B sensitivity subset size")
    p.add_argument("--sanity-images", type=int, default=50, help="Part C Adebayo sanity check size")
    p.add_argument("--num-masks", type=int, default=256)
    p.add_argument("--ig-steps", type=int, default=24)
    p.add_argument("--scorecam-k", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="results/stage5")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_stage5(parse_args())
