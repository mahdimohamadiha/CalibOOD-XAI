"""Stage 6b — Strict Image-Disjoint & Severity-Balanced Calibration Audit.

Addresses the author-identified split audit finding in Stage 3 / Stage 6:
  - Previous split drew 1,200 perturbed probes from the same 400 images used to fit
    prototypes and T0, and sliced [:600] vs [600:] unstratified across {25%, 50%, 75%}.
  - Stage 6b enforces a 100% image-disjoint, severity-stratified protocol:
      * Fitting set:  shuffled[:400] (400 clean images -> prototypes, T0, and
                      400 x 3 = 1,200 balanced perturbed probes across {25%, 50%, 75%}
                      for fitting lambda* and MCal heads).
      * Held-out set: shuffled[400:600] (200 strictly unseen images, 0% image overlap ->
                      200 x 3 = 600 balanced perturbed probes across {25%, 50%, 75%}
                      for final calibration evaluation, plus 200 unseen clean images for
                      MCal argmax flip-rate evaluation).

Runtime: ~1-2 minutes on a single Kaggle Tesla T4 GPU.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import timm
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from timm.data import resolve_data_config

from src.calibration_ood import compute_ece, forward_with_features
from src.calibood_xai import (
    FastCosineOODScorer,
    OODAdaptiveTemperatureScaler,
    multiclass_brier_score,
)
from src.stage1_diagnostic import (
    collect_val_samples,
    download_imagenette,
    preprocess_uint8_to_tensor,
)
from src.stage6_supervisor_revisions import (
    MCalDiagonalHead,
    MCalLinearHead,
    compute_adaptive_ece,
    compute_equal_width_bins,
    fit_mcal_head,
)


def load_image_tensors(
    samples: List, img_size: int, mean: tuple, std: tuple
) -> tuple:
    tensors, labels = [], []
    for path, cls_idx in samples:
        img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        tensors.append(preprocess_uint8_to_tensor(np.array(img), mean, std))
        labels.append(cls_idx)
    return torch.cat(tensors, dim=0), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def extract_clean_logits_and_feats(
    model: torch.nn.Module, x_all: torch.Tensor, batch_size: int, device: torch.device
) -> tuple:
    logits_list, feats_list = [], []
    for i in range(0, len(x_all), batch_size):
        xb = x_all[i : i + batch_size].to(device)
        lg, ft = forward_with_features(model, xb)
        logits_list.append(lg.cpu())
        feats_list.append(ft.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(feats_list, dim=0)


@torch.no_grad()
def extract_perturbed_probes(
    model: torch.nn.Module,
    ood_scorer: FastCosineOODScorer,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    img_size: int,
    severities: List[float],
    batch_size: int,
    device: torch.device,
    pert_seed: int,
) -> tuple:
    logits_list, ood_list, labels_list, sev_list = [], [], [], []
    p_rng = torch.Generator().manual_seed(pert_seed)
    for frac in severities:
        for i in range(0, len(x_all), batch_size):
            xb = x_all[i : i + batch_size].to(device)
            blur_b = F.avg_pool2d(xb, kernel_size=21, stride=1, padding=10)
            m = (torch.rand((xb.shape[0], 1, 14, 14), generator=p_rng) > frac).float().to(device)
            m = F.interpolate(m, size=(img_size, img_size), mode="nearest")
            xp = m * xb + (1.0 - m) * blur_b
            lg, ft = forward_with_features(model, xp)
            logits_list.append(lg.cpu())
            ood_list.append(ood_scorer.score(ft).cpu())
            labels_list.append(y_all[i : i + batch_size])
            sev_list.append(torch.full((xb.shape[0],), frac, dtype=torch.float32))
    return (
        torch.cat(logits_list, dim=0),
        torch.cat(ood_list, dim=0),
        torch.cat(labels_list, dim=0),
        torch.cat(sev_list, dim=0),
    )


def plot_strict_reliability(rel_df: pd.DataFrame, out_path: Path) -> None:
    em = rel_df[rel_df["bin_type"] == "equal_mass"]
    models = ["resnet50", "vit_base_patch16_224", "convnext_tiny"]
    titles = {"resnet50": "ResNet-50", "vit_base_patch16_224": "ViT-B/16", "convnext_tiny": "ConvNeXt-Tiny"}
    colors = {"Raw": "#d62728", "Static": "#1f77b4", "Ours": "#2ca02c"}
    markers = {"Raw": "o", "Static": "s", "Ours": "^"}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1.1, label="Perfect")
        sub_m = em[em["model"] == m]
        for s in ["Raw", "Static", "Ours"]:
            sub = sub_m[sub_m["setting"] == s].sort_values("mean_conf")
            if len(sub) > 0:
                ax.plot(
                    sub["mean_conf"],
                    sub["mean_acc"],
                    marker=markers[s],
                    color=colors[s],
                    linewidth=1.8,
                    markersize=4.5,
                    label=s,
                )
        ax.set_title(titles[m], fontweight="bold")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Empirical Accuracy")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Strict Image-Disjoint Held-Out Reliability Diagrams (N=600 Balanced Probes)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def run_stage6b(args: argparse.Namespace) -> None:
    t_total_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load ImageNette and construct a 100% image-disjoint split (seed=42)
    dataset_root = download_imagenette(Path(args.data_dir))
    all_samples = collect_val_samples(dataset_root)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(all_samples))
    shuffled = [all_samples[i] for i in perm]

    fit_samples = shuffled[: args.fit_images]
    eval_samples = shuffled[args.fit_images : args.fit_images + args.eval_images]

    fit_paths = {str(p) for p, _ in fit_samples}
    eval_paths = {str(p) for p, _ in eval_samples}
    overlap = len(fit_paths & eval_paths)
    assert overlap == 0, f"Leakage detected! {overlap} shared images between fit and eval."
    print(
        f"[Split Verified] fit_images={len(fit_samples)}, eval_images={len(eval_samples)}, "
        f"image_overlap={overlap}"
    )

    severities = [0.25, 0.50, 0.75]
    summary_rows: List[Dict] = []
    sev_rows: List[Dict] = []
    rel_rows: List[Dict] = []
    mcal_rows: List[Dict] = []
    fitted_params: Dict[str, Dict[str, float]] = {}

    for model_name in args.models:
        print(f"\n================ Stage 6b Strict Audit: {model_name} ================")
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        cfg = resolve_data_config({}, model=model)
        img_size = cfg["input_size"][1]
        mean, std = cfg["mean"], cfg["std"]

        # 1. Load strictly disjoint fitting and evaluation tensors
        x_fit, y_fit = load_image_tensors(fit_samples, img_size, mean, std)
        x_eval, y_eval = load_image_tensors(eval_samples, img_size, mean, std)

        # 2. Fit prototypes, T0, and lambda* EXCLUSIVELY on fit_samples
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_fit_start = time.perf_counter()

        fit_clean_lg, fit_clean_ft = extract_clean_logits_and_feats(model, x_fit, args.batch_size, device)
        ood_scorer = FastCosineOODScorer().fit(fit_clean_ft, y_fit).to(device)
        fit_clean_ood = ood_scorer.score(fit_clean_ft.to(device)).cpu()

        scaler = OODAdaptiveTemperatureScaler()
        t0 = scaler.fit_clean_t0(fit_clean_lg.to(device), y_fit.to(device))

        fit_pert_lg, fit_pert_ood, fit_pert_y, _ = extract_perturbed_probes(
            model, ood_scorer, x_fit, y_fit, img_size, severities, args.batch_size, device, pert_seed=args.fit_pert_seed
        )

        fit_all_lg = torch.cat([fit_clean_lg, fit_pert_lg], dim=0).to(device)
        fit_all_ood = torch.cat([fit_clean_ood, fit_pert_ood], dim=0).to(device)
        fit_all_y = torch.cat([y_fit, fit_pert_y], dim=0).to(device)

        lam = scaler.fit_adaptive_lambda(
            fit_all_lg, fit_all_y, fit_all_ood, ood_scorer.id_mean_dist, brier_weight=5.0
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        fit_wall_sec = time.perf_counter() - t_fit_start

        fitted_params[model_name] = {
            "t0": float(t0),
            "lambda": float(lam),
            "fit_wall_sec": float(fit_wall_sec),
        }
        print(f"  Fitted on {len(fit_samples)} images (0 eval leakage): T0={t0:.6f}, lambda*={lam:.4f} ({fit_wall_sec:.1f}s)")

        # 3. Evaluate strictly on unseen eval_samples (200 images x 3 severities = 600 balanced probes)
        ev_lg_cpu, ev_ood_cpu, ev_y_cpu, ev_sev_cpu = extract_perturbed_probes(
            model, ood_scorer, x_eval, y_eval, img_size, severities, args.batch_size, device, pert_seed=args.eval_pert_seed
        )
        ev_lg = ev_lg_cpu.to(device)
        ev_ood = ev_ood_cpu.to(device)
        ev_y = ev_y_cpu.to(device)
        ev_y_np = ev_y_cpu.numpy()
        ev_sev_np = ev_sev_cpu.numpy()

        raw_lg = ev_lg
        stat_lg = ev_lg / t0
        ours_lg = scaler.calibrate_logits(ev_lg, ev_ood)

        raw_p = F.softmax(raw_lg, dim=-1)
        stat_p = F.softmax(stat_lg, dim=-1)
        ours_p = F.softmax(ours_lg, dim=-1)

        for setting, p_t, lg_t in [
            ("Raw", raw_p, raw_lg),
            ("Static", stat_p, stat_lg),
            ("Ours", ours_p, ours_lg),
        ]:
            p_np = p_t.cpu().numpy()
            ece = compute_ece(p_np, ev_y_np, n_bins=15)
            ada_ece, em_bins = compute_adaptive_ece(p_np, ev_y_np, n_bins=15)
            ew_bins = compute_equal_width_bins(p_np, ev_y_np, n_bins=15)
            brier = float(multiclass_brier_score(p_t, ev_y).item())
            nll = float(F.cross_entropy(lg_t, ev_y).item())

            summary_rows.append({
                "model": model_name,
                "setting": setting,
                "n_fit_images": len(fit_samples),
                "n_fit_pert_probes": int(len(fit_pert_y)),
                "n_eval_images": len(eval_samples),
                "n_eval_probes": int(len(ev_y_np)),
                "image_overlap": overlap,
                "t0": float(t0),
                "lambda": float(lam),
                "ece_15": float(ece),
                "ada_ece_15": float(ada_ece),
                "brier": brier,
                "nll": nll,
            })

            for br in em_bins + ew_bins:
                br["model"] = model_name
                br["setting"] = setting
                rel_rows.append(br)

            # Per-severity breakdown (200 probes each)
            for frac in severities:
                mask = np.isclose(ev_sev_np, frac)
                idx_t = torch.from_numpy(np.where(mask)[0]).to(device)
                p_sub = p_t[idx_t]
                lg_sub = lg_t[idx_t]
                y_sub = ev_y[idx_t]
                p_sub_np = p_np[mask]
                y_sub_np = ev_y_np[mask]
                ece_s = compute_ece(p_sub_np, y_sub_np, n_bins=15)
                ada_s, _ = compute_adaptive_ece(p_sub_np, y_sub_np, n_bins=15)
                brier_s = float(multiclass_brier_score(p_sub, y_sub).item())
                nll_s = float(F.cross_entropy(lg_sub, y_sub).item())
                sev_rows.append({
                    "model": model_name,
                    "setting": setting,
                    "severity": frac,
                    "n_probes": int(mask.sum()),
                    "ece_15": float(ece_s),
                    "ada_ece_15": float(ada_s),
                    "brier": brier_s,
                    "nll": nll_s,
                })

        print(
            f"  [Held-Out N=600] ECE: Raw={summary_rows[-3]['ece_15']:.4f}, "
            f"Static={summary_rows[-2]['ece_15']:.4f}, Ours={summary_rows[-1]['ece_15']:.4f} | "
            f"AdaECE: Raw={summary_rows[-3]['ada_ece_15']:.4f}, "
            f"Static={summary_rows[-2]['ada_ece_15']:.4f}, Ours={summary_rows[-1]['ada_ece_15']:.4f}"
        )

        # 4. Strict Image-Disjoint MCal Calibration Comparison on ResNet-50
        if model_name == "resnet50":
            print("  [MCal Strict Audit] Fitting MCal_Diag & MCal_Linear on fit_samples (400 imgs) and evaluating on unseen eval_samples (200 imgs)...")
            torch.manual_seed(args.seed)
            mcal_diag = fit_mcal_head(MCalDiagonalHead(1000), fit_all_lg.detach(), fit_all_y.detach(), lr=5e-2, weight_decay=1e-3, steps=300)
            torch.manual_seed(args.seed)
            mcal_lin = fit_mcal_head(MCalLinearHead(1000), fit_all_lg.detach(), fit_all_y.detach(), lr=2e-3, weight_decay=5e-2, steps=200)

            ev_clean_lg_cpu, ev_clean_ft_cpu = extract_clean_logits_and_feats(model, x_eval, args.batch_size, device)
            ev_clean_lg = ev_clean_lg_cpu.to(device)
            ev_clean_ood = ood_scorer.score(ev_clean_ft_cpu.to(device))
            ev_clean_pred_orig = ev_clean_lg.argmax(dim=-1)

            with torch.no_grad():
                mcal_methods = [
                    ("Raw", ev_lg, ev_clean_lg),
                    ("Static_TS", ev_lg / t0, ev_clean_lg / t0),
                    ("MCal_Diag", mcal_diag(ev_lg), mcal_diag(ev_clean_lg)),
                    ("MCal_Linear", mcal_lin(ev_lg), mcal_lin(ev_clean_lg)),
                    ("CalibOOD_XAI", scaler.calibrate_logits(ev_lg, ev_ood), scaler.calibrate_logits(ev_clean_lg, ev_clean_ood)),
                ]
                for m_label, ev_out, cl_out in mcal_methods:
                    p_ev = F.softmax(ev_out, dim=-1)
                    p_ev_np = p_ev.cpu().numpy()
                    ece_v = compute_ece(p_ev_np, ev_y_np, n_bins=15)
                    ada_v, _ = compute_adaptive_ece(p_ev_np, ev_y_np, n_bins=15)
                    br_v = float(multiclass_brier_score(p_ev, ev_y).item())
                    nll_v = float(F.cross_entropy(ev_out, ev_y).item())
                    flip_pct = float((cl_out.argmax(dim=-1) != ev_clean_pred_orig).float().mean().item() * 100.0)
                    pert_flip_pct = float((ev_out.argmax(dim=-1) != ev_lg.argmax(dim=-1)).float().mean().item() * 100.0)
                    mcal_rows.append({
                        "model": model_name,
                        "method": m_label,
                        "n_eval_clean": len(eval_samples),
                        "n_eval_pert": int(len(ev_y_np)),
                        "image_overlap": overlap,
                        "ece_15": float(ece_v),
                        "ada_ece_15": float(ada_v),
                        "brier": br_v,
                        "nll": nll_v,
                        "clean_argmax_flip_pct": flip_pct,
                        "pert_argmax_flip_pct": pert_flip_pct,
                    })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save all CSVs and audit metadata
    summary_df = pd.DataFrame(summary_rows)
    sev_df = pd.DataFrame(sev_rows)
    rel_df = pd.DataFrame(rel_rows)
    mcal_df = pd.DataFrame(mcal_rows)

    summary_df.to_csv(out_dir / "stage6b_strict_calibration_summary.csv", index=False)
    sev_df.to_csv(out_dir / "stage6b_strict_calibration_by_severity.csv", index=False)
    rel_df.to_csv(out_dir / "stage6b_strict_reliability_bins.csv", index=False)
    mcal_df.to_csv(out_dir / "stage6b_strict_mcal_calibration.csv", index=False)

    plot_strict_reliability(rel_df, fig_dir / "fig_stage6b_strict_reliability.png")

    meta = {
        "audit_type": "strict_image_disjoint_severity_balanced_calibration",
        "seed": args.seed,
        "fit_pert_seed": args.fit_pert_seed,
        "eval_pert_seed": args.eval_pert_seed,
        "fit_images": len(fit_samples),
        "fit_pert_probes": len(fit_samples) * len(severities),
        "eval_images": len(eval_samples),
        "eval_pert_probes": len(eval_samples) * len(severities),
        "severities": severities,
        "image_overlap": overlap,
        "fitted_params": fitted_params,
        "total_wall_sec": float(time.perf_counter() - t_total_start),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "torchvision": torchvision.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(out_dir / "stage6b_audit_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nStage 6b complete in {meta['total_wall_sec']:.1f}s. Saved to {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6b Strict Image-Disjoint Calibration Audit")
    p.add_argument("--models", nargs="+", default=["resnet50", "vit_base_patch16_224", "convnext_tiny"])
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--fit-images", type=int, default=400)
    p.add_argument("--eval-images", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fit-pert-seed", type=int, default=123)
    p.add_argument("--eval-pert-seed", type=int, default=456)
    p.add_argument("--output-dir", type=str, default="results/stage6b")
    return p.parse_args()


if __name__ == "__main__":
    run_stage6b(parse_args())
