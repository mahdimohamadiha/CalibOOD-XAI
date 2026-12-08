"""Generate publication-quality figures for the CalibOOD-XAI manuscript.

Reads verified Stage 1, Stage 3, Stage 4, and Stage 5 CSV summaries from `results/`
and produces 300-DPI journal-grade figures using Times-compatible serif typography
(TeX Gyre Termes / Times New Roman / Nimbus Roman) matching LaTeX `mathptmx`.

Usage:
    python src/generate_paper_figures.py --results-dir results --out-dir paper/figures
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_journal_style() -> None:
    """Configure matplotlib rcParams for TPAMI / CVPR / Nature-style serif aesthetics."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "TeX Gyre Termes",
            "Times New Roman",
            "Nimbus Roman",
            "Liberation Serif",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 9.0,
        "figure.titlesize": 12.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "vit_base_patch16_224": "ViT-B/16",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def make_fig1_stage1_ood(results_dir: Path, out_dir: Path) -> None:
    """Fig 1: Relative Mahalanobis OOD Shift (%) vs MoRF Deletion Fraction."""
    df = pd.read_csv(results_dir / "stage1" / "stage1_summary.csv")
    df_morf = df[df["mask_mode"] == "morf"].copy()

    pert_styles = [
        ("inpaint_telea", "Telea Inpainting", "#C0392B", "^", "-"),
        ("blur", "Gaussian Blur", "#D97706", "s", "-."),
        ("zero", "Zero Masking", "#1D4ED8", "o", "--"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    models = ["resnet50", "vit_base_patch16_224"]
    panel_tags = ["(a) ResNet-50 (MoRF Deletion)", "(b) ViT-B/16 (MoRF Deletion)"]

    offsets = {
        ("resnet50", "inpaint_telea"): (-0.085, +11.0),
        ("resnet50", "blur"): (+0.075, -10.0),
        ("resnet50", "zero"): (+0.015, -13.5),
        ("vit_base_patch16_224", "inpaint_telea"): (-0.095, +12.5),
        ("vit_base_patch16_224", "blur"): (+0.085, -12.0),
        ("vit_base_patch16_224", "zero"): (+0.055, -12.5),
    }

    for ax, model_key, title in zip(axes, models, panel_tags):
        sub_m = df_morf[df_morf["model"] == model_key]
        ax.axvline(0.5, color="#64748B", linestyle=":", linewidth=1.1, zorder=1)
        ax.text(
            0.508, 126, "50% Deleted", fontsize=8.5, color="#475569",
            style="italic", va="top", ha="left"
        )

        ann_points = []
        for pert_key, label, color, marker, ls in pert_styles:
            sub_p = sub_m[sub_m["perturbation"] == pert_key].sort_values("deletion_frac")
            base_maha = float(sub_p[sub_p["deletion_frac"] == 0.0]["maha_ood_dist"].iloc[0])
            rel_shift = (sub_p["maha_ood_dist"].values / base_maha - 1.0) * 100.0
            fracs = sub_p["deletion_frac"].values

            ax.plot(
                fracs, rel_shift,
                label=label, color=color, marker=marker, linestyle=ls,
                linewidth=2.1, markersize=6.0, markeredgecolor="white",
                markeredgewidth=0.7, zorder=3
            )
            idx50 = int(np.argmin(np.abs(fracs - 0.5)))
            ann_points.append((float(rel_shift[idx50]), color, pert_key))

        for val, color, pk in ann_points:
            dx, dy = offsets.get((model_key, pk), (0.04, 6.0))
            ax.annotate(
                f"+{val:.1f}%",
                xy=(0.5, val),
                xytext=(0.5 + dx, val + dy),
                fontsize=8.6,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.75, alpha=0.75),
                zorder=5,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel("Fraction of Most-Relevant Pixels Removed ($f$)")
        ax.set_xlim(-0.02, 0.74)
        ax.set_ylim(-5, 132)
        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.5, 0.7])
        ax.grid(axis="both", alpha=0.22)

    axes[0].set_ylabel("Relative Mahalanobis OOD Shift (% vs. Clean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 1.04), handlelength=2.6, columnspacing=2.0
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig1_stage1_ood.png")
    plt.close(fig)


def make_fig2_stage3_ece(results_dir: Path, out_dir: Path) -> None:
    """Fig 2: Held-Out Perturbed Calibration (ECE and Brier Score)."""
    df = pd.read_csv(results_dir / "stage3" / "stage3_calibration_comparison.csv")
    model_order = ["resnet50", "vit_base_patch16_224", "convnext_tiny"]
    df = df.set_index("model").loc[model_order].reset_index()

    x = np.arange(len(model_order))
    w = 0.25
    colors = ["#94A3B8", "#D97706", "#1E40AF"]
    labels = ["Uncalibrated (Raw)", "Static Temperature", "OOD-Adaptive Temp (Ours)"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    ax = axes[0]
    for i, (col, lbl, col_hex) in enumerate(zip(["pert_ece_raw", "pert_ece_static", "pert_ece_adaptive"], labels, colors)):
        vals = df[col].values
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col_hex, edgecolor="white", linewidth=0.7, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 0.0035, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8.3,
                fontweight="bold" if i == 2 else "normal",
                color="#0F172A" if i == 2 else "#334155"
            )

    ax.annotate(
        "-50.5%\nvs. Raw",
        xy=(0 + w, df.loc[0, "pert_ece_adaptive"] + 0.015),
        xytext=(0 + w + 0.14, 0.135),
        ha="center", fontsize=8.2, fontweight="bold", color="#1E40AF",
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.0, connectionstyle="arc3,rad=0.18")
    )
    ax.annotate(
        "-56.0%\nvs. Static",
        xy=(2 + w, df.loc[2, "pert_ece_adaptive"] + 0.015),
        xytext=(2 + w - 0.03, 0.160),
        ha="center", fontsize=8.2, fontweight="bold", color="#1E40AF",
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.0, connectionstyle="arc3,rad=-0.15")
    )
    ax.set_title("(a) Held-Out Perturbed ECE ($\\downarrow$)", pad=8)
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in model_order])
    ax.set_ylim(0, 0.205)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    for i, (col, lbl, col_hex) in enumerate(zip(["pert_brier_raw", "pert_brier_static", "pert_brier_adaptive"], labels, colors)):
        vals = df[col].values
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col_hex, edgecolor="white", linewidth=0.7, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8.3,
                fontweight="bold" if i == 2 else "normal",
                color="#0F172A" if i == 2 else "#334155"
            )
    ax.set_title("(b) Held-Out Perturbed Brier Score ($\\downarrow$)", pad=8)
    ax.set_ylabel("Multiclass Brier Score")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in model_order])
    ax.set_ylim(0, 1.00)
    ax.grid(axis="x", visible=False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), columnspacing=1.8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig2_stage3_ece.png")
    plt.close(fig)


def make_fig3_7method_loc(results_dir: Path, out_dir: Path) -> None:
    """Fig 3: Scaled 7-Method Oxford-IIIT Pet Benchmark (N=499) — EBPG, IoU, Calibrated Margin."""
    df = pd.read_csv(results_dir / "stage5" / "stage5_partA_summary.csv")
    model_order = ["resnet50", "vit_base_patch16_224", "convnext_tiny"]

    methods = [
        ("InputxGrad", "Input×Grad (WB)", "#E2E8F0", "///"),
        ("IntegratedGradients", "Integ. Grad. (WB)", "#CBD5E1", "///"),
        ("GradCAM", "Grad-CAM (WB)", "#64748B", "///"),
        ("ScoreCAM", "Score-CAM (WB)", "#475569", "///"),
        ("RISE_Raw", "RISE (BB)", "#D97706", None),
        ("Centered_RISE", "Centered RISE (BB)", "#0D9488", None),
        ("CalibOOD_XAI", "CalibOOD-XAI (Ours)", "#1E40AF", None),
    ]

    panels = [
        ("ebpg", "(a) Energy-Based Pointing Game ($\\uparrow$)", "EBPG", (0.0, 0.95)),
        ("mask_iou", "(b) Top-$k$ Ground-Truth Mask IoU ($\\uparrow$)", "Mask IoU", (0.0, 0.86)),
        ("margin_cal", "(c) Calibrated Faithfulness Margin ($\\uparrow$)", "Ins $-$ Del AUC (Cal.)", (0.0, 0.66)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    x = np.arange(len(model_order))
    w = 0.115

    for ax, (col, title, ylabel, ylim) in zip(axes, panels):
        for i, (m_key, m_lbl, color, hatch) in enumerate(methods):
            vals = [
                float(df[(df["model"] == m) & (df["method"] == m_key)][col].iloc[0])
                for m in model_order
            ]
            edge = "#0F172A" if m_key == "CalibOOD_XAI" else "white"
            lw = 0.9 if m_key == "CalibOOD_XAI" else 0.5
            bars = ax.bar(
                x + (i - 3) * w, vals, width=w, label=m_lbl,
                color=color, edgecolor=edge, linewidth=lw, hatch=hatch, zorder=3
            )
            if m_key == "CalibOOD_XAI":
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2, v + ylim[1] * 0.018,
                        f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.6, fontweight="bold", color="#1E40AF"
                    )

        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in model_order], fontsize=9.2)
        ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.08), columnspacing=1.3, handletextpad=0.5
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_dir / "fig3_stage4_loc.png")
    plt.close(fig)


def make_fig5_sensitivity(results_dir: Path, out_dir: Path) -> None:
    """Fig 5: Mask Count Sensitivity Analysis (N=100, blur baseline) across 3 architectures."""
    df = pd.read_csv(results_dir / "stage5" / "stage5_partB_sensitivity_summary.csv")
    df_blur = df[df["baseline_mode"] == "blur"].copy()
    model_order = ["resnet50", "vit_base_patch16_224", "convnext_tiny"]
    panel_tags = ["(a) ResNet-50", "(b) ViT-B/16", "(c) ConvNeXt-Tiny"]

    styles = [
        ("RISE_Raw", "RISE", "#D97706", "s", "--"),
        ("Centered_RISE", "Centered RISE", "#0D9488", "^", "-."),
        ("CalibOOD_XAI", "CalibOOD-XAI (Ours)", "#1E40AF", "o", "-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6), sharey=True)
    for ax, m_key, title in zip(axes, model_order, panel_tags):
        sub = df_blur[df_blur["model"] == m_key]
        for meth, lbl, color, marker, ls in styles:
            g = sub[sub["method"] == meth].sort_values("num_masks")
            ax.plot(
                g["num_masks"].values, g["ebpg"].values,
                label=lbl, color=color, marker=marker, linestyle=ls,
                linewidth=2.1 if meth == "CalibOOD_XAI" else 1.8,
                markersize=5.8, markeredgecolor="white", markeredgewidth=0.6, zorder=3
            )
        ax.axvline(256, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        ax.set_title(title, pad=7)
        ax.set_xlabel("Number of Perturbation Masks ($N$)")
        ax.set_xticks([64, 128, 256, 512])
        ax.set_ylim(0.42, 0.70)
        ax.grid(axis="both", alpha=0.22)

    axes[0].set_ylabel("Energy-Based Pointing Game (EBPG $\\uparrow$)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 1.05), handlelength=2.5, columnspacing=2.0
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig5_stage5_sensitivity.png")
    plt.close(fig)


def make_fig6_sanity(results_dir: Path, out_dir: Path) -> None:
    """Fig 6: Adebayo et al. Cascading Model Parameter Randomization Sanity Check (N=50)."""
    df = pd.read_csv(results_dir / "stage5" / "stage5_partC_sanity_summary.csv")
    model_order = ["resnet50", "vit_base_patch16_224", "convnext_tiny"]
    panel_tags = ["(a) ResNet-50", "(b) ViT-B/16", "(c) ConvNeXt-Tiny"]
    levels = ["head_only", "last_block", "full_model"]
    level_labels = ["Head Only", "Last Block", "Full Model"]

    styles = [
        ("ScoreCAM", "Score-CAM", "#7C3AED", "D", "--"),
        ("InputxGrad", "Input×Grad", "#94A3B8", "s", ":"),
        ("IntegratedGradients", "Integ. Grad.", "#64748B", "^", "-."),
        ("GradCAM", "Grad-CAM", "#334155", "v", "--"),
        ("RISE_Raw", "RISE", "#D97706", "P", "-."),
        ("CalibOOD_XAI", "CalibOOD-XAI (Ours)", "#1E40AF", "o", "-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), sharey=True)
    x = np.arange(len(levels))

    for ax, m_key, title in zip(axes, model_order, panel_tags):
        sub = df[df["model"] == m_key]
        ax.axhline(0.0, color="#0F172A", linestyle=":", linewidth=0.9, alpha=0.6, zorder=1)
        for meth, lbl, color, marker, ls in styles:
            sm = sub[sub["method"] == meth].set_index("rand_level")
            vals = [float(sm.loc[lv, "spearman_rho"]) for lv in levels]
            ax.plot(
                x, vals, label=lbl, color=color, marker=marker, linestyle=ls,
                linewidth=2.3 if meth == "CalibOOD_XAI" else 1.6,
                markersize=6.2 if meth == "CalibOOD_XAI" else 5.2,
                markeredgecolor="white", markeredgewidth=0.6,
                zorder=4 if meth == "CalibOOD_XAI" else 3
            )
        ax.set_title(title, pad=7)
        ax.set_xticks(x)
        ax.set_xticklabels(level_labels)
        ax.set_xlabel("Cascading Randomization Scope")
        ax.set_ylim(-0.22, 1.08)
        ax.grid(axis="both", alpha=0.22)

    axes[0].set_ylabel("Spearman $\\rho$ vs. Original Map ($\\downarrow$ Better)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 1.08), handlelength=2.4, columnspacing=1.6
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_dir / "fig6_stage5_sanity.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate journal-grade figures for CalibOOD-XAI.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default="paper/figures")
    args = parser.parse_args()

    configure_journal_style()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_stage1_ood(results_dir, out_dir)
    make_fig2_stage3_ece(results_dir, out_dir)
    make_fig3_7method_loc(results_dir, out_dir)
    make_fig5_sensitivity(results_dir, out_dir)
    make_fig6_sanity(results_dir, out_dir)
    print(f"Successfully generated all 5 journal-grade figures in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
