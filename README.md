# CalibOOD-XAI: Calibrated and Out-of-Distribution-Aware Visual Attribution via Centered Perturbation Regression

Official code and reproducibility repository for **CalibOOD-XAI**, a black-box, perturbation-based visual Explainable AI (XAI) framework that addresses **feature-space out-of-distribution (OOD) confounding** and **overconfident probability calibration failure** under input masking.

**Authors:** Mahdi Mohammadiha, Mahdi Bahaghighat*  
**Affiliation:** Department of Computer Engineering, Imam Khomeini International University, Qazvin, Iran  
*Corresponding author: `bahaghighat@eng.ikiu.ac.ir`

---

## Overview

Perturbation-based visual attribution methods (such as RISE) evaluate masked images that shift deep feature representations far from the training manifold, causing both **uncalibrated probability estimates** and **background-biased saliency maps**. **CalibOOD-XAI** resolves both failure modes through two complementary components:

1. **OOD-Adaptive Temperature Scaling:** Dynamically scales logits as a function of feature-space Mahalanobis OOD shift under masking, restoring calibrated probabilities across occlusion severities without altering top-1 predictions (`0.00%` prediction flips).
2. **Centered Perturbation Regression (Hyperparameter-Free OLS):** Replaces uncentered mask averaging with zero-mean ordinary least squares regression over calibrated target probabilities, eliminating background leakage and sharply localizing causally sufficient object regions.

---

## Key Verified Results

- **Strict Image-Disjoint Calibration Audit (`results/stage6b/`, `image_overlap = 0`, 400 fit vs. 200 unseen test images × `{25%, 50%, 75%}` = 600 balanced held-out probes):**
  - **ResNet-50:** Perturbed ECE reduced from `0.1131` (Uncalibrated) / `0.1091` (Static Temp) to **`0.0519`** (**−52.5%** vs. Static Temp), AdaECE `0.0489`, Brier `0.6182`, NLL `2.6892`.
  - **ConvNeXt-Tiny:** Static Temp degrades ECE (`0.0881 → 0.1046`), whereas OOD-Adaptive Temp reduces ECE to **`0.0463`** (**−55.7%** vs. Static Temp), AdaECE **`0.0386`** (**−63.3%**), Brier `0.5239`, NLL `2.0204`.
  - **ViT-B/16:** Perturbed ECE reduced from `0.2057` to **`0.0611`** with best overall Brier (`0.3357`), outperforming Static Temp across all four metrics at `75%` occlusion.
  - **Prediction-Preservation vs. MCal (ResNet-50):** `CalibOOD-XAI` preserves **`0.00%`** clean and perturbed prediction flips, compared to `MCal_Diag` (`8.50%` clean / `45.17%` perturbed) and `MCal_Linear` (`10.50%` clean / `50.67%` perturbed).
- **Cross-Dataset Zero-Shot Localization (`results/stage4/`, Oxford-IIIT Pet, $N=200$):**
  - Reusing $(T_0, \lambda^*)$ fitted on ImageNette with zero refitting boosts **EBPG** by **+13.1 to +14.1 pp** over `RISE_Raw` (`p ≤ 1.02e-28`), improves **Top-k Mask IoU** across all three backbones (`p ≤ 0.0116`), and increases **Gini Sparsity** by **2.4×–2.7×**.
  - Outperforms `Centered_RISE` significantly on both `ViT-B/16` (`EBPG +2.09 pp`, `PG +4.0 pp`) and `ConvNeXt-Tiny` (`EBPG +1.39 pp`, `PG +3.5 pp`, reaching **`0.950` PG**).
- **Faithfulness, Sanity Checks & ImageNet-1k Validation (`results/stage5/`, `results/stage6/`):**
  - Passes Adebayo model-parameter randomization sanity checks, achieves top faithfulness margin (`Ins − Del AUC`) over `GradCAM` and `Input×Grad`, and generalizes cleanly to full ImageNet-1k validation images.

---

## Repository Structure

```text
CalibOOD-XAI/
├── src/                # Core modules (calibration_ood.py, calibood_xai.py, perturbations.py)
│                       # and experiment scripts (stage1 through stage6b)
├── notebooks/          # Reproducible Kaggle / Jupyter runner notebooks (Stages 1–6b)
├── results/            # Verified CSV metrics, Wilcoxon significance tests, and figures (Stages 1–6b)
├── requirements.txt    # Python package dependencies
├── LICENSE             # Non-Commercial Academic & Research License
└── README.md           # Project overview and usage guide
```

---

## Installation & Reproducibility

```bash
git clone https://github.com/mahdimohamadiha/CalibOOD-XAI.git
cd CalibOOD-XAI
pip install -r requirements.txt
```

Each experimental stage (`stage1` through `stage6b`) can be executed directly via its standalone script in `src/` or its corresponding Kaggle GPU notebook in `notebooks/`. For example, to reproduce the strict image-disjoint calibration audit (Stage 6b):

```bash
python src/stage6b_strict_calib_audit.py
```

---

## Citation

If you find this code or framework useful in your academic research, please cite our paper (arXiv identifier will be updated upon publication):

```bibtex
@article{mohammadiha2026calibood,
  title={CalibOOD-XAI: Calibrated and Out-of-Distribution-Aware Visual Attribution via Centered Perturbation Regression},
  author={Mohammadiha, Mahdi and Bahaghighat, Mahdi},
  journal={arXiv preprint},
  year={2026}
}
```

---

## License

This repository is released under a **Non-Commercial Academic & Research License** (see [`LICENSE`](LICENSE)). Use for academic, educational, and non-commercial research is permitted with proper attribution; commercial use requires prior written permission from the authors.
