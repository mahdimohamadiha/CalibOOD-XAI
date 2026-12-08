"""Perturbation operators for visual occlusion and faithfulness diagnostics."""

from typing import Optional
import cv2
import numpy as np


_LAMA_MODEL = None
_LAMA_TRIED = False


def _get_lama():
    global _LAMA_MODEL, _LAMA_TRIED
    if not _LAMA_TRIED:
        _LAMA_TRIED = True
        try:
            from simple_lama_inpainting import SimpleLama
            _LAMA_MODEL = SimpleLama()
        except Exception:
            _LAMA_MODEL = None
    return _LAMA_MODEL


def apply_perturbation(
    img_uint8: np.ndarray,
    mask_bool: np.ndarray,
    method: str = "zero",
) -> np.ndarray:
    """Apply occlusion perturbation to an HxWx3 uint8 RGB image.

    Args:
        img_uint8: RGB image of shape (H, W, 3), dtype uint8.
        mask_bool: Boolean mask of shape (H, W) where True indicates pixels to remove.
        method: One of ['zero', 'mean', 'blur', 'inpaint_telea', 'inpaint_ns', 'inpaint_lama'].

    Returns:
        Perturbed RGB image of shape (H, W, 3), dtype uint8.
    """
    if not np.any(mask_bool):
        return img_uint8.copy()

    out = img_uint8.copy()
    mask_u8 = (mask_bool.astype(np.uint8)) * 255

    if method == "zero":
        out[mask_bool] = 0
        return out

    if method == "mean":
        mean_rgb = img_uint8.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        out[mask_bool] = mean_rgb
        return out

    if method == "blur":
        blurred = cv2.GaussianBlur(img_uint8, (31, 31), sigmaX=11.0)
        out[mask_bool] = blurred[mask_bool]
        return out

    if method == "inpaint_telea":
        bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)

    if method == "inpaint_ns":
        bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_NS)
        return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)

    if method == "inpaint_lama":
        lama = _get_lama()
        if lama is None:
            # Graceful fallback so Kaggle runs never crash if simple-lama-inpainting is unavailable
            bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
            inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        from PIL import Image
        res = lama(Image.fromarray(img_uint8), Image.fromarray(mask_u8))
        res_np = np.array(res)
        if res_np.shape[:2] != img_uint8.shape[:2]:
            res_np = cv2.resize(res_np, (img_uint8.shape[1], img_uint8.shape[0]))
        return res_np

    raise ValueError(f"Unknown perturbation method: {method}")


def build_patch_mask(
    importance_grid: np.ndarray,
    fraction: float,
    img_h: int,
    img_w: int,
    mode: str = "morf",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Create a pixel-level boolean mask by removing a fraction of grid patches.

    Args:
        importance_grid: 2D array (gh, gw) of patch importance scores.
        fraction: Fraction of patches to mask in [0.0, 1.0].
        img_h, img_w: Target image height and width.
        mode: 'morf' (Most Relevant First), 'lerf' (Least Relevant First), or 'random'.
        rng: Optional numpy Generator for reproducible random masks.
    """
    gh, gw = importance_grid.shape
    total = gh * gw
    k = int(round(fraction * total))
    if k <= 0:
        return np.zeros((img_h, img_w), dtype=bool)
    if k >= total:
        return np.ones((img_h, img_w), dtype=bool)

    flat = importance_grid.reshape(-1)
    if mode == "morf":
        order = np.argsort(-flat)
    elif mode == "lerf":
        order = np.argsort(flat)
    elif mode == "random":
        rng = rng if rng is not None else np.random.default_rng(42)
        order = rng.permutation(total)
    else:
        raise ValueError(f"Unknown mask mode: {mode}")

    patch_mask = np.zeros(total, dtype=np.uint8)
    patch_mask[order[:k]] = 1
    patch_mask_2d = patch_mask.reshape(gh, gw)
    full_mask = cv2.resize(patch_mask_2d, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    return full_mask.astype(bool)
