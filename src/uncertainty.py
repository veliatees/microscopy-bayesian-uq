import numpy as np
import torch
import torch.nn.functional as F

from src.data import pad_to_multiple


def _forward_full_image(model: torch.nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Run one padded full image through U-Net and crop probabilities back to (3, H, W)."""
    x_pad, orig_h, orig_w = pad_to_multiple(x, multiple=16)
    tensor = torch.from_numpy(x_pad).unsqueeze(0).to(device)  # (1, 3, H_pad, W_pad)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0, :, :orig_h, :orig_w]
    return probs.cpu().numpy()


def predict_single(model: torch.nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Standard deterministic baseline: 1 forward pass -> shape (1, 3, H, W)."""
    model.eval()
    return _forward_full_image(model, x, device)[None, ...]


def predict_mc_dropout(
    model: torch.nn.Module, x: np.ndarray, device: torch.device, n_samples: int = 20
) -> np.ndarray:
    """MC Dropout: run T forward passes with only Dropout2d active -> shape (T, 3, H, W)."""
    model.enable_mc_dropout()
    return np.stack([_forward_full_image(model, x, device) for _ in range(n_samples)], axis=0)


def predict_ensemble(models: list[torch.nn.Module], x: np.ndarray, device: torch.device) -> np.ndarray:
    """Deep Ensemble: run M independently trained models -> shape (M, 3, H, W)."""
    outputs = []
    for model in models:
        model.eval()
        outputs.append(_forward_full_image(model, x, device))
    return np.stack(outputs, axis=0)


def _pixel_entropy(probs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Shannon entropy along the class axis (axis=-3) for probabilities (..., C, H, W)."""
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-3)


def decompose_uncertainty(probs_stack: np.ndarray) -> dict[str, np.ndarray]:
    """Split predictive uncertainty into aleatoric (data noise) and epistemic (model disagreement)."""
    mean_probs = probs_stack.mean(axis=0)                  # (3, H, W)
    total = _pixel_entropy(mean_probs)                     # H[ E[p] ]
    aleatoric = _pixel_entropy(probs_stack).mean(axis=0)   # E[ H[p] ]
    epistemic = np.maximum(total - aleatoric, 0.0)         # Mutual Information (BALD)
    return {
        "mean_probs": mean_probs,
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
    }

def foreground_dice(mean_probs: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    """Overlap score (0..1) between predicted nuclei (class 1 or 2) and ground truth."""
    pred_fg = mean_probs.argmax(axis=0) > 0
    true_fg = target > 0
    inter = np.logical_and(pred_fg, true_fg).sum()
    return float((2.0 * inter + eps) / (pred_fg.sum() + true_fg.sum() + eps))


def image_uncertainty_score(unc_map: np.ndarray, mean_probs: np.ndarray) -> float:
    """Single uncertainty score per image, averaged over predicted nucleus pixels."""
    pred_fg = mean_probs.argmax(axis=0) > 0
    if pred_fg.sum() == 0:
        return float(unc_map.mean())
    return float(unc_map[pred_fg].mean())


def foreground_ece(mean_probs: np.ndarray, target: np.ndarray, n_bins: int = 10) -> float:
    """Calibration error (0 = perfectly honest) measured only on nucleus + boundary pixels."""
    pred_cls = mean_probs.argmax(axis=0)
    conf = mean_probs.max(axis=0)
    mask = (pred_cls > 0) | (target > 0)
    if mask.sum() == 0:
        return 0.0

    conf_m = conf[mask]
    correct_m = (pred_cls[mask] == target[mask]).astype(np.float32)

    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (conf_m > lo) & (conf_m <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct_m[in_bin].mean() - conf_m[in_bin].mean())
    return float(ece)