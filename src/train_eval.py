import base64
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import NucleiCropDataset, corrupt_image, download_bbbc038, load_all_samples, make_splits
from src.model import BayesianUNet
from src.uncertainty import (
    decompose_uncertainty,
    foreground_dice,
    foreground_ece,
    image_uncertainty_score,
    predict_ensemble,
    predict_mc_dropout,
    predict_single,
)


def train_one_model(
    samples: dict[str, dict],
    train_ids: list[str],
    val_ids: list[str],
    device: torch.device,
    seed: int = 0,
    epochs: int = 25,
    watch_id: str | None = None,
) -> tuple[BayesianUNet, list[dict], list[tuple[int, float, np.ndarray]]]:
    """Train one BayesianUNet and keep the checkpoint with the best validation Dice."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    loader = DataLoader(NucleiCropDataset(samples, train_ids, crops_per_image=2), batch_size=8, shuffle=True)
    model = BayesianUNet(base=16, dropout_p=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Boundary pixels (class 2) are thin and rare, so weight them 3x.
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 3.0], device=device))

    best_dice = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history, snapshots = [], []
    snap_epochs = {1, 5, 10, 15, epochs}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loader)

        val_dices = []
        for vid in val_ids:
            probs = predict_single(model, samples[vid]["x"], device)[0]
            val_dices.append(foreground_dice(probs, samples[vid]["y"]))
        mean_val_dice = float(np.mean(val_dices))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_dice": mean_val_dice})
        print(f"[seed={seed}] epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | val_dice={mean_val_dice:.3f}")

        if mean_val_dice > best_dice:
            best_dice = mean_val_dice
            best_state = copy.deepcopy(model.state_dict())

        if watch_id is not None and epoch in snap_epochs:
            w_probs = predict_single(model, samples[watch_id]["x"], device)[0]
            snapshots.append((epoch, foreground_dice(w_probs, samples[watch_id]["y"]), w_probs.argmax(axis=0)))

    model.load_state_dict(best_state)
    return model, history, snapshots

def compute_auroc(id_scores: list[float], ood_scores: list[float]) -> float:
    """Exact AUROC (0.5 = random guessing, 1.0 = perfect ID vs OOD separation)."""
    id_arr = np.asarray(id_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)
    wins = (ood_arr[:, None] > id_arr[None, :]).sum()
    ties = (ood_arr[:, None] == id_arr[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(id_arr) * len(ood_arr)))


def selective_dice(dices: list[float], unc_scores: list[float], keep_frac: float = 0.8) -> float:
    """Mean Dice after rejecting the most uncertain (1 - keep_frac) fraction of images."""
    order = np.argsort(unc_scores)
    k = max(1, int(round(len(order) * keep_frac)))
    return float(np.mean([dices[i] for i in order[:k]]))


def evaluate_method(
    predict_fn, samples: dict[str, dict], ids: list[str], corrupt: bool = False
) -> dict:
    """Run one UQ method across a split and collect Dice, ECE, and uncertainty metrics."""
    rows = []
    for idx, sid in enumerate(ids):
        x = samples[sid]["x"]
        if corrupt:
            x = corrupt_image(x, blur_sigma=2.0, noise_std=0.4, seed=idx)
        y = samples[sid]["y"]
        unc = decompose_uncertainty(predict_fn(x))
        rows.append({
            "id": sid,
            "dice": foreground_dice(unc["mean_probs"], y),
            "ece": foreground_ece(unc["mean_probs"], y),
            "total": image_uncertainty_score(unc["total"], unc["mean_probs"]),
            "aleatoric": image_uncertainty_score(unc["aleatoric"], unc["mean_probs"]),
            "epistemic": image_uncertainty_score(unc["epistemic"], unc["mean_probs"]),
        })
    dices = [r["dice"] for r in rows]
    totals = [r["total"] for r in rows]
    return {
        "n": len(rows),
        "dice": float(np.mean(dices)),
        "dice_at_80pct": selective_dice(dices, totals, keep_frac=0.8),
        "ece": float(np.mean([r["ece"] for r in rows])),
        "total": float(np.mean(totals)),
        "aleatoric": float(np.mean([r["aleatoric"] for r in rows])),
        "epistemic": float(np.mean([r["epistemic"] for r in rows])),
        "per_image": rows,
    }


def save_visuals_and_report(
    models: list[BayesianUNet],
    samples: dict[str, dict],
    watch_id: str,
    ood_id: str,
    history: list[dict],
    snapshots: list[tuple[int, float, np.ndarray]],
    summary: dict,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Save epoch progression PNGs, layer-by-layer U-Net feature maps, and out/report.html."""
    from src.data import pad_to_multiple

    (out_dir / "img").mkdir(parents=True, exist_ok=True)

    # 1. Loss & Val Dice curve
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6, 3.2))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", color="#ef4444")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss", color="#ef4444")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_dice"] for h in history], label="Val Dice", color="#2563eb")
    ax2.set_ylabel("Val Dice", color="#2563eb")
    plt.tight_layout(); plt.savefig(out_dir / "img" / "curves.png", dpi=130); plt.close()

    # 2. Epoch progression images for watch_id
    raw = samples[watch_id]["x"].mean(axis=0)
    plt.imsave(out_dir / "img" / "watch_raw.png", raw, cmap="gray")
    plt.imsave(out_dir / "img" / "watch_gt.png", samples[watch_id]["y"], cmap="viridis", vmin=0, vmax=2)
    snap_cards = []
    for ep, dsc, mask in snapshots:
        fname = f"epoch_{ep:02d}.png"
        plt.imsave(out_dir / "img" / fname, mask, cmap="viridis", vmin=0, vmax=2)
        snap_cards.append((ep, dsc, fname))

    # 3. Layer-by-layer U-Net activation maps (enc1..bottleneck..dec1) on watch_id
    layer_names = ["enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1"]
    layer_notes = {
        "enc1": "Full resolution (H×W, 32 channels): raw brightness and sharp local cell edges.",
        "enc2": "Half size (H/2, 64 ch): small pixel noise smooths out, whole nuclei appear.",
        "enc3": "Quarter size (H/4, 128 ch, Dropout2d ON): cell clusters and neighborhood context.",
        "enc4": "Eighth size (H/8, 256 ch, Dropout2d ON): coarse shapes, fine boundaries blur.",
        "bottleneck": "Smallest summary (H/16, 512 ch, Dropout2d ON): global view of where nuclei live.",
        "dec4": "Upsampled x2 + enc4 skip (H/8, 256 ch): coarse locations recover mid-scale structure.",
        "dec3": "Upsampled x2 + enc3 skip (H/4, 128 ch): cell groups sharpen back into individual blobs.",
        "dec2": "Upsampled x2 + enc2 skip (H/2, 64 ch): nucleus interiors separate cleanly from background.",
        "dec1": "Full resolution + enc1 skip (H×W, 32 ch): crisp pixel edges ready for 3-class head.",
    }
    captured = {}
    hooks = []
    model0 = models[0]
    model0.eval()
    for name in layer_names:
        module = getattr(model0, name)
        hooks.append(module.register_forward_hook(lambda m, inp, out, n=name: captured.__setitem__(n, out.detach().cpu()[0])))

    x_pad, oh, ow = pad_to_multiple(samples[watch_id]["x"], multiple=16)
    with torch.no_grad():
        _ = model0(torch.from_numpy(x_pad).unsqueeze(0).to(device))
    for h in hooks:
        h.remove()

    layer_cards = []
    for name in layer_names:
        act = captured[name].mean(dim=0).numpy()  # mean activation across channels
        fname = f"layer_{name}.png"
        plt.imsave(out_dir / "img" / fname, act, cmap="magma")
        layer_cards.append((name, f"{captured[name].shape[0]} ch · {act.shape[0]}×{act.shape[1]}", layer_notes[name], fname))

    # 4. Side-by-side Ensemble uncertainty on clean ID vs unseen OOD image
    for tag, sid in [("id", watch_id), ("ood", ood_id)]:
        unc = decompose_uncertainty(predict_ensemble(models, samples[sid]["x"], device))
        plt.imsave(out_dir / "img" / f"{tag}_raw.png", samples[sid]["x"].mean(axis=0), cmap="gray")
        plt.imsave(out_dir / "img" / f"{tag}_pred.png", unc["mean_probs"].argmax(axis=0), cmap="viridis", vmin=0, vmax=2)
        plt.imsave(out_dir / "img" / f"{tag}_alea.png", unc["aleatoric"], cmap="inferno")
        plt.imsave(out_dir / "img" / f"{tag}_epis.png", unc["epistemic"], cmap="inferno")

    # 5. Build single self-contained visual report HTML
    rows_html = ""
    for m_name, m_data in summary["methods"].items():
        for sp in ("test_id_clean", "test_id_corrupt", "test_ood"):
            d = m_data[sp]
            rows_html += (
                f"<tr><td><b>{m_name}</b></td><td>{sp}</td>"
                f"<td>{d['dice']:.3f}</td><td>{d['dice_at_80pct']:.3f}</td>"
                f"<td>{d['ece']:.3f}</td><td>{d['aleatoric']:.3f}</td><td>{d['epistemic']:.3f}</td></tr>"
            )

    auroc_html = "".join(
        f"<li><b>{m}</b> — OOD AUROC (total): <b>{v['auroc_total']:.3f}</b> | "
        f"OOD AUROC (epistemic): <b>{v['auroc_epistemic']:.3f}</b></li>"
        for m, v in summary["ood_auroc"].items()
    )
    def _b64(rel_png: str) -> str:
        raw_bytes = (out_dir / rel_png).read_bytes()
        return "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")

    snaps_html = "".join(
        f"<div class='card'><img src='{_b64('img/' + fn)}'><b>Epoch {ep}</b><br>Dice = {dsc:.3f}</div>"
        for ep, dsc, fn in snap_cards
    )
    layers_html = "".join(
        f"<div class='lrow'><img src='{_b64('img/' + fn)}'><div><b>{nm}</b> <span class='tag'>{sh}</span><p>{nt}</p></div></div>"
        for nm, sh, nt, fn in layer_cards
    )

    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Microscopy Bayesian UQ Report</title>
    <style>body{{font-family:system-ui,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;color:#111;line-height:1.5}}
    h1,h2{{margin-top:28px}} .grid{{display:flex;flex-wrap:wrap;gap:12px}}
    .card{{border:1px solid #ddd;border-radius:8px;padding:8px;width:150px;font-size:13px;text-align:center}}
    .card img{{width:100%;border-radius:4px}} .lrow{{display:flex;gap:14px;align-items:center;border:1px solid #e5e7eb;border-radius:8px;padding:8px;margin:8px 0}}
    .lrow img{{width:110px;height:110px;object-fit:contain;background:#000;border-radius:4px;image-rendering:pixelated}}
    .tag{{font-family:monospace;font-size:12px;background:#eef2ff;padding:2px 6px;border-radius:4px}}
    table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border:1px solid #ddd;padding:7px 9px;text-align:left}} th{{background:#f8fafc}}</style>
    </head><body>
    <h1>Microscopy Bayesian UQ — Visual Experiment Report</h1>
    <h2>1. Training Progression (Loss &amp; Same Image Across Epochs)</h2>
    <img src='{_b64('img/curves.png')}' style='max-width:520px;border:1px solid #ddd;border-radius:8px'>
    <div class='grid' style='margin-top:12px'>
      <div class='card'><img src='{_b64('img/watch_raw.png')}'><b>Raw Input</b><br>Fluorescence</div>
      <div class='card'><img src='{_b64('img/watch_gt.png')}'><b>Ground Truth</b><br>0/1/2 mask</div>
      {snaps_html}
    </div>
    <h2>2. Inside U-Net: Step-by-Step Layer Activations</h2>
    {layers_html}
    <h2>3. Benchmark: Single Softmax vs MC Dropout vs Deep Ensemble</h2>
    <ul>{auroc_html}</ul>
    <table><tr><th>Method</th><th>Split</th><th>Dice</th><th>Dice @80%</th><th>FG ECE</th><th>Aleatoric</th><th>Epistemic</th></tr>{rows_html}</table>
    <h2>4. Visual Uncertainty: Clean Fluorescence (ID) vs Unseen Histology (OOD)</h2>
    <div class='grid'>
      <div class='card'><img src='{_b64('img/id_raw.png')}'><b>ID Raw</b></div>
      <div class='card'><img src='{_b64('img/id_pred.png')}'><b>ID Pred</b></div>
      <div class='card'><img src='{_b64('img/id_alea.png')}'><b>ID Aleatoric</b></div>
      <div class='card'><img src='{_b64('img/id_epis.png')}'><b>ID Epistemic</b></div>
    </div>
    <div class='grid' style='margin-top:10px'>
      <div class='card'><img src='{_b64('img/ood_raw.png')}'><b>OOD Raw</b></div>
      <div class='card'><img src='{_b64('img/ood_pred.png')}'><b>OOD Pred</b></div>
      <div class='card'><img src='{_b64('img/ood_alea.png')}'><b>OOD Aleatoric</b></div>
      <div class='card'><img src='{_b64('img/ood_epis.png')}'><b>OOD Epistemic</b></div>
    </div>
    </body></html>"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")


def main() -> None:
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print("Running on device:", device)

    extract_dir = download_bbbc038()
    samples = load_all_samples(extract_dir)
    splits = make_splits(samples, seed=42)
    print({k: len(v) for k, v in splits.items()})

    watch_id = splits["test_id"][0]
    ood_id = splits["test_ood"][0]

    # Train 3 independent seeds -> model[0] serves as Single + MC Dropout; all 3 form the Deep Ensemble.
    models, hist0, snaps0 = [], [], []
    for seed in (0, 1, 2):
        m, h, s = train_one_model(
            samples, splits["train_id"], splits["val_id"], device=device,
            seed=seed, epochs=20, watch_id=(watch_id if seed == 0 else None),
        )
        models.append(m)
        if seed == 0:
            hist0, snaps0 = h, s

    predictors = {
        "single_softmax": lambda x: predict_single(models[0], x, device),
        "mc_dropout_15": lambda x: predict_mc_dropout(models[0], x, device, n_samples=15),
        "deep_ensemble_3": lambda x: predict_ensemble(models, x, device),
    }

    summary = {"splits": {k: len(v) for k, v in splits.items()}, "methods": {}, "ood_auroc": {}}
    for name, fn in predictors.items():
        res_clean = evaluate_method(fn, samples, splits["test_id"], corrupt=False)
        res_corrupt = evaluate_method(fn, samples, splits["test_id"], corrupt=True)
        res_ood = evaluate_method(fn, samples, splits["test_ood"], corrupt=False)
        summary["methods"][name] = {
            "test_id_clean": {k: v for k, v in res_clean.items() if k != "per_image"},
            "test_id_corrupt": {k: v for k, v in res_corrupt.items() if k != "per_image"},
            "test_ood": {k: v for k, v in res_ood.items() if k != "per_image"},
        }
        summary["ood_auroc"][name] = {
            "auroc_total": compute_auroc([r["total"] for r in res_clean["per_image"]], [r["total"] for r in res_ood["per_image"]]),
            "auroc_epistemic": compute_auroc([r["epistemic"] for r in res_clean["per_image"]], [r["epistemic"] for r in res_ood["per_image"]]),
        }
        print(f"=== {name} ===", summary["methods"][name], summary["ood_auroc"][name])

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_visuals_and_report(models, samples, watch_id, ood_id, hist0, snaps0, summary, out_dir, device)
    print("Done! Open out/report.html to inspect every layer, epoch, and benchmark number.")


if __name__ == "__main__":
    main()