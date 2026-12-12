import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import download_bbbc038, load_all_samples, make_splits
from src.train_eval import train_one_model
from src.uncertainty import decompose_uncertainty, foreground_dice, image_uncertainty_score, predict_ensemble


def eval_ensemble_dice(models, samples: dict[str, dict], ids: list[str], device: torch.device) -> float:
    """Mean foreground Dice of the 3-model ensemble on a held-out split."""
    scores = []
    for sid in ids:
        unc = decompose_uncertainty(predict_ensemble(models, samples[sid]["x"], device))
        scores.append(foreground_dice(unc["mean_probs"], samples[sid]["y"]))
    return float(np.mean(scores))


def select_epistemic(models, samples: dict[str, dict], pool_ids: list[str], k: int, device: torch.device) -> list[str]:
    """Pick the k unlabeled pool images with the highest ensemble epistemic uncertainty."""
    scored = []
    for sid in pool_ids:
        unc = decompose_uncertainty(predict_ensemble(models, samples[sid]["x"], device))
        score = image_uncertainty_score(unc["epistemic"], unc["mean_probs"])
        scored.append((score, sid))
    scored.sort(reverse=True)
    return [sid for _, sid in scored[:k]]


def train_ensemble(samples, labeled_ids, val_ids, device, epochs: int = 25):
    models = []
    for seed in (0, 1, 2):
        m, _, _ = train_one_model(samples, labeled_ids, val_ids, device=device, seed=seed, epochs=epochs)
        models.append(m)
    return models


def main() -> None:
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print("Active Learning on device:", device)

    samples = load_all_samples(download_bbbc038())
    splits = make_splits(samples, seed=42)

    # Split OOD images cleanly into unlabeled pool (60) and untouched final test set (64)
    rng = np.random.default_rng(42)
    ood_perm = [splits["test_ood"][i] for i in rng.permutation(len(splits["test_ood"]))]
    pool_ood, eval_ood = ood_perm[:60], ood_perm[60:]
    eval_id = splits["test_id"]
    val_fast = splits["val_id"][:30]

    init_labeled = splits["train_id"][:30]
    init_pool = splits["train_id"][30:130] + pool_ood  # 100 fluorescence + 60 unseen OOD = 160 pool
    query_size, n_rounds = 20, 2

    # Round 0 is identical for both strategies (30 fluorescence images) -> train once and share
    print("\n=== Round 0 (shared start: 30 fluorescence images) ===")
    m0 = train_ensemble(samples, init_labeled, val_fast, device)
    r0_id = eval_ensemble_dice(m0, samples, eval_id, device)
    r0_ood = eval_ensemble_dice(m0, samples, eval_ood, device)
    print(f"Round 0 | n=30 | ID Dice={r0_id:.3f} | OOD Dice={r0_ood:.3f}")

    results = {}
    for strategy in ("random", "epistemic"):
        print(f"\n================ Strategy: {strategy} ================")
        labeled = list(init_labeled)
        pool = list(init_pool)
        models = m0
        log = [{"round": 0, "n_labeled": len(labeled), "id_dice": r0_id, "ood_dice": r0_ood, "picked_ood": 0}]

        for rd in range(1, n_rounds + 1):
            if strategy == "random":
                chosen = [pool[i] for i in np.random.default_rng(100 + rd).choice(len(pool), size=query_size, replace=False)]
            else:
                chosen = select_epistemic(models, samples, pool, k=query_size, device=device)

            picked_ood = sum(1 for sid in chosen if samples[sid]["modality"] != "fluorescence")
            labeled.extend(chosen)
            pool = [sid for sid in pool if sid not in set(chosen)]

            models = train_ensemble(samples, labeled, val_fast, device)
            id_d = eval_ensemble_dice(models, samples, eval_id, device)
            ood_d = eval_ensemble_dice(models, samples, eval_ood, device)
            print(f"[{strategy}] Round {rd} | n={len(labeled)} | picked_ood={picked_ood}/{query_size} | ID={id_d:.3f} | OOD={ood_d:.3f}")
            log.append({"round": rd, "n_labeled": len(labeled), "id_dice": id_d, "ood_dice": ood_d, "picked_ood": picked_ood})

        results[strategy] = log

    (res_dir / "active_learning.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot OOD adaptation and ID retention side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for strat, col, lbl in [("random", "#64748b", "Random selection"), ("epistemic", "#2563eb", "Epistemic Active Learning")]:
        xs = [r["n_labeled"] for r in results[strat]]
        ax1.plot(xs, [r["ood_dice"] for r in results[strat]], marker="o", lw=2.2, color=col, label=lbl)
        ax2.plot(xs, [r["id_dice"] for r in results[strat]], marker="o", lw=2.2, color=col, label=lbl)
    ax1.set_title("Unseen Modality (OOD) Adaptation"); ax1.set_xlabel("Labeled Images"); ax1.set_ylabel("Test Dice"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_title("Fluorescence (ID) Retention"); ax2.set_xlabel("Labeled Images"); ax2.set_ylabel("Test Dice"); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "active_learning.png", dpi=150)
    plt.close()
    print("\nSaved results/active_learning.json and results/active_learning.png")


if __name__ == "__main__":
    main()