import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score
import json

from preprocessing import get_fold_dataloaders, Config
from ensemble import load_all_models
from tta import tta_predict

# =========================
# CONFIG
# =========================
THRESHOLD_STEPS = np.arange(0.1, 0.95, 0.05)

# =========================
# COLLECT PROBS FROM VAL
# =========================
def collect_probs(models, val_loader, device):
    """Collect probabilitas dari semua model via simple forward (tanpa TTA supaya cepat)."""
    all_probs  = []
    all_labels = []

    for images, labels in tqdm(val_loader, desc="Collecting probs"):
        images = images.to(device)
        batch_logits = []

        with torch.no_grad():
            for tag, model_name, model in models:
                logits = model(images)
                batch_logits.append(logits.cpu())

        avg_logits = torch.mean(torch.stack(batch_logits), dim=0)
        probs      = torch.softmax(avg_logits, dim=1)

        all_probs.append(probs)
        all_labels.append(labels)

    all_probs  = torch.cat(all_probs, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    return all_probs, all_labels

# =========================
# APPLY THRESHOLD
# =========================
def apply_threshold(probs, thresholds):
    """
    Tiap kelas punya threshold sendiri.
    Kalau tidak ada kelas yang melewati threshold → ambil argmax biasa.
    """
    n_samples, n_classes = probs.shape
    preds = []

    for i in range(n_samples):
        p = probs[i]
        # Cek kelas mana yang melewati threshold
        passed = [c for c in range(n_classes) if p[c] >= thresholds[c]]

        if passed:
            # Ambil kelas dengan prob tertinggi di antara yang passed
            pred = max(passed, key=lambda c: p[c])
        else:
            # Fallback: argmax biasa
            pred = np.argmax(p)

        preds.append(pred)

    return np.array(preds)

# =========================
# FIND BEST THRESHOLD PER CLASS
# =========================
def find_best_thresholds(probs, labels):
    n_classes   = probs.shape[1]
    best_thresh = [0.5] * n_classes

    print("\n🔍 Searching threshold per kelas...")

    # Grid search per kelas
    for cls in range(n_classes):
        best_f1  = 0
        best_t   = 0.5

        for t in THRESHOLD_STEPS:
            # Ubah threshold kelas ini, sisanya tetap
            trial_thresh = best_thresh.copy()
            trial_thresh[cls] = t

            preds = apply_threshold(probs, trial_thresh)
            f1    = f1_score(labels, preds, average="macro")

            if f1 > best_f1:
                best_f1 = f1
                best_t  = t

        best_thresh[cls] = best_t
        print(
            f"  {Config.class_names[cls]:20s}: "
            f"threshold={best_t:.2f} | F1={best_f1:.4f}"
        )

    return best_thresh

# =========================
# MAIN
# =========================
def main():
    print("=" * 50)
    print("  FIND BEST THRESHOLD")
    print("=" * 50)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n🚀 Loading models...")
    models = load_all_models(device)
    print(f"✅ Total models: {len(models)}")

    print("\n📂 Loading validation data (fold 0)...")
    _, val_loader, _ = get_fold_dataloaders(0)

    print("\n🔍 Collecting probabilities...")
    probs, labels = collect_probs(models, val_loader, device)

    # F1 sebelum threshold tuning
    preds_before = np.argmax(probs, axis=1)
    f1_before    = f1_score(labels, preds_before, average="macro")
    print(f"\n  F1 sebelum tuning : {f1_before:.4f}")

    # Cari threshold optimal
    best_thresh = find_best_thresholds(probs, labels)

    # F1 setelah threshold tuning
    preds_after = apply_threshold(probs, best_thresh)
    f1_after    = f1_score(labels, preds_after, average="macro")
    print(f"\n  F1 setelah tuning : {f1_after:.4f}")
    print(f"  Perubahan         : {f1_after - f1_before:+.4f}")

    # Simpan threshold
    result = {
        "thresholds": best_thresh,
        "class_names": Config.class_names,
        "f1_before": float(f1_before),
        "f1_after": float(f1_after)
    }
    with open("models/thresholds.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Thresholds saved → models/thresholds.json")

    print("\n📋 Summary:")
    for i, (cls, t) in enumerate(zip(Config.class_names, best_thresh)):
        print(f"  {cls:20s}: {t:.2f}")

if __name__ == "__main__":
    main()