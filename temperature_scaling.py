import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score

from preprocessing import get_fold_dataloaders, Config
from ensemble import load_all_models

# =========================
# TEMPERATURE SCALING
# =========================
class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature

# =========================
# COLLECT LOGITS FROM VAL
# =========================
def collect_logits(models, val_loader, device):
    all_logits = []
    all_labels = []

    for images, labels in tqdm(val_loader, desc="Collecting logits"):
        images = images.to(device)
        batch_logits = []

        with torch.no_grad():
            for tag, model_name, model in models:
                logits = model(images)
                batch_logits.append(logits.cpu())

        # Average logits dari semua model
        avg_logits = torch.mean(torch.stack(batch_logits), dim=0)
        all_logits.append(avg_logits)
        all_labels.append(labels)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return all_logits, all_labels

# =========================
# FIND BEST TEMPERATURE
# =========================
def find_temperature(logits, labels, device):
    temp_model = TemperatureScaling().to(device)
    logits     = logits.to(device)
    labels     = labels.to(device)

    optimizer = torch.optim.LBFGS(
        [temp_model.temperature],
        lr=0.01,
        max_iter=100
    )
    criterion = nn.CrossEntropyLoss()

    def eval_step():
        optimizer.zero_grad()
        scaled = temp_model(logits)
        loss   = criterion(scaled, labels)
        loss.backward()
        return loss

    optimizer.step(eval_step)

    temp_value = temp_model.temperature.item()
    temp_value = max(0.1, min(temp_value, 5.0))  # clamp supaya wajar

    print(f"\n  🌡️  Optimal temperature: {temp_value:.4f}")
    return temp_value

# =========================
# EVALUATE BEFORE vs AFTER
# =========================
def evaluate(logits, labels, temperature=1.0):
    scaled = logits / temperature
    probs  = torch.softmax(scaled, dim=1)
    preds  = torch.argmax(probs, dim=1).numpy()
    f1     = f1_score(labels.numpy(), preds, average="macro")
    return f1

# =========================
# MAIN
# =========================
def main():
    print("=" * 50)
    print("  TEMPERATURE SCALING")
    print("=" * 50)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n🚀 Loading models...")
    models = load_all_models(device)
    print(f"✅ Total models: {len(models)}")

    print("\n📂 Loading validation data (fold 0)...")
    _, val_loader, _ = get_fold_dataloaders(0)

    print("\n🔍 Collecting logits...")
    logits, labels = collect_logits(models, val_loader, device)

    # Sebelum scaling
    f1_before = evaluate(logits, labels, temperature=1.0)
    print(f"\n  F1 sebelum scaling : {f1_before:.4f}")

    # Cari temperature optimal
    print("\n🔧 Finding optimal temperature...")
    best_temp = find_temperature(logits, labels, device)

    # Setelah scaling
    f1_after = evaluate(logits, labels, temperature=best_temp)
    print(f"  F1 setelah scaling : {f1_after:.4f}")
    print(f"  Perubahan          : {f1_after - f1_before:+.4f}")

    # Simpan
    torch.save({"temperature": best_temp}, "models/temperature.pth")
    print(f"\n✅ Temperature saved → models/temperature.pth")
    print(f"   Gunakan temperature={best_temp:.4f} di pipeline.py")

if __name__ == "__main__":
    main()