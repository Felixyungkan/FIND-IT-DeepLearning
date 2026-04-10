import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score

from preprocessing import (
    Config, get_fold_dataloaders,
    mixup_data, mixup_criterion, cutmix_data
)
from models import MODEL_REGISTRY

# =========================
# TRAIN CONFIG
# =========================
class TrainConfig:
    device         = "cuda" if torch.cuda.is_available() else "cpu"
    epochs         = 30
    lr             = 3e-4
    patience       = 7
    mixup_alpha    = 0.4
    cutmix_alpha   = 1.0
    aug_prob       = 0.5
    unfreeze_epoch = 10

# =========================
# DUMMY SCALER (CPU SAFE)
# =========================
class DummyScaler:
    def scale(self, loss): return loss
    def step(self, optimizer): optimizer.step()
    def update(self): pass

# =========================
# FOCAL LOSS + LABEL SMOOTHING
# =========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(
            weight=alpha,
            reduction='none',
            label_smoothing=label_smoothing
        )

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt      = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()

# =========================
# TRAIN ONE EPOCH
# =========================
def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        r = np.random.rand()
        optimizer.zero_grad()

        if r < TrainConfig.aug_prob / 2:
            images, y_a, y_b, lam = mixup_data(
                images, labels, TrainConfig.mixup_alpha
            )
            outputs = model(images)
            loss    = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        elif r < TrainConfig.aug_prob:
            images, y_a, y_b, lam = cutmix_data(
                images, labels, TrainConfig.cutmix_alpha
            )
            outputs = model(images)
            loss    = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(images)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)

# =========================
# VALIDATE
# =========================
def validate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds   = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return f1_score(all_labels, all_preds, average="macro")

# =========================
# TRAIN SINGLE MODEL + FOLD
# =========================
def train_fold(model_name, fold_idx, train_loader, val_loader, class_weights):
    print(f"\n{'='*50}")
    print(f"  {model_name.upper()} | Fold {fold_idx + 1}/{Config.n_folds}")
    print(f"{'='*50}")

    device = TrainConfig.device
    model  = MODEL_REGISTRY[model_name](
        num_classes=Config.num_classes, pretrained=True
    ).to(device)

    criterion = FocalLoss(
        alpha=class_weights.to(device),
        gamma=2,
        label_smoothing=0.1
    )

    # Freeze backbone di awal
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = False

    # Cek ada FFT atau tidak
    has_fft = any("fft_branch" in n for n, _ in model.named_parameters())
    print(f"  FFT Branch: {'✅ Ya' if has_fft else '❌ Tidak'}")

    # Kelompokkan parameter pakai id() supaya tidak overlap
    backbone_params = []
    fft_params      = []
    head_params     = []
    seen_ids        = set()

    for name, param in model.named_parameters():
        if id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        if "backbone" in name:
            backbone_params.append(param)
        elif "fft_branch" in name:
            fft_params.append(param)
        else:
            head_params.append(param)

    if has_fft:
        optimizer = optim.AdamW([
            {"params": backbone_params, "lr": 1e-5},
            {"params": fft_params,      "lr": TrainConfig.lr},
            {"params": head_params,     "lr": TrainConfig.lr},
        ], weight_decay=1e-4)
    else:
        optimizer = optim.AdamW([
            {"params": backbone_params, "lr": 1e-5},
            {"params": head_params,     "lr": TrainConfig.lr},
        ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=1, eta_min=1e-6
    )

    # DummyScaler aman untuk CPU maupun GPU
    scaler = DummyScaler()

    best_f1          = 0
    patience_counter = 0
    os.makedirs("models", exist_ok=True)
    save_path = f"models/{model_name}_fold{fold_idx}.pth"

    for epoch in range(TrainConfig.epochs):

        if epoch == TrainConfig.unfreeze_epoch:
            print(f"  🔓 Unfreezing backbone (epoch {epoch})...")
            for name, param in model.named_parameters():
                if "backbone" in name:
                    param.requires_grad = True

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device
        )
        val_f1 = validate(model, val_loader, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch+1:02d}/{TrainConfig.epochs} | "
            f"Loss: {train_loss:.4f} | F1: {val_f1:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        torch.save(
            model.state_dict(),
            save_path.replace(".pth", "_last.pth")
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print(f"  ✅ Best saved! F1={best_f1:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= TrainConfig.patience:
            print(f"  ⛔ Early stopping (patience={TrainConfig.patience})")
            break

    return best_f1

# =========================
# MAIN: 3-FOLD CV SEMUA MODEL
# =========================
def main():
    all_results = {}

    for model_name in MODEL_REGISTRY.keys():
        fold_scores = []
        print(f"\n{'#'*50}")
        print(f"  MODEL: {model_name.upper()}")
        print(f"{'#'*50}")

        for fold_idx in range(Config.n_folds):

            # Skip fold yang sudah ada
            save_path = f"models/{model_name}_fold{fold_idx}.pth"
            if os.path.exists(save_path):
                print(f"  ⏭️  Skip {model_name} fold {fold_idx} (sudah ada)")
                fold_scores.append(0.0)
                continue

            # =========================
            # SKIP MANUAL: convnext_tiny fold 0
            # =========================
            if model_name == "convnext_tiny" and fold_idx == 0:
                print(f"  ⏭️  Skip convnext_tiny fold 0 (manual skip)")
                fold_scores.append(0.0)
                continue

            train_loader, val_loader, class_weights = get_fold_dataloaders(
                fold_idx
            )
            best_f1 = train_fold(
                model_name, fold_idx,
                train_loader, val_loader, class_weights
            )
            fold_scores.append(best_f1)
            print(f"  >> Fold {fold_idx+1} Best F1: {best_f1:.4f}")

        mean_f1 = np.mean(fold_scores)
        std_f1  = np.std(fold_scores)
        all_results[model_name] = (mean_f1, std_f1)
        print(f"\n  🏆 {model_name} CV F1: {mean_f1:.4f} ± {std_f1:.4f}")

    print("\n" + "=" * 50)
    print("📊 FINAL CROSS-VALIDATION RESULTS:")
    for name, (mean, std) in all_results.items():
        print(f"  {name:20s}: {mean:.4f} ± {std:.4f}")
    print("=" * 50)

    
# def main2():
#     all_results = {}

#     for model_name in MODEL_REGISTRY.keys():
#         fold_scores = []
#         print(f"\n{'#'*50}")
#         print(f"  MODEL: {model_name.upper()}")
#         print(f"{'#'*50}")

#         for fold_idx in range(Config.n_folds):

#             # Skip fold yang sudah ada
#             save_path = f"models/{model_name}_fold{fold_idx}.pth"
#             if os.path.exists(save_path):
#                 print(f"  ⏭️  Skip {model_name} fold {fold_idx} (sudah ada)")
#                 fold_scores.append(0.0)
#                 continue

#             train_loader, val_loader, class_weights = get_fold_dataloaders(
#                 fold_idx
#             )
#             best_f1 = train_fold(
#                 model_name, fold_idx,
#                 train_loader, val_loader, class_weights
#             )
#             fold_scores.append(best_f1)
#             print(f"  >> Fold {fold_idx+1} Best F1: {best_f1:.4f}")

#         mean_f1 = np.mean(fold_scores)
#         std_f1  = np.std(fold_scores)
#         all_results[model_name] = (mean_f1, std_f1)
#         print(f"\n  🏆 {model_name} CV F1: {mean_f1:.4f} ± {std_f1:.4f}")

#     print("\n" + "=" * 50)
#     print("📊 FINAL CROSS-VALIDATION RESULTS:")
#     for name, (mean, std) in all_results.items():
#         print(f"  {name:20s}: {mean:.4f} ± {std:.4f}")
#     print("=" * 50)


if __name__ == "__main__":
    main()