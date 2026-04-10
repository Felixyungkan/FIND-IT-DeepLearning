import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from tqdm import tqdm
from sklearn.metrics import f1_score

from preprocessing import Config, get_fold_dataloaders, mixup_data, mixup_criterion, cutmix_data
from models import MODEL_REGISTRY

# =========================
# CONFIG
# =========================
STUDY_MODEL    = "efficientnet_b0"   # model yang di-tune
N_TRIALS       = 30                  # jumlah trial
FOLD_IDX       = 0                   # pakai fold 0 untuk speed
EPOCHS         = 15                  # lebih sedikit dari training penuh supaya cepat
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PATH      = "models/optuna_best_params.json"

# =========================
# FOCAL LOSS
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
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()

# =========================
# TRAIN ONE EPOCH
# =========================
def train_one_epoch(model, loader, optimizer, criterion, scaler, mixup_alpha, aug_prob):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        r = np.random.rand()
        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            if r < aug_prob / 2:
                images, y_a, y_b, lam = mixup_data(images, labels, mixup_alpha)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            elif r < aug_prob:
                images, y_a, y_b, lam = cutmix_data(images, labels, 1.0)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)

# =========================
# VALIDATE
# =========================
def validate(model, loader):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(DEVICE)
            outputs = model(images)
            preds   = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return f1_score(all_labels, all_preds, average="macro")

# =========================
# OBJECTIVE FUNCTION
# =========================
def objective(trial):
    # -------------------------
    # Hyperparameter yang di-tune
    # -------------------------
    lr           = trial.suggest_float("lr",           1e-5, 1e-3, log=True)
    dropout      = trial.suggest_float("dropout",      0.1,  0.5)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

    # -------------------------
    # Load data
    # -------------------------
    train_loader, val_loader, class_weights = get_fold_dataloaders(FOLD_IDX)

    # -------------------------
    # Build model dengan dropout dari trial
    # -------------------------
    backbone = __import__("timm").create_model(
        "efficientnet_b0",
        pretrained=True,
        num_classes=0,
        drop_rate=dropout,
        drop_path_rate=dropout * 0.5
    )
    from models import FFTBranch, ModelWithFFT
    in_features = backbone.num_features
    model = ModelWithFFT(
        backbone, in_features,
        num_classes=Config.num_classes,
        dropout=dropout
    ).to(DEVICE)

    # -------------------------
    # Freeze backbone awal
    # -------------------------
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = False

    # -------------------------
    # Optimizer & scheduler
    # -------------------------
    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n]
    fft_params      = [p for n, p in model.named_parameters() if "fft_branch" in n]
    head_params     = [p for n, p in model.named_parameters()
                       if "backbone" not in n and "fft_branch" not in n]

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.1},
        {"params": fft_params,      "lr": lr},
        {"params": head_params,     "lr": lr},
    ], weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, eta_min=1e-6
    )

    criterion = FocalLoss(
        alpha=class_weights.to(DEVICE),
        gamma=2,
        label_smoothing=0.1
    )
    scaler = torch.cuda.amp.GradScaler()

    # -------------------------
    # Training loop
    # -------------------------
    best_f1 = 0.0

    for epoch in range(EPOCHS):

        # Unfreeze backbone di epoch 8
        if epoch == 8:
            for name, param in model.named_parameters():
                if "backbone" in name:
                    param.requires_grad = True

        train_one_epoch(
            model, train_loader, optimizer, criterion,
            scaler, mixup_alpha=0.4, aug_prob=0.5
        )
        val_f1 = validate(model, val_loader)
        scheduler.step()

        if val_f1 > best_f1:
            best_f1 = val_f1

        # Pruning — stop trial yang tidak promising
        trial.report(val_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_f1

# =========================
# MAIN
# =========================
def main():
    print("=" * 50)
    print(f"  OPTUNA TUNING — {STUDY_MODEL.upper()}")
    print(f"  Trials  : {N_TRIALS}")
    print(f"  Fold    : {FOLD_IDX}")
    print(f"  Epochs  : {EPOCHS} per trial")
    print(f"  Device  : {DEVICE}")
    print("=" * 50)

    os.makedirs("models", exist_ok=True)

    # TPE sampler + MedianPruner supaya trial buruk dihentikan lebih awal
    sampler = TPESampler(seed=42)
    pruner  = MedianPruner(n_startup_trials=5, n_warmup_steps=5)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name=f"optuna_{STUDY_MODEL}"
    )

    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    # -------------------------
    # Hasil terbaik
    # -------------------------
    best = study.best_trial
    print("\n" + "=" * 50)
    print("  ✅ BEST TRIAL")
    print("=" * 50)
    print(f"  F1 (val)     : {best.value:.4f}")
    print(f"  lr           : {best.params['lr']:.2e}")
    print(f"  dropout      : {best.params['dropout']:.3f}")
    print(f"  weight_decay : {best.params['weight_decay']:.2e}")

    # -------------------------
    # Simpan hasil
    # -------------------------
    import json
    result = {
        "model"       : STUDY_MODEL,
        "best_f1"     : best.value,
        "best_params" : best.params
    }
    with open(SAVE_PATH, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Best params saved → {SAVE_PATH}")
    print("\n📋 Cara pakai di train.py:")
    print(f"   lr           = {best.params['lr']:.2e}")
    print(f"   dropout      = {best.params['dropout']:.3f}")
    print(f"   weight_decay = {best.params['weight_decay']:.2e}")
    print("=" * 50)

    # -------------------------
    # Top 5 trial
    # -------------------------
    print("\n📊 TOP 5 TRIALS:")
    trials_df = study.trials_dataframe()
    top5 = trials_df.sort_values("value", ascending=False).head(5)
    print(top5[["number", "value", "params_lr", "params_dropout", "params_weight_decay"]].to_string(index=False))


if __name__ == "__main__":
    main()