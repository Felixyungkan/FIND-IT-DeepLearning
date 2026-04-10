import torch
import numpy as np
from models import MODEL_REGISTRY, MODEL_WEIGHTS
from preprocessing import Config
from tta import tta_predict

N_FOLDS = Config.n_folds

# =========================
# SAFE LOAD
# =========================
def safe_load(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model" in checkpoint:
            checkpoint = checkpoint["model"]
    new_sd = {k.replace("module.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_sd, strict=False)
    return model

# =========================
# LOAD ALL FOLD MODELS
# =========================
def load_all_models(device):
    models = []

    for model_name, builder in MODEL_REGISTRY.items():
        for fold_idx in range(N_FOLDS):
            path = f"models/{model_name}_fold{fold_idx}.pth"
            try:
                model = builder(num_classes=Config.num_classes, pretrained=False)
                model = safe_load(model, path, device)
                model.to(device).eval()
                tag = f"{model_name}_fold{fold_idx}"
                models.append((tag, model_name, model))
                print(f"✅ Loaded: {tag}")
            except Exception as e:
                print(f"❌ Failed: {model_name} fold {fold_idx} → {e}")

    return models

# =========================
# SOFT VOTING (simple average)
# =========================
def ensemble_predict(models, image_pil, device):
    probs_list = []

    for tag, model_name, model in models:
        _, probs = tta_predict(model, image_pil, device)
        probs_list.append(torch.tensor(probs, dtype=torch.float32))

    final_probs = torch.mean(torch.stack(probs_list), dim=0)
    pred = torch.argmax(final_probs, dim=1)
    return pred.item(), final_probs.numpy()

# =========================
# WEIGHTED SOFT VOTING
# =========================
def ensemble_predict_weighted(models, image_pil, device):
    weighted_probs = []
    total_weight = 0.0

    for tag, model_name, model in models:
        _, probs = tta_predict(model, image_pil, device)
        weight = MODEL_WEIGHTS.get(model_name, 1.0 / len(models))
        weighted_probs.append(
            torch.tensor(probs, dtype=torch.float32) * weight
        )
        total_weight += weight

    final_probs = torch.sum(torch.stack(weighted_probs), dim=0) / total_weight
    pred = torch.argmax(final_probs, dim=1)
    return pred.item(), final_probs.numpy()