import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_SIZE = 224

# =========================
# TTA TRANSFORMS
# =========================
def get_tta_transforms():
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    return [
        # Original
        A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        # Horizontal flip
        A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        # Rotate +10
        A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Rotate(limit=(10, 10), p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        # Rotate -10
        A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Rotate(limit=(-10, -10), p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        # Brightness + contrast
        A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=1.0
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        # Center crop dari resolusi lebih besar
        A.Compose([
            A.Resize(256, 256),
            A.CenterCrop(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        # JPEG compression (simulate real-world noise)
        A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.ImageCompression(quality_lower=50, quality_upper=70, p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
    ]

# =========================
# TTA PREDICT
# =========================
def tta_predict(model, image_pil, device):
    model.eval()
    img_np = np.array(image_pil.convert("RGB"))
    transforms_list = get_tta_transforms()
    logits_list = []

    with torch.no_grad():
        for transform in transforms_list:
            img_tensor = (
                transform(image=img_np)["image"]
                .unsqueeze(0)
                .to(device)
            )
            output = model(img_tensor)
            logits_list.append(output)

    # Soft average across TTA
    final_logits = torch.mean(torch.stack(logits_list), dim=0)
    probs = F.softmax(final_logits, dim=1)
    pred  = torch.argmax(probs, dim=1)

    return pred.item(), probs.cpu().numpy()