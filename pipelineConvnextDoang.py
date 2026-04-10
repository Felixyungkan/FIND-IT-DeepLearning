import os
import timm
import torch
import torch.nn as nn
import torch.fft
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

# =========================
# CONFIG
# =========================
class InferenceConfig:
    test_dir    = "dataset/test"
    output_file = "submission.csv"
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    model_paths = [
        "models/convnext_tiny_fold0.pth",
        "models/convnext_tiny_fold1.pth",
        "models/convnext_tiny_fold2.pth",
    ]
    class_names = [
        "realperson",
        "fake_printed",
        "fake_screen",
        "fake_mask",
        "fake_mannequin",
        "fake_unknown"
    ]
    num_classes = len(class_names)

# =========================
# FFT BRANCH
# =========================
class FFTBranch(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, out_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def compute_fft(self, x):
        gray = (
            0.2989 * x[:, 0, :, :] +
            0.5870 * x[:, 1, :, :] +
            0.1140 * x[:, 2, :, :]
        )
        fft       = torch.fft.fft2(gray)
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shift)
        magnitude = torch.log1p(magnitude)
        mean      = magnitude.mean(dim=(1, 2), keepdim=True)
        std       = magnitude.std(dim=(1, 2), keepdim=True) + 1e-6
        magnitude = (magnitude - mean) / std
        return magnitude.unsqueeze(1)

    def forward(self, x):
        fft_map = self.compute_fft(x)
        feat    = self.conv(fft_map)
        return self.fc(feat)

# =========================
# MODEL
# =========================
class ModelWithFFT(nn.Module):
    def __init__(self, num_classes=6, dropout=0.4, fft_dim=256):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=False,
            num_classes=0,
            drop_rate=0.3,
            drop_path_rate=0.3
        )
        self.fft_branch = FFTBranch(out_dim=fft_dim)

        with torch.no_grad():
            dummy       = torch.zeros(1, 3, 224, 224)
            feat        = self.backbone(dummy)
            in_features = feat.shape[-1]

        self.head = nn.Sequential(
            nn.LayerNorm(in_features + fft_dim),
            nn.Dropout(dropout),
            nn.Linear(in_features + fft_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        rgb_feat = self.backbone(x)
        fft_feat = self.fft_branch(x)
        combined = torch.cat([rgb_feat, fft_feat], dim=1)
        return self.head(combined)

# =========================
# PREPROCESSING
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# =========================
# LOAD MODEL
# =========================
def load_model(path, device):
    model = ModelWithFFT(
        num_classes=InferenceConfig.num_classes,
        dropout=0.4,
        fft_dim=256
    )
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

# =========================
# LOAD TEST IMAGES
# =========================
def get_test_images(test_dir):
    images = sorted([
        f for f in os.listdir(test_dir)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ])
    return images

# =========================
# MAIN INFERENCE
# =========================
def run_inference():
    print("=" * 50)
    print("  INFERENCE PIPELINE")
    print("=" * 50)

    # Load semua fold
    print(f"\n🚀 Loading models...")
    models = []
    for path in InferenceConfig.model_paths:
        model = load_model(path, InferenceConfig.device)
        models.append(model)
        print(f"✅ Loaded: {path}")

    # Load test images
    print("\n📂 Scanning test images...")
    test_images = get_test_images(InferenceConfig.test_dir)
    print(f"Total: {len(test_images)} images")

    results = []
    print("\n🧠 Running inference...")

    with torch.no_grad():
        for img_name in tqdm(test_images):
            try:
                img_path = os.path.join(InferenceConfig.test_dir, img_name)
                image    = Image.open(img_path).convert("RGB")
                tensor   = transform(image).unsqueeze(0).to(InferenceConfig.device)

                # Rata-rata probabilitas dari semua fold
                probs_list = []
                for model in models:
                    output = model(tensor)
                    probs  = torch.softmax(output, dim=1)
                    probs_list.append(probs)

                avg_probs  = torch.stack(probs_list).mean(dim=0)
                pred_idx   = int(torch.argmax(avg_probs, dim=1).item())
                pred_label = InferenceConfig.class_names[pred_idx]

                results.append({
                    "id"   : img_name.rsplit(".", 1)[0],
                    "label": pred_label
                })

            except Exception as e:
                print(f"❌ Error on {img_name}: {e}")
                results.append({
                    "id"   : img_name.rsplit(".", 1)[0],
                    "label": "realperson"
                })

    # Simpan submission
    df = pd.DataFrame(results)
    df.to_csv(InferenceConfig.output_file, index=False)

    print(f"\n✅ Submission saved → {InferenceConfig.output_file}")
    print(f"\n📊 Distribusi prediksi:")
    print(df["label"].value_counts().to_string())
    print("=" * 50)

if __name__ == "__main__":
    run_inference()