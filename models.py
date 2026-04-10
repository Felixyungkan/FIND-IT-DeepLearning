import torch
import torch.nn as nn
import torch.fft
import timm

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
# MODEL WRAPPER + FFT
# =========================
class ModelWithFFT(nn.Module):
    def __init__(self, backbone, num_classes, dropout=0.4, fft_dim=256):
        super().__init__()
        self.backbone   = backbone
        self.fft_branch = FFTBranch(out_dim=fft_dim)

        # Auto-detect in_features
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
# MODEL WRAPPER (TANPA FFT)
# =========================
class ModelWrapper(nn.Module):
    def __init__(self, backbone, num_classes, dropout=0.4):
        super().__init__()
        self.backbone = backbone

        # Auto-detect in_features
        with torch.no_grad():
            dummy       = torch.zeros(1, 3, 224, 224)
            feat        = self.backbone(dummy)
            in_features = feat.shape[-1]

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)

# =========================
# BUILD FUNCTIONS
# =========================
def build_efficientnet_b0(num_classes=6, pretrained=True):
    backbone = timm.create_model(
        "efficientnet_b0",
        pretrained=pretrained,
        num_classes=0,
        drop_rate=0.2,
        drop_path_rate=0.1
    )
    return ModelWithFFT(backbone, num_classes, dropout=0.3)


def build_mobilenetv3_small(num_classes=6, pretrained=True):
    backbone = timm.create_model(
        "mobilenetv3_small_100",
        pretrained=pretrained,
        num_classes=0,
        drop_rate=0.2
    )
    return ModelWrapper(backbone, num_classes, dropout=0.3)


def build_convnext_tiny(num_classes=6, pretrained=True):
    backbone = timm.create_model(
        "convnext_tiny",
        pretrained=pretrained,
        num_classes=0,
        drop_rate=0.3,
        drop_path_rate=0.3
    )
    return ModelWithFFT(backbone, num_classes, dropout=0.4)


# =========================
# REGISTRY
# =========================
MODEL_REGISTRY = {
 #   "mobilenetv3_small": build_mobilenetv3_small,
    "convnext_tiny":     build_convnext_tiny,
 #   "efficientnet_b0":   build_efficientnet_b0,
}

MODEL_WEIGHTS = {
    "efficientnet_b0":   0.40,
    "mobilenetv3_small": 0.20,
    "convnext_tiny":     0.40,
}

# =========================
# DEBUG
# =========================
if __name__ == "__main__":
    for name, builder in MODEL_REGISTRY.items():
        model = builder(num_classes=6, pretrained=False)
        x     = torch.randn(2, 3, 224, 224)
        out   = model(x)
        total = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{name}: output={out.shape}, params={total:.1f}M")