import torch
import torch.nn as nn
import timm
import torch.fft

class MultiHeadHybridModel(nn.Module):
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()

        # =========================
        # LIGHTER BACKBONE (ANTI OVERFIT)
        # =========================
        self.rgb_backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0
        )
        rgb_dim = self.rgb_backbone.num_features

        self.texture_backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0
        )
        texture_dim = self.texture_backbone.num_features

        # =========================
        # FEATURE BALANCING (IMPORTANT)
        # =========================
        self.rgb_proj = nn.Linear(rgb_dim, 512)
        self.texture_proj = nn.Linear(texture_dim, 512)

        # =========================
        # ATTENTION FUSION (🔥 BOOST F1)
        # =========================
        self.attention = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )

        # =========================
        # CLASSIFIER
        # =========================
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    # =========================
    # FFT IMPROVED
    # =========================
    def compute_texture(self, x):
        gray = 0.2989*x[:,0,:,:] + 0.5870*x[:,1,:,:] + 0.1140*x[:,2,:,:]

        fft = torch.fft.fft2(gray)
        fft_shift = torch.fft.fftshift(fft)

        magnitude = torch.abs(fft_shift)

        # 🔥 LOG SCALE (IMPORTANT)
        magnitude = torch.log1p(magnitude)

        # 🔥 NORMALIZATION
        magnitude = (magnitude - magnitude.mean(dim=(1,2), keepdim=True)) / \
                    (magnitude.std(dim=(1,2), keepdim=True) + 1e-6)

        magnitude = magnitude.unsqueeze(1)
        magnitude = magnitude.repeat(1,3,1,1)

        return magnitude

    def forward(self, x):

        rgb_feat = self.rgb_backbone(x)
        texture_input = self.compute_texture(x)
        texture_feat = self.texture_backbone(texture_input)

        # projection
        rgb_feat = self.rgb_proj(rgb_feat)
        texture_feat = self.texture_proj(texture_feat)

        # concat
        combined = torch.cat([rgb_feat, texture_feat], dim=1)

        # attention weighting
        attn = self.attention(combined)  # [B,2]
        rgb_w = attn[:,0].unsqueeze(1)
        tex_w = attn[:,1].unsqueeze(1)

        fused = torch.cat([rgb_feat * rgb_w, texture_feat * tex_w], dim=1)

        out = self.classifier(fused)
        return out