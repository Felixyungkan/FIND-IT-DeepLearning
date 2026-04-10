import os
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
import albumentations as A
from albumentations.pytorch import ToTensorV2

# =========================
# CONFIG
# =========================
class Config:
    data_dir    = "dataset/train"
    img_size    = 224
    batch_size  = 32
    num_workers = 2
    n_folds     = 3
    seed        = 42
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
# SEED
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(Config.seed)

# =========================
# LOAD PATHS
# =========================
def load_dataset_paths(data_dir):
    image_paths, labels = [], []
    for label_idx, class_name in enumerate(Config.class_names):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.exists(class_path):
            print(f"WARNING: {class_path} not found")
            continue
        for img_name in os.listdir(class_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(class_path, img_name))
                labels.append(label_idx)
    return image_paths, labels

# =========================
# TRANSFORMS (Albumentations)
# =========================
def get_train_transforms():
    return A.Compose([
        A.Resize(Config.img_size, Config.img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.3),

        # Fix: ShiftScaleRotate → Affine
        A.Affine(
            translate_percent=0.05,
            scale=(0.9, 1.1),
            rotate=(-15, 15),
            p=0.5
        ),

        A.OneOf([
            A.MotionBlur(blur_limit=3),
            A.GaussianBlur(blur_limit=3),
            A.MedianBlur(blur_limit=3),
        ], p=0.3),

        A.OneOf([
            A.OpticalDistortion(),
            A.GridDistortion(),
        ], p=0.2),

        A.ColorJitter(
            brightness=0.3, contrast=0.3,
            saturation=0.3, hue=0.1, p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=20, p=0.3
        ),
        A.RandomGamma(p=0.2),
        A.CLAHE(p=0.2),

        # Fix: pakai quality_range
        A.ImageCompression(
            compression_type="jpeg",
            quality_range=(30, 80),
            p=0.4
        ),

        # Fix: pakai num_holes_range, hole_height_range, dll
        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(1, 32),
            hole_width_range=(1, 32),
            fill=0,
            p=0.3
        ),

        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])

def get_val_transforms():
    return A.Compose([
        A.Resize(Config.img_size, Config.img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])

# =========================
# DATASET
# =========================
class FaceAntiSpoofDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label    = self.labels[idx]
        try:
            image = np.array(Image.open(img_path).convert("RGB"))
        except:
            image = np.zeros(
                (Config.img_size, Config.img_size, 3), dtype=np.uint8
            )
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, label

# =========================
# MIXUP
# =========================
def mixup_data(x, y, alpha=0.4):
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# =========================
# CUTMIX
# =========================
def cutmix_data(x, y, alpha=1.0):
    lam     = np.random.beta(alpha, alpha)
    index   = torch.randperm(x.size(0)).to(x.device)
    W, H    = x.size(3), x.size(2)
    cut_rat = np.sqrt(1.0 - lam)
    cut_w   = int(W * cut_rat)
    cut_h   = int(H * cut_rat)
    cx      = np.random.randint(W)
    cy      = np.random.randint(H)
    bbx1    = np.clip(cx - cut_w // 2, 0, W)
    bby1    = np.clip(cy - cut_h // 2, 0, H)
    bbx2    = np.clip(cx + cut_w // 2, 0, W)
    bby2    = np.clip(cy + cut_h // 2, 0, H)
    mixed_x = x.clone()
    mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    lam     = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return mixed_x, y, y[index], lam

# =========================
# CLASS WEIGHTS
# =========================
def get_class_weights(labels):
    class_counts = np.bincount(labels, minlength=Config.num_classes)
    weights      = 1.0 / np.sqrt(class_counts + 1e-6)
    weights      = weights / weights.sum()
    return torch.tensor(weights, dtype=torch.float)

# =========================
# 3-FOLD DATALOADER
# =========================
def get_fold_dataloaders(fold_idx):
    image_paths, labels = load_dataset_paths(Config.data_dir)
    image_paths = np.array(image_paths)
    labels      = np.array(labels)

    skf = StratifiedKFold(
        n_splits=Config.n_folds,
        shuffle=True,
        random_state=Config.seed
    )

    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        if fold == fold_idx:
            train_paths  = image_paths[train_idx]
            val_paths    = image_paths[val_idx]
            train_labels = labels[train_idx]
            val_labels   = labels[val_idx]
            break

    train_dataset = FaceAntiSpoofDataset(
        train_paths, train_labels, get_train_transforms()
    )
    val_dataset = FaceAntiSpoofDataset(
        val_paths, val_labels, get_val_transforms()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=True
    )

    class_weights = get_class_weights(train_labels.tolist())
    return train_loader, val_loader, class_weights

# =========================
# DEBUG
# =========================
if __name__ == "__main__":
    train_loader, val_loader, cw = get_fold_dataloaders(0)
    print("Train batches:", len(train_loader))
    print("Val batches  :", len(val_loader))
    print("Class weights:", cw)
    images, labels = next(iter(train_loader))
    print("Image shape  :", images.shape)