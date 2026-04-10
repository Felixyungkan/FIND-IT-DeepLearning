import os
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ensemble import load_all_models, ensemble_predict_weighted
from preprocessing import Config

# =========================
# CONFIG
# =========================
class InferenceConfig:
    test_dir    = "dataset/test"
    output_file = "submission.csv"
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    class_names = [
        "realperson",
        "fake_printed",
        "fake_screen",
        "fake_mask",
        "fake_mannequin",
        "fake_unknown"
    ]

# =========================
# LOAD CALIBRATION
# =========================
def load_calibration():
    temperature = 1.0
    thresholds  = [0.5] * len(InferenceConfig.class_names)

    try:
        temp_data   = torch.load("models/temperature.pth", map_location="cpu")
        temperature = temp_data["temperature"]
        print(f"✅ Temperature loaded : {temperature:.4f}")
    except:
        print("⚠️  Temperature tidak ada, pakai default 1.0")

    try:
        with open("models/thresholds.json") as f:
            thresh_data = json.load(f)
        thresholds = thresh_data["thresholds"]
        print(f"✅ Thresholds loaded  : {[round(t,2) for t in thresholds]}")
    except:
        print("⚠️  Thresholds tidak ada, pakai default 0.5")

    return temperature, thresholds

# =========================
# PREDICT DENGAN CALIBRATION
# =========================
def predict_calibrated(probs_np, temperature, thresholds):
    # Apply temperature
    probs_tensor = torch.tensor(probs_np, dtype=torch.float32)
    probs_tensor = probs_tensor / temperature
    probs        = torch.softmax(probs_tensor, dim=-1).numpy()

    # Pastikan 1D
    if probs.ndim == 2:
        probs = probs[0]

    n_classes = len(probs)

    # Apply threshold per kelas
    passed = [c for c in range(n_classes) if probs[c] >= thresholds[c]]

    if passed:
        pred_idx = max(passed, key=lambda c: probs[c])
    else:
        pred_idx = int(np.argmax(probs))

    return pred_idx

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

    # Load calibration
    print("\n📦 Loading calibration...")
    temperature, thresholds = load_calibration()

    # Load models
    print(f"\n🚀 Loading models...")
    models = load_all_models(InferenceConfig.device)
    print(f"✅ Total models loaded: {len(models)}")

    # Load test images
    print("\n📂 Scanning test images...")
    test_images = get_test_images(InferenceConfig.test_dir)
    print(f"Total: {len(test_images)} images")

    results = []
    print("\n🧠 Running inference (TTA + Weighted Soft Voting + Calibration)...")

    for img_name in tqdm(test_images):
        try:
            img_path = os.path.join(InferenceConfig.test_dir, img_name)
            image    = Image.open(img_path).convert("RGB")

            # Ensemble predict → dapat probs
            _, probs = ensemble_predict_weighted(
                models, image, InferenceConfig.device
            )

            # Apply temperature + threshold
            pred_idx  = predict_calibrated(probs, temperature, thresholds)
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