import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

# =========================
# CONFIG
# =========================
class_names = [
    "realperson",
    "fake_printed",
    "fake_screen",
    "fake_mask",
    "fake_mannequin",
    "fake_unknown"
]
data_dir = "dataset/train"
MIN_SIZE = 50       # piksel minimum
MIN_IMAGES = 100    # warning kalau kelas < ini

# =========================
# SCAN DATASET
# =========================
def cek_dataset():
    print("=" * 50)
    print("  CEK DATASET")
    print("=" * 50)

    total_images   = 0
    class_counts   = {}
    corrupt_files  = []
    small_files    = []
    all_sizes      = defaultdict(list)
    filenames_all  = []
    duplicate_names = []

    for class_name in class_names:
        class_path = os.path.join(data_dir, class_name)

        # Cek folder ada atau tidak
        if not os.path.exists(class_path):
            print(f"  ❌ FOLDER TIDAK ADA: {class_path}")
            class_counts[class_name] = 0
            continue

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        class_counts[class_name] = len(images)
        total_images += len(images)

        print(f"\n  📁 {class_name} ({len(images)} gambar)")

        for img_name in tqdm(images, desc=f"     scan", leave=False):
            img_path = os.path.join(class_path, img_name)

            # Cek duplikat filename
            if img_name in filenames_all:
                duplicate_names.append((img_name, class_name))
            filenames_all.append(img_name)

            # Cek bisa dibuka + ukuran
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    all_sizes[class_name].append((w, h))

                    if w < MIN_SIZE or h < MIN_SIZE:
                        small_files.append((img_path, w, h))

            except Exception as e:
                corrupt_files.append((img_path, str(e)))

    # =========================
    # LAPORAN
    # =========================
    print("\n" + "=" * 50)
    print("  RINGKASAN")
    print("=" * 50)

    print(f"\n📊 JUMLAH GAMBAR PER KELAS:")
    max_count = max(class_counts.values()) if class_counts else 1
    for class_name in class_names:
        count = class_counts.get(class_name, 0)
        bar   = "█" * int(count / max_count * 30)
        flag  = " ⚠️  SEDIKIT" if count < MIN_IMAGES else ""
        print(f"  {class_name:20s}: {count:5d} {bar}{flag}")

    print(f"\n  Total keseluruhan: {total_images} gambar")

    # Rasio ketidakseimbangan
    counts = [v for v in class_counts.values() if v > 0]
    if counts:
        rasio = max(counts) / min(counts)
        flag  = " ⚠️  TIDAK SEIMBANG" if rasio > 3 else " ✅ OK"
        print(f"  Rasio max/min kelas: {rasio:.1f}x{flag}")

    # Ukuran gambar
    print(f"\n📐 UKURAN GAMBAR PER KELAS:")
    for class_name in class_names:
        sizes = all_sizes.get(class_name, [])
        if not sizes:
            continue
        widths  = [s[0] for s in sizes]
        heights = [s[1] for s in sizes]
        print(
            f"  {class_name:20s}: "
            f"W={min(widths)}-{max(widths)}px  "
            f"H={min(heights)}-{max(heights)}px"
        )

    # Gambar terlalu kecil
    print(f"\n🔍 GAMBAR TERLALU KECIL (< {MIN_SIZE}px):")
    if small_files:
        for path, w, h in small_files[:10]:
            print(f"  ⚠️  {path} → {w}x{h}")
        if len(small_files) > 10:
            print(f"  ... dan {len(small_files)-10} lainnya")
    else:
        print("  ✅ Tidak ada")

    # Gambar corrupt
    print(f"\n💀 GAMBAR CORRUPT / TIDAK BISA DIBUKA:")
    if corrupt_files:
        for path, err in corrupt_files[:10]:
            print(f"  ❌ {path} → {err}")
        if len(corrupt_files) > 10:
            print(f"  ... dan {len(corrupt_files)-10} lainnya")
    else:
        print("  ✅ Tidak ada")

    # Duplikat filename
    print(f"\n🔁 DUPLIKAT FILENAME:")
    if duplicate_names:
        for name, cls in duplicate_names[:10]:
            print(f"  ⚠️  {name} → ditemukan di {cls}")
    else:
        print("  ✅ Tidak ada")

    # Kesimpulan
    print("\n" + "=" * 50)
    print("  KESIMPULAN")
    print("=" * 50)
    issues = 0
    if corrupt_files:
        print(f"  ❌ {len(corrupt_files)} gambar corrupt → pertimbangkan untuk dihapus")
        issues += 1
    if small_files:
        print(f"  ⚠️  {len(small_files)} gambar terlalu kecil → kualitas resize buruk")
        issues += 1
    if duplicate_names:
        print(f"  ⚠️  {len(duplicate_names)} duplikat filename → cek manual")
        issues += 1
    if rasio > 3:
        print(f"  ⚠️  Data tidak seimbang (rasio {rasio:.1f}x) → class weights sudah dihandle")
        issues += 1
    if issues == 0:
        print("  ✅ Dataset siap untuk training!")
    print("=" * 50)


if __name__ == "__main__":
    cek_dataset()