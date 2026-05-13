# data/prepare_dataset.py
"""
Convert dataset (images or video frames) into numpy sequences of landmarks and labels.
Adds augmentation (flip, rotate, brightness) for small datasets.
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import random

# 🔹 Fix for imports so Python can find utils/
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.mediapipe_extractor import HandLandmarkExtractor


def augment_image(img):
    """Apply random augmentation to image."""
    aug_img = img.copy()

    # Random horizontal flip
    if random.random() > 0.5:
        aug_img = cv2.flip(aug_img, 1)

    # Random rotation
    angle = random.choice([-15, -10, -5, 5, 10, 15])
    h, w = aug_img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    aug_img = cv2.warpAffine(aug_img, M, (w, h))

    # Random brightness
    if random.random() > 0.5:
        factor = 0.5 + random.random()  # between 0.5 and 1.5
        aug_img = np.clip(aug_img * factor, 0, 255).astype(np.uint8)

    return aug_img


def prepare_dataset(root_dir="datasets_asl_common", seq_len=3, out_prefix="_asl"):
    extractor = HandLandmarkExtractor()
    X, y = [], []

    # collect class names
    class_names = sorted(os.listdir(root_dir))
    class2idx = {c: i for i, c in enumerate(class_names)}

    # save class map
    with open(f"class_map{out_prefix}.txt", "w") as f:
        for name in class_names:
            f.write(name + "\n")

    # process each class folder
    for cls in tqdm(class_names, desc="Processing classes"):
        folder = os.path.join(root_dir, cls)
        if not os.path.isdir(folder):
            continue

        files = []
        for root, _, filenames in os.walk(folder):
            for f in filenames:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    files.append(os.path.join(root, f))
        files = sorted(files)

        # 🔹 For small datasets, generate more data with augmentation
        if len(files) < 30:  # threshold
            extra_files = []
            for f in files:
                img = cv2.imread(f)
                if img is None:
                    continue
                for _ in range(3):  # make 3 augmented copies
                    aug = augment_image(img)
                    tmp_path = f + f"_aug{random.randint(0,9999)}.jpg"
                    cv2.imwrite(tmp_path, aug)
                    extra_files.append(tmp_path)
            files.extend(extra_files)

        # split into chunks of seq_len
        for i in range(0, len(files), seq_len):
            chunk = files[i:i + seq_len]
            if len(chunk) < seq_len:
                continue

            seq = []
            for f in chunk:
                img = cv2.imread(f)
                if img is None:
                    continue
                vec, _ = extractor.extract(img)
                seq.append(vec)

            if len(seq) == seq_len:
                X.append(seq)
                y.append(class2idx[cls])

    X, y = np.array(X), np.array(y)
    np.save(f"sequences{out_prefix}.npy", X)
    np.save(f"labels{out_prefix}.npy", y)
    print(f"✅ Saved sequences{out_prefix}.npy and labels{out_prefix}.npy", X.shape, y.shape)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="datasets_asl_common")
    parser.add_argument("--seq_len", type=int, default=3)
    parser.add_argument("--out_prefix", default="_asl")
    args = parser.parse_args()

    prepare_dataset(args.root_dir, args.seq_len, args.out_prefix)
