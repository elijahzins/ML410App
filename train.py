"""Train the chore classifier: CLIP ViT-B/32 image embeddings + class-weighted logistic regression.

This follows run 1 of the original Colab notebook by Elias Abueita (C=10, balanced class weights,
seed 42, 5-fold stratified cross-validation scored with macro-F1).

Usage:
    python train.py --train-csv train.csv
The CSV needs the columns: id, image_file, image_url, label.
"""
import argparse
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from embed import CLIP_MODEL, EXIF_TRANSPOSE, ClipEmbedder

SEED = 42
REQUIRED_COLUMNS = ["id", "image_file", "image_url", "label"]


def make_model():
    return LogisticRegression(C=10.0, class_weight="balanced", max_iter=2000, random_state=SEED)


def download_images(df, image_dir):
    """Download each image once, like the original notebook (converted to RGB and re-saved)."""
    image_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for _, row in df.iterrows():
        path = image_dir / row["image_file"]
        if not path.exists():
            response = requests.get(row["image_url"], timeout=30)
            response.raise_for_status()
            Image.open(io.BytesIO(response.content)).convert("RGB").save(path)
        paths.append(path)
    return paths


def cross_validate(X, y):
    """Mean and standard deviation of macro-F1 over 5 stratified folds."""
    labels = sorted(set(y))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for train_idx, val_idx in folds.split(X, y):
        model = make_model().fit(X[train_idx], y[train_idx])
        predictions = model.predict(X[val_idx])
        scores.append(f1_score(y[val_idx], predictions, labels=labels, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def fit_bundle(X, y):
    """Fit on all training data and package the model with its metadata."""
    cv_mean, cv_std = cross_validate(X, y)
    classifier = make_model().fit(X, y)
    return {
        "classifier": classifier,
        "clip_model": CLIP_MODEL,
        "sklearn_version": sklearn.__version__,
        "exif_transpose": EXIF_TRANSPOSE,
        "n_train": int(len(y)),
        "cv_macro_f1": cv_mean,
        "cv_macro_f1_std": cv_std,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-csv", default="train.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--out", default="model.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.train_csv)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{args.train_csv} is missing columns: {missing}. Found: {list(df.columns)}")

    print(f"Downloading {len(df)} training images...")
    paths = download_images(df, Path(args.image_dir))
    images = [Image.open(p).convert("RGB") for p in paths]

    print("Loading CLIP and embedding images (the first run downloads about 600 MB)...")
    X = ClipEmbedder()(images)
    y = df["label"].to_numpy()

    bundle = fit_bundle(X, y)
    joblib.dump(bundle, args.out)
    print(f"\n5-fold cross-validated macro-F1: {bundle['cv_macro_f1']:.4f} (std {bundle['cv_macro_f1_std']:.4f})")
    print("The original notebook reported 0.7277 for this setup; a value close to that means the "
          "pipeline matches.")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
