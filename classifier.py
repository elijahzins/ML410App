"""Prediction logic. It does not import torch or gradio, so it can be tested on its own."""
import time
import warnings

import joblib
import numpy as np
from PIL import Image

LOW_CONFIDENCE = 0.5   # below this, the app tells the user to treat the answer with caution
MAX_SIDE = 2048        # larger photos are shrunk before processing to save memory
MIN_SIDE = 32          # smaller images are rejected


class InputError(ValueError):
    """The user gave input we cannot use. The message is safe to show to them."""


def check_image(image):
    """Validate an uploaded image and return an RGB PIL image of reasonable size."""
    if image is None:
        raise InputError("No image received. Upload or drag in a photo of a chore "
                         "(washing dishes or taking out the trash).")
    if not isinstance(image, Image.Image):
        raise InputError("That file could not be read as an image. Please use a JPG or PNG photo.")
    width, height = image.size
    if min(width, height) < MIN_SIDE:
        raise InputError(f"That image is too small ({width}x{height} pixels). "
                         f"Please use a photo at least {MIN_SIDE} pixels on each side.")
    image = image.convert("RGB")
    if max(width, height) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def load_bundle(path):
    """Load the saved model made by train.py."""
    bundle = joblib.load(path)
    for key in ("classifier", "clip_model"):
        if key not in bundle:
            raise ValueError(f"{path} is not a model file made by train.py (missing '{key}').")
    import sklearn
    if bundle.get("sklearn_version") not in (None, sklearn.__version__):
        warnings.warn(f"Model was trained with scikit-learn {bundle['sklearn_version']} but "
                      f"{sklearn.__version__} is installed. Results may differ; retrain if in doubt.")
    return bundle


def predict_probs(bundle, embedding):
    """Return {label: probability} for one embedding."""
    clf = bundle["classifier"]
    probs = clf.predict_proba(np.asarray(embedding, dtype=float).reshape(1, -1))[0]
    return {str(label): float(p) for label, p in zip(clf.classes_, probs)}


def summarize(probs, milliseconds):
    """Short readable result for the app."""
    top = max(probs, key=probs.get)
    parts = top.split("|")
    chore, status = (parts[0], parts[1]) if len(parts) == 2 else (top, "")
    lines = [f"**Chore:** {chore}"]
    if status:
        lines.append(f"**Status:** {status}")
    lines.append(f"**Confidence:** {probs[top]:.0%}")
    if probs[top] < LOW_CONFIDENCE:
        lines.append("**Low confidence:** the model is unsure, so treat this answer with caution.")
    lines.append(f"Prediction time: {milliseconds:.0f} ms")
    return "\n\n".join(lines)


def run_prediction(image, embedder, bundle):
    """Full pipeline for one uploaded image. Returns (probabilities, summary text)."""
    start = time.perf_counter()
    image = check_image(image)
    embedding = embedder([image])[0]
    probs = predict_probs(bundle, embedding)
    return probs, summarize(probs, (time.perf_counter() - start) * 1000)
