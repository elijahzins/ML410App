"""Checks for the parts of the app that do not need CLIP or Gradio. Run: python tests/test_logic.py"""
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifier import InputError, check_image, load_bundle, predict_probs, run_prediction, summarize
from make_examples import choose_examples
from train import fit_bundle

LABELS = ["Taking Out Trash|Complete", "Taking Out Trash|Incomplete",
          "Washing Dishes|Complete", "Washing Dishes|Incomplete"]


def synthetic_data(n_per_class=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, 512))
    X, y = [], []
    for k, label in enumerate(LABELS):
        for _ in range(n_per_class):
            v = centers[k] + rng.normal(scale=1.5, size=512)
            X.append(v / np.linalg.norm(v)); y.append(label)
    return np.array(X), np.array(y)


def fake_embedder(images):
    rng = np.random.default_rng(1)
    v = rng.normal(size=(len(images), 512))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_training_and_prediction():
    X, y = synthetic_data()
    bundle = fit_bundle(X, y)
    clf = bundle["classifier"]
    assert clf.C == 10.0 and clf.class_weight == "balanced"
    assert 0.0 <= bundle["cv_macro_f1"] <= 1.0 and bundle["n_train"] == len(y)
    probs = predict_probs(bundle, X[0])
    assert set(probs) == set(LABELS) and abs(sum(probs.values()) - 1) < 1e-9
    return bundle


def test_save_and_load(bundle):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.joblib"
        joblib.dump(bundle, path)
        again = load_bundle(path)
        X, _ = synthetic_data()
        assert predict_probs(again, X[3]) == predict_probs(bundle, X[3])
        joblib.dump({"not": "a model"}, Path(d) / "bad.joblib")
        try:
            load_bundle(Path(d) / "bad.joblib"); raise AssertionError("bad file accepted")
        except ValueError:
            pass


def test_bad_input():
    for bad, text in [(None, "No image"), ("hello", "could not be read"), (Image.new("RGB", (10, 500)), "too small")]:
        try:
            check_image(bad); raise AssertionError(f"accepted {bad!r}")
        except InputError as e:
            assert text in str(e), str(e)


def test_good_input_modes_and_sizes():
    assert check_image(Image.new("RGBA", (200, 100))).mode == "RGB"
    assert check_image(Image.new("L", (200, 100))).mode == "RGB"
    assert max(check_image(Image.new("RGB", (5000, 3000))).size) == 2048


def test_pipeline_and_summary(bundle):
    probs, text = run_prediction(Image.new("RGB", (300, 300), "white"), fake_embedder, bundle)
    assert abs(sum(probs.values()) - 1) < 1e-9
    assert "Chore:" in text and "Status:" in text and "Confidence:" in text and "Prediction time" in text
    low = summarize({"A|x": 0.3, "B|y": 0.3, "C|z": 0.2, "D|w": 0.2}, 5)
    assert "Low confidence" in low
    high = summarize({"A|x": 0.9, "B|y": 0.1}, 5)
    assert "Low confidence" not in high


def test_choose_examples():
    rows = [dict(id=1, true="a", predicted="a", confidence=0.6), dict(id=2, true="a", predicted="a", confidence=0.9),
            dict(id=3, true="a", predicted="b", confidence=0.8), dict(id=4, true="a", predicted="b", confidence=0.5)]
    correct, wrong = choose_examples(rows, 1, 1)
    assert [r["id"] for r in correct] == [2] and [r["id"] for r in wrong] == [3]


if __name__ == "__main__":
    b = test_training_and_prediction(); print("training/prediction ok")
    test_save_and_load(b); print("save/load ok")
    test_bad_input(); print("bad input ok")
    test_good_input_modes_and_sizes(); print("image modes/sizes ok")
    test_pipeline_and_summary(b); print("pipeline/summary ok")
    test_choose_examples(); print("example selection ok")
    print("All checks passed")
