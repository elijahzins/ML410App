"""Pick example photos for the app from the test set: confident correct predictions and confident mistakes.

Usage:
    python make_examples.py --test-csv test.csv --solution solution.csv
The mistakes are useful for the live demo (Step 7 asks you to show one and explain it).
"""
import argparse
import io
import shutil
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from classifier import load_bundle, predict_probs


def choose_examples(rows, n_correct, n_wrong):
    """rows: dicts with keys id, true, predicted, confidence. Returns (correct, wrong), most confident first."""
    correct = sorted((r for r in rows if r["true"] == r["predicted"]), key=lambda r: -r["confidence"])
    wrong = sorted((r for r in rows if r["true"] != r["predicted"]), key=lambda r: -r["confidence"])
    return correct[:n_correct], wrong[:n_wrong]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-csv", default="test.csv")
    parser.add_argument("--solution", required=True, help="CSV with the true labels (columns id, label)")
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--image-dir", default="data/test_images")
    parser.add_argument("--out", default="examples")
    parser.add_argument("--n-correct", type=int, default=3)
    parser.add_argument("--n-wrong", type=int, default=2)
    args = parser.parse_args()

    from embed import ClipEmbedder
    from train import download_images

    test = pd.read_csv(args.test_csv)
    truth = pd.read_csv(args.solution).set_index("id")["label"]
    bundle = load_bundle(args.model)

    paths = download_images(test, Path(args.image_dir))
    images = [Image.open(p).convert("RGB") for p in paths]
    embeddings = ClipEmbedder(bundle["clip_model"])(images)

    rows = []
    for (_, item), path, emb in zip(test.iterrows(), paths, embeddings):
        probs = predict_probs(bundle, emb)
        predicted = max(probs, key=probs.get)
        rows.append({"id": int(item["id"]), "path": path, "true": truth[item["id"]],
                     "predicted": predicted, "confidence": probs[predicted]})

    accuracy = sum(r["true"] == r["predicted"] for r in rows) / len(rows)
    print(f"Accuracy on {len(rows)} test photos: {accuracy:.1%}")

    correct, wrong = choose_examples(rows, args.n_correct, args.n_wrong)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    log = []
    for kind, chosen in (("correct", correct), ("mistake", wrong)):
        for r in chosen:
            dest = out / f"{kind}_{r['id']}{Path(r['path']).suffix}"
            shutil.copy(r["path"], dest)
            log.append({"file": dest.name, "kind": kind, "id": r["id"], "true_label": r["true"],
                        "predicted": r["predicted"], "confidence": round(r["confidence"], 3)})
    pd.DataFrame(log).to_csv(out / "examples.csv", index=False)
    print(pd.DataFrame(log).to_string(index=False))


if __name__ == "__main__":
    main()
