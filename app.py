"""Gradio app: upload a photo of a chore, get the chore type, completion status and a confidence score."""
import os
from pathlib import Path

import gradio as gr

from classifier import InputError, load_bundle, run_prediction
from embed import ClipEmbedder

# Where the trained model lives. Set MODEL_REPO to a Hugging Face repo id (for example
# "your-username/chore-completion-classifier") to download it from there; otherwise a local
# model.joblib (made by train.py) is used.
MODEL_REPO = os.environ.get("MODEL_REPO", "")
MODEL_FILE = os.environ.get("MODEL_FILE", "model.joblib")
EXAMPLE_DIR = Path(__file__).parent / "examples"


def find_model():
    if MODEL_REPO:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    local = Path(__file__).parent / MODEL_FILE
    if not local.exists():
        raise FileNotFoundError(
            f"No model found. Either run 'python train.py' to create {MODEL_FILE}, "
            "or set the MODEL_REPO environment variable to your Hugging Face model repo.")
    return str(local)


bundle = load_bundle(find_model())
embedder = ClipEmbedder(bundle["clip_model"])


def predict(image):
    try:
        return run_prediction(image, embedder, bundle)
    except InputError as error:
        raise gr.Error(str(error))
    except Exception:
        raise gr.Error("Something went wrong while reading that image. "
                       "Please try a different JPG or PNG photo.")


example_files = sorted(p for p in EXAMPLE_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
if len(example_files) < 3:
    print(f"Warning: only {len(example_files)} example images found in {EXAMPLE_DIR}. "
          "Run make_examples.py to add at least 3.")

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Photo of a chore"),
    outputs=[
        gr.Label(num_top_classes=4, label="Prediction (confidence for each label)"),
        gr.Markdown(label="Summary"),
    ],
    title="Chore Completion Classifier",
    description=(
        "Upload a photo of someone **washing dishes** or **taking out the trash**. The app tells you which "
        "chore it is and whether it looks **complete** or **incomplete**. The confidence is the model's "
        "probability for each label (it is not guaranteed to be calibrated). The model learned from only "
        "66 photos, so it can be wrong, especially about whether a chore is complete."
    ),
    examples=[[str(p)] for p in example_files] or None,
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
