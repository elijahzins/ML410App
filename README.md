# Chore Completion Classifier: demo app

Upload a photo of someone washing dishes or taking out the trash. The app predicts the chore
(**Washing Dishes** or **Taking Out Trash**) and whether it looks **Complete** or **Incomplete**, and shows a
confidence for each of the four labels. The full user guide (introduction, limitations, documentation) is a
separate document; this README explains how to run and deploy the app.

## How it works

1. The photo is turned into a 512-number description by CLIP ViT-B/32 (a frozen pretrained image model).
2. A class-weighted logistic regression (C = 10) trained on 66 labelled photos turns that description into
   probabilities for the four labels.
3. The app shows the most likely label and the probability of every label.

The approach comes from **Elias Abueita**'s submission to the Chore Completion Classifier competition
(Colab notebook: https://colab.research.google.com/drive/16vmumNZpz201R08qE9jLOMstEFyR1dvD).
This repository repackages it as an app.

## Run it yourself

You need `train.csv` from the competition (columns `id, image_file, image_url, label`).

```
pip install -r requirements.txt
python train.py --train-csv train.csv      # makes model.joblib (first run downloads ~600 MB for CLIP)
python app.py                              # open http://localhost:7860
```

`train.py` prints the 5-fold cross-validated macro-F1. The original notebook reported 0.7277 for this setup,
so a number close to that means the pipeline matches.

To load the model from Hugging Face instead of a local file, upload `model.joblib` to a model repo
(`huggingface-cli upload <your-username>/chore-completion-classifier model.joblib`, or `hf upload` in newer
versions) and start the app with `MODEL_REPO=<your-username>/chore-completion-classifier python app.py`.

## Example photos

The app shows the photos in `examples/`. To fill it with confident correct predictions and confident mistakes
from the test set:

```
python make_examples.py --test-csv test.csv --solution solution.csv
```

## Use it from code (API)

Every Gradio app has an API. See "Use via API" at the bottom of the running app for the exact response format.

```python
from gradio_client import Client, handle_file

client = Client("http://localhost:7860")          # or your public app link
result = client.predict(handle_file("photo.jpg"), api_name="/predict")
print(result)
```

## What happens with bad input

An empty upload, a file that is not an image, or an image under 32 pixels gets a short error message
instead of a crash. Photos larger than 2048 pixels are shrunk before processing.

## Speed and memory

```
python benchmark.py path/to/photo.jpg
```

prints the median time per prediction and peak memory. Run it on the machine you deploy on.

## Deploy on Google Cloud Run

```
gcloud run deploy chore-classifier --source . --region us-central1 --allow-unauthenticated \
  --memory 4Gi --min-instances 0 --max-instances 2 --set-env-vars MODEL_REPO=<your-username>/chore-completion-classifier
```

Use the memory figure from `benchmark.py` (plus some headroom) instead of 4Gi if it is lower. Keep the
maximum number of instances small so a mistake cannot run up a bill.

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio interface |
| `classifier.py` | Input checks, prediction and result text (no torch or gradio needed) |
| `embed.py` | CLIP image embeddings |
| `train.py` | Trains and saves the model |
| `make_examples.py` | Picks example photos from the test set |
| `benchmark.py` | Measures speed and memory |
| `tests/test_logic.py` | Checks for the parts that do not need CLIP: `python tests/test_logic.py` |
| `Dockerfile` | For Cloud Run |

## Known behaviours

- Photos are not rotated using their EXIF orientation, matching the original notebook (`EXIF_TRANSPOSE` in
  `embed.py`). A photo that appears sideways in your viewer may be read sideways.
- The model was trained on 66 photos, so it is much less reliable than its confidence scores may suggest.
