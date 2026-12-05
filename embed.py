"""Turn photos into CLIP ViT-B/32 embeddings, the same way as the original Colab notebook (Elias Abueita)."""
import numpy as np
from PIL import Image, ImageOps

CLIP_MODEL = "openai/clip-vit-base-patch32"

# The original notebook does not rotate photos by their EXIF tag. Keep this False so the model
# behaves exactly like the one that was scored on the leaderboard. Set it to True (and retrain)
# if your users upload phone photos that appear sideways.
EXIF_TRANSPOSE = False


def prepare(image):
    """Return an RGB copy of a PIL image."""
    if EXIF_TRANSPOSE:
        image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


class ClipEmbedder:
    """Callable: list of PIL images -> array of shape (n, 512) with unit-length rows."""

    def __init__(self, model_name=CLIP_MODEL, device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def __call__(self, images, batch_size=16):
        torch = self.torch
        chunks = []
        for start in range(0, len(images), batch_size):
            batch = [prepare(im) for im in images[start:start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                features = self.model.get_image_features(**inputs)
                if not isinstance(features, torch.Tensor):   # newer transformers versions
                    features = features.pooler_output
                features = torch.nn.functional.normalize(features, dim=1)
            chunks.append(features.cpu().numpy())
        return np.concatenate(chunks, axis=0)
