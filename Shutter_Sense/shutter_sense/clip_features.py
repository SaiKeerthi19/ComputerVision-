"""CLIP: turn each photo (and each sentence) into 512 numbers.

The image features are computed once and saved, then reused by notebooks 02, 03 and 04.
CLIP is never trained or changed ("frozen").
"""
import os

# macOS: OpenCV and PyTorch can each load their own copy of the OpenMP library, which can
# crash the Jupyter kernel. This setting lets them share safely. Must be set before importing torch.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from PIL import Image

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x


def pick_device():
    """CPU by default: slower than the Mac GPU ('mps') but much more reliable in Jupyter.
    To try the Mac GPU, set SHUTTER_SENSE_DEVICE=mps before starting Jupyter."""
    wanted = os.environ.get("SHUTTER_SENSE_DEVICE", "cpu")
    if wanted == "mps" and torch.backends.mps.is_available():
        return "mps"
    if wanted == "cuda" and torch.cuda.is_available():
        return "cuda"
    torch.set_num_threads(1)          # see shutter_sense/__init__.py: avoids crashes with OpenCV
    return "cpu"


class Clip:
    """Small wrapper around Hugging Face CLIP (openai/clip-vit-base-patch32)."""

    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel
        self.device = device or pick_device()
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"CLIP loaded on {self.device}")

    @torch.no_grad()
    def encode_images(self, images):
        """List of PIL images -> (N, 512) array, each row scaled to length 1."""
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        pooled = self.model.vision_model(pixel_values=pixels).pooler_output
        emb = self.model.visual_projection(pooled)
        return torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()

    @torch.no_grad()
    def encode_texts(self, texts):
        """List of sentences -> (N, 512) array, each row scaled to length 1."""
        tok = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        pooled = self.model.text_model(input_ids=tok["input_ids"],
                                       attention_mask=tok["attention_mask"]).pooler_output
        emb = self.model.text_projection(pooled)
        return torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()

    @property
    def logit_scale(self):
        return float(self.model.logit_scale.detach().exp())


def compute_image_features(clip, paths, ids, cache_path, batch_size=16):
    """CLIP features for many photos, saved to a .npz file so it only runs once.
    Returns (ids, features) with features of shape (N, 512)."""
    if cache_path.exists():
        print(f"Already computed – loading {cache_path}")
        saved = np.load(cache_path, allow_pickle=False)
        return saved["ids"].astype(str), saved["features"]

    feats = []
    paths, ids = list(paths), [str(i) for i in ids]
    for start in tqdm(range(0, len(paths), batch_size), desc="CLIP features"):
        batch = [Image.open(p).convert("RGB") for p in paths[start:start + batch_size]]
        feats.append(clip.encode_images(batch))
    feats = np.concatenate(feats).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ids=np.array(ids), features=feats)
    return np.array(ids), feats


def prompt_scores(clip, image_feats, good_prompt, bad_prompt):
    """No-training baseline: how much closer is each photo to the 'good' sentence than the 'bad' one?
    Returns a number 0–1 per photo (chance that CLIP picks the 'good' sentence)."""
    text = clip.encode_texts([good_prompt, bad_prompt])
    logits = clip.logit_scale * image_feats @ text.T          # similarity to each sentence
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs[:, 0]
