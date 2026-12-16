"""Ablation backbone: ImageNet ResNet-50 instead of CLIP.

Each photo -> 2048 numbers (the layer just before ResNet's ImageNet classifier).
Like the CLIP numbers, each row is scaled to length 1, so both backbones are treated the same.
"""
from . import PROJECT_ROOT  # noqa: F401  (applies the macOS thread fix before torch loads)

import numpy as np
import torch
from PIL import Image

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x

torch.set_num_threads(1)              # see shutter_sense/__init__.py


@torch.no_grad()
def compute_resnet_features(paths, ids, cache_path, batch_size=16):
    """ResNet-50 features for many photos, saved to a .npz so it only runs once.
    The first run downloads the ImageNet weights (~100 MB)."""
    if cache_path.exists():
        print(f"Already computed – loading {cache_path}")
        saved = np.load(cache_path, allow_pickle=False)
        return saved["ids"].astype(str), saved["features"]

    import torchvision
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    model = torchvision.models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()             # drop the 1000-class layer, keep 2048 numbers
    model.eval()
    prep = weights.transforms()                # resize 232, center crop 224, normalize

    paths, ids = list(paths), [str(i) for i in ids]
    feats = []
    for start in tqdm(range(0, len(paths), batch_size), desc="ResNet-50 features"):
        batch = torch.stack([prep(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]])
        feats.append(torch.nn.functional.normalize(model(batch), dim=-1).numpy())
    feats = np.concatenate(feats).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ids=np.array(ids), features=feats)
    return np.array(ids), feats
