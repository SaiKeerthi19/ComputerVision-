"""AVA data: download a sample, make the train / val / test split, load photos.

Why we don't download everything: the Hugging Face copy of AVA is about 34 GB.
It is stored in many "shard" files (chunks). We download a few random shards,
which is enough to pick 5,000 photos.

Why we make our own split: the Hugging Face copy's own "train" and "test" parts
overlap, so its test set is not truly unseen. We only use its "train" part and
split it ourselves.
"""
import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

try:
    from tqdm.auto import tqdm
except ImportError:  # progress bars are optional
    def tqdm(x, **kwargs):
        return x

SCORE_COLS = [f"votes_{i}" for i in range(1, 11)]  # how many people gave score 1, 2, ... 10


# ---------- paths ----------

def ava_dir(cfg):
    return cfg["paths"]["data_dir"] / "ava"


def image_path(cfg, image_id):
    return ava_dir(cfg) / "images" / f"{image_id}.jpg"


# ---------- download ----------

def list_train_shards(repo_id):
    """Names of the parquet chunk files that make up the 'train' part."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    return sorted(f for f in files if f.startswith("data/train-") and f.endswith(".parquet"))


def download_shard(repo_id, filename, cache_dir):
    """Download one chunk file (skipped if it is already in the cache). Returns its local path."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id, filename, repo_type="dataset", cache_dir=str(cache_dir))


def read_shard(local_path):
    """Read one chunk file into a table (one row per photo, image bytes included)."""
    return pd.read_parquet(local_path)


def _image_bytes(cell):
    """The 'image' column holds {'bytes': ..., 'path': ...}; return the bytes."""
    if isinstance(cell, dict):
        return cell.get("bytes")
    return cell


def _save_image(raw_bytes, out_path):
    """Check the photo opens, then save it as JPEG. Returns (width, height) or None if broken."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
    except Exception:
        return None
    if img.format == "JPEG" and img.mode in ("RGB", "L"):
        out_path.write_bytes(raw_bytes)          # already a JPEG: copy as-is
    else:
        img.convert("RGB").save(out_path, quality=95)
    return img.size


def download_ava_sample(cfg, delete_shards=True):
    """Download a random sample of AVA photos and their votes.

    Saves photos to data/ava/images/ and one row per photo to data/ava/metadata.csv.
    Running it again does nothing if metadata.csv already exists.
    """
    ava = cfg["ava"]
    seed = cfg["seed"]
    out_dir = ava_dir(cfg)
    img_dir = out_dir / "images"
    meta_path = out_dir / "metadata.csv"
    cache_dir = out_dir / "hf_cache"

    if meta_path.exists():
        print(f"Already downloaded – loading {meta_path}")
        return pd.read_csv(meta_path, dtype={"image_id": str})

    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. pick random chunks until we have ~1.5x the photos we need (spare for broken files)
    shards = list_train_shards(ava["hf_dataset"])
    print(f"The dataset has {len(shards)} chunk files; downloading random ones until we have enough photos")
    need = int(ava["sample_size"] * 1.5)
    frames, have = [], 0
    for idx in rng.permutation(len(shards)):
        name = shards[idx]
        print(f"  downloading {name} ...")
        df = read_shard(download_shard(ava["hf_dataset"], name, cache_dir))
        df = df[df["total_votes"] >= ava["min_votes"]]
        frames.append(df)
        have += len(df)
        print(f"  -> {have} photos so far")
        if have >= need:
            break

    pool = pd.concat(frames, ignore_index=True).drop_duplicates("image_id")
    pool = pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle

    # 2. save photos one by one until we have sample_size good ones
    rows = []
    for _, r in tqdm(pool.iterrows(), total=ava["sample_size"], desc="Saving photos"):
        image_id = str(r["image_id"])
        size = _save_image(_image_bytes(r["image"]), img_dir / f"{image_id}.jpg")
        if size is None:
            continue  # broken photo, skip it
        counts = list(r["rating_counts"])
        if len(counts) != 10:
            continue
        row = {"image_id": image_id, "mean_score": float(r["mean_score"]),
               "total_votes": int(r["total_votes"]), "width": size[0], "height": size[1]}
        row.update(dict(zip(SCORE_COLS, map(int, counts))))
        rows.append(row)
        if len(rows) == ava["sample_size"]:
            break

    meta = pd.DataFrame(rows)
    meta.to_csv(meta_path, index=False)
    print(f"Saved {len(meta)} photos to {img_dir}")

    if delete_shards:
        shutil.rmtree(cache_dir, ignore_errors=True)  # the big chunk files are no longer needed
    return meta


# ---------- split ----------

def make_split(meta, cfg):
    """Split into train / val / test, keeping the same mix of low / mid / high scores in each.

    Saves data/split.csv. If it already exists, it is loaded instead, so the split never changes.
    """
    split_path = cfg["paths"]["data_dir"] / "split.csv"
    if split_path.exists():
        print(f"Split already made – loading {split_path}")
        split = pd.read_csv(split_path, dtype={"image_id": str})
        return meta.merge(split, on="image_id")

    sizes = cfg["ava"]["split"]
    seed = cfg["seed"]
    score_bin = pd.qcut(meta["mean_score"], q=5, labels=False)  # 5 score groups for balance

    rest, test = train_test_split(meta, test_size=sizes["test"], stratify=score_bin, random_state=seed)
    train, val = train_test_split(rest, test_size=sizes["val"], stratify=score_bin.loc[rest.index],
                                  random_state=seed)

    split = pd.concat([
        pd.DataFrame({"image_id": train["image_id"], "split": "train"}),
        pd.DataFrame({"image_id": val["image_id"], "split": "val"}),
        pd.DataFrame({"image_id": test["image_id"], "split": "test"}),
    ])
    split.to_csv(split_path, index=False)
    print(f"Saved split to {split_path}")
    return meta.merge(split, on="image_id")


# ---------- helpers used by later notebooks ----------

def load_ava(cfg):
    """Metadata + split column, after notebook 01 has run."""
    meta = pd.read_csv(ava_dir(cfg) / "metadata.csv", dtype={"image_id": str})
    split = pd.read_csv(cfg["paths"]["data_dir"] / "split.csv", dtype={"image_id": str})
    return meta.merge(split, on="image_id")


def vote_shares(df):
    """Votes for scores 1–10 turned into shares that add up to 1 (one row per photo)."""
    counts = df[SCORE_COLS].to_numpy(dtype=np.float32)
    return counts / counts.sum(axis=1, keepdims=True)


def load_image(cfg, image_id):
    return Image.open(image_path(cfg, image_id)).convert("RGB")
