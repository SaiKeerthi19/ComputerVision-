"""Read the camera settings saved inside a photo (EXIF).

Works on JPEGs from the camera and on JPEGs exported from Apple Photos (they keep EXIF).
"""
from datetime import datetime
from fractions import Fraction

import pandas as pd
from PIL import ExifTags, Image

_TAG = {v: k for k, v in ExifTags.TAGS.items()}

# EXIF "ExposureProgram" codes -> short name
MODES = {0: "unknown", 1: "M", 2: "P/Auto", 3: "A", 4: "S",
         5: "P/Auto", 6: "P/Auto", 7: "P/Auto", 8: "P/Auto"}


def _num(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        try:
            return float(Fraction(str(v)))
        except (ValueError, ZeroDivisionError):
            return None


def shutter_text(seconds):
    """0.0667 -> '1/15 s', 2.0 -> '2 s'."""
    if seconds is None:
        return "?"
    if seconds >= 0.5:
        return f"{seconds:g} s"
    return f"1/{round(1 / seconds)} s"


def read_exif(path):
    """One photo -> dict of the settings ShutterSense uses (None when missing)."""
    img = Image.open(path)
    exif = img.getexif()
    tags = {ExifTags.TAGS.get(k, k): v for k, v in {**dict(exif), **dict(exif.get_ifd(0x8769))}.items()}
    focal = _num(tags.get("FocalLength"))
    focal35 = _num(tags.get("FocalLengthIn35mmFilm")) or focal       # full-frame: the same
    taken = tags.get("DateTimeOriginal") or tags.get("DateTime")
    try:
        taken = datetime.strptime(str(taken), "%Y:%m:%d %H:%M:%S")
    except (TypeError, ValueError):
        taken = None
    iso = tags.get("ISOSpeedRatings") or tags.get("PhotographicSensitivity")
    if isinstance(iso, (tuple, list)):
        iso = iso[0]
    return {
        "camera": f"{tags.get('Make', '')} {tags.get('Model', '')}".strip() or None,
        "lens": tags.get("LensModel"),
        "taken": taken,
        "shutter_s": _num(tags.get("ExposureTime")),
        "f_number": _num(tags.get("FNumber")),
        "iso": int(iso) if iso else None,
        "focal_mm": focal,
        "focal_35mm": focal35,
        "mode": MODES.get(int(tags["ExposureProgram"]), "unknown") if "ExposureProgram" in tags else "unknown",
        "ev": _num(tags.get("ExposureBiasValue")),
        "width": img.width,
        "height": img.height,
    }


def read_folder(paths):
    """Many photos -> one table (one row per photo), sorted by the time they were taken."""
    rows = [{"filename": p.name, "path": str(p), **read_exif(p)} for p in paths]
    df = pd.DataFrame(rows)
    df["shutter"] = df["shutter_s"].map(shutter_text)
    return df.sort_values(["taken", "filename"]).reset_index(drop=True)
