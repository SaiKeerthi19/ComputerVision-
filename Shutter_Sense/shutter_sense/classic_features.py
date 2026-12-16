"""The 8 classic checks a photography teacher would make.

Every photo is first shrunk so its long side is 640 px (config: classic.long_side_px).
AVA photos are about 640 px, and the Sony photos are about 9,500 px, so this puts
both on the same scale. Shrinking only, never enlarging (enlarging would add blur).
"""
import cv2
import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x

FEATURES = [
    "sharpness",           # 1. in focus?
    "brightness",          # 2. exposure: too dark / too bright?
    "clipped_highlights",  #    exposure: % pure white pixels
    "clipped_shadows",     #    exposure: % pure black pixels
    "contrast",            # 3. flat or punchy?
    "colorfulness",        # 4. lively colors?
    "saturation",          # 5. rich colors?
    "thirds_distance",     # 6. subject far from a thirds point? (small = good)
    "horizon_tilt",        # 7. horizon tilted? (degrees)
    "clutter",             # 8. busy background? (% edge pixels)
]


# ---------- helpers ----------

def resize_long_side(img_bgr, long_side=640):
    """Shrink so the long side is `long_side` px. Never enlarges."""
    h, w = img_bgr.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return img_bgr
    return cv2.resize(img_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def read_image(path, long_side=640):
    """Read a photo from disk (handles folders with spaces) and shrink it."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read {path}")
    return resize_long_side(img, long_side)


def auto_canny(gray):
    """Canny edges with thresholds picked from the photo's own brightness."""
    med = float(np.median(gray))
    low, high = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    return cv2.Canny(gray, low, max(high, low + 1))


# ---------- the checks ----------

def sharpness(gray):
    """Laplacian filter, then how spread out its values are.
    Sharp photo -> strong edges -> big spread. Blurry -> small spread."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def exposure(gray):
    """Average brightness (0–1) and the share of pixels stuck at pure white / pure black."""
    return (float(gray.mean() / 255),
            float((gray >= 250).mean()),
            float((gray <= 5).mean()))


def contrast(gray):
    """How spread out the brightness values are (0–1)."""
    return float(gray.std() / 255)


def colorfulness(img_bgr):
    """Hasler & Süsstrunk (2003) colorfulness: grey photo = 0, vivid photo = high."""
    b, g, r = [c.astype(np.float64) for c in cv2.split(img_bgr)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def saturation(img_bgr):
    """Average S channel in HSV (0–1)."""
    return float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[..., 1].mean() / 255)


def saliency_map(gray):
    """Spectral-residual saliency (Hou & Zhang, 2007), done with the Fourier transform.
    Bright areas in the map = parts of the photo that stand out (likely the subject)."""
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float64)
    spectrum = np.fft.fft2(small)
    log_amp = np.log(np.abs(spectrum) + 1e-8)
    phase = np.angle(spectrum)
    residual = log_amp - cv2.blur(log_amp, (3, 3))           # what is "unusual" in the spectrum
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal, (9, 9), 2.5)
    sal = cv2.resize(sal, (gray.shape[1], gray.shape[0]))
    # The Fourier method makes false bright spots at the photo's borders; fade out the outer 8%
    h, w = sal.shape
    ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.08 * n), 0, 1)
    sal = sal * np.outer(ramp(h), ramp(w))
    return sal / (sal.max() + 1e-12)


def thirds_distance(gray, sal=None):
    """Center of the saliency map -> distance to the nearest rule-of-thirds point.
    0 = subject right on a thirds point; ~0.5 = far away. Also returns the center (x, y) in 0–1."""
    sal = saliency_map(gray) if sal is None else sal
    h, w = sal.shape
    weights = np.where(sal > np.percentile(sal, 90), sal, 0)  # only the most salient 10%
    if weights.sum() <= 0:                                     # flat photo: no clear subject
        weights = np.ones_like(sal)
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((weights * xs).sum() / weights.sum() / w)
    cy = float((weights * ys).sum() / weights.sum() / h)
    points = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3)]
    dist = min(np.hypot(cx - px, cy - py) for px, py in points)
    return float(dist), (cx, cy)


def horizon_edges(img_bgr):
    """Edges for horizon finding. Done on each color channel, because sky and ground can have
    the same gray brightness but different colors (e.g. blue sky over green hills)."""
    blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    return np.max([cv2.Canny(blurred[..., c], 30, 90) for c in range(3)], axis=0)


def horizon_tilt(img_bgr):
    """Find a real horizon and return its tilt in degrees (0 = level or no horizon), plus the line.

    Hough lines on color edges give many candidates; textured areas (rocks, bokeh, foliage) create
    fake ones. A candidate counts as a horizon only if:
      - it is nearly horizontal (within 15°) and not hugging the top/bottom border (photo frames),
      - it is made of real edge pixels along most of its length (support >= 60%),
      - the colors just above and just below it clearly differ (like sky vs. sea),
      - at least one side is calm (few edges), like sky or water.
    Among the ones that pass, the longest, highest-contrast line wins."""
    edges = horizon_edges(img_bgr)
    h, w = edges.shape
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    near_edge = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=int(0.25 * w), maxLineGap=10)
    best, best_score = None, 0.0
    if lines is None:
        return 0.0, None
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):   # works in OpenCV 4 and 5
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) > 15:
            continue
        if min(y1, y2) < 0.05 * h or max(y1, y2) > 0.95 * h:     # photo borders / frames
            continue
        n = max(int(np.hypot(x2 - x1, y2 - y1)), 2)
        xs = np.linspace(x1, x2, n).astype(int)
        ys = np.linspace(y1, y2, n).astype(int)
        support = (near_edge[ys, xs] > 0).mean()
        band = max(4, int(0.04 * h))
        above, below, edges_above, edges_below = [], [], [], []
        for x, y in zip(xs[::4], ys[::4]):
            a0, a1 = max(0, y - band - 2), max(0, y - 2)
            b0, b1 = min(h, y + 3), min(h, y + band + 3)
            if a1 > a0:
                above.append(lab[a0:a1, x]); edges_above.append(edges[a0:a1, x])
            if b1 > b0:
                below.append(lab[b0:b1, x]); edges_below.append(edges[b0:b1, x])
        if not above or not below:
            continue
        contrast = float(np.linalg.norm(np.concatenate(above).mean(0) - np.concatenate(below).mean(0)))
        calm = min((np.concatenate(edges_above) > 0).mean(), (np.concatenate(edges_below) > 0).mean())
        if support >= 0.6 and contrast >= 12 and calm <= 0.08 and n * contrast > best_score:
            best_score, best = n * contrast, (int(x1), int(y1), int(x2), int(y2), float(angle))
    if best is None:
        return 0.0, None
    return abs(best[4]), best[:4]


def clutter(edges):
    """Share of pixels that are edges. Clean background = low, busy = high."""
    return float((edges > 0).mean())


# ---------- all checks for one photo ----------

def all_features(img_bgr):
    """The 10 numbers for one (already shrunk) photo, as a dict."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = auto_canny(gray)
    bright, hi, lo = exposure(gray)
    return {
        "sharpness": sharpness(gray),
        "brightness": bright,
        "clipped_highlights": hi,
        "clipped_shadows": lo,
        "contrast": contrast(gray),
        "colorfulness": colorfulness(img_bgr),
        "saturation": saturation(img_bgr),
        "thirds_distance": thirds_distance(gray)[0],
        "horizon_tilt": horizon_tilt(img_bgr)[0],
        "clutter": clutter(edges),
    }


def compute_features(paths, ids, cache_path, long_side=640):
    """Run all checks on many photos; saved to a CSV so it only runs once."""
    if cache_path.exists():
        print(f"Already computed – loading {cache_path}")
        return pd.read_csv(cache_path, dtype={"image_id": str})
    rows = []
    for image_id, path in tqdm(list(zip(ids, paths)), desc="Classic checks"):
        feats = all_features(read_image(path, long_side))
        rows.append({"image_id": str(image_id), **feats})
    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def model_inputs(df):
    """Features as the regression sees them. Sharpness gets a log, because it ranges
    from ~1 to ~10,000 and a few very sharp photos would otherwise dominate."""
    X = df[FEATURES].copy()
    X["sharpness"] = np.log1p(X["sharpness"])
    return X.to_numpy(dtype=np.float64)
