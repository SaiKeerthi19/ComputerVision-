"""The camera-settings coach.

1. Measure the photo (classic CV, on the 640 px version): blur, brightness, clipped pixels, noise, tilt.
2. Compare with the settings saved in the photo (EXIF).
3. Apply photographer rules -> a tip that names the setting to change.

If the photographer marks an effect as "on purpose" (e.g. high_key, silky_water), the coach gives a
creative tip for that style instead of a fix.
"""
import cv2
import numpy as np

from . import classic_features as cf
from .exif_reader import shutter_text

# ---------- measurements ----------

def noise_sigma(gray):
    """Fast noise estimate (Immerkær, 1996): a small filter that cancels smooth image content and
    keeps pixel-to-pixel grain. Higher = grainier. Returned on the 0–255 brightness scale."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    h, w = gray.shape
    response = cv2.filter2D(gray.astype(np.float64), -1, kernel)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(response).sum() / (6 * (w - 2) * (h - 2)))


def measure(img_bgr):
    """All numbers the coach looks at, for one (already shrunk) photo."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bright, hi, lo = cf.exposure(gray)
    return {
        "sharpness": cf.sharpness(gray),
        "brightness": bright,
        "clipped_highlights": hi,
        "clipped_shadows": lo,
        "noise": noise_sigma(gray),
        "horizon_tilt": cf.horizon_tilt(img_bgr)[0],
    }


# ---------- rules ----------

DEFAULTS = {
    "blur_ratio": 0.6,          # blurry if sharpness < 60% of the sharpest near-copy
    "blown_share": 0.05,        # > 5% pure-white pixels = blown highlights
    "bright_mean": 0.78,        # very bright overall
    "dark_mean": 0.25,          # very dark overall
    "low_iso": 400,
    "high_iso": 1600,
    "noise_level": None,        # set from the shoot (see notebook 04); None = rule off
    "tilt_deg": 2.0,
}

CREATIVE = {
    "high_key": "Bright, airy high-key look. To keep detail in the whitest areas, try +1.3 EV instead of +2.0.",
    "silky_water": "Silky water. For smoother flow try 1–4 s on a tripod; an ND filter helps in daylight.",
    "light_trails": "Nice light trails. For longer, smoother streaks try 2–4 s on a tripod.",
    "panning": "Panning shot. Try 1/30–1/60 s and follow the subject smoothly through the click.",
    "motion_blur": "Intentional motion. A tripod keeps the still parts sharp while the movement blurs.",
    "silhouette": "Silhouette. Expose for the bright background (−1 to −2 EV) and keep the outline clean.",
    "bokeh": "Soft background (bokeh). Keep the eyes sharp; f/1.8–f/2.8 and more distance to the background strengthen it.",
    "grain": "Grainy, filmic look. Black-and-white often makes grain look intentional.",
}


STANDARD_SPEEDS = [1/8000, 1/4000, 1/2000, 1/1000, 1/500, 1/250, 1/125, 1/60, 1/30, 1/15, 1/8, 1/4, 1/2, 1]


def next_safe_speed(limit_s):
    """The slowest standard camera speed that is at least as fast as the limit (e.g. 1/48 -> 1/60)."""
    return max(s for s in STANDARD_SPEEDS if s <= limit_s)


def handheld_limit(focal_35mm):
    """Rule of thumb: slowest safe hand-held shutter = 1 / (35mm-equivalent focal length)."""
    return 1.0 / max(focal_35mm or 50, 1)


def diagnose(settings, m, best_sharpness_in_group=None, rules=None):
    """settings: dict from exif_reader.read_exif. m: dict from measure().
    Returns a list of (problem, setting, tip) – possibly empty."""
    r = {**DEFAULTS, **(rules or {})}
    out = []
    t, f, iso = settings.get("shutter_s"), settings.get("f_number"), settings.get("iso")
    focal, mode, ev = settings.get("focal_35mm"), settings.get("mode"), settings.get("ev") or 0.0

    # 1. Blur – judged against the sharpest near-copy of the same scene
    if best_sharpness_in_group and m["sharpness"] < r["blur_ratio"] * best_sharpness_in_group:
        limit = handheld_limit(focal)
        if t and t > limit:
            safe = shutter_text(next_safe_speed(limit))
            out.append(("blur", "shutter",
                        f"Blurry: {shutter_text(t)} at {focal:.0f} mm is slower than the hand-held limit "
                        f"(1/{round(1 / limit)} s), so the camera or the people may have moved. "
                        f"Use {safe} or faster, raising ISO if needed."))
        elif t and f:    # shutter fast enough to stop shake, so the sharp area is probably in the wrong place
            out.append(("blur", "focus",
                        f"Blurry although {shutter_text(t)} is fast enough: focus was likely missed at f/{f:g}. "
                        "Put the focus point on the subject (or use Eye AF), or use f/5.6–f/8 for more depth."))
        else:
            out.append(("blur", "movement", "Blurry: the subject or camera probably moved. Use a faster shutter."))

    # 2. Too bright
    if m["clipped_highlights"] > r["blown_share"] or m["brightness"] > r["bright_mean"]:
        if ev > 0:
            out.append(("too bright", "exposure compensation",
                        f"Very bright with {m['clipped_highlights'] * 100:.0f}% pure-white pixels, and +{ev:g} EV was set. "
                        "If the bright look isn't intended, use 0 to +0.7 EV."))
        elif mode == "P/Auto":
            out.append(("too bright", "mode",
                        "Blown highlights in Auto/Program. Use Aperture priority with −1 EV."))
        else:
            out.append(("too bright", "exposure", "Blown highlights. Lower the exposure by about 1 EV."))

    # 3. Too dark
    if m["brightness"] < r["dark_mean"]:
        if ev < 0:      # the photographer turned exposure down: name that setting first
            out.append(("too dark", "exposure compensation",
                        f"Too dark with {ev:g} EV set. If the dark look isn't intended, use 0 EV."))
        elif iso and iso <= r["low_iso"]:
            out.append(("too dark", "ISO",
                        f"Too dark at ISO {iso}. Raise ISO, open the aperture, or add +0.7 EV."))

    # 4. Grain
    if r["noise_level"] is not None and m["noise"] > r["noise_level"] and iso and iso >= r["high_iso"]:
        out.append(("grain", "ISO",
                    f"Grainy at ISO {iso}. Add light, open up, or use a slower shutter so ISO can drop."))

    # 5. Tilt
    if m["horizon_tilt"] > r["tilt_deg"]:
        out.append(("tilted", "framing", f"Horizon tilted {m['horizon_tilt']:.1f}°. Turn on the level display."))
    return out


def tip_for(problems, on_purpose=None):
    """One line for the photographer. A marked effect gets a creative tip instead of a fix."""
    if on_purpose and on_purpose in CREATIVE:
        return f"On purpose ({on_purpose.replace('_', ' ')}): {CREATIVE[on_purpose]}"
    if not problems:
        return "Settings look fine."
    return " ".join(p[2] for p in problems)
