"""ShutterSense – shared code used by the notebooks."""
import os

# macOS fix: OpenCV and PyTorch both run thread pools (OpenMP). Used together in one Jupyter
# kernel they can crash it with a "Segmentation fault". Keeping OpenCV single-threaded and
# PyTorch on one OpenMP thread avoids that. (Tested: crashes without this, works with it.)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import cv2
    cv2.setNumThreads(0)
except ImportError:
    pass

from .config import PROJECT_ROOT, load_config

__all__ = ["PROJECT_ROOT", "load_config"]
