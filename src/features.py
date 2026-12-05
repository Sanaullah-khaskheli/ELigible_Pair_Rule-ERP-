"""
DINOv2-base CLS-token feature extraction.

Two-path cache strategy
-----------------------
1. CACHE_WRITE  — working directory cache  (read + write)
2. CACHE_READ   — uploaded / pre-computed cache (read-only)
3. Nodecache    — per-sequence .npy files for KITTI sequences (read-only)
4. GPU extraction — fallback, requires a CUDA-capable GPU

Environment variables (override in your run script or Kaggle notebook):
  EPR_CACHE_WRITE   default: ./cache
  EPR_CACHE_READ    default: (empty — skipped)
  EPR_NODECACHE     default: (empty — skipped)
"""
import os
import glob
import numpy as np
from pathlib import Path

CACHE_WRITE = os.environ.get("EPR_CACHE_WRITE", "./cache")
CACHE_READ  = os.environ.get("EPR_CACHE_READ",  "")
NODECACHE   = os.environ.get("EPR_NODECACHE",   "")

os.makedirs(CACHE_WRITE, exist_ok=True)

# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _npz_path(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, f"{key}_dinov2_cls.npz")


def _load_npz(path: str) -> np.ndarray:
    data = np.load(path)
    feats = data["feats"].astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / (norms + 1e-8)


def _save_npz(path: str, feats: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, feats=feats)


def _load_npy(path: str) -> np.ndarray:
    """Load pre-normalised .npy nodecache features."""
    feats = np.load(path).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / (norms + 1e-8)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_kitti_features(seq: str) -> np.ndarray:
    """
    Load DINOv2-CLS features for a KITTI sequence (e.g. '00', '02').
    Looks in NODECACHE for  <seq>_DINOv2-CLS.npy, then falls back to
    the npz caches, then GPU extraction.
    """
    # Nodecache (.npy) path
    if NODECACHE:
        npy = os.path.join(NODECACHE, f"{seq}_DINOv2-CLS.npy")
        if os.path.exists(npy):
            print(f"  [NODECACHE] KITTI {seq}")
            return _load_npy(npy)

    return extract_dinov2([], cache_key=f"KITTI_{seq}")  # will hit npz or GPU


def extract_dinov2(frame_paths: list, cache_key: str,
                   batch_size: int = 64) -> np.ndarray:
    """
    Return L2-normalised DINOv2-base CLS features for the given frames.

    1. Check CACHE_WRITE  npz
    2. Check CACHE_READ   npz
    3. GPU extraction (requires torch + transformers)

    Parameters
    ----------
    frame_paths : list of str — image file paths (may be empty if cache hit)
    cache_key   : str         — unique key for caching
    batch_size  : int         — images per GPU batch
    """
    # 1 / 2  — try caches
    for cache_dir in [CACHE_WRITE, CACHE_READ]:
        if not cache_dir:
            continue
        p = _npz_path(cache_dir, cache_key)
        if os.path.exists(p):
            print(f"  [CACHE HIT] {cache_key}  ({cache_dir})")
            return _load_npz(p)

    if not frame_paths:
        raise FileNotFoundError(
            f"No cached features for '{cache_key}' and no frame_paths supplied.")

    # 3 — GPU extraction
    print(f"  [GPU EXTRACT] {cache_key}  ({len(frame_paths)} frames)")
    feats = _gpu_extract(frame_paths, batch_size)

    # Save to working cache
    out = _npz_path(CACHE_WRITE, cache_key)
    _save_npz(out, feats)
    print(f"  [SAVED] {out}")
    return feats


def _gpu_extract(frame_paths: list, batch_size: int = 64) -> np.ndarray:
    """
    Run DINOv2-base through Hugging Face Transformers and return
    L2-normalised CLS tokens, shape (N, 768).
    """
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"    device: {device}")

    model_name = "facebook/dinov2-base"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    all_feats = []
    for start in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[start:start + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        cls = out.last_hidden_state[:, 0, :].cpu().float().numpy()
        all_feats.append(cls)
        if (start // batch_size) % 10 == 0:
            print(f"    {start + len(batch_paths)}/{len(frame_paths)}")

    feats = np.vstack(all_feats)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / (norms + 1e-8)


# ---------------------------------------------------------------------------
# Image listing helpers
# ---------------------------------------------------------------------------

def list_images(directory: str, exts=(".png", ".jpg", ".jpeg", ".ppm")) -> list:
    """Return sorted list of image paths under a directory."""
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(directory, "**", f"*{ext}"),
                               recursive=True))
    return sorted(paths)
