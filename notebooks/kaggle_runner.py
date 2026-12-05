#!/usr/bin/env python3
"""
Kaggle notebook runner for EPR experiments.

Paste this into a Kaggle notebook code cell, or run it as a script.
Assumes the following datasets are attached to the Kaggle notebook:
  - engrsanaullahkk/nodecache            → /kaggle/input/datasets/engrsanaullahkk/nodecache
  - engrsanaullahkk/epr-cache-export → /kaggle/input/datasets/engrsanaullahkk/epr-cache-export
  - engrsanaullahkk/aberystwyth          → (KITTI-360 panoramas)
  - engrsanaullahkk/vpr-svox-dataset     → (SVOX images)
  - engrsanaullahkk/st-lucia-vpr         → (St Lucia images)

Output files are written to /kaggle/working/epr_tro_results/
"""
import os
import sys

# ── Set Kaggle paths ────────────────────────────────────────────────────────
os.environ["EPR_NODECACHE"]  = "/kaggle/input/datasets/engrsanaullahkk/nodecache"
os.environ["EPR_CACHE_READ"] = "/kaggle/input/datasets/engrsanaullahkk/epr-cache-export"
os.environ["EPR_CACHE_WRITE"]= "/kaggle/working/epr_tro_cache"
os.environ["EPR_KITTI360_ROOT"] = "/kaggle/input/datasets/engrsanaullahkk/aberystwyth/unwrapped_high"
os.environ["EPR_SVOX_ROOT"]    = "/kaggle/input/datasets/engrsanaullahkk/vpr-svox-dataset/images/test"
os.environ["EPR_STLUCIA_ROOT"] = ("/kaggle/input/datasets/engrsanaullahkk/"
                                  "st-lucia-vpr/st_lucia/st_lucia/images/test")

OUT_DIR = "/kaggle/working/epr_tro_results"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Add src to path ─────────────────────────────────────────────────────────
# If running from the repo root, adjust the path accordingly
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if os.path.isdir(SRC_DIR):
    sys.path.insert(0, os.path.abspath(SRC_DIR))
else:
    # Running directly in Kaggle — add cwd
    sys.path.insert(0, "/kaggle/working")

# ── Run experiments ──────────────────────────────────────────────────────────
from run_experiments import run_frame_gap, run_cross_cond

print("=" * 60)
print("EPR Kaggle Runner")
print("=" * 60)

print("\n[1/2] Frame-gap ablation (Table XII)")
r1 = run_frame_gap(OUT_DIR)
print(f"      Done: {len(r1)} sequences")

print("\n[2/2] Cross-condition (Table XIII)")
r2 = run_cross_cond(OUT_DIR)
print(f"      Done: {len(r2)} splits")

print("\nResults saved to:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" ", f)

# ── Package outputs for download ─────────────────────────────────────────────
import shutil
archive = "/kaggle/working/epr_tro_outputs"
shutil.make_archive(archive, "zip", OUT_DIR)
print("\nArchive ready:", archive + ".zip")
