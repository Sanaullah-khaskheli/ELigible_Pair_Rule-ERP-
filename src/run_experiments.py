#!/usr/bin/env python3
"""
EPR Experiment Runner
=========================
Reproduces Tables XII and XIII:

  "Eligible-Pair Rule: A Principled Framework for Evaluating
   Place Recognition with Geometric Consistency"

Usage
-----
    python src/run_experiments.py --experiment frame_gap  --out results/
    python src/run_experiments.py --experiment cross_cond --out results/
    python src/run_experiments.py --experiment all        --out results/

Dataset paths are configured via environment variables (or edit PATHS below).

Required environment variables / edit PATHS dict below
-------------------------------------------------------
  EPR_KITTI_ROOT       e.g. /data/KITTI/dataset/sequences
  EPR_KITTI360_ROOT    e.g. /data/KITTI360/unwrapped_high
  EPR_SVOX_ROOT        e.g. /data/SVOX/images/test
  EPR_STLUCIA_ROOT     e.g. /data/StLucia/images/test
  EPR_NCLT_ROOT        e.g. /data/NCLT
  EPR_CACHE_WRITE      working cache (created if absent, default: ./cache)
  EPR_CACHE_READ       read-only pre-computed cache (optional)
  EPR_NODECACHE        KITTI nodecache dir with *_DINOv2-CLS.npy files

Kaggle paths (pre-configured below if running on Kaggle)
---------------------------------------------------------
  NODECACHE   = /kaggle/input/datasets/engrsanaullahkk/nodecache
  CACHE_READ  = /kaggle/input/datasets/engrsanaullahkk/epr-cache-export
  KITTI360    = /kaggle/input/datasets/engrsanaullahkk/aberystwyth/unwrapped_high
  SVOX        = /kaggle/input/datasets/engrsanaullahkk/vpr-svox-dataset/images/test
  STLUCIA     = /kaggle/input/datasets/engrsanaullahkk/st-lucia-vpr/st_lucia/st_lucia/images/test
"""
import argparse
import json
import os
import sys

import numpy as np

# Add this directory to the Python path so we can import our modules
sys.path.insert(0, os.path.dirname(__file__))

from features import extract_dinov2, load_kitti_features, list_images
from geometry import (xy_from_poses_npy, xy_from_gps_txt,
                      dist_matrix, gt_matrix, parse_gps_fname)
from metrics import evaluate
from epr import (mask_adj, mask_frm, mask_rte_offline, mask_rte_online,
                 mask_cross_adj, mask_cross_rte_offline, mask_cross_rte_online)

# ---------------------------------------------------------------------------
# Dataset roots — override with environment variables or edit here
# ---------------------------------------------------------------------------
NODECACHE    = os.environ.get("EPR_NODECACHE",    "")
CACHE_READ   = os.environ.get("EPR_CACHE_READ",   "")
CACHE_WRITE  = os.environ.get("EPR_CACHE_WRITE",  "./cache")

KITTI_ROOT   = os.environ.get("EPR_KITTI_ROOT",   "")
KITTI360_ROOT= os.environ.get("EPR_KITTI360_ROOT","")
SVOX_ROOT    = os.environ.get("EPR_SVOX_ROOT",    "")
STLUCIA_ROOT = os.environ.get("EPR_STLUCIA_ROOT", "")
NCLT_ROOT    = os.environ.get("EPR_NCLT_ROOT",    "")

# Kaggle auto-detect
if os.path.exists("/kaggle/input"):
    if not NODECACHE:
        NODECACHE    = "/kaggle/input/datasets/engrsanaullahkk/nodecache"
    if not CACHE_READ:
        CACHE_READ   = "/kaggle/input/datasets/engrsanaullahkk/epr-cache-export"
    if not KITTI360_ROOT:
        KITTI360_ROOT= "/kaggle/input/datasets/engrsanaullahkk/aberystwyth/unwrapped_high"
    if not SVOX_ROOT:
        SVOX_ROOT    = "/kaggle/input/datasets/engrsanaullahkk/vpr-svox-dataset/images/test"
    if not STLUCIA_ROOT:
        STLUCIA_ROOT = ("/kaggle/input/datasets/engrsanaullahkk/"
                        "st-lucia-vpr/st_lucia/st_lucia/images/test")

# Propagate to feature module
os.environ["EPR_NODECACHE"]  = NODECACHE
os.environ["EPR_CACHE_READ"] = CACHE_READ
os.environ["EPR_CACHE_WRITE"]= CACHE_WRITE

# ---------------------------------------------------------------------------
# Ground-truth threshold
# ---------------------------------------------------------------------------
GT_THRESH_M = 20.0   # metres — place recognised if GPS distance < 20 m

# ---------------------------------------------------------------------------
# Similarity matrix
# ---------------------------------------------------------------------------

def cosine_sim(feats_q: np.ndarray, feats_db: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix (N_q × N_db). Features must be L2-normalised."""
    return feats_q @ feats_db.T


# ===========================================================================
# Experiment 1 — Frame-gap ablation  (Table XII)
# ===========================================================================

def run_frame_gap(out_dir: str) -> dict:
    """
    For each sequence, evaluate E_adj, E_frm(50/100/200), E_rte(20m).
    Single-sequence retrieval: query == database.
    """
    results = {}

    # --- Resume from existing files ---
    for src in [CACHE_READ, CACHE_WRITE]:
        if not src:
            continue
        p = os.path.join(src, "upgrade2_frame_gap.json")
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            if len(d) > len(results):
                results = d
                print(f"[RESUME] loaded {len(results)} results from {p}")

    # --- KITTI sequences ---
    kitti_seqs = ["00", "02", "05", "06", "07", "09"]
    for seq in kitti_seqs:
        key = f"KITTI_{seq}"
        if key in results:
            print(f"[SKIP] {key}")
            continue

        print(f"\n=== {key} ===")
        feats = load_kitti_features(seq)
        N = len(feats)

        # Poses
        pose_path = (os.path.join(NODECACHE, f"{seq}_poses.npy")
                     if NODECACHE else "")
        if pose_path and os.path.exists(pose_path):
            xy = xy_from_poses_npy(pose_path)
        elif KITTI_ROOT:
            pose_file = os.path.join(KITTI_ROOT, seq, "poses.txt")
            poses = np.loadtxt(pose_file)
            xy = poses[:, [3, 7]]
        else:
            raise FileNotFoundError(
                f"Cannot find poses for KITTI {seq}. "
                "Set EPR_NODECACHE or EPR_KITTI_ROOT.")

        print(f"  frames={N}, span {np.ptp(xy[:,0]):.1f}m × {np.ptp(xy[:,1]):.1f}m")
        S = cosine_sim(feats, feats)
        G = gt_matrix(xy, GT_THRESH_M)

        entry = {}
        for name, mask in [
            ("E_adj",    mask_adj(N)),
            ("E_frm_50", mask_frm(N, 50)),
            ("E_frm_100",mask_frm(N, 100)),
            ("E_frm_200",mask_frm(N, 200)),
            ("E_rte_20m",mask_rte_offline(xy, GT_THRESH_M)),
        ]:
            entry[name] = evaluate(S * mask, G * mask)
            print(f"  {name}: {entry[name]}")

        results[key] = entry
        _save_checkpoint(results, out_dir, "upgrade2_frame_gap.json")

    # --- KITTI-360 ---
    key = "KITTI-360_0000"
    if key not in results:
        print(f"\n=== {key} ===")
        gps_file = os.path.join(KITTI360_ROOT, "gps_data.txt")
        img_dir  = os.path.join(KITTI360_ROOT, "2013_05_28_drive_0000_sync")
        imgs = list_images(img_dir)
        feats = extract_dinov2(imgs, cache_key="KITTI360_0000")
        xy = xy_from_gps_txt(gps_file)
        # Align lengths
        n = min(len(feats), len(xy))
        feats, xy = feats[:n], xy[:n]
        N = n
        print(f"  frames={N}")
        S = cosine_sim(feats, feats)
        G = gt_matrix(xy, GT_THRESH_M)
        entry = {}
        for name, mask in [
            ("E_adj",    mask_adj(N)),
            ("E_frm_50", mask_frm(N, 50)),
            ("E_frm_100",mask_frm(N, 100)),
            ("E_frm_200",mask_frm(N, 200)),
            ("E_rte_20m",mask_rte_offline(xy, GT_THRESH_M)),
        ]:
            entry[name] = evaluate(S * mask, G * mask)
            print(f"  {name}: {entry[name]}")
        results[key] = entry
        _save_checkpoint(results, out_dir, "upgrade2_frame_gap.json")

    # --- OxfordCC / christ-church-01 ---
    key = "OxfordCC_2024-03-18-christ-church-01"
    if key not in results:
        print(f"\n=== {key} ===")
        cc_dir = os.environ.get("EPR_OXFORDCC_ROOT", "")
        if not cc_dir:
            print("  [SKIP] EPR_OXFORDCC_ROOT not set")
        else:
            imgs = list_images(cc_dir)
            gps_file = os.path.join(cc_dir, "gps.txt")
            feats = extract_dinov2(imgs, cache_key="OxfordCC_christ_church_01")
            xy = xy_from_gps_txt(gps_file)
            n = min(len(feats), len(xy))
            feats, xy = feats[:n], xy[:n]
            N = n
            S = cosine_sim(feats, feats)
            G = gt_matrix(xy, GT_THRESH_M)
            entry = {}
            for name, mask in [
                ("E_adj",    mask_adj(N)),
                ("E_frm_50", mask_frm(N, 50)),
                ("E_frm_100",mask_frm(N, 100)),
                ("E_frm_200",mask_frm(N, 200)),
                ("E_rte_20m",mask_rte_offline(xy, GT_THRESH_M)),
            ]:
                entry[name] = evaluate(S * mask, G * mask)
                print(f"  {name}: {entry[name]}")
            results[key] = entry
            _save_checkpoint(results, out_dir, "upgrade2_frame_gap.json")

    return results


# ===========================================================================
# Experiment 2 — Cross-condition  (Table XIII)
# ===========================================================================

def run_cross_cond(out_dir: str) -> dict:
    results = {}

    for src in [CACHE_READ, CACHE_WRITE]:
        if not src:
            continue
        p = os.path.join(src, "upgrade3_cross_cond.json")
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            if len(d) > len(results):
                results = d
                print(f"[RESUME] loaded {len(results)} results from {p}")

    # --- NCLT ---
    key = "NCLT_2012-01-08_vs_2012-01-22"
    if key not in results:
        print(f"\n=== {key} ===")
        if not NCLT_ROOT:
            print("  [SKIP] EPR_NCLT_ROOT not set")
        else:
            seq1 = "2012-01-08"; seq2 = "2012-01-22"
            imgs1 = list_images(os.path.join(NCLT_ROOT, seq1))
            imgs2 = list_images(os.path.join(NCLT_ROOT, seq2))
            feats1 = extract_dinov2(imgs1, f"NCLT_{seq1}")
            feats2 = extract_dinov2(imgs2, f"NCLT_{seq2}")
            gps1 = xy_from_gps_txt(os.path.join(NCLT_ROOT, seq1, "gps.csv"))
            gps2 = xy_from_gps_txt(os.path.join(NCLT_ROOT, seq2, "gps.csv"))
            n1 = min(len(feats1), len(gps1))
            n2 = min(len(feats2), len(gps2))
            feats1, gps1 = feats1[:n1], gps1[:n1]
            feats2, gps2 = feats2[:n2], gps2[:n2]
            # seq1 = gallery (db), seq2 = query
            S = cosine_sim(feats2, feats1)
            G = (dist_matrix(gps2, gps1) < GT_THRESH_M if hasattr(dist_matrix, '__call__')
                 else np.linalg.norm(gps2[:, None] - gps1[None], axis=-1) < GT_THRESH_M)
            entry = {
                "E_adj_offline":    evaluate(S * mask_cross_adj(*S.shape),
                                             G * mask_cross_adj(*G.shape)),
                "E_rte_20m_offline":evaluate(S * mask_cross_rte_offline(gps1, gps2, GT_THRESH_M),
                                             G * mask_cross_rte_offline(gps1, gps2, GT_THRESH_M)),
                "E_rte_20m_online": evaluate(S * mask_cross_rte_online(gps1, gps2, GT_THRESH_M),
                                             G * mask_cross_rte_online(gps1, gps2, GT_THRESH_M)),
            }
            for k, v in entry.items():
                print(f"  {k}: {v}")
            results[key] = entry
            _save_checkpoint(results, out_dir, "upgrade3_cross_cond.json")

    # --- SVOX conditions ---
    for cond in ["night", "rain", "overcast", "snow"]:
        key = f"SVOX_{cond}"
        if key in results:
            print(f"[SKIP] {key}")
            continue
        print(f"\n=== {key} ===")
        if not SVOX_ROOT:
            print("  [SKIP] EPR_SVOX_ROOT not set")
            continue
        gal_dir = os.path.join(SVOX_ROOT, "day")
        qry_dir = os.path.join(SVOX_ROOT, cond)
        gal_imgs = list_images(gal_dir)
        qry_imgs = list_images(qry_dir)
        feats_db = extract_dinov2(gal_imgs, f"SVOX_day")
        feats_q  = extract_dinov2(qry_imgs, f"SVOX_{cond}")
        # GPS from filenames  @EASTING@NORTHING@
        xy_db = np.array([parse_gps_fname(p) for p in gal_imgs])
        xy_q  = np.array([parse_gps_fname(p) for p in qry_imgs])
        S = cosine_sim(feats_q, feats_db)
        G = np.linalg.norm(xy_q[:, None] - xy_db[None], axis=-1) < GT_THRESH_M
        m_adj = mask_cross_adj(*S.shape)
        m_rte = mask_cross_rte_offline(xy_db, xy_q, GT_THRESH_M)
        entry = {
            "E_adj_offline":    evaluate(S * m_adj, G * m_adj),
            "E_rte_20m_offline":evaluate(S * m_rte, G * m_rte),
        }
        for k, v in entry.items():
            print(f"  {k}: {v}")
        results[key] = entry
        _save_checkpoint(results, out_dir, "upgrade3_cross_cond.json")

    # --- St Lucia ---
    key = "StLucia"
    if key not in results:
        print(f"\n=== {key} ===")
        if not STLUCIA_ROOT:
            print("  [SKIP] EPR_STLUCIA_ROOT not set")
        else:
            db_dir  = os.path.join(STLUCIA_ROOT, "database")
            qry_dir = os.path.join(STLUCIA_ROOT, "queries")
            db_imgs  = list_images(db_dir)
            qry_imgs = list_images(qry_dir)
            feats_db = extract_dinov2(db_imgs,  "StLucia_db")
            feats_q  = extract_dinov2(qry_imgs, "StLucia_query")
            xy_db = np.array([parse_gps_fname(p) for p in db_imgs])
            xy_q  = np.array([parse_gps_fname(p) for p in qry_imgs])
            S = cosine_sim(feats_q, feats_db)
            G = np.linalg.norm(xy_q[:, None] - xy_db[None], axis=-1) < GT_THRESH_M
            m_adj     = mask_cross_adj(*S.shape)
            m_rte_off = mask_cross_rte_offline(xy_db, xy_q, GT_THRESH_M)
            m_rte_on  = mask_cross_rte_online(xy_db,  xy_q, GT_THRESH_M)
            entry = {
                "E_adj_offline":    evaluate(S * m_adj,     G * m_adj),
                "E_rte_20m_offline":evaluate(S * m_rte_off, G * m_rte_off),
                "E_rte_20m_online": evaluate(S * m_rte_on,  G * m_rte_on),
            }
            for k, v in entry.items():
                print(f"  {k}: {v}")
            results[key] = entry
            _save_checkpoint(results, out_dir, "upgrade3_cross_cond.json")

    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_checkpoint(results: dict, out_dir: str, fname: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, fname)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    # Also mirror to working cache
    mirror = os.path.join(CACHE_WRITE, fname)
    with open(mirror, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  [SAVED] {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EPR experiment runner")
    parser.add_argument("--experiment", choices=["frame_gap", "cross_cond", "all"],
                        default="all", help="Which experiment to run")
    parser.add_argument("--out", default="results",
                        help="Output directory for JSON results")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.experiment in ("frame_gap", "all"):
        print("\n" + "="*60)
        print("EXPERIMENT 1: Frame-gap ablation  (Table XII)")
        print("="*60)
        r = run_frame_gap(args.out)
        print(f"\nFrame-gap done: {len(r)} sequences")

    if args.experiment in ("cross_cond", "all"):
        print("\n" + "="*60)
        print("EXPERIMENT 2: Cross-condition  (Table XIII)")
        print("="*60)
        r = run_cross_cond(args.out)
        print(f"\nCross-condition done: {len(r)} splits")

    print("\nAll done.  Results written to:", args.out)


if __name__ == "__main__":
    main()
