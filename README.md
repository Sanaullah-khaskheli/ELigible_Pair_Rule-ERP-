# EPR: Eligible-Pair Rule Experiments

Code and results for the paper:

> **"Eligible-Pair Rule: A Principled Framework for Evaluating Place Recognition with Geometric Consistency"**

---

## Repository layout

```
eligible-pair-rule/
├── src/
│   ├── run_experiments.py   ← main entry point
│   ├── features.py          ← DINOv2 extraction + cache logic
│   ├── epr.py               ← EPR mask functions (E_adj, E_frm, E_rte)
│   ├── metrics.py           ← Area A, R_P100, tau_P100
│   └── geometry.py          ← pose / GPS loading, distance matrices
├── notebooks/
│   └── kaggle_runner.py     ← drop-in Kaggle notebook script
├── results/
│   ├── upgrade2_frame_gap.json   ← Table XII results
│   └── upgrade3_cross_cond.json  ← Table XIII results
├── paper/
│   └── main__v4.tex           ← IEEE manuscript (LaTeX)
├── requirements.txt
└── .gitignore
```

---

## Quick start

```bash
pip install -r requirements.txt

# Run frame-gap ablation (Table XII)
python src/run_experiments.py --experiment frame_gap --out results/

# Run cross-condition experiment (Table XIII)
python src/run_experiments.py --experiment cross_cond --out results/

# Run everything
python src/run_experiments.py --experiment all --out results/
```

---

## Dataset paths

Set environment variables before running, **or** edit the `PATHS` block at the top of `src/run_experiments.py`.

| Variable | Dataset | Example path |
|---|---|---|
| `EPR_KITTI_ROOT` | KITTI odometry sequences | `/data/KITTI/dataset/sequences` |
| `EPR_KITTI360_ROOT` | KITTI-360 Aberystwyth unwrapped panoramas | `/data/KITTI360/unwrapped_high` |
| `EPR_SVOX_ROOT` | SVOX test split | `/data/SVOX/images/test` |
| `EPR_STLUCIA_ROOT` | St Lucia test split | `/data/StLucia/images/test` |
| `EPR_NCLT_ROOT` | NCLT sequences | `/data/NCLT` |
| `EPR_NODECACHE` | Pre-extracted KITTI .npy files | `/data/nodecache` |
| `EPR_CACHE_READ` | Read-only pre-computed cache | `/data/epr-cache-export` |
| `EPR_CACHE_WRITE` | Working cache (auto-created) | `./cache` |

### Nodecache format (KITTI)

If you have pre-extracted DINOv2 features for KITTI sequences, place them as:

```
<EPR_NODECACHE>/
  00_DINOv2-CLS.npy    # shape (N, 768) float32
  00_poses.npy         # shape (N, 12) — KITTI 3×4 pose rows
  02_DINOv2-CLS.npy
  02_poses.npy
  ...
```

The script loads these directly and skips GPU extraction entirely.

---

## Running on Kaggle

1. Attach your datasets to the notebook as:
   - `engrsanaullahkk/nodecache`
   - `engrsanaullahkk/epr-cache-export`
   - `engrsanaullahkk/aberystwyth`
   - `engrsanaullahkk/vpr-svox-dataset`
   - `engrsanaullahkk/st-lucia-vpr`

2. Upload `src/` to `/kaggle/working/` and run:

```bash
python /kaggle/working/notebooks/kaggle_runner.py
```

Or paste the contents of `notebooks/kaggle_runner.py` into a code cell.

---

## Descriptors

All experiments use **DINOv2-base** (ViT-B/14) CLS tokens, L2-normalised, accessed via:

```python
from transformers import AutoImageProcessor, AutoModel
model = AutoModel.from_pretrained("facebook/dinov2-base")
```

Similarity is cosine similarity (equivalent to dot product after L2 normalisation).

---

## Eligible-Pair Rules

| Rule | Symbol | Description |
|---|---|---|
| Adjacent exclusion | E_adj | Exclude self-matches (diagonal) only |
| Frame-gap | E_frm(Δ) | Exclude pairs where frame index distance < Δ |
| Route-gap (offline) | E_rte(Λ) | Exclude pairs within Λ metres along the recorded route |
| Route-gap (online) | E^< | As above, plus causal constraint: query frame i can only retrieve frames j < i |

---

## Metrics

| Metric | Definition |
|---|---|
| **Area A** | AUC under the recall curve in the [84 %, 100 %] precision band, normalised to [0, 1] |
| **R_P100** | Maximum recall at 100 % precision (zero false positives) |
| **τ_P100** | Similarity threshold that achieves R_P100 |

---

## Ground-truth threshold

A query–database pair is a true positive when their GPS/pose distance is **< 20 m**.

---

## NumPy compatibility

The code is compatible with both NumPy 1.x and NumPy 2.x:

- `np.ptp(arr)` used instead of `arr.ptp()` (removed in NumPy 2.0)
- `np.trapezoid` used when available, falls back to `np.trapz`

---

## Results summary

### Table XII — Frame-gap ablation

| Sequence | E_adj AUC | E_frm50 | E_frm100 | E_frm200 | E_rte20m |
|---|---|---|---|---|---|
| KITTI 00 | 0.137 | 0.059 | 0.051 | 0.055 | 0.000 |
| KITTI 02 | 0.136 | 0.016 | 0.015 | 0.016 | 0.000 |
| KITTI 05 | 0.098 | 0.035 | 0.027 | 0.028 | 0.000 |
| KITTI 06 | 0.034 | 0.036 | 0.039 | 0.049 | 0.000 |
| KITTI 07 | 0.141 | 0.030 | 0.021 | 0.014 | 0.000 |
| KITTI 09 | 0.134 | 0.005 | 0.006 | 0.009 | 0.000 |
| KITTI-360 0000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| OxfordCC christ-church-01 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

### Table XIII — Cross-condition

| Split | E_adj AUC | E_rte offline | E_rte online |
|---|---|---|---|
| NCLT Jan-08 vs Jan-22 | 1.000 | 1.000 | 1.000 |
| SVOX day vs night | 0.000 | 0.000 | --- |
| SVOX day vs rain | 0.000 | 0.000 | --- |
| SVOX day vs overcast | 0.002 | 0.000 | --- |
| SVOX day vs snow | 0.001 | 0.000 | --- |
| St Lucia multi-traverse | 0.007 | 0.000 | 0.000 |

Full per-sequence numbers including R_P100 and τ_P100 are in `results/`.

---

## Citation

If you use this code or results, please cite the paper (citation to be added upon publication).
