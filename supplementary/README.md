# Supplementary Material — The Eligible-Pair Rule

**Paper:** The Eligible-Pair Rule: A Unified Framework for Candidate Coverage, Loop-Closure Detection, and Pose-Graph Consistency  
**Submitted:** November 2026  
**Authors:** Sanaullah Khaskheli, Muhammad Asif Khan, Abdul Rasheed

---

## Repository Layout

```
supplementary/
├── README.md                   ← this file
├── requirements.txt            ← Python dependencies
├── code/
│   └── epr_kaggle.ipynb   ← Kaggle notebook (all 5 cells, runs unattended)
├── results/
│   ├── json/                  ← raw numeric outputs from each experiment
│   │   ├── upgrade5_s1_cosine_sweep.json          (Table V / Table VIII — S1 per-seq)
│   │   ├── upgrade5_s2s3_inlier_sweep.json        (Table VI — S2 / S3 per-seq)
│   │   ├── epr_obj2_decomposition.json            (Table VI — dA decomposition)
│   │   ├── epr_major_concerns_1_2.json            (Section IX-N — fixed vs rule-conditioned)
│   │   ├── epr_obj34_multidesc_and_ci.json        (Table XVII — multi-descriptor)
│   │   ├── epr_obj34_real_6dof_pgo.json           (Table XVIII — 6-DoF SE(3) SLAM)
│   │   ├── epr_major_concern_3_odom_route_gap.json (Section IX-E / Table X)
│   │   ├── epr_major_concerns_6_7.json            (Table XVII CI — block bootstrap)
│   │   ├── epr_major_concerns_8_9.json            (Section IX-O — odometry drift)
│   │   ├── epr_major_concern_12_compute.json      (Section XI — runtime)
│   │   ├── raw_inliers_<seq>_<rule>_<strat>.json  (per-node inlier counts for S2/S3)
│   └── latex/
│       ├── table_s1_cosine_sweep.tex              (LaTeX source for Table V)
│       ├── table_s2s3_inlier_sweep.tex            (LaTeX source for Table VI)
│       └── table_pgo_ate.tex                      (LaTeX source for Table XV)
├── figures/
│   └── figure_descriptions.md ← descriptions of all paper figures (Fig. 1–8)
└── docs/
    └── experiment_log.md       ← protocol notes for each experiment section
```

---

## How to Reproduce

### Requirements

- Python 3.10+
- Kaggle account with GPU accelerator (required for S2 / S3 cells)
- Datasets (upload to Kaggle once):
  - `engrsanaullahkk/nodecache` — per-sequence `{seq}_DINOv2-CLS.npy`, `{seq}_EigenPlaces.npy`, `{seq}_poses.npy`
  - `engrsanaullahkk/kitti-vprcache` — EigenPlaces descriptors cache
  - `engrsanaullahkk/kitti-dataset` — raw KITTI images (sequences 00, 02, 05, 06, 07, 09)
  - `engrsanaullahkk/upgrade4-pgo-ate-json` — `upgrade4_pgo_ate.json`

### Steps

1. Upload `code/epr_kaggle.ipynb` to Kaggle as a new notebook.
2. Attach all four datasets listed above.
3. Set accelerator to **GPU T4 x2** (required for ALIKED + LightGlue in Cell 3).
4. Click **Save Version** → **Save and Run All (Commit)**.
5. All outputs write to `/kaggle/working/`.

### Constants (Section VIII of paper)

| Symbol | Value | Meaning |
|--------|-------|---------|
| K | 10 | Shortlist size (Table XVI uses K=10) |
| R_t | 10 m | True-positive radius |
| R_f | 15 m | False-positive boundary |
| Θ | 45° | Max heading difference (forward camera) |
| Λ | 20 m | Route-gap exclusion threshold |
| RANSAC_THR | 3.0 px | Fundamental matrix inlier threshold |
| θ (node) | 0.85 | Content-adaptive similarity threshold → ~2,630 nodes |
| p₀ | 0.84 | Lower bound of precision band for AUC |

---

## Key Results Summary

### S1 — Global cosine sweep (Table V, Config B: E_adj, 2,181 loop nodes pooled)

| Sequence | Rule | Loop nodes | A | R_P100 | τ_P100 |
|----------|------|-----------|---|--------|--------|
| KITTI 00 | E_adj | 523 | 0.888 | 41.5% | 0.759 |
| KITTI 00 | E_rte(20m) | 224 | 0.850 | 74.6% | 0.719 |
| KITTI 02 | E_adj | 592 | 0.926 | 73.3% | 0.619 |
| KITTI 05 | E_adj | 237 | 0.964 | 90.3% | 0.584 |
| KITTI 06 | E_adj | 116 | 0.913 | 74.1% | 0.684 |
| KITTI 07 | E_adj | 127 | 0.830 | 52.8% | 0.699 |
| KITTI 09 | E_adj | 225 | 0.822 | 45.8% | 0.684 |

### Pose-Graph ATE (Table XV — 2D oracle, Table XVIII — 6-DoF SE(3))

Stricter route-gap exclusion (E_rte, Λ=20 m) consistently lowers post-optimisation map inconsistencies by 19–80% compared with adjacent exclusion alone, while achieving equal or lower ATE on three of four sequences.

---

## Notes on the Code

- **Cell 1** (Setup): loads paths, constants, Algorithm 1 (node selection), ground-truth labelling (Eq. 2 with heading filter), EPR masks.
- **Cell 2** (S1 sweep): cosine threshold sweep over 400 levels, no GPU required.
- **Cell 3** (S2/S3 sweep): ALIKED + LightGlue geometric verification, GPU required.
- **Cell 4** (PGO): reads pre-computed `upgrade4_pgo_ate.json` from the dataset; no re-optimisation on Kaggle.
- **Cell 5** (Save): writes all JSON and LaTeX outputs to `/kaggle/working/`.

Ground truth uses Eq. (2): a pair (i, j) is a true positive if  
`‖x_φ(i) − x_φ(j)‖ ≤ 10 m` **and** `Δψ_ij ≤ 45°`.  
It is a false positive if `‖x_φ(i) − x_φ(j)‖ > 15 m`.  
All other pairs are open (neither TP nor FP).

---

## Citation

```bibtex

```
