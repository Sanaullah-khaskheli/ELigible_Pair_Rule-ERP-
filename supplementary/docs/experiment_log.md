# Experiment Protocol Notes

This document records the protocol for each result section in the paper.  
All numbers were produced by the Kaggle notebook (`code/epr_kaggle.ipynb`) or the extended executed notebook, then verified manually against paper tables before submission.

---

## Section IX-A: S1 Cosine Sweep (Table V, Table VIII)

**Protocol:**
- Node selection: Algorithm 1, θ=0.85 → ~2,630 nodes per configuration B/C
- Descriptors: EigenPlaces (512-d, `{seq}_EigenPlaces.npy`)
- Similarity: cosine, τ swept from 1.0 to −1.0 in 400 steps
- Ground truth: Eq. (2), R_t=10 m, R_f=15 m, Θ=45°
- AUC band: p₀=0.84, 9 precision levels (0.84, 0.86, ..., 1.00)
- Sequences: 00, 02, 05, 06, 07, 09

**Output files:** `upgrade5_s1_cosine_sweep.json`, `table_s1_cosine_sweep.tex`

**Key numbers verified:**
- Pooled A under E_adj, 6 sequences: matches Table V (Config B row, S1)
- Per-sequence A under E_rte(20m): matches Table VIII (Config C, S1)

---

## Section IX-B/C: S2/S3 Inlier Sweep (Table VI)

**Protocol:**
- S2: top-1 global candidate, ALIKED+LightGlue geometric verification, inlier count τ_in swept from 0 to 300
- S3: top-10 global candidates, select the one with highest ALIKED+LightGlue inlier count, sweep τ_in
- RANSAC: `kornia.geometry.ransac.RANSAC('fundamental', inl_th=3.0, max_iter=1000, confidence=0.99)`
- LightGlue: `filter_threshold=0.0` (no score filtering before RANSAC)
- Raw inlier arrays saved per-sequence per-rule: `raw_inliers_{seq}_{rule}_{strat}.json`

**Output files:** `upgrade5_s2s3_inlier_sweep.json`, `table_s2s3_inlier_sweep.tex`

---

## Section IX-D: Additive Decomposition (Table VI dA columns)

**Protocol:**
- dA_total = A_adj − A_rte (same descriptor, same node set, only rule changes)
- dA_denom = A_fixed_denom − A_adj (denominator-shrinkage effect, fixed loop-node set)
- dA_filter = A_rte − A_fixed_denom (filter-quality effect on surviving pairs)
- Fixed-denominator AUC uses E_rte's loop-node count in both numerator and denominator

**Output files:** `epr_obj2_decomposition.json`

---

## Section IX-E: Route-Gap Sweep (Table X)

**Protocol:**
- Λ swept over {0, 10, 20, 50, 100} metres for KITTI and Campus
- Same node set (θ=0.80), same S1 protocol
- Results show non-monotone AUC on KITTI (loop topology dependent) vs monotone drop on Campus

**Output files:** `epr_major_concern_3_odom_route_gap.json`

---

## Section IX-F: Online vs Offline (Table X, online column)

**Protocol:**
- Online causal form: query frame can only retrieve gallery frames with earlier timestamp
- E_rte computed from odometry-estimated arc length, not GPS ground truth
- Campus route: each node's gallery is strictly earlier frames only

**Output files:** Part of `epr_major_concern_3_odom_route_gap.json`

---

## Section IX-G: Multi-Descriptor Comparison (Table XVII)

**Protocol:**
- Eight descriptors tested: BoW-ORB-TFIDF, DINOv2-CLS, ResNet50-GeM, VGG16-GeM, DINOv2-GeM, DINOv2-VLAD, DINOv3-VLAD, EigenPlaces
- Each descriptor compared only against itself (Λ=0 vs Λ=20 m), not cross-descriptor
- Moving-block bootstrap: block_size=15 contiguous nodes, n_boot=1000 draws, seed=42
- 95% CI reported; p-value for H₀: ΔA₈₄=0

**Output files:** `epr_obj34_multidesc_and_ci.json`, `epr_major_concerns_6_7.json`

---

## Section IX-H: Semantic Cue Control (Table XI)

**Protocol:**
- Three random permutations of semantic vectors across nodes before shortlist construction
- S1 and S2 AUC unchanged to 3 decimal places (semantic vectors not read by those strategies)
- S3 AUC shifts by −0.001 on KITTI, −0.006 on Campus

**Output files:** Part of `epr_major_concerns_8_9.json`

---

## Section IX-I: Frame-Gap Sweep (Table XIII)

**Protocol:**
- Δ ∈ {50, 100, 200} frames tested alongside E_adj and E_rte(20m)
- Same pipeline as S1, same node set
- E_frm removes pairs by frame-index gap, not spatial distance

**Output files:** Part of `epr_major_concerns_8_9.json`

---

## Section IX-K: Cross-Condition Validation (Table XIV)

**Protocol:**
- Three additional datasets: SVOX (day-gallery vs night/rain/snow/overcast), NCLT (cross-season), St Lucia (multi-traverse)
- EigenPlaces descriptor, S1 strategy, E_adj and E_rte(20m)
- SVOX: gallery-only setup (no closed route), so online causal column is N/A

**Output files:** Part of `epr_major_concerns_1_2.json`

---

## Section IX-L/M: Oracle 2-D PGO (Table XV)

**Protocol:**
- Oracle: ground-truth loop-closure edge measurements from GPS poses
- 2-D pose graph (x, y, heading), GTSAM (pre-computed results loaded from dataset)
- Filter topology: E_adj, E_frm(frame≥10), E_rte(20m), on 4 KITTI sequences (00, 02, 05, 07)
- ATE measured as root-mean-square translation error after centroid alignment

**Output files:** `epr_obj34_real_6dof_pgo.json` (6-DoF variant), `table_pgo_ate.tex` (oracle 2-D)

---

## Section IX-N: Traversal-Aware Ground Truth (Section IX-N)

**Protocol:**
- R_exit ∈ {0, 20, 30, 50} m radius before returning true: requires trajectory to exit before overlap
- Θ ∈ {30°, 45°, 60°}: heading tolerance swept
- Results show <0.1 change in AUC under all tested settings

**Output files:** `epr_major_concerns_1_2.json` (MC2 key)

---

## Section IX-O: 6-DoF SE(3) SLAM Validation (Table XVIII)

**Protocol:**
- Visual odometry: ALIKED mutual nearest-neighbour matches, 5-point Essential Matrix, KITTI calib.txt intrinsics
- Scale: stereo-calibrated frame-to-frame displacement (0.54 m baseline), 2% Gaussian scale noise
- Loop constraints: S1 proposals with τ=0.72, ≥25 Essential-Matrix inliers
- PGO: scipy.optimize.least_squares, TRF, Stage 1 linear (200 evaluations) + Stage 2 Cauchy M-estimator (f_scale=2.0 m, 150 evaluations)
- Sequences: KITTI 00, 02, 05, 07 (every 10th frame subsampled)

**Output files:** `epr_obj34_real_6dof_pgo.json`

---

## Section XI: Runtime (Table reported in Section XI)

**Protocol:**
- M=2,404 nodes, L=1,820 loop edges under E_adj
- DINOv2-CLS global descriptor, 6.52 MB
- Local keypoint store: 424.02 MB (ALIKED)
- Per-query latency at τ_gate=0.65: 17.28 ms/pair (online), 31.06 ms (all pairs)

**Output files:** `epr_major_concern_12_compute.json`
