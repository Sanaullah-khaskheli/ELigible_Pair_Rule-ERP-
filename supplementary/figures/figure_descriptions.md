# Figure Descriptions — EPR Paper

All figures appear in the submitted PDF (19 pages).  
Figures were generated from the results in `results/json/`.

---

## Fig. 1 — Core Finding (page 1)

**Caption in paper:** Area under the precision–recall curve (A, Eq. 16) for Strategy S1 (global cosine retrieval) on six KITTI sequences, comparing adjacent-frame exclusion (E_adj) with route-gap exclusion (E_rte, Λ=20 m). The route-gap rule changes the two datasets in opposite directions.

**What it shows:** A bar chart or grouped comparison showing that for KITTI, E_rte(20m) reduces AUC slightly compared to E_adj on most sequences (easy returns dominate), while for the Campus panoramic dataset the route-gap rule dramatically reduces performance. The figure establishes the paper's core observation: neither rule is universally better; the direction of the effect depends on route topology.

**Data source:** `upgrade5_s1_cosine_sweep.json` (KITTI per-sequence); Table IX (Campus / KITTI-360).

---

## Fig. 2 — Pipeline Diagram (page 2)

**Caption in paper:** Overview of the EPR pipeline. Topological nodes are selected from raw frames via Algorithm 1 (content-adaptive filtering). The eligible-pair relation ℰ determines which node pairs enter the retrieval stage. Strategy S1 uses global cosine similarity; S2 adds geometric verification on the top-1 candidate; S3 re-ranks the top-K shortlist by ALIKED+LightGlue inlier count; S4 applies semantic re-ranking.

**What it shows:** A block diagram connecting: raw frames → Algorithm 1 (node selection) → EPR (ℰ_adj or ℰ_rte) → Retrieval (S1–S4) → Loop closure proposals → Pose-graph optimisation.

**Data source:** Conceptual diagram; no numeric data.

---

## Fig. 3 — Three EPR Rules (page 4)

**Caption in paper:** Visualisation of the three EPR rules on a KITTI trajectory segment.  
- E_adj: excludes the immediately adjacent node (|i−j| < 2).  
- E_frm(Δ): excludes pairs within Δ frames (frame-index gap < Δ).  
- E_rte(Λ): excludes pairs within Λ metres along the route arc.

**What it shows:** A schematic of a small trajectory loop showing which pairs are eligible (solid lines) versus excluded (grey) under each rule. Illustrates the key geometric property: E_rte removes the topologically nearby same-road neighbours regardless of frame count or time, while E_adj and E_frm can still admit same-road pairs on a slow-turning route.

**Data source:** Conceptual diagram; illustrative numbers from KITTI-07 (short, 111 nodes, tight turns).

---

## Fig. 4 — Bar Chart of A under Configs A, B, C (page 9)

**Caption in paper:** Area A pooled over six KITTI sequences, for all four strategies (S1–S4), under configurations A (70% nodes, E_adj), B (80% nodes, E_adj), and C (80% nodes, E_rte(20m)). Strategy S1 uses global cosine; S2 adds top-1 local verification; S3 uses top-K re-ranking; S4 applies semantic supply.

**What it shows:** A grouped bar chart with three groups (Config A, B, C) and four bars per group (S1, S2, S3, S4). Config C generally shows lower pooled A for S1 (fewer easy neighbours survive) but higher R_P100 (surviving matches are genuine revisits).

**Data source:** Table V of the paper. Values for S1 Config B:
- Pooled A ≈ 0.882 (EigenPlaces, E_adj, M=2,181 loop nodes)

Values for Config C (E_rte 20m, 571 loop nodes) can be read from Table VIII.

---

## Fig. 5 — Per-Sequence Bar Chart, Config C (page 9–10)

**Caption in paper:** Per-sequence area A under configuration C (80% nodes, E_rte(20m), EigenPlaces), Strategy S1. KITTI-09 achieves A=1.000 with only 13 loop nodes; KITTI-07 achieves A=0.625 with 16 loop nodes. Seq. 09 is a short out-and-back route where every loop node has an unambiguous revisit far from the outgoing pass.

**What it shows:** Six vertical bars, one per KITTI sequence (00, 02, 05, 06, 07, 09), showing S1 AUC under E_rte(20m). Bars are annotated with loop-node count.

**Data source:** `upgrade5_s1_cosine_sweep.json`, key `E_rte_20m`.

| Sequence | A (E_rte_20m) | Loop nodes |
|----------|---------------|-----------|
| KITTI 00 | 0.850 | 224 |
| KITTI 02 | 0.867 | 86 |
| KITTI 05 | 0.785 | 91 |
| KITTI 06 | 0.944 | 63 |
| KITTI 07 | 0.625 | 16 |
| KITTI 09 | 0.938 | 13 |

---

## Fig. 6 — PGO ATE Bar Chart (page 13)

**Caption in paper:** *Left:* ATE after pose-graph optimisation with each EPR filter. Drift (grey) is the ATE before any correction; No filter (white) confirms that odometry edges alone cannot reduce drift. *Right:* Number of loop-closure edges accepted by each filter. E_frm and E_rte accept fewer edges than E_adj due to minimum separation constraints (with zero edges accepted on KITTI-07, corresponding to N/A in Table XV), yet achieve equal or lower ATE on three of the four sequences.

**What it shows:** Two side-by-side grouped bar charts:
- Left: ATE (metres) for Drift / No filter / E_adj / E_frm_100 / E_rte_20m across KITTI 00, 02, 05, 07.
- Right: Edge count accepted by each filter.

**Data source:** `epr_obj34_real_6dof_pgo.json`.

| Seq | Drift | No filter | E_adj ATE | E_frm_100 ATE | E_rte_20m ATE |
|-----|-------|-----------|-----------|--------------|---------------|
| K-00 | 192.22 m | 192.22 m | 168.70 m | 167.75 m | 167.75 m |
| K-02 | 273.46 m | 273.46 m | 253.31 m | 249.94 m | 249.94 m |
| K-05 | 179.09 m | 179.09 m | 141.75 m | 142.72 m | 142.72 m |
| K-07 | 93.25 m | 93.25 m | 82.92 m | 79.95 m | 79.95 m |

---

## Fig. 7 — Node-Separation Histogram (page 16)

**Caption in paper:** How far apart the two nodes of an accepted true match are, counted over the accepted pairs of S1. Under the adjacent rule most accepted matches are the node two steps along the same road (|i−j|=2, recorded seconds apart along a single linear pass before significant odometry drift accumulates); under the route-gap rule none is closer than six nodes, ensuring every match is a multi-minute return to a previously visited region.

**What it shows:** A histogram (or grouped bar chart) of |i−j| (node separation) for true matches accepted by S1, comparing Config A (70%, E_adj), B (80%, E_adj), and C (80%, E_rte(20m)).

**Data source:** Table XIX of the paper.

| Separation | A: 70%, adj | B: 80%, adj | C: 80%, 20m |
|-----------|------------|------------|------------|
| 2 nodes | 758 (85.5%) | 1,857 (85.7%) | 0 |
| 3 nodes | 7 | 19 | 0 |
| 6 nodes+ | 122 | 290 | 528 (100%) |
| Total | 887 | 2,166 | 528 |

---

## Fig. 8 — Candidate Coverage Bar Chart (page 16)

**Caption in paper:** Share of loop nodes whose true partner is already in the global top ten, against the share in the semantic top ten, under configuration C. These high Γ₁₀ values are conditional on the specific KITTI route geometry and E_rte(20m), and bound shortlist inclusion (candidate coverage) rather than rank-1 detection recall (Proposition 6).

**What it shows:** Grouped bars per sequence (KITTI 00–09) showing:
- Blue: share of loop nodes whose true partner is in global top-10
- Green: share in semantic top-10

**Data source:** Table XX of the paper.

| Seq | Loops | Global 10 (%) | Sem. 10 (%) | Merged (%) |
|-----|-------|--------------|------------|-----------|
| 00 | 285 | 97.5 | 79.6 | 97.9 |
| 02 | 97 | 99.0 | 79.4 | 99.0 |
| 05 | 116 | 100 | 75.0 | 100 |
| 06 | 45 | 100 | 86.7 | 100 |
| 07 | 17 | 100 | 76.5 | 100 |
| 09 | 11 | 100 | 100 | 100 |
