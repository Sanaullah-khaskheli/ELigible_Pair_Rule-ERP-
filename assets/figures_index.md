# Figures Index

All figures used in the paper, in order of appearance.

---

## Figure 1 — Graphical Abstract
**File:** `figures/fig_graphical_abstract.png`  
**Caption:** The question this paper asks, and the answer. (a) For a query node, different exclusion rules produce different candidate sets. (b) Holding the descriptor and all other choices fixed, only changing the rule shifts the recall curve by more than any detector improvement tested.

---

## Figure 2 — Full Evaluation Pipeline
**File:** `figures/fig_pipeline.png`  
**Caption:** The steps from frames to a reported number. Every stage except the eligible-pair rule is studied in the existing literature; the rule is not.

---

## Figure 3 — The Three Exclusion Rules
**File:** `figures/fig_rules.png`  
**Caption:** The three rules, drawn for one query node on a stretch of route. E_adj removes the two immediate neighbours. E_frm removes all nodes within a fixed frame window. E_rte removes all nodes within a fixed route-gap distance.

---

## Figure 4 — AUC Under the Three Configurations
**File:** `figures/fig_auc_configs.png`  
**Caption:** Area under the recall curve for the four strategies in the three configurations (Config A = adjacent, Config B = frame-gap, Config C = route-gap). The gap between Config A and Config C is larger than the gap between S1 and S2.

---

## Figure 5 — Per-Sequence Recall Curves
**File:** `figures/fig_per_seq.png`  
**Caption:** Area under the recall curve for each KITTI sequence under configuration C. Each panel shows one sequence; the four strategies are overlaid.

---

## Figure 6 — Frame-Gap Experiment
**File:** `figures/fig_gaps.png`  
**Caption:** How far apart the two nodes of an accepted true match are, counted in frames, under three frame-gap window sizes. Variable vehicle speed makes frame-count thresholds inconsistent.

---

## Figure 7 — Candidate Ceiling
**File:** `figures/fig_ceiling.png`  
**Caption:** Share of loop nodes whose true partner is already in the global top-K list, before any geometric check. The ceiling bounds the recall any local verifier can reach given that global short-list.

---

## Summary Table

| # | Filename                        | First appears |
|---|---------------------------------|---------------|
| 1 | fig_graphical_abstract.png      | Opening       |
| 2 | fig_pipeline.png                | Sec. II       |
| 3 | fig_rules.png                   | Sec. III      |
| 4 | fig_auc_configs.png             | Sec. VI       |
| 5 | fig_per_seq.png                 | Sec. VII      |
| 6 | fig_gaps.png                    | Sec. IX       |
| 7 | fig_ceiling.png                 | Sec. X        |
