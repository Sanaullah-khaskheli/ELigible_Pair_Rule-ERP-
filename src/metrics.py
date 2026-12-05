"""
Evaluation metrics for the Eligible-Pair Rule experiments.

Metrics:
  - Area A: AUC under recall curve in [84%, 100%] precision band
  - R_P100 : zero-false-positive recall (recall at 100% precision)
  - tau_P100: similarity threshold that achieves 100% precision
"""
import numpy as np

# NumPy 2.0 compatibility
_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def precision_recall_curve(sim: np.ndarray, gt: np.ndarray):
    """
    Compute precision-recall curve by thresholding the similarity matrix.

    Parameters
    ----------
    sim : (N, M) float array  — similarity between query rows and db columns
    gt  : (N, M) bool  array  — True where the pair is a true positive

    Returns
    -------
    precisions, recalls : 1-D arrays sorted by descending threshold
    thresholds          : corresponding threshold values
    """
    scores = sim.ravel()
    labels = gt.ravel().astype(bool)

    order = np.argsort(scores)[::-1]
    scores = scores[order]
    labels = labels[order]

    tp = np.cumsum(labels)
    fp = np.cumsum(~labels)
    n_pos = labels.sum()

    precisions = tp / (tp + fp)
    recalls = tp / max(n_pos, 1)
    thresholds = scores

    return precisions, recalls, thresholds


def area_a(precisions: np.ndarray, recalls: np.ndarray,
           p_low: float = 0.84) -> float:
    """
    Area A metric: AUC of the recall curve in the [p_low, 1.0] precision band.

    The result is normalised to [0, 1] by the width of the band (1 - p_low).
    """
    mask = precisions >= p_low
    if mask.sum() < 2:
        return 0.0
    r = recalls[mask]
    p = precisions[mask]
    # Sort by precision ascending for trapz
    order = np.argsort(p)
    p, r = p[order], r[order]
    auc = float(_trapz(r, p))
    band = 1.0 - p_low
    return round(auc / band, 4)


def zero_fp_recall(precisions: np.ndarray, recalls: np.ndarray,
                   thresholds: np.ndarray):
    """
    Return (R_P100, tau_P100):
      R_P100   — maximum recall achieved while precision == 1.0
      tau_P100 — corresponding similarity threshold
    """
    mask = precisions >= 1.0
    if mask.sum() == 0:
        return 0.0, float(thresholds[0]) if len(thresholds) else 1.0
    idx = np.where(mask)[0]
    best = idx[np.argmax(recalls[idx])]
    return round(float(recalls[best]) * 100, 2), round(float(thresholds[best]), 4)


def evaluate(sim: np.ndarray, gt: np.ndarray) -> dict:
    """
    Full evaluation: returns dict with AUC, R_P100, tau_P100.
    loop_nodes = number of query nodes that have at least one positive.
    """
    n_pos_per_query = gt.sum(axis=1)
    loop_nodes = int((n_pos_per_query > 0).sum())

    if loop_nodes == 0:
        return {"loop_nodes": 0, "AUC": 0.0, "R_P100": 0.0, "tau_P100": 1.0}

    # Keep only queries that have at least one positive
    has_pos = n_pos_per_query > 0
    sim_q = sim[has_pos]
    gt_q = gt[has_pos]

    prec, rec, thr = precision_recall_curve(sim_q, gt_q)
    auc = area_a(prec, rec)
    r100, tau = zero_fp_recall(prec, rec, thr)

    return {"loop_nodes": loop_nodes, "AUC": auc, "R_P100": r100, "tau_P100": tau}
