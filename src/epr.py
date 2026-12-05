"""
Eligible-Pair Rule (EPR) masks.

Each function takes the similarity matrix S (N×N or N×M) and position
arrays xy (N×2) or (db: M×2, query: N×2) and returns a boolean mask
of the same shape.  True = the pair is *eligible* (not excluded).

Variants implemented
--------------------
E_adj          adjacent-frame exclusion (single-sequence)
E_frm(delta)   frame-gap exclusion: exclude |i-j| < delta
E_rte(Lambda)  route-gap exclusion: exclude pairs where the path
               distance between i and j (along the recorded route)
               is shorter than Lambda metres
E_causal       online / causal: query frame i may only match db frame j < i
"""
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _route_dist_matrix(xy: np.ndarray) -> np.ndarray:
    """
    Cumulative arc-length distance along the route.
    path_dist[i, j] = sum of segment lengths between frame i and frame j.
    """
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)       # (N-1,)
    cum = np.concatenate([[0.0], np.cumsum(seg)])            # (N,)
    return np.abs(cum[:, None] - cum[None, :])               # (N, N)


# ---------------------------------------------------------------------------
# Single-sequence masks  (symmetric, N×N)
# ---------------------------------------------------------------------------

def mask_adj(N: int) -> np.ndarray:
    """E_adj: exclude the diagonal (self-match only)."""
    m = np.ones((N, N), dtype=bool)
    np.fill_diagonal(m, False)
    return m


def mask_frm(N: int, delta: int) -> np.ndarray:
    """E_frm(delta): exclude |i - j| < delta."""
    idx = np.arange(N)
    return np.abs(idx[:, None] - idx[None, :]) >= delta


def mask_rte_offline(xy: np.ndarray, Lambda: float) -> np.ndarray:
    """
    E_rte(Lambda) offline: exclude pairs whose route-arc distance < Lambda.
    """
    D = _route_dist_matrix(xy)
    m = D >= Lambda
    np.fill_diagonal(m, False)
    return m


def mask_rte_online(xy: np.ndarray, Lambda: float) -> np.ndarray:
    """
    E_rte(Lambda) online / causal (E^<):
    query i may only retrieve database frame j where j < i AND
    route distance from j to i >= Lambda.
    """
    N = len(xy)
    D = _route_dist_matrix(xy)
    idx = np.arange(N)
    causal = idx[None, :] < idx[:, None]        # j < i
    far = D >= Lambda
    return causal & far


# ---------------------------------------------------------------------------
# Cross-condition masks  (N_q × N_db  or symmetric)
# ---------------------------------------------------------------------------

def mask_cross_adj(N_q: int, N_db: int) -> np.ndarray:
    """
    For cross-condition retrieval (query set vs gallery), there are no
    adjacent frames to exclude — both sequences are independent.
    Returns all-True mask of shape (N_q, N_db).
    """
    return np.ones((N_q, N_db), dtype=bool)


def mask_cross_rte_offline(xy_db: np.ndarray, xy_q: np.ndarray,
                            Lambda: float) -> np.ndarray:
    """
    Route-gap exclusion for cross-condition retrieval (offline mode).
    For each query frame q_i, exclude database frames d_j whose
    route-arc distance from d_j to the nearest gallery point within
    Lambda metres of q_i is less than Lambda.

    Practical implementation: build route distance on the gallery;
    for each query q_i find its nearest gallery match by GPS,
    then exclude gallery frames within Lambda along the gallery route.
    """
    # Pairwise GPS distances between queries and gallery
    gps_dist = np.linalg.norm(
        xy_q[:, None, :] - xy_db[None, :, :], axis=-1)  # (N_q, N_db)

    # Route distance along gallery
    route_db = _route_dist_matrix(xy_db)                # (N_db, N_db)

    N_q, N_db = gps_dist.shape
    mask = np.ones((N_q, N_db), dtype=bool)

    for i in range(N_q):
        # Nearest gallery frame to this query
        near = int(np.argmin(gps_dist[i]))
        # Exclude gallery frames within Lambda of that nearest frame
        mask[i] = route_db[near] >= Lambda

    return mask


def mask_cross_rte_online(xy_db: np.ndarray, xy_q: np.ndarray,
                           Lambda: float) -> np.ndarray:
    """
    Route-gap exclusion for cross-condition retrieval (online/causal).
    Query frame i may only match gallery frames j where j appears
    *before* the gallery position corresponding to query frame i,
    AND the route distance is >= Lambda.
    """
    gps_dist = np.linalg.norm(
        xy_q[:, None, :] - xy_db[None, :, :], axis=-1)
    route_db = _route_dist_matrix(xy_db)

    N_q, N_db = gps_dist.shape
    mask = np.zeros((N_q, N_db), dtype=bool)

    for i in range(N_q):
        near = int(np.argmin(gps_dist[i]))
        j_idx = np.arange(N_db)
        causal = j_idx < near
        far = route_db[near] >= Lambda
        mask[i] = causal & far

    return mask
