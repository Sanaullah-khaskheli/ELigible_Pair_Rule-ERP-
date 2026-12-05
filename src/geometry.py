"""
Spatial geometry utilities for the Eligible-Pair Rule experiments.
"""
import numpy as np


def dist_matrix(xy: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance matrix. xy: (N, 2)."""
    diff = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def gt_matrix(xy: np.ndarray, thresh_m: float = 20.0) -> np.ndarray:
    """Boolean ground-truth matrix: True where distance < thresh_m."""
    D = dist_matrix(xy)
    np.fill_diagonal(D, np.inf)
    return D < thresh_m


def xy_from_poses(pose_file: str) -> np.ndarray:
    """
    Load KITTI-format pose file (N x 12 matrix rows).
    Returns (N, 2) array of [x, z] translation coordinates.
    """
    poses = np.loadtxt(pose_file)
    return poses[:, [3, 7]]


def xy_from_poses_npy(npy_file: str) -> np.ndarray:
    """Load poses from pre-saved .npy file (shape N×12 or N×2)."""
    poses = np.load(npy_file)
    if poses.ndim == 2 and poses.shape[1] == 12:
        return poses[:, [3, 7]]
    return poses[:, :2]


def xy_from_gps_txt(gps_file: str) -> np.ndarray:
    """
    Load GPS from a text file (first two columns: lat, lon or easting, northing).
    Auto-detects lat/lon degrees (column max <= 90) and converts to metres
    relative to centroid using a local flat-Earth approximation.
    """
    data = np.loadtxt(gps_file)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    xy = data[:, :2]
    if np.abs(xy[:, 0]).max() <= 90:
        lat0 = np.radians(xy[:, 0].mean())
        lat_m = (xy[:, 0] - xy[:, 0].mean()) * 111_132.0
        lon_m = (xy[:, 1] - xy[:, 1].mean()) * 111_132.0 * np.cos(lat0)
        xy = np.stack([lat_m, lon_m], axis=1)
        span = (np.ptp(lat_m), np.ptp(lon_m))
        print(f"  [GPS→m] span {span[0]:.1f} m × {span[1]:.1f} m")
    return xy


def parse_gps_fname(fpath: str) -> tuple:
    """
    Parse GPS coordinates encoded in SVOX/St-Lucia filenames:
    format: ...<anything>@EASTING@NORTHING@...
    Returns (easting, northing) as floats.
    """
    import os
    parts = os.path.basename(fpath).split("@")
    return float(parts[1]), float(parts[2])
