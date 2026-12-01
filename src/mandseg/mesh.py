"""Surface extraction in physical millimetres and per-vertex sampling of voxel maps."""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure


def extract_mesh(volume: np.ndarray, spacing, origin, level: float = 0.5,
                 smooth_iters: int = 10, keep_largest: bool = True) -> trimesh.Trimesh:
    """Marching cubes on `volume` (z, y, x) -> mesh with vertices in patient mm (x, y, z order).

    The volume is zero-padded by one voxel so the surface is closed, then lightly
    smoothed with a Taubin filter (approximately volume preserving).
    """
    vol = np.pad(volume.astype(np.float32), 1, mode="constant", constant_values=0)
    verts, faces, _, _ = measure.marching_cubes(vol, level=level, spacing=tuple(float(s) for s in spacing))
    verts = verts - np.asarray(spacing)[None, :]  # undo padding offset
    verts = verts + np.asarray(origin)[None, :]
    verts_xyz = verts[:, ::-1].copy()  # (z,y,x) -> (x,y,z)
    faces = faces[:, ::-1].copy()  # keep outward orientation after the axis swap
    # (trimesh Taubin: nu is given as a positive number; odd passes inflate)
    m = trimesh.Trimesh(verts_xyz, faces, process=True)
    if keep_largest:
        comps = m.split(only_watertight=False)
        if len(comps) > 1:
            m = max(comps, key=lambda c: len(c.faces))
    if smooth_iters > 0:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=smooth_iters)
    m.fix_normals()
    return m


def world_to_voxel(points_xyz: np.ndarray, spacing, origin) -> np.ndarray:
    """Patient mm (x, y, z) -> continuous voxel index (z, y, x)."""
    zyx = points_xyz[:, ::-1]
    return (zyx - np.asarray(origin)[None, :]) / np.asarray(spacing)[None, :]


def sample_volume(volume: np.ndarray, points_xyz: np.ndarray, spacing, origin) -> np.ndarray:
    idx = world_to_voxel(points_xyz, spacing, origin).T
    return ndimage.map_coordinates(volume.astype(np.float32), idx, order=1, mode="nearest")


def smooth_mm(volume: np.ndarray, spacing, sigma_mm: float) -> np.ndarray:
    return ndimage.gaussian_filter(volume.astype(np.float32), sigma=[sigma_mm / s for s in spacing])


def surface_kdtree(ref: trimesh.Trimesh, max_edge_mm: float = 0.4) -> cKDTree:
    """KD-tree on the reference surface subdivided so that no edge is longer than
    `max_edge_mm`; nearest-vertex distance then over-estimates the true point-to-surface
    distance by less than max_edge_mm / 2."""
    v, _ = trimesh.remesh.subdivide_to_size(ref.vertices, ref.faces, max_edge=max_edge_mm, max_iter=20)
    return cKDTree(v)


def point_to_surface_distance(points: np.ndarray, ref: trimesh.Trimesh, max_edge_mm: float = 0.4) -> np.ndarray:
    """Unsigned distance (mm) from points to a reference mesh."""
    return surface_kdtree(ref, max_edge_mm).query(points, workers=-1)[0]


def save_colored_ply(mesh: trimesh.Trimesh, values: np.ndarray, path, vmin=None, vmax=None, cmap="viridis"):
    import matplotlib

    vmin = np.nanmin(values) if vmin is None else vmin
    vmax = np.nanmax(values) if vmax is None else vmax
    c = matplotlib.colormaps[cmap](np.clip((values - vmin) / (vmax - vmin + 1e-12), 0, 1))
    m = mesh.copy()
    m.visual.vertex_colors = (c * 255).astype(np.uint8)
    m.export(path)
