import numpy as np

from mandseg.mesh import extract_mesh, point_to_surface_distance, sample_volume


def _sphere(shape, spacing, center_mm, r_mm):
    zz, yy, xx = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, spacing)], indexing="ij")
    d = np.sqrt((zz - center_mm[0]) ** 2 + (yy - center_mm[1]) ** 2 + (xx - center_mm[2]) ** 2)
    return d, (d <= r_mm).astype(np.float32)


def test_mesh_is_in_mm_and_watertight():
    spacing = (2.5, 0.8, 1.0)  # anisotropic like head-and-neck CT
    origin = (-100.0, 20.0, -50.0)  # (z, y, x) mm
    r = 15.0
    d, m = _sphere((30, 80, 70), spacing, (37.5, 32.0, 35.0), r)
    vol_true = 4 / 3 * np.pi * r**3
    # binary mask: staircase on the 2.5 mm axis loses a few % of volume
    mesh_bin = extract_mesh(m, spacing, origin, smooth_iters=10)
    assert mesh_bin.is_watertight
    assert abs(mesh_bin.volume - vol_true) / vol_true < 0.10
    # soft (probability-like) field with its 0.5 level exactly at r: near-exact geometry
    soft = np.clip(r - d + 0.5, 0, 1)
    mesh = extract_mesh(soft, spacing, origin, smooth_iters=10)
    assert mesh.is_watertight
    assert abs(mesh.volume - vol_true) / vol_true < 0.02
    # centre in patient (x, y, z) mm = origin + centre offset
    c = mesh.vertices.mean(0)
    np.testing.assert_allclose(c, [-50 + 35.0, 20 + 32.0, -100 + 37.5], atol=0.6)
    radii = np.linalg.norm(mesh.vertices - c, axis=1)
    assert abs(np.median(radii) - r) < 0.8


def test_point_to_surface_distance_and_sampling():
    spacing = (1.0, 1.0, 1.0)
    origin = (0.0, 0.0, 0.0)
    d, m = _sphere((50, 50, 50), spacing, (25, 25, 25), 10.0)
    mesh = extract_mesh(m, spacing, origin, smooth_iters=0)
    pts = np.array([[25 + 14.0, 25, 25], [25, 25 + 10.0, 25]])  # (x, y, z)
    dist = point_to_surface_distance(pts, mesh)
    np.testing.assert_allclose(dist, [4.0, 0.0], atol=0.6)
    # sample_volume uses (x, y, z) mm -> (z, y, x) voxel mapping
    vals = sample_volume(d, np.array([[25.0, 25.0, 35.0]]), spacing, origin)
    np.testing.assert_allclose(vals, [10.0], atol=1e-4)
