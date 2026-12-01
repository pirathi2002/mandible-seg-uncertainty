import numpy as np

from mandseg.metrics import auroc, dice, hd95_assd, largest_component


def _ball(shape, spacing, r):
    g = np.meshgrid(*[(np.arange(n) - n // 2) * s for n, s in zip(shape, spacing)], indexing="ij")
    return np.sqrt(sum(x**2 for x in g)) <= r


def test_surface_distance_in_mm_with_anisotropic_spacing():
    spacing = (2.0, 0.5, 0.5)
    a = _ball((40, 160, 160), spacing, 20.0)
    b = _ball((40, 160, 160), spacing, 23.0)
    hd95, assd = hd95_assd(a, b, spacing)
    assert 2.0 < assd < 4.0  # true radial gap is 3 mm
    assert 2.5 < hd95 < 4.5
    assert dice(a, a) == 1.0


def test_largest_component_and_auroc():
    m = np.zeros((10, 10, 10), bool)
    m[1:4, 1:4, 1:4] = True
    m[7, 7, 7] = True
    assert largest_component(m).sum() == 27
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
