import numpy as np

from mandseg.conformal import conformal_quantile, coverage, vertex_bound_quantile, voxel_envelope_threshold


def test_split_conformal_marginal_coverage_on_synthetic_data():
    rng = np.random.default_rng(0)
    alpha, n_cal, n_test, reps = 0.1, 200, 2000, 300
    covs = []
    for _ in range(reps):
        cal = np.abs(rng.standard_t(3, n_cal))
        test = np.abs(rng.standard_t(3, n_test))
        q = conformal_quantile(cal, alpha)
        covs.append(coverage(test, q))
    m = np.mean(covs)
    # theory: 1-alpha <= E[coverage] <= 1-alpha + 1/(n+1)
    assert 1 - alpha - 0.005 <= m <= 1 - alpha + 1 / (n_cal + 1) + 0.005


def test_quantile_edge_cases():
    s = np.arange(1, 10)  # n = 9
    assert conformal_quantile(s, 0.1) == 9  # ceil(10*0.9) = 9
    assert conformal_quantile(s, 0.05) == float("inf")


def test_normalized_vertex_bounds_cover_heteroscedastic_errors():
    rng = np.random.default_rng(1)
    sig_cal, sig_test = rng.uniform(0.2, 3, 5000), rng.uniform(0.2, 3, 5000)
    e_cal, e_test = np.abs(rng.normal(0, sig_cal)), np.abs(rng.normal(0, sig_test))
    q = vertex_bound_quantile(e_cal, sig_cal, 0.1)
    b = q * sig_test
    assert abs(coverage(e_test, b) - 0.9) < 0.02
    # adaptive bounds give roughly uniform coverage across scale bins
    hi = sig_test > 2
    assert abs(coverage(e_test[hi], b[hi]) - 0.9) < 0.04


def test_voxel_envelope_threshold():
    rng = np.random.default_rng(2)
    p_bone_cal, p_bone_test = rng.beta(5, 1, 20000), rng.beta(5, 1, 20000)
    t = voxel_envelope_threshold(p_bone_cal, 0.05)
    assert abs(np.mean(p_bone_test >= t) - 0.95) < 0.01
