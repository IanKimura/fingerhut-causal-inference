import numpy as np

from scripts.phase6_refinements import design_matrix, failed_covariates, indicator_support


def test_candidate_terms_and_scaling_preserve_approved_specification():
    raw = np.array([
        [60., 0, 0, 0, 3, 65], [90., 1, 0, 1, 0, 100],
        [150., 2, 1, 2, 1, 180], [230., 4, 2, 0, 4, 280],
    ])
    m0, m1, m2 = [design_matrix(raw, model) for model in ("M0", "M1", "M2")]
    assert [x.shape[1] for x in (m0,m1,m2)] == [7,9,11]
    np.testing.assert_allclose(m1[:, :7], m0)
    np.testing.assert_allclose(m2[:, :9], m1)
    expected = (raw[:, [3,4]] == 0).astype(float)
    np.testing.assert_allclose(m1[:, -2:], (expected-expected.mean(0))/expected.std(0))
    squared = raw[:, [0,4]]**2
    np.testing.assert_allclose(m2[:, -2:], (squared-squared.mean(0))/squared.std(0))


def test_gate_uses_strict_approved_threshold_for_original_covariates():
    rows = [("shopping_recency", -.099999), ("promotion_count", .1),
            ("observed_tenure", -.100001), ("catalog_count = 0", .3)]
    assert failed_covariates(rows) == ["promotion_count", "observed_tenure"]


def test_indicator_support_flags_a_one_sided_direction_only_when_in_model():
    raw = np.ones((4, 6))
    raw[[0, 2], 3] = 0
    raw[[2, 3], 4] = 0
    treated = np.array([True, True, False, False])
    assert indicator_support(raw, treated, "M0") == []
    assert indicator_support(raw, treated, "M2") == [
        ("catalog_count = 0", 1, 1, False),
        ("promotion_count = 0", 0, 2, True),
    ]
