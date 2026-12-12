import numpy as np
import pytest

from scripts.phase6_propensity import balance_row, effective_size, ett_weights, fit_logistic, logistic_probabilities, separation_certificate


def test_unpenalized_fit_matches_known_group_logits():
    x = np.column_stack((np.ones(8), np.repeat([0., 1.], 4)))
    treated = np.array([True, False, False, False, True, True, True, False])
    beta, iterations, loss, score, info = fit_logistic(x, treated)
    assert logistic_probabilities(x @ beta) == pytest.approx(np.repeat([.25, .75], 4))
    assert iterations > 0 and score <= 1e-10 and np.all(np.linalg.eigvalsh(info) > 0)
    assert separation_certificate(x, treated, x @ beta)[0]


def test_separation_certificate_rejects_complete_and_quasi_separation():
    x = np.column_stack((np.ones(4), [-1., 0., 0., 1.]))
    assert not separation_certificate(x, np.array([False, False, True, True]), np.zeros(4))[0]
    x[:, 1] = [-2., -1., 1., 2.]
    assert not separation_certificate(x, np.array([False, False, True, True]), np.zeros(4))[0]


def test_ett_weights_and_effective_size():
    assert ett_weights(np.array([True, False, False]), np.log([99., .25, 4.])) == pytest.approx([1., .25, 4.])
    assert effective_size(np.array([1., 3.])) == pytest.approx(1.6)
    assert effective_size(np.ones(4)) == pytest.approx(4)


def test_balance_reuses_pretreatment_pooled_scale_after_weighting():
    row = balance_row("x", np.array([1., 3., 0., 2.]), np.array([True, True, False, False]), np.array([1., 1., 1., 3.]))
    assert row[1:] == pytest.approx((2., 1., 1.5, 1/np.sqrt(2), .5/np.sqrt(2)))
