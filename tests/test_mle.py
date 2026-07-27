import numpy as np
import scipy.sparse
from enspara.msm import builders

from fast.msm_gen.mle import mle

COUNTS = np.array(
    [
        [10.0, 2.0, 0.0],
        [1.0, 8.0, 3.0],
        [0.0, 2.0, 6.0],
    ]
)


def test_mle_relaxes_enspara_float_assertions() -> None:
    original = builders._prinz_mle_py

    counts, transition_probabilities, equilibrium_probabilities = mle(COUNTS)

    np.testing.assert_array_equal(counts, COUNTS)
    np.testing.assert_allclose(transition_probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(equilibrium_probabilities.sum(), 1.0)
    assert builders._prinz_mle_py is original


def test_mle_preserves_sparse_prior_count_behavior() -> None:
    prior_counts = np.full_like(COUNTS, 0.1)
    dense = mle(COUNTS, prior_counts=prior_counts)
    sparse = mle(
        scipy.sparse.csr_matrix(COUNTS),
        prior_counts=scipy.sparse.csr_matrix(prior_counts),
    )

    assert scipy.sparse.issparse(sparse[0])
    assert scipy.sparse.issparse(sparse[1])
    np.testing.assert_allclose(sparse[0].toarray(), dense[0])
    np.testing.assert_allclose(sparse[1].toarray(), dense[1])
    np.testing.assert_allclose(sparse[2], dense[2])
