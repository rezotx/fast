"""Reversible MLE builder compatible with enspara 0.3.1."""

from __future__ import annotations

from contextlib import contextmanager
import warnings

import numpy as np
from enspara import exception
from enspara.msm import builders

if not hasattr(builders, "_prinz_mle_py"):
    raise ImportError("fast.msm_gen.mle requires enspara.msm.builders._prinz_mle_py")


def _prinz_mle(counts, tol=1e-10, max_iter=10**5):
    """Fit a reversible transition matrix without exact float assertions."""
    counts = np.asarray(counts, dtype=float).copy()
    symmetric_counts = counts + counts.T

    symmetric_row_sums = symmetric_counts.sum(axis=1)
    count_row_sums = counts.sum(axis=1)
    triangle_rows, triangle_columns = np.triu_indices(len(counts), k=1)

    assert np.all(symmetric_row_sums > 0)
    assert np.all(count_row_sums > 0)

    previous_log_likelihood = 0
    iteration = 0
    for iteration in range(max_iter):
        log_likelihood = 0

        # Update diagonal entries and their row sums.
        for row in range(len(counts)):
            previous_value = symmetric_counts[row, row]
            denominator = count_row_sums[row] - counts[row, row]
            if denominator > 0:
                symmetric_counts[row, row] = (
                    counts[row, row]
                    * (symmetric_row_sums[row] - symmetric_counts[row, row])
                    / denominator
                )
            symmetric_row_sums[row] += symmetric_counts[row, row] - previous_value
            if symmetric_counts[row, row] > 0:
                log_likelihood += counts[row, row] * np.log(
                    symmetric_counts[row, row] / symmetric_row_sums[row]
                )

        # Update every off-diagonal pair in one vectorized sweep.
        previous_values = symmetric_counts[triangle_rows, triangle_columns]
        forward_counts = counts[triangle_rows, triangle_columns]
        reverse_counts = counts[triangle_columns, triangle_rows]
        pair_counts = forward_counts + reverse_counts
        row_sums = symmetric_row_sums[triangle_rows]
        column_sums = symmetric_row_sums[triangle_columns]

        quadratic = (count_row_sums[triangle_rows] - forward_counts) + (
            count_row_sums[triangle_columns] - reverse_counts
        )
        linear = (
            count_row_sums[triangle_rows] * (column_sums - previous_values)
            + count_row_sums[triangle_columns] * (row_sums - previous_values)
            - pair_counts * (row_sums + column_sums - 2 * previous_values)
        )
        constant = (
            -pair_counts
            * (row_sums - previous_values)
            * (column_sums - previous_values)
        )
        assert np.all(constant <= 0)

        values = previous_values.copy()
        nonzero_quadratic = quadratic != 0
        discriminant = (
            linear[nonzero_quadratic] ** 2
            - 4 * quadratic[nonzero_quadratic] * constant[nonzero_quadratic]
        )
        values[nonzero_quadratic] = (
            -linear[nonzero_quadratic] + np.sqrt(discriminant)
        ) / (2 * quadratic[nonzero_quadratic])

        deltas = values - previous_values
        np.add.at(symmetric_row_sums, triangle_rows, deltas)
        np.add.at(symmetric_row_sums, triangle_columns, deltas)
        symmetric_counts[triangle_rows, triangle_columns] = values
        symmetric_counts[triangle_columns, triangle_rows] = values

        positive_values = values > 0
        if np.any(positive_values):
            rows = triangle_rows[positive_values]
            columns = triangle_columns[positive_values]
            pair_values = values[positive_values]
            log_likelihood += np.sum(
                counts[rows, columns] * np.log(pair_values) / symmetric_row_sums[rows]
                + counts[columns, rows]
                * np.log(pair_values)
                / symmetric_row_sums[columns]
            )

        if abs(log_likelihood - previous_log_likelihood) <= tol:
            break
        previous_log_likelihood = log_likelihood

    if iteration == max_iter - 1:
        warnings.warn(
            f"Prinz MLE did not converge after {iteration} iterations.",
            category=exception.ConvergenceWarning,
        )

    transition_probabilities = symmetric_counts / symmetric_counts.sum(axis=-1).reshape(
        len(symmetric_counts), 1
    )
    equilibrium_probabilities = symmetric_row_sums / symmetric_row_sums.sum()[..., None]

    assert np.allclose(transition_probabilities.sum(axis=1), 1.0)
    assert np.allclose(equilibrium_probabilities.sum(), 1.0)
    return transition_probabilities, equilibrium_probabilities


@contextmanager
def _use_fixed_prinz_mle():
    """Install the fixed estimator only while enspara's wrapper calls it."""
    original = builders._prinz_mle_py
    builders._prinz_mle_py = _prinz_mle
    try:
        yield
    finally:
        builders._prinz_mle_py = original


def mle(counts, prior_counts=None, calculate_eq_probs=True):
    """Run enspara's MLE wrapper with corrected floating-point checks."""
    with _use_fixed_prinz_mle():
        return builders.mle(
            counts,
            prior_counts=prior_counts,
            calculate_eq_probs=calculate_eq_probs,
        )
