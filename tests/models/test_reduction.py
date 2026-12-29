# SPDX-License-Identifier: BSD-3-Clause
"""Array kernels retain the release modules' reduction policies."""

import warnings

import numpy as np
import pytest

import modacor.models.reduction as reduction_module
from modacor.dataclasses.basedata import BaseData
from modacor.dataclasses.databundle import DataBundle
from modacor.models.reduction import (
    axis_count,
    axis_scatter_moments,
    bin_domain,
    dense_positions,
    effective_values_and_weights,
    group_observations,
    grouped_mean,
    grouped_scatter_statistics,
    grouped_uncertainties,
    grouped_weights,
    lookup_table_fits,
    scalar_weight_reduction,
    weighted_axis_reduction,
)
from modacor.modules import IndexedAverager, ReduceDimensionality


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("nan_policy", ["omit", "propagate"])
@pytest.mark.parametrize("scalar_weight", [0.0, 2.0, np.nan])
def test_scalar_kernel_matches_module_boundary(reduction, nan_policy, scalar_weight):
    data = BaseData(
        np.array([[1.0, np.nan, 3.0], [2.0, 4.0, 8.0]]), "count", uncertainties={"measured": 0.1}, weights=scalar_weight
    )
    nominal, components, weights = scalar_weight_reduction(
        data.signal, data.uncertainties, axis=0, nan_policy=nan_policy, reduction=reduction, scalar_weight=scalar_weight
    )
    expected = ReduceDimensionality._scalar_weight_reduction(
        bd=data, axis=0, nan_policy=nan_policy, reduction=reduction, scalar_weight=scalar_weight
    )
    np.testing.assert_allclose(nominal, expected.signal, rtol=1e-12, atol=0, equal_nan=True)
    np.testing.assert_allclose(
        components["measured"], expected.uncertainties["measured"], rtol=1e-12, atol=0, equal_nan=True
    )
    np.testing.assert_allclose(weights, expected.weights, rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("nan_policy", ["omit", "propagate"])
@pytest.mark.parametrize("mask", [None, np.array([[True, False, False], [False, False, False]])])
def test_weighted_kernel_matches_module_and_release_formula(reduction, nan_policy, mask):
    x = np.array([[1.0, np.nan, 3.0], [2.0, 4.0, 8.0]])
    w = np.array([[1.0], [2.0]])
    data = BaseData(x, "count", uncertainties={"measured": 0.1}, weights=w)
    nominal, components, _ = weighted_axis_reduction(
        x,
        data.uncertainties,
        w,
        axis=0,
        use_weights=True,
        nan_policy=nan_policy,
        reduction=reduction,
        exclusion_mask=mask,
    )
    expected = ReduceDimensionality._weighted_mean_with_uncertainty(
        data, 0, True, nan_policy, reduction=reduction, exclusion_mask=mask
    )
    np.testing.assert_allclose(nominal, expected.signal, rtol=1e-12, atol=0, equal_nan=True)
    np.testing.assert_allclose(
        components["measured"], expected.uncertainties["measured"], rtol=1e-12, atol=0, equal_nan=True
    )
    selected = np.zeros(x.shape, bool) if mask is None else mask.copy()
    if nan_policy == "omit":
        selected |= np.isnan(x)
    weff = np.where(selected, 0.0, np.broadcast_to(w, x.shape))
    xeff = np.where(selected, 0.0, x)
    denominator = np.where(np.sum(weff, axis=0) == 0.0, np.nan, np.sum(weff, axis=0)) if reduction == "mean" else 1.0
    np.testing.assert_allclose(nominal, np.sum(weff * xeff, axis=0) / denominator, rtol=1e-12, atol=0, equal_nan=True)


def test_effective_values_and_scatter_moments_keep_zero_weight_policy():
    x, w, mask = effective_values_and_weights(
        signal=np.array([[1.0, np.nan], [3.0, 8.0]]),
        weights=np.array([[1.0], [2.0]]),
        use_weights=True,
        nan_policy="omit",
        exclusion_mask=None,
    )
    np.testing.assert_allclose(x, [[1.0, 0.0], [3.0, 8.0]], rtol=1e-12, atol=0)
    np.testing.assert_allclose(w, [[1.0, 0.0], [2.0, 2.0]], rtol=1e-12, atol=0)
    assert mask[0, 1]
    sum_w, sum_w2, scatter = axis_scatter_moments(x, w, axis=0)
    np.testing.assert_allclose(sum_w, [3.0, 2.0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(sum_w2, [5.0, 4.0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(scatter, [8 / 3, 0.0], rtol=1e-12, atol=0)
    assert axis_count(x.shape, None) == 4
    assert axis_count(x.shape, (0, -1)) == 4
    assert axis_count(x.shape, -1) == 2


def test_grouped_kernels_match_module_outputs_and_release_moments():
    x = np.array([1.0, 3.0, 2.0, 6.0])
    indices = np.array([0, 0, 1, 1])
    weights = np.array([1.0, 2.0, 0.0, 1.0])
    grouped = group_observations(indices, x, None, weights, np.ones(4, bool))
    means = grouped_mean(grouped.values, grouped.dense_indices, grouped.weights, grouped.sum_weights)
    components = grouped_uncertainties(
        {"measured": np.full(4, 0.1)},
        dense_indices=grouped.dense_indices,
        weights=grouped.weights,
        sum_weights=grouped.sum_weights,
    )
    sem, std = grouped_scatter_statistics(
        grouped.values, means, grouped.dense_indices, grouped.weights, grouped.sum_weights, grouped.sum_squared_weights
    )
    np.testing.assert_allclose(means, [7 / 3, 6.0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(components["measured"], [0.1 * np.sqrt(5) / 3, 0.1], rtol=1e-12, atol=0)
    np.testing.assert_allclose(std, [np.sqrt(8 / 9), np.nan], rtol=1e-12, atol=0, equal_nan=True)
    np.testing.assert_allclose(sem, [np.sqrt(40 / 81), np.nan], rtol=1e-12, atol=0, equal_nan=True)
    bundle = DataBundle(
        signal=BaseData(x, "count", {"measured": 0.1}, weights=weights), bin_index=BaseData(indices, "")
    )
    result = IndexedAverager(configuration={"axis_key": None})._reduce_bundle(bundle)["signal"]
    np.testing.assert_allclose(means, result.signal, rtol=1e-12, atol=0)
    for key, expected in [("measured", components["measured"]), ("SEM", sem), ("STD", std)]:
        np.testing.assert_allclose(expected, result.uncertainties[key], rtol=1e-12, atol=0, equal_nan=True)


def test_inverse_variance_weight_kernel():
    weights, valid = grouped_weights(
        (4,), np.ones(4, bool), value_weights=np.array([1.0, 2.0, 0.0, 1.0]), sigma=np.array([1.0, 2.0, 0.0, np.nan])
    )
    np.testing.assert_allclose(weights, [1.0, 0.5, 0.0, 1.0], rtol=1e-12, atol=0)
    assert valid.tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="negative"):
        grouped_weights((1,), np.ones(1, bool), value_weights=np.array([-1.0]))


def _reference_grouping(indices, values, weights, valid):
    """The grouping before the lookup-table kernel (np.unique, np.isin, np.searchsorted), as the reference."""
    contributing = valid & (weights > 0.0)
    if not np.any(contributing):
        raise ValueError("IndexedAverager: no valid observations with positive weight remain.")
    populated = np.unique(indices[contributing])
    selection = valid & np.isin(indices, populated)
    dense = np.searchsorted(populated, indices[selection])
    sum_w = np.bincount(dense, weights=weights[selection], minlength=populated.size)
    sum_w2 = np.bincount(dense, weights=weights[selection] ** 2, minlength=populated.size)
    return populated, selection, dense, sum_w, sum_w2, values[selection]


def _random_case(rng, n, max_id, sparse):
    ids = rng.integers(-2, max_id, n)
    if sparse:
        ids = np.where(ids >= 0, ids * 1000 + 7, ids)
    values = rng.normal(size=n)
    values[rng.random(n) < 0.05] = np.nan
    weights = rng.random(n)
    weights[rng.random(n) < 0.2] = 0.0
    valid = (ids >= 0) & np.isfinite(values) & (rng.random(n) > 0.3)
    return ids.astype(np.int64), values, weights, valid


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("force_fallback", [False, True])
def test_lookup_kernel_matches_reference_grouping(monkeypatch, sparse, force_fallback):
    if force_fallback:
        monkeypatch.setattr(reduction_module, "lookup_table_fits", lambda *_: False)
    rng = np.random.default_rng(20261229)
    for case in range(250):
        ids, values, weights, valid = _random_case(rng, int(rng.integers(1, 60)), int(rng.integers(1, 12)), sparse)
        try:
            expected = _reference_grouping(ids, values, weights, valid)
        except ValueError as exc:
            with pytest.raises(ValueError, match=str(exc)):
                group_observations(ids, values, None, weights, valid)
            continue
        grouped = group_observations(ids, values, None, weights, valid)
        populated, selection, dense, sum_w, sum_w2, selected_values = expected
        np.testing.assert_array_equal(grouped.bin_ids, populated, err_msg=f"case {case}")
        np.testing.assert_array_equal(grouped.selection, selection)
        np.testing.assert_array_equal(grouped.dense_indices, dense)
        np.testing.assert_array_equal(grouped.sum_weights, sum_w)
        np.testing.assert_array_equal(grouped.sum_squared_weights, sum_w2)
        np.testing.assert_array_equal(grouped.values, selected_values)


def test_lookup_kernel_takes_the_fallback_beyond_its_allocation_bound():
    n = 10
    ids = np.array([0, 5, 2**40, 2**40, 5, 3, 0, 2**40 + 1, 7, 2**40], dtype=np.int64)
    assert not lookup_table_fits(2**40 + 2, n)
    grouped = group_observations(ids, np.arange(n, dtype=float), None, np.ones(n), np.ones(n, bool))
    np.testing.assert_array_equal(grouped.bin_ids, [0, 3, 5, 7, 2**40, 2**40 + 1])
    np.testing.assert_array_equal(grouped.dense_indices, [0, 2, 4, 4, 2, 1, 0, 5, 3, 4])
    np.testing.assert_array_equal(bin_domain(ids), grouped.bin_ids)


@pytest.mark.parametrize("force_fallback", [False, True])
def test_dense_positions_mark_ids_outside_the_domain(monkeypatch, force_fallback):
    if force_fallback:
        monkeypatch.setattr(reduction_module, "lookup_table_fits", lambda *_: False)
    domain = np.array([0, 3, 7])
    ids = np.array([7, 0, 3, 1, 8, -1, 3, 100])
    np.testing.assert_array_equal(dense_positions(ids, domain), [2, 0, 1, -1, -1, -1, 1, -1])
    np.testing.assert_array_equal(dense_positions(ids, np.array([], dtype=int)), np.full(8, -1))


def test_bin_domain_keeps_every_nonnegative_id_and_raises_without_one():
    np.testing.assert_array_equal(bin_domain(np.array([[7, -1], [0, 3]])), [0, 3, 7])
    with pytest.raises(ValueError, match="no non-negative bin ID"):
        bin_domain(np.array([-1, -1]))


def test_explicit_domain_keeps_empty_bins_with_nan_results_and_no_warning():
    ids = np.array([0, 0, 3, 3, 7])
    x = np.array([1.0, 3.0, 5.0, 9.0, 2.0])
    weights = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
    valid = np.array([True, True, True, True, False])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grouped = group_observations(ids, x, None, weights, valid, domain=np.array([0, 3, 7]))
        means = grouped_mean(grouped.values, grouped.dense_indices, grouped.weights, grouped.sum_weights)
        sigmas = grouped_uncertainties(
            {"full": np.full(grouped.values.size, 0.1), "shared": np.array([0.2])},
            dense_indices=grouped.dense_indices,
            weights=grouped.weights,
            sum_weights=grouped.sum_weights,
        )
        sem, std = grouped_scatter_statistics(
            grouped.values,
            means,
            grouped.dense_indices,
            grouped.weights,
            grouped.sum_weights,
            grouped.sum_squared_weights,
        )
    np.testing.assert_array_equal(grouped.bin_ids, [0, 3, 7])
    np.testing.assert_array_equal(grouped.sum_weights, [2.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.bincount(grouped.dense_indices, minlength=3), [2, 2, 0])
    np.testing.assert_allclose(means, [2.0, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(sigmas["full"], [0.1 / np.sqrt(2), np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(sigmas["shared"], [0.2 / np.sqrt(2), np.nan, np.nan], equal_nan=True)
    assert np.isnan(sem[1:]).all() and np.isnan(std[1:]).all()
    nothing = group_observations(ids, x, None, np.zeros(5), valid, domain=np.array([0, 3, 7]))
    np.testing.assert_array_equal(nothing.sum_weights, [0.0, 0.0, 0.0])


def test_explicit_domain_must_be_sorted_and_unique():
    with pytest.raises(ValueError, match="sorted, unique"):
        group_observations(np.array([0, 1]), np.ones(2), None, np.ones(2), np.ones(2, bool), domain=np.array([1, 0]))


def test_shared_sigma_matches_its_broadcast_up_to_rounding():
    rng = np.random.default_rng(3)
    dense = rng.integers(0, 5, 400)
    weights = rng.random(400)
    sum_w = np.bincount(dense, weights=weights, minlength=5)
    shared = grouped_uncertainties({"t": np.array([0.37])}, dense_indices=dense, weights=weights, sum_weights=sum_w)
    broadcast = grouped_uncertainties(
        {"t": np.full(400, 0.37)}, dense_indices=dense, weights=weights, sum_weights=sum_w
    )
    np.testing.assert_allclose(shared["t"], broadcast["t"], rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "ids",
    [
        np.array([0, 1, 1, 3], dtype=np.int32),
        np.array([0, 1, 1, 3], dtype=np.uint64),
        np.array([0.0, 1.0, 1.0, 3.0]),
        np.array([0, 1, 1, 3], dtype=object),
        np.array([False, True, True, True]),
        np.array([[0, 9], [1, 9], [1, 9], [3, 9]], dtype=np.int64)[:, 0],
    ],
    ids=["int32", "uint64", "float", "object", "bool", "non-contiguous"],
)
def test_grouping_accepts_the_id_dtypes_it_accepted_before(ids):
    values = np.array([1.0, 2.0, 3.0, 4.0])
    weights = np.ones(4)
    valid = np.ones(4, bool)
    grouped = group_observations(ids, values, None, weights, valid)
    populated, selection, dense, sum_w, sum_w2, _ = _reference_grouping(ids, values, weights, valid)
    np.testing.assert_array_equal(grouped.bin_ids, populated)
    np.testing.assert_array_equal(grouped.selection, selection)
    np.testing.assert_array_equal(grouped.dense_indices, dense)
    np.testing.assert_array_equal(grouped.sum_weights, sum_w)
    np.testing.assert_array_equal(bin_domain(ids), np.unique(ids[ids >= 0]))
    np.testing.assert_array_equal(dense_positions(ids, populated), dense)


def test_negative_ids_marked_valid_group_as_before():
    ids = np.array([-3, 0, -3, 2, 2])
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    weights = np.ones(5)
    valid = np.ones(5, bool)
    grouped = group_observations(ids, values, None, weights, valid)
    populated, selection, dense, sum_w, _, _ = _reference_grouping(ids, values, weights, valid)
    np.testing.assert_array_equal(grouped.bin_ids, populated)
    np.testing.assert_array_equal(grouped.dense_indices, dense)
    np.testing.assert_array_equal(grouped.sum_weights, sum_w)


def test_dense_positions_of_no_ids():
    np.testing.assert_array_equal(dense_positions(np.array([], dtype=np.int64), np.array([0, 3])), [])


@pytest.mark.parametrize(
    "sigma, weights",
    [
        (np.inf, np.array([0.0, 1.0])),
        (np.nan, np.array([1.0, 1.0])),
        (1e-154, np.array([1e154, 1e154])),
        (1e200, np.array([1.0, 2.0])),
    ],
)
def test_shared_sigma_falls_back_to_its_broadcast_where_the_shortcut_could_differ(sigma, weights):
    dense = np.zeros(2, dtype=np.intp)
    sum_w = np.bincount(dense, weights=weights, minlength=1)
    with np.errstate(all="ignore"):
        shared = grouped_uncertainties(
            {"t": np.array([sigma])}, dense_indices=dense, weights=weights, sum_weights=sum_w
        )
        broadcast = grouped_uncertainties(
            {"t": np.full(2, sigma)}, dense_indices=dense, weights=weights, sum_weights=sum_w
        )
    np.testing.assert_array_equal(shared["t"], broadcast["t"])
