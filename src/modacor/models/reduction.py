# SPDX-License-Identifier: BSD-3-Clause
"""Array-only axis and grouped reduction kernels with existing statistical policies."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from attrs import define

from modacor.models.statistics import finalize_weighted_scatter

__all__ = [
    "effective_values_and_weights",
    "axis_scatter_moments",
    "axis_count",
    "weighted_axis_reduction",
    "scalar_weight_reduction",
    "GroupedObservations",
    "LOOKUP_TABLE_MIN_RANGE",
    "bin_domain",
    "dense_positions",
    "lookup_table_fits",
    "grouped_scatter_statistics",
    "grouped_uncertainties",
    "group_observations",
    "grouped_weights",
    "grouped_mean",
]

ReductionAxis = int | tuple[int, ...] | None


def effective_values_and_weights(
    *,
    signal: np.ndarray,
    weights: np.ndarray,
    use_weights: bool,
    nan_policy: str,
    exclusion_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply explicit-mask and NaN selection to values and effective weights."""

    x = np.asarray(signal, dtype=float)
    if use_weights:
        weights = np.broadcast_to(np.asarray(weights, dtype=float), x.shape)
    else:
        weights = np.broadcast_to(np.array(1.0), x.shape)

    if exclusion_mask is None:
        effective_mask = np.zeros(x.shape, dtype=bool)
    else:
        effective_mask = np.asarray(exclusion_mask, dtype=bool)

    if nan_policy == "omit":
        effective_mask = effective_mask | np.isnan(x) | np.isnan(weights)
    elif nan_policy != "propagate":
        raise ValueError(f"Invalid nan_policy: {nan_policy!r}. Use 'omit' or 'propagate'.")

    x_eff = np.where(effective_mask, 0.0, x)
    w_eff = np.where(effective_mask, 0.0, weights)
    return x_eff, w_eff, effective_mask


def axis_scatter_moments(
    x_eff: np.ndarray, w_eff: np.ndarray, axis: ReductionAxis
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate weighted population-scatter moments over regular axes."""
    if np.any(np.isfinite(w_eff) & (w_eff < 0.0)):
        raise ValueError("Scatter-derived uncertainty estimators require non-negative effective weights.")

    sum_w = np.sum(w_eff, axis=axis)
    sum_w2 = np.sum(w_eff**2, axis=axis)
    sum_w_keepdims = np.sum(w_eff, axis=axis, keepdims=True)
    sum_wx_keepdims = np.sum(w_eff * x_eff, axis=axis, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_keepdims = sum_wx_keepdims / sum_w_keepdims
    deviations = x_eff - mean_keepdims
    weighted_squared_deviations = np.where(w_eff == 0.0, 0.0, w_eff * deviations**2)
    sum_w_squared_deviations = np.sum(weighted_squared_deviations, axis=axis)

    return sum_w, sum_w2, sum_w_squared_deviations


def axis_count(shape: tuple[int, ...], axis: int | tuple[int, ...] | None) -> int:
    if axis is None:
        return int(np.prod(shape))
    if isinstance(axis, tuple):
        return int(np.prod([shape[a if a >= 0 else len(shape) + a] for a in axis]))
    return int(shape[axis if axis >= 0 else len(shape) + axis])


def weighted_axis_reduction(
    signal: np.ndarray,
    uncertainties: Mapping[str, np.ndarray],
    weights: np.ndarray,
    *,
    axis: ReductionAxis,
    use_weights: bool,
    nan_policy: str,
    reduction: str,
    exclusion_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Reduce values and independent sigmas using broadcast array weights."""
    x_eff, w_eff, effective_mask = effective_values_and_weights(
        signal=signal,
        weights=weights,
        use_weights=use_weights,
        nan_policy=nan_policy,
        exclusion_mask=exclusion_mask,
    )

    # Weighted sums
    w_sum = np.sum(w_eff, axis=axis)
    wx_sum = np.sum(w_eff * x_eff, axis=axis)

    # Σ w_i^2 σ_i^2 for each key
    uncertainties_out: dict[str, np.ndarray] = {}

    # Precompute denom for mean case
    if reduction == "mean":
        denom = np.where(w_sum == 0, np.nan, w_sum)
        signal_out = wx_sum / denom
    elif reduction == "sum":
        # For sum, just take Σ w x (or Σ x when use_weights=False)
        signal_out = wx_sum
    else:
        raise ValueError(f"Invalid reduction: {reduction!r}. Use 'mean' or 'sum'.")

    for key, err in uncertainties.items():
        err_arr = np.asarray(err, dtype=float)
        err_arr = np.broadcast_to(err_arr, signal.shape)

        err_arr_eff = np.where(effective_mask, 0.0, err_arr)

        var_sum = np.sum((w_eff**2) * (err_arr_eff**2), axis=axis)

        if reduction == "mean":
            sigma = np.sqrt(var_sum) / denom
        else:  # 'sum'
            sigma = np.sqrt(var_sum)

        uncertainties_out[key] = sigma

    return signal_out, uncertainties_out, np.array(1.0) if reduction == "mean" else w_sum


def scalar_weight_reduction(
    signal: np.ndarray,
    uncertainties: Mapping[str, np.ndarray],
    *,
    axis: ReductionAxis,
    nan_policy: str,
    reduction: str,
    scalar_weight: float,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Reduce with the original optimized scalar-weight and NaN conventions."""
    x = signal

    if nan_policy == "propagate":
        if reduction == "mean":
            signal_out = np.mean(x, axis=axis)
            denom = axis_count(x.shape, axis)
        elif reduction == "sum":
            signal_out = np.sum(x, axis=axis) * scalar_weight
            denom = None
        else:
            raise ValueError(f"Invalid reduction: {reduction!r}. Use 'mean' or 'sum'.")

        uncertainties_out = {}
        for key, err in uncertainties.items():
            err_arr = np.broadcast_to(np.asarray(err, dtype=float), x.shape)
            sigma = np.sqrt(np.sum(err_arr * err_arr, axis=axis))
            if reduction == "mean":
                sigma = sigma / denom
            else:
                sigma = sigma * abs(scalar_weight)
            uncertainties_out[key] = sigma
    elif nan_policy == "omit":
        if np.isnan(scalar_weight):
            signal_out = np.sum(np.full_like(x, np.nan), axis=axis)
            uncertainties_out = {key: np.sum(np.full_like(x, np.nan), axis=axis) for key in uncertainties}
        else:
            mask = np.isnan(x)
            finite_count = np.sum(~mask, axis=axis)
            x_eff = np.where(mask, 0.0, x)
            if reduction == "mean":
                denom = np.where(finite_count == 0, np.nan, finite_count)
                signal_out = np.sum(x_eff, axis=axis) / denom
            elif reduction == "sum":
                signal_out = np.sum(x_eff, axis=axis) * scalar_weight
                denom = None
            else:
                raise ValueError(f"Invalid reduction: {reduction!r}. Use 'mean' or 'sum'.")

            uncertainties_out = {}
            for key, err in uncertainties.items():
                err_arr = np.broadcast_to(np.asarray(err, dtype=float), x.shape)
                err_eff = np.where(mask, 0.0, err_arr)
                sigma = np.sqrt(np.sum(err_eff * err_eff, axis=axis))
                if reduction == "mean":
                    sigma = sigma / denom
                else:
                    sigma = sigma * abs(scalar_weight)
                uncertainties_out[key] = sigma
    else:
        raise ValueError(f"Invalid nan_policy: {nan_policy!r}. Use 'omit' or 'propagate'.")

    output_weights = (
        np.array(1.0) if reduction == "mean" else np.full(signal_out.shape, scalar_weight * axis_count(x.shape, axis))
    )
    return signal_out, uncertainties_out, output_weights


@define(frozen=True, slots=True)
class GroupedObservations:
    bin_ids: np.ndarray
    selection: np.ndarray
    dense_indices: np.ndarray
    weights: np.ndarray
    values: np.ndarray
    axis_values: np.ndarray | None
    sum_weights: np.ndarray
    sum_squared_weights: np.ndarray


# The lookup-table kernel indexes two tables by the bin ID itself, so their length is the ID range R (the largest
# ID plus 1), not the number of bins. It is used for integer IDs while R <= max(N, LOOKUP_TABLE_MIN_RANGE) for N
# points; each table holds R entries of 8 bytes. Larger, sparse ID ranges and non-integer IDs take the sorted-unique
# fallback.
LOOKUP_TABLE_MIN_RANGE = 1 << 16


def lookup_table_fits(id_range: int, n_points: int) -> bool:
    """Whether tables of length ``id_range`` are within the lookup-table kernel's allocation bound."""
    return id_range <= max(n_points, LOOKUP_TABLE_MIN_RANGE)


def _integer_ids(*arrays: np.ndarray) -> bool:
    """Whether every array holds integer IDs, the only dtype the lookup tables accept."""
    return all(np.asarray(a).dtype.kind in "iu" for a in arrays)


def bin_domain(indices: np.ndarray) -> np.ndarray:
    """Every non-negative ID in an index map, sorted, before any filtering by value, mask or weight.

    Raises ``ValueError`` when the map holds no non-negative ID: there is then no bin grid to fill.
    """
    ids = np.asarray(indices).ravel()
    ids = ids[ids >= 0]
    if ids.size == 0:
        raise ValueError("the index map holds no non-negative bin ID.")
    if _integer_ids(ids):
        id_range = int(ids.max()) + 1
        if lookup_table_fits(id_range, ids.size):
            return np.flatnonzero(np.bincount(ids, minlength=id_range))
    return np.unique(ids)


def dense_positions(ids: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Position of each ID in a sorted, unique domain; -1 where the ID is not in the domain."""
    ids = np.asarray(ids)
    domain = np.asarray(domain)
    if domain.size == 0 or ids.size == 0:
        return np.full(ids.shape, -1, dtype=np.intp)
    id_range = int(domain[-1]) + 1 if _integer_ids(domain) else 0
    if _integer_ids(ids, domain) and domain[0] >= 0 and lookup_table_fits(id_range, ids.size):
        table = np.full(id_range, -1, dtype=np.intp)
        table[domain] = np.arange(domain.size, dtype=np.intp)
        if ids.min() >= 0 and ids.max() < id_range:
            return table[ids]
        positions = np.full(ids.shape, -1, dtype=np.intp)
        in_range = (ids >= 0) & (ids < id_range)
        positions[in_range] = table[ids[in_range]]
        return positions
    positions = np.searchsorted(domain, ids)
    clipped = np.minimum(positions, domain.size - 1)
    found = domain[clipped] == ids
    return np.where(found, clipped, -1)


def _populated_ids(ids: np.ndarray) -> np.ndarray:
    """Sorted unique IDs of the contributing observations."""
    if _integer_ids(ids) and ids.min() >= 0:
        id_range = int(ids.max()) + 1
        if lookup_table_fits(id_range, ids.size):
            return np.flatnonzero(np.bincount(ids, minlength=id_range)).astype(ids.dtype, copy=False)
    return np.unique(ids)


def _per_group(numerator: np.ndarray, sum_weights: np.ndarray) -> np.ndarray:
    """``numerator / sum_weights``, NaN without a warning where a group has no weight."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sum_weights == 0.0, np.nan, numerator / sum_weights)


def grouped_scatter_statistics(
    values: np.ndarray,
    means: np.ndarray,
    dense_indices: np.ndarray,
    weights: np.ndarray,
    sum_weights: np.ndarray,
    sum_squared_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter-derived SEM and STD per group; NaN for groups with an effective sample size of 1 or less."""
    deviations = values - means[dense_indices]
    squared_deviation_sum = np.bincount(
        dense_indices,
        weights=weights * deviations**2,
        minlength=sum_weights.size,
    )
    estimates = finalize_weighted_scatter(
        sum_w=sum_weights,
        sum_w2=sum_squared_weights,
        sum_w_squared_deviations=squared_deviation_sum,
        ddof=0,
    )
    enough_observations = estimates.effective_sample_size > 1.0
    sem = np.where(enough_observations, estimates.standard_error_mean, np.nan)
    std = np.where(enough_observations, estimates.standard_deviation, np.nan)
    return sem, std


def grouped_uncertainties(
    components: Mapping[str, np.ndarray],
    *,
    dense_indices: np.ndarray,
    weights: np.ndarray,
    sum_weights: np.ndarray,
    sum_squared_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Propagate selected independent sigmas through grouped weighted means.

    A component is either one sigma per selected observation, or a single value shared by all of them (size 1).
    Both are treated as independent between observations, so a shared sigma gives ``sigma * sqrt(sum w**2) /
    sum w``: the same as broadcasting it, up to rounding, without building the full array. Where that shortcut
    could differ (a non-finite sigma or squared sigma, or a sum of squared weights that overflows), the shared sigma
    is broadcast instead. Groups without weight get NaN.
    """
    result: dict[str, np.ndarray] = {}
    squared_weights = None
    for name, selected in components.items():
        selected = np.asarray(selected)
        if squared_weights is None:
            squared_weights = weights**2
        if selected.size == 1:
            shared = np.float64(selected.reshape(()))
            if sum_squared_weights is None:
                sum_squared_weights = np.bincount(dense_indices, weights=squared_weights, minlength=sum_weights.size)
            with np.errstate(over="ignore"):
                shortcut = np.isfinite(shared**2) and bool(np.all(np.isfinite(sum_squared_weights)))
            if shortcut:
                result[name] = _per_group(np.sqrt(sum_squared_weights * shared**2), sum_weights)
                continue
            selected = np.full(weights.shape, shared)
        variance_sum = np.bincount(
            dense_indices,
            weights=squared_weights * (selected**2),
            minlength=sum_weights.size,
        )
        result[name] = _per_group(np.sqrt(variance_sum), sum_weights)
    return result


def group_observations(
    indices: np.ndarray,
    values: np.ndarray,
    axis_values: np.ndarray | None,
    weights: np.ndarray,
    valid: np.ndarray,
    *,
    domain: np.ndarray | None = None,
) -> GroupedObservations:
    """Select the observations of each bin and accumulate their first weight moments.

    Without ``domain``, the bins are those that receive at least one valid observation with a positive weight, and
    an input without any raises ``ValueError``. With ``domain`` (sorted, unique IDs, as from ``bin_domain``), the
    bins are exactly the domain's, in its order: bins without weight are kept, with zero weight sums, and nothing
    raises. In both modes a valid observation whose ID is not a bin is left out.
    """
    valid_positions = np.flatnonzero(valid)
    valid_ids = indices[valid_positions]
    if domain is None:
        contributing = weights[valid_positions] > 0.0
        if not np.any(contributing):
            raise ValueError("IndexedAverager: no valid observations with positive weight remain.")
        bin_ids = _populated_ids(valid_ids[contributing])
    else:
        bin_ids = np.asarray(domain)
        if bin_ids.ndim != 1 or np.any(np.diff(bin_ids) <= 0):
            raise ValueError("The bin domain must be a one-dimensional array of sorted, unique IDs.")
    dense_all = dense_positions(valid_ids, bin_ids)
    keep = dense_all >= 0
    selected_positions = valid_positions[keep]
    dense_indices = dense_all[keep]
    selection = np.zeros(indices.shape, dtype=bool)
    selection[selected_positions] = True
    selected_weights = weights[selected_positions]
    n_bins = bin_ids.size

    sum_weights = np.bincount(dense_indices, weights=selected_weights, minlength=n_bins)
    sum_squared_weights = np.bincount(dense_indices, weights=selected_weights**2, minlength=n_bins)
    return GroupedObservations(
        bin_ids=bin_ids,
        selection=selection,
        dense_indices=dense_indices,
        weights=selected_weights,
        values=values[selected_positions],
        axis_values=None if axis_values is None else axis_values[selected_positions],
        sum_weights=sum_weights,
        sum_squared_weights=sum_squared_weights,
    )


def grouped_weights(
    shape: tuple[int, ...],
    valid: np.ndarray,
    *,
    value_weights: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply value and inverse-variance weights with existing validity rules."""
    valid = valid.copy()
    weights = np.ones(shape, dtype=float)
    if value_weights is not None:
        weights *= value_weights
    if sigma is not None:
        usable_sigma = np.isfinite(sigma) & (sigma > 0.0)
        valid &= usable_sigma
        weights[usable_sigma] *= 1.0 / sigma[usable_sigma] ** 2
    if np.any(valid & np.isfinite(weights) & (weights < 0.0)):
        raise ValueError("IndexedAverager: weights must not be negative.")
    valid &= np.isfinite(weights)
    return weights, valid


def grouped_mean(
    values: np.ndarray, dense_indices: np.ndarray, weights: np.ndarray, sum_weights: np.ndarray
) -> np.ndarray:
    """Return a weighted mean for each dense bin; NaN for bins without weight."""
    return _per_group(np.bincount(dense_indices, weights=weights * values, minlength=sum_weights.size), sum_weights)
