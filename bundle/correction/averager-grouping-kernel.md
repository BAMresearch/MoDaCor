---
type: Software
title: "Grouping pixels into bins in IndexedAverager"
description: "`IndexedAverager` groups pixels by bin with a lookup-table kernel (np.bincount and a table indexed by bin ID), with np.unique and np.searchsorted as the fallback for large, sparse ID ranges; there is no cache of the grouping between calls."
tags: [indexedaverager, grouping, performance, bin-ids]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T19:30:00+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: reduction-code
    resource: ../../src/modacor/models/reduction.py
    title: "modacor.models.reduction: group_observations, bin_domain, dense_positions"
  - id: averager-code
    resource: ../../src/modacor/modules/base_modules/indexed_averager.py
    title: "modacor.modules.base_modules.indexed_averager"
  - id: batch-axes-record
    resource: ../../docs/development/design/indexed-averager-batch-axes.md
    title: "Design record: batch axes in IndexedAverager, and periodic coordinates"
---

# Grouping pixels into bins in IndexedAverager

`IndexedAverager` groups its pixels by bin on every call, through `group_observations` in `models.reduction`. It counts the bin IDs with `np.bincount` and maps them to dense positions through a lookup table indexed by the ID itself, at cost O(N + R) for N points and an ID range R (the largest ID plus 1). Above an allocation bound it falls back to `np.unique` and `np.searchsorted`, which handle large, sparse IDs.[^reduction-code] This is milestone 1 of the [design record](../../docs/development/design/indexed-averager-batch-axes.md).[^batch-axes-record]

## Why it matters

On a frame of 4.5 million pixels with 1000 bins and seven uncertainty components, one `IndexedAverager` call took 0.30 s instead of 0.53 s, with identical results apart from rounding in components of size one; the grouping alone took 61 ms instead of 175 ms. A cache of the grouping between calls was considered and dropped: the kernel leaves it little to save, and detecting a changed index map by hashing it costs more.[^batch-axes-record]

## Details

- **Allocation bound.** The lookup table is used while R is at most the number of points, or 65 536 for small inputs (`LOOKUP_TABLE_MIN_RANGE`); its two tables then take at most about twice the memory of the index map.[^reduction-code]
- **Explicit domain.** With a `domain` argument (sorted, unique IDs, as `bin_domain` returns), `group_observations` keeps exactly those bins, including empty ones with zero weight sums, and does not raise. Means, propagated sigmas, SEM and STD of empty bins are NaN, without warnings. `IndexedAverager` does not use this yet: it is the basis of per-frame profiles (milestone 2).[^reduction-code]
- **Bin IDs of 2⁵³ and above** raise an error before the index map is converted, for signed, unsigned and floating-point maps. Integer maps no longer pass through float64.[^averager-code]
- **Uncertainty components of size one**, such as a frame's transmission or flux uncertainty, are not expanded to the full image: they give σ √(Σw²) / Σw per bin, the same as broadcasting them, up to rounding. They are still treated as independent between pixels; see the shared-terms pitfall in [Geometry, binning and averaging](geometry-binning-averaging.md).[^averager-code]

## Related

* **Part of:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **See also:** [Per-frame profiles from IndexedAverager](batch-axes-in-averaging.md)
* **See also:** [Step lifecycle and prepared data](../pipelines/step-lifecycle.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^reduction-code]: [modacor.models.reduction: group_observations, bin_domain, dense_positions](../../src/modacor/models/reduction.py).
[^batch-axes-record]: [Design record: batch axes in IndexedAverager, and periodic coordinates](../../docs/development/design/indexed-averager-batch-axes.md).
[^averager-code]: [modacor.modules.base_modules.indexed_averager](../../src/modacor/modules/base_modules/indexed_averager.py).
