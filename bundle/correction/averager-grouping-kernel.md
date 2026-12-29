---
type: Software
title: "Grouping pixels into bins in IndexedAverager"
description: "`IndexedAverager` groups pixels by bin with `np.unique`, `np.isin` and `np.searchsorted` on every call; the agreed design in PR 175 replaces this with a lookup-table kernel about twice as fast, and drops the earlier idea of caching the grouping."
tags: [indexedaverager, grouping, performance, bin-ids]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T14:26:03+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: designed
sources:
  - id: batch-axes-record
    resource: ../../docs/development/design/indexed-averager-batch-axes.md
    title: "Design record: batch axes in IndexedAverager, and periodic coordinates"
  - id: pr175
    resource: https://github.com/BAMresearch/MoDaCor/pull/175
    title: "MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates"
---

# Grouping pixels into bins in IndexedAverager

Today `IndexedAverager` groups its pixels by bin on every call: `np.unique` finds the populated bins, `np.isin` selects their points and `np.searchsorted` maps sparse bin IDs to dense positions. The [design record](../../docs/development/design/indexed-averager-batch-axes.md) replaces this with a kernel that counts the IDs with `np.bincount` and maps them through a lookup table, at cost O(N + R) for N points and an ID range R, with the current method as the fallback for large, sparse ID ranges.[^batch-axes-record]

## Why it matters

In a complete comparison on 4.5 million points with 500 bins, the lookup-table kernel took 60.5 ms against 103.4 ms for today's grouping, with identical results. A cache of the grouping between calls was proposed first and dropped: the kernel leaves it only about 17 ms to save, while detecting a changed index map by hashing it costs 34–40 ms.[^batch-axes-record]

## Details

- Bin IDs of 2⁵³ and above will be rejected with an error. The index map passes through float64, which cannot represent every integer above 2⁵³; there, neighbouring IDs can merge silently on main today.[^batch-axes-record]
- A frame batch is reduced one item at a time, reusing one domain and dense map. In a benchmark of eight frames that covered the means and one uncertainty component, this was as fast as one vectorised pass over all frames, with a tenth of the temporary memory.[^batch-axes-record]

## Related

* **Part of:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **See also:** [Per-frame profiles from IndexedAverager](batch-axes-in-averaging.md)
* **See also:** [Step lifecycle and prepared data](../pipelines/step-lifecycle.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^batch-axes-record]: [Design record: batch axes in IndexedAverager, and periodic coordinates](../../docs/development/design/indexed-averager-batch-axes.md).
