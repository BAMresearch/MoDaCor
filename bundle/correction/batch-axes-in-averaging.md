---
type: Software
title: "Per-frame profiles from IndexedAverager"
description: "An optional `preserve_batch_axes` argument will let `IndexedAverager` reduce each frame separately onto the bins of the index map, with empty bins kept as NaN with weight 0, so that per-frame profiles also survive chunked operation; agreed in PR 175, not built."
tags: [indexedaverager, batch-axes, frames, chunks, empty-bins]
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

# Per-frame profiles from IndexedAverager

Today `IndexedAverager` flattens every leading frame axis into one profile. The [design record](../../docs/development/design/indexed-averager-batch-axes.md) adds an optional `preserve_batch_axes` argument (default false, which keeps today's pooled behaviour) that reduces each batch item, such as a frame, separately onto one bin domain: every non-negative ID in the static index map. It also sets out three chunk-planning changes, so that per-frame outputs survive chunked operation.[^batch-axes-record]

## Why it matters

Frame-quality checks and SEC-SAXS need one profile per frame, and a provisional chunk plan rejects a step that reduces the batch dimensions away.[^batch-axes-record] Pooling all frames and averaging per frame are different reductions when masks or weights differ between frames, so both modes stay.[^batch-axes-record]

## Details

- An empty frame–bin gets NaN values and uncertainties, weight 0, and zero weight sum, positive-weight count and effective sample size, as DAWN does for empty bins. A fully masked frame gives a NaN profile without an error; an index map with no IDs at all still raises, because there is no grid to fill.[^batch-axes-record]
- A later weighted step must also omit non-finite values: a zero weight alone does not keep a NaN out of the result. MoDaCor has no step yet that removes empty bins.[^batch-axes-record]
- The index map must not vary between frames, or between chunks of one measurement.[^batch-axes-record]
- Shared uncertainty terms, such as transmission or flux, are still averaged as independent, in both modes, until Stage 1.[^batch-axes-record]

## Related

* **Requires:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **Requires:** [Grouping pixels into bins in IndexedAverager](averager-grouping-kernel.md)
* **Leads to:** [Frame batches: chunks of several frames](../pipelines/frame-batches.md)
* **See also:** [Chunked operation](../pipelines/chunked-operation.md)
* **See also:** [Bounds for shared uncertainty terms (Stage 1)](../data/shared-uncertainty-terms.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^batch-axes-record]: [Design record: batch axes in IndexedAverager, and periodic coordinates](../../docs/development/design/indexed-averager-batch-axes.md).
