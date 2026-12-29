---
type: Software
title: "Per-frame profiles from IndexedAverager"
description: "An optional `preserve_batch_axes` argument would let `IndexedAverager` reduce each frame separately onto one shared bin grid, keeping empty bins, so that per-frame profiles also survive chunked operation; proposed in PR 175."
tags: [indexedaverager, batch-axes, frames, chunks]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: proposed
sources:
  - id: pr175
    resource: https://github.com/BAMresearch/MoDaCor/pull/175
    title: "MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates"
---

# Per-frame profiles from IndexedAverager

Today `IndexedAverager` flattens every leading frame axis into one profile. PR 175 proposes an optional `preserve_batch_axes` argument (default false, which keeps today's behaviour) that reduces each batch item, such as a frame, separately onto one shared bin grid; support in `models.reduction` for a declared bin domain, so that bins without contributions are kept; and two chunk-planning changes, so that per-frame outputs survive chunked operation.[^pr175]

## Why it matters

Frame-quality checks and SEC-SAXS need one profile per frame, and a provisional chunk plan rejects a step that reduces the batch dimensions away.[^pr175]

## Details

- When PR 175 merges, its design record is linked from here, and this concept's status follows the implementation.

## Related

* **Requires:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **Leads to:** [Frame batches: chunks of several frames](../pipelines/frame-batches.md)
* **See also:** [Chunked operation](../pipelines/chunked-operation.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^pr175]: [MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates](https://github.com/BAMresearch/MoDaCor/pull/175).
