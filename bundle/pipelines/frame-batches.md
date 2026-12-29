---
type: Software
title: "Frame batches: chunks of several frames"
description: "Running chunked operation with more than one frame per chunk, and the step changes a stack of frames needs, are proposed in PR 175."
tags: [chunks, frames, batch, operando]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: proposed
sources:
  - id: pr175
    resource: https://github.com/BAMresearch/MoDaCor/pull/175
    title: "MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates"
---

# Frame batches: chunks of several frames

PR 175 proposes chunked operation with chunks of several frames rather than one, and the two step changes a stack of frames needs: `BitwiseOrMasks` writing a new `BaseData` instead of changing a shared one, and `ConcatenateDatabundles` accepting batched input. Frame-dependent scalars such as flux, count time and transmission are then shaped `(N, 1, 1)`.[^pr175]

## Why it matters

The overhead of running the sample-lane steps is then paid once per chunk, and work that does not depend on the frame, such as the pixel grouping and the correction factors, is done once for N frames.[^pr175]

## Related

* **Requires:** [Chunked operation](chunked-operation.md)
* **Requires:** [Per-frame profiles from IndexedAverager](../correction/batch-axes-in-averaging.md)
* **See also:** [Caching the averager's pixel grouping](../correction/averager-grouping-cache.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^pr175]: [MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates](https://github.com/BAMresearch/MoDaCor/pull/175).
