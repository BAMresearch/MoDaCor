---
type: Software
title: "Frame batches: chunks of several frames"
description: "Running chunked operation with more than one frame per chunk, and the step changes a stack of frames needs, are agreed in PR 175 and not built."
tags: [chunks, frames, batch, operando]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T14:26:03+01:00" }
x-bsb-stage: programming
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

# Frame batches: chunks of several frames

The [design record](../../docs/development/design/indexed-averager-batch-axes.md) runs chunked operation with chunks of several frames rather than one, and sets out the two step changes a stack of frames needs: `BitwiseOrMasks` writing a new `BaseData` instead of changing a shared one, and `ConcatenateDatabundles` accepting batched input.[^batch-axes-record]

## Why it matters

The overhead of running the sample-lane steps is then paid once per chunk, and work that does not depend on the frame, such as the pixel grouping and the correction factors, is done once for N frames.[^batch-axes-record]

## Pitfalls

- Chunk source bindings keep a frame scalar's stored shape: three entries of a `(10,)` flux series come out as `(3,)`. Flux, count time, transmission and their uncertainties must be stored or reshaped as `(N, 1, 1)` before detector arithmetic. An `(N,)` array silently aligns with detector columns when N equals the fast-axis length.[^batch-axes-record]

## Related

* **Requires:** [Chunked operation](chunked-operation.md)
* **Requires:** [Per-frame profiles from IndexedAverager](../correction/batch-axes-in-averaging.md)
* **See also:** [Grouping pixels into bins in IndexedAverager](../correction/averager-grouping-kernel.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^batch-axes-record]: [Design record: batch axes in IndexedAverager, and periodic coordinates](../../docs/development/design/indexed-averager-batch-axes.md).
