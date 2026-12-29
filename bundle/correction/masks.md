---
type: Software
title: "Masks"
description: "Masks are integer bit fields in which nonzero means masked; `ThresholdMask`, `DilateMask`, `BitwiseOrMasks`, `ReduceMask` and `ApplyMask` make, combine and apply them."
tags: [masks, bit-fields]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: masking-doc
    resource: ../../docs/modules/masking.md
    title: "MoDaCor documentation: Masking"
  - id: bitwise-ref
    resource: ../../docs/reference/modules/BitwiseOrMasks.md
    title: "MoDaCor module reference: BitwiseOrMasks"
---

# Masks

Masks are integer bit fields; nonzero means masked. `ThresholdMask`, `DilateMask`, `BitwiseOrMasks`, `ReduceMask` and `ApplyMask` make, combine and apply them.[^masking-doc]

## Why it matters

Masks are `uint32` bit fields: each nonzero bit can keep a distinct reason for excluding a pixel, and `BitwiseOrMasks` combines reason masks without collapsing them to booleans.[^masking-doc]

## Pitfalls

- `BitwiseOrMasks` changes its target in place; when the target is shared between bundles, both change (see [shared data between bundles](../data/shared-data-between-bundles.md)).[^bitwise-ref]

## Related

* **See also:** [Shared data between bundles](../data/shared-data-between-bundles.md)
* **See also:** [Geometry, binning and averaging](geometry-binning-averaging.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^masking-doc]: [MoDaCor documentation: Masking](../../docs/modules/masking.md).
[^bitwise-ref]: [MoDaCor module reference: BitwiseOrMasks](../../docs/reference/modules/BitwiseOrMasks.md).
