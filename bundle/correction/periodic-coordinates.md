---
type: Software
title: "Periodic coordinates across the ±π seam"
description: "A small `WrapPeriodicCoordinate` step will let a sector that crosses the ±π seam of an azimuthal angle be binned and averaged as one bin; agreed in PR 175, not built."
tags: [psi, azimuthal, periodic, binning]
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

# Periodic coordinates across the ±π seam

Psi lies in [−π, π] and bin edges must increase strictly, so no bin can span the ±π seam. The [design record](../../docs/development/design/indexed-averager-batch-axes.md) adds a small `WrapPeriodicCoordinate` step that maps a coordinate into a half-open window `[window_start, window_start + period)`, so that a sector across the seam can be binned and averaged as one bin.[^batch-axes-record]

## Why it matters

A sector centred on ±π, on the negative-x side of the beam centre, otherwise falls into two bins at opposite ends of the range, or outside it.[^batch-axes-record]

## Details

- The step runs before every step that reads the angle. Within a bin that does not cross the chosen seam, the averaged angle is the weighted arithmetic mean on that branch; an angle mean from sines and cosines inside the averager was rejected.[^batch-axes-record]

## Related

* **Requires:** [Geometry, binning and averaging](geometry-binning-averaging.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^batch-axes-record]: [Design record: batch axes in IndexedAverager, and periodic coordinates](../../docs/development/design/indexed-averager-batch-axes.md).
