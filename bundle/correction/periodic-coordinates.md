---
type: Software
title: "Periodic coordinates across the ±π seam"
description: "A small `WrapPeriodicCoordinate` step would let a sector that crosses the ±π seam of an azimuthal angle be binned and averaged as one bin; proposed in PR 175."
tags: [psi, azimuthal, periodic, binning]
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

# Periodic coordinates across the ±π seam

Psi lies in [−π, π] and bin edges must increase strictly, so no bin can span the ±π seam. PR 175 proposes a small `WrapPeriodicCoordinate` step that maps a coordinate into a half-open window `[window_start, window_start + period)`, so that a sector across the seam can be binned and averaged as one bin.[^pr175]

## Why it matters

A sector centred on ±π, on the negative-x side of the beam centre, otherwise falls into two bins at opposite ends of the range, or outside it.[^pr175]

## Related

* **Requires:** [Geometry, binning and averaging](geometry-binning-averaging.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^pr175]: [MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates](https://github.com/BAMresearch/MoDaCor/pull/175).
