---
type: Software
title: "Reductions and curve operations"
description: "Steps that reduce dimensions and work on 1D curves: `ReduceDimensionality`, `Integrate1D`, `ConcatenateDatabundles`, `FindScaleFactor1D`, `SubtractInterpolated1D`, `FindCenterOfMass1D` and `AngleToQ`."
tags: [reduction, curves, concatenate, scale-factor]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: reduction-doc
    resource: ../../docs/modules/integration-and-reduction.md
    title: "MoDaCor documentation: Integration and reduction"
  - id: arith-doc
    resource: ../../docs/modules/arithmetic-and-normalization.md
    title: "MoDaCor documentation: Arithmetic and normalisation"
  - id: angle-ref
    resource: ../../docs/reference/modules/AngleToQ.md
    title: "MoDaCor module reference: AngleToQ"
---

# Reductions and curve operations

`ReduceDimensionality` averages or sums over chosen axes, or over every leading axis with `axes: non_data`; `Integrate1D` integrates a curve; `ConcatenateDatabundles` pools one-dimensional curves; `FindScaleFactor1D` fits a scale factor in an overlap range; `SubtractInterpolated1D` subtracts a curve interpolated onto another's axis; `FindCenterOfMass1D` finds a peak's centre; `AngleToQ` converts scattering angles to Q.[^reduction-doc][^arith-doc][^angle-ref]

## Why it matters

These cover merging and scaling curves from several detectors or positions without new code.[^reduction-doc]

## Pitfalls

- `ConcatenateDatabundles` accepts one-dimensional point series only.[^reduction-doc]

## Related

* **See also:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **See also:** [Arithmetic with sources and with pipeline data](arithmetic-with-sources.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^reduction-doc]: [MoDaCor documentation: Integration and reduction](../../docs/modules/integration-and-reduction.md).
[^arith-doc]: [MoDaCor documentation: Arithmetic and normalisation](../../docs/modules/arithmetic-and-normalization.md).
[^angle-ref]: [MoDaCor module reference: AngleToQ](../../docs/reference/modules/AngleToQ.md).
