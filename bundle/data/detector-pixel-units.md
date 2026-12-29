---
type: Software
title: "Detector pixel units"
description: "Detector pixels are dimensionless detector-coordinate units; Pint's display pixel units are removed from MoDaCor's unit registry."
tags: [units, pint, pixels]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: pixel-record
    resource: ../../docs/development/design/pixel-unit-removal.md
    title: "Design record: detector pixel units"
  - id: units-doc
    resource: ../../docs/data-model/units-and-dimensionality.md
    title: "MoDaCor documentation: Units and dimensionality"
---

# Detector pixel units

Detector pixels are dimensionless detector-coordinate units, and Pint's display pixel units are removed from MoDaCor's unit registry.[^pixel-record][^units-doc]

## Why it matters

Pint defines `px` and related pixel units as display (CSS) lengths; in MoDaCor a detector pixel is a detector coordinate, and an element size is a separate physical length.[^pixel-record]

## Related

* **Part of:** [ProcessingData, DataBundle and BaseData](processing-data.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^pixel-record]: [Design record: detector pixel units](../../docs/development/design/pixel-unit-removal.md).
[^units-doc]: [MoDaCor documentation: Units and dimensionality](../../docs/data-model/units-and-dimensionality.md).
