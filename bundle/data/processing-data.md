---
type: Software
title: "ProcessingData, DataBundle and BaseData"
description: "`ProcessingData` is the mutable workspace of one run: a mapping of names to `DataBundle`s, which map keys to `BaseData` carrying signal, units, uncertainties, weights, axes and the rank of the data."
tags: [data-model, basedata, databundle, processingdata]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: datamodel-doc
    resource: ../../docs/data-model/processingdata.md
    title: "MoDaCor documentation: ProcessingData"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# ProcessingData, DataBundle and BaseData

`ProcessingData` is the mutable workspace of one run, a mapping of names to `DataBundle`s; a `DataBundle` maps non-empty string keys to `BaseData`, which carries the signal, units, named uncertainties, weights, axes and the rank of the data. Steps change it in place.[^datamodel-doc]

## Why it matters

Every step reads and writes these containers; their arithmetic is what carries units and uncertainties through a pipeline.[^datamodel-doc]

## Details

- Code: `src/modacor/dataclasses/`; overview: the [data model](../../docs/data-model/index.md) pages.[^code]

## Related

* **Has part:** [Uncertainty propagation as implemented](uncertainty-propagation.md)
* **Has part:** [Detector pixel units](detector-pixel-units.md)
* **See also:** [Shared data between bundles](shared-data-between-bundles.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^datamodel-doc]: [MoDaCor documentation: ProcessingData](../../docs/data-model/processingdata.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
