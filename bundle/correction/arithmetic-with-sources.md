---
type: Software
title: "Arithmetic with sources and with pipeline data"
description: "`Divide`, `Multiply` and `Subtract` take their operand from `IoSources`, and `DivideDatabundles`, `MultiplyDatabundles` and `SubtractDatabundles` from another bundle, with units and uncertainties."
tags: [arithmetic, sources, normalisation]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: arith-doc
    resource: ../../docs/modules/arithmetic-and-normalization.md
    title: "MoDaCor documentation: Arithmetic and normalisation"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Arithmetic with sources and with pipeline data

`Divide`, `Multiply` and `Subtract` take their operand, with its units and uncertainties, from `IoSources`; `DivideDatabundles`, `MultiplyDatabundles` and `SubtractDatabundles` take it from another bundle. `basedata_from_sources` in `src/modacor/dataclasses/helpers.py` builds a `BaseData` from source paths.[^arith-doc][^code]

## Why it matters

Metadata that no upstream step determines is read from a source; values produced in the pipeline flow through `ProcessingData`. These steps follow that rule, so a pipeline needs no copying of static metadata into bundles.[^arith-doc]

## Related

* **Requires:** [Sources, slice reads and caches](../data/sources-and-caches.md)
* **See also:** [Reductions and curve operations](reductions-and-curve-operations.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^arith-doc]: [MoDaCor documentation: Arithmetic and normalisation](../../docs/modules/arithmetic-and-normalization.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
