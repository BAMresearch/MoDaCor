---
type: Software
title: "Uncertainty propagation as implemented"
description: "Each `BaseData` carries named absolute uncertainties, propagated independently through arithmetic; Stage 0 of the staged redesign is released (from v1.15.0), Stage 1 is not built."
tags: [uncertainties, basedata, propagation]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: unc-doc
    resource: ../../docs/data-model/uncertainty-propagation.md
    title: "MoDaCor documentation: Uncertainty propagation"
  - id: unc-modules-doc
    resource: ../../docs/modules/uncertainties.md
    title: "MoDaCor documentation: uncertainty modules"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Uncertainty propagation as implemented

Each `BaseData` carries named absolute uncertainties, each propagated independently through arithmetic; in-place arithmetic keeps the container and installs a complete, checked result.[^unc-doc] Stage 0 of the staged redesign, a set of fixes, is released from v1.15.0 (`tests/dataclasses/test_uncertainty_stage0.py`).[^code]

## Why it matters

Corrected intensities are only as useful as their uncertainties; carrying them with the values keeps every step honest about them.[^unc-doc]

## Details

- Code: `src/modacor/dataclasses/basedata.py`; steps that add or combine uncertainty terms are described in the [uncertainty modules](../../docs/modules/uncertainties.md) page.[^unc-modules-doc]

## Pitfalls

- Uncertainties from scalar sources, such as transmission or flux, are broadcast to the full detector shape by per-pixel arithmetic, so each can cost a full detector-sized array in memory and time.[^code]
- Computational alias safety is not physical correlation: every named term is propagated as independent.[^unc-doc]

## Related

* **Part of:** [ProcessingData, DataBundle and BaseData](processing-data.md)
* **Leads to:** [Bounds for shared uncertainty terms (Stage 1)](shared-uncertainty-terms.md)
* **See also:** [Scattering corrections](../correction/scattering-corrections.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^unc-doc]: [MoDaCor documentation: Uncertainty propagation](../../docs/data-model/uncertainty-propagation.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
[^unc-modules-doc]: [MoDaCor documentation: uncertainty modules](../../docs/modules/uncertainties.md).
