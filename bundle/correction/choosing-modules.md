---
type: Decision Guide
title: "Choosing modules"
description: "MoDaCor's processing steps are base modules (arithmetic, masks, indexing, averaging, data handling) and technique modules (scattering geometry and corrections), each with a generated reference page; check them before writing a step."
tags: [modules, reference]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: choosing-doc
    resource: ../../docs/modules/choosing-modules.md
    title: "MoDaCor documentation: Choosing modules"
  - id: module-ref
    resource: ../../docs/reference/modules/index.md
    title: "MoDaCor module reference"
---

# Choosing modules

The processing steps are base modules (arithmetic, masks, indexing, averaging, data handling) and technique modules (scattering geometry and corrections). [Choosing modules](../../docs/modules/choosing-modules.md) guides the choice, and every step has a generated page in the [module reference](../../docs/reference/modules/index.md).[^choosing-doc][^module-ref]

## Why it matters

Much of what a new workflow needs exists already, sometimes with a limit that matters; the concepts in this section name those limits.[^choosing-doc]

## Related

* **Has part:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **Has part:** [Reductions and curve operations](reductions-and-curve-operations.md)
* **Has part:** [Arithmetic with sources and with pipeline data](arithmetic-with-sources.md)
* **Has part:** [Masks](masks.md)
* **Has part:** [Scattering corrections](scattering-corrections.md)
* **Has part:** [Capillary self-absorption](capillary-self-absorption.md)
* **Leads to:** [Extending MoDaCor](../programming/extending-modacor.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^choosing-doc]: [MoDaCor documentation: Choosing modules](../../docs/modules/choosing-modules.md).
[^module-ref]: [MoDaCor module reference](../../docs/reference/modules/index.md).
