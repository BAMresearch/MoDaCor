---
type: Software
title: "Scattering corrections"
description: "Solid-angle, polarisation, detector-efficiency and other corrections are applied per pixel; polarisation and detector efficiency leave out geometry uncertainties by design."
tags: [corrections, solid-angle, polarisation, detector-efficiency]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: corrections-doc
    resource: ../../docs/modules/scattering-corrections.md
    title: "MoDaCor documentation: Scattering corrections"
  - id: pol-ref
    resource: ../../docs/reference/modules/PolarizationCorrection.md
    title: "MoDaCor module reference: PolarizationCorrection"
  - id: eff-ref
    resource: ../../docs/reference/modules/DetectorEfficiencyCorrection.md
    title: "MoDaCor module reference: DetectorEfficiencyCorrection"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Scattering corrections

Solid-angle, polarisation, detector-efficiency and other corrections are applied per pixel.[^corrections-doc] `PolarizationCorrection` and `DetectorEfficiencyCorrection` compute their factor map on every call, store it under their `correction_key`, and divide the signal; `SolidAngleCorrection` divides by Omega.[^code]

## Why it matters

These are the standard per-pixel corrections of a scattering pipeline.[^corrections-doc]

## Pitfalls

- In a frame-by-frame run the factor maps are recomputed for every frame.[^code]
- By design, `PolarizationCorrection` propagates no uncertainty from `TwoTheta` or `Psi`, and `DetectorEfficiencyCorrection` none from `CosAlpha`: geometry uncertainties are shared calibration terms that the current per-key model would treat as independent.[^pol-ref][^eff-ref]

## Related

* **Requires:** [Geometry, binning and averaging](geometry-binning-averaging.md)
* **See also:** [Bounds for shared uncertainty terms (Stage 1)](../data/shared-uncertainty-terms.md)
* **See also:** [Capillary self-absorption](capillary-self-absorption.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^corrections-doc]: [MoDaCor documentation: Scattering corrections](../../docs/modules/scattering-corrections.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
[^pol-ref]: [MoDaCor module reference: PolarizationCorrection](../../docs/reference/modules/PolarizationCorrection.md).
[^eff-ref]: [MoDaCor module reference: DetectorEfficiencyCorrection](../../docs/reference/modules/DetectorEfficiencyCorrection.md).
