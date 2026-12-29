---
type: Software
title: "Geometry, binning and averaging"
description: "`PixelCoordinates3D` and `XSGeometryFromPixelCoordinates` compute Q, Psi, 2θ, the incidence cosine and the solid angle per pixel; `IndexByCoordinate` bins a coordinate, and `IndexedAverager` averages by bin index with weights and propagated uncertainties."
tags: [geometry, binning, averaging, indexedaverager, psi]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T14:26:03+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: geometry-doc
    resource: ../../docs/modules/geometry.md
    title: "MoDaCor documentation: Geometry"
  - id: reduction-doc
    resource: ../../docs/modules/integration-and-reduction.md
    title: "MoDaCor documentation: Integration and reduction"
  - id: averager-code
    resource: ../../src/modacor/modules/base_modules/indexed_averager.py
    title: "modacor.modules.base_modules.indexed_averager"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Geometry, binning and averaging

`PixelCoordinates3D` and `XSGeometryFromPixelCoordinates` compute Q, Psi, 2θ, the incidence cosine and the solid angle per pixel, with an optional sample translation (`sample_z_override`).[^geometry-doc] `IndexByCoordinate` bins a coordinate, and `IndexedAverager` averages by bin index with weights and propagated uncertainties.[^reduction-doc]

## Why it matters

Together they turn a 2D detector image into azimuthal or radial profiles.[^reduction-doc]

## Details

- Kernels: `src/modacor/models/reduction.py`, `src/modacor/models/binning.py`.[^code]

## Pitfalls

- Psi comes from `arctan2`, in radians, in [−π, π]; bin edges must increase strictly, so no bin can span the ±π seam.[^code]
- `IndexedAverager` flattens leading frame axes into one profile, emits only populated bins, raises when none remain, and rebuilds its pixel grouping on every call (see [Grouping pixels into bins in IndexedAverager](averager-grouping-kernel.md)).[^code]
- `IndexedAverager` treats every named uncertainty term as independent between the points of a bin. A term shared by all of them, such as the uncertainty of a transmission or flux that divides the whole image, can come out wrong, because the points' contributions to the bin mean are added in quadrature instead of linearly: √N too small when all N points contribute equally, too small by a factor between 1 and √N when the contributions differ but share one sign, and too small or too large when contributions of opposite sign partly cancel. Stage 1 of the uncertainty work is the fix.[^code]
- `IndexedAverager` rejects bin IDs of 2⁵³ and above with an error; below that, float index maps are converted exactly.[^averager-code]
- `IndexByCoordinate` infers its limits when they are not configured, and those differ between chunks for a coordinate that changes per frame.[^code]

## Related

* **Leads to:** [Per-frame profiles from IndexedAverager](batch-axes-in-averaging.md)
* **Leads to:** [Periodic coordinates across the ±π seam](periodic-coordinates.md)
* **Has part:** [Grouping pixels into bins in IndexedAverager](averager-grouping-kernel.md)
* **See also:** [Bounds for shared uncertainty terms (Stage 1)](../data/shared-uncertainty-terms.md)
* **See also:** [NeXus geometry](../data/nexus-geometry.md)
* **See also:** [Scattering corrections](scattering-corrections.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^geometry-doc]: [MoDaCor documentation: Geometry](../../docs/modules/geometry.md).
[^reduction-doc]: [MoDaCor documentation: Integration and reduction](../../docs/modules/integration-and-reduction.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
[^averager-code]: [modacor.modules.base_modules.indexed_averager](../../src/modacor/modules/base_modules/indexed_averager.py).
