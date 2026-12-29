---
type: Software
title: "Geometry, binning and averaging"
description: "`PixelCoordinates3D` and `XSGeometryFromPixelCoordinates` compute Q, Psi, 2θ, the incidence cosine and the solid angle per pixel; `IndexByCoordinate` bins a coordinate, and `IndexedAverager` averages by bin index with weights and propagated uncertainties."
tags: [geometry, binning, averaging, indexedaverager, psi]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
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
- `IndexedAverager` flattens leading frame axes into one profile, emits only populated bins, raises when none remain, and rebuilds its pixel grouping on every call.[^code]
- `IndexByCoordinate` infers its limits when they are not configured, and those differ between chunks for a coordinate that changes per frame.[^code]

## Related

* **Leads to:** [Per-frame profiles from IndexedAverager](batch-axes-in-averaging.md)
* **Leads to:** [Periodic coordinates across the ±π seam](periodic-coordinates.md)
* **Has part:** [Caching the averager's pixel grouping](averager-grouping-cache.md)
* **See also:** [NeXus geometry](../data/nexus-geometry.md)
* **See also:** [Scattering corrections](scattering-corrections.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^geometry-doc]: [MoDaCor documentation: Geometry](../../docs/modules/geometry.md).
[^reduction-doc]: [MoDaCor documentation: Integration and reduction](../../docs/modules/integration-and-reduction.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
