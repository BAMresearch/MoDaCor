# Correction

The processing steps that correct and reduce data: geometry, binning and averaging, reductions, arithmetic, masks and scattering corrections.

## Concepts

* [Choosing modules](choosing-modules.md) - MoDaCor's processing steps are base modules (arithmetic, masks, indexing, averaging, data handling) and technique modules (scattering geometry and corrections), each with a generated reference page; check them before writing a step.
* [Geometry, binning and averaging](geometry-binning-averaging.md) - `PixelCoordinates3D` and `XSGeometryFromPixelCoordinates` compute Q, Psi, 2θ, the incidence cosine and the solid angle per pixel; `IndexByCoordinate` bins a coordinate, and `IndexedAverager` averages by bin index with weights and propagated uncertainties.
* [Per-frame profiles from IndexedAverager](batch-axes-in-averaging.md) - An optional `preserve_batch_axes` argument will let `IndexedAverager` reduce each frame separately onto the bins of the index map, with empty bins kept as NaN with weight 0, so that per-frame profiles also survive chunked operation; agreed in PR 175, not built.
* [Periodic coordinates across the ±π seam](periodic-coordinates.md) - A small `WrapPeriodicCoordinate` step will let a sector that crosses the ±π seam of an azimuthal angle be binned and averaged as one bin; agreed in PR 175, not built.
* [Grouping pixels into bins in IndexedAverager](averager-grouping-kernel.md) - `IndexedAverager` groups pixels by bin with `np.unique`, `np.isin` and `np.searchsorted` on every call; the agreed design in PR 175 replaces this with a lookup-table kernel about twice as fast, and drops the earlier idea of caching the grouping.
* [Reductions and curve operations](reductions-and-curve-operations.md) - Steps that reduce dimensions and work on 1D curves: `ReduceDimensionality`, `Integrate1D`, `ConcatenateDatabundles`, `FindScaleFactor1D`, `SubtractInterpolated1D`, `FindCenterOfMass1D` and `AngleToQ`.
* [Arithmetic with sources and with pipeline data](arithmetic-with-sources.md) - `Divide`, `Multiply` and `Subtract` take their operand from `IoSources`, and `DivideDatabundles`, `MultiplyDatabundles` and `SubtractDatabundles` from another bundle, with units and uncertainties.
* [Masks](masks.md) - Masks are integer bit fields in which nonzero means masked; `ThresholdMask`, `DilateMask`, `BitwiseOrMasks`, `ReduceMask` and `ApplyMask` make, combine and apply them.
* [Scattering corrections](scattering-corrections.md) - Solid-angle, polarisation, detector-efficiency and other corrections are applied per pixel; polarisation and detector efficiency leave out geometry uncertainties by design.
* [Capillary self-absorption](capillary-self-absorption.md) - A correction for self-absorption in capillary samples, built in stages; stages 1 to 5 have working implementations.
