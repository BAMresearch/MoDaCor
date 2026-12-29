# Data

The data model and its units and uncertainties, data shared between bundles, and the sources and sinks that read and write data.

## Concepts

* [ProcessingData, DataBundle and BaseData](processing-data.md) - `ProcessingData` is the mutable workspace of one run: a mapping of names to `DataBundle`s, which map keys to `BaseData` carrying signal, units, uncertainties, weights, axes and the rank of the data.
* [Uncertainty propagation as implemented](uncertainty-propagation.md) - Each `BaseData` carries named absolute uncertainties, propagated independently through arithmetic; Stage 0 of the staged redesign is released (from v1.15.0), Stage 1 is not built.
* [Bounds for shared uncertainty terms (Stage 1)](shared-uncertainty-terms.md) - Stage 1 of the uncertainty redesign gives first-order bounds for uncertainty terms shared between values, conditional on a declared stochastic model; it is designed in an agreed RFC and a normative specification, and not built.
* [Shared data between bundles](shared-data-between-bundles.md) - `CopyDataBundleKeys` attaches entries such as Q, Psi, Omega, masks or `bin_index` from a geometry bundle to a measurement bundle, as deep copies by default or as the same object with `copy: false`.
* [Sources, slice reads and caches](sources-and-caches.md) - Sources of type `hdf`, `csv`, `yaml`, `buffer` and `tiled` all support slice reads; `HDFSource` and `TiledSource` cache complete-array reads, which their `clear_cache()` methods refresh.
* [Sinks](sinks.md) - Sinks write complete results to HDF5, CSV, buffers, Tiled and Plotly JSON, and chunk by chunk to HDF5; `write_processing_data_hdf` writes selected processing paths of a run result.
* [NeXus geometry](nexus-geometry.md) - MoDaCor resolves NeXus transformation chains and detector-frame inputs, for example a sample translation along the beam.
* [Detector pixel units](detector-pixel-units.md) - Detector pixels are dimensionless detector-coordinate units; Pint's display pixel units are removed from MoDaCor's unit registry.
