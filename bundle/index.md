---
okf_version: "0.3"
title: MoDaCor project bundle
description: "What MoDaCor can do, what is designed or proposed, and what to watch for, with links to the design records and code that define it; read it before designing a change."
x-bsb-author: "Dr. ir. Brian R. Pauw"
---

A project bundle in the structure of [Brian's Scattered Brain](https://github.com/BAMresearch/Brians-Scattered-Brain) (BSB): OKF 0.3, the same concept types, `x-bsb-` fields and `## Related` relation words. It is MoDaCor's map of its own capabilities: one concept per question a contributor asks (can MoDaCor already do this, where, and with what limits?), and what was found out about the code in working sessions. It is preliminary and is reorganised as understanding grows. General knowledge of scattering and data correction stays in BSB.

The sources are MoDaCor's own documentation, design records (`docs/development/design/`) and code, on main at commit f73a7af unless a concept says otherwise. The concepts summarise and link; they never restate a contract. When a concept and the code disagree, the code and its tests win, and the concept is corrected.

**Capability status.** Every concept carries `x-capability-status`: `on-main` (implemented on `main`), `in-progress` (partly implemented; the linked record says which parts), `designed` (an agreed or recommended design, not implemented) or `proposed` (under review in a pull request).

**Stance in this bundle.** `consensus` marks what the code and documents show. `practice` marks a decision or statement of the maintainer. `opinion` marks an interpretation that has not been confirmed yet.

**Keeping it current.** When a capability lands, changes status or gains a limit worth knowing, update its concept in the same pull request. `tests/docs/test_project_bundle.py` checks the bundle's structure, its links and code paths, and that every current design record is linked from it.

# Sections

* [Pipelines](pipelines/index.md) - Writing and running pipelines: configuration, the runner and the command line, the step lifecycle, dependency contracts, tracing, the runtime service and chunked operation.
* [Data](data/index.md) - The data model and its units and uncertainties, data shared between bundles, and the sources and sinks that read and write data.
* [Correction](correction/index.md) - The processing steps that correct and reduce data: geometry, binning and averaging, reductions, arithmetic, masks and scattering corrections.
* [Programming](programming/index.md) - Extending MoDaCor with new steps, sources and sinks.

# All capabilities

## Pipelines

* [Pipeline configuration and for_each expansion](pipelines/pipeline-configuration.md) (on main) - Pipelines are YAML graphs of steps joined by `requires_steps`; `step_blocks` with `for_each` expand one set of step templates per item, with `${parameter}` substitution and relative references such as `.load_mask`.
* [Running pipelines locally](pipelines/running-pipelines.md) (on main) - `run_pipeline_job` runs a pipeline given as a `Pipeline` object or a YAML path, with optional sources, sinks, an existing `ProcessingData`, selected steps, tracing and a chunk specification; the `modacor` command offers `run`, `serve` and `session`.
* [Step lifecycle and prepared data](pipelines/step-lifecycle.md) (on main) - `ProcessStep.execute()` calls `prepare_execution()` once per preparation cycle, before the first `calculate()`; a step keeps costly derived state in `_prepared_data`, which is where caching between frames belongs.
* [Dependency contracts and partial reruns](pipelines/dependency-contracts.md) (on main) - Each step declares the source references and processing paths it reads and writes, mostly derived from the `dependency_role` of its arguments; the runtime service uses them to rerun only the steps a change affects.
* [Tracing and pipeline graphs](pipelines/tracing-and-graphs.md) (on main) - `trace` and `trace_watch` record per-step changes in units, dimensionality, shape and NaN counts; graph renderers draw a pipeline as Mermaid, Graphviz or draw.io.
* [Runtime service: sessions, run modes and rollback](pipelines/runtime-service.md) (on main) - A runtime-service session keeps its sources and its `ProcessingData` between requests; runs are full, partial, or auto (partial with a fall-back to full), and a dry run previews the selected steps.
* [Chunked operation](pipelines/chunked-operation.md) (on main) - Chunks run along batch axes such as frames: a complete `ChunkPlan` fixes the source selection and output layout in advance, a `ProvisionalChunkPlan` lets the first chunk fix the layout, and the service fills chunked outputs chunk by chunk.
* [Parallel chunk orchestration](pipelines/parallel-orchestration.md) (designed) - Processing chunks in parallel, with an external runner that schedules the workers and a MoDaCor server that assembles the output, is the recommended design; its implementation is deferred.
* [Frame batches: chunks of several frames](pipelines/frame-batches.md) (designed) - Running chunked operation with more than one frame per chunk, and the step changes a stack of frames needs, are agreed in PR 175 and not built.

## Data

* [ProcessingData, DataBundle and BaseData](data/processing-data.md) (on main) - `ProcessingData` is the mutable workspace of one run: a mapping of names to `DataBundle`s, which map keys to `BaseData` carrying signal, units, uncertainties, weights, axes and the rank of the data.
* [Uncertainty propagation as implemented](data/uncertainty-propagation.md) (on main) - Each `BaseData` carries named absolute uncertainties, propagated independently through arithmetic; Stage 0 of the staged redesign is released (from v1.15.0), Stage 1 is not built.
* [Bounds for shared uncertainty terms (Stage 1)](data/shared-uncertainty-terms.md) (designed) - Stage 1 of the uncertainty redesign gives first-order bounds for uncertainty terms shared between values, conditional on a declared stochastic model; it is designed in an agreed RFC and a normative specification, and not built.
* [Shared data between bundles](data/shared-data-between-bundles.md) (on main) - `CopyDataBundleKeys` attaches entries such as Q, Psi, Omega, masks or `bin_index` from a geometry bundle to a measurement bundle, as deep copies by default or as the same object with `copy: false`.
* [Sources, slice reads and caches](data/sources-and-caches.md) (on main) - Sources of type `hdf`, `csv`, `yaml`, `buffer` and `tiled` all support slice reads; `HDFSource` and `TiledSource` cache complete-array reads, which their `clear_cache()` methods refresh.
* [Sinks](data/sinks.md) (on main) - Sinks write complete results to HDF5, CSV, buffers, Tiled and Plotly JSON, and chunk by chunk to HDF5; `write_processing_data_hdf` writes selected processing paths of a run result.
* [NeXus geometry](data/nexus-geometry.md) (on main) - MoDaCor resolves NeXus transformation chains and detector-frame inputs, for example a sample translation along the beam.
* [Detector pixel units](data/detector-pixel-units.md) (on main) - Detector pixels are dimensionless detector-coordinate units; Pint's display pixel units are removed from MoDaCor's unit registry.

## Correction

* [Choosing modules](correction/choosing-modules.md) (on main) - MoDaCor's processing steps are base modules (arithmetic, masks, indexing, averaging, data handling) and technique modules (scattering geometry and corrections), each with a generated reference page; check them before writing a step.
* [Geometry, binning and averaging](correction/geometry-binning-averaging.md) (on main) - `PixelCoordinates3D` and `XSGeometryFromPixelCoordinates` compute Q, Psi, 2θ, the incidence cosine and the solid angle per pixel; `IndexByCoordinate` bins a coordinate, and `IndexedAverager` averages by bin index with weights and propagated uncertainties.
* [Per-frame profiles from IndexedAverager](correction/batch-axes-in-averaging.md) (designed) - An optional `preserve_batch_axes` argument will let `IndexedAverager` reduce each frame separately onto the bins of the index map, with empty bins kept as NaN with weight 0, so that per-frame profiles also survive chunked operation; agreed in PR 175, not built.
* [Periodic coordinates across the ±π seam](correction/periodic-coordinates.md) (designed) - A small `WrapPeriodicCoordinate` step will let a sector that crosses the ±π seam of an azimuthal angle be binned and averaged as one bin; agreed in PR 175, not built.
* [Grouping pixels into bins in IndexedAverager](correction/averager-grouping-kernel.md) (designed) - `IndexedAverager` groups pixels by bin with `np.unique`, `np.isin` and `np.searchsorted` on every call; the agreed design in PR 175 replaces this with a lookup-table kernel about twice as fast, and drops the earlier idea of caching the grouping.
* [Reductions and curve operations](correction/reductions-and-curve-operations.md) (on main) - Steps that reduce dimensions and work on 1D curves: `ReduceDimensionality`, `Integrate1D`, `ConcatenateDatabundles`, `FindScaleFactor1D`, `SubtractInterpolated1D`, `FindCenterOfMass1D` and `AngleToQ`.
* [Arithmetic with sources and with pipeline data](correction/arithmetic-with-sources.md) (on main) - `Divide`, `Multiply` and `Subtract` take their operand from `IoSources`, and `DivideDatabundles`, `MultiplyDatabundles` and `SubtractDatabundles` from another bundle, with units and uncertainties.
* [Masks](correction/masks.md) (on main) - Masks are integer bit fields in which nonzero means masked; `ThresholdMask`, `DilateMask`, `BitwiseOrMasks`, `ReduceMask` and `ApplyMask` make, combine and apply them.
* [Scattering corrections](correction/scattering-corrections.md) (on main) - Solid-angle, polarisation, detector-efficiency and other corrections are applied per pixel; polarisation and detector efficiency leave out geometry uncertainties by design.
* [Capillary self-absorption](correction/capillary-self-absorption.md) (in progress) - A correction for self-absorption in capillary samples, built in stages; stages 1 to 5 have working implementations.

## Programming

* [Extending MoDaCor](programming/extending-modacor.md) (on main) - New steps start from the correction-module template and register through `ProcessStepRegistry.register()`; the runtime service can load approved custom steps and I/O classes.

# Design records not tied to one capability

* [Pipeline operations backlog](../docs/development/design/pipeline-operations-backlog.md) - service features and refactors still to do.
* [Code-quality remediation](../docs/development/design/code-quality-remediation.md) - an active programme.
* [Documentation architecture](../docs/development/design/documentation-architecture.md) - approved and in use.
* [Documentation refactor plan](../docs/development/design/documentation-refactor-implementation-plan.md) - completed.
