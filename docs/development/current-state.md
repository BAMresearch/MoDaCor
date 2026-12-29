# Current state

What works, what is broken or incomplete, and what comes next. Rewrite this
page when it is out of date; history goes in the changelog and the git log.
Design records are listed in the [design index](design/index.md).

## Works

- Pipelines from YAML, including `step_blocks` and `for_each` expansion, run
  locally (`modacor` command, `run_pipeline_job`) or in the runtime service,
  with sessions, partial reruns of dirty steps and rollback snapshots.
- `BaseData` carries units and named uncertainties through arithmetic,
  including Stage 0 of the staged uncertainty redesign (from v1.15.0).
- Sources and sinks for HDF5, NeXus, YAML, CSV, Tiled and in-memory buffers;
  NeXus geometry; chunked processing driven from outside, with chunked
  outputs in the service.
- Processing steps for geometry, binning and averaging, reductions and curve
  operations, arithmetic, masks, scattering corrections and pixel units; see
  the [module reference](../reference/modules/index.md).

## Broken or incomplete

- Stage 1 of the uncertainty redesign (correlated terms) is designed, not
  built. `PolarizationCorrection` propagates no uncertainty from `TwoTheta` or
  `Psi`, and `DetectorEfficiencyCorrection` none from `CosAlpha`, by design
  until then.
- Uncertainties from scalar sources, such as transmission or flux, are
  broadcast to full detector-sized arrays by per-pixel arithmetic, which costs
  memory and time.
- `IndexedAverager` reduces batch axes away, so a provisional chunk plan
  cannot keep per-frame curves through it; `ConcatenateDatabundles` accepts 1D
  input only.
- The chunked-sink plan and capillary self-absorption are in progress;
  parallel orchestration is designed, not built; the Tiled I/O has steps left
  before facility deployment.

## Next steps

1. Build the project bundle in `bundle/`, taking over the capability map
   proposed in [PR 176](https://github.com/BAMresearch/MoDaCor/pull/176).
2. Decide the open questions of
   [PR 175](https://github.com/BAMresearch/MoDaCor/pull/175) (batch axes in
   `IndexedAverager`, periodic coordinates, frame batches, a grouping cache),
   then implement its milestones.
3. Prepare the work plan for Stage 1 of the uncertainty redesign.

## Open questions

- The open questions of [PR 175](https://github.com/BAMresearch/MoDaCor/pull/175),
  listed at the end of its proposed design record.
