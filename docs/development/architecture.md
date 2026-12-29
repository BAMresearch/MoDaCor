# Package architecture

Describes commit 902e64a (2026-12-29).

A pipeline YAML names the steps and their sources and sinks; the runner builds
the step graph and executes it, locally or inside the runtime service. Steps
read and write `ProcessingData`, call numerical kernels, and reach files and
services only through sources and sinks.

```mermaid
flowchart TD
  yaml["pipeline YAML"]
  cmd["cli: the modacor command"]
  client["client: transport facade"]
  server["server: runtime service and sessions"]
  runner["runner: step graph and execution"]
  modules["modules: processing steps"]
  dc["dataclasses: ProcessingData, BaseData, ProcessStep"]
  kernels["geometry and models: numerical and physical kernels"]
  io["io: sources and sinks"]
  store["files, Tiled and buffers"]
  tracer["debug: pipeline tracer"]

  yaml -->|configuration| runner
  cmd -->|local run| runner
  cmd -->|requests| client
  cmd -->|starts the local service| server
  client -->|HTTP requests| server
  server -->|pipeline and session data| runner
  runner -->|executes steps on ProcessingData| modules
  modules -->|reads and writes BaseData| dc
  modules -->|arrays| kernels
  modules -->|"source refs (ref::path)"| io
  io -->|reads and writes| store
  io -->|"IoSources and IoSinks, attached to each step"| runner
  runner -->|"step results and timings"| tracer
```

The packages, all under `src/modacor/`:

- `geometry/` and `models/`: reusable numerical and physical calculations,
  independent of file formats and pipelines.
- `dataclasses/`: shared containers (`BaseData`, `DataBundle`,
  `ProcessingData`) and the step contract (`process_step.py`).
- `io/`: format and transport adapters: HDF5, NeXus, YAML, CSV, Tiled and
  buffers, the source and sink registries, and chunk planning.
- `modules/`: the processing steps, which adapt those capabilities to
  `ProcessingData` and pipeline configuration.
- `runner/`: pipeline loading, schema, graph and local execution
  (`run_pipeline_job`).
- `server/`: the long-lived runtime service; it calls the shared runner rather
  than keeping another scientific execution of its own.
- `client/`: the supported transport facade to the service; it does not
  import server internals.
- `cli.py`: the `modacor` command: local runs (it builds the sources and sinks
  from its options), the local service (`serve`), and driving a service
  through the client.
- `debug/`: the pipeline tracer, which the runner calls after each step when
  tracing is on.

Dependency direction is intentional: `geometry` and `models` come first, then
`io`, `modules`, `runner`, and finally `server` and `client`. A package may use
the ones before it, never the ones after it. Reusable numerical or physical
calculations belong in `geometry` or `models`; file-format access belongs in
`io`; `modules` adapts them to `ProcessingData` and pipeline configuration.
Avoid imports that reverse this direction.

For complete step boundaries and metadata requirements, read the
[module author guide](module-author-guide.md). For I/O contracts, read the
[source and sink guide](io-source-sink-guide.md).
