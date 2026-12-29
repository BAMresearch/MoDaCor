# Pipelines

Writing and running pipelines: configuration, the runner and the command line, the step lifecycle, dependency contracts, tracing, the runtime service and chunked operation.

## Concepts

* [Pipeline configuration and for_each expansion](pipeline-configuration.md) - Pipelines are YAML graphs of steps joined by `requires_steps`; `step_blocks` with `for_each` expand one set of step templates per item, with `${parameter}` substitution and relative references such as `.load_mask`.
* [Running pipelines locally](running-pipelines.md) - `run_pipeline_job` runs a pipeline given as a `Pipeline` object or a YAML path, with optional sources, sinks, an existing `ProcessingData`, selected steps, tracing and a chunk specification; the `modacor` command offers `run`, `serve` and `session`.
* [Step lifecycle and prepared data](step-lifecycle.md) - `ProcessStep.execute()` calls `prepare_execution()` once per preparation cycle, before the first `calculate()`; a step keeps costly derived state in `_prepared_data`, which is where caching between frames belongs.
* [Dependency contracts and partial reruns](dependency-contracts.md) - Each step declares the source references and processing paths it reads and writes, mostly derived from the `dependency_role` of its arguments; the runtime service uses them to rerun only the steps a change affects.
* [Tracing and pipeline graphs](tracing-and-graphs.md) - `trace` and `trace_watch` record per-step changes in units, dimensionality, shape and NaN counts; graph renderers draw a pipeline as Mermaid, Graphviz or draw.io.
* [Runtime service: sessions, run modes and rollback](runtime-service.md) - A runtime-service session keeps its sources and its `ProcessingData` between requests; runs are full, partial, or auto (partial with a fall-back to full), and a dry run previews the selected steps.
* [Chunked operation](chunked-operation.md) - Chunks run along batch axes such as frames: a complete `ChunkPlan` fixes the source selection and output layout in advance, a `ProvisionalChunkPlan` lets the first chunk fix the layout, and the service fills chunked outputs chunk by chunk.
* [Parallel chunk orchestration](parallel-orchestration.md) - Processing chunks in parallel, with an external runner that schedules the workers and a MoDaCor server that assembles the output, is the recommended design; its implementation is deferred.
* [Frame batches: chunks of several frames](frame-batches.md) - Running chunked operation with more than one frame per chunk, and the step changes a stack of frames needs, are agreed in PR 175 and not built.
