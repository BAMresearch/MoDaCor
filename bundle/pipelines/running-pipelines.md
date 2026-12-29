---
type: Software
title: "Running pipelines locally"
description: "`run_pipeline_job` runs a pipeline given as a `Pipeline` object or a YAML path, with optional sources, sinks, an existing `ProcessingData`, selected steps, tracing and a chunk specification; the `modacor` command offers `run`, `serve` and `session`."
tags: [runner, cli, run_pipeline_job]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: local-doc
    resource: ../../docs/processing/local-execution.md
    title: "MoDaCor documentation: Local execution"
  - id: cli-doc
    resource: ../../docs/reference/cli.md
    title: "MoDaCor documentation: command-line reference"
  - id: deps-doc
    resource: ../../docs/processing/dependencies-and-partial-runs.md
    title: "MoDaCor documentation: Dependencies and partial reruns"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Running pipelines locally

`run_pipeline_job` in `src/modacor/runner/pipeline_runner.py` runs a pipeline given as a parsed `Pipeline` or as a YAML path. It takes optional sources and sinks, an existing `ProcessingData`, `selected_step_ids`, `stop_after`, tracing, `capture_partial_on_error` and a `chunk_spec`.[^code] The command line offers `modacor run`, `modacor serve` and `modacor session`.[^cli-doc]

## Why it matters

It is the one execution path: the command line and the runtime service both call the shared runner rather than keeping their own.[^code]

## Details

- How to run a pipeline locally: [local execution](../../docs/processing/local-execution.md).[^local-doc]
- The runner attaches the `ProcessingData`, `IoSources` and `IoSinks` to each step before executing it, and reports each step to the tracer when tracing is on.[^code]

## Pitfalls

- A YAML path builds a new `Pipeline`, and so new step instances, on every call; pass the parsed `Pipeline` to reuse the steps and their prepared data.[^code]
- Selected execution changes the `ProcessingData` it is given in place. The caller provides valid prerequisites, and copies the data first if the previous state must be kept.[^deps-doc]

## Related

* **Requires:** [Pipeline configuration and for_each expansion](pipeline-configuration.md)
* **Has part:** [Step lifecycle and prepared data](step-lifecycle.md)
* **See also:** [Runtime service: sessions, run modes and rollback](runtime-service.md)
* **See also:** [Tracing and pipeline graphs](tracing-and-graphs.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
[^cli-doc]: [MoDaCor documentation: command-line reference](../../docs/reference/cli.md).
[^local-doc]: [MoDaCor documentation: Local execution](../../docs/processing/local-execution.md).
[^deps-doc]: [MoDaCor documentation: Dependencies and partial reruns](../../docs/processing/dependencies-and-partial-runs.md).
