---
type: Software
title: "Tracing and pipeline graphs"
description: "`trace` and `trace_watch` record per-step changes in units, dimensionality, shape and NaN counts; graph renderers draw a pipeline as Mermaid, Graphviz or draw.io."
tags: [tracing, debugging, graphs, mermaid]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: tracing-doc
    resource: ../../docs/processing/tracing-and-provenance.md
    title: "MoDaCor documentation: Tracing and debugging"
  - id: graphs-doc
    resource: ../../docs/processing/pipeline-graphs.md
    title: "MoDaCor documentation: Pipeline graphs"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Tracing and pipeline graphs

With `trace` and `trace_watch`, the runner records per-step changes in units, dimensionality, shape and NaN counts (`src/modacor/debug/pipeline_tracer.py`).[^tracing-doc] Graph renderers in `src/modacor/runner/pipeline_graph_rendering.py` draw the pipeline as Mermaid, Graphviz or draw.io.[^graphs-doc]

## Why it matters

Tracing finds the step where units, shapes or NaNs go wrong without printing whole objects; the graphs show a pipeline's structure for review and documentation.[^tracing-doc]

## Pitfalls

- The tracer counts NaN values; it does not count infinities or other invalid values.[^code]

## Related

* **Part of:** [Running pipelines locally](running-pipelines.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^tracing-doc]: [MoDaCor documentation: Tracing and debugging](../../docs/processing/tracing-and-provenance.md).
[^graphs-doc]: [MoDaCor documentation: Pipeline graphs](../../docs/processing/pipeline-graphs.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
