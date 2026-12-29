---
type: Software
title: "Chunked operation"
description: "Chunks run along batch axes such as frames: a complete `ChunkPlan` fixes the source selection and output layout in advance, a `ProvisionalChunkPlan` lets the first chunk fix the layout, and the service fills chunked outputs chunk by chunk."
tags: [chunks, frames, chunk-plan, batch]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: chunked-doc
    resource: ../../docs/processing/chunked-processing.md
    title: "MoDaCor documentation: Chunked processing"
  - id: buffers-doc
    resource: ../../docs/server/buffers-and-chunked-outputs.md
    title: "MoDaCor documentation: Buffers and chunked outputs"
  - id: chunked-record
    resource: ../../docs/development/design/chunked-operation.md
    title: "Design record: chunked operation"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Chunked operation

Chunks run along batch axes, for example frames, and a `ChunkSpec` names one chunk. A complete `ChunkPlan` declares the source selection and the output layout in advance. A `ProvisionalChunkPlan` declares only the driver, its axis rules and the outputs; the first chunk then acts as the schema pilot that fixes the output layout.[^chunked-record] The service offers chunked-output resources that are created, filled chunk by chunk, finalised and reopened; later chunks can reuse reference branches through partial runs.[^buffers-doc]

## Why it matters

Long or operando measurements do not fit in memory as one run; chunks bound the memory and let output grow as data arrive.[^chunked-record]

## Details

- Processing driven from outside, chunk by chunk, is on main. The [chunked-sink implementation plan](../../docs/development/design/chunked-sink-implementation-plan.md) is in progress, and the [beamline validation](../../docs/development/design/chunked-beamline-validation.md) records the tests on real data.
- How to run chunked processing: [chunked processing](../../docs/processing/chunked-processing.md).[^chunked-doc]
- Code: `src/modacor/io/chunking.py`, `src/modacor/io/chunk_planning.py`, `src/modacor/server/chunked_outputs.py`.[^code]

## Pitfalls

- Provisional resolution requires every output to keep the driver's leading batch dimensions, and rejects a step that reduces them away; `IndexedAverager` does so today (see [per-frame profiles](../correction/batch-axes-in-averaging.md)).[^chunked-record]
- Memory includes the reusable background working set and the source caches, not only the chunk.[^chunked-record]

## Related

* **Leads to:** [Parallel chunk orchestration](parallel-orchestration.md)
* **Leads to:** [Frame batches: chunks of several frames](frame-batches.md)
* **See also:** [Per-frame profiles from IndexedAverager](../correction/batch-axes-in-averaging.md)
* **See also:** [Sources, slice reads and caches](../data/sources-and-caches.md)
* **See also:** [Runtime service: sessions, run modes and rollback](runtime-service.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^chunked-record]: [Design record: chunked operation](../../docs/development/design/chunked-operation.md).
[^buffers-doc]: [MoDaCor documentation: Buffers and chunked outputs](../../docs/server/buffers-and-chunked-outputs.md).
[^chunked-doc]: [MoDaCor documentation: Chunked processing](../../docs/processing/chunked-processing.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
