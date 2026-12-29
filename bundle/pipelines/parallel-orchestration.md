---
type: Software
title: "Parallel chunk orchestration"
description: "Processing chunks in parallel, with an external runner that schedules the workers and a MoDaCor server that assembles the output, is the recommended design; its implementation is deferred."
tags: [parallel, chunks, orchestration]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: designed
sources:
  - id: parallel-record
    resource: ../../docs/development/design/external-parallel-runner.md
    title: "Design record: external parallel runner"
---

# Parallel chunk orchestration

The [external parallel runner](../../docs/development/design/external-parallel-runner.md) record recommends that an external runner own worker scheduling, retries, backpressure and the decision to finalise, while the MoDaCor server processes one resolved chunk per worker request, writes it to the registered sink and finalises the chunked output when asked. Its implementation is deferred.[^parallel-record]

## Why it matters

The runner can then use local processes, service sessions, distributed workers or a facility scheduler without changing the correction graph.[^parallel-record]

## Related

* **Requires:** [Chunked operation](chunked-operation.md)
* **See also:** [Runtime service: sessions, run modes and rollback](runtime-service.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^parallel-record]: [Design record: external parallel runner](../../docs/development/design/external-parallel-runner.md).
