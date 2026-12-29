---
type: Software
title: "Dependency contracts and partial reruns"
description: "Each step declares the source references and processing paths it reads and writes, mostly derived from the `dependency_role` of its arguments; the runtime service uses them to rerun only the steps a change affects."
tags: [dependencies, partial-run, contracts]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: deps-doc
    resource: ../../docs/processing/dependencies-and-partial-runs.md
    title: "MoDaCor documentation: Dependencies and partial reruns"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Dependency contracts and partial reruns

Each step declares `source_refs`, `processing_reads` and `processing_writes`, mostly derived from the `dependency_role` of its arguments. The runtime service uses them to find the steps affected by a changed source or processing path (`find_dirty_step_ids` in `src/modacor/server/execution.py`), and reruns only those.[^deps-doc][^code]

## Why it matters

Partial reruns make interactive work in a session fast: changing one input reruns only what depends on it.[^deps-doc]

## Details

- Writing contracts for a new step: "Dependency contracts and partial reruns" in the project skill (`.agents/skills/project/SKILL.md`) and the module author guide; the access-trace test is `tests/_contract_trace.py`.[^code]

## Pitfalls

- Contracts name bundle keys, not objects. A key attached by reference to two bundles and changed in place by one step changes both, although the contract shows a write to one bundle only.[^code]

## Related

* **Leads to:** [Runtime service: sessions, run modes and rollback](runtime-service.md)
* **See also:** [Shared data between bundles](../data/shared-data-between-bundles.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^deps-doc]: [MoDaCor documentation: Dependencies and partial reruns](../../docs/processing/dependencies-and-partial-runs.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
