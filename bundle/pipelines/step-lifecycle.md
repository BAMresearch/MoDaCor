---
type: Software
title: "Step lifecycle and prepared data"
description: "`ProcessStep.execute()` calls `prepare_execution()` once per preparation cycle, before the first `calculate()`; a step keeps costly derived state in `_prepared_data`, which is where caching between frames belongs."
tags: [processstep, lifecycle, caching, prepared-data]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: author-guide
    resource: ../../docs/development/module-author-guide.md
    title: "MoDaCor documentation: Module author guide"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Step lifecycle and prepared data

`ProcessStep.execute()` calls `prepare_execution()` once per preparation cycle, before the first `calculate()`, and a step keeps costly derived state in `_prepared_data`. `PixelCoordinates3D` and `XSGeometryFromPixelCoordinates` use it for their geometry.[^author-guide][^code]

## Why it matters

Prepared data is the designed place for state that a step reuses across calls, such as geometry maps, so that a frame-by-frame run need not recompute it.[^author-guide]

## Details

- The implementation is `src/modacor/dataclasses/process_step.py`; the contract is in the [module author guide](../../docs/development/module-author-guide.md).[^code]

## Pitfalls

- `reset()` clears `_prepared_data`, but a configuration update through `modify_config_by_dict()` only marks the step as unprepared: `prepare_execution()` runs again and `_prepared_data` is kept unless the step clears it. Rebuild or clear configuration-dependent state in `prepare_execution()`.[^code]
- Prepared data does not notice when its inputs in `ProcessingData` or in the `IoSources` change between runs.[^code]

## Related

* **Part of:** [Running pipelines locally](running-pipelines.md)
* **See also:** [Runtime service: sessions, run modes and rollback](runtime-service.md)
* **See also:** [Grouping pixels into bins in IndexedAverager](../correction/averager-grouping-kernel.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^author-guide]: [MoDaCor documentation: Module author guide](../../docs/development/module-author-guide.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
