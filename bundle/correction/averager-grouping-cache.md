---
type: Software
title: "Caching the averager's pixel grouping"
description: "`IndexedAverager` rebuilds its pixel grouping on every call, although it depends only on the index map; PR 175 proposes caching it in the step's prepared data, keyed by the index map's content."
tags: [indexedaverager, cache, prepared-data, performance]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: proposed
sources:
  - id: pr175
    resource: https://github.com/BAMresearch/MoDaCor/pull/175
    title: "MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates"
---

# Caching the averager's pixel grouping

`IndexedAverager` rebuilds its pixel grouping on every call, although the grouping depends only on the index map. PR 175 proposes caching it in the step's prepared data, keyed by the processing key, the index key, the map's shape and dtype and a hash of its content, and cleared by the averager's `prepare_execution()`.[^pr175]

## Why it matters

In a frame-by-frame run the index map is the same for every frame, so the grouping need only be built once per run.[^pr175]

## Related

* **Requires:** [Step lifecycle and prepared data](../pipelines/step-lifecycle.md)
* **Part of:** [Geometry, binning and averaging](geometry-binning-averaging.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^pr175]: [MoDaCor PR 175: design record for batch axes in IndexedAverager and periodic coordinates](https://github.com/BAMresearch/MoDaCor/pull/175).
