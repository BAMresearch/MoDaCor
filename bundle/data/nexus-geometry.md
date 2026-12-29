---
type: Software
title: "NeXus geometry"
description: "MoDaCor resolves NeXus transformation chains and detector-frame inputs, for example a sample translation along the beam."
tags: [nexus, geometry, transformations]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# NeXus geometry

`src/modacor/io/nexus/geometry.py` resolves NeXus transformation chains and detector-frame inputs, for example a sample translation along the beam.[^code]

## Why it matters

Geometry stored in NeXus files can then drive the geometry steps directly, without hand-copied constants.[^code]

## Related

* **See also:** [Sources, slice reads and caches](sources-and-caches.md)
* **See also:** [Geometry, binning and averaging](../correction/geometry-binning-averaging.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
