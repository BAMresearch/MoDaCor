---
type: Software
title: "Shared data between bundles"
description: "`CopyDataBundleKeys` attaches entries such as Q, Psi, Omega, masks or `bin_index` from a geometry bundle to a measurement bundle, as deep copies by default or as the same object with `copy: false`."
tags: [databundle, aliasing, copy, masks]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: copy-ref
    resource: ../../docs/reference/modules/CopyDataBundleKeys.md
    title: "MoDaCor module reference: CopyDataBundleKeys"
  - id: bitwise-ref
    resource: ../../docs/reference/modules/BitwiseOrMasks.md
    title: "MoDaCor module reference: BitwiseOrMasks"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Shared data between bundles

`CopyDataBundleKeys` attaches entries such as Q, Psi, Omega, masks or `bin_index` from a geometry bundle to a measurement bundle. With `copy: true`, the default, it deep-copies them; with `copy: false` both bundles hold the same `BaseData` object.[^copy-ref]

## Why it matters

Attaching large read-only maps by reference saves memory and time in every run, but only when no later step writes them.[^copy-ref]

## Pitfalls

- A step that changes its input in place, such as `BitwiseOrMasks`, which ORs its sources into the target mask, then changes the shared object, and so the other bundle too.[^bitwise-ref] Attach a key as a copy when a later step writes it; keep read-only maps attached by reference.

## Related

* **Part of:** [ProcessingData, DataBundle and BaseData](processing-data.md)
* **See also:** [Dependency contracts and partial reruns](../pipelines/dependency-contracts.md)
* **See also:** [Masks](../correction/masks.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^copy-ref]: [MoDaCor module reference: CopyDataBundleKeys](../../docs/reference/modules/CopyDataBundleKeys.md).
[^bitwise-ref]: [MoDaCor module reference: BitwiseOrMasks](../../docs/reference/modules/BitwiseOrMasks.md).
