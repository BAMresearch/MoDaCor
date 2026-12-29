---
type: Procedure
title: "Extending MoDaCor"
description: "New steps start from the correction-module template and register through `ProcessStepRegistry.register()`; the runtime service can load approved custom steps and I/O classes."
tags: [extending, registry, custom-steps, io]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: author-guide
    resource: ../../docs/development/module-author-guide.md
    title: "MoDaCor documentation: Module author guide"
  - id: io-guide
    resource: ../../docs/development/io-source-sink-guide.md
    title: "MoDaCor documentation: I/O source and sink guide"
  - id: custom-doc
    resource: ../../docs/server/custom-steps-and-io.md
    title: "MoDaCor documentation: Custom steps and I/O"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Extending MoDaCor

New steps start from `docs/templates/correction_module_template.py` and register through `ProcessStepRegistry.register()` (`src/modacor/runner/process_step_registry.py`).[^author-guide][^code] The runtime service can load approved custom steps and I/O classes, and the shared builders in `src/modacor/io/runtime_support.py` create sources and sinks from specifications.[^custom-doc][^io-guide]

## Why it matters

One registry and one set of builders keep custom steps and I/O on the same paths as the built-in ones.[^author-guide]

## Details

- The rules for a new public step are in the project skill (`.agents/skills/project/SKILL.md`, "Contracts") and the [contribution checklist](../../docs/development/contribution-checklist.md).

## Related

* **See also:** [Choosing modules](../correction/choosing-modules.md)
* **See also:** [Sources, slice reads and caches](../data/sources-and-caches.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^author-guide]: [MoDaCor documentation: Module author guide](../../docs/development/module-author-guide.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
[^custom-doc]: [MoDaCor documentation: Custom steps and I/O](../../docs/server/custom-steps-and-io.md).
[^io-guide]: [MoDaCor documentation: I/O source and sink guide](../../docs/development/io-source-sink-guide.md).
