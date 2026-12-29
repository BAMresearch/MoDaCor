---
type: Software
title: "Pipeline configuration and for_each expansion"
description: "Pipelines are YAML graphs of steps joined by `requires_steps`; `step_blocks` with `for_each` expand one set of step templates per item, with `${parameter}` substitution and relative references such as `.load_mask`."
tags: [pipeline, yaml, configuration, for-each]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: config-doc
    resource: ../../docs/processing/pipeline-configuration.md
    title: "MoDaCor documentation: Pipeline configuration"
  - id: foreach-record
    resource: ../../docs/development/design/pipeline-foreach-expansion.md
    title: "Design record: for_each expansion"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Pipeline configuration and for_each expansion

A pipeline is a YAML graph of steps, each naming the steps it requires (`requires_steps`). Repeated lanes, such as one per detector or per sample position, are written once as a `step_blocks` entry with a `for_each` mapping of item IDs to their parameters: the block's step templates are expanded once per item, with `${parameter}` substitution and relative references such as `.load_mask` to steps of the same expansion.[^config-doc]

## Why it matters

Most instrument pipelines repeat the same steps per detector or per position. Writing them as one template keeps the lanes identical and the YAML short; explicit `steps` documents remain valid, and the `step_blocks` schema is additive.[^foreach-record]

## Details

- The schema is defined in `src/modacor/runner/pipeline_schema.py` and documented in the [pipeline schema reference](../../docs/reference/pipeline-schema.md).[^code]
- The design and its decisions are in the [for_each design record](../../docs/development/design/pipeline-foreach-expansion.md).[^foreach-record]

## Related

* **Leads to:** [Running pipelines locally](running-pipelines.md)
* **See also:** [Dependency contracts and partial reruns](dependency-contracts.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^config-doc]: [MoDaCor documentation: Pipeline configuration](../../docs/processing/pipeline-configuration.md).
[^foreach-record]: [Design record: for_each expansion](../../docs/development/design/pipeline-foreach-expansion.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
