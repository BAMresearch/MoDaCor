---
type: Software
title: "Capillary self-absorption"
description: "A correction for self-absorption in capillary samples, built in stages; stages 1 to 5 have working implementations."
tags: [absorption, capillary, corrections]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: correction
x-bsb-stance: consensus
x-capability-status: in-progress
sources:
  - id: capillary-doc
    resource: ../../docs/modules/capillary-self-absorption.md
    title: "MoDaCor documentation: Capillary self-absorption"
  - id: capillary-record
    resource: ../../docs/development/design/capillary-self-absorption.md
    title: "Design record: capillary self-absorption"
---

# Capillary self-absorption

The self-absorption correction for capillary samples is built in stages; stages 1 to 5 have working implementations, and the [design record](../../docs/development/design/capillary-self-absorption.md) says what remains.[^capillary-doc][^capillary-record]

## Why it matters

In a capillary the path length through the sample differs per ray; the correction combines those path lengths with the material's attenuation (`modacor.models.attenuation`).[^capillary-record]

## Related

* **See also:** [Scattering corrections](scattering-corrections.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^capillary-doc]: [MoDaCor documentation: Capillary self-absorption](../../docs/modules/capillary-self-absorption.md).
[^capillary-record]: [Design record: capillary self-absorption](../../docs/development/design/capillary-self-absorption.md).
