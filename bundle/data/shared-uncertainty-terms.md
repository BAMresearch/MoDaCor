---
type: Software
title: "Bounds for shared uncertainty terms (Stage 1)"
description: "Stage 1 of the uncertainty redesign gives first-order bounds for uncertainty terms shared between values, conditional on a declared stochastic model; it is designed in an agreed RFC and a normative specification, and not built."
tags: [uncertainties, shared-terms, rfc]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: designed
sources:
  - id: rfc-v8
    resource: ../../docs/development/design/uncertainty-propagation-rfc-v8.md
    title: "Design record: uncertainty propagation RFC v8"
  - id: unc-spec
    resource: ../../docs/development/design/uncertainty-propagation-spec.md
    title: "Design record: uncertainty propagation specification"
---

# Bounds for shared uncertainty terms (Stage 1)

Stage 1 of the staged uncertainty redesign is designed: the agreed [RFC v8](../../docs/development/design/uncertainty-propagation-rfc-v8.md) is the basis of the normative [specification](../../docs/development/design/uncertainty-propagation-spec.md).[^rfc-v8][^unc-spec] Its bounds are first-order and conditional on the declared stochastic model and eligibility rules; neither Stage 0 nor Stage 1 is described as correlation-correct, and signed source responses are left to a later Stage 2.[^unc-spec] Stage 1 is not implemented, and its work plan is in preparation.

## Why it matters

The current model treats every named term as independent, so terms shared between pixels or steps, such as calibration factors or geometry, are either treated as independent or, in some corrections, left out on purpose.[^unc-spec]

## Related

* **Requires:** [Uncertainty propagation as implemented](uncertainty-propagation.md)
* **See also:** [Scattering corrections](../correction/scattering-corrections.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^rfc-v8]: [Design record: uncertainty propagation RFC v8](../../docs/development/design/uncertainty-propagation-rfc-v8.md).
[^unc-spec]: [Design record: uncertainty propagation specification](../../docs/development/design/uncertainty-propagation-spec.md).
