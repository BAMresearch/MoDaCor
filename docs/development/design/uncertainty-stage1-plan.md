# Uncertainty propagation Stage 1: work plan

| | |
| --- | --- |
| **Status** | Draft for review (2026-11-07). Codex reviews it in iterations with Claude (review log, §7), and then the maintainer approves it. Work begins after approval, once the instrument examples in MoDaCor-examples run end to end. |
| **Normative source** | [Uncertainty propagation specification](uncertainty-propagation-spec.md), §§5–13. This plan only orders and sizes the work. Where the two differ, the specification wins; a gap or contradiction found during implementation is resolved in the specification (its change control) and recorded in its Appendix B. |
| **Background** | [RFC v8](uncertainty-propagation-rfc-v8.md) for rationale. Stage 0 shipped as R17 of the [code-quality remediation](code-quality-remediation.md). |
| **Out of scope** | Stage 2 (signed source responses, lineages, fit covariance) and R19 (Q uncertainty and resolution), which depends on Stage 2. Stage 1 must respect the constraints in specification §12. |

## 1. What Stage 1 delivers

Stage 0 keeps one dictionary of named uncertainty estimates per `BaseData`
and propagates every term as independent. Stage 1 adds the state needed to
handle contributions that are **shared** between elements (a transmission or
thickness factor, a broadcast background, an interpolated curve), without
counting them as independent:

- a per-`BaseData` state with semantics (alternative estimators or
  independent components), estimator targets, the shared bound `S`, the
  independence approximation `T`, multiplicity terms `ek`/`k`, origins,
  a bound status and coverage (§5);
- operator rules for arithmetic, reductions, linear maps and indexing
  (§6.1–6.7), origin tracking and status (§6.8), producer transitions (§6.9)
  and the two combination modules (§6.10);
- coverage and model-completeness reporting (§7);
- named output fields, a policy for single-field formats, and provenance (§8);
- pipeline-, step- and data-level configuration (§9).

Outputs then carry a lower bound, an independence approximation and an upper
bound per estimate, with a status saying when the bounds are guaranteed for
the declared model (§6.7).

## 2. How the work is run

The same arrangement as the code-quality remediation:

- **Roles.** Codex implements one task per brief. Claude writes the briefs,
  keeps the status table below, and reviews each task independently: it
  re-runs the tests, checks real data and does not rely on reported counts.
  The maintainer relays briefs and reports, and decides the open questions
  in §4.
- **One task, one branch, one PR.** Tasks are merged to `main` as they are
  approved, behind the feature flag `uncertainty.stage1` (default off). A
  long-lived Stage 1 branch is avoided, because `BaseData` and the modules
  keep changing underneath it.
- **Flag off means no change.** Until activation (U20), every task must leave
  results with the flag off identical to the baseline from U0: same keys and
  units, values within `rtol=1e-12`. Comparisons of two computation paths use
  `rtol=1e-12`, never `assert_array_equal` (1-ulp differences between
  platforms failed CI in PR #156).
- **Tests are named after the specification.** Each task lists the
  acceptance tests from specification §11.2 (T1-xx) that it must pass. Tests
  run against real `BaseData` objects and modules, not only a prototype.
- **Checks before each PR.** Focused tests, the full suite, `tox -e py312`,
  `lint`, `docs` and `manifest`, and the example tests in MoDaCor-examples.
- **Commits and releases.** New behaviour behind the flag is `feat:`, so
  merges make minor releases. Activation changes outputs (σ_indep is not
  bit-identical to Stage 0, P0) and is released as a minor version with an
  entry in `docs/processing/interface-migrations.md`. Never `type!:` or
  `BREAKING CHANGE:` (versioning policy until v2.0).
- **STOP and ask** when the specification is ambiguous or seems wrong for real
  data, when a flag-off result changes, when memory overhead exceeds the
  T1-27 target, or when a module cannot follow a rule without a scientific
  choice.

## 3. Status

| ID | Task | Package | Size | Depends on | Status |
| --- | --- | --- | --- | --- | --- |
| U0 | Flag-off baseline and memory profile | prerequisite | S–M | working examples | planned |
| U1 | `ElementaryId` type, issuance and serialisation | S1-0 | S | — | planned |
| U2 | Pipeline-level `uncertainty:` configuration and the flag | foundation | S–M | D5 | planned |
| U3 | Stage 1 state on `BaseData` | foundation | M | U1, U2, D2–D4 | planned |
| U4 | Semantics and estimator targets in producers | S1-A | M | U3 | planned |
| U5 | Alternatives rules, fills and component deduplication | S1-A | M | U4 | planned |
| U6 | Producer transitions from `propagate_to_all` | S1-A | S–M | U4 | planned |
| U7 | `CombineUncertainties` and `CombineUncertaintiesMax` | S1-A | S | U4 | planned |
| U8 | Entry into `S`/`T`, binary and unary propagation, output assembly | S1-B | L | U3 | planned |
| U9 | Reductions and multiplicity consumption | S1-B | M | U8 | planned |
| U10 | SC-1 estimator selection at the shared boundary | S1-B | M | U5, U8 | planned |
| U11 | Fan-out declarations for linear maps and indexing | S1-B | M | U9 | planned |
| U12 | Origins, exclusions and bound status | S1-B | M–L | U8, U1 | planned |
| U13 | Declared shared contributions (B2′, `declare_shared`) | S1-B | M | U8, U12 | planned |
| U14 | Stage 1 awareness for every in-repo module; B7 for external ones | S1-B | M–L | U4–U13 | planned |
| U15 | Sinks: named fields, single-field policy, provenance | S1-B | M–L | U8, U12 | planned |
| U16 | Property and Monte Carlo validation | S1-B | M | U8–U13 | planned |
| U17 | Coverage and model completeness | S1-C | M | U2, U3, U15 | planned |
| U18 | Memory benchmark against the baseline | S1-B | S | U0, U14 | planned |
| U19 | Public guide regenerated from the specification | S1-DOC | M | U4–U17 | planned |
| U20 | End-to-end verification and public activation | activation | M | all | planned |

Sizes: XS under an hour, S a few hours, M about a day, L several days (as in
the remediation tracker). The specification's gates (§10) apply: U1 is
reviewed before any S1-A task starts, S1-A is never enabled without S1-B, and
public activation needs S1-A, S1-B, S1-C and S1-DOC verified end to end.

## 4. Decisions needed before U2 and U3

| ID | Question | Recommendation |
| --- | --- | --- |
| D1 | Merge each task behind the flag, or keep a Stage 1 branch? | Merge per task behind the flag (§2). |
| D2 | Where the §5.1 state lives | One `attrs` class (for example `UncertaintyState`) held by `BaseData`, so the Stage 1 fields travel together through `copy`, `indexed`, unit conversion and serialisation. |
| D3 | What happens to the public `BaseData.uncertainties` mapping | Keep it as the name of the estimates mapping (`estimates` in §5.1), so the 17 modules and user code that read it keep working; Stage 1 fields are added beside it. |
| D4 | How flag-off and flag-on rules coexist | The Stage 0 and Stage 1 key rules differ (compare T0-05 with T1-18), so the flag selects the rule set at the operation. Stage 1 arrays stay `None` with the flag off, which keeps flag-off memory and results unchanged. |
| D5 | How steps see the pipeline-level configuration | Pipelines today accept only `name` and `steps`. A top-level `uncertainty:` block is parsed and validated by `Pipeline` and passed to steps as run configuration. It must not be copied into a `DataBundle` (AGENTS.md: static configuration is not pipeline data). |
| D6 | Chunked processing | Decide before U9 whether Stage 1 must support reductions that span chunks at activation, or whether chunked runs reject the flag until a follow-up. Recommendation: reject at first, with a clear error. |
| D7 | Configuration key spelling (specification Appendix B.7) | Follow existing MoDaCor conventions; record the final names in the specification. |

## 5. Tasks

Specification sections are given as §n. "Tests" lists the acceptance tests
each task must make pass; all tasks also keep the flag-off baseline.

### U0. Flag-off baseline and memory profile

Record the outputs of every example pipeline in MoDaCor-examples (the
instrument examples now being completed), with their units and uncertainty
keys, and a memory profile of a representative Eiger2 4M pipeline. Add a test
harness that compares a run against the baseline at `rtol=1e-12`. This is the
safety net for every later task, and the starting point for T1-27.

### U1. `ElementaryId` (S1-0)

§5.3. A frozen `attrs` type `(kind, uid, label, created_by)` with `kind` in
`component`, `origin`, `source`, `lineage`; UUID4 issuance helpers for
origins (per load event) and components; no ID derived from a path (P2).
Serialisation through the processing-data HDF sink round-trips unchanged.
Stage 1 issues only `origin` and `component` (and `source` as provenance
only). Gate: reviewed before S1-A starts. Tests: the ID part of T1-26.

### U2. Pipeline configuration and the flag

§9.1, D5, D7. The `uncertainty:` block with `stage1` (the flag), `mode`
(`permissive` default, `strict`), `model_completeness`, `model_reference`,
`shared_estimate_selection`, `single_field_policy` and `reject_fill`,
validated with `attrs` converters and validators; unknown keys rejected with
the usual "did you mean" hint. Written to pipeline provenance. No behaviour
change.

### U3. Stage 1 state on `BaseData`

§5.1–5.2, D2–D4. The state class and `EstimatorTarget(measurand, statistic)`
with the two statistic values. All fields survive `copy`, `indexed`, unit
conversion, unary operations and serialisation (§5.1, last line). With the
flag off the state is empty and nothing changes. Tests: the state part of
T1-26.

### U4. Semantics and estimator targets (S1-A)

§5.1–5.2. Producers declare their semantics and targets:
`PoissonUncertainties` (standard uncertainty of the signal), and the scatter
SEM (standard uncertainty of the mean) and STD (stored in `spreads`) created
by `IndexedAverager` and by the static-metadata mean in `models.statistics`
(`prepare_static_scalar`). Other objects default to `components`. Tests: the
spread part of T1-23 and T1-17.

### U5. Alternatives rules (S1-A)

§6.2 tables. Alternatives × alternatives and alternatives × components,
pairwise propagation, the single-estimate fill with `filled_from` and
`reject_fill`, the explicit step-level `fill` mapping, ComponentId
deduplication, and rejection of mixed wildcards before mutation. Tests:
T1-18, T1-19, T1-20.

### U6. Producer transitions (S1-A)

§6.9, §9.2 `propagate_to_all_role`. The four roles, applied before any
mutation, never exposing a mixed mapping; the Stage 0 legacy fold (R0.4) stays
the flag-off behaviour. Tests: T1-21.

### U7. Combination modules (S1-A)

§6.10. `CombineUncertainties` only on declared components;
`CombineUncertaintiesMax` only on alternatives with compatible targets;
neither touches `propagate_to_all`. Tests: T1-23.

### U8. Shared bound and independence approximation (S1-B)

§6.1 rules B1 and B2 (entry), §6.2 propagation of `S` (linear) and `T`
(quadrature), §6.3 unary operations, §6.7 output assembly (σ⁻, σ_indep, σ⁺).
In-place operations keep Stage 0's compute-then-install and alias safety
(I0.8, S0.5). Consider the scalar form `S = ρ·|signal|` (§5.1) where all
shared contributions are multiplicative, to save memory. Tests: T1-01,
T1-02, T1-03, T1-05.

### U9. Reductions (S1-B)

§6.4. Weighted means, sums and integrals with fixed coefficients, B6c
consumption of `ek`, data-dependent weights setting `not_guaranteed` (E4)
unless declared handled. Covers the kernels in `models.reduction` and
`models.integration` used by `ReduceDimensionality`, `IndexedAverager` and
`Integrate1D`. Tests: the reduction parts of T1-01–T1-05.

### U10. SC-1 selection (S1-B)

§6.1 items 2–8, §9.2 `shared_estimate`. Eligibility by target, implicit
selection of a sole eligible estimate, explicit step- then pipeline-level
selection, strict-mode error, the permissive envelope with `envelope_used`,
and the provenance record of each entry. Tests: T1-14, T1-15, T1-16, T1-17.

### U11. Fan-out declarations (S1-B)

§6.5. B6a, B6b, B6b-idx and B6d, and the operator list in §6.5:
`SubtractInterpolated1D` (linear and nearest), the interpolation in
`FindScaleFactor1D.prepare_scale_fit_data`, advanced indexing in
`BaseData.indexed`, `ConcatenateDatabundles` (disjoint origins, else E2), and
the B5 reducers. Tests: T1-06, T1-07, T1-08, T1-09.

### U12. Origins and status (S1-B)

§6.8. Origin issuance per load event (sources and `AppendProcessingData`),
union propagation, the `fit` channel for `FindScaleFactor1D` results, the
`not_guaranteed` rules (E2, E3, E4) and the strict-mode errors. Tests: T1-12,
T1-13.

### U13. Declared shared contributions (S1-B)

§6.1 B2′, §9.2 `<operand>_uncertainties_roles` and `declare_shared`. Response
magnitudes from thickness, transmission and μ-derived factors, and reused
measurements (E1). This is also where the geometry sensitivities that R16
deferred (rows 1–5: attenuator plate, detector efficiency, flat-plate
self-absorption, polarization, Psi) can enter as shared contributions instead
of being omitted. Tests: T1-04.

### U14. Module awareness and B7 (S1-B)

§6.6. Audit the 47 Python files under `modules/` (17 touch uncertainties
directly) and make
each Stage 1-aware: declare semantics, targets, fan-out and coverage where it
creates values. Implement B7 for external modules: the permissive legacy fold
with `legacy_folded` and one warning per step; the strict-mode error. Update
the module documentation metadata. Tests: T1-22, plus each module's focused
tests with the flag on.

### U15. Sinks and provenance (S1-B)

§8. Named fields (§8.1) in the HDF processing sink, the chunked HDF sink and
the Tiled sink; the single-field policy with labels for the CSV sink (§8.2),
with a side file where the format has no metadata slot; the provenance record
(§8.3); the public status gate (§8.4). MoDaCor has no NXcanSAS sink yet;
whichever task adds one applies the same single-field policy to `Idev`.
Tests: T1-25, T1-26.

### U16. Property and Monte Carlo validation (S1-B)

T1-10 (at least 1200 random pipelines over all B3–B6 operator classes, three
seeds), T1-11 (the same test with multiplicity tracking disabled must fail),
and T1-28 (Monte Carlo agreement for T1-05 and the fit cases). The reference
implementation `stage1_bound.py` (specification Appendix C) can serve as an
oracle for single-alternative cases; it is not in this repository, so the
maintainer needs to supply it before this task.

### U17. Coverage and model completeness (S1-C)

§7. Coverage values and worst-of propagation; IO data `unquantified` unless
an uncertainty source is configured; module-declared coverage (masks,
indices, bin edges and fit diagnostics are `exact`); the pipeline-level
`model_completeness` and `model_reference` written to every output. Tests:
T1-24 and the status-gate part of T1-25.

### U18. Memory benchmark

T1-27 on the U0 pipeline: report the overhead of `S`, `T` and `ek`; the
target is at most two extra frame-sized arrays per `BaseData` beyond the
estimates. If it is exceeded, STOP and decide with the maintainer (the scalar
`S` form, or dropping `T` where it equals `S`).

### U19. Public guide (S1-DOC)

§13. Regenerate `docs/data-model/uncertainty-propagation.md` from the
specification with the worked examples listed in §13, run those examples as
tests, check that the operator tables match the specification, and cite the
references listed there.

### U20. Verification and activation

Run every example pipeline with the flag on in permissive and strict modes.
Review the differences from the U0 baseline per instrument, with real data,
and explain each in the release notes. Then decide with the maintainer
whether activation turns the flag on by default. Release as a minor version
with an `interface-migrations.md` entry.

## 6. Risks

- **Breadth.** Every in-repo module must be Stage 1-aware at activation
  (§6.6). U14 is the largest review load; it is split per module group if
  needed.
- **Memory.** `S`, `T` and `ek` can add frame-sized arrays to every
  `BaseData` (U18).
- **Chunked processing.** Reductions across chunks and provenance merging in
  the chunked sink (D6).
- **Specification gaps.** Real modules will raise cases the specification
  does not cover. These are answered in the specification, not worked around
  in code.
- **Stage 2.** Stage 2 replaces `S`, `T` and `ek` (§12). Stage 1 code should
  not add compatibility layers that Stage 2 would have to keep.

## 7. Review log

Codex reviews this plan; Claude answers each point and revises the plan.
Each round is recorded here with the reviewer, the points raised and how they
were resolved. The maintainer approves the final version and decides D1–D7.

- **(2026-11-07): draft written** (Claude).
