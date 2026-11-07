# Uncertainty propagation Stage 1: work plan

| | |
| --- | --- |
| **Status** | Draft, revision 2 (2026-11-07), after review round 1. Codex reviews it in iterations with Claude (review log, §10), and then the maintainer approves it. Work begins after approval, once the instrument examples in MoDaCor-examples run end to end. |
| **Normative source** | [Uncertainty propagation specification](uncertainty-propagation-spec.md), §§5–13. This plan only orders and sizes the work. Where the two differ, the specification wins. Questions found while planning or implementing are answered in the specification, under its change control, and recorded in its Appendix B (§6 lists the open ones). |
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
  keeps the status table, and reviews each task independently: it re-runs the
  tests, checks real data and does not rely on reported counts. The maintainer
  relays briefs and reports, decides the questions in §5 and §6, and approves
  activation.
- **One task, one branch, one PR, merged to `main`** behind the feature flag
  `uncertainty.stage1`. A long-lived Stage 1 branch is avoided, because
  `BaseData` and the modules keep changing underneath it.
- **Readiness guard.** Until milestone M1 (§4), a pipeline that sets
  `uncertainty.stage1: true` is rejected with an error naming the missing
  packages. Before M1, Stage 1 behaviour is reachable only from tests, through
  explicitly constructed state and an explicit policy. This enforces the
  specification's rule that S1-A is never enabled without S1-B (§10). A
  second guard blocks public `valid_for_declared_model` output until S1-C is
  complete (§8.4).
- **Flag off means no change.** Until activation, every task leaves flag-off
  results identical to the P2 baseline, and its own new state empty.
- **Comparisons.** Floating-point results of two computation paths are
  compared with `rtol=1e-12`, never with `assert_array_equal` (1-ulp
  differences between platforms failed CI in PR #156). Keys, IDs, booleans,
  integer multiplicities, statuses and untouched buffers are compared exactly.
- **Tests.** Every acceptance test from specification §11.2 has exactly one
  owning task (§7), which makes it pass. Earlier tasks add focused unit tests
  for their own part and do not claim the acceptance test. Acceptance tests
  run against real `BaseData` objects and modules.
- **Validation grows with the code.** The independent oracle and the memory
  measurement (P4, F6) start before the first arithmetic task; each arithmetic
  task adds its operator class to them. V1 and V2 are the final runs.
- **Alias safety.** Every operation keeps Stage 0's compute-then-install
  (I0.8, S0.5): new state, origins and provenance are computed first and
  installed in one step, and strict-mode failures (selection, deduplication,
  fan-out, status) happen before any mutation. Self-alias and shared-view
  tests cover the new state.
- **Checks before each PR.** Focused tests, the full suite, `tox -e py312`,
  `lint`, `docs` and `manifest`, and the example tests in MoDaCor-examples.
- **Commits and releases.** Behaviour behind the flag is `feat:`, so merges
  make minor releases. Activation changes outputs (σ_indep is not
  bit-identical to Stage 0, P0) and is released as a minor version with an
  entry in `docs/processing/interface-migrations.md`. Never `type!:` or
  `BREAKING CHANGE:` (versioning policy until v2.0).
- **STOP and ask** when the specification is ambiguous or seems wrong for real
  data, when a flag-off result changes, when memory exceeds the measured
  budget, or when a module cannot follow a rule without a scientific choice.

## 3. Phases and status

| ID | Task | Package | Size | Depends on | Status |
| --- | --- | --- | --- | --- | --- |
| **P** | **Preparation (no code in `src/`)** | | | | |
| P1 | Answer the specification questions Q1–Q8 in the specification | spec | M | maintainer | planned |
| P2 | Flag-off baseline of every example pipeline | — | S–M | working examples | planned |
| P3 | Decisions D1–D13 | — | S | maintainer | planned |
| P4 | Reference implementation, unrounded fixtures and an independent oracle | — | S–M | maintainer supplies `stage1_bound.py` | planned |
| **F** | **Foundation (no behaviour change)** | | | | |
| F1 | `ElementaryId` type, issuance and serialisation | S1-0 | S | P3 | planned |
| F2 | Pipeline-level `uncertainty:` block on every pipeline path; readiness guard; chunked rejection | foundation | M–L | P3 (D5–D7) | planned |
| F3 | Run configuration and scoped operation policy | foundation | M | F2, P3 (D4, D5) | planned |
| F4 | Stage 1 state on `BaseData`, carried through every constructor and accessor | foundation | L | F1, F3, P3 (D2, D3, D8) | planned |
| F5 | Common Stage 1 step arguments (§9.2 inventory) | foundation | S–M | F3, P3 (D13) | planned |
| F6 | Memory measurement harness and first feasibility check | foundation | S | P2, F4 | planned |
| **A** | **S1-A rules (behind the guard)** | | | | |
| A1 | Semantics, measurands and estimator targets in producers | S1-A | M | F4, F5, Q3 | planned |
| A2 | Alternatives rules, fills and component deduplication | S1-A | M | A1 | planned |
| A3 | Producer transitions from `propagate_to_all` | S1-A | M | A1, B1 | planned |
| A4 | `CombineUncertainties` and `CombineUncertaintiesMax` | S1-A | M | A1, Q2 | planned |
| **B** | **S1-B rules (behind the guard)** | | | | |
| B1 | Shared entry (B1, B2, B2′) and SC-1 selection kernel | S1-B | M | A1, F3, Q3 | planned |
| B2 | Binary propagation of `est`/`ek`/`S`/`T` with atomic installation | S1-B | M | B1, A2 | planned |
| B3 | Unary operations and unit conversion | S1-B | S–M | B2 | planned |
| B4 | Output assembly (σ⁻, σ_indep, σ⁺) | S1-B | S | B2 | planned |
| B5 | Reductions and multiplicity consumption | S1-B | M | B2, Q1 | planned |
| B6 | Linear maps and indexing: fan-out, fused remap | S1-B | M–L | B5 | planned |
| B7 | Origins, exclusions and bound status | S1-B | M–L | B2, F1 | planned |
| B8 | Declared shared contributions (B2′, `declare_shared`) | S1-B | M | B1, B7, Q8 | planned |
| B9 | Fits and centroids at the Stage 1 boundary | S1-B | L | B5, B6, B7, Q5 | planned |
| **M1** | **Integration milestone: S1-A and S1-B complete; guard lifted for internal use** | | | | |
| **N** | **Module awareness** | | | | |
| N1 | Awareness declaration and the B7 boundary for external steps | S1-B | M | B2, P3 (D9) | planned |
| N2 | Ordinary arithmetic, copy, unit and mask steps | S1-B | M | N1 | planned |
| N3 | Reducers, remappers and fit steps (adapters around A/B work) | S1-B | M | N1, B5, B6, B9 | planned |
| N4 | Geometry and correction steps | S1-B | M–L | N1, B8 | planned |
| **O** | **Outputs** | | | | |
| O1 | State codec and reconstruction | S1-B | M | F4, B7 | planned |
| O2 | Sinks, output selection and single-field policy | S1-B | M–L | O1, B4, P3 (D10) | planned |
| O3 | Public status gate and final output integration | S1-B/C | S | O2, C1 | planned |
| **C** | **S1-C** | | | | |
| C1 | Coverage and model completeness | S1-C | M | F4, N2–N4, Q7 | planned |
| **V** | **Final validation** | | | | |
| V1 | Property and Monte Carlo validation | S1-B | M | M1, N3, P4 | planned |
| V2 | Memory and provenance benchmarks | S1-B | S–M | M1, F6 | planned |
| **DOC** | Public guide regenerated from the specification | S1-DOC | M | M1, C1 | planned |
| **ACT** | End-to-end verification and public activation | activation | M | all | planned |
| **OPT** | Scalar `S = ρ·|signal|` storage (optional, after activation) | — | M | ACT, V2 | deferred |

Sizes: XS under an hour, S a few hours, M about a day, L several days (as in
the remediation tracker). The specification's gates apply: F1 is reviewed
before any S1-A task starts; S1-A and S1-B are exposed only together (M1);
public activation needs S1-A, S1-B, S1-C and S1-DOC verified end to end.

## 4. Milestones

- **M1 (S1-A + S1-B).** All A and B tasks merged. The readiness guard then
  admits `uncertainty.stage1: true` for internal runs. Acceptance tests owned
  by A and B tasks pass in one integration run.
- **M2 (all modules).** N and O tasks merged; every public step is Stage
  1-aware, B7 is reachable only by external steps.
- **Activation.** C1, V1, V2 and DOC complete; ACT verifies every example
  pipeline and the maintainer decides on the default.

## 5. Decisions (P3)

| ID | Question | Recommendation |
| --- | --- | --- |
| D1 | Merge each task behind the flag, or keep a Stage 1 branch? | Merge per task, behind the readiness guard and the milestones (§2, §4). |
| D2 | Where the §5.1 state lives | One `attrs` class (for example `UncertaintyState`) held by `BaseData`. The class does not propagate itself: F4 defines ownership, deep copying of its mutable parts (origin sets, provenance) and atomic installation for every operation. |
| D3 | What happens to `BaseData.uncertainties` | Keep the name for the estimates mapping, with no synthetic compatibility view. Under Stage 1 it holds residual estimates, not total uncertainties, so F4 audits every reader (modules, sinks, plots, `FindScaleFactor1D._combined_sigma`) and each is fixed in its owning task. |
| D4 | How flag-off and flag-on rules coexist | The flag selects the rule set per operation, through the policy of F3. F3 defines policy access, the policy for standalone `BaseData` use outside a pipeline (Stage 0 rules), its lifetime, and the error for combining objects created under different rule sets. |
| D5 | How steps reach pipeline-level configuration | Immutable run configuration passed through the execution infrastructure (`run_pipeline_job`, `Pipeline.run`, direct `ProcessStep.execute`), never copied into a `DataBundle` (AGENTS.md) and never held in mutable process-global state. Arithmetic receives a scoped policy (F3). |
| D6 | Chunked processing | Out of scope for activation. With the flag on, chunked planning and direct use of the chunked HDF sink are rejected with a clear error (F2). Chunked support is a separate follow-up after activation, because it touches layout resolution (`chunk_planning._resolve_output_layout`), the sink's component kinds (`_component_parts`), schema validation, recovery and metadata aggregation. Recorded in the specification. |
| D7 | Configuration names and nested validation | Follow MoDaCor conventions; fix the names, including nested role and fill mappings, in the specification before F2 and F5. |
| D8 | Where measurand identity, spread targets and per-estimate ComponentIds live | In the state class (D2): the object's measurand, `EstimatorTarget` per estimate and spread, and the ComponentIds folded into each estimate. How the measurand transforms through arithmetic is Q3. |
| D9 | How an external step declares Stage 1 awareness, and what B7 keeps | A class-level declaration on `ProcessStep`, default "not aware". B7 is applied at the step boundary by the framework: it folds the inputs, then marks the step's outputs `legacy_folded` and records the event even when the step builds new objects. |
| D10 | How sinks choose the output alternative | The pipeline-level selection (`shared_estimate_selection` by measurand) unless a sink configuration names one; if neither applies and there are several eligible alternatives, permissive mode writes the envelope with its label and strict mode fails (consistent with SC-1). Confirmed in the specification. |
| D11 | How configuration changes interact with prepared state and cached results | Stage 1 configuration is part of the cache and partial-run key: changing it invalidates prepared state and cached results (server sessions included). |
| D12 | Scalar `S` storage | Deferred to OPT, after dense propagation is validated. It is unsafe as a general rule: for signal `[1, −1]` with `S = ρ·[1, 1]` the mean has nominal value 0 but shared bound `ρ`, which `ρ·|mean|` loses. OPT needs explicit materialisation before cancellation and nonlinear operations. |
| D13 | Where the §9.2 step-level keys are declared | Once, as common Stage 1 arguments on `ProcessStep` (registered only when the step declares awareness), not copied into each of the 42 public steps. `ProcessStep` rejects undeclared keys today, so they must be declared to be usable (F5). |

## 6. Specification questions (P1)

These are answered in the specification, under its change control, before
the tasks that depend on them start. Some need a scientific decision by the
maintainer.

| ID | Question | Blocks |
| --- | --- | --- |
| Q1 | **Multiplicity consumption with several alternatives (§6.4, B6c).** Each alternative has its own `q_k`, but `S` and `T` are single arrays. Which value enters them: the selected alternative's, the envelope, or per-alternative state? | B5 |
| Q2 | **`CombineUncertainties` results (§6.10).** What the constructed alternative is (target, ComponentId bookkeeping), how several configured combinations behave, and what happens to source components kept by the existing `drop_source_keys=False`, given one semantics flag per object. | A4 |
| Q3 | **Measurands and shared entry (§§5–6.1).** Where an object's measurand is declared and how it transforms through arithmetic; what happens with zero eligible estimates; whether an explicit but invalid selection is rejected even when one valid estimate exists; how B1 ingestion interacts with a producer that later adds alternatives. | A1, B1 |
| Q4 | **Static metadata and fresh scatter estimates (§6.4).** `prepare_static_scalar` (in `modules/helpers/scattering/detector_data.py`) keeps configured measurement sigmas through a weighted mean without shrinking them: which terms are components and which are shared? More generally, how does a new SEM relate to existing `S`/`T`/`ek`, so that shared variation is neither counted twice nor dropped? | A1, B5 |
| Q5 | **Fits and centroids.** What a fit consumes and produces with separate shared and multiplicity state (`fit_scale_factor_1d` scales covariance by the residual variance; the lognormal fitter differs); the policy for `FindCenterOfMass1D`'s data-dependent window and clipping; and what T1-28 compares with Monte Carlo (analytic truth, an approximation, or the bounds). Stage 2 covariance work stays separate. | B9, V1 |
| Q6 | **Permissive-mode exceptions (§9.1).** §9.1 lets permissive mode label mixed mappings, but §§4 and 6.2 make them errors in every mode, as are differing multi-estimate sets without a fill. List the cases that raise in both modes. | A2, F3 |
| Q7 | **Coverage after producers (§7).** Data loaded from an IO source starts `unquantified`; when Poisson or scatter estimates are added, can the producer make it `quantified`, and how do earlier unquantified dependencies stay visible? | C1 |
| Q8 | **Which deferred geometry sensitivities enter Stage 1.** R16 rows 1–5 (attenuator plate, detector efficiency, flat-plate self-absorption, polarization, Psi) were deferred to Stage 1 shared handling and Stage 2 source responses. Decide which are required now, how related calibration responses combine, and which remain documented omissions. | B8, N4 |

## 7. Acceptance-test ownership

| Tests (§11.2) | Owner | Notes |
| --- | --- | --- |
| T1-01, T1-02, T1-03, T1-05 | B5 | Need entry, binary propagation and reductions |
| T1-04 | B8 | `declare_shared` |
| T1-06 – T1-09 | B6 | |
| T1-10, T1-11, T1-28 | V1 | Grown from P4 and F6 during A and B |
| T1-12, T1-13 | B7 (T1-13 completed with B9) | |
| T1-14 – T1-17 | B1 | |
| T1-18 – T1-20 | A2 | |
| T1-21 | A3 | The `shared_correction` role needs B1 |
| T1-22 | N1 | |
| T1-23 | A4 | Uses the producer tests of A1 |
| T1-24 | C1 | |
| T1-25, T1-26 | O2, final integration in O3 after C1 | |
| T1-27 | V2 | Feasibility checked earlier in F6 |

## 8. Tasks

Specification sections are given as §n. Every task keeps the flag-off
baseline and adds focused unit tests for its own part.

### Preparation

**P1. Specification questions.** Claude drafts an answer to each of Q1–Q8 as
a proposed specification change, with the options and their consequences;
Codex reviews it; the maintainer decides. Answers go into the specification
and its Appendix B before the blocked tasks start.

**P2. Flag-off baseline.** Record the outputs of every example pipeline in
MoDaCor-examples (keys, units, uncertainty keys, values), and a test harness
that compares a run against the baseline. Pin the Eiger2 4M memory case:
image shape and dtype, pipeline, package version and measurement method, with
persistent storage and peak working memory measured separately.

**P4. Oracle and fixtures.** Obtain `stage1_bound.py` (specification
Appendix C; not in this repository) and unrounded expected values for the
§11.2 tests. Build the property-test oracle independently of the
implementation: it computes first-order truth from explicit coefficient and
Jacobian matrices, not by repeating the implementation's propagation
formulas.

### Foundation

**F1. `ElementaryId` (S1-0).** §5.3. A frozen `attrs` type
`(kind, uid, label, created_by)`; UUID4 issuance for origins (per load event)
and components; no ID derived from a path (P2 of the specification); a
serialisation format that round-trips unchanged. Stage 1 issues `origin` and
`component` (and `source` as provenance only). Reviewed before any S1-A task.

**F2. Pipeline configuration, readiness guard, chunked rejection.** §9.1, D5–D7.
The `uncertainty:` block (`stage1`, `mode`, `model_completeness`,
`model_reference`, `shared_estimate_selection`, `single_field_policy`,
`reject_fill`) validated with `attrs`, with unknown keys rejected. Today an
unknown top-level block is silently accepted and dropped, including by
`Pipeline.to_yaml()`. F2 covers every path: `Pipeline.from_yaml`,
programmatic construction, `to_spec`, `to_yaml`, `expand_pipeline_document`
with `step_blocks` preserved, authored and expanded provenance, and
execution. It adds the readiness guard (§2) and the chunked rejection (D6).

**F3. Run configuration and operation policy.** D4, D5. Immutable run
configuration reaches steps through `run_pipeline_job`, `Pipeline.run` and
direct `ProcessStep.execute`. A scoped operation policy gives `BaseData`
arithmetic the mode, selections, fills and the step ID used for warnings and
provenance, with Stage 0 rules for standalone use. Every later arithmetic
task uses this interface instead of inventing its own route.

**F4. Stage 1 state on `BaseData`.** §5.1–5.2, D2, D3, D8. The state class,
`EstimatorTarget(measurand, statistic)` and the measurand, carried through
every constructor and accessor boundary. The checklist, each with a test:
`_binary_basedata_op` (builds a minimal result and adopts arrays),
`_install_inplace_result` (copies an explicit attribute list), the unary
helpers, `copy`, `indexed`, `squeeze`, negation, `in_units`, `to_units`,
`magnitudes` and `scalar_components`. The last two return only nominal values
and the current mapping, so adapters that use them would lose `S`/`T`/`ek`;
F4 defines a state-aware interface for numerical kernels and lists the
adapters to move to it. F4 carries the state but does not yet apply Stage 1
rules (those are A and B). It also audits the readers of `.uncertainties`
(D3).

**F5. Common step arguments.** §9.2, D13. Inventory and registration of
`shared_estimate`, `fill`, `propagate_to_all_role`,
`<operand>_uncertainties_roles` and `declare_shared`, with the steps where each
applies and nested validation. Behaviour comes in the owning tasks (B1, A2,
A3, B8).

**F6. Memory harness.** The P2 measurement as a repeatable benchmark, run
once on F4's representation to check that the two-array budget of T1-27 is
reachable: dense `S` and `T` already use it, and nonzero `ek` adds arrays per
alternative. Re-run after B2, B5 and B6. If the budget cannot hold, STOP and
decide with the maintainer.

### S1-A

**A1. Semantics, measurands and targets.** §5.1–5.2, Q3, Q4. Producers
declare semantics and targets:
- `PoissonUncertainties` (standard uncertainty of the signal);
- `ReduceDimensionality._estimate_uncertainties_from_scatter`
  (`standard_error_mean`, `standard_error_sum`, and `standard_deviation` into
  `spreads`), with its collision policies and wildcard handling;
- `IndexedAverager` (SEM, and STD into `spreads`);
- the adapter `prepare_static_scalar` in
  `modules/helpers/scattering/detector_data.py`; the numerical kernel
  `models.statistics.static_weighted_mean_sem` stays numerical.

Other objects default to `components`. Unit tests for each producer (mean and
sum targets, spreads); the acceptance tests are owned by B1 and A4.

**A2. Alternatives rules.** §6.2, Q6. Alternatives × alternatives and
alternatives × components, pairwise propagation of `est`, the single-estimate
fill with `filled_from` and `reject_fill`, the step-level `fill` mapping,
ComponentId deduplication, and rejection of mixed wildcards before mutation.
Owns T1-18, T1-19, T1-20.

**A3. Producer transitions.** §6.9. The four roles, applied before any
mutation, never exposing a mixed mapping, for every producer of A1; the
`shared_correction` role uses B1's entry. The Stage 0 legacy fold (R0.4)
stays the flag-off behaviour. Owns T1-21.

**A4. Combination modules.** §6.10, Q2. Input restrictions and result
semantics: the constructed alternative, its target, component bookkeeping and
the treatment of source keys. Owns T1-23.

### S1-B

**B1. Shared entry and selection.** §6.1, Q3. Entry rules B1, B2 and B2′
into `S`/`T`; eligibility by target; implicit selection of a sole eligible
estimate; explicit step- then pipeline-level selection; the strict-mode error;
the permissive envelope with `envelope_used`; the provenance record of each
entry. Owns T1-14 – T1-17.

**B2. Binary propagation.** §6.2 propagation of `est`, `ek`, `k`, `S`
(linear) and `T` (quadrature), with compute-then-install for in-place
operations and alias tests for the new state. Adds the binary operator class
to the oracle.

**B3. Unary operations and unit conversion.** §6.3, B6a for unit conversion;
the input is never mutated (I0.9).

**B4. Output assembly.** §6.7: σ⁻, σ_indep, σ⁺ per alternative, as a
function used by sinks and tests.

**B5. Reductions.** §6.4, Q1, Q4. Weighted means, sums and integrals with
fixed coefficients; B6c consumption of `ek`; data-dependent weights, masks or
bins set `not_guaranteed` (E4) unless declared handled. Covers the kernels in
`models.reduction` and `models.integration` used by `ReduceDimensionality`,
`IndexedAverager` and `Integrate1D`. Owns T1-01, T1-02, T1-03, T1-05.

**B6. Linear maps and indexing.** §6.5. B6a, B6b, B6b-idx, B6d; fan-out for
advanced indexing in `BaseData.indexed`; `ConcatenateDatabundles` (fan-out 1,
disjoint origins). `SubtractInterpolated1D` needs a **fused remap**: it builds
the interpolation today by adding two indexed branches of the same
background, which Stage 1 origin checks would flag as E2 before the remap is
recognised. B6 applies coefficients, multiplicity and origins as one declared
linear map using `models.interpolation.remap_coefficients_1d`, counting
nonzero coefficients on valid outputs (exact hits and nearest-neighbour reuse
included). Owns T1-06 – T1-09.

**B7. Origins and status.** §6.8. Origin issuance per load event (sources and
`AppendProcessingData`), union propagation, the E2 and E4 rules, strict-mode
errors at the operation that causes them. Origin sets are shared immutably
where possible; V2 benchmarks their cost. Owns T1-12; T1-13 is completed with
B9.

**B8. Declared shared contributions.** §6.1 B2′, §9.2
`<operand>_uncertainties_roles` and `declare_shared`, Q8. Response magnitudes
from thickness, transmission and μ-derived factors; reused measurements (E1);
the geometry sensitivities that Q8 places in Stage 1, and no others. Owns
T1-04.

**B9. Fits and centroids.** Q5. `models.scaling.prepare_scale_fit_data`
interpolates sigma linearly regardless of the configured signal
interpolation, and `_prepare_unique_dependent` collapses duplicates with
precision weights; `FindScaleFactor1D._combined_sigma` combines every key in
quadrature, which is wrong once keys are alternatives, and ignores `S`/`T`.
B9 assigns estimator selection, duplicate reduction, remapping and the fit
boundary (the `fit` origin channel, E3), and the `FindCenterOfMass1D` window
policy. Completes T1-13.

### Module awareness

The checklist is the 42 public steps in `modacor.modules.__all__` and their
registry contract, plus the helper adapters they use (55 Python files under
`modules/` in total, including initialisers, helpers and deprecated files).
N1 publishes the inventory with an owner per step.

**N1. Awareness and B7.** §6.6, D9. The awareness declaration, the framework
boundary that applies B7 to external steps (permissive fold with
`legacy_folded` and one warning per step; strict error), and the inventory.
Owns T1-22.

**N2. Ordinary steps.** Arithmetic, copy, unit, mask and bundle steps:
declare awareness, fan-out and coverage where they create values.

**N3. Reducers, remappers and fits.** The step-level adapters around B5, B6
and B9, and their documentation metadata.

**N4. Geometry and correction steps.** Coverage of deterministic factors
(§7, C7.3) and the shared contributions decided in Q8.

### Outputs

**O1. State codec and reconstruction.** Serialisation today is an export
path: `hdf_processing_sink._write_basedata` writes selected fields, and the
HDF source reads arrays and metadata back. O1 adds an explicit codec and a
reconstruction API for the full state (IDs, `S`, `T`, `ek`, `k`, origins,
status, coverage, provenance), with HDF-specific encoding kept in `io`.

**O2. Sinks and selection.** §8.1–8.3, D10. Named fields in the HDF
processing sink, the Tiled sink and `BufferSink` (whose `_put_basedata`
exports every uncertainty key and would silently drop the new state); the
single-field policy with labels for the CSV sink (a side file where the
format has no metadata slot); the provenance record. `PlotlyJSONSink` takes
its payload from the visualization modules, so plot uncertainty selection and
labels are owned here too. MoDaCor has no NXcanSAS sink; whichever task adds
one applies the single-field policy to `Idev`. Chunked sinks reject the flag
(D6). Owns T1-25 and T1-26, which pass finally in O3.

**O3. Status gate and integration.** §8.4: public `valid_for_declared_model`
only with S1-C fields present. Final run of T1-25 and T1-26 after C1.

### S1-C

**C1. Coverage and model completeness.** §7, Q7. Coverage values and
worst-of propagation; IO data `unquantified` unless an uncertainty source is
configured; module-declared coverage (masks, indices, bin edges and fit
diagnostics are `exact`); `model_completeness` and `model_reference` written
to every output. Owns T1-24.

### Validation, documentation, activation

**V1. Property and Monte Carlo validation.** T1-10 (at least 1200 random
pipelines over all B3–B6 operator classes, three seeds), T1-11 (a
deterministic failure with multiplicity tracking disabled), T1-28 as defined
by Q5, with the Monte Carlo precision and model assumptions stated in the
test.

**V2. Benchmarks.** T1-27 on the P2 case, persistent and peak memory
separately, including reduction temporaries, indexing, copies, tracer
snapshots and export assembly. Origin and provenance cost on a long operando
run and on fits.

**DOC. Public guide.** §13. Regenerate `docs/data-model/uncertainty-propagation.md`
from the specification with the worked examples listed there, run them as
tests, check the operator tables against the specification, and cite the
listed references.

**ACT. Verification and activation.** Run every example pipeline with the
flag on, in permissive and strict modes. Review the differences from the P2
baseline per instrument with real data, and explain each in the release
notes. The maintainer decides whether activation turns the flag on by
default. Minor release with an `interface-migrations.md` entry.

**OPT. Scalar `S` (deferred).** D12.

## 9. Risks

- **Breadth.** Every public step must be Stage 1-aware at activation (§6.6).
  N2–N4 are split by step group to keep reviews manageable.
- **Memory.** `S`, `T` and `ek` can add frame-sized arrays to every
  `BaseData`; F6 checks feasibility before the arithmetic tasks.
- **Origin and provenance growth.** Unions and copied histories can grow with
  the number of acquisitions and recombinations (V2).
- **Specification gaps.** Real modules will raise cases the specification
  does not cover. They are answered in the specification, not worked around
  in code.
- **Chunked processing.** Deferred by D6; users of chunked runs get Stage 0
  until the follow-up.
- **Stage 2.** Stage 2 replaces `S`, `T` and `ek` (§12). Stage 1 code should
  not add compatibility layers that Stage 2 would have to keep.

## 10. Review log

Codex reviews this plan; Claude checks each point against the code, answers
it and revises the plan. Each round is recorded here. The maintainer approves
the final version and decides D1–D13 and Q1–Q8.

- **(2026-11-07): draft written** (Claude), revision 1.
- **(2026-11-07): review round 1** (Codex). Verdict: needs another round.
  Main points:
  - missing producer (`ReduceDimensionality`) and sinks (`BufferSink`,
    visualization payloads); no owner for the §9.2 keys;
  - acceptance tests assigned before their prerequisites, and to several
    tasks; a user-settable flag would allow the partial activation §10
    forbids;
  - configuration plumbing after the arithmetic that needs it; validation and
    memory checks too late;
  - pipeline paths (`step_blocks`, `to_yaml`), `BaseData` constructor and
    accessor boundaries, the interpolation in `SubtractInterpolated1D`, fit
    preparation, serialisation and chunking were all larger than stated;
  - scalar `S` is unsafe as a general rule (counterexample in D12);
  - eight specification questions.

  Claude confirmed the code claims (including that a top-level
  `uncertainty:` block is silently dropped by `to_yaml`, the two indexed
  branches in `SubtractInterpolated1D`, and `_combined_sigma`), and accepted
  all points. **Revision 2:** a preparation phase (P1–P4) resolving Q1–Q8 and
  D1–D13 first; foundation tasks for configuration, policy, state and step
  arguments before any rule; a readiness guard and milestones; one owner per
  acceptance test (§7); U8, U14 and U15 split into B1–B4, N1–N4 and O1–O3;
  fits as their own task (B9); chunked processing rejected until a follow-up;
  scalar `S` deferred.
