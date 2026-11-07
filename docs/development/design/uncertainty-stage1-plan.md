# Uncertainty propagation Stage 1: work plan

| | |
| --- | --- |
| **Status** | Draft, revision 4 (2026-11-07). Codex's review round 3 found it ready for the maintainer's approval after small corrections, which this revision makes. **Open before approval:** the maintainer is weighing a reduced Stage 1 scope (review log, §10). Work begins after approval, once the instrument examples in MoDaCor-examples run end to end. |
| **Normative source** | [Uncertainty propagation specification](uncertainty-propagation-spec.md), §§5–13. This plan only orders and sizes the work. Where the two differ, the specification wins. Questions found while planning or implementing are answered in the specification, under its change control, and recorded in its Appendix B. §6 lists the open ones; none is answered yet. |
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
- **One task, one branch, one PR, merged to `main`.** A long-lived Stage 1
  branch is avoided, because `BaseData` and the modules keep changing
  underneath it.
- **Guards.** Three guards keep partial work unreachable from pipelines:
  - the **readiness guard** rejects `uncertainty.stage1: true` in a pipeline
    until milestone M2 (§4), naming the missing packages. Before M2, Stage 1
    behaviour is reachable only from tests, through explicitly constructed
    state and an explicit policy. This enforces the rule that S1-A and S1-B
    are enabled only together, with the fallback boundary and sinks in place
    (specification §10);
  - under an explicit Stage 1 policy, an operation whose Stage 1 rule is not
    implemented yet **raises** instead of copying state unchanged (F4a);
  - the **public-status guard** blocks `valid_for_declared_model` in any
    output until S1-C is complete (§8.4). It is enforced from the first sink
    task that writes Stage 1 fields (O2a); O3 verifies it.
- **Flag off means no change.** Until activation, every task leaves flag-off
  results identical to the P2 baseline, and its own new state empty.
- **Comparisons.** Floating-point results of two computation paths are
  compared with `rtol=1e-12`, never with `assert_array_equal` (1-ulp
  differences between platforms failed CI in PR #156). Keys, IDs, booleans,
  integer multiplicities, statuses and untouched buffers are compared exactly.
- **Acceptance tests.** Every test of specification §11.2 has one owning task
  (§7): the first task after which it can pass. Earlier tasks unit-test their
  own part and do not claim it.
- **Gate G1.** No rule task (SA, SB) starts before the foundation (F1–F7), the
  approved specification answers it depends on (P1), the oracle (P4) and the
  memory feasibility check (F6) are done. Each rule task then adds its
  operator class to the oracle and re-runs the memory benchmark where it adds
  arrays.
- **SA and SB are interleaved work groups**, not sequential phases: SA3 needs
  SB1, and the SB tasks need SA1 and SA2. The dependency column in §3 is
  authoritative.
- **Names.** Task IDs SA1–SA4 and SB1–SB9c belong to the packages S1-A and
  S1-B. Bare B1–B8 (and B2′, B6a–B6d) are the specification's operator
  rules, as in §6 of the specification.
- **Step adapters.** A rule task that owns a module-level acceptance test
  also writes the adapter in that step needed to pass it (for example SB6 in
  the reducers, SB7b in `SubtractInterpolated1D`). N3 audits the remaining
  awareness and documentation of those steps.
- **Alias safety.** Every operation keeps Stage 0's compute-then-install
  (I0.8, S0.5): new state, origins and provenance are computed first and
  installed in one step, and strict-mode failures (selection, deduplication,
  fan-out, status) happen before any mutation. Self-alias and shared-view
  tests cover the new state.
- **Checks before each PR.** Focused tests, the full suite, `tox -e py312`,
  `lint`, `docs` and `manifest`, and the example tests in MoDaCor-examples.
- **Commits and releases.** Behaviour behind the guards is `feat:`, so merges
  make minor releases. Activation changes outputs (σ_indep is not
  bit-identical to Stage 0, P0) and is released as a minor version with an
  entry in `docs/processing/interface-migrations.md`. Never `type!:` or
  `BREAKING CHANGE:` (versioning policy until v2.0).
- **STOP and ask** when the specification is ambiguous or seems wrong for real
  data, when a flag-off result changes, when memory exceeds the measured
  budget, or when a module cannot follow a rule without a scientific choice.

## 3. Tasks and status

| ID | Task | Package | Size | Depends on | Status |
| --- | --- | --- | --- | --- | --- |
| **P** | **Preparation (no code in `src/`)** | | | | |
| P1 | Answer Q1–Q11 in the specification | spec | M, provisional | maintainer | planned |
| P2 | Flag-off baseline of every example pipeline | — | S–M | working examples | planned |
| P3 | Decisions D1–D13 | — | S | maintainer | planned |
| P4 | Reference implementation, unrounded fixtures, independent oracle | — | S–M, provisional | `stage1_bound.py` from the maintainer | planned |
| **F** | **Foundation (no behaviour change)** | | | | |
| F1 | `ElementaryId` type, issuance and serialisation | S1-0 | S | P3 | planned |
| F2 | Pipeline-level `uncertainty:` block on every pipeline path; readiness guard; chunked rejection | foundation | M–L | P3 (D5–D7), P1 (names, D6) | planned |
| F3 | Run configuration and scoped operation policy | foundation | M | F2, Q6, Q10 | planned |
| F4a | Stage 1 state: representation, ownership, copying, atomic installation | foundation | M | F1, F3, Q1, Q2, Q3, P3 (D2, D3, D8) | planned |
| F4b | Kernel access interface and transport through every constructor and accessor | foundation | M | F4a | planned |
| F5 | Capability declarations and common step arguments | foundation | M | F3, Q6, P3 (D9, D13) | planned |
| F6 | Memory harness and feasibility check | foundation | S | P2, F4a | planned |
| F7 | Policy identity for reused processing results | foundation | M | F3, P3 (D11) | planned |
| **G1** | **Gate: P1 (answers needed by SA and SB), P4, F1–F7 complete** | | | | |
| **SA** | **S1-A rules** | | | | |
| SA1 | Semantics, measurands and estimator targets in producers | S1-A | M | G1, Q3, Q4, Q7 | planned |
| SA2 | Alternatives rules, fills and component deduplication | S1-A | M | SA1, Q6 | planned |
| SA3 | Producer transitions from `propagate_to_all` | S1-A | M | SA1, SB1, Q7 | planned |
| SA4 | `CombineUncertainties` and `CombineUncertaintiesMax` | S1-A | M | SA1, Q2 | planned |
| **SB** | **S1-B rules** | | | | |
| SB1 | Shared entry (B1, B2, B2′) and SC-1 selection kernel | S1-B | M | SA1, Q3 | planned |
| SB2 | Binary propagation of `est`/`ek`/`S`/`T` with atomic installation | S1-B | M | SB1, SA2 | planned |
| SB3 | Unary operations and unit conversion | S1-B | S–M | SB2 | planned |
| SB4 | Output assembly (σ⁻, σ_indep, σ⁺) | S1-B | S | SB2, Q1 | planned |
| SB5 | Origins, exclusions, bound status and the shared status helpers | S1-B | M | SB2, F1 | planned |
| SB6 | Reductions and multiplicity consumption | S1-B | M | SB2, SB4, SB5, Q1, Q4 | planned |
| SB7a | Indexing and general linear maps (fan-out) | S1-B | M | SB6 | planned |
| SB7b | Fused interpolation in `SubtractInterpolated1D` | S1-B | M | SB7a, SB5 | planned |
| SB7c | `ConcatenateDatabundles` (fan-out 1, disjoint origins) | S1-B | S | SB7a, SB5 | planned |
| SB8 | Declared shared contributions (B2′, `declare_shared`) | S1-B | M | SB1, SB4, SB5, SB6, Q8 | planned |
| SB9a | Fit input preparation | S1-B | M | SB6, SB7b, Q5 | planned |
| SB9b | Fit results: propagation, origins and status | S1-B | M | SB9a, SB5, Q5 | planned |
| SB9c | Centroids (`FindCenterOfMass1D`) | S1-B | S–M | SB6, SB5, Q5 | planned |
| **M1** | **Core checkpoint: SA and SB merged; their acceptance tests pass in one run. Pipelines stay blocked.** | | | | |
| **N, O** | **Fallback boundary, outputs** | | | | |
| N1 | B7 fallback boundary for unaware steps; awareness inventory | S1-B | M | M1, F5, Q9, P3 (D9) | planned |
| O1 | State codec and reconstruction | S1-B | M | F4b, SB5, Q10 | planned |
| O2a | Output assembly, provenance, output selection, public-status guard | S1-B | M | O1, SB4, N1, Q11, P3 (D10) | planned |
| O2b | HDF, Tiled and buffer sink adapters | S1-B | M | O2a | planned |
| O2c | CSV single-field policy and plot payloads | S1-B | S–M | O2a, SB6 | planned |
| **M2** | **Internal activation: M1, N1, O1, O2a–c merged. The readiness guard admits internal runs.** | | | | |
| **N** | **Module awareness** | | | | |
| N2 | Ordinary arithmetic, copy, unit, mask and bundle steps | S1-B | M | N1, Q7 | planned |
| N3 | Awareness and documentation audit of reducer, remapper and fit steps | S1-B | S–M | N1, SB6, SB7b, SB9b | planned |
| N4 | Geometry and correction steps, one PR per correction group | S1-B | M per group | N1, SB8, Q7, Q8 | planned |
| **C, O3** | **S1-C** | | | | |
| C1 | Coverage and model completeness | S1-C | M | F4b, N2–N4, Q7 | planned |
| O3 | Public-status gate verification and final output integration | S1-B/C | S | O2a–c, C1 | planned |
| **V, DOC, ACT** | **Validation, documentation, activation** | | | | |
| V1 | Property and Monte Carlo validation | S1-B | M | M2, N3, P4, Q5 | planned |
| V2 | Memory and provenance benchmarks | S1-B | S–M | M2, C1, F6 | planned |
| DOC | Public guide regenerated from the specification | S1-DOC | M | M2, C1 | planned |
| ACT | End-to-end verification and public activation | activation | M | all tasks above (not OPT) | planned |
| OPT | Scalar `S = ρ·|signal|` storage (optional) | — | M | ACT, V2 | deferred |

Sizes: XS under an hour, S a few hours, M about a day, L several days (as in
the remediation tracker). "Provisional" sizes are estimates for work whose
extent depends on decisions; those tasks finish on their completion criteria
(§8), not on a timebox. A Q in the dependency column means the specification
answer to that question (P1).

## 4. Milestones

- **M1, core checkpoint.** All SA and SB tasks merged; the acceptance tests they
  own pass in one integration run. Pipelines still reject the flag: unaware
  steps and sinks are not handled yet.
- **M2, internal activation.** M1 plus the fallback boundary for unaware steps
  (N1) and the codec and sinks (O1, O2a–c). The readiness guard then admits
  `uncertainty.stage1: true` for internal runs. The public-status guard stays.
- **Public activation (ACT).** All modules aware (N2–N4), S1-C (C1, O3),
  validation (V1, V2) and documentation (DOC) complete; every example pipeline
  verified; the maintainer decides on the default.

## 5. Decisions (P3)

| ID | Question | Recommendation |
| --- | --- | --- |
| D1 | Merge each task to `main`, or keep a Stage 1 branch? | Merge per task, behind the guards and milestones (§2, §4). |
| D2 | Where the §5.1 state lives | One `attrs` class (for example `UncertaintyState`) held by `BaseData`. The class does not propagate itself: F4a defines ownership, deep copying of its mutable parts (origin sets, provenance) and atomic installation. Its final shape waits for Q1–Q3. |
| D3 | What happens to `BaseData.uncertainties` | Keep the name for the estimates mapping, with no synthetic compatibility view. Under Stage 1 it holds residual estimates, not total uncertainties, so F4b audits every reader (modules, sinks, plots, `FindScaleFactor1D._combined_sigma`) and each is fixed in its owning task. |
| D4 | How flag-off and flag-on rules coexist | The flag selects the rule set per operation, through the policy of F3. Objects that carry Stage 1 state outside an active policy follow the answer to Q10. |
| D5 | How steps reach pipeline-level configuration | Immutable run configuration passed through the execution infrastructure (`run_pipeline_job`, `Pipeline.run`, direct `ProcessStep.execute`), never copied into a `DataBundle` (AGENTS.md) and never held in mutable process-global state. Arithmetic receives a scoped policy (F3). |
| D6 | Chunked processing | Out of scope for activation. With the flag on, chunked planning and direct use of the chunked HDF sink are rejected with a clear error (F2). Chunked support is a follow-up after activation, because it touches layout resolution (`chunk_planning._resolve_output_layout`), the sink's component kinds (`_component_parts`), schema validation, recovery and metadata aggregation. **Pending:** the normative edit to the specification is part of P1. |
| D7 | Configuration names and nested validation | Follow MoDaCor conventions; fix the names, including nested role and fill mappings, in the specification (P1) before F2 and F5. |
| D8 | Where measurand identity, spread targets and per-estimate ComponentIds live | In the state class (D2): the object's measurand, `EstimatorTarget` per estimate and spread, and the ComponentIds folded into each estimate. Finalised after Q1–Q3, which can change the structure. |
| D9 | The fallback boundary for unaware steps (B7) | Applied by the framework around `ProcessStep.execute()`, before `calculate()` runs, so exports made inside `calculate()` already see folded, labelled data. Requirements for N1: (a) **input scope** from the step's dependency contract and the actual `processing_data`, never from `produced_outputs`, which is optional bookkeeping; a wildcard contract folds every Stage 1 object conservatively; (b) **outputs** identified the same way after `calculate()`, including objects a step replaces while returning `None`; (c) **metadata preserved** on reconstructed objects: origins, the worst prior status, coverage, envelope history and provenance, with `legacy_folded` added; (d) **inheritance**: awareness is declared on the class that defines `calculate()`. A subclass that overrides `calculate()` is unaware until it declares otherwise; (e) **exports inside `calculate()`**: an unaware step can build a fresh `BaseData` without the fallback metadata and export it before returning. An execution-scoped fallback context therefore carries the conservative status and provenance: F3 defines the context, N1 activates it around preparation and calculation, and O2a applies it to every object a sink writes during that scope, including newly built ones. Input scope comes from the step's processing reads and output scope from its processing writes (wildcards expanded over the actual data); every input is checked before any strict-mode mutation; where exact output dependencies are unknown, outputs get the conservative union of the inputs' metadata. N1 tests a legacy step that builds, exports and replaces an object while returning `None`. |
| D10 | How sinks choose the output alternative | A separate setting, `uncertainty.output_estimate_selection` (by measurand), defaulting to `shared_estimate_selection`, so the two choices are documented as linked but can differ. Envelopes and invalid selections at output follow Q11. There is no per-sink override at first; P1 records that choice. **Pending:** the normative edit is part of P1. |
| D11 | How configuration changes interact with reused results | There is no general processing-result cache to key: the server rebuilds the pipeline per request and may reuse `session.processing_data`, and `server.execution.find_dirty_step_ids` compares changed sources and keys only. F7 adds a policy identity: the effective uncertainty configuration is compared before partial-run selection and in dry-run planning, and a mismatch forces a full run; this covers successful runs, rollback and fallback. For reused programmatic steps, a policy change resets preparation (`modify_config_by_dict` covers step configuration only). The raw-source cache in `server/io_utils.py` is unaffected. |
| D12 | Scalar `S` storage | Deferred to OPT, after dense propagation is validated. It is unsafe as a general rule: for signal `[1, −1]` with `S = ρ·[1, 1]` the mean has nominal value 0 but shared bound `ρ`, which `ρ·|mean|` loses. OPT needs explicit materialisation before cancellation and nonlinear operations. |
| D13 | Where the §9.2 step-level keys are declared | Defined once, centrally, and exposed through **both** `ProcessStep.effective_config_schema()` (runtime validation) and the merged `ProcessStepDescriber.arguments` (read by the documentation generator). Filtered by declared capabilities, not by awareness alone: `fill` for binary operations, `propagate_to_all_role` for producers, `<operand>_uncertainties_roles` for each declared source operand, `shared_estimate` for steps with uncertain operands, `declare_shared` for steps producing reused measurements. Isolation tests check that building one class's schema never changes another's metadata; further tests cover defaults and inherited or overridden capabilities, so that runtime validation, generated documentation and default configuration agree. The capability declarations themselves are part of F5. |

## 6. Specification questions (P1)

These are answered in the specification, under its change control, before
the tasks that depend on them start. Several need a scientific decision by
the maintainer.

| ID | Question | Blocks |
| --- | --- | --- |
| Q1 | **Multiplicity consumption with several alternatives (§6.4, B6c).** Each alternative has its own `q_k`, but `S` and `T` are single arrays. Which value enters them: the selected alternative's, the envelope, or per-alternative state? | F4a, SB4, SB6 |
| Q2 | **`CombineUncertainties` results (§6.10).** What the constructed alternative is (target, ComponentId bookkeeping), how several configured combinations behave, and what happens to source components kept by the existing `drop_source_keys=False`, given one semantics flag per object. Any storage this requires is reviewed before F4a is finalised. | F4a, SA4 |
| Q3 | **Measurands and shared entry (§§5–6.1).** Where an object's measurand is declared and how it transforms through arithmetic; what happens with zero eligible estimates; whether an explicit but invalid selection is rejected even when one valid estimate exists; how B1 ingestion interacts with a producer that later adds alternatives. | F4a, SA1, SB1 |
| Q4 | **Static metadata and fresh scatter estimates (§6.4).** `prepare_static_scalar` (in `modules/helpers/scattering/detector_data.py`) keeps configured measurement sigmas through a weighted mean without shrinking them: which terms are components and which are shared? How does a new SEM relate to existing `S`/`T`/`ek`, so that shared variation is neither counted twice nor dropped? | SA1, SB6 |
| Q5 | **Fits and centroids**, answered in four parts: (a) fit input selection and remapping (`models.scaling.prepare_scale_fit_data` interpolates sigma linearly whatever the signal interpolation); (b) parameter uncertainty and status (`fit_scale_factor_1d` scales the covariance by the residual variance; the lognormal fitter differs); (c) the `FindCenterOfMass1D` data-dependent window and clipping; (d) what T1-28 compares with Monte Carlo: analytic truth, an approximation or the bounds. Stage 2 covariance work stays separate. | SB9a (a), SB9b (b), SB9c (c), V1 (d) |
| Q6 | **Permissive-mode exceptions (§9.1).** §9.1 lets permissive mode label mixed mappings, but §§4 and 6.2 make them errors in every mode, as are differing multi-estimate sets without a fill. List the cases that raise in both modes. | F3, F5, SA2 |
| Q7 | **Coverage after producers (§7).** Data loaded from an IO source starts `unquantified`; when Poisson or scatter estimates are added, can the producer make it `quantified`, and how do earlier unquantified dependencies stay visible? | SA1, SA3, N2–N4, C1 |
| Q8 | **Which deferred geometry sensitivities enter Stage 1.** R16 rows 1–5 (attenuator plate, detector efficiency, flat-plate self-absorption, polarization, Psi) were deferred to Stage 1 shared handling and Stage 2 source responses. Decide each one: required now, or a documented omission that remains; and how related calibration responses combine. | SB8, N4 |
| Q9 | **The B7 fold with no residual estimates.** Shared entry can leave `S ≠ 0` and an empty estimates mapping; folding "into each estimate" then folds into nothing. Specify a lossless legacy representation or an error, with the target and provenance rules. | N1 |
| Q10 | **Stage 1 objects outside an active policy.** After reconstruction, `restored + 1` must not silently ignore the object's Stage 1 state. Which operations require an explicit policy, how exact literals are coerced, and what a mixed-state error says. | F3, F4a, O1 |
| Q11 | **Output envelopes and output selection.** The specification's `envelope_used` describes shared-entry history; an output-only envelope (D10) is new. Define its exported bounds, estimator name and target, label and provenance, and the behaviour for invalid explicit selections and zero eligible estimates at output. Also: whether `output_estimate_selection` inherits `shared_estimate_selection` wholesale or per measurand, and how an omitted setting differs from an explicitly empty mapping. | O2a |

## 7. Acceptance-test ownership

The owner is the first task after which the test can pass. Earlier tasks
unit-test their part only.

| Tests (§11.2) | Owner | Prerequisites, in the owner's dependencies |
| --- | --- | --- |
| T1-01, T1-02, T1-03, T1-05 | SB6 | entry SB1, binary SB2, reductions |
| T1-04 | SB8 | `declare_shared` |
| T1-06, T1-07 | SB7a | |
| T1-08, T1-09 | SB7b | fused interpolation |
| T1-10, T1-11, T1-28 | V1 | grown from P4 during SA and SB |
| T1-12 | SB5 | |
| T1-13 | SB9b | fit results applied to their own working curve |
| T1-14, T1-15 | SB6 | binary subtraction and mean; SB1 unit-tests the selection |
| T1-16 | O2c | the single-field label; SB1 unit-tests strict and envelope selection |
| T1-17 | SB1 | |
| T1-18 – T1-20 | SA2 | |
| T1-21 | SA3 | the `shared_correction` role needs SB1 |
| T1-22 | N1 | |
| T1-23 | SA4 | uses the producer tests of SA1 |
| T1-24 | C1 | |
| T1-25, T1-26 | O3 | coverage fields (C1) and the full state codec (O1) |
| T1-27 | V2 | feasibility checked earlier in F6 |

## 8. Tasks

Specification sections are given as §n. Every task keeps the flag-off
baseline and adds focused unit tests for its own part.

### Preparation

**P1. Specification questions.** Claude drafts an answer to each of Q1–Q11
as a proposed specification change, with the options and their consequences;
Codex reviews it; the maintainer decides. The answers, the D6 and D10 edits
and the final configuration names (D7) go into the specification and its
Appendix B. Completion: every question that blocks a task has an approved
answer in the specification before that task starts. Questions can be
answered in batches, following the dependency column.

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
formulas. Truth is a different quantity from the bounds and the independence
approximation (T1-06: truth ≈ 0.707, σ_indep 0.559, σ⁺ 0.791), and fixtures
name which one they hold. Completion: the oracle reproduces the published
truth values of T1-01 to T1-09; numerical tests have unrounded fixtures; status,
identity, memory and serialisation tests have explicit invariants and expected
errors.

### Foundation

**F1. `ElementaryId` (S1-0).** §5.3. A frozen `attrs` type
`(kind, uid, label, created_by)`; UUID4 issuance for origins (per load event)
and components; no ID derived from a path (P2 of the specification); a
serialisation format that round-trips unchanged. Stage 1 issues `origin` and
`component` (and `source` as provenance only). Reviewed before any S1-A task.

**F2. Pipeline configuration, readiness guard, chunked rejection.** §9.1, D5–D7.
The `uncertainty:` block (`stage1`, `mode`, `model_completeness`,
`model_reference`, `shared_estimate_selection`, `output_estimate_selection`,
`single_field_policy`, `reject_fill`) validated with `attrs`, unknown keys
rejected. Today an unknown top-level block is silently accepted and dropped,
including by `Pipeline.to_yaml()`. F2 covers every path: `Pipeline.from_yaml`,
programmatic construction, `to_spec`, `to_yaml`, `expand_pipeline_document`
with `step_blocks` preserved, authored and expanded provenance, and
execution. It adds the readiness guard (§2) and the chunked rejection (D6).

**F3. Run configuration and operation policy.** D4, D5, Q6, Q10. Immutable
run configuration reaches steps through `run_pipeline_job`, `Pipeline.run`
and direct `ProcessStep.execute`. A scoped operation policy gives `BaseData`
arithmetic the mode, selections, fills and the step ID used for warnings and
provenance, with Stage 0 rules for standalone use and Q10's rules for Stage 1
objects outside a policy. Every later rule task uses this interface.

**F4a. State representation and ownership.** §5.1–5.2, D2, D3, D8. The state
class, `EstimatorTarget(measurand, statistic)` and the measurand; ownership,
deep copying of mutable parts, atomic installation; `copy` and `indexed`
transport. No Stage 1 mathematics: under an explicit Stage 1 policy, an
operation whose rule is not implemented yet raises (§2).

**F4b. Kernel access and transport.** The state-aware interface for numerical
kernels, and the transport hooks at every constructor and accessor boundary,
each with a test: `_binary_basedata_op` (builds a minimal result and adopts
arrays), `_install_inplace_result` (copies an explicit attribute list), the
unary helpers, `squeeze`, negation, `in_units`, `to_units`, `magnitudes` and
`scalar_components`. The last two return only nominal values and the current
mapping, so adapters that use them would lose `S`/`T`/`ek`; F4b lists those
adapters and their owning tasks. It also audits the readers of
`.uncertainties` (D3).

**F5. Capabilities and common step arguments.** §9.2, D9 (d), D13. The
class-level awareness and capability declarations on `ProcessStep` (binary
operation, producer, source operands, reused-measurement producer), with the
inheritance rule of D9 (d); the central definitions of `shared_estimate`,
`fill`, `propagate_to_all_role`, `<operand>_uncertainties_roles` and
`declare_shared`, exposed through both surfaces of D13 with nested validation
and isolation tests. Behaviour comes in the owning tasks (SB1, SA2, SA3, SB8);
N1 executes the fallback and audits the declarations.

**F6. Memory harness.** The P2 measurement as a repeatable benchmark, run on
F4a's representation to check that the two-array budget of T1-27 is
reachable: dense `S` and `T` already use it, and nonzero `ek` adds arrays per
alternative. Re-run after SB2, SB6 and SB7a. If the budget cannot hold, STOP and
decide with the maintainer.

**F7. Policy identity for reused results.** D11. The policy identity covers
the pipeline-level `uncertainty:` block and the effective step-level
uncertainty settings (fills, roles, selections, declarations). It is compared
in `ProcessService._prepare_process_execution` before dirty-step selection
and the no-op branch, with the same decision in dry-run planning; a mismatch
forces a full run. The identity stays paired with the processing snapshot
through success, rollback and fallback, so a failed run never leaves
mixed-policy data eligible for reuse. Reused programmatic steps reset their
preparation when the policy changes.

### S1-A

**SA1. Semantics, measurands and targets.** §5.1–5.2, Q3, Q4, Q7. Producers
declare semantics and targets:
- `PoissonUncertainties` (standard uncertainty of the signal);
- `ReduceDimensionality._estimate_uncertainties_from_scatter`
  (`standard_error_mean`, `standard_error_sum`, and `standard_deviation` into
  `spreads`), with its collision policies and wildcard handling;
- `IndexedAverager` (SEM, and STD into `spreads`);
- the adapter `prepare_static_scalar` in
  `modules/helpers/scattering/detector_data.py`; the numerical kernel
  `models.statistics.static_weighted_mean_sem` stays numerical.

Other objects default to `components`. Unit tests per producer (mean and sum
targets, spreads).

**SA2. Alternatives rules.** §6.2, Q6. SA2 installs the residual-only
arithmetic path (`est` only) in `BaseData` binary operations; SB2 later adds
the shared and multiplicity terms to the same path. Alternatives × alternatives and
alternatives × components, pairwise propagation of `est`, the single-estimate
fill with `filled_from` and `reject_fill`, the step-level `fill` mapping,
ComponentId deduplication, and the errors of Q6 before mutation. Owns
T1-18 – T1-20.

**SA3. Producer transitions.** §6.9, Q7. The four roles, applied before any
mutation, never exposing a mixed mapping, for every producer of SA1; the
`shared_correction` role uses SB1's entry. The Stage 0 legacy fold (R0.4)
stays the flag-off behaviour. Owns T1-21.

**SA4. Combination modules.** §6.10, Q2. Input restrictions and result
semantics as answered by Q2. Owns T1-23.

### S1-B

**SB1. Shared entry and selection kernel.** §6.1, Q3. Entry rules B1, B2 and
B2′ into `S`/`T`; eligibility by target; implicit selection of a sole
eligible estimate; explicit step- then pipeline-level selection; the
strict-mode error; the permissive envelope with `envelope_used`; the
provenance record of each entry. Owns T1-17; unit-tests the selection parts
of T1-14 – T1-16.

**SB2. Binary propagation.** §6.2 propagation of `est`, `ek`, `k`, `S`
(linear) and `T` (quadrature), with compute-then-install for in-place
operations and alias tests for the new state. Adds the binary operator class
to the oracle.

**SB3. Unary operations and unit conversion.** §6.3, B6a for unit conversion;
the input is never mutated (I0.9).

**SB4. Output assembly.** §6.7, Q1: σ⁻, σ_indep, σ⁺ per alternative, as a
function used by sinks and tests.

**SB5. Origins and status.** §6.8. Origin issuance per load event (sources and
`AppendProcessingData`), union propagation, the E2 and E4 rules, the shared
status helpers that later tasks use, and strict-mode errors at the operation
that causes them. Origin sets are shared immutably where possible; V2
benchmarks their cost. Owns T1-12.

**SB6. Reductions.** §6.4, Q1, Q4. Weighted means, sums and integrals with
fixed coefficients; B6c consumption of `ek`; data-dependent weights, masks or
bins set `not_guaranteed` (E4) through SB5's helpers unless declared handled.
Covers the kernels in `models.reduction` and `models.integration` and the
adapters in `ReduceDimensionality`, `IndexedAverager` and `Integrate1D`. Owns
T1-01 – T1-03, T1-05, T1-14, T1-15.

**SB7a. Indexing and general linear maps.** §6.5: B6a, B6b, B6b-idx, B6d;
fan-out for advanced indexing in `BaseData.indexed`. Owns T1-06, T1-07.

**SB7b. Fused interpolation.** `SubtractInterpolated1D` builds its
interpolation today by adding two indexed branches of the same background,
which Stage 1 origin checks would flag as E2 before the remap is recognised.
SB7b applies coefficients, multiplicity and origins as one declared linear map
using `models.interpolation.remap_coefficients_1d`, counting nonzero
coefficients on valid outputs (exact hits and nearest-neighbour reuse
included). Owns T1-08, T1-09.

**SB7c. Concatenation.** `ConcatenateDatabundles`: fan-out 1, operands with
disjoint origins, otherwise E2 through SB5.

**SB8. Declared shared contributions.** §6.1 B2′, §9.2
`<operand>_uncertainties_roles` and `declare_shared`, Q8. Response magnitudes
from thickness, transmission and μ-derived factors; reused measurements (E1);
the geometry sensitivities that Q8 places in Stage 1, and no others. Owns
T1-04.

**SB9a. Fit input preparation.** Q5 (a). `models.scaling.prepare_scale_fit_data`
interpolates sigma linearly regardless of the configured signal
interpolation, and `_prepare_unique_dependent` collapses duplicates with
precision weights; `FindScaleFactor1D._combined_sigma` combines every key in
quadrature, which is wrong once keys are alternatives, and ignores `S`/`T`.
SB9a defines estimator selection, duplicate reduction and remapping at the fit
input.

**SB9b. Fit results.** Q5 (b). Parameter uncertainty and status, the `fit`
origin channel, E3. Owns T1-13.

**SB9c. Centroids.** Q5 (c). The `FindCenterOfMass1D` window and clipping
policy.

### Fallback boundary and outputs

**N1. Fallback boundary and inventory.** §6.6, D9, Q9. The framework boundary
that applies B7 to unaware steps (permissive fold with `legacy_folded` and one
warning per step; strict error), meeting D9 (a)–(c); the inventory of the 42
public steps in `modacor.modules.__all__` and their helper adapters (55 Python
files under `modules/`), with an owner per step. Owns T1-22.

**O1. State codec and reconstruction.** Q10. Serialisation today is an
export path: `hdf_processing_sink._write_basedata` writes selected fields, and
the HDF source reads arrays and metadata back. O1 adds an explicit codec and a
reconstruction API for the full state (IDs, `S`, `T`, `ek`, `k`, origins,
status, coverage, provenance), with HDF-specific encoding kept in `io`.

**O2a. Output assembly and selection.** §8.1, §8.3, D10, Q11. Shared
infrastructure for the named fields and the provenance record, the output
alternative selection, and the public-status guard, enforced from here on.

**O2b. Sink adapters.** The HDF processing sink, the Tiled sink and
`BufferSink` (whose `_put_basedata` exports every uncertainty key and would
silently drop the new state). Chunked sinks reject the flag (D6).

**O2c. Single-field policy and plots.** §8.2 for the CSV sink, with labels and
a side file where the format has no metadata slot; plot uncertainty selection
and labels in the visualization modules that feed `PlotlyJSONSink`. MoDaCor
has no NXcanSAS sink; whichever task adds one applies the same policy to
`Idev`. Owns T1-16.

### Module awareness

**N2. Ordinary steps.** Arithmetic, copy, unit, mask and bundle steps:
declare awareness and capabilities, and coverage where they create values
(Q7).

**N3. Reducer, remapper and fit audit.** The adapters were written in SB6,
SB7b and SB9; N3 completes their awareness declarations and documentation
metadata.

**N4. Geometry and correction steps.** Coverage of deterministic factors
(§7, C7.3) and the shared contributions decided in Q8, one PR per correction
group.

### S1-C

**C1. Coverage and model completeness.** §7, Q7. Coverage values and
worst-of propagation; IO data `unquantified` unless an uncertainty source is
configured; module-declared coverage (masks, indices, bin edges and fit
diagnostics are `exact`); `model_completeness` and `model_reference` written
to every output. Owns T1-24.

**O3. Status gate and final output integration.** §8.4. Verifies the
public-status guard with the S1-C fields present. Owns T1-25, T1-26.

### Validation, documentation, activation

**V1. Property and Monte Carlo validation.** T1-10 (at least 1200 random
pipelines over all B3–B6 operator classes, three seeds), T1-11 (a
deterministic failure with multiplicity tracking disabled), T1-28 as defined
by Q5 (d), with the Monte Carlo precision and model assumptions stated in the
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

- **Breadth.** Every public step must be Stage 1-aware at activation (§6.6);
  N2–N4 are split by step group.
- **Memory.** `S`, `T` and `ek` can add frame-sized arrays to every
  `BaseData`; F6 checks feasibility before the rule tasks.
- **Origin and provenance growth.** Unions and copied histories can grow with
  the number of acquisitions and recombinations (V2).
- **Specification gaps.** Real modules will raise cases the specification
  does not cover. They are answered in the specification, not worked around
  in code; P1 may take several rounds.
- **Chunked processing.** Deferred by D6; chunked runs keep Stage 0 until the
  follow-up.
- **Stage 2.** Stage 2 replaces `S`, `T` and `ek` (§12). Stage 1 code should
  not add compatibility layers that Stage 2 would have to keep.

## 10. Review log

Codex reviews this plan; Claude checks each point against the code, answers
it and revises the plan. Each round is recorded here. The maintainer approves
the final version and decides D1–D13 and Q1–Q11.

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
  all points. **Revision 2:** a preparation phase resolving the questions and
  decisions first; foundation tasks before any rule; a readiness guard and
  milestones; one owner per acceptance test; the large tasks split; fits as
  their own task; chunked processing rejected until a follow-up; scalar `S`
  deferred.
- **(2026-11-07): review round 2** (Codex). Verdict: another round, focused on
  dependencies and the new framework decisions. All round-1 scope gaps
  resolved. Main points:
  - M1 lifted the guard before the fallback boundary and sinks, which are
    S1-B work;
  - B1, B7 and O2 still owned tests that only later tasks could pass;
  - F5 needed awareness metadata that N1 introduced (a cycle);
  - the validation order of §2 was not enforced by dependencies; F4 promised
    mathematics before the rules existed; A/B work and N3 overlapped;
  - D9, D11 and D13 lacked implementation detail (outputs from
    `produced_outputs`, no general cache to key, two configuration surfaces);
  - D6 and D10 claimed specification edits that had not been made;
  - three new specification questions; F4, B6, B9 and O2 still too large.

  Claude confirmed the new code claims (`ProcessStep.execute` treats the
  return value as optional bookkeeping; `find_dirty_step_ids` compares sources
  and keys only; `modify_config_by_dict` covers step configuration only; the
  documentation generator reads `ProcessStepDescriber.arguments`), and
  accepted all points. **Revision 3:** M1 is a core checkpoint that keeps
  pipelines blocked, and M2 (internal activation) adds N1, O1 and O2; owners
  are the first task after which a test can pass (§7); capabilities move into
  F5; gate G1 before any rule task; F4 split into representation (no
  mathematics; unimplemented operations raise) and transport; adapters belong
  to the rule tasks, N3 audits; D9, D11 (new task F7) and D13 detailed; D6 and
  D10 marked pending, D10 with its own setting; Q9–Q11 added and the blocker
  columns corrected; B7 and B9 split into three tasks each, O2 into three, N4
  into one PR per correction group. Task groups renamed SA and SB (from A and B),
  because B1–B8 are also the specification's rule names; the IDs above in
  this log are the old ones.
- **(2026-11-07): review round 3** (Codex). Verdict: ready for the
  maintainer's approval after small corrections; P1–P4 can start. No cycles;
  every Q blocker reachable; one owner per acceptance test. Corrections: SB6
  and SB8 need SB4; V2 needs C1; one specification rule renamed by mistake
  in the N1 row; the SA2/SB2 boundary; D9 must also cover objects built and
  exported inside `calculate()`; details for D10, F7, D13 and P4. **Revision
  4** makes all of them (SB8 also depends on SB6, because T1-04 averages).
- **(2026-11-07): scope question** (Claude, at the maintainer's request).
  A check of the foundational assumptions on real MOUSE data: Stage 0
  averages the scalar shared terms (transmission, thickness) down about
  35-fold per Q bin (0.011 % against 0.395 % when kept fully shared), and the
  shared term is comparable to the per-point statistical uncertainty (median
  0.59 %), but the exported `max(poisson, SEM)` leaves the shared terms out
  altogether. Most of Stage 1's machinery (statuses, origins, coverage,
  provenance, strict mode) supports the guaranteed-bounds claim rather than
  the numbers users see, and Stage 2 replaces `S`, `T` and `ek`. Claude
  proposed a reduced scope as an option: declared shared scale terms,
  propagated linearly and reported separately, with the per-point uncertainty
  kept statistical. The maintainer decides before approving this plan.
