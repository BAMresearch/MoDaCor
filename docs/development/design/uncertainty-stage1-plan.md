# Uncertainty propagation Stage 1: work plan

| | |
| --- | --- |
| **Status** | Draft, revision 5 (2026-11-07), for the **redefined Stage 1** (shared scalar sources). Codex reviews it in iterations with Claude (review log, §9), and then the maintainer approves it together with the specification. Work begins after approval, once the instrument examples in MoDaCor-examples run end to end. |
| **Normative source** | [Uncertainty propagation specification](uncertainty-propagation-spec.md), version 2.0-draft: §§5–13 and Appendix A. This plan only orders and sizes the work; where the two differ, the specification wins. |
| **History** | Revisions 1–4 planned the superseded bounds design (specification Appendix C); revision 4 is commit `4aac6d4`. Its working rules carry over (§2); its tasks do not. |
| **Out of scope** | The later capabilities of specification §12: statistical lineages, interpolated statistics, fit-input reuse, geometry calibration sources, Q resolution (R19). Chunked processing with the flag on (D6). |

## 1. What Stage 1 delivers

- **Semantic fixes:** statistical estimates with declared targets, descriptive
  spreads kept apart, explicit combination and selection (specification §5).
- **Shared scalar sources** for thickness, transmission, flux, exposure time
  and calibration against external standards, with identity and signed
  response through supported corrections and reductions, including scalars
  derived from shared measurements (§6).
- **Separate export** of the statistical uncertainty and each source's
  response, with a source table, so that downstream analysis can rebuild
  `C = diag(v_stat) + G Gᵀ` or treat the sources as nuisance parameters (§8).
- **Flags** for correlations Stage 1 does not handle (§7).
- **Validation** on the absolute-intensity and operando workflows of the
  example pipelines (§11.2).

## 2. How the work is run

Unchanged from revision 4 where it applies:

- **Roles.** Codex implements one task per brief; Claude writes the briefs,
  keeps the status table and reviews each task independently, re-running the
  tests and checking real data. The maintainer relays briefs and reports,
  answers the specification's open questions (Appendix A), decides D1–D10 and
  approves activation.
- **One task, one branch, one PR, merged to `main`.**
- **Guards.** The readiness guard rejects `uncertainty.stage1: true` in a
  pipeline until milestone M2 (§4); before that, Stage 1 behaviour is
  reachable only from tests, through explicit state and policy. Under an
  explicit Stage 1 policy, an operation whose rule is not implemented yet
  raises instead of copying responses unchanged (F4a).
- **Flag off means no change.** Until activation, every task leaves flag-off
  results identical to the P2 baseline.
- **Comparisons.** Floating-point results of two computation paths use
  `rtol=1e-12`, never `assert_array_equal`; keys, identities, flags and
  untouched buffers are compared exactly.
- **Acceptance tests.** Each test of specification §11.2 has one owner (§6):
  the first task after which it can pass. Earlier tasks unit-test their part.
- **Gate G1.** No semantics or source task starts before the foundation
  (F1–F7), the specification answers it needs (P1), the oracle (P4) and the
  memory feasibility check (F6).
- **Adapters.** A task that owns a module-level test writes the adapter in
  that step; N1 audits the rest.
- **Alias safety.** Compute-then-install for responses and flags, as for
  estimates (I0.7, I0.8, S0.3–S0.5); errors before any mutation.
- **Checks before each PR.** Focused tests, the full suite, `tox -e py312`,
  `lint`, `docs` and `manifest`, and the MoDaCor-examples tests.
- **Commits and releases.** Behaviour behind the guard is `feat:` (minor
  releases). Activation changes outputs and is a minor release with an entry
  in `docs/processing/interface-migrations.md`. Never `type!:` or
  `BREAKING CHANGE:`.
- **STOP and ask** when the specification is ambiguous or seems wrong for real
  data, when a flag-off result changes, when memory exceeds the measured
  budget, or when a step cannot follow a rule without a scientific choice.

## 3. Tasks and status

| ID | Task | Package | Size | Depends on | Status |
| --- | --- | --- | --- | --- | --- |
| **P** | **Preparation (no code in `src/`)** | | | | |
| P1 | Answer Q1–Q8 in the specification | spec | S–M, provisional | maintainer | planned |
| P2 | Flag-off baseline of every example pipeline; pinned memory case | — | S–M | working examples | planned |
| P3 | Decisions D1–D10 | — | S | maintainer | planned |
| P4 | Independent oracle and Monte Carlo harness | — | M, provisional | — | planned |
| **F** | **Foundation (no behaviour change)** | | | | |
| F1 | Source identity and the run's source table | S1-SRC | S | P3 | planned |
| F2 | Pipeline-level `uncertainty:` block on every pipeline path; readiness guard; chunked rejection | foundation | M–L | P3 (D5, D6) | planned |
| F3 | Run configuration and scoped operation policy | foundation | M | F2 | planned |
| F4a | Responses, anchors, flags and semantics on `BaseData`: representation and ownership | foundation | M | F1, F3, P3 (D2, D3, D7) | planned |
| F4b | Transport through every constructor and accessor; audit of `.uncertainties` readers | foundation | M | F4a | planned |
| F5 | Capability declarations and common step arguments | foundation | M | F3, P3 (D8) | planned |
| F6 | Memory harness and anchor feasibility check | foundation | S | P2, F4a | planned |
| F7 | Policy identity for reused processing results | foundation | M | F3, P3 (D10) | planned |
| **G1** | **Gate: P1 (answers needed), P4, F1–F7 complete** | | | | |
| **SM** | **Semantics (S1-SEM)** | | | | |
| SM1 | Targets, semantics and spreads in producers | S1-SEM | M | G1 | planned |
| SM2 | Alternatives rules, fills and component deduplication | S1-SEM | M | SM1 | planned |
| SM3 | Producer transitions from `propagate_to_all` | S1-SEM | S–M | SM1, SR1 | planned |
| SM4 | Combination modules and export-estimate selection | S1-SEM | M | SM1 | planned |
| **SR** | **Shared scalar sources (S1-SRC)** | | | | |
| SR1 | Declared sources: roles, kinds, external references | S1-SRC | M | G1, Q2 | planned |
| SR2 | Signed propagation through binary, unary and unit conversion, with anchors | S1-SRC | M | SR1, SM2 | planned |
| SR3 | Reductions (`ReduceDimensionality`, `IndexedAverager`, `Integrate1D`) | S1-SRC | M | SR2 | planned |
| SR4 | Indexing, concatenation and linear maps (including `SubtractInterpolated1D`) | S1-SRC | M | SR2 | planned |
| SR5 | Derived scalars: transmission, flux and absorption thickness from shared measurements | S1-SRC | S–M | SR2, Q3, Q4 | planned |
| SR6 | Joint reduction over repetitions (repetition covariance) | S1-SRC | M | SR3, Q3 | planned |
| SR7 | Fit sources (`FindScaleFactor1D`) and external-standard calibration | S1-SRC | M | SR3, SR4, Q5, Q6 | planned |
| SR8 | Source-aware corrections (self-absorption) | S1-SRC | M | SR2, Q7 | planned |
| SR9 | Steps that are not source-aware | S1-SRC | M | SR2, F5, Q1, P3 (D9) | planned |
| **M1** | **Core checkpoint: SM and SR merged; their tests pass in one run. Pipelines stay blocked.** | | | | |
| **OF** | **Outputs and flags (S1-OUT)** | | | | |
| OF1 | Flags: detection, propagation, `on_flag` | S1-OUT | M | SR2, SR4, SR7 | planned |
| OF2 | Codec and reconstruction of the Stage 1 state | S1-OUT | M | F4b, OF1 | planned |
| OF3 | Sinks: HDF, Tiled, buffer (responses, source table, flags, provenance) | S1-OUT | M | OF2, SM4 | planned |
| OF4 | Single-field policy (CSV) and plot payloads | S1-OUT | S–M | OF3 | planned |
| **M2** | **Internal activation: M1 and OF merged; the readiness guard admits internal runs.** | | | | |
| **N, EX** | **Modules and example pipelines** | | | | |
| N1 | Audit of the 42 public steps: source-aware, linear pass-through, or handled by SR9 | S1-SRC | M | M2 | planned |
| EX1 | MOUSE: source declarations; transmission, flux and thickness as derived or repetition sources; μ | examples | M | M2, SR5, SR6, SR8, Q3, Q4 | planned |
| EX2 | SAXSess and I22: calibration fits and external standards as sources | examples | M | M2, SR7, Q6 | planned |
| EX3 | Operando pipelines: flag review | examples | S | M2, OF1 | planned |
| **V, DOC, ACT** | **Validation, documentation, activation (S1-VAL, S1-DOC)** | | | | |
| V1 | Workflow validation with Monte Carlo: absolute intensity and operando | S1-VAL | M | N1, EX1–EX3, P4 | planned |
| V2 | Memory benchmark | S1-VAL | S | N1, F6 | planned |
| DOC | Public guide regenerated from the specification | S1-DOC | M | M2 | planned |
| ACT | End-to-end verification and public activation | activation | M | all tasks above | planned |

Sizes: XS under an hour, S a few hours, M about a day, L several days.
"Provisional" sizes depend on decisions and finish on completion criteria
(§7), not a timebox. A Q in the dependency column means the specification's
answer to that question (P1). EX tasks are done in the MoDaCor-examples
repository.

## 4. Milestones

- **M1, core checkpoint.** All SM and SR tasks merged; their acceptance tests
  pass in one integration run. Pipelines still reject the flag.
- **M2, internal activation.** M1 plus the flags and outputs (OF1–OF4). The
  readiness guard admits `uncertainty.stage1: true` for internal runs, so the
  example pipelines can be converted (EX1–EX3).
- **Public activation (ACT).** Module audit (N1), example pipelines,
  validation (V1, V2) and documentation complete; every example pipeline
  verified; the maintainer decides on the default.

## 5. Implementation decisions (P3)

| ID | Question | Recommendation |
| --- | --- | --- |
| D1 | Merge per task or keep a branch? | Merge per task behind the guard and milestones. |
| D2 | Where the Stage 1 state lives | One `attrs` container held by `BaseData`: responses, anchors, flags, semantics, targets and spreads. It does not propagate itself; F4a defines ownership, copying and atomic installation. |
| D3 | `BaseData.uncertainties` | Keeps its name and holds statistical estimates only (specification S1.1–S1.3, P3). F4b audits its readers (modules, sinks, plots, `FindScaleFactor1D._combined_sigma`). |
| D4 | Flag-off and flag-on rules | Selected per operation through the F3 policy. An operation on objects that carry responses outside an active Stage 1 policy raises, so restored or stray objects never lose their responses silently. |
| D5 | How steps reach pipeline-level configuration | Immutable run configuration through `run_pipeline_job`, `Pipeline.run` and direct `ProcessStep.execute`; never copied into a `DataBundle`; no mutable global state. Arithmetic receives a scoped policy (F3). |
| D6 | Chunked processing | Rejected with the flag on (F2); a follow-up after activation adds the response layout to chunk planning and the chunked sink. |
| D7 | Anchors and materialisation | Anchors are immutable arrays referenced by responses. Responses stay anchored through the 2D steps, where several sources share one branch signal, and may be materialised where arrays are small (after a reduction to 1D). The memory check in F6 confirms the 2D budget. |
| D8 | Where the step-level keys are declared | Defined once, exposed through `ProcessStep.effective_config_schema()` and the merged `ProcessStepDescriber.arguments`, filtered by declared capabilities, with isolation tests (revision 4, D13). |
| D9 | Steps that are not source-aware (if Q1 chooses the fold) | A framework boundary around `ProcessStep.execute()`, before `calculate()`, with input and output scope from processing reads and writes, and an execution-scoped context so that objects built and exported inside `calculate()` carry `unattributed_shared` (revision 4, D9 (a)–(e)). |
| D10 | Reused processing results | A policy identity covering the pipeline block and the effective step-level settings, compared before dirty-step selection in `ProcessService._prepare_process_execution` and in dry-run planning, paired with the snapshot through success, rollback and fallback (revision 4, F7). |

## 6. Acceptance-test ownership

| Tests (§11.2) | Owner | Notes |
| --- | --- | --- |
| T1-01 | SR3 | division by a source, then a mean |
| T1-02, T1-03 | SR5 | derived scalars |
| T1-04 | SR8 | |
| T1-05 | SR3 | functional part; the memory part is V2 |
| T1-06 | SR6 | the MOUSE value is checked again in V1 after EX1 |
| T1-07 | SR7 | its flag part needs OF1, which depends on SR7; the flag assertion moves to OF1 |
| T1-08 | SR7 | |
| T1-09 | SR4 | |
| T1-10 | SM1 | |
| T1-11, T1-12 | SM2 | |
| T1-13 | SM4 | |
| T1-14 | SM3 | |
| T1-15 | OF1 | includes the `fit_input_reuse` case of T1-07 |
| T1-16 | OF3 | |
| T1-17 | OF4 | |
| T1-18 | SR9 | |
| T1-19, T1-20 | V1 | on the converted example pipelines |
| T1-21 | V2 | feasibility checked earlier in F6 |

## 7. Tasks

Specification sections are given as §n.

### Preparation

**P1. Open questions.** Claude drafts an answer to each of Q1–Q8 with options
and consequences; Codex reviews; the maintainer decides; the answers go into
the specification. Completion: every question a task depends on is answered
before that task starts.

**P2. Baseline.** Record the outputs of every example pipeline (keys, units,
uncertainty keys, values) with a comparison harness, and pin the Eiger2 4M
memory case (shape, dtype, pipeline, version, method; persistent and peak
memory separately).

**P4. Oracle.** An independent first-order oracle that computes signed
responses by numerical differentiation of the whole correction chain with
respect to each source, plus a Monte Carlo harness that samples the sources
and the statistical noise. Completion: it reproduces T1-01 to T1-03 and the
MOUSE value of T1-06, and has fixtures for every numerical test of §11.2.

### Foundation

**F1. Source identity and table.** §6.1: identity, metadata, external
references, the run's source table, a serialisation that round-trips
unchanged.

**F2. Pipeline configuration, guard, chunked rejection.** §9: the
`uncertainty:` block (`stage1`, `export_estimate`, `single_field_policy`,
`on_flag`) on every pipeline path (`from_yaml`, programmatic construction,
`to_spec`, `to_yaml`, `expand_pipeline_document` with `step_blocks`,
provenance, execution); unknown keys rejected (today an unknown top-level
block is silently dropped). Adds the readiness guard and the chunked
rejection.

**F3. Run configuration and policy.** D4, D5: immutable run configuration
reaching every execution path, and a scoped operation policy carrying the
step ID for flags and provenance, and the execution-scoped context used by
SR9.

**F4a. State representation.** D2, D3, D7: the container, anchors and their
ownership, copying, atomic installation; `copy` and `indexed`. Unimplemented
operations raise under a Stage 1 policy.

**F4b. Transport.** The constructor and accessor checklist of revision 4:
`_binary_basedata_op`, `_install_inplace_result`, the unary helpers,
`squeeze`, negation, `in_units`, `to_units`, `magnitudes`,
`scalar_components`; adapters that use the last two are listed with their
owning tasks. Audit of `.uncertainties` readers.

**F5. Capabilities and step arguments.** D8: declarations (source-aware,
producer, binary operation, source operands) with the inheritance rule of
revision 4 (awareness belongs to the class defining `calculate()`), and the
central definitions of `<operand>_uncertainties_roles`,
`<operand>_source_kind`, `<operand>_external_reference`,
`propagate_to_all_role` and `fill`.

**F6. Memory feasibility.** Anchored responses on the P2 case; the target is
one frame-sized array per branch anchor during 2D processing (T1-21). STOP if
it cannot hold.

**F7. Reused results.** D10.

### Semantics

**SM1. Producers.** §5.1: targets for `PoissonUncertainties`, the
`ReduceDimensionality` scatter estimators (`standard_error_mean`,
`standard_error_sum`; `standard_deviation` into `spreads`), `IndexedAverager`
(SEM; STD into `spreads`) and the adapter `prepare_static_scalar` in
`modules/helpers/scattering/detector_data.py` (the kernel in
`models.statistics` stays numerical).

**SM2. Alternatives rules.** §5.2, in the arithmetic path of `BaseData`.

**SM3. Producer transitions.** §5.4, including the `source` role.

**SM4. Combination and selection.** §5.3.

### Shared scalar sources

**SR1. Declared sources.** S2.8, Q2: roles, kinds and external references from
step configuration; a scalar's response `+σ`; its σ no longer in the estimates
(P3).

**SR2. Signed propagation.** S2.13–S2.15: binary operations (including
broadcasting), unary operations and unit conversion, with anchors; the same
source on both sides adds with its sign.

**SR3. Reductions.** S2.16 in the kernels of `models.reduction` and
`models.integration` and the three reducer steps.

**SR4. Linear maps.** S2.17: indexing, `ConcatenateDatabundles`, and the
interpolation in `SubtractInterpolated1D` and in
`models.scaling.prepare_scale_fit_data`. Responses are exact under these maps,
so the existing two-branch interpolation needs no fusion; the statistical
part only raises its flag (OF1).

**SR5. Derived scalars.** S2.9, §6.4, Q3, Q4: tests showing that transmission,
flux and absorption thickness computed with `BaseData` arithmetic share their
sources exactly; the attenuation coefficient as a source where Q4 says so.

**SR6. Repetition covariance.** S2.10, Q3: a joint reduction of several scalar
quantities over a repetition axis (a new step, or an option of
`ReduceDimensionality`), producing their means and the factorised sources.

**SR7. Fits and standards.** S2.11, S2.12, Q5, Q6: `FindScaleFactor1D` exports
its parameters as sources from a factor of the parameter covariance and marks
its inputs for `fit_input_reuse`; `FindScaleFactor1D._combined_sigma` uses the
selected statistical estimate instead of combining every key; a calibration
factor carries the standard's certified uncertainty with its external
reference.

**SR8. Source-aware corrections.** S2.18, Q7: the derivative of the
self-absorption factor with respect to the transmission and μ in
`FlatPlateSelfAbsorptionCorrection` and `CapillarySelfAbsorptionCorrection`.

**SR9. Steps that are not source-aware.** S2.19, Q1, D9.

### Outputs and flags

**OF1. Flags.** §7: detection in `BaseData` broadcasting
(`broadcast_statistics`), in linear maps with fan-out above 1
(`interpolated_statistics`), at fit application (`fit_input_reuse`), and the
two transition and fallback flags; union propagation; `on_flag`.

**OF2. Codec.** The full Stage 1 state in a codec and a reconstruction API,
with HDF-specific encoding in `io`; anchors are materialised at export.

**OF3. Sinks.** S3.1–S3.3, S3.5 in the HDF processing sink, the Tiled sink and
`BufferSink`.

**OF4. Single-field policy and plots.** S3.4 for the CSV sink (side file where
the format has no metadata slot); plot uncertainty selection in the
visualization modules feeding `PlotlyJSONSink`.

### Modules and example pipelines

**N1. Module audit.** Every public step in `modacor.modules.__all__` that can
receive responses is source-aware, linear pass-through, or handled by SR9;
the inventory is published with an owner per step.

**EX1. MOUSE.** In MoDaCor-examples: declare source kinds; derive transmission,
flux and thickness from the per-repetition beam measurements in the files
(`direct_beam_profile` and `sample_beam_profile` flux, `overall_mu`) or through
the repetition covariance, as Q3 decides; declare μ per Q4; account for the
transmission used again in the self-absorption correction.

**EX2. SAXSess and I22.** The glassy-carbon calibration fits as fit sources,
and the standard's certified uncertainty as an external-standard source.

**EX3. Operando.** Review the flags in the operando pipelines and document
what they mean for time averages and frame differences.

### Validation, documentation, activation

**V1. Workflow validation.** T1-19 and T1-20 on the converted example
pipelines, with the Monte Carlo harness of P4.

**V2. Memory.** T1-21 against the P2 baseline.

**DOC.** Specification §13.

**ACT.** Every example pipeline with the flag on; differences from the P2
baseline reviewed per instrument and explained in the release notes; the
maintainer decides on the default; minor release with an
`interface-migrations.md` entry.

## 8. Risks

- **Shared measurements outside the declared model.** If a pipeline loads
  transmission, flux and thickness as independent precomputed values, their
  shared measurement is counted more than once and nothing detects it
  (specification §6.4). EX1 and the pipeline documentation address it.
- **Repetition covariance from few repetitions** is noisy (Q3).
- **Memory** of responses during the 2D steps (F6, V2).
- **Breadth** of the module audit (N1).
- **Later capabilities.** The source identity and anchors must serve the
  lineage, interpolation and geometry capabilities of §12 without rework.

## 9. Review log

- **(2026-11-07): revisions 1–4** planned the superseded bounds design. Codex
  reviewed three rounds; revision 4 (`4aac6d4`) was found ready for approval.
- **(2026-11-07): scope decision.** A check on real MOUSE data showed that the
  shared terms matter, but that most of the bounds machinery would not change
  the numbers users see. The maintainer chose a smaller first delivery:
  statistical uncertainty plus explicit, signed shared-source sensitivity,
  starting with thickness, transmission, flux, exposure time and calibration
  against external standards. The maintainer also raised that transmission
  and flux can share a direct-beam measurement, and that an absorption-derived
  thickness reuses the transmission. On the MOUSE data the three quantities
  are perfectly correlated over their five repetitions; specification §6.4
  handles them as derived scalars or through the repetition covariance.
- **(2026-11-07): revision 5** (Claude): this plan, for specification version
  2.0-draft.
