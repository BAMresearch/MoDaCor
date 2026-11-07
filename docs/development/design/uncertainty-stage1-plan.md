# Uncertainty propagation Stage 1: work plan

| | |
| --- | --- |
| **Status** | Draft, revision 6 (2026-11-07), for the **redefined Stage 1** (shared scalar sources). Codex reviews it in iterations with Claude (review log, §9), and then the maintainer approves it together with the specification. Work begins after approval, once the instrument examples in MoDaCor-examples run end to end. |
| **Normative source** | [Uncertainty propagation specification](uncertainty-propagation-spec.md), version 2.1-draft: §§5–13 and Appendix A. This plan only orders and sizes the work; where the two differ, the specification wins. |
| **History** | Revisions 1–4 planned the superseded bounds design (specification Appendix C); revision 4 is commit `4aac6d4`. Its working rules carry over (§2); its tasks do not. |
| **Out of scope** | The later capabilities of specification §12: statistical lineages, interpolated statistics, fit-input reuse, geometry calibration sources, Q-dependent standard uncertainties, large per-element source arrays, Q resolution (R19). Chunked processing with the flag on (D6). |

## 1. What Stage 1 delivers

- **Semantic fixes:** statistical estimates with declared targets, descriptive
  spreads kept apart, explicit combination and selection (specification §5).
- **Shared scalar sources** for thickness, transmission, flux, exposure time
  and calibration against external standards. Each source has an identity
  bound once per run, and a signed response through supported corrections,
  reductions and fits. This includes scalars derived from shared measurements
  and factorised covariances of repetitions and fits (§6).
- **Separate export** of the statistical uncertainty and each source's
  response, with a source table, so that downstream analysis can rebuild
  `C = diag(v_stat) + G Gᵀ` or treat the sources as nuisance parameters (§8).
- **Flags** for correlations Stage 1 does not handle, including detected
  statistical reuse (§7).
- **Validation** on the absolute-intensity and operando workflows of the
  example pipelines (§11.2).

## 2. How the work is run

Unchanged from revision 4 where it applies:

- **Roles.** Codex implements one task per brief; Claude writes the briefs,
  keeps the status table and reviews each task independently, re-running the
  tests and checking real data. The maintainer relays briefs and reports,
  answers the specification's open questions (Appendix A), decides D1–D11 and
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
- **Acceptance tests.** Each test of specification §11.2, or each named part
  of one, has one owner (§6): the first task after which it can pass. The
  owner depends, directly or transitively, on every prerequisite of its test.
  Earlier tasks unit-test their part.
- **Gate G1.** No semantics or source task starts before:
  - the foundation (F1–F7);
  - the answers that shape foundation interfaces (P1: Q1, Q2, Q5, Q9, Q10 and Q11);
  - the oracle (P4);
  - the memory feasibility spike (F6).
- **Adapters.** A task that owns a module-level test writes the adapter in
  that step; N1 audits the rest.
- **Numerical kernels stay numerical.** Kernels in `models` and `geometry`
  take arrays; adapters restore units, estimates and responses at the
  `BaseData` boundary. Signed responses never pass through a quadrature
  kernel (S2.18).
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
| P1 | Answer Q1–Q12 in the specification | spec | M, provisional | maintainer | planned |
| P2 | Flag-off baseline of every example pipeline; pinned memory case | — | S–M | working examples | planned |
| P3 | Decisions D1–D11 | — | S | maintainer | planned |
| P4 | Independent oracle and Monte Carlo harness | — | M, provisional | — | planned |
| **F** | **Foundation (no behaviour change)** | | | | |
| F1 | Source identity, registry, binding rules, external UUID5 and the run's source table | S1-SRC | M | P3, Q9 | planned |
| F2 | Pipeline-level `uncertainty:` block (including `sources`) on every pipeline path; readiness guard; chunked rejection | foundation | M–L | P3 (D5, D6) | planned |
| F3 | Run configuration and scoped operation policy | foundation | M | F2 | planned |
| F4a | Stage 1 state on `BaseData`: responses, anchors, snapshots, flags, statistical origins, semantics | foundation | M–L | F1, F3, P3 (D2, D3, D7), Q11 | planned |
| F4b | Transport through every constructor and accessor; response-aware successors of `magnitudes` and `scalar_components`; audit of `.uncertainties` readers | foundation | M | F4a | planned |
| F5 | Capability declarations and common step arguments | foundation | M | F3, P3 (D8) | planned |
| F6 | Memory feasibility spike: normalisation, 2D subtraction, self-absorption, reduction; in-place writers | foundation | M | P2, F4a | planned |
| F7 | Policy identity and source-table identity for reused processing results | foundation | M | F1, F3, P3 (D10) | planned |
| **G1** | **Gate: P1 (Q1, Q2, Q5, Q9–Q11), P4, F1–F7 complete** | | | | |
| **SM** | **Semantics (S1-SEM)** | | | | |
| SM1 | Targets, semantics, spreads and statistical origins in producers | S1-SEM | M | G1 | planned |
| SM2 | Alternatives rules, fills and component deduplication | S1-SEM | M | SM1 | planned |
| SM3 | Producer transitions from `propagate_to_all` | S1-SEM | S–M | SM1, SR1 | planned |
| SM4 | Combination modules and export-estimate selection | S1-SEM | M | SM1 | planned |
| **SR** | **Shared scalar sources (S1-SRC)** | | | | |
| SR1 | Declared sources: bindings, roles, `source_per_element` | S1-SRC | M | G1, Q2, Q10 | planned |
| SR2 | Signed propagation through binary, unary and unit conversion, with anchors | S1-SRC | M–L | SR1, SM2 | planned |
| SR3 | Reductions: linear response contractions beside the statistical kernels | S1-SRC | M | SR2 | planned |
| SR4 | Indexing, concatenation and linear maps (including `SubtractInterpolated1D` and fit preparation) | S1-SRC | M | SR2, SR3 | planned |
| SR5 | Derived scalars: processing-data operands and the absorption-thickness route | S1-SRC | M | SR2, SR3, Q3, Q4, P3 (D11) | planned |
| SR6 | Joint reduction over repetitions (repetition covariance) | S1-SRC | M–L | SR3, Q3 | planned |
| SR7a | Fits: absolute covariance factor and inherited source sensitivities | S1-SRC | M–L | SR3, SR4, Q5 | planned |
| SR7b | External standards: qualified references, calibration results and their import | S1-SRC | M | SR7a, Q6 | planned |
| SR8a | Source-aware flat-plate self-absorption | S1-SRC | M | SR5, Q7 | planned |
| SR8b | Source-aware capillary self-absorption and sample-container corrections | S1-SRC | M | SR5, Q7 | planned |
| SR9 | Steps that are not source-aware raise | S1-SRC | S–M | SR2, F5, Q1, P3 (D9) | planned |
| **M1** | **Core checkpoint: SM and SR merged; their tests pass in one run. Pipelines stay blocked.** | | | | |
| **OF** | **Outputs and flags (S1-OUT)** | | | | |
| OF1 | Flags: detection, propagation, `on_flag` | S1-OUT | M | SR2, SR4, SR7a | planned |
| OF2 | Codec and reconstruction of the Stage 1 state; streamed response writing | S1-OUT | M | F4b, OF1 | planned |
| OF3 | Sinks: HDF, Tiled, buffer (responses, source table, flags, provenance) | S1-OUT | M | OF2, SM4 | planned |
| OF4 | Single-field policy (CSV and side file) and plot payloads | S1-OUT | S–M | OF3 | planned |
| **M2** | **Internal activation: M1 and OF merged; the readiness guard admits internal runs.** | | | | |
| **N, EX** | **Modules and example pipelines** | | | | |
| N1 | Audit of the 42 public steps: source-aware through `BaseData`, source-aware by S2.20, or raising; in-place writers | S1-SRC | M | M2 | planned |
| EX1 | MOUSE: registry, derived or repetition sources, the shared background transmission, μ | examples | M | M2, SR5, SR6, SR8a, Q3, Q4, Q12 | planned |
| EX2a | SAXSess: calibration fit and external standard | examples | M | M2, SR7b, Q6 | planned |
| EX2b | I22 SAXS: calibration fit and external standard | examples | M | M2, SR7b, Q6 | planned |
| EX3 | Operando pipelines: flag review | examples | S | M2, OF1 | planned |
| **V, DOC, ACT** | **Validation, documentation, activation (S1-VAL, S1-DOC)** | | | | |
| V1 | Workflow validation with Monte Carlo: absolute intensity and operando | S1-VAL | M | N1, EX1, EX2a, EX2b, EX3, P4 | planned |
| V2 | Memory benchmark on the converted pipelines | S1-VAL | S–M | N1, F6, EX1, EX2a, EX2b | planned |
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
| D2 | Where the Stage 1 state lives | One `attrs` container held by `BaseData`: responses, anchors, flags, statistical origins, semantics, targets and spreads. It does not propagate itself; F4a defines ownership, copying and atomic installation. |
| D3 | `BaseData.uncertainties` | Keeps its name and holds statistical estimates only (specification S1.1–S1.3, P3). F4b audits its readers (modules, sinks, plots, `FindScaleFactor1D._combined_sigma`). |
| D4 | Flag-off and flag-on rules | Selected per operation through the F3 policy. An operation on objects that carry responses outside an active Stage 1 policy raises, so restored or stray objects never lose their responses silently. |
| D5 | How steps reach pipeline-level configuration | Immutable run configuration through `run_pipeline_job`, `Pipeline.run` and direct `ProcessStep.execute`; never copied into a `DataBundle`; no mutable global state. Arithmetic receives a scoped policy (F3). |
| D6 | Chunked processing | Rejected with the flag on (F2); a follow-up after activation adds the response layout to chunk planning and the chunked sink. |
| D7 | Anchors, snapshots and materialisation | There are two kinds of anchor: nominal branch signals, and pixel-dependent derivatives, with one derivative per derived quantity shared by its sources. An anchor is a snapshot; buffers that are later written in place are copied first (S2.8). Responses may be materialised where arrays are small (after a reduction to 1D) or where the F6 budget allows. Export streams one response at a time. |
| D8 | Where the step-level keys are declared | Defined once, exposed through `ProcessStep.effective_config_schema()` and the merged `ProcessStepDescriber.arguments`, filtered by declared capabilities, with isolation tests (revision 4, D13). |
| D9 | How steps that are not source-aware raise (Q1) | A check at the framework boundary around `ProcessStep.execute()`, before `calculate()`. It inspects the step's processing reads and `IoSource` operands for responses, and raises before mutation if the step is not declared source-aware. |
| D10 | Reused processing results | A policy identity covering the pipeline block, the effective step-level settings and the source table, compared before dirty-step selection in `ProcessService._prepare_process_execution` and in dry-run planning, paired with the snapshot through success, rollback and fallback (revision 4, F7). |
| D11 | How derived scalars reach the steps that use them (S2.11) | Steps that take a scalar operand (`Divide`, `Multiply`, the self-absorption corrections) accept a processing-data operand as an alternative to their `IoSource` keys. The absorption thickness comes from a small dedicated step computing `−ln(T / T_c) / μ` from processing-data and `IoSource` operands; a general expression step is not added. |

## 6. Acceptance-test ownership

| Tests (§11.2) | Owner | Notes |
| --- | --- | --- |
| T1-01 | SR3 | division by a source, then a mean |
| T1-02, T1-03 | SR5 | derived scalars |
| T1-04 | SR8a | |
| T1-05 | SR5 | needs reductions (SR3) and the derived thickness; its memory assertion is V2 |
| T1-06 | SR6 | the MOUSE value is checked again in V1 after EX1 |
| T1-07 (a), (b) | SR7a | |
| T1-07 (c) | OF1 | the `fit_input_reuse` flag |
| T1-08 | SR7b | cross-run reconciliation of exported tables is in T1-17 (a) |
| T1-09 | SR4 | |
| T1-10 | SR1 | the partial-rerun part uses F7 |
| T1-11 | SM1 | |
| T1-12, T1-13 | SM2 | |
| T1-14 | SM4 | |
| T1-15 | SM3 | |
| T1-16 | OF1 | |
| T1-17 (a) | OF3 | HDF, Tiled, buffer; source tables of two runs reconcile by `uid` |
| T1-17 (b), T1-18 | OF4 | CSV and its side file |
| T1-19 | SR9 | |
| T1-20, T1-21 | V1 | on the converted example pipelines |
| T1-22 | V2 | feasibility checked earlier in F6 |

## 7. Tasks

Specification sections are given as §n.

### Preparation

**P1. Open questions.** Claude drafts an answer to each of Q1–Q12 with options
and consequences; Codex reviews; the maintainer decides; the answers go into
the specification. Completion: every question a task depends on is answered
before that task starts; Q1, Q2, Q5 and Q9–Q11 before G1.

**P2. Baseline.** Record the outputs of every example pipeline (keys, units,
uncertainty keys, values) with a comparison harness, and pin the Eiger2 4M
memory case (shape, dtype, pipeline, version, method; persistent and peak
memory separately). Also record a statistical-only reference for each
absolute-intensity pipeline: the flag-off pipeline with the sources it will
declare removed from the estimates (T1-20).

**P4. Oracle.** An independent first-order oracle that computes signed
responses by numerical differentiation of the whole correction chain with
respect to each source, plus a Monte Carlo harness that samples the sources
and the statistical noise. Completion: it reproduces T1-01 to T1-03 and the
MOUSE values of §6.4, and has fixtures for every numerical test of §11.2.

### Foundation

**F1. Source identity.** §6.1:
- the latent-source model with loadings;
- the registry and the binding rules (S2.3), including the value check and the diagnostic for repeated `IoSource` paths;
- qualified external references with UUID5 identities (S2.4);
- the run's source table, with conflict detection and a serialisation that round-trips unchanged.

**F2. Pipeline configuration, guard, chunked rejection.** §9: the
`uncertainty:` block (`stage1`, `export_estimate`, `single_field_policy`,
`on_flag`, `sources`) on every pipeline path (`from_yaml`, programmatic
construction, `to_spec`, `to_yaml`, `expand_pipeline_document` with
`step_blocks`, provenance, execution); unknown keys rejected (today an unknown
top-level block is silently dropped). Adds the readiness guard and the chunked
rejection.

**F3. Run configuration and policy.** D4, D5: immutable run configuration
reaching every execution path, and a scoped operation policy carrying the
step ID for flags and provenance.

**F4a. State representation.** D2, D3, D7. It covers:
- the container;
- the two kinds of anchor, the snapshot rule and the ownership of anchors;
- statistical-origin tags;
- copying and atomic installation; `copy` and `indexed`.

Unimplemented operations raise under a Stage 1 policy.

**F4b. Transport.** The constructor and accessor checklist of revision 4:
`_binary_basedata_op`, `_install_inplace_result`, the unary helpers,
`squeeze`, negation, `in_units`, `to_units`. It also defines the
response-aware successors of `magnitudes` and `scalar_components`, which
return the value, the statistical estimates and the responses together. The
adapters that use them are listed with their owning tasks. Audit of
`.uncertainties` readers.

**F5. Capabilities and step arguments.** D8: declarations (source-aware,
producer, binary operation, source operands) with the inheritance rule of
revision 4 (awareness belongs to the class defining `calculate()`), and the
central definitions of `<operand>_source_id`, `<operand>_uncertainties_roles`,
the processing-data operand (D11), `fit_covariance`, `propagate_to_all_role`
and `fill`.

**F6. Memory feasibility spike.** On the P2 case:
- **the chain:** flux and transmission normalisation, a 2D background subtraction, a flat-plate self-absorption correction and an azimuthal reduction, with 2, 8 and 32 sources;
- **measurements:** unique retained base buffers (behind views and broadcasts), and peak temporaries;
- **the in-place writers:** a list of the steps that write into signal buffers (`ApplyMask`, `SubtractInterpolated1D`, the capillary correction) and the snapshot or copy-on-write rule each needs.

Completion: the T1-22 budget holds, or STOP.

**F7. Reused results.** D10, including the source table, so that partial
reruns keep `uid`s and reject conflicting metadata.

### Semantics

**SM1. Producers.** §5.1: targets for `PoissonUncertainties`, the
`ReduceDimensionality` scatter estimators (`standard_error_mean`,
`standard_error_sum`; `standard_deviation` into `spreads`), `IndexedAverager`
(SEM; STD into `spreads`) and the adapter `prepare_static_scalar` in
`modules/helpers/scattering/detector_data.py` (the kernel in
`models.statistics` stays numerical). Producers add statistical-origin tags.

**SM2. Alternatives rules.** §5.2, in the arithmetic path of `BaseData`.

**SM3. Producer transitions.** §5.4, including the `source` role with a
registry binding.

**SM4. Combination and selection.** §5.3.

### Shared scalar sources

**SR1. Declared sources.** S2.10, Q2, Q9, Q10:
- bindings to registry entries, roles and `source_per_element` with its limit;
- a bound scalar's response `+σ`, its σ no longer in the estimates (P3);
- unbound size-1 operands raise.

**SR2. Signed propagation.** S2.15–S2.17: binary operations (including
broadcasting), unary operations and unit conversion, with anchors. The same
source on both sides adds with its sign. Covers the anchor rules for
pixel-dependent factors (a new derivative anchor or materialisation, D7).

**SR3. Reductions.** S2.18:
- a linear response contraction beside each statistical kernel in `models.reduction` (`weighted_axis_reduction`, `scalar_weight_reduction`) and `models.integration` (`grouped_uncertainties`, `integrated_uncertainty`);
- the contraction reuses that kernel's effective coefficients, masks, denominators, sorting and duplicate-coordinate handling;
- the adapters in the three reducer steps.

**SR4. Linear maps.** S2.19:
- indexing and `ConcatenateDatabundles`;
- the interpolation in `SubtractInterpolated1D`, including masking of the responses at invalid points, which its direct writes currently do only for signal and estimates;
- the fit preparation in `models.scaling.prepare_scale_fit_data`, with the responses passed through the actual interpolation and duplicate-collapse operators.

Responses are exact under these maps, so the existing two-branch interpolation
needs no fusion; the statistical part only raises its flag (OF1).

**SR5. Derived scalars.** S2.11, §6.4, Q3, Q4, D11:
- processing-data operands for `Divide` and `Multiply`, and for the self-absorption corrections, owned here and used by SR8;
- the absorption-thickness step;
- tests showing that transmission, flux and absorption thickness computed with `BaseData` arithmetic share their sources exactly, including a container transmission `T_c`;
- the attenuation coefficient as a source where Q4 says so.

**SR6. Repetition covariance.** S2.12, Q3:
- a joint reduction of several scalar quantities over a repetition axis: a new step, with units, a missing-data policy (common selection only) and covariance validation;
- it produces their means and the factorised sources with their metadata.

**SR7a. Fits.** S2.13, Q5:
- **the kernel:** `models.scaling.fit_scale_factor_1d` returns the parameter order, the absolute covariance, the reduced χ² and the Jacobian needed for inherited sensitivities. `ScaleFitResult` today keeps only marginal σ, and always scales by the reduced χ²;
- **the step:** `FindScaleFactor1D` exports the fit sources and the inherited responses, and supports `fit_covariance: residual_scaled`;
- **the statistical σ:** `_combined_sigma` uses the selected statistical estimate instead of combining every key;
- **the lognormal fitter:** it uses a different uncertainty convention; it is aligned with the rest or documented as out of scope.

**SR7b. External standards.** S2.14, S2.4, Q6:
- the calibration factor with the certified source (qualified reference, UUID5), the standard measurement's inherited sources and the fit sources;
- importing a calibration result from an earlier run with its source table, keeping its `uid`s.

**SR8a. Flat plate.** S2.20, Q7: `FlatPlateSelfAbsorptionCorrection`:
- a signed derivative with respect to the transmission, instead of today's `|derivative| · σ`;
- the transmission read as a processing-data operand when derived (SR5).

**SR8b. Capillary.** S2.20, Q7: `CapillarySelfAbsorptionCorrection` and
`CapillarySampleContainerCorrection`:
- `_sample_mu()` keeps responses instead of reducing to `_ResolvedSampleMu(value, uncertainties)`;
- the container step's existing compound μ derivative is adapted, not duplicated.

**SR9. Steps that are not source-aware.** S2.21, Q1, D9: the boundary check
and its error message.

### Outputs and flags

**OF1. Flags.** §7:
- `broadcast_statistics`, detected in `BaseData` broadcasting;
- `reused_statistics`, from intersecting statistical origins;
- `interpolated_statistics`, from linear maps with fan-out above 1;
- `fit_input_reuse`, from statistical origins, so that copies made before the fit are caught;
- `legacy_fold`;
- union propagation and `on_flag`.

**OF2. Codec.** The full Stage 1 state in a codec and a reconstruction API,
with HDF-specific encoding in `io`. Responses are materialised and written one
source (or chunk) at a time.

**OF3. Sinks.** S3.1–S3.3, S3.5 in the HDF processing sink, the Tiled sink and
`BufferSink`.

**OF4. Single-field policy and plots.** S3.4 for the CSV sink, with the
responses, source table and flags in a side file; plot uncertainty selection
in the visualisation modules feeding `PlotlyJSONSink` (S3.7: not a lossless
output).

### Modules and example pipelines

**N1. Module audit.** Each public step in `modacor.modules.__all__` that can
receive responses is classified as source-aware through `BaseData`,
source-aware by S2.20, or raising (S2.21). The audit also covers every
in-place write into signal buffers (S2.8). The inventory is published with an
owner per step.

**EX1. MOUSE.** In MoDaCor-examples, keeping the existing measurement
equations (specification §6.4):
- **the registry:** declare the sources;
- **the normalisation sources:** derive them from the per-repetition beam measurements (`T = c F_s / F_0`, `d = −ln(T / T_c) / μ`), or obtain them through the repetition covariance, as Q3 decides;
- **the background transmission:** bind `T_c` as one source shared by the background branch's normalisation and the sample thickness;
- **μ:** declare it per Q4;
- **frame normalisation:** normalise frames by the repetition means (Q12);
- **self-absorption:** account for the transmission used again in the self-absorption correction.

**EX2a. SAXSess** and **EX2b. I22 SAXS.** The glassy-carbon calibration fits
with fit and inherited sources, and the standard's certified scale uncertainty
as an external-standard source. EX2a also resolves the SAXSess pipeline's
current selection of an STD estimate, which conflicts with the new spread
semantics.

**EX3. Operando.** Review the flags in the operando pipelines and document
what they mean for time averages and frame differences.

### Validation, documentation, activation

**V1. Workflow validation.** T1-20 and T1-21 on the converted example
pipelines, with the Monte Carlo harness of P4 and the statistical-only
references of P2.

**V2. Memory.** T1-22 on the converted pipelines against the P2 baseline:
unique retained buffers, peak temporaries, and scaling with the number of
sources.

**DOC.** Specification §13.

**ACT.** Every example pipeline with the flag on; differences from the P2
baseline reviewed per instrument and explained in the release notes; the
maintainer decides on the default; minor release with an
`interface-migrations.md` entry.

## 8. Risks

- **Shared measurements outside the declared model.** If a pipeline loads
  transmission, flux and thickness as independent precomputed values, their
  shared measurement is counted more than once and nothing detects it
  (specification §6.4). The binding diagnostic (S2.3) catches only repeated
  `IoSource` paths. EX1 and the pipeline documentation address it.
- **Unknown measurement equations.** A derived route reproduces stored values
  only with the equation actually used. In the MOUSE files this includes a
  constant transmission correction and the background transmission.
- **Repetition covariance from few, possibly drifting repetitions** (Q3).
- **Fit models.** Inherited sensitivities rely on the linearised solution at
  convergence; robust losses and bounded parameters need care (SR7a).
- **Memory** of responses during the 2D steps, and the number of live anchors
  after self-absorption corrections (F6, V2).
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
  thickness reuses the transmission.
- **(2026-11-07): revision 5** (Claude): the plan for specification version
  2.0-draft.
- **(2026-11-07): review round 4** (Codex, on 2.0-draft and revision 5):
  another round needed. Claude verified the findings against the code and the
  MOUSE files:
  - **Confirmed.** The covariance factor needs eigenvalues and a
    standardised construction. Identity binding was missing. Fits must
    propagate inherited sources. Single-field export lost the responses.
    Anchors with scalar coefficients do not close under pixel-dependent
    derivatives. `ScaleFitResult` keeps only marginal σ and always scales by
    the reduced χ². The flat-plate correction attaches `|derivative| · σ`.
    `ApplyMask` writes signal buffers in place.
  - **Expected values corrected.** T1-02 lacked a denominator. The T1-03
    factor at `T = 0.548` is 0.66257.
  - **MOUSE figures confirmed:** correlations −0.9983, +0.9982 and −0.999999
    (near-perfect, not exact); 0.3620 % against 0.4155 % (`ddof = 1`); 0.3626 %
    from the per-repetition values; stored SEMs use `ddof = 0`.
  - **Thickness gap explained.** The 15 % mismatch Codex found comes from the
    background transmission: the stored thickness is `−ln(T / T_c) / μ`, with
    `T_c` the mean transmission of the background measurement. It reproduces
    to `2e−7`. This changes the MOUSE transmission factor to 0.912, against
    2.16 when independent, and makes `T_c` a source shared with the
    background branch.
- **(2026-11-07): revision 6** (Claude), for specification 2.1-draft:
  - **Specification:** §6–§8 rewritten (latent sources with loadings, binding
    and registry, external UUID5, the S2.12 construction, the fit
    decomposition, anchors and snapshots, the `reused_statistics` flag,
    responses in every output). Q1–Q8 re-proposed and Q9–Q12 added.
  - **Plan:**
    - tasks split: SR7 into SR7a and SR7b, SR8 into SR8a and SR8b, EX2 into
      EX2a and EX2b;
    - sizes raised: SR2 and SR6 to M–L;
    - dependencies fixed: SR4 depends on SR3; V1 and V2 depend on the
      converted pipelines;
    - test ownership: T1-07 and T1-17 split into named parts with one
      owner each;
    - foundation-shaping answers moved into gate G1;
    - F6 is now a feasibility spike;
    - D7 and D9 revised, D11 added.
