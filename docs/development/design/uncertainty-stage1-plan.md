# Uncertainty propagation Stage 1: work plan

| | |
| --- | --- |
| **Status** | Draft, revision 10 (2026-11-09), for the **redefined Stage 1** (shared scalar sources). Codex reviews it in iterations with Claude (review log, §9), and then the maintainer approves it together with the specification. Work begins after approval, once the instrument examples in MoDaCor-examples run end to end. |
| **Normative source** | [Uncertainty propagation specification](uncertainty-propagation-spec.md), version 2.5-draft: §§5–13 and Appendix A. This plan only orders and sizes the work; where the two differ, the specification wins. |
| **History** | Revisions 1–4 planned the superseded bounds design (specification Appendix C); revision 4 is commit `4aac6d4`. Its working rules carry over (§2); its tasks do not. |
| **Out of scope** | The later capabilities of specification §12: general quality-control flags, statistical lineages, interpolated statistics, fit-input reuse, geometry calibration sources (including angle responses in the five specialised corrections and `PolarizationCorrection`), Q-dependent reference covariance, optimised large per-element source counts, the primary-beam-flux stability study, μ uncertainty assessment, Q resolution (R19). The MOUSE detector-integration migration (T1-10b). Chunked processing with the flag on (D6). |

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
  answered the specification's open questions (Appendix A), decides D1–D12 and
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
  - the foundation (F1a–F7);
  - the oracle (P4);
  - the memory feasibility spike (F6).

  The open questions are all answered (P1).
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
| P1 | Answer Q1–Q12 in the specification | spec | M | maintainer | done (2026-11-09) |
| P2 | Flag-off baseline of every example pipeline; pinned memory case | — | S–M | working examples | planned |
| P3 | Decisions D1–D12 | — | S | maintainer | planned |
| P4 | Independent oracle and Monte Carlo harness | — | M, provisional | — | planned |
| **F** | **Foundation (no behaviour change)** | | | | |
| F1a | Source identity model, registry and explicit bindings, qualified external references (certified or estimated) with UUID5, the run's source table | S1-SRC | M | P3 | planned |
| F1b | `IoSource` definition and read fingerprints, realisation evidence, invalidation on source replacement (S2.3a) | S1-SRC | M | F1a, P3 (D12) | planned |
| F2 | Pipeline-level `uncertainty:` block (including `sources`, `source_per_element_limit` and the export options) on every pipeline path; readiness guard; chunked rejection | foundation | M–L | P3 (D5, D6) | planned |
| F3 | Run configuration and scoped operation policy | foundation | M | F2 | planned |
| F4a | Stage 1 state on `BaseData`: responses, anchors, snapshots, structured flag events, measurement identities and active dependencies, semantics, estimator provenance | foundation | M–L | F1a, F3, P3 (D2, D3, D7) | planned |
| F4b | Transport through every constructor and accessor; response-aware successors of `magnitudes` and `scalar_components`; audit of `.uncertainties` readers | foundation | M | F4a | planned |
| F5 | Capability declarations, common step arguments and the preflight of D9 | foundation | M | F3, P3 (D8, D9) | planned |
| F6 | Memory feasibility spike: fixed-basis and per-element sources through normalisation, 2D subtraction, self-absorption, reduction; in-place writers | foundation | M | P2, F4a | planned |
| F7 | Policy identity and source-table identity for reused processing results | foundation | M | F1b, F3, P3 (D10) | planned |
| **G1** | **Gate: P4 and F1a–F7 complete (P1 is done)** | | | | |
| **SM** | **Semantics (S1-SEM)** | | | | |
| SM1 | Targets, semantics, spreads, estimator provenance (S1.9), measurement identities and active dependencies in producers | S1-SEM | M | G1 | planned |
| SM2 | Alternatives rules, fills and component deduplication | S1-SEM | M | SM1 | planned |
| SM3 | Producer transitions from `propagate_to_all` | S1-SEM | S–M | SM1, SR1 | planned |
| SM4 | Combination modules, alternatives kept to the selection boundary (S1.10), export-estimate selection | S1-SEM | M | SM1 | planned |
| **SR** | **Shared scalar sources (S1-SRC)** | | | | |
| SR1 | Ingested sources: automatic and explicit binding, roles, `source_per_element` with its preflight limit | S1-SRC | M | G1 | planned |
| SR2 | Signed propagation through binary, unary and unit conversion, with anchors | S1-SRC | M–L | SR1, SM2 | planned |
| SR3 | Reductions: linear response contractions beside the statistical kernels | S1-SRC | M | SR2 | planned |
| SR4 | Indexing, concatenation and linear maps (including `SubtractInterpolated1D` and fit preparation) | S1-SRC | M | SR2, SR3 | planned |
| SR5a | Processing-data scalar operands (`Divide`, `Multiply`, the self-absorption corrections) | S1-SRC | S–M | SR2, P3 (D11) | planned |
| SR5b | Absorption-thickness step and derived-scalar tests | S1-SRC | M | SR5a, SR3 | planned |
| SR6 | Joint reduction over repetitions (repetition covariance) | S1-SRC | M–L | SR3 | planned |
| SR7a | Fits: the estimator sensitivity `S` (`normal` and `lognormal` models, analytical-first threshold checks), absolute covariance factor and inherited source sensitivities | S1-SRC | L, provisional | SR3, SR4 | planned |
| SR7b | External standards: SRM 3600 certified-curve and coupon sources, estimated references, calibration results and their import | S1-SRC | M | SR7a, OF2 | planned |
| SR8a | Source-aware flat-plate self-absorption | S1-SRC | M | SR5a | planned |
| SR8b | Source-aware capillary self-absorption and sample-container corrections | S1-SRC | M–L | SR5a | planned |
| SR8c | Source-aware detector-efficiency and attenuator-plate corrections | S1-SRC | M | SR5a | planned |
| SR9 | Steps that are not source-aware raise | S1-SRC | S–M | SR2, F5, P3 (D9) | planned |
| SR10 | Explicit promotion of statistical reductions (S2.11a) | S1-SRC | M | SR1, SR3 | planned |
| **M1** | **Core checkpoint: SM and SR merged (SR7b after OF2); their tests pass in one run. Pipelines stay blocked.** | | | | |
| **OF** | **Outputs and flags (S1-OUT)** | | | | |
| OF1 | Flags: detection, structured origin-attributed events, propagation, `on_flag`; `promoted_input_reuse` | S1-OUT | M | SR2, SR4, SR7a, SR10 | planned |
| OF2 | Codec and reconstruction of the Stage 1 state; streamed response writing | S1-OUT | M | F4b, OF1 | planned |
| OF3 | Sinks: HDF, Tiled, buffer (alternatives, responses, source table, flag events, provenance; default HDF5 `sigma_stat` and `sigma_total` summaries) | S1-OUT | M–L | OF2, SM4 | planned |
| OF4 | Text export (default four columns and mandatory sidecar), single-field policy, plot payloads | S1-OUT | M | OF3 | planned |
| **M2** | **Internal activation: M1 and OF merged; the readiness guard admits internal runs.** | | | | |
| **N, EX** | **Modules and example pipelines** | | | | |
| N1 | Audit of the public steps: source-aware through `BaseData`, source-aware by S2.20 (five corrections), or raising; in-place writers | S1-SRC | M | M2 | planned |
| EX1 | MOUSE: sources, derived or repetition routes, the shared background transmission, μ; per-frame flux kept | examples | M | M2, SR5b, SR6, SR8a | planned |
| EX2a | SAXSess: water-reference calibration fit and its estimated reference-scale source | examples | M | M2, SR7b, maintainer (water-reference 1σ value) | planned |
| EX2b | I22 SAXS: lognormal calibration fit and the estimated reference-scale source | examples | M | M2, SR7b, maintainer (I22 1σ value) | planned |
| EX3 | Operando pipelines: flag review | examples | S | M2, OF1 | planned |
| **V, DOC, ACT** | **Validation, documentation, activation (S1-VAL, S1-DOC)** | | | | |
| V1 | Workflow validation with Monte Carlo: absolute intensity and operando | S1-VAL | M | N1, EX1, EX2a, EX2b, EX3, P4 | planned |
| V2 | Resource benchmark on the converted pipelines: 2–100 sources, memory, allocations, runtime | S1-VAL | M | N1, F6, EX1, EX2a, EX2b | planned |
| DOC | Public guide regenerated from the specification | S1-DOC | M | M2 | planned |
| ACT | End-to-end verification and public activation | activation | M | all tasks above | planned |

Sizes: XS under an hour, S a few hours, M about a day, L several days.
"Provisional" sizes depend on decisions and finish on completion criteria
(§7), not a timebox. A Q in the dependency column means the specification's
answer to that question; all are answered (P1). EX tasks are done in the
MoDaCor-examples repository.

## 4. Milestones

- **M1, core checkpoint.** All SM and SR tasks merged; their acceptance tests
  pass in one integration run. SR7b imports earlier calibration results
  through the codec, so it follows OF2. Pipelines still reject the flag.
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
| D2 | Where the Stage 1 state lives | One `attrs` container held by `BaseData`: responses, anchors, structured flag events, measurement identities and active dependencies, estimator provenance, semantics, targets and spreads. It does not propagate itself; F4a defines ownership, copying and atomic installation. |
| D3 | `BaseData.uncertainties` | Keeps its name and holds statistical estimates only (specification S1.1–S1.3, P3). F4b audits its readers (modules, sinks, plots, `FindScaleFactor1D._combined_sigma`). |
| D4 | Flag-off and flag-on rules | Selected per operation through the F3 policy. An operation on objects that carry responses outside an active Stage 1 policy raises, so restored or stray objects never lose their responses silently. |
| D5 | How steps reach pipeline-level configuration | Immutable run configuration through `run_pipeline_job`, `Pipeline.run` and direct `ProcessStep.execute`; never copied into a `DataBundle`; no mutable global state. Arithmetic receives a scoped policy (F3). |
| D6 | Chunked processing | Rejected with the flag on (F2); a follow-up after activation adds the response layout to chunk planning and the chunked sink. |
| D7 | Anchors, snapshots and materialisation | There are two kinds of anchor: nominal branch signals, and pixel-dependent derivatives, with one derivative per derived quantity shared by its sources. An anchor is a snapshot; buffers that are later written in place are copied first (S2.8). Responses may be materialised where arrays are small (after a reduction to 1D) or where the F6 budget allows. Export streams one response at a time. |
| D8 | Where the step-level keys are declared | Defined once, exposed through `ProcessStep.effective_config_schema()` and the merged `ProcessStepDescriber.arguments`, filtered by declared capabilities, with isolation tests (revision 4, D13). |
| D9 | How steps that are not source-aware raise (Q1, S2.21) | A preflight before preparation and `calculate()` from the step's validated operand declarations, registry bindings and processing reads (the dependency contract); `IoSource.get_data()` returns plain arrays, so responses cannot be inspected there. The response-aware loader raises as a backstop. A step whose contract does not expose its operand use is rejected under Stage 1. |
| D10 | Reused processing results | A policy identity covering the pipeline block, the effective step-level settings and the source table, compared before dirty-step selection in `ProcessService._prepare_process_execution` and in dry-run planning, paired with the snapshot through success, rollback and fallback (revision 4, F7). |
| D11 | How derived scalars reach the steps that use them (S2.11) | Steps that take a scalar operand (`Divide`, `Multiply`, the self-absorption corrections) accept a processing-data operand as an alternative to their `IoSource` keys, through the existing required-input validation and dependency contract, mutually exclusive with the `IoSource` keys. The absorption thickness comes from a small dedicated step computing `−ln(T / T_c) / μ`, validating its domain (`0 < T < T_c`, `μ > 0`) and units before any mutation. A general expression step is not added. |
| D12 | Where `IoSource` fingerprints live (S2.3a) | In the `IoSource` base class: a definition fingerprint computed at registration or reconfiguration (loader type, canonical resource location, immutable loader settings), and a read fingerprint per read (value and σ references, effective selection). Scalar reads add a realisation token from the loaded value, σ and units. Array reads rely on documented immutable selections or source revisions, and otherwise recompute. No HDF5 link-alias resolution. |

## 6. Acceptance-test ownership

| Tests (§11.2) | Owner | Notes |
| --- | --- | --- |
| T1-01 | SR3 | division by a source, then a mean |
| T1-02, T1-03 | SR5b | derived scalars |
| T1-04 | SR8a | |
| T1-04b | SR8c | detector efficiency and attenuator plate, both `apply_as` directions |
| T1-05 | SR5b | needs reductions (SR3) and the derived thickness; its memory assertion is V2 |
| T1-06 | SR6 | the MOUSE value is checked again in V1 after EX1 |
| T1-07 (a)–(c) | SR7a | |
| T1-07 (d) | OF1 | the `fit_input_reuse` flag |
| T1-08 | SR7b | the import uses the OF2 codec; reconciliation of exported tables is in T1-17 (a) |
| T1-09 | SR4 | |
| T1-10, T1-10c | SR1 | fingerprints from F1b; partial reruns use F7 |
| T1-10a | SR10 | ingestion defaults from SR1, reductions from SR3 |
| T1-10b | — | not an activation gate: runs when the MOUSE detector integration migrates (later work); SR10 unit-tests the ROI-and-complement interface on synthetic data |
| T1-11 | SM1 | |
| T1-12, T1-13 | SM2 | |
| T1-14 | SM4 | |
| T1-15 | SM3 | |
| T1-15b | OF3 | needs estimator provenance (SM1), selection (SM4) and export |
| T1-15c | SR6 | the round trip of the flux-model declaration is part of T1-17 (a) |
| T1-16 | OF1 | |
| T1-16b | OF4 | flag events through HDF5 and CSV round trips |
| T1-17 (a) | OF3 | HDF, Tiled, buffer; source tables of two runs reconcile by `uid`; HDF5 summaries |
| T1-17 (b), T1-18 | OF4 | four-column text, sidecar, legacy and single-field modes |
| T1-19 | SR9 | |
| T1-20, T1-21 | V1 | on the converted example pipelines |
| T1-22 | V2 | feasibility checked earlier in F6 |

## 7. Tasks

Specification sections are given as §n.

### Preparation

**P1. Open questions.** Done on 2026-11-09: the maintainer decided Q1–Q12,
and the specification records them (2.5-draft, Appendix A and Appendix B,
decisions 4–15).

**P2. Baseline.** Record the outputs of every example pipeline (keys, units,
uncertainty keys, values) with a comparison harness, and pin the Eiger2 4M
memory case (shape, dtype, pipeline, version, method; persistent and peak
memory separately). The baseline keeps the existing estimators (Q12); it is
the migration reference, not the 1e-12 reference of T1-20, which is computed
on the converted pipelines.

**P4. Oracle.** An independent first-order oracle that computes signed
responses by numerical differentiation of the whole correction chain with
respect to each source (refitting where the chain contains a fit), plus a
Monte Carlo harness that samples the sources and the statistical noise. Completion: it reproduces T1-01 to T1-03 and the
MOUSE values of §6.4, and has fixtures for every numerical test of §11.2.

### Foundation

**F1a. Source identity.** §6.1:
- the latent-source model with loadings;
- the registry and explicit bindings (`<operand>_source_id`, `<operand>_source_ids`), with the value check;
- qualified external references, `certified` or `estimated`, with their 1σ convention and specimen identity, and UUID5 identities (S2.4);
- the run's source table, with conflict detection on physical metadata and a serialisation that round-trips unchanged.

**F1b. `IoSource` fingerprints.** S2.3a, D12: definition and read
fingerprints, realisation evidence, invalidation of caches and dependents on
source replacement or reconfiguration, and immutable slices of append-only
HDF5 datasets. It does not resolve HDF5 link aliases (documented, with
explicit binding as the remedy).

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
- measurement identities, active statistical dependencies and provenance, kept apart (§7);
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
central definitions of `<operand>_source_id` and `<operand>_source_ids`,
`<operand>_uncertainties_roles`, the processing-data operand (D11),
`fit_covariance`, `propagate_to_all_role` and `fill`. It also adds the
preflight of D9.

**F6. Memory feasibility spike.** On the P2 case:
- **the chain:** flux and transmission normalisation, a 2D background subtraction, a flat-plate self-absorption correction and an azimuthal reduction;
- **two source classes, measured separately:** fixed-basis scalar sources (2, 8 and 32) and per-element per-frame sources, with the existing estimator unchanged;
- **measurements:** frame-equivalent retained bytes (behind views and broadcasts), and peak temporaries;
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
`models.statistics` stays numerical). Ingestion assigns measurement
identities; producers activate them as statistical dependencies (§7). Every
empirical estimate records its provenance (S1.9): variation basis,
observations, stage, assumptions and possible overlap with sources.

**SM2. Alternatives rules.** §5.2, in the arithmetic path of `BaseData`.

**SM3. Producer transitions.** §5.4, including the `source` role with a
registry binding.

**SM4. Combination and selection.** §5.3: alternatives are kept to the
selection boundary (S1.10); `CombineUncertaintiesMax` selects only there, for
compatible targets.

### Shared scalar sources

**SR1. Ingested sources.** S2.3, S2.10:
- automatic identity from the F1b fingerprints for verified scalar reads, explicit bindings as overrides;
- roles at external ingestion only; a bound scalar's response `+σ`, its σ no longer in the estimates (P3);
- `source_per_element` with the preflight of `uncertainty.source_per_element_limit` (default 16);
- source-role scalars with neither automatic nor explicit identity raise before mutation.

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

**SR5a. Processing-data operands.** D11: a processing-data alternative to
the `IoSource` scalar operands of `Divide`, `Multiply` and the self-absorption
corrections, through the existing required-input validation and dependency
contract.

**SR5b. Derived scalars.** S2.11, §6.4, Q3, Q4:
- the absorption-thickness step (D11);
- tests showing that transmission, flux and absorption thickness computed with `BaseData` arithmetic share their sources exactly, including a container transmission `T_c`;
- the attenuation coefficient as a source where Q4 says so, otherwise recorded as held fixed.

**SR6. Repetition covariance.** S2.12, Q3:
- a joint reduction of several scalar quantities over a repetition axis: a new step, with units, a missing-data policy (common selection only) and covariance validation;
- it produces their means and the factorised sources with their metadata, and carries responses to sources constant over the repetitions without counting them again.

**SR7a. Fits.** S2.13, Q5:
- **the sensitivity:** the estimator sensitivity `S = −(∂F/∂p)⁻¹ ∂F/∂u` at convergence, for both fit models:
  - `models.scaling.fit_scale_factor_1d` (the `normal` model, used by SAXSess with `huber`), with its actual loss and the parameter-dependent weights `√(σ_ref² + (s σ_work)²)`, and inputs on both curves;
  - `fit_lognormal_scale_factor_1d` (used by every I22 pipeline, which ignores `robust_loss`), with its data-dependent weights. Refitting gives a variance of 0.0108540 on Codex's probe, against 0.0107641 from the current formula.

  `S` is computed analytically or by refitting, and validated against the other method. The frozen-Jacobian form is not sufficient: on a scale fit with nonzero residuals and a source on the working curve, it gives −0.06881 against −0.06904 from refitting;
- **the threshold check:** over the inherited source directions and the statistical input directions that contribute to the covariance; analytic where possible, for example by confirming that no weighted residual lies within the perturbation range of a `huber` threshold. Numerical checks compare one-sided differences with relative and scale-aware absolute tolerances, and require stable agreement over successive step halvings, above the solver's noise. SR7a fixes and documents the steps, tolerances and stopping limits, with regression tests under changes of units and parameter scale. When no stable sensitivity can be established, the fit raises. At a `huber` threshold, the left and right derivatives differ (1/3 and 0 in Codex's three-point example for a single observation, while a common shift is smooth), and a central difference reports their mean;
- **the result:** `ScaleFitResult` returns the parameter order, the absolute covariance `S diag(v_stat) Sᵀ`, `S` for the declared sources, and the reduced χ². Today it keeps only marginal σ and always scales by the reduced χ²;
- **the step:** `FindScaleFactor1D` exports the fit sources and the inherited responses, supports `fit_covariance: residual_scaled`, and raises on rank-deficient fits;
- **the statistical σ:** `_combined_sigma` uses the selected statistical estimate instead of combining every key.

The size is provisional, pending the analytic-versus-refit choice.

**SR7b. External standards.** S2.4, S2.14:
- the calibration factor with its reference-scale sources, inherited sources and fit sources;
- SRM 3600 as two 1σ sources: the shared certified curve (2.31 %) and the physical coupon (1.14 %), never the 6.25 % expanded uncertainty;
- estimated references with an explicit 1σ, marked `estimated`, shared only by reuse of the exact reference curve;
- an unmodelled Q-dependent term recorded as a limitation, not folded in;
- importing a calibration result from an earlier run through the OF2 codec, keeping its `uid`s.

**SR8a. Flat plate.** S2.20, Q7: `FlatPlateSelfAbsorptionCorrection`:
- a signed derivative with respect to the transmission, instead of today's `|derivative| · σ`;
- the transmission read as a processing-data operand when derived (SR5a).

**SR8b. Capillary.** S2.20, Q7: `CapillarySelfAbsorptionCorrection` and
`CapillarySampleContainerCorrection`:
- `_sample_mu()` keeps responses instead of reducing to `_ResolvedSampleMu(value, uncertainties)`;
- the container step's existing compound μ derivative is adapted, not duplicated.

**SR8c. Detector efficiency and attenuator plate.** S2.20:
`DetectorEfficiencyCorrection` and `AttenuatorPlateCorrection`:
- signed derivatives with respect to the material attenuation, sensor or plate thickness and other supported factor inputs, with their shared loading logic;
- both `apply_as` directions of the attenuator;
- source-bearing angle or geometry inputs raise before mutation (S2.21), because geometry sources are later work.

**SR9. Steps that are not source-aware.** S2.21, D9: the boundary check and
its error message. It fires only when responses actually reach the step.

**SR10. Promotion of statistical reductions.** S2.11a:
- an explicit producer option that transfers a selected statistical contribution of a reduced quantity to new sources, once;
- ambiguous alternatives raise;
- provenance for reruns;
- the ROI-and-complement interface for the later MOUSE detector integration, unit-tested on synthetic data.

### Outputs and flags

**OF1. Flags.** §7: structured flag events with their original raising step,
module, operation, target and reason, kept and deduplicated through
propagation; standalone operations record no step ID. The codes:
- `broadcast_statistics`, detected in `BaseData` broadcasting;
- `reused_statistics`, from intersecting active statistical dependencies, with declared linear-map adapters exempt for their own branches;
- `interpolated_statistics`, from linear maps with fan-out above 1;
- `fit_input_reuse`, from the active dependencies recorded for the fit inputs, so that copies made before the fit are caught;
- `promoted_input_reuse` (SR10);
- `legacy_fold`;
- union propagation of events, and `on_flag`, whose error names the raising step.

**OF2. Codec.** The full Stage 1 state in a codec and a reconstruction API,
with HDF-specific encoding in `io`. Responses are materialised and written one
source (or chunk) at a time.

**OF3. Sinks.** S3.1–S3.3, S3.4a, S3.5 in the HDF processing sink, the
Tiled sink and `BufferSink`:
- named alternatives and responses;
- the default HDF5 `uncertainty_summary/sigma_stat` and `sigma_total`, marked as derived views with `note` attributes, and never re-imported as estimates;
- a total marked unavailable when sources and statistics may overlap;
- the source table, flag events and estimator provenance.

**OF4. Text export and plots.** S3.4:
- the default four-column text output (`Q`, `I`, `sigma_stat`, `sigma_total`) with the mandatory sidecar;
- the explicit three-column legacy mode and genuine single-field formats;
- plot uncertainty selection in the visualisation modules feeding `PlotlyJSONSink` (S3.7: not a lossless output).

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
- **frame normalisation:** keep the per-frame flux normalisation (Q12). Under the repetition route, attach the flux factor loadings to the per-frame flux as a common fractional perturbation, and document that assumption;
- **self-absorption:** account for the transmission used again in the self-absorption correction.

**EX2a. SAXSess.** The water-reference calibration fit (`normal` model,
`huber` loss) with fit and inherited sources. The legacy SAXSQuant water
profile is an `estimated` reference: it needs a 1σ value from the maintainer,
as for I22. EX2a also resolves the pipeline's current selection of an STD
estimate, which conflicts with the new spread semantics.

**EX2b. I22 SAXS.** The `lognormal` glassy-carbon calibration fit with fit and
inherited sources, and the older non-SRM reference curve as one `estimated`
scale source. Its 1σ value is chosen and recorded by the maintainer from the
5–10 % judgement (Q6).

**EX3. Operando.** Review the flags in the operando pipelines and document
what they mean for time averages and frame differences.

### Validation, documentation, activation

**V1. Workflow validation.** T1-20 and T1-21 on the converted example
pipelines, with the Monte Carlo harness of P4. It includes the migration report
against the P2 baseline per instrument (re-derived quantities, unrounded
inputs). The Monte Carlo samples the declared generative model, drawing each
noise contribution once: per-frame flux under the declared flux error model,
the elementary beam measurements, the intensities and the constant sources.
It then reruns the whole pipeline, including the derivation of `T` and `d`. It
checks the propagation, not the choice of model, which the pipeline
documentation states.

**V2. Resources.** T1-22 on the converted pipelines against the matching
flag-off runs:
- 2, 8, 16, 32 and 100 per-element sources, and fixed-basis scalar sources;
- wall time, allocation count and bytes, retained and peak memory (in frame equivalents);
- repeated runs; the machine and method are published.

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
- **Fit sensitivities.** SAXSess fits with the `huber` loss and
  parameter-dependent weights; I22 fits with the `lognormal` model and
  data-dependent weights. `S` must be validated against refitting, and fits
  raise where no stable sensitivity can be established (SR7a, T1-07). Bounded parameters are not
  supported in the first delivery.
- **Model assumptions in the examples.** The common fractional flux model of
  the MOUSE paired route is an assumption, not a result (Q12).
- **Conservative reuse flags** fire on disjoint pixel selections of one
  measurement (§7); users need the documentation to read them.
- **Reference σ values.** The estimated reference scales of SAXSess (water)
  and I22 (older glassy carbon) need maintainer-chosen 1σ values before EX2a
  and EX2b. No example pipeline uses SRM 3600 yet, so its sources are tested
  synthetically (T1-08).
- **Automatic identity** rests on `IoSource` fingerprints; HDF5 link aliases
  are not merged automatically (S2.3), so the documentation must make the
  explicit-binding remedy visible.
- **Estimator changes.** Converting a pipeline must not silently change its
  nominal estimator (Q12); migration differences are reported, not hidden.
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
- **(2026-11-07): review round 5** (Codex, on 2.1-draft and revision 6):
  another focused round needed. Codex confirmed the `T_c` reconstruction and
  the graph. Claude verified the new findings:
  - **The fit formula.** Codex was right that it is incomplete: with nonzero
    residuals and a source on the working curve, the frozen-Jacobian form
    gives −0.06881 where refitting gives −0.06904. Implicit differentiation
    including the design term reproduces the refit.
  - **Robust losses.** SAXSess fits with the default `huber` loss, so the
    first delivery cannot restrict itself to plain least squares. (Revision 7
    said every example fit uses `huber`; round 6 corrected this: I22 uses the
    `lognormal` model.)
  - **Remaining points accepted:** Q12 changes the estimator; the
    S2.12 qualifications; the origin-tag semantics; the D9 preflight; per-key
    bindings and replacement measurements; the per-element memory class;
    SR7b needs the codec.
- **(2026-11-07): revision 7** (Claude), for specification 2.2-draft:
  - **Specification:**
    - S2.13 defines the fit by its stationarity condition and sensitivity `S`;
    - S2.12 qualified;
    - S2.3–S2.5 gain per-key bindings, reruns with replacement measurements,
      and physical-metadata conflicts;
    - §7 separates measurement identity, active dependencies and provenance;
    - Q12 reversed: the per-frame flux estimator is kept;
    - T1-06, T1-07, T1-10, T1-16, T1-20 and T1-22 revised.
  - **Plan:**
    - SR5 split into SR5a and SR5b; SR7a sized L, provisional; SR7b depends on
      OF2;
    - interface-shaping answers moved onto F2, F5 and F6, and Q12 onto P2 and
      P4;
    - D9 and D11 revised.
- **(2026-11-08): review round 6** (Codex, on 2.2-draft and revision 7):
  another focused round needed, on four narrow points. Claude verified each:
  - **The `huber` threshold.** Codex's three-point example reproduces: the
    left derivative is 1/3, the right is 0, and the central difference stays
    at 1/6 for steps from 1e−2 to 1e−6.
  - **I22.** Every I22 pipeline uses `fit_model: lognormal`, which ignores
    `robust_loss`.
  - **The SEM.** MOUSE's frame averaging requests no scatter estimator; the
    exported SEM is `IndexedAverager`'s within-bin scatter. Round 7 qualified
    this: the SEM describes residual pixel variation conditional on the
    normalisation, and the model treats it as independent of the flux
    sources.
  - **Disjoint selections.** They share one measurement tag.
- **(2026-11-08): revision 8** (Claude), for specification 2.3-draft:
  - **Specification:**
    - S2.13 gains differentiability conditions and one-sided checks that
      raise at thresholds, and requires the `lognormal` model;
    - §6.4 states the common fractional flux model as an assumption and
      corrects the SEM description;
    - §7 defines the reuse flags as conservative possible-reuse diagnostics,
      records frame selections, and bounds the linear-map exemption;
    - T1-07, T1-16 and T1-21 revised; Q5, Q11 and Q12 updated.
  - **Plan:**
    - SR7a covers both fit models;
    - T1-07 (c) moves to SR7a, and the flag becomes (d) at OF1;
    - EX1 and V1 rewritten for the flux model and the generative Monte Carlo.
- **(2026-11-08): review round 7** (Codex, on 2.3-draft and revision 8):
  ready for the maintainer's approval after small edits. The edits:
  - the threshold check also covers the statistical input directions;
  - the `huber` loss is differentiable, while the estimator may not be;
  - the tolerance behaviour is fixed in the specification, while the numbers
    are left to SR7a;
  - the frame-selection contract (frame axis, basic indexing, original
    coordinates, propagation, loss of precision), with `C` described as
    possibly omitting flagged correlations;
  - the conditional wording for the MOUSE SEM;
  - `fit_model: normal`, not `linear`.
- **(2026-11-08): revision 9** (Claude), for specification 2.4-draft: those
  edits, with T1-07 and T1-16 extended accordingly.
- **(2026-11-09): decisions.** The maintainer decided Q1–Q12 (specification
  2.5-draft, Appendix B, decisions 4–15). The decisions add the following to
  Stage 1:
  - automatic `IoSource` identity with fingerprints (Q9);
  - explicit promotion of statistical reductions (Q2);
  - estimator provenance and alternatives kept to the selection boundary
    (Q3);
  - SRM 3600 and estimated reference sources (Q6);
  - two more specialised corrections (Q7);
  - default HDF5 summaries and four-column text output (Q8);
  - a configurable per-element limit with a wider benchmark (Q10);
  - structured, origin-attributed flag events (Q11);
  - the per-frame flux estimator with a provisional common fractional
    model (Q12).
- **(2026-11-09): revision 10** (Claude), for specification 2.5-draft:
  - **New tasks:** F1 split into F1a and F1b; SR8c and SR10 added.
  - **Extended tasks:** SM1, SM4, SR1, SR7b, OF1, OF3, OF4, EX2a, EX2b and V2;
    OF3 is now M–L.
  - **Decision D12** added.
  - **Owners** for T1-04b, T1-10a, T1-10c, T1-15b, T1-15c and T1-16b; T1-10b
    is not an activation gate.
  - **Dependencies** on answered questions removed.
  - **Open input:** the estimated reference σ for SAXSess and I22, and the
    sizes of the larger export tasks once their briefs are written.
