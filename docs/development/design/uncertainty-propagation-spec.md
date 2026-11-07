# MoDaCor uncertainty propagation: normative specification, Stages 0 and 1

| | |
| --- | --- |
| **Version** | 2.0-draft, 2026-11-07 |
| **Status** | Stage 0 (§4) is normative and implemented (v1.15.0, R17). Stage 1 (§§5–10) was **redefined on 2026-11-07** and is a draft for review: not normative until the maintainer approves it, after the open questions in Appendix A are answered. |
| **Basis** | RFC v8, agreed 2026-11-01, in particular its Stage 2A (shared scalar sources, §7.1), anchor-factored responses (§7.4) and the advice to export multiplicative sources as nuisance parameters (§5, Peelle's puzzle); and the scope decision of 2026-11-07 (Appendix B). |
| **Change control** | Changes to Stage 0/1 behaviour are made in this document. The RFC remains the evidence and rationale record and is not revised further. Decisions are listed in Appendix B; the superseded Stage 1 design is described in Appendix C. |

The key words **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT** and **MAY** are used as in RFC 2119/8174.

All uncertainties are absolute one-standard-deviation (1σ) values in the units of their signal, broadcastable to the signal shape, unless explicitly marked as a descriptive spread. Source responses (§6) are signed.

---

## 1. Scope

**Stage 1 delivers:**

1. **Semantic fixes.** Descriptive spreads are separated from standard
   uncertainties; component combination and the selection of the exported
   estimate are explicit (§5).
2. **Declared shared scalar sources.** Thickness, transmission, flux, exposure
   time and calibration against external primary or secondary standards keep
   their identity and signed sensitivity through supported corrections and
   reductions (§6). This includes scalars derived from shared elementary
   measurements: a transmission and a flux that use the same direct-beam
   measurement, a thickness derived from absorption (§6.4).
3. **Separate export.** Statistical uncertainty and the response to each
   shared source are exported separately, with enough information for
   downstream nuisance-parameter or covariance treatment (§8).
4. **Explicit limits.** Correlations that Stage 1 does not handle are flagged,
   never silently ignored (§7).
5. **Validation** against representative measurement workflows (§11.2).

For a set of independent shared sources, the first-order covariance of an
output is

  C = diag(v_stat) + G Gᵀ,

where `v_stat` holds the statistical variances and each column of `G` is the
signed response to one source. No dense covariance matrix is stored.

**Out of scope for Stage 1**, each a later capability (§12): statistical
lineages (one measured array, such as a background or an empty cell, reused in
several branches); statistical correlation created by interpolation or
resampling; reuse of fit inputs; per-pixel geometry calibration sources
(distance, wavelength, pixel pitch); Q resolution (R19); and the generic
bounds framework of the superseded Stage 1 design (Appendix C).

## 2. Principles

| ID | Principle |
| --- | --- |
| **P0** | **No backward compatibility.** Uncertainty handling may change between releases without compatibility layers, deprecation adapters, legacy views or bit-identical outputs. Release notes state each change. Earlier results are reproduced by running the earlier release. |
| **P1** | **No silent loss.** No operation silently discards a nonzero uncertainty contribution or a source response. |
| **P2** | **Identity per realisation.** A source identity names a realisation of an uncertain quantity (this thickness measurement, this direct-beam measurement, this certified reference value). It never names a storage path, key name, shape or broadcast pattern. |
| **P3** | **Non-overlap.** Each elementary contribution is held in exactly one representation: a statistical estimate (elementwise independent noise) or a source response. Turning a contribution into a source removes it from the estimates. |
| **P4** | **First order, declared model.** Propagation is first order. It is exact for linear operations, and correct for the stochastic model that the declarations describe. Correlations outside that model are flagged (§7). |
| **P5** | **Keep information until export.** Source responses are not collapsed into a single σ before export; the downstream analysis decides how to combine them. |

## 3. Terminology

| Term | Definition |
| --- | --- |
| **Estimate** | A named σ array stored on a `BaseData` that describes statistical, elementwise independent noise. |
| **Estimator target** | The pair `(measurand, statistic)` an estimate describes. `measurand` is a free-text quantity name (e.g. `intensity`, `Q`); `statistic ∈ {standard_uncertainty, descriptive_spread}`. |
| **Alternative estimates** | Two or more estimates on one `BaseData` with the same target and `statistic = standard_uncertainty`, produced by competing statistical models (e.g. `Poisson`, `SEM`). They are compared or selected, never added in quadrature. |
| **Independent component** | A statistical contribution known to be uncorrelated with everything else in the estimate it joins. It is folded in quadrature exactly once. |
| **Descriptive spread** | A dispersion of values (e.g. the STD of Q values in a bin, or the STD of intensities). It is not a standard uncertainty and is never an alternative. |
| **Source** | One elementary uncertain quantity with a stable identity (§6.1), shared by every element and branch it affects: a thickness measurement, a direct-beam measurement, a certified reference value, a fitted parameter combination. |
| **Response** | The signed first-order change of a value caused by a one-σ change of a source: `g_s = (∂y/∂p_s) σ_s`, in the units of `y`. Responses to the same source add linearly. |
| **Derived scalar** | A scalar computed from sources (a transmission from two beam measurements, a thickness from a transmission and an attenuation coefficient). It carries a response to each source it depends on. |
| **Anchor** | An immutable array shared by several responses. A response is stored as `Σ_j c_j · A_j`, with few anchors and scalar coefficients, so that memory grows with the number of anchors, not the number of sources (§6.2). |
| **Flag** | A label for a correlation that Stage 1 does not handle (§7). |

---

## 4. Stage 0 (correctness hotfix)

Stage 0 keeps the representation `BaseData.uncertainties: dict[str, ndarray]` and the independent-operand propagation formulas. It ships on its own, before Stage 1.

### 4.1 Invariants

| ID | Requirement |
| --- | --- |
| I0.1 | Every uncertainty array MUST be absolute, nonnegative, in signal units, and broadcastable to the signal shape. NaN handling follows the existing arithmetic policy. |
| I0.2 | The reserved key `propagate_to_all` MUST be either the sole key or absent. |
| I0.3 | No operation MAY silently discard a nonzero uncertainty (P1). |
| I0.4 | An empty mapping means *no quantified contribution supplied*, not *exact*. Stage 0 arithmetic treats absent terms as zero, and the documentation MUST say so. |
| I0.5 | In-place and out-of-place forms of an operation MUST produce identical values, units, keys and errors. |
| I0.6 | Invalid input MUST raise before any mutation of signal, units or uncertainty arrays. |
| I0.7 | A `BaseData` owns its uncertainty arrays after construction. No operation MAY mutate an array it does not exclusively own. |
| I0.8 | Self-aliased operands (`a op= a`, or operands that share memory) MUST give the result of the same operation on snapshots. This is computational alias-safety only; Stage 0 does not model the physical correlation in `a − a`. |
| I0.9 | Unary operations (`log`, `exp`, trigonometric functions, and so on) MUST NOT mutate their input, including its units. A required unit conversion MUST be applied as an **inline factor**. One shared helper MUST return the converted signal *and* every converted uncertainty array together, and every unary operation MUST obtain its inputs through it, so that no operation scales the signal but forgets the uncertainties. No copy of the input is made. |

### 4.2 Reserved key `propagate_to_all`

| ID | Requirement |
| --- | --- |
| R0.1 | A mapping containing `propagate_to_all` together with any other key is **mixed**. A mixed mapping MUST raise `ValueError` before any mutation. |
| R0.2 | Validation MUST run at construction, at every binary, in-place and unary operation, in `indexed`, `copy` and `to_units`, in `combine_uncertainty_keys`, and in every uncertainty-producing module. Constructor-only validation is insufficient, because the mapping is mutable. |
| R0.3 | `combine_uncertainty_keys` MUST reject `propagate_to_all` as a source key and MUST NOT create a mixed mapping. |
| R0.4 | **Producer transition (Stage 0 only).** A producer adding one or more named estimates `X₁…Xₙ` in one call to a `BaseData` whose only key is `propagate_to_all` MUST fold the **same original** global term into **each** new estimate in quadrature: `σ_Xᵢ ← hypot(σ_Xᵢ,new, σ_global)`. This is the same as the binary rule G∘N (§4.3), where the global term contributes to every named key. All folded estimates MUST be computed first and then installed by replacing the mapping with `{X₁: σ_X₁, …, Xₙ: σ_Xₙ}` in one assignment, with `propagate_to_all` removed; no intermediate or mixed mapping is ever visible. One INFO log per call lists the folded keys as a *legacy fold*. A later producer call that adds a key to an already-named mapping performs no fold, because the global term no longer exists separately. That key therefore lacks the global contribution; this is a documented Stage 0 limitation, resolved in Stage 1 (§5.4). |
| R0.5 | A global-only mapping MAY remain on the working signal until a named estimate is introduced. |

### 4.3 Binary key resolution

Each operand's mapping falls into one category:

| Category | Mapping |
| --- | --- |
| **E** | empty |
| **N** | one or more keys, none of them `propagate_to_all` |
| **G** | exactly `{propagate_to_all}` |
| **M** | mixed; invalid |

| Left | Right | Result keys and behaviour |
| --- | --- | --- |
| E | E | E |
| N | E (either order) | N, propagated from the N operand |
| G | E (either order) | **G**, propagated from the G operand (fixes the audited loss F1) |
| G | N (either order) | the N keys; the G term contributes to each key |
| G | G | G |
| N | N, identical key sets | pairwise |
| N | N, key sets differ | union; a missing term contributes zero; log at DEBUG |
| M | any (either order) | `ValueError` before mutation |

Formulas are first-order and assume independent operands: `σ² = (f_A σ_A)² + (f_B σ_B)²`, with unit conversion factors applied.

### 4.4 Implementation requirements

| ID | Requirement |
| --- | --- |
| S0.1 | One key planner implements §4.3 and is used by the generic binary path and by every in-place fast path. |
| S0.2 | Constructors and `dict_signal_converter` MUST copy array inputs. `copy()` MUST deep-copy uncertainty arrays. `to_units` MUST rebind arrays rather than scale them in place, unless ownership is guaranteed. |
| S0.3 | In-place operations MUST complete shape, unit, key-plan and broadcast checks before the first write (I0.6). |
| S0.4 | If `other` shares memory with `target` (`np.shares_memory` on the signal or any uncertainty array), the operation MUST snapshot `other` first or use the out-of-place path (I0.8). |
| S0.5 | `__imul__` MUST be implemented in place, with the same guarantees as `__iadd__`, `__isub__` and `__itruediv__` (S0.2–S0.4, I0.5–I0.8). It SHOULD follow the existing in-place division path. |
| S0.6 | A Python real or Pint quantity operand MUST be coerced to a 0-d exact operand with **no** uncertainty keys. Full-size zero-uncertainty arrays MUST NOT be allocated, and terms with absent σ MUST be skipped. |
| S0.7 | A binary operation SHOULD allocate at most (number of output keys + 1) frame-sized arrays of transient memory. |

### 4.5 Stage 0 tests

The tests are listed in §11.1.

---


## 5. Stage 1: semantics

### 5.1 What the estimates mean

Under Stage 1 the `uncertainties` mapping of a `BaseData` holds statistical
estimates only: alternatives with declared targets, or independent components
awaiting combination. Shared contributions are sources (§6) and MUST NOT also
appear in the mapping (P3).

| ID | Requirement |
| --- | --- |
| S1.1 | Every `BaseData` has `uncertainty_semantics ∈ {alternatives, components}`. Objects not created by a declaring producer (correction factors, geometry, arbitrary arrays) default to `components`. |
| S1.2 | Every producer of an estimate under `alternatives` MUST declare its target: `PoissonUncertainties` `(signal measurand, standard_uncertainty)`; the scatter estimators of `ReduceDimensionality` and `IndexedAverager` `(intensity, standard_uncertainty)` for the uncertainty of a mean or sum. |
| S1.3 | A scatter STD of intensities or of coordinates is a descriptive spread. It is stored in a separate `spreads` mapping with its target, and MUST NOT be selectable, combined with estimates, or exported as an uncertainty. |
| S1.4 | The target, semantics and spreads survive `copy`, `indexed`, unit conversion, unary operations and serialisation. |

### 5.2 Binary operations on estimates

| Left | Right | Rule |
| --- | --- | --- |
| alternatives | alternatives, identical key sets | pairwise |
| alternatives | a single estimate (either order) | that estimate fills every alternative; `filled_from` is recorded |
| alternatives | two or more estimates, sets differ | `ValueError` before mutation, unless the step configures an explicit `fill` mapping |
| alternatives | components (either order) | the components are combined in quadrature and folded **once** into each alternative; their component identities are recorded per estimate, and folding a component twice raises `ValueError` |
| components | components | Stage 0 rules (§4.3) |

Statistical propagation keeps the Stage 0 formulas: first order, operands
independent.

### 5.3 Combination and selection

| ID | Requirement |
| --- | --- |
| S1.5 | `CombineUncertainties` builds one alternative from declared independent components, with a configured target, and records their identities. Applied to alternatives it raises. |
| S1.6 | `CombineUncertaintiesMax` builds a conservative alternative from alternatives with compatible targets. Applied to components, or to mismatched targets, it raises. |
| S1.7 | Neither module combines `propagate_to_all` or creates a mixed mapping. |
| S1.8 | The estimate exported as the statistical uncertainty (§8) is selected explicitly per measurand (`uncertainty.export_estimate`, §9), or implicitly when exactly one eligible estimate exists. Otherwise export raises. |

### 5.4 Producer transitions from `propagate_to_all`

A producer that introduces a named estimate into a `BaseData` whose only key
is `propagate_to_all` resolves the wildcard's declared role
(`propagate_to_all_role`, §9) before any mutation:

| Role | Action |
| --- | --- |
| `independent_component` | Fold once into each new estimate with a new component identity, and remove the wildcard. |
| `alternative` | Keep it as a separately named alternative with a target. |
| `source` | Turn it into a declared source (§6.3) and remove it from the estimates. |
| undeclared | The Stage 0 legacy fold (R0.4), with the flag `legacy_fold` (§7). |

No transition may expose a mixed mapping.

## 6. Stage 1: shared scalar sources

### 6.1 Sources

| ID | Requirement |
| --- | --- |
| S2.1 | A source has an identity `(uid, label, created_by)`, with `uid` a UUID4 string, plus metadata: `kind ∈ {thickness, transmission, flux, exposure_time, calibration, attenuation_coefficient, beam_measurement, fit_parameter, other}`, the value and σ of the quantity with units, its `origin ∈ {declared, derived, repetition_covariance, fit}`, and an optional `external_reference`. |
| S2.2 | Identities are issued per realisation (P2): per measurement, per fit, per certified value. They are never derived from a path. |
| S2.3 | `external_reference` names a realisation outside the run, such as the certificate of a calibration standard. Two runs that declare the same external reference refer to the same source, so that downstream analysis can combine samples calibrated with one standard. |
| S2.4 | Each run keeps a source table of every source issued or referenced. It is exported (§8). |

### 6.2 Responses on `BaseData`

| ID | Requirement |
| --- | --- |
| S2.5 | A `BaseData` carries `responses: dict[source uid → response]`. A response is signed, in the units of the signal and broadcastable to it. An absent source has response zero. |
| S2.6 | A response is stored as a linear combination of anchors, `g = Σ_j c_j A_j`: immutable arrays shared between responses and objects, with scalar (or small) coefficients. A scalar `BaseData` has scalar responses. Materialising a response into its own array is allowed but MUST NOT be required by any rule in §6.5. |
| S2.7 | Responses survive `copy`, `indexed`, unit conversion, unary operations and serialisation, and follow the alias-safety and compute-then-install rules of Stage 0 (I0.7, I0.8, S0.3–S0.5). |

### 6.3 How sources enter

| ID | Route | Requirement |
| --- | --- | --- |
| S2.8 | **Declared** | A step's uncertainty source for a size-1 operand (`<operand>_uncertainties_sources`) becomes a source by default, with the declared `kind`; `<operand>_uncertainties_roles` (§9) can declare it `statistical` instead. An array-valued operand's uncertainties are statistical by default. The scalar's response is `+σ`. |
| S2.9 | **Derived** | Arithmetic between scalars that carry responses produces a derived scalar with the exact first-order responses of §6.5. Transmission, flux and thickness computed in the pipeline from their elementary measurements therefore share those measurements automatically (§6.4). |
| S2.10 | **Repetition covariance** | A joint reduction over a declared repetition axis of several scalar quantities measured in the same repetitions (for example transmission, flux and thickness per repetition) produces their means. Its sources are the factorised covariance of the means: the eigenvectors of the sample covariance divided by the number of repetitions, giving at most `min(m, n − 1)` sources for `m` quantities and `n` repetitions. The quantities' own SEMs are not kept as estimates (P3). |
| S2.11 | **Fit** | A fit that reports a parameter covariance (`FindScaleFactor1D`) exports its parameters as sources: one per column of a factor of that covariance (Cholesky or eigen), with `origin = fit`. |
| S2.12 | **External standard** | A calibration factor against a primary or secondary standard carries the certified uncertainty of the standard as a source with an `external_reference`, plus the sources and statistics of the standard's own measurement. |

### 6.4 Shared measurements

Normalisation quantities are often derived from the same measurements:

- a transmission `T = F_s / F_0` and a flux `F = F_0` share the direct-beam
  measurement `F_0`. In the product `F · T = F_s` its contribution cancels
  exactly;
- a thickness derived from absorption, `d = −ln(T) / μ`, shares every source
  of `T`. In `I / (T · d) = I μ / (−T ln T)` the relative response to the
  transmission sources is `−(1 + 1/ln T)` times their relative response in
  `T`. It vanishes at `T = 1/e`, the usual optimum transmission, and it is
  0.66 at `T = 0.548`, where independent treatment would give 1.94;
- a correction that uses a source again, such as a self-absorption
  correction computed from the same transmission, adds its response to the
  same source with its sign.

Stage 1 handles these cases through the same mechanism, as long as the shared
measurement is one source:

- **computed in the pipeline** from its elementary measurements (S2.9). This
  is exact to first order and needs the elementary measurements and their σ
  as inputs;
- **from paired repetitions** (S2.10), when the quantities are averaged over
  the same repetitions. This captures any shared fluctuation without a
  physical model, but estimates the covariance from few repetitions;
- otherwise each quantity is an independent source, and the shared part is
  counted more than once. Stage 1 cannot detect this case; the pipeline
  documentation states which route it uses.

In the MOUSE example data (batch 2, configuration 123), transmission, flux and
absorption-derived thickness are perfectly correlated over the five
repetitions. The combined normalisation `1/(F · T · d)` then has a relative
uncertainty of 0.363 % from the paired repetitions, against 0.416 % when the
three SEMs are treated as independent.

### 6.5 Propagation rules

`f_A`, `f_B` and `f'` are partial derivatives; `w_i` are fixed coefficients.

| ID | Operation | Responses |
| --- | --- | --- |
| S2.13 | Binary `R = f(A, B)`, including broadcasting | `g_R,s = f_A g_A,s + f_B g_B,s` for every source in either operand. The same source on both sides adds with its sign. |
| S2.14 | Unary `y = f(x)` | `g ← f'(x) g`, signed. |
| S2.15 | Unit conversion | scaled with the signal. |
| S2.16 | Weighted mean, sum or integral with fixed coefficients | `g ← Σ w_i g_i / Σ w_i` (without the denominator for sums and integrals). Linear and signed. |
| S2.17 | Indexing, concatenation and fixed linear maps, including interpolation | the same map is applied to each response (a missing source contributes zero). This is exact for responses; only the statistical part of a many-to-many map is flagged (§7). |
| S2.18 | A correction that uses a source quantity again (a self-absorption correction from the transmission, a correction from the attenuation coefficient) | the step MUST provide the derivative of its factor with respect to that quantity and add the chain-rule response to the quantity's sources. Steps that do so are listed as source-aware (§10). |
| S2.19 | A step that is not source-aware and receives responses | see Appendix A, Q1. It MUST NOT drop them silently (P1). |

Statistical estimates follow §5 and Stage 0 in every row.

## 7. Correlations Stage 1 does not handle

Every `BaseData` carries a set of flags, propagated as a union through every
operation and written to every output. Flags are informational; the pipeline
setting `uncertainty.on_flag: warn | error` decides whether a new flag raises.

| Flag | Raised when | Meaning |
| --- | --- | --- |
| `broadcast_statistics` | an operand with statistical estimates is broadcast against a larger output (one background frame against a frame stack, a 1D curve against a 2D image) | its noise is shared across the broadcast axis; reductions or differences across that axis treat it as independent (statistical lineages, §12) |
| `interpolated_statistics` | a linear map with fan-out above 1 (interpolation, smoothing, overlapping bins) acts on statistical estimates | later reductions underestimate the statistical uncertainty by up to √(fan-out) |
| `fit_input_reuse` | a fit's sources are applied to data that entered the fit (identified by a fit-input mark the fit puts on its inputs) | the fit's parameter uncertainty is correlated with that data's statistics |
| `legacy_fold` | the undeclared producer transition of §5.4 | a global term was folded as an independent component |
| `unattributed_shared` | Appendix A, Q1 | responses were folded by a step that is not source-aware |

## 8. Export

| ID | Requirement |
| --- | --- |
| S3.1 | **Statistical uncertainty.** The selected estimate (S1.8) is written as the statistical uncertainty, with its name and target. |
| S3.2 | **Responses.** Sinks that can store auxiliary fields write each source's response as a signed array, plus the source table (S2.4): uid, label, kind, value, σ, units, origin, external reference, and the relative σ for multiplicative quantities. |
| S3.3 | **Total, optional.** A combined `sqrt(σ_stat² + Σ_s g_s²)` MAY be written as a separately named convenience field. It never replaces the statistical field. |
| S3.4 | **Single-field formats** (three-column ASCII, a future NXcanSAS `Idev`) write the statistical uncertainty by default (`uncertainty.single_field_policy: statistical`); `total` is the alternative. The source table and flags go into the format's metadata, or a consistently named side file. |
| S3.5 | **Flags and provenance.** Outputs carry the flags (§7), the source table, the `uncertainty.*` configuration and the MoDaCor version and commit. |
| S3.6 | **Documentation.** The output documentation shows how to rebuild `C = diag(σ_stat²) + G Gᵀ` and how to treat multiplicative sources as nuisance parameters (a relative scale with its σ) in fits. |

## 9. Configuration

Pipeline level:

```yaml
uncertainty:
  stage1: false                        # feature flag until activation (§10)
  export_estimate:                     # S1.8: measurand -> estimate name
    intensity: Poisson
  single_field_policy: statistical     # | total
  on_flag: warn                        # | error
```

Step and data level:

| Key | Where | Meaning |
| --- | --- | --- |
| `<operand>_uncertainties_roles: {<key>: source \| statistical \| component}` | steps taking `<operand>_uncertainties_sources` | overrides the default role (S2.8) |
| `<operand>_source_kind`, `<operand>_external_reference` | the same steps | source metadata (S2.1, S2.3) |
| `propagate_to_all_role` | producers | §5.4 |
| `fill: {<missing estimate>: <source estimate>}` | binary steps | §5.2 |
| repetition axis and quantities | the joint reduction of S2.10 | §6.3 |

Names are proposals and follow MoDaCor's configuration conventions when they
are implemented.

## 10. Activation and release gates

| Package | Contents | Gate |
| --- | --- | --- |
| **S0** + **S0-DOC** | §4; documentation of the Stage 0 rules | done (v1.15.0) |
| **S1-SEM** | §5 | behind `uncertainty.stage1` |
| **S1-SRC** | §6: sources, responses with anchors, entry routes, propagation, source-aware corrections | behind the same flag |
| **S1-OUT** | §7 flags and §8 export | behind the same flag |
| **S1-VAL** | the workflow validations and Monte Carlo tests of §11.2 | required for activation |
| **S1-DOC** | public guide (§13) | required for activation |

Public activation requires all Stage 1 packages, verified end to end on the
example pipelines. Until then the flag is rejected by pipelines and available
to tests only. Every in-repo step that can receive responses is source-aware
at activation, or flags as Q1 decides.

---

## 11. Acceptance tests

### 11.1 Stage 0

| ID | Test | Expected |
| --- | --- | --- |
| T0-01 | §4.3 table: all rows × `+ − × ÷` × both operand orders × in-place and out-of-place | as tabulated; I0.5 holds |
| T0-02 | `a / t`, with `a` having no uncertainty and `t = {propagate_to_all: σ}` | result `{propagate_to_all: …}`, not `{}` (F1) |
| T0-03 | Mixed mapping, in-place and out-of-place, at construction and in `combine_uncertainty_keys` | `ValueError`; target unchanged (F2, F3) |
| T0-04 | `PoissonUncertainties` on `{propagate_to_all: 5}`, signal 100, then `/ 2` | `{Poisson: 5.59}`; INFO log; no transient mixed mapping |
| T0-04b | A producer adding two estimates (σ 10 and 20) in one call to `{propagate_to_all: 5}` | `{X₁: hypot(10, 5) = 11.18, X₂: hypot(20, 5) = 20.62}`; installed in one assignment; `propagate_to_all` absent; one INFO log; a subsequent producer adding `X₃` to the result performs no fold |
| T0-05 | `{Poisson: 10, SEM: 15} − {Poisson: 7}` | Poisson 12.21, SEM 15.0 (union rule; documented Stage 0 limitation) |
| T0-06 | Two objects built from one array; `p /= 3` | the other object unchanged (F5) |
| T0-07 | `a /= a` with `[4, 9] ± [2, 3]` | equals `a / a`: `[0.707, 0.471]` (F6) |
| T0-08 | Failing `-=` (uncertainty broadcast error) | signal unchanged (F7) |
| T0-09 | `frame * 2.0`, 2048² frame, 3 keys | peak transient allocation ≤ 4 × 32 MiB (F9) |
| T0-10 | `log`, `exp`, `sin` on a `BaseData` whose units need conversion (percent → dimensionless, degree → radian) | input object unchanged, including units; output signal *and* uncertainties equal those obtained by converting a copy first (I0.9) |
| T0-11 | `a − a` (alias-safe) | equals the snapshot computation; documented as not physical |
| T0-12 | `a *= b` for scalar, array and self-aliased (`a *= a`) operands | in place (same object identity, other references see the change); results equal `a * b`; failed operation leaves `a` unchanged (S0.5) |

### 11.2 Stage 1

Numbers are first-order expected values. Every Stage 1 test runs against real
`BaseData` objects and modules. Responses are checked with their sign.

**Sources and propagation:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-01 | 100 px, `I = 100 ± 10` (Poisson), divided by a thickness source `t = 2.00 ± 0.10`, then the mean | statistical 0.500; response to `t` −2.50; total 2.55 (Monte Carlo 2.57) |
| T1-02 | Flux `F = F_0` and transmission `T = F_s / F_0` derived in the pipeline; `I / (F · T)` | response to `F_0` exactly 0; response to `F_s` equals `−(I / F_s) σ_Fs` |
| T1-03 | Thickness from absorption `d = −ln(T) / μ`; `I / (T · d)` | relative response to the sources of `T` is `−(1 + 1/ln T)` times their relative response in `T`: 0 at `T = 1/e`, magnitude 0.661 at `T = 0.548`; response to `μ` is `+(σ_μ / μ) I` |
| T1-04 | Transmission normalisation followed by a flat-plate self-absorption correction from the same transmission source | one response to that source, equal to a numerical derivative of the whole chain (rtol 1e-6) |
| T1-05 | Sample and background branches with their own flux, time and transmission sources, subtracted in 2D, then azimuthally averaged | per-source responses equal the oracle; at most one materialised frame-sized array per branch anchor during the 2D steps |
| T1-06 | Repetition covariance: three quantities over five repetitions, perfectly correlated, and independent | one source, and three sources; on MOUSE batch 2 configuration 123, `1/(F · T · d)` has relative σ 0.363 % (paired) |
| T1-07 | `FindScaleFactor1D` with scale and background, applied to another sample | two fit sources reproducing the parameter covariance; applied to its own input data, the flag `fit_input_reuse` |
| T1-08 | Two samples calibrated with one external standard | the standard's source appears in both outputs with the same identity, and cancels in their ratio |
| T1-09 | Reductions, indexing, concatenation and interpolation of responses | equal to the same linear map applied to the oracle's responses (rtol 1e-12) |

**Semantics:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-10 | Scatter STD from `ReduceDimensionality` and `IndexedAverager` | stored in `spreads`, never selectable or exported as an uncertainty |
| T1-11 | `{Poisson: 10, SEM: 15} − {Poisson: 7}` under `alternatives` | SEM 16.55 with `filled_from`; two differing sets without `fill` raise |
| T1-12 | The same component folded twice into one estimate | `ValueError` |
| T1-13 | `CombineUncertainties` on alternatives; `CombineUncertaintiesMax` on components or mismatched targets | both raise |
| T1-14 | Producer transitions: the four roles of §5.4, including the wildcard already on the working signal | as tabulated; never a mixed mapping |

**Flags, export and validation:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-15 | One background frame subtracted from a frame stack; an interpolated background; a fit applied to its own input | `broadcast_statistics`, `interpolated_statistics`, `fit_input_reuse`; propagated by union; written to the output; `on_flag: error` raises |
| T1-16 | Export round trip through each sink | statistical field, responses, source table and flags identical after reading back; `C` rebuilt from them equals the oracle (rtol 1e-12) |
| T1-17 | Single-field export | statistical σ by default, `total` on request; source table and flags in the metadata or side file |
| T1-18 | A step that is not source-aware receiving responses | as decided in Appendix A, Q1; never a silent drop |
| T1-19 | Absolute-intensity workflows (MOUSE, SAXSess, I22 SAXS) with their declared sources | the selected statistical estimate equals the corresponding flag-off estimate (rtol 1e-12), and the scalar keys that Stage 0 kept beside it become sources; responses equal the oracle; Monte Carlo agreement within 4 standard errors plus 0.5 % |
| T1-20 | Operando workflows (frames kept separate) and a frame difference | per-frame results as the baseline; the flag `broadcast_statistics` where a background is broadcast |
| T1-21 | Memory on a representative Eiger2 4M absolute-intensity pipeline | overhead reported against the flag-off baseline; target: one frame-sized array per branch anchor during 2D processing |

## 12. Later capabilities (not Stage 1)

Each is a separate, explicit capability, implemented where a workflow needs it:

- **Statistical lineages:** one measured array (background, empty cell,
  solvent) reused in several branches or broadcast over frames; removes
  `broadcast_statistics`.
- **Interpolated statistics:** correlation from many-to-many maps; removes
  `interpolated_statistics`.
- **Fit-input reuse:** partitioning a fit's covariance against the data it
  used; removes `fit_input_reuse`.
- **Geometry calibration sources:** distance, wavelength and pixel pitch, with
  per-pixel responses; includes the sensitivities deferred by R16 (rows 1–5).
- **Q resolution** (R19).

Stage 1 MUST NOT preclude them: the source identity and anchor representation
are the ones these capabilities extend.

## 13. Documentation requirements

| Gate | Requirement |
| --- | --- |
| **S0-DOC** | Update `docs/data-model/uncertainty-propagation.md` with §4 exactly: the key table in both operand orders, the producer legacy fold, the `ValueError` contract, unquantified ≠ exact, and alias safety ≠ physical correlation. |
| **S1-DOC** | Regenerate the public guide from §§3, 5–9, with worked examples T1-01, T1-02, T1-03, T1-06 and T1-08, each with units; the reconstruction of `C` and the nuisance-parameter treatment (S3.6); the flags and what they mean for an analysis. Cite the GUM and its supplements, HistFactory, Peelle's puzzle, Scipp and ESSreduce, stating what each establishes and where MoDaCor differs. |
| **CI** | Run the documentation's worked examples as tests. |

---

## Appendix A. Open questions for the maintainer

These are answered before the tasks that depend on them start.

| ID | Question | Proposal |
| --- | --- | --- |
| Q1 | A step that is not source-aware receives responses (S2.19): raise, or fold them into an exported `unattributed_shared` term with a flag? | Every in-repo step that can receive responses is source-aware at activation; external steps fold with the flag. |
| Q2 | Default role of a size-1 operand's uncertainty (S2.8). | `source`; array-valued operands `statistical`. |
| Q3 | Shared normalisation measurements (§6.4): compute transmission, flux and absorption thickness in the pipeline from the beam measurements (exact, needs elementary inputs), use the repetition covariance (no physical model, few repetitions), or both? With five repetitions the covariance estimate is noisy; should it be regularised? | Pipeline computation where the elementary measurements and their σ are in the file (MOUSE has the direct-beam and sample-beam fluxes per repetition); repetition covariance otherwise; no regularisation in the first delivery. |
| Q4 | The attenuation coefficient μ of an absorption-derived thickness: its uncertainty (composition, density) scales the absolute intensity directly. Is it declared as a source, and where does its σ come from? | A declared `attenuation_coefficient` source when the sample metadata provides σ; otherwise μ is exact and the documentation says so. |
| Q5 | Fit sources (S2.11): scale the covariance by the reduced χ² (current `FindScaleFactor1D` behaviour) or not? | Keep the current scaling for Stage 1 and record it in the source metadata. |
| Q6 | External standards (S2.12): is the certified uncertainty one scale source, or Q-dependent (a reference curve with its own uncertainty per point)? | One scale source in the first delivery. |
| Q7 | Which corrections are source-aware in the first delivery (S2.18)? | `FlatPlateSelfAbsorptionCorrection` and `CapillarySelfAbsorptionCorrection` (transmission, μ); any other step that receives responses passes them through only where the step is linear in its input. |
| Q8 | Is the total field (S3.3) written by default? | No; only on request. |

## Appendix B. Decisions

1. **Scope of Stage 1 (maintainer, 2026-11-07).** Stage 1 delivers statistical
   uncertainty plus explicit, signed shared-source sensitivity for the
   important workflows, in place of the generic bounds framework. A check on
   real MOUSE data showed that Stage 0 averages the scalar shared terms down
   about 35-fold per Q bin, while most of the bounds machinery would not change
   the numbers users consume. The first delivery covers thickness,
   transmission, flux, exposure time and calibration against external primary
   or secondary standards, including scalars derived from shared measurements.
2. **Status names, coverage and model completeness** of the superseded design
   are not part of Stage 1.
3. **Stage 0 decisions** from version 1.0 remain: unary operations do not
   mutate their input (I0.9); `__imul__` is in place (S0.5).
4. **Default role of scalar uncertainties** (S2.8): pending Q2.

## Appendix C. Superseded Stage 1 design

Version 1.0 of this specification (2026-11-01) defined Stage 1 as a generic
bounds framework: an unsigned shared bound `S`, an independence approximation
`T`, multiplicity classes for many-to-many maps, origins with bound statuses,
input coverage and model completeness, and estimator selection at the shared
boundary (SC-1). It was replaced on 2026-11-07 (Appendix B, decision 1). The
full text is in the git history of this file (version 1.0, on `main` until
this revision) and its rationale in RFC v8 §7.0; the multiplicity rule and
the lineage design remain the starting points for the later capabilities of
§12.
