# MoDaCor uncertainty propagation: normative specification, Stages 0 and 1

| | |
| --- | --- |
| **Version** | 2.5-draft, 2026-11-09 (2.4-draft with the maintainer's decisions on Q1–Q12) |
| **Status** | Stage 0 (§4) is normative and implemented (v1.15.0, R17). Stage 1 (§§5–10) was **redefined on 2026-11-07** and is a draft for review: not normative until the maintainer approves it, after the open questions in Appendix A are answered. **Review progress: Q1–Q12 approved (last decision: Q12 on 2026-11-09). All listed design questions are resolved; integrated Stage 1 remains a draft pending a separate final maintainer sign-off and the implementation/release gates in §10.** |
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
signed response to one standardised source. This holds when the statistical
elements are independent, the sources are independent with unit variance, the
two parts are independent of each other, and the output carries no flag (§7).
No dense covariance matrix is stored.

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
| **Source** | A standardised latent variable (mean 0, σ 1) with a stable identity (§6.1), shared by every element and branch it affects. It stands for one realisation: a thickness measurement, a direct-beam measurement, a certified reference value, one factor of a repetition or fit covariance. |
| **Response** | The signed first-order change of a value for a one-unit change of a source: `g_s = ∂y/∂z_s`, in the units of `y`. For a declared quantity `p` with σ `σ_p`, `g_s = (∂y/∂p) σ_p`. Responses to the same source add linearly. |
| **Derived scalar** | A scalar computed from sources (a transmission from two beam measurements, a thickness from a transmission and an attenuation coefficient). It carries a response to each source it depends on. |
| **Anchor** | An immutable array shared by several responses: a nominal branch signal or a pixel-dependent derivative. A response is stored as `Σ_j c_j ⊙ A_j` with small coefficients, so that memory grows with the number of anchors, not the number of sources (§6.2). |
| **Measurement identity, active dependency** | A tag naming one ingested measured array, and the set of such tags whose noise an object's statistical estimates represent; used only to detect reuse (§7). |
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
| S1.9 (Q3) | **Empirical-estimate provenance.** Every newly generated empirical standard-uncertainty estimate MUST identify (a) its physical variation basis (`spatial_within_bin`, `temporal_frames`, `between_repetitions`, or a declared `other`), (b) the observation set, reduction axis and number of valid observations/effective sample count where known, (c) the processing stage and normalisation/corrections applied when the estimate was evaluated, (d) its target measurand and statistic, (e) the independence/exchangeability assumptions, and (f) possible overlap with separately represented shared sources (`excluded`, `included` with known source UIDs, or `unknown`). These descriptors are provenance of the estimator, not claims that transformations later in the pipeline have re-evaluated it. They survive propagation and export. `unknown` MUST NOT be silently interpreted as independent. Type A/Type B evaluation provenance MAY be recorded separately and MUST NOT determine statistical-versus-source propagation semantics. |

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
| S1.10 (Q3) | **Preserve alternatives to the selection boundary.** Eligible Poisson, within-bin SEM, and between-repetition SEM estimates are retained and propagated separately as long as their estimator contracts remain meaningful. An empirical SEM is introduced when its corresponding reduction is performed, not fabricated from an earlier reduction that discarded the required observations. `CombineUncertaintiesMax` or an export choice MAY select among compatible standard-uncertainty estimates for the same final measurand and estimator target; it MUST NOT add alternatives in quadrature or automatically select a maximum at every intermediate operation. A detected or undeclared overlap with exported source responses MUST be disclosed; a total/covariance treating overlapping terms as independent is not a complete covariance and MUST NOT be represented as such. |

### 5.4 Producer transitions from `propagate_to_all`

A producer that introduces a named estimate into a `BaseData` whose only key
is `propagate_to_all` resolves the wildcard's declared role
(`propagate_to_all_role`, §9) before any mutation:

| Role | Action |
| --- | --- |
| `independent_component` | Fold once into each new estimate with a new component identity, and remove the wildcard. |
| `alternative` | Keep it as a separately named alternative with a target. |
| `source` | Move it from the estimates into a source response, with automatically established IoSource identity or an explicit qualified binding (S2.3, S2.10). |
| undeclared | The Stage 0 legacy fold (R0.4), with the flag `legacy_fold` (§7). |

No transition may expose a mixed mapping.

## 6. Stage 1: shared scalar sources

### 6.1 Sources and identity

| ID | Requirement |
| --- | --- |
| S2.1 | A source is one standardised latent variable `z_s` (mean 0, standard deviation 1) with an identity `(uid, label, created_by)`, `uid` a UUID string, and metadata: `kind ∈ {thickness, transmission, flux, exposure_time, calibration, attenuation_coefficient, beam_measurement, fit_parameter, other}`, `origin ∈ {declared, statistical_reduction, repetition_covariance, fit, external}`, an optional qualified `external_reference` (S2.4), and its **loadings**: each quantity that responds to `z_s` directly, with the quantity's name, value, units and response. A declared source has one loading, its σ. A factorised source (S2.12, S2.13) has one loading per quantity of the factorisation, each in that quantity's units. |
| S2.2 | Identities are issued **per physical measurement realisation** (P2), never from a storage path, key name, shape, numerical equality or broadcast pattern alone. One identity is issued for a sufficiently identified external scalar measurement (S2.3), or for an explicitly bound registry entry when automatic identity is insufficient; other sources originate from explicit promotion of statistical reductions (S2.11a), repetition-covariance reduction (S2.12), a fit (S2.13), or a qualified external reference (S2.4). Reusing the same verified external measurement and selected value/σ within a run or partial rerun reuses its `uid`. Distinct realisations remain distinct even when their numerical values happen to agree. |
| S2.3 | **Automatic and explicit binding (Q9).** A source-role external scalar with a value and σ obtained from `IoSource` MUST have one established physical-measurement identity. The default is **automatic binding** when the source definition, canonical `IoSource` data references, effective read selections and measurement-realisation evidence of S2.3a together establish that identity; matching verified reads reuse one `uid`, including when read by different steps with different uncertainty-key labels. A manually declared pipeline registry entry (`uncertainty.sources`, §9), bound using `<operand>_source_id` or per-key `<operand>_source_ids`, overrides/informs this identity when the same physical measurement is accessed through different references, an external source must be shared across runs, or automatic provenance is insufficient. Two conflicting explicit bindings or disagreement of claimed identical values/σ/units raises. A source-role external scalar for which neither automatic identity nor an explicit qualified binding is available raises before mutation; it MUST NOT silently become a fresh independent source. Explicit `statistical` role overrides remain available (S2.10). Derived values with responses remain in `ProcessingData` and preserve identity without reloading the scalar. The `IoSource` path is identity *evidence*, not the physical identity itself. Different HDF5 hard, soft or external-link paths to one underlying dataset, or multiple source aliases to one physical measurement, are **not automatically deduplicated**; the user may explicitly bind them to one source, and the documentation MUST warn that otherwise correlations and cancellation may be missed. Equal numerical values alone MUST NOT trigger alias merging. |
| S2.3a | **IoSource fingerprints and live inputs (Q9).** The `IoSource` infrastructure exposes a deterministic **definition fingerprint**, calculated from the loader class/type, canonical resource location and relevant immutable loader configuration when registered or intentionally updated; runtime caches and object addresses MUST NOT enter it. A **read fingerprint** additionally captures the canonical dataset/value-and-σ references and effective slices/selections (including request-scoped bindings). The measurement **realisation token** records a stable acquisition identifier/revision or evidence from the loaded scalar value, σ and units; the definition fingerprint alone never proves an unchanged realisation. For inexpensive scalar loads, validate or fingerprint loaded value/σ/units at ingestion/reuse; for large arrays, use an explicitly documented immutable/committed selection or trustworthy source revision/snapshot mechanism, otherwise revalidate/recompute rather than assert safe reuse. A whole-file modification timestamp is not a sufficient selection identity for an append-only HDF5 dataset. Appending committed frames MAY leave previously identified immutable selections valid; changes within a selection invalidate it. Source-replacement and explicit reconfiguration must update fingerprints, invalidate affected cached data/metadata and downstream processing results, and issue new measurement UIDs where the realisation changes; a registered source identifier MUST NOT silently keep an old loader when its requested definition changes. Scope Stage 1 to the fingerprint contract and minimum invalidation checks; comprehensive live-file versioning and automatic HDF5 alias resolution are deferred. |
| S2.4 | **External identity.** An external reference is qualified: the identifiable material/standard and physical specimen (when applicable), the referenced quantity and reference curve/value with σ and units, its documented uncertainty basis (`certified` or `estimated`), and the certificate or reference revision. Certified and estimated references MUST NOT be interchanged. An estimated reference-scale σ MUST specify its 1σ convention, justification and provenance; a quoted range such as 5–10 % is not itself an executable σ. For a specimen-specific term, the specimen identifier is part of its qualified identity. Its `uid` is a UUID5 of the canonical qualified reference, so independent runs agree; a supplied `uid` overrides it. Results imported from an earlier run (a calibration factor with its source table) keep their `uid`s. Two sources with the same `uid` conflict only when their physical metadata (kind, qualified reference, value, σ, units) differ; run-local labels and `created_by` do not conflict. |
| S2.5 | **Source table and reruns (Q9).** Each run keeps and exports a table of every source issued or referenced. Within a run, one `uid` with conflicting physical metadata/value/σ/units raises. The provenance of an automatically bound external source records its source-definition and read fingerprints plus the realisation evidence (S2.3a), without treating those fingerprints as an externally meaningful physical source name. During partial reruns, unchanged, verified realisations keep their `uid`; a changed source definition, selected input or loaded value/σ requires invalidation of dependent results and a new `uid` when it represents a changed measurement. Changing the selection to another independent measurement requires a distinct identity even if numbers coincide. An explicitly promoted reduction records input realisations, fixed reduction definition/selection and promotion event; reusing it keeps its `uid`, while changes invalidate the dependent result and source. A qualified external reference follows S2.4 rather than run-local IoSource identity. Absence of reliable proof of unchanged live data forbids silently retaining an old cached result. |

### 6.2 Responses on `BaseData`

| ID | Requirement |
| --- | --- |
| S2.6 | A `BaseData` carries `responses: dict[source uid → response]`: the signed change of the value for `z_s = 1`, in the units of the signal and broadcastable to it. An absent source has response zero. |
| S2.7 | **Representation.** A response is stored as `Σ_j c_j ⊙ A_j`. Anchors `A_j` are immutable arrays shared between responses and objects: the nominal branch signal at a step, or the pixel-dependent derivative of a correction factor. Coefficients `c_j` are scalars or small arrays along short axes. An operation whose result cannot be expressed in the existing anchors adds an anchor (a pixel-dependent derivative adds one per derived quantity, shared by all sources of that quantity) or materialises the response. Both are allowed; memory is bounded by the measured budget of T1-22, not by a rule against materialisation. |
| S2.8 | **Immutability.** An anchor is a snapshot. A buffer that a later step may write in place (`ApplyMask`, `SubtractInterpolated1D`, `CapillarySelfAbsorptionCorrection`) is copied before it becomes an anchor, or the writing step copies on write. A read-only view of a writable buffer is not an anchor. Memory accounting counts the base buffers behind views and broadcasts. |
| S2.9 | Responses survive `copy`, `indexed`, unit conversion, unary operations and serialisation, and follow the alias-safety and compute-then-install rules of Stage 0 (I0.7, I0.8, S0.3–S0.5). |

### 6.3 How sources enter

| ID | Route | Requirement |
| --- | --- | --- |
| S2.10 | **Declared** | At **external ingestion only**, a size-1 operand with uncertainty defaults to `source` and MUST obtain a verified automatic IoSource identity or explicit source binding (S2.3–S2.3a), unless its role is explicitly declared `statistical`. A bound quantity has response `+σ`, and that σ is no longer an estimate (P3). Array-valued external operands default to `statistical`; explicit per-key overrides take precedence. Numeric shape is a pragmatic ingestion default, not a physical proof of correlation. Changes of shape inside the pipeline (indexing, reducing, arithmetic or serialisation) MUST NOT reassign an uncertainty's role or issue source identities. An array of independent scalar measurements (e.g., per-frame flux) MAY be declared `source_per_element`. Its entries receive distinct source identities for genuinely independent measurement realisations, with original frame/element selections retained in provenance. **Q10 performance guardrail:** the default permitted count is **16** per such operand/operation, configurable as `uncertainty.source_per_element_limit`; this is an operational speed/allocation guardrail, not a scientific restriction. A user MAY explicitly raise it for larger acquisitions. The implementation MUST preflight the projected count and fail before mutation if the configured limit is exceeded, identifying the operand, count, limit and how to change it. It MUST preserve exact signed responses, use mathematically valid anchor sharing, and avoid unnecessary dense materialisation or per-source reallocations; it MUST NOT silently approximate, discard, statistically decorrelate or merge distinct sources to satisfy a limit. The repetition-covariance route (S2.12) is an alternative only where its assumptions are defensible, not an automatic fallback. Source count, retained/peak allocation and runtime are assessed under T1-22; raising a limit does not waive correctness checks. |
| S2.11 | **Derived** | Reductions and arithmetic preserve the established statistical estimates and all inherited source responses; computing a size-1 value does not automatically promote its statistical variance. Arithmetic between scalars carrying responses produces exact first-order responses (§6.5). The elementary quantities can be loaded from `IoSource`s or computed by earlier `BaseData` operations. Derived values flow through `ProcessingData` to their consumers (§6.4), not through reloaded copies. |
| S2.11a | **Explicit promotion of statistical reductions (Q2)** | When a reduced statistical quantity will be reused as a common normalisation or correction input, the producer MAY explicitly promote its independent statistical contribution to one or more new standardised shared sources. Promotion MUST choose one standard-uncertainty estimate for the promoted measurand when alternatives exist (S1.8); ambiguous alternatives raise. Where independent components are used, the producer explicitly identifies and combines the components to promote once (S1.5). This transfers, rather than duplicates, the selected statistical contribution: the promoted terms and any competing alternative estimates representing those same underlying contributions are removed from the active estimates on the promoted result (their estimation provenance MAY be retained as metadata), while unrelated independent components and all inherited source responses remain unchanged. Promotion is never inferred solely from size or broadcasting and MUST preserve the measurement/reduction provenance required by S2.5. The same promoted result reused in multiple branches retains its source identity. A reduction derived from pixel counts MUST NOT be treated as independent of a second reduction sharing those counts; use the special disjoint partition below or flag the unsupported reuse (§7). An unsupported promotion, or inability to establish non-overlap, MUST NOT silently assert an independent-source model. **MOUSE fixed-mask special case:** For a mask defining an ROI inside the detector image, calculate the ROI and its disjoint complement as independent statistical integrals under an explicitly stated independent-pixel/fixed-mask model. Promote each region's selected statistical contribution once, then form the whole-image integral as their sum. This reconstructs the ROI/whole-image covariance without a generic joint covariance framework; different direct-/sample-beam measurements remain independent only when they are physically separate observations. Uncertainty of mask selection, and covariance of arbitrary overlapping integrals, are deferred. The mechanism is specified as the interface for a later MOUSE preprocessing migration; migrating the detector images and peak-integration code is **not** itself a Stage 1 activation gate. |
| S2.12 | **Repetition covariance** | A joint reduction over a declared repetition axis of `m` scalar quantities measured in the same `n` repetitions produces their means and factorised sources. It requires `n ≥ 2` and finite values. Only repetitions in which every quantity is valid are used; the selection is recorded, and there is no pairwise deletion. The covariance of the means is `C = Σ_i (x_i − x̄)(x_i − x̄)ᵀ / (n(n − 1))`. This assumes the repetitions are uncorrelated given the shared sources: a fluctuation common to all repetitions does not appear in their scatter, and must be represented by sources of its own. **Factorisation:** quantities with zero variance are removed first; if none remain, there are no sources. With `D = diag(√diag C)` over the remaining quantities and `D⁻¹ C D⁻¹ = V Λ Vᵀ`, negative eigenvalues below `−rank_tol · λ_max` (default `rank_tol = 1e-10`) raise; then eigenvalues below `rank_tol · λ_max` are dropped. The factor is `L = D V Λ^½`, with zero loading rows restored for the removed quantities. Each column of `L` is one source; the response of quantity `k` to source `j` is `L_kj`, in the units of `k`. There are at most `min(m, n − 1)` sources. The quantities' own SEMs are not kept as estimates (P3). **Scientific scope:** the covariance-of-the-means route is applicable only when the selected repetitions represent exchangeable observations of the same target quantities with approximately independent fluctuations after conditioning on declared shared sources. Differences in actual incident flux that were measured and corrected per frame are not, merely by varying, errors of those measured fluxes. When repeat observations are not exchangeable (e.g. deliberately changed detector positions), their scatter is retained as an empirical reproducibility diagnostic unless a justified model converts it into an uncertainty estimate. A repetition-derived joint source covariance MUST NOT be added to an analytical covariance that already includes its elementary fluctuations. **Responses already on the inputs**, to sources constant over the repetitions (a container transmission, μ), are carried to the means by the linear contraction of S2.18 and are not counted again in `C`. The source metadata records `n`, the selection, the `ddof`, `rank_tol` and the discarded standardised variance. |
| S2.13 | **Fit** | A fit of parameters `p` to inputs `u` (the reference and working values) is treated as the estimator it is. The estimator is defined by the stationarity condition `F(p, u) = 0` of its actual objective: loss, weights (including weights that depend on the parameters or on the observed values, as in the lognormal fit) and model. Its sensitivity is `S = ∂p/∂u = −(∂F/∂p)⁻¹ ∂F/∂u` at the converged parameters. This includes the residual-curvature and design terms; the frozen-Jacobian form `−(JᵀJ)⁻¹Jᵀ g` is not sufficient when residuals are nonzero or a source changes the design. **(a) Statistical:** the parameter covariance is `S diag(v_stat) Sᵀ`, from the statistical estimates of the inputs, with absolute σ (Q5). `fit_covariance: residual_scaled` multiplies it by the reduced χ², which is always recorded. The covariance is factorised as in S2.12 into new sources with `origin = fit`. **(b) Inherited:** for every source on the inputs, the parameter response is `S g_u,s`, so the source keeps its identity through the fit and through every application of the parameters. **(c) No double counting:** responses never enter the weights, and the inputs' statistics are counted only in (a). **Conditions:** `S` exists only where the estimator is differentiable at the converged solution, `∂F/∂p` is nonsingular and the fit has converged. The `huber` loss is differentiable, but its second derivative jumps at the threshold; when a weighted residual lies there, the estimator itself is not differentiable. Its left and right derivatives then differ, and a central difference returns their mean, which is no derivative. The check covers every direction that enters the result: the inherited source directions, and the statistical input directions that contribute to the covariance. A common shift of all inputs can be smooth while a single observation at the threshold is not. Production evaluation MUST use an **analytical-first** sensitivity and differentiability check wherever practical, rather than exhaustively refitting once per statistical observation or source direction. It MUST test fit convergence, the rank and conditioning of the estimator sensitivity system, and—in nonsmooth losses such as Huber—the proximity of weighted residuals to the transition threshold. A well-separated, differentiable fit proceeds without directional numerical refits. Where a residual lies at or near a threshold, or the analytical check cannot establish a reliable sensitivity, targeted numerical checks MAY compare the relevant one-sided refits with each other and with the analytical `S`; these use relative and scale-aware absolute tolerances, step refinement above solver numerical noise, and explicit stopping limits. They MUST cover any directions necessary to resolve a suspected discontinuity, including statistical input directions, but do not need to exhaustively refit all inputs in routine production. If reliability cannot be established, the fit MUST raise with the fit/step ID and implicated points or directions; near-threshold fits that pass the check are accepted. A rank-deficient or sufficiently ill-conditioned fit that prevents a reliable covariance MUST raise. SR7a defines and tests conditioning criteria, threshold proximity, perturbation scales, tolerances and stopping limits (including unit and parameter-scale invariance). The analytical sensitivity is validated against numerical refits and Monte Carlo fixtures in CI; production-wide exhaustive directional refitting is not a release requirement. `S diag(v_stat) Sᵀ` is the first-order covariance from absolute input noise, not a finite-sample robust covariance. Fit results expose the parameter order, `S` restricted to the declared sources, and the full covariance. |
| S2.14 | **External standards and reference materials (Q6)** | A calibration factor MUST carry each **identified** common reference-scale uncertainty as a source with qualified identity (S2.4), alongside the measurement's inherited sources (S2.13 b) and the fitted parameter's sources (S2.13 a). The source table MUST retain whether each reference contribution is `certified`, `estimated`, or a declared approximation, and distinguish 1σ uncertainty from expanded uncertainty (including its coverage factor where known). **SRM 3600 adopted Stage 1 approximation:** represent the published SAXS certified-curve uncertainty budget by (i) a *shared certified-curve scale* source with relative 1σ `sqrt(0.88%^2 + 2.14%^2) ≈ 2.31%`, tied to the identified certified curve/certificate revision; and (ii) a *physical-coupon-specific* source with relative 1σ `1.14%`, tied to the actual coupon identifier. These are a declared **common-scale approximation** to the budget, not a claim that a full Q-to-Q covariance model was certified. They reproduce `sqrt(2.31%^2 + 1.14%^2) ≈ 2.58%` relative combined standard uncertainty; the stated 6.25% expanded uncertainty (`k = 2.423`) is **not** entered as 1σ. Separate measurements using the **same coupon** share both reference sources, but have independently measured/fitted contributions unless they reuse the same calibration result; measurements using **different coupons** share only the certified-curve source. **Legacy I22 reference:** where only an older non-SRM reference curve and a judged overall relative scale uncertainty (approximately 5–10%) are available, the operator MUST select and record a justified numerical **1σ** value, scope and provenance, marked `estimated` (not `certified`). Reusers of that exact reference curve share its estimated scale source; unrelated curves do not acquire the same identity by material name alone. Samples sharing one fitted calibration result also share its fit/measurement sources. Any Q-dependent uncertainty without a defensible covariance representation MUST NOT be silently folded into the common scale; record its omission/model limitation and defer general Q-dependent reference covariance to §12. |

### 6.4 Shared measurements

Normalisation quantities are often derived from the same measurements:

- **A shared direct-beam measurement.** A transmission `T = c · F_s / F_0`, with `c` a constant correction, and a flux `F = F_0` share the direct-beam measurement `F_0`. Its contribution to `F · T` cancels exactly.
- **An absorption-derived thickness.** The thickness `d = −ln(T / T_c) / μ` shares every source of `T` and of `T_c`. `T_c` is one shared quantity with one set of responses; it may depend on one or several sources. Here `T_c` is the transmission of the container or background, and `T_c = 1` for a free-standing sample. Writing `T_s = T / T_c`, the effects on `Y = I / (T · d)` are:
  - **the sources of `T`:** the relative response of `Y` is `−(1 + 1/ln T_s)` times their relative response in `T`. It vanishes at `T_s = 1/e`, the usual optimum.
  - **the sources of `T_c`:** the factor is `+1/ln T_s`. Where `T_c` also normalises the background branch, both responses add with their signs.
  - **the sources of `μ`:** the response is `+Y σ_μ / μ`.
- **A correction that uses a source again**, such as a self-absorption correction computed from the same transmission, adds its response to the same source with its sign.

Stage 1 handles these cases with one mechanism, as long as each shared measurement is one source:

- **computed in the pipeline** from its elementary measurements (S2.11). This is exact to first order. It needs the elementary measurements and their σ, and the measurement equation actually used to produce the stored values;
- **from paired repetitions** (S2.12), when the quantities are averaged over the same repetitions. This captures any shared fluctuation without a physical model, but estimates the covariance from few repetitions and assumes they are exchangeable;
- **otherwise** each quantity is an independent source, and the shared part is counted more than once. Stage 1 cannot detect this; the pipeline documentation states which route it uses.

Neither route also keeps the SEMs of the same quantities as estimates (P3).

**Attenuation-coefficient policy (Q4).** For absorption-derived thickness, a μ with a quantified uncertainty enters as an `attenuation_coefficient` source (or retains its existing source responses if calculated in the pipeline). If no defensible μ uncertainty is available, the nominal value is used with a provenance entry stating `held fixed; uncertainty not quantified`; absence of a quantified term MUST NOT be represented as a claim of exactness. Establishing a general μ uncertainty estimate is deferred and is not a Stage 1 release gate.

**Q3 estimate separation.** Analytical propagation through elementary quantities is preferred when measurement equations and input uncertainties are known. The paired-repetition covariance route is an alternative joint model, not a generic extra variance to add to analytical uncertainties. Within-bin SEM of corrected intensity and between-repetition SEM of corrected intensities are separate empirical **statistical-estimate alternatives**, where their targets are compatible; neither is a substitute for the signed covariance of shared normalisation quantities. Their metadata (S1.9) records the physical variability and whether separately represented source effects may already be present. In particular, source fluctuations between a pre-exposure flux measurement and a later exposure require an independently justified exposure-average stability model; the full observed fluctuation of a measured-and-corrected flux MUST NOT automatically be promoted to a flux measurement error. An overnight primary-beam-flux monitoring run is planned in the coming weeks to characterise beam stability and inform a later revision of the Q12 per-frame error model. That experiment is **not** a prerequisite for Stage 1 activation; its results MUST NOT be assumed or used to assign quantitative flux uncertainty before they have been evaluated.

**Frame-memory boundary.** Reduction from a frame stack to a single **2D** detector image remains supported and may precede later 2D corrections or optional 1D integration; per-frame normalisation applied before the existing frame mean is preserved. When the frame stack is discarded, a later temporal SEM MUST NOT be asserted unless sufficient temporal statistics were retained. Streaming per-pixel moments are a possible later extension, not a Stage 1 requirement; they do not, by themselves, reconstruct inter-pixel or temporal covariance. Neither per-frame azimuthal integration nor arbitrary chunking is required by Stage 1. Every `BaseData` (including separate coordinate `BaseData` objects such as `Qx`, `Qy`, `Q`, and angle maps) describes uncertainty in its own `.signal`; the same source `uid` MAY respond across different `BaseData` objects, with the necessary coordinate derivatives deferred by §12. No change to the existing `DataBundle`/`BaseData` model is required.

**In the MOUSE example data** (batch 2, configuration 123):

- **How the stored values were computed.** The stored transmission is `T = c F_s / F_0`, with `c = 1.0046043`. The stored absorption thickness is `−ln(T / T_c) / μ`, with `T_c = 0.923975` (the mean transmission of the background measurement) and `μ = overall_mu`; it reproduces to about `2.3e−7` (the precision of the stored values, not a test tolerance).
- **Correlations over the five repetitions:** F_0 and `T` −0.9983; F_0 and `d` +0.9982; `T` and `d` −0.999999.
- **Relative uncertainty of `1/(F · T · d)`, to first order** from the covariance of the means: 0.3620 %, against 0.4155 % with the off-diagonal terms removed. The SEM of the five per-repetition values of `1/(F · T · d)` is 0.3626 %.
- **Transmission factor of `Y`:** 0.912 at `T_s = 0.5927`; treating `T` and `d` as independent gives 2.16. `T_c` is shared with the background branch's transmission normalisation.
- **SEM convention.** The stored SEMs use the population standard deviation (`ddof = 0`); Stage 1 uses `ddof = 1`.
- **Q12 approved: retain the per-frame estimator.** MOUSE MUST divide each frame by its corresponding measured flux **before** frame averaging, i.e. `mean_i(I_i / F_i)`, not `mean_i(I_i) / mean_i(F_i)`. Switching to the latter would constitute a separate scientific estimator change, not an uncertainty-model update. In the documented MOUSE example, the latter changes nominal intensities by 0.012 % in the median bin and up to 5.6 % in weak bins.
  - **Provisional error model for the paired-repetition route only.** If the joint covariance-of-repetition-means model S2.12 is selected and no more defensible per-frame error model is available, the response to each fitted joint source `s` on per-frame flux `F_i` MUST use the declared **common fractional perturbation** `g_{F_i,s} = (F_i / mean(F)) · L_{F,s}`, where `L_{F,s}` is the signed source loading of the *mean flux*. This ensures that the loading of the arithmetic mean flux is `L_{F,s}`. It is an **explicit modelling assumption**, not an inference uniquely implied by the covariance of repetition means; an additive or independent per-frame perturbation with the same `Var(mean F)` can produce different propagated variances. Record the model name, route, actual frame selection, source-loading convention and this limitation in provenance and public documentation. The observed per-frame flux spread in the documented example is about −0.66 % to +0.57 % around its mean; this small spread does not establish the assumption's general validity.
  - **Analytical elementary-measurement route remains available.** Where per-frame flux readout uncertainties and their shared calibration/monitor terms are known, use their physically justified measurement model and S2.10 `source_per_element` as appropriate; the common-fractional assumption is NOT universal, is NOT an implicit fallback for unavailable per-element source performance and MUST NOT be added to overlapping analytical covariance from the same measurements. Measured beam-flux variation is not automatically uncertainty in the measured and corrected flux.
  - **The exported SEM and the flux sources.** The SEM that MOUSE exports comes from `IndexedAverager`: the scatter of pixels within each azimuthal bin after frame averaging. It describes residual pixel variation conditional on normalisation; a common factor rescales it, but this SEM does not itself estimate the extra uncertainty of the bin mean caused by an uncertain common flux scale. Statistical/source overlap must still follow S1.9–S1.10 and the restrictions of S3.3, not be assumed absent by default.
  - **Planned reassessment, not a release gate.** An overnight time series of primary-beam flux is planned in the coming weeks. Analyse the sampling interval, monitor integration and measurement noise, short-term correlations/autocorrelation, longer-term drift, and differences between pre-exposure flux readings and the exposure-average flux relevant to normalisation. A stability model, and where possible its uncertainty, may then replace or refine the declared common-fractional assumption by a separately reviewed change to this specification. Do not invent results, treat physical drift as measurement noise by default, or make the experiment an activation prerequisite.

### 6.5 Propagation rules

`f_A`, `f_B` and `f'` are partial derivatives; `w_i` are fixed coefficients.

| ID | Operation | Responses |
| --- | --- | --- |
| S2.15 | Binary `R = f(A, B)`, including broadcasting | `g_R,s = f_A g_A,s + f_B g_B,s` for every source in either operand. The same source on both sides adds with its sign. |
| S2.16 | Unary `y = f(x)` | `g ← f'(x) g`, signed. |
| S2.17 | Unit conversion | scaled with the signal. |
| S2.18 | Weighted mean, sum or integral with fixed coefficients | `g ← Σ w_i g_i / Σ w_i` (without the denominator for sums and integrals). This is a separate linear contraction. It uses the same effective coefficients, masks, denominators, sorting and duplicate-coordinate handling as the statistical kernel. Signed responses never pass through a quadrature kernel. |
| S2.19 | Indexing, concatenation and fixed linear maps, including interpolation and duplicate-coordinate collapse | the same map is applied to each response; a missing source contributes zero. Output points that the step masks or invalidates in the signal are masked the same way in every response. This is exact for responses; the statistical part of a many-to-many map is flagged (§7). |
| S2.20 | A correction that uses a source quantity again (self-absorption from the transmission; corrections from the attenuation coefficient) | The step MUST provide the signed derivative of its factor with respect to each such quantity, and add the chain-rule response to that quantity's sources. Parameter-loading helpers (the successors of `scalar_components`) return the responses together with the value. A step that already combines several derivative paths (`CapillarySampleContainerCorrection`) adapts that combined derivative rather than adding its paths again. The Stage 1 specialised scope is `FlatPlateSelfAbsorptionCorrection`, `CapillarySelfAbsorptionCorrection`, `CapillarySampleContainerCorrection`, `DetectorEfficiencyCorrection` and `AttenuatorPlateCorrection`, plus their relevant scalar and material-attenuation loaders (§10; Q7). The last two share parameter-resolution and attenuation-factor sensitivity logic where physically appropriate; implementation MUST distinguish their actual equations, sign and `apply_as` direction. Declared source responses on material attenuation, sensor/plate thickness and other *supported* factor inputs MUST be propagated with signed chain-rule sensitivities. A module MUST NOT silently strip responses on an unsupported geometry/angle input: S2.21 preflight rejects that use before mutation. Full geometry-source propagation and `PolarizationCorrection` remain later capabilities (§12). |
| S2.21 | A step that is not source-aware and receives responses | It raises before any mutation, naming the step and the sources (Q1). The check runs before `calculate()`, from the step's validated operand declarations, established automatic/explicit source identities and processing reads; the response-aware loader raises as a backstop. A step whose contract does not expose its operand use is rejected under Stage 1. It MUST NOT drop them silently (P1). The failure MUST identify the step ID, affected operand, source identity, and missing propagation capability. A step receiving no shared-source responses MUST continue normally even if it does not implement response propagation; absence of that capability alone is not an error. A step is source-aware when every computation on response-bearing inputs goes through `BaseData` operations or implements S2.20. |

Statistical estimates follow §5 and Stage 0 in every row.

## 7. Correlations Stage 1 does not handle

Every `BaseData` exposes the set of active uncertainty-correlation flag codes,
backed by structured **flag events** rather than bare strings alone (Q11). Flag
events propagate through copy, indexing, reductions and later operations as a
stable deduplicated union, preserving their **original raising step** even if
many subsequent steps carry the same warning. Both active codes and their
provenance are written to every data output. Flags are diagnostics, not a
numerical correction; `uncertainty.on_flag: warn | error` determines whether a
new Stage 1 correlation flag raises. When strict mode raises, the diagnostic
also identifies the raising module and step ID.

Each newly raised flag event MUST identify at least: `code`, `raised_by.module`
(qualified ProcessStep class/module), `raised_by.step_id`,
`raised_by.operation` (e.g. `BaseData.__sub__`), affected processing key and
`BaseData` name when available, plus a concise human-readable reason. It MAY
record input measurement IDs and frame selections, contributing operand paths,
severity and additional structured evidence. An operation executed outside a
pipeline records `BaseData` and the operator with `step_id: null` rather than
fabricating a ProcessStep identity. The flag event's origin is immutable;
propagation through a downstream module MUST NOT replace `raised_by`, although
that module may create a *new* event for a newly detected condition. The
human-readable set of flag codes is a view of the event log, not a separate
source of truth. Event IDs or deduplication keys MUST prevent repeated
propagation of the same event from multiplying output records.

This Stage 1 event/provenance carrier MUST be designed to accommodate a later
**general data-quality / metadata annotation system**, but its implementation
is limited here to the specified uncertainty-correlation diagnostics. Future
quality checks (for example anisotropic image scattering, suspected background
over-subtraction, or flux/transmission outside validated physical/instrument
bounds) will use the same *principle* of attributed findings: a code, producing
step/module, target, evidence/thresholds and a short explanation. Such quality
findings are distinct from covariance-model limitations and require their own
lifecycle and validity rules. For example, an anisotropy finding on a raw 2D
image remains useful historical provenance but need not be an active property
of an azimuthally averaged 1D curve. Designing quality-check modules, generic
flag/keyword storage and validity rules is later work (§12), not a Stage 1 gate.

`C = diag(v_stat) + G Gᵀ` (§1) is complete only for an output without flags.
With a flag it may omit the flagged correlation, and the outputs say so (S3.3,
S3.6).

Detection uses three kinds of bookkeeping, kept apart:

- **Measurement identity.** A tag assigned when a measured array is ingested,
  kept through copies and indexing. Estimating its noise later (Poisson,
  scatter) reuses the identity; it does not create a new one.
- **Active statistical dependencies.** The measurement identities whose noise
  is represented in an object's statistical estimates. An identity becomes
  active when an estimate is attached to it (loaded uncertainties,
  `PoissonUncertainties`, scatter estimators), and the set propagates as a
  union. A quantity loaded without uncertainties (an unquantified flatfield)
  has an identity but no active dependency. A contribution turned into a
  source (P3) stops being an active statistical dependency *on the promoted result*, but its source provenance retains the originating measurement/dependency information so later recombination with its original measured array is not mistaken for independence (S2.11a).
- **Source and fit provenance.** Source responses (§6) and the active
  dependencies a fit recorded for its inputs. These never count as
  statistical reuse.

**Frame selections.** Active dependencies record, per measurement identity,
which frames of that measurement an object depends on:

- **Frame axis.** Only measurements ingested as frame stacks have one, declared
  by the loading step or the source layout. An ordinary image's axis 0 is a
  pixel axis. Without a declared frame axis, the dependency is the whole
  measurement.
- **Basic indexing** in NumPy's sense (integers, slices, tuples of them,
  `Ellipsis`, `None`) keeps a precise selection. Boolean and integer-array
  indexing keep a conservative superset.
- **Original coordinates.** Selections refer to the ingested measurement:
  `a[::2][1]` selects original frame 2. Negative indices, squeezing and the
  removal of the frame axis keep that meaning.
- **Propagation.** Copies, unit conversion and elementwise operations keep
  selections. A reduction over pixels keeps the frame selection. A reduction
  over frames keeps the union of the contributing frames, so reducing `a[:3]`
  depends on frames 0–2 only.
- **Loss of precision.** An operation that cannot keep the mapping keeps a
  conservative superset. Later indexing never recovers precision by treating
  a new leading axis as the original frame axis.

Two objects intersect when they share a measurement identity with overlapping
frame selections. `reused_statistics` and `fit_input_reuse` are therefore
conservative **possible-reuse** diagnostics: disjoint selections within frames
(two pixel slices of one image) are flagged although their noise is
independent. Full statistical lineages are a later capability (§12).

A step that implements a declared linear map (S2.19) suppresses only the reuse
checks between its own internal branches; the two-branch interpolation of
`SubtractInterpolated1D` is such a map. Its fan-out for
`interpolated_statistics` is counted after combining duplicate input indices
and removing zero coefficients and invalid outputs. Incoming flags are kept,
and later arithmetic is checked as usual, in particular a subtraction of the
mapped result from the measurement it was mapped from.

| Flag | Raised when | Meaning |
| --- | --- | --- |
| `broadcast_statistics` | An operand with statistical estimates is broadcast against a larger output: one background frame against a frame stack, or a 1D curve against a 2D image. | Its noise is shared across the broadcast axis. Reductions or differences across that axis treat it as independent (statistical lineages, §12). |
| `reused_statistics` | A binary operation combines operands whose active statistical dependencies intersect: `a − a`, or recombining data with a copy of itself. | The shared noise is treated as independent. |
| `interpolated_statistics` | A linear map with fan-out above 1 (interpolation, smoothing, overlapping bins) acts on statistical estimates. | Neighbouring outputs share noise that later steps treat as independent. The size and sign of the error depend on the map and on the later steps; no general factor applies. |
| `fit_input_reuse` | A fit's sources are applied to data whose active statistical dependencies intersect those recorded for the fit inputs, including copies made before the fit. | The fit's parameter uncertainty is correlated with that data's statistics. |
| `promoted_input_reuse` | A source promoted from a statistical reduction is applied to, or recombined with, another branch that still represents overlapping statistical noise from its original measured array. | Source and residual statistical noise are correlated; the basic `diag(v_stat) + G Gᵀ` model is incomplete. This flag is required when explicit promotion is implemented; it does not make generic lineages a Stage 1 requirement. |
| `legacy_fold` | The undeclared producer transition of §5.4. | A global term was folded as an independent component. |

## 8. Export

| ID | Requirement |
| --- | --- |
| S3.1 | **Statistical uncertainty.** The selected estimate (S1.8) is written as the statistical uncertainty, with its name, target and estimator-provenance metadata (S1.9); provenance for other retained alternatives is stored where the output format supports it. |
| S3.2 | **Responses and source table.** Every output stores each source's response as a signed array, written one source (or one chunk of a source) at a time; `G` is never assembled whole. It also stores the source table (S2.5): uid, label, kind and origin; the qualified external reference; the loadings, with the relative σ for multiplicative quantities; the factorisation metadata of factorised sources (S2.12); and, for fit sources, the covariance convention and the reduced χ² (S2.13). |
| S3.3 | **Combined total standard uncertainty.** Define the model-based marginal `σ_total = sqrt(σ_stat² + Σ_s g_s²)` from the selected statistical estimate and signed shared-source responses, subject to the independence and completeness assumptions of §§5–7. The standard MoDaCor **HDF5** output MUST write separate materialised `sigma_stat` and `sigma_total` **derived summary views** by default, as well as all retained alternative estimates and signed source responses. The total remains OPTIONAL in other rich sinks (e.g. Tiled/buffer when not requested), but is REQUIRED in default four-column 1D ASCII exports (S3.4). Neither `sigma_stat` nor `sigma_total` is a new independent statistical estimator or a source response; readers MUST NOT re-import them as independent components of `BaseData.uncertainties`. It MUST NOT replace the selected statistical field or the source-response representation. For flags indicating unmodelled correlations, document that the computed marginal is model-limited and excludes those correlations. Where an empirical estimate has known or unknown overlap with represented sources (S1.9–S1.10), a combined value calculated by assuming independence MUST NOT be silently emitted as a valid total: mark it unavailable with an explicit diagnostic, or raise under the configured strict policy. Missing or unquantified physical contributions (e.g. Q4) are not silently represented as zero uncertainty. |
| S3.4 | **Plain-text and single-uncertainty formats (Q8).** Default 1D ASCII/CSV output MUST have four clearly headed columns, in order: `Q`, `I`, `sigma_stat`, `sigma_total` (or the corresponding coordinate/value names and units for a non-Q measurand). Both uncertainty columns are absolute **1σ** values in the signal units. The `sigma_total` column is the model-based marginal from S3.3, not an independent second uncertainty to add to `sigma_stat`, and it does NOT encode cross-point covariance. A three-column output MAY be selected explicitly for legacy compatibility; its uncertainty column defaults to `statistical`, with `total` selectable only explicitly. Formats that genuinely expose only one uncertainty field (e.g. a future NXcanSAS `Idev`) also default to `statistical` under `uncertainty.single_field_policy`; `total` is an explicit alternative. Every data sink MUST preserve the signed responses, source table, flags, selected-estimator identity/provenance and model limitations in the output metadata or a consistently named mandatory sidecar; if neither is possible it raises. A numerical `sigma_total` that cannot be defended because of overlapping source/statistical contributions follows S3.3 (not an unqualified number). The four-column text layout is the default even if a model-limitation marker is needed. |
| S3.4a | **HDF5 layout and description attributes (Q8).** For every exported uncertain `BaseData` quantity (intensity or a coordinate, with the same `.signal` model), preserve its named alternatives under `uncertainties/<estimate_name>` and signed source responses under a dedicated `responses/<uid>` representation, with a source table/metadata. The default HDF5 sink MUST additionally provide `uncertainty_summary/sigma_stat` and `uncertainty_summary/sigma_total`, marked as **derived output views**, in the same signal units (absolute 1σ). Every named estimator and each summary dataset MUST carry a short human-readable `note` attribute describing what it measures; machine-readable fields MUST identify estimator kind, target, selection, assumptions and possible source overlap, with the chosen estimate identified explicitly. A total whose independence assumptions are unsupported MUST be marked unavailable with a diagnostic or raise in strict mode, not written as a valid number. The sink and reader MUST distinguish these summary datasets from independent uncertainty components to prevent double propagation. This is the new Stage 1 output contract, not a claim that the current pre-Stage-1 HDF5 writer already implements it. |
| S3.5 | **Flags and provenance.** Outputs carry active flag codes **and each structured origin-attributed flag event** (§7), including `raised_by.module`, `raised_by.step_id` and `raised_by.operation` where available, the affected data target and explanatory reason; they also carry the source table, empirical-estimate variation and source-overlap provenance (S1.9–S1.10), the list of quantities held fixed with unquantified uncertainty (Q4), the `uncertainty.*` configuration and the MoDaCor version and commit. |
| S3.6 | **Documentation.** The output documentation explains both default HDF5 uncertainty summaries and each default text column and the difference between `sigma_stat` and `sigma_total`, emphasising that the two are NOT independent contributions to add, that `sigma_total` is a marginal rather than a description of cross-point correlation, and that the source-response sidecar is required to interpret correlated uncertainties. It shows how to rebuild `C = diag(σ_stat²) + G Gᵀ`, and states its assumptions: independent statistical elements, standardised independent sources, independence between the two parts, and no flags. It also shows how to treat multiplicative sources as nuisance parameters (a relative scale with its σ) in fits. |
| S3.7 | Visualisation payloads are not data outputs; S3.2–S3.5 do not apply to them. |

## 9. Configuration

Pipeline level:

```yaml
uncertainty:
  stage1: false                        # feature flag until activation (§10)
  export_estimate:                     # S1.8: measurand -> estimate name
    intensity: Poisson
  ascii_uncertainty_columns: both       # Q8: default four columns (Q, I, sigma_stat, sigma_total); legacy: one
  hdf_uncertainty_summary: both         # Q8: derived sigma_stat and sigma_total always present by default
  source_per_element_limit: 16          # Q10: performance guardrail; explicitly raise when justified by benchmarks
  single_field_policy: statistical     # | total; only genuine single-field formats or explicit legacy ASCII mode
  on_flag: warn                        # | error
  sources:                             # S2.3: explicit overrides and external reference sources; auto binding is the default where safe
    sample_transmission:
      kind: transmission
      label: sample transmission, repetition mean
    glassy_carbon_scale:
      kind: calibration
      external_reference:              # S2.4: qualified
        standard: <standard name>
        quantity: <certified quantity>
        value: <value>
        sigma: <sigma>
        units: <units>
        certificate: <version>
```

Step and data level:

| Key | Where | Meaning |
| --- | --- | --- |
| `<operand>_source_id: <registry name>`, or `<operand>_source_ids: {<key>: <registry name>}` | steps taking `<operand>_uncertainties_sources` | **optional explicit** physical-identity override for source-role uncertainties that cannot be safely matched automatically (S2.3) |
| `<operand>_uncertainties_roles: {<key>: source \| statistical \| component \| source_per_element}` | the same steps | overrides the default role (S2.10, Q2, Q10) |
| `<operand>_key` (or the step's existing processing-data operand) | steps that use a derived scalar | reads the operand from `ProcessingData` (S2.11) |
| `fit_covariance: absolute \| residual_scaled` | fitting steps | the covariance convention (S2.13, Q5); default `absolute` |
| `propagate_to_all_role` | producers | §5.4 |
| `fill: {<missing estimate>: <source estimate>}` | binary steps | §5.2 |
| repetition axis, quantities, `rank_tol` | the joint reduction of S2.12 | §6.3 |

Names are proposals and follow MoDaCor's configuration conventions when they
are implemented. Static values (σ, external references) stay loadable from an
`IoSource` or the pipeline document; values computed in the pipeline flow
through `ProcessingData`.

## 10. Activation and release gates

| Package | Contents | Gate |
| --- | --- | --- |
| **S0** + **S0-DOC** | §4; documentation of the Stage 0 rules | done (v1.15.0) |
| **S1-SEM** | §5 | behind `uncertainty.stage1` |
| **S1-SRC** | §6: sources, binding, responses with anchors, entry routes, propagation, source-aware corrections | behind the same flag |
| **S1-OUT** | §7 flags and §8 export | behind the same flag |
| **S1-VAL** | the workflow validations, Monte Carlo tests and memory budget of §11.2 | required for activation |
| **S1-DOC** | public guide (§13) | required for activation |

Public activation requires all Stage 1 packages, verified end to end on the
example pipelines. Until then the flag is rejected by pipelines and available
to tests only. Every in-repo step that can receive responses is either source-aware for the received operands or rejects unsupported responses before mutation
(S2.21) at activation. **Q7 specialised delivery:** `FlatPlateSelfAbsorptionCorrection`,
`CapillarySelfAbsorptionCorrection`, `CapillarySampleContainerCorrection`,
`DetectorEfficiencyCorrection` and `AttenuatorPlateCorrection`, including the
source-preserving parameter-loading helpers they use. General arithmetic,
reduction, fitting and linear-map steps remain responsible for preserving
responses under S2.15–S2.19; this five-module list does not exempt them.
Validation MUST exercise actual MOUSE, SAXSess and I22 paths with nonzero
source responses and verify both correct propagation and pre-mutation errors
for unsupported responses. Geometry-dependent `CosAlpha`, `Psi`, `TwoTheta` and
`PolarizationCorrection` response derivatives are deferred, not silently ignored.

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
`BaseData` objects and modules. Responses are checked with their sign. Monte
Carlo fixtures state their distributions and sample sizes.

**Sources and propagation:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-01 | 100 px, `I = 100 ± 10` (Poisson), divided by a thickness source `t = 2.00 ± 0.10`, then the mean | statistical 0.500; response to `t` −2.50; total 2.5495 |
| T1-02 | Flux `F = F_0` and transmission `T = F_s / F_0` derived in the pipeline; `Y = I / (F · T)` | response to `F_0` exactly 0; response to `F_s` equals `−Y σ_Fs / F_s` |
| T1-03 | Thickness from absorption `d = −ln(T / T_c) / μ`; `Y = I / (T · d)` | relative response to the sources of `T` is `−(1 + 1/ln T_s)` times their relative response in `T`, with `T_s = T / T_c`: 0 at `T_s = 1/e`; 0.66257 at `T = 0.548`, `T_c = 1`; 0.91195 with the MOUSE values `T = 0.547662`, `T_c = 0.923975`. Relative response to the sources of `T_c`: `+1/ln T_s` times theirs. Response to `μ`: `+Y σ_μ / μ` |
| T1-04 | Transmission normalisation followed by a flat-plate self-absorption correction from the same transmission source | one response to that source, equal to a numerical derivative of the whole chain (rtol 1e-6) |
| T1-04b (Q7) | Source-bearing attenuation coefficient, sensor/plate thickness and supported factor parameters in `DetectorEfficiencyCorrection` and `AttenuatorPlateCorrection`; each module uses a physically correct signed factor derivative, including both available attenuator `apply_as` directions. An uncertain but unsupported incidence-angle/geometry operand is passed to these modules. | Responses match finite-difference whole-chain oracles for the supported inputs, with shared identity retained on repeated use and no double counting; unsupported geometry responses raise before mutation with step/operand/source diagnostics rather than being silently dropped. Source-preserving scalar/material-attenuation loading is covered. |
| T1-05 | Sample and background branches with their own flux, time and transmission sources, and a container transmission shared with the sample thickness; subtracted in 2D, then azimuthally averaged | per-source responses equal the oracle; retained buffers within the T1-22 budget |
| T1-06 | Repetition covariance (S2.12): three quantities over five repetitions, rank one and full rank, with inherited responses to a constant source on one quantity; edge cases `n = 1`, a non-finite value, one and all zero-variance quantities, a materially negative and a tiny negative eigenvalue, a covariance near the rank cut-off | one source and three sources; `L Lᵀ` equals the explicitly truncated covariance (rtol 1e-12), and the discarded standardised variance is within the declared `rank_tol` bound; the inherited responses reach the means unchanged and are not counted in `C`; the edge cases raise, drop, restore zero rows or clip as specified. On MOUSE batch 2 configuration 123, `1/(F · T · d)` has relative σ 0.3620 % (0.4155 % without off-diagonal terms); the metadata records `n`, the selection, `ddof`, `rank_tol` and the discarded variance |
| T1-07 | `FindScaleFactor1D`: the `normal` model with scale and background, nonzero residuals, `linear` and `huber` losses, sources on both the reference and the working curve; the `lognormal` model; `huber` with stable inliers and outliers, a residual exactly at the threshold reached by a single-observation direction only, and one near it; changed units and parameter scale; a rank-deficient fit | (a) the fit sources reproduce `S diag(v_stat) Sᵀ` (rtol 1e-12), `residual_scaled` multiplies it by the reduced χ²; (b) each inherited source keeps its identity, and its parameter response equals one-sided refits (rtol 1e-6), also after applying the parameters to another sample; for `lognormal`, including its data-dependent weights; (c) at the threshold, including when only a statistical input direction is non-differentiable, the fit raises; the near-threshold case passes an analytical/targeted numerical check or raises with the points named, never reporting a central-difference mean; standard smooth production fits do not exhaustively refit every input direction; CI includes both-sided directional refit and Monte Carlo checks; results are invariant under unit and parameter scale changes; the rank-deficient/unstably conditioned fit raises; (d) applied to its own input data, or to a copy made before the fit, the flag `fit_input_reuse` |
| T1-08 | SRM 3600 nominal reference with certified-curve term ≈2.31% (1σ) and coupon term 1.14% (1σ); two samples using one fitted calibration; two independent fits on the same physical coupon; independent fits on different physical coupons; separately serialised runs; older I22 reference with a documented estimated scale σ | factors reproduce ≈2.58% combined reference 1σ, without misusing 6.25% expanded as 1σ; shared fit and reference responses cancel in ratio for reuse of the same fit; same-coupon independent fits share both reference sources, not fit measurement sources; different-coupon fits share only certified-curve source, with stable UUID across runs; I22 uses one explicitly quantified *estimated* scale source shared only when the exact reference is reused, with uncertainty basis in provenance; an unmodelled Q-dependent term is not silently absorbed |
| T1-09 | Reductions, indexing, concatenation, interpolation and duplicate-coordinate collapse of responses | equal to the same linear map applied to the oracle's responses (rtol 1e-12); masked or invalid output points masked in every response. Statistical covariance after interpolation is not tested here (flagged) |
| T1-10 | Identity and binding (S2.3–S2.5): two steps reading the same verified `IoSource` scalar value/σ with distinct uncertainty labels; distinct physical acquisitions with equal values; explicit binding of two alternate references to one measurement; an ambiguous unbound source-role scalar; conflicting values for an explicitly shared identity; an external reference in two runs with different labels | matching verified reads reuse one `uid`; distinct acquisition realisations do not merge merely by numeric equality; explicit binding shares one `uid`; ambiguous or conflicting cases raise before mutation; the qualified external reference uses the same UUID5 independent of run-local labels |
| T1-10c (Q9) | An unchanged registered HDFSource; source reconfiguration to another file under the same alias; a partial rerun; successive slice selections from an append-only growing HDF5 dataset; append after already committed immutable slices; edit to a prior selected slice; incomplete live-file revision evidence; source paths that are distinct HDF5 hard/soft links to one dataset | Definition/read fingerprints are stable for unchanged configuration and selection, and change when either changes; source replacement refreshes caches and invalidates dependents; independent selected frames/chunks retain separate identities; appended frames do not invalidate earlier *verified immutable* slices; modified selections invalidate; without suitable revision/immutability evidence, an old result is not silently reused. Separate link paths are **not required** to resolve to the same physical source automatically: docs explain the limitation and explicit binding remedy; equal values do not imply identity. |
| T1-10a (Q2) | External size-1 uncertainty versus explicit `statistical` override; external array default; a pixel-array reduction to size 1 with an existing statistical estimate and inherited source responses; copying, indexing and reloading a derived `ProcessingData` result | ingestion defaults and explicit overrides as S2.10; reduction does not automatically issue a source or erase any estimate/response; one realisation of a reused promoted result retains one source identity |
| T1-10b (Q2; when detector integration migrates) | Two fixed-mask ROI and disjoint-complement integrals over independent Poisson pixels, promoted separately; whole-image integral formed as their sum; propagation through beam transmission and its ratio correction; ambiguous competing estimates and independently declared components; also overlapping raw-pixel reuse and changes of source measurement or mask | ROI/whole-image covariance equals ROI variance; common responses cancel algebraically; one selected estimate or explicitly combined independent components are promoted without double count; ambiguous alternatives raise; overlapping raw-pixel reuse flags `promoted_input_reuse`; unchanged results preserve `uid`, changed realisations replace it; generic overlapping covariance and stochastic mask uncertainty remain out of scope |

**Semantics:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-11 | Scatter STD from `ReduceDimensionality` and `IndexedAverager` | stored in `spreads`, never selectable or exported as an uncertainty |
| T1-12 | `{Poisson: 10, SEM: 15} − {Poisson: 7}` under `alternatives` | SEM 16.55 with `filled_from`; two differing sets without `fill` raise |
| T1-13 | The same component folded twice into one estimate | `ValueError` |
| T1-14 | `CombineUncertainties` on alternatives; `CombineUncertaintiesMax` on components or mismatched targets | both raise |
| T1-15 | Producer transitions: the four roles of §5.4, including the wildcard already on the working signal | as tabulated; never a mixed mapping |
| T1-15b (Q3) | An initially Poisson 2D frame stack with per-frame normalisation; an early reduction to averaged 2D followed by further 2D corrections, then optional azimuthal SEM; a separate corrected-repetition SEM; an additional attempted temporal SEM after frame discard; each empirical estimate with known-excluded, included, or unknown source overlap; selection by `CombineUncertaintiesMax` | Nominal results retain the existing per-frame-normalise-then-average estimator; available statistical alternatives are preserved until explicit selection for compatible target; no temporal SEM is fabricated from discarded frames; empirical provenance survives arithmetic, reductions and export, and overlap is not silently counted as independent in reported total/covariance |
| T1-15c (Q12) | For deliberately unequal per-frame flux values, compare `(1/n) Σ_i I_i/F_i` with `(Σ_i I_i/n)/(Σ_i F_i/n)`; exercise the paired-repetition joint source route with signed flux loadings `L_F,s`, and the separate elementary per-frame uncertainty route; inspect SEM and source-overlap provenance; round-trip the model declaration | Stage 1 retains the first estimator exactly in flag-on/off comparisons and does not silently replace it with ratio-of-means. For each source, `g_Fi,s = (F_i/mean(F)) L_F,s` and `mean_i(g_Fi,s) = L_F,s`, with propagated output sensitivity matching a whole-chain finite-difference oracle. The common-fractional assumption is labelled as provisional, selected only with the justified paired route, never automatically layered onto analytical error covariance or used to evade Q10 performance limits. No quantitative source-stability term is introduced from an unperformed experiment. The SEM/flux-source independence assumption is qualified by S1.9–S1.10 and retained in exports. |

**Flags, export and validation:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-16 | Flags: one background frame subtracted from a frame stack; `a − a` and a recombined copy; repeated indices of one measurement combined; an interpolated copy subtracted from its own measurement; an interpolated background; overlapping frame selections. Paths that MUST NOT flag: a copy made before Poisson estimation, an unquantified flatfield, a quantity turned into a source, the internal branches of the two-branch interpolation (identity and zero-weight cases), a difference of disjoint frames, composed indexing (`a[::2][1]` against `a[1]`), a squeezed frame, a pixel reduction of one frame against another frame. Documented conservative cases: two disjoint pixel slices of one image; frame selections on a layout without a declared frame axis | `broadcast_statistics`, `reused_statistics`, `interpolated_statistics`; written to outputs as structured, origin-attributed flag events; `on_flag: error` raises with raising step/module; no flag on the listed safe paths; `reused_statistics` on the conservative cases |
| T1-16b (Q11) | A module step raises `reused_statistics`; two downstream branches, each with copies/indexing/reduction, recombine; another module then independently raises `interpolated_statistics`; a standalone `BaseData` operation raises a flag; HDF5/CSV round-trip and `on_flag: error` execution | The first flag event retains original qualified module, step ID, operation and affected key/name through all transforms and exports; recombination deduplicates it without attributing it to the last module. The second has its own actual producer. Outside-pipeline origin records `BaseData`/operator with no invented step ID. Strict error identifies raising module and step; human-readable flag set corresponds to distinct events. Nominal and uncertainty values are unmodified merely by warnings. |
| T1-17 | Export round trip: (a) HDF, Tiled and buffer sinks; (b) default four-column CSV/ASCII sink with its side file | statistical field, responses, source table and flags identical after reading back; `C` rebuilt from them equals the oracle (rtol 1e-12); responses written one at a time. CSV columns contain coordinate, value, selected statistical 1σ and model-based combined marginal 1σ with correct units and headers; default HDF5 writes distinct `uncertainty_summary/sigma_stat` and `uncertainty_summary/sigma_total` with 1σ units and short `note` attributes; alternatives remain separately named and the summaries are not re-imported as independent components. Other rich sinks need not materialise total by default. Visualisation payloads are excluded (S3.7) |
| T1-18 | Q8 text, HDF5 and single-field export: with statistical and multiple correlated sources, with no sources, with §7 correlation flags, and with known/unknown empirical-source overlap | Default text: four columns `Q, I, sigma_stat, sigma_total` with explicit headers/1σ units and mandatory response/provenance sidecar; `sigma_total = sqrt(sigma_stat² + Σ g_s²)` where supported; total equals statistical if there are no sources; columns are not independently additive. An explicit legacy three-column mode and genuine single-field formats use statistical by default or requested `total`, always with qualification. Source-overlap cases never silently output a valid numerical total based on an unsupported independence assumption (unavailable + diagnostic, or strict error); flags and unquantified contributions are disclosed. HDF5 uncertainty datasets each have a human-readable `note` and machine-readable estimator/target/overlap metadata; both default summary fields are tagged as derived, not independent, and are preserved on read/write round trips. |
| T1-19 | A step that is not source-aware receiving responses | raises before mutation, naming the step and the sources |
| T1-20 | Absolute-intensity workflows (MOUSE, SAXSess, I22 SAXS) with their declared sources | nominal values of the converted pipeline identical with the flag off and on (rtol 1e-12); the statistical uncertainty equals a statistical-only reference computed with the same nominal calculation (rtol 1e-12); responses equal the oracle; Monte Carlo agreement within 4 standard errors plus 0.5 %. The migration from the P2 baseline (re-derived quantities, unrounded inputs) is reported per instrument with its documented differences, not tested at 1e-12 |
| T1-21 | Operando workflows (frames kept separate) and a frame difference | per-frame results as the baseline; `broadcast_statistics` where a background is broadcast; no `reused_statistics` for the difference of disjoint frames |
| T1-22 | **Q10 resource and performance benchmark** on a representative Eiger2 4M absolute-intensity pipeline: compare Stage 1 source propagation with the matching flag-off baseline, evaluating 2, 8, 16, 32 and 100 independent `source_per_element` sources and scalar-source cases sharing a fixed spatial basis. Measure wall time (including reduction and downstream corrections), count and bytes of materialisations/allocations, peak temporary and retained memory (including base buffers behind views/broadcasts), and the source-propagation overhead versus flag-off; publish machine/environment, measurement method and results. Include repeated runs to distinguish noise from systematic allocation cost. | (a) For ordinary scalar sources sharing a fixed spatial basis, retained frame-equivalent growth does not depend on source count beyond one nominal anchor and one per pixel-dependent correction derivative per branch, as allowed by S2.7; (b) per-element sources preserve exact responses and use at most one additional frame equivalent per independently materialised source after frame reduction when factoring cannot eliminate it; report peak temporary allocations and runtime, not only retained storage. (c) Default limit 16 is enforced by preflight; explicitly configured 32/100 are allowed subject to correctness and available resources; none is silently approximated or downgraded; excessive resource requirements produce an actionable error, not silent loss of sources. No unmeasured absolute runtime target is imposed before baselining. |

## 12. Later capabilities (not Stage 1)

Each is a separate, explicit capability, implemented where a workflow needs it:

- **General quality-control flags and annotations (Q11):** a shared, extensible
  mechanism to attach QC findings and typed metadata to `BaseData`/`DataBundle`
  with origin module/step, target, check version, thresholds, severity and
  measured evidence, with a distinction between historical findings and
  whether a finding remains applicable after downstream transformations.
  Candidate checks include anisotropic scattering in 2D images, suspected
  background over-subtraction, and flux or transmission outside declared
  plausible bounds. This extends the Stage 1 flag-event provenance carrier
  without making these future QC checks part of Stage 1 activation.
- **Statistical lineages:** one measured array (background, empty cell,
  solvent) reused in several branches or broadcast over frames; removes
  `broadcast_statistics`.
- **Interpolated statistics:** correlation from many-to-many maps; removes
  `interpolated_statistics`.
- **Fit-input reuse:** partitioning a fit's covariance against the data it
  used; removes `fit_input_reuse`.
- **Geometry calibration sources:** distance, wavelength and pixel pitch, with
  per-pixel responses; includes the sensitivities deferred by R16 (rows 1–5).
  This package also includes uncertain incidence/exit-angle responses in
  `DetectorEfficiencyCorrection`, `AttenuatorPlateCorrection`, and
  `FlatPlateSelfAbsorptionCorrection`, and full geometry-dependent
  `PolarizationCorrection` responses (not a Stage 1 release gate).
- **Q-dependent standard uncertainties:** a certified or estimated reference curve with its
  own uncertainty per point and nontrivial cross-Q covariance, beyond the expressly declared common-scale approximations of S2.14 (Q6).
- **Optimised large per-element source processing:** reduce allocation and propagation overhead for acquisitions with many per-frame sources beyond the conservative S2.10 default; explicitly raising the configurable Stage 1 limit is permitted now, but high-performance execution of very large source counts is not a Stage 1 activation gate.
- **Primary-beam-flux stability characterisation and Q12 model review:** evaluate the planned overnight monitoring run, including time-dependent drift, measurement precision, correlations and the relationship between pre-exposure and exposure-averaged flux. Revisit the provisional common-fractional flux perturbation and quantify additional stability contributions if defensible. No result is presumed and the measurement campaign is not a Stage 1 activation gate.
- **Q resolution** (R19).
- **Attenuation-coefficient uncertainty assessment (Q4):** quantify credible uncertainty for tabulated or composition-derived μ (including input assumptions where applicable); until then label its uncertainty as unquantified, not zero.

Stage 1 MUST NOT preclude them: the source identity and anchor representation
are the ones these capabilities extend.

## 13. Documentation requirements

| Gate | Requirement |
| --- | --- |
| **S0-DOC** | Update `docs/data-model/uncertainty-propagation.md` with §4 exactly: the key table in both operand orders, the producer legacy fold, the `ValueError` contract, unquantified ≠ exact, and alias safety ≠ physical correlation. |
| **S1-DOC** | Regenerate the public guide from §§3, 5–9, with worked examples T1-01, T1-02, T1-03, T1-06 and T1-08, each with units; automatic IoSource fingerprint/read-selection identity and optional explicit bindings (S2.3–S2.5), including the documented HDF5 link-alias limitation, and the choice between derived and repetition routes (§6.4); default HDF5 `uncertainty_summary` fields with `note` attributes and default four-column ASCII/CSV with contrasting `sigma_stat` and `sigma_total`, their non-additivity, limitations, mandatory provenance sidecar and optional explicit three-column legacy compatibility (Q8); the reconstruction of `C` with its assumptions and the nuisance-parameter treatment (S3.6); the flags and what they mean for an analysis, including where to find the original raising module/step for a propagated flag and how `on_flag` works. Explain that quality-control annotations such as anisotropy or over-subtraction are separate future capabilities, not Stage 1 covariance warnings. Explain that `source_per_element` expresses many independent scalar realisations with shared per-element downstream effects, why the default limit is 16 (runtime/allocations), how to override it, and why a fallback to independent pixel statistics is invalid (Q10). Document Q12 explicitly: preserve per-frame flux-normalisation before averaging, state the common-fractional perturbation equation and its provisional paired-route assumptions, contrast it with the elementary-measurement route, and explain why the planned beam-flux stability experiment may change the assumed error model without changing the nominal estimator. Explain that GUM Type A/Type B classify **evaluation method**, not independent versus shared propagation structure (Q2); describe explicit reduction promotion and its limits. Cite the GUM and its supplements, HistFactory, Peelle's puzzle, Scipp and ESSreduce, stating what each establishes and where MoDaCor differs. |
| **CI** | Run the documentation's worked examples as tests. |

---

## Appendix A. Open questions for the maintainer

These are answered before the tasks that depend on them start. All twelve are decided (Appendix B, decisions 4–15); the entries record
each decision.

| ID | Question | Proposal |
| --- | --- | --- |
| Q1 (accepted 2026-11-08) | A step that is not source-aware receives responses (S2.21): raise, or fold them into an exported term with a flag? | **Decision:** raise before mutation, in-repo and external. Error identifies step ID, operand, source identity, and missing capability. Without received responses, a non-source-aware step proceeds normally. Do not fold into an exported term. |
| Q2 (accepted 2026-11-08) | Default role of size-1 operand uncertainties and explicit promotion of detector reductions (S2.10–S2.11a). | **Decision:** At external ingestion, size-1 uncertainties default to registered `source`, arrays to `statistical`, with explicit role overrides. Internally derived values preserve estimate and source semantics regardless of shape. Statistical variance of a reduced quantity used as a common factor is promoted explicitly once, not duplicated, and keeps source identity/provenance. For future MOUSE detector integration, use independent fixed-mask ROI/outside-ROI components and reconstruct the whole-image flux as their sum; defer generic overlapping-integral covariance and stochastic mask selection. Full preprocessing migration is not a Stage 1 release gate. Q3 and Q10 retain decisions on repetition treatment and source counts. |
| Q3 | Shared normalisation measurements (§6.4): derive transmission, flux and absorption thickness in the pipeline, use the repetition covariance, or both? Regularise the covariance of few repetitions? | **APPROVED 2026-11-08.** Both routes, distinct. Derivation from elementary measurements is preferred when possible; paired-repetition covariance is an alternative joint model for well-defined exchangeable repetitions, never an automatic extra contribution on top of analytical covariance. Preserve analytical Poisson and eligible empirical alternatives (within-bin and repetition SEM) through supported corrections and select compatible estimates explicitly at the appropriate downstream boundary, retaining signed shared-source responses separately. Each empirical estimate declares its physical variation basis, stage, assumptions and possible overlap with shared sources; no silent double counting. Preserve 2D early frame averaging; streaming per-pixel moments optional later; source stability is a planned independent characterisation. Keep the existing `BaseData` quantity model. No regularisation in Stage 1. |
| Q4 (accepted 2026-11-08) | The attenuation coefficient μ of an absorption-derived thickness. | **Decision:** When a credible σ for μ is supplied, represent it as a declared `attenuation_coefficient` source; if μ is calculated within MoDaCor and already has responses, preserve them. Otherwise use the nominal μ for calculations, mark it **"held fixed; uncertainty not quantified"** in the output (S3.5), and do not invent σ or imply that μ is exact. A quantitative study of attenuation-coefficient uncertainty is desirable later, but is not a Stage 1 activation prerequisite. |
| Q5 (accepted 2026-11-08) | Fit covariance (S2.13): absolute input σ, or scaled by reduced χ²? | **Decision:** default to absolute statistical input covariance, propagated through the sensitivity of the *actual* estimator; retain shared-source identity and full fitted-parameter covariance. Report reduced χ² as a diagnostic. Allow `residual_scaled` only as an explicitly justified noise-scale convention. Production differentiability checks are analytical-first (convergence, conditioning, Huber-threshold proximity), with targeted one-sided numerical validation only when needed; if reliable sensitivity cannot be established, raise with actionable diagnostics. Exhaustive directional refits and Monte Carlo belong in CI, not routine production. |
| Q6 (accepted 2026-11-08) | External standards (S2.14): one scale source, or Q-dependent? | **Decision:** Use an explicitly labelled scale approximation for SRM 3600: 2.31% (1σ) shared certified SAXS curve and 1.14% (1σ) physical-coupon-specific source, reproducing 2.58% combined standard uncertainty. The 6.25% expanded uncertainty (`k=2.423`) is not a 1σ input. Same-coupon independent calibrations share both reference terms; distinct coupons share only certified-curve term; reuse of one fitted calibration shares fit/measurement terms too. The legacy I22 non-SRM material gets one operator-estimated overall reference-scale source: a specific numerical 1σ value, not an unqualified 5–10% range, with estimate provenance and reference identity. Do not mislabel it certified; defer unknown Q-dependent covariance and flag its omission. |
| Q7 (accepted 2026-11-09) | Which corrections are source-aware in the first delivery (S2.20)? | **Decision:** five specialised corrections: `FlatPlateSelfAbsorptionCorrection`, `CapillarySelfAbsorptionCorrection`, `CapillarySampleContainerCorrection`, `DetectorEfficiencyCorrection`, `AttenuatorPlateCorrection`, including relevant scalar/material-attenuation loaders. Include the attenuator because its source propagation substantially overlaps with detector efficiency, even though it is not a high-priority scientific use case. Geometry-source sensitivities (including `CosAlpha`) and `PolarizationCorrection` are a separate later step. Unsupported source-bearing geometry/angle inputs MUST fail before mutation (Q1), not silently lose responses. All other Stage 1 steps preserve responses through `BaseData` operations or the applicable specialised contracts, or fail fast. End-to-end propagation audit of real MOUSE, SAXSess and I22 example workflows before activation. |
| Q8 (accepted 2026-11-09; HDF5 clarified during Q9) | Is the total field (S3.3) written by default? | **Decision:** Default HDF5 writes **both** derived summaries `sigma_stat` and `sigma_total` with descriptive `note` attributes, and retains all statistical alternatives and signed source responses separately; do not treat summaries as independent estimates. Other rich sinks may materialise total on request. Make **four columns** the default for 1D ASCII/CSV: coordinate, intensity/value, `sigma_stat`, and `sigma_total` (1σ). The deliberate visibility of both columns should direct readers to the documentation and mandatory shared-source sidecar; they are not independent uncertainties and the total is only a marginal. Three-column text is an explicit compatibility option, not the default. Unsupported/overlapping contributions must be qualified, never silently presented as a complete total. |
| Q9 (accepted 2026-11-09) | Source binding and lifetime (S2.3–S2.5). | **Decision:** The default is automatic physical-source identity for repeatable, unambiguous IoSource scalar reads using deterministic source-definition, read-selection and measurement-realisation evidence; explicit registry binding is the fallback/override for ambiguous references or external calibration standards. A definition checksum alone does not establish that live data are unchanged. Source replacement or changed selected measurements invalidates dependent results; immutable previously committed slices of an append-only HDF5 dataset may retain their identities. Do not attempt automatic resolution of aliases through different HDF5 hard/soft/external links; document this limitation and allow explicit binding when needed. Values that merely happen to match do not establish identity. Full live-file version management is deferred. |
| Q10 (accepted 2026-11-09) | Arrays of independent scalar measurements (per-frame flux, S2.10): one source per element, statistical, or the repetition route? | **Decision:** use exact `source_per_element` when each element is a separate shared physical measurement; retain **16 as a configurable default performance guardrail**, chiefly to bound expensive memory allocation/reallocation and runtime, not as a scientific limit. Higher counts are explicitly configurable. Preflight limit; never silently approximate or convert shared effects to independent pixel statistics. Benchmark allocation count/bytes, retained and peak memory, runtime and slowdown against flag-off for 2, 8, 16, 32 and 100 sources (T1-22). The repetition route is not a fallback without its assumptions. |
| Q11 (accepted 2026-11-09) | Detecting statistical reuse (§7); attributable flags and future quality-control metadata. | **Decision:** retain conservative possible-reuse flags, including documented false positives for independent pixel regions of one image; only declared frame-axis selections are precisely disambiguated. Do not implement general pixel-level statistical covariance in Stage 1. Every newly raised flag MUST carry the originating step ID, qualified module, operation, target and explanation; propagation retains that original attribution and deduplicates the event. Standalone `BaseData` operations attribute the operator with no invented step ID. Export both active codes and attributed flag events; `on_flag: error` names the raiser. Design this lightweight event carrier to be extensible to later general QC flags/metadata (anisotropy, over-subtraction, out-of-bounds transmission/flux), but defer QC modules and QC-validity propagation policy rather than making them a Stage 1 gate. |
| Q12 (accepted 2026-11-09) | MOUSE estimator and flux error model (§6.4): keep dividing each frame by its own flux? Which per-frame flux error model goes with the paired route? | **Decision:** Keep the existing `mean_i(I_i/F_i)` estimator; do not replace it with normalisation by mean flux. Under the justified paired-repetition covariance route, provisionally use the declared common-fractional response `g_Fi,s = F_i L_F,s / mean(F)`; this is not a unique consequence of covariance of means or a universal flux-measurement model. Use the elementary-measurement route when the relevant readout uncertainties and physical model are known; never automatically add overlapping sources or treat measured flux variation as measurement uncertainty. The maintainer plans an overnight primary-beam-flux monitoring run in the coming weeks to characterise drift, correlations and measurement uncertainty and revisit this assumption. This study is subsequent work, not a Stage 1 activation gate. |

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
4. **Default role of scalar uncertainties (maintainer, 2026-11-08):** Q2 accepted. External scalar ingestion defaults to a source response whose identity is verified automatically from IoSource provenance or bound explicitly when ambiguous (Q9); external arrays default to statistical estimates, with explicit role overrides. Internally derived scalars keep their existing semantics and can explicitly promote statistical reductions to shared sources when reused. Use a disjoint ROI/outside-ROI partition for later migrated MOUSE beam integration, and defer generic overlapping-integral covariance. Source identities/provenance persist; no double counting (S2.10–S2.11a).
5. **Q1: non-source-aware steps (maintainer, 2026-11-08).** Adopt fail-fast preflight only when shared-source responses actually reach the step (S2.21). Raise before mutation, identifying the step ID, affected operand, source identity, and missing propagation capability. A step receiving no responses operates normally even if it does not implement response propagation. Folding responses into an approximate exported uncertainty is not allowed.
6. **Q3: analytical and empirical routes (maintainer, 2026-11-08).** Approve separate propagation of competing analytical/empirical statistical estimates and signed common-source responses; empirical estimator provenance MUST identify the actual physical variability and possible overlap with represented shared sources. Prefer elementary-measurement propagation for flux/transmission/thickness; permit repetition-derived joint covariance as an alternative under documented exchangeability and independence assumptions, without double counting analytical counting variance. Preserve early frame averaging to 2D and the existing `BaseData` model for intensities and coordinates. Streaming per-pixel moments and full geometry responses are later capabilities, not Stage 1 gates. Source-stability characterisation for pre-exposure flux remains a planned experimental assessment. No covariance regularisation. See S1.9–S1.10, S2.12, §6.4, and T1-15b.

7. **Q4: attenuation coefficient uncertainty (maintainer, 2026-11-08).** Accept the pragmatic policy. For absorption-derived thickness, retain any source responses already on a derived μ; otherwise declare an `attenuation_coefficient` source when a defensible value and σ are supplied. Where none is available, use μ at its nominal value while recording "held fixed; uncertainty not quantified" in exported provenance. Do not assign an arbitrary σ or describe the quantity as exact. Characterising the uncertainty of tabulated/composition-derived μ is a future assessment and not a Stage 1 release gate.

8. **Q5: fitted parameter covariance (maintainer, 2026-11-08).** Approve absolute input uncertainty as the default rather than automatic reduced-χ² rescaling. Retain the diagnostic reduced χ², explicit `residual_scaled` option only for an appropriately justified noise-scale model, and shared-source response propagation plus full covariance through the actual `FindScaleFactor1D` estimator. Adopt analytical-first validation of convergence, derivative-system conditioning, and nonsmooth Huber thresholds; reserve selective one-sided refit checks for suspect cases and systematic refit/Monte Carlo validation for CI. If a reliable sensitivity cannot be established, raise with the fit ID and implicated points/directions; ordinary production fits must not require exhaustive input-direction refits.

9. **Q6: external standards and reference calibration (maintainer, 2026-11-08).** Approve separate scale-like SRM 3600 sources from the reported SAXS uncertainty budget: 2.31% common certified-curve and 1.14% physical-coupon-specific (both standard uncertainties), rather than using the 6.25% expanded uncertainty as 1σ. Distinguish physically identical coupons from different coupons and reuse of one calibration result from independent fits. For I22 older non-SRM glassy carbon, permit one documented operator-estimated global scale uncertainty associated with the particular reference curve; convert the approximate 5–10% judgement into an explicit 1σ assumption before calculations. Preserve estimator/certificate provenance and document that a scalar scale approximation is not a full Q-dependent reference covariance. See S2.4, S2.14, T1-08.

10. **Q7: specialised source-aware corrections (maintainer, 2026-11-09).**
    Include five explicit correction modules in Stage 1:
    `FlatPlateSelfAbsorptionCorrection`, `CapillarySelfAbsorptionCorrection`,
    `CapillarySampleContainerCorrection`, `DetectorEfficiencyCorrection`, and
    `AttenuatorPlateCorrection`, along with their relevant scalar-loading and
    material-attenuation helpers. The last two share attenuation logic; retain
    correct signed derivatives and account for `apply_as` where applicable.
    Geometry/angle responses, including those required by `PolarizationCorrection`,
    belong to the later geometry package. No geometry-bearing source may be
    silently discarded; unsupported inputs trigger Q1 preflight before mutation.
    General Stage 1 arithmetic and reductions remain source-aware as already
    specified. Audit real MOUSE, SAXSess and I22 workflows end-to-end before
    activation; see S2.20–S2.21, §10, T1-04b and T1-20.


11. **Q8: default uncertainty export (maintainer, 2026-11-09).** Keep
    separately stored statistical estimates and signed shared-source responses
    as the authoritative uncertainty representation. For default 1D ASCII/CSV,
    write four headed columns (`Q`, `I`, `sigma_stat`, `sigma_total`), using
    matching coordinate/value names for other 1D measurements. Show both 1σ
    estimates to encourage readers to consult the uncertainty documentation;
    neither add the two columns nor infer point-to-point independence from
    the marginal total. A source/provenance sidecar is mandatory for the text
    sink. Keep an explicit three-column legacy option; other genuine
    single-field formats default to statistical uncertainty. Default HDF5 writes
    both model-based derived `sigma_stat` and `sigma_total` summaries, with
    `note` attributes and explicit non-independent semantics, while preserving
    all alternative estimators and source responses. Materialised total in
    other rich formats remains optional. Disclose omitted correlations and
    unquantified inputs, and do not silently publish a total requiring
    unsupported statistical/source independence; see S3.3–S3.6 and T1-17–18.

12. **Q9: automatic IoSource identity with explicit override (maintainer, 2026-11-09).**
    Approve a deterministic source-definition fingerprint (loader/resource/
    relevant settings), a read fingerprint (value/σ references and exact slice),
    and evidence for the actual measurement realisation. Reuse UIDs only for
    verified identical physical measurements, not for matching numbers alone.
    A changed source definition, new selected realisation or changed scalar
    value/σ invalidates the affected processing results; previous immutable
    HDF5 slices can remain valid when an append-only acquisition grows. Where
    provenance is insufficient, require explicit binding or recomputation.
    HDF5 soft/hard/external-link aliases to the same dataset and source aliases
    need not be automatically resolved: document that limitation and provide
    explicit identity binding as a user-controlled remedy rather than adding
    complex HDF object-identity logic. Stage 1 includes minimal identity and
    invalidation checks, not comprehensive live-file version tracking. This
    also confirms the Q8 HDF5 clarification: materialise derived `sigma_stat`
    and `sigma_total` summaries with `note` attributes by default, retaining
    all separate estimators and source responses (§8; T1-17–18).

13. **Q10: per-element source count and performance (maintainer, 2026-11-09).**
    Approve explicit `source_per_element` for genuinely independent scalar
    measurements that each induce shared responses over their associated data.
    Retain a configurable default limit of 16 to control the cost of repeated
    full-array processing, allocation and reallocation, not because 16 is a
    scientific limit. Higher limits (including 32 or 100) may be configured
    deliberately. Exceeding the configured count fails preflight with a clear
    diagnostic; under no circumstances may the implementation silently merge,
    approximate, drop, or turn such responses into independent per-pixel
    statistics. Reuse mathematically exact anchors and avoid needless dense
    materialisation. Add a representative Eiger2 4M performance benchmark for
    source counts 2, 8, 16, 32 and 100, covering elapsed time, materialisation
    count and bytes, retained memory, peak temporary allocations and overhead
    compared with the same source-disabled pipeline. The repetition-covariance
    route remains independently conditioned on its physical assumptions and
    must not be selected merely to evade the performance guardrail (S2.10,
    T1-22). Large-scale optimisations remain later work.

14. **Q11: conservative statistical-reuse detection and attributable flags (maintainer, 2026-11-09).**
    Approve the conservative original-measurement and original-frame-selection
    mechanism of §7, accepting documented false positives for separate pixel
    regions when Stage 1 cannot prove independence. All flags emitted in
    Stage 1 carry structured provenance naming the original ProcessStep ID,
    qualified module, operation, affected data target and a concise reason;
    standalone `BaseData` calls identify their operator without inventing a
    step. Propagating, copying, reducing or combining data preserves and
    deduplicates the event rather than replacing its source with the latest
    module. Round-trip/export retains both unique flag codes and these event
    records; strict error mode names the actual raiser (T1-16b). Treat this
    as a foundation for later QC and general metadata annotations, not a
    mandate to build QC algorithms during Stage 1. Future examples include
    anisotropy, over-subtraction, and implausible transmission or flux; QC
    findings will need their own applicability rules after transformations,
    separate from correlation-model limitations.

15. **Q12: per-frame MOUSE flux normalisation and provisional source perturbation (maintainer, 2026-11-09).** Preserve nominal normalisation of each frame by its own flux before the mean. For the paired-repetition covariance route only, and with its eligibility assumptions satisfied, declare the common fractional response `g_{F_i,s} = (F_i / mean(F)) L_{F,s}`, retaining signed source identities and the provenance of this model assumption. This is a pragmatic provisional reconstruction of a per-frame response from covariance-of-means information, not a measured independent flux error. Keep the elementary per-frame readout route and Q10 limit when physical measurement errors are known; prevent covariance double counting and label unquantified stability separately. The maintainer plans an overnight primary-beam-flux stability run in the coming weeks to assess drift, autocorrelation and the relation between pre-exposure measurement and exposure-averaged flux. Reassessment awaits those data and is explicitly not a Stage 1 release prerequisite. See §6.4, T1-15c and §12.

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
