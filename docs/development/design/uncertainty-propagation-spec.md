# MoDaCor uncertainty propagation: normative specification, Stages 0 and 1

| | |
| --- | --- |
| **Version** | 2.4-draft, 2026-11-08 (revised after the reviews of 2.0-draft to 2.3-draft) |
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
| `source` | Turn it into a declared source bound to a registry entry (S2.3, S2.10) and remove it from the estimates. |
| undeclared | The Stage 0 legacy fold (R0.4), with the flag `legacy_fold` (§7). |

No transition may expose a mixed mapping.

## 6. Stage 1: shared scalar sources

### 6.1 Sources and identity

| ID | Requirement |
| --- | --- |
| S2.1 | A source is one standardised latent variable `z_s` (mean 0, standard deviation 1) with an identity `(uid, label, created_by)`, `uid` a UUID string, and metadata: `kind ∈ {thickness, transmission, flux, exposure_time, calibration, attenuation_coefficient, beam_measurement, fit_parameter, other}`, `origin ∈ {declared, repetition_covariance, fit, external}`, an optional qualified `external_reference` (S2.4), and its **loadings**: each quantity that responds to `z_s` directly, with the quantity's name, value, units and response. A declared source has one loading, its σ. A factorised source (S2.12, S2.13) has one loading per quantity of the factorisation, each in that quantity's units. |
| S2.2 | Identities are issued per realisation (P2), never from a storage path, key name, shape or broadcast pattern. A new realisation is created only by: a registry entry (S2.3), once per run; a repetition-covariance reduction (S2.12) or a fit (S2.13), once per factor column; an external reference (S2.4). |
| S2.3 | **Binding.** Declared sources are listed once in the pipeline's source registry (`uncertainty.sources`, §9), with their kind, label and optional external reference. A step binds an operand's source-role uncertainty key to an entry by name: `<operand>_source_id` when the operand has one such key, `<operand>_source_ids: {<uncertainty key>: <registry name>}` when it has several; giving both, or leaving a source-role key unbound, raises. Every binding to one entry receives the same identity. The step still loads the value and σ from its `IoSource` keys; each binding MUST agree with the entry's recorded value and σ within `rtol=1e-12`, or it raises. Values computed in the pipeline (derived scalars, fit results) carry their responses on a `BaseData` in `ProcessingData`; steps that use them read that entry (S2.11), never a reloaded copy. Under Stage 1 a size-1 operand with uncertainties and no binding raises, unless its role is `statistical` (Q9). The parser warns when two bindings, or unbound operands, load σ from the same `IoSource` path; this is a diagnostic, not an identity rule. |
| S2.4 | **External identity.** An external reference is qualified: the standard, the certified quantity, its certified value with σ and units, and the certificate version. Its `uid` is a UUID5 of the canonical qualified reference, so independent runs agree; a supplied `uid` overrides it. Results imported from an earlier run (a calibration factor with its source table) keep their `uid`s. Two sources with the same `uid` conflict only when their physical metadata (kind, qualified reference, value, σ, units) differ; run-local labels and `created_by` do not conflict. |
| S2.5 | **Source table and reruns.** Each run keeps a table of every source issued or referenced, and the table is exported (§8). Within a run, conflicting physical metadata for one `uid` raises. A registry entry's realisation is identified by its physical metadata together with the loaded value and σ. On a partial rerun, an entry whose realisation is unchanged keeps its `uid`. An entry whose loaded value or σ changed is a **new measurement**: it receives a new `uid`, and every step that depends on it is invalidated through the policy identity of the reused results. |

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
| S2.10 | **Declared** | A size-1 operand bound to a registry entry (S2.3) has the response `+σ`, and its σ is no longer an estimate (P3). An array-valued operand's uncertainties are statistical by default. An array of independent scalar measurements (a per-frame flux) MAY be declared `source_per_element`: one source per element, up to a configured limit (Q10). |
| S2.11 | **Derived** | Arithmetic between scalars that carry responses produces a derived scalar with the exact first-order responses of §6.5. The elementary measurements are loaded from `IoSource`s; the derived values flow through `ProcessingData` to the steps that use them, which accept a processing-data operand for that purpose (§6.4). |
| S2.12 | **Repetition covariance** | A joint reduction over a declared repetition axis of `m` scalar quantities measured in the same `n` repetitions produces their means and factorised sources. It requires `n ≥ 2` and finite values. Only repetitions in which every quantity is valid are used; the selection is recorded, and there is no pairwise deletion. The covariance of the means is `C = Σ_i (x_i − x̄)(x_i − x̄)ᵀ / (n(n − 1))`. This assumes the repetitions are uncorrelated given the shared sources: a fluctuation common to all repetitions does not appear in their scatter, and must be represented by sources of its own. **Factorisation:** quantities with zero variance are removed first; if none remain, there are no sources. With `D = diag(√diag C)` over the remaining quantities and `D⁻¹ C D⁻¹ = V Λ Vᵀ`, negative eigenvalues below `−rank_tol · λ_max` (default `rank_tol = 1e-10`) raise; then eigenvalues below `rank_tol · λ_max` are dropped. The factor is `L = D V Λ^½`, with zero loading rows restored for the removed quantities. Each column of `L` is one source; the response of quantity `k` to source `j` is `L_kj`, in the units of `k`. There are at most `min(m, n − 1)` sources. The quantities' own SEMs are not kept as estimates (P3). **Responses already on the inputs**, to sources constant over the repetitions (a container transmission, μ), are carried to the means by the linear contraction of S2.18 and are not counted again in `C`. The source metadata records `n`, the selection, the `ddof`, `rank_tol` and the discarded standardised variance. |
| S2.13 | **Fit** | A fit of parameters `p` to inputs `u` (the reference and working values) is treated as the estimator it is. The estimator is defined by the stationarity condition `F(p, u) = 0` of its actual objective: loss, weights (including weights that depend on the parameters or on the observed values, as in the lognormal fit) and model. Its sensitivity is `S = ∂p/∂u = −(∂F/∂p)⁻¹ ∂F/∂u` at the converged parameters. This includes the residual-curvature and design terms; the frozen-Jacobian form `−(JᵀJ)⁻¹Jᵀ g` is not sufficient when residuals are nonzero or a source changes the design. **(a) Statistical:** the parameter covariance is `S diag(v_stat) Sᵀ`, from the statistical estimates of the inputs, with absolute σ (Q5). `fit_covariance: residual_scaled` multiplies it by the reduced χ², which is always recorded. The covariance is factorised as in S2.12 into new sources with `origin = fit`. **(b) Inherited:** for every source on the inputs, the parameter response is `S g_u,s`, so the source keeps its identity through the fit and through every application of the parameters. **(c) No double counting:** responses never enter the weights, and the inputs' statistics are counted only in (a). **Conditions:** `S` exists only where the estimator is differentiable at the converged solution, `∂F/∂p` is nonsingular and the fit has converged. The `huber` loss is differentiable, but its second derivative jumps at the threshold; when a weighted residual lies there, the estimator itself is not differentiable. Its left and right derivatives then differ, and a central difference returns their mean, which is no derivative. The check covers every direction that enters the result: the inherited source directions, and the statistical input directions that contribute to the covariance. A common shift of all inputs can be smooth while a single observation at the threshold is not. An equivalent analytic check is allowed, so production fits need not refit every observation; for example, it can confirm that no weighted residual lies within the perturbation range of a threshold. Numerical checks compare one-sided differences with each other and with `S`, using relative and scale-aware absolute tolerances (so that responses near zero are handled), and require stable agreement over successive step halvings, above the solver's numerical noise. When the check cannot establish a stable sensitivity, the fit raises, naming the fit and the points concerned, rather than reporting one signed response. A fit near a threshold that passes the check is accepted. SR7a fixes and documents the steps, tolerances and stopping limits, with tests under changes of units and parameter scale. A rank-deficient fit raises. `S` MAY be computed analytically or by refitting, validated against the other method in tests. `S diag(v_stat) Sᵀ` is the first-order covariance from absolute input noise, not a finite-sample robust covariance. Fit results expose the parameter order, `S` restricted to the declared sources, and the full covariance. |
| S2.14 | **External standard** | A calibration factor measured on a primary or secondary standard carries the standard's certified scale uncertainty as one source with a qualified external reference (S2.4). This applies only where the certificate states a common scale component; a Q-dependent certified uncertainty is not turned into one scale source (§12). The factor also carries the standard measurement's own sources, inherited through the fit (S2.13 b), and the fit's own sources (S2.13 a). Samples calibrated with one calibration result share all of these sources. Samples calibrated with separate measurements of the same standard share only the certified source. |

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

**In the MOUSE example data** (batch 2, configuration 123):

- **How the stored values were computed.** The stored transmission is `T = c F_s / F_0`, with `c = 1.0046043`. The stored absorption thickness is `−ln(T / T_c) / μ`, with `T_c = 0.923975` (the mean transmission of the background measurement) and `μ = overall_mu`; it reproduces to about `2.3e−7` (the precision of the stored values, not a test tolerance).
- **Correlations over the five repetitions:** F_0 and `T` −0.9983; F_0 and `d` +0.9982; `T` and `d` −0.999999.
- **Relative uncertainty of `1/(F · T · d)`, to first order** from the covariance of the means: 0.3620 %, against 0.4155 % with the off-diagonal terms removed. The SEM of the five per-repetition values of `1/(F · T · d)` is 0.3626 %.
- **Transmission factor of `Y`:** 0.912 at `T_s = 0.5927`; treating `T` and `d` as independent gives 2.16. `T_c` is shared with the background branch's transmission normalisation.
- **SEM convention.** The stored SEMs use the population standard deviation (`ddof = 0`); Stage 1 uses `ddof = 1`.
- **Flux is per frame.** The pipeline divides by the per-frame flux before averaging frames. Stage 1 keeps this estimator (Q12): normalising by the mean flux instead changes nominal intensities by 0.012 % in the median bin and up to 5.6 % in weak bins.
  - **The paired route** uses the per-repetition flux as one of its quantities. It attaches the flux factor loadings to the per-frame flux as a common fractional perturbation, `g_Fi = F_i L_F / mean(F)`. This is an assumption, because the covariance of the repetition means does not determine the per-frame error model: additive or independent per-frame errors with the same `Var(mean F)` give different output variances. Here the per-frame flux spread is about −0.66 % to +0.57 % around its mean, so the models differ little; the pipeline documentation states the assumption.
  - **The exported SEM and the flux sources.** The SEM that MOUSE exports comes from `IndexedAverager`: the scatter of pixels within each azimuthal bin, after frame averaging. It describes residual pixel variation conditional on the normalisation; a common factor rescales it, but it does not estimate the extra variance of the bin mean caused by an uncertain common flux scale. The model treats those residual errors as independent of the flux sources, so adding the flux sources does not count that variance twice.

### 6.5 Propagation rules

`f_A`, `f_B` and `f'` are partial derivatives; `w_i` are fixed coefficients.

| ID | Operation | Responses |
| --- | --- | --- |
| S2.15 | Binary `R = f(A, B)`, including broadcasting | `g_R,s = f_A g_A,s + f_B g_B,s` for every source in either operand. The same source on both sides adds with its sign. |
| S2.16 | Unary `y = f(x)` | `g ← f'(x) g`, signed. |
| S2.17 | Unit conversion | scaled with the signal. |
| S2.18 | Weighted mean, sum or integral with fixed coefficients | `g ← Σ w_i g_i / Σ w_i` (without the denominator for sums and integrals). This is a separate linear contraction. It uses the same effective coefficients, masks, denominators, sorting and duplicate-coordinate handling as the statistical kernel. Signed responses never pass through a quadrature kernel. |
| S2.19 | Indexing, concatenation and fixed linear maps, including interpolation and duplicate-coordinate collapse | the same map is applied to each response; a missing source contributes zero. Output points that the step masks or invalidates in the signal are masked the same way in every response. This is exact for responses; the statistical part of a many-to-many map is flagged (§7). |
| S2.20 | A correction that uses a source quantity again (self-absorption from the transmission; corrections from the attenuation coefficient) | The step MUST provide the signed derivative of its factor with respect to each such quantity, and add the chain-rule response to that quantity's sources. Parameter-loading helpers (the successors of `scalar_components`) return the responses together with the value. A step that already combines several derivative paths (`CapillarySampleContainerCorrection`) adapts that combined derivative rather than adding its paths again. Such steps are listed as source-aware (§10). |
| S2.21 | A step that is not source-aware and receives responses | It raises before any mutation, naming the step and the sources (Q1). The check runs before `calculate()`, from the step's validated operand declarations, registry bindings and processing reads; the response-aware loader raises as a backstop. A step whose contract does not expose its operand use is rejected under Stage 1. It MUST NOT drop them silently (P1). A step is source-aware when every computation on response-bearing inputs goes through `BaseData` operations or implements S2.20. |

Statistical estimates follow §5 and Stage 0 in every row.

## 7. Correlations Stage 1 does not handle

Every `BaseData` carries a set of flags. They propagate as a union through
every operation and are written to every output. Flags are informational; the
pipeline setting `uncertainty.on_flag: warn | error` decides whether a new flag
raises.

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
  source (P3) stops being an active dependency.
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
| `legacy_fold` | The undeclared producer transition of §5.4. | A global term was folded as an independent component. |

## 8. Export

| ID | Requirement |
| --- | --- |
| S3.1 | **Statistical uncertainty.** The selected estimate (S1.8) is written as the statistical uncertainty, with its name and target. |
| S3.2 | **Responses and source table.** Every output stores each source's response as a signed array, written one source (or one chunk of a source) at a time; `G` is never assembled whole. It also stores the source table (S2.5): uid, label, kind and origin; the qualified external reference; the loadings, with the relative σ for multiplicative quantities; the factorisation metadata of factorised sources (S2.12); and, for fit sources, the covariance convention and the reduced χ² (S2.13). |
| S3.3 | **Total, optional.** A combined `sqrt(σ_stat² + Σ_s g_s²)` MAY be written as a separately named convenience field. It never replaces the statistical field. When flags are present, its metadata states that it excludes the flagged correlations. |
| S3.4 | **Single-field formats** (three-column ASCII, a future NXcanSAS `Idev`) write the statistical uncertainty by default (`uncertainty.single_field_policy: statistical`); `total` is the alternative. The responses, the source table and the flags go into the format's metadata where it can hold arrays, or into a consistently named side file. A sink that can store neither raises. |
| S3.5 | **Flags and provenance.** Outputs carry the flags (§7), the source table, the list of quantities held fixed with unquantified uncertainty (Q4), the `uncertainty.*` configuration and the MoDaCor version and commit. |
| S3.6 | **Documentation.** The output documentation shows how to rebuild `C = diag(σ_stat²) + G Gᵀ`, and states its assumptions: independent statistical elements, standardised independent sources, independence between the two parts, and no flags. It also shows how to treat multiplicative sources as nuisance parameters (a relative scale with its σ) in fits. |
| S3.7 | Visualisation payloads are not data outputs; S3.2–S3.5 do not apply to them. |

## 9. Configuration

Pipeline level:

```yaml
uncertainty:
  stage1: false                        # feature flag until activation (§10)
  export_estimate:                     # S1.8: measurand -> estimate name
    intensity: Poisson
  single_field_policy: statistical     # | total
  on_flag: warn                        # | error
  sources:                             # S2.3: registry of declared sources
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
| `<operand>_source_id: <registry name>`, or `<operand>_source_ids: {<key>: <registry name>}` | steps taking `<operand>_uncertainties_sources` | binds the operand's source-role keys to declared sources (S2.3) |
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
to tests only. Every in-repo step that can receive responses is source-aware
(S2.21) at activation.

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
| T1-05 | Sample and background branches with their own flux, time and transmission sources, and a container transmission shared with the sample thickness; subtracted in 2D, then azimuthally averaged | per-source responses equal the oracle; retained buffers within the T1-22 budget |
| T1-06 | Repetition covariance (S2.12): three quantities over five repetitions, rank one and full rank, with inherited responses to a constant source on one quantity; edge cases `n = 1`, a non-finite value, one and all zero-variance quantities, a materially negative and a tiny negative eigenvalue, a covariance near the rank cut-off | one source and three sources; `L Lᵀ` equals the explicitly truncated covariance (rtol 1e-12), and the discarded standardised variance is within the declared `rank_tol` bound; the inherited responses reach the means unchanged and are not counted in `C`; the edge cases raise, drop, restore zero rows or clip as specified. On MOUSE batch 2 configuration 123, `1/(F · T · d)` has relative σ 0.3620 % (0.4155 % without off-diagonal terms); the metadata records `n`, the selection, `ddof`, `rank_tol` and the discarded variance |
| T1-07 | `FindScaleFactor1D`: the `normal` model with scale and background, nonzero residuals, `linear` and `huber` losses, sources on both the reference and the working curve; the `lognormal` model; `huber` with stable inliers and outliers, a residual exactly at the threshold reached by a single-observation direction only, and one near it; changed units and parameter scale; a rank-deficient fit | (a) the fit sources reproduce `S diag(v_stat) Sᵀ` (rtol 1e-12), `residual_scaled` multiplies it by the reduced χ²; (b) each inherited source keeps its identity, and its parameter response equals one-sided refits (rtol 1e-6), also after applying the parameters to another sample; for `lognormal`, including its data-dependent weights; (c) at the threshold, including when only a statistical input direction is non-differentiable, the fit raises; the near-threshold case passes after step reduction or raises with the points named, never reporting a central-difference mean; results are invariant under the unit and scale changes; the rank-deficient fit raises; (d) applied to its own input data, or to a copy made before the fit, the flag `fit_input_reuse` |
| T1-08 | Two samples calibrated with one calibration result; two samples calibrated with separate measurements of the same standard, in separately serialised runs | first case: every calibration source shared, cancelling in their ratio; second case: only the certified source shared, with the same `uid` in both runs |
| T1-09 | Reductions, indexing, concatenation, interpolation and duplicate-coordinate collapse of responses | equal to the same linear map applied to the oracle's responses (rtol 1e-12); masked or invalid output points masked in every response. Statistical covariance after interpolation is not tested here (flagged) |
| T1-10 | Binding (S2.3–S2.5): two steps bound to one registry entry; an operand with two source-role keys bound per key, and one left unbound; an unbound size-1 operand; a conflicting value; a partial rerun with an unchanged and with a changed measurement; an external reference in two runs with different labels | one `uid`; two `uid`s, and a raise; raises; raises; `uid` kept, and a new `uid` with the dependent steps invalidated; the same UUID5, no conflict |

**Semantics:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-11 | Scatter STD from `ReduceDimensionality` and `IndexedAverager` | stored in `spreads`, never selectable or exported as an uncertainty |
| T1-12 | `{Poisson: 10, SEM: 15} − {Poisson: 7}` under `alternatives` | SEM 16.55 with `filled_from`; two differing sets without `fill` raise |
| T1-13 | The same component folded twice into one estimate | `ValueError` |
| T1-14 | `CombineUncertainties` on alternatives; `CombineUncertaintiesMax` on components or mismatched targets | both raise |
| T1-15 | Producer transitions: the four roles of §5.4, including the wildcard already on the working signal | as tabulated; never a mixed mapping |

**Flags, export and validation:**

| ID | Test | Expected |
| --- | --- | --- |
| T1-16 | Flags: one background frame subtracted from a frame stack; `a − a` and a recombined copy; repeated indices of one measurement combined; an interpolated copy subtracted from its own measurement; an interpolated background; overlapping frame selections. Paths that MUST NOT flag: a copy made before Poisson estimation, an unquantified flatfield, a quantity turned into a source, the internal branches of the two-branch interpolation (identity and zero-weight cases), a difference of disjoint frames, composed indexing (`a[::2][1]` against `a[1]`), a squeezed frame, a pixel reduction of one frame against another frame. Documented conservative cases: two disjoint pixel slices of one image; frame selections on a layout without a declared frame axis | `broadcast_statistics`, `reused_statistics`, `interpolated_statistics`; propagated by union; written to the output; `on_flag: error` raises; no flag on the listed paths; `reused_statistics` on the conservative cases |
| T1-17 | Export round trip: (a) HDF, Tiled and buffer sinks; (b) the CSV sink with its side file | statistical field, responses, source table and flags identical after reading back; `C` rebuilt from them equals the oracle (rtol 1e-12); responses written one at a time. Visualisation payloads are excluded (S3.7) |
| T1-18 | Single-field export | statistical σ by default, `total` on request with its flag qualification; responses, source table and flags in the metadata or side file |
| T1-19 | A step that is not source-aware receiving responses | raises before mutation, naming the step and the sources |
| T1-20 | Absolute-intensity workflows (MOUSE, SAXSess, I22 SAXS) with their declared sources | nominal values of the converted pipeline identical with the flag off and on (rtol 1e-12); the statistical uncertainty equals a statistical-only reference computed with the same nominal calculation (rtol 1e-12); responses equal the oracle; Monte Carlo agreement within 4 standard errors plus 0.5 %. The migration from the P2 baseline (re-derived quantities, unrounded inputs) is reported per instrument with its documented differences, not tested at 1e-12 |
| T1-21 | Operando workflows (frames kept separate) and a frame difference | per-frame results as the baseline; `broadcast_statistics` where a background is broadcast; no `reused_statistics` for the difference of disjoint frames |
| T1-22 | Memory on a representative Eiger2 4M absolute-intensity pipeline, counted in frame-equivalent bytes (retained bytes behind views and broadcasts, divided by one frame's size) | (a) scalar sources sharing a fixed spatial basis, with 2, 8 and 32 sources: at most the flag-off count plus, per branch, one nominal anchor and one per pixel-dependent derivative of a source-aware correction, with no growth with the number of sources; (b) per-element sources (S2.10): at most one additional frame equivalent per such source after a reduction across the frames, within the Q10 limit; peak temporaries reported for both |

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
- **Q-dependent standard uncertainties:** a certified reference curve with its
  own uncertainty per point, beyond the common scale source of S2.14.
- **Large per-element source arrays:** per-frame sources beyond the limit of
  S2.10, for example in operando series.
- **Q resolution** (R19).

Stage 1 MUST NOT preclude them: the source identity and anchor representation
are the ones these capabilities extend.

## 13. Documentation requirements

| Gate | Requirement |
| --- | --- |
| **S0-DOC** | Update `docs/data-model/uncertainty-propagation.md` with §4 exactly: the key table in both operand orders, the producer legacy fold, the `ValueError` contract, unquantified ≠ exact, and alias safety ≠ physical correlation. |
| **S1-DOC** | Regenerate the public guide from §§3, 5–9, with worked examples T1-01, T1-02, T1-03, T1-06 and T1-08, each with units; source binding (S2.3) and the choice between derived and repetition routes (§6.4); the reconstruction of `C` with its assumptions and the nuisance-parameter treatment (S3.6); the flags and what they mean for an analysis. Cite the GUM and its supplements, HistFactory, Peelle's puzzle, Scipp and ESSreduce, stating what each establishes and where MoDaCor differs. |
| **CI** | Run the documentation's worked examples as tests. |

---

## Appendix A. Open questions for the maintainer

These are answered before the tasks that depend on them start. The proposals
of version 2.4-draft take the reviews of 2.0-draft to 2.3-draft into account.

| ID | Question | Proposal |
| --- | --- | --- |
| Q1 | A step that is not source-aware receives responses (S2.21): raise, or fold them into an exported term with a flag? | Raise, in-repo and external, through the preflight of S2.21. A fold would mix shared and statistical terms again, against P3. |
| Q2 | Default role of a size-1 operand's uncertainty (S2.10). | `source`, with a registry binding (Q9); array-valued operands `statistical`; overrides through `<operand>_uncertainties_roles`. Shape cannot tell whether a quantity is shared, so the documentation states the default and the examples declare roles explicitly. |
| Q3 | Shared normalisation measurements (§6.4): derive transmission, flux and absorption thickness in the pipeline, use the repetition covariance, or both? Regularise the covariance of few repetitions? | Both routes, distinct. Derivation in the pipeline is preferred where the measurement equation and the elementary uncertainties are known. The repetition route assumes repetitions uncorrelated given the shared sources; fluctuations common to all repetitions are separate sources. No regularisation in the first delivery. |
| Q4 | The attenuation coefficient μ of an absorption-derived thickness. | A declared `attenuation_coefficient` source when the sample metadata provides σ. Otherwise μ is "held fixed; uncertainty not quantified", recorded in the output (S3.5). |
| Q5 | Fit covariance (S2.13): absolute input σ, or scaled by the reduced χ² (current `FindScaleFactor1D` behaviour)? | Absolute, through the estimator's own sensitivity `S`, for the `normal` model with every loss (SAXSess uses `huber`) and for the `lognormal` model (I22); raising where the check cannot establish a stable sensitivity (S2.13); the reduced χ² recorded; `residual_scaled` as an explicit option. Today's scaling drives the parameter σ to about `1e−15` on a perfect fit with nonzero input σ. |
| Q6 | External standards (S2.14): one scale source, or Q-dependent? | One scale source, only where the certificate states a common scale component; Q-dependent certified uncertainties are a later capability (§12). |
| Q7 | Which corrections are source-aware in the first delivery (S2.20)? | `FlatPlateSelfAbsorptionCorrection`, `CapillarySelfAbsorptionCorrection` and `CapillarySampleContainerCorrection`, with the parameter-loading helpers they use. Every other step is source-aware through `BaseData` arithmetic or raises (S2.21). |
| Q8 | Is the total field (S3.3) written by default? | No; only on request, with its flag qualification. |
| Q9 | Source binding and lifetime (S2.3–S2.5). | A pipeline-level registry with per-key bindings; unbound source-role operands raise, because a silent step-local source would double-count a quantity loaded in two steps; changed measurements get new identities on reruns; conflicts are judged on physical metadata only. |
| Q10 | Arrays of independent scalar measurements (per-frame flux, S2.10): one source per element, statistical, or the repetition route? | `source_per_element` up to a configured limit, 16 by default. The limit is an operational choice; the memory cost is one frame equivalent per source after a reduction across frames (T1-22 b). The repetition route is the alternative only where its assumption holds. |
| Q11 | Detecting statistical reuse (§7). | Lightweight tags with measurement identity, active statistical dependencies (with frame selections in original coordinates, for declared frame stacks) and provenance kept apart; conservative possible-reuse diagnostics; correction is the later lineage capability. |
| Q12 | MOUSE estimator and flux error model (§6.4): keep dividing each frame by its own flux? Which per-frame flux error model goes with the paired route? | Keep the per-frame normalisation, so nominal intensities stay unchanged; changing the estimator is a separate scientific decision. Use a common fractional flux perturbation as the declared, documented assumption. |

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
4. **Default role of scalar uncertainties** (S2.10): pending Q2.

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
