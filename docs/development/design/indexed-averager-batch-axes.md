# Batch axes in `IndexedAverager`, and periodic coordinates

Status: agreed by the maintainer on 29 December 2026; milestone 1 implemented, milestones 2–7 not

## Summary

`IndexedAverager` reduces every point of its input, frame axes included, into
one profile. Frame-quality checks and SEC-SAXS need one profile per frame. This
record sets out:

1. an optional `preserve_batch_axes` argument on the generic `IndexedAverager`,
   which reduces each batch item (frame) separately onto one shared bin grid;
2. a faster grouping kernel in `models.reduction`, which uses a lookup table,
   and support for reducing onto a declared bin domain, so that bins with no
   contributions are kept;
3. three chunk-planning changes, so that per-frame outputs survive chunked
   operation;
4. a small `WrapPeriodicCoordinate` step, so that a sector across the ±π seam
   of an azimuthal angle can be binned and averaged as one bin;
5. frame batches: chunked operation with more than one frame per chunk, and
   the two step changes that a stack of frames needs.

With the default `preserve_batch_axes: false`, behaviour is unchanged, except
that bin IDs of 2⁵³ and above are rejected (see [bin IDs](#the-range-of-bin-ids)).

An earlier version of this record proposed caching the pixel grouping between
calls. A faster kernel makes the cache cost more than it saves; see
[the grouping kernel](#the-grouping-kernel).

## Background

Pull request 137 ("B21 mods") added a `FramewiseIndexedAverager`. It looped
over the leading frames, called the private `_compute_bin_averages` of the
former scattering averager on each frame, padded each result to a common
number of bins, and stacked the profiles. Since then, the scattering averager
has been replaced by the generic base module
[`IndexedAverager`](../../reference/modules/IndexedAverager.md). The generic
module takes an explicit `value_key`, `index_key`, `axis_key` and `mask_key`,
and there is no `averaging_direction` argument
([interface migrations](../../processing/interface-migrations.md)). The private
method that the B21 wrapper called no longer exists.

Four facts about the current code shape this design:

- `IndexedAverager._prepare_inputs` flattens the value and every input
  broadcast to its shape. A `(frames, slow, fast)` stack becomes one profile.
- `models.reduction.group_observations` emits only bins that contain a
  positive weight, and raises when none remain. The output length therefore
  depends on the data.
- **Chunking with one frame per chunk does not give per-frame profiles
  either.** A `(1, slow, fast)` chunk reduces to `(n_bins,)`, the batch
  dimension is lost, and `_resolve_output_layout` in
  `src/modacor/io/chunk_planning.py` rejects the output because "the
  provisional workflow requires preserved batch dimensions".
- `_prepare_inputs` converts the index map to float64 before casting it to
  int64. Two integer IDs above 2⁵³ can then become one: a probe with IDs 2⁵³
  and 2⁵³ + 1 averaged the values `[1, 3]` into one bin with mean 2.

## Decisions

### The argument

- Add `preserve_batch_axes` (bool, default `False`) to
  `IndexedAverager.documentation.arguments`. The name follows the batch
  terminology of [chunked operation](chunked-operation.md).
- **Both modes stay.** Pooling every frame's observations into one mean and
  averaging each frame separately are different reductions when masks or
  weights differ between frames. The default stays `False` as a deliberate
  choice: pooling is the established behaviour. The documentation will state
  the difference.
- **Batch axes** are the value's leading `signal.ndim - rank_of_data` axes. The
  trailing `rank_of_data` axes are the axes being reduced.
- **Rank rules.** A value with `rank_of_data` 0 is rejected when the option is
  set. A value without leading axes is reduced as one item, on the declared
  domain below. Its output has shape `(n_bins,)`.
- The argument does not change the step's processing reads or writes, so the
  dependency contract stays as it is.

### The bin domain

- **Source of the domain.** In batch mode, the domain is every non-negative
  integer ID in the index map, sorted, before any signal, mask or weight
  filtering. It includes IDs whose observations are all excluded later, and it
  does not invent IDs that the map does not contain. Sparse IDs (for example
  0, 3 and 7) therefore give three bins. Bin edges are not read: the averager's
  dependency contract does not include them, and `IndexByCoordinate` writes
  them for diagnostics only.
- **Pooled mode keeps today's domain:** only the IDs that receive at least one
  valid observation with a positive weight.
- **The index map must not vary along the batch axes.** In this first version,
  an index map whose extent along any batch axis is larger than 1 is rejected.
- **The index map must stay the same across a chunked measurement.** A chunk
  of one frame can hide a map that changes between frames, because that chunk's
  map has no batch extent larger than 1. Explicit bin edges alone do not make a
  frame-dependent map acceptable either: the same edges can still give
  different sets of IDs. Supporting index maps that vary per frame would need a
  separately declared global domain and more validation; that is open
  question 7. `IndexByCoordinate` infers `bin_min` and `bin_max` when they are
  not configured. For a static coordinate such as Q from detector geometry,
  this gives the same map in every chunk. The documentation will say to
  configure the limits or edges explicitly in chunked workflows. A shared bin
  ID means the same bin, not the same measured coordinate: the averaged axis
  can still differ per frame.
- **An index map with no domain IDs raises,** in both modes. With no
  non-negative ID there is no output grid to fill, so the case is unsupported.
  It can come from a configuration or geometry error, or from valid edges that
  no coordinate falls between; either way the run stops with a message that
  names the index key. A fully masked frame is different: its grid is known
  from the index map.

### The range of bin IDs

- Bin IDs of 2⁵³ (about 9 × 10¹⁵) and above are rejected with a clear error,
  in both modes. Float64 cannot represent every integer above 2⁵³, so the
  limit is set conservatively at 2⁵³; below it, the existing conversion through
  float64 is exact.
- The check runs in `IndexedAverager._prepare_inputs`, on the index map as it
  was given and before the conversion through float64 and int64: on signed
  and unsigned integer maps (a large unsigned ID could otherwise also lose its
  sign) and on floating-point, object and string maps. For the last three it
  checks the values after conversion to float64, which is exact for the
  limit: rounding never takes a value of 2⁵³ or more below 2⁵³. An infinite
  float stays an invalid ID that is left out, as before; in an object or
  string map, +inf can also come from a number too large for float64
  (`"1e309"`), so there it raises like any other ID above the limit.
- No realistic bin grid comes near this limit. A larger ID points to a
  mistake in the index map, and the error message says so. Since milestone 1,
  integer index maps no longer pass through float64 in `IndexedAverager`, so
  the limit is a policy rather than a technical necessity; it stays.

### The grouping kernel

**Measurements.** On 4.5 million points, the current grouping takes 118 ms
with 500 bins and 143 ms with 2000 bins. It finds the populated bins with
`np.unique`, selects their points with `np.isin` and maps sparse IDs to dense
positions with `np.searchsorted`. A partial kernel that counts the IDs with
`np.bincount` and maps them to dense positions through a lookup table gave
identical bin IDs, selections, dense positions and weight sums in 52–57 ms.
A complete version, which also selects the values and accumulates the squared
weights, took 60.5 ms against 103.4 ms for the current code, in a separate run
with 500 bins. It matched the current grouping in 250
small randomised cases, including zero weights and the error for an empty
input.

**Measured after milestone 1** (29 December 2026, on main at aab2ec8 against
the milestone 1 branch, NumPy 2.5, Apple silicon, one process). A synthetic
2162 × 2068 frame, the size of the CoSAXS Eiger, with Q from the distance to
a beam centre, 1000 logarithmic bins, a random 33 % mask, Poisson counts with
three full-size and three size-one uncertainty components on the value and one
on Q. One `IndexedAverager.calculate()` took 0.29–0.30 s instead of 0.53 s
(median of five calls), and the grouping alone 61 ms instead of 175 ms
(profiler). All outputs were identical, except the two size-one components
that were not exact constants in the old path, which differed by at most
2 × 10⁻¹³ relative. Most of the remaining gain came from not expanding the
size-one components to the full frame.

**Decision.**

- `models.reduction` builds the dense map with a lookup table when the
  allocation is bounded, at cost O(N + R) for N points, where R is the largest
  non-negative ID plus 1: `np.bincount` and the lookup table are indexed by the
  ID itself, so IDs 10⁹ and 10⁹ + 1 need more than 10⁹ entries. R is checked
  against the bound before either array is allocated; above it, `np.unique`
  with `np.searchsorted` handles sparse, large IDs (open question 11).
- On the lookup-table path, the populated bins of pooled mode come from one
  `np.bincount` over the contributing points; on the fallback, from
  `np.unique`, as today. In batch mode the domain comes from the unfiltered
  index map, as above.
- **No cache between calls.** With the faster kernel, a cache could save only
  the domain (about 11 ms) and the gather of dense positions (about 6 ms).
  Knowing when the cache is stale would cost more: a BLAKE2b hash of the
  36 MB SAXS index map takes 34–40 ms. Object identity is not a safe key,
  because it does not survive a copied `ProcessingData`, and Python can reuse
  an identity after an object is freed. The server also builds a new
  `Pipeline` for every process request, so a cache in the step would not
  survive between requests. A cache can come back if an end-to-end benchmark
  shows a gain.

### Reducing a batch

- **One item at a time.** The averager reduces the batch items in a loop,
  through the same array kernel as pooled mode. It computes the domain and the
  dense map once per call, from the static index map, and reuses them for
  every item. Validity, the selected observations and the weight sums depend
  on the frame, and are computed per item.
- **Broadcast per item.** Each item is broadcast and selected before it is
  flattened, so that temporaries stay the size of one item. Today's
  broadcast-and-flatten of the whole input would allocate full-stack copies of
  static arrays first.
- **Measurements.** For 8 frames of 4.5 million pixels and 1000 bins, one
  vectorised pass over all frames (grouping by `item * n_bins + bin`) took
  317 ms and 1419 MB of temporaries. A loop over the frames, with one static
  grouping, took 309 ms and 141 MB, with identical means and sigmas. The
  benchmark covered means and one sigma component, not counts, axes or SEM and
  STD; the acceptance checks cover those.

### Empty bins and fully masked frames

- **Definition.** A frame–bin is empty when its `sum_weights` is 0. That
  includes a bin with only zero-weight observations.
- **In output arrays, for an empty frame–bin in batch mode:**
  - means of the value and axis, and all uncertainties: NaN, as DAWN does for
    empty bins;
  - `sum_weights`, `positive_weight_count` and `effective_sample_size`: 0.
    An effective sample size of 0 lets a gate such as "more than one effective
    observation" work without special NaN handling;
  - `bin_count`: the number of valid observations, which is 0 unless the bin
    holds only zero-weight observations;
  - output `weights`: 0, and 1 for every other frame–bin.
- **Using the zero weights later.** A zero weight does not by itself keep a NaN
  out of a later result. A weighted step must also omit non-finite values: in
  the regular weighted reducer, the values `[NaN, 2]` with weights `[0, 1]` give
  NaN with `nan_policy: propagate` and 2 with `omit`.
- **Removing empty bins.** In DAWN, a step after the integration removes the
  bins whose value is NaN. MoDaCor has no such step yet; open question 12
  asks for one.
- **No error for empty frames.** A fully masked frame, or a fully masked chunk,
  gives all-NaN profiles with zero counts. A bad frame or chunk then does not
  abort a long run. Configuration errors and invalid inputs still raise.
- **Pooled mode unchanged.** With the option off, the current behaviour stays:
  only populated bins are emitted, and an input with nothing to reduce raises.
- **Counts keep their meanings.** `bin_count` counts valid observations,
  including those with zero weight. `positive_weight_count` counts only those
  with a positive weight.

### Outputs with `preserve_batch_axes`

| Output | Shape | Notes |
|---|---|---|
| configured value | `(*batch_shape, n_bins)` | `rank_of_data=1`; `axes` holds the axis output |
| configured axis | `(*batch_shape, n_bins)` | averaged per frame, because masks and weights can differ per frame |
| `bin_id` | `(n_bins,)` | the domain, shared by all frames |
| `bin_count`, `positive_weight_count`, `sum_weights`, `effective_sample_size` | `(*batch_shape, n_bins)` | per frame and bin |

Uncertainties, statistics, diagnostics and output weights all take the same
`(*batch_shape, n_bins)` shape. Output weights are always a full-shaped array
in batch mode, even when all of them are 1.

### Uncertainties and statistics

Within each frame, the existing scientific contract applies unchanged:

- every absolute sigma is propagated through the weighted mean, as in
  `grouped_uncertainties`;
- the original units are kept, and the uncertainty mapping is validated as now;
- the `propagate_to_all` fold is applied atomically through
  `with_uncertainty_estimates`, as set out in the
  [uncertainty propagation specification](uncertainty-propagation-spec.md);
- `stats_keys` selects which outputs receive scatter-derived SEM and STD.
  These are computed per frame and bin, with the existing gate of an effective
  sample size above 1.

STD describes spread, not the uncertainty of the mean. Its separate
representation (Stage 1 of the uncertainty work) stays future work.

**Known limitation: shared uncertainty terms.** `grouped_uncertainties` treats
every named uncertainty term as independent between the points of a bin. A
term that is shared by all points, such as the uncertainty of a transmission
or flux that divides the whole image, then has its points' contributions to
the bin mean added in quadrature instead of linearly. When all N points
contribute equally, the term is √N too small; when the contributions differ
but share one sign, it is too small by a factor between 1 and √N; when
contributions of opposite sign partly cancel, it can be too small or too
large. In a probe on main, an
image of 1000 equally weighted pixels at 100 counts, divided by a
dimensionless transmission of 0.5 ± 0.005 and averaged into one bin, gave a
transmission term of 0.063 counts instead of 2.0 counts. Both modes inherit
this.

The fix is Stage 1 of the uncertainty work. The
[specification](uncertainty-propagation-spec.md) on main describes it as
first-order bounds: linear accumulation for declared shared terms (§6.4,
where `IndexedAverager` is listed as a reduction), beside a quadrature
accumulation, under eligibility and status rules. A draft revision on the
`uncertainty-stage1-plan` branch, awaiting approval, redefines Stage 1 around
shared scalar sources, each carrying a signed response through corrections,
reductions and fits; there, reductions contract those responses linearly,
beside the statistical kernels. Neither is general covariance propagation.
The kernel here keeps its weighted sums in a form that either version can
extend with a linear contraction per shared term, and it adds no mechanism of
its own for declaring correlated terms.

Applying such scalars after the averager is not a general workaround. It keeps
the means only when the selection is unchanged and the weights before and
after differ by one common positive factor within each bin; weighting by the
moved term breaks that. Moving background subtraction from the image to the
profiles changes the scatter-derived SEM and STD, even where the means agree.

### Changes to `models.reduction`

- Add the lookup-table kernel above, with its fallback for large, sparse ID
  ranges, and an explicit-domain mode, with a domain argument. In that mode,
  empty groups are kept and no error is raised. The current signature and
  defaults keep today's behaviour.
- Make `grouped_mean`, `grouped_uncertainties` and
  `grouped_scatter_statistics` return NaN, without division warnings, where
  `sum_weights` is 0.
- The array logic stays in `models`. `IndexedAverager` in `modules` only
  adapts `BaseData` and configuration, as the package boundaries in the
  [module author guide](../module-author-guide.md) require.

### Changes to chunk planning

1. **Frame-dependent axes are placed per frame.** `_resolve_output_layout`
   treats an axis attached at the trailing signal positions as static, and
   requires its shape to be the trailing signal shape. A per-frame Q of shape
   `(1, n_bins)` then fails with "Static pilot axis 'Q' has shape (1, 5);
   expected (5,)". When an axis has the full shape of the output signal, it
   will be placed with the `direct` binding before the static check applies.
2. **Weights of size one that have the output's full shape are placed per
   frame.** The planner now classifies weights by their number of elements. For
   one frame and one bin, weights of shape `(1, 1)` and value 0 get a scalar,
   static layout, and the sink rejects the pilot: "shape (1, 1); expected ()".
   A populated pilot, whose weights are all 1, declares no weights layout, and
   a later empty chunk then fails the sink's schema validation. Both failures
   were reproduced in memory. Full-shaped weight arrays will get dynamic
   placement even when they have one element.
3. **`bin_id` is not a chunked output in this version.** It has no batch
   dimensions, and the provisional workflow requires preserved batch
   dimensions. The domain can be recovered from the index map. Persisting
   static outputs is open question 6.

The axis component of an output layout stores only the axis signal. A workflow
that needs the axis uncertainties declares the axis bundle entry, for example
`Q`, as an output of its own. Since pull request 172, chunk planning handles Q
correctly when it is declared as an output.

## Frame batches: chunks of more than one frame

### Where the time goes

Measured on the operando SAXS/WAXS example in MoDaCor-examples
(`MAXIV/CoSAXS`, branch `cosaxs-draft` at bb5baab), MoDaCor v1.18.0, one
process. Frame 0 runs the whole pipeline (104 steps, about 38 s). Every later
frame reruns only the 39 steps of the sample lanes against the stored
`ProcessingData`, in about 2.1 s:

| Part of a later frame | Time |
|---|---|
| `IndexedAverager`, SAXS (4.5 Mpixel) and WAXS (2.5 Mpixel) | 0.72 s |
| of which `group_observations` | 0.22 s |
| polarisation, detector efficiency and solid angle, both detectors | 0.48 s |
| frame normalisation, background subtraction, masks, the rest | about 0.6 s |
| the example's deep copy of the stored `ProcessingData` (about 4 GB) | 0.26–0.5 s |

The grouping and the correction factors are the same for every frame. The
deep copy is the example's own safeguard; the server takes a similar snapshot
by default (see below).

### Decision: chunked operation with chunks of N frames

- A batch of frames goes through the pipeline as one chunk of
  [chunked operation](chunked-operation.md), with the frame axis as a batch
  axis and `chunk_size` N. No separate batch mode is added. The pilot chunk runs
  the whole pipeline; later chunks rerun the sample lanes, as the server's
  partial mode already does.
- Per chunk, the per-frame overhead of running 39 steps is paid once, and work
  that does not depend on the frame (the grouping, the correction factors) is
  done once for N frames.
- The sample lanes keep the frame axis. A lane that averages frames
  (`ReduceDimensionality` over axis 0) collapses the chunk; an operando
  pipeline does not average in its sample lanes. That is pipeline
  configuration, not code.

### Steps that assume a single frame

Reading the code, two steps need changes before a stack can pass, and the
frame-dependent scalars need a declared shape:

1. **`BitwiseOrMasks`** ORs its sources into the target in place
   (`np.bitwise_or(tgt, src, out=tgt)`). A static target of shape
   `(slow, fast)` with per-frame raw-count masks of shape
   `(N, slow, fast)` cannot be broadcast into the smaller output, so NumPy
   raises. Allocating a larger array is not enough: assigning it to the
   target's `signal` still changes a `BaseData` that another bundle holds by
   reference. Change: the step writes its result as a new `BaseData` into the
   target key, both when the shape grows and when it stays the same, and never
   changes the incoming object.
2. **`ConcatenateDatabundles`** accepts one-dimensional point series only; a
   two-dimensional input raises ("currently accepts one-dimensional point
   series only"). Batched input extends that contract: concatenate along the
   last axis and keep the batch axes; reject inputs whose batch shapes differ;
   give the source-index and position arrays a defined shape (per frame, or
   shared when they do not vary); and sort per frame, because
   `BaseData.indexed(order)` indexes the leading axis. Weights, uncertainties
   and attached axes follow the same rules.
3. **Frame-dependent scalars** (flux, count time, transmission, and their
   uncertainties) must be shaped `(*batch_shape, 1, 1)` before detector
   arithmetic, or `(*batch_shape, 1)` after the profiles are reduced. An `(N,)`
   array does not broadcast in general, and when `N` equals the fast-axis
   length it silently aligns with detector columns: `Divide` passes its source
   straight to `BaseData` arithmetic. Chunk source bindings select the
   matching entries but keep their stored dimensionality: three entries of a
   `(10,)` series come out as `(3,)`. The pipeline must therefore store the
   scalars in that shape or reshape them explicitly. The operando example
   already stores these values as `(1, 1, 1)` per frame. Static `(slow, fast)`
   maps broadcast as they are.

### Copies between runs, and steps that write in place

- **The server copies by default.** In partial mode, `process_service` reruns
  the dirty steps in place on the session's `ProcessingData`. But
  `rollback_snapshot` defaults to true, and then the whole session
  `ProcessingData` is deep-copied before every partial run, so that a failed
  run can be rolled back. Avoiding the copy means setting
  `rollback_snapshot: false` and giving up that rollback. With chunks of N
  frames the copy is paid once per chunk instead of once per frame.
- **Reference attachment and in-place writes.** `CopyDataBundleKeys` with
  `copy: false` attaches the same `BaseData` object to the sample bundle.
  A later step that writes that key in place then changes the shared object as
  well, although its dependency contract declares a write to the sample bundle
  only, so `find_dirty_step_ids` cannot see the change. In the example,
  `BitwiseOrMasks` would have ORed each frame's raw-count masks into the
  stored static mask; the example now attaches the mask as a copy (bb5baab).
- **Rule.** A key that a later step writes in place is attached as a copy. Maps
  that are only read (Q, Psi, Omega, `bin_index`) stay attached by reference.
  Steps that change a mask or a map should write a new `BaseData` rather than
  change the one they were given (as set out for `BitwiseOrMasks` above).
  Whether MoDaCor should enforce the rule is open question 9.

### Memory

In the example, the SAXS signal entering the averager carries nine
uncertainty components, all at full detector size: 358 MB per frame in
float64, for 4.5 Mpixel. Six of the nine come from scalar sources
(transmission and flux terms) broadcast to the detector shape. The WAXS
detector adds about 200 MB per frame by pixel count. A chunk of 16 frames
therefore holds about 9 GB before temporaries. The budget also includes what
[chunked operation](chunked-operation.md) lists for the reusable background
working set: the pilot's complete background stack, the source's retained
full-array cache and the background's intermediates. With the default
rollback snapshot, the session `ProcessingData` is held twice during a partial
run. Chunk sizes are chosen against the worker's memory with all of these. The
Stage 1 uncertainty plan treats such scalars as shared sources; chunked
processing with Stage 1 switched on is outside that plan's scope.

## Periodic coordinates: a sector across the ±π seam

### The problem

`XSGeometryFromPixelCoordinates` computes `Psi` with `arctan2`, in radians, in
the range [−π, π]: NumPy's `arctan2` returns −π or +π depending on the sign of
a zero `dy`. `models.binning` requires strictly increasing bin edges. A
sector centred on ±π (on the negative-x side of the beam centre) therefore
cannot be indexed as one bin. It falls into two bins at opposite ends of the
range, or outside the configured range.

The B21 wrapper and the former scattering averager averaged `Psi` as an angle,
through the mean sine and cosine. For a full Q ring that mean is not defined,
because the resulting vector is close to zero. The generic averager averages
one configured axis arithmetically.

### Decision: wrap the coordinate before indexing and averaging

- **Add a base module, `WrapPeriodicCoordinate` (working name).** It maps a
  coordinate into the half-open window `[window_start, window_start + period)`,
  with both values given in units compatible with the coordinate (for example
  `period: 360` and `window_start: 90` in degrees, for a coordinate in
  radians).
- **Pipeline order.** It runs before any step that reads the angle, so that
  all of them see the same wrapped values. A sector around π is contiguous in
  the window [π/2, 5π/2).
  - **I(ψ), angle as the averaged axis:** wrap `Psi`, index `Psi` with
    `IndexByCoordinate`, then average with `axis_key: Psi`.
  - **I(Q) in a sector:** wrap `Psi`, build the sector mask from the wrapped
    `Psi`, index Q, then average the signal with `axis_key: Q` and that mask.
    Neither Q nor the intensity needs wrapping.
- **What the wrap gives.** Within a bin, the arithmetic mean of the wrapped
  values is a meaningful angle, provided that the angles kept in that bin do not
  cross the chosen seam (`window_start`). It is the weighted mean on that
  branch. It is not the angle mean from sines and cosines, though the two are
  close for a narrow bin.
- **Endpoints.** The window is half-open: a value equal to
  `window_start + period` maps to `window_start`, the start of the first bin.
  This is separate from `models.binning`'s rule that the final right edge of
  the configured bins is included, within its tolerance; that rule still
  applies to the bins inside the window.
- **Uncertainties and weights are unchanged.** The wrap shifts each value by a
  whole number of periods, so its derivative is 1. Units are kept.
- **Where the code goes.** The array function, for example
  `wrap_periodic(values, period, start)`, goes in `models`; the step in
  `modules/base_modules` adapts it. The step applies to any periodic
  coordinate, not only to `Psi`.
- **Wrapped values in the output.** The averaged axis is reported in the
  configured window, for example 3.2 rad rather than −3.08 rad. The step
  documentation will say so.

### Alternative rejected: an angle mean in the averager

An option in the averager to average the axis as an angle, from the mean sine
and cosine, would need its own uncertainty propagation: the derivative of each
point is w_i cos(θ_i − θ̄) / (R Σw), where R is the mean resultant length. It
would also need its own SEM and STD definitions. It becomes undefined as R
approaches 0, and its mean differs from the arithmetic mean that every other
axis uses. Wrapping first reuses the existing kernels unchanged. Within a bin
that does not cross the seam, it gives the weighted mean on the chosen branch,
which is what a narrow sector needs.

## Alternatives considered

- **Port `FramewiseIndexedAverager` as a separate step that wraps the public
  averager.** This would repeat the averager's arguments, the slicing per
  frame, the stacking and the bin-grid policy. Two modules would then have to
  be kept consistent in their handling of uncertainty. The chunk-planning
  changes would still be needed. It conflicts with one owner per
  responsibility and with reusing shared kernels.
- **Rely on chunked operation with one frame per chunk.** This does not work
  on main, as shown in the background section, and it would put the
  responsibility for stacking frames outside the pipeline.
- **Reduce all frames in one vectorised pass,** with the group
  `item * n_bins + bin`. It is no faster than a loop over the items and needs
  ten times the temporary memory (see [reducing a batch](#reducing-a-batch)).
- **Cache the grouping in the step's prepared data,** keyed by a content hash
  of the index map. Proposed in an earlier version of this record; with the
  lookup-table kernel, the hash costs more than the cache saves (see
  [the grouping kernel](#the-grouping-kernel)).

## Compatibility and documentation

- The defaults are unchanged, so existing pipelines run as before, except that
  bin IDs of 2⁵³ and above now raise where neighbouring IDs could merge
  silently. That change is a fix, released with `fix:`. No migration notes are
  needed.
- **Documentation updates:**
  - regenerate the module reference pages with
    `scripts/generate_module_doc.py`;
  - update [integration and reduction](../../modules/integration-and-reduction.md)
    and the chunking guidance;
  - in `IndexedAverager`'s docstring and argument docs, replace "only bins with
    positive total weight are emitted" with wording that covers both modes,
    and state the difference between pooling and per-frame averaging;
  - update the project bundle concepts linked to this record, and their
    capability status, as each milestone lands.
- **Commits** use `feat:` or `enh:` for the new capabilities, `perf:` for the
  faster kernel and `fix:` for the limit on bin IDs. Ordinary pull requests do
  not edit `CHANGELOG.md`.
- Instrument implementations and examples, such as those for B21, belong in
  MoDaCor-examples.

## Milestones

Each milestone is one pull request, merged in this order unless noted.

1. **`models.reduction` and the ID check:** the lookup-table kernel with its
   fallback, explicit-domain grouping and NaN-safe means; and the limit on bin
   IDs, checked in `IndexedAverager._prepare_inputs` before the index map is
   converted. Default behaviour unchanged apart from that limit.
2. **`IndexedAverager`:** `preserve_batch_axes`, the per-item loop,
   documentation and regenerated module reference.
3. **Chunk planning:** placement of frame-dependent axes and of size-one
   weights, and a chunked acceptance test.
4. **`WrapPeriodicCoordinate`:** independent of milestones 1–3. It can be
   merged at any point.
5. **The B21 example on the generic averager,** in MoDaCor-examples
   (`DLS/B21`), once milestones 1–3 are released. The example's first pass
   still configures `FramewiseIndexedAverager` with its old arguments, and its
   quality pipeline runs `B21FrameQualityFilter` on the assembled stack of a
   complete measurement. Both modules exist only on MoDaCor's `B21-mods`
   branch.
   - Configure `IndexedAverager` in the first pass with
     `index_key: pixel_index`, `mask_key: mask`, `axis_key: Q`,
     `preserve_batch_axes: true` and the renamed weight arguments.
   - Move the instrument filter into MoDaCor-examples and register it there.
     Because it runs on the assembled stack, it keeps comparing each frame with
     the extremes of the whole measurement.
   - Keep its rules: it raises when no frame has finite bins in the low-q or
     high-q region, or when a reference total is not positive, and it ignores
     non-finite bins. Each rule gets an acceptance check.
   - Validate both passes.
6. **Frame batches:** `BitwiseOrMasks` writing a new `BaseData`, and
   `ConcatenateDatabundles` along the last axis. After milestones 2 and 3.
7. **The operando example on chunks of N frames,** in MoDaCor-examples
   (`MAXIV/CoSAXS`), once milestone 6 is released: the sample lanes without
   frame averaging, frame scalars shaped for the batch, a chunk size chosen
   against memory, and timing against the frame-by-frame runner.

## Acceptance checks

**For the grouping kernel and bin IDs:**

- The lookup-table kernel and the current grouping give identical bin IDs,
  selections, dense positions, weight sums and errors, in randomised cases
  with masks, non-finite values, zero weights, sparse IDs and empty inputs.
- IDs whose range exceeds the allocation bound take the fallback, with the
  same result.
- An index map with an ID of 2⁵³ or above raises a clear error before any
  conversion, end to end through `IndexedAverager`, for signed integer,
  unsigned integer and floating-point maps. An ID just below the limit still
  works.
- Grouping time on 4.5 million points is reported against the current code.

**For `preserve_batch_axes`:**

- The existing `IndexedAverager` tests pass unchanged, with the option off.
- Sparse bin IDs (for example 0, 3, 7): the output has three bins, in that
  order, in every frame.
- An ID present in the index map whose points are all masked in every frame
  stays in the domain, as an empty bin.
- A frame with a bin that has no observations gives NaN means and
  uncertainties, zero `sum_weights`, `positive_weight_count` and effective
  sample size, and output weight 0.
- A bin with only zero-weight observations is empty in the same way, with its
  actual `bin_count`.
- A fully masked frame, and a chunk with only fully masked frames, give NaN
  profiles without an error.
- An index map with no non-negative IDs raises, in both modes.
- Zero-weight observations count in `bin_count` but not in
  `positive_weight_count`.
- With value weights and inverse-variance weights, the per-frame means,
  propagated sigmas, SEM and STD, counts and axis means equal those from
  reducing each frame on its own in pooled mode, for every populated bin.
- Masks that differ per frame give different per-frame axis means for the
  same bin.
- Two batch axes, `(a, b, slow, fast)`, give `(a, b, n_bins)`.
- A value with `rank_of_data` 0, or an index map that varies along a batch
  axis, is rejected with a clear message.
- Peak temporary memory for a batch stays within a small multiple of one
  item's input size.
- In-place output and output to a distinct `output_processing_key` both work,
  as in pooled mode.
- Dependency access tracing shows the same reads and writes as in pooled mode.
- The `modifies` metadata lists every changed field, including weights.

**For chunk planning:**

- A whole stack, and the same stack in chunks of different sizes, written
  through the chunked HDF sink, give identical arrays: value signal,
  uncertainties and weights; the persisted axis signal; the axis uncertainties
  from a separately declared axis output; and the diagnostics.
- With one bin and a chunk size of 1, an empty pilot followed by a populated
  chunk, and a populated pilot followed by an empty chunk, are both written.

**For frame batches:**

- A chunk of N frames and N single-frame runs give identical per-frame
  profiles, through normalisation, background subtraction, masks, the
  corrections, the averager and concatenation.
- `BitwiseOrMasks` with a static `(slow, fast)` target and per-frame
  `(N, slow, fast)` sources gives an `(N, slow, fast)` mask; with sources of
  the target's own shape it gives a mask of that shape. In both cases a
  reference-attached static mask, and the `BaseData` holding it, are unchanged.
- `ConcatenateDatabundles` with `(N, n1)` and `(N, n2)` inputs gives
  `(N, n1 + n2)`, with checks for profiles of different lengths, sort orders
  that differ per frame, uncertainties, weights, attached axes and two batch
  axes; inputs with different batch shapes are rejected.
- Frame-dependent scalars shaped `(N, 1, 1)` normalise each frame by its own
  value, tested with `N` different from both detector dimensions and with `N`
  equal to the fast-axis length.
- Later chunks reuse the unchanged background results, and only the intended
  sample branches rerun when the sample input changes.
- The operando example reproduces its frame-by-frame curves with chunks of 1,
  4 and 8 frames, and reports the time per frame for each.

**For `WrapPeriodicCoordinate`:**

- Values on both sides of the seam map into the window, in degrees and in
  radians.
- A value at `window_start`, at `window_start + period`, and just inside each,
  maps as the half-open rule states; bins built in the window still include
  their final right edge.
- Both −π and +π from `arctan2` map to the same wrapped value.
- The step is idempotent.
- Uncertainties and weights are unchanged.
- A sector around π indexes into one bin, and averages to a value inside that
  bin.
- I(Q) in a sector around π, with the mask built from the wrapped `Psi`,
  selects the same pixels as the two halves selected separately.

## Decisions and open questions

Decided by the maintainer on 29 December 2026:

1. Empty frame–bins get output weight 0 and NaN values, as DAWN does, rather
   than the current constant weight 1.
2. In batch mode, an input that is entirely empty gives NaN profiles, without
   the error that pooled mode raises, when the static index map supplies at
   least one domain ID.
3. Bin IDs of 2⁵³ and above are rejected with an error rather than supported.
4. The grouping cache is dropped in favour of the lookup-table kernel, and a
   batch is reduced one item at a time.
5. The B21 example moves to the generic averager, with its filter, on the
   assembled stack, in MoDaCor-examples.

Open questions:

6. Whether static outputs, such as `bin_id`, should become declarable in
    chunked operation.
7. Whether index maps that vary per frame are needed, and with them a declared
    global domain.
8. The name `WrapPeriodicCoordinate`.
9. Whether MoDaCor enforces the attachment rule. Pipeline validation could
    reject `copy: false` for a key that a later step's resolved dependency
    contract declares as written; that is conservative, because neither the
    contracts nor the public `modifies` metadata distinguish replacing an entry
    from changing it in place. Precise detection would need an explicit
    mutation contract. Read-only arrays alone do not protect shared data,
    because `BaseData` in-place arithmetic can replace the buffer while keeping
    the shared container; protection would have to work at the `BaseData`
    boundary.
10. Guidance on chunk size against memory, given full-size uncertainty
    components.
11. Where the allocation bound of the lookup-table kernel lies, relative to the
    number of points. Settled in milestone 1: the lookup tables are used for
    integer IDs while R ≤ max(N, 65 536); each of the two tables holds R
    entries of 8 bytes, so for N above 65 536 they take at most twice the
    memory of an int64 index map.
12. A step that removes empty bins, as DAWN does after integration. For a single
    profile it can drop the NaN bins. For a stack of frames it must keep one
    grid, so it could only drop bins that are empty in every frame, or leave the
    removal to the sink or the analysis.

## References

- Pull request 137: `FramewiseIndexedAverager` and `B21FrameQualityFilter` on
  the `B21-mods` branch.
- Pull request 172: chunk planning when Q is itself an output.
- A design review by a second model (Codex), on main at 6836a09, 27 December
  2026. It confirmed both chunk-planning failures with in-memory probes.
- Profiling of the operando example (MoDaCor-examples `MAXIV/CoSAXS`,
  `cosaxs-draft` at bb5baab) on MoDaCor v1.18.0, 28 December 2026: the
  per-frame times, the grouping cost and the memory per frame quoted above.
- A reassessment on main at a7eea8f, 29 December 2026, cross-checked by Codex:
  the grouping and batch benchmarks, the hash cost, the probes of shared
  uncertainty terms, size-one weights in chunk planning, the shape of
  frame scalars from source bindings, and bin IDs above 2⁵³.
