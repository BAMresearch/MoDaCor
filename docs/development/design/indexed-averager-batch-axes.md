# Batch axes in `IndexedAverager`, and periodic coordinates

Status: proposed; awaiting maintainer agreement before implementation

## Summary

`IndexedAverager` reduces every point of its input, frame axes included, into
one profile. Frame-quality checks and SEC-SAXS need one profile per frame. This
record proposes:

1. an optional `preserve_batch_axes` argument on the generic `IndexedAverager`,
   which reduces each batch item (frame) separately onto one shared bin grid;
2. support in `models.reduction` for reducing onto a declared bin domain, so
   that bins with no contributions are kept;
3. two chunk-planning changes, so that per-frame outputs survive chunked
   operation;
4. a small `WrapPeriodicCoordinate` step, so that a sector across the ±π seam
   of an azimuthal angle can be binned and averaged as one bin;
5. frame batches: chunked operation with more than one frame per chunk, and
   the two step changes that a stack of frames needs;
6. a cache of the averager's pixel grouping, which depends only on the index
   map and is now rebuilt on every call.

With the default `preserve_batch_axes: false`, behaviour is unchanged.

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

Three facts about the current code shape this design:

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

## Decisions

### The argument

- Add `preserve_batch_axes` (bool, default `False`) to
  `IndexedAverager.documentation.arguments`. The name follows the batch
  terminology of [chunked operation](chunked-operation.md).
- **Batch axes** are the value's leading `signal.ndim - rank_of_data` axes. The
  trailing `rank_of_data` axes are the axes being reduced.
- **Rank rules.** A value with `rank_of_data` 0 is rejected when the option is
  set. A value without leading axes is reduced as one item, on the declared
  domain below. Its output has shape `(n_bins,)`.
- The argument does not change the step's processing reads or writes, so the
  dependency contract stays as it is.

### The bin domain

- **Source of the domain.** It is the sorted set of non-negative integer IDs in
  the index map, after broadcasting and before any signal, mask or weight
  filtering. The domain is therefore fixed by the index map, not by which bins
  happen to receive data.
- **Dense positions.** Sparse IDs are mapped to dense positions with
  `searchsorted` on the domain. Each point's group is then
  `batch_item * n_bins + dense_position`, so the existing kernels reduce all
  frames in one vectorised pass, without a Python loop.
- **The index map must not vary along the batch axes.** In this first version,
  an index map whose extent along any batch axis is larger than 1 is rejected.
  A map that changes from frame to frame would need a declared global domain;
  that is left for later.
- **Stability across chunks.** A static index map gives the same domain in
  every chunk. `IndexByCoordinate` infers `bin_min` and `bin_max` when they are
  not configured. For a static coordinate such as Q from detector geometry, the
  result is the same in every chunk. For a frame-dependent coordinate it is
  not. The documentation will say to configure the limits or edges explicitly
  in chunked workflows. A shared bin ID means the same bin, not the same
  measured coordinate: the averaged axis can still differ per frame.

### Empty bins and fully masked frames

- **Definition.** A frame–bin is empty when its `sum_weights` is 0. That
  includes a bin with only zero-weight observations.
- **In output arrays, for an empty frame–bin:**
  - means of the value and axis, and all uncertainties: NaN;
  - `sum_weights`, `positive_weight_count` and `effective_sample_size`: 0.
    An effective sample size of 0 lets a gate such as "more than one effective
    observation" work without special NaN handling;
  - `bin_count`: the actual number of valid observations, which is 0 unless
    the bin holds only zero-weight observations;
  - output `weights`: 0, and 1 for every other frame–bin. A later weighted step
    then ignores the bin.
- **No error for empty frames.** A fully masked frame, or a fully masked chunk,
  gives all-NaN profiles with zero counts. A bad frame or chunk then does not
  abort a long run.
- **Default mode unchanged.** With the option off, the current behaviour stays:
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
`(*batch_shape, n_bins)` shape.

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

### Changes to `models.reduction`

- Add an explicit-domain mode to the grouping, with a domain argument and a
  batch-item index per point. In that mode, empty groups are kept and no error
  is raised. The current signature and defaults keep today's behaviour.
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
2. **`bin_id` is not a chunked output in this version.** It has no batch
   dimensions, and the provisional workflow requires preserved batch
   dimensions. The domain can be recovered from the index map. Persisting
   static outputs is an open question below.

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
   uncertainties) are shaped `(N, 1, 1)`, so that they broadcast against
   `(N, slow, fast)`. An `(N,)` array does not broadcast in general, and when
   `N` equals the fast-axis length it silently aligns with detector columns:
   `Divide` passes its source straight to `BaseData` arithmetic. The chunked
   source binding delivers `(N, 1, 1)`; the operando example already stores
   these values as `(1, 1, 1)` per frame. Static `(slow, fast)` maps broadcast
   as they are.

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
  change the one they were given (as proposed for `BitwiseOrMasks` above).
  Whether MoDaCor should enforce the rule is open question 8.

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

## Caching the pixel grouping

### What is rebuilt on every call

`group_observations` finds the populated bins with `np.unique` over the
points that are valid and have a positive weight, selects every valid point in
those bins with `np.isin`, and maps sparse IDs to dense positions with
`np.searchsorted`. The mapping from IDs to positions depends only on the index
map; which bins are populated depends on validity and weights, and so on the
call. In the example, the grouping takes 0.22 s of the averager's 0.72 s
per frame, of which `searchsorted` alone takes 0.13 s.

### Decision: cache the domain and the dense map in the step's prepared data

- **What is cached.** Only what the index map determines, for each
  processing key: the bin domain (the sorted non-negative IDs of the index map,
  as defined above) and the dense position of every entry of the index map,
  with −1 outside the domain, kept in the index map's own shape. For SAXS that
  is one int64 map of 36 MB.
- **What remains per call.** Broadcasting the dense map to the value's shape
  (a view), the valid selection (`dense >= 0` with the mask, finite values and
  weights), the populated subset, and the `bincount` sums. Because the dense
  map is cached unbroadcast, chunks of different sizes, including a short last
  chunk, reuse it. In batch mode the group of a point is
  `batch_item * n_bins + dense`, as above.
- **Default mode.** The populated bins are those with a positive contributing
  count, from one `bincount` over the dense positions; the selection then keeps
  every valid point in those bins. This reproduces today's output exactly,
  including the error when nothing remains.
- **Where it lives.** `ProcessStep` already provides `prepare_execution()` and
  `_prepared_data` for "one-time setup or cached derived state"
  ([module author guide](../module-author-guide.md)). The cache is kept in
  `_prepared_data`. Existing behaviour: `reset()` clears `_prepared_data`; a
  configuration update through `modify_config_by_dict()` only marks the step
  as unprepared, so `prepare_execution()` runs again but `_prepared_data` is
  kept. Proposed: the averager's `prepare_execution()` clears its cache
  itself, so that every preparation cycle starts empty. Changing the
  configuration dictionary directly bypasses both and is not supported. The
  array logic goes in `models.reduction`; the step only holds the result.
- **Validity.** `prepare_execution()` runs once per preparation cycle, but the
  index map can change between runs, for example in a partial rerun after a
  geometry change. The cache is therefore keyed by a fingerprint of the index
  map: processing key, index key, shape, dtype and a content hash. Object
  identity is not enough: it does not survive a copied `ProcessingData`, and
  Python can reuse an identity after an object is freed. Hashing the 36 MB SAXS
  map with BLAKE2b takes about 40 ms. Open question 7 asks whether
  invalidation from the dependency contract should replace the hash.
- **Lifetime.** The cache lives as long as the step instance.
  `run_pipeline_job` reuses the instances when the same `Pipeline` object is
  passed again; a YAML path builds new instances every time, and the cache
  never hits. The server builds a new `Pipeline` from the session's YAML for
  every process request (`process_service`), so in session and chunked runs
  the cache does not survive from one request to the next. There the grouping
  is rebuilt once per chunk, which batch mode already spreads over N frames.
  Open question 10 asks whether the grouping should persist across server
  requests as well.
- **Expected gain.** In a frame-by-frame run with a reused `Pipeline`: most of
  the 0.22 s per frame, less the hash, about 0.1–0.15 s per frame in the
  example. The larger remaining cost of the averager is propagating nine
  uncertainty components.

## Periodic coordinates: a sector across the ±π seam

### The problem

`XSGeometryFromPixelCoordinates` computes `Psi` with `arctan2`, in radians, in
the range [−π, π]: NumPy's `arctan2` returns −π or +π depending on the sign of
a zero `dy`. `models.binning` requires strictly increasing bin edges. A
sector centred on ±π (on the negative-x side of the beam centre) therefore cannot be indexed as one bin. It falls into two bins at
opposite ends of the range, or outside the configured range.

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
axis uses. Wrapping first reuses the existing kernels unchanged. Within a bin that does
not cross the seam, it gives the weighted mean on the chosen branch, which is
what a narrow sector needs.

## Alternatives considered for per-frame profiles

- **Port `FramewiseIndexedAverager` as a separate step that wraps the public
  averager.** This would repeat the averager's arguments, the slicing per
  frame, the stacking and the bin-grid policy. Two modules would then have to
  be kept consistent in their handling of uncertainty. The chunk-planning
  changes would still be needed. It conflicts with one owner per
  responsibility and with reusing shared kernels.
- **Rely on chunked operation with one frame per chunk.** This does not work
  on main, as shown in the background section, and it would put the
  responsibility for stacking frames outside the pipeline.

## Compatibility and documentation

- The defaults are unchanged, so existing pipelines run as before. No
  migration notes are needed.
- **Documentation updates:**
  - regenerate the module reference pages with
    `scripts/generate_module_doc.py`;
  - update [integration and reduction](../../modules/integration-and-reduction.md)
    and the chunking guidance;
  - in `IndexedAverager`'s docstring and argument docs, replace "only bins with
    positive total weight are emitted" with wording that covers both modes.
- **Commits** use `feat:` or `enh:`. Ordinary pull requests do not edit
  `CHANGELOG.md`.
- Instrument implementations and examples, such as those for B21, belong in
  MoDaCor-examples.

## Milestones

Each milestone is one pull request, merged in this order unless noted.

1. **`models.reduction`:** explicit-domain grouping and NaN-safe means. Default
   behaviour unchanged.
2. **`IndexedAverager`:** `preserve_batch_axes`, documentation and regenerated
   module reference.
3. **Chunk planning:** placement of frame-dependent axes, and a chunked
   acceptance test.
4. **`WrapPeriodicCoordinate`:** independent of milestones 1–3. It can be
   merged at any point.
5. **The B21 frame quality filter,** carried over from the `B21-mods` branch to
   MoDaCor-examples (`DLS/B21`), because `AGENTS.md` places instrument
   implementations there. It depends on milestone 2 being released.
   - **Problem in chunked operation.** The filter compares each frame against
     the extremes of the current batch. With one frame per chunk, any valid
     frame with positive totals in both regions passes against itself.
   - **Choice to make in this milestone.** Run the filter on the assembled
     frame stack, or take global reference totals from its configuration.
   - **Behaviour to keep.** It currently raises when no frame has finite bins
     in the low-q or high-q region, or when a reference total is not positive.
     It currently ignores non-finite bins. The carried-over filter keeps these
     rules, with acceptance checks for each.
6. **Grouping cache** in `models.reduction` and `IndexedAverager`. It builds on
   the domain helper of milestone 1 and is independent of milestones 2–5.
7. **Frame batches:** `BitwiseOrMasks` allocating the broadcast shape, and
   `ConcatenateDatabundles` along the last axis. After milestones 2 and 3.
8. **The operando example on chunks of N frames,** in MoDaCor-examples
   (`MAXIV/CoSAXS`), once milestone 7 is released: the sample lanes without
   frame averaging, a chunk size chosen against memory, and timing against
   the frame-by-frame runner.

## Acceptance checks

**For `preserve_batch_axes`:**

- The existing `IndexedAverager` tests pass unchanged, with the option off.
- Sparse bin IDs (for example 0, 3, 7): the output has three bins, in that
  order, in every frame.
- A frame with a bin that has no observations gives NaN means, zero counts,
  zero weight and an effective sample size of 0.
- A bin with only zero-weight observations is empty: NaN means, zero
  `sum_weights`, `positive_weight_count`, effective sample size and output
  weight, and its actual `bin_count`.
- A fully masked frame, and a chunk with only fully masked frames, give NaN
  profiles without an error.
- Zero-weight observations count in `bin_count` but not in
  `positive_weight_count`.
- With value weights and inverse-variance weights, the per-frame means,
  propagated sigmas and SEM/STD equal those from reducing each frame on its
  own in flat mode, on the same domain.
- Masks that differ per frame give different per-frame axis means for the
  same bin.
- Two batch axes, `(a, b, slow, fast)`, give `(a, b, n_bins)`.
- A value with `rank_of_data` 0, or an index map that varies along a batch
  axis, is rejected with a clear message.
- In-place output and output to a distinct `output_processing_key` both work,
  as in flat mode.
- Dependency access tracing shows the same reads and writes as in flat mode.
- The `modifies` metadata lists every changed field, including weights.

**For chunk planning:**

- A whole stack, and the same stack in chunks of different sizes, written
  through the chunked HDF sink, give identical arrays: value signal,
  uncertainties and weights; the persisted axis signal; the axis uncertainties
  from a separately declared axis output; and the diagnostics.

**For the grouping cache:**

- Cached and uncached runs give identical outputs, bit for bit, in default
  and in batch mode.
- A second call with the same index map does not rebuild the domain (checked
  by counting calls to the domain builder), while masks, weights, non-finite
  values and uncertainty weights change between the calls; each output equals
  that of an uncached run.
- Default mode with the cache: an interior bin with no contributions is
  omitted, a zero-weight point in a populated bin is kept, and an input with
  nothing to reduce still raises.
- A reused step with changing chunk sizes, including a short last chunk, hits
  the cache and gives correct shapes.
- A changed index map on the same step instance rebuilds the cache; the result
  equals that of a fresh step.
- `reset()`, and a configuration update through `modify_config_by_dict()`,
  leave the next call with an empty cache.
- A copied `ProcessingData`, with new objects of the same content, hits the
  cache.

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

## Decisions to confirm, and open questions

Proposed decisions that need the maintainer's confirmation:

1. Output weights of 0 for empty frame–bins, rather than the current constant 1.
2. No error in batch mode for an input that is entirely empty, where flat mode
   raises.

Open questions:

3. Whether static outputs, such as `bin_id`, should become declarable in
   chunked operation.
4. Whether index maps that vary per frame are needed, and with them a declared
   global domain.
5. The name `WrapPeriodicCoordinate`.
6. For milestone 5: whether the B21 filter runs on the assembled stack, or
   takes global reference totals from its configuration.
7. The cache key: a content hash of the index map (about 40 ms for 4.5
   Mpixel), or invalidation when a step that writes the index map reruns,
   derived from the dependency contracts. The second costs nothing, but relies
   on complete contracts and on no in-place writes through shared objects.
8. Whether MoDaCor enforces the attachment rule. Pipeline validation could
   reject `copy: false` for a key that a later step's resolved dependency
   contract declares as written; that is conservative, because neither the
   contracts nor the public `modifies` metadata distinguish replacing an entry
   from changing it in place. Precise detection would need an explicit
   mutation contract. Read-only arrays alone do not protect shared data,
   because `BaseData` in-place arithmetic can replace the buffer while keeping
   the shared container; protection would have to work at the `BaseData`
   boundary.
9. Guidance on chunk size against memory, given full-size uncertainty
   components.
10. Whether the grouping should persist across server requests: either the
    server keeps the parsed `Pipeline` of a session between requests, or the
    grouping is stored as derived data in `ProcessingData` beside the index
    map. The second needs an explicit ownership and invalidation mechanism:
    `IndexByCoordinate` writes only its index and edge entries, and dirty-step
    selection chooses steps to run but does not remove derived entries. A
    direct replacement of the index map, and a reused runner, would also have
    to invalidate it, and any new keys would be declared and traced as
    processing reads and writes.

## References

- Pull request 137: `FramewiseIndexedAverager` and `B21FrameQualityFilter` on
  the `B21-mods` branch.
- Pull request 172: chunk planning when Q is itself an output.
- A design review by a second model (Codex), on main at 6836a09, 27 December
  2026. It confirmed both chunk-planning failures with in-memory probes.
- Profiling of the operando example (MoDaCor-examples `MAXIV/CoSAXS`,
  `cosaxs-draft` at bb5baab) on MoDaCor v1.18.0, 28 December 2026: the
  per-frame times, the grouping cost, the memory per frame and the cost of
  hashing the index map quoted above.
