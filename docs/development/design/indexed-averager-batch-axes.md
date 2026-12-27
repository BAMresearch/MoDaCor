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
   of an azimuthal angle can be binned and averaged as one bin.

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
   expected (5,)". When an axis has the full shape of the output signal, it is
   will be placed with the `direct` binding before the static check applies.
2. **`bin_id` is not a chunked output in this version.** It has no batch
   dimensions, and the provisional workflow requires preserved batch
   dimensions. The domain can be recovered from the index map. Persisting
   static outputs is an open question below.

The axis component of an output layout stores only the axis signal. A workflow
that needs the axis uncertainties declares the axis bundle entry, for example
`Q`, as an output of its own. Since pull request 172, chunk planning handles Q
correctly when it is declared as an output.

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

## References

- Pull request 137: `FramewiseIndexedAverager` and `B21FrameQualityFilter` on
  the `B21-mods` branch.
- Pull request 172: chunk planning when Q is itself an output.
- A design review by a second model (Codex), on main at 6836a09, 27 December
  2026. It confirmed both chunk-planning failures with in-memory probes.
