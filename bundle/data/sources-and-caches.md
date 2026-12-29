---
type: Software
title: "Sources, slice reads and caches"
description: "Sources of type `hdf`, `csv`, `yaml`, `buffer` and `tiled` all support slice reads; `HDFSource` and `TiledSource` cache complete-array reads, which their `clear_cache()` methods refresh."
tags: [io, sources, hdf5, tiled, cache]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: io-caps
    resource: ../../docs/reference/io-capabilities.md
    title: "MoDaCor documentation: I/O capabilities"
  - id: sources-doc
    resource: ../../docs/processing/sources.md
    title: "MoDaCor documentation: Sources"
  - id: io-guide
    resource: ../../docs/development/io-source-sink-guide.md
    title: "MoDaCor documentation: I/O source and sink guide"
  - id: tiled-record
    resource: ../../docs/development/design/tiled-io-upgrade.md
    title: "Design record: Tiled I/O upgrade"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Sources, slice reads and caches

Source types `hdf`, `csv`, `yaml`, `buffer` and `tiled` all read slices through `load_slice`. `HDFSource` and `TiledSource` cache complete-array reads; explicit slices bypass the cache. `HDFSource.clear_cache(data_key=None, include_metadata=False)` and `TiledSource.clear_cache()` refresh data that changed.[^io-caps][^io-guide][^code]

## Why it matters

Metadata that no upstream step determines is read from a source, by `ref::path`, rather than copied into the pipeline data.[^sources-doc]

## Details

- Code: `src/modacor/io/hdf/hdf_source.py`, `src/modacor/io/tiled/tiled_source.py`; writing a new source: the [I/O source and sink guide](../../docs/development/io-source-sink-guide.md); reading sources in pipelines: the [sources](../../docs/processing/sources.md) page.[^sources-doc]
- Tiled I/O implements its contract, with steps left before facility deployment.[^tiled-record]

## Pitfalls

- A cached complete read stays in memory for the life of the source, for example a whole background stack in a server session.[^code]

## Related

* **See also:** [Sinks](sinks.md)
* **See also:** [NeXus geometry](nexus-geometry.md)
* **See also:** [Chunked operation](../pipelines/chunked-operation.md)
* **See also:** [Arithmetic with sources and with pipeline data](../correction/arithmetic-with-sources.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^io-caps]: [MoDaCor documentation: I/O capabilities](../../docs/reference/io-capabilities.md).
[^io-guide]: [MoDaCor documentation: I/O source and sink guide](../../docs/development/io-source-sink-guide.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
[^sources-doc]: [MoDaCor documentation: Sources](../../docs/processing/sources.md).
[^tiled-record]: [Design record: Tiled I/O upgrade](../../docs/development/design/tiled-io-upgrade.md).
