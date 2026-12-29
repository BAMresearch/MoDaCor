---
type: Software
title: "Sinks"
description: "Sinks write complete results to HDF5, CSV, buffers, Tiled and Plotly JSON, and chunk by chunk to HDF5; `write_processing_data_hdf` writes selected processing paths of a run result."
tags: [io, sinks, hdf5, csv, tiled]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: sinks-doc
    resource: ../../docs/processing/sinks.md
    title: "MoDaCor documentation: Sinks"
  - id: io-caps
    resource: ../../docs/reference/io-capabilities.md
    title: "MoDaCor documentation: I/O capabilities"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Sinks

Sinks write complete results to HDF5 (`HDFProcessingSink`), CSV, buffers, Tiled and Plotly JSON, and chunk by chunk to HDF5 (`HDFChunkedProcessingSink`). `write_processing_data_hdf` writes selected processing paths of a run result.[^sinks-doc][^io-caps]

## Why it matters

One mechanism writes results to files, live plots and data services, completely or chunk by chunk.[^sinks-doc]

## Details

- Code: `src/modacor/io/hdf/hdf_processing_sink.py`, `src/modacor/io/hdf/hdf_chunked_processing_sink.py`, `src/modacor/io/runtime_support.py`.[^code]

## Related

* **See also:** [Sources, slice reads and caches](sources-and-caches.md)
* **See also:** [Chunked operation](../pipelines/chunked-operation.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^sinks-doc]: [MoDaCor documentation: Sinks](../../docs/processing/sinks.md).
[^io-caps]: [MoDaCor documentation: I/O capabilities](../../docs/reference/io-capabilities.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
