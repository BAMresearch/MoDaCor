---
type: Software
title: "Runtime service: sessions, run modes and rollback"
description: "A runtime-service session keeps its sources and its `ProcessingData` between requests; runs are full, partial, or auto (partial with a fall-back to full), and a dry run previews the selected steps."
tags: [server, sessions, partial-run, rollback]
status: draft
generated: { by: "claude-code/claude-opus-5-5", at: "2026-12-29T13:10:23+01:00" }
x-bsb-stage: programming
x-bsb-stance: consensus
x-capability-status: on-main
sources:
  - id: sessions-doc
    resource: ../../docs/server/clients-and-sessions.md
    title: "MoDaCor documentation: Clients and sessions"
  - id: server-arch-doc
    resource: ../../docs/server/architecture.md
    title: "MoDaCor documentation: Server architecture"
  - id: deps-doc
    resource: ../../docs/processing/dependencies-and-partial-runs.md
    title: "MoDaCor documentation: Dependencies and partial reruns"
  - id: code
    resource: https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec
    title: "MoDaCor source code on main at f73a7af"
    last_modified: "2026-12-29"
---

# Runtime service: sessions, run modes and rollback

A session of the runtime service keeps its sources and its `ProcessingData` between requests. Runs are `full` or `partial`; `auto` tries a partial run and falls back to a full one; a dry run previews the selected steps.[^sessions-doc][^deps-doc]

## Why it matters

Sessions let an instrument control system or a notebook rerun a pipeline on new data, or with one changed input, without starting from scratch.[^server-arch-doc]

## Details

- Requests are handled in `src/modacor/server/process_service.py` and `src/modacor/server/process_requests.py`.[^code]
- Parallel processing of chunks by several workers is designed, not built: see [parallel chunk orchestration](parallel-orchestration.md).

## Pitfalls

- The service builds a new `Pipeline` from the session's YAML for every request, so step instances and their prepared data do not carry over between requests.[^code]
- `rollback_snapshot` defaults to true: the whole session `ProcessingData` is deep-copied before every partial run. Setting it to false avoids the copy and gives up rollback after a failed run.[^code]

## Related

* **Requires:** [Running pipelines locally](running-pipelines.md)
* **Requires:** [Dependency contracts and partial reruns](dependency-contracts.md)
* **See also:** [Step lifecycle and prepared data](step-lifecycle.md)
* **See also:** [Chunked operation](chunked-operation.md)

<!-- Footnotes from `sources`, written by tools/bsb_footnotes.py: edit `sources`, not these lines. -->

[^sessions-doc]: [MoDaCor documentation: Clients and sessions](../../docs/server/clients-and-sessions.md).
[^deps-doc]: [MoDaCor documentation: Dependencies and partial reruns](../../docs/processing/dependencies-and-partial-runs.md).
[^server-arch-doc]: [MoDaCor documentation: Server architecture](../../docs/server/architecture.md).
[^code]: [MoDaCor source code on main at f73a7af](https://github.com/BAMresearch/MoDaCor/tree/f73a7af080b4b946f96c97c28e3d8732d27ef3ec), 2026-12-29.
