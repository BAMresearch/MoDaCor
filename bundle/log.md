# Log

## 2026-12-29

* **Changed**: the four concepts of PR 175 now describe the agreed design and cite its record, with status designed. The concept on caching the averager's pixel grouping became [Grouping pixels into bins in IndexedAverager](correction/averager-grouping-kernel.md): a lookup-table kernel replaces the cache. [Geometry, binning and averaging](correction/geometry-binning-averaging.md) gained two pitfalls: shared uncertainty terms averaged as independent, and bin IDs above 2⁵³. Sources: the design record on branch docs/indexed-averager-batch-axes, and main at a7eea8f.
* **Added**: the bundle, with 28 concepts in 4 sections, taking over the capability map first proposed as a documentation page in PR 176, and the findings about prepared data, the runtime service and shared bundle entries from the working sessions of December 2026. Sources: MoDaCor's documentation, design records and code on main at f73a7af.
