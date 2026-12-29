---
name: project
description: "What is specific to MoDaCor: where to start, its commands and checks, the design contracts to read before changing a component, the package and repository boundaries, the scientific rules for processing steps, versioning before v2.0, its place in Brian's Scattered Brain, and the gotchas. Read it with the `guidelines` skill before the first change; where it says more than the shared skills, it wins."
---

# MoDaCor

This skill belongs to this repository; the baseline sync never changes
it. Keep it short and current: rewrite what is out of date.

## Start here

- Status: in use and maintained; the pipeline interface is not declared
  stable before v2.0 (see Git).
- Current state: `docs/development/current-state.md`.
- Architecture: `docs/development/architecture.md`.
- Plans and design records: `docs/development/design/` (index:
  `docs/development/design/index.md`); finished ones in
  `docs/development/design/completed/`.
- **What MoDaCor can already do:** the project bundle,
  `bundle/index.md`. Read it before designing a change: one concept per
  capability, with its status, its limits and links to the design records
  and code. Then the module pages (`docs/modules/`) and the generated
  reference (`docs/reference/modules/`); do not write code for something
  that exists.

## Commands and checks

- Set up: `uv sync --locked --all-extras` (MoDaCor editable, every runtime
  extra, and the `dev` group).
- Focused tests: `uv run --locked pytest -q tests/PATH`.
- Full checks, before reporting work as done or committing (about 20 s
  warm; the first run in a new environment takes about 90 s):
  - `uv run --locked pytest -q`
  - `uv run --locked pre-commit run --all-files` (black, isort, flake8 and
    file checks)
- Also, when the change touches them:
  - documentation: `uv run --locked tox -e docs` (generated module
    reference is fresh, Sphinx with warnings as errors);
  - a public `ProcessStep`: regenerate the module reference
    (`docs/development/contribution-checklist.md`, "Documentation");
  - packaging or dependencies: `uv lock`, then `uv run --locked tox -e
    manifest,build`, and commit `pyproject.toml` and `uv.lock` together.
- CI runs the tox matrix (Python 3.12 to 3.14), the Tiled integration
  tests, linting and the documentation build on every pull request,
  except those a workflow opens with its own token (the release
  preparation and the weekly skills sync): their checks do not start by
  themselves: approve them on the pull request ("Approve and run"). The
  ruleset on `main` requires the tests on Python 3.12, 3.13 and 3.14 and
  the documentation build to pass before a merge; a run started by hand
  (`workflow_dispatch`) does not count.
- Architecture check:
  `sh .agents/skills/documentation/check-architecture.sh 20 docs/development/architecture.md`
- Print step ids, counts, errors or focused summaries, never whole
  pipeline objects.

## Contracts

Read the relevant one before designing or changing a module or shared
component. The current runtime code and focused tests are the executable
contract; if they disagree with the prose, reconcile them rather than
adding a third behaviour. An older neighbouring module is not by that
fact the preferred pattern.

- **Package boundaries and dependency direction:**
  `docs/development/module-author-guide.md` ("Package boundaries") and the
  review points in `docs/development/contribution-checklist.md`. Reusable
  numerical and physics code goes in `geometry` or `models`, format access
  in `io`, pipeline adaptation and orchestration in `modules`; keep the
  documented one-way imports.
- **`ProcessStep` structure, configuration and public metadata:** "Required
  class structure", "Configuration and execution contract" and
  "Documentation metadata" in the module author guide; the authoritative
  implementations are `src/modacor/dataclasses/process_step.py` and
  `src/modacor/dataclasses/process_step_describer.py`. Declare
  module-specific configuration in `ProcessStepDescriber.arguments`, and
  keep `required_data_keys`, `modifies`, defaults, types and docs accurate.
- **Dependency contracts and partial reruns:** use `dependency_role` for
  configurable keys and `fixed_data_keys` for hard-coded keys; extend
  `super().dependency_contract()` for conditional or derived extras, and
  reserve full overrides for multi-bundle and I/O steps. Account for all
  source refs and processing reads and writes, keep focused contract
  assertions, and run the access-trace test (`tests/_contract_trace.py`);
  `no_contract_trace` is only for deliberately inconsistent test steps.
- **Module outputs and mutation boundary:** `calculate()` makes its
  authoritative changes directly in `self.processing_data`. Its optional
  `dict` return is only stored as `produced_outputs` for bookkeeping and is
  never merged into the pipeline data; return the current touched bundles
  or `None`. Do not confuse that return, or `documentation.modifies`, with
  the runtime dependency contract (`ProcessStep.calculate()` and
  `execute()`).
- **Core data containers and arithmetic:** "DataBundle" and "BaseData
  arithmetic" in the module author guide, and
  `src/modacor/dataclasses/databundle.py` and
  `src/modacor/dataclasses/basedata.py`. `DataBundle` entries are non-empty
  string keys holding `BaseData`; keep the established units,
  uncertainties, axes, rank, weights and broadcasting semantics rather than
  reimplementing them in a step.
- **I/O extensions:** `docs/development/io-source-sink-guide.md` and the
  `IoSource` and `IoSink` base classes. Reuse the source and sink
  registries, `ref::path` addressing, the runtime builders and explicit
  unsupported-capability errors instead of a parallel access or
  configuration path.
- **Starting and finishing a public module:** begin from
  `docs/templates/correction_module_template.py`, export the step through
  `modacor.modules`, add focused tests, and regenerate
  `docs/reference/modules/` (contribution checklist).
- **Existing-module coherence work:**
  `docs/development/design/completed/code-coherence.md` holds the audited
  deviation backlog, priorities, sequencing and completion criteria; the
  author guide and runtime tests stay authoritative.

## Science in processing steps

These say more than the `guidelines` skill's "Science in code":

- In processing modules, do supported scientific arithmetic with `BaseData`
  objects, so that units and uncertainties propagate consistently. Pure
  low-level `geometry` or `models` kernels may work on numerical arrays;
  their module adapters restore explicit units and uncertainty semantics
  at the `BaseData` boundary.
- Acquisition or calibration metadata that no upstream MoDaCor step
  determines must be loadable directly from an `IoSource`. Values produced
  or changed within the pipeline flow through `ProcessingData` as
  `BaseData` entries in a `DataBundle`. Do not copy static metadata into a
  `DataBundle` only to satisfy a downstream module's interface.
- Scientific steps cite a `step_reference`; infrastructure steps may omit
  one only through `INFRASTRUCTURE_REFERENCE_ALLOWLIST` in
  `tests/modules/test_public_module_contracts.py`.

## Boundaries

- Instrument implementations, example pipelines and notebooks belong in
  the separate MoDaCor-examples repository
  (https://github.com/BAMResearch/MoDaCor-examples); do not add new
  instrument examples here.
- In a checkout of MoDaCor-examples, `DLS/I22` holds the current I22
  notebook and pipeline YAMLs. For I22 notebook work, keep preprocessing
  lean: reshape or summarise incompatible metadata, and let MoDaCor
  modules resolve geometry and corrections where possible. Treat
  DAWN-derived constants in the I22 pipelines as provisional and document
  their source in nearby YAML or notebook comments.
- The server calls the shared runner; it keeps no scientific execution of
  its own. The client does not import server internals.

## Hardware

No hardware access: agents do not touch instruments from this repository.

## Git

- `main` changes only through pull requests with passing checks; a
  GitHub ruleset enforces both. Push to other branches; the maintainer merges and releases.
- **Versioning until v2.0:** incompatible step-configuration or
  pipeline-YAML changes are allowed, and are released as minor versions.
  This is the exception to the `guidelines` skill's "never change what an
  existing configuration key means", for those two interfaces only; for
  every other interface that rule applies. Document each such change in
  `docs/processing/interface-migrations.md`, and never write `type!:` or
  `BREAKING CHANGE:` in a commit message, which would trigger a major
  release (the `release` skill; the release-notes section of the
  contribution checklist).

## Knowledge

- Project bundle: `bundle/` (the `project-bundle` skill). Here it is
  first MoDaCor's map of its own capabilities: one concept per question a
  contributor asks, with its implementation status in the field
  `x-capability-status` (`on-main`, `in-progress`, `designed`,
  `proposed`), linking to the design records and code rather than
  restating them; the root index lists every concept with its status.
  Keeping it complete is this repository's duty: when a capability lands,
  changes status or gains a limit worth knowing, update its concept in the
  same pull request; a new design record is linked from it.
  `tests/docs/test_project_bundle.py` checks the structure, links, code
  paths and design-record coverage. Findings about the code go into the
  concept they concern (under "Pitfalls"), not into concepts of their own.
  The repository is public: no unpublished data, results or sample
  details in the bundle.
- To write the footnote definitions and run the full OKF checks, use
  Brian's Scattered Brain's tools from a checkout of it:
  `uv run --locked python tools/bsb_footnotes.py <MoDaCor>/bundle`, then
  `uv run --locked python tools/bsb_check.py <MoDaCor>/bundle --strict`.
- In Brian's Scattered Brain: `bundle/projects/modacor.md`, and the
  correction concepts drafted from MoDaCor (the `bsb` skill).

## Gotchas

One line each: what goes wrong, and what to do instead.

- `modify_config_by_dict()` marks a step unprepared but keeps its
  `_prepared_data`; derived state that depends on the configuration must be
  rebuilt or cleared in `prepare_execution()`.
- The runtime service builds a new `Pipeline` from the session YAML for
  every request, and with `rollback_snapshot` (default true) deep-copies
  the session's `ProcessingData` before a partial run; step instances and
  their prepared data do not persist between requests.
- `CopyDataBundleKeys` with `copy: false` puts the same `BaseData` object in
  both bundles; a later in-place step on one (such as `BitwiseOrMasks`)
  changes the other too. Dependency contracts do not see this aliasing.
- In a git worktree, the pre-commit hook may not find `pre-commit`; commit
  with the environment's `bin` on `PATH` (`PATH="$PWD/.venv/bin:$PATH" git
  commit ...`).
