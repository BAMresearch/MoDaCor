# MoDaCor Contributor and Coding-Agent Instructions

These repository-wide instructions apply to human contributors and automated
coding agents. More specific instructions in a nested `AGENTS.md` take
precedence for files below that location.

The working rules come from the shared skills (see below) and from MoDaCor's
own `project` skill, [`.agents/skills/project/SKILL.md`](.agents/skills/project/SKILL.md),
which wins where it says more. It holds:

- where to start: the project bundle, [`bundle/index.md`](bundle/index.md),
  lists what MoDaCor can already do, with status and limits; read it before
  designing a change;
- the commands and checks (`uv sync --locked --all-extras`, then the full
  checks before committing);
- the design contracts to read before changing a module or shared component,
  starting from the
  [module author guide](docs/development/module-author-guide.md);
- the scientific rules for processing steps (`BaseData` arithmetic, static
  metadata from an `IoSource`);
- the boundary with the
  [MoDaCor-examples repository](https://github.com/BAMResearch/MoDaCor-examples),
  where instrument implementations, example pipelines and notebooks belong;
- versioning until v2.0, and the gotchas.

<!-- agent-baseline: start (written by BAMresearch/agent-baseline's install script; edit outside these markers) -->
## Shared skills

This repository takes the maintainer's shared agent skills from
[BAMresearch/agent-baseline](https://github.com/BAMresearch/agent-baseline),
in `.agents/skills/` (also reachable as `.claude/skills/`). Before the first
change, read `.agents/skills/guidelines/SKILL.md` and
`.agents/skills/project/SKILL.md`. The other skills in `.agents/skills/`
say in their descriptions when they apply; a skill the shared skills name
that is not installed here does not apply. The rules in this file and in
the `project` skill win where they say more.
<!-- agent-baseline: end -->
