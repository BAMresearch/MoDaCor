---
name: release
description: "Commit messages and releases. Use when writing a commit message, when a change may be incompatible, when preparing or explaining a release, and when setting up release automation in a new repository. Versions come from Conventional Commits through python-semantic-release; never by hand."
---

# Commits and releases

## Commit messages

- Conventional Commits: `type(scope): summary`, in the imperative.
- Types: `feat`, `enh`, `fix`, `docs`, `test`, `ci`, `build`,
  `refactor`, `perf`, `style`, `chore`. `feat` and `enh` give a minor
  version, `fix` and `perf` a patch; the others normally none. A
  documentation change uses `docs:`, so that it is listed as such.
- An incompatible change before the interface is declared stable: follow
  the `project` skill. Where it says so (MoDaCor until v2.0, for example),
  never write `type!:` or `BREAKING CHANGE:`, which would trigger a major
  release; record the change in the project's migrations document
  instead.

## Releases

- Never bump a version by hand, and do not edit the changelog in an
  ordinary pull request.
- After changes land on `main` and the checks pass, CI runs
  python-semantic-release, which opens or updates the pull request
  `chore(release): vX.Y.Z` with the new version and changelog section. Its
  notes can be edited on its branch. Merging it tags the release and
  creates the GitHub release.
- GitHub may refuse the tag that CI pushes with the workflow's own
  token ("refusing to allow a GitHub App to create or update workflow
  ... without `workflows` permission"); that token cannot be given the
  permission. It refused one in agent-baseline after the release run
  was cancelled and a later merge changed a workflow, so do not let a
  newer push cancel the runs on `main`. If it happens anyway, the
  maintainer pushes the tag, and then sees that the GitHub release and
  any publishing follow: a re-run of a `tag` job that skips an existing
  tag does neither. agent-baseline has `bin/tag-release.sh` and a
  `github-release` job on tag pushes for this.
- Releases are the maintainer's. An agent merges a release pull request,
  or publishes, only on a specific request, which covers that one release.
- Keep the changelog's `<!-- version list -->` marker.
- A package version does not certify hardware: a release says nothing
  about acceptance on an instrument unless the bench evidence says so.

## Setting it up

Copy the pattern of an existing repository of the maintainer's (the
`release-pr` and `tag` jobs of keithley2460_ophyd's
`.github/workflows/ci.yml`, and the `[tool.semantic_release]` tables of
MoDaCor's or ophyd-electrochemistry's `pyproject.toml`):
`tag_format = "v{version}"`, `commit_parser = "conventional"`,
`allow_zero_version = true`, `major_on_zero = false`; under
`[tool.semantic_release.commit_parser_options]` the types above as
`allowed_tags`, `minor_tags = ["feat", "enh"]` and
`patch_tags = ["fix", "perf"]` (without them, an `enh` commit releases
nothing); the changelog in
`CHANGELOG.md` with the `<!-- version list -->` insertion flag, a pinned
python-semantic-release version, and a `tag` job that tags the commit of
a merged release pull request. Checks of a pull request opened with the
workflow token do not start by themselves: the release job starts CI on
the release branch. Publishing to PyPI only behind a repository variable
and a trusted publisher.
