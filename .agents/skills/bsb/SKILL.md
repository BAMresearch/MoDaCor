---
name: bsb
description: "Keep Brian's Scattered Brain (BSB), the maintainer's knowledge bundle, in step with the code. Use when a new repository or project starts, when new code (a package, a module, a major feature, a release) lands on main, at a project milestone, when checking whether BSB's entry for this repository is still true (deprecated, archived, unmaintained or outdated code), in the housekeeping full pass, and when a shared rule in these skills changes."
---

# Brian's Scattered Brain

BSB is the maintainer's knowledge bundle on X-ray scattering and the
practice around it, in
[BAMresearch/Brians-Scattered-Brain](https://github.com/BAMresearch/Brians-Scattered-Brain)
(public from January 2027; the maintainer's checkout is usually
`~/Code/Brians-Scattered-Brain`). This skill is for the maintainer's own
repositories; others using this baseline can leave it out
(`skills.ignore` in `.agents/settings.yml`). Its software and projects sections
describe the maintainer's code and projects, and its Paved Path records
the practice these skills come from.

Two rules of the maintainer's (2026-12-22):

1. New code and new projects are summarised in BSB.
2. BSB is checked regularly for whether it is still up to date, for
   example whether code has been deprecated and is therefore no longer
   maintained or active.

## Never without asking

- Do not change BSB without asking the maintainer. Say what you would
  add or change, in which concept, and why; change it once they agree.
- Then work in the BSB repository, never in this one: follow its
  `AGENTS.md` and `CONTRIBUTING.md` (one idea per concept, sources by
  release or commit, a log entry, the footnotes and checks, a review by a
  second model), and commit there.
- Without access to BSB (another contributor, a cloud run), write the
  proposal in the reply or the pull request description, for the
  maintainer.

## Summarise new code and projects

When a new repository or project starts, when new code lands on `main`
(a new package, module or major feature, or a release), and at a project
milestone, decide with the maintainer whether BSB needs a new or changed
concept, and propose it:

- **Where:** code in `bundle/programming/<name>.md` (type `Software`), a
  project in `bundle/projects/<name>.md` (type `Project`); or a change to
  the concept that already covers it. Search BSB first.
- **What:** a one-sentence `description`; what it is for and where it sits
  among the maintainer's other code; its status; the main design choices
  and the practice it shows; links to the BSB concepts it builds on or
  that build on it.
- **Sources:** the release tag or the commit the summary describes, by URL
  (`.../releases/tag/vX.Y.Z`, `.../blob/<tag>/<path>`), and DOIs for
  methods. `resource:` is the repository URL.
- Note the BSB concept in the "Knowledge" section of the `project` skill.
- A finding that holds beyond the project and sits in a project bundle
  (the `project-bundle` skill) is proposed the same way.

## Is the summary still true?

Run it for this repository in the housekeeping full pass, and when the
maintainer asks. A pass over all of BSB runs from the BSB repository.

1. Find the BSB concepts about this repository: those whose `resource` or
   `sources` name its URL (`grep -rl "github.com/OWNER/REPO" bundle/`).
2. Collect the facts:
   - `gh repo view OWNER/REPO --json isArchived,pushedAt,latestRelease,description`
   - a deprecation notice in the README, a PyPI classifier
     `Development Status :: 7 - Inactive`, yanked releases;
   - the status line of the `project` skill;
   - the latest release, against the release or commit the concept cites;
   - names, commands, modules and options the concept mentions that no
     longer exist, or have been renamed or replaced.
3. Report per concept: still true; outdated (what changed, since which
   release); or no longer maintained or active (archived, deprecated,
   superseded, or no commits for a long time: flag it, and let the
   maintainer decide what counts as unmaintained).
4. Propose the change: rewrite the concept for the current release; or set
   `status: deprecated`, name the successor in `superseded_by`, and say in
   the summary since when and why it is no longer maintained. Ask before
   changing BSB.

## Keeping the baseline and BSB in step

The shared rules in these skills come from BSB's Paved Path
(`bundle/paved-path/programming/`); the mapping is in
`.agents/skills/guidelines/references/sources.md`. When one of those
concepts changes, propose the matching change to the baseline repository.
A rule added to the baseline that BSB does not hold is a candidate for
BSB, written from the maintainer's own words only.
