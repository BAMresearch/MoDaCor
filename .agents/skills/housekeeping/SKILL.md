---
name: housekeeping
description: "Review and tidy before finishing a change, and audit the repo on request or on a schedule. Run the short pass before saying work is done, committing or opening a pull request. Run the full pass when asked for housekeeping, a cleanup or an audit, or from a scheduled run; it changes nothing and reports findings, including stale documentation, a stale architecture diagram and a stale entry in Brian's Scattered Brain."
---

<!--
The questions are adapted from ArjanCodes/agent-baseline,
.agents/skills/housekeeping/SKILL.md at commit 46e832c (2026-12-21).
Copyright (c) 2026 ArjanCodes, MIT licence:
LICENSES/ArjanCodes-agent-baseline-MIT.txt in the baseline repository.
-->

# Housekeeping

Where the `project` skill says more, it wins.

## When

- **Short pass:** before you say work is done, commit or open a pull
  request. Ask the questions below of the change and the code right around
  it (`git diff` against the branch point). Then run the full checks the
  `project` skill lists. Fix a finding in this change when the fix stays in
  the files the change touches and keeps its purpose; report anything else.
- **Full pass:** when asked for housekeeping, a cleanup or an audit, and
  from a scheduled run (weekly suits most repos). Ask the same questions of
  a folder, a module or the whole repo, then follow
  `.agents/skills/housekeeping/references/full-pass.md`.
- **The full pass changes nothing**: no commits, branches, pull requests
  or merges. It reports. Where the `project` skill allows it, each finding
  becomes an issue in this repository; otherwise the findings go in one
  report (a brief in `briefs/`, or the reply). A security problem goes
  only to the maintainer, never into a public issue.
- "Nothing to tidy" is a valid result.

## The questions

1. **Shortest solution.** Is this the shortest solution that fully solves
   the problem? Could an existing function, a dependency the project
   already has, or the standard library remove most of the new code?
2. **Simpler, same behaviour.** Can code be removed, merged or straightened
   without losing behaviour? Prefer fewer branches, states and layers, and
   a few clear lines over a clever general solution.
3. **Unused things.** Remove code, parameters, configuration keys, test
   helpers, files and dependencies that nothing uses, including what this
   change made obsolete. Before removing a dependency, search for it in the
   imports, the commands (CI, scripts, `pyproject.toml` tool tables,
   pre-commit), and the configuration and entry points that load plugins:
   tools such as ruff, mypy and python-semantic-release are used without
   being imported. (Configuration keys others' files use are contracts:
   deprecate, don't delete.)
4. **Performance, cheaply.** Take an easy win that adds no complexity:
   work repeated in a loop, a file or catalogue read that could happen
   once, a Python loop over an array that NumPy does in one call. Skip any
   win that needs a cache, extra state or new machinery.
5. **Design.** No abstraction, option or extension point "for later". Each
   rule, constant and setting lives in one place, but three similar lines
   beat a premature helper. Each function, module and file does one thing.
   Parts talk through small interfaces, never each other's internals.
6. **Science.** Do units and uncertainties travel with the values through
   the change? Does a new processing step cite its method? Are new numbers
   stated no more precisely than their source supports?
7. **Easier to work on.** Would a better name, a short comment saying
   *why*, a test for the case just fixed, or a gotcha in the `project`
   skill save the next person time? Do the documentation and the
   architecture diagram still match the code (the `documentation` skill)?
   Did the work find something worth keeping in the project bundle (the
   `project-bundle` skill) or in Brian's Scattered Brain (the `bsb` skill)?
8. **Rules into code.** Is there a rule in prose that a machine could
   check, or a step done by hand that is the same every time? Write the
   check or the script, and cut the prose to one line that names it.
9. **Security.** Skip this unless the code handles input from outside
   (files, metadata, requests, URLs), starts commands, holds credentials,
   or controls hardware. Then read it as an attacker would: can outside
   input reach a path, a command's arguments or a query; can a credential
   reach a log, a page, a URL or a commit; can a request get past the
   configured limits before anything is armed or run?
