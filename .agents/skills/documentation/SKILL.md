---
name: documentation
description: "Keep the project documented and the documentation current, with the architecture drawn as a Mermaid diagram in docs/architecture.md. Use when starting a project, when a change adds, removes or renames a part, a boundary, a data format, a command, a configuration key or a main flow, at a milestone, and in the housekeeping passes."
---

# Documentation

Every project is documented, and its documentation is kept up to date. A
reader, or an agent, takes the current text as current: a stale document
is worse than none.

## What every project has

- `README.md`: what it is for, its status, how to install and use it, and
  where the rest of the documentation is.
- `docs/`: the user documentation (how to use it), and the design
  documentation (why it is built the way it is, plans, decisions).
- `docs/current-state.md`: what works, what is broken, the next steps;
  under about 120 lines. Template:
  `.agents/skills/documentation/templates/current-state.md`.
- `docs/architecture.md`: the parts, how they connect, and how data flows
  through them, as a Mermaid diagram with a short text around it. Template:
  `.agents/skills/documentation/templates/architecture.md`.
- A changelog, written by the release tooling (the `release` skill).

## Keep it current

- **Rewrite, don't append.** When a document is out of date, rewrite the
  part that is wrong. History goes in the changelog, the git log, a
  decisions document or evidence files, never as a diary in the document.
- **Change the documentation with the code.** A change that alters
  behaviour, a command, a configuration key, a data format or a procedure
  updates the user documentation and the affected examples and notebooks
  in the same pull request. A change that adds, removes or renames a part,
  a boundary, a stored format or a main flow updates
  `docs/architecture.md` and its diagram in the same pull request.
- **Milestones.** At a milestone, rewrite `docs/current-state.md`, and
  check the quickstart and the user guide against the code.
- No dates or status in module headers: they go stale. Status lives in
  `docs/current-state.md` and the `project` skill.

## The architecture document

- One Mermaid `flowchart` of the parts (packages, modules, services,
  processes, instruments, stores) and the arrows between them, labelled
  with what passes (data, commands, configuration). A second diagram only
  where one would be unreadable, for example a `sequenceDiagram` of a run.
- Under the diagram: one or two lines per part, naming its path in
  backticks, and the boundaries the `project` skill guards.
- The first lines name the commit it describes:
  `Describes commit abc1234 (YYYY-MM-DD).` Update that line whenever you
  bring the document up to date.
- Keep the Mermaid syntax plain: no HTML in labels; quote any label with
  brackets, parentheses or punctuation (`A["reader (HDF5)"]`).

## Check it

`sh .agents/skills/documentation/check-architecture.sh` checks that:

- every path in backticks in `docs/architecture.md` exists (from the
  root, or from a folder boundary such as `adapter/app.py`), and every
  other name in backticks is the name of a tracked file or occurs in the
  tracked files;
- the document names a commit, and how many commits since then changed
  code; it warns above a threshold (default 20, or the first argument);
- the Mermaid diagrams parse, when `npx` is available.

The arguments are the threshold and the document, for a project that keeps
it elsewhere: `sh .agents/skills/documentation/check-architecture.sh 20 docs/technical/architecture.md`.

Run it after changing the architecture document, and in the full pass of
the `housekeeping` skill.
