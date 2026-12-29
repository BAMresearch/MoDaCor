---
name: project
description: "What is specific to this repository: where to start, its commands and checks, contracts, boundaries, hardware rules, its place in Brian's Scattered Brain, and the gotchas. Read it with the `guidelines` skill before the first change; where it says more than the shared skills, it wins."
---

# PROJECT_NAME

This skill belongs to this repository; the baseline sync never changes
it. Keep it short and current: rewrite what is out of date.

## Start here

- Status: (prototype, in use, maintained, deprecated)
- Current state: `docs/current-state.md`
- Plan: (the plan document, if one is open)
- Architecture: `docs/architecture.md`

## Commands and checks

- Set up: `uv sync --locked`
- Focused tests: `uv run --locked pytest tests/PATH -q`
- Full checks, before reporting work as done or committing:
  - `uv run --locked pytest`
  - `uv run --locked ruff check .`
  - `uv run --locked ruff format --check .`
  - `uv run --locked mypy src`

## Contracts

Read the relevant one before designing or changing a component.

- (component or kind of change): (document and section; the authoritative
  source files)

## Boundaries

- (what belongs in this repo, and what belongs elsewhere)

## Hardware

No hardware access: agents do not touch instruments from this repo.
(Or: the tiers, what each allows, and who confirms what.)

## Git

- Push to branches other than `main`; the maintainer merges.
- (Pre-stable versioning rule, if any; see the `release` skill.)

## Knowledge

- Project bundle: `bundle/` (the `project-bundle` skill), or "not yet
  created; it will live in ..." (a private place when the repository is
  public and the knowledge is not).
- In Brian's Scattered Brain: `bundle/programming/CONCEPT.md` (the `bsb`
  skill), or "not yet summarised".

## Gotchas

One line each: what goes wrong, and what to do instead.

- (none yet)
