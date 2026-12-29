# Testing and release

Create the development environment from the lock file with `uv`:

```bash
uv sync --locked --all-extras
```

Prefer focused tests for changed behavior:

```bash
uv run --locked pytest -q tests/path/to/test_file.py
```

Run broader environments when a shared contract changes. Each tox environment
also installs from `uv.lock` (tox-uv's lock runner):

```bash
uv run --locked tox -e lint
uv run --locked tox -e py312
uv run --locked tox -e docs
uv run --locked tox -e linkcheck
```

Change dependencies in `pyproject.toml`, then run `uv lock` (or
`uv lock --upgrade-package NAME` for a targeted upgrade), and commit
`pyproject.toml` and `uv.lock` together. CI fails when the lock file is out of
date (`uv lock --check`).

Documentation changes must pass the README QuickStart test, generated-module
freshness check, Sphinx warnings-as-errors build, and relevant link checks.

Version and changelog updates are produced by the release-preparation workflow
after changes reach `main`. Local version inspection must use
`uv run --locked --group ci semantic-release version --print`; do not create
release tags from a feature branch.

Merging the release-preparation pull request sets the new version, and the
release job on that merge commit tags it and starts publishing. If that job
fails, for example on a GitHub server error, re-run that workflow run before
merging anything else. Later pushes to `main` do not take over the tag: their
release job fails with "this commit did not set version …" until the version's
own commit is tagged.
