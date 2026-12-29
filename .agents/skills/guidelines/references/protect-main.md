# Protect `main`

How to make `main` accept changes only through pull requests with
passing checks (the `guidelines` skill, "Git"). The maintainer sets it
up; it needs admin rights on the repository.

The ruleset in `.agents/skills/guidelines/templates/ruleset-main.json`
is the one this baseline's own repository uses. It applies to the
default branch and:

- blocks deleting it and force-pushing to it;
- requires a pull request, with 0 approvals: a maintainer working alone
  cannot approve their own pull request, so more would lock them out;
- requires the CI check named `check`, reported by GitHub Actions
  (`"integration_id": 15368`), to pass;
- lets nobody bypass it.

## With gh

Put the name of the repository's own CI job in `"context"` first (as
`gh pr checks` shows it). If the check comes from another CI service
than GitHub Actions, change `"integration_id"` to that app's, or remove
it to accept the check from any source. Then:

```sh
gh api -X POST repos/OWNER/REPO/rulesets \
  --input .agents/skills/guidelines/templates/ruleset-main.json
```

## In the browser

Settings, Rules, Rulesets, New ruleset, New branch ruleset:

1. Name it ("main: pull requests only"); Enforcement: Active.
2. Target branches: Add target, Include default branch.
3. Leave the bypass list empty.
4. Tick "Restrict deletions", "Block force pushes", "Require a pull
   request before merging" (0 approvals) and "Require status checks to
   pass", and add the CI job.
5. Save.

## Afterwards

- A direct `git push` to `main` is refused; a pull request whose checks
  pass can be merged.
- Only a check from a run started by an event such as `pull_request` or
  `push` counts for the ruleset; a run started by hand
  (`workflow_dispatch`) does not, even when it passes on the same
  commit. A pull request opened with the workflow token (a release pull
  request, the skills sync) gets its `pull_request` run held until
  someone approves it: approve it on the pull request ("Approve and
  run"), and the pull request can merge once it passes.
- Workflows that push tags or other branches are not affected.
