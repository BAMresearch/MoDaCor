# Full pass

Read-only: change nothing, report everything. To try something, such as
whether a suppression is still needed, work in a throwaway copy and remove
it afterwards.

## Steps

1. **The questions.** Ask the questions of the `housekeeping` skill of the
   scope you were given (a folder, a module, the whole repo).
2. **Checks.** Run the full checks the `project` skill lists, and report
   failures and warnings.
3. **Suppressions.** List `noqa`, `type: ignore`, skipped and xfailed
   tests, and excluded paths. For each, say whether it is still needed.
4. **Dependencies.** `uv lock --upgrade --dry-run` (or `uv tree --outdated`)
   for updates; report the ones that matter, never apply them here. Note
   any dependency that is archived, deprecated or no longer maintained.
5. **Documentation.** Run the documentation check of the `documentation`
   skill. Report documents that no longer match the code, and how many
   commits the architecture document is behind.
6. **Project bundle.** If the project has one (the `project-bundle` skill):
   concepts that the code or the data have since contradicted, findings
   from recent work that are not in it yet, and findings that hold beyond
   the project and belong in Brian's Scattered Brain.
7. **Brian's Scattered Brain.** Run "Is the summary still true?" of the
   `bsb` skill for this repository.
8. **Skills.** Paths, commands and names in the `project` skill that no
   longer exist; gotchas that a check now covers.

## Report

One list, most important first. For each finding: where (file and line, or
concept), what is wrong, and the smallest fix. Group the dependency
updates in one finding. Say which steps you could not run, and why.
