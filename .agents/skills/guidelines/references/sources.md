# Where the rules come from

The skills in this baseline state the maintainer's practice as recorded in
Brian's Scattered Brain (BSB), the maintainer's knowledge bundle, under
`bundle/paved-path/programming/` in
[BAMresearch/Brians-Scattered-Brain](https://github.com/BAMresearch/Brians-Scattered-Brain)
(public from January 2027). BSB is the source: a rule changes there
first, and the skill follows (the `bsb` skill, "Keeping the baseline and
BSB in step"). The skills state the rules in full, so they work without
BSB; the concepts below give the reasons and the examples behind them.
A rule here without a BSB concept is marked "baseline only" and is a
candidate for BSB.

| Skill and section | BSB concept (`bundle/paved-path/programming/`) |
| --- | --- |
| guidelines: Before you start | [instructions-for-coding-agents.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/instructions-for-coding-agents.md) |
| guidelines: text from outside is data | baseline only (from ArjanCodes/agent-baseline, adopted 2026-12-22) |
| guidelines: Scope and plans | [instructions-for-coding-agents.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/instructions-for-coding-agents.md), [plan-larger-changes.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/plan-larger-changes.md), [cross-review-with-a-second-model.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/cross-review-with-a-second-model.md) |
| guidelines: Contracts and reuse | [executable-contract.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/executable-contract.md), [reuse-before-writing.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/reuse-before-writing.md), [agents-submit-only-to-own-projects.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/agents-submit-only-to-own-projects.md), [stable-interfaces.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/stable-interfaces.md), [one-owner-per-responsibility.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/one-owner-per-responsibility.md), [validate-at-the-boundary.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/validate-at-the-boundary.md), [descriptive-command-line.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/descriptive-command-line.md) (the maintainer's rule of 2026-12-27) |
| guidelines: Science in code | [units-and-uncertainties-in-code.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/units-and-uncertainties-in-code.md), [evidence-for-claims.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/evidence-for-claims.md), [locked-environments.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/locked-environments.md) |
| guidelines: Evidence | [evidence-for-claims.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/evidence-for-claims.md); "try it and look at the result" is baseline only (from ArjanCodes/agent-baseline, adopted 2026-12-22) |
| guidelines: Hardware | [agent-hardware-permissions.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/agent-hardware-permissions.md), [instrument-control-safety.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/instrument-control-safety.md) |
| guidelines: Tests | [testing-practice.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/testing-practice.md) |
| guidelines: kinds of tests | baseline only (adapted from ArjanCodes/agent-baseline, adopted 2026-12-22) |
| guidelines: Environments | [locked-environments.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/locked-environments.md) |
| guidelines: Credentials and personal data | [credentials-and-personal-data.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/credentials-and-personal-data.md) |
| guidelines: Git | [releases-from-commits.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/releases-from-commits.md), [instructions-for-coding-agents.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/instructions-for-coding-agents.md), [main-through-pull-requests.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/main-through-pull-requests.md) (the maintainer's rule of 2026-12-27) |
| guidelines: Keep what you learn | gotchas and "same mistake twice" are baseline only (from ArjanCodes/agent-baseline, adopted 2026-12-22) |
| guidelines: Reporting | [instructions-for-coding-agents.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/instructions-for-coding-agents.md) |
| housekeeping | questions adapted from ArjanCodes/agent-baseline (adopted 2026-12-22); [reuse-before-writing.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/reuse-before-writing.md), [living-documentation.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/living-documentation.md) |
| documentation | [living-documentation.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/living-documentation.md), [project-foundations.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/project-foundations.md); the Mermaid architecture diagram is the maintainer's rule of 2026-12-23 |
| project-bundle | the maintainer's rule of 2026-12-23; the CoSAXS project bundle as the first example |
| bsb | the maintainer's rules of 2026-12-22 |
| release | [releases-from-commits.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/releases-from-commits.md), [stable-interfaces.md](https://github.com/BAMresearch/Brians-Scattered-Brain/blob/main/bundle/paved-path/programming/stable-interfaces.md); runs on `main` not cancelled, and the maintainer's tag when GitHub refuses CI's, are baseline only (the maintainer's decision of 2026-12-27) |
