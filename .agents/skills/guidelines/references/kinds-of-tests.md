<!--
Adapted from ArjanCodes/agent-baseline,
.agents/skills/guidelines/references/kinds-of-tests.md at commit 46e832c (2026-12-21). Copyright (c) 2026 ArjanCodes, MIT licence:
LICENSES/ArjanCodes-agent-baseline-MIT.txt in the baseline repository.
-->

# Kinds of tests

Guidance for picking the kind of test when you write one, not a rule. The
rules are under "Tests" in the `guidelines` skill: realistic fixtures, no
production, behaviour rather than implementation, a test that fails
without the change.

## Start from what the project has

- Use the kinds of tests and the tools the project already has. A kind
  below that needs a tool the project lacks (Hypothesis, a fuzzer, a
  golden-file helper) is a suggestion for the maintainer, not something to
  add with the change: a new tool is a new dependency.
- When the `project` skill names the kinds of tests the project uses, it
  wins over this file.

## Which kind fits

Look at what the behaviour does. More than one can fit; pick the one that
would catch the bug you fear most, at the lowest cost.

- **Unit test.** Pure logic with a few cases. Often the right choice, and
  the cheapest to run and read.
- **Property-based test.** Logic with many possible inputs, where a rule
  must hold for all of them. In scientific code: unit algebra (a converted
  value converts back; dimensions match), uncertainty propagation (zero uncertainty in gives zero
  out; independent variances add in a sum; an exact scale factor scales
  the uncertainty by the same factor), masks and
  binning (no counts created or lost), symmetries and limits of a model.
  When the input comes from outside and can be malformed (a file header, a
  metadata field), fuzzing fits too.
- **Golden-file (snapshot) test.** The output is a contract that other
  people or programs read: an NXcanSAS file, a reduced curve, a report, an
  event-model document stream, a request to a service. Compare the output
  with a committed reference file, within stated tolerances for numbers,
  and regenerate the reference only deliberately, with the reason in the
  commit message.
- **Differential test.** Two implementations must agree: a simulator and
  the mock built from bench data, an old pipeline and its replacement, a
  fast kernel and a slow reference one, a fake service and the real one.
  Run the same inputs through both and compare, within stated tolerances.
- **Integration test.** The code's path crosses a database, a catalogue,
  an outside service or a process boundary. Run the real code, with fakes
  only for the outside services, at their boundary, and test every back
  end the software supports.
- **Contract test.** The code depends on an outside API or file layout.
  Beside the test above, check that the API itself still behaves as the
  code and its fake expect.
- **Model-based test.** Rules apply to sequences of actions, such as an
  instrument's state machine or a run's lifecycle. Run random sequences
  and compare each step with a simple model of the rules.
- **Hardware acceptance test.** Behaviour that crosses a hardware or
  RunEngine boundary. Excluded from the default run, scripted, and run on
  bench days against the test matrix; the results go into the evidence
  files the `project` skill names.

## Signs the kind is wrong

- The test mocks most of what the code does: an integration test would
  show more.
- It needs a dozen hand-picked examples to feel safe: a property-based
  test may cover them.
- It breaks when the code is refactored but the behaviour is not: it tests
  internals.
- Its expected numbers were copied from the code's own output without a
  check: it only proves the code agrees with itself. Derive the expected
  values independently (by hand, from a reference implementation, or from
  a published value) and say where they come from.
