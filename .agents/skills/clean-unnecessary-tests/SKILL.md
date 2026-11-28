---
name: clean-unnecessary-tests
description: "Audit and remove behaviorally unnecessary COLEMAN tests after refactors, feature removal, or slow and inflated test runs, using reviewed redundancy and timing evidence while preserving critical contracts."
---

# Clean Unnecessary COLEMAN Tests

Use this skill for test-suite hygiene and explicitly requested test cleanup.
Follow the repository's `AGENTS.md` for source scope, qualification, local review
and delivery. A slow test is a place to investigate, not evidence for deletion.

## Keep tests about behavior

Name the caller-visible contract and its existing public boundary before
changing a test. Prefer assertions on decisions, complete state, refusals and
recoverable artifacts over a helper's shape or an internal collaborator's calls.
An internal assertion can still protect a documented callback, durable
acknowledgement or mathematical law; replace it only with equivalent evidence.

For a new behavior or real bug, add one focused failing example, verify its
failure reason, and make the smallest correction before the next example.
Use independent expected values. Keep one coherent behavior per case; a full
accounting or recovery contract can need several related assertions. Avoid
inventing whole test matrices for speculative implementations or adding a test
that merely copies the current code to satisfy a refactoring ritual.

Use focused fast feedback while editing. Prefer real owned components and
controlled substitutes at external boundaries when needed. Keep independent
storage/accounting checks when they establish promised durable or scientific
behavior. Measure integration work under its actual contract rather than imposing
a blanket unit-test time target or replacing the main component with mocks.

## Establish the baseline

Identify the actual branch, commit, source tree, environment, collection and
measurement configuration. Reuse a recent complete baseline when its context
is applicable; otherwise measure one before deletion. A historical run may guide
the audit but cannot certify changed sources. Disclose intervening production,
dependency, worker, instrumentation, cache or host differences in comparisons.

Inspect retained JUnit reports and logs before launching another full run.
Record collected IDs, outcomes, skips, raw SDK line/branch coverage and wall
time. Rank slow cases and modules; summed case durations from parallel workers
are not elapsed wall time. Check whether expensive fixture/build repetition or
a long integration case dominates before pruning cheap parameterized cases.

## Review a read-only removal plan

Read the complete test, fixtures, tested implementation and relevant regression
history. Classify a candidate only when the evidence supports one of these:

- **Duplicate behavior:** the same input boundary, state, failure mode and
  assertion are already exercised by a named surviving test in an equivalent
  fixture, codec/version, domain, transport and installation context.
- **Language or static-type tautology:** the case only restates a language or
  proven static guarantee and exercises no runtime contract. Python annotations
  do not enforce runtime validation; malformed JSON, units, finite values,
  schema versions and missingness tests are behavioral contracts.
- **Mock-only or ineffective exercise:** the test merely verifies its own mock
  configuration, or has no observable assertion in its body, helpers, fixtures
  or subprocess. `pytest.raises`, oracle checks and a checked real driver exit
  are assertions. Mocking a collaborator can still test meaningful routing,
  security, recovery or side-effect behavior.
- **Removed behavior:** the feature and supported compatibility path are
  actually gone. Optional capabilities, refusal paths and old artifact readers
  are not dead code merely because they are unavailable in one environment.

For every candidate, record exact node IDs/parameters and source hashes, its
purpose or bug provenance, removal reason, surviving equivalent IDs and
assertions, material context differences, measured timing contribution and
remaining risks. Inspect transitive assertions and fixture differences;
matching names, ASTs or coverage lines alone do not prove duplication.

Publish the concrete plan in the active task record or progress update and
obtain an independent peer review before deletion. An already authorized cleanup
does not need another user permission gate. If equivalence is uncertain, keep
the case and report why. Do not turn automatic skill selection into permission
to broaden the user's task.

## Preserve the actual contracts

Preserve regression evidence for real bugs; public API, security, permissions
and critical domain flows; independent scientific oracles; and distinct
serialization, old-reader, units, missingness and numerical boundaries.
Keep meaningful interruption, acknowledgement, checkpoint continuation,
original-producer feedback, duplicate delivery, concurrent writer, import and
noneditable installed-package evidence. A shorter mocked test does not replace
a required real end-to-end flow. Preserve explicit work, memory and time limits.

Tests at the same source lines can expose different mistakes. Retain genuinely
different boundaries, modes and fault timings. Reduce repeated exercise or
fixture work only when its behavioral obligations survive, and document the
mapping. Never replace an independent oracle with the production helper.

## Make small, reviewable changes

Delete or consolidate only the reviewed unnecessary cases in small cohesive
batches. Preserve assertions when sharing setup eliminates duplicated work.
Run the affected surviving tests and examine raw coverage after each meaningful
batch. Keep source coverage files, the production denominator, measured SDK
resources and instrumentation intact; do not add exclusions, weaken assertions,
change thresholds or move required tests behind optional skips to improve time.

Use focused feedback during editing, then run the repository's required complete
qualification once the final candidate is frozen. Do not rerun the full suite
for each deletion or combine coverage from different candidates. Review all
changed paths, including tests and skill Markdown, under the pinned local
OpenCodeReview workflow in `AGENTS.md`; its preview is not review approval.

## Report the result

Report removed/consolidated IDs and their reviewed surviving equivalents,
preserved critical contracts, before/after collection and raw coverage, original
SDK denominator, actual commands/outcomes and elapsed time. Separate observed
time changes from estimates and causal claims; disclose changed context and
single-run variation. Include retained candidates and their reasons when a slow
test is necessary. Zero removals is valid when no safe redundancy is found.

## Background references

These are references for test design, not additional permissions or required
installations. Apply the COLEMAN contracts and the user's existing assignment.

- [Matt Pocock's TDD guidance](https://github.com/mattpocock/skills/blob/bbadaa631c37af594e5a05c9cefacd9956136b18/skills/engineering/tdd/SKILL.md)
  and its [test examples](https://github.com/mattpocock/skills/blob/bbadaa631c37af594e5a05c9cefacd9956136b18/skills/engineering/tdd/tests.md).
- [Python clean-tests guidance](https://github.com/ertugrul-dmr/clean-code-skills/blob/1b6b3cc1264b8fbe921c65002d05a3bf90ede178/skills/python/clean-tests/SKILL.md):
  boundary cases, explained skips, repeatability and fast feedback. Interpret
  these by behavior and test context, not a mechanical assertion-count rule.
