# Quick Steps Manual: Mid-Front Construction and PR Workflow for fast-weights

Version: 1.0
Audience: Contributors, reviewers, and maintainers
Scope: How to build a mid-front construction change in fast-weights, validate it, and open a reviewable pull request.
Status: Living document â€” update when commands, paths, or workflow change.

Note on terminology: This manual treats "mid-front constriction" as "mid-front construction" (the integration seam between design-space axes and search/refinement). If "constriction" was intended literally (a narrowing/restriction of the search front), the same workflow applies â€” define the restriction, implement it at the adapter/search boundary, test it, and document whether ranking changed. PR in this manual means pull request.

Note on paths: File paths in this manual are examples based on the repository's documented layout. Verify them against the current git ls-files before editing; if a path has moved, update this manual in the same PR.

---

## Table of Contents

- Quick Steps Summary
- Page 1 â€” Scope, Definitions, and Success Criteria
- Page 2 â€” Prerequisites and Environment Setup
- Page 3 â€” Repo Orientation and Mid-Front Architecture Map
- Page 4 â€” Baseline Verification Before Construction
- Page 5 â€” Plan the Mid-Front Construction
- Page 6 â€” Implement the Mid-Front Construction
- Page 7 â€” Local Validation and Smoke Search
- Page 8 â€” Heavy-Load Refinement and Analysis
- Page 9 â€” Documentation and Evidence Packaging
- Page 10 â€” Prepare the Pull Request
- Page 11 â€” Review Loop and PR Hygiene
- Page 12 â€” Merge, Release, and Retrospective
- Appendix A â€” Contributor Checklist
- Appendix B â€” Command Card
- Appendix C â€” PR Description Template
- Appendix D â€” Issue Template
- Appendix E â€” Glossary

---

## Quick Steps Summary â€” One-Page Overview

1. Clone the repo and create a virtual environment.
2. Install the package in editable mode with dev dependencies.
3. Run the baseline demos and the test suite.
4. Map the mid-front layer: axes â†’ adapters â†’ search â†’ refinement â†’ report.
5. Open an issue and write acceptance criteria.
6. Create a focused branch.
7. Implement the mid-front construction change with a test.
8. Run unit tests, demos, and a smoke exhaustive search.
9. Run heavy-load refinement and analysis if the change is ranking-affecting.
10. Update docs, RESULTS.md, and reproduction evidence.
11. Prepare and open the PR with the template in Appendix C.
12. Review, merge, release, and write a short retrospective.

Estimated time: 1â€“3 hours for a small change; 1 day+ if heavy-load refinement is required.

---

## Page 1 â€” Scope, Definitions, and Success Criteria

Page goal: Align on what "mid-front construction" means here, what a PR must contain, and what makes a change acceptable.

### 1.1 Purpose

A manual that begins with commands without first defining scope produces fast work that is hard to review and risky to merge. This page creates the shared vocabulary the rest of the manual depends on.

### 1.2 What mid-front construction means in this repository

fast-weights is organized as a pipeline:

space axes â†’ adapter / Brute Genius space â†’ search/refinement â†’ analysis â†’ report

The mid-front construction layer is the seam between those stages. It is not the primitive implementation and not the final report. It is the logic that turns axes (FastWeightAxis, ProgrammerAxis) and adapters into something the search and refinement stages can evaluate consistently.

A mid-front construction change is any change that alters how the design space is assembled, adapted, filtered, or handed to search and refinement. Examples:

- Adding a new adapter path into a Brute Genius space.
- Changing how two axes are combined.
- Adding a guardrail that rejects invalid grid combinations.
- Making an implicit construction rule explicit.
- Changing which candidates survive from coarse search into heavy-load refinement.

It does not include unrelated refactors, formatting-only churn, or undocumented scoring changes.

### 1.3 What a PR must contain

A pull request is a reviewable proposal, not just a diff. It must answer:

1. What problem does this solve? Link the issue or state it directly.
2. What changed at the mid-front seam? Name the adapter, axis combination, filter, or rule.
3. How was it tested? List unit tests, demos, smoke search, and any refinement run.
4. Did ranking change? If scoring or candidate selection could be affected, state it and attach evidence.
5. How can it be rolled back? State risk and the revert strategy.

### 1.4 Non-goals

- No redesign of the scoring model.
- No replacement of Brute Genius or the exhaustive search.
- No changes to published results unless the issue explicitly calls for it.
- No broad refactors bundled with a construction change.
- No silent changes to grid defaults or scoring semantics.
- No unbounded scope: if the change needs new axes, adapters, scoring, reports, and docs all at once, split it into a sequence of PRs.

### 1.5 Success criteria

A mid-front construction PR is acceptable when:

1. pytest -q passes.
2. demo_fast_weights.py and plan_and_launch.py still run.
3. New behavior is covered by at least one direct test (not only an integration demo).
4. A smoke exhaustive search completes and produces valid JSONL if the search boundary was touched.
5. Heavy-load refinement is run or explicitly deferred with justification if ranking could change.
6. Docs are updated wherever commands, workflow, or interpretation changed.
7. The PR description contains a reproduction path a reviewer can follow.

### 1.6 Acceptance criteria template

Write 3â€“5 criteria before implementation:

- Given the current construction path, when input/configuration X is used, then the output has property Y.
- Given existing grid defaults, when the new path is enabled, then defaults are unchanged unless the issue allows otherwise.
- Given a limited smoke search, when it completes, then the JSONL has the expected fields and no malformed rows.
- Given the full suite, when pytest -q runs, then all tests pass.
- Given a ranking-affecting change, when refinement runs, then before/after ranking evidence is attached.

### 1.7 Risk and rollback

State risk specifically. "Low risk" is not useful. Example: "This change only affects the adapter path used by the smoke search; the default full search path is unchanged, and the new test covers adapter output." If the change touches persisted results or report generation, say whether artifacts must be regenerated.

### 1.8 Exit checklist

- [ ] I can define mid-front construction in one paragraph.
- [ ] I can name the pipeline seam my change will touch.
- [ ] I have written a problem statement.
- [ ] I have written 3â€“5 acceptance criteria.
- [ ] I have listed non-goals.
- [ ] I know what evidence the PR will need.

---

## Page 2 â€” Prerequisites and Environment Setup

Page goal: Produce a clean, reproducible local environment and record it for the PR.

### 2.1 Prerequisites

- Git installed and configured (git config --get user.name, user.email).
- Python version matching the repo's requirement (check pyproject.toml or setup.cfg).
- Ability to create a virtual environment (venv or virtualenv).
- A terminal and a text editor.
- Optional: gh CLI for opening PRs from the terminal.

### 2.2 Clone and enter the repository

```bash
git clone https://github.com/ljrseals-dev/fast-weights.git
cd fast-weights
```

### 2.3 Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows (cmd)
# .venv\Scripts\Activate.ps1     # Windows (PowerShell)
```

Confirm you are inside the environment:

```bash
which python        # should point into .venv
python --version
```

### 2.4 Upgrade pip and install the package in editable mode

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

-e makes the install editable so your source edits take effect immediately. [dev] pulls in development dependencies (test runner, linters, etc.). If the repo uses a different extras name, check pyproject.toml and substitute it.

### 2.5 Verify the install

```bash
python -c "import push_pull_fwp; print('import ok')"
```

If the import fails, check:

- Are you in the activated venv?
- Did pip install -e ".[dev]" complete without errors?
- Does the package name in the repo match the import name? (Verify with ls at the repo root.)

### 2.6 Optional: install the GitHub CLI

```bash
gh auth status
```

If authenticated, you can open PRs with gh pr create --web later. This is optional; the browser flow works fine.

### 2.7 Record your environment for the PR

Capture the details a reviewer needs to reproduce your results:

```bash
python --version
pip --version
uname -a            # or: systeminfo (Windows)
git rev-parse HEAD  # the commit you started from
```

Paste these into a scratch note. You will add them to the PR's "Reproduction" section on Page 10.

### 2.8 Common setup failures and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| ModuleNotFoundError on import | venv not active, or install failed | Reactivate venv; re-run pip install -e ".[dev]" |
| Dependency conflict during install | stale pip resolver state | pip install --upgrade pip then retry; consider a fresh venv |
| pytest: command not found | dev extras not installed | Re-run pip install -e ".[dev]" |
| Wrong Python version | system default is too old/new | Create the venv with the required interpreter: python3.11 -m venv .venv |

### 2.9 Exit checklist

- [ ] Repo cloned and .venv created.
- [ ] pip install -e ".[dev]" completed cleanly.
- [ ] Package imports successfully.
- [ ] Environment details recorded for the PR.

---

## Page 3 â€” Repo Orientation and Mid-Front Architecture Map

Page goal: Locate the mid-front seam before editing so the diff stays focused.

### 3.1 The pipeline

```
space axes  â†’  adapter / Brute Genius space  â†’  search/refinement  â†’  analysis  â†’  RESULTS.md
```

Draw this on paper. Mark the seam your change will touch. A contributor who cannot point to the seam is not ready to implement.

### 3.2 Likely files (verify against the current tree)

| Concern | Example path |
|---|---|
| Axes and design space | push_pull_fwp/space.py |
| Analysis (Pareto, main effects, interactions) | push_pull_fwp/analysis.py |
| Primitives + push/pull demo | examples/demo_fast_weights.py |
| Small ranking demo | examples/plan_and_launch.py |
| Full grid search | examples/exhaustive_search.py |
| Heavy-load refinement and report | examples/refine_and_report.py |
| Tests | tests/ |
| Published results | RESULTS.md, results/results.jsonl.gz |

Verify with:

```bash
git ls-files | grep -E 'space|analysis|examples|tests'
```

If a path differs, update this manual in the same PR (see Page 9).

### 3.3 The "mid-front seam" in practice

The seam is wherever one of these happens:

- An axis object is converted into a searchable set of values.
- Two axes are combined into a grid.
- The grid is filtered or de-duplicated.
- The grid is adapted into a Brute Genius space.
- Candidates are handed from coarse search to refinement.

If your change touches any of these, it is a mid-front construction change and this manual applies.

### 3.4 Reading the code before changing it

Do a 15-minute read pass:

1. Open space.py. Find the axis classes and the grid-combination function. Note the defaults.
2. Open the adapter (if separate). Note the input and output types.
3. Open exhaustive_search.py. Note how it consumes the grid and what it writes.
4. Open refine_and_report.py. Note what it reads and what it produces.
5. Open one test in tests/ that covers the seam. This is the test you will extend.

Take notes on: input types, output types, defaults, and any invariants ("candidate count must be 8,192," "axis order must be preserved," etc.).

### 3.5 Confirm the seam with a quick experiment

In a Python REPL inside the venv:

```python
from push_pull_fwp.space import FastWeightAxis, ProgrammerAxis
# Instantiate, combine, and inspect the grid size and a few samples.
```

Compare the observed grid size to the documented number (e.g., 8,192 points). If they differ, the docs are stale â€” note it and fix it on Page 9.

### 3.6 Exit checklist

- [ ] I can draw the pipeline and mark my seam.
- [ ] I have named the exact file(s) and function(s) I will touch.
- [ ] I have read the adapter, search entry point, refinement entry point, and one relevant test.
- [ ] I have noted defaults and invariants.
- [ ] I have noted any stale docs for Page 9.

---

## Page 4 â€” Baseline Verification Before Construction

Page goal: Prove the repo works before you change it, so any post-change failure is attributable.

### 4.1 Run the full test suite

```bash
pytest -q
```

Record the number of tests and the result (e.g., "20 passed"). If anything fails on a clean clone, stop and report it in the issue before proceeding â€” you must not build on a broken baseline.

### 4.2 Run the demos

```bash
python examples/demo_fast_weights.py
python examples/plan_and_launch.py
```

Record a one-line summary of each output (e.g., "primitives printed; push/pull family enumerated; ranking demo printed top-3").

### 4.3 Run a smoke search

The full exhaustive search can take ~20 minutes on one CPU core. Use a limit or timeout for the baseline:

```bash
python examples/exhaustive_search.py --out /tmp/baseline-results.jsonl --limit 100
```

If --limit is not supported, use a shell timeout:

```bash
timeout 120 python examples/exhaustive_search.py --out /tmp/baseline-results.jsonl || true
```

Then inspect the output:

```bash
wc -l /tmp/baseline-results.jsonl
head -n 1 /tmp/baseline-results.jsonl | python -m json.tool
```

Confirm the JSONL has the expected fields and no malformed rows.

### 4.4 Record the baseline

Create a scratch note (you will paste it into the PR on Page 10):

```
Baseline @ <git rev-parse HEAD>
- pytest -q: <N> passed
- demo_fast_weights.py: ok, <summary>
- plan_and_launch.py: ok, <summary>
- smoke search: <N> rows, fields: <list>
- warnings: <any>
```

### 4.5 Why this matters

Without a baseline, a post-change failure forces the reviewer to guess whether the failure is new. With a baseline, the PR description can say "baseline was 20 passed; after change, 22 passed" â€” a claim the reviewer can verify.

### 4.6 Exit checklist

- [ ] pytest -q passed on a clean clone.
- [ ] Both demos ran.
- [ ] Smoke search produced valid JSONL.
- [ ] Baseline note recorded with commit hash.

---

## Page 5 â€” Plan the Mid-Front Construction

Page goal: Turn the idea into a bounded, reviewable change before writing code.

### 5.1 Open or find the issue

Every non-trivial mid-front change should have an issue. Use the template in Appendix D. The issue is the contract; the PR is the fulfillment.

### 5.2 Write the plan

The issue (or PR draft) should contain:

- Problem statement: what is wrong or missing at the seam.
- Proposed change: the smallest change that fixes it.
- Acceptance criteria: 3â€“5 Given/When/Then statements (Page 1.6).
- Test plan: which existing test you will extend and which new test you will add.
- Risk and rollback: specific, not "low risk."
- Non-goals: what you are deliberately not doing.

### 5.3 Create a focused branch

Start from an up-to-date default branch:

```bash
git checkout main           # or the repo's default branch
git pull
git checkout -b feat/mid-front-construction-<short-name>
```

Use a descriptive slug: feat/mid-front-adapter-guard, fix/mid-front-grid-dedup, etc.

### 5.4 Keep one concern per PR

If your plan lists two unrelated changes, split it. Reviewers approve small diffs faster, and bisecting regressions is easier.

### 5.5 Sizing guide

| Diff size | Review expectation |
|---|---|
| < 50 lines | Quick review; still needs a test |
| 50â€“200 lines | Standard review; test + docs |
| 200â€“500 lines | Split if possible; requires justification |
| 500 lines | Almost always split into a sequence |

### 5.6 Exit checklist

- [ ] Issue exists with problem statement and acceptance criteria.
- [ ] Branch created from the current default branch.
- [ ] One concern per PR confirmed.
- [ ] Test plan written.

---

## Page 6 â€” Implement the Mid-Front Construction

Page goal: Make the smallest correct change at the seam.

### 6.1 Implementation checklist

- [ ] Change is confined to the seam identified on Page 3.
- [ ] Existing invariants and defaults are preserved (or the change is explicitly allowed by the issue).
- [ ] No scoring semantics changed unless planned.
- [ ] Type hints and docstrings added where the repo uses them.
- [ ] At least one new test exercises the new path directly.
- [ ] Configurable behavior has a clear flag and default.
- [ ] No unrelated formatting or refactoring.

### 6.2 Test shape

Add a test near the existing seam test. Example skeleton:

```python
def test_mid_front_adapter_preserves_axis_grid():
    # Arrange: build the axes and the expected grid
    # Act: run the adapter
    # Assert: grid size, order, and defaults are unchanged
    ...
```

Prefer testing the seam function directly over testing through a demo. A direct test fails for the right reason.

### 6.3 Guardrails

If the change introduces a new rule (e.g., "reject axis combinations with duplicate labels"), add a test that asserts the rejection, not just the happy path.

### 6.4 Keep commits meaningful

Small, logical commits make review easier:

```
feat(mid-front): add adapter guard for duplicate axis labels

- Reject duplicate labels at construction time
- Add test_mid_front_adapter_rejects_duplicate_labels
```

### 6.5 Exit checklist

- [ ] Code imports cleanly.
- [ ] Focused test passes.
- [ ] No unrelated churn in git diff.
- [ ] Commits are logical and messaged.

---

## Page 7 â€” Local Validation and Smoke Search

Page goal: Catch integration errors before opening the PR.

### 7.1 Run the suite and demos

```bash
pytest -q
python examples/demo_fast_weights.py
python examples/plan_and_launch.py
```

Compare the test count to the baseline from Page 4. New tests should increase the count; existing tests should still pass.

### 7.2 Run the smoke search

```bash
python examples/exhaustive_search.py --out /tmp/midfront-smoke.jsonl --limit 100
```

Inspect the output:

```bash
wc -l /tmp/midfront-smoke.jsonl
head -n 1 /tmp/midfront-smoke.jsonl | python -m json.tool
```

### 7.3 Check for schema drift

Compare the fields in /tmp/baseline-results.jsonl and /tmp/midfront-smoke.jsonl:

```bash
python - <<'PY'
import json
def fields(p):
    with open(p) as f:
        return sorted(json.loads(f.readline()).keys())
print("baseline:", fields("/tmp/baseline-results.jsonl"))
print("smoke:   ", fields("/tmp/midfront-smoke.jsonl"))
PY
```

If the field set changed, that is a breaking change. Document it in the PR and confirm with the issue that it is intended.

### 7.4 Check for unintended grid changes

If your change touches grid construction, compare the candidate count before and after. An unexpected change in count is a red flag even if tests pass.

### 7.5 Record the validation log

```
Validation @ <branch>, commit <sha>
- pytest -q: <N> passed (baseline <M>)
- demos: ok
- smoke search: <N> rows, fields match baseline: yes/no
- grid count: before <X>, after <Y>
```

### 7.6 Exit checklist

- [ ] Tests pass; count increased by the new tests.
- [ ] Demos run.
- [ ] Smoke search produces valid JSONL.
- [ ] Schema and grid count checked.
- [ ] Validation log recorded.

---

## Page 8 â€” Heavy-Load Refinement and Analysis

Page goal: Determine whether the change affects ranking, and attach evidence.

### 8.1 When this page applies

Run this page if the change can affect which candidates are selected or how they are scored â€” i.e., anything at the adapter, grid, filter, or refinement boundary. If the change is purely a docstring or a non-behavioral refactor, skip to Page 9 and say so in the PR.

### 8.2 Run the full search and refinement

```bash
python examples/exhaustive_search.py --out results.jsonl
python examples/refine_and_report.py results.jsonl --out RESULTS.md
```

If the repo supports a heavy-load flag:

```bash
python examples/refine_and_report.py results.jsonl --heavy-load --out RESULTS.md
```

The README notes that coarse loads saturate and a heavy-load stage is needed for proper ranking. Do not skip it if your change is ranking-affecting.

### 8.3 Analysis checks

- Pareto front: unchanged, or changes explained.
- Main effects / interactions: stable, or changes explained.
- Top-N ranking: compare before/after; attach a diff.

Use the analysis module:

```python
from push_pull_fwp.analysis import pareto_front, main_effects
# Load results.jsonl and compare to the baseline run
```

### 8.4 Attach evidence

In the PR, attach:

- The command(s) run.
- The commit hash.
- A summary table of top-N before/after.
- A one-paragraph interpretation: scoring-neutral or scoring-affecting, and why.

### 8.5 If you cannot run the full refinement

State it explicitly in the PR: "Heavy-load refinement not run; change is expected to be scoring-neutral because <reason>. Requesting maintainer run before merge." Do not silently omit it.

### 8.6 Exit checklist

- [ ] Decision made: scoring-neutral or scoring-affecting.
- [ ] If affecting: refinement run and evidence attached.
- [ ] If neutral: justification written.
- [ ] RESULTS.md updated if ranking changed.

---

## Page 9 â€” Documentation and Evidence Packaging

Page goal: Make the PR reproducible and keep the repo's docs truthful.

### 9.1 Update documentation

- README.md â€” if commands, paths, or workflow changed.
- RESULTS.md â€” if rankings or reports changed.
- Docstrings/comments at the seam.
- This manual â€” if a path or command in it is now stale.

### 9.2 Package the evidence

In the PR, include:

- Test output summary (count before/after).
- Smoke search command and row count.
- Heavy-load command and result, if run.
- Before/after analysis note.
- Environment details from Page 2.7.

### 9.3 Reproduction block

Write a block a reviewer can paste:

```bash
git checkout <branch>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python examples/exhaustive_search.py --out /tmp/smoke.jsonl --limit 100
```

### 9.4 Exit checklist

- [ ] README/RESULTS/manual updated where needed.
- [ ] Reproduction block written.
- [ ] Evidence attached or linked.

---

## Page 10 â€” Prepare the Pull Request

Page goal: Open a clean, reviewable PR.

### 10.1 Pre-PR checks

```bash
git status
git diff --check
pytest -q
```

git diff --check catches whitespace errors. git status confirms no stray files (e.g., .venv, results.jsonl) are staged. Add large artifacts to .gitignore rather than committing them.

### 10.2 Push the branch

```bash
git push -u origin feat/mid-front-construction-<short-name>
```

### 10.3 Open the PR

Use the template in Appendix C. If you have gh:

```bash
gh pr create --web
```

### 10.4 PR title convention

```
feat(mid-front): <short description>
fix(mid-front): <short description>
docs(mid-front): <short description>
```

### 10.5 Exit checklist

- [ ] git diff --check clean.
- [ ] Tests pass.
- [ ] PR opened with template completed.
- [ ] Issue linked.

---

## Page 11 â€” Review Loop and PR Hygiene

Page goal: Respond to review without expanding scope.

### 11.1 The loop

1. Address comments in small commits.
2. Re-run pytest -q after each substantive change.
3. Re-run the smoke search if the seam changed.
4. Update the PR description when behavior or commands change.
5. Resolve conversations only after the reviewer agrees.

### 11.2 Hygiene rules

- No drive-by refactors.
- No force-push after review unless agreed.
- Keep evidence current â€” stale evidence is worse than none.
- If a reviewer asks for a scope expansion, open a follow-up issue instead of expanding this PR.

### 11.3 When to split

If the review reveals the change is larger than planned, split: merge the safe part first, then open a follow-up. A merged small PR is better than a stalled large one.

### 11.4 Exit checklist

- [ ] All blocking comments resolved.
- [ ] CI green.
- [ ] Approvals obtained.
- [ ] Evidence current.

---

## Page 12 â€” Merge, Release, and Retrospective

Page goal: Close the loop and preserve reproducibility.

### 12.1 After merge

- Confirm CI/release workflow passes on the default branch.
- Update changelog or release notes if the repo uses them.
- Verify RESULTS.md and results/results.jsonl.gz match the merged code.
- Close the issue.

### 12.2 Retrospective (3 bullets)

- What worked: e.g., "the smoke search caught a schema drift the unit test missed."
- What was risky: e.g., "the adapter change could have silently dropped candidates."
- What to document next time: e.g., "add the grid-count check to the manual's Page 7."

Append the retrospective to the issue or a docs/retrospectives.md file.

### 12.3 Exit checklist

- [ ] CI green on default branch.
- [ ] Changelog/release note updated.
- [ ] Results artifacts match merged code.
- [ ] Issue closed.
- [ ] Retrospective written.

---

## Appendix A â€” Contributor Checklist

- [ ] Issue and acceptance criteria written
- [ ] Branch created from current default branch
- [ ] Editable install with dev dependencies
- [ ] Baseline tests/demos recorded
- [ ] Mid-front seam identified
- [ ] Focused implementation
- [ ] New test added
- [ ] pytest -q passes
- [ ] Demos run
- [ ] Smoke search runs; schema and grid count checked
- [ ] Heavy-load refinement run or deferral justified
- [ ] Docs/results updated
- [ ] PR template completed
- [ ] Review comments resolved
- [ ] Merge/release/retro complete

---

## Appendix B â€” Command Card

```bash
# Setup
git clone https://github.com/ljrseals-dev/fast-weights.git
cd fast-weights
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Baseline
pytest -q
python examples/demo_fast_weights.py
python examples/plan_and_launch.py
python examples/exhaustive_search.py --out /tmp/baseline-results.jsonl --limit 100

# Branch
git checkout main && git pull
git checkout -b feat/mid-front-construction-<name>

# Validate
pytest -q
python examples/exhaustive_search.py --out /tmp/midfront-smoke.jsonl --limit 100
git diff --check

# Heavy-load (if ranking-affecting)
python examples/exhaustive_search.py --out results.jsonl
python examples/refine_and_report.py results.jsonl --heavy-load --out RESULTS.md

# Push
git push -u origin feat/mid-front-construction-<name>
```

---

## Appendix C â€” PR Description Template

```markdown
## Summary
<one paragraph>

## Why
<problem and issue link>

## What changed
- <mid-front seam change>
- <tests>
- <docs/results>

## Test plan
- [ ] pytest -q
- [ ] demo_fast_weights.py
- [ ] plan_and_launch.py
- [ ] smoke exhaustive_search
- [ ] heavy-load refinement if scoring-affecting

## Reproduction
<commands and artifact links>
Environment: <OS, Python version, commit>

## Risk / rollback
<specific risk and revert plan>

## Non-goals
<what this PR deliberately does not do>
```

---

## Appendix D â€” Issue Template

```markdown
## Problem
<what is wrong or missing at the mid-front seam>

## Proposed change
<smallest change that fixes it>

## Acceptance criteria
- Given ..., when ..., then ...
- Given ..., when ..., then ...

## Test plan
<existing test to extend; new test to add>

## Risk / rollback
<specific>

## Non-goals
<out of scope>
```

---

## Appendix E â€” Glossary

| Term | Meaning |
|---|---|
| Mid-front construction | The seam between design-space axes and search/refinement. |
| Seam | The file/function where axes become a searchable grid. |
| Adapter | Code that converts repo-native axes into a searchable/Brute Genius space. |
| Smoke search | A limited exhaustive_search.py run used to validate the search boundary quickly. |
| Heavy-load refinement | The higher-load refinement stage required for proper ranking. |
| Scoring-neutral | A change that does not alter candidate ranking. |
| Scoring-affecting | A change that can alter candidate ranking; requires refinement evidence. |
| PR | Pull request. |

---

End of manual. Update this document in the same PR whenever a command, path, or workflow step changes.
