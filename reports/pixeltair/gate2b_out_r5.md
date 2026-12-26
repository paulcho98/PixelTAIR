<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A — Confirmation

| Finding | Status | Evidence |
|---|---|---|
| G2B-R4-01 | **RESOLVED** | `scripts/eval/run_eval.py:132–139` returns an absolute interpreter path. Regression test at `tests/pixeltair_eval/test_harness.py:720–725`. |
| G2B-R4-02 | **RESOLVED** | `scripts/eval/run_eval.py:108–110,123–129` omits background for useful C0-only smoke runs and retains the required refusals. Tests at `tests/pixeltair_eval/test_harness.py:682–683,728–732`. |
| G2B-R4-03 | **RESOLVED** | `scripts/eval/run_eval.py:150–158,182–189` rejects empty checkpoints before claiming output. Regression test at `tests/pixeltair_eval/test_harness.py:735–739`. |
| G2B-R4-04 | **RESOLVED** | `scripts/eval/run_eval.py:116–120,182–189,206–207` validates supplied digests early. `scripts/eval/preflight.py:125–126,160–161,230–234` enforces presence, syntax and external-mode restrictions. |
| G2B-R4-05 | **RESOLVED** | `tests/pixeltair_eval/preflight_checks.py:21–22,111,169` and `tests/pixeltair_eval/test_preflight.py:31–36` independently pin the release digest and calculate the harness digest. Substituted digests failed the assertions. |

## Part B — Scope and regression checks

Both recursive snapshot comparisons showed exactly the five stated files changed. All changes relate to the five fixes.

| Documented run | Result |
|---|---|
| Full oracle evaluation | **Accepted** — 1,000 SA-Text level-2 images, nine cells, 55 commands. |
| Reduced-manifest smoke | **Accepted** — eight Real-Text images, nine cells, 55 commands. C0-only smoke also produced seven commands and an incomplete report identifying the omitted background stage. |
| External reference | **Accepted** — all 847 reference images passed preflight. Saved TESTR predictions reproduced **45.66 / 44.80 / 45.23** precision, recall and F1. |

The moved fingerprint functions remain accessible through `scripts/oracle_text.py:13,76–81`. Independent digest comparisons and the stub-oracle preflight checks passed, including all 47 rejection cases and both new external-digest cases.

All probes were CPU-only and read-only, using in-memory fixtures. Oracle predictions were simulated for the acceptance checks. No GPU inference was performed.

## Part C — New finding

### G2B-R5-01 — MINOR — Absolute PATH entries containing symlinks can be normalized incorrectly

**Location** — `scripts/eval/run_eval.py:136–139`.

The new `os.path.abspath(path)` can change the meaning of an already absolute executable path when a symlink precedes `..`. The executable check occurs before that transformation.

**Scenario** — With `/usr/bin/X11/../bin` prepended to `PATH` and `--background-python python3`, I reproduced the following difference between revisions.

- Round 4 returned the executable `/usr/bin/X11/../bin/python3`.
- Round 5 returned the nonexistent `/usr/bin/bin/python3`.

Here `/usr/bin/X11` is a symlink to `.`. The nine-cell smoke dry run scheduled the nonexistent interpreter at command 47 of 55.

**Smallest fix** — Return `os.path.join(os.getcwd(), path)` after validation. This makes relative lookup results absolute while preserving symlink traversal semantics. Add a regression case covering a symlink followed by `..`.

No new BLOCKER or MAJOR findings.

GATE2B_R5_VERDICT: PASS
