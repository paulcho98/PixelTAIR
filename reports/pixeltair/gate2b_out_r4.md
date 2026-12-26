<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A

G2B-R3-01 **RESOLVED** — `scripts/eval/preflight.py:39–41,119–126,174–181`, `effects.py:321–331`. Independently hashed all 18 base-model files and confirmed the pinned digest. Alternate models require an explicit matching digest and receive a warning.
G2B-R3-02 **RESOLVED** — `scripts/eval/preflight.py:183–184,235–236`, `evalcommon.py:298–310`, `effects.py:325`. Different runner code produces warnings in both locations.
G2B-R3-03 **RESOLVED** — `tests/pixeltair_eval/test_harness.py:348–364,419–441`. The new assertions caught injected precision/recall swaps, incorrect Full F1 and swapped lexicon results.
G2B-R3-04 **NOT RESOLVED** — `scripts/eval/run_eval.py:125–149,172–180`. Explicit relative paths and missing checkpoints are handled early. Relative `PATH` entries can still cause late interpreter failures.
G2B-R3-05 **RESOLVED** — `scripts/eval/run_eval.py:116–117`. The original background-only invocation is rejected. A separate overrestriction affects the default smoke invocation.
G2B-R3-06 **RESOLVED** — `scripts/eval/preflight.py:111–116`, `tests/pixeltair_eval/preflight_checks.py:163–166`. Membership, type, uniqueness and requested-cell inclusion are enforced.
G2B-R3-07 **RESOLVED** — `scripts/eval/evalcommon.py:277–280`, `preflight.py:206–210`, `effects.py:331`. The experiment and report contain the harness digest.

## Part B

### G2B-R4-01 — MINOR — Interpreter lookup can still return a relative path

**Location** — `scripts/eval/run_eval.py:86–91,125–132`.

`shutil.which()` can return a relative path when the matching `PATH` entry is relative. `absolute_program()` checks that path from the caller's directory and returns it unchanged.

**Scenario** — With `../../collaborator/Agent/envs/scalesr/bin` prepended to `PATH`, I reproduced `--background-python python` resolving to `../../collaborator/Agent/envs/scalesr/bin/python`. It passes validation but resolves to a nonexistent executable from the driver's temporary directory. The nine-cell smoke run reaches this failure at command 47 of 55.

**Smallest fix** — Return `os.path.abspath(path)` after successful lookup and validation. Add a regression test using a relative `PATH` entry.

### G2B-R4-02 — MINOR — The background guard rejects useful C0-only smoke runs

**Location** — `scripts/eval/run_eval.py:116–117,161,213–219`, `tests/pixeltair_eval/test_harness.py:682–683`.

The new guard rejects every C0-only invocation that includes background, including the default stage selection.

**Scenario** — I compared both revisions. Round 3's `--smoke --cells C0` scheduled seven commands, including both spotters, scoring and crops. Round 4 rejects it immediately. Explicit `--stages crops effects` still works. The new test enforces this regression.

**Smallest fix** — For C0-only smoke runs with other measurable stages, omit background from the effective stage list and report its omission. Retain the rejection when there is nothing else to measure.

### G2B-R4-03 — MINOR — An empty recognizer checkpoint passes the early check

**Location** — `scripts/eval/run_eval.py:143–149,209–212`, `scripts/eval/crops.py:120–123`.

The checkpoint check ignores the return value of `handle.read(1)`.

**Scenario** — A zero-byte checkpoint left by an interrupted download passes `check_programs()`. I reproduced acceptance with an existing empty file and confirmed that the real CPU recognizer loader raises `EOFError`. Production discovers this at command 38, after both spotters finish.

**Smallest fix** — Reject an empty read and add a zero-byte checkpoint regression case.

### G2B-R4-04 — MINOR — Digest-option validation differs between entry points

**Location** — `scripts/eval/run_eval.py:112–113,197–198`, `scripts/eval/preflight.py:173–181,228–232`.

The driver tests digest arguments by truthiness. Standalone preflight checks their syntax but silently ignores valid digests in external mode.

**Scenario** — I reproduced the driver accepting `--external --base-model-sha256 ""` and dropping the argument. I also ran standalone external preflight with a valid 64-character alternate digest against all 847 reference images. It succeeded and stored `base_model=None`.

**Smallest fix** — Test argument presence using `is not None`, validate supplied digests before claiming the output directory, and reject either digest in external mode inside `preflight.build()` as well.

### G2B-R4-05 — MINOR — Provenance tests cannot detect an incorrect release constant or placeholder harness digest

**Location** — `tests/pixeltair_eval/preflight_checks.py:107–114,167`, `tests/pixeltair_eval/test_preflight.py:29–36`.

The released fixture obtains its expected base digest from the production constant being tested. The harness digest assertion checks only its length.

**Scenario** — I replaced the release constant with 64 `f` characters and the harness digest function with a constant 64-character string in memory. The released fixture still passed, and all 47 rejection cases produced their expected reasons.

**Smallest fix** — Assert the independently established release digest literally in the test. Independently calculate the harness digest from the source files and assert equality.

**Checked and correct** — Both full nine-cell simulations, reduced-manifest smoke, external reference scoring, all 47 preflight rejection cases, model overrides and warnings, both predictor input mappings and checkpoint loads, eight historical log comparisons, TESTR 45.66/44.80/45.23 and October Full F1 51.26, zero detections, 1,857/2,165 scored crops, real CPU PARSeq readings, regional masks, isolated LPIPS, paired bootstrap ratios, PSNR intervals, shuffle arithmetic and effect signs. All probes were CPU-only with in-memory scratch space. No files were modified.

GATE2B_R4_VERDICT: PASS
