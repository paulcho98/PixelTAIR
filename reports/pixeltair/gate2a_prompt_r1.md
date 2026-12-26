You are the Gate 2 reviewer: a full adversarial code review of an implementation, done
BEFORE any of it is run on a GPU. The code will produce scientific numbers (a
training-free experiment and then training runs), so a silent defect is worse than a
crash. You are read-only: do not modify files. Do not use a GPU and do not load the
33 GB base model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6).
OUT of scope for you (a parallel review covers it): scripts/eval/ and tests/pixeltair_eval/.
The vendored recognizer under scalesr/third_party/parseq/ came from
/collaborator/Agent/models/parseq (strhub/models/parseq/{model,modules}.py,
strhub/data/utils.py); review only what was changed relative to that source.
scalesr/third_party/sensenova_u1/ is unmodified upstream; read it to check how the new
code uses it.

What the change does: adds ground-truth text instances (string + polygon) as extra
prompt tokens for a one-step super-resolution transformer, with an optional attention
mask (`visibility`) and an optional spatial position (`position`); adds an OCR loss with
a frozen PARSeq recognizer; adds an SA-Text dataset and trainer options; adds an oracle
runner and manifest builders.

Hunt for defects, most important first:
1. Wrong science without a crash. Examples of what to check, not an exhaustive list:
   - mask semantics: which image tokens see which instance tokens under all/focus/bind;
     polygon -> 32-px cell mapping; (x, y) versus (row, column) order anywhere; dilation;
     padding columns; a row with no visible key; leakage of one instance's text into
     another's region or into the base prefix keys/values;
   - the understanding-branch encoding of instance branches: attach point and temporal
     indexes, additive-mask construction, causal structure within an instance, batch
     and padding independence, whether the shared base cache can be mutated, dtype and
     autocast consistency with how the base prefix is encoded today;
   - `position`: which sub-vectors are rotated, by which index, sign and direction, per
     layer, values untouched, behaviour when instances are padded or dropped;
   - `global_seq`: per-sample prefix length and temporal index, batch invariance;
   - defaults: with text.mode none and OCR weights 0, is every existing path really
     unchanged (inference of released weights, training of the original config)?
   - the oracle runner: do cells C0..C7 and C4u map to the configurations in spec
     section 5; is the shuffled cell C5 a true derangement where possible and are its
     records correct; determinism; are instances taken in the right coordinate frame
     for 128x128 inputs restored x4 to 512x512;
   - manifests: ids, polygon order, string source, test/train separation; is the
     committed test-id list actually excluded from training;
   - the OCR loss: crop geometry and orientation (reading direction, top/bottom, flips),
     value range fed to the recognizer, teacher forcing and target alignment, padding
     ignored, eligibility rules, averaging, detached target features, gradient reaching
     only the generator, behaviour with zero eligible instances, interaction with
     autocast/bf16;
   - trainer: dropout only in training, single-view handling of the consistency term,
     EMA, init from released weights, weight metadata round trip, resume, two-process
     runs, frozen modules really frozen and in eval mode, anything trained that should
     not be.
2. Places where the implementation departs from the spec without saying so.
3. Tests that would pass even if the code were wrong (vacuous assertions, tolerances
   that hide errors, tests that do not exercise the path they name). The GPU scripts
   tests/pixeltair/gpu_*.py have not been run; check they test what spec section 6 asks.
4. Crashes or resource problems that would waste a GPU run.

The implementer declared these departures; judge each as acceptable or a defect:
 a. text.prompt_device works with one process only; two processes raise.
 b. Instances above 512x512 on CUDA raise unless compile=False.
 c. BranchCache subclasses DynamicCache instead of filling a fresh cache.
 d. Instances with an empty string or whose polygon touches no cell are dropped; the
    max_instances cap keeps the first N and applies to conditioning only.
 e. global_seq with slot think builds `<think>\n\n{list}\n</think>...`.
 f. C5 also writes images it could not shuffle, with their own strings and
    "shuffled": false.
 g. OCR: crops parametrised by arc length, bilinear, no antialiasing; cross-entropy is
    teacher-forced left to right; the prediction is not clamped before the recognizer;
    zero-area or edge-touching polygons count as self-intersecting.
 h. data.batch_size is 2 in the four configs; all four start from the released LoRA.
 i. text.prompt_device is not saved in weight metadata; lm_head is still freed.
 j. OCR weights ce 0.05 / feat 0.1 are unmeasured guesses.
The implementer also reports a PRE-EXISTING discrepancy: `load_model` casts the rotary
modules to bfloat16 (rounding `inv_freq`), while training keeps float32, so training and
inference use slightly different rotary frequencies. Verify whether this is real, and
say whether it matters more for the new instance tokens than for the existing prompt.

Output format:
- Findings, most severe first. For each: id, severity (BLOCKER = numbers would be wrong
  or the run cannot work; MAJOR = likely wrong in a realistic case, or a spec
  requirement unmet; MINOR = everything else), file:line, what is wrong, a concrete
  input or scenario that triggers it, and the smallest fix.
- Then your verdict on departures a..j and on the rotary discrepancy, one line each.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2A_VERDICT: PASS
    GATE2A_VERDICT: FAIL
  FAIL if there is at least one BLOCKER or MAJOR finding.
