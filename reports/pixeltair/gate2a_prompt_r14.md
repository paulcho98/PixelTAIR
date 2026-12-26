You are the Gate 2 reviewer, round 14: a CONFIRMATION pass on the change set that answers
your round-13 findings G2A-R13-01..05. It touches four files under tests/pixeltair/ only;
no production file and no document changed. You are read-only: do not modify files. Do not
use a GPU and do not load the 33 GB base model into a model. You may run CPU-only probes
with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.
The machine is under heavy load; the full CPU suite takes about 20 minutes, so prefer
targeted probes.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed; new files are intent-to-add). Contract:
reports/pixeltair/spec_c1_localized_text.md. OUT of scope: scripts/eval/ and
tests/pixeltair_eval/ (passed, unchanged).

Your round-13 answer: reports/pixeltair/gate2a_out_r13.md from line 8535 (PART I FAIL on
G2A-R13-01..04 MAJOR, G2A-R13-05 MINOR; PART T PASS; no production finding; G2A-R12-01..03
RESOLVED; G2A-R11-01, G2A-R10-03 and G2A-R10-04 PARTLY). The planner checked the five
findings against the code and accepted all five; none was rebutted.

Where this stands, so that you can weigh your findings: rounds 11, 12 and 13 each confirmed
the previous fixes and each found two to four further ways in which the GPU acceptance
script could miss an injected fault. The production code has had no finding since round 6
and is byte-identical to the tree the oracle ran from. This round the implementer was asked
to close classes instead of instances, and to list the places in the production code where
a fault confined to one precision, one mode or one batch composition could arise at all
(the branch inventory below). If this round again ends with findings of your class (iv)
only, the planner will stop the loop and put the remaining gaps to the project owner as
known limits of the acceptance script, so please be exact about the class of every
finding and about what the inventory does and does not show.

The change set, against the tree round 13 reviewed (a frozen copy, not edited since):
  diff -ruN /work/pixeltair_runs/frozen_r13b/tests/pixeltair tests/pixeltair
The planner verified by recursive diff that exactly four files differ, all in
tests/pixeltair/: checks.py, gpu_conditioning.py, mutations.py, test_prompt_device.py.
docs/, scalesr/, scripts/, configs/, train.py and the other test files are byte-identical
to frozen_r13b, and the production code to frozen_r10. The final tree is also saved as
/work/pixeltair_runs/frozen_r14c.

What it does, by the implementer's statement (the planner verified the counts, the logs
and the file boundary, and read the diff):
- R13-01: `watched` (checks.py:429) copies the keys and values before the generator runs
  and compares them before each attention call. The mask and the temporal index are no
  longer taken from the forward: `expected_text` (checks.py:402) writes them out from the
  instances, so a single `focus` sample turning into `all` fails wherever it happens.
  In-place changes of the mask and of the cache are mutations.
- R13-02: `check_effects` (checks.py:108) again needs two clear STANDALONE effects; the
  projection stays two-sided. Regression where only the paired side supplies the second
  image.
- R13-03: new `check_cells` (checks.py:87, used in `batch_control`): every cell that the
  text changes by at least 10 % has to keep that effect on the other side, each side
  measured against its own no-text output; the share has to be within 0.25 to 1.75.
- R13-04: `encodings` (checks.py:561) includes bind at the user slot; its bfloat16 limit
  went from 0.5 to 0.3 (gpu_conditioning.py:35). The attach-point swap is a mutation.
- R13-05: keys and values are corrupted separately in the watcher's test, with a mutation
  for each comparison.
- Class "one oracle cell silently equal to another" (your C3 = C2 and C4u = C4): new check
  `oracle_cells` (checks.py:687, in SEMANTICS and in the bfloat16 list): the nine cells and
  the shuffle are taken from scripts/oracle_text.py, and their outputs have to differ
  pairwise bitwise for one sample, a pair and a mixed batch, in both modes and precisions.
- The real paired outputs are now saved, so replays need no simulated noise:
  /work/pixeltair_runs/diagnosis/real_pairs_bfloat16.pt and
  real_pairs_float32.pt (the eight images alone and in pairs, two pairings 0-1, 2-3, ...
  and 1-2, 3-4, ...; without text, bind, global_seq; script save_real_pairs.py there).
- One gap the inventory showed and that is now closed: in bfloat16 the released-prompt
  part of a batch was compared exactly for a single sample only; `encodings` now does it
  for batches too (checks.py:590).
- 14 new mutations.

Limits, measured on the released model (real pairs, no simulation):
| limit | value | measured | a fault gives |
|---|---|---|---|
| `check_cells` share (new) | 0.25 to 1.75, cells with effect >= 0.10 | 0.539 to 1.345 over 679 shares in both pairings; bind alone 0.877 to 1.101 | a lost cell: exactly 0 |
| `encodings`, bfloat16 | 0.3 (was 0.5) | 0.101 synthetic, 0.089 real bind | wrong attach point >= 1.10 (miniature 0.45 to 0.53) |
| `check_effects` share | 0.7 to 1.3 | 0.921 to 1.0 | lost text: 0 |
| largest cell, real pairs | 0.20 | 0.0604 no text, 0.0595 bind, 0.0922 global_seq | |
| `batch_invariance`, bfloat16 | 0.15 | 0.0589 | |
Replay on the real pairs, one cell replaced by its same-batch no-text value, both
directions together (diagnosis/replay_r14.py <tree>; logs/replay_r14.log and
logs/replay_r14_frozen_r13b.log): effect >= 0.15: 167 of 167 rejected (frozen_r13b: 92);
0.12 to 0.15: 90 of 93 (0); 0.10 to 0.12: 55 of 78 (0); 0.05 to 0.10, sampled: 3 of 147
(0). Your three cells and the attenuation to a third are rejected.

Branch inventory of the text path under scalesr/ (implementer, read-only on production).
"watch" is the check inside every forward up to 512x512 in `Checks.run`. Unless noted, a
check runs in both precisions and both modes.
- dtype: no `if` under scalesr/ tests a dtype or the autocast state. Precision enters
  through casts and autocast regions only (pipeline.py:79-81, backbone.py:31, 155,
  185-200, training.py:63-65, attention.py:11, slr.py:96, modeling_qwen3.py:193-197, 283,
  364). PyTorch may still pick its attention kernel by dtype, shape and mask;
  `explicit_attention` covers that on synthetic inputs.
| branch | depends on | bfloat16 | float32 |
|---|---|---|---|
| backbone.py:74, 76, 83-87 prompt cached once, expanded | first call, batch size | base_prefix, encodings, zero_instances | base_prefix, encodings |
| backbone.py:109, 117; text.py:179 no usable instance -> plain path | instances in the batch | zero_instances, watch | watch |
| backbone.py:66, 181; pipeline.py:54-64 mode none or text | mode | check_unmodified, zero_instances | none (loading is bfloat16 only) |
| pipeline.py:75-76 empty list; one image only | instances, batch | none; CPU oracle tests | none |
| text.py:26 prompt device made current | device | busy_prompts, reversed order | busy_prompts, reversed order |
| text.py:115, 117 attach point | slot | tokens, encodings, oracle_cells | same, causal_reference |
| text.py:143 place of the global text | slot | user: tokens, global_reference; think: finite only | same |
| text.py:155, 183 global_seq or branch | mode | watch, global_reference, encodings, oracle_cells | same |
| text.py:161-166 refusals | fast, offload, grid, gradients | none; CPU tests | none |
| text.py:191-196 sample without text, global_seq | batch composition | encodings, batch_invariance, watch | same |
| text.py:204-214 padding, lengths | batch composition | watch, global_reference | same |
| text.py:78-88 instances padded and encoded together | instance count | encodings, position | same, independent_instances, position_alone |
| text.py:230-242 regions, sample without instances | visibility, composition | watch, binding, regions, oracle_cells | same |
| text.py:251 anchoring | position | position, oracle_cells | same, position_alone |
| slr.py:56 temporal index | mode | watch, explicit_attention, global_reference | same |
| slr.py:60, 68 masked or plain attention | text, grid | watch, explicit_attention, all_visible | same |
| slr.py:77-96; attention.py:14, 43-54, 138 windows, chunks, flex | grid > 16, gradients, CUDA | none with text; CPU at 640 | none with text; CPU at 640 |
| slr.py:112 offload | option | text refused | text refused |
| slr.py:130 checkpointing | training and gradients | all checks in "training" mode (forward only) | same |
| training.py:27-38 understanding branch stays in eval | training mode | all checks in "training" mode; dropout is 0.0 in the released config | same |
| instances.py:77-90 dilate, cap, text filter | config, instances | watch counts the selected ones; CPU selection tests | same |
| instances.py:95-101; trainer.py:201-204 dropout | training only | PART T | none |
| modeling_qwen3.py:153 flash or SDPA | installed package | SDPA is forced (backbone.py:152) | same |

Limits the implementer states as still open:
1. Weak cells in bfloat16: a loss in a cell below a 10 % effect is mostly invisible in the
   outputs, and some between 10 and 12 % slip through. Only float32 `batch_exact` sees
   them, and not if they are confined to bfloat16 or present both alone and in the batch.
2. A partial loss within the share limits, for example about half of the effect in a cell.
3. `oracle_cells` proves that the cells differ bitwise, not that the difference is right.
4. Shared code in the references: the expected mask uses production's `describe` and
   `polygon_cells`, and the global_seq encoding reference uses `encode_prompt` itself;
   faults there are left to the CPU geometry and selection tests, `tokens` and
   `zero_instances`.
5. Not run on a GPU: text above 512x512, and global_seq in the think slot beyond "changes
   the output". The oracle uses neither.
6. The attention arithmetic on real inputs is checked on synthetic inputs only.

Evidence from runs made after the change. All logs are under
/work/pixeltair_runs/logs/.
- CPU suite on the final tree: 106 tests ok, exit 0 (cpu_suite_r14.log). Mutation sweep on
  the final tree: 309 of 309 killed (mutations_r14.log).
- GPU acceptance on the released weights, two 48 GB GPUs (`CUDA_VISIBLE_DEVICES=6,7`), from
  frozen_r14c, the final tree: `--device cuda:0 --prompt-device cuda:1` and
  `--device cuda:1 --prompt-device cuda:0`: 62 checks ok each, exit 0, identical values
  (gpu_conditioning_r14.log, gpu_conditioning_r14_reversed.log). `oracle_cells` ok in both
  precisions and modes; bfloat16 encodings 0.101 (limit 0.3); cells of real pairs 0.883 to
  1.1 for bind and 0.57 to 1.345 for global_seq (limits 0.25 to 1.75); the others as in
  round 13. Two earlier runs from superseded copies were stopped by the implementer with
  no failed check; their logs end in `_first_stopped` and `_second_stopped`.

Pass criterion, unchanged (ruling of the project owner's planner):
- A defect in the production code that would make numbers wrong, make a documented run
  fail, or break the amended spec under honest use is BLOCKER or MAJOR.
- A gap in the TESTS is MAJOR only if you could NOT verify that the current
  implementation is correct for that behaviour; otherwise MINOR under
  "Test-coverage notes".
- A defect in the GPU acceptance scripts (tests/pixeltair/gpu_*.py and their helpers)
  that would make a correct implementation fail, or would let a wrong RESULT pass on
  the real model, is MAJOR.
- Operating assumptions unchanged (one operator following docs/PIXELTAIR.md who may
  make ordinary mistakes; inputs not modified during a run; no hand-edited result or
  checkpoint files).
You cannot run GPUs, so GPU behaviour has to be judged by reading the code and from the
logs and saved tensors above; say explicitly what you could and could not verify.

Do this:
A. Disposition of G2A-R13-01..05 and of the three findings you had left at PARTLY
   (G2A-R11-01, G2A-R10-03, G2A-R10-04): RESOLVED, PARTLY or NOT RESOLVED, with file:line
   evidence. Repeat your own reproductions: the in-place mask fill for a single `focus`
   sample and the in-place zeroing of instance keys and values (R13-01), the attenuation
   to a third (R13-02), your three single-cell substitutions, now on the real pairs
   (R13-03), the attach-point substitution (R13-04), the weakened watcher (R13-05).
B. Confirm or refute that exactly the four stated files changed against frozen_r13b and
   that the production code is byte-identical to frozen_r10.
C. New defects in the changed acceptance code and its helpers. Can a changed or new check
   (`watched` with its copies, `expected_text`, `check_cells`, `oracle_cells`, `encodings`
   at 0.3 with the user slot and the batch prompt comparison, the restored minimum in
   `check_effects`) reject a correct implementation on the real model (limits against the
   measurements above; memory of the copies on two 48 GB cards in float32; training mode
   with gradient checkpointing; position; both slots; devices), or accept a wrong result
   that an earlier version would have rejected? Is anything that an earlier version
   checked no longer checked? Does the watching leave the model as it found it?
   For every finding in this section, say which it is:
   (i) a correct implementation is rejected; (ii) something an earlier version checked is
   no longer checked; (iii) a wrong result that no check of the script would see in either
   precision; (iv) a wrong result that the script misses only if the fault is confined to
   one precision, one mode or one batch composition.
   For every (iii) and (iv) finding also name the row of the branch inventory (or the
   production file:line) at which such a fault would have to arise, say whether one of the
   six stated limits already covers it, and say whether the float32 half of the script
   would see the same fault if it were not confined to bfloat16.
D. The branch inventory: is it complete and correct for the text path (in particular the
   statement that no branch depends on the dtype)? Name any branch point it misses, and
   any row whose listed check would in fact not fail if that branch went wrong.
E. Test-coverage notes (MINOR), if any.

Label every finding with its part: PART I (inference and oracle, including
gpu_conditioning.py and its helpers) or PART T (training), or both.

Output format: sections A-E with findings as id (G2A-R14-nn), part, severity, class,
file:line, what is wrong, a concrete scenario, smallest fix; one line on what you checked
and found correct and what you could not verify without a GPU; then the LAST TWO lines
exactly, in this order and without the leading spaces, one of PASS or FAIL each:
    GATE2A_R14_PART_I_VERDICT: PASS
    GATE2A_R14_PART_T_VERDICT: PASS
A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
