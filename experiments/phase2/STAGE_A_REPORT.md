# PixelTAIR Phase 2, Stage A — status and results

Kept current by the planning session ("pixeltair"). Read after a clear: this file, then
`phase2/spec/STAGE_A_SPEC.md` (contracts and acceptance), then `pixeltair_runs/HANDOFF.md` and
`phase1/HANDOFF_PHASE1.md` for everything older. Times are KST by the machine clock.

## State (27 Dec 2026, 20:17)

GPU JOBS OF OURS (cards 4 and 5 only, each under the guard):
- 18:59-19:01, card 4, guard `kv_checks_1859`: the grounded-KV unit checks on the real model, from the frozen tree
  `phase2/frozen_kv_r1`: 78 s, 34.6 GiB peak allocated, 36.2 GiB reserved. ALL PASS EXCEPT U2, narrowly
  (`track_a2/grounded_kv/checks/checks_20261227_185905.json`): U1, U3 (all 847), U4 (round trip 2e-8; shifted run:
  un-rotated keys agree to 1.4 % on average against 64 % without un-rotation; first layer against the stock
  encoding 0.7 %), U5 (injection bit-identical), U6, U7 (16 `text_only_kv` restorations and 4 images without
  candidates bit-identical to Phase 1) ok. U2, 17 cases, 1,388 positions: on the correct image the recorded token
  is the strict top token at 98.56 % (1,368) and top-or-tied at 99.35 % (1,379), against the 99 % strict bar that
  the planner had set without a measurement; blank image 76.2 %, wrong image 79.0 %. Cause measured by the checks
  themselves: forcing the whole answer in one pass is not bit-identical to token-by-token generation in bfloat16
  (prompt cache bit-identical; answer keys differ by 1.0 % on average), so near-ties flip; 11 of the 20
  disagreements are exact ties. PLANNER'S RULING 19:03, before any Real-Text score: U2 passes with top-or-tied at
  99 % or more AND strict at 98 % or more, both reported; the implementer adds the logit margin of every
  disagreement to the checks so that the ruling rests on a measurement; then a new frozen tree and the checks again.
- 19:03-19:06, card 5, guard `eval_smoke8_1903`: the evaluation module's 8-image smoke PASSED (exit 0; every stage
  ran on the card: reproduction of the existing score files, hints, both spotters, per-word outcomes, both crop
  readers, background against both references, summary marked SMOKE; no result), output under
  `tmp/phase2/evaluation_smoke/scores_gpu_190326`.
- 19:05-19:07, card 4, guard `kv_checks_1905`: the checks again with the amended U2 and the recorded margins, from
  the frozen tree `phase2/frozen_kv_r2` (differs from `frozen_kv_r1` in `checks.py` and `reading.py` only): ALL
  CHECKS PASS (`track_a2/grounded_kv/checks/checks_20261227_190517.json`). The margins: all 20 disagreements on
  the correct image are DIGITS OF BOX COORDINATES, none inside a candidate word; 11 exact ties, 8 one bfloat16
  step (0.125), 1 two steps; with the blank and the wrong image the 331 and 292 disagreements have a median
  margin of 7 and 6 steps and reach 184 and 198. Codex round 3 on that change = PASS at 19:08
  (`review/gate2_kv_out_r3.md`: no finding; forward passes and extracted keys and values unchanged; all 643
  disagreement records rechecked; "strongly supports numerical rounding"). Reviewer's note kept: the direct
  comparison of forced keys with a token-by-token reading covers the drawn image only.
- 19:07-19:31, card 4, guard `kv_run_1907`: THE FOUR-ARM RESTORATION OF REAL-TEXT IS COMPLETE (exit 0; 847 images
  x 4 arms; folders `track_a2/grounded_kv/conditions/<arm>/`, each `COMPLETE`; 33.6 GiB peak allocated).
  `text_only_kv` is bit-identical to Phase 1's hard-string restoration on all 847 images, and the 261 images
  without candidates are bit-identical in every arm (the run stops otherwise). Teacher forcing over all 586
  images with candidates, 48,670 positions (`summary.json` of each arm): correct image 98.57 % strict / 99.27 %
  top-or-tied; blank image 74.5 % / 76.4 %; wrong image 76.4 % / 78.1 %. Tokens given: 4,503 stock, 4,421 in
  each grounded arm.
- 19:31-19:51, card 4, guard `kv_run_word_1931`: the three `__word_span` arms (the sensitivity row) COMPLETE (exit
  0). All seven arm folders are complete.
- 19:52-19:55, cards 6, 7 and 4, guard `a1_smoke_1952`: THE TRAINING SMOKE FAILED IN ITS FIRST CELL
  (`partial_all_ocr`, exit 1; `launch/run_guarded.sh 6,7,4 a1_smoke_1952 launch/smoke_partial.sh 6,7 4` from
  `phase2/train_tree_a1`; log `phase2/logs/smoke_partial_partial_all_ocr.log`, lines 67-80; output
  `phase2/smoke_partial/partial_all_ocr`, 1.6 GB, kept). The three optimizer steps trained with two processes
  (finite losses, 17 to 18 s per step with the recorder, 33.5 / 33.7 GiB on the generator cards, 16.4 GiB per
  understanding copy; the new guard did not take the workers for foreign). Then the SMOKE'S OWN cross-check of
  the recorder against the audit failed on rank 1: the audit says instance 0 was kept and hinted, the recorder's
  identity lookup of the instance that the model was given returned "foreign". Planner's hypothesis, being
  established by the implementer (since 19:57): with two processes the model sits in DistributedDataParallel,
  whose scatter rebuilds lists and dicts, so the recorder inside the model sees equal-content COPIES; the
  trainer matches only pre-wrapper originals (its lookup would raise, and did not). If confirmed, the fix is in
  the test recorder only and `scalesr/` stays as reviewed. ROOM FOR EXACTLY ONE MORE SMOKE TONIGHT (5 GB; 43.5 GB
  available; 35 GB must stay free). The full CPU suite and the mutation sweep have NOT run yet (after 21:41).
- 19:31-19:55, card 5, guard `eval_kv_1931`: the scoring of the four primary arms COMPLETE (exit 0); result under
  "Results". 19:58-20:14, card 5, guard `eval_kv_word_1958`: the same launcher again, the three `__word_span` arms
  scored (exit 0). NOTHING OF OURS IS ON A CARD since 20:15.
One reviewed result exists: the per-word trace (under "Results").

Set up
- Worktree `/work/ScaleSR-p2`, branch `pixeltair-p2` from `pixeltair-c1` (877f3e6), `weights` linked
  to the main repository's folder. Nothing committed.
- Outputs `pixeltair_runs/phase2/` (`spec/`, `review/`, `launch/`, `logs/`, `track_a1/`, `track_a2/`); temporary
  files `pixeltair_runs/tmp/phase2/`.
- Spec: `phase2/spec/STAGE_A_SPEC.md`. Codex plan check (light, at most two rounds): ROUND 1 = FAIL at 18:30
  (`phase2/review/gate1_stage_a_out_r1.md`, last block): eight findings, six of them major, all factual and all
  accepted (a resumed run loses the step-by-step matching of the three runs; the hard-string restoration has no
  saved fixed-crop readings; the trace's classes overlapped; decoded token spans can hold neighbouring characters;
  stock and grounded spans have different token counts; cell C4 cannot give non-ASCII words; lock files under
  /tmp). Spec amended at 18:32 (copy `review/STAGE_A_SPEC.after_gate1_r1.md`), the four implementers told.
  ROUND 2, the last by the cap = FAIL at 18:37 (`gate1_stage_a_out_r2.md`): all eight round-1 findings RESOLVED;
  two new points (the trace's second table could still overlap -> order of precedence; a claim about the `quoted`
  span holds for 1,153 of 1,216 candidates only), both corrected in the spec at 18:38 without another round.
  THE PLAN CHECK IS CLOSED at its cap; this is not a Codex pass: say so if asked. The reviewer confirmed against
  the machine: the counts 937 / 883 / 837 / 1,037 / 1,407, the exclusion list (117,784 training images), the two
  random offsets, that validation is not gated, that all 1,216 candidates have well-defined spans (4,503 stock,
  4,421 `quoted`, 2,112 `word` tokens), and that the 261 images without candidates equal the no-text output.
- Planner's ruling added with the amendment (fixed before any result): two span rules for the grounded arms,
  `quoted` (primary: the word's tokens plus the tokens of the literal's opening and closing quote, mirroring the
  stock template) and `word` (secondary, a sensitivity row, folders with the suffix `__word_span`).
- Card guard for cards 4-7: `phase2/launch/run_guarded.sh <card> <new name> <command...>` (a copy of Phase 1's with
  the log folder changed; ends the job when another user's process appears on the card; status in the last line of
  `phase2/logs/guard_<name>.log`).

Being written (Opus implementers, started 18:27; no GPU use by them; fix rounds go back to the same one)
| part | spec | where the code goes |
|---|---|---|
| OCR-loss gate, audit record, three configs, tests, smoke cells, launcher | 1 | `ScaleSR-p2/{scalesr,configs/pixeltair,tests/pixeltair,scripts/phase2/training}`, `phase2/launch/{smoke_partial,train_partial}.sh` |
| four-arm grounded word KV probe | 2.2 | `ScaleSR-p2/scripts/phase2/grounded_kv`, `phase2/launch/grounded_kv_{checks,run}.sh` |
| shared evaluation module (hinted / unhinted words, both background references) | 3 | `ScaleSR-p2/scripts/phase2/evaluation`, `phase2/launch/eval_{grounded_kv,stage_a}.sh` |
| per-word trace of 937 -> 883 (CPU) | 2.1 | `ScaleSR-p2/scripts/phase2/trace`, output `phase2/track_a2/trace_937_883/` |

Progress of the parts
- Trace: DONE and reviewed (Codex PASS at round 2, 18:56).
- Grounded word KV probe, Codex round 1 = FAIL at 18:56 on ONE point (`review/gate2_kv_out_r1.md`): one donor pair
  of the wrong-image arm shares the empty normalized string (candidates `:` and `-`); teacher forcing, all spans,
  the rotary mathematics (reading index 89, attach index 371), injection, labels, the checks and the launchers
  were checked independently and found correct, no harm path. Fixed 18:58 (new `donor_map.json`, 11 of 586 pairs
  changed, old map kept as `donor_map.superseded_r1.json`); ROUND 2 = PASS at 19:00 (`review/gate2_kv_out_r2.md`:
  resolved, no new finding; all 586 donor pairs rechecked). THE PROBE'S CODE HAS PASSED CODEX REVIEW. The unit
  checks were started beside round 2
  (they report no number; `run_arms.py` refuses to start unless the newest checks file passed with the same
  digests, so a later code change forces them to be repeated). Written 18:46, 21 CPU tests pass on a miniature model, NOTHING run on a GPU; all 847
  candidate lists rebuilt exactly, 1,216 candidates with spans under both rules; notes
  `track_a2/grounded_kv/IMPLEMENTATION_NOTES.md`. Codex code review started 18:47:
  `review/gate2_kv_prompt_r1.md` -> `gate2_kv_out_r1.md`, last line `GATE2_KV_R1_VERDICT: PASS|FAIL`. After it:
  `launch/make_frozen_tree.sh inference <name>`, then under the guard on card 4
  `TREE=<frozen> launch/grounded_kv_checks.sh 4` (U1 to U7, about 10 min), then `grounded_kv_run.sh 4` (about
  35 min) and `grounded_kv_run.sh 4 --span-rule word` (about 30 min).
- Evaluation module: Codex code review PASSED at round 1, 19:02 (`review/gate2_ev_out_r1.md`: no finding; the reviewer re-derived the reproductions, groups, denominators, background errors, bootstrap and the built conditions). Written 18:50, 30 CPU tests pass. On the CPU it reproduces three existing
  Real-Text evaluations of `bind_ocr_loss` exactly, in total and per image, for TESTR and ABCNet v2 (no text
  813 words / F1 53.49; ground-truth words 1,343 / 72.34; Phase-1's hard-string cell 869 / 54.88): record in
  `track_a2/evaluation_reproduction/`; notes `track_a2/evaluation_IMPLEMENTATION_NOTES.md`. Condition manifests
  for the trained checkpoints are built: `phase2/evaluation/conditions/{realtext,satext_lv2}/` (Real-Text: 1,857
  conditionable words, half-guidance 910 hinted / 947 unhinted in 279 partially guided images, 539 corrupted
  strings; SA-Text level 2: 2,168 conditionable / 38 not, 1,117 / 1,051, 333 images, 639 corrupted). Of the
  native reader's 1,216 candidates 969 lie at a ground-truth word's place: 859 with the right string, 110 wrong.
  Codex code review started 18:51: `review/gate2_ev_prompt_r1.md` -> `gate2_ev_out_r1.md`, last line
  `GATE2_EV_R1_VERDICT: PASS|FAIL`. After it and after the arms exist: `TREE=<frozen> launch/eval_grounded_kv.sh
  <card>` under the guard (about 30 min for four arms, 17 more for the three `__word_span` arms; an 8-image GPU
  smoke first, command in the notes).
- Trainer change (Track A1): written (19:11). `loss.ocr.gate` = `all` | `hinted` | `random_matched` (class `Gate`
  in `scalesr/losses/ocr.py`, passed by the trainer as an optional argument, so validation stays ungated), the
  audit `OUTPUT/ocr_audit/rank-N.jsonl`, the three configurations `configs/pixeltair/partial_*.yaml`,
  `scripts/phase2/training/compare_audits.py`, 157 CPU tests (was 142), 504 mutations (was 412), three smoke cells;
  notes `track_a1/IMPLEMENTATION_NOTES.md`. Run so far: name-filtered CPU tests only, all passing, including
  three miniature trainings in which `all` equals commit 877f3e6 in weights, optimizer states, samples, cap
  draws and logs. NOT RUN YET: the full CPU suite and the mutation sweep (they wait until both OSEDiff runs have
  ended, about 21:40: `python tests/pixeltair/run_cpu.py` and `python tests/pixeltair/mutations.py --jobs 8` from
  the worktree with `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=.../tmp/phase2/tmp`), and every GPU smoke.
  Codex code review, ROUND 1 = FAIL at 19:20 (`review/gate2_a1_out_r1.md`). THE GATING ITSELF WAS TRACED AND FOUND
  CORRECT (H_b equals what the model is conditioned on; E_b and the three gates against HEAD; the random streams;
  normalisation; ungated validation; two-process seeds and audit; the three configurations; the real split
  117,784 / 1,711). Three findings, all accepted, fix round with the implementer since 19:22: (1) HARM: the
  user's launcher `train_partial.sh` accepted occupied cards; (2) HARM: its default of a state every 1,000 steps
  crosses the 30 GB disk floor, and EVEN WITH THE FINAL STATE ONLY THE THREE RUNS DO NOT LEAVE 30 GB (44 GB free
  - 5 smoke - 3 x 4.9 = about 24 GB): the launcher will refuse unless the space is there; (3) NUMBER:
  `compare_audits.py` could call an unfinished run complete (it will require the final checkpoint and consistent
  resume markers). Added from the reviewer's notes: the comparison replays the `random_matched` draw from the
  audit; two more comparator tests. Reviewer's note fixed by the planner (19:23, tested with a stand-in job): the
  card guard took the workers of a two-process job for another user's, because torch.distributed.run and
  accelerate start them in sessions of their own; `launch/run_guarded.sh` now counts descendants of the job as
  the job and ends them all (old version `run_guarded.sh.before_tree`). FIX ROUND DONE 19:33 (`scalesr/` not
  touched; 161 tests, 517 mutations; the launcher's refusals tested with stand-in programs only,
  `track_a1/check_launchers.sh`, never against real cards). ROUND 2 started 19:34: `review/gate2_a1_prompt_r2.md`
  -> `gate2_a1_out_r2.md`, last line `GATE2_A1_R2_VERDICT: PASS|FAIL`. The launcher's arithmetic today: with
  46.7 GB free, a state every 1,000 steps is refused (58 GB short for three runs); final state only for all
  three needs 46.2 GB and only just fits BEFORE the smoke and the probe's outputs, so after them it is refused:
  SPACE HAS TO BE FREED BEFORE THE THREE RUNS, whatever the interval.
  ROUND 2 = FAIL at 19:40 on ONE point (`review/gate2_a1_out_r2.md`): the occupied-card fix and the
  audit-completeness fix RESOLVED; checkpoint arithmetic, resume checks, the smoke's evidence, the replay of the
  random draw (59 replays) and the new guard found correct; remaining: the launcher's disk check is made once and
  counts only our runs, so a launch with little headroom can cross the floor when another session writes
  meanwhile (the Phase-1 evaluation, about 3 GB). PLANNER'S RULING 19:41 (second round on the launcher, which is
  infrastructure; it ends here, no further Codex round on it): the launcher adds a margin of 5 GB for other
  sessions' writes to its requirement; no space check inside the trainer (`scalesr/` stays as reviewed); what
  other sessions write beyond the margin during a run is a KNOWN LIMIT. THIS IS NOT A CODEX PASS of the launcher:
  say so if asked. The training code itself (gates, hints, audit, configurations, comparison) has no open finding.
  Frozen training tree made 19:41: `phase2/train_tree_a1` (the reviewed worktree). Margin implemented 19:44 in
  both launchers (`OTHERS_MARGIN_BYTES`, default 5 GB; stubbed launcher test: 19 checks pass). What the launcher
  allows on today's disk (45.6 GB available): the smoke (needs 40.0 GB); ONE run with the final state only; NOT
  all three runs, even with the final state only (needs 51.2 GB): about 5.6 GB short now, about 10.5 GB short
  once the smoke's output is there, more after the Phase-1 evaluation's 3 GB. Next: `launch/make_frozen_tree.sh training train_tree_a1`, then the smoke
  in the real layout on three cards under the guard (the guard takes a list of cards):
  `launch/run_guarded.sh 5,6,7 <new name> launch/smoke_partial.sh 5,6 7` (three cells, 1.65 GB each, then the
  comparison of the audits; last line `SMOKE_PARTIAL_EXIT <code>`).
  User's launcher: `launch/train_partial.sh <run> <cards> [--resume]` (`PRINT_ONLY=1` shows the command;
  `SAVE_EVERY`, default 1000: 24.5 GB per run, 4.9 GB with 5000).

Then, in this order: Codex code review of each part (pass criterion: a wrong number or real harm through the
documented commands) -> frozen copy of the tree -> GPU checks and the four-arm run on one card under the guard ->
training smoke -> report to the user. NO 5,000-STEP RUN IS STARTED WITHOUT THE USER'S GO-AHEAD.

## Cards and other sessions (27 Dec, 18:15)

- Cards 0-1: the Phase-1 session's two OSEDiff runs (steps about 3,720 and 3,500 at 18:12; ends expected about
  20:59 and 21:39). Not resumable: nothing of ours goes there while they live.
- Cards 2, 3, 6, 7: another user's jobs since 18:09 (about 2 GiB each at 100 %). Not usable.
- Cards 4-5: free since 18:13:52; the `other-session_p1` session released them for tonight (its message).
- The Phase-1 session needs ONE empty card for about 1.5 h after about 21:45 (evaluation of the two OSEDiff
  checkpoints); it will ask the user for card 0 or 1 if card 7 is still taken. It plans nothing on cards 2-3 and 6.
- Its spotter passes share the lock files under /tmp with ours: evaluations take turns.
- AGREED WITH THE PHASE-1 SESSION (its message of 19:43): (1) card 7 must be EMPTY at about 21:45 for its
  evaluation of the two OSEDiff checkpoints (about 1.5 h, ends about 23:30; its launcher refuses a card with any
  process); (2) keep AT LEAST 35 GB FREE on /mnt/nvme1n1 until it says that evaluation has ended (it refuses to
  start a restoration below 30 GiB and writes about 3 GB): so after the 5 GB of the training smoke nothing else
  large is written tonight, in particular NO second smoke attempt without freed space; (3) our full CPU suite and
  mutation sweep wait for its message that both OSEDiff runs have ended (about 21:41). It still owes three
  messages: both runs ended, evaluation started, evaluation ended.

## Published

27 Dec, about 20:45, on the user's word ("yeah let's push", 20:34): a cleaned copy of this report, the spec, the
hand-off file `FOR_PLANNING_SESSION.md` (results and nine questions for the planning session), the two result
summaries and the two implementation notes as `experiments/phase2/` of the public repository
paulcho98/PixelTAIR (cleaned copy and audit record in `phase2/publish/`; procedure as in
`phase1/HANDOFF_PHASE1.md`, "PUBLISHED ON GITHUB"). The Phase-2 CODE is not committed or pushed. Later updates
of the public copy only when the user asks.

## Open decisions for the user

1. The two dropout rates of the partial-guidance schedule (proposed: prompt dropout 0.2, per-word dropout 0.4;
   then 48 % of the words are hinted, 20 % of the images get no text at all).
2. Disk. UPDATE 20:35: the user says other drives have space; another drive has about 300 GB free and holds the
   user's folder; `train_partial.sh` takes `OUT_ROOT=<folder>` and checks the free space of that folder's drive, so
   THE THREE RUNS CAN WRITE THERE with a state every 1,000 steps (74 GB) and nothing has to be deleted. The
   earlier arithmetic for the work drive, kept for the record: 45 GB free on /mnt/nvme1n1, floor 30 GB. The training smoke writes about 14 GB and each 5,000-step run
   23.5 GB with a state every 1,000 steps (4.9 GB with the final state only). The twelve Stage-1 resume states
   `train/{no_text,no_text_ocr_loss,sentence_ocr_loss}/state/step-{1000,2000,3000,4000}` are 46.8 GB and only
   needed to resume those finished runs.
3. Cards for the three runs, and how they are laid out (one run needs 4 cards, or 3 with both understanding
   copies on one card).

## Results

### Four-arm grounded word KV probe, zero-shot on `bind_ocr_loss` (step 5,000, averaged weights), Real-Text
(primary span rule `quoted`; restorations 19:07-19:31, scoring 19:31-19:55; sensitivity row scored 20:15; code
reviewed by Codex: probe PASS at round 3, evaluation module PASS at round 1). THE PROBE IS COMPLETE.

Files: `track_a2/grounded_kv/evaluation/summary/summary.md` (all tables), `conditions.csv`, `differences.csv`,
`words.csv` (one row per ground-truth word and arm), `background.csv`. Same frozen candidates in every arm: the
native reader's 1,216 words from the raw low-quality images (586 images; 969 at a ground-truth word's place, 859
with the right string, 110 with a wrong one); restoration input = raw low-quality image; only the keys and values
of the word tokens differ. The evaluation first reproduces three existing score files exactly, and `text_only_kv`
is pixel-identical to Phase 1's hard-string restoration.

| arm | TESTR words read exactly | detections | end-to-end P / R / F1 | detection F1 | ABCNet v2 exact / F1 | fixed crops PARSeq % | fixed crops TrOCR % |
|---|---|---|---|---|---|---|---|
| no text (reference) | 813 | 1,183 | 68.7 / 43.8 / 53.5 | 67.6 | 800 / 53.6 | 59.2 | 51.7 |
| `text_only_kv` (stock; = Phase 1's cell) | 869 | 1,310 | 66.3 / 46.8 / 54.9 | 70.5 | 851 / 54.0 | 60.0 | 53.8 |
| `matched_context_blank_image_kv` | 857 | 1,295 | 66.2 / 46.1 / 54.4 | 70.6 | 851 / 54.6 | 60.2 | 53.9 |
| `correct_image_grounded_kv` | 858 | 1,288 | 66.6 / 46.2 / 54.6 | 71.1 | 844 / 54.2 | 60.2 | 53.7 |
| `wrong_image_grounded_kv` | 857 | 1,290 | 66.4 / 46.1 / 54.5 | 70.5 | 848 / 54.4 | 60.1 | 53.9 |

Paired differences, points, 95 % bootstrap interval over images (10,000 resamples):

| pair | TESTR end-to-end F1 | TESTR exact-word recall | hinted words: TESTR exact | hinted words: TrOCR |
|---|---|---|---|---|
| correct image - text only | -0.3 [-1.1, +0.5] | -0.6 [-1.2, 0.0] | -1.1 [-2.2, -0.1] | -0.3 [-1.0, +0.3] |
| correct image - blank image | +0.2 [-0.5, +0.9] | +0.1 [-0.5, +0.6] | +0.1 [-0.8, +1.0] | -0.3 [-1.0, +0.3] |
| correct image - wrong image | +0.1 [-0.6, +0.8] | +0.1 [-0.5, +0.7] | +0.1 [-0.9, +1.1] | -0.3 [-0.9, +0.3] |
| blank image - text only | -0.5 [-1.2, +0.2] | -0.6 [-1.2, -0.2] | -1.2 [-2.2, -0.3] | 0.0 [-0.8, +0.7] |

Words by what was hinted (fixed-crop TrOCR % correct / TESTR exact %; the groups are the same words in every arm):

| group (words) | no text | text only | blank image | correct image | wrong image |
|---|---|---|---|---|---|
| hinted with the right string (859) | 85.0 / 76.6 | 90.3 / 83.0 | 90.3 / 81.7 | 90.0 / 82.0 | 90.3 / 81.6 |
| hinted with a wrong string (110): reads the ground truth | 36.4 / 30.0 | 21.8 / 20.0 | 21.8 / 19.1 | 21.8 / 18.2 | 21.8 / 20.0 |
| hinted with a wrong string (110): TrOCR reads the HINT string | 7.3 | 40.9 | 43.6 | 42.7 | 40.9 |
| no candidate at their place (888; 885 scorable) | 21.2 / 13.7 | 22.4 / 15.1 | 22.6 / 15.1 | 22.5 / 15.1 | 22.6 / 15.1 |
| of those, in images that have a hinted word (210) | 38.3 / 25.2 | 43.1 / 30.5 | 44.0 / 31.0 | 43.5 / 31.0 | 43.5 / 30.5 |

Outside the text regions (all ground-truth polygons), PSNR pooled, dB: invariance against the no-text output of
the same weights: text only 46.70, blank image 49.32, correct image 50.35, wrong image 49.48; fidelity against the
clean image: 24.72 to 24.73 in every arm and without text.

SENSITIVITY ROW, the `word` span rule (only the tokens of the word itself, 2,112 tokens instead of 4,421; three
`__word_span` arms restored 19:31-19:51, scored 19:58-20:15; the same summary file now holds both rules):

| arm, word-only span | TESTR words read exactly | detections | end-to-end F1 | ABCNet v2 exact / F1 |
|---|---|---|---|---|
| `text_only_kv` (the same stock arm) | 869 | 1,310 | 54.9 | 851 / 54.0 |
| `matched_context_blank_image_kv__word_span` | 852 | 1,280 | 54.3 | 844 / 54.3 |
| `correct_image_grounded_kv__word_span` | 862 | 1,279 | 55.0 | 843 / 54.2 |
| `wrong_image_grounded_kv__word_span` | 853 | 1,281 | 54.4 | 844 / 54.2 |

| pair, word-only span | TESTR end-to-end F1 | TESTR exact-word recall | hinted words: TESTR exact | hinted words: TrOCR |
|---|---|---|---|---|
| correct image - text only | +0.1 [-0.7, +0.9] | -0.4 [-1.0, +0.2] | -0.7 [-1.7, +0.2] | -0.4 [-1.1, +0.3] |
| correct image - blank image | +0.7 [0.0, +1.3] | +0.5 [0.0, +1.1] | +1.1 [+0.2, +2.1] | -0.3 [-0.9, +0.3] |
| correct image - wrong image | +0.6 [-0.0, +1.3] | +0.5 [-0.1, +1.0] | +0.7 [-0.1, +1.6] | -0.6 [-1.2, -0.1] |
| blank image - text only | -0.6 [-1.4, +0.2] | -0.9 [-1.5, -0.3] | -1.9 [-2.9, -0.9] | -0.1 [-0.8, +0.6] |

With the word-only span the correct image is about 10 exactly-read words ahead of the blank and the wrong image by
TESTR (862 against 852 / 853; hinted TESTR exact +1.1 [+0.2, +2.1] against the blank image), but NOT by ABCNet v2
(843 against 844 / 844) and NOT by the independent recognizer on fixed crops (TrOCR -0.3 and -0.6, the second
interval even below zero). One evaluator of three, half a point, among some forty intervals looked at: a trace at
most, not a grounding effect. It does not change the reading below. The context change costs more with this span
(hinted TESTR exact -1.9 against text only, -1.2 with the primary span).

Teacher forcing (how well the forced answer is the reader's own on that image), 48,670 positions of the 586
images: correct image 98.6 % strict / 99.3 % top-or-tied; blank image 74.5 / 76.4; wrong image 76.4 / 78.1.

READING (planner's; a zero-shot compatibility diagnostic, NOT a veto on learned grounding):
1. COMPATIBLE: keys and values taken from the reader's own answer pass, re-indexed to the stock positions, work
   in the generator almost like the text-only ones it was trained with: 857 to 858 words against 869, fixed-crop
   accuracy on hinted words unchanged (TrOCR 90.0 to 90.3 %). The change of context costs about 12 exactly-read
   words (hinted TESTR exact -1.1 to -1.2 points, interval just off zero), nothing on fixed crops.
2. NO GROUNDING EFFECT, ZERO-SHOT: correct image, blank image and wrong image are the same within +-0.2 points on
   every measure (all intervals include zero), although the reader's states do depend on the image (teacher
   forcing 98.6 % against 74 to 76 %). The generator, trained on text-only keys and values, takes the word's
   identity from them and uses nothing else they carry.
3. WRONG STRINGS ARE WRITTEN IN EVERY ARM: of the 110 words hinted with a wrong string, TrOCR reads the ground
   truth for 21.8 % in all four arms (36.4 % without any text) and the hint string for 41 to 44 %. Grounding in
   the correct image does not protect against a wrong candidate, zero-shot.
4. The grounded arms disturb the background slightly less than text-only (49 to 50 dB against 46.7 dB against
   the no-text output); fidelity to the clean image is the same everywhere.
5. Caveat on the last two rows of the group table: "no candidate at their place" is by the official localization
   rule (IoU above 0.5), so some of these words have a badly placed candidate whose cells still see their tokens;
   their gain over no text (38 -> 43 % TrOCR in images with a hinted word) is therefore not clean evidence about
   unhinted words. Ground-truth-derived partial guidance (Track A1's evaluation) does not have this problem.
What it means for Stage C: reusing the reader's keys and values is feasible without retraining as far as the
interface goes, but any benefit of image grounding has to be LEARNED by the generator (the two matched
continuation runs of the plan), and wrong reader strings remain the main cost of the handoff.

### Per-word trace of 937 -> 883 (COMPLETE; CPU; Codex code review PASSED at round 2, 18:56)

Review record: `review/gate2_trace_out_r1.md` (FAIL on two mislabelled sentences of the summary, all tables
confirmed), `gate2_trace_out_r2.md` (PASS: both resolved, no new finding; the reviewer rebuilt all 1,857 outcome
classes and every count below independently). Reviewer's note to keep: the evaluator comparison is an ACCOUNTING
decomposition; it does not establish a causal effect of boxes or conditioning.

Files: `phase2/track_a2/trace_937_883/{summary.md,words.csv,run.json,parseq_fixed_crops_*.json}`; scripts
`ScaleSR-p2/scripts/phase2/trace/{read_fixed_crops,trace_937_883}.py`. The script reproduces 937, 883,
837 / 1,037, the 1,407 words given and all four spotter score files image by image, or stops. "Preview" = the
`no_text_ocr_loss` restoration; "output" = the `bind_ocr_loss` restoration of the raw low-quality image given the
words that the native reader read on the preview.

- ALL 937 WORDS WERE GIVEN TO THE MODEL: none was lost to the eligibility rule, repetition, a missing region or
  the 32-word limit. 12 had a box that binds mostly wrong cells; TESTR reads 8 of those anyway.
- THE GAP IS TWO DIFFERENT EVALUATORS. On the same preview 197 words are read only by the native reader and 97
  only by TESTR (937 against 837). With TESTR on both sides the hard strings ADD words: 837 -> 883 (70 gained,
  24 lost).
- Final outcome of the 937 in the output (a word that TESTR reads is counted as read first):

  | outcome | words | of which TESTR had read on the preview |
  |---|---|---|
  | read exactly by TESTR | 781 | 729 |
  | given, well placed, not read by TESTR, PARSeq reads the fixed crop (spotter miss) | 140 | 11 |
  | given, well placed, not read by TESTR, PARSeq does not read the fixed crop (restoration loss) | 12 | 0 |
  | given, box binds the wrong cells, not read | 4 | 0 |
  | not given | 0 | 0 |

  So of the 156 words that TESTR does not read in the output it had not read 145 on the preview either, and PARSeq
  reads 140 of the 152 well-placed ones on the fixed crop (it had read only 1 of the other 12 on the preview).
- The 920 other words: 102 read by TESTR in the output (27 of them without a given candidate), 610 without a
  given candidate (546 with no word at their place in the reader's answer, 16 whose place holds a given word that
  belongs to another ground-truth word, 27 answer unparseable, 17 unfinished, 4 not eligible), 46 badly placed,
  162 given and placed but not read (PARSeq reads the fixed crop of 52). 937 - 156 + 102 = 883.
- Of the 140 "spotter miss" words neither spotter reads 104 exactly (for 47 a spotter has the letters and digits
  right and only punctuation differs; for 57 neither has even those); ABCNet v2 reads the other 36 exactly.
- The fixed-crop readings of the output were made new on the CPU (Phase 1 had saved none for that cell); the
  reader was validated on a restoration whose GPU readings exist: 0 of 1,857 readings differ.
- CAVEATS: PARSeq is not a neutral judge of `bind_ocr_loss` outputs (the OCR loss trained against this very
  recognizer); the fixed-crop rule ignores punctuation (PARSeq also has the punctuation right in 139 of the 140).
  The native reader on the output (a GPU reading of 847 images, not run) would give the same-evaluator number
  for the reader's side.
- WHAT IT MEANS FOR STAGE 2: the 54.9 / 55.2 F1 of the hard-string handoff is not a loss of words that the reader
  had; selection and boxes are not the bottleneck. The limits are the reader's own recall on degraded input and
  its wrong words, plus words that the restoration renders but TESTR does not credit (often punctuation).
