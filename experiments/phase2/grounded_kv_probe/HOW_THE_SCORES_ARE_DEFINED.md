# Shared evaluation module: implementation notes (27 Dec 2026)

Code: `ScaleSR-p2/scripts/phase2/evaluation/`, tests: `ScaleSR-p2/tests/phase2/evaluation/` (`run_tests.py [filter]`).
Launchers: `phase2/launch/eval_grounded_kv.sh`, `phase2/launch/eval_stage_a.sh`. The harness (`scripts/eval`,
`scripts/oracle_text.py`) is used unmodified. Implements spec section 3 as amended after the plan check.

## Programs

| file | what it does | environment |
|---|---|---|
| `score_conditions.py` | prepares and runs all stages of one evaluation | ScaleSR, CPU itself |
| `condition_folder.py` | the CONDITION folder and its validator (also a command: `--set realtext FOLDER ...`) | ScaleSR, CPU |
| `conditioning.py` | which words the model is conditioned on | ScaleSR, CPU |
| `official_outcomes.py` | detected / read exactly per word, from a saved evaluation | TESTR or ABCNet v2, CPU |
| `hint_places.py` | which ground-truth word a hint belongs to | TESTR, CPU |
| `crop_readings.py` | PARSeq and TrOCR on fixed crops | ScaleSR, GPU |
| `background_errors.py` | errors against the no-text restoration and the clean image | mvr (LPIPS), GPU |
| `word_table.py`, `summary_text.py` | table, groups, bootstrap, text | ScaleSR, CPU |
| `reproduce_existing.py` | the built-in acceptance | ScaleSR, CPU |
| `build_conditions.py`, `restore_conditions.py` | words of the Stage-A conditions; restoring a checkpoint under them | ScaleSR, CPU / GPU |
| `compare_evaluations.py` | one condition of several checkpoints, paired differences | ScaleSR, CPU |

Phase-1 modules are imported from `ScaleSR-p1` only if their sha256 is the pinned one (`conventions.py`).

## Condition folder

`run.json` (JSON object; `weights_sha256` must agree between the conditions of an evaluation, a missing one is
only warned about), `C4/<id>.png` (exactly the ids of the set, 512x512 PNG), `hints.jsonl` (one line per image,
`{"id", "instances": [{"text", "polygon"}]}`, other keys ignored, so `predicted.jsonl` itself is valid; `[]` for an
image without hints; ground-truth-derived hints also carry `instance_index`, all or none), `COMPLETE` (a number in it
must be the number of images). A hint that `select_instances` would drop is refused. Where `C4/<id>.json`, the
oracle's record, exists, its `instances` must equal the hints: the hinted flag comes from what was conditioned on.

## Definitions

- **Conditionable**: selected by `select_instances` (cell C4, 16x16 grid) from the full ground-truth list of the
  image, in manifest order.
- **Scorable** on fixed crops: `OCRLoss.usable` and not empty after `normalize_text`. All crop accuracies of the
  summary count these words. The harness's own crop score counts slightly more (it does not ask `usable`): on
  Real-Text 1,857 words against 1,854, so the no-text PARSeq accuracy is 1,098 / 1,857 there and 1,098 / 1,854 here.
  PARSeq reads the harness's words in the harness's batches; words without a normalized string are not read.
- **Hint at the place of a word**: ground-truth-derived: the word's own index. Reader candidates: the official
  localization rule with the candidates as the detections: coordinates cut to whole pixels, invalid polygons left
  out, ground-truth words in manifest order each take the first free candidate (order as given to the model) with
  IoU above 0.5. The code is Phase 1's `match_image`; on Real-Text its matches must equal those of the official
  scorer, or the stage stops. Chosen because "detected" is then the same notion for reader and spotter. Consequence:
  a candidate that overlaps a word at 0.5 or less leaves it `unhinted`, although the word's cells may see its tokens.
- **Hint status**: `right` if equal to the truth after `normalize_text`, else `wrong`; a truth without letters and
  digits needs the same string up to case. `none` without a hint.
- **Groups**: `hinted`, `unhinted`, `hinted_right_string`, `hinted_wrong_string`, `unhinted_in_partially_guided_images`
  (images with at least one hinted and one unhinted word: the words of the decision rule in 1.5) contain conditionable
  words only; all others are `not_conditionable`, also when a reader's candidate lies there (`hint_status` still says so).
- **Groups are fixed by the hints of one condition and every condition is evaluated on the same words**, so the
  same unhinted words appear under no text and complete oracle side by side. Conditions with equal hints share one table.
- **Wrong-hint subset**: scorable words of `hinted_wrong_string`; share whose normalized reading is the truth, and
  share whose reading is the hint. The same words are also shown for conditions that were not given the hint (base
  rate). A hint without letters and digits is never "read". A TrOCR reading that never ended is wrong for both.
- **Size**: `evalcommon.short_side`; strata closed on the left at 16, 24, 32, 48 px.
- **Words read exactly / words detected / detections** = `tp_e2e` / `tp_det` / `det` of the official files, no lexicon.
  The 1,183 quoted as "detections" for no text is `det`; 1,027 ground-truth words are detected.
- **Background**: "outside" is the complement of the union of ALL ground-truth polygons, not dilated, conditionable or
  not. A reader's candidate that lies on no ground-truth word is therefore "outside". Invariance: against the no-text
  restoration; fidelity: against the clean JPEG. PSNR per image capped at 100 dB and averaged; PSNR of the pooled
  error; LPIPS outside, and "isolated" (text region replaced by the reference first). The no-text condition has fidelity only.
- **Bootstrap**: `effects.py` unchanged: 10,000 multinomial draws over images, seed 20261223, 95 % percentile interval,
  the same draws for all conditions. Pooled PSNR differences are differences in dB within each draw.

## Conditions of the Stage-A checkpoints (`phase2/evaluation/conditions/<set>/`)

Salt `pixeltair-phase2-stage-a-conditions-1`; a word's draw is the first 8 bytes of
sha256(`salt|purpose|id|index`) as a fraction, with separate purposes for hinting and corrupting. Corruption replaces
one ASCII letter or digit by another of its class (small, capital, digit), never punctuation: a changed punctuation
mark would leave the normalized string equal and "reads the corrupted string" undefined.
An existing folder is never rewritten; a rebuild must be identical. On Real-Text the `complete_oracle` manifest is
byte-identical to the ground-truth manifest, and the reader's to `predicted.jsonl`.

| set | condition | words given | unhinted | not conditionable | wrong strings | partially guided images |
|---|---|---|---|---|---|---|
| Real-Text (1,857 words) | complete_oracle | 1,857 | 0 | 0 | 0 | 0 |
| | partial_oracle_half | 910 | 947 | 0 | 0 | 279 |
| | noisy_strings | 1,857 | 0 | 0 | 539 | 0 |
| | native_reader_candidates | 1,216 (969 at a word's place: 859 right, 110 wrong) | 888 | 0 | 110 | see the evaluation |
| SA-Text level 2 (2,206 words) | complete_oracle | 2,168 | 0 | 38 | 0 | 0 |
| | partial_oracle_half | 1,117 | 1,051 | 38 | 0 | 333 |
| | noisy_strings | 2,168 | 0 | 38 | 639 | 0 |

`no_text` gives nothing. Counts by size: `summary.json` of each set. partial_oracle_half, hinted / unhinted:

| size | Real-Text | SA-Text level 2 |
|---|---|---|
| below 16 px | 39 / 26 | 245 / 222 |
| 16 to 24 | 165 / 173 | 322 / 287 |
| 24 to 32 | 141 / 159 | 170 / 161 |
| 32 to 48 | 308 / 296 | 184 / 185 |
| 48 and above | 257 / 293 | 196 / 196 |

## Stages, resuming, time

Measured on the CPU here, or taken from the time stamps of earlier GPU evaluations; TrOCR on a card is a guess.

| stage | | four arms and two references |
|---|---|---|
| prepare | CPU | 1 min |
| reproduce | CPU | 1 min |
| hints | CPU | under 1 min |
| spotters | GPU | 13 min (per arm: TESTR 1.9, ABCNet v2 1.1, preflights), plus any wait for the shared locks |
| outcomes | CPU | 1.5 min |
| crops | GPU | 6 min (guess) |
| background | GPU | 8 min (11 comparisons of 0.7) |
| summary | CPU | under 1 min |

About 30 minutes; three `__word_span` arms add about 17. A Stage-A checkpoint: about 55 minutes per set
(restoring 847 images takes 4 to 5 minutes per condition).

A result is one JSON file written at once, with the hashes of its inputs and code. Repeating the command goes on with
what is missing. An interrupted spotter run or restoration stays as `attempt-<n>` and is never read. If inputs or code
changed, the stage stops; nothing is overwritten. After a change of summary code only, move `summary/` (and
`reproduction.json` with `reproduction/`, if it is named) away and repeat the stage. Code digests cover `scalesr/instances.py` and
`scalesr/losses/ocr.py`: run from a frozen `inference` tree (`TREE=...`), because the worktree is being edited.

GPU smoke, eight images (folders made by `tests/phase2/evaluation/make_smoke_folders.py`, from the root of the tree,
with the environment of the launcher; about 4 minutes; the summary is marked SMOKE):

    S=/work/pixeltair_runs/tmp/phase2/evaluation_smoke
    python scripts/phase2/evaluation/score_conditions.py all --output $S/scores --card N --set realtext \
      --manifest $S/truth.jsonl --condition no_text=$S/no_text --condition ground_truth_words=$S/ground_truth_words \
      --condition native_reader_words=$S/native_reader_words --no-text no_text \
      --pair native_reader_words:no_text --pair ground_truth_words:native_reader_words

Folders in that scratch place with INVENTED in their name are rehearsals of the summary with made-up numbers.

## Decided here, not in the spec

- `eval_grounded_kv.sh` adds the two reference rows by using their existing spotter evaluations and computing crops and
  background for them. It stops before any GPU work unless all arms and the Phase-1 reference have the same hints and
  `text_only_kv` has the same pixels as the Phase-1 restoration in all 847 images.
- For a reference with a saved PARSeq crop score (no text) the new readings must equal it word for word, or no
  result is written, as in Phase 1.
- The acceptance is a stage of every evaluation; the summary needs its record, made by the same code.
- `compare_evaluations.py` is an addition: the decision rule of 1.5 compares checkpoints, and one evaluation holds one.
  It reports the differences; it does not apply the rule or its margin.
- The `no_text` condition of a checkpoint is cell C4 with an empty list (the runner's plain no-text path), not cell C0.
- Pairs of a Stage-A evaluation: partial - no text, complete - no text, partial - complete, noisy - complete,
  noisy - no text, reader - no text.
