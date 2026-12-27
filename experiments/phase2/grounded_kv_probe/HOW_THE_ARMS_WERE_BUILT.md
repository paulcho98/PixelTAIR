# Four-arm grounded word KV probe: implementation notes (spec 2.2 as amended)

Code: `ScaleSR-p2/scripts/phase2/grounded_kv/`; tests: `ScaleSR-p2/tests/phase2/grounded_kv/run_tests.py [filter]`
(CPU, about 80 s; each process leaves about 80 MB in `tmp/phase2/tmp/grounded_kv_*`, nothing is deleted).

| file | content |
|---|---|
| `frozen.py` | frozen inputs and their digests, read-only import of Phase-1 modules, identity of a run |
| `spans.py` | candidates and token spans (CPU); output `spans/spans.jsonl`, `spans/span_report.json` |
| `donors.py` | the donor permutation (CPU); output `donor_map.json`, never replaced by another one |
| `reading.py` | teacher-forced reading; grey image |
| `rotary.py` | un-rotation and rotation of temporal key halves |
| `injection.py` | conditioner with given keys and values |
| `arms.py` | the arms, folder names, one image of one arm |
| `checks.py` | U1 to U7, one JSON in `checks/` |
| `run_arms.py` | the CONDITION folders in `conditions/` |

## Order of work
1. Make a frozen tree with the COMMITTED `scalesr/` plus `scripts/phase2/grounded_kv/`. The digest of all of `scalesr/` is part
   of the identity, so an edit in the worktree between checks and run (or between two starts) makes the run refuse.
2. `TREE=<frozen> grounded_kv_checks.sh <card>` (through `run_guarded.sh`). `run_arms.py` starts only if the NEWEST
   checks file passed with equal digests.
3. `TREE=<frozen> grounded_kv_run.sh <card>`; the same command continues after a yield (with a new guard name).
4. `TREE=<frozen> grounded_kv_run.sh <card> --span-rule word`: three folders `<arm>__word_span`.

## Token spans
- The token ids are turned into bytes; their concatenation must be the recorded answer. The answer is walked as JSON, so
  every character of a `text_content` literal has its stretch of the answer (escapes and surrogate pairs included).
- `word`: tokens with at least one byte of the word. `quoted` (primary): these, plus the token with the opening quote
  for the first word of an ENTRY and the token with the closing quote for the last. First and last refer to all words of
  the entry as written, also when a neighbour is no candidate.
- 847 images, 586 with candidates, 1,216 candidates, all with a span under both rules. `word`: 2,112 tokens; `quoted`:
  4,421; stock template: 4,503. No token of two candidates, no gap, no escape among the used candidates; 72 `word` spans
  hold neighbouring characters. Place in the entry: alone 1,139, first 35, inside 7, last 35.
- The `quoted` closing token is usually `"},\n` or `"}\n`, whereas the stock one is `"`.

## Teacher-forced pass
`NativeReader.read` itself is called; only `language_model.generate` is replaced during the call. So prompt, pixels, image
features, indexes, float32 rotary frequencies and the absence of autocast are Phase-1's own.
- Prompt: P = 1,112 tokens (1,024 image tokens). Temporal indexes 0 ... 88 (all image tokens share one), block-causal
  mask, as in generate's first step.
- Answer: all n recorded tokens, end token included, in ONE pass on that cache: temporal indexes 89 ... 88 + n, spatial
  (0, 0), causal mask over prompt and answer.
- Predictions: last prompt logit for token 0, logit of token j for token j + 1.
Arms 2 and 4 differ in the pixels only. Grey is (128, 128, 128), 512x512, through the same preprocessing.

## Re-indexing
Only the temporal half of a key (first half of the head dimension) is rotated for text. With the applied factors c, s
(bfloat16-rounded, so c^2 + s^2 is not 1): x = (y c - rotate_half(y) s) / (c^2 + s^2) in float32, then x c' + rotate_half(x) s'
with the restoration path's factors at the target, then back to bfloat16. Target: attach, attach + 1, ... in span order
for every word. `--position native_index` uses the reading's index as target, with the restoration path's modules
(folders `__native_index`); not run without a ruling.

## Checks and tolerances
Cases: Phase-1's drawn image (read for real first) and the first 16 images with candidates.
- U1: prompt and image token counts, image size, decoded answer and image hash equal the record.
- U2, on the correct image over all 17 cases together: the recorded token has the highest logit, alone or tied, at 99 % of
  the positions or more, AND it is what argmax returns at 98 % or more (when logits tie, argmax may return either token).
  Ruling of the planning session after the first run of the checks (`checks_20261227_185905.json`: 98.56 % strict, 99.35 %
  with ties, 1,388 positions), before any Real-Text score; the former rule was 99 % strict. Reason: one pass and
  token-by-token generation round differently in bfloat16. Evidence in the JSON: every disagreement on the correct image
  with both tokens, both logits, margin and the bfloat16 spacing there; for all three arms count, ties, median and largest
  margin, also in units of that spacing. The arms with another image are reported, not judged.
- U3: on the cases without using the walk; the extraction on all 847 stops the program if anything differs.
- U4a round trip at one index: largest relative error of a token vector 2^-8 (one unit in the last place).
- U4b all indexes + 100: un-rotated keys, layer 0 largest 0.02, mean over all layers 0.15; the cached keys without
  un-rotation must differ at least 3 times as much. 0.02 is about the worst case of the roundings involved; 0.15 is a
  judgement (deeper keys carry the rounding noise of the whole pass; not measured on the real model).
- U4c layer 0 (addition): there keys and values depend on the token alone, so the re-indexed ones must equal the stock
  encoding of the same token ids at the same indexes within 0.02. CPU simulation with the real frequencies and random
  keys: right 0.005 at most, float32 instead of bfloat16 frequencies at the target 0.10, one index off 0.48.
- U5: network output before it becomes an image, stock conditioner against injected stock keys: exact.
- U6: both span rules, all grounded arms: every column of a candidate is seen by exactly the cells of its box, as in the
  stock path; the prompt prefix is visible everywhere and unchanged.
- U7: 16 images by `text_only_kv` and 4 without candidates by all arms against Phase-1's PNGs: exact.
- Additions: Phase-1's check that the understanding weights are the checkpoint's; the arms' keys and values really differ.
- Information only: forced keys against those that a real token-by-token reading of the drawn image cached.

## Run
A record is written after its PNG, both atomically; an image without a record is made again. An arm folder of another
identity is refused. `text_only_kv` and all images without candidates are compared with Phase-1's pixels at once; the
first difference stops the run. U2 over all images is in `summary.json` and is not a gate there.
`C4/` holds PNGs only; per-image records are in `records/`. For `run_eval.py --external` give the arm folder.

## Decided here, not in the spec
- Donors: a permutation of the 586 images with candidates; beyond the string rule, never a part of the same photograph
  (many ids are crops of one photo) and never the same file.
- The files that restore must be byte for byte Phase-1's (scalesr without losses, oracle_text.py); Phase-1 reader files
  must have the digests of its run.json.

## Expected cost (estimates from Phase-1 timings, not measured)
Checks 6 to 10 min; primary run 30 to 40 min; secondary 25 to 30 min. Memory about 35 to 36 GiB
reserved (Phase-1 reading and restoring: 35.8 GiB). Disk about 270 MB per arm.
