# PixelTAIR Phase 2, Stage A — results so far and questions for the planning session

27 December 2026, 20:17 KST. Written by the execution session. Full detail: `STAGE_A_REPORT.md` (status and every
table), `spec/STAGE_A_SPEC.md` (definitions, fixed before results). Everything below is Real-Text (847 images,
1,857 words), `bind_ocr_loss` step 5,000 averaged weights, one seed. Nothing of Stage A is trained yet.

## Result 1 — where the native reader's 937 words go (CPU trace; code reviewed, Codex pass)

- All 937 words that the native reader read on the `no_text_ocr_loss` restoration were given to the model. None was
  lost to the eligibility rule or the 32-word limit; 12 had a box that binds mostly wrong cells (8 still read).
- 937 against 883 compares two evaluators. On the same preview image, 197 words are read only by the native reader
  and 97 only by TESTR (937 against 837). With TESTR on both sides the hard strings ADD words: 837 -> 883
  (70 gained, 24 lost).
- Of the 937, TESTR reads 781 in the hard-string restoration. Of the 156 it does not read, it had not read 145 on
  the preview either; PARSeq reads the fixed crop of 140 of the 152 well-placed ones (PARSeq is not neutral here:
  the OCR loss trained against it). Neither spotter reads 104 of those 140 exactly; for 47 only punctuation differs.
- Meaning: the 54.9 to 55.2 F1 of the hard-string handoff is not a loss of words the reader had; selection and
  boxes are not the bottleneck. The limits are the reader's recall on degraded input and its wrong words.

## Result 2 — four-arm grounded word KV probe, zero-shot (code reviewed, Codex pass)

Same 1,216 frozen reader candidates in every arm (strings, boxes, order, visibility cells), raw low-quality input;
only the keys and values of the word tokens differ. Grounded arms: the reader's own recorded answer is
teacher-forced on the image, the keys and values of each word's tokens (with the quote tokens around it, as in the
stock template) are taken at every layer and re-indexed to the positions the stock path uses.

| arm | TESTR exact words | detections | end-to-end F1 | TrOCR fixed crops % |
|---|---|---|---|---|
| no text | 813 | 1,183 | 53.5 | 51.7 |
| text-only KV (stock; pixel-identical to Phase 1's cell) | 869 | 1,310 | 54.9 | 53.8 |
| matched reading context, blank image | 857 | 1,295 | 54.4 | 53.9 |
| correct-image grounded | 858 | 1,288 | 54.6 | 53.7 |
| wrong-image grounded | 857 | 1,290 | 54.5 | 53.9 |

- Compatible: the grounded arms lose about 12 exactly-read words against text-only (hinted-word TESTR exact -1.1 to
  -1.2 points, interval just off zero); fixed-crop accuracy on hinted words is unchanged (TrOCR 82.2 to 82.6 %).
- No grounding effect: correct, blank and wrong image agree within +-0.2 points on every measure (all paired
  intervals include zero), although the reader's states do depend on the image (the forced answer is the reader's
  own top token at 98.6 % of positions on the correct image, 74 to 76 % on the blank and the wrong image).
- Wrong strings are written in every arm: of 110 words hinted with a wrong string, TrOCR reads the ground truth for
  21.8 % in all four arms (36.4 % without any text) and the hint string for 41 to 44 %.
- Background: against the no-text output 46.7 dB (text-only) and 49 to 50 dB (grounded arms); against the clean
  image 24.7 dB everywhere.
- Sensitivity row, word-only token span (without the quote tokens): blank 852 words / F1 54.3, correct image
  862 / 55.0, wrong image 853 / 54.4. The correct image is about 10 words ahead by TESTR (hinted TESTR exact +1.1
  [+0.2, +2.1] against the blank image), but not by ABCNet v2 (843 / 844 / 844) and not by TrOCR on fixed crops
  (-0.3 and -0.6). One evaluator of three, half a point, among some forty intervals: a trace at most.
- Reading: a compatibility diagnostic, not a veto. The interface works without retraining; a benefit of image
  grounding has to be learned by the generator; wrong reader strings remain the main cost of the handoff.

## State of the three matched training runs (Track A1)

- Implemented and reviewed: `loss.ocr.gate` = `all` (`partial_all_ocr`), `random_matched` (`partial_random_gate`),
  `hinted` (`partial_cond_gate`); one common OCR set per image; a per-micro-batch audit of what was hinted and
  supervised on every process; a comparison script that checks the three runs line by line and replays the
  random draw. The reviewer traced the gating and found it correct; nothing in the model package is open.
- A fact that shaped the design: Stage 1 trained with per-word dropout 0.0, so an image had all hints or none; the
  three runs differ only with per-word dropout above zero.
- A resumed run loses the step-by-step matching (the loader is reseeded): the runs must run uninterrupted.
- GPU smoke in the real two-process layout: three steps trained with finite losses, then the smoke's own
  cross-check failed on a test-side identity lookup (being fixed; one more smoke fits on the disk tonight).
- Not run yet: the full CPU suite and the mutation sweep (after the two OSEDiff runs end, about 21:40).

## Questions

1. Dropout rates of the partial-guidance schedule. Proposed and in the configs: prompt dropout 0.20, per-word
   dropout 0.40 (48 % of words hinted, 20 % of images without text, 60 % of words hinted inside guided images).
   Stage 1 used 0.20 / 0.00, so complete-guidance scores of the new runs are not directly comparable with
   `bind_ocr_loss` (72.3); is that acceptable, or should a fourth run (`all`, per-word dropout 0.0, same new
   exclusion list) anchor the comparison?
2. Decision rule. Fixed so far: keep the condition gate only if, on UNHINTED words of partially guided images, it
   keeps more independently readable words (TrOCR fixed crops, TESTR exact words, TESTR detections) than BOTH other
   runs, paired bootstrap over images. Proposed and unconfirmed: hinted-word TrOCR accuracy may be at most 2
   points below `partial_all_ocr`. Confirm or change the margin, and say which measure is primary.
3. Budget of the random control. `partial_random_gate` supervises as many words as the condition gate (about 48 %
   of the common set) and `partial_all_ocr` all of them, each word with the same weight. Is "same weight per word,
   smaller total" the intended matching, or should the gated runs be re-weighted to the same total OCR loss?
4. Checkpoints. A run writes 4.9 GB per saved state. The work drive is nearly full (43 GB free, floor 30 GB), but
   another drive has about 300 GB free (the user's note of 20:35), and the launcher can write the runs there:
   then a state every 1,000 steps for all three runs (74 GB) fits and nothing has to be deleted. Remaining
   question: since a resumed run loses the step-by-step matching anyway, are intermediate states wanted for
   anything but the intermediate averaged weights (step 1,000 to 4,000 scores, as in Stage 1)?
5. Cards. One run needs 3 or 4 cards (two processes, as Stage 1). Sequential on cards 0-3: about 39 hours. Two at
   once on cards 0-2 and 3-5, then the third: about 26 hours, but cards 4-7 must be yielded if another user
   appears, and a yielded run has to start again. Which layout?
6. Grounded KV, next step. Given "no grounding effect zero-shot": is the Stage-C plan (two matched continuation
   runs, text-only against grounded keys and values) unchanged? Is a native-index variant (keys left at the
   reader's own positions; implemented, not run, about 40 minutes) worth a run before Stage C?
7. The trace leaves one ambiguity: the same-evaluator number on the reader's side needs the native reader on the
   hard-string restoration (847 images, about one GPU hour). Wanted?
8. Offered, not started: the partial-guidance evaluation (hinted against unhinted words inside the same image) on
   the existing `bind_ocr_loss` checkpoint, Real-Text and SA-Text level 2, about 45 minutes per set, zero training.
   It measures the problem that Stage A is meant to fix on the Stage-1 model, before the three runs exist.
9. Wrong strings are written in every arm and cost more than they give (21.8 % against 36.4 % readable). Does that
   move the noisy-string robustness run or a confidence-filtered handoff forward in the queue?
