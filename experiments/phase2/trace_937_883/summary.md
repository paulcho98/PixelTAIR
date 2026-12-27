# Where the native reader's 937 words go: per-word trace to 883

**All 937 words were given to the model; with the same evaluator (TESTR) on both sides the count goes from 837 to 883.**

Real-Text, 847 images, 1,857 ground-truth words. "Preview": the `no_text_ocr_loss` restoration. "Output": the `bind_ocr_loss` restoration of the raw low-quality image, given the words that the native reader read on the preview. "Read": exact under the official matching without lexicon. "Fixed crop": PARSeq on the crop at the ground-truth polygon, correct if letters and digits agree.

## Answer

Changing the evaluator on the same preview takes 937 to 837 (197 words only the native reader reads, 97 only TESTR); with TESTR on both sides the count then goes UP, from 837 to 883 (70 gained, 24 lost). So the net gap of 54 comes from comparing two evaluators, not from a net loss between preview and output. By word: 937 - 156 + 102 words outside the 937 = 883.

Neither the selection of the words nor their boxes explains the gap: no word is dropped, and of the 12 boxes that bind wrong cells 8 are read all the same. TESTR misses 156 of the 937 in the output; it had not read 145 of them on the preview either, so for those it cannot show a loss.

Of the 152 words given, localized and not read by TESTR, the fixed crop is correct for 140 (counted as spotter miss) and wrong for 12 (counted as restoration loss). Of those 12, the fixed crop was correct on the preview for 1; for the other 11 it is wrong on both images, so they are not shown to be lost between preview and output.

**What stays open.** PARSeq is a third evaluator, not the native reader: on the 781 of the 937 words that TESTR reads (class e) its fixed crop is wrong for 1. It is not neutral either: `bind_ocr_loss` was trained with an OCR loss on this same frozen PARSeq, so its output may be easier to read for PARSeq than for others; neither spotter reads 104 of the 140 words with a correct crop exactly, and for 57 of these neither gets even the letters and digits right (the other 36 of the 140 ABCNet v2 reads exactly). The measurement that would close this is the native reader on the output, the same evaluator as in 937. It needs a GPU and was not made.

**Caveats.** A correct PARSeq crop shows that this recognizer recognizes the word; it shows neither that a person can read it nor, where the crop is wrong, that the restoration caused the loss. A word without an official match is not always badly placed: the official matching is one-to-one and greedy, so a region above intersection over union 0.5 can be left out (for example `1180/`, 0.856).

## Acceptance (the script stops if one differs)

| quantity | found | expected |
|---|---|---|
| ground-truth words | 1857 | 1857 |
| images | 847 | 847 |
| native reader, exact and in place on the preview | 937 | 937 |
| TESTR, exact on the preview | 837 | 837 |
| TESTR, detected on the preview | 1037 | 1037 |
| words given to the model | 1407 | 1407 |
| TESTR, exact in the output | 883 | 883 |
| ABCNet v2, exact on the preview | 841 | 841 |
| ABCNet v2, exact in the output | 875 | 875 |

Also reproduced: the four spotter score files (TESTR and ABCNet v2, preview and output) image by image, the reader's score and matches, and the given words of every image against `predicted.jsonl` and against the restoration's own records. The reader's 1,770 words: 1407 given, 362 not eligible, 1 repeated, 0 without region, 0 over the 32-word limit.

Fixed-crop readings of the output were made for this trace on the CPU (`read_fixed_crops.py`). Validation on the `bind_ocr_loss` restorations with ground-truth words, whose GPU readings are saved: 0 of 1857 readings differ, 0 of the correct flags differ (correct: GPU 1656, CPU 1656). The preview's readings are those saved by Phase 1 (GPU).

## The 937 words: final outcome in the output

Precedence: a word that TESTR reads in the output is (e), whatever was given; the others are (b), else (c), else (d). The rows add up to 937. (a) is a separate flag about the preview.

| final outcome | words | TESTR reads it on the preview | (a) TESTR does not read it on the preview | its given candidate has the right string | the right string is among the image's given words | fixed crop correct in the output |
|---|---|---|---|---|---|---|
| (b) not read by TESTR; no given candidate: no region | 0 | 0 | 0 | 0 | 0 | 0 |
| (b) not read by TESTR; no given candidate: repeated | 0 | 0 | 0 | 0 | 0 | 0 |
| (b) not read by TESTR; no given candidate: not eligible | 0 | 0 | 0 | 0 | 0 | 0 |
| (b) not read by TESTR; no given candidate: over the 32-word limit | 0 | 0 | 0 | 0 | 0 | 0 |
| (c) not read by TESTR; given, box binds the wrong cells | 4 | 0 | 4 | 4 | 4 | 4 |
| (d) given, localized, not read by TESTR; fixed crop correct: spotter miss | 140 | 11 | 129 | 140 | 140 | 140 |
| (d) given, localized, not read by TESTR; fixed crop wrong: restoration loss | 12 | 0 | 12 | 12 | 12 | 0 |
| (e) read by TESTR, whatever was given | 781 | 729 | 52 | 781 | 781 | 780 |
| total | 937 | 740 | 197 | 937 | 937 | 924 |

Of the 12 boxes that bind wrong cells, 8 belong to words that TESTR reads all the same: those are in (e), the other 4 in (c).

Of the 197 words of (a), TESTR has the letters and digits right on the preview for 32 and ABCNet v2 reads 50 exactly there; 52 are read by TESTR in the output.

### (d), 152 words: fixed crop against what the spotters read in the output

|  | words | fixed crop correct (spotter miss) | fixed crop wrong (restoration loss) | TESTR detects it | TESTR had read it on the preview |
|---|---|---|---|---|---|
| ABCNet v2 reads it exactly (TESTR does not) | 36 | 36 | 0 | 15 | 5 |
| neither is exact, a spotter has the letters and digits right (only punctuation differs) | 48 | 47 | 1 | 48 | 2 |
| neither has even the letters and digits right | 68 | 57 | 11 | 35 | 4 |
| total | 152 | 140 | 12 | 98 | 11 |

The fixed-crop rule ignores punctuation. In 139 of the 140 correct crops PARSeq's reading also has the punctuation of the ground truth; in the others a mark may be missing in the image.

### (d): the same fixed crop on the preview and in the output

| fixed crop | words |
|---|---|
| correct on both | 135 |
| correct on the preview only | 1 |
| correct in the output only | 5 |
| wrong on both | 11 |
| total | 152 |

### The cells that the given box binds

| the given box | words | read by TESTR in the output | share |
|---|---|---|---|
| binds exactly the word's cells | 516 | 433 | 83.9 % |
| binds all of the word's cells and others | 142 | 109 | 76.8 % |
| misses some of the word's cells, at least half covered | 270 | 233 | 86.3 % |
| covers less than half of the word's cells | 9 | 6 | 66.7 % |

### By word size (short side, px)

| size | words | (a) TESTR does not read it on the preview | (c) not read by TESTR; given, box binds the wrong cells | (d) given, localized, not read by TESTR; fixed crop correct: spotter miss | (d) given, localized, not read by TESTR; fixed crop wrong: restoration loss | (e) read by TESTR, whatever was given |
|---|---|---|---|---|---|---|
| below 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| 16-24 | 17 | 4 | 0 | 3 | 0 | 14 |
| 24-32 | 84 | 25 | 2 | 12 | 0 | 70 |
| 32-48 | 421 | 100 | 2 | 76 | 3 | 340 |
| 48 and above | 415 | 68 | 0 | 49 | 9 | 357 |
| total | 937 | 197 | 4 | 140 | 12 | 781 |

## The 920 words outside the 937: final outcome in the output

Same classes and precedence; the rows add up to 920. "Given" here means that the word's candidate (rules below) was given; often it is another string, and then "restoration loss" is the wrong name: the model was given other text at this place (column "its given candidate has the right string").

| final outcome | words | TESTR reads it on the preview | (a) TESTR does not read it on the preview | its given candidate has the right string | the right string is among the image's given words | fixed crop correct in the output |
|---|---|---|---|---|---|---|
| (b) not read by TESTR; no given candidate: not output (the answer has no word at this place) | 546 | 2 | 544 | 0 | 0 | 20 |
| (b) not read by TESTR; no given candidate: a given word is at this place, reserved for another ground-truth word | 16 | 0 | 16 | 0 | 10 | 10 |
| (b) not read by TESTR; no given candidate: answer unparseable | 27 | 1 | 26 | 0 | 0 | 8 |
| (b) not read by TESTR; no given candidate: answer unfinished | 17 | 0 | 17 | 0 | 0 | 0 |
| (b) not read by TESTR; no given candidate: no region | 0 | 0 | 0 | 0 | 0 | 0 |
| (b) not read by TESTR; no given candidate: repeated | 0 | 0 | 0 | 0 | 0 | 0 |
| (b) not read by TESTR; no given candidate: not eligible | 4 | 0 | 4 | 0 | 0 | 1 |
| (b) not read by TESTR; no given candidate: over the 32-word limit | 0 | 0 | 0 | 0 | 0 | 0 |
| (c) not read by TESTR; given, box binds the wrong cells | 46 | 1 | 45 | 6 | 7 | 21 |
| (d) given, localized, not read by TESTR; fixed crop correct: spotter miss | 52 | 4 | 48 | 14 | 14 | 52 |
| (d) given, localized, not read by TESTR; fixed crop wrong: restoration loss | 110 | 5 | 105 | 0 | 2 | 0 |
| (e) read by TESTR, whatever was given | 102 | 84 | 18 | 40 | 41 | 100 |
| total | 920 | 97 | 823 | 60 | 74 | 212 |

Class (e) holds 27 words without a given candidate: 22 of them lie in 9 images without any given word, and at the place of 1 a given word is reserved for another ground-truth word. It also holds 10 words whose given box binds wrong cells.

By the candidate of the word:

| candidate | words | read by TESTR in the output | of these also read by TESTR on the preview | of these not read by TESTR on the preview |
|---|---|---|---|---|
| given, other string at the place | 223 | 35 | 30 | 5 |
| given, right string at the place, not matched | 53 | 38 | 30 | 8 |
| given, right string elsewhere | 7 | 2 | 0 | 2 |
| no candidate: a given word is at this place, reserved for another ground-truth word | 17 | 1 | 0 | 1 |
| no candidate: answer unfinished | 22 | 5 | 5 | 0 |
| no candidate: answer unparseable | 43 | 16 | 16 | 0 |
| no candidate: not output (the answer has no word at this place) | 550 | 4 | 2 | 2 |
| not given (not eligible), other string at the place | 5 | 1 | 1 | 0 |
| total | 920 | 102 | 84 | 18 |

Under the assignment rule 60 of them have a given candidate with the right string, without an exact official match; 40 of these are read in the output. Counted by presence, whatever the place, the right string is among the image's given words for 74, of which 41 are read; a string that is there for another word with the same text counts too. Of the 36 candidates with another string whose word is read in the output, 32 contain the word plus extra characters (`ORIGINAL` for `GINAL`, `-2` for `2`).

## The same evaluator on both sides: TESTR, all 1,857 words

|  | words |
|---|---|
| read on the preview and in the output | 813 |
| read on the preview only | 24 |
| read in the output only | 70 |
| read on neither | 950 |
| total | 1857 |

## Rules defined here

- Right string: equal under the official TESTR rule (case-insensitive, one punctuation mark at either end of the truth may be missing), through Phase-1's `same_text`.
- Region of a word at the place of a ground-truth word: the two regions, filled in whole pixels, share at least half of the smaller one.
- Candidate of a ground-truth word, first that applies: the reader word that the official matching pairs with it exactly; a right string at the place that is no other word's exact pair, used once; the reader word with another string that the official matching pairs with it, else the one at the place with the largest shared part; a right string elsewhere in the image, used once; none.
- Reserved: a reader word that is the exact official pair of a ground-truth word, or was selected as the right string of one, is not available as a candidate with another string for any other word.
- Reasons without a candidate: "not output" if no word of the answer is at the place; "reserved" if the only words there are reserved (all of them were given to the model); or the answer as a whole was unparseable or unfinished.
- Right string by presence: any given word of the image (`predicted.jsonl`) equals the ground truth under the rule for right strings.
- Cells: the 32-px cells that a polygon touches, by the model's own `polygon_cells`; the word's cells come from the ground-truth polygon.
- Box that binds the wrong cells: it covers less than half of the word's cells, or less than half of its own cells are the word's.
- Fixed crop correct: the harness's rule and code (`scripts/eval/crops.py`), equal after keeping lower-cased ASCII letters and digits.
- Only punctuation differs: equal under that same rule. This does not say who is wrong: the mark may be missing in the image.
- Size: short side of the smallest rotated rectangle around the ground-truth polygon, as in the harness; bins are closed on the left.
