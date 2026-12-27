# Native reader on Real-Text

847 images, 1,857 words; percentages are totals over all images. Spotters at their official thresholds.

## Reading

| input | reader | string, normalized P / R / F1 | P counting empty | string, raw P / R / F1 | detection P / R / F1 | end to end P / R / F1 | exact words | parsed | parsed % | unparseable | unparseable % | unfinished | unfinished % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| low-quality image | native reader | 78.2 / 51.1 / 61.8 | 69.6 | 65.3 / 48.0 / 55.3 | 71.0 / 52.2 / 60.2 | 60.3 / 44.3 / 51.0 | 822 | 794 | 93.7 | 52 | 6.1 | 1 | 0.1 |
| low-quality image | TESTR | 62.4 / 26.2 / 36.9 | 62.1 | 57.2 / 24.1 / 33.9 | 73.4 / 31.0 / 43.6 | 55.9 / 23.6 / 33.2 | 438 | - | - | - | - | - | - |
| low-quality image | ABCNet v2 | 68.8 / 28.6 / 40.5 | 68.7 | 64.7 / 27.0 / 38.1 | 82.3 / 34.1 / 48.3 | 65.5 / 27.1 / 38.4 | 504 | - | - | - | - | - | - |
| `no_text` restoration | native reader | 53.5 / 55.5 / 54.5 | 44.6 | 42.9 / 53.4 / 47.6 | 57.6 / 71.7 / 63.9 | 40.5 / 50.4 / 44.9 | 935 | 825 | 97.4 | 14 | 1.7 | 8 | 0.9 |
| `no_text` restoration | TESTR | 51.5 / 49.5 / 50.5 | 51.3 | 47.6 / 45.9 / 46.8 | 78.4 / 75.7 / 77.0 | 47.6 / 45.9 / 46.8 | 853 | - | - | - | - | - | - |
| `no_text` restoration | ABCNet v2 | 51.7 / 50.5 / 51.1 | 51.5 | 46.6 / 45.7 / 46.2 | 77.4 / 75.4 / 76.4 | 46.8 / 45.7 / 46.2 | 848 | - | - | - | - | - | - |
| `no_text_ocr_loss` restoration | native reader | 72.9 / 55.1 / 62.7 | 57.8 | 56.3 / 53.7 / 55.0 | 60.8 / 57.9 / 59.3 | 52.9 / 50.5 / 51.7 | 937 | 825 | 97.4 | 13 | 1.5 | 9 | 1.1 |
| `no_text_ocr_loss` restoration | TESTR | 74.3 / 47.6 / 58.0 | 73.7 | 69.3 / 44.7 / 54.4 | 86.4 / 55.8 / 67.8 | 69.8 / 45.1 / 54.8 | 837 | - | - | - | - | - | - |
| `no_text_ocr_loss` restoration | ABCNet v2 | 76.9 / 49.1 / 59.9 | 76.5 | 69.9 / 44.9 / 54.7 | 88.7 / 56.5 / 69.0 | 71.1 / 45.3 / 55.3 | 841 | - | - | - | - | - | - |

Normalized: case-insensitive, letters and digits only; its precision leaves out predictions that are empty under that rule.
Detection and end to end: the official TESTR scorer for every reader.
Every answer is in one of three classes: finished and parsed, finished and unparseable, or unfinished (768 new tokens). The last two
contribute no words. Nothing is recovered from an unfinished answer, because recovery cannot be made safe against every malformed
beginning: this can lose the words of an answer that reached the limit, but never keep words of malformed output.
A coordinate is a JSON integer or a plain decimal fraction from 0 to 1000. Exponent notation is not part of the frozen answer grammar: a
coordinate with `e` or `E` makes the answer unparseable with zero words, whatever its value. All 432 development answers to the frozen
prompt write plain integers, plain literals can be compared exactly with 0 and 1000, and the rule was fixed before any Real-Text image
was read.
Three ground-truth instances contain a space (`TIMER CLOCK`, `5th An`, `A Child's`). The native reader's entries are split into
words, so a correct entry for one of them cannot match under raw equality. None is among the lost words below.

## Recall on the words that `no_text_ocr_loss` lost against `no_text`

| population | input | reader | words | detected % | read % | read by string %, bounds |
|---|---|---|---|---|---|---|
| lost exact reads | low-quality image | native reader | 74 | 39.2 | 36.5 | 50.0 to 50.0 |
| lost exact reads | low-quality image | TESTR | 74 | 14.9 | 8.1 | 9.5 to 9.5 |
| lost exact reads | low-quality image | ABCNet v2 | 74 | 17.6 | 9.5 | 12.2 to 12.2 |
| lost exact reads | `no_text` restoration | native reader | 74 | 67.6 | 64.9 | 86.5 to 86.5 |
| lost exact reads | `no_text` restoration | TESTR | 74 | 100.0 | 100.0 | 98.6 to 100.0 |
| lost exact reads | `no_text` restoration | ABCNet v2 | 74 | 90.5 | 74.3 | 81.1 to 81.1 |
| lost exact reads | `no_text_ocr_loss` restoration | native reader | 74 | 45.9 | 40.5 | 55.4 to 55.4 |
| lost exact reads | `no_text_ocr_loss` restoration | TESTR | 74 | 27.0 | 0.0 | 2.7 to 2.7 |
| lost exact reads | `no_text_ocr_loss` restoration | ABCNet v2 | 74 | 41.9 | 25.7 | 29.7 to 29.7 |
| lost detections | low-quality image | native reader | 384 | 15.1 | 6.2 | 11.2 to 11.7 |
| lost detections | low-quality image | TESTR | 384 | 2.3 | 1.0 | 1.6 to 1.6 |
| lost detections | low-quality image | ABCNet v2 | 384 | 1.8 | 1.6 | 1.8 to 1.8 |
| lost detections | `no_text` restoration | native reader | 384 | 74.0 | 11.7 | 18.0 to 18.2 |
| lost detections | `no_text` restoration | TESTR | 384 | 100.0 | 14.1 | 15.4 to 15.4 |
| lost detections | `no_text` restoration | ABCNet v2 | 384 | 93.8 | 12.5 | 14.8 to 14.8 |
| lost detections | `no_text_ocr_loss` restoration | native reader | 384 | 15.6 | 7.6 | 11.5 to 12.0 |
| lost detections | `no_text_ocr_loss` restoration | TESTR | 384 | 0.0 | 0.0 | 0.0 to 0.0 |
| lost detections | `no_text_ocr_loss` restoration | ABCNet v2 | 384 | 7.3 | 3.9 | 4.2 to 4.2 |

The two populations are defined by TESTR's localized results on the two restorations. In TESTR's rows on these two inputs,
"read %" of the lost exact reads and "detected %" of the lost detections are therefore fixed by construction. TESTR's rows on the
low-quality image, its bounds by string, and its detection of the lost exact reads (20 of the 74 stayed detected) are findings.
By string, equal words of one image cannot be told apart, hence bounds.

## Restoration by `bind_ocr_loss` (bind) with the words of a reader, from the low-quality image

| words from | read on | scored by | detection P / R / F1 | end to end P / R / F1 | exact words | words given |
|---|---|---|---|---|---|---|
| no text (reference) |  | TESTR | 86.8 / 55.3 / 67.6 | 68.7 / 43.8 / 53.5 | 813 |  |
| no text (reference) |  | ABCNet v2 | 89.0 / 54.1 / 67.3 | 70.9 / 43.1 / 53.6 | 800 |  |
| ground-truth words (reference) |  | TESTR | 83.9 / 83.9 / 83.9 | 72.4 / 72.3 / 72.3 | 1343 |  |
| ground-truth words (reference) |  | ABCNet v2 | 85.4 / 83.4 / 84.4 | 72.2 / 70.5 / 71.3 | 1309 |  |
| ground-truth words, shuffled (reference) |  | TESTR | 77.3 / 70.8 / 73.9 | 44.5 / 40.8 / 42.5 | 757 |  |
| ground-truth words, shuffled (reference) |  | ABCNet v2 | 76.5 / 67.2 / 71.5 | 43.7 / 38.4 / 40.9 | 713 |  |
| native reader | low-quality image | TESTR | 85.2 / 60.1 / 70.5 | 66.3 / 46.8 / 54.9 | 869 | 1216 |
| native reader | low-quality image | ABCNet v2 | 85.7 / 59.6 / 70.3 | 65.9 / 45.8 / 54.0 | 851 | 1216 |
| native reader | `no_text` restoration | TESTR | 75.4 / 73.6 / 74.5 | 49.3 / 48.1 / 48.7 | 893 | 1925 |
| native reader | `no_text` restoration | ABCNet v2 | 75.4 / 73.3 / 74.3 | 48.4 / 47.1 / 47.7 | 874 | 1925 |
| native reader | `no_text_ocr_loss` restoration | TESTR | 83.2 / 60.2 / 69.8 | 65.8 / 47.5 / 55.2 | 883 | 1407 |
| native reader | `no_text_ocr_loss` restoration | ABCNet v2 | 84.1 / 60.2 / 70.1 | 65.9 / 47.1 / 54.9 | 875 | 1407 |
| TESTR | low-quality image | TESTR | 80.5 / 55.8 / 65.9 | 60.5 / 41.9 / 49.5 | 778 | 772 |
| TESTR | low-quality image | ABCNet v2 | 82.3 / 54.9 / 65.9 | 62.3 / 41.6 / 49.9 | 772 | 772 |
| TESTR | `no_text` restoration | TESTR | 76.7 / 74.6 / 75.6 | 47.8 / 46.5 / 47.1 | 863 | 1782 |
| TESTR | `no_text` restoration | ABCNet v2 | 77.0 / 74.0 / 75.5 | 47.6 / 45.7 / 46.6 | 849 | 1782 |
| TESTR | `no_text_ocr_loss` restoration | TESTR | 84.1 / 56.8 / 67.8 | 68.3 / 46.1 / 55.1 | 857 | 1182 |
| TESTR | `no_text_ocr_loss` restoration | ABCNet v2 | 86.5 / 56.7 / 68.5 | 68.6 / 45.0 / 54.3 | 835 | 1182 |

## Time per image (median seconds) and memory

| system | images | preview | exchange | reading | parsing | conditioning | restoration | other | total | peak allocated GiB | peak reserved GiB | sampled card-wide peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reads the low-quality image, no preview | 100 | 0.000 | 0.000 | 3.853 | 0.001 | 0.086 | 0.105 | 0.003 | 4.074 | 33.4 | 34.2 | 34.6 |
| preview without text by the weights of the final restoration (`bind_ocr_loss`) | 100 | 0.094 | 0.000 | 3.978 | 0.001 | 0.084 | 0.098 | 0.001 | 4.291 | 33.4 | 34.2 | 34.6 |
| preview by `no_text`, weights exchanged from CPU memory twice per image | 100 | 0.100 | 1.326 | 6.972 | 0.001 | 0.093 | 0.101 | 0.001 | 8.572 | 33.5 | 34.2 | 34.7 |

Medians of the stages need not add up to the median total. The card-wide peak is sampled and a lower bound.

## Files of the script folder edited since a run (information)

No result above was made by a program that has changed since: that is checked. These other files have.

None.
