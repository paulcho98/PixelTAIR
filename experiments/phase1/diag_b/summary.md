# Diagnostic B: before and after VES, and the words lost with the OCR loss (Real-Text)

## Lost and gained words, no_text_ocr_loss against no_text (no text, TESTR, official threshold)

| run | predictions | matched_words | exact_words | ground_truth_words |
|---|---|---|---|---|
| no_text | 1792 | 1405 | 853 | 1857 |
| no_text_ocr_loss | 1200 | 1037 | 837 | 1857 |

| notion | words | retained | gained | lost | missed_both | no_text_total | no_text_ocr_loss_total | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|
| exact end-to-end read | 1857 | 779 | 58 | 74 | 946 | 853 | 837 | 0.1915 |
| detected | 1857 | 1021 | 16 | 384 | 436 | 1405 | 1037 | 1.224e-92 |

Detection of the words of each end-to-end category:

| end_to_end | words | detection_retained | detection_gained | detection_lost | detection_missed_both |
|---|---|---|---|---|---|
| retained | 779 | 779 | 0 | 0 | 0 |
| gained | 58 | 45 | 13 | 0 | 0 |
| lost | 74 | 20 | 0 | 54 | 0 |
| missed_both | 946 | 177 | 3 | 330 | 436 |

## Lost words on the fixed crops

Populations: words that `no_text` had and `no_text_ocr_loss` lost at the official TESTR threshold. Each row gives its number of words (the denominator) and how many of them the recognizers read correctly (normalized rule) on the ground-truth polygon of each image. `ground_truth_crop_read_by` is the calibration: where no reader reads the ground-truth crop, a failure on a restoration says nothing about the restoration. These are readings, not a statement about the glyphs; for that see the sheets.

### Lost exact end-to-end reads: 74 words, all of them on 7 sheets in `/work/pixeltair_runs/phase1/diag_b/tables/lost_words/lost_exact_reads`

| spotter_on_no_text_ocr_loss | ground_truth_crop_read_by | words | low_quality: either | no_text: either | before_ves: either | after_ves: parseq | after_ves: independent | after_ves: either | after_ves: neither |
|---|---|---|---|---|---|---|---|---|---|
| all | any | 74 | 49 | 73 | 57 | 64 | 42 | 64 | 10 |
| all | both readers | 69 | 45 | 68 | 53 | 60 | 42 | 60 | 9 |
| all | one reader | 5 | 4 | 5 | 4 | 4 | 0 | 4 | 1 |
| all | no reader | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| not detected | any | 54 | 33 | 53 | 40 | 48 | 32 | 48 | 6 |
| not detected | both readers | 53 | 32 | 52 | 39 | 47 | 32 | 47 | 6 |
| not detected | one reader | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 |
| not detected | no reader | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| detected but misread | any | 20 | 16 | 20 | 17 | 16 | 10 | 16 | 4 |
| detected but misread | both readers | 16 | 13 | 16 | 14 | 13 | 10 | 13 | 3 |
| detected but misread | one reader | 4 | 3 | 4 | 3 | 3 | 0 | 3 | 1 |
| detected but misread | no reader | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Lost detections: 384 words, all of them on 32 sheets in `/work/pixeltair_runs/phase1/diag_b/tables/lost_words/lost_detections`

| spotter_on_no_text_ocr_loss | ground_truth_crop_read_by | words | low_quality: either | no_text: either | before_ves: either | after_ves: parseq | after_ves: independent | after_ves: either | after_ves: neither |
|---|---|---|---|---|---|---|---|---|---|
| all | any | 384 | 102 | 75 | 80 | 100 | 50 | 101 | 283 |
| all | both readers | 334 | 91 | 68 | 73 | 92 | 49 | 93 | 241 |
| all | one reader | 42 | 11 | 7 | 7 | 8 | 1 | 8 | 34 |
| all | no reader | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| not detected | any | 384 | 102 | 75 | 80 | 100 | 50 | 101 | 283 |
| not detected | both readers | 334 | 91 | 68 | 73 | 92 | 49 | 93 | 241 |
| not detected | one reader | 42 | 11 | 7 | 7 | 8 | 1 | 8 | 34 |
| not detected | no reader | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| detected but misread | any | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| detected but misread | both readers | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| detected but misread | one reader | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| detected but misread | no reader | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Fixed-crop reads before and after VES

Images: 847. Readings of the independent recognizer that never ended (counted as wrong): 0 on the restorations.

before = the head's image, after = the output with the VES correction. broken = correct before, wrong after.

The image before VES gets AdaIN colour statistics of its own, as the pipeline would finish it. This table is therefore the effect of VES through the whole finishing step, colour statistics included.

| run | condition | before | words_of | reader | rule | words | correct_before_correct_after | correct_before_wrong_after | wrong_before_correct_after | wrong_before_wrong_after | accuracy_before | accuracy_after | broken_share_of_all | broken_share_of_correct_before | repaired_share_of_all | repaired_share_of_wrong_before | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_text | no_text | before VES (primary) | all eligible words | parseq | normalized (primary) | 1854 | 1114 | 0 | 5 | 735 | 0.6009 | 0.6036 | 0 | 0 | 0.002697 | 0.006757 | 0.0625 |
| no_text | no_text | before VES (primary) | all eligible words | parseq | raw string | 1854 | 1089 | 1 | 6 | 758 | 0.5879 | 0.5906 | 0.000539 | 0.000917 | 0.003236 | 0.007853 | 0.125 |
| no_text | no_text | before VES (primary) | all eligible words | independent | normalized (primary) | 1854 | 987 | 12 | 15 | 840 | 0.5388 | 0.5405 | 0.006472 | 0.01201 | 0.008091 | 0.01754 | 0.7011 |
| no_text | no_text | before VES (primary) | all eligible words | independent | raw string | 1854 | 906 | 9 | 23 | 916 | 0.4935 | 0.5011 | 0.004854 | 0.009836 | 0.01241 | 0.02449 | 0.02006 |
| no_text | no_text | before VES (primary) | lost end-to-end reads | parseq | normalized (primary) | 74 | 73 | 0 | 0 | 1 | 0.9865 | 0.9865 | 0 | 0 | 0 | 0 | 1 |
| no_text | no_text | before VES (primary) | lost end-to-end reads | parseq | raw string | 74 | 69 | 0 | 0 | 5 | 0.9324 | 0.9324 | 0 | 0 | 0 | 0 | 1 |
| no_text | no_text | before VES (primary) | lost end-to-end reads | independent | normalized (primary) | 74 | 62 | 1 | 2 | 9 | 0.8514 | 0.8649 | 0.01351 | 0.01587 | 0.02703 | 0.1818 | 1 |
| no_text | no_text | before VES (primary) | lost end-to-end reads | independent | raw string | 74 | 55 | 1 | 2 | 16 | 0.7568 | 0.7703 | 0.01351 | 0.01786 | 0.02703 | 0.1111 | 1 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | parseq | normalized (primary) | 1854 | 1154 | 10 | 35 | 655 | 0.6278 | 0.6413 | 0.005394 | 0.008591 | 0.01888 | 0.05072 | 0.0002471 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | parseq | raw string | 1854 | 1136 | 10 | 33 | 675 | 0.6181 | 0.6305 | 0.005394 | 0.008726 | 0.0178 | 0.04661 | 0.0006061 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | independent | normalized (primary) | 1854 | 988 | 13 | 12 | 841 | 0.5399 | 0.5394 | 0.007012 | 0.01299 | 0.006472 | 0.01407 | 1 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | independent | raw string | 1854 | 921 | 9 | 12 | 912 | 0.5016 | 0.5032 | 0.004854 | 0.009677 | 0.006472 | 0.01299 | 0.6636 |
| no_text_ocr_loss | no_text | before VES (primary) | lost end-to-end reads | parseq | normalized (primary) | 74 | 55 | 0 | 9 | 10 | 0.7432 | 0.8649 | 0 | 0 | 0.1216 | 0.4737 | 0.003906 |
| no_text_ocr_loss | no_text | before VES (primary) | lost end-to-end reads | parseq | raw string | 74 | 55 | 0 | 8 | 11 | 0.7432 | 0.8514 | 0 | 0 | 0.1081 | 0.4211 | 0.007812 |
| no_text_ocr_loss | no_text | before VES (primary) | lost end-to-end reads | independent | normalized (primary) | 74 | 41 | 2 | 1 | 30 | 0.5811 | 0.5676 | 0.02703 | 0.04651 | 0.01351 | 0.03226 | 1 |
| no_text_ocr_loss | no_text | before VES (primary) | lost end-to-end reads | independent | raw string | 74 | 36 | 2 | 2 | 34 | 0.5135 | 0.5135 | 0.02703 | 0.05263 | 0.02703 | 0.05556 | 1 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | parseq | normalized (primary) | 1854 | 1652 | 3 | 2 | 197 | 0.8927 | 0.8921 | 0.001618 | 0.001813 | 0.001079 | 0.01005 | 1 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | parseq | raw string | 1854 | 1631 | 3 | 3 | 217 | 0.8813 | 0.8813 | 0.001618 | 0.001836 | 0.001618 | 0.01364 | 1 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | independent | normalized (primary) | 1854 | 1445 | 7 | 17 | 385 | 0.7832 | 0.7886 | 0.003776 | 0.004821 | 0.009169 | 0.04229 | 0.06391 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | independent | raw string | 1854 | 1302 | 7 | 27 | 518 | 0.706 | 0.7168 | 0.003776 | 0.005348 | 0.01456 | 0.04954 | 0.0008214 |
| bind_ocr_loss | bind | before VES (primary) | lost end-to-end reads | parseq | normalized (primary) | 74 | 72 | 0 | 0 | 2 | 0.973 | 0.973 | 0 | 0 | 0 | 0 | 1 |
| bind_ocr_loss | bind | before VES (primary) | lost end-to-end reads | parseq | raw string | 74 | 72 | 0 | 0 | 2 | 0.973 | 0.973 | 0 | 0 | 0 | 0 | 1 |
| bind_ocr_loss | bind | before VES (primary) | lost end-to-end reads | independent | normalized (primary) | 74 | 67 | 0 | 1 | 6 | 0.9054 | 0.9189 | 0 | 0 | 0.01351 | 0.1429 | 1 |
| bind_ocr_loss | bind | before VES (primary) | lost end-to-end reads | independent | raw string | 74 | 58 | 0 | 1 | 15 | 0.7838 | 0.7973 | 0 | 0 | 0.01351 | 0.0625 | 1 |

Secondary: the same with the colour step held fixed, i.e. the image before VES finished with the scale and shift of the output:

| run | condition | before | words_of | reader | rule | words | correct_before_correct_after | correct_before_wrong_after | wrong_before_correct_after | wrong_before_wrong_after | accuracy_before | accuracy_after | broken_share_of_all | broken_share_of_correct_before | repaired_share_of_all | repaired_share_of_wrong_before | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_text | no_text | before VES, colour step of the output | all eligible words | parseq | normalized (primary) | 1854 | 1114 | 0 | 5 | 735 | 0.6009 | 0.6036 | 0 | 0 | 0.002697 | 0.006757 | 0.0625 |
| no_text | no_text | before VES, colour step of the output | all eligible words | parseq | raw string | 1854 | 1089 | 1 | 6 | 758 | 0.5879 | 0.5906 | 0.000539 | 0.000917 | 0.003236 | 0.007853 | 0.125 |
| no_text | no_text | before VES, colour step of the output | all eligible words | independent | normalized (primary) | 1854 | 988 | 13 | 14 | 839 | 0.5399 | 0.5405 | 0.007012 | 0.01299 | 0.007551 | 0.01641 | 1 |
| no_text | no_text | before VES, colour step of the output | all eligible words | independent | raw string | 1854 | 907 | 9 | 22 | 916 | 0.4941 | 0.5011 | 0.004854 | 0.009825 | 0.01187 | 0.02345 | 0.02945 |
| no_text | no_text | before VES, colour step of the output | lost end-to-end reads | parseq | normalized (primary) | 74 | 73 | 0 | 0 | 1 | 0.9865 | 0.9865 | 0 | 0 | 0 | 0 | 1 |
| no_text | no_text | before VES, colour step of the output | lost end-to-end reads | parseq | raw string | 74 | 69 | 0 | 0 | 5 | 0.9324 | 0.9324 | 0 | 0 | 0 | 0 | 1 |
| no_text | no_text | before VES, colour step of the output | lost end-to-end reads | independent | normalized (primary) | 74 | 62 | 1 | 2 | 9 | 0.8514 | 0.8649 | 0.01351 | 0.01587 | 0.02703 | 0.1818 | 1 |
| no_text | no_text | before VES, colour step of the output | lost end-to-end reads | independent | raw string | 74 | 55 | 1 | 2 | 16 | 0.7568 | 0.7703 | 0.01351 | 0.01786 | 0.02703 | 0.1111 | 1 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | parseq | normalized (primary) | 1854 | 1153 | 10 | 36 | 655 | 0.6273 | 0.6413 | 0.005394 | 0.008598 | 0.01942 | 0.0521 | 0.0001564 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | parseq | raw string | 1854 | 1134 | 10 | 35 | 675 | 0.617 | 0.6305 | 0.005394 | 0.008741 | 0.01888 | 0.0493 | 0.0002471 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | independent | normalized (primary) | 1854 | 989 | 12 | 11 | 842 | 0.5399 | 0.5394 | 0.006472 | 0.01199 | 0.005933 | 0.0129 | 1 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | independent | raw string | 1854 | 921 | 9 | 12 | 912 | 0.5016 | 0.5032 | 0.004854 | 0.009677 | 0.006472 | 0.01299 | 0.6636 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost end-to-end reads | parseq | normalized (primary) | 74 | 54 | 0 | 10 | 10 | 0.7297 | 0.8649 | 0 | 0 | 0.1351 | 0.5 | 0.001953 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost end-to-end reads | parseq | raw string | 74 | 54 | 0 | 9 | 11 | 0.7297 | 0.8514 | 0 | 0 | 0.1216 | 0.45 | 0.003906 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost end-to-end reads | independent | normalized (primary) | 74 | 41 | 2 | 1 | 30 | 0.5811 | 0.5676 | 0.02703 | 0.04651 | 0.01351 | 0.03226 | 1 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost end-to-end reads | independent | raw string | 74 | 36 | 2 | 2 | 34 | 0.5135 | 0.5135 | 0.02703 | 0.05263 | 0.02703 | 0.05556 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | parseq | normalized (primary) | 1854 | 1652 | 4 | 2 | 196 | 0.8932 | 0.8921 | 0.002157 | 0.002415 | 0.001079 | 0.0101 | 0.6875 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | parseq | raw string | 1854 | 1631 | 4 | 3 | 216 | 0.8819 | 0.8813 | 0.002157 | 0.002446 | 0.001618 | 0.0137 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | independent | normalized (primary) | 1854 | 1445 | 8 | 17 | 384 | 0.7837 | 0.7886 | 0.004315 | 0.005506 | 0.009169 | 0.04239 | 0.1078 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | independent | raw string | 1854 | 1301 | 8 | 28 | 517 | 0.706 | 0.7168 | 0.004315 | 0.006112 | 0.0151 | 0.05138 | 0.001193 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost end-to-end reads | parseq | normalized (primary) | 74 | 72 | 0 | 0 | 2 | 0.973 | 0.973 | 0 | 0 | 0 | 0 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost end-to-end reads | parseq | raw string | 74 | 72 | 0 | 0 | 2 | 0.973 | 0.973 | 0 | 0 | 0 | 0 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost end-to-end reads | independent | normalized (primary) | 74 | 67 | 0 | 1 | 6 | 0.9054 | 0.9189 | 0 | 0 | 0.01351 | 0.1429 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost end-to-end reads | independent | raw string | 74 | 58 | 0 | 1 | 15 | 0.7838 | 0.7973 | 0 | 0 | 0.01351 | 0.0625 | 1 |

Reading accuracy on the reference images:

| words_of | image | reader | words | accuracy, normalized (primary) | accuracy, raw string |
|---|---|---|---|---|---|
| all eligible words | high_quality | parseq | 1854 | 0.9558 | 0.9482 |
| all eligible words | high_quality | independent | 1854 | 0.8376 | 0.7638 |
| all eligible words | low_quality | parseq | 1854 | 0.6381 | 0.6192 |
| all eligible words | low_quality | independent | 1854 | 0.5356 | 0.4784 |
| lost end-to-end reads | high_quality | parseq | 74 | 1 | 1 |
| lost end-to-end reads | high_quality | independent | 74 | 0.9324 | 0.8378 |
| lost end-to-end reads | low_quality | parseq | 74 | 0.6216 | 0.5946 |
| lost end-to-end reads | low_quality | independent | 74 | 0.4865 | 0.4054 |

Mean VES coefficient (share of the low-quality input mixed in per band):

| run | condition | band | inside_text | outside_text | cells_inside | cells_outside | paired_difference | paired_images |
|---|---|---|---|---|---|---|---|---|
| no_text | no_text | 1 (finest) | 0.3289 | 0.2624 | 21013 | 195819 | 0.04877 | 847 |
| no_text | no_text | 2 | 0.2434 | 0.1969 | 21013 | 195819 | 0.03667 | 847 |
| no_text | no_text | 3 | 0.02531 | 0.01962 | 21013 | 195819 | 0.007974 | 847 |
| no_text | no_text | 4 (low-pass) | 0.08119 | 0.06524 | 21013 | 195819 | 0.0154 | 847 |
| no_text_ocr_loss | no_text | 1 (finest) | 0.3321 | 0.2742 | 21013 | 195819 | 0.06394 | 847 |
| no_text_ocr_loss | no_text | 2 | 0.2074 | 0.1643 | 21013 | 195819 | 0.05029 | 847 |
| no_text_ocr_loss | no_text | 3 | 0.03253 | 0.01711 | 21013 | 195819 | 0.03024 | 847 |
| no_text_ocr_loss | no_text | 4 (low-pass) | 0.1053 | 0.07484 | 21013 | 195819 | 0.04349 | 847 |
| bind_ocr_loss | bind | 1 (finest) | 0.293 | 0.2471 | 21013 | 195819 | 0.03457 | 847 |
| bind_ocr_loss | bind | 2 | 0.198 | 0.1666 | 21013 | 195819 | 0.02414 | 847 |
| bind_ocr_loss | bind | 3 | 0.01631 | 0.01357 | 21013 | 195819 | 0.003434 | 847 |
| bind_ocr_loss | bind | 4 (low-pass) | 0.0836 | 0.06738 | 21013 | 195819 | 0.01558 | 847 |

## Fixed-crop reads before and after VES

Images: 847. Readings of the independent recognizer that never ended (counted as wrong): 0 on the restorations.

before = the head's image, after = the output with the VES correction. broken = correct before, wrong after.

The image before VES gets AdaIN colour statistics of its own, as the pipeline would finish it. This table is therefore the effect of VES through the whole finishing step, colour statistics included.

| run | condition | before | words_of | reader | rule | words | correct_before_correct_after | correct_before_wrong_after | wrong_before_correct_after | wrong_before_wrong_after | accuracy_before | accuracy_after | broken_share_of_all | broken_share_of_correct_before | repaired_share_of_all | repaired_share_of_wrong_before | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_text | no_text | before VES (primary) | all eligible words | parseq | normalized (primary) | 1854 | 1114 | 0 | 5 | 735 | 0.6009 | 0.6036 | 0 | 0 | 0.002697 | 0.006757 | 0.0625 |
| no_text | no_text | before VES (primary) | all eligible words | parseq | raw string | 1854 | 1089 | 1 | 6 | 758 | 0.5879 | 0.5906 | 0.000539 | 0.000917 | 0.003236 | 0.007853 | 0.125 |
| no_text | no_text | before VES (primary) | all eligible words | independent | normalized (primary) | 1854 | 987 | 12 | 15 | 840 | 0.5388 | 0.5405 | 0.006472 | 0.01201 | 0.008091 | 0.01754 | 0.7011 |
| no_text | no_text | before VES (primary) | all eligible words | independent | raw string | 1854 | 906 | 9 | 23 | 916 | 0.4935 | 0.5011 | 0.004854 | 0.009836 | 0.01241 | 0.02449 | 0.02006 |
| no_text | no_text | before VES (primary) | lost detections | parseq | normalized (primary) | 384 | 71 | 0 | 1 | 312 | 0.1849 | 0.1875 | 0 | 0 | 0.002604 | 0.003195 | 1 |
| no_text | no_text | before VES (primary) | lost detections | parseq | raw string | 384 | 65 | 0 | 1 | 318 | 0.1693 | 0.1719 | 0 | 0 | 0.002604 | 0.003135 | 1 |
| no_text | no_text | before VES (primary) | lost detections | independent | normalized (primary) | 384 | 57 | 1 | 4 | 322 | 0.151 | 0.1589 | 0.002604 | 0.01724 | 0.01042 | 0.01227 | 0.375 |
| no_text | no_text | before VES (primary) | lost detections | independent | raw string | 384 | 53 | 1 | 5 | 325 | 0.1406 | 0.151 | 0.002604 | 0.01852 | 0.01302 | 0.01515 | 0.2188 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | parseq | normalized (primary) | 1854 | 1154 | 10 | 35 | 655 | 0.6278 | 0.6413 | 0.005394 | 0.008591 | 0.01888 | 0.05072 | 0.0002471 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | parseq | raw string | 1854 | 1136 | 10 | 33 | 675 | 0.6181 | 0.6305 | 0.005394 | 0.008726 | 0.0178 | 0.04661 | 0.0006061 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | independent | normalized (primary) | 1854 | 988 | 13 | 12 | 841 | 0.5399 | 0.5394 | 0.007012 | 0.01299 | 0.006472 | 0.01407 | 1 |
| no_text_ocr_loss | no_text | before VES (primary) | all eligible words | independent | raw string | 1854 | 921 | 9 | 12 | 912 | 0.5016 | 0.5032 | 0.004854 | 0.009677 | 0.006472 | 0.01299 | 0.6636 |
| no_text_ocr_loss | no_text | before VES (primary) | lost detections | parseq | normalized (primary) | 384 | 73 | 4 | 27 | 280 | 0.2005 | 0.2604 | 0.01042 | 0.05195 | 0.07031 | 0.08795 | 3.395e-05 |
| no_text_ocr_loss | no_text | before VES (primary) | lost detections | parseq | raw string | 384 | 69 | 4 | 25 | 286 | 0.1901 | 0.2448 | 0.01042 | 0.0548 | 0.0651 | 0.08039 | 0.0001037 |
| no_text_ocr_loss | no_text | before VES (primary) | lost detections | independent | normalized (primary) | 384 | 47 | 3 | 3 | 331 | 0.1302 | 0.1302 | 0.007812 | 0.06 | 0.007812 | 0.008982 | 1 |
| no_text_ocr_loss | no_text | before VES (primary) | lost detections | independent | raw string | 384 | 37 | 3 | 2 | 342 | 0.1042 | 0.1016 | 0.007812 | 0.075 | 0.005208 | 0.005814 | 1 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | parseq | normalized (primary) | 1854 | 1652 | 3 | 2 | 197 | 0.8927 | 0.8921 | 0.001618 | 0.001813 | 0.001079 | 0.01005 | 1 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | parseq | raw string | 1854 | 1631 | 3 | 3 | 217 | 0.8813 | 0.8813 | 0.001618 | 0.001836 | 0.001618 | 0.01364 | 1 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | independent | normalized (primary) | 1854 | 1445 | 7 | 17 | 385 | 0.7832 | 0.7886 | 0.003776 | 0.004821 | 0.009169 | 0.04229 | 0.06391 |
| bind_ocr_loss | bind | before VES (primary) | all eligible words | independent | raw string | 1854 | 1302 | 7 | 27 | 518 | 0.706 | 0.7168 | 0.003776 | 0.005348 | 0.01456 | 0.04954 | 0.0008214 |
| bind_ocr_loss | bind | before VES (primary) | lost detections | parseq | normalized (primary) | 384 | 347 | 1 | 1 | 35 | 0.9062 | 0.9062 | 0.002604 | 0.002874 | 0.002604 | 0.02778 | 1 |
| bind_ocr_loss | bind | before VES (primary) | lost detections | parseq | raw string | 384 | 340 | 1 | 1 | 42 | 0.888 | 0.888 | 0.002604 | 0.002933 | 0.002604 | 0.02326 | 1 |
| bind_ocr_loss | bind | before VES (primary) | lost detections | independent | normalized (primary) | 384 | 318 | 0 | 3 | 63 | 0.8281 | 0.8359 | 0 | 0 | 0.007812 | 0.04546 | 0.25 |
| bind_ocr_loss | bind | before VES (primary) | lost detections | independent | raw string | 384 | 260 | 1 | 7 | 116 | 0.6797 | 0.6953 | 0.002604 | 0.003831 | 0.01823 | 0.05691 | 0.07031 |

Secondary: the same with the colour step held fixed, i.e. the image before VES finished with the scale and shift of the output:

| run | condition | before | words_of | reader | rule | words | correct_before_correct_after | correct_before_wrong_after | wrong_before_correct_after | wrong_before_wrong_after | accuracy_before | accuracy_after | broken_share_of_all | broken_share_of_correct_before | repaired_share_of_all | repaired_share_of_wrong_before | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_text | no_text | before VES, colour step of the output | all eligible words | parseq | normalized (primary) | 1854 | 1114 | 0 | 5 | 735 | 0.6009 | 0.6036 | 0 | 0 | 0.002697 | 0.006757 | 0.0625 |
| no_text | no_text | before VES, colour step of the output | all eligible words | parseq | raw string | 1854 | 1089 | 1 | 6 | 758 | 0.5879 | 0.5906 | 0.000539 | 0.000917 | 0.003236 | 0.007853 | 0.125 |
| no_text | no_text | before VES, colour step of the output | all eligible words | independent | normalized (primary) | 1854 | 988 | 13 | 14 | 839 | 0.5399 | 0.5405 | 0.007012 | 0.01299 | 0.007551 | 0.01641 | 1 |
| no_text | no_text | before VES, colour step of the output | all eligible words | independent | raw string | 1854 | 907 | 9 | 22 | 916 | 0.4941 | 0.5011 | 0.004854 | 0.009825 | 0.01187 | 0.02345 | 0.02945 |
| no_text | no_text | before VES, colour step of the output | lost detections | parseq | normalized (primary) | 384 | 71 | 0 | 1 | 312 | 0.1849 | 0.1875 | 0 | 0 | 0.002604 | 0.003195 | 1 |
| no_text | no_text | before VES, colour step of the output | lost detections | parseq | raw string | 384 | 65 | 0 | 1 | 318 | 0.1693 | 0.1719 | 0 | 0 | 0.002604 | 0.003135 | 1 |
| no_text | no_text | before VES, colour step of the output | lost detections | independent | normalized (primary) | 384 | 58 | 1 | 3 | 322 | 0.1536 | 0.1589 | 0.002604 | 0.01695 | 0.007812 | 0.009231 | 0.625 |
| no_text | no_text | before VES, colour step of the output | lost detections | independent | raw string | 384 | 54 | 1 | 4 | 325 | 0.1432 | 0.151 | 0.002604 | 0.01818 | 0.01042 | 0.01216 | 0.375 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | parseq | normalized (primary) | 1854 | 1153 | 10 | 36 | 655 | 0.6273 | 0.6413 | 0.005394 | 0.008598 | 0.01942 | 0.0521 | 0.0001564 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | parseq | raw string | 1854 | 1134 | 10 | 35 | 675 | 0.617 | 0.6305 | 0.005394 | 0.008741 | 0.01888 | 0.0493 | 0.0002471 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | independent | normalized (primary) | 1854 | 989 | 12 | 11 | 842 | 0.5399 | 0.5394 | 0.006472 | 0.01199 | 0.005933 | 0.0129 | 1 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | all eligible words | independent | raw string | 1854 | 921 | 9 | 12 | 912 | 0.5016 | 0.5032 | 0.004854 | 0.009677 | 0.006472 | 0.01299 | 0.6636 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost detections | parseq | normalized (primary) | 384 | 72 | 4 | 28 | 280 | 0.1979 | 0.2604 | 0.01042 | 0.05263 | 0.07292 | 0.09091 | 1.93e-05 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost detections | parseq | raw string | 384 | 67 | 4 | 27 | 286 | 0.1849 | 0.2448 | 0.01042 | 0.05634 | 0.07031 | 0.08626 | 3.395e-05 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost detections | independent | normalized (primary) | 384 | 48 | 2 | 2 | 332 | 0.1302 | 0.1302 | 0.005208 | 0.04 | 0.005208 | 0.005988 | 1 |
| no_text_ocr_loss | no_text | before VES, colour step of the output | lost detections | independent | raw string | 384 | 37 | 3 | 2 | 342 | 0.1042 | 0.1016 | 0.007812 | 0.075 | 0.005208 | 0.005814 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | parseq | normalized (primary) | 1854 | 1652 | 4 | 2 | 196 | 0.8932 | 0.8921 | 0.002157 | 0.002415 | 0.001079 | 0.0101 | 0.6875 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | parseq | raw string | 1854 | 1631 | 4 | 3 | 216 | 0.8819 | 0.8813 | 0.002157 | 0.002446 | 0.001618 | 0.0137 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | independent | normalized (primary) | 1854 | 1445 | 8 | 17 | 384 | 0.7837 | 0.7886 | 0.004315 | 0.005506 | 0.009169 | 0.04239 | 0.1078 |
| bind_ocr_loss | bind | before VES, colour step of the output | all eligible words | independent | raw string | 1854 | 1301 | 8 | 28 | 517 | 0.706 | 0.7168 | 0.004315 | 0.006112 | 0.0151 | 0.05138 | 0.001193 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost detections | parseq | normalized (primary) | 384 | 347 | 2 | 1 | 34 | 0.9089 | 0.9062 | 0.005208 | 0.005731 | 0.002604 | 0.02857 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost detections | parseq | raw string | 384 | 340 | 2 | 1 | 41 | 0.8906 | 0.888 | 0.005208 | 0.005848 | 0.002604 | 0.02381 | 1 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost detections | independent | normalized (primary) | 384 | 318 | 0 | 3 | 63 | 0.8281 | 0.8359 | 0 | 0 | 0.007812 | 0.04546 | 0.25 |
| bind_ocr_loss | bind | before VES, colour step of the output | lost detections | independent | raw string | 384 | 260 | 1 | 7 | 116 | 0.6797 | 0.6953 | 0.002604 | 0.003831 | 0.01823 | 0.05691 | 0.07031 |

Reading accuracy on the reference images:

| words_of | image | reader | words | accuracy, normalized (primary) | accuracy, raw string |
|---|---|---|---|---|---|
| all eligible words | high_quality | parseq | 1854 | 0.9558 | 0.9482 |
| all eligible words | high_quality | independent | 1854 | 0.8376 | 0.7638 |
| all eligible words | low_quality | parseq | 1854 | 0.6381 | 0.6192 |
| all eligible words | low_quality | independent | 1854 | 0.5356 | 0.4784 |
| lost detections | high_quality | parseq | 384 | 0.9688 | 0.9609 |
| lost detections | high_quality | independent | 384 | 0.8802 | 0.7266 |
| lost detections | low_quality | parseq | 384 | 0.2422 | 0.2188 |
| lost detections | low_quality | independent | 384 | 0.1276 | 0.09375 |

Mean VES coefficient (share of the low-quality input mixed in per band):

| run | condition | band | inside_text | outside_text | cells_inside | cells_outside | paired_difference | paired_images |
|---|---|---|---|---|---|---|---|---|
| no_text | no_text | 1 (finest) | 0.3289 | 0.2624 | 21013 | 195819 | 0.04877 | 847 |
| no_text | no_text | 2 | 0.2434 | 0.1969 | 21013 | 195819 | 0.03667 | 847 |
| no_text | no_text | 3 | 0.02531 | 0.01962 | 21013 | 195819 | 0.007974 | 847 |
| no_text | no_text | 4 (low-pass) | 0.08119 | 0.06524 | 21013 | 195819 | 0.0154 | 847 |
| no_text_ocr_loss | no_text | 1 (finest) | 0.3321 | 0.2742 | 21013 | 195819 | 0.06394 | 847 |
| no_text_ocr_loss | no_text | 2 | 0.2074 | 0.1643 | 21013 | 195819 | 0.05029 | 847 |
| no_text_ocr_loss | no_text | 3 | 0.03253 | 0.01711 | 21013 | 195819 | 0.03024 | 847 |
| no_text_ocr_loss | no_text | 4 (low-pass) | 0.1053 | 0.07484 | 21013 | 195819 | 0.04349 | 847 |
| bind_ocr_loss | bind | 1 (finest) | 0.293 | 0.2471 | 21013 | 195819 | 0.03457 | 847 |
| bind_ocr_loss | bind | 2 | 0.198 | 0.1666 | 21013 | 195819 | 0.02414 | 847 |
| bind_ocr_loss | bind | 3 | 0.01631 | 0.01357 | 21013 | 195819 | 0.003434 | 847 |
| bind_ocr_loss | bind | 4 (low-pass) | 0.0836 | 0.06738 | 21013 | 195819 | 0.01558 | 847 |

## TESTR end to end before and after VES

| run | condition | image | predictions | matched_words | exact_words | detection_f1 | end_to_end_f1 |
|---|---|---|---|---|---|---|---|
| no_text | no_text | before VES | 1775 | 1394 | 849 | 0.7676 | 0.4675 |
| no_text | no_text | after VES | 1792 | 1405 | 853 | 0.7701 | 0.4675 |
| no_text_ocr_loss | no_text | before VES | 1197 | 1039 | 831 | 0.6804 | 0.5442 |
| no_text_ocr_loss | no_text | after VES | 1200 | 1037 | 837 | 0.6784 | 0.5476 |
| bind_ocr_loss | bind | before VES | 1852 | 1565 | 1351 | 0.8439 | 0.7285 |
| bind_ocr_loss | bind | after VES | 1856 | 1558 | 1343 | 0.8392 | 0.7234 |

| run | condition | words_of | notion | words | correct_before_correct_after | correct_before_wrong_after | wrong_before_correct_after | wrong_before_wrong_after | accuracy_before | accuracy_after | broken_share_of_all | broken_share_of_correct_before | repaired_share_of_all | repaired_share_of_wrong_before | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_text | no_text | all words | detected | 1857 | 1378 | 16 | 27 | 436 | 0.7507 | 0.7566 | 0.008616 | 0.01148 | 0.01454 | 0.05831 | 0.1263 |
| no_text | no_text | all words | exact end-to-end read | 1857 | 830 | 19 | 23 | 985 | 0.4572 | 0.4593 | 0.01023 | 0.02238 | 0.01239 | 0.02282 | 0.644 |
| no_text | no_text | lost end-to-end reads | detected | 74 | 69 | 0 | 5 | 0 | 0.9324 | 1 | 0 | 0 | 0.06757 | 1 | 0.0625 |
| no_text | no_text | lost end-to-end reads | exact end-to-end read | 74 | 67 | 0 | 7 | 0 | 0.9054 | 1 | 0 | 0 | 0.09459 | 1 | 0.01562 |
| no_text | no_text | lost detections | detected | 384 | 377 | 0 | 7 | 0 | 0.9818 | 1 | 0 | 0 | 0.01823 | 1 | 0.01562 |
| no_text | no_text | lost detections | exact end-to-end read | 384 | 50 | 1 | 4 | 329 | 0.1328 | 0.1406 | 0.002604 | 0.01961 | 0.01042 | 0.01201 | 0.375 |
| no_text_ocr_loss | no_text | all words | detected | 1857 | 1022 | 17 | 15 | 803 | 0.5595 | 0.5584 | 0.009155 | 0.01636 | 0.008078 | 0.01834 | 0.8601 |
| no_text_ocr_loss | no_text | all words | exact end-to-end read | 1857 | 813 | 18 | 24 | 1002 | 0.4475 | 0.4507 | 0.009693 | 0.02166 | 0.01292 | 0.02339 | 0.4408 |
| no_text_ocr_loss | no_text | lost end-to-end reads | detected | 74 | 19 | 6 | 1 | 48 | 0.3378 | 0.2703 | 0.08108 | 0.24 | 0.01351 | 0.02041 | 0.125 |
| no_text_ocr_loss | no_text | lost end-to-end reads | exact end-to-end read | 74 | 0 | 9 | 0 | 65 | 0.1216 | 0 | 0.1216 | 1 | 0 | 0 | 0.003906 |
| no_text_ocr_loss | no_text | lost detections | detected | 384 | 0 | 14 | 0 | 370 | 0.03646 | 0 | 0.03646 | 1 | 0 | 0 | 0.0001221 |
| no_text_ocr_loss | no_text | lost detections | exact end-to-end read | 384 | 0 | 6 | 0 | 378 | 0.01562 | 0 | 0.01562 | 1 | 0 | 0 | 0.03125 |
| bind_ocr_loss | bind | all words | detected | 1857 | 1545 | 20 | 13 | 279 | 0.8428 | 0.839 | 0.01077 | 0.01278 | 0.007001 | 0.04452 | 0.2962 |
| bind_ocr_loss | bind | all words | exact end-to-end read | 1857 | 1328 | 23 | 15 | 491 | 0.7275 | 0.7232 | 0.01239 | 0.01702 | 0.008078 | 0.02964 | 0.2559 |
| bind_ocr_loss | bind | lost end-to-end reads | detected | 74 | 60 | 3 | 3 | 8 | 0.8514 | 0.8514 | 0.04054 | 0.04762 | 0.04054 | 0.2727 | 1 |
| bind_ocr_loss | bind | lost end-to-end reads | exact end-to-end read | 74 | 53 | 4 | 5 | 12 | 0.7703 | 0.7838 | 0.05405 | 0.07018 | 0.06757 | 0.2941 | 1 |
| bind_ocr_loss | bind | lost detections | detected | 384 | 344 | 5 | 4 | 31 | 0.9089 | 0.9062 | 0.01302 | 0.01433 | 0.01042 | 0.1143 | 1 |
| bind_ocr_loss | bind | lost detections | exact end-to-end read | 384 | 300 | 3 | 6 | 75 | 0.7891 | 0.7969 | 0.007812 | 0.009901 | 0.01562 | 0.07407 | 0.5078 |

## TESTR confidence threshold, no text

The official threshold is 0.4 and stays the primary result; the other rows are descriptive. lost_*: words that no_text had and no_text_ocr_loss lost at the official threshold; at 0.1 the evaluator's own cut-off (score > 0.1) decides.

| run | threshold | predictions | matched_words | exact_words | detection_precision | detection_recall | detection_f1 | end_to_end_precision | end_to_end_recall | end_to_end_f1 | lost_reads | lost_reads_recovered | lost_detections | lost_detections_recovered | official |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_text | 0.1 | 7621 | 1568 | 894 | 0.2057 | 0.8444 | 0.3309 | 0.1173 | 0.4814 | 0.1886 | 74 | 74 | 384 | 384 | False |
| no_text | 0.15 | 4006 | 1543 | 889 | 0.3852 | 0.8309 | 0.5264 | 0.2219 | 0.4787 | 0.3033 | 74 | 74 | 384 | 384 | False |
| no_text | 0.2 | 2775 | 1522 | 883 | 0.5485 | 0.8196 | 0.6572 | 0.3182 | 0.4755 | 0.3813 | 74 | 74 | 384 | 384 | False |
| no_text | 0.25 | 2294 | 1495 | 875 | 0.6517 | 0.8051 | 0.7203 | 0.3814 | 0.4712 | 0.4216 | 74 | 74 | 384 | 384 | False |
| no_text | 0.3 | 2057 | 1469 | 871 | 0.7141 | 0.7911 | 0.7506 | 0.4234 | 0.469 | 0.4451 | 74 | 74 | 384 | 384 | False |
| no_text | 0.35 | 1913 | 1438 | 864 | 0.7517 | 0.7744 | 0.7629 | 0.4516 | 0.4653 | 0.4584 | 74 | 74 | 384 | 384 | False |
| no_text | 0.4 | 1792 | 1405 | 853 | 0.784 | 0.7566 | 0.7701 | 0.476 | 0.4593 | 0.4675 | 74 | 74 | 384 | 384 | True |
| no_text | 0.45 | 1678 | 1361 | 831 | 0.8111 | 0.7329 | 0.77 | 0.4952 | 0.4475 | 0.4702 | 74 | 66 | 384 | 363 | False |
| no_text | 0.5 | 1572 | 1313 | 811 | 0.8352 | 0.7071 | 0.7658 | 0.5159 | 0.4367 | 0.473 | 74 | 59 | 384 | 340 | False |
| no_text | 0.55 | 1457 | 1250 | 779 | 0.8579 | 0.6731 | 0.7544 | 0.5347 | 0.4195 | 0.4701 | 74 | 50 | 384 | 309 | False |
| no_text | 0.6 | 1368 | 1186 | 757 | 0.867 | 0.6387 | 0.7355 | 0.5534 | 0.4076 | 0.4695 | 74 | 45 | 384 | 280 | False |
| no_text | 0.7 | 1148 | 1019 | 699 | 0.8876 | 0.5487 | 0.6782 | 0.6089 | 0.3764 | 0.4652 | 74 | 33 | 384 | 200 | False |
| no_text_ocr_loss | 0.1 | 6973 | 1195 | 890 | 0.1714 | 0.6435 | 0.2707 | 0.1276 | 0.4793 | 0.2016 | 74 | 26 | 384 | 64 | False |
| no_text_ocr_loss | 0.15 | 3106 | 1167 | 887 | 0.3757 | 0.6284 | 0.4703 | 0.2856 | 0.4777 | 0.3574 | 74 | 26 | 384 | 57 | False |
| no_text_ocr_loss | 0.2 | 1980 | 1142 | 881 | 0.5768 | 0.615 | 0.5953 | 0.4449 | 0.4744 | 0.4592 | 74 | 24 | 384 | 51 | False |
| no_text_ocr_loss | 0.25 | 1601 | 1119 | 875 | 0.6989 | 0.6026 | 0.6472 | 0.5465 | 0.4712 | 0.5061 | 74 | 20 | 384 | 41 | False |
| no_text_ocr_loss | 0.3 | 1387 | 1091 | 864 | 0.7866 | 0.5875 | 0.6726 | 0.6229 | 0.4653 | 0.5327 | 74 | 19 | 384 | 33 | False |
| no_text_ocr_loss | 0.35 | 1279 | 1065 | 856 | 0.8327 | 0.5735 | 0.6792 | 0.6693 | 0.461 | 0.5459 | 74 | 14 | 384 | 19 | False |
| no_text_ocr_loss | 0.4 | 1200 | 1037 | 837 | 0.8642 | 0.5584 | 0.6784 | 0.6975 | 0.4507 | 0.5476 | 74 | 0 | 384 | 0 | True |
| no_text_ocr_loss | 0.45 | 1143 | 1011 | 820 | 0.8845 | 0.5444 | 0.674 | 0.7174 | 0.4416 | 0.5467 | 74 | 0 | 384 | 0 | False |
| no_text_ocr_loss | 0.5 | 1088 | 979 | 802 | 0.8998 | 0.5272 | 0.6649 | 0.7371 | 0.4319 | 0.5447 | 74 | 0 | 384 | 0 | False |
| no_text_ocr_loss | 0.55 | 1030 | 944 | 777 | 0.9165 | 0.5083 | 0.654 | 0.7544 | 0.4184 | 0.5383 | 74 | 0 | 384 | 0 | False |
| no_text_ocr_loss | 0.6 | 985 | 905 | 753 | 0.9188 | 0.4873 | 0.6369 | 0.7645 | 0.4055 | 0.5299 | 74 | 0 | 384 | 0 | False |
| no_text_ocr_loss | 0.7 | 865 | 803 | 685 | 0.9283 | 0.4324 | 0.59 | 0.7919 | 0.3689 | 0.5033 | 74 | 0 | 384 | 0 | False |
