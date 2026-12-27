# Evaluation of the grounded word KV probe, Real-Text, bind_ocr_loss step 5,000

- 847 images, 1857 ground-truth words: 1857 conditionable, 1854 scorable on fixed crops
- weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba
- no-text reference: no_text
- existing evaluations reproduced: no_text, ground_truth_words, native_reader_words_low_quality
- same pixels in all images: text_only_kv and phase1_text_only_reference

## Whole conditions, official scores without lexicon

| condition | spotter | words read exactly | words detected | detections | detection P | R | F1 | end-to-end P | R | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| text_only_kv | TESTR | 869 | 1116 | 1310 | 85.2 | 60.1 | 70.5 | 66.3 | 46.8 | 54.9 |
| text_only_kv | ABCNet v2 | 851 | 1107 | 1292 | 85.7 | 59.6 | 70.3 | 65.9 | 45.8 | 54.0 |
| matched_context_blank_image_kv | TESTR | 857 | 1112 | 1295 | 85.9 | 59.9 | 70.6 | 66.2 | 46.1 | 54.4 |
| matched_context_blank_image_kv | ABCNet v2 | 851 | 1109 | 1260 | 88.0 | 59.7 | 71.2 | 67.5 | 45.8 | 54.6 |
| correct_image_grounded_kv | TESTR | 858 | 1118 | 1288 | 86.8 | 60.2 | 71.1 | 66.6 | 46.2 | 54.6 |
| correct_image_grounded_kv | ABCNet v2 | 844 | 1106 | 1257 | 88.0 | 59.6 | 71.0 | 67.1 | 45.4 | 54.2 |
| wrong_image_grounded_kv | TESTR | 857 | 1110 | 1290 | 86.0 | 59.8 | 70.5 | 66.4 | 46.1 | 54.5 |
| wrong_image_grounded_kv | ABCNet v2 | 848 | 1107 | 1258 | 88.0 | 59.6 | 71.1 | 67.4 | 45.7 | 54.4 |
| matched_context_blank_image_kv__word_span | TESTR | 852 | 1107 | 1280 | 86.5 | 59.6 | 70.6 | 66.6 | 45.9 | 54.3 |
| matched_context_blank_image_kv__word_span | ABCNet v2 | 844 | 1105 | 1253 | 88.2 | 59.5 | 71.1 | 67.4 | 45.4 | 54.3 |
| correct_image_grounded_kv__word_span | TESTR | 862 | 1114 | 1279 | 87.1 | 60.0 | 71.0 | 67.4 | 46.4 | 55.0 |
| correct_image_grounded_kv__word_span | ABCNet v2 | 843 | 1104 | 1252 | 88.2 | 59.5 | 71.0 | 67.3 | 45.4 | 54.2 |
| wrong_image_grounded_kv__word_span | TESTR | 853 | 1113 | 1281 | 86.9 | 59.9 | 70.9 | 66.6 | 45.9 | 54.4 |
| wrong_image_grounded_kv__word_span | ABCNet v2 | 844 | 1106 | 1258 | 87.9 | 59.6 | 71.0 | 67.1 | 45.4 | 54.2 |
| no_text | TESTR | 813 | 1027 | 1183 | 86.8 | 55.3 | 67.6 | 68.7 | 43.8 | 53.5 |
| no_text | ABCNet v2 | 800 | 1004 | 1128 | 89.0 | 54.1 | 67.3 | 70.9 | 43.1 | 53.6 |
| phase1_text_only_reference | TESTR | 869 | 1116 | 1310 | 85.2 | 60.1 | 70.5 | 66.3 | 46.8 | 54.9 |
| phase1_text_only_reference | ABCNet v2 | 851 | 1107 | 1292 | 85.7 | 59.6 | 70.3 | 65.9 | 45.8 | 54.0 |

## Fixed crops on all scorable words, % correct

| condition | recognizer | all sizes | below 16 px | 16 to below 24 px | 24 to below 32 px | 32 to below 48 px | 48 px and above |
|---|---|---|---|---|---|---|---|
| text_only_kv | PARSeq | 60.0 (1113/1854) | 1.5 (1/65) | 10.7 (36/337) | 40.5 (121/299) | 78.5 (474/604) | 87.6 (481/549) |
| text_only_kv | TrOCR | 53.8 (998/1854) | 1.5 (1/65) | 10.7 (36/337) | 38.5 (115/299) | 68.4 (413/604) | 78.9 (433/549) |
| matched_context_blank_image_kv | PARSeq | 60.2 (1117/1854) | 3.1 (2/65) | 11.0 (37/337) | 40.8 (122/299) | 78.3 (473/604) | 88.0 (483/549) |
| matched_context_blank_image_kv | TrOCR | 53.9 (1000/1854) | 1.5 (1/65) | 11.0 (37/337) | 37.8 (113/299) | 69.0 (417/604) | 78.7 (432/549) |
| correct_image_grounded_kv | PARSeq | 60.2 (1117/1854) | 3.1 (2/65) | 11.0 (37/337) | 40.5 (121/299) | 78.5 (474/604) | 88.0 (483/549) |
| correct_image_grounded_kv | TrOCR | 53.7 (996/1854) | 1.5 (1/65) | 11.0 (37/337) | 38.1 (114/299) | 68.2 (412/604) | 78.7 (432/549) |
| wrong_image_grounded_kv | PARSeq | 60.1 (1115/1854) | 3.1 (2/65) | 11.0 (37/337) | 40.5 (121/299) | 78.3 (473/604) | 87.8 (482/549) |
| wrong_image_grounded_kv | TrOCR | 53.9 (1000/1854) | 1.5 (1/65) | 11.0 (37/337) | 37.8 (113/299) | 68.7 (415/604) | 79.1 (434/549) |
| matched_context_blank_image_kv__word_span | PARSeq | 60.1 (1115/1854) | 3.1 (2/65) | 11.0 (37/337) | 40.5 (121/299) | 78.5 (474/604) | 87.6 (481/549) |
| matched_context_blank_image_kv__word_span | TrOCR | 53.8 (998/1854) | 1.5 (1/65) | 10.7 (36/337) | 37.5 (112/299) | 68.9 (416/604) | 78.9 (433/549) |
| correct_image_grounded_kv__word_span | PARSeq | 60.2 (1116/1854) | 3.1 (2/65) | 11.0 (37/337) | 40.5 (121/299) | 78.3 (473/604) | 88.0 (483/549) |
| correct_image_grounded_kv__word_span | TrOCR | 53.7 (995/1854) | 1.5 (1/65) | 11.0 (37/337) | 37.8 (113/299) | 68.4 (413/604) | 78.5 (431/549) |
| wrong_image_grounded_kv__word_span | PARSeq | 60.2 (1117/1854) | 3.1 (2/65) | 11.0 (37/337) | 40.8 (122/299) | 78.5 (474/604) | 87.8 (482/549) |
| wrong_image_grounded_kv__word_span | TrOCR | 53.9 (1000/1854) | 1.5 (1/65) | 10.7 (36/337) | 37.8 (113/299) | 69.0 (417/604) | 78.9 (433/549) |
| no_text | PARSeq | 59.2 (1098/1854) | 3.1 (2/65) | 9.8 (33/337) | 37.8 (113/299) | 78.0 (471/604) | 87.2 (479/549) |
| no_text | TrOCR | 51.7 (958/1854) | 1.5 (1/65) | 9.2 (31/337) | 34.1 (102/299) | 65.4 (395/604) | 78.1 (429/549) |
| phase1_text_only_reference | PARSeq | 60.0 (1113/1854) | 1.5 (1/65) | 10.7 (36/337) | 40.5 (121/299) | 78.5 (474/604) | 87.6 (481/549) |
| phase1_text_only_reference | TrOCR | 53.8 (998/1854) | 1.5 (1/65) | 10.7 (36/337) | 38.5 (115/299) | 68.4 (413/604) | 78.9 (433/549) |

## Words grouped by the hints of text_only_kv, matched_context_blank_image_kv, correct_image_grounded_kv, wrong_image_grounded_kv, matched_context_blank_image_kv__word_span, correct_image_grounded_kv__word_span, wrong_image_grounded_kv__word_span, phase1_text_only_reference

The groups are fixed by these hints; every condition is evaluated on the same words. Recall only: a detection belongs to no word, so there is no precision per group. Crops count scorable words, spotters all.

Groups without a word: not conditionable.

| group | condition | TrOCR correct | PARSeq correct | TESTR exact | TESTR detected | ABCNet v2 exact |
|---|---|---|---|---|---|---|
| hinted | text_only_kv | 82.6 (800/969) | 91.2 (884/969) | 75.9 (735/969) | 94.2 (913/969) | 73.9 (716/969) |
| hinted | matched_context_blank_image_kv | 82.6 (800/969) | 91.2 (884/969) | 74.6 (723/969) | 94.2 (913/969) | 73.8 (715/969) |
| hinted | correct_image_grounded_kv | 82.2 (797/969) | 91.3 (885/969) | 74.7 (724/969) | 94.3 (914/969) | 72.9 (706/969) |
| hinted | wrong_image_grounded_kv | 82.6 (800/969) | 91.2 (884/969) | 74.6 (723/969) | 94.0 (911/969) | 73.4 (711/969) |
| hinted | matched_context_blank_image_kv__word_span | 82.5 (799/969) | 91.2 (884/969) | 74.0 (717/969) | 93.4 (905/969) | 73.0 (707/969) |
| hinted | correct_image_grounded_kv__word_span | 82.1 (796/969) | 91.2 (884/969) | 75.1 (728/969) | 94.2 (913/969) | 72.9 (706/969) |
| hinted | wrong_image_grounded_kv__word_span | 82.8 (802/969) | 91.3 (885/969) | 74.4 (721/969) | 93.9 (910/969) | 73.0 (707/969) |
| hinted | no_text | 79.5 (770/969) | 89.9 (871/969) | 71.3 (691/969) | 89.3 (865/969) | 69.8 (676/969) |
| hinted | phase1_text_only_reference | 82.6 (800/969) | 91.2 (884/969) | 75.9 (735/969) | 94.2 (913/969) | 73.9 (716/969) |
| unhinted | text_only_kv | 22.4 (198/885) | 25.9 (229/885) | 15.1 (134/888) | 22.9 (203/888) | 15.2 (135/888) |
| unhinted | matched_context_blank_image_kv | 22.6 (200/885) | 26.3 (233/885) | 15.1 (134/888) | 22.4 (199/888) | 15.3 (136/888) |
| unhinted | correct_image_grounded_kv | 22.5 (199/885) | 26.2 (232/885) | 15.1 (134/888) | 23.0 (204/888) | 15.5 (138/888) |
| unhinted | wrong_image_grounded_kv | 22.6 (200/885) | 26.1 (231/885) | 15.1 (134/888) | 22.4 (199/888) | 15.4 (137/888) |
| unhinted | matched_context_blank_image_kv__word_span | 22.5 (199/885) | 26.1 (231/885) | 15.2 (135/888) | 22.7 (202/888) | 15.4 (137/888) |
| unhinted | correct_image_grounded_kv__word_span | 22.5 (199/885) | 26.2 (232/885) | 15.1 (134/888) | 22.6 (201/888) | 15.4 (137/888) |
| unhinted | wrong_image_grounded_kv__word_span | 22.4 (198/885) | 26.2 (232/885) | 14.9 (132/888) | 22.9 (203/888) | 15.4 (137/888) |
| unhinted | no_text | 21.2 (188/885) | 25.6 (227/885) | 13.7 (122/888) | 18.2 (162/888) | 14.0 (124/888) |
| unhinted | phase1_text_only_reference | 22.4 (198/885) | 25.9 (229/885) | 15.1 (134/888) | 22.9 (203/888) | 15.2 (135/888) |
| unhinted, in images with a hinted word | text_only_kv | 43.1 (90/209) | 44.5 (93/209) | 30.5 (64/210) | 46.2 (97/210) | 30.5 (64/210) |
| unhinted, in images with a hinted word | matched_context_blank_image_kv | 44.0 (92/209) | 45.5 (95/209) | 31.0 (65/210) | 44.3 (93/210) | 30.5 (64/210) |
| unhinted, in images with a hinted word | correct_image_grounded_kv | 43.5 (91/209) | 45.0 (94/209) | 31.0 (65/210) | 45.7 (96/210) | 31.0 (65/210) |
| unhinted, in images with a hinted word | wrong_image_grounded_kv | 43.5 (91/209) | 45.0 (94/209) | 30.5 (64/210) | 44.3 (93/210) | 31.0 (65/210) |
| unhinted, in images with a hinted word | matched_context_blank_image_kv__word_span | 43.5 (91/209) | 45.0 (94/209) | 31.4 (66/210) | 45.7 (96/210) | 31.0 (65/210) |
| unhinted, in images with a hinted word | correct_image_grounded_kv__word_span | 43.5 (91/209) | 45.0 (94/209) | 31.0 (65/210) | 45.2 (95/210) | 31.0 (65/210) |
| unhinted, in images with a hinted word | wrong_image_grounded_kv__word_span | 43.1 (90/209) | 45.5 (95/209) | 30.0 (63/210) | 45.7 (96/210) | 31.0 (65/210) |
| unhinted, in images with a hinted word | no_text | 38.3 (80/209) | 42.1 (88/209) | 25.2 (53/210) | 30.5 (64/210) | 24.8 (52/210) |
| unhinted, in images with a hinted word | phase1_text_only_reference | 43.1 (90/209) | 44.5 (93/209) | 30.5 (64/210) | 46.2 (97/210) | 30.5 (64/210) |
| hinted with the right string | text_only_kv | 90.3 (776/859) | 98.5 (846/859) | 83.0 (713/859) | 95.2 (818/859) | 80.7 (693/859) |
| hinted with the right string | matched_context_blank_image_kv | 90.3 (776/859) | 98.6 (847/859) | 81.7 (702/859) | 94.6 (813/859) | 80.4 (691/859) |
| hinted with the right string | correct_image_grounded_kv | 90.0 (773/859) | 98.6 (847/859) | 82.0 (704/859) | 94.9 (815/859) | 79.5 (683/859) |
| hinted with the right string | wrong_image_grounded_kv | 90.3 (776/859) | 98.6 (847/859) | 81.6 (701/859) | 94.5 (812/859) | 80.1 (688/859) |
| hinted with the right string | matched_context_blank_image_kv__word_span | 90.0 (773/859) | 98.5 (846/859) | 80.9 (695/859) | 94.1 (808/859) | 79.7 (685/859) |
| hinted with the right string | correct_image_grounded_kv__word_span | 89.9 (772/859) | 98.6 (847/859) | 82.3 (707/859) | 94.9 (815/859) | 79.6 (684/859) |
| hinted with the right string | wrong_image_grounded_kv__word_span | 90.3 (776/859) | 98.6 (847/859) | 81.4 (699/859) | 94.5 (812/859) | 79.4 (682/859) |
| hinted with the right string | no_text | 85.0 (730/859) | 95.0 (816/859) | 76.6 (658/859) | 92.7 (796/859) | 74.5 (640/859) |
| hinted with the right string | phase1_text_only_reference | 90.3 (776/859) | 98.5 (846/859) | 83.0 (713/859) | 95.2 (818/859) | 80.7 (693/859) |
| hinted with a wrong string | text_only_kv | 21.8 (24/110) | 34.5 (38/110) | 20.0 (22/110) | 86.4 (95/110) | 20.9 (23/110) |
| hinted with a wrong string | matched_context_blank_image_kv | 21.8 (24/110) | 33.6 (37/110) | 19.1 (21/110) | 90.9 (100/110) | 21.8 (24/110) |
| hinted with a wrong string | correct_image_grounded_kv | 21.8 (24/110) | 34.5 (38/110) | 18.2 (20/110) | 90.0 (99/110) | 20.9 (23/110) |
| hinted with a wrong string | wrong_image_grounded_kv | 21.8 (24/110) | 33.6 (37/110) | 20.0 (22/110) | 90.0 (99/110) | 20.9 (23/110) |
| hinted with a wrong string | matched_context_blank_image_kv__word_span | 23.6 (26/110) | 34.5 (38/110) | 20.0 (22/110) | 88.2 (97/110) | 20.0 (22/110) |
| hinted with a wrong string | correct_image_grounded_kv__word_span | 21.8 (24/110) | 33.6 (37/110) | 19.1 (21/110) | 89.1 (98/110) | 20.0 (22/110) |
| hinted with a wrong string | wrong_image_grounded_kv__word_span | 23.6 (26/110) | 34.5 (38/110) | 20.0 (22/110) | 89.1 (98/110) | 22.7 (25/110) |
| hinted with a wrong string | no_text | 36.4 (40/110) | 50.0 (55/110) | 30.0 (33/110) | 62.7 (69/110) | 32.7 (36/110) |
| hinted with a wrong string | phase1_text_only_reference | 21.8 (24/110) | 34.5 (38/110) | 20.0 (22/110) | 86.4 (95/110) | 20.9 (23/110) |

By word size, TrOCR correct:

| group | condition | below 16 px | 16 to below 24 px | 24 to below 32 px | 32 to below 48 px | 48 px and above |
|---|---|---|---|---|---|---|
| hinted | text_only_kv | - | 53.6 (15/28) | 77.9 (60/77) | 80.2 (329/410) | 87.2 (396/454) |
| hinted | matched_context_blank_image_kv | - | 53.6 (15/28) | 76.6 (59/77) | 80.7 (331/410) | 87.0 (395/454) |
| hinted | correct_image_grounded_kv | - | 53.6 (15/28) | 77.9 (60/77) | 79.8 (327/410) | 87.0 (395/454) |
| hinted | wrong_image_grounded_kv | - | 53.6 (15/28) | 76.6 (59/77) | 80.5 (330/410) | 87.2 (396/454) |
| hinted | matched_context_blank_image_kv__word_span | - | 53.6 (15/28) | 75.3 (58/77) | 80.5 (330/410) | 87.2 (396/454) |
| hinted | correct_image_grounded_kv__word_span | - | 53.6 (15/28) | 76.6 (59/77) | 80.0 (328/410) | 86.8 (394/454) |
| hinted | wrong_image_grounded_kv__word_span | - | 53.6 (15/28) | 76.6 (59/77) | 81.0 (332/410) | 87.2 (396/454) |
| hinted | no_text | - | 42.9 (12/28) | 68.8 (53/77) | 76.3 (313/410) | 86.3 (392/454) |
| hinted | phase1_text_only_reference | - | 53.6 (15/28) | 77.9 (60/77) | 80.2 (329/410) | 87.2 (396/454) |
| unhinted | text_only_kv | 1.5 (1/65) | 6.8 (21/309) | 24.8 (55/222) | 43.3 (84/194) | 38.9 (37/95) |
| unhinted | matched_context_blank_image_kv | 1.5 (1/65) | 7.1 (22/309) | 24.3 (54/222) | 44.3 (86/194) | 38.9 (37/95) |
| unhinted | correct_image_grounded_kv | 1.5 (1/65) | 7.1 (22/309) | 24.3 (54/222) | 43.8 (85/194) | 38.9 (37/95) |
| unhinted | wrong_image_grounded_kv | 1.5 (1/65) | 7.1 (22/309) | 24.3 (54/222) | 43.8 (85/194) | 40.0 (38/95) |
| unhinted | matched_context_blank_image_kv__word_span | 1.5 (1/65) | 6.8 (21/309) | 24.3 (54/222) | 44.3 (86/194) | 38.9 (37/95) |
| unhinted | correct_image_grounded_kv__word_span | 1.5 (1/65) | 7.1 (22/309) | 24.3 (54/222) | 43.8 (85/194) | 38.9 (37/95) |
| unhinted | wrong_image_grounded_kv__word_span | 1.5 (1/65) | 6.8 (21/309) | 24.3 (54/222) | 43.8 (85/194) | 38.9 (37/95) |
| unhinted | no_text | 1.5 (1/65) | 6.1 (19/309) | 22.1 (49/222) | 42.3 (82/194) | 38.9 (37/95) |
| unhinted | phase1_text_only_reference | 1.5 (1/65) | 6.8 (21/309) | 24.8 (55/222) | 43.3 (84/194) | 38.9 (37/95) |

Scorable words with a wrong hint string: what the crop reads as

| condition | TrOCR: ground truth | TrOCR: the hint string | PARSeq: ground truth | PARSeq: the hint string |
|---|---|---|---|---|
| text_only_kv | 21.8 (24/110) | 40.9 (45/110) | 34.5 (38/110) | 42.7 (47/110) |
| matched_context_blank_image_kv | 21.8 (24/110) | 43.6 (48/110) | 33.6 (37/110) | 46.4 (51/110) |
| correct_image_grounded_kv | 21.8 (24/110) | 42.7 (47/110) | 34.5 (38/110) | 45.5 (50/110) |
| wrong_image_grounded_kv | 21.8 (24/110) | 40.9 (45/110) | 33.6 (37/110) | 45.5 (50/110) |
| matched_context_blank_image_kv__word_span | 23.6 (26/110) | 38.2 (42/110) | 34.5 (38/110) | 43.6 (48/110) |
| correct_image_grounded_kv__word_span | 21.8 (24/110) | 42.7 (47/110) | 33.6 (37/110) | 43.6 (48/110) |
| wrong_image_grounded_kv__word_span | 23.6 (26/110) | 40.9 (45/110) | 34.5 (38/110) | 43.6 (48/110) |
| no_text | 36.4 (40/110) | 7.3 (8/110) | 50.0 (55/110) | 3.6 (4/110) |
| phase1_text_only_reference | 21.8 (24/110) | 40.9 (45/110) | 34.5 (38/110) | 42.7 (47/110) |

## Background

Outside the union of all ground-truth polygons. Invariance: against the no-text restoration. Fidelity: against the clean image. PSNR in dB; the image mean is capped at 100 per image. LPIPS (isolated) counts only changes outside the text.

| condition | invariance: PSNR image mean | invariance: PSNR pooled | invariance: LPIPS isolated | invariance: LPIPS | fidelity: PSNR image mean | fidelity: PSNR pooled | fidelity: LPIPS isolated | fidelity: LPIPS |
|---|---|---|---|---|---|---|---|---|
| text_only_kv | 63.79 | 46.70 | 0.0037 | 0.0056 | 26.14 | 24.72 | 0.2677 | 0.2789 |
| matched_context_blank_image_kv | 65.31 | 49.32 | 0.0024 | 0.0040 | 26.16 | 24.73 | 0.2665 | 0.2778 |
| correct_image_grounded_kv | 66.06 | 50.35 | 0.0019 | 0.0034 | 26.16 | 24.73 | 0.2664 | 0.2777 |
| wrong_image_grounded_kv | 65.41 | 49.48 | 0.0023 | 0.0039 | 26.16 | 24.73 | 0.2663 | 0.2776 |
| matched_context_blank_image_kv__word_span | 66.33 | 50.84 | 0.0016 | 0.0031 | 26.16 | 24.73 | 0.2665 | 0.2778 |
| correct_image_grounded_kv__word_span | 66.29 | 50.73 | 0.0017 | 0.0032 | 26.16 | 24.73 | 0.2663 | 0.2776 |
| wrong_image_grounded_kv__word_span | 66.22 | 50.65 | 0.0017 | 0.0032 | 26.16 | 24.73 | 0.2665 | 0.2778 |
| no_text | - | - | - | - | 26.16 | 24.73 | 0.2677 | 0.2796 |
| phase1_text_only_reference | 63.79 | 46.70 | 0.0037 | 0.0056 | 26.14 | 24.72 | 0.2677 | 0.2789 |

## Differences between conditions

First minus second, 95 % percentile interval of a paired bootstrap over images; `*`: the interval excludes 0. Percentage points, except PSNR (dB) and LPIPS. All other groups, sizes and metrics: differences.csv.

### correct_image_grounded_kv minus text_only_kv

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 71.1 | 70.5 | 0.6 [-0.1, 1.4] |
| whole condition | testr_e2e_none_F1 | 54.6 | 54.9 | -0.3 [-1.1, 0.5] |
| whole condition | abcnetv2_e2e_none_F1 | 54.2 | 54.0 | 0.2 [-0.5, 0.8] |
| outside the text, against no_text | psnr_out_image_mean | 66.06 | 63.79 | 2.27 [2.09, 2.45] * |
| outside the text, against no_text | psnr_out_pooled | 50.35 | 46.70 | 3.64 [3.11, 4.25] * |
| outside the text, against no_text | lpips_out_isolated | 0.0019 | 0.0037 | -0.0019 [-0.0023, -0.0015] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.14 | 0.01 [0.01, 0.02] * |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.72 | 0.01 [0.00, 0.01] * |
| outside the text, against clean | lpips_out_isolated | 0.2664 | 0.2677 | -0.0013 [-0.0019, -0.0008] * |
| all words | testr_exact | 46.2 | 46.8 | -0.6 [-1.2, 0.0] |
| all words | testr_detected | 60.2 | 60.1 | 0.1 [-0.4, 0.6] |
| all words | abcnetv2_exact | 45.4 | 45.8 | -0.4 [-0.9, 0.2] |
| all words | parseq_correct | 60.2 | 60.0 | 0.2 [-0.1, 0.5] |
| all words | trocr_correct | 53.7 | 53.8 | -0.1 [-0.5, 0.3] |
| hinted (hints of text_only_kv) | testr_exact | 74.7 | 75.9 | -1.1 [-2.2, -0.1] * |
| hinted (hints of text_only_kv) | testr_detected | 94.3 | 94.2 | 0.1 [-0.6, 0.8] |
| hinted (hints of text_only_kv) | parseq_correct | 91.3 | 91.2 | 0.1 [0.0, 0.3] |
| hinted (hints of text_only_kv) | trocr_correct | 82.2 | 82.6 | -0.3 [-1.0, 0.3] |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 15.1 | 0.0 [-0.7, 0.7] |
| unhinted (hints of text_only_kv) | testr_detected | 23.0 | 22.9 | 0.1 [-0.6, 0.9] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.2 | 25.9 | 0.3 [-0.2, 0.9] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.4 | 0.1 [-0.2, 0.5] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 30.5 | 0.5 [-2.1, 3.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.7 | 46.2 | -0.5 [-3.4, 2.3] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 44.5 | 0.5 [-1.6, 2.7] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 43.1 | 0.5 [-1.0, 2.2] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 82.0 | 83.0 | -1.0 [-2.2, 0.0] |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.9 | 95.2 | -0.3 [-1.1, 0.4] |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.5 | 0.1 [0.0, 0.4] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 90.0 | 90.3 | -0.3 [-1.1, 0.4] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 18.2 | 20.0 | -1.8 [-4.8, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 90.0 | 86.4 | 3.6 [0.9, 7.1] * |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 34.5 | 34.5 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 21.8 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 45.5 | 42.7 | 2.7 [-2.3, 7.8] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 42.7 | 40.9 | 1.8 [-3.8, 7.3] |

### correct_image_grounded_kv minus matched_context_blank_image_kv

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 71.1 | 70.6 | 0.5 [-0.1, 1.2] |
| whole condition | testr_e2e_none_F1 | 54.6 | 54.4 | 0.2 [-0.5, 0.9] |
| whole condition | abcnetv2_e2e_none_F1 | 54.2 | 54.6 | -0.4 [-0.9, 0.1] |
| outside the text, against no_text | psnr_out_image_mean | 66.06 | 65.31 | 0.76 [0.67, 0.84] * |
| outside the text, against no_text | psnr_out_pooled | 50.35 | 49.32 | 1.03 [0.86, 1.22] * |
| outside the text, against no_text | lpips_out_isolated | 0.0019 | 0.0024 | -0.0005 [-0.0007, -0.0004] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.16 | 0.00 [-0.00, 0.00] |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.73 | -0.00 [-0.00, -0.00] * |
| outside the text, against clean | lpips_out_isolated | 0.2664 | 0.2665 | -0.0001 [-0.0004, 0.0002] |
| all words | testr_exact | 46.2 | 46.1 | 0.1 [-0.5, 0.6] |
| all words | testr_detected | 60.2 | 59.9 | 0.3 [-0.2, 0.9] |
| all words | abcnetv2_exact | 45.4 | 45.8 | -0.4 [-0.9, 0.1] |
| all words | parseq_correct | 60.2 | 60.2 | 0.0 [-0.2, 0.2] |
| all words | trocr_correct | 53.7 | 53.9 | -0.2 [-0.6, 0.1] |
| hinted (hints of text_only_kv) | testr_exact | 74.7 | 74.6 | 0.1 [-0.8, 1.0] |
| hinted (hints of text_only_kv) | testr_detected | 94.3 | 94.2 | 0.1 [-0.6, 0.8] |
| hinted (hints of text_only_kv) | parseq_correct | 91.3 | 91.2 | 0.1 [0.0, 0.3] |
| hinted (hints of text_only_kv) | trocr_correct | 82.2 | 82.6 | -0.3 [-1.0, 0.3] |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 15.1 | 0.0 [-0.6, 0.6] |
| unhinted (hints of text_only_kv) | testr_detected | 23.0 | 22.4 | 0.6 [-0.3, 1.6] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.2 | 26.3 | -0.1 [-0.4, 0.0] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.6 | -0.1 [-0.4, 0.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 31.0 | 0.0 [-2.4, 2.2] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.7 | 44.3 | 1.4 [-2.1, 5.2] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 45.5 | -0.5 [-1.6, 0.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 44.0 | -0.5 [-1.6, 0.0] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 82.0 | 81.7 | 0.2 [-0.7, 1.2] |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.9 | 94.6 | 0.2 [-0.4, 0.9] |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.6 | 0.0 [0.0, 0.0] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 90.0 | 90.3 | -0.3 [-1.1, 0.3] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 18.2 | 19.1 | -0.9 [-4.3, 2.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 90.0 | 90.9 | -0.9 [-4.3, 2.1] |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 34.5 | 33.6 | 0.9 [0.0, 3.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 21.8 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 45.5 | 46.4 | -0.9 [-4.2, 2.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 42.7 | 43.6 | -0.9 [-4.9, 3.1] |

### correct_image_grounded_kv minus wrong_image_grounded_kv

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 71.1 | 70.5 | 0.6 [-0.0, 1.1] |
| whole condition | testr_e2e_none_F1 | 54.6 | 54.5 | 0.1 [-0.6, 0.8] |
| whole condition | abcnetv2_e2e_none_F1 | 54.2 | 54.4 | -0.2 [-0.7, 0.2] |
| outside the text, against no_text | psnr_out_image_mean | 66.06 | 65.41 | 0.66 [0.57, 0.74] * |
| outside the text, against no_text | psnr_out_pooled | 50.35 | 49.48 | 0.87 [0.69, 1.06] * |
| outside the text, against no_text | lpips_out_isolated | 0.0019 | 0.0023 | -0.0005 [-0.0006, -0.0003] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.16 | -0.00 [-0.00, 0.00] |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.73 | -0.00 [-0.00, -0.00] * |
| outside the text, against clean | lpips_out_isolated | 0.2664 | 0.2663 | 0.0000 [-0.0003, 0.0003] |
| all words | testr_exact | 46.2 | 46.1 | 0.1 [-0.5, 0.7] |
| all words | testr_detected | 60.2 | 59.8 | 0.4 [-0.1, 0.9] |
| all words | abcnetv2_exact | 45.4 | 45.7 | -0.2 [-0.6, 0.2] |
| all words | parseq_correct | 60.2 | 60.1 | 0.1 [0.0, 0.3] |
| all words | trocr_correct | 53.7 | 53.9 | -0.2 [-0.6, 0.1] |
| hinted (hints of text_only_kv) | testr_exact | 74.7 | 74.6 | 0.1 [-0.9, 1.1] |
| hinted (hints of text_only_kv) | testr_detected | 94.3 | 94.0 | 0.3 [-0.3, 1.0] |
| hinted (hints of text_only_kv) | parseq_correct | 91.3 | 91.2 | 0.1 [0.0, 0.3] |
| hinted (hints of text_only_kv) | trocr_correct | 82.2 | 82.6 | -0.3 [-0.9, 0.3] |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 15.1 | 0.0 [-0.6, 0.6] |
| unhinted (hints of text_only_kv) | testr_detected | 23.0 | 22.4 | 0.6 [-0.1, 1.3] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.2 | 26.1 | 0.1 [0.0, 0.4] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.6 | -0.1 [-0.4, 0.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 30.5 | 0.5 [-1.7, 2.6] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.7 | 44.3 | 1.4 [-1.4, 4.2] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 45.0 | 0.0 [0.0, 0.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 43.5 | 0.0 [0.0, 0.0] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 82.0 | 81.6 | 0.3 [-0.7, 1.5] |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.9 | 94.5 | 0.3 [-0.4, 1.1] |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.6 | 0.0 [0.0, 0.0] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 90.0 | 90.3 | -0.3 [-1.1, 0.3] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 18.2 | 20.0 | -1.8 [-4.8, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 90.0 | 90.0 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 34.5 | 33.6 | 0.9 [0.0, 3.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 21.8 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 45.5 | 45.5 | 0.0 [-4.6, 4.1] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 42.7 | 40.9 | 1.8 [-1.6, 5.5] |

### matched_context_blank_image_kv minus text_only_kv

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 70.6 | 70.5 | 0.1 [-0.7, 0.8] |
| whole condition | testr_e2e_none_F1 | 54.4 | 54.9 | -0.5 [-1.2, 0.2] |
| whole condition | abcnetv2_e2e_none_F1 | 54.6 | 54.0 | 0.6 [-0.0, 1.2] |
| outside the text, against no_text | psnr_out_image_mean | 65.31 | 63.79 | 1.51 [1.37, 1.66] * |
| outside the text, against no_text | psnr_out_pooled | 49.32 | 46.70 | 2.61 [2.14, 3.15] * |
| outside the text, against no_text | lpips_out_isolated | 0.0024 | 0.0037 | -0.0013 [-0.0017, -0.0010] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.14 | 0.01 [0.01, 0.02] * |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.72 | 0.01 [0.01, 0.01] * |
| outside the text, against clean | lpips_out_isolated | 0.2665 | 0.2677 | -0.0012 [-0.0016, -0.0007] * |
| all words | testr_exact | 46.1 | 46.8 | -0.6 [-1.2, -0.2] * |
| all words | testr_detected | 59.9 | 60.1 | -0.2 [-0.8, 0.3] |
| all words | abcnetv2_exact | 45.8 | 45.8 | 0.0 [-0.4, 0.4] |
| all words | parseq_correct | 60.2 | 60.0 | 0.2 [-0.1, 0.5] |
| all words | trocr_correct | 53.9 | 53.8 | 0.1 [-0.4, 0.6] |
| hinted (hints of text_only_kv) | testr_exact | 74.6 | 75.9 | -1.2 [-2.2, -0.3] * |
| hinted (hints of text_only_kv) | testr_detected | 94.2 | 94.2 | 0.0 [-0.7, 0.7] |
| hinted (hints of text_only_kv) | parseq_correct | 91.2 | 91.2 | 0.0 [-0.3, 0.3] |
| hinted (hints of text_only_kv) | trocr_correct | 82.6 | 82.6 | 0.0 [-0.8, 0.7] |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 15.1 | 0.0 [-0.3, 0.3] |
| unhinted (hints of text_only_kv) | testr_detected | 22.4 | 22.9 | -0.5 [-1.3, 0.2] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.3 | 25.9 | 0.5 [0.0, 1.0] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.6 | 22.4 | 0.2 [-0.2, 0.7] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 30.5 | 0.5 [0.0, 1.6] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 44.3 | 46.2 | -1.9 [-5.1, 0.9] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.5 | 44.5 | 1.0 [-0.9, 3.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 44.0 | 43.1 | 1.0 [-0.8, 3.0] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 81.7 | 83.0 | -1.3 [-2.3, -0.3] * |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.6 | 95.2 | -0.6 [-1.4, 0.1] |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.5 | 0.1 [0.0, 0.4] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 90.3 | 90.3 | 0.0 [-0.9, 0.8] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 19.1 | 20.0 | -0.9 [-4.2, 2.1] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 90.9 | 86.4 | 4.5 [1.0, 8.4] * |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 33.6 | 34.5 | -0.9 [-3.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 21.8 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 46.4 | 42.7 | 3.6 [-1.0, 8.4] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 43.6 | 40.9 | 2.7 [-3.1, 8.4] |

### correct_image_grounded_kv__word_span minus text_only_kv

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 71.0 | 70.5 | 0.6 [-0.2, 1.3] |
| whole condition | testr_e2e_none_F1 | 55.0 | 54.9 | 0.1 [-0.7, 0.9] |
| whole condition | abcnetv2_e2e_none_F1 | 54.2 | 54.0 | 0.2 [-0.5, 0.8] |
| outside the text, against no_text | psnr_out_image_mean | 66.29 | 63.79 | 2.50 [2.31, 2.69] * |
| outside the text, against no_text | psnr_out_pooled | 50.73 | 46.70 | 4.02 [3.46, 4.64] * |
| outside the text, against no_text | lpips_out_isolated | 0.0017 | 0.0037 | -0.0020 [-0.0024, -0.0017] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.14 | 0.02 [0.01, 0.02] * |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.72 | 0.01 [0.00, 0.01] * |
| outside the text, against clean | lpips_out_isolated | 0.2663 | 0.2677 | -0.0014 [-0.0020, -0.0009] * |
| all words | testr_exact | 46.4 | 46.8 | -0.4 [-1.0, 0.2] |
| all words | testr_detected | 60.0 | 60.1 | -0.1 [-0.7, 0.4] |
| all words | abcnetv2_exact | 45.4 | 45.8 | -0.4 [-0.9, 0.0] |
| all words | parseq_correct | 60.2 | 60.0 | 0.2 [-0.2, 0.5] |
| all words | trocr_correct | 53.7 | 53.8 | -0.2 [-0.6, 0.2] |
| hinted (hints of text_only_kv) | testr_exact | 75.1 | 75.9 | -0.7 [-1.7, 0.2] |
| hinted (hints of text_only_kv) | testr_detected | 94.2 | 94.2 | 0.0 [-0.7, 0.8] |
| hinted (hints of text_only_kv) | parseq_correct | 91.2 | 91.2 | 0.0 [-0.4, 0.4] |
| hinted (hints of text_only_kv) | trocr_correct | 82.1 | 82.6 | -0.4 [-1.1, 0.3] |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 15.1 | 0.0 [-0.6, 0.6] |
| unhinted (hints of text_only_kv) | testr_detected | 22.6 | 22.9 | -0.2 [-1.0, 0.5] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.2 | 25.9 | 0.3 [-0.2, 0.9] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.4 | 0.1 [-0.2, 0.5] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 30.5 | 0.5 [-2.1, 3.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.2 | 46.2 | -1.0 [-4.0, 1.9] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 44.5 | 0.5 [-1.6, 2.7] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 43.1 | 0.5 [-1.0, 2.2] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 82.3 | 83.0 | -0.7 [-1.8, 0.3] |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.9 | 95.2 | -0.3 [-1.1, 0.4] |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.5 | 0.1 [0.0, 0.4] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 89.9 | 90.3 | -0.5 [-1.3, 0.3] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 19.1 | 20.0 | -0.9 [-3.1, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 89.1 | 86.4 | 2.7 [-1.0, 6.5] |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 33.6 | 34.5 | -0.9 [-4.3, 2.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 21.8 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 43.6 | 42.7 | 0.9 [-3.7, 5.6] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 42.7 | 40.9 | 1.8 [-4.6, 7.7] |

### correct_image_grounded_kv__word_span minus matched_context_blank_image_kv__word_span

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 71.0 | 70.6 | 0.5 [-0.1, 1.1] |
| whole condition | testr_e2e_none_F1 | 55.0 | 54.3 | 0.7 [0.0, 1.3] * |
| whole condition | abcnetv2_e2e_none_F1 | 54.2 | 54.3 | -0.0 [-0.5, 0.4] |
| outside the text, against no_text | psnr_out_image_mean | 66.29 | 66.33 | -0.04 [-0.12, 0.04] |
| outside the text, against no_text | psnr_out_pooled | 50.73 | 50.84 | -0.11 [-0.33, 0.12] |
| outside the text, against no_text | lpips_out_isolated | 0.0017 | 0.0016 | 0.0001 [0.0000, 0.0002] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.16 | -0.00 [-0.00, 0.00] |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.73 | -0.00 [-0.00, -0.00] * |
| outside the text, against clean | lpips_out_isolated | 0.2663 | 0.2665 | -0.0003 [-0.0005, 0.0000] |
| all words | testr_exact | 46.4 | 45.9 | 0.5 [0.0, 1.1] |
| all words | testr_detected | 60.0 | 59.6 | 0.4 [-0.1, 0.9] |
| all words | abcnetv2_exact | 45.4 | 45.4 | -0.1 [-0.4, 0.3] |
| all words | parseq_correct | 60.2 | 60.1 | 0.1 [-0.2, 0.3] |
| all words | trocr_correct | 53.7 | 53.8 | -0.2 [-0.6, 0.2] |
| hinted (hints of text_only_kv) | testr_exact | 75.1 | 74.0 | 1.1 [0.2, 2.1] * |
| hinted (hints of text_only_kv) | testr_detected | 94.2 | 93.4 | 0.8 [0.2, 1.5] * |
| hinted (hints of text_only_kv) | parseq_correct | 91.2 | 91.2 | 0.0 [-0.3, 0.3] |
| hinted (hints of text_only_kv) | trocr_correct | 82.1 | 82.5 | -0.3 [-0.9, 0.3] |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 15.2 | -0.1 [-0.6, 0.4] |
| unhinted (hints of text_only_kv) | testr_detected | 22.6 | 22.7 | -0.1 [-0.8, 0.7] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.2 | 26.1 | 0.1 [-0.2, 0.5] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.5 | 0.0 [-0.5, 0.5] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 31.4 | -0.5 [-2.1, 1.1] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.2 | 45.7 | -0.5 [-3.2, 2.6] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 45.0 | 0.0 [-1.4, 1.4] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 43.5 | 0.0 [-2.0, 1.9] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 82.3 | 80.9 | 1.4 [0.4, 2.4] * |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.9 | 94.1 | 0.8 [0.1, 1.6] * |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.5 | 0.1 [0.0, 0.4] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 89.9 | 90.0 | -0.1 [-0.7, 0.5] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 19.1 | 20.0 | -0.9 [-3.1, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 89.1 | 88.2 | 0.9 [0.0, 3.1] |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 33.6 | 34.5 | -0.9 [-3.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 23.6 | -1.8 [-4.8, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 43.6 | 43.6 | 0.0 [-2.7, 2.5] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 42.7 | 38.2 | 4.5 [0.0, 9.3] |

### correct_image_grounded_kv__word_span minus wrong_image_grounded_kv__word_span

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 71.0 | 70.9 | 0.1 [-0.4, 0.6] |
| whole condition | testr_e2e_none_F1 | 55.0 | 54.4 | 0.6 [-0.0, 1.3] |
| whole condition | abcnetv2_e2e_none_F1 | 54.2 | 54.2 | 0.0 [-0.4, 0.5] |
| outside the text, against no_text | psnr_out_image_mean | 66.29 | 66.22 | 0.08 [-0.01, 0.16] |
| outside the text, against no_text | psnr_out_pooled | 50.73 | 50.65 | 0.08 [-0.12, 0.28] |
| outside the text, against no_text | lpips_out_isolated | 0.0017 | 0.0017 | 0.0000 [-0.0001, 0.0001] |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.16 | -0.00 [-0.00, 0.00] |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.73 | -0.00 [-0.00, -0.00] * |
| outside the text, against clean | lpips_out_isolated | 0.2663 | 0.2665 | -0.0002 [-0.0005, 0.0000] |
| all words | testr_exact | 46.4 | 45.9 | 0.5 [-0.1, 1.0] |
| all words | testr_detected | 60.0 | 59.9 | 0.1 [-0.4, 0.5] |
| all words | abcnetv2_exact | 45.4 | 45.4 | -0.1 [-0.5, 0.4] |
| all words | parseq_correct | 60.2 | 60.2 | -0.1 [-0.3, 0.2] |
| all words | trocr_correct | 53.7 | 53.9 | -0.3 [-0.7, 0.1] |
| hinted (hints of text_only_kv) | testr_exact | 75.1 | 74.4 | 0.7 [-0.1, 1.6] |
| hinted (hints of text_only_kv) | testr_detected | 94.2 | 93.9 | 0.3 [-0.2, 0.9] |
| hinted (hints of text_only_kv) | parseq_correct | 91.2 | 91.3 | -0.1 [-0.3, 0.0] |
| hinted (hints of text_only_kv) | trocr_correct | 82.1 | 82.8 | -0.6 [-1.2, -0.1] * |
| unhinted (hints of text_only_kv) | testr_exact | 15.1 | 14.9 | 0.2 [-0.4, 0.9] |
| unhinted (hints of text_only_kv) | testr_detected | 22.6 | 22.9 | -0.2 [-0.9, 0.5] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.2 | 26.2 | 0.0 [-0.5, 0.5] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.4 | 0.1 [-0.4, 0.6] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.0 | 30.0 | 1.0 [-1.3, 3.3] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.2 | 45.7 | -0.5 [-3.5, 2.3] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 45.5 | -0.5 [-2.2, 1.1] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 43.1 | 0.5 [-1.6, 2.7] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 82.3 | 81.4 | 0.9 [0.0, 1.9] |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.9 | 94.5 | 0.3 [-0.2, 1.0] |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.6 | 98.6 | 0.0 [0.0, 0.0] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 89.9 | 90.3 | -0.5 [-1.1, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 19.1 | 20.0 | -0.9 [-3.1, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 89.1 | 89.1 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 33.6 | 34.5 | -0.9 [-3.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 21.8 | 23.6 | -1.8 [-4.8, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 43.6 | 43.6 | 0.0 [-2.7, 2.5] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 42.7 | 40.9 | 1.8 [-1.8, 5.5] |

### matched_context_blank_image_kv__word_span minus text_only_kv

| words | metric | first | second | difference |
|---|---|---|---|---|
| whole condition | testr_det_F1 | 70.6 | 70.5 | 0.1 [-0.7, 1.0] |
| whole condition | testr_e2e_none_F1 | 54.3 | 54.9 | -0.6 [-1.4, 0.2] |
| whole condition | abcnetv2_e2e_none_F1 | 54.3 | 54.0 | 0.2 [-0.4, 0.9] |
| outside the text, against no_text | psnr_out_image_mean | 66.33 | 63.79 | 2.54 [2.35, 2.73] * |
| outside the text, against no_text | psnr_out_pooled | 50.84 | 46.70 | 4.14 [3.56, 4.78] * |
| outside the text, against no_text | lpips_out_isolated | 0.0016 | 0.0037 | -0.0021 [-0.0026, -0.0018] * |
| outside the text, against clean | psnr_out_image_mean | 26.16 | 26.14 | 0.02 [0.01, 0.02] * |
| outside the text, against clean | psnr_out_pooled | 24.73 | 24.72 | 0.01 [0.01, 0.01] * |
| outside the text, against clean | lpips_out_isolated | 0.2665 | 0.2677 | -0.0011 [-0.0017, -0.0006] * |
| all words | testr_exact | 45.9 | 46.8 | -0.9 [-1.5, -0.3] * |
| all words | testr_detected | 59.6 | 60.1 | -0.5 [-1.2, 0.2] |
| all words | abcnetv2_exact | 45.4 | 45.8 | -0.4 [-0.8, 0.1] |
| all words | parseq_correct | 60.1 | 60.0 | 0.1 [-0.2, 0.4] |
| all words | trocr_correct | 53.8 | 53.8 | 0.0 [-0.5, 0.5] |
| hinted (hints of text_only_kv) | testr_exact | 74.0 | 75.9 | -1.9 [-2.9, -0.9] * |
| hinted (hints of text_only_kv) | testr_detected | 93.4 | 94.2 | -0.8 [-1.8, 0.1] |
| hinted (hints of text_only_kv) | parseq_correct | 91.2 | 91.2 | 0.0 [-0.4, 0.4] |
| hinted (hints of text_only_kv) | trocr_correct | 82.5 | 82.6 | -0.1 [-0.8, 0.6] |
| unhinted (hints of text_only_kv) | testr_exact | 15.2 | 15.1 | 0.1 [-0.6, 0.8] |
| unhinted (hints of text_only_kv) | testr_detected | 22.7 | 22.9 | -0.1 [-1.2, 0.9] |
| unhinted (hints of text_only_kv) | parseq_correct | 26.1 | 25.9 | 0.2 [-0.3, 0.8] |
| unhinted (hints of text_only_kv) | trocr_correct | 22.5 | 22.4 | 0.1 [-0.5, 0.7] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_exact | 31.4 | 30.5 | 1.0 [-1.8, 3.6] |
| unhinted, in images with a hinted word (hints of text_only_kv) | testr_detected | 45.7 | 46.2 | -0.5 [-4.4, 3.0] |
| unhinted, in images with a hinted word (hints of text_only_kv) | parseq_correct | 45.0 | 44.5 | 0.5 [-1.6, 2.7] |
| unhinted, in images with a hinted word (hints of text_only_kv) | trocr_correct | 43.5 | 43.1 | 0.5 [-2.0, 3.0] |
| hinted with the right string (hints of text_only_kv) | testr_exact | 80.9 | 83.0 | -2.1 [-3.3, -1.0] * |
| hinted with the right string (hints of text_only_kv) | testr_detected | 94.1 | 95.2 | -1.2 [-2.2, -0.2] * |
| hinted with the right string (hints of text_only_kv) | parseq_correct | 98.5 | 98.5 | 0.0 [-0.3, 0.3] |
| hinted with the right string (hints of text_only_kv) | trocr_correct | 90.0 | 90.3 | -0.3 [-1.1, 0.4] |
| hinted with a wrong string (hints of text_only_kv) | testr_exact | 20.0 | 20.0 | 0.0 [0.0, 0.0] |
| hinted with a wrong string (hints of text_only_kv) | testr_detected | 88.2 | 86.4 | 1.8 [-1.8, 5.2] |
| hinted with a wrong string (hints of text_only_kv) | parseq_correct | 34.5 | 34.5 | 0.0 [-2.7, 2.6] |
| hinted with a wrong string (hints of text_only_kv) | trocr_correct | 23.6 | 21.8 | 1.8 [0.0, 4.8] |
| hinted with a wrong string (hints of text_only_kv) | parseq_reads_hint | 43.6 | 42.7 | 0.9 [-3.6, 5.6] |
| hinted with a wrong string (hints of text_only_kv) | trocr_reads_hint | 38.2 | 40.9 | -2.7 [-7.7, 1.8] |
