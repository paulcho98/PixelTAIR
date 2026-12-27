# Released OSEDiff weights under three prompt policies

500 development images. No fine-tuning. Words: the 1014 development words that `OCRLoss.usable` accepts and whose normalized form is not empty. 95 % intervals over images (10000 resamples). This describes the starting behaviour; it selects nothing.

| measure | tags from the input | empty prompt | fixed sentence | low-quality input | clean image |
|---|---|---|---|---|---|
| word accuracy, PARSeq (%) | 14.99 [12.44, 17.79] | 14.89 [12.34, 17.68] | 15.29 [12.68, 18.12] | 19.23 [16.22, 22.53] | 95.07 [93.58, 96.40] |
| character error rate, PARSeq (%) | 83.20 [79.48, 86.78] | 81.60 [78.02, 85.08] | 82.04 [78.51, 85.34] | 74.37 [70.71, 77.79] | 1.34 [0.91, 1.84] |
| word accuracy, TrOCR (%) | 14.60 [12.02, 17.39] | 14.69 [12.08, 17.55] | 14.00 [11.51, 16.70] | 15.78 [13.06, 18.74] | 84.62 [82.03, 87.03] |
| character error rate, TrOCR (%) | 78.59 [75.50, 81.41] | 77.14 [74.09, 80.01] | 76.91 [73.91, 79.77] | 74.07 [70.97, 76.84] | 22.43 [5.03, 58.03] |
| PSNR (dB) | 20.36 [20.12, 20.61] | 20.43 [20.19, 20.68] | 20.45 [20.21, 20.70] | 20.40 [20.17, 20.64] |  |
| LPIPS | 0.308 [0.298, 0.319] | 0.312 [0.301, 0.324] | 0.317 [0.306, 0.328] | 0.801 [0.789, 0.813] |  |

Readings of TrOCR that never ended, counted as wrong: tags from the input 3, empty prompt 0, fixed sentence 1, low-quality input 1, clean image 0.

Paired differences:

| measure | tags from the input minus empty prompt | tags from the input minus fixed sentence | empty prompt minus fixed sentence |
|---|---|---|---|
| word accuracy, PARSeq (%) | 0.10 [-0.70, 0.90] | -0.30 [-1.21, 0.59] | -0.39 [-1.14, 0.30] |
| character error rate, PARSeq (%) | 1.60 [-0.59, 3.79] | 1.15 [-0.95, 3.39] | -0.45 [-2.38, 1.59] |
| word accuracy, TrOCR (%) | -0.10 [-0.87, 0.65] | 0.59 [-0.20, 1.41] | 0.69 [0.10, 1.37] |
| character error rate, TrOCR (%) | 1.45 [0.28, 2.62] | 1.67 [0.39, 2.97] | 0.22 [-1.06, 1.52] |
| PSNR (dB) | -0.07 [-0.09, -0.05] | -0.09 [-0.11, -0.07] | -0.02 [-0.04, -0.01] |
| LPIPS | -0.004 [-0.007, -0.001] | -0.008 [-0.012, -0.005] | -0.004 [-0.006, -0.002] |

Cost per image (median seconds; tagging is part of the total):

| policy | tagging | restoration | total | tagger, persistent (GiB) | tagger, temporary (GiB) | peak while tagging (GiB) | peak overall (GiB) |
|---|---|---|---|---|---|---|---|
| tags from the input | 0.018 | 0.107 | 0.165 | 0.93 | 0.07 | 3.44 | 3.97 |
| empty prompt | 0.000 | 0.105 | 0.134 | 0.00 | 0.00 | 2.44 | 3.04 |
| fixed sentence | 0.000 | 0.103 | 0.140 | 0.00 | 0.00 | 2.44 | 3.04 |

Tags: 5.2 per image (median 5.0), 10 images without any. Most frequent: building (238), sign (119), street sign (89), sky (74), pole (57), red (51), water (46), white (46), park (45), attach (44), blue (43), boat (40), clock (39), car (39), office building (35).

A tag equals an annotated word (normalized rule) in 3 images; 3 of 1048 annotated words.
