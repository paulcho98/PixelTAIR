# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953, accepted because of --weights-sha256**

Dataset: satext, level 1, 1000 images

Weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 10248e33646148d4b3339c421046c7c5

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.7384 | 0.8828 | -0.1444 | -0.1698 | -0.1191 | True | 950 | 1976 | 981 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.6614 | 0.3926 | 0.2688 | 0.2445 | 0.2926 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.6978 | 0.5435 | 0.1543 | 0.1320 | 0.1768 | True | 1000 | 4182 | 3187 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.5709 | 0.5617 | 0.0092 | -0.0285 | 0.0467 | False | 950 | 1976 | 981 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.5113 | 0.2498 | 0.2616 | 0.2379 | 0.2864 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.5395 | 0.3458 | 0.1937 | 0.1683 | 0.2197 | True | 1000 | 4182 | 3187 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.6533 | 0.7166 | -0.0633 | -0.0976 | -0.0284 | True | 950 | 1976 | 981 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.5852 | 0.3187 | 0.2665 | 0.2418 | 0.2916 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.6174 | 0.4412 | 0.1762 | 0.1517 | 0.2017 | True | 1000 | 4182 | 3187 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7443 | 0.8765 | -0.1322 | -0.1619 | -0.1040 | True | 936 | 1975 | 980 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6664 | 0.3894 | 0.2770 | 0.2526 | 0.3020 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7032 | 0.5392 | 0.1639 | 0.1401 | 0.1878 | True | 1000 | 4181 | 3186 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.5676 | 0.5582 | 0.0094 | -0.0287 | 0.0472 | False | 936 | 1975 | 980 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.5082 | 0.2480 | 0.2602 | 0.2361 | 0.2845 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.5362 | 0.3434 | 0.1929 | 0.1675 | 0.2184 | True | 1000 | 4181 | 3186 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.6501 | 0.7092 | -0.0591 | -0.0948 | -0.0228 | True | 936 | 1975 | 980 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.5820 | 0.3150 | 0.2670 | 0.2425 | 0.2920 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.6142 | 0.4363 | 0.1779 | 0.1524 | 0.2037 | True | 1000 | 4181 | 3186 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.6185 | 0.3455 | 0.2730 | 0.2479 | 0.2986 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.3004 | 0.5575 | -0.2571 | -0.2807 | -0.2349 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 0.9778 | 0.9556 | 0.0222 | -0.1154 | 0.2143 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0917 | 0.0000 | 0.0917 | 0.0342 | 0.1652 | True | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.8703 | 1.0222 | -0.1519 | -0.3090 | -0.0361 | True | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.1875 | 0.0149 | 0.1726 | 0.1229 | 0.2257 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.6933 | 0.9794 | -0.2861 | -0.3623 | -0.2179 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.5296 | 0.1135 | 0.4161 | 0.3644 | 0.4692 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.3545 | 0.7765 | -0.4220 | -0.4657 | -0.3794 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.7636 | 0.3455 | 0.4182 | 0.3536 | 0.4840 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.1480 | 0.4541 | -0.3061 | -0.3544 | -0.2585 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.8777 | 0.6114 | 0.2663 | 0.2155 | 0.3190 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.0759 | 0.2342 | -0.1583 | -0.1964 | -0.1233 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9388 | 0.8546 | 0.0842 | 0.0552 | 0.1159 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0330 | 0.0841 | -0.0511 | -0.0747 | -0.0304 | True | 323 | 1938 | 1938 | 0.0000 |

# Comparison with C0

Each row compares a cell directly with C0 (no row is a difference of two
similarities), with the same paired image bootstrap. For C1 and C2 these rows are the text
effect on the image. "in" is the union of the ground-truth polygons, "out" the rest.
psnr_*_capped100: mean over images of the PSNR, set to 100 dB for identical regions and
clipped at 100 dB otherwise; `identical` and `clipped` count those images, `no_region` those
without a pixel in the region, which are left out. psnr_*_pooled: PSNR of the squared error
pooled over all images, which has no cap and is the sensitivity check; its interval is that of
the pooled MSE with transformed endpoints, "inf" meaning exact equality.
lpips_in and lpips_out are regional averages of one LPIPS map whose receptive field crosses the
region border, so lpips_out also reacts to changes that are confined to the text;
lpips_out_isolated replaces the text region by C0 first and reacts to outside changes only.

| comparison | metric | better | value | ci_low | ci_high | images | no_region | identical | clipped | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 vs C0 | psnr_in_capped100 | higher | 25.2208 | 24.6395 | 25.7928 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 24.9252 | 24.3730 | 25.4750 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 38.3457 | 38.0383 | 38.6542 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 35.9921 | 35.7261 | 36.2665 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.2049 | 0.1902 | 0.2200 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0204 | 0.0192 | 0.0216 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0162 | 0.0152 | 0.0173 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8828 | 0.8599 | 0.9048 | 620 | 981 | 0.0000 |
| C0 | testr_det_R | 0.3926 | 0.3628 | 0.4232 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.5435 | 0.5131 | 0.5736 | 1000 | 3187 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5617 | 0.5248 | 0.5981 | 620 | 981 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2498 | 0.2250 | 0.2760 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.3458 | 0.3164 | 0.3754 | 1000 | 3187 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7166 | 0.6840 | 0.7485 | 620 | 981 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3187 | 0.2913 | 0.3470 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.4412 | 0.4113 | 0.4716 | 1000 | 3187 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8765 | 0.8460 | 0.9043 | 608 | 980 | 0.0000 |
| C0 | abcnetv2_det_R | 0.3894 | 0.3595 | 0.4201 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.5392 | 0.5083 | 0.5697 | 1000 | 3186 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5582 | 0.5180 | 0.5971 | 608 | 980 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2480 | 0.2228 | 0.2743 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.3434 | 0.3131 | 0.3736 | 1000 | 3186 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7092 | 0.6714 | 0.7451 | 608 | 980 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3150 | 0.2870 | 0.3437 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.4363 | 0.4043 | 0.4679 | 1000 | 3186 | 0.0000 |
| C0 | crop_acc_all | 0.3455 | 0.3175 | 0.3749 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5575 | 0.5272 | 0.5874 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9556 | 0.8824 | 1.0571 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0222 | 0.9598 | 1.1070 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0149 | 0.0031 | 0.0294 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9794 | 0.9482 | 1.0170 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1135 | 0.0818 | 0.1492 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.7765 | 0.7406 | 0.8120 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3455 | 0.2841 | 0.4088 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.4541 | 0.3960 | 0.5138 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.6114 | 0.5493 | 0.6727 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2342 | 0.1864 | 0.2845 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8546 | 0.8145 | 0.8926 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0841 | 0.0569 | 0.1138 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.7384 | 0.7153 | 0.7610 | 944 | 1976 | 0.0000 |
| C1 | testr_det_R | 0.6614 | 0.6292 | 0.6942 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.6978 | 0.6739 | 0.7216 | 1000 | 4182 | 0.0000 |
| C1 | testr_e2e_none_P | 0.5709 | 0.5443 | 0.5976 | 944 | 1976 | 0.0000 |
| C1 | testr_e2e_none_R | 0.5113 | 0.4808 | 0.5428 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.5395 | 0.5131 | 0.5657 | 1000 | 4182 | 0.0000 |
| C1 | testr_e2e_full_P | 0.6533 | 0.6281 | 0.6783 | 944 | 1976 | 0.0000 |
| C1 | testr_e2e_full_R | 0.5852 | 0.5537 | 0.6173 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.6174 | 0.5925 | 0.6427 | 1000 | 4182 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7443 | 0.7192 | 0.7687 | 935 | 1975 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6664 | 0.6350 | 0.6980 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7032 | 0.6789 | 0.7269 | 1000 | 4181 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.5676 | 0.5398 | 0.5950 | 935 | 1975 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.5082 | 0.4766 | 0.5407 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.5362 | 0.5084 | 0.5641 | 1000 | 4181 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.6501 | 0.6227 | 0.6771 | 935 | 1975 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.5820 | 0.5502 | 0.6147 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.6142 | 0.5873 | 0.6412 | 1000 | 4181 | 0.0000 |
| C1 | crop_acc_all | 0.6185 | 0.5856 | 0.6510 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.3004 | 0.2686 | 0.3318 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 0.9778 | 0.8148 | 1.2273 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0917 | 0.0342 | 0.1652 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.8703 | 0.7814 | 0.9517 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.1875 | 0.1390 | 0.2406 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.6933 | 0.6269 | 0.7549 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.5296 | 0.4739 | 0.5865 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.3545 | 0.3061 | 0.4027 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.7636 | 0.7038 | 0.8213 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.1480 | 0.1053 | 0.1936 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.8777 | 0.8324 | 0.9181 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.0759 | 0.0414 | 0.1184 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9388 | 0.9135 | 0.9618 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0330 | 0.0163 | 0.0539 | 323 | 1938 | 0.0000 |

# Versions and hashes (information only)

scores/testr

- python: 3.8.20
- torch: 1.9.1+cu111
- torchvision: 0.10.1+cu111
- numpy: 1.24.4
- Pillow: 9.5.0
- opencv-python: 4.8.1.78
- Shapely: 2.0.7
- rapidfuzz: 2.15.1
- editdistance: 0.8.1
- Polygon3: 3.0.9.1
- /work/TAIR_eval/TESTR/totaltext_testr_R_50_polygon.pth: dff52f962cf35ff058874c81066112cec4150a35f095adcefa2246f2945064c0
- /work/TAIR_eval/TESTR/adet (code): b4ce84a4020fffe6d0fda8c3144e2294bc1e57a2b261c3156f73ea434202ac62
- /envs/conda/TESTR_tair/lib/python3.8/site-packages/detectron2 (code): 1da5001789846afb6dbc4c085cff4e205eb125283e9e0a40965ee6ffada01b0a
- config: 27667741b01fbe09b7ccb6652394af2b3dd03eabef228802fad4a826da66c861
- /work/TAIR_eval/gt_data/samtext/dataset_test.zip: c3ecec93718260399d2499b4c44f8ba93817c22f2391f75593b922e30359e1a7
- /work/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt: f3c71bbe292b7020fdf8f88ea0786716aca193d9dfa5ddb0f03b58c6568533ff
- /work/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt: 8e377fb4dd0d80e87cdc43f52ac708e12bdccaff29ead3bf7907c563d7fc2693

scores/abcnetv2

- python: 3.9.25
- torch: 1.9.1+cu111
- torchvision: 0.10.1+cu111
- numpy: 1.26.4
- Pillow: 11.3.0
- opencv-python: 4.8.1.78
- Shapely: 2.0.7
- rapidfuzz: 2.15.1
- editdistance: 0.8.1
- Polygon3: 3.0.9.1
- /work/TAIR_eval/ABCNetv2/model_v2_totaltext.pth: 3e04742361960cb81a3d9b3bbdbeb18b313773a08659441f9b12442da399c767
- /work/TAIR_eval/ABCNetv2/adet (code): e964660210fbade6d0e4e5a9f7213241f6bde384d73caa8f384b44da51f6e3f8
- /envs/conda/abcnet_tair/lib/python3.9/site-packages/detectron2 (code): a0697d580d5072a02ec5b46d81fbe88798ce7ed42a5e2cb0d5b7e1c6f59a46f2
- config: 3c54b6d24b26ee070d6976ecfda30301021f5731a99e6d3394947a9d3257afa3
- /work/TAIR_eval/gt_data/samtext/dataset_test.zip: c3ecec93718260399d2499b4c44f8ba93817c22f2391f75593b922e30359e1a7
- /work/TAIR_eval/gt_data/samtext/sam_text_test_lexicon.txt: f3c71bbe292b7020fdf8f88ea0786716aca193d9dfa5ddb0f03b58c6568533ff
- /work/TAIR_eval/gt_data/samtext/sam_text_test_pair_list.txt: 8e377fb4dd0d80e87cdc43f52ac708e12bdccaff29ead3bf7907c563d7fc2693

crops

- python: 3.10.12
- torch: 2.11.0+cu128
- timm: 1.0.19
- numpy: 2.2.6
- Pillow: 12.1.1
- opencv-python-headless: 4.12.0.88
- /work/ScaleSR/weights/parseq-bb5792a6.pt: bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00
- /work/pixeltair_runs/frozen_r20/scalesr/losses/ocr.py: eccaf26a303201ef11469846035b97d250699f4db0621da4a217b161060364bd
- /work/pixeltair_runs/frozen_r20/scalesr/instances.py: bd690b0b4e200dfcb5008924d0db7207509d6da239ae68930e85d5837a5d1779
- /work/pixeltair_runs/frozen_r20/scalesr/third_party/parseq (code): 4929d76c60a46a4645b7d0306d5eb7d47c7adeb1c9593f814a7d67429e3c43a7

background

- python: 3.10.19
- torch: 2.10.0
- torchvision: 0.25.0
- numpy: 1.26.1
- Pillow: 12.1.1
- opencv-python: 4.11.0.86
- opencv-python-headless: unknown
- lpips: 0.1.4
- /cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth: 7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02
- device: cuda
