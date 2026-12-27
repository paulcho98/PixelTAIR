# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d, accepted because of --weights-sha256**

Dataset: satext, level 3, 1000 images

Weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 09adb0dd04c12e7fde2f5949fff612928fd0471ce0b2f3bdad47280d407cd21d (/work/pixeltair_runs/manifests/satext_test_lv3.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run bb6351d8202445bb9e34d81a7c612c17

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C1-C0)
- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

(no rows)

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
| C4 vs C0 | psnr_in_capped100 | higher | 22.9401 | 22.3628 | 23.5163 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 21.9908 | 21.4218 | 22.5606 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 42.9493 | 42.6146 | 43.2803 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 39.7407 | 39.3650 | 40.1256 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.1254 | 0.1171 | 0.1341 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0086 | 0.0080 | 0.0092 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0053 | 0.0048 | 0.0057 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 22.7792 | 22.2076 | 23.3533 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 21.9532 | 21.4010 | 22.5056 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 42.9925 | 42.6589 | 43.3185 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 39.8095 | 39.4252 | 40.1932 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.1271 | 0.1187 | 0.1356 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0085 | 0.0080 | 0.0091 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0051 | 0.0047 | 0.0055 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.6943 | 0.6628 | 0.7244 | 778 | 1626 | 0.0000 |
| C0 | testr_det_R | 0.5118 | 0.4820 | 0.5429 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.5892 | 0.5619 | 0.6162 | 1000 | 3832 | 0.0000 |
| C0 | testr_e2e_none_P | 0.2171 | 0.1912 | 0.2430 | 778 | 1626 | 0.0000 |
| C0 | testr_e2e_none_R | 0.1600 | 0.1396 | 0.1808 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.1842 | 0.1617 | 0.2069 | 1000 | 3832 | 0.0000 |
| C0 | testr_e2e_full_P | 0.3007 | 0.2704 | 0.3321 | 778 | 1626 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2217 | 0.1972 | 0.2475 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.2552 | 0.2288 | 0.2829 | 1000 | 3832 | 0.0000 |
| C0 | abcnetv2_det_P | 0.6725 | 0.6403 | 0.7037 | 809 | 1762 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5372 | 0.5070 | 0.5675 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.5973 | 0.5693 | 0.6242 | 1000 | 3968 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.1964 | 0.1717 | 0.2216 | 809 | 1762 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.1568 | 0.1363 | 0.1779 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.1744 | 0.1522 | 0.1969 | 1000 | 3968 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.2696 | 0.2402 | 0.3001 | 809 | 1762 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2153 | 0.1909 | 0.2407 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.2394 | 0.2133 | 0.2664 | 1000 | 3968 | 0.0000 |
| C0 | crop_acc_all | 0.1991 | 0.1766 | 0.2227 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.7313 | 0.7032 | 0.7591 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9333 | 0.8214 | 1.0345 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9659 | 0.9414 | 0.9903 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0202 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9816 | 0.9475 | 1.0239 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0132 | 0.0044 | 0.0240 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9359 | 0.9157 | 0.9560 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.1121 | 0.0681 | 0.1615 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7929 | 0.7233 | 0.8619 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.3016 | 0.2438 | 0.3616 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.5281 | 0.4607 | 0.5979 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.6939 | 0.6433 | 0.7448 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.2379 | 0.1862 | 0.2927 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.7316 | 0.7046 | 0.7579 | 924 | 1885 | 0.0000 |
| C4 | testr_det_R | 0.6251 | 0.5949 | 0.6554 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.6742 | 0.6478 | 0.6997 | 1000 | 4091 | 0.0000 |
| C4 | testr_e2e_none_P | 0.4271 | 0.3994 | 0.4560 | 924 | 1885 | 0.0000 |
| C4 | testr_e2e_none_R | 0.3649 | 0.3376 | 0.3938 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3935 | 0.3669 | 0.4214 | 1000 | 4091 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5454 | 0.5166 | 0.5742 | 924 | 1885 | 0.0000 |
| C4 | testr_e2e_full_R | 0.4660 | 0.4361 | 0.4973 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.5026 | 0.4749 | 0.5315 | 1000 | 4091 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7201 | 0.6911 | 0.7476 | 935 | 2022 | 0.0000 |
| C4 | abcnetv2_det_R | 0.6600 | 0.6311 | 0.6888 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.6887 | 0.6636 | 0.7135 | 1000 | 4228 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.3971 | 0.3689 | 0.4264 | 935 | 2022 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.3640 | 0.3357 | 0.3932 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3798 | 0.3528 | 0.4079 | 1000 | 4228 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.5040 | 0.4735 | 0.5344 | 935 | 2022 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.4619 | 0.4315 | 0.4931 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4820 | 0.4533 | 0.5112 | 1000 | 4228 | 0.0000 |
| C4 | crop_acc_all | 0.4448 | 0.4146 | 0.4764 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.4062 | 0.3763 | 0.4343 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9111 | 0.8333 | 0.9756 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9010 | 0.8656 | 0.9371 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0357 | 0.0178 | 0.0565 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.8042 | 0.7661 | 0.8462 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.2780 | 0.2291 | 0.3288 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.5142 | 0.4717 | 0.5571 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4788 | 0.4146 | 0.5440 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.2943 | 0.2478 | 0.3429 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.7446 | 0.6860 | 0.7976 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1410 | 0.1022 | 0.1858 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8903 | 0.8582 | 0.9211 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0759 | 0.0462 | 0.1122 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.6801 | 0.6531 | 0.7072 | 919 | 1885 | 0.0000 |
| C5 | testr_det_R | 0.5811 | 0.5515 | 0.6114 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.6267 | 0.6010 | 0.6523 | 1000 | 4091 | 0.0000 |
| C5 | testr_e2e_none_P | 0.2313 | 0.2072 | 0.2564 | 919 | 1885 | 0.0000 |
| C5 | testr_e2e_none_R | 0.1976 | 0.1756 | 0.2209 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2132 | 0.1903 | 0.2367 | 1000 | 4091 | 0.0000 |
| C5 | testr_e2e_full_P | 0.3162 | 0.2877 | 0.3458 | 919 | 1885 | 0.0000 |
| C5 | testr_e2e_full_R | 0.2702 | 0.2438 | 0.2981 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.2914 | 0.2647 | 0.3193 | 1000 | 4091 | 0.0000 |
| C5 | abcnetv2_det_P | 0.6601 | 0.6312 | 0.6884 | 932 | 2027 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6065 | 0.5777 | 0.6358 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.6322 | 0.6062 | 0.6576 | 1000 | 4233 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.2136 | 0.1905 | 0.2375 | 932 | 2027 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.1963 | 0.1746 | 0.2193 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2046 | 0.1825 | 0.2276 | 1000 | 4233 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.2901 | 0.2628 | 0.3186 | 932 | 2027 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.2665 | 0.2402 | 0.2946 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.2778 | 0.2516 | 0.3055 | 1000 | 4233 | 0.0000 |
| C5 | crop_acc_all | 0.2531 | 0.2280 | 0.2802 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.6435 | 0.6127 | 0.6723 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 0.9111 | 0.8478 | 0.9744 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9539 | 0.9215 | 0.9869 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0119 | 0.0027 | 0.0248 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9202 | 0.8882 | 0.9568 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.0609 | 0.0402 | 0.0847 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.8342 | 0.8029 | 0.8636 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.2182 | 0.1688 | 0.2710 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.6230 | 0.5588 | 0.6848 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.3832 | 0.3239 | 0.4462 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.4393 | 0.3757 | 0.5037 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.7500 | 0.6984 | 0.8000 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.2007 | 0.1523 | 0.2502 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0465 | 0.0357 | 0.0583 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0465 | 0.0357 | 0.0583 |
| reads the true string | C5 | 0.1298 | 0.1047 | 0.1570 |
| reads the true string | C4 | 0.3966 | 0.3583 | 0.4366 |
| reads the true string | C5-C4 | -0.2668 | -0.2980 | -0.2369 |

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
