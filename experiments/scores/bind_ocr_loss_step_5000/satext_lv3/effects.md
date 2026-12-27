# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba, accepted because of --weights-sha256**

Dataset: satext, level 3, 1000 images

Weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 09adb0dd04c12e7fde2f5949fff612928fd0471ce0b2f3bdad47280d407cd21d (/work/pixeltair_runs/manifests/satext_test_lv3.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 3b8ab01436f34460aa8a40534c6dab87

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
| C4 vs C0 | psnr_in_capped100 | higher | 20.9038 | 20.4751 | 21.3408 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 21.7631 | 21.2708 | 22.2555 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 38.5367 | 38.2301 | 38.8460 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 36.1579 | 35.8740 | 36.4394 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.4332 | 0.4133 | 0.4530 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0238 | 0.0226 | 0.0251 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0148 | 0.0140 | 0.0157 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 21.1990 | 20.7797 | 21.6185 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 22.2525 | 21.7730 | 22.7270 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 38.5583 | 38.2550 | 38.8620 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 36.2242 | 35.9466 | 36.5029 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.4179 | 0.3987 | 0.4373 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0230 | 0.0218 | 0.0242 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0148 | 0.0140 | 0.0157 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8365 | 0.8046 | 0.8668 | 436 | 624 | 0.0000 |
| C0 | testr_det_R | 0.2366 | 0.2111 | 0.2635 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.3689 | 0.3362 | 0.4020 | 1000 | 2830 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5240 | 0.4792 | 0.5668 | 436 | 624 | 0.0000 |
| C0 | testr_e2e_none_R | 0.1482 | 0.1287 | 0.1686 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2311 | 0.2040 | 0.2582 | 1000 | 2830 | 0.0000 |
| C0 | testr_e2e_full_P | 0.6699 | 0.6296 | 0.7094 | 436 | 624 | 0.0000 |
| C0 | testr_e2e_full_R | 0.1895 | 0.1667 | 0.2138 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.2954 | 0.2649 | 0.3266 | 1000 | 2830 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8436 | 0.8072 | 0.8766 | 422 | 601 | 0.0000 |
| C0 | abcnetv2_det_R | 0.2298 | 0.2043 | 0.2563 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.3612 | 0.3277 | 0.3945 | 1000 | 2807 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5424 | 0.4958 | 0.5878 | 422 | 601 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.1478 | 0.1279 | 0.1685 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2323 | 0.2043 | 0.2605 | 1000 | 2807 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.6855 | 0.6411 | 0.7282 | 422 | 601 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.1868 | 0.1638 | 0.2108 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.2936 | 0.2624 | 0.3251 | 1000 | 2807 | 0.0000 |
| C0 | crop_acc_all | 0.2143 | 0.1910 | 0.2385 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.7531 | 0.7217 | 0.7837 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9111 | 0.7857 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0286 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9846 | 0.9375 | 1.0427 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0000 | 0.0000 | 0.0000 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.0563 | 1.0169 | 1.1013 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0197 | 0.0091 | 0.0319 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 1.0268 | 0.9878 | 1.0693 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.1273 | 0.0807 | 0.1800 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7541 | 0.6885 | 0.8182 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.3451 | 0.2870 | 0.4026 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.4842 | 0.4231 | 0.5465 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.7194 | 0.6696 | 0.7679 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.2214 | 0.1754 | 0.2694 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.7777 | 0.7543 | 0.8006 | 960 | 1961 | 0.0000 |
| C4 | testr_det_R | 0.6913 | 0.6630 | 0.7196 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7319 | 0.7080 | 0.7551 | 1000 | 4167 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6191 | 0.5924 | 0.6457 | 960 | 1961 | 0.0000 |
| C4 | testr_e2e_none_R | 0.5503 | 0.5200 | 0.5814 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.5827 | 0.5555 | 0.6099 | 1000 | 4167 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7083 | 0.6832 | 0.7333 | 960 | 1961 | 0.0000 |
| C4 | testr_e2e_full_R | 0.6296 | 0.5990 | 0.6603 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.6667 | 0.6405 | 0.6926 | 1000 | 4167 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7782 | 0.7552 | 0.8002 | 959 | 1970 | 0.0000 |
| C4 | abcnetv2_det_R | 0.6949 | 0.6665 | 0.7234 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7342 | 0.7111 | 0.7571 | 1000 | 4176 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6127 | 0.5860 | 0.6396 | 959 | 1970 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.5471 | 0.5165 | 0.5777 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.5781 | 0.5505 | 0.6058 | 1000 | 4176 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.6934 | 0.6682 | 0.7181 | 959 | 1970 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.6192 | 0.5883 | 0.6496 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.6542 | 0.6274 | 0.6806 | 1000 | 4176 | 0.0000 |
| C4 | crop_acc_all | 0.6480 | 0.6176 | 0.6783 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.2463 | 0.2164 | 0.2781 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9556 | 0.7949 | 1.1250 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0750 | 0.0283 | 0.1339 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.8703 | 0.7851 | 0.9551 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.2946 | 0.2343 | 0.3584 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.5722 | 0.4859 | 0.6657 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.5905 | 0.5379 | 0.6418 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.2414 | 0.2050 | 0.2786 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.7485 | 0.6879 | 0.8072 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.1120 | 0.0810 | 0.1450 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.8723 | 0.8343 | 0.9069 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0715 | 0.0437 | 0.1056 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9388 | 0.9114 | 0.9635 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0542 | 0.0202 | 0.0976 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.6464 | 0.6209 | 0.6724 | 962 | 1937 | 0.0000 |
| C5 | testr_det_R | 0.5675 | 0.5392 | 0.5967 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.6044 | 0.5795 | 0.6294 | 1000 | 4143 | 0.0000 |
| C5 | testr_e2e_none_P | 0.2736 | 0.2483 | 0.3000 | 962 | 1937 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2403 | 0.2157 | 0.2663 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2559 | 0.2312 | 0.2815 | 1000 | 4143 | 0.0000 |
| C5 | testr_e2e_full_P | 0.3330 | 0.3052 | 0.3616 | 962 | 1937 | 0.0000 |
| C5 | testr_e2e_full_R | 0.2924 | 0.2648 | 0.3219 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.3114 | 0.2840 | 0.3400 | 1000 | 4143 | 0.0000 |
| C5 | abcnetv2_det_P | 0.6457 | 0.6205 | 0.6713 | 960 | 1905 | 0.0000 |
| C5 | abcnetv2_det_R | 0.5576 | 0.5294 | 0.5871 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.5984 | 0.5738 | 0.6241 | 1000 | 4111 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.2714 | 0.2461 | 0.2976 | 960 | 1905 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2344 | 0.2105 | 0.2595 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2515 | 0.2273 | 0.2765 | 1000 | 4111 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.3239 | 0.2955 | 0.3530 | 960 | 1905 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.2797 | 0.2527 | 0.3081 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3002 | 0.2730 | 0.3285 | 1000 | 4111 | 0.0000 |
| C5 | crop_acc_all | 0.3053 | 0.2777 | 0.3349 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.6405 | 0.6058 | 0.6739 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 1.0000 | 0.8478 | 1.1860 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 1.0085 | 0.9405 | 1.0867 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0833 | 0.0520 | 0.1217 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.8868 | 0.8245 | 0.9514 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1349 | 0.1064 | 0.1664 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.8110 | 0.7662 | 0.8535 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.2879 | 0.2308 | 0.3509 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.6207 | 0.5529 | 0.6863 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.4321 | 0.3710 | 0.4973 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.4566 | 0.3876 | 0.5230 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.7551 | 0.7015 | 0.8070 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.2183 | 0.1617 | 0.2780 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.2203 | 0.1951 | 0.2469 |
| reads the shuffled-in string | C4 | 0.0006 | 0.0000 | 0.0020 |
| reads the shuffled-in string | C5-C4 | 0.2196 | 0.1945 | 0.2465 |
| reads the true string | C5 | 0.1227 | 0.0992 | 0.1481 |
| reads the true string | C4 | 0.6001 | 0.5625 | 0.6383 |
| reads the true string | C5-C4 | -0.4774 | -0.5126 | -0.4423 |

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
