# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba, accepted because of --weights-sha256**

Dataset: satext, level 1, 1000 images

Weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run e992c983e55a476dbf9443a92fa38dcc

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
| C4 vs C0 | psnr_in_capped100 | higher | 23.1788 | 22.6691 | 23.6817 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 24.0630 | 23.5527 | 24.5566 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 41.7318 | 41.4239 | 42.0444 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 39.1645 | 38.8736 | 39.4574 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.2335 | 0.2191 | 0.2485 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0112 | 0.0105 | 0.0118 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0062 | 0.0058 | 0.0066 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 23.5885 | 23.0926 | 24.0812 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 24.8369 | 24.3360 | 25.3156 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 41.7297 | 41.4197 | 42.0439 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 39.1508 | 38.8639 | 39.4387 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.2196 | 0.2056 | 0.2339 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0104 | 0.0099 | 0.0110 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0061 | 0.0058 | 0.0065 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8806 | 0.8574 | 0.9031 | 603 | 963 | 0.0000 |
| C0 | testr_det_R | 0.3844 | 0.3546 | 0.4151 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.5352 | 0.5044 | 0.5658 | 1000 | 3169 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5327 | 0.4939 | 0.5698 | 603 | 963 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2325 | 0.2087 | 0.2574 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.3238 | 0.2951 | 0.3525 | 1000 | 3169 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7040 | 0.6694 | 0.7377 | 603 | 963 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3073 | 0.2804 | 0.3358 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.4279 | 0.3975 | 0.4589 | 1000 | 3169 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8762 | 0.8472 | 0.9027 | 593 | 945 | 0.0000 |
| C0 | abcnetv2_det_R | 0.3753 | 0.3464 | 0.4057 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.5255 | 0.4949 | 0.5564 | 1000 | 3151 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5577 | 0.5200 | 0.5944 | 593 | 945 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2389 | 0.2155 | 0.2637 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.3345 | 0.3060 | 0.3634 | 1000 | 3151 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7280 | 0.6927 | 0.7622 | 593 | 945 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3119 | 0.2848 | 0.3407 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.4367 | 0.4058 | 0.4683 | 1000 | 3151 | 0.0000 |
| C0 | crop_acc_all | 0.3372 | 0.3096 | 0.3661 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5716 | 0.5414 | 0.6015 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.9206 | 1.0769 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0392 | 0.9575 | 1.1602 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0206 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.0095 | 0.9867 | 1.0328 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1020 | 0.0717 | 0.1367 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.7972 | 0.7604 | 0.8343 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3273 | 0.2677 | 0.3892 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.4581 | 0.4025 | 0.5152 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.6033 | 0.5433 | 0.6636 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2465 | 0.1946 | 0.3004 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8546 | 0.8156 | 0.8911 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0820 | 0.0560 | 0.1090 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8492 | 0.8302 | 0.8675 | 952 | 1916 | 0.0000 |
| C4 | testr_det_R | 0.7375 | 0.7115 | 0.7639 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7894 | 0.7693 | 0.8094 | 1000 | 4122 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6550 | 0.6294 | 0.6802 | 952 | 1916 | 0.0000 |
| C4 | testr_e2e_none_R | 0.5689 | 0.5399 | 0.5988 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.6089 | 0.5824 | 0.6353 | 1000 | 4122 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7625 | 0.7400 | 0.7853 | 952 | 1916 | 0.0000 |
| C4 | testr_e2e_full_R | 0.6623 | 0.6329 | 0.6919 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.7089 | 0.6841 | 0.7336 | 1000 | 4122 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8442 | 0.8238 | 0.8639 | 957 | 1951 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7466 | 0.7204 | 0.7727 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7924 | 0.7722 | 0.8121 | 1000 | 4157 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6294 | 0.6040 | 0.6540 | 957 | 1951 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.5567 | 0.5272 | 0.5867 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.5908 | 0.5643 | 0.6168 | 1000 | 4157 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7401 | 0.7165 | 0.7633 | 957 | 1951 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.6546 | 0.6248 | 0.6841 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.6947 | 0.6692 | 0.7195 | 1000 | 4157 | 0.0000 |
| C4 | crop_acc_all | 0.6767 | 0.6477 | 0.7058 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.2060 | 0.1812 | 0.2320 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9333 | 0.7838 | 1.0625 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.1000 | 0.0472 | 0.1650 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.8038 | 0.6947 | 0.9045 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.3185 | 0.2572 | 0.3824 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.4830 | 0.4183 | 0.5429 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.6168 | 0.5660 | 0.6660 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.2053 | 0.1739 | 0.2382 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.8182 | 0.7658 | 0.8658 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.0945 | 0.0653 | 0.1275 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.8940 | 0.8578 | 0.9264 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0478 | 0.0273 | 0.0720 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9490 | 0.9265 | 0.9691 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0212 | 0.0097 | 0.0356 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.7602 | 0.7379 | 0.7826 | 934 | 1793 | 0.0000 |
| C5 | testr_det_R | 0.6179 | 0.5888 | 0.6475 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.6817 | 0.6574 | 0.7053 | 1000 | 3999 | 0.0000 |
| C5 | testr_e2e_none_P | 0.3687 | 0.3410 | 0.3975 | 934 | 1793 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2996 | 0.2740 | 0.3271 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.3306 | 0.3043 | 0.3582 | 1000 | 3999 | 0.0000 |
| C5 | testr_e2e_full_P | 0.4607 | 0.4313 | 0.4919 | 934 | 1793 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3744 | 0.3455 | 0.4051 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.4131 | 0.3847 | 0.4434 | 1000 | 3999 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7677 | 0.7440 | 0.7909 | 936 | 1778 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6188 | 0.5904 | 0.6474 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.6852 | 0.6617 | 0.7091 | 1000 | 3984 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.3628 | 0.3350 | 0.3917 | 936 | 1778 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2924 | 0.2667 | 0.3191 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.3238 | 0.2975 | 0.3508 | 1000 | 3984 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.4584 | 0.4287 | 0.4896 | 936 | 1778 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3694 | 0.3411 | 0.3999 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.4091 | 0.3807 | 0.4393 | 1000 | 3984 | 0.0000 |
| C5 | crop_acc_all | 0.3935 | 0.3634 | 0.4251 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5108 | 0.4788 | 0.5421 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 0.9556 | 0.8431 | 1.0000 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0250 | 0.0000 | 0.0583 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9454 | 0.9091 | 0.9882 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0774 | 0.0476 | 0.1139 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.8472 | 0.7999 | 0.8914 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1826 | 0.1426 | 0.2265 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.7112 | 0.6688 | 0.7523 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.4030 | 0.3421 | 0.4674 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.4553 | 0.3961 | 0.5136 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.6359 | 0.5740 | 0.6982 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2258 | 0.1756 | 0.2776 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8801 | 0.8413 | 0.9167 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.0717 | 0.0439 | 0.1025 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.1260 | 0.1066 | 0.1464 |
| reads the shuffled-in string | C4 | 0.0019 | 0.0000 | 0.0044 |
| reads the shuffled-in string | C5-C4 | 0.1240 | 0.1041 | 0.1447 |
| reads the true string | C5 | 0.2410 | 0.2090 | 0.2753 |
| reads the true string | C4 | 0.6370 | 0.5988 | 0.6742 |
| reads the true string | C5-C4 | -0.3960 | -0.4305 | -0.3623 |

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
