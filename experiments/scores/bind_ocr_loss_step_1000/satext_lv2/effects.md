# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 1c7f1e9e2d1d24ce32314a2cd80bcfacebc5ed1e39b58d85b28d7e88e5b0a4c9, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: 1c7f1e9e2d1d24ce32314a2cd80bcfacebc5ed1e39b58d85b28d7e88e5b0a4c9 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind_ocr_loss/weights/ema-step-1000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run f4846de0739b4aa1b4139ea90fa74db2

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
| C4 vs C0 | psnr_in_capped100 | higher | 25.8381 | 25.2462 | 26.4400 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 25.1929 | 24.6267 | 25.7479 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 45.6516 | 45.3563 | 45.9453 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 43.1014 | 42.7731 | 43.4421 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0955 | 0.0889 | 0.1023 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0047 | 0.0044 | 0.0050 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0024 | 0.0022 | 0.0026 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 25.6821 | 25.0975 | 26.2736 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 25.1817 | 24.6525 | 25.7123 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 45.7368 | 45.4443 | 46.0302 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 43.2143 | 42.8869 | 43.5555 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0959 | 0.0895 | 0.1027 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0047 | 0.0044 | 0.0050 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0023 | 0.0021 | 0.0025 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8163 | 0.7903 | 0.8419 | 728 | 1334 | 0.0000 |
| C0 | testr_det_R | 0.4937 | 0.4620 | 0.5260 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6153 | 0.5864 | 0.6434 | 1000 | 3540 | 0.0000 |
| C0 | testr_e2e_none_P | 0.3576 | 0.3256 | 0.3900 | 728 | 1334 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2162 | 0.1934 | 0.2403 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2695 | 0.2436 | 0.2961 | 1000 | 3540 | 0.0000 |
| C0 | testr_e2e_full_P | 0.4858 | 0.4515 | 0.5205 | 728 | 1334 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2937 | 0.2673 | 0.3206 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3661 | 0.3377 | 0.3950 | 1000 | 3540 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7591 | 0.7291 | 0.7885 | 772 | 1627 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5598 | 0.5300 | 0.5893 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6444 | 0.6173 | 0.6705 | 1000 | 3833 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2883 | 0.2600 | 0.3180 | 772 | 1627 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2126 | 0.1903 | 0.2365 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2447 | 0.2202 | 0.2706 | 1000 | 3833 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.3995 | 0.3664 | 0.4334 | 772 | 1627 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2947 | 0.2681 | 0.3221 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3392 | 0.3111 | 0.3684 | 1000 | 3833 | 0.0000 |
| C0 | crop_acc_all | 0.2748 | 0.2492 | 0.3014 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6946 | 0.6579 | 0.7311 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0461 | 0.9572 | 1.1624 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0158 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.1244 | 1.0774 | 1.1778 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0625 | 0.0388 | 0.0900 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9547 | 0.9143 | 0.9955 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2273 | 0.1715 | 0.2849 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6427 | 0.5685 | 0.7189 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.4565 | 0.3923 | 0.5204 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3733 | 0.3087 | 0.4408 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.7934 | 0.7494 | 0.8360 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.1326 | 0.0952 | 0.1755 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8542 | 0.8321 | 0.8754 | 903 | 1777 | 0.0000 |
| C4 | testr_det_R | 0.6881 | 0.6601 | 0.7168 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7622 | 0.7405 | 0.7835 | 1000 | 3983 | 0.0000 |
| C4 | testr_e2e_none_P | 0.5976 | 0.5690 | 0.6249 | 903 | 1777 | 0.0000 |
| C4 | testr_e2e_none_R | 0.4814 | 0.4517 | 0.5116 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.5333 | 0.5049 | 0.5609 | 1000 | 3983 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7124 | 0.6852 | 0.7388 | 903 | 1777 | 0.0000 |
| C4 | testr_e2e_full_R | 0.5739 | 0.5435 | 0.6044 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.6357 | 0.6091 | 0.6622 | 1000 | 3983 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8290 | 0.8052 | 0.8517 | 924 | 1924 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7230 | 0.6960 | 0.7498 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7724 | 0.7508 | 0.7939 | 1000 | 4130 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.5395 | 0.5105 | 0.5686 | 924 | 1924 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.4705 | 0.4404 | 0.5009 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.5027 | 0.4740 | 0.5309 | 1000 | 4130 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.6424 | 0.6146 | 0.6697 | 924 | 1924 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.5603 | 0.5299 | 0.5914 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.5985 | 0.5708 | 0.6260 | 1000 | 4130 | 0.0000 |
| C4 | crop_acc_all | 0.5792 | 0.5474 | 0.6116 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.3074 | 0.2782 | 0.3361 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 1.0000 | 0.8966 | 1.1613 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0500 | 0.0093 | 0.1037 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.8635 | 0.7989 | 0.9243 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.1518 | 0.1084 | 0.2000 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.6760 | 0.6201 | 0.7267 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.4638 | 0.4127 | 0.5168 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.3536 | 0.3110 | 0.3968 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.6909 | 0.6257 | 0.7540 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.1790 | 0.1352 | 0.2266 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.8505 | 0.8015 | 0.8962 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0986 | 0.0579 | 0.1456 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9541 | 0.9322 | 0.9735 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0413 | 0.0180 | 0.0688 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.8043 | 0.7823 | 0.8259 | 897 | 1686 | 0.0000 |
| C5 | testr_det_R | 0.6147 | 0.5852 | 0.6456 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.6968 | 0.6727 | 0.7212 | 1000 | 3892 | 0.0000 |
| C5 | testr_e2e_none_P | 0.3434 | 0.3162 | 0.3715 | 897 | 1686 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2625 | 0.2385 | 0.2879 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2975 | 0.2728 | 0.3235 | 1000 | 3892 | 0.0000 |
| C5 | testr_e2e_full_P | 0.4407 | 0.4113 | 0.4704 | 897 | 1686 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3368 | 0.3100 | 0.3651 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.3818 | 0.3544 | 0.4099 | 1000 | 3892 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7719 | 0.7463 | 0.7971 | 919 | 1876 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6564 | 0.6281 | 0.6852 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7095 | 0.6858 | 0.7331 | 1000 | 4082 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.3060 | 0.2801 | 0.3324 | 919 | 1876 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2602 | 0.2366 | 0.2855 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2812 | 0.2571 | 0.3062 | 1000 | 4082 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.3870 | 0.3581 | 0.4162 | 919 | 1876 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3291 | 0.3020 | 0.3573 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3557 | 0.3285 | 0.3836 | 1000 | 4082 | 0.0000 |
| C5 | crop_acc_all | 0.3386 | 0.3114 | 0.3675 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5758 | 0.5432 | 0.6066 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 1.0222 | 0.9487 | 1.1471 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9369 | 0.8944 | 0.9779 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0506 | 0.0271 | 0.0794 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.8885 | 0.8403 | 0.9338 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1168 | 0.0881 | 0.1491 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.7975 | 0.7560 | 0.8368 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3364 | 0.2823 | 0.3945 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.5312 | 0.4665 | 0.5948 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.5462 | 0.4813 | 0.6129 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.3107 | 0.2533 | 0.3688 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8495 | 0.8094 | 0.8886 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.1140 | 0.0785 | 0.1512 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0730 | 0.0583 | 0.0891 |
| reads the shuffled-in string | C4 | 0.0019 | 0.0000 | 0.0044 |
| reads the shuffled-in string | C5-C4 | 0.0711 | 0.0562 | 0.0872 |
| reads the true string | C5 | 0.1932 | 0.1661 | 0.2224 |
| reads the true string | C4 | 0.5291 | 0.4894 | 0.5706 |
| reads the true string | C5-C4 | -0.3359 | -0.3689 | -0.3041 |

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
