# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 0544a4045f474d378df0996df86e2326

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
| C4 vs C0 | psnr_in_capped100 | higher | 22.4472 | 21.9578 | 22.9415 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 23.1988 | 22.6847 | 23.7088 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 40.8076 | 40.4992 | 41.1226 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 38.2887 | 38.0142 | 38.5748 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.3113 | 0.2938 | 0.3293 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0148 | 0.0140 | 0.0156 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0083 | 0.0078 | 0.0088 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 22.8315 | 22.3614 | 23.2958 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 23.9449 | 23.4476 | 24.4379 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 40.7626 | 40.4514 | 41.0791 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 38.2555 | 37.9856 | 38.5353 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.2943 | 0.2776 | 0.3119 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0141 | 0.0134 | 0.0148 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0084 | 0.0079 | 0.0089 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8885 | 0.8637 | 0.9126 | 528 | 807 | 0.0000 |
| C0 | testr_det_R | 0.3250 | 0.2967 | 0.3544 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.4759 | 0.4437 | 0.5081 | 1000 | 3013 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5539 | 0.5134 | 0.5947 | 528 | 807 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2026 | 0.1808 | 0.2258 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2967 | 0.2688 | 0.3251 | 1000 | 3013 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7138 | 0.6794 | 0.7472 | 528 | 807 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2611 | 0.2363 | 0.2874 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3823 | 0.3529 | 0.4126 | 1000 | 3013 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8582 | 0.8213 | 0.8919 | 529 | 818 | 0.0000 |
| C0 | abcnetv2_det_R | 0.3182 | 0.2901 | 0.3478 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.4643 | 0.4320 | 0.4969 | 1000 | 3024 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5538 | 0.5119 | 0.5937 | 529 | 818 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2053 | 0.1837 | 0.2285 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2996 | 0.2725 | 0.3279 | 1000 | 3024 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7225 | 0.6822 | 0.7606 | 529 | 818 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2679 | 0.2423 | 0.2947 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3909 | 0.3601 | 0.4216 | 1000 | 3024 | 0.0000 |
| C0 | crop_acc_all | 0.3035 | 0.2768 | 0.3316 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6289 | 0.5969 | 0.6603 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 1.0222 | 1.0000 | 1.0952 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9846 | 0.9579 | 1.0113 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0152 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.0156 | 0.9764 | 1.0559 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0641 | 0.0425 | 0.0886 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8986 | 0.8601 | 0.9375 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3000 | 0.2404 | 0.3618 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5571 | 0.4905 | 0.6249 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5082 | 0.4435 | 0.5714 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3136 | 0.2585 | 0.3720 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8418 | 0.8015 | 0.8801 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0986 | 0.0674 | 0.1331 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8311 | 0.8108 | 0.8512 | 954 | 1942 | 0.0000 |
| C4 | testr_det_R | 0.7316 | 0.7049 | 0.7586 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7782 | 0.7575 | 0.7985 | 1000 | 4148 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6596 | 0.6340 | 0.6850 | 954 | 1942 | 0.0000 |
| C4 | testr_e2e_none_R | 0.5807 | 0.5515 | 0.6104 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.6176 | 0.5920 | 0.6433 | 1000 | 4148 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7564 | 0.7335 | 0.7794 | 954 | 1942 | 0.0000 |
| C4 | testr_e2e_full_R | 0.6659 | 0.6368 | 0.6955 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.7083 | 0.6841 | 0.7323 | 1000 | 4148 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8244 | 0.8018 | 0.8462 | 959 | 2016 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7534 | 0.7274 | 0.7796 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7873 | 0.7670 | 0.8074 | 1000 | 4222 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6295 | 0.6035 | 0.6547 | 959 | 2016 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.5752 | 0.5465 | 0.6049 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.6011 | 0.5754 | 0.6272 | 1000 | 4222 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7267 | 0.7018 | 0.7511 | 959 | 2016 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.6641 | 0.6345 | 0.6938 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.6940 | 0.6688 | 0.7192 | 1000 | 4222 | 0.0000 |
| C4 | crop_acc_all | 0.6961 | 0.6673 | 0.7256 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.2013 | 0.1735 | 0.2312 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.8889 | 0.6800 | 1.0196 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0917 | 0.0413 | 0.1538 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.7747 | 0.6935 | 0.8447 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.3125 | 0.2536 | 0.3754 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.5120 | 0.4231 | 0.6142 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.6776 | 0.6305 | 0.7255 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.1791 | 0.1460 | 0.2135 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.8152 | 0.7582 | 0.8682 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.0867 | 0.0586 | 0.1179 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.9049 | 0.8652 | 0.9406 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0488 | 0.0264 | 0.0747 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9617 | 0.9412 | 0.9798 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0263 | 0.0092 | 0.0489 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.7239 | 0.7001 | 0.7484 | 948 | 1858 | 0.0000 |
| C5 | testr_det_R | 0.6097 | 0.5814 | 0.6393 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.6619 | 0.6384 | 0.6856 | 1000 | 4064 | 0.0000 |
| C5 | testr_e2e_none_P | 0.3369 | 0.3104 | 0.3639 | 948 | 1858 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2838 | 0.2581 | 0.3102 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.3081 | 0.2825 | 0.3344 | 1000 | 4064 | 0.0000 |
| C5 | testr_e2e_full_P | 0.4080 | 0.3792 | 0.4375 | 948 | 1858 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3436 | 0.3159 | 0.3733 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.3730 | 0.3457 | 0.4017 | 1000 | 4064 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7245 | 0.6983 | 0.7503 | 952 | 1866 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6129 | 0.5843 | 0.6419 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.6640 | 0.6399 | 0.6883 | 1000 | 4072 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.3296 | 0.3033 | 0.3570 | 952 | 1866 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2788 | 0.2538 | 0.3052 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.3021 | 0.2770 | 0.3277 | 1000 | 4072 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.4057 | 0.3771 | 0.4351 | 952 | 1866 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3432 | 0.3155 | 0.3722 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3718 | 0.3445 | 0.4005 | 1000 | 4072 | 0.0000 |
| C5 | crop_acc_all | 0.3704 | 0.3415 | 0.4010 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5613 | 0.5249 | 0.5980 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 0.9333 | 0.7586 | 1.1026 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0167 | 0.0000 | 0.0444 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9556 | 0.9199 | 0.9896 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0893 | 0.0539 | 0.1319 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.8650 | 0.7906 | 0.9556 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1645 | 0.1301 | 0.2030 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.7888 | 0.7376 | 0.8388 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3485 | 0.2930 | 0.4089 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.5121 | 0.4491 | 0.5729 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.5897 | 0.5262 | 0.6544 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2835 | 0.2269 | 0.3421 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8622 | 0.8227 | 0.8997 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.1073 | 0.0722 | 0.1452 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.1686 | 0.1464 | 0.1922 |
| reads the shuffled-in string | C4 | 0.0006 | 0.0000 | 0.0020 |
| reads the shuffled-in string | C5-C4 | 0.1680 | 0.1455 | 0.1915 |
| reads the true string | C5 | 0.1944 | 0.1677 | 0.2233 |
| reads the true string | C4 | 0.6492 | 0.6117 | 0.6873 |
| reads the true string | C5-C4 | -0.4548 | -0.4895 | -0.4205 |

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
