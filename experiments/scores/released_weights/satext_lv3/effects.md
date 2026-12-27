# Effects

Dataset: satext, level 3, 1000 images

Weights: f99dcd6323767eb1deecfab031f2f58a4428a863aa201fdde9c6d9e17ef7c154 (released, /work/ScaleSR/weights/ScaleSR-LoRA/scalesr_v1.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 09adb0dd04c12e7fde2f5949fff612928fd0471ce0b2f3bdad47280d407cd21d (/work/pixeltair_runs/manifests/satext_test_lv3.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 033a6dc6c7034c7c9827456f0a129aa9

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.6642 | 0.6516 | 0.0126 | -0.0088 | 0.0341 | False | 862 | 1876 | 1751 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.5648 | 0.5172 | 0.0476 | 0.0312 | 0.0643 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.6105 | 0.5767 | 0.0338 | 0.0179 | 0.0496 | True | 1000 | 4082 | 3957 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.3369 | 0.1913 | 0.1456 | 0.1236 | 0.1681 | True | 862 | 1876 | 1751 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.2865 | 0.1519 | 0.1346 | 0.1169 | 0.1528 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.3097 | 0.1693 | 0.1403 | 0.1214 | 0.1600 | True | 1000 | 4082 | 3957 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.4318 | 0.2633 | 0.1685 | 0.1436 | 0.1942 | True | 862 | 1876 | 1751 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.3672 | 0.2090 | 0.1582 | 0.1394 | 0.1777 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.3969 | 0.2330 | 0.1639 | 0.1433 | 0.1852 | True | 1000 | 4082 | 3957 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.6438 | 0.6162 | 0.0276 | 0.0073 | 0.0485 | True | 874 | 2013 | 1915 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.5875 | 0.5349 | 0.0526 | 0.0368 | 0.0692 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.6144 | 0.5727 | 0.0417 | 0.0264 | 0.0578 | True | 1000 | 4219 | 4121 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.3060 | 0.1708 | 0.1353 | 0.1149 | 0.1558 | True | 874 | 2013 | 1915 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.2792 | 0.1482 | 0.1310 | 0.1135 | 0.1488 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.2920 | 0.1587 | 0.1333 | 0.1150 | 0.1519 | True | 1000 | 4219 | 4121 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.4034 | 0.2402 | 0.1632 | 0.1402 | 0.1865 | True | 874 | 2013 | 1915 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.3681 | 0.2085 | 0.1596 | 0.1406 | 0.1793 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.3849 | 0.2232 | 0.1617 | 0.1417 | 0.1822 | True | 1000 | 4219 | 4121 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.3506 | 0.1940 | 0.1566 | 0.1376 | 0.1762 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.5329 | 0.7473 | -0.2144 | -0.2377 | -0.1916 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 1.0222 | 1.0000 | 0.0222 | 0.0000 | 0.0588 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0083 | 0.0083 | 0.0000 | 0.0000 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.9403 | 0.9590 | -0.0188 | -0.0628 | 0.0189 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0060 | 0.0060 | 0.0000 | -0.0091 | 0.0084 | False | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.9169 | 0.9632 | -0.0463 | -0.0826 | -0.0046 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.1365 | 0.0164 | 0.1201 | 0.0854 | 0.1562 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.7145 | 0.9673 | -0.2528 | -0.2960 | -0.2100 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.3485 | 0.1121 | 0.2364 | 0.1831 | 0.2924 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.4626 | 0.8143 | -0.3517 | -0.4137 | -0.2914 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.6168 | 0.2935 | 0.3234 | 0.2687 | 0.3791 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.2416 | 0.5537 | -0.3121 | -0.3731 | -0.2545 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.8444 | 0.6684 | 0.1760 | 0.1345 | 0.2191 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.1084 | 0.2508 | -0.1424 | -0.1768 | -0.1095 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 26.4455 | 25.8310 | 27.0564 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 23.8095 | 23.2541 | 24.3662 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 38.3643 | 38.0132 | 38.7127 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 34.9099 | 34.4689 | 35.3382 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0746 | 0.0692 | 0.0802 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0231 | 0.0212 | 0.0253 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0209 | 0.0190 | 0.0230 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | psnr_in_capped100 | higher | 29.1524 | 28.4386 | 29.8602 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 25.0366 | 24.4570 | 25.6201 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 46.6491 | 46.3674 | 46.9332 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 43.7496 | 43.2599 | 44.2457 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0566 | 0.0520 | 0.0615 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0041 | 0.0037 | 0.0044 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0023 | 0.0021 | 0.0026 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 30.4145 | 29.6868 | 31.1204 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 25.9463 | 25.3416 | 26.5645 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 47.0335 | 46.7508 | 47.3191 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 44.1167 | 43.5991 | 44.6450 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0503 | 0.0457 | 0.0551 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0036 | 0.0033 | 0.0040 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0021 | 0.0019 | 0.0024 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.6516 | 0.6178 | 0.6852 | 784 | 1751 | 0.0000 |
| C0 | testr_det_R | 0.5172 | 0.4874 | 0.5477 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.5767 | 0.5492 | 0.6042 | 1000 | 3957 | 0.0000 |
| C0 | testr_e2e_none_P | 0.1913 | 0.1667 | 0.2171 | 784 | 1751 | 0.0000 |
| C0 | testr_e2e_none_R | 0.1519 | 0.1320 | 0.1729 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.1693 | 0.1474 | 0.1920 | 1000 | 3957 | 0.0000 |
| C0 | testr_e2e_full_P | 0.2633 | 0.2349 | 0.2932 | 784 | 1751 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2090 | 0.1854 | 0.2338 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.2330 | 0.2078 | 0.2594 | 1000 | 3957 | 0.0000 |
| C0 | abcnetv2_det_P | 0.6162 | 0.5807 | 0.6507 | 806 | 1915 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5349 | 0.5047 | 0.5646 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.5727 | 0.5438 | 0.6003 | 1000 | 4121 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.1708 | 0.1477 | 0.1949 | 806 | 1915 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.1482 | 0.1282 | 0.1690 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.1587 | 0.1376 | 0.1805 | 1000 | 4121 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.2402 | 0.2128 | 0.2693 | 806 | 1915 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2085 | 0.1850 | 0.2331 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.2232 | 0.1984 | 0.2491 | 1000 | 4121 | 0.0000 |
| C0 | crop_acc_all | 0.1940 | 0.1715 | 0.2179 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.7473 | 0.7194 | 0.7746 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 1.0000 | 0.9286 | 1.0834 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9590 | 0.9320 | 0.9852 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0157 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9632 | 0.9442 | 0.9841 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0164 | 0.0053 | 0.0304 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9673 | 0.9399 | 0.9986 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.1121 | 0.0672 | 0.1632 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.8143 | 0.7461 | 0.8846 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.2935 | 0.2366 | 0.3522 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.5537 | 0.4884 | 0.6216 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.6684 | 0.6154 | 0.7198 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.2508 | 0.2019 | 0.3010 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.6642 | 0.6316 | 0.6967 | 847 | 1876 | 0.0000 |
| C1 | testr_det_R | 0.5648 | 0.5356 | 0.5944 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.6105 | 0.5837 | 0.6376 | 1000 | 4082 | 0.0000 |
| C1 | testr_e2e_none_P | 0.3369 | 0.3077 | 0.3668 | 847 | 1876 | 0.0000 |
| C1 | testr_e2e_none_R | 0.2865 | 0.2604 | 0.3136 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.3097 | 0.2830 | 0.3371 | 1000 | 4082 | 0.0000 |
| C1 | testr_e2e_full_P | 0.4318 | 0.4005 | 0.4636 | 847 | 1876 | 0.0000 |
| C1 | testr_e2e_full_R | 0.3672 | 0.3386 | 0.3963 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.3969 | 0.3687 | 0.4255 | 1000 | 4082 | 0.0000 |
| C1 | abcnetv2_det_P | 0.6438 | 0.6091 | 0.6782 | 864 | 2013 | 0.0000 |
| C1 | abcnetv2_det_R | 0.5875 | 0.5582 | 0.6173 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.6144 | 0.5864 | 0.6419 | 1000 | 4219 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.3060 | 0.2772 | 0.3362 | 864 | 2013 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.2792 | 0.2529 | 0.3065 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.2920 | 0.2655 | 0.3198 | 1000 | 4219 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.4034 | 0.3718 | 0.4351 | 864 | 2013 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.3681 | 0.3387 | 0.3976 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.3849 | 0.3559 | 0.4140 | 1000 | 4219 | 0.0000 |
| C1 | crop_acc_all | 0.3506 | 0.3219 | 0.3808 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.5329 | 0.5016 | 0.5638 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 1.0222 | 0.9355 | 1.1053 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.9403 | 0.8991 | 0.9783 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0147 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.9169 | 0.8784 | 0.9612 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.1365 | 0.1016 | 0.1736 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.7145 | 0.6699 | 0.7601 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.3485 | 0.2834 | 0.4149 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.4626 | 0.3992 | 0.5263 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.6168 | 0.5548 | 0.6755 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.2416 | 0.1910 | 0.2977 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.8444 | 0.8060 | 0.8819 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.1084 | 0.0734 | 0.1483 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.6868 | 0.6549 | 0.7187 | 812 | 1769 | 0.0000 |
| C4 | testr_det_R | 0.5508 | 0.5215 | 0.5806 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.6113 | 0.5851 | 0.6373 | 1000 | 3975 | 0.0000 |
| C4 | testr_e2e_none_P | 0.3171 | 0.2880 | 0.3475 | 812 | 1769 | 0.0000 |
| C4 | testr_e2e_none_R | 0.2543 | 0.2300 | 0.2796 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.2823 | 0.2566 | 0.3085 | 1000 | 3975 | 0.0000 |
| C4 | testr_e2e_full_P | 0.4178 | 0.3845 | 0.4516 | 812 | 1769 | 0.0000 |
| C4 | testr_e2e_full_R | 0.3350 | 0.3075 | 0.3639 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.3718 | 0.3434 | 0.4013 | 1000 | 3975 | 0.0000 |
| C4 | abcnetv2_det_P | 0.6467 | 0.6109 | 0.6811 | 838 | 1916 | 0.0000 |
| C4 | abcnetv2_det_R | 0.5617 | 0.5325 | 0.5910 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.6012 | 0.5736 | 0.6283 | 1000 | 4122 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.2902 | 0.2610 | 0.3202 | 838 | 1916 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.2520 | 0.2277 | 0.2775 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.2698 | 0.2440 | 0.2961 | 1000 | 4122 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.3773 | 0.3444 | 0.4111 | 838 | 1916 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.3277 | 0.3000 | 0.3563 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.3508 | 0.3220 | 0.3805 | 1000 | 4122 | 0.0000 |
| C4 | crop_acc_all | 0.3145 | 0.2870 | 0.3429 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.5795 | 0.5469 | 0.6113 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 1.0667 | 0.9583 | 1.2353 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9727 | 0.9115 | 1.0448 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0154 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9520 | 0.9181 | 0.9919 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.0954 | 0.0683 | 0.1252 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.8024 | 0.7583 | 0.8475 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.3061 | 0.2476 | 0.3664 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.4873 | 0.4244 | 0.5517 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.5462 | 0.4820 | 0.6077 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.2865 | 0.2326 | 0.3436 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8112 | 0.7688 | 0.8523 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.1228 | 0.0870 | 0.1635 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.6667 | 0.6336 | 0.6997 | 805 | 1767 | 0.0000 |
| C5 | testr_det_R | 0.5340 | 0.5043 | 0.5641 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.5930 | 0.5654 | 0.6201 | 1000 | 3973 | 0.0000 |
| C5 | testr_e2e_none_P | 0.2332 | 0.2073 | 0.2605 | 805 | 1767 | 0.0000 |
| C5 | testr_e2e_none_R | 0.1868 | 0.1654 | 0.2096 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2074 | 0.1844 | 0.2315 | 1000 | 3973 | 0.0000 |
| C5 | testr_e2e_full_P | 0.3220 | 0.2917 | 0.3541 | 805 | 1767 | 0.0000 |
| C5 | testr_e2e_full_R | 0.2579 | 0.2325 | 0.2845 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.2864 | 0.2598 | 0.3143 | 1000 | 3973 | 0.0000 |
| C5 | abcnetv2_det_P | 0.6415 | 0.6072 | 0.6750 | 831 | 1905 | 0.0000 |
| C5 | abcnetv2_det_R | 0.5539 | 0.5243 | 0.5838 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.5945 | 0.5669 | 0.6214 | 1000 | 4111 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.2089 | 0.1837 | 0.2355 | 831 | 1905 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.1804 | 0.1591 | 0.2031 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.1936 | 0.1712 | 0.2173 | 1000 | 4111 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.2929 | 0.2629 | 0.3246 | 831 | 1905 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.2529 | 0.2272 | 0.2800 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.2715 | 0.2446 | 0.2992 | 1000 | 4111 | 0.0000 |
| C5 | crop_acc_all | 0.2379 | 0.2125 | 0.2644 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.6800 | 0.6490 | 0.7108 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 1.0000 | 0.9000 | 1.0952 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 1.0017 | 0.9383 | 1.0855 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0098 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9732 | 0.9426 | 1.0093 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.0345 | 0.0194 | 0.0517 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.9017 | 0.8676 | 0.9371 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.1788 | 0.1296 | 0.2340 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.6815 | 0.6126 | 0.7469 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.4076 | 0.3448 | 0.4721 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.4359 | 0.3705 | 0.5044 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.7245 | 0.6735 | 0.7750 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.1873 | 0.1440 | 0.2343 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0032 | 0.0006 | 0.0070 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0032 | 0.0006 | 0.0070 |
| reads the true string | C5 | 0.1415 | 0.1145 | 0.1707 |
| reads the true string | C4 | 0.2481 | 0.2162 | 0.2827 |
| reads the true string | C5-C4 | -0.1066 | -0.1258 | -0.0886 |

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
