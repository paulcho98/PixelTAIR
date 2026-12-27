# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run fa2255d35ab64634bf4b84c199a70f4b

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.6940 | 0.8698 | -0.1758 | -0.2063 | -0.1456 | True | 944 | 2059 | 868 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.6478 | 0.3422 | 0.3055 | 0.2778 | 0.3336 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.6701 | 0.4912 | 0.1789 | 0.1520 | 0.2057 | True | 1000 | 4265 | 3074 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.5357 | 0.5357 | -0.0000 | -0.0415 | 0.0420 | False | 944 | 2059 | 868 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.5000 | 0.2108 | 0.2892 | 0.2633 | 0.3154 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.5172 | 0.3025 | 0.2147 | 0.1874 | 0.2422 | True | 1000 | 4265 | 3074 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.6129 | 0.6866 | -0.0737 | -0.1119 | -0.0354 | True | 944 | 2059 | 868 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.5721 | 0.2702 | 0.3019 | 0.2756 | 0.3290 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.5918 | 0.3878 | 0.2040 | 0.1774 | 0.2312 | True | 1000 | 4265 | 3074 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.6987 | 0.8605 | -0.1618 | -0.1944 | -0.1274 | True | 948 | 2071 | 889 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6559 | 0.3468 | 0.3092 | 0.2821 | 0.3367 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.6766 | 0.4943 | 0.1823 | 0.1565 | 0.2093 | True | 1000 | 4277 | 3095 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.5273 | 0.5197 | 0.0076 | -0.0330 | 0.0488 | False | 948 | 2071 | 889 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.4950 | 0.2094 | 0.2856 | 0.2618 | 0.3102 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.5106 | 0.2985 | 0.2121 | 0.1875 | 0.2376 | True | 1000 | 4277 | 3095 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.6050 | 0.6952 | -0.0901 | -0.1284 | -0.0519 | True | 948 | 2071 | 889 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.5680 | 0.2801 | 0.2879 | 0.2631 | 0.3141 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.5859 | 0.3994 | 0.1866 | 0.1617 | 0.2124 | True | 1000 | 4277 | 3095 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.6125 | 0.2979 | 0.3145 | 0.2885 | 0.3419 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.3151 | 0.6313 | -0.3162 | -0.3441 | -0.2892 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 1.0000 | 1.0222 | -0.0222 | -0.3000 | 0.1482 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0583 | 0.0000 | 0.0583 | 0.0164 | 0.1120 | True | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.9181 | 1.0375 | -0.1195 | -0.2341 | 0.0067 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.1935 | 0.0060 | 0.1875 | 0.1396 | 0.2410 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.6905 | 1.0201 | -0.3296 | -0.4030 | -0.2601 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.5230 | 0.0609 | 0.4622 | 0.4103 | 0.5147 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.3792 | 0.8906 | -0.5114 | -0.5640 | -0.4597 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.7394 | 0.2848 | 0.4545 | 0.3916 | 0.5210 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.1671 | 0.5487 | -0.3815 | -0.4391 | -0.3264 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.8723 | 0.5082 | 0.3641 | 0.3062 | 0.4244 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.0819 | 0.3180 | -0.2362 | -0.2848 | -0.1905 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9464 | 0.8291 | 0.1173 | 0.0833 | 0.1530 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0423 | 0.1094 | -0.0671 | -0.0942 | -0.0427 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 24.4732 | 23.9307 | 25.0244 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 24.1016 | 23.5556 | 24.6542 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 37.4279 | 37.1104 | 37.7489 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 34.8901 | 34.5969 | 35.1892 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.2765 | 0.2585 | 0.2952 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0271 | 0.0256 | 0.0287 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0217 | 0.0204 | 0.0232 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8698 | 0.8441 | 0.8948 | 548 | 868 | 0.0000 |
| C0 | testr_det_R | 0.3422 | 0.3124 | 0.3731 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.4912 | 0.4587 | 0.5236 | 1000 | 3074 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5357 | 0.4961 | 0.5750 | 548 | 868 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2108 | 0.1876 | 0.2357 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.3025 | 0.2738 | 0.3322 | 1000 | 3074 | 0.0000 |
| C0 | testr_e2e_full_P | 0.6866 | 0.6502 | 0.7216 | 548 | 868 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2702 | 0.2438 | 0.2976 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3878 | 0.3568 | 0.4187 | 1000 | 3074 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8605 | 0.8233 | 0.8933 | 561 | 889 | 0.0000 |
| C0 | abcnetv2_det_R | 0.3468 | 0.3177 | 0.3769 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.4943 | 0.4620 | 0.5262 | 1000 | 3095 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5197 | 0.4776 | 0.5613 | 561 | 889 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2094 | 0.1866 | 0.2336 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2985 | 0.2700 | 0.3275 | 1000 | 3095 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.6952 | 0.6545 | 0.7343 | 561 | 889 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2801 | 0.2539 | 0.3077 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3994 | 0.3686 | 0.4307 | 1000 | 3095 | 0.0000 |
| C0 | crop_acc_all | 0.2979 | 0.2711 | 0.3261 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6313 | 0.5990 | 0.6630 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 1.0222 | 0.8919 | 1.2454 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0375 | 0.9630 | 1.1222 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0158 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.0201 | 0.9859 | 1.0574 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0609 | 0.0366 | 0.0906 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8906 | 0.8520 | 0.9311 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2848 | 0.2262 | 0.3473 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5487 | 0.4855 | 0.6118 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5082 | 0.4428 | 0.5730 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3180 | 0.2614 | 0.3768 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8291 | 0.7892 | 0.8677 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.1094 | 0.0761 | 0.1465 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.6940 | 0.6677 | 0.7196 | 942 | 2059 | 0.0000 |
| C1 | testr_det_R | 0.6478 | 0.6166 | 0.6800 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.6701 | 0.6458 | 0.6948 | 1000 | 4265 | 0.0000 |
| C1 | testr_e2e_none_P | 0.5357 | 0.5089 | 0.5624 | 942 | 2059 | 0.0000 |
| C1 | testr_e2e_none_R | 0.5000 | 0.4702 | 0.5311 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.5172 | 0.4909 | 0.5433 | 1000 | 4265 | 0.0000 |
| C1 | testr_e2e_full_P | 0.6129 | 0.5860 | 0.6392 | 942 | 2059 | 0.0000 |
| C1 | testr_e2e_full_R | 0.5721 | 0.5409 | 0.6043 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.5918 | 0.5659 | 0.6178 | 1000 | 4265 | 0.0000 |
| C1 | abcnetv2_det_P | 0.6987 | 0.6732 | 0.7246 | 948 | 2071 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6559 | 0.6243 | 0.6885 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.6766 | 0.6524 | 0.7014 | 1000 | 4277 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.5273 | 0.5007 | 0.5548 | 948 | 2071 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.4950 | 0.4641 | 0.5269 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.5106 | 0.4839 | 0.5376 | 1000 | 4277 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.6050 | 0.5788 | 0.6316 | 948 | 2071 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.5680 | 0.5363 | 0.6006 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.5859 | 0.5600 | 0.6121 | 1000 | 4277 | 0.0000 |
| C1 | crop_acc_all | 0.6125 | 0.5802 | 0.6453 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.3151 | 0.2823 | 0.3476 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 1.0000 | 0.8889 | 1.1538 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0583 | 0.0164 | 0.1120 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.9181 | 0.8250 | 1.0245 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.1935 | 0.1447 | 0.2471 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.6905 | 0.6207 | 0.7579 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.5230 | 0.4706 | 0.5747 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.3792 | 0.3294 | 0.4305 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.7394 | 0.6760 | 0.8000 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.1671 | 0.1190 | 0.2191 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.8723 | 0.8272 | 0.9136 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.0819 | 0.0482 | 0.1207 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9464 | 0.9227 | 0.9678 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0423 | 0.0193 | 0.0709 | 323 | 1938 | 0.0000 |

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
