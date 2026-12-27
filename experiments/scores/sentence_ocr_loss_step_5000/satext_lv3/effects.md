# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953, accepted because of --weights-sha256**

Dataset: satext, level 3, 1000 images

Weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 09adb0dd04c12e7fde2f5949fff612928fd0471ce0b2f3bdad47280d407cd21d (/work/pixeltair_runs/manifests/satext_test_lv3.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 1c86d9e436ff401091f60a001ef3259a

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.5891 | 0.8602 | -0.2711 | -0.3058 | -0.2368 | True | 953 | 2171 | 644 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.5798 | 0.2511 | 0.3286 | 0.3006 | 0.3576 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.5844 | 0.3888 | 0.1956 | 0.1666 | 0.2245 | True | 1000 | 4377 | 2850 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.4574 | 0.5326 | -0.0752 | -0.1200 | -0.0297 | True | 953 | 2171 | 644 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.4501 | 0.1555 | 0.2947 | 0.2692 | 0.3214 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.4537 | 0.2407 | 0.2130 | 0.1861 | 0.2412 | True | 1000 | 4377 | 2850 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.5260 | 0.6832 | -0.1572 | -0.2012 | -0.1149 | True | 953 | 2171 | 644 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.5177 | 0.1995 | 0.3182 | 0.2905 | 0.3464 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.5218 | 0.3088 | 0.2130 | 0.1843 | 0.2421 | True | 1000 | 4377 | 2850 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.6014 | 0.8622 | -0.2608 | -0.2959 | -0.2257 | True | 955 | 2150 | 617 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.5861 | 0.2412 | 0.3450 | 0.3174 | 0.3727 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.5937 | 0.3769 | 0.2168 | 0.1878 | 0.2461 | True | 1000 | 4356 | 2823 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.4540 | 0.5397 | -0.0858 | -0.1304 | -0.0397 | True | 955 | 2150 | 617 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.4424 | 0.1510 | 0.2915 | 0.2658 | 0.3176 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.4481 | 0.2359 | 0.2122 | 0.1856 | 0.2397 | True | 1000 | 4356 | 2823 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.5214 | 0.6888 | -0.1674 | -0.2088 | -0.1236 | True | 955 | 2150 | 617 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.5082 | 0.1927 | 0.3155 | 0.2879 | 0.3431 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.5147 | 0.3011 | 0.2136 | 0.1851 | 0.2427 | True | 1000 | 4356 | 2823 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.5363 | 0.2129 | 0.3233 | 0.2960 | 0.3519 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.3786 | 0.7445 | -0.3659 | -0.3974 | -0.3349 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 0.9778 | 0.9778 | 0.0000 | -0.1429 | 0.1026 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0583 | 0.0083 | 0.0500 | 0.0000 | 0.1045 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.9283 | 0.9983 | -0.0700 | -0.1662 | 0.0246 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.1310 | 0.0030 | 0.1280 | 0.0897 | 0.1731 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.7529 | 1.0139 | -0.2610 | -0.3369 | -0.1936 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.4046 | 0.0197 | 0.3849 | 0.3278 | 0.4452 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.4726 | 0.9975 | -0.5250 | -0.5897 | -0.4606 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.6121 | 0.1394 | 0.4727 | 0.4047 | 0.5436 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.2667 | 0.7636 | -0.4969 | -0.5678 | -0.4275 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.7989 | 0.3478 | 0.4511 | 0.3914 | 0.5098 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.1272 | 0.4941 | -0.3669 | -0.4202 | -0.3162 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9388 | 0.6964 | 0.2423 | 0.1975 | 0.2902 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0604 | 0.2337 | -0.1734 | -0.2191 | -0.1258 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 23.2565 | 22.7501 | 23.7642 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 22.6715 | 22.1432 | 23.2079 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 34.9031 | 34.5780 | 35.2224 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 32.3777 | 32.0827 | 32.6804 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.3893 | 0.3687 | 0.4107 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0464 | 0.0439 | 0.0492 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0390 | 0.0366 | 0.0416 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8602 | 0.8305 | 0.8889 | 438 | 644 | 0.0000 |
| C0 | testr_det_R | 0.2511 | 0.2249 | 0.2790 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.3888 | 0.3556 | 0.4224 | 1000 | 2850 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5326 | 0.4888 | 0.5759 | 438 | 644 | 0.0000 |
| C0 | testr_e2e_none_R | 0.1555 | 0.1350 | 0.1774 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2407 | 0.2125 | 0.2694 | 1000 | 2850 | 0.0000 |
| C0 | testr_e2e_full_P | 0.6832 | 0.6426 | 0.7233 | 438 | 644 | 0.0000 |
| C0 | testr_e2e_full_R | 0.1995 | 0.1756 | 0.2244 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3088 | 0.2775 | 0.3405 | 1000 | 2850 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8622 | 0.8281 | 0.8931 | 434 | 617 | 0.0000 |
| C0 | abcnetv2_det_R | 0.2412 | 0.2154 | 0.2685 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.3769 | 0.3435 | 0.4106 | 1000 | 2823 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5397 | 0.4934 | 0.5836 | 434 | 617 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.1510 | 0.1307 | 0.1721 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2359 | 0.2078 | 0.2645 | 1000 | 2823 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.6888 | 0.6449 | 0.7308 | 434 | 617 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.1927 | 0.1692 | 0.2174 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3011 | 0.2692 | 0.3331 | 1000 | 2823 | 0.0000 |
| C0 | crop_acc_all | 0.2129 | 0.1887 | 0.2385 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.7445 | 0.7140 | 0.7737 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.9412 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0286 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9983 | 0.9491 | 1.0728 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0099 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.0139 | 0.9793 | 1.0547 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0197 | 0.0067 | 0.0370 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9975 | 0.9616 | 1.0350 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.1394 | 0.0881 | 0.1988 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7636 | 0.6919 | 0.8370 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.3478 | 0.2888 | 0.4083 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.4941 | 0.4320 | 0.5588 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.6964 | 0.6447 | 0.7456 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.2337 | 0.1847 | 0.2838 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.5891 | 0.5612 | 0.6176 | 949 | 2171 | 0.0000 |
| C1 | testr_det_R | 0.5798 | 0.5464 | 0.6132 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.5844 | 0.5579 | 0.6109 | 1000 | 4377 | 0.0000 |
| C1 | testr_e2e_none_P | 0.4574 | 0.4291 | 0.4862 | 949 | 2171 | 0.0000 |
| C1 | testr_e2e_none_R | 0.4501 | 0.4192 | 0.4817 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.4537 | 0.4268 | 0.4815 | 1000 | 4377 | 0.0000 |
| C1 | testr_e2e_full_P | 0.5260 | 0.4972 | 0.5549 | 949 | 2171 | 0.0000 |
| C1 | testr_e2e_full_R | 0.5177 | 0.4850 | 0.5514 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.5218 | 0.4944 | 0.5497 | 1000 | 4377 | 0.0000 |
| C1 | abcnetv2_det_P | 0.6014 | 0.5735 | 0.6293 | 955 | 2150 | 0.0000 |
| C1 | abcnetv2_det_R | 0.5861 | 0.5532 | 0.6185 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.5937 | 0.5675 | 0.6199 | 1000 | 4356 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.4540 | 0.4262 | 0.4824 | 955 | 2150 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.4424 | 0.4107 | 0.4744 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.4481 | 0.4206 | 0.4758 | 1000 | 4356 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.5214 | 0.4928 | 0.5508 | 955 | 2150 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.5082 | 0.4748 | 0.5422 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.5147 | 0.4867 | 0.5433 | 1000 | 4356 | 0.0000 |
| C1 | crop_acc_all | 0.5363 | 0.5025 | 0.5706 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.3786 | 0.3439 | 0.4129 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 0.9778 | 0.8500 | 1.0811 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0583 | 0.0167 | 0.1121 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.9283 | 0.8594 | 1.0083 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.1310 | 0.0927 | 0.1761 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.7529 | 0.6916 | 0.8071 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.4046 | 0.3489 | 0.4639 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.4726 | 0.4174 | 0.5281 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.6121 | 0.5449 | 0.6785 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.2667 | 0.2098 | 0.3266 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.7989 | 0.7452 | 0.8470 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.1272 | 0.0887 | 0.1717 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9388 | 0.9148 | 0.9613 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0604 | 0.0270 | 0.1016 | 323 | 1938 | 0.0000 |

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
