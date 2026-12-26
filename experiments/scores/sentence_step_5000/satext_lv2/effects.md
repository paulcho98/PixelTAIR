# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run d6d83f1ac6324bbbb1994879f0113c3c

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.8024 | 0.8078 | -0.0054 | -0.0276 | 0.0172 | False | 909 | 1827 | 1623 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.6646 | 0.5943 | 0.0703 | 0.0545 | 0.0871 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7270 | 0.6848 | 0.0422 | 0.0270 | 0.0580 | True | 1000 | 4033 | 3829 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.4455 | 0.2964 | 0.1492 | 0.1248 | 0.1736 | True | 909 | 1827 | 1623 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.3690 | 0.2180 | 0.1510 | 0.1334 | 0.1690 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.4037 | 0.2512 | 0.1524 | 0.1329 | 0.1720 | True | 1000 | 4033 | 3829 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.5676 | 0.4011 | 0.1665 | 0.1398 | 0.1933 | True | 909 | 1827 | 1623 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.4701 | 0.2951 | 0.1750 | 0.1564 | 0.1939 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.5143 | 0.3400 | 0.1742 | 0.1534 | 0.1949 | True | 1000 | 4033 | 3829 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7925 | 0.7794 | 0.0130 | -0.0063 | 0.0315 | False | 920 | 1937 | 1750 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6958 | 0.6183 | 0.0775 | 0.0603 | 0.0956 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7410 | 0.6896 | 0.0514 | 0.0357 | 0.0674 | True | 1000 | 4143 | 3956 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.4228 | 0.2737 | 0.1491 | 0.1268 | 0.1714 | True | 920 | 1937 | 1750 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.3713 | 0.2171 | 0.1541 | 0.1366 | 0.1726 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.3954 | 0.2422 | 0.1532 | 0.1342 | 0.1725 | True | 1000 | 4143 | 3956 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.5312 | 0.3714 | 0.1598 | 0.1337 | 0.1852 | True | 920 | 1937 | 1750 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.4665 | 0.2947 | 0.1718 | 0.1522 | 0.1919 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.4967 | 0.3286 | 0.1681 | 0.1464 | 0.1895 | True | 1000 | 4143 | 3956 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.4693 | 0.2776 | 0.1917 | 0.1719 | 0.2124 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.4119 | 0.6181 | -0.2062 | -0.2281 | -0.1853 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 0.9556 | 0.9333 | 0.0222 | 0.0000 | 0.0588 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0167 | 0.0000 | 0.0167 | 0.0000 | 0.0435 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.8993 | 0.9249 | -0.0256 | -0.0841 | 0.0282 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0625 | 0.0000 | 0.0625 | 0.0334 | 0.0942 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.8093 | 0.9554 | -0.1461 | -0.1880 | -0.1063 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.2812 | 0.0493 | 0.2319 | 0.1909 | 0.2758 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.5564 | 0.8582 | -0.3018 | -0.3473 | -0.2565 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.5636 | 0.2333 | 0.3303 | 0.2736 | 0.3900 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.2769 | 0.5931 | -0.3163 | -0.3690 | -0.2665 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.7446 | 0.4755 | 0.2690 | 0.2183 | 0.3241 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.1440 | 0.3447 | -0.2007 | -0.2460 | -0.1586 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9235 | 0.8138 | 0.1097 | 0.0756 | 0.1454 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0464 | 0.1130 | -0.0666 | -0.0900 | -0.0448 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 26.7586 | 26.1211 | 27.3902 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 24.8148 | 24.2036 | 25.4155 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 40.4373 | 40.1071 | 40.7609 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 37.3481 | 36.9582 | 37.7496 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0595 | 0.0549 | 0.0643 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0147 | 0.0134 | 0.0161 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0129 | 0.0117 | 0.0143 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8078 | 0.7856 | 0.8294 | 819 | 1623 | 0.0000 |
| C0 | testr_det_R | 0.5943 | 0.5655 | 0.6238 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6848 | 0.6614 | 0.7080 | 1000 | 3829 | 0.0000 |
| C0 | testr_e2e_none_P | 0.2964 | 0.2682 | 0.3245 | 819 | 1623 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2180 | 0.1954 | 0.2419 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2512 | 0.2265 | 0.2765 | 1000 | 3829 | 0.0000 |
| C0 | testr_e2e_full_P | 0.4011 | 0.3700 | 0.4330 | 819 | 1623 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2951 | 0.2690 | 0.3224 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3400 | 0.3123 | 0.3689 | 1000 | 3829 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7794 | 0.7541 | 0.8040 | 833 | 1750 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6183 | 0.5894 | 0.6476 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6896 | 0.6651 | 0.7136 | 1000 | 3956 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2737 | 0.2471 | 0.3007 | 833 | 1750 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2171 | 0.1950 | 0.2406 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2422 | 0.2182 | 0.2666 | 1000 | 3956 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.3714 | 0.3414 | 0.4024 | 833 | 1750 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2947 | 0.2685 | 0.3217 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3286 | 0.3015 | 0.3569 | 1000 | 3956 | 0.0000 |
| C0 | crop_acc_all | 0.2776 | 0.2523 | 0.3041 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6181 | 0.5887 | 0.6467 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9333 | 0.8621 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9249 | 0.8977 | 0.9556 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0000 | 0.0000 | 0.0000 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9554 | 0.9266 | 0.9898 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0493 | 0.0309 | 0.0705 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8582 | 0.8280 | 0.8885 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2333 | 0.1793 | 0.2901 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5931 | 0.5304 | 0.6558 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.4755 | 0.4101 | 0.5408 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3447 | 0.2866 | 0.4052 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8138 | 0.7717 | 0.8548 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.1130 | 0.0817 | 0.1472 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.8024 | 0.7792 | 0.8248 | 896 | 1827 | 0.0000 |
| C1 | testr_det_R | 0.6646 | 0.6369 | 0.6928 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.7270 | 0.7048 | 0.7495 | 1000 | 4033 | 0.0000 |
| C1 | testr_e2e_none_P | 0.4455 | 0.4161 | 0.4756 | 896 | 1827 | 0.0000 |
| C1 | testr_e2e_none_R | 0.3690 | 0.3412 | 0.3977 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.4037 | 0.3756 | 0.4324 | 1000 | 4033 | 0.0000 |
| C1 | testr_e2e_full_P | 0.5676 | 0.5377 | 0.5970 | 896 | 1827 | 0.0000 |
| C1 | testr_e2e_full_R | 0.4701 | 0.4403 | 0.5000 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.5143 | 0.4854 | 0.5427 | 1000 | 4033 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7925 | 0.7680 | 0.8155 | 915 | 1937 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6958 | 0.6693 | 0.7228 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7410 | 0.7186 | 0.7631 | 1000 | 4143 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.4228 | 0.3942 | 0.4526 | 915 | 1937 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.3713 | 0.3437 | 0.3999 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.3954 | 0.3681 | 0.4236 | 1000 | 4143 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.5312 | 0.5005 | 0.5618 | 915 | 1937 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.4665 | 0.4361 | 0.4971 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.4967 | 0.4672 | 0.5263 | 1000 | 4143 | 0.0000 |
| C1 | crop_acc_all | 0.4693 | 0.4392 | 0.5005 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.4119 | 0.3810 | 0.4419 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 0.9556 | 0.9048 | 1.0000 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0167 | 0.0000 | 0.0435 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.8993 | 0.8508 | 0.9518 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.0625 | 0.0334 | 0.0942 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.8093 | 0.7670 | 0.8498 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.2812 | 0.2353 | 0.3282 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.5564 | 0.5038 | 0.6100 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.5636 | 0.4966 | 0.6311 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.2769 | 0.2247 | 0.3311 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.7446 | 0.6887 | 0.7978 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.1440 | 0.1031 | 0.1888 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9235 | 0.8957 | 0.9487 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0464 | 0.0249 | 0.0724 | 323 | 1938 | 0.0000 |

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
