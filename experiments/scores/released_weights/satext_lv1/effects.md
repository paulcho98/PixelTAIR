# Effects

Dataset: satext, level 1, 1000 images

Weights: f99dcd6323767eb1deecfab031f2f58a4428a863aa201fdde9c6d9e17ef7c154 (released, /work/ScaleSR/weights/ScaleSR-LoRA/scalesr_v1.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run dab9f25cfb90477ba87b15a89079dcb6

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.8090 | 0.8072 | 0.0018 | -0.0162 | 0.0200 | False | 871 | 1749 | 1634 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.6414 | 0.5979 | 0.0435 | 0.0306 | 0.0570 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7155 | 0.6870 | 0.0286 | 0.0168 | 0.0409 | True | 1000 | 3955 | 3840 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.4408 | 0.3213 | 0.1195 | 0.0980 | 0.1427 | True | 871 | 1749 | 1634 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.3495 | 0.2380 | 0.1115 | 0.0960 | 0.1280 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.3899 | 0.2734 | 0.1164 | 0.0990 | 0.1352 | True | 1000 | 3955 | 3840 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.5643 | 0.4339 | 0.1304 | 0.1054 | 0.1560 | True | 871 | 1749 | 1634 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.4474 | 0.3214 | 0.1260 | 0.1087 | 0.1442 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.4991 | 0.3693 | 0.1298 | 0.1102 | 0.1503 | True | 1000 | 3955 | 3840 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7595 | 0.7525 | 0.0070 | -0.0100 | 0.0241 | False | 869 | 1929 | 1830 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6641 | 0.6242 | 0.0399 | 0.0273 | 0.0530 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7086 | 0.6824 | 0.0262 | 0.0140 | 0.0388 | True | 1000 | 4135 | 4036 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.4018 | 0.2885 | 0.1132 | 0.0935 | 0.1335 | True | 869 | 1929 | 1830 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.3513 | 0.2393 | 0.1120 | 0.0957 | 0.1287 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.3748 | 0.2616 | 0.1132 | 0.0956 | 0.1310 | True | 1000 | 4135 | 4036 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.5132 | 0.3880 | 0.1252 | 0.1035 | 0.1485 | True | 869 | 1929 | 1830 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.4488 | 0.3218 | 0.1269 | 0.1097 | 0.1454 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.4788 | 0.3518 | 0.1270 | 0.1084 | 0.1470 | True | 1000 | 4135 | 4036 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.4411 | 0.3039 | 0.1372 | 0.1187 | 0.1565 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.4335 | 0.5759 | -0.1424 | -0.1598 | -0.1253 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 1.0222 | 0.9111 | 0.1111 | 0.0000 | 0.2632 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0083 | -0.0083 | -0.0283 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.9096 | 0.9693 | -0.0597 | -0.1063 | -0.0155 | True | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0417 | 0.0119 | 0.0298 | 0.0090 | 0.0548 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.8383 | 0.9336 | -0.0954 | -0.1393 | -0.0566 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.2336 | 0.0658 | 0.1678 | 0.1272 | 0.2103 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.5838 | 0.8166 | -0.2327 | -0.2684 | -0.1986 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.5394 | 0.2636 | 0.2758 | 0.2222 | 0.3333 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.3028 | 0.5048 | -0.2020 | -0.2469 | -0.1557 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.7174 | 0.5408 | 0.1766 | 0.1347 | 0.2193 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.1632 | 0.2756 | -0.1124 | -0.1438 | -0.0838 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9107 | 0.8342 | 0.0765 | 0.0479 | 0.1070 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0526 | 0.0949 | -0.0423 | -0.0629 | -0.0242 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 29.5809 | 28.9457 | 30.2092 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 27.3490 | 26.7554 | 27.9289 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 42.3390 | 42.0291 | 42.6376 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 39.4495 | 39.0637 | 39.8389 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0365 | 0.0334 | 0.0399 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0085 | 0.0077 | 0.0094 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0075 | 0.0067 | 0.0083 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | psnr_in_capped100 | higher | 32.1565 | 31.4490 | 32.8318 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 28.8305 | 28.2239 | 29.4364 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 49.5162 | 49.2971 | 49.7331 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 47.8190 | 47.4707 | 48.1479 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0280 | 0.0253 | 0.0309 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0016 | 0.0015 | 0.0017 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0008 | 0.0007 | 0.0009 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 33.5890 | 32.8967 | 34.2690 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 30.0056 | 29.3521 | 30.6556 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 49.8064 | 49.5954 | 50.0148 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 48.0990 | 47.7579 | 48.4393 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0246 | 0.0219 | 0.0274 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0014 | 0.0013 | 0.0014 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0008 | 0.0007 | 0.0008 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8072 | 0.7810 | 0.8318 | 812 | 1634 | 0.0000 |
| C0 | testr_det_R | 0.5979 | 0.5685 | 0.6281 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6870 | 0.6619 | 0.7111 | 1000 | 3840 | 0.0000 |
| C0 | testr_e2e_none_P | 0.3213 | 0.2913 | 0.3521 | 812 | 1634 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2380 | 0.2141 | 0.2626 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2734 | 0.2473 | 0.3001 | 1000 | 3840 | 0.0000 |
| C0 | testr_e2e_full_P | 0.4339 | 0.4003 | 0.4679 | 812 | 1634 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3214 | 0.2941 | 0.3498 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3693 | 0.3400 | 0.3993 | 1000 | 3840 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7525 | 0.7214 | 0.7822 | 820 | 1830 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6242 | 0.5952 | 0.6532 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6824 | 0.6566 | 0.7078 | 1000 | 4036 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2885 | 0.2593 | 0.3183 | 820 | 1830 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2393 | 0.2146 | 0.2653 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2616 | 0.2356 | 0.2888 | 1000 | 4036 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.3880 | 0.3554 | 0.4214 | 820 | 1830 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3218 | 0.2943 | 0.3509 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3518 | 0.3228 | 0.3817 | 1000 | 4036 | 0.0000 |
| C0 | crop_acc_all | 0.3039 | 0.2759 | 0.3322 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5759 | 0.5473 | 0.6041 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9111 | 0.7692 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9693 | 0.9385 | 1.0065 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0119 | 0.0027 | 0.0252 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9336 | 0.9065 | 0.9674 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0658 | 0.0421 | 0.0934 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8166 | 0.7867 | 0.8461 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2636 | 0.2012 | 0.3282 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5048 | 0.4496 | 0.5597 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5408 | 0.4755 | 0.6051 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2756 | 0.2258 | 0.3262 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8342 | 0.7934 | 0.8734 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0949 | 0.0661 | 0.1258 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.8090 | 0.7842 | 0.8332 | 860 | 1749 | 0.0000 |
| C1 | testr_det_R | 0.6414 | 0.6108 | 0.6714 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.7155 | 0.6905 | 0.7403 | 1000 | 3955 | 0.0000 |
| C1 | testr_e2e_none_P | 0.4408 | 0.4105 | 0.4720 | 860 | 1749 | 0.0000 |
| C1 | testr_e2e_none_R | 0.3495 | 0.3227 | 0.3777 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.3899 | 0.3623 | 0.4185 | 1000 | 3955 | 0.0000 |
| C1 | testr_e2e_full_P | 0.5643 | 0.5333 | 0.5961 | 860 | 1749 | 0.0000 |
| C1 | testr_e2e_full_R | 0.4474 | 0.4180 | 0.4779 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.4991 | 0.4701 | 0.5287 | 1000 | 3955 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7595 | 0.7301 | 0.7881 | 863 | 1929 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6641 | 0.6345 | 0.6931 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7086 | 0.6832 | 0.7334 | 1000 | 4135 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.4018 | 0.3706 | 0.4329 | 863 | 1929 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.3513 | 0.3230 | 0.3803 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.3748 | 0.3460 | 0.4042 | 1000 | 4135 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.5132 | 0.4800 | 0.5472 | 863 | 1929 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.4488 | 0.4177 | 0.4806 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.4788 | 0.4481 | 0.5104 | 1000 | 4135 | 0.0000 |
| C1 | crop_acc_all | 0.4411 | 0.4104 | 0.4723 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.4335 | 0.4035 | 0.4633 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 1.0222 | 1.0000 | 1.0952 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.9096 | 0.8707 | 0.9508 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.0417 | 0.0155 | 0.0728 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.8383 | 0.8039 | 0.8700 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.2336 | 0.1864 | 0.2824 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.5838 | 0.5366 | 0.6292 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.5394 | 0.4749 | 0.6062 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.3028 | 0.2452 | 0.3645 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.7174 | 0.6604 | 0.7718 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.1632 | 0.1197 | 0.2122 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9107 | 0.8818 | 0.9377 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0526 | 0.0312 | 0.0777 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8342 | 0.8089 | 0.8580 | 850 | 1659 | 0.0000 |
| C4 | testr_det_R | 0.6274 | 0.5977 | 0.6577 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7162 | 0.6917 | 0.7406 | 1000 | 3865 | 0.0000 |
| C4 | testr_e2e_none_P | 0.4298 | 0.3983 | 0.4620 | 850 | 1659 | 0.0000 |
| C4 | testr_e2e_none_R | 0.3232 | 0.2968 | 0.3510 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3690 | 0.3415 | 0.3977 | 1000 | 3865 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5503 | 0.5175 | 0.5840 | 850 | 1659 | 0.0000 |
| C4 | testr_e2e_full_R | 0.4139 | 0.3848 | 0.4444 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.4724 | 0.4431 | 0.5027 | 1000 | 3865 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7818 | 0.7534 | 0.8098 | 848 | 1838 | 0.0000 |
| C4 | abcnetv2_det_R | 0.6514 | 0.6223 | 0.6809 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7107 | 0.6861 | 0.7355 | 1000 | 4044 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.3852 | 0.3543 | 0.4173 | 848 | 1838 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.3209 | 0.2937 | 0.3496 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3501 | 0.3220 | 0.3795 | 1000 | 4044 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.5060 | 0.4728 | 0.5403 | 848 | 1838 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.4216 | 0.3918 | 0.4523 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4599 | 0.4303 | 0.4909 | 1000 | 4044 | 0.0000 |
| C4 | crop_acc_all | 0.4115 | 0.3818 | 0.4426 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.4546 | 0.4255 | 0.4834 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9333 | 0.8393 | 1.0541 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9420 | 0.8899 | 1.0119 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0208 | 0.0066 | 0.0382 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.8728 | 0.8470 | 0.8979 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1891 | 0.1515 | 0.2293 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.6221 | 0.5830 | 0.6598 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4818 | 0.4182 | 0.5463 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3129 | 0.2631 | 0.3648 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.7011 | 0.6401 | 0.7608 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1711 | 0.1290 | 0.2155 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8954 | 0.8640 | 0.9252 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0552 | 0.0339 | 0.0793 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.8187 | 0.7934 | 0.8429 | 845 | 1655 | 0.0000 |
| C5 | testr_det_R | 0.6142 | 0.5845 | 0.6440 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.7019 | 0.6777 | 0.7261 | 1000 | 3861 | 0.0000 |
| C5 | testr_e2e_none_P | 0.3650 | 0.3338 | 0.3965 | 845 | 1655 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2738 | 0.2482 | 0.2999 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.3129 | 0.2854 | 0.3404 | 1000 | 3861 | 0.0000 |
| C5 | testr_e2e_full_P | 0.4798 | 0.4466 | 0.5131 | 845 | 1655 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3599 | 0.3311 | 0.3895 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.4113 | 0.3815 | 0.4416 | 1000 | 3861 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7662 | 0.7368 | 0.7948 | 840 | 1826 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6342 | 0.6044 | 0.6643 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.6939 | 0.6683 | 0.7194 | 1000 | 4032 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.3253 | 0.2957 | 0.3563 | 840 | 1826 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2693 | 0.2435 | 0.2959 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2946 | 0.2677 | 0.3221 | 1000 | 4032 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.4348 | 0.4013 | 0.4698 | 840 | 1826 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3599 | 0.3312 | 0.3901 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3938 | 0.3642 | 0.4248 | 1000 | 4032 | 0.0000 |
| C5 | crop_acc_all | 0.3464 | 0.3174 | 0.3763 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5326 | 0.5028 | 0.5624 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 0.8889 | 0.7632 | 1.0000 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9727 | 0.9289 | 1.0357 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0119 | 0.0027 | 0.0254 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9080 | 0.8857 | 0.9298 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1020 | 0.0728 | 0.1348 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.7605 | 0.7260 | 0.7954 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3576 | 0.2931 | 0.4252 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.4316 | 0.3773 | 0.4857 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.6087 | 0.5446 | 0.6718 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2283 | 0.1796 | 0.2787 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8699 | 0.8320 | 0.9054 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.0733 | 0.0465 | 0.1023 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0019 | 0.0000 | 0.0045 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0019 | 0.0000 | 0.0045 |
| reads the true string | C5 | 0.2603 | 0.2267 | 0.2965 |
| reads the true string | C4 | 0.3508 | 0.3139 | 0.3891 |
| reads the true string | C5-C4 | -0.0904 | -0.1078 | -0.0747 |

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
