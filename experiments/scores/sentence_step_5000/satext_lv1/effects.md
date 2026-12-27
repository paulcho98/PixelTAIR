# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3, accepted because of --weights-sha256**

Dataset: satext, level 1, 1000 images

Weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 34718991181f46ef823a2e5c00452124

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.8414 | 0.8237 | 0.0178 | -0.0001 | 0.0358 | False | 905 | 1747 | 1622 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.6664 | 0.6056 | 0.0607 | 0.0443 | 0.0774 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7437 | 0.6980 | 0.0457 | 0.0317 | 0.0603 | True | 1000 | 3953 | 3828 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.4860 | 0.3311 | 0.1549 | 0.1312 | 0.1791 | True | 905 | 1747 | 1622 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.3849 | 0.2434 | 0.1414 | 0.1236 | 0.1598 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.4295 | 0.2806 | 0.1490 | 0.1293 | 0.1689 | True | 1000 | 3953 | 3828 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.6005 | 0.4470 | 0.1535 | 0.1281 | 0.1796 | True | 905 | 1747 | 1622 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.4755 | 0.3286 | 0.1469 | 0.1291 | 0.1653 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.5307 | 0.3788 | 0.1519 | 0.1323 | 0.1725 | True | 1000 | 3953 | 3828 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.8125 | 0.8027 | 0.0098 | -0.0075 | 0.0276 | False | 904 | 1840 | 1713 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6777 | 0.6233 | 0.0544 | 0.0396 | 0.0698 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7390 | 0.7017 | 0.0373 | 0.0240 | 0.0509 | True | 1000 | 4046 | 3919 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.4658 | 0.3129 | 0.1529 | 0.1306 | 0.1753 | True | 904 | 1840 | 1713 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.3885 | 0.2430 | 0.1455 | 0.1276 | 0.1640 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.4236 | 0.2735 | 0.1501 | 0.1309 | 0.1697 | True | 1000 | 4046 | 3919 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.5663 | 0.4267 | 0.1396 | 0.1151 | 0.1647 | True | 904 | 1840 | 1713 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.4723 | 0.3314 | 0.1410 | 0.1223 | 0.1606 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.5151 | 0.3731 | 0.1420 | 0.1215 | 0.1631 | True | 1000 | 4046 | 3919 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.4767 | 0.3118 | 0.1649 | 0.1453 | 0.1856 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.3942 | 0.5671 | -0.1729 | -0.1914 | -0.1551 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 0.9778 | 1.0000 | -0.0222 | -0.0784 | 0.0000 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0333 | 0.0083 | 0.0250 | -0.0146 | 0.0738 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.9369 | 0.9403 | -0.0034 | -0.0757 | 0.1018 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0476 | 0.0060 | 0.0417 | 0.0156 | 0.0742 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.8143 | 0.9292 | -0.1149 | -0.1603 | -0.0747 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.2977 | 0.0724 | 0.2253 | 0.1839 | 0.2684 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.5040 | 0.8046 | -0.3006 | -0.3349 | -0.2673 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.5667 | 0.2909 | 0.2758 | 0.2222 | 0.3324 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.2617 | 0.5065 | -0.2448 | -0.2844 | -0.2067 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.7663 | 0.5489 | 0.2174 | 0.1730 | 0.2637 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.1336 | 0.2579 | -0.1243 | -0.1536 | -0.0966 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9235 | 0.8418 | 0.0816 | 0.0525 | 0.1137 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0382 | 0.0908 | -0.0526 | -0.0768 | -0.0316 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 28.0703 | 27.4365 | 28.7085 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 26.2746 | 25.6751 | 26.8564 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 41.7248 | 41.4235 | 42.0216 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 39.1446 | 38.8104 | 39.4762 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0462 | 0.0422 | 0.0505 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0098 | 0.0090 | 0.0106 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0084 | 0.0077 | 0.0093 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8237 | 0.8022 | 0.8445 | 832 | 1622 | 0.0000 |
| C0 | testr_det_R | 0.6056 | 0.5763 | 0.6356 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6980 | 0.6743 | 0.7216 | 1000 | 3828 | 0.0000 |
| C0 | testr_e2e_none_P | 0.3311 | 0.3010 | 0.3620 | 832 | 1622 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2434 | 0.2193 | 0.2689 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2806 | 0.2539 | 0.3079 | 1000 | 3828 | 0.0000 |
| C0 | testr_e2e_full_P | 0.4470 | 0.4144 | 0.4809 | 832 | 1622 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3286 | 0.3013 | 0.3575 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3788 | 0.3500 | 0.4091 | 1000 | 3828 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8027 | 0.7791 | 0.8254 | 838 | 1713 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6233 | 0.5942 | 0.6520 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7017 | 0.6776 | 0.7247 | 1000 | 3919 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.3129 | 0.2834 | 0.3434 | 838 | 1713 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2430 | 0.2186 | 0.2686 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2735 | 0.2475 | 0.3006 | 1000 | 3919 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.4267 | 0.3942 | 0.4601 | 838 | 1713 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3314 | 0.3036 | 0.3603 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3731 | 0.3437 | 0.4031 | 1000 | 3919 | 0.0000 |
| C0 | crop_acc_all | 0.3118 | 0.2844 | 0.3402 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5671 | 0.5388 | 0.5945 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 1.0000 | 0.9412 | 1.0857 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9403 | 0.9136 | 0.9685 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0157 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9292 | 0.9032 | 0.9623 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0724 | 0.0467 | 0.1032 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8046 | 0.7724 | 0.8371 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2909 | 0.2316 | 0.3522 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5065 | 0.4473 | 0.5649 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5489 | 0.4863 | 0.6113 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2579 | 0.2104 | 0.3071 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8418 | 0.8036 | 0.8798 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0908 | 0.0628 | 0.1211 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.8414 | 0.8208 | 0.8613 | 891 | 1747 | 0.0000 |
| C1 | testr_det_R | 0.6664 | 0.6378 | 0.6948 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.7437 | 0.7213 | 0.7658 | 1000 | 3953 | 0.0000 |
| C1 | testr_e2e_none_P | 0.4860 | 0.4559 | 0.5163 | 891 | 1747 | 0.0000 |
| C1 | testr_e2e_none_R | 0.3849 | 0.3560 | 0.4146 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.4295 | 0.4005 | 0.4588 | 1000 | 3953 | 0.0000 |
| C1 | testr_e2e_full_P | 0.6005 | 0.5692 | 0.6315 | 891 | 1747 | 0.0000 |
| C1 | testr_e2e_full_R | 0.4755 | 0.4446 | 0.5077 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.5307 | 0.5007 | 0.5613 | 1000 | 3953 | 0.0000 |
| C1 | abcnetv2_det_P | 0.8125 | 0.7893 | 0.8353 | 896 | 1840 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6777 | 0.6493 | 0.7061 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7390 | 0.7156 | 0.7617 | 1000 | 4046 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.4658 | 0.4353 | 0.4964 | 896 | 1840 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.3885 | 0.3588 | 0.4187 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.4236 | 0.3942 | 0.4530 | 1000 | 4046 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.5663 | 0.5345 | 0.5982 | 896 | 1840 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.4723 | 0.4407 | 0.5051 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.5151 | 0.4840 | 0.5463 | 1000 | 4046 | 0.0000 |
| C1 | crop_acc_all | 0.4767 | 0.4448 | 0.5095 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.3942 | 0.3636 | 0.4240 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 0.9778 | 0.9057 | 1.0732 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0333 | 0.0000 | 0.0800 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.9369 | 0.8702 | 1.0390 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.0476 | 0.0194 | 0.0819 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.8143 | 0.7768 | 0.8487 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.2977 | 0.2479 | 0.3483 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.5040 | 0.4580 | 0.5494 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.5667 | 0.5000 | 0.6325 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.2617 | 0.2085 | 0.3187 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.7663 | 0.7129 | 0.8171 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.1336 | 0.0939 | 0.1794 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9235 | 0.8957 | 0.9495 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0382 | 0.0210 | 0.0590 | 323 | 1938 | 0.0000 |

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
