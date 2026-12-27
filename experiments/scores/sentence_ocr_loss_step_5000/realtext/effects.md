# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: 19e83f77319be254b09eb457ab42eb4cf05848735082681445cc22a8b238a953 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run c4a87aa70d304a41924b710d7bba56b3

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

testr_e2e_full uses the October lexicon (808 words), like ABCNet v2; earlier TESTR Full scores on Real-Text used the July one (943 words) and are not comparable.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.7539 | 0.8745 | -0.1206 | -0.1605 | -0.0835 | True | 794 | 1934 | 1203 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.7851 | 0.5665 | 0.2186 | 0.1852 | 0.2523 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7692 | 0.6876 | 0.0816 | 0.0499 | 0.1141 | True | 847 | 3791 | 3060 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.6365 | 0.6891 | -0.0526 | -0.0930 | -0.0145 | True | 794 | 1934 | 1203 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.6629 | 0.4464 | 0.2165 | 0.1873 | 0.2460 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.6494 | 0.5418 | 0.1076 | 0.0770 | 0.1381 | True | 847 | 3791 | 3060 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.6830 | 0.7623 | -0.0792 | -0.1195 | -0.0418 | True | 794 | 1934 | 1203 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.7114 | 0.4938 | 0.2176 | 0.1881 | 0.2478 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.6969 | 0.5993 | 0.0976 | 0.0673 | 0.1280 | True | 847 | 3791 | 3060 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7764 | 0.8895 | -0.1130 | -0.1470 | -0.0819 | True | 783 | 1865 | 1176 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.7798 | 0.5633 | 0.2165 | 0.1836 | 0.2500 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7781 | 0.6897 | 0.0883 | 0.0586 | 0.1184 | True | 847 | 3722 | 3033 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.6429 | 0.7015 | -0.0586 | -0.0939 | -0.0249 | True | 783 | 1865 | 1176 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.6457 | 0.4443 | 0.2014 | 0.1731 | 0.2307 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.6443 | 0.5440 | 0.1003 | 0.0722 | 0.1284 | True | 847 | 3722 | 3033 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.6906 | 0.7704 | -0.0798 | -0.1142 | -0.0476 | True | 783 | 1865 | 1176 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.6936 | 0.4879 | 0.2057 | 0.1756 | 0.2369 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.6921 | 0.5974 | 0.0947 | 0.0657 | 0.1239 | True | 847 | 3722 | 3033 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.8158 | 0.6010 | 0.2149 | 0.1857 | 0.2441 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.1951 | 0.4577 | -0.2626 | -0.3011 | -0.2249 | True | 847 | 6360 | 6360 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C1-C0 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.8333 | 1.0000 | -0.1667 | -0.2500 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.1905 | 0.0476 | 0.1429 | 0.0588 | 0.3056 | True | 31 | 63 | 63 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.8080 | 0.9659 | -0.1579 | -0.3958 | -0.0616 | True | 31 | 323 | 323 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.5740 | 0.1065 | 0.4675 | 0.3949 | 0.5387 | True | 148 | 338 | 338 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.3769 | 0.9279 | -0.5510 | -0.6452 | -0.4602 | True | 148 | 1401 | 1401 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.8167 | 0.4167 | 0.4000 | 0.3297 | 0.4704 | True | 176 | 300 | 300 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.1711 | 0.6288 | -0.4577 | -0.5307 | -0.3818 | True | 176 | 1064 | 1064 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.9288 | 0.7815 | 0.1474 | 0.1122 | 0.1859 | True | 315 | 604 | 604 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.0777 | 0.2335 | -0.1559 | -0.1981 | -0.1166 | True | 315 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9145 | 0.8727 | 0.0418 | 0.0243 | 0.0609 | True | 396 | 550 | 550 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0710 | 0.1168 | -0.0458 | -0.0706 | -0.0230 | True | 396 | 1789 | 1789 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 31.2705 | 30.6611 | 31.8635 | 847 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 28.5058 | 27.8134 | 29.2016 | 847 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 41.9594 | 41.6102 | 42.3086 | 847 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 38.9546 | 38.5730 | 39.3393 | 847 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.1778 | 0.1586 | 0.1978 | 847 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0292 | 0.0272 | 0.0314 | 847 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0247 | 0.0229 | 0.0267 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8745 | 0.8520 | 0.8957 | 596 | 1203 | 0.0000 |
| C0 | testr_det_R | 0.5665 | 0.5241 | 0.6094 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.6876 | 0.6532 | 0.7208 | 847 | 3060 | 0.0000 |
| C0 | testr_e2e_none_P | 0.6891 | 0.6573 | 0.7196 | 596 | 1203 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4464 | 0.4094 | 0.4850 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.5418 | 0.5082 | 0.5755 | 847 | 3060 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7623 | 0.7319 | 0.7906 | 596 | 1203 | 0.0000 |
| C0 | testr_e2e_full_R | 0.4938 | 0.4542 | 0.5347 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5993 | 0.5648 | 0.6333 | 847 | 3060 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8895 | 0.8665 | 0.9107 | 587 | 1176 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5633 | 0.5215 | 0.6056 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6897 | 0.6554 | 0.7234 | 847 | 3033 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.7015 | 0.6696 | 0.7323 | 587 | 1176 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4443 | 0.4067 | 0.4827 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.5440 | 0.5092 | 0.5785 | 847 | 3033 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7704 | 0.7413 | 0.7985 | 587 | 1176 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.4879 | 0.4486 | 0.5281 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5974 | 0.5628 | 0.6318 | 847 | 3033 | 0.0000 |
| C0 | crop_acc_all | 0.6010 | 0.5601 | 0.6421 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.4577 | 0.4072 | 0.5068 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0476 | 0.0000 | 0.1579 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9659 | 0.9257 | 1.0526 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1065 | 0.0672 | 0.1506 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9279 | 0.8749 | 0.9836 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.4167 | 0.3393 | 0.4935 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6288 | 0.5512 | 0.7087 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7815 | 0.7343 | 0.8256 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2335 | 0.1783 | 0.2927 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8727 | 0.8363 | 0.9056 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1168 | 0.0731 | 0.1754 | 396 | 1789 | 0.0000 |
| C1 | testr_det_P | 0.7539 | 0.7148 | 0.7909 | 791 | 1934 | 0.0000 |
| C1 | testr_det_R | 0.7851 | 0.7513 | 0.8165 | 847 | 1857 | 0.0000 |
| C1 | testr_det_F1 | 0.7692 | 0.7398 | 0.7972 | 847 | 3791 | 0.0000 |
| C1 | testr_e2e_none_P | 0.6365 | 0.5980 | 0.6739 | 791 | 1934 | 0.0000 |
| C1 | testr_e2e_none_R | 0.6629 | 0.6296 | 0.6957 | 847 | 1857 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.6494 | 0.6179 | 0.6802 | 847 | 3791 | 0.0000 |
| C1 | testr_e2e_full_P | 0.6830 | 0.6442 | 0.7207 | 791 | 1934 | 0.0000 |
| C1 | testr_e2e_full_R | 0.7114 | 0.6780 | 0.7433 | 847 | 1857 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.6969 | 0.6658 | 0.7267 | 847 | 3791 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7764 | 0.7412 | 0.8099 | 780 | 1865 | 0.0000 |
| C1 | abcnetv2_det_R | 0.7798 | 0.7456 | 0.8110 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7781 | 0.7499 | 0.8048 | 847 | 3722 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.6429 | 0.6070 | 0.6782 | 780 | 1865 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.6457 | 0.6115 | 0.6792 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.6443 | 0.6130 | 0.6749 | 847 | 3722 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.6906 | 0.6548 | 0.7257 | 780 | 1865 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.6936 | 0.6599 | 0.7264 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.6921 | 0.6618 | 0.7212 | 847 | 3722 | 0.0000 |
| C1 | crop_acc_all | 0.8158 | 0.7821 | 0.8472 | 847 | 1857 | 0.0000 |
| C1 | crop_cer_all | 0.1951 | 0.1502 | 0.2442 | 847 | 6360 | 0.0000 |
| C1 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C1 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C1 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C1 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C1 | crop_acc_12-16 | 0.1905 | 0.0857 | 0.3913 | 31 | 63 | 0.0000 |
| C1 | crop_cer_12-16 | 0.8080 | 0.6337 | 0.8832 | 31 | 323 | 0.0000 |
| C1 | crop_acc_16-24 | 0.5740 | 0.5041 | 0.6432 | 148 | 338 | 0.0000 |
| C1 | crop_cer_16-24 | 0.3769 | 0.2905 | 0.4672 | 148 | 1401 | 0.0000 |
| C1 | crop_acc_24-32 | 0.8167 | 0.7566 | 0.8730 | 176 | 300 | 0.0000 |
| C1 | crop_cer_24-32 | 0.1711 | 0.1056 | 0.2489 | 176 | 1064 | 0.0000 |
| C1 | crop_acc_32-48 | 0.9288 | 0.8964 | 0.9567 | 315 | 604 | 0.0000 |
| C1 | crop_cer_32-48 | 0.0777 | 0.0407 | 0.1233 | 315 | 1777 | 0.0000 |
| C1 | crop_acc_48+ | 0.9145 | 0.8830 | 0.9432 | 396 | 550 | 0.0000 |
| C1 | crop_cer_48+ | 0.0710 | 0.0380 | 0.1155 | 396 | 1789 | 0.0000 |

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
- /work/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip: ff615ee09d4c67856cdfc9f4b973a30f69e332f32b5e5aceb5c9a0eb1d70ad07
- /work/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_lexicon.txt: ab0b45bd46cf2a52db635a3e32ce232206a2c391b5c9ef237072655a28297709
- /work/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_pair_list.txt: ba521718afc804a9f017aae577af014082b476d30af986f3f915a7f32068a451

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
- /work/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip: ff615ee09d4c67856cdfc9f4b973a30f69e332f32b5e5aceb5c9a0eb1d70ad07
- /work/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_lexicon.txt: ab0b45bd46cf2a52db635a3e32ce232206a2c391b5c9ef237072655a28297709
- /work/TAIR_eval/gt_data/real_benchmark_oct/real_benchmark_pair_list.txt: ba521718afc804a9f017aae577af014082b476d30af986f3f915a7f32068a451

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
