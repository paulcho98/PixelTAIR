# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 1c7f1e9e2d1d24ce32314a2cd80bcfacebc5ed1e39b58d85b28d7e88e5b0a4c9, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: 1c7f1e9e2d1d24ce32314a2cd80bcfacebc5ed1e39b58d85b28d7e88e5b0a4c9 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind_ocr_loss/weights/ema-step-1000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run d0cd1f9ea7094461bb282bb42f02e2be

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

testr_e2e_full uses the October lexicon (808 words), like ABCNet v2; earlier TESTR Full scores on Real-Text used the July one (943 words) and are not comparable.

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
| C4 vs C0 | psnr_in_capped100 | higher | 34.1171 | 33.4191 | 34.8128 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 29.6354 | 28.8871 | 30.4024 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 50.1883 | 49.8544 | 50.5109 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 46.9192 | 46.4397 | 47.4130 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0589 | 0.0520 | 0.0662 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0044 | 0.0040 | 0.0047 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0027 | 0.0024 | 0.0029 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 33.0391 | 32.3430 | 33.7305 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 29.3294 | 28.6327 | 30.0340 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 50.3626 | 50.0359 | 50.6789 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 47.1899 | 46.6968 | 47.6921 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0598 | 0.0532 | 0.0668 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0044 | 0.0040 | 0.0047 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0025 | 0.0022 | 0.0027 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8147 | 0.7713 | 0.8499 | 689 | 1597 | 0.0000 |
| C0 | testr_det_R | 0.7006 | 0.6648 | 0.7344 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.7533 | 0.7237 | 0.7806 | 847 | 3454 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5329 | 0.4914 | 0.5746 | 689 | 1597 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4583 | 0.4219 | 0.4962 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.4928 | 0.4575 | 0.5294 | 847 | 3454 | 0.0000 |
| C0 | testr_e2e_full_P | 0.5880 | 0.5448 | 0.6306 | 689 | 1597 | 0.0000 |
| C0 | testr_e2e_full_R | 0.5057 | 0.4672 | 0.5451 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5437 | 0.5071 | 0.5810 | 847 | 3454 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7603 | 0.7247 | 0.7952 | 708 | 1769 | 0.0000 |
| C0 | abcnetv2_det_R | 0.7243 | 0.6918 | 0.7555 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7419 | 0.7141 | 0.7691 | 847 | 3626 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.4811 | 0.4419 | 0.5225 | 708 | 1769 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4583 | 0.4216 | 0.4957 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.4694 | 0.4333 | 0.5073 | 847 | 3626 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.5319 | 0.4921 | 0.5744 | 708 | 1769 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.5067 | 0.4688 | 0.5463 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5190 | 0.4819 | 0.5579 | 847 | 3626 | 0.0000 |
| C0 | crop_acc_all | 0.5837 | 0.5432 | 0.6244 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.5134 | 0.4566 | 0.5697 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0476 | 0.0000 | 0.1333 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 1.1115 | 1.0000 | 1.2439 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1302 | 0.0906 | 0.1754 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9900 | 0.9342 | 1.0522 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3667 | 0.2918 | 0.4427 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7237 | 0.6508 | 0.7987 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7483 | 0.6998 | 0.7959 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2808 | 0.2165 | 0.3487 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8636 | 0.8276 | 0.8983 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1364 | 0.0877 | 0.1960 | 396 | 1789 | 0.0000 |
| C4 | testr_det_P | 0.8293 | 0.7899 | 0.8608 | 761 | 1799 | 0.0000 |
| C4 | testr_det_R | 0.8034 | 0.7742 | 0.8312 | 847 | 1857 | 0.0000 |
| C4 | testr_det_F1 | 0.8162 | 0.7899 | 0.8398 | 847 | 3656 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6965 | 0.6585 | 0.7311 | 761 | 1799 | 0.0000 |
| C4 | testr_e2e_none_R | 0.6747 | 0.6419 | 0.7074 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.6854 | 0.6550 | 0.7150 | 847 | 3656 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7499 | 0.7122 | 0.7826 | 761 | 1799 | 0.0000 |
| C4 | testr_e2e_full_R | 0.7264 | 0.6953 | 0.7568 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.7380 | 0.7096 | 0.7649 | 847 | 3656 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7950 | 0.7620 | 0.8280 | 768 | 1907 | 0.0000 |
| C4 | abcnetv2_det_R | 0.8164 | 0.7900 | 0.8416 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.8055 | 0.7812 | 0.8292 | 847 | 3764 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6518 | 0.6155 | 0.6885 | 768 | 1907 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.6694 | 0.6358 | 0.7029 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.6605 | 0.6285 | 0.6932 | 847 | 3764 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.6995 | 0.6641 | 0.7347 | 768 | 1907 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.7184 | 0.6870 | 0.7492 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.7088 | 0.6787 | 0.7387 | 847 | 3764 | 0.0000 |
| C4 | crop_acc_all | 0.8228 | 0.7880 | 0.8550 | 847 | 1857 | 0.0000 |
| C4 | crop_cer_all | 0.1918 | 0.1452 | 0.2426 | 847 | 6360 | 0.0000 |
| C4 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C4 | crop_cer_8-12 | 1.3333 | 1.0000 | 2.0000 | 2 | 6 | 0.1348 |
| C4 | crop_acc_12-16 | 0.2063 | 0.1077 | 0.3871 | 31 | 63 | 0.0000 |
| C4 | crop_cer_12-16 | 0.7059 | 0.5053 | 0.8038 | 31 | 323 | 0.0000 |
| C4 | crop_acc_16-24 | 0.5917 | 0.4962 | 0.6818 | 148 | 338 | 0.0000 |
| C4 | crop_cer_16-24 | 0.3947 | 0.2982 | 0.4883 | 148 | 1401 | 0.0000 |
| C4 | crop_acc_24-32 | 0.8400 | 0.7849 | 0.8900 | 176 | 300 | 0.0000 |
| C4 | crop_cer_24-32 | 0.1523 | 0.0836 | 0.2445 | 176 | 1064 | 0.0000 |
| C4 | crop_acc_32-48 | 0.9222 | 0.8903 | 0.9516 | 315 | 604 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0850 | 0.0415 | 0.1425 | 315 | 1777 | 0.0000 |
| C4 | crop_acc_48+ | 0.9200 | 0.8882 | 0.9481 | 396 | 550 | 0.0000 |
| C4 | crop_cer_48+ | 0.0660 | 0.0331 | 0.1139 | 396 | 1789 | 0.0000 |
| C5 | testr_det_P | 0.7953 | 0.7532 | 0.8299 | 755 | 1778 | 0.0000 |
| C5 | testr_det_R | 0.7614 | 0.7299 | 0.7919 | 847 | 1857 | 0.0000 |
| C5 | testr_det_F1 | 0.7780 | 0.7497 | 0.8042 | 847 | 3635 | 0.0000 |
| C5 | testr_e2e_none_P | 0.4792 | 0.4405 | 0.5186 | 755 | 1778 | 0.0000 |
| C5 | testr_e2e_none_R | 0.4588 | 0.4224 | 0.4973 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.4688 | 0.4338 | 0.5056 | 847 | 3635 | 0.0000 |
| C5 | testr_e2e_full_P | 0.5366 | 0.4952 | 0.5786 | 755 | 1778 | 0.0000 |
| C5 | testr_e2e_full_R | 0.5137 | 0.4748 | 0.5544 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.5249 | 0.4874 | 0.5638 | 847 | 3635 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7529 | 0.7193 | 0.7862 | 764 | 1878 | 0.0000 |
| C5 | abcnetv2_det_R | 0.7614 | 0.7307 | 0.7902 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7572 | 0.7309 | 0.7835 | 847 | 3735 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.4499 | 0.4120 | 0.4894 | 764 | 1878 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.4550 | 0.4189 | 0.4931 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.4525 | 0.4171 | 0.4898 | 847 | 3735 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.4941 | 0.4547 | 0.5354 | 764 | 1878 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.4997 | 0.4613 | 0.5394 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.4969 | 0.4595 | 0.5359 | 847 | 3735 | 0.0000 |
| C5 | crop_acc_all | 0.5757 | 0.5352 | 0.6174 | 847 | 1857 | 0.0000 |
| C5 | crop_cer_all | 0.4629 | 0.4052 | 0.5222 | 847 | 6360 | 0.0000 |
| C5 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C5 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C5 | crop_acc_12-16 | 0.0952 | 0.0256 | 0.2353 | 31 | 63 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9195 | 0.6919 | 1.0341 | 31 | 323 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1124 | 0.0786 | 0.1526 | 148 | 338 | 0.0000 |
| C5 | crop_cer_16-24 | 0.8944 | 0.8441 | 0.9430 | 148 | 1401 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3933 | 0.3231 | 0.4664 | 176 | 300 | 0.0000 |
| C5 | crop_cer_24-32 | 0.6429 | 0.5568 | 0.7321 | 176 | 1064 | 0.0000 |
| C5 | crop_acc_32-48 | 0.6954 | 0.6458 | 0.7454 | 315 | 604 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2842 | 0.2232 | 0.3489 | 315 | 1777 | 0.0000 |
| C5 | crop_acc_48+ | 0.8855 | 0.8500 | 0.9175 | 396 | 550 | 0.0000 |
| C5 | crop_cer_48+ | 0.1112 | 0.0670 | 0.1708 | 396 | 1789 | 0.0000 |

# Shuffled strings (C5) against C4

398 shuffled images, 1370 boxes given another string; 0 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.1080 | 0.0835 | 0.1329 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.1080 | 0.0835 | 0.1329 |
| reads the true string | C5 | 0.5007 | 0.4517 | 0.5512 |
| reads the true string | C4 | 0.8365 | 0.7923 | 0.8775 |
| reads the true string | C5-C4 | -0.3358 | -0.3766 | -0.2945 |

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
