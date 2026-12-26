# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run a9b66d39fe5746f4b2c7adad0d268bdd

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
| C4 vs C0 | psnr_in_capped100 | higher | 33.2376 | 32.5222 | 33.9348 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 28.3491 | 27.5156 | 29.2055 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 49.5030 | 49.1816 | 49.8210 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 46.0901 | 45.5594 | 46.6474 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0536 | 0.0469 | 0.0609 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0044 | 0.0041 | 0.0048 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0028 | 0.0026 | 0.0030 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 32.9173 | 32.2131 | 33.5996 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 28.5510 | 27.7694 | 29.3386 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 49.7166 | 49.3904 | 50.0334 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 46.2402 | 45.6216 | 46.8514 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0522 | 0.0457 | 0.0592 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0043 | 0.0039 | 0.0046 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0026 | 0.0024 | 0.0029 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7930 | 0.7615 | 0.8249 | 713 | 1739 | 0.0000 |
| C0 | testr_det_R | 0.7426 | 0.7096 | 0.7747 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.7670 | 0.7412 | 0.7926 | 847 | 3596 | 0.0000 |
| C0 | testr_e2e_none_P | 0.4894 | 0.4523 | 0.5294 | 713 | 1739 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4583 | 0.4223 | 0.4958 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.4733 | 0.4387 | 0.5101 | 847 | 3596 | 0.0000 |
| C0 | testr_e2e_full_P | 0.5463 | 0.5065 | 0.5878 | 713 | 1739 | 0.0000 |
| C0 | testr_e2e_full_R | 0.5116 | 0.4733 | 0.5510 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5284 | 0.4919 | 0.5663 | 847 | 3596 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7802 | 0.7480 | 0.8131 | 721 | 1761 | 0.0000 |
| C0 | abcnetv2_det_R | 0.7399 | 0.7080 | 0.7708 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7595 | 0.7328 | 0.7854 | 847 | 3618 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.4770 | 0.4389 | 0.5179 | 721 | 1761 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4523 | 0.4165 | 0.4894 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.4643 | 0.4290 | 0.5016 | 847 | 3618 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.5315 | 0.4910 | 0.5733 | 721 | 1761 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.5040 | 0.4664 | 0.5422 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5174 | 0.4807 | 0.5550 | 847 | 3618 | 0.0000 |
| C0 | crop_acc_all | 0.5977 | 0.5568 | 0.6393 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.4505 | 0.4028 | 0.4964 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0476 | 0.0000 | 0.1373 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9164 | 0.8724 | 1.0091 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1065 | 0.0663 | 0.1528 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8915 | 0.8504 | 0.9343 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.4133 | 0.3361 | 0.4910 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6231 | 0.5541 | 0.6909 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7765 | 0.7309 | 0.8199 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2380 | 0.1825 | 0.2964 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8691 | 0.8327 | 0.9026 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1280 | 0.0821 | 0.1866 | 396 | 1789 | 0.0000 |
| C4 | testr_det_P | 0.8009 | 0.7681 | 0.8323 | 764 | 1873 | 0.0000 |
| C4 | testr_det_R | 0.8078 | 0.7790 | 0.8353 | 847 | 1857 | 0.0000 |
| C4 | testr_det_F1 | 0.8043 | 0.7793 | 0.8287 | 847 | 3730 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6316 | 0.5948 | 0.6679 | 764 | 1873 | 0.0000 |
| C4 | testr_e2e_none_R | 0.6370 | 0.6026 | 0.6708 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.6343 | 0.6018 | 0.6670 | 847 | 3730 | 0.0000 |
| C4 | testr_e2e_full_P | 0.6919 | 0.6572 | 0.7263 | 764 | 1873 | 0.0000 |
| C4 | testr_e2e_full_R | 0.6979 | 0.6655 | 0.7300 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.6949 | 0.6654 | 0.7249 | 847 | 3730 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7947 | 0.7623 | 0.8266 | 764 | 1895 | 0.0000 |
| C4 | abcnetv2_det_R | 0.8110 | 0.7851 | 0.8362 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.8028 | 0.7790 | 0.8264 | 847 | 3752 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6158 | 0.5786 | 0.6533 | 764 | 1895 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.6284 | 0.5943 | 0.6630 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.6221 | 0.5890 | 0.6555 | 847 | 3752 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.6776 | 0.6426 | 0.7128 | 764 | 1895 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.6914 | 0.6596 | 0.7231 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.6844 | 0.6544 | 0.7147 | 847 | 3752 | 0.0000 |
| C4 | crop_acc_all | 0.7948 | 0.7581 | 0.8292 | 847 | 1857 | 0.0000 |
| C4 | crop_cer_all | 0.1943 | 0.1515 | 0.2415 | 847 | 6360 | 0.0000 |
| C4 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C4 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C4 | crop_acc_12-16 | 0.1587 | 0.0734 | 0.3171 | 31 | 63 | 0.0000 |
| C4 | crop_cer_12-16 | 0.7090 | 0.5549 | 0.7882 | 31 | 323 | 0.0000 |
| C4 | crop_acc_16-24 | 0.4970 | 0.3984 | 0.5916 | 148 | 338 | 0.0000 |
| C4 | crop_cer_16-24 | 0.4297 | 0.3446 | 0.5135 | 148 | 1401 | 0.0000 |
| C4 | crop_acc_24-32 | 0.7933 | 0.7323 | 0.8500 | 176 | 300 | 0.0000 |
| C4 | crop_cer_24-32 | 0.1476 | 0.1023 | 0.2004 | 176 | 1064 | 0.0000 |
| C4 | crop_acc_32-48 | 0.9205 | 0.8885 | 0.9503 | 315 | 604 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0754 | 0.0430 | 0.1131 | 315 | 1777 | 0.0000 |
| C4 | crop_acc_48+ | 0.9164 | 0.8845 | 0.9445 | 396 | 550 | 0.0000 |
| C4 | crop_cer_48+ | 0.0609 | 0.0274 | 0.1141 | 396 | 1789 | 0.0000 |
| C5 | testr_det_P | 0.7900 | 0.7557 | 0.8231 | 763 | 1838 | 0.0000 |
| C5 | testr_det_R | 0.7819 | 0.7525 | 0.8108 | 847 | 1857 | 0.0000 |
| C5 | testr_det_F1 | 0.7859 | 0.7606 | 0.8110 | 847 | 3695 | 0.0000 |
| C5 | testr_e2e_none_P | 0.4717 | 0.4341 | 0.5110 | 763 | 1838 | 0.0000 |
| C5 | testr_e2e_none_R | 0.4669 | 0.4309 | 0.5044 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.4693 | 0.4338 | 0.5063 | 847 | 3695 | 0.0000 |
| C5 | testr_e2e_full_P | 0.5332 | 0.4934 | 0.5746 | 763 | 1838 | 0.0000 |
| C5 | testr_e2e_full_R | 0.5277 | 0.4888 | 0.5674 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.5304 | 0.4933 | 0.5686 | 847 | 3695 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7673 | 0.7337 | 0.8011 | 760 | 1878 | 0.0000 |
| C5 | abcnetv2_det_R | 0.7760 | 0.7492 | 0.8026 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7716 | 0.7467 | 0.7969 | 847 | 3735 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.4505 | 0.4127 | 0.4900 | 760 | 1878 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.4556 | 0.4195 | 0.4928 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.4530 | 0.4171 | 0.4900 | 847 | 3735 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.5064 | 0.4671 | 0.5475 | 760 | 1878 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.5121 | 0.4744 | 0.5505 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.5092 | 0.4724 | 0.5476 | 847 | 3735 | 0.0000 |
| C5 | crop_acc_all | 0.6058 | 0.5636 | 0.6488 | 847 | 1857 | 0.0000 |
| C5 | crop_cer_all | 0.4137 | 0.3643 | 0.4624 | 847 | 6360 | 0.0000 |
| C5 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C5 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C5 | crop_acc_12-16 | 0.0794 | 0.0169 | 0.2051 | 31 | 63 | 0.0000 |
| C5 | crop_cer_12-16 | 0.8173 | 0.7178 | 0.8750 | 31 | 323 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1331 | 0.0931 | 0.1818 | 148 | 338 | 0.0000 |
| C5 | crop_cer_16-24 | 0.8187 | 0.7683 | 0.8638 | 148 | 1401 | 0.0000 |
| C5 | crop_acc_24-32 | 0.4333 | 0.3598 | 0.5093 | 176 | 300 | 0.0000 |
| C5 | crop_cer_24-32 | 0.5761 | 0.5049 | 0.6438 | 176 | 1064 | 0.0000 |
| C5 | crop_acc_32-48 | 0.7566 | 0.7090 | 0.8026 | 315 | 604 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2386 | 0.1834 | 0.2970 | 315 | 1777 | 0.0000 |
| C5 | crop_acc_48+ | 0.8873 | 0.8526 | 0.9185 | 396 | 550 | 0.0000 |
| C5 | crop_cer_48+ | 0.0995 | 0.0587 | 0.1561 | 396 | 1789 | 0.0000 |

# Shuffled strings (C5) against C4

398 shuffled images, 1370 boxes given another string; 0 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0526 | 0.0356 | 0.0707 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0526 | 0.0356 | 0.0707 |
| reads the true string | C5 | 0.5496 | 0.4983 | 0.6022 |
| reads the true string | C4 | 0.8058 | 0.7579 | 0.8496 |
| reads the true string | C5-C4 | -0.2562 | -0.2938 | -0.2183 |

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
