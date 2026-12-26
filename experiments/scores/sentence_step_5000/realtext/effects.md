# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 438c114da05f431d9974608c752c7b10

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
| text | C1-C0 | testr_det_P | higher | 0.7922 | 0.8023 | -0.0101 | -0.0280 | 0.0076 | False | 767 | 1848 | 1730 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.7884 | 0.7474 | 0.0409 | 0.0239 | 0.0587 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7903 | 0.7739 | 0.0164 | 0.0024 | 0.0304 | True | 847 | 3705 | 3587 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.5893 | 0.4902 | 0.0991 | 0.0726 | 0.1257 | True | 767 | 1848 | 1730 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.5864 | 0.4567 | 0.1298 | 0.1067 | 0.1535 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.5879 | 0.4728 | 0.1150 | 0.0916 | 0.1391 | True | 847 | 3705 | 3587 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.6499 | 0.5503 | 0.0996 | 0.0728 | 0.1262 | True | 767 | 1848 | 1730 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.6467 | 0.5127 | 0.1341 | 0.1107 | 0.1579 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.6483 | 0.5308 | 0.1175 | 0.0941 | 0.1417 | True | 847 | 3705 | 3587 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7763 | 0.7863 | -0.0101 | -0.0264 | 0.0062 | False | 766 | 1904 | 1783 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.7959 | 0.7550 | 0.0409 | 0.0229 | 0.0595 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7860 | 0.7703 | 0.0156 | 0.0014 | 0.0301 | True | 847 | 3761 | 3640 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.5699 | 0.4812 | 0.0886 | 0.0629 | 0.1148 | True | 766 | 1904 | 1783 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.5843 | 0.4620 | 0.1222 | 0.1005 | 0.1444 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.5770 | 0.4714 | 0.1055 | 0.0832 | 0.1287 | True | 847 | 3761 | 3640 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.6292 | 0.5384 | 0.0908 | 0.0653 | 0.1168 | True | 766 | 1904 | 1783 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.6451 | 0.5170 | 0.1282 | 0.1057 | 0.1507 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.6371 | 0.5275 | 0.1096 | 0.0870 | 0.1328 | True | 847 | 3761 | 3640 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.7377 | 0.5918 | 0.1459 | 0.1219 | 0.1713 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.2588 | 0.4533 | -0.1945 | -0.2248 | -0.1651 | True | 847 | 6360 | 6360 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C1-C0 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| text | C1-C0 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0794 | 0.0476 | 0.0317 | 0.0000 | 0.1277 | False | 31 | 63 | 63 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.9195 | 0.9536 | -0.0341 | -0.0944 | 0.0114 | False | 31 | 323 | 323 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.3343 | 0.1213 | 0.2130 | 0.1433 | 0.2862 | True | 148 | 338 | 338 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.5546 | 0.8994 | -0.3448 | -0.4122 | -0.2803 | True | 148 | 1401 | 1401 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.6967 | 0.3867 | 0.3100 | 0.2436 | 0.3782 | True | 176 | 300 | 300 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.2754 | 0.6297 | -0.3543 | -0.4271 | -0.2764 | True | 176 | 1064 | 1064 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.9023 | 0.7632 | 0.1391 | 0.1055 | 0.1749 | True | 315 | 604 | 604 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.0900 | 0.2358 | -0.1458 | -0.1904 | -0.1056 | True | 315 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9055 | 0.8691 | 0.0364 | 0.0200 | 0.0546 | True | 396 | 550 | 550 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0632 | 0.1230 | -0.0598 | -0.0926 | -0.0321 | True | 396 | 1789 | 1789 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 33.8467 | 33.1836 | 34.4797 | 847 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 28.9741 | 28.1408 | 29.8349 | 847 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 43.4567 | 43.0532 | 43.8450 | 847 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 39.4915 | 39.0093 | 39.9952 | 847 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0392 | 0.0346 | 0.0441 | 847 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0207 | 0.0190 | 0.0225 | 847 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0193 | 0.0177 | 0.0210 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8023 | 0.7754 | 0.8292 | 727 | 1730 | 0.0000 |
| C0 | testr_det_R | 0.7474 | 0.7163 | 0.7777 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.7739 | 0.7502 | 0.7975 | 847 | 3587 | 0.0000 |
| C0 | testr_e2e_none_P | 0.4902 | 0.4535 | 0.5290 | 727 | 1730 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4567 | 0.4210 | 0.4938 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.4728 | 0.4377 | 0.5090 | 847 | 3587 | 0.0000 |
| C0 | testr_e2e_full_P | 0.5503 | 0.5122 | 0.5890 | 727 | 1730 | 0.0000 |
| C0 | testr_e2e_full_R | 0.5127 | 0.4752 | 0.5517 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5308 | 0.4943 | 0.5678 | 847 | 3587 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7863 | 0.7574 | 0.8148 | 733 | 1783 | 0.0000 |
| C0 | abcnetv2_det_R | 0.7550 | 0.7239 | 0.7850 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7703 | 0.7454 | 0.7946 | 847 | 3640 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.4812 | 0.4430 | 0.5213 | 733 | 1783 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4620 | 0.4259 | 0.5000 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.4714 | 0.4352 | 0.5091 | 847 | 3640 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.5384 | 0.4987 | 0.5798 | 733 | 1783 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.5170 | 0.4789 | 0.5554 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5275 | 0.4900 | 0.5655 | 847 | 3640 | 0.0000 |
| C0 | crop_acc_all | 0.5918 | 0.5520 | 0.6321 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.4533 | 0.4045 | 0.5023 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0476 | 0.0000 | 0.1373 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9536 | 0.9037 | 1.0091 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1213 | 0.0812 | 0.1676 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8994 | 0.8577 | 0.9448 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3867 | 0.3122 | 0.4628 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6297 | 0.5633 | 0.6958 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7632 | 0.7159 | 0.8087 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2358 | 0.1825 | 0.2931 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8691 | 0.8320 | 0.9029 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1230 | 0.0783 | 0.1798 | 396 | 1789 | 0.0000 |
| C1 | testr_det_P | 0.7922 | 0.7654 | 0.8185 | 759 | 1848 | 0.0000 |
| C1 | testr_det_R | 0.7884 | 0.7596 | 0.8163 | 847 | 1857 | 0.0000 |
| C1 | testr_det_F1 | 0.7903 | 0.7666 | 0.8130 | 847 | 3705 | 0.0000 |
| C1 | testr_e2e_none_P | 0.5893 | 0.5544 | 0.6249 | 759 | 1848 | 0.0000 |
| C1 | testr_e2e_none_R | 0.5864 | 0.5496 | 0.6229 | 847 | 1857 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.5879 | 0.5538 | 0.6219 | 847 | 3705 | 0.0000 |
| C1 | testr_e2e_full_P | 0.6499 | 0.6172 | 0.6831 | 759 | 1848 | 0.0000 |
| C1 | testr_e2e_full_R | 0.6467 | 0.6120 | 0.6809 | 847 | 1857 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.6483 | 0.6169 | 0.6797 | 847 | 3705 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7763 | 0.7457 | 0.8059 | 761 | 1904 | 0.0000 |
| C1 | abcnetv2_det_R | 0.7959 | 0.7697 | 0.8215 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7860 | 0.7619 | 0.8094 | 847 | 3761 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.5699 | 0.5321 | 0.6084 | 761 | 1904 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.5843 | 0.5483 | 0.6206 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.5770 | 0.5416 | 0.6126 | 847 | 3761 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.6292 | 0.5934 | 0.6654 | 761 | 1904 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.6451 | 0.6110 | 0.6790 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.6371 | 0.6041 | 0.6700 | 847 | 3761 | 0.0000 |
| C1 | crop_acc_all | 0.7377 | 0.6982 | 0.7755 | 847 | 1857 | 0.0000 |
| C1 | crop_cer_all | 0.2588 | 0.2135 | 0.3091 | 847 | 6360 | 0.0000 |
| C1 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C1 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C1 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C1 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C1 | crop_acc_12-16 | 0.0794 | 0.0119 | 0.2121 | 31 | 63 | 0.0000 |
| C1 | crop_cer_12-16 | 0.9195 | 0.8571 | 0.9714 | 31 | 323 | 0.0000 |
| C1 | crop_acc_16-24 | 0.3343 | 0.2598 | 0.4110 | 148 | 338 | 0.0000 |
| C1 | crop_cer_16-24 | 0.5546 | 0.4864 | 0.6241 | 148 | 1401 | 0.0000 |
| C1 | crop_acc_24-32 | 0.6967 | 0.6295 | 0.7610 | 176 | 300 | 0.0000 |
| C1 | crop_cer_24-32 | 0.2754 | 0.2005 | 0.3622 | 176 | 1064 | 0.0000 |
| C1 | crop_acc_32-48 | 0.9023 | 0.8684 | 0.9330 | 315 | 604 | 0.0000 |
| C1 | crop_cer_32-48 | 0.0900 | 0.0550 | 0.1317 | 315 | 1777 | 0.0000 |
| C1 | crop_acc_48+ | 0.9055 | 0.8717 | 0.9356 | 396 | 550 | 0.0000 |
| C1 | crop_cer_48+ | 0.0632 | 0.0375 | 0.0956 | 396 | 1789 | 0.0000 |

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
