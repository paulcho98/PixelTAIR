# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: 697633c45d9771f5b4447aa85d860e1fb5677dd9ce3060860ac44dc71087adba (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run ed96effc0b96454b9e964420d40e459e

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
| C4 vs C0 | psnr_in_capped100 | higher | 28.2606 | 27.7123 | 28.8048 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 27.2738 | 26.6260 | 27.9171 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 46.6082 | 46.2943 | 46.9190 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 43.8817 | 43.4582 | 44.3048 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.2104 | 0.1909 | 0.2304 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0120 | 0.0110 | 0.0130 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0063 | 0.0058 | 0.0068 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 27.5771 | 27.0335 | 28.1019 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 27.2169 | 26.6418 | 27.7777 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 46.5535 | 46.2376 | 46.8614 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 43.8625 | 43.4510 | 44.2761 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.2096 | 0.1922 | 0.2278 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0121 | 0.0112 | 0.0130 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0063 | 0.0058 | 0.0068 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8681 | 0.8469 | 0.8878 | 590 | 1183 | 0.0000 |
| C0 | testr_det_R | 0.5530 | 0.5111 | 0.5952 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.6757 | 0.6415 | 0.7080 | 847 | 3040 | 0.0000 |
| C0 | testr_e2e_none_P | 0.6872 | 0.6561 | 0.7175 | 590 | 1183 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4378 | 0.4009 | 0.4764 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.5349 | 0.5014 | 0.5693 | 847 | 3040 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7506 | 0.7212 | 0.7787 | 590 | 1183 | 0.0000 |
| C0 | testr_e2e_full_R | 0.4782 | 0.4390 | 0.5183 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5842 | 0.5494 | 0.6182 | 847 | 3040 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8901 | 0.8665 | 0.9121 | 578 | 1128 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5407 | 0.5000 | 0.5820 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6727 | 0.6383 | 0.7062 | 847 | 2985 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.7092 | 0.6765 | 0.7414 | 578 | 1128 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4308 | 0.3946 | 0.4691 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.5360 | 0.5015 | 0.5709 | 847 | 2985 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7686 | 0.7376 | 0.7986 | 578 | 1128 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.4669 | 0.4286 | 0.5068 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5809 | 0.5463 | 0.6163 | 847 | 2985 | 0.0000 |
| C0 | crop_acc_all | 0.5913 | 0.5503 | 0.6326 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.4706 | 0.4189 | 0.5207 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0317 | 0.0000 | 0.1017 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9659 | 0.9144 | 1.0819 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0976 | 0.0570 | 0.1450 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9736 | 0.9161 | 1.0320 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3767 | 0.3011 | 0.4532 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6532 | 0.5743 | 0.7333 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7798 | 0.7342 | 0.8228 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2313 | 0.1752 | 0.2926 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8709 | 0.8347 | 0.9045 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1146 | 0.0734 | 0.1685 | 396 | 1789 | 0.0000 |
| C4 | testr_det_P | 0.8394 | 0.8180 | 0.8604 | 805 | 1856 | 0.0000 |
| C4 | testr_det_R | 0.8390 | 0.8117 | 0.8646 | 847 | 1857 | 0.0000 |
| C4 | testr_det_F1 | 0.8392 | 0.8192 | 0.8586 | 847 | 3713 | 0.0000 |
| C4 | testr_e2e_none_P | 0.7236 | 0.6973 | 0.7503 | 805 | 1856 | 0.0000 |
| C4 | testr_e2e_none_R | 0.7232 | 0.6924 | 0.7530 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.7234 | 0.6977 | 0.7499 | 847 | 3713 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7716 | 0.7473 | 0.7948 | 805 | 1856 | 0.0000 |
| C4 | testr_e2e_full_R | 0.7711 | 0.7415 | 0.7985 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.7713 | 0.7479 | 0.7944 | 847 | 3713 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8539 | 0.8312 | 0.8756 | 804 | 1814 | 0.0000 |
| C4 | abcnetv2_det_R | 0.8341 | 0.8062 | 0.8597 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.8439 | 0.8222 | 0.8646 | 847 | 3671 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.7216 | 0.6927 | 0.7503 | 804 | 1814 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.7049 | 0.6734 | 0.7362 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.7132 | 0.6849 | 0.7414 | 847 | 3671 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7707 | 0.7435 | 0.7966 | 804 | 1814 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.7528 | 0.7232 | 0.7819 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.7616 | 0.7354 | 0.7868 | 847 | 3671 | 0.0000 |
| C4 | crop_acc_all | 0.8918 | 0.8639 | 0.9168 | 847 | 1857 | 0.0000 |
| C4 | crop_cer_all | 0.0915 | 0.0590 | 0.1337 | 847 | 6360 | 0.0000 |
| C4 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_acc_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 2 | 0.1348 |
| C4 | crop_cer_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 6 | 0.1348 |
| C4 | crop_acc_12-16 | 0.3492 | 0.2400 | 0.5264 | 31 | 63 | 0.0000 |
| C4 | crop_cer_12-16 | 0.5573 | 0.3162 | 0.6904 | 31 | 323 | 0.0000 |
| C4 | crop_acc_16-24 | 0.8077 | 0.7418 | 0.8687 | 148 | 338 | 0.0000 |
| C4 | crop_cer_16-24 | 0.1599 | 0.0967 | 0.2249 | 148 | 1401 | 0.0000 |
| C4 | crop_acc_24-32 | 0.9167 | 0.8800 | 0.9485 | 176 | 300 | 0.0000 |
| C4 | crop_cer_24-32 | 0.0489 | 0.0225 | 0.0839 | 176 | 1064 | 0.0000 |
| C4 | crop_acc_32-48 | 0.9454 | 0.9197 | 0.9687 | 315 | 604 | 0.0000 |
| C4 | crop_cer_32-48 | 0.0377 | 0.0212 | 0.0566 | 315 | 1777 | 0.0000 |
| C4 | crop_acc_48+ | 0.9327 | 0.9020 | 0.9588 | 396 | 550 | 0.0000 |
| C4 | crop_cer_48+ | 0.0330 | 0.0179 | 0.0518 | 396 | 1789 | 0.0000 |
| C5 | testr_det_P | 0.7726 | 0.7475 | 0.7974 | 797 | 1702 | 0.0000 |
| C5 | testr_det_R | 0.7081 | 0.6757 | 0.7404 | 847 | 1857 | 0.0000 |
| C5 | testr_det_F1 | 0.7390 | 0.7144 | 0.7640 | 847 | 3559 | 0.0000 |
| C5 | testr_e2e_none_P | 0.4448 | 0.4115 | 0.4795 | 797 | 1702 | 0.0000 |
| C5 | testr_e2e_none_R | 0.4076 | 0.3714 | 0.4458 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.4254 | 0.3916 | 0.4611 | 847 | 3559 | 0.0000 |
| C5 | testr_e2e_full_P | 0.5006 | 0.4653 | 0.5369 | 797 | 1702 | 0.0000 |
| C5 | testr_e2e_full_R | 0.4588 | 0.4203 | 0.4991 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.4788 | 0.4428 | 0.5160 | 847 | 3559 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7646 | 0.7379 | 0.7899 | 789 | 1631 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6715 | 0.6386 | 0.7032 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7150 | 0.6886 | 0.7410 | 847 | 3488 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.4372 | 0.4017 | 0.4735 | 789 | 1631 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.3840 | 0.3492 | 0.4204 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.4088 | 0.3746 | 0.4440 | 847 | 3488 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.4758 | 0.4397 | 0.5132 | 789 | 1631 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.4179 | 0.3819 | 0.4557 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.4450 | 0.4098 | 0.4816 | 847 | 3488 | 0.0000 |
| C5 | crop_acc_all | 0.5460 | 0.5040 | 0.5887 | 847 | 1857 | 0.0000 |
| C5 | crop_cer_all | 0.4866 | 0.4260 | 0.5482 | 847 | 6360 | 0.0000 |
| C5 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C5 | crop_cer_8-12 | 0.5000 | 0.5000 | 0.5000 | 2 | 6 | 0.1348 |
| C5 | crop_acc_12-16 | 0.0635 | 0.0105 | 0.1765 | 31 | 63 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9412 | 0.7219 | 1.0489 | 31 | 323 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1361 | 0.0969 | 0.1863 | 148 | 338 | 0.0000 |
| C5 | crop_cer_16-24 | 0.9044 | 0.8311 | 0.9719 | 148 | 1401 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3333 | 0.2685 | 0.4036 | 176 | 300 | 0.0000 |
| C5 | crop_cer_24-32 | 0.6861 | 0.6064 | 0.7593 | 176 | 1064 | 0.0000 |
| C5 | crop_acc_32-48 | 0.6308 | 0.5791 | 0.6842 | 315 | 604 | 0.0000 |
| C5 | crop_cer_32-48 | 0.3315 | 0.2735 | 0.3919 | 315 | 1777 | 0.0000 |
| C5 | crop_acc_48+ | 0.8782 | 0.8414 | 0.9113 | 396 | 550 | 0.0000 |
| C5 | crop_cer_48+ | 0.1129 | 0.0722 | 0.1595 | 396 | 1789 | 0.0000 |

# Shuffled strings (C5) against C4

398 shuffled images, 1370 boxes given another string; 0 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.2343 | 0.1981 | 0.2712 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.2343 | 0.1981 | 0.2712 |
| reads the true string | C5 | 0.4343 | 0.3865 | 0.4838 |
| reads the true string | C4 | 0.9022 | 0.8654 | 0.9333 |
| reads the true string | C5-C4 | -0.4679 | -0.5107 | -0.4242 |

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
