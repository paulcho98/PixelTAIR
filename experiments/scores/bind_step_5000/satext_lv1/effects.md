# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d, accepted because of --weights-sha256**

Dataset: satext, level 1, 1000 images

Weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 6da213148a264c0eb7a488d1cfde508d

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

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
| C4 vs C0 | psnr_in_capped100 | higher | 26.7325 | 26.0979 | 27.3630 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 25.7680 | 25.1846 | 26.3413 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 46.9499 | 46.6785 | 47.2238 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 44.5653 | 44.2386 | 44.8943 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0589 | 0.0541 | 0.0640 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0032 | 0.0030 | 0.0034 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0016 | 0.0015 | 0.0017 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 26.6191 | 25.9934 | 27.2435 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 25.8630 | 25.2922 | 26.4206 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 46.9870 | 46.7164 | 47.2587 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 44.6133 | 44.2941 | 44.9399 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0597 | 0.0549 | 0.0646 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0031 | 0.0029 | 0.0033 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0016 | 0.0014 | 0.0017 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8130 | 0.7901 | 0.8354 | 823 | 1615 | 0.0000 |
| C0 | testr_det_R | 0.5952 | 0.5654 | 0.6252 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6873 | 0.6624 | 0.7118 | 1000 | 3821 | 0.0000 |
| C0 | testr_e2e_none_P | 0.3381 | 0.3080 | 0.3686 | 823 | 1615 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2475 | 0.2236 | 0.2727 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2858 | 0.2594 | 0.3125 | 1000 | 3821 | 0.0000 |
| C0 | testr_e2e_full_P | 0.4514 | 0.4185 | 0.4843 | 823 | 1615 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3305 | 0.3029 | 0.3588 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3816 | 0.3526 | 0.4108 | 1000 | 3821 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7783 | 0.7536 | 0.8021 | 848 | 1795 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6333 | 0.6039 | 0.6619 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6983 | 0.6743 | 0.7213 | 1000 | 4001 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.3042 | 0.2759 | 0.3335 | 848 | 1795 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2475 | 0.2231 | 0.2736 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2729 | 0.2470 | 0.3001 | 1000 | 4001 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.4039 | 0.3724 | 0.4360 | 848 | 1795 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3286 | 0.3004 | 0.3577 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3624 | 0.3334 | 0.3918 | 1000 | 4001 | 0.0000 |
| C0 | crop_acc_all | 0.3155 | 0.2880 | 0.3442 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5687 | 0.5401 | 0.5973 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9556 | 0.8958 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0286 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9556 | 0.9251 | 0.9977 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0157 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9392 | 0.9145 | 0.9682 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0839 | 0.0570 | 0.1156 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8039 | 0.7718 | 0.8376 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2606 | 0.2013 | 0.3235 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5166 | 0.4583 | 0.5736 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5679 | 0.5067 | 0.6303 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2535 | 0.2049 | 0.3032 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8520 | 0.8134 | 0.8889 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0836 | 0.0571 | 0.1124 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8410 | 0.8203 | 0.8613 | 913 | 1824 | 0.0000 |
| C4 | testr_det_R | 0.6954 | 0.6674 | 0.7238 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7613 | 0.7394 | 0.7833 | 1000 | 4030 | 0.0000 |
| C4 | testr_e2e_none_P | 0.5071 | 0.4788 | 0.5364 | 913 | 1824 | 0.0000 |
| C4 | testr_e2e_none_R | 0.4193 | 0.3905 | 0.4487 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.4591 | 0.4311 | 0.4876 | 1000 | 4030 | 0.0000 |
| C4 | testr_e2e_full_P | 0.6283 | 0.6006 | 0.6560 | 913 | 1824 | 0.0000 |
| C4 | testr_e2e_full_R | 0.5195 | 0.4894 | 0.5498 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.5687 | 0.5409 | 0.5964 | 1000 | 4030 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8172 | 0.7954 | 0.8387 | 936 | 1942 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7194 | 0.6928 | 0.7460 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7652 | 0.7438 | 0.7859 | 1000 | 4148 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.4686 | 0.4403 | 0.4977 | 936 | 1942 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.4125 | 0.3837 | 0.4425 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.4388 | 0.4109 | 0.4674 | 1000 | 4148 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.5855 | 0.5569 | 0.6142 | 936 | 1942 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.5154 | 0.4846 | 0.5467 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.5482 | 0.5197 | 0.5768 | 1000 | 4148 | 0.0000 |
| C4 | crop_acc_all | 0.5127 | 0.4815 | 0.5445 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.3506 | 0.3226 | 0.3783 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9778 | 0.8750 | 1.1250 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0286 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9061 | 0.8672 | 0.9489 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0744 | 0.0436 | 0.1092 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.7407 | 0.6998 | 0.7787 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.3586 | 0.3085 | 0.4092 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.4346 | 0.3926 | 0.4772 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.6333 | 0.5685 | 0.6973 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.2167 | 0.1731 | 0.2627 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.7908 | 0.7395 | 0.8389 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1164 | 0.0772 | 0.1623 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9337 | 0.9077 | 0.9572 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0346 | 0.0181 | 0.0542 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.8207 | 0.7984 | 0.8422 | 907 | 1785 | 0.0000 |
| C5 | testr_det_R | 0.6641 | 0.6362 | 0.6921 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.7342 | 0.7113 | 0.7566 | 1000 | 3991 | 0.0000 |
| C5 | testr_e2e_none_P | 0.3350 | 0.3063 | 0.3646 | 907 | 1785 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2711 | 0.2454 | 0.2975 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2997 | 0.2727 | 0.3273 | 1000 | 3991 | 0.0000 |
| C5 | testr_e2e_full_P | 0.4431 | 0.4119 | 0.4757 | 907 | 1785 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3586 | 0.3298 | 0.3886 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.3964 | 0.3671 | 0.4268 | 1000 | 3991 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7917 | 0.7684 | 0.8142 | 933 | 1925 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6908 | 0.6642 | 0.7176 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7378 | 0.7158 | 0.7594 | 1000 | 4131 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.3091 | 0.2816 | 0.3373 | 933 | 1925 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2697 | 0.2441 | 0.2962 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2881 | 0.2615 | 0.3149 | 1000 | 4131 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.4125 | 0.3813 | 0.4435 | 933 | 1925 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3599 | 0.3309 | 0.3899 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3844 | 0.3549 | 0.4142 | 1000 | 4131 | 0.0000 |
| C5 | crop_acc_all | 0.3510 | 0.3214 | 0.3813 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5182 | 0.4890 | 0.5468 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 1.0222 | 0.9565 | 1.1333 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0278 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9522 | 0.9251 | 0.9834 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0179 | 0.0055 | 0.0332 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.8438 | 0.8163 | 0.8697 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1283 | 0.0952 | 0.1658 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.7300 | 0.6962 | 0.7622 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3545 | 0.2910 | 0.4212 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.4496 | 0.3931 | 0.5063 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.5761 | 0.5145 | 0.6386 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2436 | 0.1920 | 0.2976 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8827 | 0.8450 | 0.9173 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.0697 | 0.0437 | 0.0976 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0174 | 0.0102 | 0.0257 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0174 | 0.0102 | 0.0257 |
| reads the true string | C5 | 0.2442 | 0.2118 | 0.2793 |
| reads the true string | C4 | 0.4696 | 0.4294 | 0.5104 |
| reads the true string | C5-C4 | -0.2255 | -0.2535 | -0.1987 |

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
