# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: 4326eed8dd46b88adc69f85e99e2f998c5ac722d8a5a6021a3fb905f66e29a6d (NOT THE RELEASED ONE, /work/pixeltair_runs/train/bind/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run f6d868265cc3433fa4984d0a7d8b987e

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
| C4 vs C0 | psnr_in_capped100 | higher | 25.0979 | 24.4723 | 25.7285 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 24.0705 | 23.4642 | 24.6662 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 45.6282 | 45.3134 | 45.9382 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 42.6762 | 42.2882 | 43.0784 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0808 | 0.0746 | 0.0872 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0047 | 0.0044 | 0.0050 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0025 | 0.0023 | 0.0028 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 25.0169 | 24.3921 | 25.6357 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 24.1087 | 23.5148 | 24.6938 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 45.7369 | 45.4272 | 46.0467 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 42.7812 | 42.3858 | 43.1940 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0806 | 0.0745 | 0.0870 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0046 | 0.0043 | 0.0049 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0024 | 0.0022 | 0.0026 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7665 | 0.7414 | 0.7912 | 826 | 1709 | 0.0000 |
| C0 | testr_det_R | 0.5938 | 0.5637 | 0.6247 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6692 | 0.6443 | 0.6940 | 1000 | 3915 | 0.0000 |
| C0 | testr_e2e_none_P | 0.2832 | 0.2563 | 0.3106 | 826 | 1709 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2194 | 0.1970 | 0.2430 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2473 | 0.2236 | 0.2715 | 1000 | 3915 | 0.0000 |
| C0 | testr_e2e_full_P | 0.3798 | 0.3494 | 0.4106 | 826 | 1709 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2942 | 0.2681 | 0.3210 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3315 | 0.3044 | 0.3592 | 1000 | 3915 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7488 | 0.7228 | 0.7753 | 841 | 1855 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6296 | 0.6001 | 0.6588 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6841 | 0.6594 | 0.7084 | 1000 | 4061 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2588 | 0.2333 | 0.2851 | 841 | 1855 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2176 | 0.1955 | 0.2412 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2364 | 0.2133 | 0.2607 | 1000 | 4061 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.3547 | 0.3244 | 0.3851 | 841 | 1855 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2983 | 0.2718 | 0.3255 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3241 | 0.2969 | 0.3519 | 1000 | 4061 | 0.0000 |
| C0 | crop_acc_all | 0.2762 | 0.2510 | 0.3031 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6373 | 0.6065 | 0.6670 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.8947 | 1.0714 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9829 | 0.9051 | 1.0769 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0102 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9704 | 0.9393 | 1.0090 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0411 | 0.0238 | 0.0616 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8779 | 0.8481 | 0.9073 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2485 | 0.1943 | 0.3038 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6128 | 0.5459 | 0.6799 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.4647 | 0.4000 | 0.5299 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3698 | 0.3070 | 0.4355 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8138 | 0.7714 | 0.8541 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.1161 | 0.0828 | 0.1513 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8100 | 0.7866 | 0.8327 | 920 | 1889 | 0.0000 |
| C4 | testr_det_R | 0.6936 | 0.6668 | 0.7208 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7473 | 0.7252 | 0.7687 | 1000 | 4095 | 0.0000 |
| C4 | testr_e2e_none_P | 0.4701 | 0.4419 | 0.4984 | 920 | 1889 | 0.0000 |
| C4 | testr_e2e_none_R | 0.4025 | 0.3745 | 0.4311 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.4337 | 0.4064 | 0.4612 | 1000 | 4095 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5945 | 0.5665 | 0.6224 | 920 | 1889 | 0.0000 |
| C4 | testr_e2e_full_R | 0.5091 | 0.4795 | 0.5388 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.5485 | 0.5211 | 0.5757 | 1000 | 4095 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7935 | 0.7684 | 0.8171 | 946 | 2019 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7262 | 0.7004 | 0.7520 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7583 | 0.7363 | 0.7798 | 1000 | 4225 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.4398 | 0.4114 | 0.4681 | 946 | 2019 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.4025 | 0.3735 | 0.4321 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.4204 | 0.3922 | 0.4481 | 1000 | 4225 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.5582 | 0.5284 | 0.5874 | 946 | 2019 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.5109 | 0.4799 | 0.5413 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.5335 | 0.5040 | 0.5620 | 1000 | 4225 | 0.0000 |
| C4 | crop_acc_all | 0.5030 | 0.4729 | 0.5336 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.3658 | 0.3348 | 0.3964 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 1.0444 | 1.0000 | 1.1290 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9573 | 0.8883 | 1.0439 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0744 | 0.0431 | 0.1090 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.7758 | 0.7257 | 0.8270 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.3553 | 0.3069 | 0.4050 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.4374 | 0.3937 | 0.4801 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.5939 | 0.5289 | 0.6586 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.2319 | 0.1869 | 0.2792 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.7908 | 0.7358 | 0.8429 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1233 | 0.0815 | 0.1696 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9209 | 0.8929 | 0.9466 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0485 | 0.0258 | 0.0763 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.7826 | 0.7588 | 0.8056 | 917 | 1863 | 0.0000 |
| C5 | testr_det_R | 0.6609 | 0.6334 | 0.6891 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.7166 | 0.6939 | 0.7394 | 1000 | 4069 | 0.0000 |
| C5 | testr_e2e_none_P | 0.2984 | 0.2719 | 0.3250 | 917 | 1863 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2520 | 0.2281 | 0.2770 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2733 | 0.2485 | 0.2987 | 1000 | 4069 | 0.0000 |
| C5 | testr_e2e_full_P | 0.3945 | 0.3656 | 0.4240 | 917 | 1863 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3332 | 0.3061 | 0.3616 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.3613 | 0.3341 | 0.3897 | 1000 | 4069 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7566 | 0.7310 | 0.7816 | 939 | 1997 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6850 | 0.6577 | 0.7122 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7190 | 0.6959 | 0.7418 | 1000 | 4203 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.2744 | 0.2498 | 0.2996 | 939 | 1997 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2484 | 0.2244 | 0.2731 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2608 | 0.2366 | 0.2852 | 1000 | 4203 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.3676 | 0.3396 | 0.3961 | 939 | 1997 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3327 | 0.3047 | 0.3619 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3493 | 0.3220 | 0.3776 | 1000 | 4203 | 0.0000 |
| C5 | crop_acc_all | 0.3155 | 0.2885 | 0.3435 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5659 | 0.5363 | 0.5946 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 0.9778 | 0.8788 | 1.0968 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9334 | 0.9022 | 0.9683 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0179 | 0.0057 | 0.0340 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9013 | 0.8649 | 0.9430 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.0938 | 0.0668 | 0.1238 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.7762 | 0.7440 | 0.8058 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.2879 | 0.2351 | 0.3434 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.5166 | 0.4593 | 0.5741 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.5299 | 0.4637 | 0.5960 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.3047 | 0.2465 | 0.3646 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8418 | 0.8016 | 0.8807 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.1017 | 0.0699 | 0.1360 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0349 | 0.0254 | 0.0456 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0349 | 0.0254 | 0.0456 |
| reads the true string | C5 | 0.1951 | 0.1669 | 0.2259 |
| reads the true string | C4 | 0.4567 | 0.4181 | 0.4971 |
| reads the true string | C5-C4 | -0.2616 | -0.2906 | -0.2333 |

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
