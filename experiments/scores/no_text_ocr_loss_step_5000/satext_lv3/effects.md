# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55, accepted because of --weights-sha256**

Dataset: satext, level 3, 1000 images

Weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 09adb0dd04c12e7fde2f5949fff612928fd0471ce0b2f3bdad47280d407cd21d (/work/pixeltair_runs/manifests/satext_test_lv3.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 439bbf7f41f04f05add25b0b7972ad0e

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
| C4 vs C0 | psnr_in_capped100 | higher | 35.7786 | 35.1936 | 36.3489 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 30.4854 | 29.7816 | 31.2244 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 48.1730 | 47.9164 | 48.4298 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 45.7251 | 45.2454 | 46.2068 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0894 | 0.0804 | 0.0992 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0037 | 0.0034 | 0.0041 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0020 | 0.0018 | 0.0023 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8228 | 0.7906 | 0.8538 | 463 | 666 | 0.0000 |
| C0 | testr_det_R | 0.2484 | 0.2227 | 0.2756 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.3816 | 0.3494 | 0.4144 | 1000 | 2872 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5360 | 0.4920 | 0.5774 | 463 | 666 | 0.0000 |
| C0 | testr_e2e_none_R | 0.1618 | 0.1408 | 0.1840 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2486 | 0.2199 | 0.2776 | 1000 | 2872 | 0.0000 |
| C0 | testr_e2e_full_P | 0.6772 | 0.6368 | 0.7164 | 463 | 666 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2044 | 0.1809 | 0.2295 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3141 | 0.2831 | 0.3459 | 1000 | 2872 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8243 | 0.7887 | 0.8592 | 455 | 649 | 0.0000 |
| C0 | abcnetv2_det_R | 0.2425 | 0.2165 | 0.2695 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.3748 | 0.3417 | 0.4079 | 1000 | 2855 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5100 | 0.4626 | 0.5560 | 455 | 649 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.1500 | 0.1296 | 0.1711 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2319 | 0.2036 | 0.2603 | 1000 | 2855 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.6641 | 0.6184 | 0.7085 | 455 | 649 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.1954 | 0.1716 | 0.2202 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3019 | 0.2701 | 0.3342 | 1000 | 2855 | 0.0000 |
| C0 | crop_acc_all | 0.2282 | 0.2036 | 0.2537 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.7261 | 0.6950 | 0.7568 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 1.0444 | 0.9464 | 1.2245 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0286 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0375 | 0.9538 | 1.1502 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0100 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 1.0647 | 1.0135 | 1.1265 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0296 | 0.0147 | 0.0478 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9565 | 0.9202 | 0.9976 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.1515 | 0.0990 | 0.2108 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7299 | 0.6612 | 0.7976 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.3777 | 0.3180 | 0.4391 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.4566 | 0.3955 | 0.5212 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.7270 | 0.6765 | 0.7755 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.2043 | 0.1616 | 0.2480 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8524 | 0.8264 | 0.8779 | 544 | 786 | 0.0000 |
| C4 | testr_det_R | 0.3037 | 0.2756 | 0.3328 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.4479 | 0.4157 | 0.4802 | 1000 | 2992 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6120 | 0.5741 | 0.6481 | 544 | 786 | 0.0000 |
| C4 | testr_e2e_none_R | 0.2180 | 0.1950 | 0.2423 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3215 | 0.2926 | 0.3507 | 1000 | 2992 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7557 | 0.7222 | 0.7885 | 544 | 786 | 0.0000 |
| C4 | testr_e2e_full_R | 0.2693 | 0.2429 | 0.2963 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.3971 | 0.3654 | 0.4287 | 1000 | 2992 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8504 | 0.8189 | 0.8804 | 539 | 762 | 0.0000 |
| C4 | abcnetv2_det_R | 0.2937 | 0.2661 | 0.3227 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.4367 | 0.4038 | 0.4697 | 1000 | 2968 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.5997 | 0.5590 | 0.6400 | 539 | 762 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.2072 | 0.1847 | 0.2308 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3080 | 0.2790 | 0.3371 | 1000 | 2968 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7388 | 0.7004 | 0.7749 | 539 | 762 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.2552 | 0.2297 | 0.2821 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.3794 | 0.3477 | 0.4109 | 1000 | 2968 | 0.0000 |
| C4 | crop_acc_all | 0.3007 | 0.2734 | 0.3292 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.6411 | 0.6087 | 0.6726 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 1.0000 | 0.9318 | 1.0870 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0286 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 1.0529 | 0.9679 | 1.1520 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0098 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 1.0212 | 0.9816 | 1.0693 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.0609 | 0.0410 | 0.0831 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.8869 | 0.8524 | 0.9205 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.2636 | 0.2027 | 0.3288 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.5926 | 0.5201 | 0.6653 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.5408 | 0.4773 | 0.6031 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.3274 | 0.2690 | 0.3898 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8316 | 0.7895 | 0.8729 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.1182 | 0.0834 | 0.1555 | 323 | 1938 | 0.0000 |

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
