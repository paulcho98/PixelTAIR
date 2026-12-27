# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55, accepted because of --weights-sha256**

Dataset: satext, level 1, 1000 images

Weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run c60a22cb2a72472fba9b872c84bb0515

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
| C4 vs C0 | psnr_in_capped100 | higher | 38.7805 | 38.2513 | 39.2916 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 35.6183 | 34.8944 | 36.3485 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 51.1251 | 50.9462 | 51.3023 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 49.9752 | 49.7066 | 50.2359 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0302 | 0.0263 | 0.0343 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0012 | 0.0011 | 0.0013 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0007 | 0.0006 | 0.0007 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8860 | 0.8649 | 0.9067 | 615 | 956 | 0.0000 |
| C0 | testr_det_R | 0.3840 | 0.3543 | 0.4146 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.5357 | 0.5047 | 0.5664 | 1000 | 3162 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5607 | 0.5235 | 0.5968 | 615 | 956 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2430 | 0.2184 | 0.2685 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.3390 | 0.3099 | 0.3687 | 1000 | 3162 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7207 | 0.6880 | 0.7516 | 615 | 956 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3123 | 0.2848 | 0.3411 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.4358 | 0.4051 | 0.4668 | 1000 | 3162 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8760 | 0.8493 | 0.9005 | 610 | 960 | 0.0000 |
| C0 | abcnetv2_det_R | 0.3812 | 0.3515 | 0.4126 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.5313 | 0.5003 | 0.5624 | 1000 | 3166 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5656 | 0.5273 | 0.6032 | 610 | 960 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2461 | 0.2216 | 0.2722 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.3430 | 0.3134 | 0.3735 | 1000 | 3166 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7208 | 0.6862 | 0.7540 | 610 | 960 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3137 | 0.2861 | 0.3424 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.4371 | 0.4062 | 0.4684 | 1000 | 3166 | 0.0000 |
| C0 | crop_acc_all | 0.3607 | 0.3329 | 0.3896 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5444 | 0.5135 | 0.5745 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.9206 | 1.0769 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0250 | 0.0000 | 0.0575 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0392 | 0.9535 | 1.1493 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0100 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9799 | 0.9479 | 1.0164 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1365 | 0.1015 | 0.1745 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.7491 | 0.7097 | 0.7875 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3970 | 0.3361 | 0.4595 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.4339 | 0.3779 | 0.4906 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.6060 | 0.5449 | 0.6658 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2327 | 0.1842 | 0.2823 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8673 | 0.8316 | 0.9016 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0666 | 0.0441 | 0.0914 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.9059 | 0.8876 | 0.9231 | 656 | 1010 | 0.0000 |
| C4 | testr_det_R | 0.4148 | 0.3840 | 0.4464 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.5690 | 0.5385 | 0.5989 | 1000 | 3216 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6208 | 0.5859 | 0.6549 | 656 | 1010 | 0.0000 |
| C4 | testr_e2e_none_R | 0.2842 | 0.2585 | 0.3114 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3899 | 0.3604 | 0.4200 | 1000 | 3216 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7634 | 0.7334 | 0.7923 | 656 | 1010 | 0.0000 |
| C4 | testr_e2e_full_R | 0.3495 | 0.3214 | 0.3785 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.4795 | 0.4490 | 0.5094 | 1000 | 3216 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8820 | 0.8567 | 0.9056 | 653 | 1025 | 0.0000 |
| C4 | abcnetv2_det_R | 0.4098 | 0.3794 | 0.4413 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.5596 | 0.5295 | 0.5899 | 1000 | 3231 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6156 | 0.5810 | 0.6499 | 653 | 1025 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.2860 | 0.2603 | 0.3133 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3906 | 0.3612 | 0.4203 | 1000 | 3231 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7434 | 0.7117 | 0.7741 | 653 | 1025 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.3454 | 0.3167 | 0.3751 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4717 | 0.4412 | 0.5025 | 1000 | 3231 | 0.0000 |
| C4 | crop_acc_all | 0.4055 | 0.3758 | 0.4363 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.5118 | 0.4796 | 0.5431 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9556 | 0.8776 | 1.0741 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0278 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 1.0478 | 0.9647 | 1.1553 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0159 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9861 | 0.9532 | 1.0241 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1842 | 0.1445 | 0.2269 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.7115 | 0.6686 | 0.7547 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4545 | 0.3926 | 0.5191 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3562 | 0.3031 | 0.4114 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.6902 | 0.6319 | 0.7477 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1908 | 0.1442 | 0.2412 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.9158 | 0.8854 | 0.9435 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0449 | 0.0261 | 0.0666 | 323 | 1938 | 0.0000 |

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
