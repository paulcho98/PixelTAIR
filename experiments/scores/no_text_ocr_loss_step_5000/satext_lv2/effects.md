# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 4a38465b94b547d88cb5cc0f00213e5b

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
| C4 vs C0 | psnr_in_capped100 | higher | 37.8582 | 37.3178 | 38.3820 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 34.1596 | 33.4442 | 34.8782 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 50.2744 | 50.0722 | 50.4744 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 48.7700 | 48.4350 | 49.1028 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0466 | 0.0410 | 0.0525 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0018 | 0.0017 | 0.0020 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0010 | 0.0009 | 0.0011 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8695 | 0.8444 | 0.8940 | 559 | 858 | 0.0000 |
| C0 | testr_det_R | 0.3382 | 0.3096 | 0.3681 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.4869 | 0.4556 | 0.5191 | 1000 | 3064 | 0.0000 |
| C0 | testr_e2e_none_P | 0.5524 | 0.5131 | 0.5903 | 559 | 858 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2149 | 0.1922 | 0.2392 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.3094 | 0.2812 | 0.3385 | 1000 | 3064 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7086 | 0.6751 | 0.7416 | 559 | 858 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2756 | 0.2496 | 0.3026 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3969 | 0.3665 | 0.4275 | 1000 | 3064 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8667 | 0.8384 | 0.8929 | 559 | 863 | 0.0000 |
| C0 | abcnetv2_det_R | 0.3391 | 0.3098 | 0.3697 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.4875 | 0.4548 | 0.5199 | 1000 | 3069 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.5504 | 0.5100 | 0.5897 | 559 | 863 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2153 | 0.1921 | 0.2398 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.3095 | 0.2805 | 0.3392 | 1000 | 3069 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7115 | 0.6756 | 0.7459 | 559 | 863 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2783 | 0.2519 | 0.3061 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.4001 | 0.3691 | 0.4312 | 1000 | 3069 | 0.0000 |
| C0 | crop_acc_all | 0.3182 | 0.2904 | 0.3476 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5957 | 0.5647 | 0.6262 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 1.0000 | 1.0000 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9676 | 0.9357 | 1.0017 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0158 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9955 | 0.9639 | 1.0334 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0905 | 0.0590 | 0.1267 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8425 | 0.8061 | 0.8775 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3273 | 0.2610 | 0.3947 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.4986 | 0.4373 | 0.5599 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5217 | 0.4586 | 0.5851 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2919 | 0.2393 | 0.3465 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8444 | 0.8060 | 0.8808 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0975 | 0.0684 | 0.1283 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8975 | 0.8766 | 0.9174 | 613 | 917 | 0.0000 |
| C4 | testr_det_R | 0.3731 | 0.3442 | 0.4038 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.5271 | 0.4964 | 0.5582 | 1000 | 3123 | 0.0000 |
| C4 | testr_e2e_none_P | 0.6161 | 0.5792 | 0.6529 | 613 | 917 | 0.0000 |
| C4 | testr_e2e_none_R | 0.2561 | 0.2314 | 0.2822 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3618 | 0.3324 | 0.3918 | 1000 | 3123 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7557 | 0.7252 | 0.7856 | 613 | 917 | 0.0000 |
| C4 | testr_e2e_full_R | 0.3141 | 0.2871 | 0.3425 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.4438 | 0.4134 | 0.4747 | 1000 | 3123 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8816 | 0.8562 | 0.9049 | 617 | 929 | 0.0000 |
| C4 | abcnetv2_det_R | 0.3713 | 0.3415 | 0.4023 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.5225 | 0.4912 | 0.5543 | 1000 | 3135 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.6114 | 0.5739 | 0.6479 | 617 | 929 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.2575 | 0.2333 | 0.2843 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3624 | 0.3332 | 0.3927 | 1000 | 3135 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7600 | 0.7281 | 0.7905 | 617 | 929 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.3200 | 0.2928 | 0.3492 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4504 | 0.4199 | 0.4816 | 1000 | 3135 | 0.0000 |
| C4 | crop_acc_all | 0.3732 | 0.3437 | 0.4028 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.5461 | 0.5138 | 0.5774 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9556 | 0.9000 | 1.0000 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9966 | 0.9471 | 1.0568 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0158 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9704 | 0.9357 | 1.0070 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1299 | 0.0958 | 0.1674 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.7855 | 0.7457 | 0.8251 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4424 | 0.3753 | 0.5118 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.4046 | 0.3439 | 0.4664 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.6223 | 0.5598 | 0.6827 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.2377 | 0.1870 | 0.2916 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8954 | 0.8626 | 0.9260 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0593 | 0.0347 | 0.0886 | 323 | 1938 | 0.0000 |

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
