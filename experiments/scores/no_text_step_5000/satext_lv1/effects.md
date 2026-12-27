# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: c7943dcb091a7e094479c111ea5aff963f59422908460222c467df3841c99c50, accepted because of --weights-sha256**

Dataset: satext, level 1, 1000 images

Weights: c7943dcb091a7e094479c111ea5aff963f59422908460222c467df3841c99c50 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: c70aa8b164981b878050634f6d9b307848dd9c56e0db691b7bcce0f311e3df02 (/work/pixeltair_runs/manifests/satext_test_lv1.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 74986b3427f4416280618c41c9420a0f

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
| C4 vs C0 | psnr_in_capped100 | higher | 33.2159 | 32.4886 | 33.9384 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 29.4032 | 28.7630 | 30.0564 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 50.6814 | 50.4801 | 50.8821 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 49.1180 | 48.7683 | 49.4569 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0231 | 0.0209 | 0.0255 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0012 | 0.0012 | 0.0013 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0006 | 0.0005 | 0.0006 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8088 | 0.7867 | 0.8299 | 854 | 1700 | 0.0000 |
| C0 | testr_det_R | 0.6233 | 0.5945 | 0.6526 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.7040 | 0.6808 | 0.7272 | 1000 | 3906 | 0.0000 |
| C0 | testr_e2e_none_P | 0.3188 | 0.2898 | 0.3480 | 854 | 1700 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2457 | 0.2216 | 0.2705 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2775 | 0.2516 | 0.3038 | 1000 | 3906 | 0.0000 |
| C0 | testr_e2e_full_P | 0.4306 | 0.3992 | 0.4625 | 854 | 1700 | 0.0000 |
| C0 | testr_e2e_full_R | 0.3318 | 0.3043 | 0.3600 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3748 | 0.3465 | 0.4036 | 1000 | 3906 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7873 | 0.7623 | 0.8119 | 870 | 1815 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6478 | 0.6192 | 0.6760 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7108 | 0.6872 | 0.7337 | 1000 | 4021 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2953 | 0.2669 | 0.3245 | 870 | 1815 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2430 | 0.2188 | 0.2686 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2666 | 0.2406 | 0.2930 | 1000 | 4021 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.4050 | 0.3736 | 0.4369 | 870 | 1815 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.3332 | 0.3053 | 0.3619 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3656 | 0.3367 | 0.3950 | 1000 | 4021 | 0.0000 |
| C0 | crop_acc_all | 0.3122 | 0.2851 | 0.3405 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.5620 | 0.5337 | 0.5898 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9556 | 0.8906 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9642 | 0.9257 | 1.0149 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0208 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9465 | 0.9152 | 0.9867 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0740 | 0.0481 | 0.1053 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.7882 | 0.7570 | 0.8203 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2818 | 0.2250 | 0.3423 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.4918 | 0.4365 | 0.5470 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.5543 | 0.4899 | 0.6174 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2544 | 0.2066 | 0.3038 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8418 | 0.8024 | 0.8807 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.0831 | 0.0577 | 0.1105 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8216 | 0.8006 | 0.8418 | 861 | 1698 | 0.0000 |
| C4 | testr_det_R | 0.6324 | 0.6035 | 0.6618 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7147 | 0.6919 | 0.7374 | 1000 | 3904 | 0.0000 |
| C4 | testr_e2e_none_P | 0.4028 | 0.3733 | 0.4332 | 861 | 1698 | 0.0000 |
| C4 | testr_e2e_none_R | 0.3101 | 0.2845 | 0.3369 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3504 | 0.3238 | 0.3781 | 1000 | 3904 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5312 | 0.5009 | 0.5625 | 861 | 1698 | 0.0000 |
| C4 | testr_e2e_full_R | 0.4089 | 0.3806 | 0.4384 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.4621 | 0.4338 | 0.4909 | 1000 | 3904 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7971 | 0.7728 | 0.8212 | 878 | 1804 | 0.0000 |
| C4 | abcnetv2_det_R | 0.6519 | 0.6229 | 0.6806 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7172 | 0.6935 | 0.7406 | 1000 | 4010 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.3753 | 0.3460 | 0.4058 | 878 | 1804 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.3069 | 0.2812 | 0.3343 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3377 | 0.3112 | 0.3659 | 1000 | 4010 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.4950 | 0.4648 | 0.5265 | 878 | 1804 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.4048 | 0.3763 | 0.4352 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4454 | 0.4170 | 0.4753 | 1000 | 4010 | 0.0000 |
| C4 | crop_acc_all | 0.3931 | 0.3641 | 0.4231 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.4669 | 0.4368 | 0.4964 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9111 | 0.8571 | 0.9737 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0167 | 0.0000 | 0.0435 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9386 | 0.9180 | 0.9596 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0179 | 0.0055 | 0.0344 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9225 | 0.8763 | 0.9821 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1628 | 0.1270 | 0.2023 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.6298 | 0.5945 | 0.6660 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4303 | 0.3684 | 0.4942 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3343 | 0.2862 | 0.3839 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.6821 | 0.6240 | 0.7395 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1750 | 0.1346 | 0.2179 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8954 | 0.8654 | 0.9252 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0470 | 0.0288 | 0.0679 | 323 | 1938 | 0.0000 |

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
