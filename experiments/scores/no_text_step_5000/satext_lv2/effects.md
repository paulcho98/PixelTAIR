# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: c7943dcb091a7e094479c111ea5aff963f59422908460222c467df3841c99c50, accepted because of --weights-sha256**

Dataset: satext, level 2, 1000 images

Weights: c7943dcb091a7e094479c111ea5aff963f59422908460222c467df3841c99c50 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run ddd276de981543f99bad7b8b73b66c44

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
| C4 vs C0 | psnr_in_capped100 | higher | 31.5181 | 30.7612 | 32.2506 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 27.5672 | 26.9149 | 28.2128 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 49.6366 | 49.3843 | 49.8837 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 47.3463 | 46.9273 | 47.7657 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0321 | 0.0293 | 0.0349 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0018 | 0.0017 | 0.0020 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0009 | 0.0008 | 0.0010 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7813 | 0.7573 | 0.8049 | 846 | 1733 | 0.0000 |
| C0 | testr_det_R | 0.6138 | 0.5841 | 0.6443 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6875 | 0.6635 | 0.7116 | 1000 | 3939 | 0.0000 |
| C0 | testr_e2e_none_P | 0.2776 | 0.2510 | 0.3048 | 846 | 1733 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2180 | 0.1954 | 0.2417 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2442 | 0.2200 | 0.2691 | 1000 | 3939 | 0.0000 |
| C0 | testr_e2e_full_P | 0.3705 | 0.3405 | 0.4010 | 846 | 1733 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2910 | 0.2656 | 0.3181 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3260 | 0.2993 | 0.3534 | 1000 | 3939 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7518 | 0.7246 | 0.7782 | 870 | 1857 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6328 | 0.6035 | 0.6618 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6872 | 0.6628 | 0.7111 | 1000 | 4063 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2612 | 0.2352 | 0.2876 | 870 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2199 | 0.1971 | 0.2438 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2387 | 0.2151 | 0.2631 | 1000 | 4063 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.3473 | 0.3179 | 0.3770 | 870 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2924 | 0.2663 | 0.3193 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3175 | 0.2907 | 0.3449 | 1000 | 4063 | 0.0000 |
| C0 | crop_acc_all | 0.2831 | 0.2575 | 0.3101 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6143 | 0.5854 | 0.6430 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.9310 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9454 | 0.9216 | 0.9734 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0000 | 0.0000 | 0.0000 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9487 | 0.9207 | 0.9847 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0576 | 0.0360 | 0.0823 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8505 | 0.8219 | 0.8788 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2424 | 0.1880 | 0.2994 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5802 | 0.5185 | 0.6431 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.4728 | 0.4075 | 0.5385 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3496 | 0.2910 | 0.4124 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8265 | 0.7855 | 0.8661 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.1094 | 0.0795 | 0.1417 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.8041 | 0.7808 | 0.8261 | 863 | 1746 | 0.0000 |
| C4 | testr_det_R | 0.6364 | 0.6070 | 0.6665 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.7105 | 0.6870 | 0.7338 | 1000 | 3952 | 0.0000 |
| C4 | testr_e2e_none_P | 0.3677 | 0.3393 | 0.3968 | 863 | 1746 | 0.0000 |
| C4 | testr_e2e_none_R | 0.2910 | 0.2660 | 0.3179 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3249 | 0.2992 | 0.3521 | 1000 | 3952 | 0.0000 |
| C4 | testr_e2e_full_P | 0.4868 | 0.4569 | 0.5165 | 863 | 1746 | 0.0000 |
| C4 | testr_e2e_full_R | 0.3853 | 0.3579 | 0.4140 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.4302 | 0.4027 | 0.4581 | 1000 | 3952 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7747 | 0.7472 | 0.8009 | 883 | 1851 | 0.0000 |
| C4 | abcnetv2_det_R | 0.6500 | 0.6212 | 0.6790 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7069 | 0.6826 | 0.7311 | 1000 | 4057 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.3485 | 0.3201 | 0.3776 | 883 | 1851 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.2924 | 0.2674 | 0.3190 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3180 | 0.2920 | 0.3448 | 1000 | 4057 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.4630 | 0.4329 | 0.4931 | 883 | 1851 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.3885 | 0.3608 | 0.4171 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4225 | 0.3949 | 0.4506 | 1000 | 4057 | 0.0000 |
| C4 | crop_acc_all | 0.3727 | 0.3449 | 0.4024 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.4871 | 0.4578 | 0.5152 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9778 | 0.9310 | 1.0000 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9181 | 0.8840 | 0.9556 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0208 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9030 | 0.8737 | 0.9351 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1513 | 0.1173 | 0.1882 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.6662 | 0.6279 | 0.7032 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4182 | 0.3567 | 0.4813 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3737 | 0.3199 | 0.4285 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.6223 | 0.5600 | 0.6831 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.2041 | 0.1611 | 0.2492 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8801 | 0.8456 | 0.9127 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0609 | 0.0395 | 0.0844 | 323 | 1938 | 0.0000 |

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
