# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: c7943dcb091a7e094479c111ea5aff963f59422908460222c467df3841c99c50, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: c7943dcb091a7e094479c111ea5aff963f59422908460222c467df3841c99c50 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 90f5a0a501684ec089963c22ac713acf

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
| C4 vs C0 | psnr_in_capped100 | higher | 41.9980 | 41.2758 | 42.6920 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 33.4969 | 32.5079 | 34.5425 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 53.5929 | 53.3574 | 53.8218 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 51.2712 | 50.5232 | 51.9464 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0136 | 0.0111 | 0.0164 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0013 | 0.0012 | 0.0015 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0009 | 0.0008 | 0.0010 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7840 | 0.7492 | 0.8174 | 734 | 1792 | 0.0000 |
| C0 | testr_det_R | 0.7566 | 0.7257 | 0.7862 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.7701 | 0.7441 | 0.7951 | 847 | 3649 | 0.0000 |
| C0 | testr_e2e_none_P | 0.4760 | 0.4387 | 0.5160 | 734 | 1792 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4593 | 0.4232 | 0.4975 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.4675 | 0.4323 | 0.5048 | 847 | 3649 | 0.0000 |
| C0 | testr_e2e_full_P | 0.5335 | 0.4936 | 0.5743 | 734 | 1792 | 0.0000 |
| C0 | testr_e2e_full_R | 0.5148 | 0.4770 | 0.5551 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5240 | 0.4872 | 0.5625 | 847 | 3649 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7736 | 0.7396 | 0.8068 | 735 | 1811 | 0.0000 |
| C0 | abcnetv2_det_R | 0.7544 | 0.7255 | 0.7824 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7639 | 0.7377 | 0.7895 | 847 | 3668 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.4682 | 0.4291 | 0.5083 | 735 | 1811 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4567 | 0.4207 | 0.4936 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.4624 | 0.4265 | 0.4991 | 847 | 3668 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.5257 | 0.4850 | 0.5669 | 735 | 1811 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.5127 | 0.4749 | 0.5515 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5191 | 0.4816 | 0.5574 | 847 | 3668 | 0.0000 |
| C0 | crop_acc_all | 0.6026 | 0.5617 | 0.6438 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.4458 | 0.3966 | 0.4949 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0476 | 0.0000 | 0.1333 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9412 | 0.8759 | 0.9809 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1124 | 0.0750 | 0.1561 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8965 | 0.8594 | 0.9357 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.4100 | 0.3322 | 0.4886 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6372 | 0.5644 | 0.7150 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7831 | 0.7387 | 0.8254 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2245 | 0.1720 | 0.2814 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8764 | 0.8405 | 0.9103 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1079 | 0.0729 | 0.1469 | 396 | 1789 | 0.0000 |
| C4 | testr_det_P | 0.7872 | 0.7525 | 0.8203 | 741 | 1795 | 0.0000 |
| C4 | testr_det_R | 0.7609 | 0.7294 | 0.7909 | 847 | 1857 | 0.0000 |
| C4 | testr_det_F1 | 0.7738 | 0.7472 | 0.7997 | 847 | 3652 | 0.0000 |
| C4 | testr_e2e_none_P | 0.5214 | 0.4835 | 0.5612 | 741 | 1795 | 0.0000 |
| C4 | testr_e2e_none_R | 0.5040 | 0.4680 | 0.5421 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.5126 | 0.4773 | 0.5498 | 847 | 3652 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5894 | 0.5505 | 0.6297 | 741 | 1795 | 0.0000 |
| C4 | testr_e2e_full_R | 0.5697 | 0.5323 | 0.6078 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.5794 | 0.5442 | 0.6164 | 847 | 3652 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7835 | 0.7497 | 0.8161 | 744 | 1815 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7658 | 0.7376 | 0.7933 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7745 | 0.7485 | 0.7995 | 847 | 3672 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.5058 | 0.4672 | 0.5459 | 744 | 1815 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.4943 | 0.4585 | 0.5308 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.5000 | 0.4649 | 0.5368 | 847 | 3672 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.5747 | 0.5349 | 0.6150 | 744 | 1815 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.5617 | 0.5241 | 0.5987 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.5681 | 0.5319 | 0.6045 | 847 | 3672 | 0.0000 |
| C4 | crop_acc_all | 0.6532 | 0.6118 | 0.6931 | 847 | 1857 | 0.0000 |
| C4 | crop_cer_all | 0.3664 | 0.3144 | 0.4205 | 847 | 6360 | 0.0000 |
| C4 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C4 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C4 | crop_acc_12-16 | 0.0476 | 0.0000 | 0.1333 | 31 | 63 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9845 | 0.9116 | 1.0283 | 31 | 323 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1686 | 0.1216 | 0.2207 | 148 | 338 | 0.0000 |
| C4 | crop_cer_16-24 | 0.7994 | 0.7360 | 0.8637 | 148 | 1401 | 0.0000 |
| C4 | crop_acc_24-32 | 0.5267 | 0.4515 | 0.6019 | 176 | 300 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3947 | 0.3337 | 0.4567 | 176 | 1064 | 0.0000 |
| C4 | crop_acc_32-48 | 0.8344 | 0.7941 | 0.8727 | 315 | 604 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1739 | 0.1215 | 0.2342 | 315 | 1777 | 0.0000 |
| C4 | crop_acc_48+ | 0.8927 | 0.8581 | 0.9244 | 396 | 550 | 0.0000 |
| C4 | crop_cer_48+ | 0.0883 | 0.0561 | 0.1267 | 396 | 1789 | 0.0000 |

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
