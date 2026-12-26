# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55, accepted because of --weights-sha256**

Dataset: realtext, 847 images

Weights: 43a2e2762afb6c25237b57295b25e73583b6cdbf4fc503ecbac1c854157b8d55 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/no_text_ocr_loss/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 97773ecdb6644c93af329ba40cc886ad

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
| C4 vs C0 | psnr_in_capped100 | higher | 44.9833 | 44.4588 | 45.5015 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 40.1657 | 39.2042 | 41.1822 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 54.2299 | 54.0595 | 54.3943 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 53.3492 | 53.1134 | 53.5852 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0262 | 0.0207 | 0.0323 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0014 | 0.0013 | 0.0016 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0009 | 0.0008 | 0.0009 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.8642 | 0.8415 | 0.8855 | 605 | 1200 | 0.0000 |
| C0 | testr_det_R | 0.5584 | 0.5162 | 0.6011 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.6784 | 0.6445 | 0.7109 | 847 | 3057 | 0.0000 |
| C0 | testr_e2e_none_P | 0.6975 | 0.6672 | 0.7273 | 605 | 1200 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4507 | 0.4135 | 0.4897 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.5476 | 0.5143 | 0.5813 | 847 | 3057 | 0.0000 |
| C0 | testr_e2e_full_P | 0.7633 | 0.7349 | 0.7907 | 605 | 1200 | 0.0000 |
| C0 | testr_e2e_full_R | 0.4933 | 0.4538 | 0.5339 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5993 | 0.5658 | 0.6330 | 847 | 3057 | 0.0000 |
| C0 | abcnetv2_det_P | 0.8867 | 0.8641 | 0.9074 | 596 | 1183 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5649 | 0.5226 | 0.6073 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6901 | 0.6556 | 0.7233 | 847 | 3040 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.7109 | 0.6791 | 0.7415 | 596 | 1183 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4529 | 0.4153 | 0.4918 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.5533 | 0.5189 | 0.5875 | 847 | 3040 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.7692 | 0.7392 | 0.7975 | 596 | 1183 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.4900 | 0.4507 | 0.5305 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.5987 | 0.5642 | 0.6334 | 847 | 3040 | 0.0000 |
| C0 | crop_acc_all | 0.6403 | 0.6024 | 0.6790 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.3918 | 0.3450 | 0.4382 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 0.8333 | 0.5000 | 1.5000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0317 | 0.0000 | 0.1017 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9752 | 0.9120 | 1.1107 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1657 | 0.1164 | 0.2172 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8208 | 0.7622 | 0.8797 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.4867 | 0.4134 | 0.5587 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.5028 | 0.4315 | 0.5755 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.8278 | 0.7874 | 0.8668 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.1773 | 0.1259 | 0.2348 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8818 | 0.8462 | 0.9143 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.0961 | 0.0650 | 0.1300 | 396 | 1789 | 0.0000 |
| C4 | testr_det_P | 0.8679 | 0.8462 | 0.8885 | 631 | 1249 | 0.0000 |
| C4 | testr_det_R | 0.5837 | 0.5417 | 0.6260 | 847 | 1857 | 0.0000 |
| C4 | testr_det_F1 | 0.6980 | 0.6651 | 0.7293 | 847 | 3106 | 0.0000 |
| C4 | testr_e2e_none_P | 0.7022 | 0.6725 | 0.7315 | 631 | 1249 | 0.0000 |
| C4 | testr_e2e_none_R | 0.4723 | 0.4346 | 0.5119 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.5647 | 0.5321 | 0.5981 | 847 | 3106 | 0.0000 |
| C4 | testr_e2e_full_P | 0.7646 | 0.7370 | 0.7911 | 631 | 1249 | 0.0000 |
| C4 | testr_e2e_full_R | 0.5143 | 0.4749 | 0.5552 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.6149 | 0.5821 | 0.6474 | 847 | 3106 | 0.0000 |
| C4 | abcnetv2_det_P | 0.8902 | 0.8686 | 0.9104 | 620 | 1220 | 0.0000 |
| C4 | abcnetv2_det_R | 0.5848 | 0.5432 | 0.6261 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7059 | 0.6725 | 0.7379 | 847 | 3077 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.7172 | 0.6857 | 0.7472 | 620 | 1220 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.4712 | 0.4335 | 0.5097 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.5687 | 0.5348 | 0.6029 | 847 | 3077 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.7762 | 0.7465 | 0.8040 | 620 | 1220 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.5100 | 0.4712 | 0.5497 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.6155 | 0.5819 | 0.6490 | 847 | 3077 | 0.0000 |
| C4 | crop_acc_all | 0.6694 | 0.6302 | 0.7078 | 847 | 1857 | 0.0000 |
| C4 | crop_cer_all | 0.3502 | 0.3039 | 0.3973 | 847 | 6360 | 0.0000 |
| C4 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C4 | crop_cer_8-12 | 0.8333 | 0.5000 | 1.5000 | 2 | 6 | 0.1348 |
| C4 | crop_acc_12-16 | 0.0317 | 0.0000 | 0.1017 | 31 | 63 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9536 | 0.9059 | 1.0441 | 31 | 323 | 0.0000 |
| C4 | crop_acc_16-24 | 0.2012 | 0.1472 | 0.2557 | 148 | 338 | 0.0000 |
| C4 | crop_cer_16-24 | 0.7823 | 0.7179 | 0.8473 | 148 | 1401 | 0.0000 |
| C4 | crop_acc_24-32 | 0.5500 | 0.4768 | 0.6222 | 176 | 300 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3938 | 0.3199 | 0.4711 | 176 | 1064 | 0.0000 |
| C4 | crop_acc_32-48 | 0.8477 | 0.8079 | 0.8856 | 315 | 604 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1452 | 0.0999 | 0.1962 | 315 | 1777 | 0.0000 |
| C4 | crop_acc_48+ | 0.9018 | 0.8688 | 0.9320 | 396 | 550 | 0.0000 |
| C4 | crop_cer_48+ | 0.0788 | 0.0502 | 0.1112 | 396 | 1789 | 0.0000 |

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
