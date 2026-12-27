# Effects

**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3, accepted because of --weights-sha256**

Dataset: satext, level 3, 1000 images

Weights: 5a994f21affe6984cbdc888264825f580df63d29baf131cb14e184e084c98ee3 (NOT THE RELEASED ONE, /work/pixeltair_runs/train/sentence/weights/ema-step-5000.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 09adb0dd04c12e7fde2f5949fff612928fd0471ce0b2f3bdad47280d407cd21d (/work/pixeltair_runs/manifests/satext_test_lv3.jsonl)

Runner code: 647e7cf4c4173f7a7e2c2558ea51e7f43e76ce022226839d9a3e94c1dfb5409a, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 536649a979124de68ff1a4066509be56

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

- not computed (cells not requested): text (C2-C0)
- not computed (cells not requested): focus (C3-C2)
- not computed (cells not requested): binding (C4-C3)
- not computed (cells not requested): position (C6-C2)
- not computed (cells not requested): position (C7-C4)
- not computed (cells not requested): slot (C4u-C4)

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.7358 | 0.7452 | -0.0094 | -0.0339 | 0.0148 | False | 901 | 1764 | 1523 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.5884 | 0.5145 | 0.0739 | 0.0567 | 0.0916 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.6539 | 0.6087 | 0.0452 | 0.0285 | 0.0622 | True | 1000 | 3970 | 3729 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.4076 | 0.2324 | 0.1752 | 0.1488 | 0.2017 | True | 901 | 1764 | 1523 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.3259 | 0.1605 | 0.1655 | 0.1460 | 0.1862 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.3622 | 0.1899 | 0.1724 | 0.1511 | 0.1946 | True | 1000 | 3970 | 3729 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.5232 | 0.3263 | 0.1969 | 0.1669 | 0.2271 | True | 901 | 1764 | 1523 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.4184 | 0.2253 | 0.1931 | 0.1712 | 0.2153 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.4650 | 0.2666 | 0.1984 | 0.1742 | 0.2224 | True | 1000 | 3970 | 3729 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7118 | 0.7151 | -0.0033 | -0.0267 | 0.0200 | False | 906 | 1884 | 1667 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6079 | 0.5403 | 0.0675 | 0.0519 | 0.0833 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.6557 | 0.6155 | 0.0402 | 0.0242 | 0.0563 | True | 1000 | 4090 | 3873 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.3806 | 0.2112 | 0.1694 | 0.1449 | 0.1946 | True | 906 | 1884 | 1667 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.3250 | 0.1596 | 0.1655 | 0.1460 | 0.1857 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.3506 | 0.1818 | 0.1688 | 0.1479 | 0.1903 | True | 1000 | 4090 | 3873 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.4867 | 0.2909 | 0.1958 | 0.1681 | 0.2247 | True | 906 | 1884 | 1667 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.4157 | 0.2199 | 0.1958 | 0.1742 | 0.2183 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.4484 | 0.2505 | 0.1980 | 0.1749 | 0.2220 | True | 1000 | 4090 | 3873 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.3963 | 0.1986 | 0.1977 | 0.1763 | 0.2202 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.4907 | 0.7239 | -0.2332 | -0.2582 | -0.2083 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 1.0000 | 0.8889 | 0.1111 | 0.0270 | 0.2222 | True | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0167 | 0.0000 | 0.0167 | 0.0000 | 0.0566 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 1.0410 | 1.0017 | 0.0392 | -0.0754 | 0.1809 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0238 | 0.0030 | 0.0208 | 0.0067 | 0.0374 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.8929 | 0.9805 | -0.0876 | -0.1406 | -0.0326 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.2056 | 0.0164 | 0.1891 | 0.1468 | 0.2353 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.6258 | 0.9282 | -0.3024 | -0.3487 | -0.2562 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.4152 | 0.1091 | 0.3061 | 0.2492 | 0.3654 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.4007 | 0.7878 | -0.3872 | -0.4518 | -0.3244 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.6549 | 0.3207 | 0.3342 | 0.2775 | 0.3936 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.2155 | 0.5039 | -0.2885 | -0.3452 | -0.2350 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.8801 | 0.6760 | 0.2041 | 0.1626 | 0.2466 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0846 | 0.2281 | -0.1434 | -0.1783 | -0.1104 | True | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 24.7007 | 24.0939 | 25.3093 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 22.6804 | 22.1047 | 23.2533 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 37.3936 | 37.0395 | 37.7317 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 34.1538 | 33.7976 | 34.5180 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0934 | 0.0872 | 0.0999 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0292 | 0.0268 | 0.0318 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0265 | 0.0242 | 0.0290 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7452 | 0.7165 | 0.7726 | 790 | 1523 | 0.0000 |
| C0 | testr_det_R | 0.5145 | 0.4841 | 0.5452 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6087 | 0.5809 | 0.6361 | 1000 | 3729 | 0.0000 |
| C0 | testr_e2e_none_P | 0.2324 | 0.2048 | 0.2604 | 790 | 1523 | 0.0000 |
| C0 | testr_e2e_none_R | 0.1605 | 0.1398 | 0.1822 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.1899 | 0.1665 | 0.2136 | 1000 | 3729 | 0.0000 |
| C0 | testr_e2e_full_P | 0.3263 | 0.2945 | 0.3590 | 790 | 1523 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2253 | 0.2006 | 0.2512 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.2666 | 0.2396 | 0.2946 | 1000 | 3729 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7151 | 0.6870 | 0.7420 | 824 | 1667 | 0.0000 |
| C0 | abcnetv2_det_R | 0.5403 | 0.5103 | 0.5708 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6155 | 0.5886 | 0.6419 | 1000 | 3873 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2112 | 0.1855 | 0.2376 | 824 | 1667 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.1596 | 0.1387 | 0.1812 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.1818 | 0.1588 | 0.2049 | 1000 | 3873 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.2909 | 0.2611 | 0.3217 | 824 | 1667 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2199 | 0.1950 | 0.2456 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.2505 | 0.2237 | 0.2778 | 1000 | 3873 | 0.0000 |
| C0 | crop_acc_all | 0.1986 | 0.1756 | 0.2227 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.7239 | 0.6958 | 0.7519 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.8889 | 0.8333 | 0.9524 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 1.0017 | 0.9513 | 1.0597 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0030 | 0.0000 | 0.0098 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9805 | 0.9443 | 1.0208 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0164 | 0.0065 | 0.0281 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9282 | 0.9072 | 0.9493 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.1091 | 0.0623 | 0.1626 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7878 | 0.7202 | 0.8546 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.3207 | 0.2593 | 0.3826 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.5039 | 0.4427 | 0.5686 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.6760 | 0.6253 | 0.7257 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.2281 | 0.1818 | 0.2777 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.7358 | 0.7066 | 0.7636 | 885 | 1764 | 0.0000 |
| C1 | testr_det_R | 0.5884 | 0.5583 | 0.6189 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.6539 | 0.6268 | 0.6805 | 1000 | 3970 | 0.0000 |
| C1 | testr_e2e_none_P | 0.4076 | 0.3773 | 0.4385 | 885 | 1764 | 0.0000 |
| C1 | testr_e2e_none_R | 0.3259 | 0.2981 | 0.3544 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.3622 | 0.3340 | 0.3910 | 1000 | 3970 | 0.0000 |
| C1 | testr_e2e_full_P | 0.5232 | 0.4914 | 0.5551 | 885 | 1764 | 0.0000 |
| C1 | testr_e2e_full_R | 0.4184 | 0.3877 | 0.4496 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.4650 | 0.4347 | 0.4956 | 1000 | 3970 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7118 | 0.6805 | 0.7414 | 896 | 1884 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6079 | 0.5779 | 0.6381 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.6557 | 0.6281 | 0.6827 | 1000 | 4090 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.3806 | 0.3507 | 0.4109 | 896 | 1884 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.3250 | 0.2973 | 0.3539 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.3506 | 0.3225 | 0.3793 | 1000 | 4090 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.4867 | 0.4549 | 0.5193 | 896 | 1884 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.4157 | 0.3850 | 0.4467 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.4484 | 0.4185 | 0.4788 | 1000 | 4090 | 0.0000 |
| C1 | crop_acc_all | 0.3963 | 0.3656 | 0.4282 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.4907 | 0.4581 | 0.5231 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 1.0000 | 0.9062 | 1.1111 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0167 | 0.0000 | 0.0566 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 1.0410 | 0.9497 | 1.1657 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.0238 | 0.0090 | 0.0412 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.8929 | 0.8505 | 0.9421 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.2056 | 0.1615 | 0.2541 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.6258 | 0.5765 | 0.6757 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.4152 | 0.3487 | 0.4817 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.4007 | 0.3372 | 0.4673 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.6549 | 0.5941 | 0.7139 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.2155 | 0.1659 | 0.2701 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.8801 | 0.8457 | 0.9125 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0846 | 0.0527 | 0.1235 | 323 | 1938 | 0.0000 |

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
