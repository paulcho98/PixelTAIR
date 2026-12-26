# Effects

Dataset: satext, level 2, 1000 images

Weights: f99dcd6323767eb1deecfab031f2f58a4428a863aa201fdde9c6d9e17ef7c154 (released, /work/ScaleSR/weights/ScaleSR-LoRA/scalesr_v1.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 67a3f9cfa180f487f58f113c1c6b83affc44c621b8a7c7459f7987f53c72676e (/work/pixeltair_runs/manifests/satext_test_lv2.jsonl)

Runner code: 6994cc705bf2bf1a852d6dc74ea1af391efbbb8d6240737e83dadef7bfcef615, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 205f7bb463684e8bb7f3760b6664d14b

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.7777 | 0.7581 | 0.0196 | -0.0004 | 0.0390 | False | 879 | 1826 | 1728 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.6437 | 0.5938 | 0.0499 | 0.0331 | 0.0661 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7044 | 0.6660 | 0.0384 | 0.0231 | 0.0535 | True | 1000 | 4032 | 3934 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.4047 | 0.2674 | 0.1373 | 0.1153 | 0.1595 | True | 879 | 1826 | 1728 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.3350 | 0.2094 | 0.1256 | 0.1090 | 0.1429 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.3666 | 0.2349 | 0.1317 | 0.1133 | 0.1503 | True | 1000 | 4032 | 3934 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.5279 | 0.3692 | 0.1587 | 0.1344 | 0.1836 | True | 879 | 1826 | 1728 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.4370 | 0.2892 | 0.1478 | 0.1295 | 0.1663 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.4782 | 0.3244 | 0.1538 | 0.1339 | 0.1744 | True | 1000 | 4032 | 3934 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7437 | 0.7330 | 0.0106 | -0.0069 | 0.0278 | False | 880 | 1970 | 1869 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.6641 | 0.6210 | 0.0431 | 0.0282 | 0.0584 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7016 | 0.6724 | 0.0292 | 0.0156 | 0.0431 | True | 1000 | 4176 | 4075 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.3711 | 0.2418 | 0.1292 | 0.1103 | 0.1489 | True | 880 | 1970 | 1869 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.3314 | 0.2049 | 0.1265 | 0.1102 | 0.1435 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.3501 | 0.2218 | 0.1283 | 0.1112 | 0.1461 | True | 1000 | 4176 | 4075 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.4888 | 0.3371 | 0.1518 | 0.1293 | 0.1744 | True | 880 | 1970 | 1869 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.4365 | 0.2856 | 0.1510 | 0.1324 | 0.1699 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.4612 | 0.3092 | 0.1520 | 0.1325 | 0.1719 | True | 1000 | 4176 | 4075 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.4162 | 0.2702 | 0.1460 | 0.1284 | 0.1642 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.4531 | 0.6344 | -0.1813 | -0.2036 | -0.1601 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C1-C0 | crop_cer_<8 | lower | 0.9778 | 0.9778 | 0.0000 | -0.0750 | 0.1200 | False | 10 | 45 | 45 | 0.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0083 | -0.0083 | -0.0283 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| text | C1-C0 | crop_cer_8-12 | lower | 0.9352 | 0.9283 | 0.0068 | -0.0327 | 0.0446 | False | 65 | 586 | 586 | 0.0000 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0417 | 0.0000 | 0.0417 | 0.0194 | 0.0669 | True | 171 | 336 | 336 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.8461 | 0.9626 | -0.1166 | -0.1587 | -0.0739 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.2138 | 0.0411 | 0.1727 | 0.1383 | 0.2084 | True | 327 | 608 | 608 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.6054 | 0.8748 | -0.2694 | -0.3148 | -0.2246 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.4848 | 0.2152 | 0.2697 | 0.2195 | 0.3234 | True | 219 | 330 | 330 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.3376 | 0.6230 | -0.2853 | -0.3467 | -0.2278 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.6630 | 0.4592 | 0.2038 | 0.1578 | 0.2557 | True | 249 | 368 | 368 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.1913 | 0.3708 | -0.1795 | -0.2229 | -0.1410 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.9005 | 0.8138 | 0.0867 | 0.0551 | 0.1203 | True | 323 | 392 | 392 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0562 | 0.1176 | -0.0614 | -0.0847 | -0.0404 | True | 323 | 1938 | 1938 | 0.0000 |
| text | C2-C0 | testr_det_P | higher | 0.7568 | 0.7581 | -0.0013 | -0.0207 | 0.0180 | False | 877 | 1772 | 1728 | 0.0000 |
| text | C2-C0 | testr_det_R | higher | 0.6079 | 0.5938 | 0.0141 | -0.0009 | 0.0288 | False | 1000 | 2206 | 2206 | 0.0000 |
| text | C2-C0 | testr_det_F1 | higher | 0.6742 | 0.6660 | 0.0082 | -0.0054 | 0.0226 | False | 1000 | 3978 | 3934 | 0.0000 |
| text | C2-C0 | testr_e2e_none_P | higher | 0.3499 | 0.2674 | 0.0825 | 0.0662 | 0.0996 | True | 877 | 1772 | 1728 | 0.0000 |
| text | C2-C0 | testr_e2e_none_R | higher | 0.2811 | 0.2094 | 0.0716 | 0.0597 | 0.0840 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C2-C0 | testr_e2e_none_F1 | higher | 0.3117 | 0.2349 | 0.0768 | 0.0636 | 0.0906 | True | 1000 | 3978 | 3934 | 0.0000 |
| text | C2-C0 | testr_e2e_full_P | higher | 0.4661 | 0.3692 | 0.0969 | 0.0779 | 0.1170 | True | 877 | 1772 | 1728 | 0.0000 |
| text | C2-C0 | testr_e2e_full_R | higher | 0.3744 | 0.2892 | 0.0852 | 0.0723 | 0.0990 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C2-C0 | testr_e2e_full_F1 | higher | 0.4153 | 0.3244 | 0.0909 | 0.0763 | 0.1067 | True | 1000 | 3978 | 3934 | 0.0000 |
| text | C2-C0 | abcnetv2_det_P | higher | 0.7273 | 0.7330 | -0.0057 | -0.0212 | 0.0100 | False | 883 | 1929 | 1869 | 0.0000 |
| text | C2-C0 | abcnetv2_det_R | higher | 0.6360 | 0.6210 | 0.0150 | 0.0018 | 0.0283 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C2-C0 | abcnetv2_det_F1 | higher | 0.6786 | 0.6724 | 0.0062 | -0.0060 | 0.0186 | False | 1000 | 4135 | 4075 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_none_P | higher | 0.3162 | 0.2418 | 0.0744 | 0.0602 | 0.0891 | True | 883 | 1929 | 1869 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_none_R | higher | 0.2765 | 0.2049 | 0.0716 | 0.0597 | 0.0841 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_none_F1 | higher | 0.2950 | 0.2218 | 0.0732 | 0.0608 | 0.0863 | True | 1000 | 4135 | 4075 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_full_P | higher | 0.4230 | 0.3371 | 0.0859 | 0.0699 | 0.1027 | True | 883 | 1929 | 1869 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_full_R | higher | 0.3699 | 0.2856 | 0.0843 | 0.0716 | 0.0976 | True | 1000 | 2206 | 2206 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_full_F1 | higher | 0.3947 | 0.3092 | 0.0855 | 0.0720 | 0.0998 | True | 1000 | 4135 | 4075 | 0.0000 |
| text | C2-C0 | crop_acc_all | higher | 0.3589 | 0.2702 | 0.0887 | 0.0751 | 0.1028 | True | 1000 | 2165 | 2165 | 0.0000 |
| text | C2-C0 | crop_cer_all | lower | 0.5182 | 0.6344 | -0.1162 | -0.1319 | -0.1013 | True | 1000 | 11411 | 11411 | 0.0000 |
| text | C2-C0 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| text | C2-C0 | crop_cer_<8 | lower | 0.9778 | 0.9778 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 45 | 45 | 0.0000 |
| text | C2-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0083 | -0.0083 | -0.0283 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| text | C2-C0 | crop_cer_8-12 | lower | 0.9437 | 0.9283 | 0.0154 | -0.0278 | 0.0614 | False | 65 | 586 | 586 | 0.0000 |
| text | C2-C0 | crop_acc_12-16 | higher | 0.0119 | 0.0000 | 0.0119 | 0.0026 | 0.0255 | True | 171 | 336 | 336 | 0.0000 |
| text | C2-C0 | crop_cer_12-16 | lower | 0.9180 | 0.9626 | -0.0446 | -0.0725 | -0.0200 | True | 171 | 1793 | 1793 | 0.0000 |
| text | C2-C0 | crop_acc_16-24 | higher | 0.1069 | 0.0411 | 0.0658 | 0.0430 | 0.0905 | True | 327 | 608 | 608 | 0.0000 |
| text | C2-C0 | crop_cer_16-24 | lower | 0.7293 | 0.8748 | -0.1455 | -0.1785 | -0.1148 | True | 327 | 3244 | 3244 | 0.0000 |
| text | C2-C0 | crop_acc_24-32 | higher | 0.4091 | 0.2152 | 0.1939 | 0.1479 | 0.2428 | True | 219 | 330 | 330 | 0.0000 |
| text | C2-C0 | crop_cer_24-32 | lower | 0.3950 | 0.6230 | -0.2279 | -0.2812 | -0.1810 | True | 219 | 1777 | 1777 | 0.0000 |
| text | C2-C0 | crop_acc_32-48 | higher | 0.6141 | 0.4592 | 0.1549 | 0.1199 | 0.1944 | True | 249 | 368 | 368 | 0.0000 |
| text | C2-C0 | crop_cer_32-48 | lower | 0.2318 | 0.3708 | -0.1391 | -0.1725 | -0.1097 | True | 249 | 2028 | 2028 | 0.0000 |
| text | C2-C0 | crop_acc_48+ | higher | 0.8852 | 0.8138 | 0.0714 | 0.0439 | 0.1008 | True | 323 | 392 | 392 | 0.0000 |
| text | C2-C0 | crop_cer_48+ | lower | 0.0681 | 0.1176 | -0.0495 | -0.0689 | -0.0316 | True | 323 | 1938 | 1938 | 0.0000 |
| focus | C3-C2 | testr_det_P | higher | 0.7781 | 0.7568 | 0.0213 | 0.0074 | 0.0353 | True | 877 | 1735 | 1772 | 0.0000 |
| focus | C3-C2 | testr_det_R | higher | 0.6120 | 0.6079 | 0.0041 | -0.0030 | 0.0112 | False | 1000 | 2206 | 2206 | 0.0000 |
| focus | C3-C2 | testr_det_F1 | higher | 0.6851 | 0.6742 | 0.0109 | 0.0033 | 0.0185 | True | 1000 | 3941 | 3978 | 0.0000 |
| focus | C3-C2 | testr_e2e_none_P | higher | 0.3562 | 0.3499 | 0.0063 | -0.0020 | 0.0148 | False | 877 | 1735 | 1772 | 0.0000 |
| focus | C3-C2 | testr_e2e_none_R | higher | 0.2801 | 0.2811 | -0.0009 | -0.0046 | 0.0028 | False | 1000 | 2206 | 2206 | 0.0000 |
| focus | C3-C2 | testr_e2e_none_F1 | higher | 0.3136 | 0.3117 | 0.0019 | -0.0031 | 0.0069 | False | 1000 | 3941 | 3978 | 0.0000 |
| focus | C3-C2 | testr_e2e_full_P | higher | 0.4755 | 0.4661 | 0.0094 | -0.0021 | 0.0211 | False | 877 | 1735 | 1772 | 0.0000 |
| focus | C3-C2 | testr_e2e_full_R | higher | 0.3740 | 0.3744 | -0.0005 | -0.0062 | 0.0054 | False | 1000 | 2206 | 2206 | 0.0000 |
| focus | C3-C2 | testr_e2e_full_F1 | higher | 0.4187 | 0.4153 | 0.0034 | -0.0038 | 0.0107 | False | 1000 | 3941 | 3978 | 0.0000 |
| focus | C3-C2 | abcnetv2_det_P | higher | 0.7495 | 0.7273 | 0.0221 | 0.0120 | 0.0325 | True | 882 | 1868 | 1929 | 0.0000 |
| focus | C3-C2 | abcnetv2_det_R | higher | 0.6346 | 0.6360 | -0.0014 | -0.0074 | 0.0045 | False | 1000 | 2206 | 2206 | 0.0000 |
| focus | C3-C2 | abcnetv2_det_F1 | higher | 0.6873 | 0.6786 | 0.0087 | 0.0028 | 0.0147 | True | 1000 | 4074 | 4135 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_none_P | higher | 0.3271 | 0.3162 | 0.0109 | 0.0040 | 0.0177 | True | 882 | 1868 | 1929 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_none_R | higher | 0.2770 | 0.2765 | 0.0005 | -0.0036 | 0.0046 | False | 1000 | 2206 | 2206 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_none_F1 | higher | 0.3000 | 0.2950 | 0.0049 | 0.0001 | 0.0097 | True | 1000 | 4074 | 4135 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_full_P | higher | 0.4352 | 0.4230 | 0.0122 | 0.0031 | 0.0213 | True | 882 | 1868 | 1929 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_full_R | higher | 0.3685 | 0.3699 | -0.0014 | -0.0075 | 0.0045 | False | 1000 | 2206 | 2206 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_full_F1 | higher | 0.3991 | 0.3947 | 0.0044 | -0.0025 | 0.0111 | False | 1000 | 4074 | 4135 | 0.0000 |
| focus | C3-C2 | crop_acc_all | higher | 0.3570 | 0.3589 | -0.0018 | -0.0068 | 0.0032 | False | 1000 | 2165 | 2165 | 0.0000 |
| focus | C3-C2 | crop_cer_all | lower | 0.5255 | 0.5182 | 0.0073 | 0.0021 | 0.0126 | True | 1000 | 11411 | 11411 | 0.0000 |
| focus | C3-C2 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| focus | C3-C2 | crop_cer_<8 | lower | 0.9778 | 0.9778 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 45 | 45 | 0.0000 |
| focus | C3-C2 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| focus | C3-C2 | crop_cer_8-12 | lower | 0.9488 | 0.9437 | 0.0051 | -0.0294 | 0.0391 | False | 65 | 586 | 586 | 0.0000 |
| focus | C3-C2 | crop_acc_12-16 | higher | 0.0089 | 0.0119 | -0.0030 | -0.0102 | 0.0000 | False | 171 | 336 | 336 | 0.0000 |
| focus | C3-C2 | crop_cer_12-16 | lower | 0.9275 | 0.9180 | 0.0095 | -0.0043 | 0.0235 | False | 171 | 1793 | 1793 | 0.0000 |
| focus | C3-C2 | crop_acc_16-24 | higher | 0.1135 | 0.1069 | 0.0066 | -0.0035 | 0.0185 | False | 327 | 608 | 608 | 0.0000 |
| focus | C3-C2 | crop_cer_16-24 | lower | 0.7312 | 0.7293 | 0.0018 | -0.0091 | 0.0124 | False | 327 | 3244 | 3244 | 0.0000 |
| focus | C3-C2 | crop_acc_24-32 | higher | 0.4061 | 0.4091 | -0.0030 | -0.0214 | 0.0152 | False | 219 | 330 | 330 | 0.0000 |
| focus | C3-C2 | crop_cer_24-32 | lower | 0.4108 | 0.3950 | 0.0158 | 0.0000 | 0.0360 | False | 219 | 1777 | 1777 | 0.0000 |
| focus | C3-C2 | crop_acc_32-48 | higher | 0.6033 | 0.6141 | -0.0109 | -0.0267 | 0.0031 | False | 249 | 368 | 368 | 0.0000 |
| focus | C3-C2 | crop_cer_32-48 | lower | 0.2416 | 0.2318 | 0.0099 | 0.0004 | 0.0206 | True | 249 | 2028 | 2028 | 0.0000 |
| focus | C3-C2 | crop_acc_48+ | higher | 0.8801 | 0.8852 | -0.0051 | -0.0158 | 0.0049 | False | 323 | 392 | 392 | 0.0000 |
| focus | C3-C2 | crop_cer_48+ | lower | 0.0728 | 0.0681 | 0.0046 | -0.0006 | 0.0104 | False | 323 | 1938 | 1938 | 0.0000 |
| binding | C4-C3 | testr_det_P | higher | 0.7858 | 0.7781 | 0.0077 | -0.0013 | 0.0166 | False | 855 | 1737 | 1735 | 0.0000 |
| binding | C4-C3 | testr_det_R | higher | 0.6188 | 0.6120 | 0.0068 | -0.0027 | 0.0164 | False | 1000 | 2206 | 2206 | 0.0000 |
| binding | C4-C3 | testr_det_F1 | higher | 0.6924 | 0.6851 | 0.0073 | -0.0010 | 0.0156 | False | 1000 | 3943 | 3941 | 0.0000 |
| binding | C4-C3 | testr_e2e_none_P | higher | 0.3811 | 0.3562 | 0.0249 | 0.0145 | 0.0357 | True | 855 | 1737 | 1735 | 0.0000 |
| binding | C4-C3 | testr_e2e_none_R | higher | 0.3001 | 0.2801 | 0.0199 | 0.0126 | 0.0278 | True | 1000 | 2206 | 2206 | 0.0000 |
| binding | C4-C3 | testr_e2e_none_F1 | higher | 0.3358 | 0.3136 | 0.0222 | 0.0138 | 0.0308 | True | 1000 | 3943 | 3941 | 0.0000 |
| binding | C4-C3 | testr_e2e_full_P | higher | 0.5014 | 0.4755 | 0.0259 | 0.0129 | 0.0390 | True | 855 | 1737 | 1735 | 0.0000 |
| binding | C4-C3 | testr_e2e_full_R | higher | 0.3948 | 0.3740 | 0.0209 | 0.0114 | 0.0304 | True | 1000 | 2206 | 2206 | 0.0000 |
| binding | C4-C3 | testr_e2e_full_F1 | higher | 0.4418 | 0.4187 | 0.0231 | 0.0127 | 0.0337 | True | 1000 | 3943 | 3941 | 0.0000 |
| binding | C4-C3 | abcnetv2_det_P | higher | 0.7505 | 0.7495 | 0.0011 | -0.0082 | 0.0100 | False | 861 | 1884 | 1868 | 0.0000 |
| binding | C4-C3 | abcnetv2_det_R | higher | 0.6410 | 0.6346 | 0.0063 | -0.0036 | 0.0161 | False | 1000 | 2206 | 2206 | 0.0000 |
| binding | C4-C3 | abcnetv2_det_F1 | higher | 0.6914 | 0.6873 | 0.0042 | -0.0044 | 0.0125 | False | 1000 | 4090 | 4074 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_none_P | higher | 0.3466 | 0.3271 | 0.0195 | 0.0099 | 0.0295 | True | 861 | 1884 | 1868 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_none_R | higher | 0.2960 | 0.2770 | 0.0190 | 0.0116 | 0.0269 | True | 1000 | 2206 | 2206 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_none_F1 | higher | 0.3193 | 0.3000 | 0.0194 | 0.0112 | 0.0279 | True | 1000 | 4090 | 4074 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_full_P | higher | 0.4581 | 0.4352 | 0.0228 | 0.0112 | 0.0346 | True | 861 | 1884 | 1868 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_full_R | higher | 0.3912 | 0.3685 | 0.0227 | 0.0137 | 0.0322 | True | 1000 | 2206 | 2206 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_full_F1 | higher | 0.4220 | 0.3991 | 0.0229 | 0.0131 | 0.0330 | True | 1000 | 4090 | 4074 | 0.0000 |
| binding | C4-C3 | crop_acc_all | higher | 0.3820 | 0.3570 | 0.0249 | 0.0163 | 0.0340 | True | 1000 | 2165 | 2165 | 0.0000 |
| binding | C4-C3 | crop_cer_all | lower | 0.5031 | 0.5255 | -0.0223 | -0.0327 | -0.0117 | True | 1000 | 11411 | 11411 | 0.0000 |
| binding | C4-C3 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| binding | C4-C3 | crop_cer_<8 | lower | 0.9556 | 0.9778 | -0.0222 | -0.0750 | 0.0000 | False | 10 | 45 | 45 | 0.0000 |
| binding | C4-C3 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| binding | C4-C3 | crop_cer_8-12 | lower | 0.9266 | 0.9488 | -0.0222 | -0.0541 | 0.0069 | False | 65 | 586 | 586 | 0.0000 |
| binding | C4-C3 | crop_acc_12-16 | higher | 0.0089 | 0.0089 | 0.0000 | 0.0000 | 0.0000 | False | 171 | 336 | 336 | 0.0000 |
| binding | C4-C3 | crop_cer_12-16 | lower | 0.9241 | 0.9275 | -0.0033 | -0.0302 | 0.0309 | False | 171 | 1793 | 1793 | 0.0000 |
| binding | C4-C3 | crop_acc_16-24 | higher | 0.1530 | 0.1135 | 0.0395 | 0.0178 | 0.0625 | True | 327 | 608 | 608 | 0.0000 |
| binding | C4-C3 | crop_cer_16-24 | lower | 0.6967 | 0.7312 | -0.0345 | -0.0589 | -0.0077 | True | 327 | 3244 | 3244 | 0.0000 |
| binding | C4-C3 | crop_acc_24-32 | higher | 0.4515 | 0.4061 | 0.0455 | 0.0187 | 0.0741 | True | 219 | 330 | 330 | 0.0000 |
| binding | C4-C3 | crop_cer_24-32 | lower | 0.3832 | 0.4108 | -0.0276 | -0.0507 | -0.0064 | True | 219 | 1777 | 1777 | 0.0000 |
| binding | C4-C3 | crop_acc_32-48 | higher | 0.6413 | 0.6033 | 0.0380 | 0.0141 | 0.0648 | True | 249 | 368 | 368 | 0.0000 |
| binding | C4-C3 | crop_cer_32-48 | lower | 0.2110 | 0.2416 | -0.0306 | -0.0482 | -0.0145 | True | 249 | 2028 | 2028 | 0.0000 |
| binding | C4-C3 | crop_acc_48+ | higher | 0.8827 | 0.8801 | 0.0026 | -0.0054 | 0.0120 | False | 323 | 392 | 392 | 0.0000 |
| binding | C4-C3 | crop_cer_48+ | lower | 0.0666 | 0.0728 | -0.0062 | -0.0133 | -0.0005 | True | 323 | 1938 | 1938 | 0.0000 |
| position | C6-C2 | testr_det_P | higher | 0.7600 | 0.7568 | 0.0033 | -0.0069 | 0.0137 | False | 873 | 1767 | 1772 | 0.0000 |
| position | C6-C2 | testr_det_R | higher | 0.6088 | 0.6079 | 0.0009 | -0.0058 | 0.0077 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C6-C2 | testr_det_F1 | higher | 0.6761 | 0.6742 | 0.0019 | -0.0047 | 0.0086 | False | 1000 | 3973 | 3978 | 0.0000 |
| position | C6-C2 | testr_e2e_none_P | higher | 0.3509 | 0.3499 | 0.0010 | -0.0064 | 0.0085 | False | 873 | 1767 | 1772 | 0.0000 |
| position | C6-C2 | testr_e2e_none_R | higher | 0.2811 | 0.2811 | 0.0000 | -0.0043 | 0.0044 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C6-C2 | testr_e2e_none_F1 | higher | 0.3121 | 0.3117 | 0.0004 | -0.0047 | 0.0057 | False | 1000 | 3973 | 3978 | 0.0000 |
| position | C6-C2 | testr_e2e_full_P | higher | 0.4629 | 0.4661 | -0.0032 | -0.0125 | 0.0062 | False | 873 | 1767 | 1772 | 0.0000 |
| position | C6-C2 | testr_e2e_full_R | higher | 0.3708 | 0.3744 | -0.0036 | -0.0093 | 0.0022 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C6-C2 | testr_e2e_full_F1 | higher | 0.4118 | 0.4153 | -0.0035 | -0.0100 | 0.0031 | False | 1000 | 3973 | 3978 | 0.0000 |
| position | C6-C2 | abcnetv2_det_P | higher | 0.7280 | 0.7273 | 0.0007 | -0.0065 | 0.0078 | False | 881 | 1919 | 1929 | 0.0000 |
| position | C6-C2 | abcnetv2_det_R | higher | 0.6333 | 0.6360 | -0.0027 | -0.0087 | 0.0032 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C6-C2 | abcnetv2_det_F1 | higher | 0.6773 | 0.6786 | -0.0013 | -0.0068 | 0.0042 | False | 1000 | 4125 | 4135 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_none_P | higher | 0.3179 | 0.3162 | 0.0016 | -0.0039 | 0.0073 | False | 881 | 1919 | 1929 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_none_R | higher | 0.2765 | 0.2765 | 0.0000 | -0.0040 | 0.0040 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_none_F1 | higher | 0.2958 | 0.2950 | 0.0007 | -0.0037 | 0.0052 | False | 1000 | 4125 | 4135 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_full_P | higher | 0.4252 | 0.4230 | 0.0022 | -0.0052 | 0.0096 | False | 881 | 1919 | 1929 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_full_R | higher | 0.3699 | 0.3699 | 0.0000 | -0.0056 | 0.0054 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_full_F1 | higher | 0.3956 | 0.3947 | 0.0010 | -0.0051 | 0.0070 | False | 1000 | 4125 | 4135 | 0.0000 |
| position | C6-C2 | crop_acc_all | higher | 0.3584 | 0.3589 | -0.0005 | -0.0051 | 0.0043 | False | 1000 | 2165 | 2165 | 0.0000 |
| position | C6-C2 | crop_cer_all | lower | 0.5189 | 0.5182 | 0.0007 | -0.0048 | 0.0065 | False | 1000 | 11411 | 11411 | 0.0000 |
| position | C6-C2 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| position | C6-C2 | crop_cer_<8 | lower | 0.9778 | 0.9778 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 45 | 45 | 0.0000 |
| position | C6-C2 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| position | C6-C2 | crop_cer_8-12 | lower | 0.9232 | 0.9437 | -0.0205 | -0.0551 | 0.0153 | False | 65 | 586 | 586 | 0.0000 |
| position | C6-C2 | crop_acc_12-16 | higher | 0.0060 | 0.0119 | -0.0060 | -0.0158 | 0.0000 | False | 171 | 336 | 336 | 0.0000 |
| position | C6-C2 | crop_cer_12-16 | lower | 0.9130 | 0.9180 | -0.0050 | -0.0233 | 0.0155 | False | 171 | 1793 | 1793 | 0.0000 |
| position | C6-C2 | crop_acc_16-24 | higher | 0.1118 | 0.1069 | 0.0049 | -0.0048 | 0.0149 | False | 327 | 608 | 608 | 0.0000 |
| position | C6-C2 | crop_cer_16-24 | lower | 0.7358 | 0.7293 | 0.0065 | -0.0060 | 0.0195 | False | 327 | 3244 | 3244 | 0.0000 |
| position | C6-C2 | crop_acc_24-32 | higher | 0.4091 | 0.4091 | 0.0000 | -0.0172 | 0.0168 | False | 219 | 330 | 330 | 0.0000 |
| position | C6-C2 | crop_cer_24-32 | lower | 0.4012 | 0.3950 | 0.0062 | -0.0108 | 0.0278 | False | 219 | 1777 | 1777 | 0.0000 |
| position | C6-C2 | crop_acc_32-48 | higher | 0.6196 | 0.6141 | 0.0054 | -0.0052 | 0.0169 | False | 249 | 368 | 368 | 0.0000 |
| position | C6-C2 | crop_cer_32-48 | lower | 0.2263 | 0.2318 | -0.0054 | -0.0112 | 0.0000 | False | 249 | 2028 | 2028 | 0.0000 |
| position | C6-C2 | crop_acc_48+ | higher | 0.8750 | 0.8852 | -0.0102 | -0.0210 | -0.0024 | True | 323 | 392 | 392 | 0.0000 |
| position | C6-C2 | crop_cer_48+ | lower | 0.0722 | 0.0681 | 0.0041 | 0.0010 | 0.0078 | True | 323 | 1938 | 1938 | 0.0000 |
| position | C7-C4 | testr_det_P | higher | 0.7821 | 0.7858 | -0.0038 | -0.0124 | 0.0047 | False | 855 | 1730 | 1737 | 0.0000 |
| position | C7-C4 | testr_det_R | higher | 0.6133 | 0.6188 | -0.0054 | -0.0130 | 0.0022 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C7-C4 | testr_det_F1 | higher | 0.6875 | 0.6924 | -0.0049 | -0.0114 | 0.0015 | False | 1000 | 3936 | 3943 | 0.0000 |
| position | C7-C4 | testr_e2e_none_P | higher | 0.3832 | 0.3811 | 0.0021 | -0.0051 | 0.0093 | False | 855 | 1730 | 1737 | 0.0000 |
| position | C7-C4 | testr_e2e_none_R | higher | 0.3005 | 0.3001 | 0.0005 | -0.0040 | 0.0048 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C7-C4 | testr_e2e_none_F1 | higher | 0.3369 | 0.3358 | 0.0011 | -0.0040 | 0.0061 | False | 1000 | 3936 | 3943 | 0.0000 |
| position | C7-C4 | testr_e2e_full_P | higher | 0.5058 | 0.5014 | 0.0043 | -0.0046 | 0.0133 | False | 855 | 1730 | 1737 | 0.0000 |
| position | C7-C4 | testr_e2e_full_R | higher | 0.3966 | 0.3948 | 0.0018 | -0.0034 | 0.0071 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C7-C4 | testr_e2e_full_F1 | higher | 0.4446 | 0.4418 | 0.0028 | -0.0033 | 0.0090 | False | 1000 | 3936 | 3943 | 0.0000 |
| position | C7-C4 | abcnetv2_det_P | higher | 0.7480 | 0.7505 | -0.0025 | -0.0079 | 0.0029 | False | 857 | 1893 | 1884 | 0.0000 |
| position | C7-C4 | abcnetv2_det_R | higher | 0.6419 | 0.6410 | 0.0009 | -0.0038 | 0.0057 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C7-C4 | abcnetv2_det_F1 | higher | 0.6909 | 0.6914 | -0.0005 | -0.0049 | 0.0038 | False | 1000 | 4099 | 4090 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_none_P | higher | 0.3418 | 0.3466 | -0.0048 | -0.0091 | -0.0005 | True | 857 | 1893 | 1884 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_none_R | higher | 0.2933 | 0.2960 | -0.0027 | -0.0059 | 0.0004 | False | 1000 | 2206 | 2206 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_none_F1 | higher | 0.3157 | 0.3193 | -0.0036 | -0.0071 | -0.0003 | True | 1000 | 4099 | 4090 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_full_P | higher | 0.4485 | 0.4581 | -0.0096 | -0.0164 | -0.0029 | True | 857 | 1893 | 1884 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_full_R | higher | 0.3849 | 0.3912 | -0.0063 | -0.0115 | -0.0013 | True | 1000 | 2206 | 2206 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_full_F1 | higher | 0.4142 | 0.4220 | -0.0078 | -0.0134 | -0.0021 | True | 1000 | 4099 | 4090 | 0.0000 |
| position | C7-C4 | crop_acc_all | higher | 0.3751 | 0.3820 | -0.0069 | -0.0121 | -0.0019 | True | 1000 | 2165 | 2165 | 0.0000 |
| position | C7-C4 | crop_cer_all | lower | 0.5070 | 0.5031 | 0.0039 | -0.0033 | 0.0102 | False | 1000 | 11411 | 11411 | 0.0000 |
| position | C7-C4 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| position | C7-C4 | crop_cer_<8 | lower | 0.9778 | 0.9556 | 0.0222 | 0.0000 | 0.0750 | False | 10 | 45 | 45 | 0.0000 |
| position | C7-C4 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| position | C7-C4 | crop_cer_8-12 | lower | 0.9437 | 0.9266 | 0.0171 | -0.0021 | 0.0353 | False | 65 | 586 | 586 | 0.0000 |
| position | C7-C4 | crop_acc_12-16 | higher | 0.0060 | 0.0089 | -0.0030 | -0.0100 | 0.0000 | False | 171 | 336 | 336 | 0.0000 |
| position | C7-C4 | crop_cer_12-16 | lower | 0.9013 | 0.9241 | -0.0229 | -0.0552 | 0.0017 | False | 171 | 1793 | 1793 | 0.0000 |
| position | C7-C4 | crop_acc_16-24 | higher | 0.1497 | 0.1530 | -0.0033 | -0.0128 | 0.0054 | False | 327 | 608 | 608 | 0.0000 |
| position | C7-C4 | crop_cer_16-24 | lower | 0.7145 | 0.6967 | 0.0179 | 0.0068 | 0.0300 | True | 327 | 3244 | 3244 | 0.0000 |
| position | C7-C4 | crop_acc_24-32 | higher | 0.4333 | 0.4515 | -0.0182 | -0.0375 | 0.0000 | False | 219 | 330 | 330 | 0.0000 |
| position | C7-C4 | crop_cer_24-32 | lower | 0.3776 | 0.3832 | -0.0056 | -0.0278 | 0.0094 | False | 219 | 1777 | 1777 | 0.0000 |
| position | C7-C4 | crop_acc_32-48 | higher | 0.6359 | 0.6413 | -0.0054 | -0.0190 | 0.0076 | False | 249 | 368 | 368 | 0.0000 |
| position | C7-C4 | crop_cer_32-48 | lower | 0.2189 | 0.2110 | 0.0079 | 0.0013 | 0.0148 | True | 249 | 2028 | 2028 | 0.0000 |
| position | C7-C4 | crop_acc_48+ | higher | 0.8724 | 0.8827 | -0.0102 | -0.0233 | 0.0000 | False | 323 | 392 | 392 | 0.0000 |
| position | C7-C4 | crop_cer_48+ | lower | 0.0717 | 0.0666 | 0.0052 | 0.0005 | 0.0107 | True | 323 | 1938 | 1938 | 0.0000 |
| slot | C4u-C4 | testr_det_P | higher | 0.7872 | 0.7858 | 0.0014 | -0.0097 | 0.0124 | False | 855 | 1725 | 1737 | 0.0000 |
| slot | C4u-C4 | testr_det_R | higher | 0.6156 | 0.6188 | -0.0032 | -0.0128 | 0.0064 | False | 1000 | 2206 | 2206 | 0.0000 |
| slot | C4u-C4 | testr_det_F1 | higher | 0.6909 | 0.6924 | -0.0014 | -0.0100 | 0.0070 | False | 1000 | 3931 | 3943 | 0.0000 |
| slot | C4u-C4 | testr_e2e_none_P | higher | 0.3687 | 0.3811 | -0.0124 | -0.0232 | -0.0017 | True | 855 | 1725 | 1737 | 0.0000 |
| slot | C4u-C4 | testr_e2e_none_R | higher | 0.2883 | 0.3001 | -0.0118 | -0.0191 | -0.0050 | True | 1000 | 2206 | 2206 | 0.0000 |
| slot | C4u-C4 | testr_e2e_none_F1 | higher | 0.3236 | 0.3358 | -0.0122 | -0.0206 | -0.0043 | True | 1000 | 3931 | 3943 | 0.0000 |
| slot | C4u-C4 | testr_e2e_full_P | higher | 0.4858 | 0.5014 | -0.0156 | -0.0283 | -0.0033 | True | 855 | 1725 | 1737 | 0.0000 |
| slot | C4u-C4 | testr_e2e_full_R | higher | 0.3799 | 0.3948 | -0.0150 | -0.0231 | -0.0071 | True | 1000 | 2206 | 2206 | 0.0000 |
| slot | C4u-C4 | testr_e2e_full_F1 | higher | 0.4264 | 0.4418 | -0.0154 | -0.0249 | -0.0063 | True | 1000 | 3931 | 3943 | 0.0000 |
| slot | C4u-C4 | abcnetv2_det_P | higher | 0.7500 | 0.7505 | -0.0005 | -0.0080 | 0.0070 | False | 859 | 1880 | 1884 | 0.0000 |
| slot | C4u-C4 | abcnetv2_det_R | higher | 0.6392 | 0.6410 | -0.0018 | -0.0088 | 0.0051 | False | 1000 | 2206 | 2206 | 0.0000 |
| slot | C4u-C4 | abcnetv2_det_F1 | higher | 0.6902 | 0.6914 | -0.0013 | -0.0078 | 0.0051 | False | 1000 | 4086 | 4090 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_none_P | higher | 0.3335 | 0.3466 | -0.0131 | -0.0214 | -0.0049 | True | 859 | 1880 | 1884 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_none_R | higher | 0.2842 | 0.2960 | -0.0118 | -0.0185 | -0.0050 | True | 1000 | 2206 | 2206 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_none_F1 | higher | 0.3069 | 0.3193 | -0.0124 | -0.0197 | -0.0052 | True | 1000 | 4086 | 4090 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_full_P | higher | 0.4372 | 0.4581 | -0.0208 | -0.0310 | -0.0107 | True | 859 | 1880 | 1884 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_full_R | higher | 0.3726 | 0.3912 | -0.0186 | -0.0265 | -0.0108 | True | 1000 | 2206 | 2206 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_full_F1 | higher | 0.4023 | 0.4220 | -0.0197 | -0.0283 | -0.0110 | True | 1000 | 4086 | 4090 | 0.0000 |
| slot | C4u-C4 | crop_acc_all | higher | 0.3607 | 0.3820 | -0.0212 | -0.0296 | -0.0134 | True | 1000 | 2165 | 2165 | 0.0000 |
| slot | C4u-C4 | crop_cer_all | lower | 0.5279 | 0.5031 | 0.0248 | 0.0160 | 0.0336 | True | 1000 | 11411 | 11411 | 0.0000 |
| slot | C4u-C4 | crop_acc_<8 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 10 | 11 | 11 | 0.0000 |
| slot | C4u-C4 | crop_cer_<8 | lower | 0.9778 | 0.9556 | 0.0222 | 0.0000 | 0.0750 | False | 10 | 45 | 45 | 0.0000 |
| slot | C4u-C4 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 65 | 120 | 120 | 0.0000 |
| slot | C4u-C4 | crop_cer_8-12 | lower | 0.9283 | 0.9266 | 0.0017 | -0.0281 | 0.0263 | False | 65 | 586 | 586 | 0.0000 |
| slot | C4u-C4 | crop_acc_12-16 | higher | 0.0060 | 0.0089 | -0.0030 | -0.0101 | 0.0000 | False | 171 | 336 | 336 | 0.0000 |
| slot | C4u-C4 | crop_cer_12-16 | lower | 0.9509 | 0.9241 | 0.0268 | -0.0033 | 0.0615 | False | 171 | 1793 | 1793 | 0.0000 |
| slot | C4u-C4 | crop_acc_16-24 | higher | 0.1102 | 0.1530 | -0.0428 | -0.0627 | -0.0250 | True | 327 | 608 | 608 | 0.0000 |
| slot | C4u-C4 | crop_cer_16-24 | lower | 0.7426 | 0.6967 | 0.0459 | 0.0232 | 0.0668 | True | 327 | 3244 | 3244 | 0.0000 |
| slot | C4u-C4 | crop_acc_24-32 | higher | 0.4273 | 0.4515 | -0.0242 | -0.0509 | 0.0029 | False | 219 | 330 | 330 | 0.0000 |
| slot | C4u-C4 | crop_cer_24-32 | lower | 0.4147 | 0.3832 | 0.0315 | 0.0151 | 0.0483 | True | 219 | 1777 | 1777 | 0.0000 |
| slot | C4u-C4 | crop_acc_32-48 | higher | 0.6250 | 0.6413 | -0.0163 | -0.0394 | 0.0056 | False | 249 | 368 | 368 | 0.0000 |
| slot | C4u-C4 | crop_cer_32-48 | lower | 0.2204 | 0.2110 | 0.0094 | -0.0010 | 0.0206 | False | 249 | 2028 | 2028 | 0.0000 |
| slot | C4u-C4 | crop_acc_48+ | higher | 0.8699 | 0.8827 | -0.0128 | -0.0282 | 0.0023 | False | 323 | 392 | 392 | 0.0000 |
| slot | C4u-C4 | crop_cer_48+ | lower | 0.0712 | 0.0666 | 0.0046 | -0.0012 | 0.0110 | False | 323 | 1938 | 1938 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 28.3080 | 27.6824 | 28.9302 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 25.8264 | 25.2162 | 26.4276 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 41.2105 | 40.8813 | 41.5260 | 1000 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 38.0332 | 37.6203 | 38.4491 | 1000 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0483 | 0.0444 | 0.0524 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0118 | 0.0108 | 0.0130 | 1000 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0104 | 0.0093 | 0.0115 | 1000 | 0 |  |  | 0.0000 |
| C2 vs C0 | psnr_in_capped100 | higher | 29.6236 | 28.9588 | 30.2842 | 1000 | 0 | 0 | 0 | 0.0000 |
| C2 vs C0 | psnr_in_pooled | higher | 26.8665 | 26.2730 | 27.4580 | 1000 | 0 | 0 |  | 0.0000 |
| C2 vs C0 | psnr_out_capped100 | higher | 42.6557 | 42.2998 | 42.9959 | 1000 | 0 | 0 | 0 | 0.0000 |
| C2 vs C0 | psnr_out_pooled | higher | 38.9074 | 38.4576 | 39.3676 | 1000 | 0 | 0 |  | 0.0000 |
| C2 vs C0 | lpips_in | lower | 0.0432 | 0.0395 | 0.0469 | 1000 | 0 |  |  | 0.0000 |
| C2 vs C0 | lpips_out | lower | 0.0097 | 0.0087 | 0.0107 | 1000 | 0 |  |  | 0.0000 |
| C2 vs C0 | lpips_out_isolated | lower | 0.0085 | 0.0075 | 0.0095 | 1000 | 0 |  |  | 0.0000 |
| C3 vs C0 | psnr_in_capped100 | higher | 30.3021 | 29.6109 | 30.9949 | 1000 | 0 | 0 | 0 | 0.0000 |
| C3 vs C0 | psnr_in_pooled | higher | 27.0415 | 26.4392 | 27.6410 | 1000 | 0 | 0 |  | 0.0000 |
| C3 vs C0 | psnr_out_capped100 | higher | 48.0387 | 47.7746 | 48.3020 | 1000 | 0 | 0 | 0 | 0.0000 |
| C3 vs C0 | psnr_out_pooled | higher | 45.6653 | 45.2767 | 46.0688 | 1000 | 0 | 0 |  | 0.0000 |
| C3 vs C0 | lpips_in | lower | 0.0401 | 0.0365 | 0.0437 | 1000 | 0 |  |  | 0.0000 |
| C3 vs C0 | lpips_out | lower | 0.0025 | 0.0024 | 0.0027 | 1000 | 0 |  |  | 0.0000 |
| C3 vs C0 | lpips_out_isolated | lower | 0.0014 | 0.0013 | 0.0015 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | psnr_in_capped100 | higher | 30.7840 | 30.0735 | 31.4750 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 27.2194 | 26.6136 | 27.8344 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 48.6459 | 48.3959 | 48.8928 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 46.4947 | 46.0990 | 46.8909 | 1000 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0369 | 0.0336 | 0.0403 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0022 | 0.0020 | 0.0024 | 1000 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0011 | 0.0010 | 0.0012 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 32.2017 | 31.4862 | 32.8880 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 28.3876 | 27.7485 | 29.0290 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 48.9749 | 48.7278 | 49.2176 | 1000 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 46.8323 | 46.4235 | 47.2426 | 1000 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0319 | 0.0289 | 0.0351 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0019 | 0.0018 | 0.0021 | 1000 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0010 | 0.0010 | 0.0012 | 1000 | 0 |  |  | 0.0000 |
| C6 vs C0 | psnr_in_capped100 | higher | 29.9035 | 29.2323 | 30.5621 | 1000 | 0 | 0 | 0 | 0.0000 |
| C6 vs C0 | psnr_in_pooled | higher | 27.0213 | 26.4208 | 27.6117 | 1000 | 0 | 0 |  | 0.0000 |
| C6 vs C0 | psnr_out_capped100 | higher | 42.9133 | 42.5646 | 43.2463 | 1000 | 0 | 0 | 0 | 0.0000 |
| C6 vs C0 | psnr_out_pooled | higher | 39.2556 | 38.8046 | 39.7198 | 1000 | 0 | 0 |  | 0.0000 |
| C6 vs C0 | lpips_in | lower | 0.0413 | 0.0377 | 0.0449 | 1000 | 0 |  |  | 0.0000 |
| C6 vs C0 | lpips_out | lower | 0.0090 | 0.0081 | 0.0101 | 1000 | 0 |  |  | 0.0000 |
| C6 vs C0 | lpips_out_isolated | lower | 0.0079 | 0.0070 | 0.0089 | 1000 | 0 |  |  | 0.0000 |
| C7 vs C0 | psnr_in_capped100 | higher | 31.0921 | 30.3850 | 31.7848 | 1000 | 0 | 0 | 0 | 0.0000 |
| C7 vs C0 | psnr_in_pooled | higher | 27.4093 | 26.8022 | 28.0278 | 1000 | 0 | 0 |  | 0.0000 |
| C7 vs C0 | psnr_out_capped100 | higher | 48.8174 | 48.5719 | 49.0601 | 1000 | 0 | 0 | 0 | 0.0000 |
| C7 vs C0 | psnr_out_pooled | higher | 46.7308 | 46.3380 | 47.1235 | 1000 | 0 | 0 |  | 0.0000 |
| C7 vs C0 | lpips_in | lower | 0.0351 | 0.0318 | 0.0384 | 1000 | 0 |  |  | 0.0000 |
| C7 vs C0 | lpips_out | lower | 0.0021 | 0.0019 | 0.0023 | 1000 | 0 |  |  | 0.0000 |
| C7 vs C0 | lpips_out_isolated | lower | 0.0011 | 0.0010 | 0.0012 | 1000 | 0 |  |  | 0.0000 |
| C4u vs C0 | psnr_in_capped100 | higher | 32.3348 | 31.6328 | 33.0277 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4u vs C0 | psnr_in_pooled | higher | 28.0433 | 27.4122 | 28.6862 | 1000 | 0 | 0 |  | 0.0000 |
| C4u vs C0 | psnr_out_capped100 | higher | 49.1258 | 48.8913 | 49.3583 | 1000 | 0 | 0 | 0 | 0.0000 |
| C4u vs C0 | psnr_out_pooled | higher | 47.1816 | 46.7884 | 47.5737 | 1000 | 0 | 0 |  | 0.0000 |
| C4u vs C0 | lpips_in | lower | 0.0291 | 0.0262 | 0.0321 | 1000 | 0 |  |  | 0.0000 |
| C4u vs C0 | lpips_out | lower | 0.0019 | 0.0017 | 0.0020 | 1000 | 0 |  |  | 0.0000 |
| C4u vs C0 | lpips_out_isolated | lower | 0.0010 | 0.0009 | 0.0011 | 1000 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7581 | 0.7320 | 0.7835 | 810 | 1728 | 0.0000 |
| C0 | testr_det_R | 0.5938 | 0.5639 | 0.6241 | 1000 | 2206 | 0.0000 |
| C0 | testr_det_F1 | 0.6660 | 0.6419 | 0.6902 | 1000 | 3934 | 0.0000 |
| C0 | testr_e2e_none_P | 0.2674 | 0.2416 | 0.2937 | 810 | 1728 | 0.0000 |
| C0 | testr_e2e_none_R | 0.2094 | 0.1877 | 0.2321 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.2349 | 0.2117 | 0.2584 | 1000 | 3934 | 0.0000 |
| C0 | testr_e2e_full_P | 0.3692 | 0.3395 | 0.3990 | 810 | 1728 | 0.0000 |
| C0 | testr_e2e_full_R | 0.2892 | 0.2637 | 0.3159 | 1000 | 2206 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.3244 | 0.2979 | 0.3515 | 1000 | 3934 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7330 | 0.7052 | 0.7608 | 823 | 1869 | 0.0000 |
| C0 | abcnetv2_det_R | 0.6210 | 0.5923 | 0.6503 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.6724 | 0.6481 | 0.6965 | 1000 | 4075 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.2418 | 0.2170 | 0.2676 | 823 | 1869 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.2049 | 0.1834 | 0.2275 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.2218 | 0.1995 | 0.2453 | 1000 | 4075 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.3371 | 0.3070 | 0.3675 | 823 | 1869 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.2856 | 0.2593 | 0.3130 | 1000 | 2206 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.3092 | 0.2820 | 0.3373 | 1000 | 4075 | 0.0000 |
| C0 | crop_acc_all | 0.2702 | 0.2449 | 0.2963 | 1000 | 2165 | 0.0000 |
| C0 | crop_cer_all | 0.6344 | 0.6055 | 0.6625 | 1000 | 11411 | 0.0000 |
| C0 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C0 | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C0 | crop_acc_8-12 | 0.0083 | 0.0000 | 0.0283 | 65 | 120 | 0.0000 |
| C0 | crop_cer_8-12 | 0.9283 | 0.9006 | 0.9563 | 65 | 586 | 0.0000 |
| C0 | crop_acc_12-16 | 0.0000 | 0.0000 | 0.0000 | 171 | 336 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9626 | 0.9387 | 0.9901 | 171 | 1793 | 0.0000 |
| C0 | crop_acc_16-24 | 0.0411 | 0.0239 | 0.0614 | 327 | 608 | 0.0000 |
| C0 | crop_cer_16-24 | 0.8748 | 0.8482 | 0.9006 | 327 | 3244 | 0.0000 |
| C0 | crop_acc_24-32 | 0.2152 | 0.1637 | 0.2688 | 219 | 330 | 0.0000 |
| C0 | crop_cer_24-32 | 0.6230 | 0.5540 | 0.6933 | 219 | 1777 | 0.0000 |
| C0 | crop_acc_32-48 | 0.4592 | 0.3962 | 0.5236 | 249 | 368 | 0.0000 |
| C0 | crop_cer_32-48 | 0.3708 | 0.3116 | 0.4324 | 249 | 2028 | 0.0000 |
| C0 | crop_acc_48+ | 0.8138 | 0.7714 | 0.8554 | 323 | 392 | 0.0000 |
| C0 | crop_cer_48+ | 0.1176 | 0.0844 | 0.1534 | 323 | 1938 | 0.0000 |
| C1 | testr_det_P | 0.7777 | 0.7536 | 0.8005 | 861 | 1826 | 0.0000 |
| C1 | testr_det_R | 0.6437 | 0.6153 | 0.6728 | 1000 | 2206 | 0.0000 |
| C1 | testr_det_F1 | 0.7044 | 0.6812 | 0.7273 | 1000 | 4032 | 0.0000 |
| C1 | testr_e2e_none_P | 0.4047 | 0.3753 | 0.4340 | 861 | 1826 | 0.0000 |
| C1 | testr_e2e_none_R | 0.3350 | 0.3083 | 0.3626 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.3666 | 0.3394 | 0.3943 | 1000 | 4032 | 0.0000 |
| C1 | testr_e2e_full_P | 0.5279 | 0.4989 | 0.5570 | 861 | 1826 | 0.0000 |
| C1 | testr_e2e_full_R | 0.4370 | 0.4087 | 0.4656 | 1000 | 2206 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.4782 | 0.4508 | 0.5059 | 1000 | 4032 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7437 | 0.7174 | 0.7695 | 866 | 1970 | 0.0000 |
| C1 | abcnetv2_det_R | 0.6641 | 0.6363 | 0.6924 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7016 | 0.6782 | 0.7250 | 1000 | 4176 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.3711 | 0.3419 | 0.4008 | 866 | 1970 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.3314 | 0.3044 | 0.3590 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.3501 | 0.3230 | 0.3777 | 1000 | 4176 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.4888 | 0.4595 | 0.5189 | 866 | 1970 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.4365 | 0.4078 | 0.4663 | 1000 | 2206 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.4612 | 0.4335 | 0.4899 | 1000 | 4176 | 0.0000 |
| C1 | crop_acc_all | 0.4162 | 0.3868 | 0.4465 | 1000 | 2165 | 0.0000 |
| C1 | crop_cer_all | 0.4531 | 0.4226 | 0.4825 | 1000 | 11411 | 0.0000 |
| C1 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C1 | crop_cer_<8 | 0.9778 | 0.9206 | 1.0769 | 10 | 45 | 0.0000 |
| C1 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C1 | crop_cer_8-12 | 0.9352 | 0.9003 | 0.9705 | 65 | 586 | 0.0000 |
| C1 | crop_acc_12-16 | 0.0417 | 0.0194 | 0.0669 | 171 | 336 | 0.0000 |
| C1 | crop_cer_12-16 | 0.8461 | 0.8038 | 0.8907 | 171 | 1793 | 0.0000 |
| C1 | crop_acc_16-24 | 0.2138 | 0.1752 | 0.2545 | 327 | 608 | 0.0000 |
| C1 | crop_cer_16-24 | 0.6054 | 0.5599 | 0.6505 | 327 | 3244 | 0.0000 |
| C1 | crop_acc_24-32 | 0.4848 | 0.4164 | 0.5513 | 219 | 330 | 0.0000 |
| C1 | crop_cer_24-32 | 0.3376 | 0.2786 | 0.4014 | 219 | 1777 | 0.0000 |
| C1 | crop_acc_32-48 | 0.6630 | 0.6004 | 0.7245 | 249 | 368 | 0.0000 |
| C1 | crop_cer_32-48 | 0.1913 | 0.1455 | 0.2411 | 249 | 2028 | 0.0000 |
| C1 | crop_acc_48+ | 0.9005 | 0.8696 | 0.9295 | 323 | 392 | 0.0000 |
| C1 | crop_cer_48+ | 0.0562 | 0.0334 | 0.0826 | 323 | 1938 | 0.0000 |
| C2 | testr_det_P | 0.7568 | 0.7323 | 0.7813 | 863 | 1772 | 0.0000 |
| C2 | testr_det_R | 0.6079 | 0.5789 | 0.6374 | 1000 | 2206 | 0.0000 |
| C2 | testr_det_F1 | 0.6742 | 0.6503 | 0.6984 | 1000 | 3978 | 0.0000 |
| C2 | testr_e2e_none_P | 0.3499 | 0.3219 | 0.3779 | 863 | 1772 | 0.0000 |
| C2 | testr_e2e_none_R | 0.2811 | 0.2564 | 0.3067 | 1000 | 2206 | 0.0000 |
| C2 | testr_e2e_none_F1 | 0.3117 | 0.2859 | 0.3380 | 1000 | 3978 | 0.0000 |
| C2 | testr_e2e_full_P | 0.4661 | 0.4363 | 0.4971 | 863 | 1772 | 0.0000 |
| C2 | testr_e2e_full_R | 0.3744 | 0.3468 | 0.4035 | 1000 | 2206 | 0.0000 |
| C2 | testr_e2e_full_F1 | 0.4153 | 0.3877 | 0.4439 | 1000 | 3978 | 0.0000 |
| C2 | abcnetv2_det_P | 0.7273 | 0.7010 | 0.7537 | 874 | 1929 | 0.0000 |
| C2 | abcnetv2_det_R | 0.6360 | 0.6074 | 0.6650 | 1000 | 2206 | 0.0000 |
| C2 | abcnetv2_det_F1 | 0.6786 | 0.6546 | 0.7028 | 1000 | 4135 | 0.0000 |
| C2 | abcnetv2_e2e_none_P | 0.3162 | 0.2898 | 0.3442 | 874 | 1929 | 0.0000 |
| C2 | abcnetv2_e2e_none_R | 0.2765 | 0.2516 | 0.3032 | 1000 | 2206 | 0.0000 |
| C2 | abcnetv2_e2e_none_F1 | 0.2950 | 0.2701 | 0.3215 | 1000 | 4135 | 0.0000 |
| C2 | abcnetv2_e2e_full_P | 0.4230 | 0.3933 | 0.4536 | 874 | 1929 | 0.0000 |
| C2 | abcnetv2_e2e_full_R | 0.3699 | 0.3415 | 0.3993 | 1000 | 2206 | 0.0000 |
| C2 | abcnetv2_e2e_full_F1 | 0.3947 | 0.3668 | 0.4240 | 1000 | 4135 | 0.0000 |
| C2 | crop_acc_all | 0.3589 | 0.3304 | 0.3881 | 1000 | 2165 | 0.0000 |
| C2 | crop_cer_all | 0.5182 | 0.4876 | 0.5477 | 1000 | 11411 | 0.0000 |
| C2 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C2 | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C2 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C2 | crop_cer_8-12 | 0.9437 | 0.9014 | 0.9934 | 65 | 586 | 0.0000 |
| C2 | crop_acc_12-16 | 0.0119 | 0.0026 | 0.0255 | 171 | 336 | 0.0000 |
| C2 | crop_cer_12-16 | 0.9180 | 0.8921 | 0.9430 | 171 | 1793 | 0.0000 |
| C2 | crop_acc_16-24 | 0.1069 | 0.0791 | 0.1369 | 327 | 608 | 0.0000 |
| C2 | crop_cer_16-24 | 0.7293 | 0.6928 | 0.7644 | 327 | 3244 | 0.0000 |
| C2 | crop_acc_24-32 | 0.4091 | 0.3439 | 0.4746 | 219 | 330 | 0.0000 |
| C2 | crop_cer_24-32 | 0.3950 | 0.3384 | 0.4526 | 219 | 1777 | 0.0000 |
| C2 | crop_acc_32-48 | 0.6141 | 0.5521 | 0.6751 | 249 | 368 | 0.0000 |
| C2 | crop_cer_32-48 | 0.2318 | 0.1817 | 0.2850 | 249 | 2028 | 0.0000 |
| C2 | crop_acc_48+ | 0.8852 | 0.8528 | 0.9164 | 323 | 392 | 0.0000 |
| C2 | crop_cer_48+ | 0.0681 | 0.0434 | 0.0963 | 323 | 1938 | 0.0000 |
| C3 | testr_det_P | 0.7781 | 0.7540 | 0.8018 | 853 | 1735 | 0.0000 |
| C3 | testr_det_R | 0.6120 | 0.5822 | 0.6417 | 1000 | 2206 | 0.0000 |
| C3 | testr_det_F1 | 0.6851 | 0.6614 | 0.7088 | 1000 | 3941 | 0.0000 |
| C3 | testr_e2e_none_P | 0.3562 | 0.3274 | 0.3853 | 853 | 1735 | 0.0000 |
| C3 | testr_e2e_none_R | 0.2801 | 0.2554 | 0.3064 | 1000 | 2206 | 0.0000 |
| C3 | testr_e2e_none_F1 | 0.3136 | 0.2875 | 0.3402 | 1000 | 3941 | 0.0000 |
| C3 | testr_e2e_full_P | 0.4755 | 0.4448 | 0.5068 | 853 | 1735 | 0.0000 |
| C3 | testr_e2e_full_R | 0.3740 | 0.3463 | 0.4037 | 1000 | 2206 | 0.0000 |
| C3 | testr_e2e_full_F1 | 0.4187 | 0.3907 | 0.4478 | 1000 | 3941 | 0.0000 |
| C3 | abcnetv2_det_P | 0.7495 | 0.7222 | 0.7770 | 859 | 1868 | 0.0000 |
| C3 | abcnetv2_det_R | 0.6346 | 0.6058 | 0.6642 | 1000 | 2206 | 0.0000 |
| C3 | abcnetv2_det_F1 | 0.6873 | 0.6636 | 0.7118 | 1000 | 4074 | 0.0000 |
| C3 | abcnetv2_e2e_none_P | 0.3271 | 0.2996 | 0.3561 | 859 | 1868 | 0.0000 |
| C3 | abcnetv2_e2e_none_R | 0.2770 | 0.2520 | 0.3034 | 1000 | 2206 | 0.0000 |
| C3 | abcnetv2_e2e_none_F1 | 0.3000 | 0.2741 | 0.3270 | 1000 | 4074 | 0.0000 |
| C3 | abcnetv2_e2e_full_P | 0.4352 | 0.4044 | 0.4668 | 859 | 1868 | 0.0000 |
| C3 | abcnetv2_e2e_full_R | 0.3685 | 0.3399 | 0.3983 | 1000 | 2206 | 0.0000 |
| C3 | abcnetv2_e2e_full_F1 | 0.3991 | 0.3705 | 0.4288 | 1000 | 4074 | 0.0000 |
| C3 | crop_acc_all | 0.3570 | 0.3289 | 0.3865 | 1000 | 2165 | 0.0000 |
| C3 | crop_cer_all | 0.5255 | 0.4942 | 0.5554 | 1000 | 11411 | 0.0000 |
| C3 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C3 | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C3 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C3 | crop_cer_8-12 | 0.9488 | 0.9128 | 0.9929 | 65 | 586 | 0.0000 |
| C3 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0208 | 171 | 336 | 0.0000 |
| C3 | crop_cer_12-16 | 0.9275 | 0.8986 | 0.9545 | 171 | 1793 | 0.0000 |
| C3 | crop_acc_16-24 | 0.1135 | 0.0850 | 0.1445 | 327 | 608 | 0.0000 |
| C3 | crop_cer_16-24 | 0.7312 | 0.6940 | 0.7665 | 327 | 3244 | 0.0000 |
| C3 | crop_acc_24-32 | 0.4061 | 0.3404 | 0.4722 | 219 | 330 | 0.0000 |
| C3 | crop_cer_24-32 | 0.4108 | 0.3499 | 0.4741 | 219 | 1777 | 0.0000 |
| C3 | crop_acc_32-48 | 0.6033 | 0.5412 | 0.6649 | 249 | 368 | 0.0000 |
| C3 | crop_cer_32-48 | 0.2416 | 0.1884 | 0.2991 | 249 | 2028 | 0.0000 |
| C3 | crop_acc_48+ | 0.8801 | 0.8463 | 0.9118 | 323 | 392 | 0.0000 |
| C3 | crop_cer_48+ | 0.0728 | 0.0470 | 0.1017 | 323 | 1938 | 0.0000 |
| C4 | testr_det_P | 0.7858 | 0.7610 | 0.8097 | 844 | 1737 | 0.0000 |
| C4 | testr_det_R | 0.6188 | 0.5892 | 0.6491 | 1000 | 2206 | 0.0000 |
| C4 | testr_det_F1 | 0.6924 | 0.6685 | 0.7164 | 1000 | 3943 | 0.0000 |
| C4 | testr_e2e_none_P | 0.3811 | 0.3532 | 0.4095 | 844 | 1737 | 0.0000 |
| C4 | testr_e2e_none_R | 0.3001 | 0.2751 | 0.3265 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.3358 | 0.3103 | 0.3623 | 1000 | 3943 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5014 | 0.4716 | 0.5318 | 844 | 1737 | 0.0000 |
| C4 | testr_e2e_full_R | 0.3948 | 0.3674 | 0.4237 | 1000 | 2206 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.4418 | 0.4148 | 0.4699 | 1000 | 3943 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7505 | 0.7227 | 0.7782 | 853 | 1884 | 0.0000 |
| C4 | abcnetv2_det_R | 0.6410 | 0.6119 | 0.6703 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.6914 | 0.6675 | 0.7158 | 1000 | 4090 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.3466 | 0.3188 | 0.3764 | 853 | 1884 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.2960 | 0.2708 | 0.3227 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.3193 | 0.2938 | 0.3464 | 1000 | 4090 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.4581 | 0.4271 | 0.4900 | 853 | 1884 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.3912 | 0.3625 | 0.4206 | 1000 | 2206 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.4220 | 0.3933 | 0.4513 | 1000 | 4090 | 0.0000 |
| C4 | crop_acc_all | 0.3820 | 0.3535 | 0.4116 | 1000 | 2165 | 0.0000 |
| C4 | crop_cer_all | 0.5031 | 0.4711 | 0.5337 | 1000 | 11411 | 0.0000 |
| C4 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4 | crop_cer_<8 | 0.9556 | 0.8889 | 1.0000 | 10 | 45 | 0.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C4 | crop_cer_8-12 | 0.9266 | 0.8945 | 0.9667 | 65 | 586 | 0.0000 |
| C4 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0208 | 171 | 336 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9241 | 0.8866 | 0.9653 | 171 | 1793 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1530 | 0.1194 | 0.1888 | 327 | 608 | 0.0000 |
| C4 | crop_cer_16-24 | 0.6967 | 0.6535 | 0.7396 | 327 | 3244 | 0.0000 |
| C4 | crop_acc_24-32 | 0.4515 | 0.3861 | 0.5167 | 219 | 330 | 0.0000 |
| C4 | crop_cer_24-32 | 0.3832 | 0.3208 | 0.4492 | 219 | 1777 | 0.0000 |
| C4 | crop_acc_32-48 | 0.6413 | 0.5801 | 0.7009 | 249 | 368 | 0.0000 |
| C4 | crop_cer_32-48 | 0.2110 | 0.1633 | 0.2628 | 249 | 2028 | 0.0000 |
| C4 | crop_acc_48+ | 0.8827 | 0.8483 | 0.9147 | 323 | 392 | 0.0000 |
| C4 | crop_cer_48+ | 0.0666 | 0.0412 | 0.0956 | 323 | 1938 | 0.0000 |
| C5 | testr_det_P | 0.7697 | 0.7449 | 0.7938 | 842 | 1711 | 0.0000 |
| C5 | testr_det_R | 0.5970 | 0.5678 | 0.6272 | 1000 | 2206 | 0.0000 |
| C5 | testr_det_F1 | 0.6725 | 0.6485 | 0.6969 | 1000 | 3917 | 0.0000 |
| C5 | testr_e2e_none_P | 0.3162 | 0.2888 | 0.3442 | 842 | 1711 | 0.0000 |
| C5 | testr_e2e_none_R | 0.2452 | 0.2222 | 0.2697 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.2762 | 0.2521 | 0.3014 | 1000 | 3917 | 0.0000 |
| C5 | testr_e2e_full_P | 0.4220 | 0.3912 | 0.4534 | 842 | 1711 | 0.0000 |
| C5 | testr_e2e_full_R | 0.3273 | 0.3003 | 0.3559 | 1000 | 2206 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.3686 | 0.3411 | 0.3975 | 1000 | 3917 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7355 | 0.7078 | 0.7630 | 854 | 1864 | 0.0000 |
| C5 | abcnetv2_det_R | 0.6215 | 0.5933 | 0.6502 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.6737 | 0.6503 | 0.6974 | 1000 | 4070 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.2806 | 0.2543 | 0.3076 | 854 | 1864 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.2371 | 0.2145 | 0.2609 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.2570 | 0.2336 | 0.2815 | 1000 | 4070 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.3868 | 0.3566 | 0.4183 | 854 | 1864 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.3268 | 0.2992 | 0.3556 | 1000 | 2206 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.3543 | 0.3262 | 0.3834 | 1000 | 4070 | 0.0000 |
| C5 | crop_acc_all | 0.3109 | 0.2844 | 0.3391 | 1000 | 2165 | 0.0000 |
| C5 | crop_cer_all | 0.5858 | 0.5538 | 0.6162 | 1000 | 11411 | 0.0000 |
| C5 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C5 | crop_cer_<8 | 0.9333 | 0.8750 | 1.0000 | 10 | 45 | 0.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C5 | crop_cer_8-12 | 0.9693 | 0.9380 | 1.0058 | 65 | 586 | 0.0000 |
| C5 | crop_acc_12-16 | 0.0089 | 0.0000 | 0.0208 | 171 | 336 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9498 | 0.9177 | 0.9881 | 171 | 1793 | 0.0000 |
| C5 | crop_acc_16-24 | 0.0641 | 0.0431 | 0.0879 | 327 | 608 | 0.0000 |
| C5 | crop_cer_16-24 | 0.8280 | 0.7943 | 0.8591 | 327 | 3244 | 0.0000 |
| C5 | crop_acc_24-32 | 0.3030 | 0.2468 | 0.3618 | 219 | 330 | 0.0000 |
| C5 | crop_cer_24-32 | 0.5160 | 0.4513 | 0.5833 | 219 | 1777 | 0.0000 |
| C5 | crop_acc_32-48 | 0.5462 | 0.4824 | 0.6087 | 249 | 368 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2890 | 0.2336 | 0.3465 | 249 | 2028 | 0.0000 |
| C5 | crop_acc_48+ | 0.8418 | 0.7989 | 0.8821 | 323 | 392 | 0.0000 |
| C5 | crop_cer_48+ | 0.0939 | 0.0629 | 0.1276 | 323 | 1938 | 0.0000 |
| C6 | testr_det_P | 0.7600 | 0.7351 | 0.7845 | 856 | 1767 | 0.0000 |
| C6 | testr_det_R | 0.6088 | 0.5794 | 0.6384 | 1000 | 2206 | 0.0000 |
| C6 | testr_det_F1 | 0.6761 | 0.6522 | 0.7003 | 1000 | 3973 | 0.0000 |
| C6 | testr_e2e_none_P | 0.3509 | 0.3224 | 0.3796 | 856 | 1767 | 0.0000 |
| C6 | testr_e2e_none_R | 0.2811 | 0.2561 | 0.3068 | 1000 | 2206 | 0.0000 |
| C6 | testr_e2e_none_F1 | 0.3121 | 0.2860 | 0.3383 | 1000 | 3973 | 0.0000 |
| C6 | testr_e2e_full_P | 0.4629 | 0.4327 | 0.4939 | 856 | 1767 | 0.0000 |
| C6 | testr_e2e_full_R | 0.3708 | 0.3433 | 0.3998 | 1000 | 2206 | 0.0000 |
| C6 | testr_e2e_full_F1 | 0.4118 | 0.3841 | 0.4406 | 1000 | 3973 | 0.0000 |
| C6 | abcnetv2_det_P | 0.7280 | 0.7016 | 0.7541 | 872 | 1919 | 0.0000 |
| C6 | abcnetv2_det_R | 0.6333 | 0.6046 | 0.6625 | 1000 | 2206 | 0.0000 |
| C6 | abcnetv2_det_F1 | 0.6773 | 0.6533 | 0.7012 | 1000 | 4125 | 0.0000 |
| C6 | abcnetv2_e2e_none_P | 0.3179 | 0.2913 | 0.3458 | 872 | 1919 | 0.0000 |
| C6 | abcnetv2_e2e_none_R | 0.2765 | 0.2518 | 0.3030 | 1000 | 2206 | 0.0000 |
| C6 | abcnetv2_e2e_none_F1 | 0.2958 | 0.2710 | 0.3221 | 1000 | 4125 | 0.0000 |
| C6 | abcnetv2_e2e_full_P | 0.4252 | 0.3961 | 0.4558 | 872 | 1919 | 0.0000 |
| C6 | abcnetv2_e2e_full_R | 0.3699 | 0.3417 | 0.3991 | 1000 | 2206 | 0.0000 |
| C6 | abcnetv2_e2e_full_F1 | 0.3956 | 0.3680 | 0.4243 | 1000 | 4125 | 0.0000 |
| C6 | crop_acc_all | 0.3584 | 0.3301 | 0.3877 | 1000 | 2165 | 0.0000 |
| C6 | crop_cer_all | 0.5189 | 0.4882 | 0.5486 | 1000 | 11411 | 0.0000 |
| C6 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C6 | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C6 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C6 | crop_cer_8-12 | 0.9232 | 0.8874 | 0.9643 | 65 | 586 | 0.0000 |
| C6 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0159 | 171 | 336 | 0.0000 |
| C6 | crop_cer_12-16 | 0.9130 | 0.8844 | 0.9422 | 171 | 1793 | 0.0000 |
| C6 | crop_acc_16-24 | 0.1118 | 0.0839 | 0.1419 | 327 | 608 | 0.0000 |
| C6 | crop_cer_16-24 | 0.7358 | 0.6985 | 0.7721 | 327 | 3244 | 0.0000 |
| C6 | crop_acc_24-32 | 0.4091 | 0.3431 | 0.4756 | 219 | 330 | 0.0000 |
| C6 | crop_cer_24-32 | 0.4012 | 0.3409 | 0.4650 | 219 | 1777 | 0.0000 |
| C6 | crop_acc_32-48 | 0.6196 | 0.5578 | 0.6807 | 249 | 368 | 0.0000 |
| C6 | crop_cer_32-48 | 0.2263 | 0.1777 | 0.2785 | 249 | 2028 | 0.0000 |
| C6 | crop_acc_48+ | 0.8750 | 0.8397 | 0.9086 | 323 | 392 | 0.0000 |
| C6 | crop_cer_48+ | 0.0722 | 0.0463 | 0.1010 | 323 | 1938 | 0.0000 |
| C7 | testr_det_P | 0.7821 | 0.7566 | 0.8064 | 846 | 1730 | 0.0000 |
| C7 | testr_det_R | 0.6133 | 0.5839 | 0.6435 | 1000 | 2206 | 0.0000 |
| C7 | testr_det_F1 | 0.6875 | 0.6633 | 0.7121 | 1000 | 3936 | 0.0000 |
| C7 | testr_e2e_none_P | 0.3832 | 0.3552 | 0.4122 | 846 | 1730 | 0.0000 |
| C7 | testr_e2e_none_R | 0.3005 | 0.2757 | 0.3272 | 1000 | 2206 | 0.0000 |
| C7 | testr_e2e_none_F1 | 0.3369 | 0.3110 | 0.3636 | 1000 | 3936 | 0.0000 |
| C7 | testr_e2e_full_P | 0.5058 | 0.4764 | 0.5365 | 846 | 1730 | 0.0000 |
| C7 | testr_e2e_full_R | 0.3966 | 0.3691 | 0.4257 | 1000 | 2206 | 0.0000 |
| C7 | testr_e2e_full_F1 | 0.4446 | 0.4173 | 0.4733 | 1000 | 3936 | 0.0000 |
| C7 | abcnetv2_det_P | 0.7480 | 0.7204 | 0.7758 | 850 | 1893 | 0.0000 |
| C7 | abcnetv2_det_R | 0.6419 | 0.6135 | 0.6709 | 1000 | 2206 | 0.0000 |
| C7 | abcnetv2_det_F1 | 0.6909 | 0.6671 | 0.7152 | 1000 | 4099 | 0.0000 |
| C7 | abcnetv2_e2e_none_P | 0.3418 | 0.3141 | 0.3712 | 850 | 1893 | 0.0000 |
| C7 | abcnetv2_e2e_none_R | 0.2933 | 0.2682 | 0.3199 | 1000 | 2206 | 0.0000 |
| C7 | abcnetv2_e2e_none_F1 | 0.3157 | 0.2902 | 0.3430 | 1000 | 4099 | 0.0000 |
| C7 | abcnetv2_e2e_full_P | 0.4485 | 0.4179 | 0.4804 | 850 | 1893 | 0.0000 |
| C7 | abcnetv2_e2e_full_R | 0.3849 | 0.3565 | 0.4141 | 1000 | 2206 | 0.0000 |
| C7 | abcnetv2_e2e_full_F1 | 0.4142 | 0.3859 | 0.4435 | 1000 | 4099 | 0.0000 |
| C7 | crop_acc_all | 0.3751 | 0.3469 | 0.4040 | 1000 | 2165 | 0.0000 |
| C7 | crop_cer_all | 0.5070 | 0.4755 | 0.5371 | 1000 | 11411 | 0.0000 |
| C7 | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C7 | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C7 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C7 | crop_cer_8-12 | 0.9437 | 0.9120 | 0.9808 | 65 | 586 | 0.0000 |
| C7 | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0159 | 171 | 336 | 0.0000 |
| C7 | crop_cer_12-16 | 0.9013 | 0.8753 | 0.9262 | 171 | 1793 | 0.0000 |
| C7 | crop_acc_16-24 | 0.1497 | 0.1164 | 0.1856 | 327 | 608 | 0.0000 |
| C7 | crop_cer_16-24 | 0.7145 | 0.6698 | 0.7588 | 327 | 3244 | 0.0000 |
| C7 | crop_acc_24-32 | 0.4333 | 0.3696 | 0.4970 | 219 | 330 | 0.0000 |
| C7 | crop_cer_24-32 | 0.3776 | 0.3198 | 0.4364 | 219 | 1777 | 0.0000 |
| C7 | crop_acc_32-48 | 0.6359 | 0.5745 | 0.6953 | 249 | 368 | 0.0000 |
| C7 | crop_cer_32-48 | 0.2189 | 0.1688 | 0.2734 | 249 | 2028 | 0.0000 |
| C7 | crop_acc_48+ | 0.8724 | 0.8383 | 0.9049 | 323 | 392 | 0.0000 |
| C7 | crop_cer_48+ | 0.0717 | 0.0463 | 0.1009 | 323 | 1938 | 0.0000 |
| C4u | testr_det_P | 0.7872 | 0.7619 | 0.8115 | 836 | 1725 | 0.0000 |
| C4u | testr_det_R | 0.6156 | 0.5863 | 0.6453 | 1000 | 2206 | 0.0000 |
| C4u | testr_det_F1 | 0.6909 | 0.6668 | 0.7151 | 1000 | 3931 | 0.0000 |
| C4u | testr_e2e_none_P | 0.3687 | 0.3403 | 0.3970 | 836 | 1725 | 0.0000 |
| C4u | testr_e2e_none_R | 0.2883 | 0.2638 | 0.3135 | 1000 | 2206 | 0.0000 |
| C4u | testr_e2e_none_F1 | 0.3236 | 0.2985 | 0.3492 | 1000 | 3931 | 0.0000 |
| C4u | testr_e2e_full_P | 0.4858 | 0.4559 | 0.5163 | 836 | 1725 | 0.0000 |
| C4u | testr_e2e_full_R | 0.3799 | 0.3530 | 0.4087 | 1000 | 2206 | 0.0000 |
| C4u | testr_e2e_full_F1 | 0.4264 | 0.3992 | 0.4547 | 1000 | 3931 | 0.0000 |
| C4u | abcnetv2_det_P | 0.7500 | 0.7226 | 0.7775 | 845 | 1880 | 0.0000 |
| C4u | abcnetv2_det_R | 0.6392 | 0.6106 | 0.6684 | 1000 | 2206 | 0.0000 |
| C4u | abcnetv2_det_F1 | 0.6902 | 0.6662 | 0.7145 | 1000 | 4086 | 0.0000 |
| C4u | abcnetv2_e2e_none_P | 0.3335 | 0.3061 | 0.3628 | 845 | 1880 | 0.0000 |
| C4u | abcnetv2_e2e_none_R | 0.2842 | 0.2596 | 0.3101 | 1000 | 2206 | 0.0000 |
| C4u | abcnetv2_e2e_none_F1 | 0.3069 | 0.2819 | 0.3333 | 1000 | 4086 | 0.0000 |
| C4u | abcnetv2_e2e_full_P | 0.4372 | 0.4066 | 0.4689 | 845 | 1880 | 0.0000 |
| C4u | abcnetv2_e2e_full_R | 0.3726 | 0.3446 | 0.4016 | 1000 | 2206 | 0.0000 |
| C4u | abcnetv2_e2e_full_F1 | 0.4023 | 0.3745 | 0.4311 | 1000 | 4086 | 0.0000 |
| C4u | crop_acc_all | 0.3607 | 0.3330 | 0.3895 | 1000 | 2165 | 0.0000 |
| C4u | crop_cer_all | 0.5279 | 0.4950 | 0.5597 | 1000 | 11411 | 0.0000 |
| C4u | crop_acc_<8 | 0.0000 | 0.0000 | 0.0000 | 10 | 11 | 0.0000 |
| C4u | crop_cer_<8 | 0.9778 | 0.9216 | 1.0000 | 10 | 45 | 0.0000 |
| C4u | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 65 | 120 | 0.0000 |
| C4u | crop_cer_8-12 | 0.9283 | 0.9023 | 0.9576 | 65 | 586 | 0.0000 |
| C4u | crop_acc_12-16 | 0.0060 | 0.0000 | 0.0156 | 171 | 336 | 0.0000 |
| C4u | crop_cer_12-16 | 0.9509 | 0.8999 | 1.0128 | 171 | 1793 | 0.0000 |
| C4u | crop_acc_16-24 | 0.1102 | 0.0835 | 0.1391 | 327 | 608 | 0.0000 |
| C4u | crop_cer_16-24 | 0.7426 | 0.7056 | 0.7785 | 327 | 3244 | 0.0000 |
| C4u | crop_acc_24-32 | 0.4273 | 0.3622 | 0.4926 | 219 | 330 | 0.0000 |
| C4u | crop_cer_24-32 | 0.4147 | 0.3501 | 0.4824 | 219 | 1777 | 0.0000 |
| C4u | crop_acc_32-48 | 0.6250 | 0.5617 | 0.6861 | 249 | 368 | 0.0000 |
| C4u | crop_cer_32-48 | 0.2204 | 0.1717 | 0.2728 | 249 | 2028 | 0.0000 |
| C4u | crop_acc_48+ | 0.8699 | 0.8346 | 0.9035 | 323 | 392 | 0.0000 |
| C4u | crop_cer_48+ | 0.0712 | 0.0462 | 0.0997 | 323 | 1938 | 0.0000 |

# Shuffled strings (C5) against C4

457 shuffled images, 1548 boxes given another string; 3 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0045 | 0.0013 | 0.0087 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0045 | 0.0013 | 0.0087 |
| reads the true string | C5 | 0.2171 | 0.1877 | 0.2490 |
| reads the true string | C4 | 0.3159 | 0.2824 | 0.3516 |
| reads the true string | C5-C4 | -0.0988 | -0.1167 | -0.0819 |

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
- /work/pixeltair_runs/frozen_r10/scalesr/losses/ocr.py: eccaf26a303201ef11469846035b97d250699f4db0621da4a217b161060364bd
- /work/pixeltair_runs/frozen_r10/scalesr/instances.py: bd690b0b4e200dfcb5008924d0db7207509d6da239ae68930e85d5837a5d1779
- /work/pixeltair_runs/frozen_r10/scalesr/third_party/parseq (code): 4929d76c60a46a4645b7d0306d5eb7d47c7adeb1c9593f814a7d67429e3c43a7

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
