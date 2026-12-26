# Effects

Dataset: realtext, 847 images

Weights: f99dcd6323767eb1deecfab031f2f58a4428a863aa201fdde9c6d9e17ef7c154 (released, /work/ScaleSR/weights/ScaleSR-LoRA/scalesr_v1.safetensors)

Base model: 8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (released, /work/ScaleSR/weights/SenseNova-U1.5-8B-MoT)

Manifest: 2a638d3f5d79e3822d8c4c7df76556391bc58ab954eeef78a0c11686fca9d607 (/work/pixeltair_runs/manifests/realtext.jsonl)

Runner code: 6994cc705bf2bf1a852d6dc74ea1af391efbbb8d6240737e83dadef7bfcef615, seed 0

Evaluation code: e73de06c4a6ecb753c749be28359dc42e8b1f69896cc659873a8652b7b87ba17, run 592ac059f73f4a16b1aac7c1d631c3cb

10000 bootstrap replicates over images, seed 20261223, 95% percentile intervals.

testr_e2e_full uses the October lexicon (808 words), like ABCNet v2; earlier TESTR Full scores on Real-Text used the July one (943 words) and are not comparable.

| effect | contrast | metric | better | treated | reference | difference | ci_low | ci_high | ci_excludes_0 | images | treated_denominator | reference_denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | C1-C0 | testr_det_P | higher | 0.7609 | 0.7631 | -0.0022 | -0.0208 | 0.0150 | False | 748 | 1899 | 1815 | 0.0000 |
| text | C1-C0 | testr_det_R | higher | 0.7781 | 0.7458 | 0.0323 | 0.0198 | 0.0454 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_det_F1 | higher | 0.7694 | 0.7544 | 0.0151 | 0.0027 | 0.0274 | True | 847 | 3756 | 3672 | 0.0000 |
| text | C1-C0 | testr_e2e_none_P | higher | 0.5577 | 0.4551 | 0.1026 | 0.0791 | 0.1263 | True | 748 | 1899 | 1815 | 0.0000 |
| text | C1-C0 | testr_e2e_none_R | higher | 0.5703 | 0.4448 | 0.1255 | 0.1039 | 0.1476 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_e2e_none_F1 | higher | 0.5639 | 0.4499 | 0.1140 | 0.0926 | 0.1361 | True | 847 | 3756 | 3672 | 0.0000 |
| text | C1-C0 | testr_e2e_full_P | higher | 0.6214 | 0.5168 | 0.1046 | 0.0807 | 0.1288 | True | 748 | 1899 | 1815 | 0.0000 |
| text | C1-C0 | testr_e2e_full_R | higher | 0.6354 | 0.5051 | 0.1303 | 0.1081 | 0.1530 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | testr_e2e_full_F1 | higher | 0.6283 | 0.5109 | 0.1174 | 0.0955 | 0.1398 | True | 847 | 3756 | 3672 | 0.0000 |
| text | C1-C0 | abcnetv2_det_P | higher | 0.7384 | 0.7412 | -0.0028 | -0.0196 | 0.0139 | False | 753 | 1953 | 1870 | 0.0000 |
| text | C1-C0 | abcnetv2_det_R | higher | 0.7765 | 0.7464 | 0.0302 | 0.0184 | 0.0424 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_det_F1 | higher | 0.7570 | 0.7438 | 0.0132 | 0.0013 | 0.0256 | True | 847 | 3810 | 3727 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_P | higher | 0.5300 | 0.4348 | 0.0952 | 0.0726 | 0.1184 | True | 753 | 1953 | 1870 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_R | higher | 0.5574 | 0.4378 | 0.1195 | 0.0988 | 0.1413 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_none_F1 | higher | 0.5433 | 0.4363 | 0.1070 | 0.0862 | 0.1286 | True | 847 | 3810 | 3727 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_P | higher | 0.5899 | 0.4979 | 0.0920 | 0.0685 | 0.1157 | True | 753 | 1953 | 1870 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_R | higher | 0.6204 | 0.5013 | 0.1190 | 0.0979 | 0.1413 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | abcnetv2_e2e_full_F1 | higher | 0.6047 | 0.4996 | 0.1051 | 0.0840 | 0.1274 | True | 847 | 3810 | 3727 | 0.0000 |
| text | C1-C0 | crop_acc_all | higher | 0.7097 | 0.5773 | 0.1325 | 0.1098 | 0.1556 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C1-C0 | crop_cer_all | lower | 0.3003 | 0.4822 | -0.1819 | -0.2141 | -0.1512 | True | 847 | 6360 | 6360 | 0.0000 |
| text | C1-C0 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C1-C0 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C1-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| text | C1-C0 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| text | C1-C0 | crop_acc_12-16 | higher | 0.0794 | 0.0635 | 0.0159 | 0.0000 | 0.0319 | False | 31 | 63 | 63 | 0.0000 |
| text | C1-C0 | crop_cer_12-16 | lower | 0.9319 | 0.9690 | -0.0372 | -0.0970 | 0.0000 | False | 31 | 323 | 323 | 0.0000 |
| text | C1-C0 | crop_acc_16-24 | higher | 0.2899 | 0.1006 | 0.1893 | 0.1257 | 0.2555 | True | 148 | 338 | 338 | 0.0000 |
| text | C1-C0 | crop_cer_16-24 | lower | 0.6388 | 0.9136 | -0.2748 | -0.3508 | -0.2055 | True | 148 | 1401 | 1401 | 0.0000 |
| text | C1-C0 | crop_acc_24-32 | higher | 0.6333 | 0.3600 | 0.2733 | 0.2074 | 0.3408 | True | 176 | 300 | 300 | 0.0000 |
| text | C1-C0 | crop_cer_24-32 | lower | 0.3318 | 0.7021 | -0.3703 | -0.4384 | -0.2982 | True | 176 | 1064 | 1064 | 0.0000 |
| text | C1-C0 | crop_acc_32-48 | higher | 0.8841 | 0.7500 | 0.1341 | 0.1005 | 0.1703 | True | 315 | 604 | 604 | 0.0000 |
| text | C1-C0 | crop_cer_32-48 | lower | 0.1131 | 0.2847 | -0.1716 | -0.2263 | -0.1240 | True | 315 | 1777 | 1777 | 0.0000 |
| text | C1-C0 | crop_acc_48+ | higher | 0.8927 | 0.8600 | 0.0327 | 0.0160 | 0.0506 | True | 396 | 550 | 550 | 0.0000 |
| text | C1-C0 | crop_cer_48+ | lower | 0.0861 | 0.1202 | -0.0341 | -0.0570 | -0.0124 | True | 396 | 1789 | 1789 | 0.0000 |
| text | C2-C0 | testr_det_P | higher | 0.7587 | 0.7631 | -0.0044 | -0.0235 | 0.0124 | False | 739 | 1865 | 1815 | 0.0000 |
| text | C2-C0 | testr_det_R | higher | 0.7620 | 0.7458 | 0.0162 | 0.0040 | 0.0284 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | testr_det_F1 | higher | 0.7603 | 0.7544 | 0.0060 | -0.0065 | 0.0180 | False | 847 | 3722 | 3672 | 0.0000 |
| text | C2-C0 | testr_e2e_none_P | higher | 0.5088 | 0.4551 | 0.0538 | 0.0353 | 0.0723 | True | 739 | 1865 | 1815 | 0.0000 |
| text | C2-C0 | testr_e2e_none_R | higher | 0.5110 | 0.4448 | 0.0662 | 0.0526 | 0.0807 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | testr_e2e_none_F1 | higher | 0.5099 | 0.4499 | 0.0600 | 0.0452 | 0.0756 | True | 847 | 3722 | 3672 | 0.0000 |
| text | C2-C0 | testr_e2e_full_P | higher | 0.5684 | 0.5168 | 0.0516 | 0.0327 | 0.0705 | True | 739 | 1865 | 1815 | 0.0000 |
| text | C2-C0 | testr_e2e_full_R | higher | 0.5708 | 0.5051 | 0.0657 | 0.0524 | 0.0800 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | testr_e2e_full_F1 | higher | 0.5696 | 0.5109 | 0.0587 | 0.0439 | 0.0743 | True | 847 | 3722 | 3672 | 0.0000 |
| text | C2-C0 | abcnetv2_det_P | higher | 0.7405 | 0.7412 | -0.0006 | -0.0163 | 0.0145 | False | 751 | 1927 | 1870 | 0.0000 |
| text | C2-C0 | abcnetv2_det_R | higher | 0.7684 | 0.7464 | 0.0221 | 0.0125 | 0.0321 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | abcnetv2_det_F1 | higher | 0.7542 | 0.7438 | 0.0105 | -0.0003 | 0.0214 | False | 847 | 3784 | 3727 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_none_P | higher | 0.4805 | 0.4348 | 0.0458 | 0.0299 | 0.0620 | True | 751 | 1927 | 1870 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_none_R | higher | 0.4987 | 0.4378 | 0.0609 | 0.0471 | 0.0748 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_none_F1 | higher | 0.4894 | 0.4363 | 0.0532 | 0.0391 | 0.0675 | True | 847 | 3784 | 3727 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_full_P | higher | 0.5413 | 0.4979 | 0.0434 | 0.0264 | 0.0612 | True | 751 | 1927 | 1870 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_full_R | higher | 0.5617 | 0.5013 | 0.0603 | 0.0466 | 0.0753 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | abcnetv2_e2e_full_F1 | higher | 0.5513 | 0.4996 | 0.0517 | 0.0373 | 0.0675 | True | 847 | 3784 | 3727 | 0.0000 |
| text | C2-C0 | crop_acc_all | higher | 0.6484 | 0.5773 | 0.0711 | 0.0556 | 0.0871 | True | 847 | 1857 | 1857 | 0.0000 |
| text | C2-C0 | crop_cer_all | lower | 0.3783 | 0.4822 | -0.1039 | -0.1304 | -0.0781 | True | 847 | 6360 | 6360 | 0.0000 |
| text | C2-C0 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C2-C0 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| text | C2-C0 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| text | C2-C0 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| text | C2-C0 | crop_acc_12-16 | higher | 0.0635 | 0.0635 | 0.0000 | 0.0000 | 0.0000 | False | 31 | 63 | 63 | 0.0000 |
| text | C2-C0 | crop_cer_12-16 | lower | 0.9443 | 0.9690 | -0.0248 | -0.1212 | 0.0187 | False | 31 | 323 | 323 | 0.0000 |
| text | C2-C0 | crop_acc_16-24 | higher | 0.1627 | 0.1006 | 0.0621 | 0.0289 | 0.1005 | True | 148 | 338 | 338 | 0.0000 |
| text | C2-C0 | crop_cer_16-24 | lower | 0.7994 | 0.9136 | -0.1142 | -0.1822 | -0.0525 | True | 148 | 1401 | 1401 | 0.0000 |
| text | C2-C0 | crop_acc_24-32 | higher | 0.5233 | 0.3600 | 0.1633 | 0.1154 | 0.2143 | True | 176 | 300 | 300 | 0.0000 |
| text | C2-C0 | crop_cer_24-32 | lower | 0.4596 | 0.7021 | -0.2425 | -0.3066 | -0.1778 | True | 176 | 1064 | 1064 | 0.0000 |
| text | C2-C0 | crop_acc_32-48 | higher | 0.8311 | 0.7500 | 0.0811 | 0.0511 | 0.1121 | True | 315 | 604 | 604 | 0.0000 |
| text | C2-C0 | crop_cer_32-48 | lower | 0.1671 | 0.2847 | -0.1176 | -0.1617 | -0.0800 | True | 315 | 1777 | 1777 | 0.0000 |
| text | C2-C0 | crop_acc_48+ | higher | 0.8836 | 0.8600 | 0.0236 | 0.0100 | 0.0389 | True | 396 | 550 | 550 | 0.0000 |
| text | C2-C0 | crop_cer_48+ | lower | 0.1056 | 0.1202 | -0.0145 | -0.0336 | 0.0107 | False | 396 | 1789 | 1789 | 0.0000 |
| focus | C3-C2 | testr_det_P | higher | 0.7727 | 0.7587 | 0.0139 | 0.0001 | 0.0309 | True | 741 | 1843 | 1865 | 0.0000 |
| focus | C3-C2 | testr_det_R | higher | 0.7668 | 0.7620 | 0.0048 | -0.0021 | 0.0125 | False | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | testr_det_F1 | higher | 0.7697 | 0.7603 | 0.0094 | 0.0011 | 0.0190 | True | 847 | 3700 | 3722 | 0.0000 |
| focus | C3-C2 | testr_e2e_none_P | higher | 0.5068 | 0.5088 | -0.0021 | -0.0133 | 0.0107 | False | 741 | 1843 | 1865 | 0.0000 |
| focus | C3-C2 | testr_e2e_none_R | higher | 0.5030 | 0.5110 | -0.0081 | -0.0140 | -0.0026 | True | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | testr_e2e_none_F1 | higher | 0.5049 | 0.5099 | -0.0051 | -0.0126 | 0.0029 | False | 847 | 3700 | 3722 | 0.0000 |
| focus | C3-C2 | testr_e2e_full_P | higher | 0.5714 | 0.5684 | 0.0030 | -0.0099 | 0.0173 | False | 741 | 1843 | 1865 | 0.0000 |
| focus | C3-C2 | testr_e2e_full_R | higher | 0.5670 | 0.5708 | -0.0038 | -0.0112 | 0.0036 | False | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | testr_e2e_full_F1 | higher | 0.5692 | 0.5696 | -0.0004 | -0.0094 | 0.0088 | False | 847 | 3700 | 3722 | 0.0000 |
| focus | C3-C2 | abcnetv2_det_P | higher | 0.7593 | 0.7405 | 0.0187 | 0.0073 | 0.0311 | True | 750 | 1890 | 1927 | 0.0000 |
| focus | C3-C2 | abcnetv2_det_R | higher | 0.7728 | 0.7684 | 0.0043 | -0.0022 | 0.0109 | False | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | abcnetv2_det_F1 | higher | 0.7659 | 0.7542 | 0.0117 | 0.0043 | 0.0195 | True | 847 | 3747 | 3784 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_none_P | higher | 0.4899 | 0.4805 | 0.0094 | 0.0004 | 0.0186 | True | 750 | 1890 | 1927 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_none_R | higher | 0.4987 | 0.4987 | 0.0000 | -0.0062 | 0.0063 | False | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_none_F1 | higher | 0.4943 | 0.4894 | 0.0048 | -0.0019 | 0.0115 | False | 847 | 3747 | 3784 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_full_P | higher | 0.5561 | 0.5413 | 0.0148 | 0.0043 | 0.0257 | True | 750 | 1890 | 1927 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_full_R | higher | 0.5660 | 0.5617 | 0.0043 | -0.0031 | 0.0117 | False | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | abcnetv2_e2e_full_F1 | higher | 0.5610 | 0.5513 | 0.0097 | 0.0016 | 0.0178 | True | 847 | 3747 | 3784 | 0.0000 |
| focus | C3-C2 | crop_acc_all | higher | 0.6419 | 0.6484 | -0.0065 | -0.0116 | -0.0017 | True | 847 | 1857 | 1857 | 0.0000 |
| focus | C3-C2 | crop_cer_all | lower | 0.3863 | 0.3783 | 0.0080 | -0.0068 | 0.0227 | False | 847 | 6360 | 6360 | 0.0000 |
| focus | C3-C2 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| focus | C3-C2 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| focus | C3-C2 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| focus | C3-C2 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| focus | C3-C2 | crop_acc_12-16 | higher | 0.0635 | 0.0635 | 0.0000 | 0.0000 | 0.0000 | False | 31 | 63 | 63 | 0.0000 |
| focus | C3-C2 | crop_cer_12-16 | lower | 0.9567 | 0.9443 | 0.0124 | -0.0273 | 0.0483 | False | 31 | 323 | 323 | 0.0000 |
| focus | C3-C2 | crop_acc_16-24 | higher | 0.1598 | 0.1627 | -0.0030 | -0.0168 | 0.0099 | False | 148 | 338 | 338 | 0.0000 |
| focus | C3-C2 | crop_cer_16-24 | lower | 0.8294 | 0.7994 | 0.0300 | -0.0190 | 0.0840 | False | 148 | 1401 | 1401 | 0.0000 |
| focus | C3-C2 | crop_acc_24-32 | higher | 0.4967 | 0.5233 | -0.0267 | -0.0452 | -0.0102 | True | 176 | 300 | 300 | 0.0000 |
| focus | C3-C2 | crop_cer_24-32 | lower | 0.4793 | 0.4596 | 0.0197 | -0.0151 | 0.0486 | False | 176 | 1064 | 1064 | 0.0000 |
| focus | C3-C2 | crop_acc_32-48 | higher | 0.8278 | 0.8311 | -0.0033 | -0.0116 | 0.0047 | False | 315 | 604 | 604 | 0.0000 |
| focus | C3-C2 | crop_cer_32-48 | lower | 0.1671 | 0.1671 | 0.0000 | -0.0091 | 0.0084 | False | 315 | 1777 | 1777 | 0.0000 |
| focus | C3-C2 | crop_acc_48+ | higher | 0.8818 | 0.8836 | -0.0018 | -0.0058 | 0.0000 | False | 396 | 550 | 550 | 0.0000 |
| focus | C3-C2 | crop_cer_48+ | lower | 0.0967 | 0.1056 | -0.0089 | -0.0342 | 0.0064 | False | 396 | 1789 | 1789 | 0.0000 |
| binding | C4-C3 | testr_det_P | higher | 0.7748 | 0.7727 | 0.0021 | -0.0055 | 0.0101 | False | 734 | 1838 | 1843 | 0.0000 |
| binding | C4-C3 | testr_det_R | higher | 0.7668 | 0.7668 | 0.0000 | -0.0066 | 0.0066 | False | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | testr_det_F1 | higher | 0.7708 | 0.7697 | 0.0010 | -0.0045 | 0.0065 | False | 847 | 3695 | 3700 | 0.0000 |
| binding | C4-C3 | testr_e2e_none_P | higher | 0.5218 | 0.5068 | 0.0150 | 0.0054 | 0.0252 | True | 734 | 1838 | 1843 | 0.0000 |
| binding | C4-C3 | testr_e2e_none_R | higher | 0.5164 | 0.5030 | 0.0135 | 0.0061 | 0.0212 | True | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | testr_e2e_none_F1 | higher | 0.5191 | 0.5049 | 0.0142 | 0.0062 | 0.0225 | True | 847 | 3695 | 3700 | 0.0000 |
| binding | C4-C3 | testr_e2e_full_P | higher | 0.5827 | 0.5714 | 0.0113 | 0.0020 | 0.0212 | True | 734 | 1838 | 1843 | 0.0000 |
| binding | C4-C3 | testr_e2e_full_R | higher | 0.5767 | 0.5670 | 0.0097 | 0.0028 | 0.0165 | True | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | testr_e2e_full_F1 | higher | 0.5797 | 0.5692 | 0.0105 | 0.0031 | 0.0181 | True | 847 | 3695 | 3700 | 0.0000 |
| binding | C4-C3 | abcnetv2_det_P | higher | 0.7548 | 0.7593 | -0.0045 | -0.0125 | 0.0031 | False | 740 | 1892 | 1890 | 0.0000 |
| binding | C4-C3 | abcnetv2_det_R | higher | 0.7690 | 0.7728 | -0.0038 | -0.0123 | 0.0045 | False | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | abcnetv2_det_F1 | higher | 0.7618 | 0.7659 | -0.0041 | -0.0118 | 0.0028 | False | 847 | 3749 | 3747 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_none_P | higher | 0.4921 | 0.4899 | 0.0021 | -0.0056 | 0.0096 | False | 740 | 1892 | 1890 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_none_R | higher | 0.5013 | 0.4987 | 0.0027 | -0.0043 | 0.0095 | False | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_none_F1 | higher | 0.4967 | 0.4943 | 0.0024 | -0.0045 | 0.0092 | False | 847 | 3749 | 3747 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_full_P | higher | 0.5560 | 0.5561 | -0.0001 | -0.0080 | 0.0076 | False | 740 | 1892 | 1890 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_full_R | higher | 0.5665 | 0.5660 | 0.0005 | -0.0061 | 0.0072 | False | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | abcnetv2_e2e_full_F1 | higher | 0.5612 | 0.5610 | 0.0002 | -0.0066 | 0.0070 | False | 847 | 3749 | 3747 | 0.0000 |
| binding | C4-C3 | crop_acc_all | higher | 0.6554 | 0.6419 | 0.0135 | 0.0044 | 0.0230 | True | 847 | 1857 | 1857 | 0.0000 |
| binding | C4-C3 | crop_cer_all | lower | 0.3717 | 0.3863 | -0.0146 | -0.0248 | -0.0044 | True | 847 | 6360 | 6360 | 0.0000 |
| binding | C4-C3 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| binding | C4-C3 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| binding | C4-C3 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| binding | C4-C3 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| binding | C4-C3 | crop_acc_12-16 | higher | 0.0635 | 0.0635 | 0.0000 | 0.0000 | 0.0000 | False | 31 | 63 | 63 | 0.0000 |
| binding | C4-C3 | crop_cer_12-16 | lower | 0.9288 | 0.9567 | -0.0279 | -0.0432 | 0.0000 | False | 31 | 323 | 323 | 0.0000 |
| binding | C4-C3 | crop_acc_16-24 | higher | 0.1746 | 0.1598 | 0.0148 | -0.0036 | 0.0353 | False | 148 | 338 | 338 | 0.0000 |
| binding | C4-C3 | crop_cer_16-24 | lower | 0.8101 | 0.8294 | -0.0193 | -0.0475 | 0.0077 | False | 148 | 1401 | 1401 | 0.0000 |
| binding | C4-C3 | crop_acc_24-32 | higher | 0.5267 | 0.4967 | 0.0300 | -0.0032 | 0.0623 | False | 176 | 300 | 300 | 0.0000 |
| binding | C4-C3 | crop_cer_24-32 | lower | 0.4474 | 0.4793 | -0.0320 | -0.0689 | 0.0060 | False | 176 | 1064 | 1064 | 0.0000 |
| binding | C4-C3 | crop_acc_32-48 | higher | 0.8427 | 0.8278 | 0.0149 | -0.0031 | 0.0373 | False | 315 | 604 | 604 | 0.0000 |
| binding | C4-C3 | crop_cer_32-48 | lower | 0.1598 | 0.1671 | -0.0073 | -0.0213 | 0.0057 | False | 315 | 1777 | 1777 | 0.0000 |
| binding | C4-C3 | crop_acc_48+ | higher | 0.8855 | 0.8818 | 0.0036 | 0.0000 | 0.0094 | False | 396 | 550 | 550 | 0.0000 |
| binding | C4-C3 | crop_cer_48+ | lower | 0.0911 | 0.0967 | -0.0056 | -0.0127 | -0.0006 | True | 396 | 1789 | 1789 | 0.0000 |
| position | C6-C2 | testr_det_P | higher | 0.7592 | 0.7587 | 0.0005 | -0.0078 | 0.0090 | False | 738 | 1865 | 1865 | 0.0000 |
| position | C6-C2 | testr_det_R | higher | 0.7625 | 0.7620 | 0.0005 | -0.0050 | 0.0062 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | testr_det_F1 | higher | 0.7609 | 0.7603 | 0.0005 | -0.0051 | 0.0063 | False | 847 | 3722 | 3722 | 0.0000 |
| position | C6-C2 | testr_e2e_none_P | higher | 0.5062 | 0.5088 | -0.0027 | -0.0099 | 0.0047 | False | 738 | 1865 | 1865 | 0.0000 |
| position | C6-C2 | testr_e2e_none_R | higher | 0.5083 | 0.5110 | -0.0027 | -0.0076 | 0.0021 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | testr_e2e_none_F1 | higher | 0.5073 | 0.5099 | -0.0027 | -0.0081 | 0.0027 | False | 847 | 3722 | 3722 | 0.0000 |
| position | C6-C2 | testr_e2e_full_P | higher | 0.5673 | 0.5684 | -0.0011 | -0.0096 | 0.0072 | False | 738 | 1865 | 1865 | 0.0000 |
| position | C6-C2 | testr_e2e_full_R | higher | 0.5697 | 0.5708 | -0.0011 | -0.0069 | 0.0046 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | testr_e2e_full_F1 | higher | 0.5685 | 0.5696 | -0.0011 | -0.0075 | 0.0053 | False | 847 | 3722 | 3722 | 0.0000 |
| position | C6-C2 | abcnetv2_det_P | higher | 0.7401 | 0.7405 | -0.0004 | -0.0062 | 0.0052 | False | 749 | 1920 | 1927 | 0.0000 |
| position | C6-C2 | abcnetv2_det_R | higher | 0.7652 | 0.7684 | -0.0032 | -0.0077 | 0.0011 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | abcnetv2_det_F1 | higher | 0.7524 | 0.7542 | -0.0018 | -0.0060 | 0.0023 | False | 847 | 3777 | 3784 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_none_P | higher | 0.4823 | 0.4805 | 0.0018 | -0.0035 | 0.0069 | False | 749 | 1920 | 1927 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_none_R | higher | 0.4987 | 0.4987 | 0.0000 | -0.0044 | 0.0046 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_none_F1 | higher | 0.4903 | 0.4894 | 0.0009 | -0.0036 | 0.0053 | False | 847 | 3777 | 3784 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_full_P | higher | 0.5453 | 0.5413 | 0.0041 | -0.0025 | 0.0103 | False | 749 | 1920 | 1927 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_full_R | higher | 0.5638 | 0.5617 | 0.0022 | -0.0037 | 0.0079 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | abcnetv2_e2e_full_F1 | higher | 0.5544 | 0.5513 | 0.0031 | -0.0027 | 0.0087 | False | 847 | 3777 | 3784 | 0.0000 |
| position | C6-C2 | crop_acc_all | higher | 0.6478 | 0.6484 | -0.0005 | -0.0048 | 0.0033 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C6-C2 | crop_cer_all | lower | 0.3822 | 0.3783 | 0.0039 | -0.0072 | 0.0171 | False | 847 | 6360 | 6360 | 0.0000 |
| position | C6-C2 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| position | C6-C2 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| position | C6-C2 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| position | C6-C2 | crop_cer_8-12 | lower | 0.8333 | 1.0000 | -0.1667 | -0.2500 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| position | C6-C2 | crop_acc_12-16 | higher | 0.0635 | 0.0635 | 0.0000 | 0.0000 | 0.0000 | False | 31 | 63 | 63 | 0.0000 |
| position | C6-C2 | crop_cer_12-16 | lower | 0.9443 | 0.9443 | 0.0000 | -0.0265 | 0.0655 | False | 31 | 323 | 323 | 0.0000 |
| position | C6-C2 | crop_acc_16-24 | higher | 0.1568 | 0.1627 | -0.0059 | -0.0189 | 0.0052 | False | 148 | 338 | 338 | 0.0000 |
| position | C6-C2 | crop_cer_16-24 | lower | 0.7916 | 0.7994 | -0.0079 | -0.0409 | 0.0162 | False | 148 | 1401 | 1401 | 0.0000 |
| position | C6-C2 | crop_acc_24-32 | higher | 0.5267 | 0.5233 | 0.0033 | 0.0000 | 0.0109 | False | 176 | 300 | 300 | 0.0000 |
| position | C6-C2 | crop_cer_24-32 | lower | 0.4812 | 0.4596 | 0.0216 | -0.0056 | 0.0629 | False | 176 | 1064 | 1064 | 0.0000 |
| position | C6-C2 | crop_acc_32-48 | higher | 0.8311 | 0.8311 | 0.0000 | -0.0082 | 0.0081 | False | 315 | 604 | 604 | 0.0000 |
| position | C6-C2 | crop_cer_32-48 | lower | 0.1621 | 0.1671 | -0.0051 | -0.0138 | 0.0026 | False | 315 | 1777 | 1777 | 0.0000 |
| position | C6-C2 | crop_acc_48+ | higher | 0.8836 | 0.8836 | 0.0000 | -0.0054 | 0.0054 | False | 396 | 550 | 550 | 0.0000 |
| position | C6-C2 | crop_cer_48+ | lower | 0.1185 | 0.1056 | 0.0129 | -0.0041 | 0.0430 | False | 396 | 1789 | 1789 | 0.0000 |
| position | C7-C4 | testr_det_P | higher | 0.7732 | 0.7748 | -0.0015 | -0.0083 | 0.0051 | False | 736 | 1839 | 1838 | 0.0000 |
| position | C7-C4 | testr_det_R | higher | 0.7658 | 0.7668 | -0.0011 | -0.0067 | 0.0043 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | testr_det_F1 | higher | 0.7695 | 0.7708 | -0.0013 | -0.0061 | 0.0033 | False | 847 | 3696 | 3695 | 0.0000 |
| position | C7-C4 | testr_e2e_none_P | higher | 0.5198 | 0.5218 | -0.0019 | -0.0081 | 0.0043 | False | 736 | 1839 | 1838 | 0.0000 |
| position | C7-C4 | testr_e2e_none_R | higher | 0.5148 | 0.5164 | -0.0016 | -0.0066 | 0.0032 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | testr_e2e_none_F1 | higher | 0.5173 | 0.5191 | -0.0018 | -0.0067 | 0.0032 | False | 847 | 3696 | 3695 | 0.0000 |
| position | C7-C4 | testr_e2e_full_P | higher | 0.5780 | 0.5827 | -0.0047 | -0.0117 | 0.0024 | False | 736 | 1839 | 1838 | 0.0000 |
| position | C7-C4 | testr_e2e_full_R | higher | 0.5724 | 0.5767 | -0.0043 | -0.0093 | 0.0011 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | testr_e2e_full_F1 | higher | 0.5752 | 0.5797 | -0.0045 | -0.0099 | 0.0009 | False | 847 | 3696 | 3695 | 0.0000 |
| position | C7-C4 | abcnetv2_det_P | higher | 0.7544 | 0.7548 | -0.0004 | -0.0049 | 0.0042 | False | 739 | 1885 | 1892 | 0.0000 |
| position | C7-C4 | abcnetv2_det_R | higher | 0.7658 | 0.7690 | -0.0032 | -0.0077 | 0.0006 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | abcnetv2_det_F1 | higher | 0.7600 | 0.7618 | -0.0018 | -0.0054 | 0.0016 | False | 847 | 3742 | 3749 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_none_P | higher | 0.4918 | 0.4921 | -0.0003 | -0.0049 | 0.0042 | False | 739 | 1885 | 1892 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_none_R | higher | 0.4992 | 0.5013 | -0.0022 | -0.0053 | 0.0006 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_none_F1 | higher | 0.4955 | 0.4967 | -0.0012 | -0.0048 | 0.0021 | False | 847 | 3742 | 3749 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_full_P | higher | 0.5528 | 0.5560 | -0.0032 | -0.0095 | 0.0030 | False | 739 | 1885 | 1892 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_full_R | higher | 0.5611 | 0.5665 | -0.0054 | -0.0104 | -0.0005 | True | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | abcnetv2_e2e_full_F1 | higher | 0.5569 | 0.5612 | -0.0043 | -0.0096 | 0.0010 | False | 847 | 3742 | 3749 | 0.0000 |
| position | C7-C4 | crop_acc_all | higher | 0.6511 | 0.6554 | -0.0043 | -0.0089 | 0.0000 | False | 847 | 1857 | 1857 | 0.0000 |
| position | C7-C4 | crop_cer_all | lower | 0.3858 | 0.3717 | 0.0142 | 0.0047 | 0.0265 | True | 847 | 6360 | 6360 | 0.0000 |
| position | C7-C4 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| position | C7-C4 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| position | C7-C4 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| position | C7-C4 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| position | C7-C4 | crop_acc_12-16 | higher | 0.0635 | 0.0635 | 0.0000 | 0.0000 | 0.0000 | False | 31 | 63 | 63 | 0.0000 |
| position | C7-C4 | crop_cer_12-16 | lower | 0.9164 | 0.9288 | -0.0124 | -0.0366 | 0.0332 | False | 31 | 323 | 323 | 0.0000 |
| position | C7-C4 | crop_acc_16-24 | higher | 0.1627 | 0.1746 | -0.0118 | -0.0241 | -0.0027 | True | 148 | 338 | 338 | 0.0000 |
| position | C7-C4 | crop_cer_16-24 | lower | 0.8351 | 0.8101 | 0.0250 | 0.0021 | 0.0605 | True | 148 | 1401 | 1401 | 0.0000 |
| position | C7-C4 | crop_acc_24-32 | higher | 0.5200 | 0.5267 | -0.0067 | -0.0233 | 0.0094 | False | 176 | 300 | 300 | 0.0000 |
| position | C7-C4 | crop_cer_24-32 | lower | 0.4690 | 0.4474 | 0.0216 | 0.0022 | 0.0434 | True | 176 | 1064 | 1064 | 0.0000 |
| position | C7-C4 | crop_acc_32-48 | higher | 0.8377 | 0.8427 | -0.0050 | -0.0141 | 0.0033 | False | 315 | 604 | 604 | 0.0000 |
| position | C7-C4 | crop_cer_32-48 | lower | 0.1671 | 0.1598 | 0.0073 | 0.0024 | 0.0129 | True | 315 | 1777 | 1777 | 0.0000 |
| position | C7-C4 | crop_acc_48+ | higher | 0.8873 | 0.8855 | 0.0018 | 0.0000 | 0.0057 | False | 396 | 550 | 550 | 0.0000 |
| position | C7-C4 | crop_cer_48+ | lower | 0.1040 | 0.0911 | 0.0129 | -0.0024 | 0.0434 | False | 396 | 1789 | 1789 | 0.0000 |
| slot | C4u-C4 | testr_det_P | higher | 0.7686 | 0.7748 | -0.0061 | -0.0143 | 0.0019 | False | 737 | 1837 | 1838 | 0.0000 |
| slot | C4u-C4 | testr_det_R | higher | 0.7604 | 0.7668 | -0.0065 | -0.0132 | 0.0000 | False | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | testr_det_F1 | higher | 0.7645 | 0.7708 | -0.0063 | -0.0123 | -0.0006 | True | 847 | 3694 | 3695 | 0.0000 |
| slot | C4u-C4 | testr_e2e_none_P | higher | 0.5084 | 0.5218 | -0.0133 | -0.0223 | -0.0047 | True | 737 | 1837 | 1838 | 0.0000 |
| slot | C4u-C4 | testr_e2e_none_R | higher | 0.5030 | 0.5164 | -0.0135 | -0.0216 | -0.0060 | True | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | testr_e2e_none_F1 | higher | 0.5057 | 0.5191 | -0.0134 | -0.0213 | -0.0059 | True | 847 | 3694 | 3695 | 0.0000 |
| slot | C4u-C4 | testr_e2e_full_P | higher | 0.5667 | 0.5827 | -0.0160 | -0.0260 | -0.0061 | True | 737 | 1837 | 1838 | 0.0000 |
| slot | C4u-C4 | testr_e2e_full_R | higher | 0.5606 | 0.5767 | -0.0162 | -0.0246 | -0.0078 | True | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | testr_e2e_full_F1 | higher | 0.5636 | 0.5797 | -0.0161 | -0.0248 | -0.0076 | True | 847 | 3694 | 3695 | 0.0000 |
| slot | C4u-C4 | abcnetv2_det_P | higher | 0.7501 | 0.7548 | -0.0046 | -0.0113 | 0.0017 | False | 740 | 1897 | 1892 | 0.0000 |
| slot | C4u-C4 | abcnetv2_det_R | higher | 0.7663 | 0.7690 | -0.0027 | -0.0083 | 0.0028 | False | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | abcnetv2_det_F1 | higher | 0.7581 | 0.7618 | -0.0037 | -0.0091 | 0.0016 | False | 847 | 3754 | 3749 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_none_P | higher | 0.4808 | 0.4921 | -0.0113 | -0.0186 | -0.0042 | True | 740 | 1897 | 1892 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_none_R | higher | 0.4911 | 0.5013 | -0.0102 | -0.0168 | -0.0042 | True | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_none_F1 | higher | 0.4859 | 0.4967 | -0.0108 | -0.0175 | -0.0045 | True | 847 | 3754 | 3749 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_full_P | higher | 0.5372 | 0.5560 | -0.0189 | -0.0282 | -0.0100 | True | 740 | 1897 | 1892 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_full_R | higher | 0.5487 | 0.5665 | -0.0178 | -0.0262 | -0.0098 | True | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | abcnetv2_e2e_full_F1 | higher | 0.5429 | 0.5612 | -0.0183 | -0.0270 | -0.0101 | True | 847 | 3754 | 3749 | 0.0000 |
| slot | C4u-C4 | crop_acc_all | higher | 0.6370 | 0.6554 | -0.0183 | -0.0269 | -0.0101 | True | 847 | 1857 | 1857 | 0.0000 |
| slot | C4u-C4 | crop_cer_all | lower | 0.3961 | 0.3717 | 0.0244 | 0.0153 | 0.0337 | True | 847 | 6360 | 6360 | 0.0000 |
| slot | C4u-C4 | crop_acc_<8 | higher | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| slot | C4u-C4 | crop_cer_<8 | lower | undefined | undefined | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 1.0000 |
| slot | C4u-C4 | crop_acc_8-12 | higher | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 2 | 2 | 0.1348 |
| slot | C4u-C4 | crop_cer_8-12 | lower | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | False | 2 | 6 | 6 | 0.1348 |
| slot | C4u-C4 | crop_acc_12-16 | higher | 0.0635 | 0.0635 | 0.0000 | 0.0000 | 0.0000 | False | 31 | 63 | 63 | 0.0000 |
| slot | C4u-C4 | crop_cer_12-16 | lower | 0.9598 | 0.9288 | 0.0310 | -0.0052 | 0.0710 | False | 31 | 323 | 323 | 0.0000 |
| slot | C4u-C4 | crop_acc_16-24 | higher | 0.1420 | 0.1746 | -0.0325 | -0.0632 | -0.0062 | True | 148 | 338 | 338 | 0.0000 |
| slot | C4u-C4 | crop_cer_16-24 | lower | 0.8430 | 0.8101 | 0.0328 | 0.0080 | 0.0617 | True | 148 | 1401 | 1401 | 0.0000 |
| slot | C4u-C4 | crop_acc_24-32 | higher | 0.4767 | 0.5267 | -0.0500 | -0.0793 | -0.0230 | True | 176 | 300 | 300 | 0.0000 |
| slot | C4u-C4 | crop_cer_24-32 | lower | 0.5038 | 0.4474 | 0.0564 | 0.0263 | 0.0869 | True | 176 | 1064 | 1064 | 0.0000 |
| slot | C4u-C4 | crop_acc_32-48 | higher | 0.8311 | 0.8427 | -0.0116 | -0.0258 | 0.0016 | False | 315 | 604 | 604 | 0.0000 |
| slot | C4u-C4 | crop_cer_32-48 | lower | 0.1756 | 0.1598 | 0.0158 | 0.0030 | 0.0301 | True | 315 | 1777 | 1777 | 0.0000 |
| slot | C4u-C4 | crop_acc_48+ | higher | 0.8836 | 0.8855 | -0.0018 | -0.0086 | 0.0038 | False | 396 | 550 | 550 | 0.0000 |
| slot | C4u-C4 | crop_cer_48+ | lower | 0.0973 | 0.0911 | 0.0061 | -0.0006 | 0.0159 | False | 396 | 1789 | 1789 | 0.0000 |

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
| C1 vs C0 | psnr_in_capped100 | higher | 35.0742 | 34.4053 | 35.7346 | 847 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_in_pooled | higher | 29.4904 | 28.6502 | 30.3491 | 847 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | psnr_out_capped100 | higher | 44.1794 | 43.7963 | 44.5550 | 847 | 0 | 0 | 0 | 0.0000 |
| C1 vs C0 | psnr_out_pooled | higher | 40.0946 | 39.4928 | 40.7007 | 847 | 0 | 0 |  | 0.0000 |
| C1 vs C0 | lpips_in | lower | 0.0330 | 0.0287 | 0.0376 | 847 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out | lower | 0.0169 | 0.0156 | 0.0182 | 847 | 0 |  |  | 0.0000 |
| C1 vs C0 | lpips_out_isolated | lower | 0.0157 | 0.0144 | 0.0170 | 847 | 0 |  |  | 0.0000 |
| C2 vs C0 | psnr_in_capped100 | higher | 38.1736 | 37.4629 | 38.8702 | 847 | 0 | 0 | 0 | 0.0000 |
| C2 vs C0 | psnr_in_pooled | higher | 31.3106 | 30.4497 | 32.1981 | 847 | 0 | 0 |  | 0.0000 |
| C2 vs C0 | psnr_out_capped100 | higher | 47.1661 | 46.7624 | 47.5586 | 847 | 0 | 0 | 0 | 0.0000 |
| C2 vs C0 | psnr_out_pooled | higher | 42.4484 | 41.8624 | 43.0581 | 847 | 0 | 0 |  | 0.0000 |
| C2 vs C0 | lpips_in | lower | 0.0244 | 0.0205 | 0.0287 | 847 | 0 |  |  | 0.0000 |
| C2 vs C0 | lpips_out | lower | 0.0095 | 0.0087 | 0.0105 | 847 | 0 |  |  | 0.0000 |
| C2 vs C0 | lpips_out_isolated | lower | 0.0087 | 0.0079 | 0.0096 | 847 | 0 |  |  | 0.0000 |
| C3 vs C0 | psnr_in_capped100 | higher | 39.1535 | 38.4317 | 39.8684 | 847 | 0 | 0 | 0 | 0.0000 |
| C3 vs C0 | psnr_in_pooled | higher | 31.6081 | 30.7439 | 32.5122 | 847 | 0 | 0 |  | 0.0000 |
| C3 vs C0 | psnr_out_capped100 | higher | 51.7716 | 51.5011 | 52.0404 | 847 | 0 | 0 | 0 | 0.0000 |
| C3 vs C0 | psnr_out_pooled | higher | 49.1890 | 48.6684 | 49.7148 | 847 | 0 | 0 |  | 0.0000 |
| C3 vs C0 | lpips_in | lower | 0.0200 | 0.0165 | 0.0238 | 847 | 0 |  |  | 0.0000 |
| C3 vs C0 | lpips_out | lower | 0.0028 | 0.0026 | 0.0030 | 847 | 0 |  |  | 0.0000 |
| C3 vs C0 | lpips_out_isolated | lower | 0.0020 | 0.0019 | 0.0022 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | psnr_in_capped100 | higher | 40.0937 | 39.3663 | 40.8041 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_in_pooled | higher | 32.1646 | 31.2465 | 33.1208 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | psnr_out_capped100 | higher | 52.5505 | 52.3020 | 52.7919 | 847 | 0 | 0 | 0 | 0.0000 |
| C4 vs C0 | psnr_out_pooled | higher | 50.4210 | 49.9784 | 50.8670 | 847 | 0 | 0 |  | 0.0000 |
| C4 vs C0 | lpips_in | lower | 0.0183 | 0.0149 | 0.0221 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out | lower | 0.0023 | 0.0021 | 0.0025 | 847 | 0 |  |  | 0.0000 |
| C4 vs C0 | lpips_out_isolated | lower | 0.0016 | 0.0015 | 0.0018 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | psnr_in_capped100 | higher | 41.7801 | 41.1007 | 42.4442 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_in_pooled | higher | 34.9258 | 33.8901 | 36.0236 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | psnr_out_capped100 | higher | 52.8733 | 52.6397 | 53.1082 | 847 | 0 | 0 | 0 | 0.0000 |
| C5 vs C0 | psnr_out_pooled | higher | 50.8363 | 50.3354 | 51.3237 | 847 | 0 | 0 |  | 0.0000 |
| C5 vs C0 | lpips_in | lower | 0.0146 | 0.0114 | 0.0182 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out | lower | 0.0019 | 0.0018 | 0.0021 | 847 | 0 |  |  | 0.0000 |
| C5 vs C0 | lpips_out_isolated | lower | 0.0015 | 0.0014 | 0.0017 | 847 | 0 |  |  | 0.0000 |
| C6 vs C0 | psnr_in_capped100 | higher | 38.3510 | 37.6405 | 39.0453 | 847 | 0 | 0 | 0 | 0.0000 |
| C6 vs C0 | psnr_in_pooled | higher | 31.4533 | 30.5862 | 32.3491 | 847 | 0 | 0 |  | 0.0000 |
| C6 vs C0 | psnr_out_capped100 | higher | 47.3496 | 46.9552 | 47.7365 | 847 | 0 | 0 | 0 | 0.0000 |
| C6 vs C0 | psnr_out_pooled | higher | 42.7383 | 42.1557 | 43.3492 | 847 | 0 | 0 |  | 0.0000 |
| C6 vs C0 | lpips_in | lower | 0.0234 | 0.0196 | 0.0275 | 847 | 0 |  |  | 0.0000 |
| C6 vs C0 | lpips_out | lower | 0.0091 | 0.0083 | 0.0100 | 847 | 0 |  |  | 0.0000 |
| C6 vs C0 | lpips_out_isolated | lower | 0.0083 | 0.0075 | 0.0092 | 847 | 0 |  |  | 0.0000 |
| C7 vs C0 | psnr_in_capped100 | higher | 40.2589 | 39.5417 | 40.9672 | 847 | 0 | 0 | 0 | 0.0000 |
| C7 vs C0 | psnr_in_pooled | higher | 32.3297 | 31.4034 | 33.2865 | 847 | 0 | 0 |  | 0.0000 |
| C7 vs C0 | psnr_out_capped100 | higher | 52.6255 | 52.3810 | 52.8647 | 847 | 0 | 0 | 0 | 0.0000 |
| C7 vs C0 | psnr_out_pooled | higher | 50.5532 | 50.1122 | 50.9884 | 847 | 0 | 0 |  | 0.0000 |
| C7 vs C0 | lpips_in | lower | 0.0176 | 0.0143 | 0.0212 | 847 | 0 |  |  | 0.0000 |
| C7 vs C0 | lpips_out | lower | 0.0022 | 0.0020 | 0.0024 | 847 | 0 |  |  | 0.0000 |
| C7 vs C0 | lpips_out_isolated | lower | 0.0016 | 0.0015 | 0.0017 | 847 | 0 |  |  | 0.0000 |
| C4u vs C0 | psnr_in_capped100 | higher | 40.7214 | 40.0349 | 41.3975 | 847 | 0 | 0 | 0 | 0.0000 |
| C4u vs C0 | psnr_in_pooled | higher | 33.1178 | 32.1584 | 34.1336 | 847 | 0 | 0 |  | 0.0000 |
| C4u vs C0 | psnr_out_capped100 | higher | 52.5105 | 52.2697 | 52.7449 | 847 | 0 | 0 | 0 | 0.0000 |
| C4u vs C0 | psnr_out_pooled | higher | 50.4983 | 50.0442 | 50.9461 | 847 | 0 | 0 |  | 0.0000 |
| C4u vs C0 | lpips_in | lower | 0.0136 | 0.0109 | 0.0167 | 847 | 0 |  |  | 0.0000 |
| C4u vs C0 | lpips_out | lower | 0.0023 | 0.0021 | 0.0025 | 847 | 0 |  |  | 0.0000 |
| C4u vs C0 | lpips_out_isolated | lower | 0.0017 | 0.0016 | 0.0020 | 847 | 0 |  |  | 0.0000 |

# Cells

| cell | metric | value | ci_low | ci_high | images | denominator | undefined_replicates |
|---|---|---|---|---|---|---|---|
| C0 | testr_det_P | 0.7631 | 0.7223 | 0.8005 | 717 | 1815 | 0.0000 |
| C0 | testr_det_R | 0.7458 | 0.7141 | 0.7764 | 847 | 1857 | 0.0000 |
| C0 | testr_det_F1 | 0.7544 | 0.7250 | 0.7823 | 847 | 3672 | 0.0000 |
| C0 | testr_e2e_none_P | 0.4551 | 0.4165 | 0.4964 | 717 | 1815 | 0.0000 |
| C0 | testr_e2e_none_R | 0.4448 | 0.4087 | 0.4827 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_none_F1 | 0.4499 | 0.4143 | 0.4874 | 847 | 3672 | 0.0000 |
| C0 | testr_e2e_full_P | 0.5168 | 0.4758 | 0.5596 | 717 | 1815 | 0.0000 |
| C0 | testr_e2e_full_R | 0.5051 | 0.4668 | 0.5447 | 847 | 1857 | 0.0000 |
| C0 | testr_e2e_full_F1 | 0.5109 | 0.4739 | 0.5494 | 847 | 3672 | 0.0000 |
| C0 | abcnetv2_det_P | 0.7412 | 0.7073 | 0.7757 | 728 | 1870 | 0.0000 |
| C0 | abcnetv2_det_R | 0.7464 | 0.7178 | 0.7742 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_det_F1 | 0.7438 | 0.7163 | 0.7708 | 847 | 3727 | 0.0000 |
| C0 | abcnetv2_e2e_none_P | 0.4348 | 0.3967 | 0.4756 | 728 | 1870 | 0.0000 |
| C0 | abcnetv2_e2e_none_R | 0.4378 | 0.4017 | 0.4758 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_none_F1 | 0.4363 | 0.4005 | 0.4743 | 847 | 3727 | 0.0000 |
| C0 | abcnetv2_e2e_full_P | 0.4979 | 0.4577 | 0.5403 | 728 | 1870 | 0.0000 |
| C0 | abcnetv2_e2e_full_R | 0.5013 | 0.4631 | 0.5408 | 847 | 1857 | 0.0000 |
| C0 | abcnetv2_e2e_full_F1 | 0.4996 | 0.4616 | 0.5386 | 847 | 3727 | 0.0000 |
| C0 | crop_acc_all | 0.5773 | 0.5365 | 0.6188 | 847 | 1857 | 0.0000 |
| C0 | crop_cer_all | 0.4822 | 0.4341 | 0.5291 | 847 | 6360 | 0.0000 |
| C0 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C0 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C0 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C0 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C0 | crop_cer_12-16 | 0.9690 | 0.9269 | 1.0487 | 31 | 323 | 0.0000 |
| C0 | crop_acc_16-24 | 0.1006 | 0.0644 | 0.1424 | 148 | 338 | 0.0000 |
| C0 | crop_cer_16-24 | 0.9136 | 0.8683 | 0.9618 | 148 | 1401 | 0.0000 |
| C0 | crop_acc_24-32 | 0.3600 | 0.2842 | 0.4375 | 176 | 300 | 0.0000 |
| C0 | crop_cer_24-32 | 0.7021 | 0.6306 | 0.7722 | 176 | 1064 | 0.0000 |
| C0 | crop_acc_32-48 | 0.7500 | 0.7027 | 0.7956 | 315 | 604 | 0.0000 |
| C0 | crop_cer_32-48 | 0.2847 | 0.2208 | 0.3531 | 315 | 1777 | 0.0000 |
| C0 | crop_acc_48+ | 0.8600 | 0.8234 | 0.8942 | 396 | 550 | 0.0000 |
| C0 | crop_cer_48+ | 0.1202 | 0.0846 | 0.1585 | 396 | 1789 | 0.0000 |
| C1 | testr_det_P | 0.7609 | 0.7214 | 0.7981 | 743 | 1899 | 0.0000 |
| C1 | testr_det_R | 0.7781 | 0.7483 | 0.8066 | 847 | 1857 | 0.0000 |
| C1 | testr_det_F1 | 0.7694 | 0.7408 | 0.7971 | 847 | 3756 | 0.0000 |
| C1 | testr_e2e_none_P | 0.5577 | 0.5185 | 0.5978 | 743 | 1899 | 0.0000 |
| C1 | testr_e2e_none_R | 0.5703 | 0.5342 | 0.6057 | 847 | 1857 | 0.0000 |
| C1 | testr_e2e_none_F1 | 0.5639 | 0.5294 | 0.5986 | 847 | 3756 | 0.0000 |
| C1 | testr_e2e_full_P | 0.6214 | 0.5816 | 0.6614 | 743 | 1899 | 0.0000 |
| C1 | testr_e2e_full_R | 0.6354 | 0.5998 | 0.6700 | 847 | 1857 | 0.0000 |
| C1 | testr_e2e_full_F1 | 0.6283 | 0.5946 | 0.6620 | 847 | 3756 | 0.0000 |
| C1 | abcnetv2_det_P | 0.7384 | 0.7010 | 0.7762 | 743 | 1953 | 0.0000 |
| C1 | abcnetv2_det_R | 0.7765 | 0.7478 | 0.8036 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_det_F1 | 0.7570 | 0.7279 | 0.7857 | 847 | 3810 | 0.0000 |
| C1 | abcnetv2_e2e_none_P | 0.5300 | 0.4913 | 0.5706 | 743 | 1953 | 0.0000 |
| C1 | abcnetv2_e2e_none_R | 0.5574 | 0.5219 | 0.5927 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_e2e_none_F1 | 0.5433 | 0.5078 | 0.5793 | 847 | 3810 | 0.0000 |
| C1 | abcnetv2_e2e_full_P | 0.5899 | 0.5504 | 0.6314 | 743 | 1953 | 0.0000 |
| C1 | abcnetv2_e2e_full_R | 0.6204 | 0.5851 | 0.6556 | 847 | 1857 | 0.0000 |
| C1 | abcnetv2_e2e_full_F1 | 0.6047 | 0.5693 | 0.6408 | 847 | 3810 | 0.0000 |
| C1 | crop_acc_all | 0.7097 | 0.6707 | 0.7473 | 847 | 1857 | 0.0000 |
| C1 | crop_cer_all | 0.3003 | 0.2527 | 0.3523 | 847 | 6360 | 0.0000 |
| C1 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C1 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C1 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C1 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C1 | crop_acc_12-16 | 0.0794 | 0.0241 | 0.1667 | 31 | 63 | 0.0000 |
| C1 | crop_cer_12-16 | 0.9319 | 0.8800 | 0.9944 | 31 | 323 | 0.0000 |
| C1 | crop_acc_16-24 | 0.2899 | 0.2182 | 0.3649 | 148 | 338 | 0.0000 |
| C1 | crop_cer_16-24 | 0.6388 | 0.5709 | 0.7065 | 148 | 1401 | 0.0000 |
| C1 | crop_acc_24-32 | 0.6333 | 0.5613 | 0.7030 | 176 | 300 | 0.0000 |
| C1 | crop_cer_24-32 | 0.3318 | 0.2591 | 0.4112 | 176 | 1064 | 0.0000 |
| C1 | crop_acc_32-48 | 0.8841 | 0.8476 | 0.9174 | 315 | 604 | 0.0000 |
| C1 | crop_cer_32-48 | 0.1131 | 0.0729 | 0.1601 | 315 | 1777 | 0.0000 |
| C1 | crop_acc_48+ | 0.8927 | 0.8574 | 0.9246 | 396 | 550 | 0.0000 |
| C1 | crop_cer_48+ | 0.0861 | 0.0538 | 0.1251 | 396 | 1789 | 0.0000 |
| C2 | testr_det_P | 0.7587 | 0.7187 | 0.7969 | 735 | 1865 | 0.0000 |
| C2 | testr_det_R | 0.7620 | 0.7314 | 0.7914 | 847 | 1857 | 0.0000 |
| C2 | testr_det_F1 | 0.7603 | 0.7318 | 0.7886 | 847 | 3722 | 0.0000 |
| C2 | testr_e2e_none_P | 0.5088 | 0.4690 | 0.5508 | 735 | 1865 | 0.0000 |
| C2 | testr_e2e_none_R | 0.5110 | 0.4735 | 0.5493 | 847 | 1857 | 0.0000 |
| C2 | testr_e2e_none_F1 | 0.5099 | 0.4738 | 0.5478 | 847 | 3722 | 0.0000 |
| C2 | testr_e2e_full_P | 0.5684 | 0.5273 | 0.6110 | 735 | 1865 | 0.0000 |
| C2 | testr_e2e_full_R | 0.5708 | 0.5329 | 0.6097 | 847 | 1857 | 0.0000 |
| C2 | testr_e2e_full_F1 | 0.5696 | 0.5328 | 0.6071 | 847 | 3722 | 0.0000 |
| C2 | abcnetv2_det_P | 0.7405 | 0.7031 | 0.7778 | 745 | 1927 | 0.0000 |
| C2 | abcnetv2_det_R | 0.7684 | 0.7409 | 0.7948 | 847 | 1857 | 0.0000 |
| C2 | abcnetv2_det_F1 | 0.7542 | 0.7263 | 0.7822 | 847 | 3784 | 0.0000 |
| C2 | abcnetv2_e2e_none_P | 0.4805 | 0.4416 | 0.5223 | 745 | 1927 | 0.0000 |
| C2 | abcnetv2_e2e_none_R | 0.4987 | 0.4622 | 0.5364 | 847 | 1857 | 0.0000 |
| C2 | abcnetv2_e2e_none_F1 | 0.4894 | 0.4528 | 0.5276 | 847 | 3784 | 0.0000 |
| C2 | abcnetv2_e2e_full_P | 0.5413 | 0.5010 | 0.5845 | 745 | 1927 | 0.0000 |
| C2 | abcnetv2_e2e_full_R | 0.5617 | 0.5240 | 0.5995 | 847 | 1857 | 0.0000 |
| C2 | abcnetv2_e2e_full_F1 | 0.5513 | 0.5137 | 0.5898 | 847 | 3784 | 0.0000 |
| C2 | crop_acc_all | 0.6484 | 0.6074 | 0.6892 | 847 | 1857 | 0.0000 |
| C2 | crop_cer_all | 0.3783 | 0.3264 | 0.4320 | 847 | 6360 | 0.0000 |
| C2 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C2 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C2 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C2 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C2 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C2 | crop_cer_12-16 | 0.9443 | 0.8764 | 0.9884 | 31 | 323 | 0.0000 |
| C2 | crop_acc_16-24 | 0.1627 | 0.1131 | 0.2176 | 148 | 338 | 0.0000 |
| C2 | crop_cer_16-24 | 0.7994 | 0.7341 | 0.8642 | 148 | 1401 | 0.0000 |
| C2 | crop_acc_24-32 | 0.5233 | 0.4502 | 0.5957 | 176 | 300 | 0.0000 |
| C2 | crop_cer_24-32 | 0.4596 | 0.3839 | 0.5407 | 176 | 1064 | 0.0000 |
| C2 | crop_acc_32-48 | 0.8311 | 0.7878 | 0.8722 | 315 | 604 | 0.0000 |
| C2 | crop_cer_32-48 | 0.1671 | 0.1197 | 0.2195 | 315 | 1777 | 0.0000 |
| C2 | crop_acc_48+ | 0.8836 | 0.8485 | 0.9157 | 396 | 550 | 0.0000 |
| C2 | crop_cer_48+ | 0.1056 | 0.0659 | 0.1556 | 396 | 1789 | 0.0000 |
| C3 | testr_det_P | 0.7727 | 0.7326 | 0.8091 | 733 | 1843 | 0.0000 |
| C3 | testr_det_R | 0.7668 | 0.7369 | 0.7960 | 847 | 1857 | 0.0000 |
| C3 | testr_det_F1 | 0.7697 | 0.7411 | 0.7970 | 847 | 3700 | 0.0000 |
| C3 | testr_e2e_none_P | 0.5068 | 0.4678 | 0.5480 | 733 | 1843 | 0.0000 |
| C3 | testr_e2e_none_R | 0.5030 | 0.4658 | 0.5414 | 847 | 1857 | 0.0000 |
| C3 | testr_e2e_none_F1 | 0.5049 | 0.4697 | 0.5424 | 847 | 3700 | 0.0000 |
| C3 | testr_e2e_full_P | 0.5714 | 0.5313 | 0.6121 | 733 | 1843 | 0.0000 |
| C3 | testr_e2e_full_R | 0.5670 | 0.5293 | 0.6059 | 847 | 1857 | 0.0000 |
| C3 | testr_e2e_full_F1 | 0.5692 | 0.5333 | 0.6064 | 847 | 3700 | 0.0000 |
| C3 | abcnetv2_det_P | 0.7593 | 0.7236 | 0.7941 | 739 | 1890 | 0.0000 |
| C3 | abcnetv2_det_R | 0.7728 | 0.7455 | 0.7990 | 847 | 1857 | 0.0000 |
| C3 | abcnetv2_det_F1 | 0.7659 | 0.7390 | 0.7925 | 847 | 3747 | 0.0000 |
| C3 | abcnetv2_e2e_none_P | 0.4899 | 0.4515 | 0.5315 | 739 | 1890 | 0.0000 |
| C3 | abcnetv2_e2e_none_R | 0.4987 | 0.4619 | 0.5366 | 847 | 1857 | 0.0000 |
| C3 | abcnetv2_e2e_none_F1 | 0.4943 | 0.4576 | 0.5326 | 847 | 3747 | 0.0000 |
| C3 | abcnetv2_e2e_full_P | 0.5561 | 0.5159 | 0.5985 | 739 | 1890 | 0.0000 |
| C3 | abcnetv2_e2e_full_R | 0.5660 | 0.5279 | 0.6041 | 847 | 1857 | 0.0000 |
| C3 | abcnetv2_e2e_full_F1 | 0.5610 | 0.5240 | 0.5991 | 847 | 3747 | 0.0000 |
| C3 | crop_acc_all | 0.6419 | 0.6009 | 0.6826 | 847 | 1857 | 0.0000 |
| C3 | crop_cer_all | 0.3863 | 0.3340 | 0.4412 | 847 | 6360 | 0.0000 |
| C3 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C3 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C3 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C3 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C3 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C3 | crop_cer_12-16 | 0.9567 | 0.9007 | 0.9864 | 31 | 323 | 0.0000 |
| C3 | crop_acc_16-24 | 0.1598 | 0.1105 | 0.2145 | 148 | 338 | 0.0000 |
| C3 | crop_cer_16-24 | 0.8294 | 0.7542 | 0.9100 | 148 | 1401 | 0.0000 |
| C3 | crop_acc_24-32 | 0.4967 | 0.4228 | 0.5700 | 176 | 300 | 0.0000 |
| C3 | crop_cer_24-32 | 0.4793 | 0.4073 | 0.5541 | 176 | 1064 | 0.0000 |
| C3 | crop_acc_32-48 | 0.8278 | 0.7851 | 0.8688 | 315 | 604 | 0.0000 |
| C3 | crop_cer_32-48 | 0.1671 | 0.1181 | 0.2216 | 315 | 1777 | 0.0000 |
| C3 | crop_acc_48+ | 0.8818 | 0.8466 | 0.9142 | 396 | 550 | 0.0000 |
| C3 | crop_cer_48+ | 0.0967 | 0.0662 | 0.1299 | 396 | 1789 | 0.0000 |
| C4 | testr_det_P | 0.7748 | 0.7346 | 0.8112 | 731 | 1838 | 0.0000 |
| C4 | testr_det_R | 0.7668 | 0.7358 | 0.7961 | 847 | 1857 | 0.0000 |
| C4 | testr_det_F1 | 0.7708 | 0.7424 | 0.7977 | 847 | 3695 | 0.0000 |
| C4 | testr_e2e_none_P | 0.5218 | 0.4828 | 0.5623 | 731 | 1838 | 0.0000 |
| C4 | testr_e2e_none_R | 0.5164 | 0.4803 | 0.5535 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_none_F1 | 0.5191 | 0.4838 | 0.5557 | 847 | 3695 | 0.0000 |
| C4 | testr_e2e_full_P | 0.5827 | 0.5421 | 0.6240 | 731 | 1838 | 0.0000 |
| C4 | testr_e2e_full_R | 0.5767 | 0.5396 | 0.6142 | 847 | 1857 | 0.0000 |
| C4 | testr_e2e_full_F1 | 0.5797 | 0.5440 | 0.6163 | 847 | 3695 | 0.0000 |
| C4 | abcnetv2_det_P | 0.7548 | 0.7190 | 0.7898 | 738 | 1892 | 0.0000 |
| C4 | abcnetv2_det_R | 0.7690 | 0.7399 | 0.7967 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_det_F1 | 0.7618 | 0.7339 | 0.7890 | 847 | 3749 | 0.0000 |
| C4 | abcnetv2_e2e_none_P | 0.4921 | 0.4545 | 0.5320 | 738 | 1892 | 0.0000 |
| C4 | abcnetv2_e2e_none_R | 0.5013 | 0.4655 | 0.5385 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_none_F1 | 0.4967 | 0.4612 | 0.5335 | 847 | 3749 | 0.0000 |
| C4 | abcnetv2_e2e_full_P | 0.5560 | 0.5169 | 0.5974 | 738 | 1892 | 0.0000 |
| C4 | abcnetv2_e2e_full_R | 0.5665 | 0.5288 | 0.6042 | 847 | 1857 | 0.0000 |
| C4 | abcnetv2_e2e_full_F1 | 0.5612 | 0.5249 | 0.5988 | 847 | 3749 | 0.0000 |
| C4 | crop_acc_all | 0.6554 | 0.6160 | 0.6942 | 847 | 1857 | 0.0000 |
| C4 | crop_cer_all | 0.3717 | 0.3223 | 0.4229 | 847 | 6360 | 0.0000 |
| C4 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C4 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C4 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C4 | crop_cer_12-16 | 0.9288 | 0.8803 | 0.9670 | 31 | 323 | 0.0000 |
| C4 | crop_acc_16-24 | 0.1746 | 0.1232 | 0.2294 | 148 | 338 | 0.0000 |
| C4 | crop_cer_16-24 | 0.8101 | 0.7333 | 0.8912 | 148 | 1401 | 0.0000 |
| C4 | crop_acc_24-32 | 0.5267 | 0.4528 | 0.6000 | 176 | 300 | 0.0000 |
| C4 | crop_cer_24-32 | 0.4474 | 0.3691 | 0.5333 | 176 | 1064 | 0.0000 |
| C4 | crop_acc_32-48 | 0.8427 | 0.8047 | 0.8789 | 315 | 604 | 0.0000 |
| C4 | crop_cer_32-48 | 0.1598 | 0.1136 | 0.2108 | 315 | 1777 | 0.0000 |
| C4 | crop_acc_48+ | 0.8855 | 0.8507 | 0.9170 | 396 | 550 | 0.0000 |
| C4 | crop_cer_48+ | 0.0911 | 0.0612 | 0.1239 | 396 | 1789 | 0.0000 |
| C5 | testr_det_P | 0.7645 | 0.7233 | 0.8017 | 732 | 1847 | 0.0000 |
| C5 | testr_det_R | 0.7604 | 0.7297 | 0.7903 | 847 | 1857 | 0.0000 |
| C5 | testr_det_F1 | 0.7624 | 0.7334 | 0.7901 | 847 | 3704 | 0.0000 |
| C5 | testr_e2e_none_P | 0.4656 | 0.4265 | 0.5070 | 732 | 1847 | 0.0000 |
| C5 | testr_e2e_none_R | 0.4631 | 0.4264 | 0.5016 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_none_F1 | 0.4644 | 0.4289 | 0.5021 | 847 | 3704 | 0.0000 |
| C5 | testr_e2e_full_P | 0.5295 | 0.4885 | 0.5724 | 732 | 1847 | 0.0000 |
| C5 | testr_e2e_full_R | 0.5267 | 0.4882 | 0.5661 | 847 | 1857 | 0.0000 |
| C5 | testr_e2e_full_F1 | 0.5281 | 0.4908 | 0.5667 | 847 | 3704 | 0.0000 |
| C5 | abcnetv2_det_P | 0.7481 | 0.7120 | 0.7838 | 736 | 1890 | 0.0000 |
| C5 | abcnetv2_det_R | 0.7614 | 0.7327 | 0.7886 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_det_F1 | 0.7547 | 0.7267 | 0.7823 | 847 | 3747 | 0.0000 |
| C5 | abcnetv2_e2e_none_P | 0.4413 | 0.4028 | 0.4825 | 736 | 1890 | 0.0000 |
| C5 | abcnetv2_e2e_none_R | 0.4491 | 0.4130 | 0.4867 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_none_F1 | 0.4452 | 0.4093 | 0.4834 | 847 | 3747 | 0.0000 |
| C5 | abcnetv2_e2e_full_P | 0.5069 | 0.4663 | 0.5491 | 736 | 1890 | 0.0000 |
| C5 | abcnetv2_e2e_full_R | 0.5159 | 0.4776 | 0.5546 | 847 | 1857 | 0.0000 |
| C5 | abcnetv2_e2e_full_F1 | 0.5113 | 0.4733 | 0.5504 | 847 | 3747 | 0.0000 |
| C5 | crop_acc_all | 0.5977 | 0.5557 | 0.6400 | 847 | 1857 | 0.0000 |
| C5 | crop_cer_all | 0.4514 | 0.4000 | 0.5037 | 847 | 6360 | 0.0000 |
| C5 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C5 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C5 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C5 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C5 | crop_cer_12-16 | 0.9721 | 0.9377 | 1.0177 | 31 | 323 | 0.0000 |
| C5 | crop_acc_16-24 | 0.1095 | 0.0695 | 0.1548 | 148 | 338 | 0.0000 |
| C5 | crop_cer_16-24 | 0.9008 | 0.8293 | 0.9948 | 148 | 1401 | 0.0000 |
| C5 | crop_acc_24-32 | 0.4067 | 0.3278 | 0.4851 | 176 | 300 | 0.0000 |
| C5 | crop_cer_24-32 | 0.6447 | 0.5653 | 0.7258 | 176 | 1064 | 0.0000 |
| C5 | crop_acc_32-48 | 0.7715 | 0.7250 | 0.8174 | 315 | 604 | 0.0000 |
| C5 | crop_cer_32-48 | 0.2341 | 0.1805 | 0.2895 | 315 | 1777 | 0.0000 |
| C5 | crop_acc_48+ | 0.8745 | 0.8390 | 0.9070 | 396 | 550 | 0.0000 |
| C5 | crop_cer_48+ | 0.1045 | 0.0724 | 0.1392 | 396 | 1789 | 0.0000 |
| C6 | testr_det_P | 0.7592 | 0.7186 | 0.7975 | 732 | 1865 | 0.0000 |
| C6 | testr_det_R | 0.7625 | 0.7320 | 0.7922 | 847 | 1857 | 0.0000 |
| C6 | testr_det_F1 | 0.7609 | 0.7315 | 0.7892 | 847 | 3722 | 0.0000 |
| C6 | testr_e2e_none_P | 0.5062 | 0.4662 | 0.5479 | 732 | 1865 | 0.0000 |
| C6 | testr_e2e_none_R | 0.5083 | 0.4712 | 0.5463 | 847 | 1857 | 0.0000 |
| C6 | testr_e2e_none_F1 | 0.5073 | 0.4709 | 0.5451 | 847 | 3722 | 0.0000 |
| C6 | testr_e2e_full_P | 0.5673 | 0.5259 | 0.6096 | 732 | 1865 | 0.0000 |
| C6 | testr_e2e_full_R | 0.5697 | 0.5319 | 0.6082 | 847 | 1857 | 0.0000 |
| C6 | testr_e2e_full_F1 | 0.5685 | 0.5324 | 0.6061 | 847 | 3722 | 0.0000 |
| C6 | abcnetv2_det_P | 0.7401 | 0.7023 | 0.7775 | 745 | 1920 | 0.0000 |
| C6 | abcnetv2_det_R | 0.7652 | 0.7377 | 0.7918 | 847 | 1857 | 0.0000 |
| C6 | abcnetv2_det_F1 | 0.7524 | 0.7242 | 0.7807 | 847 | 3777 | 0.0000 |
| C6 | abcnetv2_e2e_none_P | 0.4823 | 0.4435 | 0.5239 | 745 | 1920 | 0.0000 |
| C6 | abcnetv2_e2e_none_R | 0.4987 | 0.4619 | 0.5366 | 847 | 1857 | 0.0000 |
| C6 | abcnetv2_e2e_none_F1 | 0.4903 | 0.4539 | 0.5284 | 847 | 3777 | 0.0000 |
| C6 | abcnetv2_e2e_full_P | 0.5453 | 0.5054 | 0.5879 | 745 | 1920 | 0.0000 |
| C6 | abcnetv2_e2e_full_R | 0.5638 | 0.5267 | 0.6010 | 847 | 1857 | 0.0000 |
| C6 | abcnetv2_e2e_full_F1 | 0.5544 | 0.5179 | 0.5919 | 847 | 3777 | 0.0000 |
| C6 | crop_acc_all | 0.6478 | 0.6067 | 0.6881 | 847 | 1857 | 0.0000 |
| C6 | crop_cer_all | 0.3822 | 0.3302 | 0.4360 | 847 | 6360 | 0.0000 |
| C6 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C6 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C6 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C6 | crop_cer_8-12 | 0.8333 | 0.7500 | 1.0000 | 2 | 6 | 0.1348 |
| C6 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C6 | crop_cer_12-16 | 0.9443 | 0.8929 | 1.0115 | 31 | 323 | 0.0000 |
| C6 | crop_acc_16-24 | 0.1568 | 0.1083 | 0.2098 | 148 | 338 | 0.0000 |
| C6 | crop_cer_16-24 | 0.7916 | 0.7306 | 0.8498 | 148 | 1401 | 0.0000 |
| C6 | crop_acc_24-32 | 0.5267 | 0.4537 | 0.5987 | 176 | 300 | 0.0000 |
| C6 | crop_cer_24-32 | 0.4812 | 0.3933 | 0.5808 | 176 | 1064 | 0.0000 |
| C6 | crop_acc_32-48 | 0.8311 | 0.7889 | 0.8713 | 315 | 604 | 0.0000 |
| C6 | crop_cer_32-48 | 0.1621 | 0.1174 | 0.2114 | 315 | 1777 | 0.0000 |
| C6 | crop_acc_48+ | 0.8836 | 0.8486 | 0.9154 | 396 | 550 | 0.0000 |
| C6 | crop_cer_48+ | 0.1185 | 0.0664 | 0.1961 | 396 | 1789 | 0.0000 |
| C7 | testr_det_P | 0.7732 | 0.7325 | 0.8101 | 733 | 1839 | 0.0000 |
| C7 | testr_det_R | 0.7658 | 0.7345 | 0.7960 | 847 | 1857 | 0.0000 |
| C7 | testr_det_F1 | 0.7695 | 0.7407 | 0.7969 | 847 | 3696 | 0.0000 |
| C7 | testr_e2e_none_P | 0.5198 | 0.4807 | 0.5606 | 733 | 1839 | 0.0000 |
| C7 | testr_e2e_none_R | 0.5148 | 0.4788 | 0.5522 | 847 | 1857 | 0.0000 |
| C7 | testr_e2e_none_F1 | 0.5173 | 0.4821 | 0.5542 | 847 | 3696 | 0.0000 |
| C7 | testr_e2e_full_P | 0.5780 | 0.5374 | 0.6192 | 733 | 1839 | 0.0000 |
| C7 | testr_e2e_full_R | 0.5724 | 0.5356 | 0.6107 | 847 | 1857 | 0.0000 |
| C7 | testr_e2e_full_F1 | 0.5752 | 0.5396 | 0.6118 | 847 | 3696 | 0.0000 |
| C7 | abcnetv2_det_P | 0.7544 | 0.7180 | 0.7903 | 737 | 1885 | 0.0000 |
| C7 | abcnetv2_det_R | 0.7658 | 0.7368 | 0.7936 | 847 | 1857 | 0.0000 |
| C7 | abcnetv2_det_F1 | 0.7600 | 0.7318 | 0.7877 | 847 | 3742 | 0.0000 |
| C7 | abcnetv2_e2e_none_P | 0.4918 | 0.4539 | 0.5325 | 737 | 1885 | 0.0000 |
| C7 | abcnetv2_e2e_none_R | 0.4992 | 0.4639 | 0.5364 | 847 | 1857 | 0.0000 |
| C7 | abcnetv2_e2e_none_F1 | 0.4955 | 0.4599 | 0.5329 | 847 | 3742 | 0.0000 |
| C7 | abcnetv2_e2e_full_P | 0.5528 | 0.5132 | 0.5946 | 737 | 1885 | 0.0000 |
| C7 | abcnetv2_e2e_full_R | 0.5611 | 0.5239 | 0.5983 | 847 | 1857 | 0.0000 |
| C7 | abcnetv2_e2e_full_F1 | 0.5569 | 0.5205 | 0.5944 | 847 | 3742 | 0.0000 |
| C7 | crop_acc_all | 0.6511 | 0.6117 | 0.6905 | 847 | 1857 | 0.0000 |
| C7 | crop_cer_all | 0.3858 | 0.3354 | 0.4369 | 847 | 6360 | 0.0000 |
| C7 | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C7 | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C7 | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C7 | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C7 | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C7 | crop_cer_12-16 | 0.9164 | 0.8772 | 0.9712 | 31 | 323 | 0.0000 |
| C7 | crop_acc_16-24 | 0.1627 | 0.1138 | 0.2158 | 148 | 338 | 0.0000 |
| C7 | crop_cer_16-24 | 0.8351 | 0.7493 | 0.9375 | 148 | 1401 | 0.0000 |
| C7 | crop_acc_24-32 | 0.5200 | 0.4467 | 0.5920 | 176 | 300 | 0.0000 |
| C7 | crop_cer_24-32 | 0.4690 | 0.3851 | 0.5629 | 176 | 1064 | 0.0000 |
| C7 | crop_acc_32-48 | 0.8377 | 0.7973 | 0.8759 | 315 | 604 | 0.0000 |
| C7 | crop_cer_32-48 | 0.1671 | 0.1185 | 0.2207 | 315 | 1777 | 0.0000 |
| C7 | crop_acc_48+ | 0.8873 | 0.8525 | 0.9189 | 396 | 550 | 0.0000 |
| C7 | crop_cer_48+ | 0.1040 | 0.0657 | 0.1493 | 396 | 1789 | 0.0000 |
| C4u | testr_det_P | 0.7686 | 0.7286 | 0.8050 | 729 | 1837 | 0.0000 |
| C4u | testr_det_R | 0.7604 | 0.7296 | 0.7901 | 847 | 1857 | 0.0000 |
| C4u | testr_det_F1 | 0.7645 | 0.7357 | 0.7915 | 847 | 3694 | 0.0000 |
| C4u | testr_e2e_none_P | 0.5084 | 0.4697 | 0.5493 | 729 | 1837 | 0.0000 |
| C4u | testr_e2e_none_R | 0.5030 | 0.4665 | 0.5405 | 847 | 1857 | 0.0000 |
| C4u | testr_e2e_none_F1 | 0.5057 | 0.4707 | 0.5429 | 847 | 3694 | 0.0000 |
| C4u | testr_e2e_full_P | 0.5667 | 0.5260 | 0.6083 | 729 | 1837 | 0.0000 |
| C4u | testr_e2e_full_R | 0.5606 | 0.5225 | 0.5990 | 847 | 1857 | 0.0000 |
| C4u | testr_e2e_full_F1 | 0.5636 | 0.5274 | 0.6010 | 847 | 3694 | 0.0000 |
| C4u | abcnetv2_det_P | 0.7501 | 0.7138 | 0.7860 | 735 | 1897 | 0.0000 |
| C4u | abcnetv2_det_R | 0.7663 | 0.7385 | 0.7934 | 847 | 1857 | 0.0000 |
| C4u | abcnetv2_det_F1 | 0.7581 | 0.7308 | 0.7855 | 847 | 3754 | 0.0000 |
| C4u | abcnetv2_e2e_none_P | 0.4808 | 0.4425 | 0.5216 | 735 | 1897 | 0.0000 |
| C4u | abcnetv2_e2e_none_R | 0.4911 | 0.4555 | 0.5288 | 847 | 1857 | 0.0000 |
| C4u | abcnetv2_e2e_none_F1 | 0.4859 | 0.4504 | 0.5237 | 847 | 3754 | 0.0000 |
| C4u | abcnetv2_e2e_full_P | 0.5372 | 0.4978 | 0.5787 | 735 | 1897 | 0.0000 |
| C4u | abcnetv2_e2e_full_R | 0.5487 | 0.5109 | 0.5871 | 847 | 1857 | 0.0000 |
| C4u | abcnetv2_e2e_full_F1 | 0.5429 | 0.5062 | 0.5812 | 847 | 3754 | 0.0000 |
| C4u | crop_acc_all | 0.6370 | 0.5965 | 0.6777 | 847 | 1857 | 0.0000 |
| C4u | crop_cer_all | 0.3961 | 0.3459 | 0.4473 | 847 | 6360 | 0.0000 |
| C4u | crop_acc_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4u | crop_cer_<8 | undefined | undefined | undefined | 0 | 0 | 1.0000 |
| C4u | crop_acc_8-12 | 0.0000 | 0.0000 | 0.0000 | 2 | 2 | 0.1348 |
| C4u | crop_cer_8-12 | 1.0000 | 1.0000 | 1.0000 | 2 | 6 | 0.1348 |
| C4u | crop_acc_12-16 | 0.0635 | 0.0111 | 0.1667 | 31 | 63 | 0.0000 |
| C4u | crop_cer_12-16 | 0.9598 | 0.9045 | 1.0114 | 31 | 323 | 0.0000 |
| C4u | crop_acc_16-24 | 0.1420 | 0.0964 | 0.1930 | 148 | 338 | 0.0000 |
| C4u | crop_cer_16-24 | 0.8430 | 0.7755 | 0.9193 | 148 | 1401 | 0.0000 |
| C4u | crop_acc_24-32 | 0.4767 | 0.4006 | 0.5534 | 176 | 300 | 0.0000 |
| C4u | crop_cer_24-32 | 0.5038 | 0.4241 | 0.5928 | 176 | 1064 | 0.0000 |
| C4u | crop_acc_32-48 | 0.8311 | 0.7890 | 0.8711 | 315 | 604 | 0.0000 |
| C4u | crop_cer_32-48 | 0.1756 | 0.1256 | 0.2303 | 315 | 1777 | 0.0000 |
| C4u | crop_acc_48+ | 0.8836 | 0.8487 | 0.9154 | 396 | 550 | 0.0000 |
| C4u | crop_cer_48+ | 0.0973 | 0.0657 | 0.1317 | 396 | 1789 | 0.0000 |

# Shuffled strings (C5) against C4

398 shuffled images, 1370 boxes given another string; 0 more boxes skipped (given string empty after normalization).

| outcome | cell | rate | ci_low | ci_high |
|---|---|---|---|---|
| reads the shuffled-in string | C5 | 0.0036 | 0.0007 | 0.0078 |
| reads the shuffled-in string | C4 | 0.0000 | 0.0000 | 0.0000 |
| reads the shuffled-in string | C5-C4 | 0.0036 | 0.0007 | 0.0078 |
| reads the true string | C5 | 0.5693 | 0.5178 | 0.6216 |
| reads the true string | C4 | 0.6474 | 0.5970 | 0.6971 |
| reads the true string | C5-C4 | -0.0781 | -0.0951 | -0.0617 |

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
