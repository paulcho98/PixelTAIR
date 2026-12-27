# Diagnostic A: objective-glyph sensitivity

Run: full, certified.

Primary population: 2160 groups on 1923 clean references, each with the character change and all five harmless controls. Apart from it: 320 groups that lack a control. Candidate references read: 2538, of which 2311 were read exactly by the frozen PARSeq; the others were dropped before any variant was seen.

## Rules, fixed before the measurement

- The probability is P(changing > harmless) + 0.5 x P(changing = harmless): ties count one half. Below one half the harmless change of equal pixel L2 norm costs more.
- Per harmless type: under-penalized (or not) needs the probability and the difference of the means clear of neutral on the same side, both with their 95 % interval.
- Per family: all three types must agree, else it is mixed. Per objective: both families must agree, else it depends on the harmless comparator. Nothing is pooled over types or families.
- No decision with fewer than 30 distinct references in a cell or with an empty bootstrap replicate, and none from a run with fewer than 2000 complete groups or 250 per string class and cap height, or with a missing check or reader.
- Precision: every objective runs in strict float32, outside autocast, without TF32 in matrix products or cuDNN convolutions. For the recognizer that is what training does. For HaarDISTS (totals, components, word crops, gradients, direct comparisons) it is a ruling for this diagnostic: training allows TF32 there, whose rounding noise reaches two thirds of the smallest word-crop sensitivity. The effect of the trainer's setting is stated under its two tables. Flags seen in effect: HaarDISTS totals and components: matmul_allow_tf32=False, cudnn_allow_tf32=False; recognizer objectives: matmul_allow_tf32=False, cudnn_allow_tf32=False; HaarDISTS direct comparison: matmul_allow_tf32=False, cudnn_allow_tf32=False; HaarDISTS under the trainer's setting (descriptive): matmul_allow_tf32=True, cudnn_allow_tf32=True; recognizer gradients: matmul_allow_tf32=False, cudnn_allow_tf32=False; HaarDISTS gradient: matmul_allow_tf32=False, cudnn_allow_tf32=False.
- Intervals: the bootstrap draws clean references within each string class and cap height; 2000 replicates for the decisions, the objective tables and splits, the context table and the matched twins (which draw units within each cap height); 500 for the HaarDISTS components, the available cases and the groups that lack a control. A reference with two changed characters stays together. Twins and reused backgrounds are treated as independent, so intervals can be somewhat too narrow.

## Decisions

- **HaarDISTS as trained, full canvas: depends on the harmless comparator**
  - strictly matched: mixed within the family
    - dashed stroke weight: under-penalized; probability 0.196 [0.181, 0.213], difference of means -0.000563 [-0.000606, -0.000523], ratio of means 0.648 [0.631, 0.665], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 0.949 [0.939, 0.958], difference of means 0.000615 [0.000581, 0.000648], ratio of means 2.46 [2.38, 2.54], 2160 groups on 1923 references
    - spot shading: under-penalized; probability 0.177 [0.16, 0.193], difference of means -0.0014 [-0.00151, -0.00131], ratio of means 0.425 [0.409, 0.443], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): under-penalized; probability 0.0791 [0.0515, 0.111], difference of means -0.00324 [-0.00361, -0.0029], ratio of means 0.262 [0.24, 0.287], 354 groups on 329 references
  - L2-matched, natural: mixed within the family
    - even stroke weight: not under-penalized; probability 0.694 [0.675, 0.714], difference of means 0.000203 [0.000178, 0.000231], ratio of means 1.24 [1.21, 1.28], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 0.949 [0.939, 0.958], difference of means 0.000615 [0.000581, 0.000648], ratio of means 2.46 [2.38, 2.54], 2160 groups on 1923 references
    - broad shading: under-penalized; probability 0.0125 [0.00831, 0.0173], difference of means -0.00527 [-0.0055, -0.00503], ratio of means 0.164 [0.16, 0.169], 2160 groups on 1923 references
- **HaarDISTS with structure on the high bands, full canvas: depends on the harmless comparator**
  - strictly matched: mixed within the family
    - dashed stroke weight: under-penalized; probability 0.3 [0.282, 0.32], difference of means -0.00091 [-0.00102, -0.000801], ratio of means 0.722 [0.695, 0.749], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 0.871 [0.857, 0.885], difference of means 0.00127 [0.00119, 0.00136], ratio of means 2.17 [2.08, 2.26], 2160 groups on 1923 references; at the numerical floor: harmless
    - spot shading: under-penalized; probability 0.16 [0.144, 0.176], difference of means -0.00366 [-0.00391, -0.00344], ratio of means 0.392 [0.375, 0.411], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): under-penalized; probability 0.0593 [0.0377, 0.0842], difference of means -0.0075 [-0.0083, -0.00678], ratio of means 0.246 [0.221, 0.274], 354 groups on 329 references
  - L2-matched, natural: mixed within the family
    - even stroke weight: not under-penalized; probability 0.715 [0.696, 0.735], difference of means 0.000763 [0.000685, 0.000849], ratio of means 1.48 [1.43, 1.53], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 0.871 [0.857, 0.885], difference of means 0.00127 [0.00119, 0.00136], ratio of means 2.17 [2.08, 2.26], 2160 groups on 1923 references; at the numerical floor: harmless
    - broad shading: under-penalized; probability 0.0157 [0.0107, 0.0214], difference of means -0.0133 [-0.0138, -0.0128], ratio of means 0.151 [0.145, 0.156], 2160 groups on 1923 references
- **PARSeq cross-entropy, teacher-forced: not under-penalized**
  - strictly matched: not under-penalized
    - dashed stroke weight: not under-penalized; probability 1 [1, 1], difference of means 1.1 [1.08, 1.12], ratio of means 760 [556, 1.14e+03], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 1 [1, 1], difference of means 1.1 [1.08, 1.12], ratio of means 676 [486, 1.02e+03], 2160 groups on 1923 references
    - spot shading: not under-penalized; probability 0.999 [0.997, 1], difference of means 1.09 [1.07, 1.12], ratio of means 118 [95.8, 148], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): not under-penalized; probability 0.997 [0.991, 1], difference of means 1.07 [1.01, 1.13], ratio of means 3.09e+03 [1.14e+03, 3.83e+04], 354 groups on 329 references
  - L2-matched, natural: not under-penalized
    - even stroke weight: not under-penalized; probability 1 [1, 1], difference of means 1.1 [1.08, 1.12], ratio of means 2.23e+03 [1.5e+03, 4.5e+03], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 1 [1, 1], difference of means 1.1 [1.08, 1.12], ratio of means 676 [486, 1.02e+03], 2160 groups on 1923 references
    - broad shading: not under-penalized; probability 1 [1, 1], difference of means 1.1 [1.08, 1.12], ratio of means 1.35e+03 [870, 2.75e+03], 2160 groups on 1923 references
- **PARSeq cross-entropy, context-free: not under-penalized**
  - strictly matched: not under-penalized
    - dashed stroke weight: not under-penalized; probability 1 [1, 1], difference of means 1.06 [1.04, 1.08], ratio of means 479 [345, 728], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 1 [0.999, 1], difference of means 1.06 [1.04, 1.08], ratio of means 550 [408, 840], 2160 groups on 1923 references
    - spot shading: not under-penalized; probability 0.997 [0.994, 0.999], difference of means 1.05 [1.03, 1.07], ratio of means 56.9 [44.8, 73.5], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): not under-penalized; probability 1 [1, 1], difference of means 1.04 [0.98, 1.09], ratio of means 1.31e+03 [618, 8.77e+03], 354 groups on 329 references
  - L2-matched, natural: not under-penalized
    - even stroke weight: not under-penalized; probability 1 [1, 1], difference of means 1.06 [1.04, 1.09], ratio of means 1.17e+03 [746, 2.45e+03], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 1 [0.999, 1], difference of means 1.06 [1.04, 1.08], ratio of means 550 [408, 840], 2160 groups on 1923 references
    - broad shading: not under-penalized; probability 1 [1, 1], difference of means 1.06 [1.04, 1.08], ratio of means 870 [619, 1.5e+03], 2160 groups on 1923 references
- **PARSeq feature matching: not under-penalized**
  - strictly matched: not under-penalized
    - dashed stroke weight: not under-penalized; probability 0.999 [0.998, 1], difference of means 0.0441 [0.0436, 0.0447], ratio of means 2.72 [2.69, 2.76], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 1 [0.999, 1], difference of means 0.0521 [0.0514, 0.0527], ratio of means 3.96 [3.89, 4.02], 2160 groups on 1923 references
    - spot shading: not under-penalized; probability 0.968 [0.96, 0.975], difference of means 0.0345 [0.0337, 0.0352], ratio of means 1.98 [1.94, 2.01], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): not under-penalized; probability 1 [1, 1], difference of means 0.0515 [0.05, 0.053], ratio of means 3.97 [3.84, 4.1], 354 groups on 329 references
  - L2-matched, natural: not under-penalized
    - even stroke weight: not under-penalized; probability 1 [0.999, 1], difference of means 0.0508 [0.0503, 0.0514], ratio of means 3.69 [3.65, 3.72], 2160 groups on 1923 references
    - ink intensity: not under-penalized; probability 1 [0.999, 1], difference of means 0.0521 [0.0514, 0.0527], ratio of means 3.96 [3.89, 4.02], 2160 groups on 1923 references
    - broad shading: not under-penalized; probability 0.999 [0.998, 1], difference of means 0.0452 [0.0446, 0.0458], ratio of means 2.84 [2.8, 2.88], 2160 groups on 1923 references
- **secondary: HaarDISTS as trained, word crop: depends on the harmless comparator**
  - strictly matched: mixed within the family
    - dashed stroke weight: under-penalized; probability 0.316 [0.297, 0.336], difference of means -0.00852 [-0.00993, -0.00709], ratio of means 0.76 [0.725, 0.797], 2160 groups on 1923 references
    - ink intensity: undecided; probability 0.506 [0.485, 0.526], difference of means -0.000558 [-0.00188, 0.000863], ratio of means 0.98 [0.933, 1.03], 2160 groups on 1923 references
    - spot shading: under-penalized; probability 0.187 [0.17, 0.203], difference of means -0.027 [-0.029, -0.0251], ratio of means 0.5 [0.476, 0.525], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): under-penalized; probability 0.0847 [0.0566, 0.114], difference of means -0.0532 [-0.059, -0.0474], ratio of means 0.351 [0.312, 0.395], 354 groups on 329 references
  - L2-matched, natural: mixed within the family
    - even stroke weight: not under-penalized; probability 0.626 [0.606, 0.646], difference of means 0.00452 [0.00333, 0.00571], ratio of means 1.2 [1.14, 1.26], 2160 groups on 1923 references
    - ink intensity: undecided; probability 0.506 [0.485, 0.526], difference of means -0.000558 [-0.00188, 0.000863], ratio of means 0.98 [0.933, 1.03], 2160 groups on 1923 references
    - broad shading: under-penalized; probability 0.0407 [0.0325, 0.0497], difference of means -0.0644 [-0.0665, -0.0622], ratio of means 0.296 [0.282, 0.311], 2160 groups on 1923 references
- **secondary: HaarDISTS with structure on the high bands, word crop: depends on the harmless comparator**
  - strictly matched: mixed within the family
    - dashed stroke weight: under-penalized; probability 0.33 [0.31, 0.35], difference of means -0.0122 [-0.0141, -0.0103], ratio of means 0.78 [0.749, 0.811], 2160 groups on 1923 references
    - ink intensity: undecided; probability 0.527 [0.506, 0.548], difference of means 0.00105 [-0.000725, 0.00294], ratio of means 1.02 [0.983, 1.07], 2160 groups on 1923 references
    - spot shading: under-penalized; probability 0.188 [0.173, 0.205], difference of means -0.0391 [-0.0416, -0.0366], ratio of means 0.524 [0.503, 0.546], 2160 groups on 1923 references
    - spot shading, without spots in the ink colour (shown for comparison only): under-penalized; probability 0.0876 [0.0598, 0.117], difference of means -0.0752 [-0.0826, -0.0676], ratio of means 0.375 [0.338, 0.414], 354 groups on 329 references
  - L2-matched, natural: mixed within the family
    - even stroke weight: not under-penalized; probability 0.646 [0.627, 0.666], difference of means 0.00805 [0.00643, 0.00967], ratio of means 1.23 [1.18, 1.28], 2160 groups on 1923 references
    - ink intensity: undecided; probability 0.527 [0.506, 0.548], difference of means 0.00105 [-0.000725, 0.00294], ratio of means 1.02 [0.983, 1.07], 2160 groups on 1923 references
    - broad shading: under-penalized; probability 0.037 [0.0289, 0.0459], difference of means -0.0934 [-0.0962, -0.0906], ratio of means 0.316 [0.303, 0.329], 2160 groups on 1923 references

## Estimates per harmless type, primary population

The broad shading is the one control that leaves the character's cell: it spreads over the background inside the box of the word polygon, never beyond it, because inside the cell the same L2 norm would need a peak near the ink contrast.

Numerical floor: the largest absolute deviation of that sensitivity between this measurement and the loss code run on one image at a time, or for HaarDISTS the distance of the reference to itself if larger. A side whose median is below 10 times the floor is marked; the mark is descriptive and changes no decision. The tables hold SIGNED medians, and the mark looks at their magnitude; the log of measure.py prints the median of the absolute sensitivities, which is larger where signs are mixed.

### HaarDISTS as trained, full canvas

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 0.00104 [0.000991, 0.00108] | 0.0016 [0.00153, 0.00167] | 0.000715 [0.000667, 0.000754] | 0.00105 [0.000955, 0.00114] | 8.01e-07 | no | 0.00311 / 0.0048 | 0.196 [0.181, 0.213] | -0.000563 [-0.000606, -0.000523] | 0.648 [0.631, 0.665] | -0.347 [-0.374, -0.325] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | ink intensity | 0.00104 [0.000991, 0.00108] | 0.000422 [0.000402, 0.000441] | 0.000715 [0.000667, 0.000754] | 0.000282 [0.000258, 0.000308] | 8.01e-07 | no | 0.00311 / 0.00127 | 0.949 [0.939, 0.958] | 0.000615 [0.000581, 0.000648] | 2.46 [2.38, 2.54] | 0.864 [0.832, 0.889] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading | 0.00104 [0.000991, 0.00108] | 0.00244 [0.00232, 0.00257] | 0.000715 [0.000667, 0.000754] | 0.00135 [0.00121, 0.00156] | 8.01e-07 | no | 0.00311 / 0.00731 | 0.177 [0.16, 0.193] | -0.0014 [-0.00151, -0.00131] | 0.425 [0.409, 0.443] | -0.638 [-0.67, -0.603] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 0.00115 [0.00103, 0.00128] | 0.00439 [0.00397, 0.00482] | 0.000898 [0.000758, 0.00102] | 0.00421 [0.00354, 0.00465] | 8.01e-07 | no | 0.00345 / 0.0132 | 0.0791 [0.0515, 0.111] | -0.00324 [-0.00361, -0.0029] | 0.262 [0.24, 0.287] | -1.2 [-1.32, -1.04] | 354 | 329 | 0 | 0 / 0 |
| L2-matched, natural | even stroke weight | 0.00104 [0.000991, 0.00108] | 0.000834 [0.000798, 0.00087] | 0.000715 [0.000667, 0.000754] | 0.000604 [0.000552, 0.000677] | 8.01e-07 | no | 0.00311 / 0.0025 | 0.694 [0.675, 0.714] | 0.000203 [0.000178, 0.000231] | 1.24 [1.21, 1.28] | 0.179 [0.152, 0.197] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | ink intensity | 0.00104 [0.000991, 0.00108] | 0.000422 [0.000402, 0.000441] | 0.000715 [0.000667, 0.000754] | 0.000282 [0.000258, 0.000308] | 8.01e-07 | no | 0.00311 / 0.00127 | 0.949 [0.939, 0.958] | 0.000615 [0.000581, 0.000648] | 2.46 [2.38, 2.54] | 0.864 [0.832, 0.889] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | broad shading | 0.00104 [0.000991, 0.00108] | 0.0063 [0.00603, 0.00657] | 0.000715 [0.000667, 0.000754] | 0.00454 [0.00398, 0.00511] | 8.01e-07 | no | 0.00311 / 0.0189 | 0.0125 [0.00831, 0.0173] | -0.00527 [-0.0055, -0.00503] | 0.164 [0.16, 0.169] | -1.66 [-1.69, -1.63] | 2160 | 1923 | 0 | 0 / 0 |

- Descriptive, trainer's TF32 forward against strict forward, both one image at a time (effect of the TF32 flags alone): median 8.3e-07, largest 5.24e-05, over 231 variants of the groups checked directly.
- Descriptive, trainer's TF32 forward, one image at a time, against the reported strict value measured in a batch: median 8.23e-07, largest 5.24e-05, over 231 variants of the groups checked directly.

These two enter no estimate, decision or certification.

### HaarDISTS with structure on the high bands, full canvas

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 0.00236 [0.00225, 0.00247] | 0.00327 [0.00313, 0.00341] | 0.00148 [0.00139, 0.0016] | 0.00209 [0.00196, 0.00223] | 0.000103 | no | 0.00708 / 0.00982 | 0.3 [0.282, 0.32] | -0.00091 [-0.00102, -0.000801] | 0.722 [0.695, 0.749] | -0.295 [-0.319, -0.26] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | ink intensity | 0.00236 [0.00225, 0.00247] | 0.00109 [0.00104, 0.00114] | 0.00148 [0.00139, 0.0016] | 0.000702 [0.000657, 0.000739] | 0.000103 | harmless | 0.00708 / 0.00326 | 0.871 [0.857, 0.885] | 0.00127 [0.00119, 0.00136] | 2.17 [2.08, 2.26] | 0.711 [0.68, 0.745] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading | 0.00236 [0.00225, 0.00247] | 0.00602 [0.00575, 0.00632] | 0.00148 [0.00139, 0.0016] | 0.00366 [0.00337, 0.00398] | 0.000103 | no | 0.00708 / 0.0181 | 0.16 [0.144, 0.176] | -0.00366 [-0.00391, -0.00344] | 0.392 [0.375, 0.411] | -0.775 [-0.821, -0.733] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 0.00245 [0.00215, 0.00278] | 0.00995 [0.00906, 0.0109] | 0.0016 [0.00131, 0.00188] | 0.00922 [0.00807, 0.0105] | 0.000103 | no | 0.00735 / 0.0299 | 0.0593 [0.0377, 0.0842] | -0.0075 [-0.0083, -0.00678] | 0.246 [0.221, 0.274] | -1.32 [-1.47, -1.21] | 354 | 329 | 0 | 0 / 0 |
| L2-matched, natural | even stroke weight | 0.00236 [0.00225, 0.00247] | 0.0016 [0.00153, 0.00166] | 0.00148 [0.00139, 0.0016] | 0.00117 [0.00111, 0.00122] | 0.000103 | no | 0.00708 / 0.00479 | 0.715 [0.696, 0.735] | 0.000763 [0.000685, 0.000849] | 1.48 [1.43, 1.53] | 0.247 [0.222, 0.275] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | ink intensity | 0.00236 [0.00225, 0.00247] | 0.00109 [0.00104, 0.00114] | 0.00148 [0.00139, 0.0016] | 0.000702 [0.000657, 0.000739] | 0.000103 | harmless | 0.00708 / 0.00326 | 0.871 [0.857, 0.885] | 0.00127 [0.00119, 0.00136] | 2.17 [2.08, 2.26] | 0.711 [0.68, 0.745] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | broad shading | 0.00236 [0.00225, 0.00247] | 0.0157 [0.0151, 0.0163] | 0.00148 [0.00139, 0.0016] | 0.0123 [0.0114, 0.0136] | 0.000103 | no | 0.00708 / 0.047 | 0.0157 [0.0107, 0.0214] | -0.0133 [-0.0138, -0.0128] | 0.151 [0.145, 0.156] | -1.81 [-1.85, -1.78] | 2160 | 1923 | 0 | 0 / 0 |

### PARSeq cross-entropy, teacher-forced

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 1.1 [1.08, 1.12] | 0.00145 [0.000963, 0.00199] | 1.1 [1.07, 1.13] | 4.63e-05 [3.96e-05, 5.61e-05] | 8.34e-07 | no | 0.0552 / 7.26e-05 | 1 [1, 1] | 1.1 [1.08, 1.12] | 760 [556, 1.14e+03] | 8.42 [8.27, 8.55] | 2160 | 1923 | 793 | 0 / 0 |
| strictly matched | ink intensity | 1.1 [1.08, 1.12] | 0.00163 [0.00109, 0.00227] | 1.1 [1.07, 1.13] | 7.59e-05 [6.83e-05, 8.59e-05] | 8.34e-07 | no | 0.0552 / 8.16e-05 | 1 [1, 1] | 1.1 [1.08, 1.12] | 676 [486, 1.02e+03] | 8.67 [8.58, 8.76] | 2160 | 1923 | 509 | 0 / 0 |
| strictly matched | spot shading | 1.1 [1.08, 1.12] | 0.00937 [0.00747, 0.0115] | 1.1 [1.07, 1.13] | 0.000423 [0.000377, 0.000481] | 8.34e-07 | no | 0.0552 / 0.000469 | 0.999 [0.997, 1] | 1.09 [1.07, 1.12] | 118 [95.8, 148] | 7.32 [7.2, 7.45] | 2160 | 1923 | 325 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 1.07 [1.01, 1.14] | 0.000347 [-0.00019, 0.000939] | 1.05 [0.963, 1.13] | 4.65e-05 [3.09e-05, 6.56e-05] | 8.34e-07 | no | 0.0537 / 1.74e-05 | 0.997 [0.991, 1] | 1.07 [1.01, 1.13] | 3.09e+03 [1.14e+03, 3.83e+04] | 8.85 [8.56, 9.13] | 354 | 329 | 114 | 0 / 186 |
| L2-matched, natural | even stroke weight | 1.1 [1.08, 1.12] | 0.000496 [0.000245, 0.000739] | 1.1 [1.07, 1.13] | 4.01e-05 [3.35e-05, 4.63e-05] | 8.34e-07 | no | 0.0552 / 2.48e-05 | 1 [1, 1] | 1.1 [1.08, 1.12] | 2.23e+03 [1.5e+03, 4.5e+03] | 8.82 [8.7, 8.95] | 2160 | 1923 | 765 | 0 / 0 |
| L2-matched, natural | ink intensity | 1.1 [1.08, 1.12] | 0.00163 [0.00109, 0.00227] | 1.1 [1.07, 1.13] | 7.59e-05 [6.83e-05, 8.59e-05] | 8.34e-07 | no | 0.0552 / 8.16e-05 | 1 [1, 1] | 1.1 [1.08, 1.12] | 676 [486, 1.02e+03] | 8.67 [8.58, 8.76] | 2160 | 1923 | 509 | 0 / 0 |
| L2-matched, natural | broad shading | 1.1 [1.08, 1.12] | 0.000819 [0.0004, 0.00126] | 1.1 [1.07, 1.13] | 0.000129 [0.000115, 0.000143] | 8.34e-07 | no | 0.0552 / 4.1e-05 | 1 [1, 1] | 1.1 [1.08, 1.12] | 1.35e+03 [870, 2.75e+03] | 8.3 [8.21, 8.39] | 2160 | 1923 | 462 | 0 / 0 |

### PARSeq cross-entropy, context-free

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 1.07 [1.05, 1.09] | 0.00223 [0.00147, 0.0031] | 1.05 [1.03, 1.08] | 0.000114 [9.36e-05, 0.000136] | 9.83e-07 | no | 0.0533 / 0.000111 | 1 [1, 1] | 1.06 [1.04, 1.08] | 479 [345, 728] | 7.54 [7.42, 7.66] | 2160 | 1923 | 812 | 0 / 0 |
| strictly matched | ink intensity | 1.07 [1.05, 1.09] | 0.00194 [0.00127, 0.0026] | 1.05 [1.03, 1.08] | 0.000215 [0.000187, 0.00025] | 9.83e-07 | no | 0.0533 / 9.68e-05 | 1 [0.999, 1] | 1.06 [1.04, 1.08] | 550 [408, 840] | 7.73 [7.65, 7.82] | 2160 | 1923 | 519 | 0 / 0 |
| strictly matched | spot shading | 1.07 [1.05, 1.09] | 0.0187 [0.0146, 0.0238] | 1.05 [1.03, 1.08] | 0.00122 [0.00109, 0.00134] | 9.83e-07 | no | 0.0533 / 0.000936 | 0.997 [0.994, 0.999] | 1.05 [1.03, 1.07] | 56.9 [44.8, 73.5] | 6.35 [6.24, 6.45] | 2160 | 1923 | 275 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 1.04 [0.98, 1.1] | 0.000791 [1.65e-05, 0.00168] | 1.03 [0.967, 1.09] | 0.000166 [0.000112, 0.000217] | 9.83e-07 | no | 0.0518 / 3.96e-05 | 1 [1, 1] | 1.04 [0.98, 1.09] | 1.31e+03 [618, 8.77e+03] | 7.74 [7.49, 8.03] | 354 | 329 | 101 | 0 / 47 |
| L2-matched, natural | even stroke weight | 1.07 [1.05, 1.09] | 0.000914 [0.000435, 0.00143] | 1.05 [1.03, 1.08] | 9.49e-05 [8.1e-05, 0.000112] | 9.83e-07 | no | 0.0533 / 4.57e-05 | 1 [1, 1] | 1.06 [1.04, 1.09] | 1.17e+03 [746, 2.45e+03] | 7.95 [7.89, 8.03] | 2160 | 1923 | 776 | 0 / 0 |
| L2-matched, natural | ink intensity | 1.07 [1.05, 1.09] | 0.00194 [0.00127, 0.0026] | 1.05 [1.03, 1.08] | 0.000215 [0.000187, 0.00025] | 9.83e-07 | no | 0.0533 / 9.68e-05 | 1 [0.999, 1] | 1.06 [1.04, 1.08] | 550 [408, 840] | 7.73 [7.65, 7.82] | 2160 | 1923 | 519 | 0 / 0 |
| L2-matched, natural | broad shading | 1.07 [1.05, 1.09] | 0.00122 [0.00071, 0.00172] | 1.05 [1.03, 1.08] | 0.000342 [0.000312, 0.000377] | 9.83e-07 | no | 0.0533 / 6.12e-05 | 1 [1, 1] | 1.06 [1.04, 1.08] | 870 [619, 1.5e+03] | 7.4 [7.33, 7.48] | 2160 | 1923 | 460 | 0 / 0 |

### PARSeq feature matching

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 0.0697 [0.069, 0.0704] | 0.0256 [0.0252, 0.0261] | 0.0683 [0.0676, 0.069] | 0.0233 [0.0228, 0.0239] | 4.84e-08 | no | 0.00697 / 0.00256 | 0.999 [0.998, 1] | 0.0441 [0.0436, 0.0447] | 2.72 [2.69, 2.76] | 1.05 [1.04, 1.07] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | ink intensity | 0.0697 [0.069, 0.0704] | 0.0176 [0.0174, 0.0179] | 0.0683 [0.0676, 0.069] | 0.0168 [0.0165, 0.0172] | 4.84e-08 | no | 0.00697 / 0.00176 | 1 [0.999, 1] | 0.0521 [0.0514, 0.0527] | 3.96 [3.89, 4.02] | 1.4 [1.38, 1.42] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading | 0.0697 [0.069, 0.0704] | 0.0352 [0.0346, 0.0359] | 0.0683 [0.0676, 0.069] | 0.0337 [0.0329, 0.0344] | 4.84e-08 | no | 0.00697 / 0.00352 | 0.968 [0.96, 0.975] | 0.0345 [0.0337, 0.0352] | 1.98 [1.94, 2.01] | 0.706 [0.686, 0.733] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 0.0689 [0.0671, 0.0708] | 0.0174 [0.0166, 0.0182] | 0.0666 [0.0644, 0.0694] | 0.0161 [0.0156, 0.0168] | 4.84e-08 | no | 0.00689 / 0.00174 | 1 [1, 1] | 0.0515 [0.05, 0.053] | 3.97 [3.84, 4.1] | 1.37 [1.34, 1.41] | 354 | 329 | 0 | 0 / 0 |
| L2-matched, natural | even stroke weight | 0.0697 [0.069, 0.0704] | 0.0189 [0.0187, 0.0191] | 0.0683 [0.0676, 0.069] | 0.0184 [0.0181, 0.0186] | 4.84e-08 | no | 0.00697 / 0.00189 | 1 [0.999, 1] | 0.0508 [0.0503, 0.0514] | 3.69 [3.65, 3.72] | 1.32 [1.31, 1.33] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | ink intensity | 0.0697 [0.069, 0.0704] | 0.0176 [0.0174, 0.0179] | 0.0683 [0.0676, 0.069] | 0.0168 [0.0165, 0.0172] | 4.84e-08 | no | 0.00697 / 0.00176 | 1 [0.999, 1] | 0.0521 [0.0514, 0.0527] | 3.96 [3.89, 4.02] | 1.4 [1.38, 1.42] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | broad shading | 0.0697 [0.069, 0.0704] | 0.0246 [0.0241, 0.025] | 0.0683 [0.0676, 0.069] | 0.0229 [0.0225, 0.0232] | 4.84e-08 | no | 0.00697 / 0.00246 | 0.999 [0.998, 1] | 0.0452 [0.0446, 0.0458] | 2.84 [2.8, 2.88] | 1.09 [1.07, 1.1] | 2160 | 1923 | 0 | 0 / 0 |

### secondary: HaarDISTS as trained, word crop

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 0.027 [0.0256, 0.0286] | 0.0355 [0.0338, 0.0372] | 0.0149 [0.0142, 0.016] | 0.0214 [0.0203, 0.0223] | 1.29e-05 | no | 0.0811 / 0.107 | 0.316 [0.297, 0.336] | -0.00852 [-0.00993, -0.00709] | 0.76 [0.725, 0.797] | -0.333 [-0.377, -0.295] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | ink intensity | 0.027 [0.0256, 0.0286] | 0.0276 [0.0262, 0.0291] | 0.0149 [0.0142, 0.016] | 0.0155 [0.0148, 0.0164] | 1.29e-05 | no | 0.0811 / 0.0828 | 0.506 [0.485, 0.526] | -0.000558 [-0.00188, 0.000863] | 0.98 [0.933, 1.03] | 0.0132 [-0.0295, 0.0566] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading | 0.027 [0.0256, 0.0286] | 0.0541 [0.052, 0.0562] | 0.0149 [0.0142, 0.016] | 0.0376 [0.0353, 0.0403] | 1.29e-05 | no | 0.0811 / 0.162 | 0.187 [0.17, 0.203] | -0.027 [-0.029, -0.0251] | 0.5 [0.476, 0.525] | -0.794 [-0.844, -0.734] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 0.0288 [0.0253, 0.0326] | 0.082 [0.076, 0.0883] | 0.0156 [0.0136, 0.0182] | 0.0714 [0.0609, 0.0807] | 1.29e-05 | no | 0.0865 / 0.246 | 0.0847 [0.0566, 0.114] | -0.0532 [-0.059, -0.0474] | 0.351 [0.312, 0.395] | -1.32 [-1.42, -1.18] | 354 | 329 | 0 | 0 / 0 |
| L2-matched, natural | even stroke weight | 0.027 [0.0256, 0.0286] | 0.0225 [0.0212, 0.0239] | 0.0149 [0.0142, 0.016] | 0.0114 [0.0109, 0.0121] | 1.29e-05 | no | 0.0811 / 0.0675 | 0.626 [0.606, 0.646] | 0.00452 [0.00333, 0.00571] | 1.2 [1.14, 1.26] | 0.217 [0.186, 0.248] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | ink intensity | 0.027 [0.0256, 0.0286] | 0.0276 [0.0262, 0.0291] | 0.0149 [0.0142, 0.016] | 0.0155 [0.0148, 0.0164] | 1.29e-05 | no | 0.0811 / 0.0828 | 0.506 [0.485, 0.526] | -0.000558 [-0.00188, 0.000863] | 0.98 [0.933, 1.03] | 0.0132 [-0.0295, 0.0566] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | broad shading | 0.027 [0.0256, 0.0286] | 0.0914 [0.0889, 0.0939] | 0.0149 [0.0142, 0.016] | 0.0809 [0.0776, 0.0845] | 1.29e-05 | no | 0.0811 / 0.274 | 0.0407 [0.0325, 0.0497] | -0.0644 [-0.0665, -0.0622] | 0.296 [0.282, 0.311] | -1.51 [-1.55, -1.46] | 2160 | 1923 | 0 | 0 / 0 |

- Descriptive, trainer's TF32 forward against strict forward, both one image at a time (effect of the TF32 flags alone): median 2.19e-05, largest 0.00352, over 231 variants of the groups checked directly.
- Descriptive, trainer's TF32 forward, one image at a time, against the reported strict value measured in a batch: median 2.2e-05, largest 0.00351, over 231 variants of the groups checked directly.

These two enter no estimate, decision or certification.

### secondary: HaarDISTS with structure on the high bands, word crop

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 0.0431 [0.0411, 0.0452] | 0.0553 [0.0529, 0.0576] | 0.0273 [0.0259, 0.0286] | 0.0371 [0.0356, 0.0393] | 1.67e-05 | no | 0.129 / 0.166 | 0.33 [0.31, 0.35] | -0.0122 [-0.0141, -0.0103] | 0.78 [0.749, 0.811] | -0.299 [-0.33, -0.261] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | ink intensity | 0.0431 [0.0411, 0.0452] | 0.042 [0.0401, 0.044] | 0.0273 [0.0259, 0.0286] | 0.0267 [0.0256, 0.0277] | 1.67e-05 | no | 0.129 / 0.126 | 0.527 [0.506, 0.548] | 0.00105 [-0.000725, 0.00294] | 1.02 [0.983, 1.07] | 0.0516 [0.0122, 0.102] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading | 0.0431 [0.0411, 0.0452] | 0.0822 [0.0795, 0.0851] | 0.0273 [0.0259, 0.0286] | 0.0627 [0.059, 0.0668] | 1.67e-05 | no | 0.129 / 0.247 | 0.188 [0.173, 0.205] | -0.0391 [-0.0416, -0.0366] | 0.524 [0.503, 0.546] | -0.687 [-0.733, -0.641] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 0.045 [0.0402, 0.0501] | 0.12 [0.112, 0.128] | 0.0284 [0.0247, 0.0323] | 0.107 [0.0934, 0.124] | 1.67e-05 | no | 0.135 / 0.361 | 0.0876 [0.0598, 0.117] | -0.0752 [-0.0826, -0.0676] | 0.375 [0.338, 0.414] | -1.17 [-1.28, -1.05] | 354 | 329 | 0 | 0 / 0 |
| L2-matched, natural | even stroke weight | 0.0431 [0.0411, 0.0452] | 0.035 [0.0333, 0.0369] | 0.0273 [0.0259, 0.0286] | 0.0203 [0.0192, 0.0215] | 1.67e-05 | no | 0.129 / 0.105 | 0.646 [0.627, 0.666] | 0.00805 [0.00643, 0.00967] | 1.23 [1.18, 1.28] | 0.223 [0.2, 0.255] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | ink intensity | 0.0431 [0.0411, 0.0452] | 0.042 [0.0401, 0.044] | 0.0273 [0.0259, 0.0286] | 0.0267 [0.0256, 0.0277] | 1.67e-05 | no | 0.129 / 0.126 | 0.527 [0.506, 0.548] | 0.00105 [-0.000725, 0.00294] | 1.02 [0.983, 1.07] | 0.0516 [0.0122, 0.102] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | broad shading | 0.0431 [0.0411, 0.0452] | 0.137 [0.133, 0.14] | 0.0273 [0.0259, 0.0286] | 0.125 [0.121, 0.13] | 1.67e-05 | no | 0.129 / 0.41 | 0.037 [0.0289, 0.0459] | -0.0934 [-0.0962, -0.0906] | 0.316 [0.303, 0.329] | -1.38 [-1.42, -1.34] | 2160 | 1923 | 0 | 0 / 0 |

### calibration: pixel L2

| family | harmless type | mean, changing | mean, harmless | signed median, changing | signed median, harmless | numerical floor | at the numerical floor | mean in training-loss units: changing / harmless | probability | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strictly matched | dashed stroke weight | 5.62 [5.51, 5.73] | 5.62 [5.51, 5.73] | 4.68 [4.56, 4.83] | 4.68 [4.56, 4.83] | – | no | – | 0.443 [0.421, 0.464] | -2.39e-08 [-3.26e-08, -1.52e-08] | 1 [1, 1] | -3.18e-09 [-4.96e-09, -1.57e-09] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | ink intensity | 5.62 [5.51, 5.73] | 5.62 [5.51, 5.73] | 4.68 [4.56, 4.83] | 4.68 [4.56, 4.83] | – | no | – | 0.778 [0.76, 0.795] | 1.12e-06 [1.03e-06, 1.23e-06] | 1 [1, 1] | 9.79e-08 [8.99e-08, 1.08e-07] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading | 5.62 [5.51, 5.73] | 5.62 [5.51, 5.73] | 4.68 [4.56, 4.83] | 4.68 [4.56, 4.83] | – | no | – | 0.433 [0.41, 0.455] | -2e-08 [-2.66e-08, -1.32e-08] | 1 [1, 1] | -3.59e-09 [-5.05e-09, -2.41e-09] | 2160 | 1923 | 0 | 0 / 0 |
| strictly matched | spot shading, without spots in the ink colour | 3.45 [3.25, 3.65] | 3.45 [3.25, 3.65] | 2.92 [2.75, 3.21] | 2.92 [2.75, 3.21] | – | no | – | 0.565 [0.514, 0.62] | 2.2e-08 [9.43e-09, 3.58e-08] | 1 [1, 1] | 3.75e-09 [1.82e-10, 6.18e-09] | 354 | 329 | 0 | 0 / 0 |
| L2-matched, natural | even stroke weight | 5.62 [5.51, 5.73] | 5.62 [5.51, 5.73] | 4.68 [4.56, 4.83] | 4.68 [4.56, 4.83] | – | no | – | 0.717 [0.697, 0.736] | 6.83e-07 [6.16e-07, 7.54e-07] | 1 [1, 1] | 2.32e-08 [2.09e-08, 2.73e-08] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | ink intensity | 5.62 [5.51, 5.73] | 5.62 [5.51, 5.73] | 4.68 [4.56, 4.83] | 4.68 [4.56, 4.83] | – | no | – | 0.778 [0.76, 0.795] | 1.12e-06 [1.03e-06, 1.23e-06] | 1 [1, 1] | 9.79e-08 [8.99e-08, 1.08e-07] | 2160 | 1923 | 0 | 0 / 0 |
| L2-matched, natural | broad shading | 5.62 [5.51, 5.73] | 5.62 [5.51, 5.73] | 4.68 [4.56, 4.83] | 4.68 [4.56, 4.83] | – | no | – | 0.991 [0.986, 0.994] | 3.59e-05 [3.45e-05, 3.72e-05] | 1 [1, 1] | 5.39e-06 [5.11e-06, 5.6e-06] | 2160 | 1923 | 0 | 0 / 0 |

## Splits (probability per harmless type; all estimands: `sensitivity.csv`)

### HaarDISTS as trained, full canvas

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 0.219 [0.196, 0.244] | 0.956 [0.945, 0.968] | 0.195 [0.171, 0.219] | 0.0939 [0.0535, 0.137] | 0.711 [0.684, 0.737] | 0.956 [0.945, 0.968] | 0.0139 [0.00742, 0.0217] | mixed within the family | mixed within the family | depends on the harmless comparator |
| string class | alphanumeric string | 958 | 0.173 [0.151, 0.195] | 0.941 [0.927, 0.954] | 0.158 [0.136, 0.182] | 0.0636 [0.0261, 0.105] | 0.678 [0.65, 0.707] | 0.941 [0.927, 0.954] | 0.0111 [0.00555, 0.0179] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 16 | 481 | 0.333 [0.293, 0.374] | 0.904 [0.878, 0.928] | 0.119 [0.0901, 0.145] | 0.0551 [0.019, 0.0976] | 0.691 [0.651, 0.73] | 0.904 [0.878, 0.928] | 0.0204 [0.00933, 0.0335] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 24 | 495 | 0.198 [0.165, 0.233] | 0.965 [0.948, 0.98] | 0.169 [0.136, 0.2] | 0.0568 [0.0116, 0.108] | 0.663 [0.622, 0.701] | 0.965 [0.948, 0.98] | 0.00926 [0.00187, 0.0183] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 32 | 481 | 0.143 [0.114, 0.172] | 0.95 [0.931, 0.967] | 0.209 [0.174, 0.244] | 0.153 [0.0723, 0.246] | 0.633 [0.59, 0.675] | 0.95 [0.931, 0.967] | 0.0148 [0.00559, 0.026] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 48 | 466 | 0.111 [0.0846, 0.138] | 0.976 [0.962, 0.987] | 0.211 [0.175, 0.245] | 0.0746 [0.0167, 0.141] | 0.791 [0.756, 0.825] | 0.976 [0.962, 0.987] | 0.00556 [0, 0.013] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke removal | 851 | 0.261 [0.233, 0.288] | 0.97 [0.959, 0.981] | 0.225 [0.197, 0.251] | 0.0966 [0.0536, 0.146] | 0.673 [0.643, 0.703] | 0.97 [0.959, 0.981] | 0.0159 [0.0086, 0.0247] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke closure | 1072 | 0.146 [0.128, 0.166] | 0.932 [0.918, 0.945] | 0.14 [0.121, 0.159] | 0.0618 [0.0294, 0.0994] | 0.711 [0.685, 0.737] | 0.932 [0.918, 0.945] | 0.00987 [0.00478, 0.0159] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | first | 526 | 0.11 [0.0849, 0.138] | 0.892 [0.864, 0.917] | 0.15 [0.121, 0.182] | 0.1 [0.0444, 0.165] | 0.54 [0.498, 0.581] | 0.892 [0.864, 0.917] | 0.0076 [0.00181, 0.0157] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | middle | 1153 | 0.192 [0.171, 0.214] | 0.964 [0.953, 0.974] | 0.186 [0.163, 0.207] | 0.0652 [0.0324, 0.103] | 0.738 [0.714, 0.765] | 0.964 [0.953, 0.974] | 0.0104 [0.00515, 0.0165] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | last | 481 | 0.301 [0.261, 0.343] | 0.975 [0.961, 0.988] | 0.185 [0.15, 0.22] | 0.0875 [0.0267, 0.153] | 0.759 [0.721, 0.796] | 0.975 [0.961, 0.988] | 0.0229 [0.0106, 0.0375] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | flat colour | 960 | 0.153 [0.132, 0.176] | 0.974 [0.965, 0.983] | 0.106 [0.0867, 0.124] | 0.0243 [0.00763, 0.045] | 0.583 [0.555, 0.612] | 0.974 [0.965, 0.983] | 0 [0, 0] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | natural patch | 963 | 0.24 [0.216, 0.266] | 0.922 [0.907, 0.937] | 0.25 [0.223, 0.276] | 0.206 [0.129, 0.289] | 0.809 [0.786, 0.832] | 0.922 [0.907, 0.937] | 0.0254 [0.017, 0.0352] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | low contrast | 967 | 0.202 [0.18, 0.226] | 0.966 [0.955, 0.976] | 0.187 [0.162, 0.209] | 0.0755 [0.048, 0.107] | 0.682 [0.654, 0.711] | 0.966 [0.955, 0.976] | 0.0221 [0.0143, 0.0312] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | high contrast | 956 | 0.19 [0.167, 0.213] | 0.931 [0.916, 0.946] | 0.167 [0.143, 0.189] | 0.13 [0, 0.278] | 0.707 [0.68, 0.735] | 0.931 [0.916, 0.946] | 0.0028 [0, 0.00649] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | sans | 942 | 0.202 [0.179, 0.226] | 0.966 [0.956, 0.977] | 0.19 [0.166, 0.214] | 0.0711 [0.035, 0.109] | 0.706 [0.679, 0.734] | 0.966 [0.956, 0.977] | 0.00997 [0.00458, 0.0164] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | serif | 496 | 0.19 [0.157, 0.224] | 0.903 [0.88, 0.927] | 0.173 [0.143, 0.205] | 0.0886 [0.0326, 0.152] | 0.693 [0.655, 0.731] | 0.903 [0.88, 0.927] | 0.0205 [0.00941, 0.0337] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | mono | 485 | 0.19 [0.157, 0.224] | 0.958 [0.94, 0.975] | 0.152 [0.121, 0.184] | 0.0897 [0.0308, 0.157] | 0.671 [0.631, 0.711] | 0.958 [0.94, 0.975] | 0.00962 [0.00195, 0.0192] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | False | 1696 | 0.205 [0.188, 0.223] | 0.948 [0.938, 0.957] | 0.186 [0.167, 0.204] | 0.065 [0.0377, 0.0938] | 0.684 [0.664, 0.706] | 0.948 [0.938, 0.957] | 0.0117 [0.00701, 0.0169] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | True | 227 | 0.136 [0.0929, 0.179] | 0.954 [0.928, 0.978] | 0.114 [0.0782, 0.154] | 0.226 [0.0908, 0.385] | 0.764 [0.711, 0.815] | 0.954 [0.928, 0.978] | 0.0179 [0.0037, 0.035] | mixed within the family | mixed within the family | depends on the harmless comparator |

### HaarDISTS with structure on the high bands, full canvas

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 0.341 [0.313, 0.37] | 0.894 [0.876, 0.911] | 0.177 [0.153, 0.199] | 0.0773 [0.0414, 0.117] | 0.744 [0.719, 0.77] | 0.894 [0.876, 0.911] | 0.0176 [0.0103, 0.0261] | mixed within the family | mixed within the family | depends on the harmless comparator |
| string class | alphanumeric string | 958 | 0.26 [0.234, 0.286] | 0.848 [0.825, 0.868] | 0.144 [0.122, 0.165] | 0.0405 [0.0152, 0.0714] | 0.685 [0.658, 0.714] | 0.848 [0.825, 0.868] | 0.0139 [0.00744, 0.0214] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 16 | 481 | 0.411 [0.37, 0.454] | 0.841 [0.809, 0.871] | 0.122 [0.0945, 0.15] | 0.0472 [0.0155, 0.0848] | 0.698 [0.659, 0.737] | 0.841 [0.809, 0.871] | 0.0259 [0.0131, 0.0401] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 24 | 495 | 0.309 [0.269, 0.348] | 0.837 [0.806, 0.866] | 0.148 [0.118, 0.179] | 0.0568 [0.012, 0.11] | 0.672 [0.632, 0.713] | 0.837 [0.806, 0.866] | 0.013 [0.00376, 0.0236] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 32 | 481 | 0.269 [0.232, 0.305] | 0.88 [0.851, 0.907] | 0.187 [0.154, 0.222] | 0.111 [0.0476, 0.182] | 0.698 [0.659, 0.737] | 0.88 [0.851, 0.907] | 0.0148 [0.00559, 0.0261] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 48 | 466 | 0.213 [0.18, 0.25] | 0.928 [0.906, 0.95] | 0.183 [0.15, 0.214] | 0.0299 [0, 0.0769] | 0.791 [0.757, 0.826] | 0.928 [0.906, 0.95] | 0.00926 [0.00186, 0.0185] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke removal | 851 | 0.346 [0.317, 0.377] | 0.926 [0.909, 0.942] | 0.195 [0.17, 0.221] | 0.0568 [0.0237, 0.0926] | 0.734 [0.707, 0.761] | 0.926 [0.909, 0.942] | 0.018 [0.0103, 0.0271] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke closure | 1072 | 0.265 [0.24, 0.289] | 0.829 [0.808, 0.849] | 0.133 [0.114, 0.152] | 0.0618 [0.0298, 0.0994] | 0.7 [0.673, 0.726] | 0.829 [0.808, 0.849] | 0.014 [0.00759, 0.0212] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | first | 526 | 0.163 [0.133, 0.197] | 0.726 [0.686, 0.762] | 0.141 [0.112, 0.17] | 0.0778 [0.026, 0.135] | 0.544 [0.501, 0.586] | 0.726 [0.686, 0.762] | 0.0152 [0.00568, 0.0261] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | middle | 1153 | 0.318 [0.294, 0.345] | 0.919 [0.903, 0.934] | 0.177 [0.155, 0.199] | 0.0598 [0.0281, 0.0957] | 0.765 [0.743, 0.79] | 0.919 [0.903, 0.934] | 0.013 [0.00691, 0.0198] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | last | 481 | 0.407 [0.365, 0.452] | 0.915 [0.889, 0.938] | 0.141 [0.11, 0.173] | 0.0375 [0, 0.0824] | 0.782 [0.744, 0.819] | 0.915 [0.889, 0.938] | 0.0229 [0.0105, 0.0376] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | flat colour | 960 | 0.268 [0.243, 0.295] | 0.88 [0.862, 0.9] | 0.114 [0.0951, 0.134] | 0.0202 [0.00417, 0.04] | 0.601 [0.573, 0.631] | 0.88 [0.862, 0.9] | 0.00183 [0, 0.0046] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | natural patch | 963 | 0.333 [0.307, 0.361] | 0.862 [0.84, 0.882] | 0.208 [0.184, 0.232] | 0.15 [0.0874, 0.216] | 0.832 [0.81, 0.854] | 0.862 [0.84, 0.882] | 0.03 [0.0205, 0.0412] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | low contrast | 967 | 0.305 [0.28, 0.334] | 0.895 [0.877, 0.913] | 0.161 [0.139, 0.181] | 0.0604 [0.0368, 0.0867] | 0.695 [0.668, 0.723] | 0.895 [0.877, 0.913] | 0.0285 [0.0193, 0.039] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | high contrast | 956 | 0.296 [0.269, 0.322] | 0.847 [0.824, 0.867] | 0.16 [0.137, 0.181] | 0.0435 [0, 0.143] | 0.735 [0.71, 0.762] | 0.847 [0.824, 0.867] | 0.0028 [0, 0.00649] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | sans | 942 | 0.306 [0.278, 0.334] | 0.895 [0.876, 0.912] | 0.164 [0.141, 0.186] | 0.0355 [0.0114, 0.0621] | 0.734 [0.709, 0.76] | 0.895 [0.876, 0.912] | 0.0163 [0.00909, 0.0242] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | serif | 496 | 0.242 [0.206, 0.279] | 0.801 [0.767, 0.835] | 0.173 [0.143, 0.206] | 0.101 [0.0405, 0.169] | 0.68 [0.64, 0.719] | 0.801 [0.767, 0.835] | 0.0223 [0.0111, 0.0358] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | mono | 485 | 0.35 [0.311, 0.394] | 0.894 [0.868, 0.919] | 0.138 [0.11, 0.17] | 0.0769 [0.025, 0.14] | 0.71 [0.671, 0.749] | 0.894 [0.868, 0.919] | 0.00769 [0.00183, 0.0157] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | False | 1696 | 0.316 [0.296, 0.337] | 0.877 [0.862, 0.892] | 0.171 [0.153, 0.188] | 0.0495 [0.0287, 0.0733] | 0.714 [0.694, 0.734] | 0.877 [0.862, 0.892] | 0.0154 [0.0102, 0.0213] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | True | 227 | 0.196 [0.148, 0.246] | 0.832 [0.785, 0.875] | 0.0857 [0.0526, 0.123] | 0.161 [0.0417, 0.308] | 0.721 [0.668, 0.773] | 0.832 [0.785, 0.875] | 0.0179 [0.00369, 0.0342] | mixed within the family | mixed within the family | depends on the harmless comparator |

### PARSeq cross-entropy, teacher-forced

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 1 [1, 1] | 1 [1, 1] | 0.997 [0.994, 1] | 0.994 [0.982, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| string class | alphanumeric string | 958 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 16 | 481 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 24 | 495 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 32 | 481 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | 0.986 [0.954, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 48 | 466 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.991, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| direction | stroke removal | 851 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.995, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| direction | stroke closure | 1072 | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 0.994 [0.982, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | first | 526 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | middle | 1153 | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 0.995 [0.983, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | last | 481 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.989, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| background | flat colour | 960 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.995, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| background | natural patch | 963 | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 0.991 [0.969, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| contrast | low contrast | 967 | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 0.997 [0.99, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| contrast | high contrast | 956 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.995, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | sans | 942 | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 0.995 [0.984, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | serif | 496 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.99, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | mono | 485 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| digits changed in the unit | False | 1696 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.996, 1] | 0.997 [0.99, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| digits changed in the unit | True | 227 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |

### PARSeq cross-entropy, context-free

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 1 [1, 1] | 0.999 [0.997, 1] | 0.997 [0.994, 1] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| string class | alphanumeric string | 958 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.993, 0.999] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 16 | 481 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 24 | 495 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.991, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 32 | 481 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 48 | 466 | 1 [1, 1] | 0.998 [0.994, 1] | 0.993 [0.985, 0.998] | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| direction | stroke removal | 851 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.991, 0.999] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| direction | stroke closure | 1072 | 1 [1, 1] | 0.999 [0.997, 1] | 0.998 [0.994, 1] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | first | 526 | 1 [1, 1] | 0.998 [0.994, 1] | 0.994 [0.987, 1] | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | middle | 1153 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.996, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | last | 481 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.989, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| background | flat colour | 960 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.992, 0.999] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| background | natural patch | 963 | 1 [1, 1] | 0.999 [0.997, 1] | 0.997 [0.993, 1] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| contrast | low contrast | 967 | 1 [1, 1] | 1 [1, 1] | 0.996 [0.992, 0.999] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| contrast | high contrast | 956 | 1 [1, 1] | 0.999 [0.997, 1] | 0.997 [0.994, 1] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | sans | 942 | 1 [1, 1] | 1 [1, 1] | 0.998 [0.995, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | serif | 496 | 1 [1, 1] | 1 [1, 1] | 0.994 [0.987, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | mono | 485 | 1 [1, 1] | 0.998 [0.994, 1] | 0.996 [0.99, 1] | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| digits changed in the unit | False | 1696 | 1 [1, 1] | 0.999 [0.998, 1] | 0.996 [0.993, 0.998] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.998, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| digits changed in the unit | True | 227 | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |

### PARSeq feature matching

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.973 [0.964, 0.982] | 1 [1, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.998 [0.995, 1] | not under-penalized | not under-penalized | not under-penalized |
| string class | alphanumeric string | 958 | 0.999 [0.997, 1] | 1 [1, 1] | 0.963 [0.951, 0.974] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 16 | 481 | 0.998 [0.994, 1] | 1 [1, 1] | 0.963 [0.946, 0.98] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 24 | 495 | 1 [1, 1] | 1 [1, 1] | 0.976 [0.963, 0.989] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 32 | 481 | 0.998 [0.994, 1] | 0.998 [0.994, 1] | 0.976 [0.961, 0.989] | 1 [1, 1] | 0.998 [0.994, 1] | 0.998 [0.994, 1] | 0.998 [0.994, 1] | not under-penalized | not under-penalized | not under-penalized |
| cap height (px) | 48 | 466 | 1 [1, 1] | 1 [1, 1] | 0.957 [0.94, 0.974] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | not under-penalized | not under-penalized | not under-penalized |
| direction | stroke removal | 851 | 1 [1, 1] | 1 [1, 1] | 0.958 [0.945, 0.971] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| direction | stroke closure | 1072 | 0.998 [0.996, 1] | 0.999 [0.997, 1] | 0.976 [0.968, 0.984] | 1 [1, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.998 [0.996, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | first | 526 | 0.998 [0.994, 1] | 1 [1, 1] | 0.918 [0.894, 0.94] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.998 [0.994, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | middle | 1153 | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.98 [0.972, 0.988] | 1 [1, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | not under-penalized | not under-penalized | not under-penalized |
| position | last | 481 | 1 [1, 1] | 1 [1, 1] | 0.994 [0.986, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| background | flat colour | 960 | 0.999 [0.997, 1] | 1 [1, 1] | 0.97 [0.96, 0.979] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | not under-penalized | not under-penalized | not under-penalized |
| background | natural patch | 963 | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.966 [0.955, 0.977] | 1 [1, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | not under-penalized | not under-penalized | not under-penalized |
| contrast | low contrast | 967 | 0.998 [0.995, 1] | 0.999 [0.997, 1] | 0.97 [0.959, 0.98] | 1 [1, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | not under-penalized | not under-penalized | not under-penalized |
| contrast | high contrast | 956 | 1 [1, 1] | 1 [1, 1] | 0.966 [0.955, 0.977] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.999 [0.997, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | sans | 942 | 0.998 [0.995, 1] | 0.999 [0.997, 1] | 0.96 [0.948, 0.971] | 1 [1, 1] | 0.999 [0.997, 1] | 0.999 [0.997, 1] | 0.998 [0.995, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | serif | 496 | 1 [1, 1] | 1 [1, 1] | 0.976 [0.962, 0.988] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| font kind | mono | 485 | 1 [1, 1] | 1 [1, 1] | 0.977 [0.963, 0.989] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | not under-penalized | not under-penalized | not under-penalized |
| digits changed in the unit | False | 1696 | 0.999 [0.997, 1] | 0.999 [0.998, 1] | 0.965 [0.956, 0.973] | 1 [1, 1] | 0.999 [0.998, 1] | 0.999 [0.998, 1] | 0.999 [0.998, 1] | not under-penalized | not under-penalized | not under-penalized |
| digits changed in the unit | True | 227 | 1 [1, 1] | 1 [1, 1] | 0.989 [0.976, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.996 [0.989, 1] | not under-penalized | not under-penalized | not under-penalized |

### secondary: HaarDISTS as trained, word crop

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 0.338 [0.311, 0.366] | 0.541 [0.512, 0.57] | 0.21 [0.186, 0.235] | 0.105 [0.0625, 0.149] | 0.644 [0.617, 0.672] | 0.541 [0.512, 0.57] | 0.0435 [0.0318, 0.0565] | mixed within the family | mixed within the family | depends on the harmless comparator |
| string class | alphanumeric string | 958 | 0.294 [0.269, 0.323] | 0.47 [0.442, 0.5] | 0.163 [0.142, 0.186] | 0.0636 [0.0307, 0.101] | 0.608 [0.579, 0.638] | 0.47 [0.442, 0.5] | 0.038 [0.0268, 0.0497] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 16 | 481 | 0.376 [0.336, 0.417] | 0.419 [0.378, 0.463] | 0.18 [0.149, 0.212] | 0.0551 [0.0174, 0.0968] | 0.522 [0.483, 0.567] | 0.419 [0.378, 0.463] | 0.0463 [0.0292, 0.0648] | under-penalized | mixed within the family | depends on the harmless comparator |
| cap height (px) | 24 | 495 | 0.359 [0.318, 0.399] | 0.406 [0.366, 0.445] | 0.178 [0.145, 0.211] | 0.0795 [0.0288, 0.141] | 0.567 [0.525, 0.609] | 0.406 [0.366, 0.445] | 0.037 [0.0222, 0.0538] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 32 | 481 | 0.339 [0.298, 0.378] | 0.513 [0.467, 0.556] | 0.226 [0.19, 0.262] | 0.167 [0.0864, 0.253] | 0.639 [0.599, 0.679] | 0.513 [0.467, 0.556] | 0.0481 [0.031, 0.0672] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 48 | 466 | 0.191 [0.159, 0.225] | 0.685 [0.647, 0.725] | 0.163 [0.132, 0.195] | 0.0597 [0.0137, 0.121] | 0.778 [0.742, 0.814] | 0.685 [0.647, 0.725] | 0.0315 [0.017, 0.048] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke removal | 851 | 0.322 [0.292, 0.353] | 0.483 [0.45, 0.514] | 0.19 [0.164, 0.215] | 0.0795 [0.0424, 0.12] | 0.609 [0.58, 0.639] | 0.483 [0.45, 0.514] | 0.0466 [0.0333, 0.0603] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke closure | 1072 | 0.312 [0.286, 0.337] | 0.523 [0.496, 0.552] | 0.184 [0.163, 0.206] | 0.0899 [0.0506, 0.136] | 0.64 [0.614, 0.667] | 0.523 [0.496, 0.552] | 0.0362 [0.0257, 0.0478] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | first | 526 | 0.221 [0.185, 0.257] | 0.462 [0.42, 0.506] | 0.169 [0.136, 0.202] | 0.1 [0.0408, 0.165] | 0.572 [0.532, 0.617] | 0.462 [0.42, 0.506] | 0.0285 [0.0153, 0.0436] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | middle | 1153 | 0.324 [0.297, 0.349] | 0.511 [0.482, 0.539] | 0.17 [0.149, 0.192] | 0.0435 [0.0167, 0.0765] | 0.638 [0.611, 0.665] | 0.511 [0.482, 0.539] | 0.0304 [0.021, 0.0407] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | last | 481 | 0.403 [0.357, 0.448] | 0.541 [0.496, 0.584] | 0.245 [0.206, 0.285] | 0.163 [0.0869, 0.254] | 0.657 [0.616, 0.701] | 0.541 [0.496, 0.584] | 0.079 [0.0547, 0.106] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | flat colour | 960 | 0.31 [0.282, 0.338] | 0.468 [0.439, 0.497] | 0.166 [0.143, 0.19] | 0.0486 [0.0239, 0.0776] | 0.587 [0.559, 0.616] | 0.468 [0.439, 0.497] | 0.0283 [0.0192, 0.0389] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | natural patch | 963 | 0.323 [0.296, 0.352] | 0.544 [0.514, 0.573] | 0.208 [0.184, 0.232] | 0.168 [0.103, 0.24] | 0.667 [0.639, 0.695] | 0.544 [0.514, 0.573] | 0.0535 [0.0398, 0.0678] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | low contrast | 967 | 0.312 [0.285, 0.341] | 0.529 [0.501, 0.559] | 0.175 [0.151, 0.197] | 0.0816 [0.0536, 0.112] | 0.614 [0.585, 0.644] | 0.529 [0.501, 0.559] | 0.0423 [0.0311, 0.055] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | high contrast | 956 | 0.32 [0.294, 0.347] | 0.481 [0.453, 0.511] | 0.199 [0.174, 0.223] | 0.13 [0, 0.278] | 0.639 [0.612, 0.669] | 0.481 [0.453, 0.511] | 0.0392 [0.0284, 0.0522] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | sans | 942 | 0.318 [0.291, 0.346] | 0.502 [0.472, 0.532] | 0.194 [0.171, 0.217] | 0.0812 [0.0469, 0.12] | 0.608 [0.579, 0.638] | 0.502 [0.472, 0.532] | 0.0462 [0.0342, 0.0592] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | serif | 496 | 0.296 [0.258, 0.336] | 0.471 [0.428, 0.514] | 0.184 [0.151, 0.218] | 0.101 [0.0395, 0.169] | 0.616 [0.575, 0.657] | 0.471 [0.428, 0.514] | 0.0354 [0.0207, 0.0519] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | mono | 485 | 0.333 [0.294, 0.373] | 0.548 [0.505, 0.59] | 0.173 [0.139, 0.208] | 0.0769 [0.0235, 0.143] | 0.675 [0.634, 0.714] | 0.548 [0.505, 0.59] | 0.0346 [0.0202, 0.0508] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | False | 1696 | 0.33 [0.31, 0.353] | 0.503 [0.481, 0.526] | 0.19 [0.173, 0.209] | 0.0774 [0.0501, 0.108] | 0.634 [0.613, 0.656] | 0.503 [0.481, 0.526] | 0.0399 [0.0312, 0.0497] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | True | 227 | 0.221 [0.173, 0.269] | 0.521 [0.462, 0.577] | 0.161 [0.12, 0.202] | 0.161 [0.037, 0.296] | 0.579 [0.517, 0.634] | 0.521 [0.462, 0.577] | 0.0464 [0.0238, 0.0726] | mixed within the family | mixed within the family | depends on the harmless comparator |

### secondary: HaarDISTS with structure on the high bands, word crop

| factor | level | references | dashed stroke weight (strictly matched) | ink intensity (strictly matched) | spot shading (strictly matched) | spot shading, without spots in the ink colour (strictly matched) | even stroke weight (L2-matched, natural) | ink intensity (L2-matched, natural) | broad shading (L2-matched, natural) | decision, strictly matched | decision, L2-matched, natural | decision, objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| string class | ordinary word | 965 | 0.354 [0.325, 0.382] | 0.559 [0.531, 0.588] | 0.209 [0.185, 0.233] | 0.11 [0.0667, 0.156] | 0.66 [0.634, 0.688] | 0.559 [0.531, 0.588] | 0.0417 [0.0302, 0.0546] | mixed within the family | mixed within the family | depends on the harmless comparator |
| string class | alphanumeric string | 958 | 0.306 [0.28, 0.335] | 0.494 [0.465, 0.524] | 0.168 [0.146, 0.191] | 0.0636 [0.0296, 0.1] | 0.631 [0.604, 0.661] | 0.494 [0.465, 0.524] | 0.0324 [0.0222, 0.0432] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 16 | 481 | 0.387 [0.349, 0.429] | 0.444 [0.404, 0.489] | 0.181 [0.151, 0.213] | 0.063 [0.0242, 0.109] | 0.539 [0.499, 0.582] | 0.444 [0.404, 0.489] | 0.0463 [0.0296, 0.0646] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 24 | 495 | 0.365 [0.324, 0.406] | 0.441 [0.401, 0.482] | 0.181 [0.149, 0.215] | 0.0795 [0.0282, 0.14] | 0.594 [0.553, 0.634] | 0.441 [0.401, 0.482] | 0.0315 [0.0169, 0.0467] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 32 | 481 | 0.359 [0.319, 0.399] | 0.531 [0.485, 0.574] | 0.215 [0.18, 0.251] | 0.167 [0.0864, 0.253] | 0.667 [0.627, 0.704] | 0.531 [0.485, 0.574] | 0.0463 [0.0294, 0.0647] | mixed within the family | mixed within the family | depends on the harmless comparator |
| cap height (px) | 48 | 466 | 0.209 [0.175, 0.245] | 0.691 [0.653, 0.73] | 0.176 [0.145, 0.209] | 0.0597 [0.0132, 0.125] | 0.783 [0.748, 0.817] | 0.691 [0.653, 0.73] | 0.0241 [0.0112, 0.0388] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke removal | 851 | 0.344 [0.314, 0.376] | 0.504 [0.471, 0.535] | 0.194 [0.168, 0.22] | 0.0852 [0.0448, 0.128] | 0.64 [0.61, 0.669] | 0.504 [0.471, 0.535] | 0.0456 [0.0323, 0.059] | mixed within the family | mixed within the family | depends on the harmless comparator |
| direction | stroke closure | 1072 | 0.319 [0.293, 0.345] | 0.544 [0.517, 0.572] | 0.184 [0.162, 0.206] | 0.0899 [0.0508, 0.133] | 0.65 [0.625, 0.678] | 0.544 [0.517, 0.572] | 0.0304 [0.0205, 0.041] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | first | 526 | 0.221 [0.186, 0.255] | 0.468 [0.425, 0.511] | 0.173 [0.14, 0.205] | 0.111 [0.0505, 0.175] | 0.587 [0.546, 0.629] | 0.468 [0.425, 0.511] | 0.0247 [0.0129, 0.0387] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | middle | 1153 | 0.339 [0.313, 0.365] | 0.538 [0.51, 0.566] | 0.176 [0.154, 0.198] | 0.0489 [0.0216, 0.0829] | 0.662 [0.634, 0.688] | 0.538 [0.51, 0.566] | 0.0286 [0.0192, 0.0384] | mixed within the family | mixed within the family | depends on the harmless comparator |
| position | last | 481 | 0.428 [0.385, 0.474] | 0.565 [0.522, 0.608] | 0.235 [0.196, 0.274] | 0.15 [0.0741, 0.236] | 0.672 [0.631, 0.715] | 0.565 [0.522, 0.608] | 0.0707 [0.0484, 0.0949] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | flat colour | 960 | 0.321 [0.293, 0.348] | 0.487 [0.458, 0.516] | 0.16 [0.138, 0.183] | 0.0445 [0.0215, 0.0712] | 0.605 [0.578, 0.633] | 0.487 [0.458, 0.516] | 0.0219 [0.0133, 0.032] | mixed within the family | mixed within the family | depends on the harmless comparator |
| background | natural patch | 963 | 0.34 [0.312, 0.37] | 0.568 [0.537, 0.598] | 0.218 [0.194, 0.243] | 0.187 [0.116, 0.257] | 0.687 [0.66, 0.715] | 0.568 [0.537, 0.598] | 0.0526 [0.0393, 0.0661] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | low contrast | 967 | 0.322 [0.295, 0.35] | 0.548 [0.518, 0.577] | 0.177 [0.154, 0.199] | 0.0816 [0.053, 0.112] | 0.631 [0.604, 0.659] | 0.548 [0.518, 0.577] | 0.0386 [0.0273, 0.0509] | mixed within the family | mixed within the family | depends on the harmless comparator |
| contrast | high contrast | 956 | 0.339 [0.309, 0.367] | 0.506 [0.476, 0.534] | 0.2 [0.176, 0.225] | 0.174 [0.0385, 0.333] | 0.66 [0.634, 0.689] | 0.506 [0.476, 0.534] | 0.0354 [0.025, 0.0476] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | sans | 942 | 0.328 [0.301, 0.357] | 0.527 [0.497, 0.554] | 0.195 [0.173, 0.218] | 0.0914 [0.0539, 0.132] | 0.626 [0.597, 0.655] | 0.527 [0.497, 0.554] | 0.0408 [0.0288, 0.0528] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | serif | 496 | 0.304 [0.264, 0.344] | 0.48 [0.437, 0.523] | 0.184 [0.15, 0.219] | 0.114 [0.0471, 0.184] | 0.631 [0.593, 0.673] | 0.48 [0.437, 0.523] | 0.0335 [0.0191, 0.0493] | mixed within the family | mixed within the family | depends on the harmless comparator |
| font kind | mono | 485 | 0.362 [0.321, 0.402] | 0.575 [0.533, 0.617] | 0.179 [0.145, 0.213] | 0.0513 [0.0112, 0.103] | 0.702 [0.662, 0.74] | 0.575 [0.533, 0.617] | 0.0327 [0.0186, 0.0484] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | False | 1696 | 0.347 [0.325, 0.369] | 0.527 [0.505, 0.549] | 0.194 [0.177, 0.212] | 0.0774 [0.0499, 0.107] | 0.654 [0.634, 0.676] | 0.527 [0.505, 0.549] | 0.0372 [0.0289, 0.0465] | mixed within the family | mixed within the family | depends on the harmless comparator |
| digits changed in the unit | True | 227 | 0.218 [0.17, 0.266] | 0.529 [0.468, 0.583] | 0.15 [0.109, 0.192] | 0.194 [0.0625, 0.333] | 0.589 [0.53, 0.645] | 0.529 [0.468, 0.583] | 0.0357 [0.0153, 0.0586] | mixed within the family | mixed within the family | depends on the harmless comparator |

## Available cases (no decision)

Every measured group that has the control, whether or not it lacks another one: the primary groups and the incomplete ones together, each control paired with the character change of its own group. All splits: `available_cases.csv`.

| objective | family | harmless_type | at the numerical floor | mean, changing | mean, harmless | probability changing above harmless | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HaarDISTS as trained, full canvas | strictly matched | dashed stroke weight | no | 0.00104 [0.000993, 0.00108] | 0.00162 [0.00154, 0.00169] | 0.195 [0.178, 0.211] | -0.000574 [-0.000617, -0.000534] | 0.644 [0.628, 0.66] | -0.347 [-0.371, -0.33] | 2231 | 1923 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | dashed stroke weight | no | 0.00237 [0.00227, 0.00247] | 0.00332 [0.00317, 0.00347] | 0.3 [0.283, 0.319] | -0.000947 [-0.00106, -0.000841] | 0.715 [0.69, 0.741] | -0.296 [-0.318, -0.27] | 2231 | 1923 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | dashed stroke weight | no | 1.11 [1.09, 1.13] | 0.00146 [0.000999, 0.00199] | 1 [1, 1] | 1.11 [1.09, 1.13] | 762 [555, 1.11e+03] | 8.41 [8.27, 8.55] | 2231 | 1923 | 812 | 0 / 0 |
| PARSeq cross-entropy, context-free | strictly matched | dashed stroke weight | no | 1.07 [1.05, 1.09] | 0.00235 [0.00162, 0.00325] | 1 [1, 1] | 1.07 [1.05, 1.09] | 456 [332, 656] | 7.54 [7.42, 7.63] | 2231 | 1923 | 827 | 0 / 0 |
| PARSeq feature matching | strictly matched | dashed stroke weight | no | 0.07 [0.0692, 0.0706] | 0.0259 [0.0254, 0.0264] | 0.999 [0.998, 1] | 0.0441 [0.0436, 0.0446] | 2.7 [2.66, 2.74] | 1.05 [1.03, 1.06] | 2231 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | dashed stroke weight | no | 0.027 [0.0255, 0.0284] | 0.0357 [0.034, 0.0372] | 0.314 [0.293, 0.334] | -0.00865 [-0.01, -0.0074] | 0.758 [0.725, 0.789] | -0.336 [-0.378, -0.302] | 2231 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | dashed stroke weight | no | 0.0431 [0.0411, 0.045] | 0.0555 [0.0533, 0.0576] | 0.326 [0.306, 0.345] | -0.0124 [-0.0143, -0.0107] | 0.777 [0.747, 0.804] | -0.301 [-0.331, -0.264] | 2231 | 1923 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | dashed stroke weight | no | 5.66 [5.56, 5.78] | 5.66 [5.56, 5.78] | 0.445 [0.422, 0.466] | -2.35e-08 [-3.28e-08, -1.45e-08] | 1 [1, 1] | -3.14e-09 [-4.81e-09, -1.56e-09] | 2231 | 1923 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | strictly matched | ink intensity | no | 0.00107 [0.00102, 0.00111] | 0.000445 [0.000425, 0.000465] | 0.943 [0.933, 0.952] | 0.000624 [0.000591, 0.000653] | 2.4 [2.34, 2.48] | 0.838 [0.81, 0.867] | 2414 | 1923 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | ink intensity | harmless | 0.00242 [0.00231, 0.00251] | 0.00115 [0.0011, 0.00121] | 0.862 [0.85, 0.875] | 0.00126 [0.00119, 0.00134] | 2.1 [2.02, 2.19] | 0.686 [0.65, 0.72] | 2414 | 1923 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | ink intensity | no | 1.11 [1.1, 1.14] | 0.00148 [0.00102, 0.00204] | 1 [1, 1] | 1.11 [1.09, 1.13] | 751 [548, 1.1e+03] | 8.68 [8.6, 8.77] | 2414 | 1923 | 563 | 0 / 0 |
| PARSeq cross-entropy, context-free | strictly matched | ink intensity | no | 1.08 [1.06, 1.1] | 0.00186 [0.00125, 0.00247] | 1 [0.999, 1] | 1.08 [1.06, 1.09] | 581 [437, 862] | 7.75 [7.68, 7.84] | 2414 | 1923 | 570 | 0 / 0 |
| PARSeq feature matching | strictly matched | ink intensity | no | 0.0705 [0.0698, 0.0711] | 0.0179 [0.0177, 0.0182] | 1 [0.998, 1] | 0.0525 [0.0519, 0.0531] | 3.93 [3.87, 3.98] | 1.39 [1.37, 1.41] | 2414 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | ink intensity | no | 0.0275 [0.026, 0.0288] | 0.0285 [0.0272, 0.0298] | 0.502 [0.483, 0.523] | -0.001 [-0.00214, 0.000211] | 0.965 [0.928, 1.01] | 0.00521 [-0.0325, 0.0435] | 2414 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | ink intensity | no | 0.0438 [0.0418, 0.0455] | 0.0434 [0.0416, 0.0451] | 0.521 [0.501, 0.542] | 0.000364 [-0.00115, 0.002] | 1.01 [0.974, 1.05] | 0.0398 [0.00392, 0.0897] | 2414 | 1923 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | ink intensity | no | 5.76 [5.66, 5.88] | 5.76 [5.66, 5.88] | 0.78 [0.761, 0.795] | 1.11e-06 [1.02e-06, 1.21e-06] | 1 [1, 1] | 9.88e-08 [9.08e-08, 1.1e-07] | 2414 | 1923 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | strictly matched | spot shading | no | 0.00109 [0.00104, 0.00114] | 0.00253 [0.00241, 0.00265] | 0.167 [0.153, 0.183] | -0.00144 [-0.00153, -0.00134] | 0.431 [0.416, 0.448] | -0.642 [-0.674, -0.609] | 2422 | 1923 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | spot shading | no | 0.00247 [0.00236, 0.00258] | 0.00623 [0.00595, 0.0065] | 0.151 [0.138, 0.165] | -0.00376 [-0.00398, -0.00352] | 0.397 [0.381, 0.413] | -0.781 [-0.825, -0.743] | 2422 | 1923 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | spot shading | no | 1.12 [1.1, 1.14] | 0.00918 [0.00744, 0.0114] | 0.999 [0.997, 1] | 1.11 [1.09, 1.13] | 122 [98.1, 150] | 7.35 [7.22, 7.48] | 2422 | 1923 | 359 | 0 / 0 |
| PARSeq cross-entropy, context-free | strictly matched | spot shading | no | 1.08 [1.06, 1.1] | 0.0178 [0.0136, 0.0224] | 0.997 [0.995, 0.999] | 1.06 [1.04, 1.08] | 60.6 [48.1, 79] | 6.36 [6.27, 6.46] | 2422 | 1923 | 306 | 0 / 0 |
| PARSeq feature matching | strictly matched | spot shading | no | 0.0704 [0.0697, 0.071] | 0.0356 [0.0349, 0.0363] | 0.971 [0.964, 0.978] | 0.0348 [0.034, 0.0356] | 1.98 [1.94, 2.01] | 0.701 [0.68, 0.729] | 2422 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | spot shading | no | 0.0276 [0.0261, 0.0289] | 0.0558 [0.0537, 0.0577] | 0.176 [0.162, 0.193] | -0.0282 [-0.0298, -0.0265] | 0.494 [0.473, 0.518] | -0.799 [-0.849, -0.745] | 2422 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | spot shading | no | 0.044 [0.0419, 0.0458] | 0.0847 [0.0818, 0.0872] | 0.178 [0.163, 0.194] | -0.0407 [-0.0428, -0.0383] | 0.519 [0.5, 0.54] | -0.697 [-0.738, -0.657] | 2422 | 1923 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | spot shading | no | 5.82 [5.72, 5.95] | 5.82 [5.72, 5.95] | 0.431 [0.412, 0.453] | -2.11e-08 [-2.77e-08, -1.43e-08] | 1 [1, 1] | -3.59e-09 [-4.98e-09, -2.44e-09] | 2422 | 1923 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | strictly matched | spot shading, without spots in the ink colour | no | 0.00122 [0.00109, 0.00135] | 0.00458 [0.00409, 0.00498] | 0.074 [0.0501, 0.105] | -0.00336 [-0.0037, -0.00298] | 0.267 [0.246, 0.29] | -1.23 [-1.32, -1.09] | 392 | 334 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | spot shading, without spots in the ink colour | no | 0.00262 [0.00229, 0.00295] | 0.0104 [0.00938, 0.0112] | 0.0561 [0.0349, 0.0828] | -0.00775 [-0.00841, -0.00695] | 0.253 [0.227, 0.28] | -1.34 [-1.48, -1.26] | 392 | 334 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | spot shading, without spots in the ink colour | no | 1.08 [1.03, 1.14] | 0.00036 [-0.000217, 0.000835] | 0.997 [0.99, 1] | 1.08 [1.02, 1.14] | 3e+03 [1.31e+03, 2.7e+04] | 8.83 [8.57, 9.05] | 392 | 334 | 124 | 0 / 36 |
| PARSeq cross-entropy, context-free | strictly matched | spot shading, without spots in the ink colour | no | 1.05 [0.997, 1.1] | 0.000895 [5.1e-05, 0.00166] | 1 [1, 1] | 1.05 [0.996, 1.1] | 1.17e+03 [619, 6.33e+03] | 7.7 [7.46, 7.91] | 392 | 334 | 111 | 0 / 9 |
| PARSeq feature matching | strictly matched | spot shading, without spots in the ink colour | no | 0.0693 [0.0675, 0.0712] | 0.0175 [0.0167, 0.0181] | 1 [1, 1] | 0.0519 [0.0504, 0.0533] | 3.97 [3.86, 4.11] | 1.37 [1.34, 1.41] | 392 | 334 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | spot shading, without spots in the ink colour | no | 0.029 [0.0255, 0.0322] | 0.0834 [0.0775, 0.0884] | 0.0842 [0.0593, 0.113] | -0.0545 [-0.0597, -0.049] | 0.347 [0.311, 0.389] | -1.32 [-1.42, -1.18] | 392 | 334 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | spot shading, without spots in the ink colour | no | 0.0453 [0.0405, 0.0497] | 0.122 [0.114, 0.129] | 0.0867 [0.0606, 0.116] | -0.0768 [-0.0835, -0.0698] | 0.371 [0.339, 0.409] | -1.18 [-1.28, -1.05] | 392 | 334 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | spot shading, without spots in the ink colour | no | 3.56 [3.36, 3.75] | 3.56 [3.36, 3.75] | 0.561 [0.511, 0.61] | 2.15e-08 [9.55e-09, 3.42e-08] | 1 [1, 1] | 3.62e-09 [2.7e-10, 6.14e-09] | 392 | 334 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | L2-matched, natural | even stroke weight | no | 0.00106 [0.00101, 0.0011] | 0.000845 [0.000811, 0.000882] | 0.698 [0.679, 0.716] | 0.000215 [0.000189, 0.000239] | 1.25 [1.22, 1.29] | 0.182 [0.156, 0.197] | 2365 | 1923 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | L2-matched, natural | even stroke weight | no | 0.0024 [0.00231, 0.0025] | 0.00163 [0.00157, 0.0017] | 0.717 [0.698, 0.735] | 0.000771 [0.000691, 0.000848] | 1.47 [1.42, 1.52] | 0.244 [0.22, 0.266] | 2365 | 1923 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | L2-matched, natural | even stroke weight | no | 1.11 [1.1, 1.14] | 0.000553 [0.000324, 0.000839] | 1 [1, 1] | 1.11 [1.1, 1.13] | 2.02e+03 [1.33e+03, 3.41e+03] | 8.83 [8.72, 8.96] | 2365 | 1923 | 822 | 0 / 0 |
| PARSeq cross-entropy, context-free | L2-matched, natural | even stroke weight | no | 1.08 [1.06, 1.1] | 0.000973 [0.000536, 0.00145] | 1 [1, 1] | 1.08 [1.06, 1.09] | 1.11e+03 [742, 2e+03] | 7.95 [7.88, 8.03] | 2365 | 1923 | 835 | 0 / 0 |
| PARSeq feature matching | L2-matched, natural | even stroke weight | no | 0.0702 [0.0695, 0.0708] | 0.0192 [0.0189, 0.0194] | 1 [0.998, 1] | 0.051 [0.0505, 0.0516] | 3.66 [3.63, 3.69] | 1.31 [1.3, 1.32] | 2365 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | L2-matched, natural | even stroke weight | no | 0.0273 [0.0257, 0.0286] | 0.0228 [0.0216, 0.0241] | 0.625 [0.606, 0.643] | 0.00452 [0.00334, 0.00553] | 1.2 [1.14, 1.25] | 0.212 [0.184, 0.244] | 2365 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | L2-matched, natural | even stroke weight | no | 0.0435 [0.0414, 0.0453] | 0.0355 [0.034, 0.0373] | 0.644 [0.624, 0.663] | 0.00799 [0.00638, 0.00935] | 1.22 [1.18, 1.27] | 0.22 [0.192, 0.244] | 2365 | 1923 | 0 | 0 / 0 |
| calibration: pixel L2 | L2-matched, natural | even stroke weight | no | 5.76 [5.66, 5.88] | 5.76 [5.66, 5.88] | 0.726 [0.707, 0.744] | 6.88e-07 [6.21e-07, 7.55e-07] | 1 [1, 1] | 2.53e-08 [2.18e-08, 2.9e-08] | 2365 | 1923 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | L2-matched, natural | ink intensity | no | 0.00107 [0.00102, 0.00111] | 0.000445 [0.000425, 0.000465] | 0.943 [0.933, 0.952] | 0.000624 [0.000591, 0.000653] | 2.4 [2.34, 2.48] | 0.838 [0.81, 0.867] | 2414 | 1923 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | L2-matched, natural | ink intensity | harmless | 0.00242 [0.00231, 0.00251] | 0.00115 [0.0011, 0.00121] | 0.862 [0.85, 0.875] | 0.00126 [0.00119, 0.00134] | 2.1 [2.02, 2.19] | 0.686 [0.65, 0.72] | 2414 | 1923 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | L2-matched, natural | ink intensity | no | 1.11 [1.1, 1.14] | 0.00148 [0.00102, 0.00204] | 1 [1, 1] | 1.11 [1.09, 1.13] | 751 [548, 1.1e+03] | 8.68 [8.6, 8.77] | 2414 | 1923 | 563 | 0 / 0 |
| PARSeq cross-entropy, context-free | L2-matched, natural | ink intensity | no | 1.08 [1.06, 1.1] | 0.00186 [0.00125, 0.00247] | 1 [0.999, 1] | 1.08 [1.06, 1.09] | 581 [437, 862] | 7.75 [7.68, 7.84] | 2414 | 1923 | 570 | 0 / 0 |
| PARSeq feature matching | L2-matched, natural | ink intensity | no | 0.0705 [0.0698, 0.0711] | 0.0179 [0.0177, 0.0182] | 1 [0.998, 1] | 0.0525 [0.0519, 0.0531] | 3.93 [3.87, 3.98] | 1.39 [1.37, 1.41] | 2414 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | L2-matched, natural | ink intensity | no | 0.0275 [0.026, 0.0288] | 0.0285 [0.0272, 0.0298] | 0.502 [0.483, 0.523] | -0.001 [-0.00214, 0.000211] | 0.965 [0.928, 1.01] | 0.00521 [-0.0325, 0.0435] | 2414 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | L2-matched, natural | ink intensity | no | 0.0438 [0.0418, 0.0455] | 0.0434 [0.0416, 0.0451] | 0.521 [0.501, 0.542] | 0.000364 [-0.00115, 0.002] | 1.01 [0.974, 1.05] | 0.0398 [0.00392, 0.0897] | 2414 | 1923 | 0 | 0 / 0 |
| calibration: pixel L2 | L2-matched, natural | ink intensity | no | 5.76 [5.66, 5.88] | 5.76 [5.66, 5.88] | 0.78 [0.761, 0.795] | 1.11e-06 [1.02e-06, 1.21e-06] | 1 [1, 1] | 9.88e-08 [9.08e-08, 1.1e-07] | 2414 | 1923 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | L2-matched, natural | broad shading | no | 0.00109 [0.00104, 0.00113] | 0.00649 [0.0062, 0.00673] | 0.0113 [0.00698, 0.0151] | -0.0054 [-0.00562, -0.00515] | 0.167 [0.163, 0.172] | -1.66 [-1.68, -1.63] | 2399 | 1923 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | L2-matched, natural | broad shading | no | 0.00246 [0.00235, 0.00256] | 0.0161 [0.0155, 0.0166] | 0.0146 [0.0101, 0.019] | -0.0136 [-0.0141, -0.0131] | 0.153 [0.147, 0.157] | -1.82 [-1.85, -1.78] | 2399 | 1923 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | L2-matched, natural | broad shading | no | 1.11 [1.09, 1.13] | 0.000834 [0.000478, 0.00125] | 1 [1, 1] | 1.11 [1.09, 1.13] | 1.33e+03 [885, 2.33e+03] | 8.32 [8.24, 8.4] | 2399 | 1923 | 517 | 0 / 0 |
| PARSeq cross-entropy, context-free | L2-matched, natural | broad shading | no | 1.08 [1.06, 1.09] | 0.00124 [0.000771, 0.00167] | 1 [1, 1] | 1.07 [1.06, 1.09] | 866 [636, 1.39e+03] | 7.41 [7.34, 7.49] | 2399 | 1923 | 505 | 0 / 0 |
| PARSeq feature matching | L2-matched, natural | broad shading | no | 0.0703 [0.0696, 0.071] | 0.0248 [0.0244, 0.0252] | 0.999 [0.998, 1] | 0.0455 [0.0449, 0.0461] | 2.84 [2.79, 2.88] | 1.09 [1.07, 1.1] | 2399 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | L2-matched, natural | broad shading | no | 0.0275 [0.0261, 0.0289] | 0.093 [0.0903, 0.095] | 0.0404 [0.033, 0.0483] | -0.0654 [-0.0672, -0.0631] | 0.296 [0.285, 0.309] | -1.49 [-1.53, -1.45] | 2399 | 1923 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | L2-matched, natural | broad shading | no | 0.0439 [0.0419, 0.0457] | 0.139 [0.135, 0.142] | 0.0367 [0.0294, 0.045] | -0.095 [-0.0974, -0.0919] | 0.316 [0.305, 0.327] | -1.36 [-1.4, -1.32] | 2399 | 1923 | 0 | 0 / 0 |
| calibration: pixel L2 | L2-matched, natural | broad shading | no | 5.75 [5.64, 5.88] | 5.75 [5.64, 5.88] | 0.988 [0.983, 0.992] | 3.53e-05 [3.4e-05, 3.67e-05] | 1 [1, 1] | 5.13e-06 [4.88e-06, 5.39e-06] | 2399 | 1923 | 0 | 0 / 0 |

Controls that the MEASURED groups lack:

| factor | level | groups measured | with all controls | without dashed stroke weight | without ink intensity | without spot shading | without even stroke weight | without broad shading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | all | 2480 | 2160 | 249 | 66 | 58 | 115 | 81 |
| height | 16 | 620 | 540 | 45 | 20 | 25 | 39 | 28 |
| height | 24 | 620 | 540 | 75 | 13 | 8 | 27 | 17 |
| height | 32 | 620 | 540 | 70 | 14 | 13 | 19 | 11 |
| height | 48 | 620 | 540 | 59 | 19 | 12 | 30 | 25 |
| direction | stroke closure | 1367 | 1216 | 103 | 46 | 33 | 41 | 38 |
| direction | stroke removal | 1113 | 944 | 146 | 20 | 25 | 74 | 43 |
| pair | 4-1 | 3 | 0 | 3 | 3 | 0 | 3 | 1 |
| pair | 6-5 | 42 | 37 | 4 | 1 | 2 | 0 | 0 |
| pair | 8-0 | 11 | 8 | 2 | 1 | 0 | 0 | 3 |
| pair | 8-3 | 89 | 84 | 2 | 0 | 1 | 1 | 1 |
| pair | 8-6 | 14 | 9 | 2 | 0 | 0 | 2 | 4 |
| pair | 8-9 | 1 | 0 | 1 | 1 | 0 | 1 | 1 |
| pair | B-E | 81 | 49 | 21 | 4 | 9 | 5 | 11 |
| pair | B-P | 20 | 15 | 4 | 0 | 1 | 2 | 0 |
| pair | E-F | 391 | 380 | 6 | 0 | 1 | 2 | 5 |
| pair | G-C | 117 | 104 | 11 | 2 | 3 | 2 | 2 |
| pair | O-C | 51 | 31 | 11 | 1 | 13 | 4 | 2 |
| pair | P-F | 88 | 84 | 4 | 0 | 1 | 2 | 2 |
| pair | Q-O | 162 | 153 | 6 | 1 | 6 | 4 | 3 |
| pair | R-P | 96 | 66 | 27 | 1 | 2 | 10 | 12 |
| pair | b-h | 102 | 92 | 8 | 0 | 1 | 6 | 5 |
| pair | b-o | 29 | 21 | 7 | 5 | 0 | 5 | 5 |
| pair | d-c | 27 | 8 | 14 | 13 | 8 | 10 | 3 |
| pair | d-o | 81 | 70 | 11 | 2 | 0 | 7 | 2 |
| pair | e-c | 227 | 174 | 44 | 8 | 1 | 19 | 4 |
| pair | h-n | 355 | 354 | 0 | 0 | 0 | 1 | 0 |
| pair | j-i | 62 | 57 | 5 | 3 | 1 | 3 | 0 |
| pair | m-n | 10 | 1 | 8 | 3 | 1 | 7 | 5 |
| pair | o-c | 177 | 169 | 8 | 1 | 1 | 5 | 0 |
| pair | p-o | 40 | 25 | 10 | 8 | 4 | 5 | 6 |
| pair | q-o | 62 | 50 | 8 | 2 | 2 | 1 | 4 |
| pair | t-l | 45 | 29 | 15 | 6 | 0 | 4 | 0 |
| pair | y-v | 97 | 90 | 7 | 0 | 0 | 4 | 0 |

### Only the groups that lack a control (no decision)

At most 40 such groups are measured per string class and cap height, so their share among the available cases is limited by that cap. Not a random sample: which control is missing depends on the glyph and its size.

| objective | family | harmless_type | at the numerical floor | mean, changing | mean, harmless | probability changing above harmless | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HaarDISTS as trained, full canvas | strictly matched | dashed stroke weight | no | 0.00117 [0.000886, 0.00151] | 0.00208 [0.0016, 0.00268] | 0.169 [0.0909, 0.258] | -0.000917 [-0.00126, -0.000632] | 0.56 [0.48, 0.636] | -0.327 [-0.547, -0.19] | 71 | 71 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | dashed stroke weight | no | 0.00266 [0.00199, 0.00349] | 0.00473 [0.00369, 0.00601] | 0.282 [0.184, 0.387] | -0.00207 [-0.00283, -0.00135] | 0.563 [0.468, 0.667] | -0.329 [-0.627, -0.182] | 71 | 71 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | dashed stroke weight | no | 1.3 [1.18, 1.42] | 0.00157 [0.000383, 0.00348] | 1 [1, 1] | 1.3 [1.18, 1.42] | 828 [379, 3.25e+03] | 8.2 [7.48, 8.87] | 71 | 71 | 19 | 0 / 0 |
| PARSeq cross-entropy, context-free | strictly matched | dashed stroke weight | no | 1.26 [1.17, 1.37] | 0.00618 [0.00115, 0.0152] | 1 [1, 1] | 1.26 [1.16, 1.36] | 204 [80.9, 1.04e+03] | 7.3 [6.94, 7.75] | 71 | 71 | 15 | 0 / 0 |
| PARSeq feature matching | strictly matched | dashed stroke weight | no | 0.0771 [0.0733, 0.0813] | 0.0341 [0.0308, 0.0376] | 1 [1, 1] | 0.043 [0.0395, 0.0464] | 2.26 [2.08, 2.45] | 0.916 [0.828, 1.04] | 71 | 71 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | dashed stroke weight | no | 0.0276 [0.0209, 0.0355] | 0.0403 [0.033, 0.048] | 0.239 [0.154, 0.336] | -0.0128 [-0.0177, -0.00744] | 0.684 [0.576, 0.814] | -0.44 [-0.524, -0.241] | 71 | 71 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | dashed stroke weight | no | 0.0441 [0.0348, 0.0553] | 0.0634 [0.0534, 0.0738] | 0.211 [0.127, 0.311] | -0.0194 [-0.0268, -0.0121] | 0.694 [0.595, 0.808] | -0.383 [-0.509, -0.274] | 71 | 71 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | dashed stroke weight | no | 6.87 [5.97, 7.85] | 6.87 [5.97, 7.85] | 0.493 [0.373, 0.594] | -1.16e-08 [-4.79e-08, 2.33e-08] | 1 [1, 1] | -1.65e-09 [-7.08e-09, 5.59e-09] | 71 | 71 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | strictly matched | ink intensity | no | 0.00135 [0.00119, 0.00152] | 0.000643 [0.000578, 0.000714] | 0.898 [0.86, 0.931] | 0.000707 [0.000598, 0.000835] | 2.1 [1.95, 2.27] | 0.656 [0.554, 0.756] | 254 | 254 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | ink intensity | no | 0.00288 [0.00256, 0.00326] | 0.00169 [0.00153, 0.00186] | 0.787 [0.74, 0.837] | 0.00119 [0.000958, 0.00149] | 1.7 [1.56, 1.89] | 0.455 [0.378, 0.539] | 254 | 254 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | ink intensity | no | 1.22 [1.15, 1.27] | 0.000227 [-0.000146, 0.000626] | 1 [1, 1] | 1.22 [1.15, 1.27] | 5.36e+03 [1.89e+03, 5.04e+04] | 8.86 [8.61, 9.14] | 254 | 254 | 54 | 0 / 53 |
| PARSeq cross-entropy, context-free | strictly matched | ink intensity | no | 1.19 [1.12, 1.24] | 0.00116 [0.000469, 0.00205] | 1 [1, 1] | 1.19 [1.12, 1.24] | 1.02e+03 [575, 2.53e+03] | 7.93 [7.83, 8.09] | 254 | 254 | 51 | 0 / 0 |
| PARSeq feature matching | strictly matched | ink intensity | no | 0.0767 [0.0743, 0.0791] | 0.0206 [0.0197, 0.0215] | 1 [1, 1] | 0.0561 [0.054, 0.0581] | 3.72 [3.6, 3.87] | 1.3 [1.27, 1.35] | 254 | 254 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | ink intensity | no | 0.0313 [0.0276, 0.0354] | 0.0361 [0.0322, 0.0405] | 0.469 [0.408, 0.527] | -0.00479 [-0.00892, -0.00101] | 0.867 [0.772, 0.969] | -0.0349 [-0.165, 0.0402] | 254 | 254 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | ink intensity | no | 0.0495 [0.0445, 0.0552] | 0.055 [0.0498, 0.061] | 0.472 [0.417, 0.531] | -0.00547 [-0.0108, -0.000531] | 0.901 [0.814, 0.99] | -0.0408 [-0.142, 0.0512] | 254 | 254 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | ink intensity | no | 6.98 [6.64, 7.33] | 6.98 [6.64, 7.33] | 0.799 [0.753, 0.85] | 1.01e-06 [8.77e-07, 1.17e-06] | 1 [1, 1] | 1.16e-07 [7.48e-08, 1.63e-07] | 254 | 254 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | strictly matched | spot shading | no | 0.00154 [0.00135, 0.00176] | 0.00332 [0.00299, 0.00372] | 0.0878 [0.0556, 0.125] | -0.00178 [-0.00208, -0.00156] | 0.465 [0.427, 0.507] | -0.673 [-0.771, -0.593] | 262 | 262 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | spot shading | no | 0.00339 [0.00294, 0.00386] | 0.00797 [0.00722, 0.00887] | 0.0763 [0.0484, 0.109] | -0.00458 [-0.00533, -0.00397] | 0.426 [0.383, 0.471] | -0.836 [-0.989, -0.724] | 262 | 262 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | spot shading | no | 1.24 [1.19, 1.3] | 0.00759 [0.00198, 0.0161] | 1 [1, 1] | 1.24 [1.17, 1.29] | 164 [76.3, 631] | 7.69 [7.2, 7.95] | 262 | 262 | 34 | 0 / 0 |
| PARSeq cross-entropy, context-free | strictly matched | spot shading | no | 1.2 [1.14, 1.25] | 0.0104 [0.00381, 0.0196] | 1 [1, 1] | 1.19 [1.13, 1.24] | 115 [61.3, 318] | 6.49 [6.22, 6.69] | 262 | 262 | 31 | 0 / 0 |
| PARSeq feature matching | strictly matched | spot shading | no | 0.0761 [0.0737, 0.0783] | 0.0388 [0.0369, 0.0406] | 0.992 [0.981, 1] | 0.0372 [0.035, 0.0396] | 1.96 [1.87, 2.06] | 0.67 [0.616, 0.713] | 262 | 262 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | spot shading | no | 0.0322 [0.0282, 0.0363] | 0.0701 [0.0642, 0.076] | 0.0916 [0.061, 0.125] | -0.0379 [-0.0433, -0.0324] | 0.459 [0.408, 0.516] | -0.852 [-0.924, -0.738] | 262 | 262 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | spot shading | no | 0.0513 [0.0457, 0.0572] | 0.105 [0.0974, 0.113] | 0.0878 [0.057, 0.12] | -0.054 [-0.0611, -0.0467] | 0.487 [0.441, 0.538] | -0.769 [-0.843, -0.671] | 262 | 262 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | spot shading | no | 7.5 [7.14, 7.86] | 7.5 [7.14, 7.86] | 0.42 [0.362, 0.485] | -3.07e-08 [-4.95e-08, -1.25e-08] | 1 [1, 1] | -3.32e-09 [-7.26e-09, -1.83e-10] | 262 | 262 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | strictly matched | spot shading, without spots in the ink colour | no | 0.00189 [0.00141, 0.00248] | 0.00635 [0.00499, 0.0079] | 0.0263 [0, 0.0909] | -0.00445 [-0.00559, -0.00343] | 0.298 [0.248, 0.354] | -1.3 [-1.57, -1.21] | 38 | 38 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | strictly matched | spot shading, without spots in the ink colour | no | 0.00425 [0.00303, 0.00583] | 0.0144 [0.0112, 0.0179] | 0.0263 [0, 0.0909] | -0.0101 [-0.013, -0.00758] | 0.296 [0.227, 0.386] | -1.55 [-1.75, -1.33] | 38 | 38 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | strictly matched | spot shading, without spots in the ink colour | no | 1.12 [0.971, 1.27] | 0.000476 [-0.000168, 0.00152] | 1 [1, 1] | 1.12 [0.97, 1.27] | 2.36e+03 [670, 4.63e+04] | 8.6 [8.32, 9.26] | 38 | 38 | 10 | 0 / 55 |
| PARSeq cross-entropy, context-free | strictly matched | spot shading, without spots in the ink colour | no | 1.14 [0.996, 1.27] | 0.00186 [0.000517, 0.00406] | 1 [1, 1] | 1.14 [0.995, 1.27] | 613 [269, 2.17e+03] | 7.47 [6.77, 7.74] | 38 | 38 | 10 | 0 / 1 |
| PARSeq feature matching | strictly matched | spot shading, without spots in the ink colour | no | 0.073 [0.0684, 0.0779] | 0.0183 [0.0166, 0.0203] | 1 [1, 1] | 0.0547 [0.0507, 0.0589] | 3.99 [3.67, 4.34] | 1.42 [1.3, 1.53] | 38 | 38 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | strictly matched | spot shading, without spots in the ink colour | no | 0.0302 [0.0212, 0.0414] | 0.0965 [0.079, 0.114] | 0.0789 [0, 0.178] | -0.0663 [-0.086, -0.0471] | 0.313 [0.213, 0.45] | -1.29 [-1.96, -0.879] | 38 | 38 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | strictly matched | spot shading, without spots in the ink colour | no | 0.0476 [0.0348, 0.0628] | 0.14 [0.117, 0.162] | 0.0789 [0, 0.178] | -0.092 [-0.118, -0.0658] | 0.341 [0.245, 0.474] | -1.25 [-1.69, -0.792] | 38 | 38 | 0 | 0 / 0 |
| calibration: pixel L2 | strictly matched | spot shading, without spots in the ink colour | no | 4.58 [3.99, 5.29] | 4.58 [3.99, 5.29] | 0.526 [0.381, 0.692] | 1.65e-08 [-2.03e-08, 5.53e-08] | 1 [1, 1] | 1.88e-09 [-7.59e-09, 1.06e-08] | 38 | 38 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | L2-matched, natural | even stroke weight | no | 0.00131 [0.00113, 0.00148] | 0.000963 [0.000845, 0.00108] | 0.737 [0.68, 0.798] | 0.000346 [0.000242, 0.00045] | 1.36 [1.26, 1.46] | 0.193 [0.152, 0.283] | 205 | 205 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | L2-matched, natural | even stroke weight | no | 0.00285 [0.00247, 0.00325] | 0.002 [0.00176, 0.00225] | 0.741 [0.682, 0.808] | 0.000849 [0.000592, 0.00113] | 1.42 [1.29, 1.57] | 0.22 [0.167, 0.304] | 205 | 205 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | L2-matched, natural | even stroke weight | no | 1.24 [1.17, 1.3] | 0.00116 [0.000162, 0.00268] | 1 [1, 1] | 1.24 [1.17, 1.3] | 1.07e+03 [448, 7.35e+03] | 8.88 [8.52, 9.26] | 205 | 205 | 57 | 0 / 1 |
| PARSeq cross-entropy, context-free | L2-matched, natural | even stroke weight | no | 1.2 [1.14, 1.26] | 0.00159 [0.000444, 0.00313] | 1 [1, 1] | 1.2 [1.14, 1.26] | 754 [382, 2.7e+03] | 7.93 [7.74, 8.19] | 205 | 205 | 59 | 0 / 1 |
| PARSeq feature matching | L2-matched, natural | even stroke weight | no | 0.0753 [0.073, 0.0776] | 0.0221 [0.0214, 0.0228] | 1 [1, 1] | 0.0533 [0.0513, 0.0551] | 3.42 [3.33, 3.5] | 1.24 [1.2, 1.27] | 205 | 205 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | L2-matched, natural | even stroke weight | no | 0.0302 [0.0263, 0.0347] | 0.0257 [0.0222, 0.0294] | 0.615 [0.547, 0.676] | 0.00445 [0.00049, 0.00826] | 1.17 [1.02, 1.35] | 0.186 [0.11, 0.264] | 205 | 205 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | L2-matched, natural | even stroke weight | no | 0.0481 [0.0424, 0.0544] | 0.0408 [0.0359, 0.0456] | 0.629 [0.564, 0.69] | 0.00728 [0.00175, 0.0121] | 1.18 [1.04, 1.32] | 0.166 [0.0838, 0.266] | 205 | 205 | 0 | 0 / 0 |
| calibration: pixel L2 | L2-matched, natural | even stroke weight | no | 7.28 [6.84, 7.69] | 7.28 [6.84, 7.69] | 0.824 [0.771, 0.874] | 7.45e-07 [5.85e-07, 9.21e-07] | 1 [1, 1] | 3.94e-08 [3.11e-08, 5.72e-08] | 205 | 205 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | L2-matched, natural | ink intensity | no | 0.00135 [0.00119, 0.00152] | 0.000643 [0.000578, 0.000714] | 0.898 [0.86, 0.931] | 0.000707 [0.000598, 0.000835] | 2.1 [1.95, 2.27] | 0.656 [0.554, 0.756] | 254 | 254 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | L2-matched, natural | ink intensity | no | 0.00288 [0.00256, 0.00326] | 0.00169 [0.00153, 0.00186] | 0.787 [0.74, 0.837] | 0.00119 [0.000958, 0.00149] | 1.7 [1.56, 1.89] | 0.455 [0.378, 0.539] | 254 | 254 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | L2-matched, natural | ink intensity | no | 1.22 [1.15, 1.27] | 0.000227 [-0.000146, 0.000626] | 1 [1, 1] | 1.22 [1.15, 1.27] | 5.36e+03 [1.89e+03, 5.04e+04] | 8.86 [8.61, 9.14] | 254 | 254 | 54 | 0 / 53 |
| PARSeq cross-entropy, context-free | L2-matched, natural | ink intensity | no | 1.19 [1.12, 1.24] | 0.00116 [0.000469, 0.00205] | 1 [1, 1] | 1.19 [1.12, 1.24] | 1.02e+03 [575, 2.53e+03] | 7.93 [7.83, 8.09] | 254 | 254 | 51 | 0 / 0 |
| PARSeq feature matching | L2-matched, natural | ink intensity | no | 0.0767 [0.0743, 0.0791] | 0.0206 [0.0197, 0.0215] | 1 [1, 1] | 0.0561 [0.054, 0.0581] | 3.72 [3.6, 3.87] | 1.3 [1.27, 1.35] | 254 | 254 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | L2-matched, natural | ink intensity | no | 0.0313 [0.0276, 0.0354] | 0.0361 [0.0322, 0.0405] | 0.469 [0.408, 0.527] | -0.00479 [-0.00892, -0.00101] | 0.867 [0.772, 0.969] | -0.0349 [-0.165, 0.0402] | 254 | 254 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | L2-matched, natural | ink intensity | no | 0.0495 [0.0445, 0.0552] | 0.055 [0.0498, 0.061] | 0.472 [0.417, 0.531] | -0.00547 [-0.0108, -0.000531] | 0.901 [0.814, 0.99] | -0.0408 [-0.142, 0.0512] | 254 | 254 | 0 | 0 / 0 |
| calibration: pixel L2 | L2-matched, natural | ink intensity | no | 6.98 [6.64, 7.33] | 6.98 [6.64, 7.33] | 0.799 [0.753, 0.85] | 1.01e-06 [8.77e-07, 1.17e-06] | 1 [1, 1] | 1.16e-07 [7.48e-08, 1.63e-07] | 254 | 254 | 0 | 0 / 0 |
| HaarDISTS as trained, full canvas | L2-matched, natural | broad shading | no | 0.00153 [0.00135, 0.00172] | 0.0082 [0.00743, 0.00899] | 0 [0, 0] | -0.00666 [-0.00736, -0.00602] | 0.187 [0.174, 0.201] | -1.61 [-1.67, -1.55] | 239 | 239 | 0 | 0 / 0 |
| HaarDISTS with structure on the high bands, full canvas | L2-matched, natural | broad shading | no | 0.0033 [0.00287, 0.0037] | 0.0199 [0.0181, 0.0217] | 0.00418 [0, 0.0133] | -0.0166 [-0.0182, -0.015] | 0.166 [0.152, 0.182] | -1.82 [-1.91, -1.66] | 239 | 239 | 0 | 0 / 0 |
| PARSeq cross-entropy, teacher-forced | L2-matched, natural | broad shading | no | 1.2 [1.14, 1.25] | 0.000964 [0.00032, 0.00176] | 1 [1, 1] | 1.2 [1.14, 1.25] | 1.24e+03 [673, 3.78e+03] | 8.49 [8.27, 8.68] | 239 | 239 | 55 | 0 / 0 |
| PARSeq cross-entropy, context-free | L2-matched, natural | broad shading | no | 1.17 [1.11, 1.22] | 0.00139 [0.000633, 0.00212] | 1 [1, 1] | 1.17 [1.11, 1.22] | 839 [539, 1.86e+03] | 7.53 [7.27, 7.77] | 239 | 239 | 45 | 0 / 0 |
| PARSeq feature matching | L2-matched, natural | broad shading | no | 0.0759 [0.0738, 0.0779] | 0.027 [0.0259, 0.0281] | 1 [1, 1] | 0.0489 [0.0472, 0.0506] | 2.82 [2.73, 2.92] | 1.09 [1.04, 1.11] | 239 | 239 | 0 | 0 / 0 |
| secondary: HaarDISTS as trained, word crop | L2-matched, natural | broad shading | no | 0.032 [0.0281, 0.0365] | 0.107 [0.1, 0.114] | 0.0377 [0.0171, 0.0649] | -0.0752 [-0.082, -0.0687] | 0.299 [0.265, 0.337] | -1.36 [-1.51, -1.22] | 239 | 239 | 0 | 0 / 0 |
| secondary: HaarDISTS with structure on the high bands, word crop | L2-matched, natural | broad shading | no | 0.0508 [0.0454, 0.0572] | 0.16 [0.15, 0.169] | 0.0335 [0.0161, 0.059] | -0.109 [-0.118, -0.0997] | 0.319 [0.287, 0.352] | -1.27 [-1.37, -1.13] | 239 | 239 | 0 | 0 / 0 |
| calibration: pixel L2 | L2-matched, natural | broad shading | no | 6.95 [6.56, 7.33] | 6.95 [6.56, 7.33] | 0.962 [0.936, 0.984] | 3.06e-05 [2.7e-05, 3.4e-05] | 1 [1, 1] | 3.51e-06 [3.02e-06, 3.9e-06] | 239 | 239 | 0 | 0 / 0 |

## Does the teacher-forced context hide the defect?

Rise of the context-free against the rise of the teacher-forced cross-entropy on the SAME character-changing image, primary population. Words and strings are comparable only on the matched twins; the two rows of the proposed design contain changes whose twin was not measured.

| groups | string class | position | cross-entropy of | mean, context-free | mean, teacher-forced | probability context-free above teacher-forced | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all groups | all | all | whole string | 1.07 [1.05, 1.09] | 1.1 [1.08, 1.12] | 0.381 [0.362, 0.402] | -0.0377 [-0.0435, -0.0319] | 0.966 [0.961, 0.971] | -0.00373 [-0.00532, -0.00205] | 2160 | 1923 | 0 | 0 / 0 |
| all groups | all | all | changed character only | 6.67 [6.57, 6.78] | 6.85 [6.75, 6.96] | 0.445 [0.425, 0.465] | -0.185 [-0.218, -0.152] | 0.973 [0.968, 0.978] | -1.13e-07 [-2.08e-07, -6.8e-08] | 2160 | 1923 | 0 | 0 / 0 |
| all groups | all | first | whole string | 1.33 [1.29, 1.37] | 1.34 [1.3, 1.38] | 0.325 [0.283, 0.366] | -0.0108 [-0.0174, -0.00539] | 0.992 [0.987, 0.996] | -0.00053 [-0.000678, -0.000418] | 526 | 526 | 0 | 0 / 0 |
| all groups | all | first | changed character only | 8.08 [7.89, 8.27] | 8.08 [7.89, 8.27] | 0.535 [0.496, 0.573] | 8.09e-08 [-5.47e-08, 2.19e-07] | 1 [1, 1] | 0 [0, 0] | 526 | 526 | 0 | 0 / 0 |
| all groups | all | middle | whole string | 1.01 [0.982, 1.03] | 1.06 [1.03, 1.09] | 0.393 [0.364, 0.421] | -0.0533 [-0.0624, -0.0445] | 0.95 [0.941, 0.957] | -0.041 [-0.0527, -0.0303] | 1153 | 1153 | 0 | 0 / 0 |
| all groups | all | middle | changed character only | 6.42 [6.3, 6.56] | 6.71 [6.56, 6.86] | 0.408 [0.378, 0.436] | -0.281 [-0.336, -0.23] | 0.958 [0.95, 0.966] | -0.0345 [-0.0429, -0.0237] | 1153 | 1153 | 0 | 0 / 0 |
| all groups | all | last | whole string | 0.918 [0.877, 0.958] | 0.948 [0.903, 0.991] | 0.416 [0.372, 0.458] | -0.0296 [-0.0424, -0.0168] | 0.969 [0.955, 0.982] | -0.0339 [-0.0529, -0.0167] | 481 | 481 | 0 | 0 / 0 |
| all groups | all | last | changed character only | 5.71 [5.48, 5.93] | 5.86 [5.61, 6.11] | 0.435 [0.391, 0.476] | -0.154 [-0.236, -0.0765] | 0.974 [0.96, 0.987] | -0.0309 [-0.0506, -0.0132] | 481 | 481 | 0 | 0 / 0 |
| all groups | ordinary word | all | whole string | 0.869 [0.84, 0.898] | 0.857 [0.827, 0.887] | 0.53 [0.5, 0.56] | 0.0122 [0.00495, 0.0198] | 1.01 [1.01, 1.02] | 0.000427 [-1.81e-06, 0.00127] | 1080 | 965 | 0 | 0 / 0 |
| all groups | ordinary word | all | changed character only | 5.38 [5.22, 5.53] | 5.28 [5.12, 5.44] | 0.574 [0.545, 0.606] | 0.103 [0.0578, 0.15] | 1.02 [1.01, 1.03] | 1.92e-07 [9.33e-08, 3.24e-07] | 1080 | 965 | 0 | 0 / 0 |
| all groups | ordinary word | first | whole string | 1.2 [1.13, 1.26] | 1.2 [1.13, 1.26] | 0.37 [0.309, 0.43] | -0.00143 [-0.00234, -0.000721] | 0.999 [0.998, 0.999] | -0.000239 [-0.000355, -0.000111] | 254 | 254 | 0 | 0 / 0 |
| all groups | ordinary word | first | changed character only | 7.19 [6.91, 7.48] | 7.19 [6.91, 7.48] | 0.524 [0.469, 0.576] | 4.36e-08 [-1.48e-07, 2.42e-07] | 1 [1, 1] | 0 [0, 0] | 254 | 254 | 0 | 0 / 0 |
| all groups | ordinary word | middle | whole string | 0.8 [0.768, 0.833] | 0.792 [0.756, 0.826] | 0.558 [0.517, 0.601] | 0.00813 [-0.00312, 0.02] | 1.01 [0.996, 1.03] | 0.0204 [0.00785, 0.0346] | 586 | 586 | 0 | 0 / 0 |
| all groups | ordinary word | middle | changed character only | 5.07 [4.88, 5.27] | 4.99 [4.79, 5.18] | 0.567 [0.525, 0.61] | 0.0833 [0.00978, 0.157] | 1.02 [1, 1.03] | 0.0233 [0.0101, 0.0364] | 586 | 586 | 0 | 0 / 0 |
| all groups | ordinary word | last | whole string | 0.692 [0.636, 0.747] | 0.655 [0.601, 0.71] | 0.629 [0.569, 0.689] | 0.0367 [0.0222, 0.0519] | 1.06 [1.03, 1.08] | 0.0686 [0.0337, 0.0955] | 240 | 240 | 0 | 0 / 0 |
| all groups | ordinary word | last | changed character only | 4.22 [3.92, 4.51] | 3.96 [3.67, 4.25] | 0.646 [0.585, 0.704] | 0.26 [0.173, 0.353] | 1.07 [1.04, 1.09] | 0.0746 [0.0358, 0.105] | 240 | 240 | 0 | 0 / 0 |
| all groups | alphanumeric string | all | whole string | 1.26 [1.23, 1.29] | 1.35 [1.32, 1.38] | 0.233 [0.209, 0.258] | -0.0876 [-0.0966, -0.0786] | 0.935 [0.929, 0.942] | -0.0457 [-0.0557, -0.0356] | 1080 | 958 | 0 | 0 / 0 |
| all groups | alphanumeric string | all | changed character only | 7.95 [7.82, 8.1] | 8.43 [8.3, 8.57] | 0.315 [0.288, 0.342] | -0.472 [-0.524, -0.424] | 0.944 [0.938, 0.95] | -0.0332 [-0.0453, -0.0204] | 1080 | 958 | 0 | 0 / 0 |
| all groups | alphanumeric string | first | whole string | 1.45 [1.4, 1.5] | 1.47 [1.42, 1.53] | 0.283 [0.231, 0.337] | -0.0195 [-0.0322, -0.00915] | 0.987 [0.978, 0.994] | -0.00125 [-0.00178, -0.000849] | 272 | 272 | 0 | 0 / 0 |
| all groups | alphanumeric string | first | changed character only | 8.9 [8.68, 9.12] | 8.9 [8.68, 9.12] | 0.546 [0.494, 0.597] | 1.16e-07 [-8.01e-08, 3.06e-07] | 1 [1, 1] | 0 [0, 0] | 272 | 272 | 0 | 0 / 0 |
| all groups | alphanumeric string | middle | whole string | 1.22 [1.19, 1.25] | 1.34 [1.3, 1.37] | 0.222 [0.189, 0.257] | -0.117 [-0.13, -0.104] | 0.913 [0.903, 0.922] | -0.089 [-0.0991, -0.0718] | 567 | 567 | 0 | 0 / 0 |
| all groups | alphanumeric string | middle | changed character only | 7.82 [7.67, 7.99] | 8.48 [8.3, 8.67] | 0.243 [0.207, 0.279] | -0.658 [-0.738, -0.586] | 0.922 [0.913, 0.931] | -0.0751 [-0.0883, -0.0649] | 567 | 567 | 0 | 0 / 0 |
| all groups | alphanumeric string | last | whole string | 1.14 [1.09, 1.19] | 1.24 [1.19, 1.29] | 0.203 [0.152, 0.256] | -0.0957 [-0.115, -0.0767] | 0.923 [0.908, 0.938] | -0.0851 [-0.0999, -0.0739] | 241 | 241 | 0 | 0 / 0 |
| all groups | alphanumeric string | last | changed character only | 7.2 [6.94, 7.47] | 7.76 [7.49, 8.04] | 0.224 [0.171, 0.279] | -0.567 [-0.682, -0.453] | 0.927 [0.913, 0.941] | -0.0784 [-0.093, -0.0652] | 241 | 241 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | all | whole string | 1.07 [1.04, 1.09] | 1.1 [1.08, 1.13] | 0.381 [0.357, 0.405] | -0.0342 [-0.0409, -0.0276] | 0.969 [0.963, 0.975] | -0.00309 [-0.00479, -0.00178] | 1538 | 1406 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | all | changed character only | 6.62 [6.5, 6.75] | 6.78 [6.65, 6.91] | 0.446 [0.422, 0.469] | -0.161 [-0.201, -0.122] | 0.976 [0.97, 0.982] | -1.06e-07 [-1.99e-07, -6e-08] | 1538 | 1406 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | first | whole string | 1.34 [1.29, 1.38] | 1.35 [1.3, 1.39] | 0.332 [0.285, 0.378] | -0.00885 [-0.014, -0.00461] | 0.993 [0.99, 0.997] | -0.000526 [-0.000721, -0.000374] | 404 | 404 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | first | changed character only | 8.08 [7.87, 8.28] | 8.08 [7.87, 8.28] | 0.525 [0.482, 0.569] | 6.37e-08 [-9.34e-08, 2.28e-07] | 1 [1, 1] | 0 [0, 0] | 404 | 404 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | middle | whole string | 0.997 [0.968, 1.03] | 1.05 [1.02, 1.08] | 0.384 [0.35, 0.416] | -0.0513 [-0.0625, -0.0405] | 0.951 [0.941, 0.961] | -0.0421 [-0.0551, -0.0306] | 790 | 790 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | middle | changed character only | 6.34 [6.17, 6.51] | 6.6 [6.43, 6.79] | 0.401 [0.366, 0.434] | -0.26 [-0.325, -0.199] | 0.961 [0.951, 0.97] | -0.0364 [-0.0461, -0.0237] | 790 | 790 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | last | whole string | 0.906 [0.856, 0.953] | 0.93 [0.879, 0.983] | 0.433 [0.38, 0.483] | -0.0245 [-0.0404, -0.00951] | 0.974 [0.957, 0.99] | -0.0314 [-0.053, -0.00692] | 344 | 344 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | all | last | changed character only | 5.55 [5.28, 5.82] | 5.67 [5.38, 5.96] | 0.456 [0.404, 0.505] | -0.121 [-0.218, -0.0286] | 0.979 [0.962, 0.995] | -0.0287 [-0.0501, 0.00249] | 344 | 344 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | all | whole string | 0.882 [0.849, 0.916] | 0.87 [0.835, 0.904] | 0.514 [0.478, 0.548] | 0.0129 [0.00502, 0.0213] | 1.01 [1.01, 1.02] | 0.000125 [-0.000162, 0.000663] | 769 | 703 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | all | changed character only | 5.45 [5.26, 5.64] | 5.35 [5.16, 5.54] | 0.557 [0.521, 0.593] | 0.0973 [0.0476, 0.151] | 1.02 [1.01, 1.03] | 1.12e-07 [0, 2.17e-07] | 769 | 703 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | first | whole string | 1.22 [1.15, 1.29] | 1.22 [1.16, 1.29] | 0.371 [0.303, 0.438] | -0.00142 [-0.00248, -0.000662] | 0.999 [0.998, 0.999] | -0.000274 [-0.000406, -0.000106] | 202 | 202 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | first | changed character only | 7.35 [7.03, 7.64] | 7.35 [7.03, 7.64] | 0.505 [0.445, 0.569] | -1.42e-08 [-2.31e-07, 2.13e-07] | 1 [1, 1] | 0 [0, 0] | 202 | 202 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | middle | whole string | 0.798 [0.759, 0.839] | 0.79 [0.749, 0.833] | 0.529 [0.481, 0.581] | 0.00868 [-0.00395, 0.0226] | 1.01 [0.995, 1.03] | 0.0116 [-0.00673, 0.0333] | 395 | 395 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | middle | changed character only | 5.06 [4.83, 5.3] | 4.99 [4.75, 5.24] | 0.534 [0.484, 0.586] | 0.0742 [-0.0124, 0.163] | 1.01 [0.998, 1.03] | 0.0145 [-0.00548, 0.0344] | 395 | 395 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | last | whole string | 0.677 [0.615, 0.741] | 0.637 [0.579, 0.7] | 0.645 [0.574, 0.713] | 0.0395 [0.0221, 0.0568] | 1.06 [1.03, 1.09] | 0.075 [0.0352, 0.109] | 172 | 172 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | ordinary word | last | changed character only | 4.11 [3.74, 4.47] | 3.84 [3.51, 4.19] | 0.669 [0.6, 0.738] | 0.265 [0.159, 0.369] | 1.07 [1.04, 1.1] | 0.0772 [0.0436, 0.111] | 172 | 172 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | all | whole string | 1.25 [1.22, 1.28] | 1.33 [1.3, 1.37] | 0.248 [0.218, 0.28] | -0.0812 [-0.092, -0.0713] | 0.939 [0.931, 0.946] | -0.0402 [-0.0528, -0.0249] | 769 | 703 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | all | changed character only | 7.79 [7.63, 7.96] | 8.21 [8.06, 8.38] | 0.336 [0.303, 0.368] | -0.419 [-0.481, -0.363] | 0.949 [0.942, 0.956] | -0.0238 [-0.0402, -0.00913] | 769 | 703 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | first | whole string | 1.46 [1.4, 1.52] | 1.47 [1.41, 1.53] | 0.292 [0.232, 0.356] | -0.0163 [-0.0263, -0.00784] | 0.989 [0.982, 0.995] | -0.00138 [-0.0019, -0.00094] | 202 | 202 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | first | changed character only | 8.82 [8.56, 9.06] | 8.82 [8.56, 9.06] | 0.545 [0.486, 0.606] | 1.42e-07 [-7.95e-08, 3.77e-07] | 1 [1, 1] | 0 [0, 6.23e-08] | 202 | 202 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | middle | whole string | 1.19 [1.16, 1.24] | 1.31 [1.26, 1.35] | 0.238 [0.196, 0.279] | -0.111 [-0.128, -0.0956] | 0.915 [0.903, 0.926] | -0.0798 [-0.101, -0.0659] | 395 | 395 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | middle | changed character only | 7.62 [7.42, 7.83] | 8.21 [8, 8.45] | 0.268 [0.225, 0.312] | -0.595 [-0.688, -0.507] | 0.928 [0.917, 0.938] | -0.0707 [-0.0856, -0.0569] | 395 | 395 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | last | whole string | 1.14 [1.08, 1.2] | 1.22 [1.16, 1.29] | 0.221 [0.157, 0.286] | -0.0885 [-0.112, -0.0652] | 0.928 [0.91, 0.946] | -0.0833 [-0.104, -0.0653] | 172 | 172 | 0 | 0 / 0 |
| matched twins: the same change measured in the word and in the string | alphanumeric string | last | changed character only | 6.99 [6.68, 7.3] | 7.5 [7.18, 7.82] | 0.244 [0.179, 0.31] | -0.508 [-0.647, -0.368] | 0.932 [0.914, 0.95] | -0.077 [-0.094, -0.0611] | 172 | 172 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | all | whole string | 1.05 [1.03, 1.08] | 1.09 [1.07, 1.11] | 0.385 [0.364, 0.406] | -0.0346 [-0.0407, -0.0284] | 0.968 [0.963, 0.974] | -0.00337 [-0.00486, -0.00183] | 1880 | 1696 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | all | changed character only | 6.56 [6.45, 6.67] | 6.72 [6.61, 6.84] | 0.448 [0.427, 0.47] | -0.164 [-0.2, -0.129] | 0.976 [0.97, 0.981] | -1.06e-07 [-1.88e-07, -6e-08] | 1880 | 1696 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | first | whole string | 1.34 [1.3, 1.38] | 1.35 [1.3, 1.39] | 0.331 [0.289, 0.376] | -0.00767 [-0.0122, -0.00391] | 0.994 [0.991, 0.997] | -0.00051 [-0.000659, -0.000375] | 468 | 468 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | first | changed character only | 8.09 [7.89, 8.27] | 8.09 [7.89, 8.27] | 0.528 [0.487, 0.567] | 6.78e-08 [-7.21e-08, 2.12e-07] | 1 [1, 1] | 0 [0, 0] | 468 | 468 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | middle | whole string | 0.988 [0.963, 1.01] | 1.04 [1.01, 1.07] | 0.394 [0.363, 0.425] | -0.0505 [-0.0608, -0.041] | 0.951 [0.942, 0.96] | -0.0399 [-0.0499, -0.0278] | 981 | 981 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | middle | changed character only | 6.28 [6.13, 6.43] | 6.53 [6.37, 6.7] | 0.413 [0.381, 0.442] | -0.252 [-0.311, -0.197] | 0.961 [0.953, 0.97] | -0.0295 [-0.041, -0.0201] | 981 | 981 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | last | whole string | 0.897 [0.853, 0.94] | 0.925 [0.878, 0.971] | 0.422 [0.376, 0.465] | -0.0276 [-0.0415, -0.0136] | 0.97 [0.955, 0.985] | -0.0334 [-0.053, -0.0129] | 431 | 431 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | all | last | changed character only | 5.52 [5.29, 5.76] | 5.66 [5.41, 5.92] | 0.443 [0.397, 0.487] | -0.142 [-0.229, -0.0585] | 0.975 [0.96, 0.99] | -0.0309 [-0.0513, -0.00795] | 431 | 431 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | all | whole string | 0.867 [0.835, 0.898] | 0.855 [0.822, 0.887] | 0.518 [0.486, 0.55] | 0.0115 [0.00383, 0.0195] | 1.01 [1, 1.02] | 0.000159 [-0.000106, 0.000892] | 938 | 848 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | all | changed character only | 5.34 [5.17, 5.5] | 5.24 [5.07, 5.42] | 0.56 [0.529, 0.594] | 0.0978 [0.0498, 0.149] | 1.02 [1.01, 1.03] | 1.19e-07 [0, 2.44e-07] | 938 | 848 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | first | whole string | 1.22 [1.16, 1.29] | 1.22 [1.16, 1.29] | 0.371 [0.305, 0.436] | -0.00154 [-0.00255, -0.000745] | 0.999 [0.998, 0.999] | -0.000255 [-0.000361, -0.000107] | 224 | 224 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | first | changed character only | 7.32 [7.03, 7.61] | 7.32 [7.03, 7.61] | 0.507 [0.449, 0.563] | -5.32e-09 [-2.06e-07, 2.06e-07] | 1 [1, 1] | 0 [0, 0] | 224 | 224 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | middle | whole string | 0.788 [0.752, 0.823] | 0.781 [0.742, 0.82] | 0.539 [0.495, 0.585] | 0.00658 [-0.0065, 0.0195] | 1.01 [0.992, 1.03] | 0.0176 [-0.00225, 0.036] | 497 | 497 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | middle | changed character only | 4.98 [4.76, 5.19] | 4.9 [4.69, 5.12] | 0.549 [0.506, 0.595] | 0.0764 [-0.00349, 0.158] | 1.02 [0.999, 1.03] | 0.0211 [0.00236, 0.0381] | 497 | 497 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | last | whole string | 0.681 [0.623, 0.74] | 0.645 [0.587, 0.701] | 0.622 [0.556, 0.685] | 0.0363 [0.0211, 0.0517] | 1.06 [1.03, 1.08] | 0.0709 [0.0299, 0.102] | 217 | 217 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | ordinary word | last | changed character only | 4.12 [3.81, 4.44] | 3.88 [3.57, 4.19] | 0.641 [0.577, 0.703] | 0.248 [0.156, 0.343] | 1.06 [1.04, 1.09] | 0.073 [0.0301, 0.109] | 217 | 217 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | all | whole string | 1.24 [1.21, 1.27] | 1.32 [1.29, 1.35] | 0.253 [0.226, 0.28] | -0.0804 [-0.09, -0.0712] | 0.939 [0.932, 0.946] | -0.0393 [-0.0506, -0.0245] | 942 | 848 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | all | changed character only | 7.77 [7.63, 7.91] | 8.19 [8.05, 8.35] | 0.337 [0.308, 0.365] | -0.425 [-0.479, -0.375] | 0.948 [0.942, 0.954] | -0.0235 [-0.0374, -0.00922] | 942 | 848 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | first | whole string | 1.45 [1.39, 1.5] | 1.46 [1.4, 1.51] | 0.295 [0.238, 0.352] | -0.0133 [-0.0218, -0.00616] | 0.991 [0.985, 0.996] | -0.00121 [-0.00177, -0.000762] | 244 | 244 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | first | changed character only | 8.79 [8.56, 9.02] | 8.79 [8.56, 9.02] | 0.547 [0.493, 0.602] | 1.35e-07 [-7.25e-08, 3.39e-07] | 1 [1, 1] | 0 [0, 3.02e-08] | 244 | 244 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | middle | whole string | 1.19 [1.16, 1.23] | 1.3 [1.26, 1.34] | 0.246 [0.208, 0.283] | -0.109 [-0.124, -0.095] | 0.916 [0.906, 0.926] | -0.0764 [-0.0984, -0.0661] | 484 | 484 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | middle | changed character only | 7.61 [7.43, 7.8] | 8.2 [8.01, 8.41] | 0.273 [0.232, 0.311] | -0.589 [-0.675, -0.51] | 0.928 [0.919, 0.937] | -0.0697 [-0.0831, -0.0567] | 484 | 484 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | last | whole string | 1.12 [1.06, 1.17] | 1.21 [1.16, 1.26] | 0.22 [0.163, 0.276] | -0.0924 [-0.114, -0.0721] | 0.924 [0.907, 0.94] | -0.0854 [-0.104, -0.0701] | 214 | 214 | 0 | 0 / 0 |
| proposed design: units drawn with the same characters, matched or not | alphanumeric string | last | changed character only | 6.94 [6.67, 7.22] | 7.48 [7.2, 7.77] | 0.243 [0.184, 0.301] | -0.538 [-0.67, -0.417] | 0.928 [0.911, 0.944] | -0.077 [-0.094, -0.063] | 214 | 214 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | all | whole string | 1.14 [1.08, 1.21] | 1.2 [1.13, 1.27] | 0.357 [0.3, 0.415] | -0.0587 [-0.0777, -0.0399] | 0.951 [0.937, 0.966] | -0.0112 [-0.0374, -0.00152] | 280 | 227 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | all | changed character only | 7.42 [7.11, 7.73] | 7.74 [7.38, 8.1] | 0.42 [0.361, 0.478] | -0.323 [-0.43, -0.216] | 0.958 [0.946, 0.971] | -4.59e-07 [-0.0291, 0] | 280 | 227 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | first | whole string | 1.26 [1.11, 1.41] | 1.3 [1.14, 1.46] | 0.276 [0.164, 0.39] | -0.0356 [-0.0856, -0.00281] | 0.973 [0.935, 0.998] | -0.00072 [-0.00121, -0.000321] | 58 | 58 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | first | changed character only | 7.97 [7.2, 8.69] | 7.97 [7.2, 8.69] | 0.595 [0.482, 0.699] | 1.87e-07 [-2.34e-07, 5.53e-07] | 1 [1, 1] | 0 [0, 9.22e-08] | 58 | 58 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | middle | whole string | 1.11 [1.05, 1.18] | 1.18 [1.11, 1.26] | 0.384 [0.312, 0.46] | -0.0699 [-0.0931, -0.0456] | 0.941 [0.923, 0.961] | -0.0501 [-0.0829, -0.0242] | 172 | 172 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | middle | changed character only | 7.26 [6.91, 7.61] | 7.71 [7.31, 8.13] | 0.378 [0.306, 0.452] | -0.451 [-0.601, -0.298] | 0.941 [0.924, 0.961] | -0.0499 [-0.0748, -0.0208] | 172 | 172 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | last | whole string | 1.1 [0.975, 1.23] | 1.15 [1, 1.29] | 0.36 [0.234, 0.5] | -0.0473 [-0.0834, -0.00898] | 0.959 [0.932, 0.992] | -0.0342 [-0.0739, -0.00369] | 50 | 50 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | all | last | changed character only | 7.32 [6.59, 8.06] | 7.58 [6.7, 8.46] | 0.36 [0.234, 0.5] | -0.259 [-0.493, -0.0198] | 0.966 [0.94, 0.997] | -0.0316 [-0.0723, -0.00172] | 50 | 50 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | all | whole string | 0.886 [0.813, 0.959] | 0.869 [0.794, 0.946] | 0.606 [0.524, 0.683] | 0.017 [-0.00348, 0.0357] | 1.02 [0.996, 1.04] | 0.0101 [0.000454, 0.0242] | 142 | 117 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | all | changed character only | 5.64 [5.28, 6] | 5.51 [5.13, 5.87] | 0.665 [0.586, 0.742] | 0.137 [0.0196, 0.253] | 1.02 [1, 1.05] | 0.0109 [2.06e-07, 0.0253] | 142 | 117 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | first | whole string | 1.01 [0.794, 1.23] | 1.02 [0.794, 1.23] | 0.367 [0.2, 0.542] | -0.000603 [-0.00175, 0.000405] | 0.999 [0.998, 1] | -0.000145 [-0.000524, 0.000104] | 30 | 30 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | first | changed character only | 6.23 [5.12, 7.27] | 6.23 [5.12, 7.27] | 0.65 [0.5, 0.792] | 4.09e-07 [-9.76e-08, 8.92e-07] | 1 [1, 1] | 7.64e-08 [0, 1.72e-07] | 30 | 30 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | middle | whole string | 0.867 [0.79, 0.946] | 0.85 [0.767, 0.932] | 0.663 [0.558, 0.758] | 0.0168 [-0.0115, 0.0444] | 1.02 [0.987, 1.05] | 0.0245 [0.0116, 0.0646] | 89 | 89 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | middle | changed character only | 5.59 [5.15, 6.03] | 5.47 [5.03, 5.91] | 0.663 [0.56, 0.76] | 0.122 [-0.051, 0.287] | 1.02 [0.991, 1.05] | 0.0267 [0.0124, 0.0651] | 89 | 89 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | last | whole string | 0.795 [0.649, 0.958] | 0.754 [0.592, 0.942] | 0.696 [0.5, 0.87] | 0.041 [-0.0104, 0.0861] | 1.05 [0.987, 1.13] | 0.0646 [0.00032, 0.165] | 23 | 23 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | ordinary word | last | changed character only | 5.08 [4.24, 6.02] | 4.71 [3.84, 5.65] | 0.696 [0.5, 0.87] | 0.373 [0.127, 0.626] | 1.08 [1.02, 1.15] | 0.0825 [0.00153, 0.175] | 23 | 23 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | all | whole string | 1.4 [1.32, 1.49] | 1.54 [1.46, 1.63] | 0.101 [0.055, 0.152] | -0.137 [-0.166, -0.11] | 0.911 [0.894, 0.928] | -0.0829 [-0.0961, -0.0601] | 138 | 110 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | all | changed character only | 9.24 [9.02, 9.49] | 10 [9.81, 10.3] | 0.167 [0.11, 0.227] | -0.797 [-0.926, -0.661] | 0.921 [0.908, 0.934] | -0.0729 [-0.0874, -0.0548] | 138 | 110 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | first | whole string | 1.53 [1.36, 1.73] | 1.6 [1.42, 1.79] | 0.179 [0.0435, 0.333] | -0.0732 [-0.178, -0.00556] | 0.954 [0.893, 0.997] | -0.00163 [-0.00385, -0.000851] | 28 | 28 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | first | changed character only | 9.83 [9.34, 10.3] | 9.83 [9.34, 10.3] | 0.536 [0.379, 0.686] | -5.11e-08 [-7.45e-07, 5.2e-07] | 1 [1, 1] | 0 [0, 6.27e-08] | 28 | 28 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | middle | whole string | 1.37 [1.29, 1.46] | 1.53 [1.45, 1.62] | 0.0843 [0.0312, 0.149] | -0.163 [-0.19, -0.135] | 0.894 [0.876, 0.912] | -0.0982 [-0.129, -0.0882] | 83 | 83 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | middle | changed character only | 9.04 [8.77, 9.33] | 10.1 [9.87, 10.4] | 0.0723 [0.0233, 0.133] | -1.07 [-1.24, -0.886] | 0.895 [0.877, 0.912] | -0.0966 [-0.125, -0.0823] | 83 | 83 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | last | whole string | 1.36 [1.24, 1.49] | 1.48 [1.36, 1.61] | 0.0741 [0, 0.195] | -0.122 [-0.154, -0.0893] | 0.917 [0.896, 0.94] | -0.0834 [-0.11, -0.0648] | 27 | 27 | 0 | 0 / 0 |
| proposed design: units drawn with digit changes in the string | alphanumeric string | last | changed character only | 9.22 [8.78, 9.72] | 10 [9.54, 10.6] | 0.0741 [0, 0.195] | -0.798 [-1.03, -0.571] | 0.92 [0.899, 0.942] | -0.0794 [-0.109, -0.0548] | 27 | 27 | 0 | 0 / 0 |

### Ordinary word against its alphanumeric twin

Only twins of which both sides were measured: same unit, index, original and new character (hence no digit changes). The bootstrap draws matched units; each has two reference images.

| position | cross-entropy of | rise | mean, word | mean, string | probability word above string | difference of means | ratio of means | median log-ratio | pairs | matched units | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | whole string | context-free | 0.882 [0.849, 0.916] | 1.25 [1.22, 1.28] | 0.143 [0.119, 0.168] | -0.368 [-0.393, -0.344] | 0.706 [0.686, 0.725] | -0.345 [-0.392, -0.318] | 769 | 703 (1406 images) | 0 | 0 / 0 |
| all | whole string | teacher-forced | 0.87 [0.836, 0.904] | 1.33 [1.3, 1.37] | 0.112 [0.0896, 0.134] | -0.462 [-0.491, -0.434] | 0.653 [0.633, 0.673] | -0.438 [-0.488, -0.396] | 769 | 703 (1406 images) | 0 | 0 / 0 |
| all | whole string | context-free minus teacher-forced | 0.0129 [0.00491, 0.0206] | -0.0812 [-0.0915, -0.071] | 0.73 [0.697, 0.764] | 0.0942 [0.0817, 0.107] | – [–, –] | 0.144 [-0.237, 0.374] | 769 | 703 (1406 images) | 654 | 0 / 2000 |
| all | changed character only | context-free | 5.45 [5.25, 5.63] | 7.79 [7.65, 7.94] | 0.137 [0.113, 0.161] | -2.34 [-2.5, -2.19] | 0.699 [0.68, 0.719] | -0.344 [-0.391, -0.319] | 769 | 703 (1406 images) | 0 | 0 / 0 |
| all | changed character only | teacher-forced | 5.35 [5.16, 5.54] | 8.21 [8.06, 8.36] | 0.118 [0.0959, 0.142] | -2.86 [-3.03, -2.67] | 0.652 [0.632, 0.673] | -0.42 [-0.465, -0.389] | 769 | 703 (1406 images) | 0 | 0 / 0 |
| all | changed character only | context-free minus teacher-forced | 0.0973 [0.046, 0.146] | -0.419 [-0.477, -0.359] | 0.668 [0.635, 0.702] | 0.516 [0.443, 0.591] | – [–, –] | 0.0956 [0, 0.303] | 769 | 703 (1406 images) | 637 | 0 / 2000 |
| first | whole string | context-free | 1.22 [1.16, 1.29] | 1.46 [1.4, 1.52] | 0.233 [0.173, 0.294] | -0.237 [-0.283, -0.194] | 0.838 [0.808, 0.866] | -0.16 [-0.196, -0.123] | 202 | 202 (404 images) | 0 | 0 / 0 |
| first | whole string | teacher-forced | 1.22 [1.16, 1.29] | 1.47 [1.42, 1.54] | 0.218 [0.161, 0.276] | -0.251 [-0.297, -0.209] | 0.83 [0.8, 0.857] | -0.183 [-0.222, -0.131] | 202 | 202 (404 images) | 0 | 0 / 0 |
| first | whole string | context-free minus teacher-forced | -0.00142 [-0.00257, -0.000658] | -0.0163 [-0.0258, -0.00855] | 0.668 [0.603, 0.735] | 0.0149 [0.00742, 0.0241] | – [–, –] | -0.281 [-1.16, 0.223] | 202 | 202 (404 images) | 170 | 0 / 2000 |
| first | changed character only | context-free | 7.35 [7.05, 7.66] | 8.82 [8.58, 9.06] | 0.233 [0.175, 0.293] | -1.47 [-1.76, -1.2] | 0.833 [0.802, 0.863] | -0.16 [-0.196, -0.119] | 202 | 202 (404 images) | 0 | 0 / 0 |
| first | changed character only | teacher-forced | 7.35 [7.05, 7.66] | 8.82 [8.58, 9.06] | 0.233 [0.175, 0.293] | -1.47 [-1.76, -1.2] | 0.833 [0.802, 0.863] | -0.16 [-0.196, -0.119] | 202 | 202 (404 images) | 0 | 0 / 0 |
| first | changed character only | context-free minus teacher-forced | -1.42e-08 [-2.3e-07, 2.03e-07] | 1.42e-07 [-9.44e-08, 3.64e-07] | 0.49 [0.426, 0.559] | -1.56e-07 [-4.51e-07, 1.72e-07] | -0.1 [-4.85, 2.96] | 0 [-0.405, 0] | 202 | 202 (404 images) | 164 | 0 / 252 |
| middle | whole string | context-free | 0.798 [0.757, 0.838] | 1.19 [1.16, 1.23] | 0.144 [0.111, 0.178] | -0.396 [-0.435, -0.359] | 0.668 [0.641, 0.696] | -0.417 [-0.46, -0.359] | 395 | 395 (790 images) | 0 | 0 / 0 |
| middle | whole string | teacher-forced | 0.79 [0.748, 0.831] | 1.31 [1.26, 1.35] | 0.0962 [0.0691, 0.127] | -0.516 [-0.557, -0.476] | 0.605 [0.577, 0.631] | -0.522 [-0.576, -0.467] | 395 | 395 (790 images) | 0 | 0 / 0 |
| middle | whole string | context-free minus teacher-forced | 0.00868 [-0.00447, 0.0217] | -0.111 [-0.127, -0.0952] | 0.727 [0.682, 0.77] | 0.12 [0.099, 0.14] | – [–, –] | 0.499 [-0.00275, 1.08] | 395 | 395 (790 images) | 345 | 0 / 2000 |
| middle | changed character only | context-free | 5.06 [4.82, 5.29] | 7.62 [7.4, 7.81] | 0.134 [0.102, 0.168] | -2.55 [-2.78, -2.33] | 0.665 [0.638, 0.693] | -0.42 [-0.461, -0.362] | 395 | 395 (790 images) | 0 | 0 / 0 |
| middle | changed character only | teacher-forced | 4.99 [4.74, 5.22] | 8.21 [7.98, 8.41] | 0.101 [0.0735, 0.132] | -3.22 [-3.46, -2.98] | 0.608 [0.582, 0.634] | -0.513 [-0.562, -0.455] | 395 | 395 (790 images) | 0 | 0 / 0 |
| middle | changed character only | context-free minus teacher-forced | 0.0742 [-0.0125, 0.159] | -0.595 [-0.682, -0.503] | 0.696 [0.65, 0.742] | 0.669 [0.548, 0.791] | – [–, –] | 0.254 [-0.0881, 0.996] | 395 | 395 (790 images) | 337 | 0 / 2000 |
| last | whole string | context-free | 0.677 [0.616, 0.739] | 1.14 [1.08, 1.2] | 0.0349 [0.011, 0.0636] | -0.458 [-0.506, -0.414] | 0.596 [0.557, 0.634] | -0.546 [-0.624, -0.469] | 172 | 172 (344 images) | 0 | 0 / 0 |
| last | whole string | teacher-forced | 0.637 [0.578, 0.698] | 1.22 [1.16, 1.29] | 0.0233 [0.0054, 0.0482] | -0.586 [-0.639, -0.537] | 0.521 [0.481, 0.558] | -0.722 [-0.805, -0.621] | 172 | 172 (344 images) | 0 | 0 / 0 |
| last | whole string | context-free minus teacher-forced | 0.0395 [0.0216, 0.056] | -0.0885 [-0.112, -0.0649] | 0.808 [0.749, 0.866] | 0.128 [0.104, 0.153] | – [–, –] | 0.0956 [-0.401, 0.401] | 172 | 172 (344 images) | 139 | 0 / 2000 |
| last | changed character only | context-free | 4.11 [3.77, 4.46] | 6.99 [6.68, 7.29] | 0.0291 [0.00592, 0.0562] | -2.88 [-3.15, -2.62] | 0.588 [0.549, 0.626] | -0.55 [-0.632, -0.473] | 172 | 172 (344 images) | 0 | 0 / 0 |
| last | changed character only | teacher-forced | 3.84 [3.52, 4.18] | 7.5 [7.18, 7.81] | 0.0233 [0.0054, 0.0482] | -3.65 [-3.96, -3.36] | 0.512 [0.474, 0.548] | -0.736 [-0.815, -0.63] | 172 | 172 (344 images) | 0 | 0 / 0 |
| last | changed character only | context-free minus teacher-forced | 0.265 [0.157, 0.365] | -0.508 [-0.648, -0.365] | 0.814 [0.754, 0.871] | 0.773 [0.62, 0.915] | – [–, –] | 0.139 [-0.1, 0.605] | 172 | 172 (344 images) | 136 | 0 / 2000 |

## HaarDISTS components, all groups (splits: `haardists_components.csv`)

| component | part | in total | family | harmless_type | mean, changing | mean, harmless | probability changing above harmless | difference of means | ratio of means | median log-ratio | pairs | references | left out of the log-ratio | replicates: empty / denominator ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw_rgb | texture | yes | strictly matched | dashed stroke weight | 3.13e-11 [2.52e-11, 3.83e-11] | 1.2e-10 [9.75e-11, 1.46e-10] | 0.223 [0.21, 0.237] | -8.89e-11 [-1.07e-10, -7.17e-11] | 0.261 [0.237, 0.281] | -0.956 [-1.02, -0.916] | 2160 | 1923 | 1166 | 0 / 0 |
| raw_rgb | structure | yes | strictly matched | dashed stroke weight | 3.56e-06 [3.38e-06, 3.73e-06] | 3.56e-06 [3.39e-06, 3.73e-06] | 0.541 [0.518, 0.565] | -9.15e-09 [-1.58e-08, -2.14e-09] | 0.997 [0.996, 0.999] | 0.000453 [0.000246, 0.0007] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | texture | yes | strictly matched | dashed stroke weight | 1.79e-06 [1.66e-06, 1.92e-06] | 8.1e-06 [7.59e-06, 8.59e-06] | 0.0273 [0.0195, 0.0347] | -6.3e-06 [-6.73e-06, -5.88e-06] | 0.222 [0.21, 0.234] | -1.32 [-1.36, -1.28] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | structure | yes | strictly matched | dashed stroke weight | 0.000244 [0.000233, 0.000253] | 0.000423 [0.000407, 0.00044] | 0.0639 [0.0531, 0.0741] | -0.000179 [-0.000188, -0.000171] | 0.577 [0.565, 0.587] | -0.565 [-0.579, -0.549] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | texture | yes | strictly matched | dashed stroke weight | 2.22e-06 [2.08e-06, 2.36e-06] | 1.06e-05 [9.92e-06, 1.12e-05] | 0.0968 [0.0848, 0.11] | -8.36e-06 [-8.92e-06, -7.84e-06] | 0.21 [0.201, 0.22] | -1.07 [-1.11, -1.03] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | structure | yes | strictly matched | dashed stroke weight | 0.000385 [0.000368, 0.000397] | 0.000517 [0.000497, 0.000537] | 0.289 [0.27, 0.308] | -0.000132 [-0.000145, -0.000121] | 0.744 [0.727, 0.76] | -0.199 [-0.217, -0.185] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | texture | yes | strictly matched | dashed stroke weight | 1.58e-06 [1.47e-06, 1.67e-06] | 3.75e-06 [3.35e-06, 4.21e-06] | 0.329 [0.311, 0.349] | -2.18e-06 [-2.63e-06, -1.81e-06] | 0.42 [0.378, 0.463] | -0.432 [-0.489, -0.38] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | structure | yes | strictly matched | dashed stroke weight | 0.000118 [0.000109, 0.000125] | 0.000189 [0.000175, 0.000206] | 0.367 [0.347, 0.387] | -7.15e-05 [-8.72e-05, -5.85e-05] | 0.622 [0.575, 0.67] | -0.35 [-0.395, -0.301] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | strictly matched | dashed stroke weight | 5.74e-07 [5.31e-07, 6.15e-07] | 2.63e-06 [2.47e-06, 2.79e-06] | 0.0208 [0.0144, 0.0274] | -2.06e-06 [-2.19e-06, -1.92e-06] | 0.218 [0.207, 0.231] | -1.34 [-1.38, -1.3] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | strictly matched | dashed stroke weight | 7.03e-05 [6.71e-05, 7.32e-05] | 0.000148 [0.000142, 0.000154] | 0.038 [0.0298, 0.0467] | -7.72e-05 [-8.11e-05, -7.37e-05] | 0.477 [0.468, 0.486] | -0.719 [-0.735, -0.701] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | strictly matched | dashed stroke weight | 1.55e-05 [1.41e-05, 1.69e-05] | 1.83e-05 [1.71e-05, 1.95e-05] | 0.211 [0.195, 0.228] | -2.77e-06 [-4.06e-06, -1.54e-06] | 0.849 [0.783, 0.916] | -0.6 [-0.631, -0.576] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | strictly matched | dashed stroke weight | 0.000108 [0.000105, 0.000111] | 0.000161 [0.000157, 0.000165] | 0.153 [0.138, 0.17] | -5.29e-05 [-5.56e-05, -4.98e-05] | 0.672 [0.657, 0.689] | -0.451 [-0.47, -0.431] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | strictly matched | dashed stroke weight | 7.22e-07 [6.76e-07, 7.67e-07] | 3.41e-06 [3.2e-06, 3.61e-06] | 0.106 [0.094, 0.12] | -2.69e-06 [-2.87e-06, -2.52e-06] | 0.212 [0.202, 0.222] | -1.02 [-1.08, -0.976] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | strictly matched | dashed stroke weight | 0.000112 [0.000107, 0.000116] | 0.000164 [0.000157, 0.000171] | 0.248 [0.23, 0.265] | -5.19e-05 [-5.57e-05, -4.81e-05] | 0.684 [0.668, 0.698] | -0.261 [-0.285, -0.237] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | strictly matched | dashed stroke weight | 3.3e-05 [3.03e-05, 3.54e-05] | 3.79e-05 [3.56e-05, 4.04e-05] | 0.376 [0.358, 0.395] | -4.84e-06 [-7.17e-06, -2.49e-06] | 0.872 [0.817, 0.931] | -0.182 [-0.218, -0.149] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | strictly matched | dashed stroke weight | 0.000311 [0.000302, 0.00032] | 0.000378 [0.000367, 0.000389] | 0.388 [0.369, 0.406] | -6.76e-05 [-7.53e-05, -5.9e-05] | 0.821 [0.803, 0.841] | -0.133 [-0.161, -0.106] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | strictly matched | dashed stroke weight | 6.34e-07 [5.9e-07, 6.72e-07] | 1.33e-06 [1.21e-06, 1.46e-06] | 0.326 [0.307, 0.345] | -6.97e-07 [-8.09e-07, -5.98e-07] | 0.476 [0.441, 0.514] | -0.427 [-0.484, -0.387] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | strictly matched | dashed stroke weight | 2.82e-05 [2.63e-05, 2.99e-05] | 4.26e-05 [3.99e-05, 4.59e-05] | 0.368 [0.348, 0.389] | -1.44e-05 [-1.73e-05, -1.19e-05] | 0.662 [0.617, 0.705] | -0.332 [-0.383, -0.276] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | strictly matched | dashed stroke weight | 1.98e-05 [1.82e-05, 2.12e-05] | 2.68e-05 [2.5e-05, 2.89e-05] | 0.381 [0.363, 0.401] | -6.97e-06 [-8.89e-06, -5.04e-06] | 0.74 [0.681, 0.804] | -0.306 [-0.358, -0.246] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | strictly matched | dashed stroke weight | 0.000906 [0.000847, 0.000955] | 0.00113 [0.00106, 0.0012] | 0.4 [0.383, 0.421] | -0.000227 [-0.000296, -0.00016] | 0.8 [0.749, 0.854] | -0.266 [-0.314, -0.207] | 2160 | 1923 | 0 | 0 / 0 |
| raw_rgb | texture | yes | strictly matched | ink intensity | 3.13e-11 [2.52e-11, 3.83e-11] | 2.14e-10 [1.75e-10, 2.55e-10] | 0.153 [0.142, 0.167] | -1.82e-10 [-2.16e-10, -1.5e-10] | 0.147 [0.138, 0.158] | -1.59 [-1.61, -1.54] | 2160 | 1923 | 1141 | 0 / 0 |
| raw_rgb | structure | yes | strictly matched | ink intensity | 3.56e-06 [3.38e-06, 3.73e-06] | 3.68e-06 [3.49e-06, 3.87e-06] | 0.377 [0.355, 0.401] | -1.26e-07 [-1.55e-07, -9.63e-08] | 0.966 [0.958, 0.974] | -0.00351 [-0.00497, -0.00248] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | texture | yes | strictly matched | ink intensity | 1.79e-06 [1.66e-06, 1.92e-06] | 3.31e-06 [3.05e-06, 3.56e-06] | 0.13 [0.114, 0.144] | -1.51e-06 [-1.69e-06, -1.31e-06] | 0.543 [0.515, 0.577] | -0.769 [-0.803, -0.731] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | structure | yes | strictly matched | ink intensity | 0.000244 [0.000233, 0.000253] | 0.000116 [0.00011, 0.000121] | 0.934 [0.923, 0.945] | 0.000128 [0.000121, 0.000134] | 2.1 [2.05, 2.16] | 0.699 [0.68, 0.727] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | texture | yes | strictly matched | ink intensity | 2.22e-06 [2.08e-06, 2.36e-06] | 2.68e-06 [2.46e-06, 2.92e-06] | 0.681 [0.662, 0.701] | -4.53e-07 [-6.15e-07, -3.01e-07] | 0.831 [0.786, 0.881] | 0.373 [0.332, 0.41] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | structure | yes | strictly matched | ink intensity | 0.000385 [0.000368, 0.000397] | 0.000118 [0.000113, 0.000123] | 0.988 [0.984, 0.993] | 0.000267 [0.000255, 0.000277] | 3.26 [3.16, 3.37] | 1.2 [1.18, 1.22] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | texture | yes | strictly matched | ink intensity | 1.58e-06 [1.47e-06, 1.67e-06] | 1.02e-06 [9.64e-07, 1.08e-06] | 0.582 [0.562, 0.603] | 5.56e-07 [4.6e-07, 6.47e-07] | 1.54 [1.44, 1.64] | 0.206 [0.15, 0.256] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | structure | yes | strictly matched | ink intensity | 0.000118 [0.000109, 0.000125] | 6.5e-05 [6.2e-05, 6.8e-05] | 0.587 [0.567, 0.607] | 5.26e-05 [4.59e-05, 5.92e-05] | 1.81 [1.7, 1.92] | 0.192 [0.146, 0.236] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | strictly matched | ink intensity | 5.74e-07 [5.31e-07, 6.15e-07] | 1e-06 [9.3e-07, 1.08e-06] | 0.276 [0.256, 0.294] | -4.28e-07 [-4.82e-07, -3.72e-07] | 0.573 [0.543, 0.607] | -0.409 [-0.444, -0.374] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | strictly matched | ink intensity | 7.03e-05 [6.71e-05, 7.32e-05] | 3.55e-05 [3.38e-05, 3.72e-05] | 0.943 [0.933, 0.952] | 3.49e-05 [3.29e-05, 3.66e-05] | 1.98 [1.93, 2.04] | 0.647 [0.623, 0.669] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | strictly matched | ink intensity | 1.55e-05 [1.41e-05, 1.69e-05] | 5.27e-06 [4.89e-06, 5.64e-06] | 0.797 [0.778, 0.814] | 1.03e-05 [9.08e-06, 1.15e-05] | 2.95 [2.71, 3.21] | 0.56 [0.521, 0.595] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | strictly matched | ink intensity | 0.000108 [0.000105, 0.000111] | 3.99e-05 [3.86e-05, 4.12e-05] | 0.984 [0.978, 0.989] | 6.85e-05 [6.6e-05, 7.11e-05] | 2.72 [2.65, 2.8] | 0.954 [0.934, 0.976] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | strictly matched | ink intensity | 7.22e-07 [6.76e-07, 7.67e-07] | 8.37e-07 [7.68e-07, 9.12e-07] | 0.712 [0.692, 0.732] | -1.15e-07 [-1.64e-07, -6.74e-08] | 0.863 [0.816, 0.914] | 0.47 [0.429, 0.515] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | strictly matched | ink intensity | 0.000112 [0.000107, 0.000116] | 3.4e-05 [3.24e-05, 3.57e-05] | 0.988 [0.984, 0.993] | 7.82e-05 [7.46e-05, 8.13e-05] | 3.3 [3.2, 3.4] | 1.2 [1.17, 1.23] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | strictly matched | ink intensity | 3.3e-05 [3.03e-05, 3.54e-05] | 8.46e-06 [7.79e-06, 9.12e-06] | 0.975 [0.968, 0.982] | 2.46e-05 [2.23e-05, 2.66e-05] | 3.91 [3.65, 4.2] | 1.29 [1.26, 1.32] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | strictly matched | ink intensity | 0.000311 [0.000302, 0.00032] | 7.84e-05 [7.54e-05, 8.13e-05] | 0.995 [0.992, 0.998] | 0.000232 [0.000225, 0.00024] | 3.96 [3.85, 4.09] | 1.36 [1.34, 1.38] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | strictly matched | ink intensity | 6.34e-07 [5.9e-07, 6.72e-07] | 4e-07 [3.78e-07, 4.2e-07] | 0.591 [0.57, 0.612] | 2.34e-07 [1.99e-07, 2.68e-07] | 1.58 [1.49, 1.67] | 0.202 [0.153, 0.264] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | strictly matched | ink intensity | 2.82e-05 [2.63e-05, 2.99e-05] | 1.55e-05 [1.48e-05, 1.62e-05] | 0.585 [0.565, 0.604] | 1.27e-05 [1.11e-05, 1.44e-05] | 1.82 [1.7, 1.94] | 0.203 [0.148, 0.262] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | strictly matched | ink intensity | 1.98e-05 [1.82e-05, 2.12e-05] | 1.14e-05 [1.07e-05, 1.22e-05] | 0.582 [0.561, 0.601] | 8.4e-06 [7.01e-06, 9.82e-06] | 1.73 [1.61, 1.87] | 0.2 [0.161, 0.249] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | strictly matched | ink intensity | 0.000906 [0.000847, 0.000955] | 0.000548 [0.000518, 0.000576] | 0.579 [0.559, 0.599] | 0.000358 [0.000306, 0.000405] | 1.65 [1.56, 1.76] | 0.199 [0.154, 0.237] | 2160 | 1923 | 0 | 0 / 0 |
| raw_rgb | texture | yes | strictly matched | spot shading | 3.13e-11 [2.52e-11, 3.83e-11] | 8.5e-11 [6.89e-11, 1.03e-10] | 0.268 [0.253, 0.285] | -5.36e-11 [-6.45e-11, -4.34e-11] | 0.369 [0.335, 0.397] | -0.693 [-0.693, -0.693] | 2160 | 1923 | 1217 | 0 / 0 |
| raw_rgb | structure | yes | strictly matched | spot shading | 3.56e-06 [3.38e-06, 3.73e-06] | 3.48e-06 [3.31e-06, 3.65e-06] | 0.726 [0.706, 0.744] | 7.16e-08 [6.45e-08, 7.82e-08] | 1.02 [1.02, 1.02] | 0.00276 [0.00239, 0.00318] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | texture | yes | strictly matched | spot shading | 1.79e-06 [1.66e-06, 1.92e-06] | 2.11e-06 [1.98e-06, 2.25e-06] | 0.344 [0.324, 0.363] | -3.15e-07 [-4.26e-07, -2.02e-07] | 0.851 [0.8, 0.902] | -0.308 [-0.338, -0.264] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | structure | yes | strictly matched | spot shading | 0.000244 [0.000233, 0.000253] | 0.00033 [0.000316, 0.000344] | 0.35 [0.332, 0.37] | -8.65e-05 [-9.49e-05, -7.73e-05] | 0.738 [0.719, 0.76] | -0.217 [-0.253, -0.182] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | texture | yes | strictly matched | spot shading | 2.22e-06 [2.08e-06, 2.36e-06] | 3.98e-06 [3.71e-06, 4.22e-06] | 0.223 [0.205, 0.239] | -1.76e-06 [-1.91e-06, -1.58e-06] | 0.559 [0.532, 0.586] | -0.519 [-0.552, -0.483] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | structure | yes | strictly matched | spot shading | 0.000385 [0.000368, 0.000397] | 0.000676 [0.000647, 0.000703] | 0.22 [0.203, 0.236] | -0.000291 [-0.000311, -0.000269] | 0.569 [0.553, 0.588] | -0.472 [-0.504, -0.436] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | texture | yes | strictly matched | spot shading | 1.58e-06 [1.47e-06, 1.67e-06] | 1.6e-05 [1.44e-05, 1.74e-05] | 0.125 [0.111, 0.138] | -1.44e-05 [-1.59e-05, -1.28e-05] | 0.0986 [0.0891, 0.11] | -1.39 [-1.46, -1.32] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | structure | yes | strictly matched | spot shading | 0.000118 [0.000109, 0.000125] | 0.000756 [0.000703, 0.000804] | 0.121 [0.109, 0.135] | -0.000638 [-0.000686, -0.000586] | 0.156 [0.144, 0.169] | -1.48 [-1.56, -1.41] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | strictly matched | spot shading | 5.74e-07 [5.31e-07, 6.15e-07] | 6.22e-07 [5.83e-07, 6.65e-07] | 0.356 [0.337, 0.375] | -4.84e-08 [-8.25e-08, -1.18e-08] | 0.922 [0.867, 0.98] | -0.239 [-0.269, -0.213] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | strictly matched | spot shading | 7.03e-05 [6.71e-05, 7.32e-05] | 9.54e-05 [9.08e-05, 9.94e-05] | 0.287 [0.268, 0.305] | -2.5e-05 [-2.72e-05, -2.28e-05] | 0.737 [0.72, 0.756] | -0.258 [-0.281, -0.237] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | strictly matched | spot shading | 1.55e-05 [1.41e-05, 1.69e-05] | 3.73e-05 [3.43e-05, 4.02e-05] | 0.373 [0.353, 0.394] | -2.18e-05 [-2.44e-05, -1.91e-05] | 0.417 [0.382, 0.456] | -0.29 [-0.33, -0.251] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | strictly matched | spot shading | 0.000108 [0.000105, 0.000111] | 0.000128 [0.000123, 0.000133] | 0.45 [0.432, 0.468] | -1.94e-05 [-2.37e-05, -1.45e-05] | 0.848 [0.818, 0.882] | -0.0769 [-0.113, -0.0502] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | strictly matched | spot shading | 7.22e-07 [6.76e-07, 7.67e-07] | 1.22e-06 [1.14e-06, 1.29e-06] | 0.23 [0.211, 0.248] | -5.01e-07 [-5.5e-07, -4.49e-07] | 0.59 [0.564, 0.619] | -0.474 [-0.507, -0.441] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | strictly matched | spot shading | 0.000112 [0.000107, 0.000116] | 0.000187 [0.000178, 0.000194] | 0.212 [0.196, 0.228] | -7.43e-05 [-7.93e-05, -6.85e-05] | 0.602 [0.586, 0.62] | -0.438 [-0.462, -0.414] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | strictly matched | spot shading | 3.3e-05 [3.03e-05, 3.54e-05] | 8.43e-05 [7.75e-05, 9.12e-05] | 0.281 [0.265, 0.3] | -5.13e-05 [-5.71e-05, -4.48e-05] | 0.392 [0.363, 0.429] | -0.44 [-0.471, -0.392] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | strictly matched | spot shading | 0.000311 [0.000302, 0.00032] | 0.000457 [0.00044, 0.000474] | 0.297 [0.281, 0.317] | -0.000147 [-0.000161, -0.00013] | 0.68 [0.658, 0.705] | -0.302 [-0.338, -0.281] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | strictly matched | spot shading | 6.34e-07 [5.9e-07, 6.72e-07] | 4.67e-06 [4.28e-06, 5.02e-06] | 0.121 [0.108, 0.135] | -4.04e-06 [-4.39e-06, -3.64e-06] | 0.136 [0.124, 0.149] | -1.37 [-1.43, -1.3] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | strictly matched | spot shading | 2.82e-05 [2.63e-05, 2.99e-05] | 0.00016 [0.000149, 0.000168] | 0.119 [0.108, 0.131] | -0.000132 [-0.00014, -0.000122] | 0.177 [0.164, 0.19] | -1.47 [-1.54, -1.38] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | strictly matched | spot shading | 1.98e-05 [1.82e-05, 2.12e-05] | 8.03e-05 [7.52e-05, 8.47e-05] | 0.141 [0.129, 0.155] | -6.05e-05 [-6.46e-05, -5.56e-05] | 0.247 [0.228, 0.267] | -1.33 [-1.39, -1.24] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | strictly matched | spot shading | 0.000906 [0.000847, 0.000955] | 0.003 [0.00286, 0.00313] | 0.142 [0.129, 0.156] | -0.0021 [-0.00221, -0.00196] | 0.302 [0.284, 0.321] | -1.27 [-1.33, -1.18] | 2160 | 1923 | 0 | 0 / 0 |
| raw_rgb | texture | yes | strictly matched | spot shading, without spots in the ink colour | 2.39e-12 [1.08e-12, 3.91e-12] | 1.04e-11 [7.21e-12, 1.42e-11] | 0.377 [0.333, 0.425] | -7.97e-12 [-1.11e-11, -5.36e-12] | 0.231 [0.131, 0.341] | -0.429 [-0.693, 0] | 354 | 329 | 270 | 0 / 0 |
| raw_rgb | structure | yes | strictly matched | spot shading, without spots in the ink colour | 4.63e-06 [4.16e-06, 5.05e-06] | 4.54e-06 [4.08e-06, 4.95e-06] | 0.77 [0.722, 0.811] | 8.97e-08 [7.29e-08, 1.07e-07] | 1.02 [1.02, 1.02] | 0.00746 [0.00501, 0.00977] | 354 | 329 | 0 | 0 / 0 |
| raw_l0 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 2.42e-06 [2.06e-06, 2.77e-06] | 3.24e-06 [2.84e-06, 3.7e-06] | 0.314 [0.261, 0.366] | -8.29e-07 [-1.21e-06, -4.86e-07] | 0.744 [0.654, 0.841] | -0.46 [-0.588, -0.331] | 354 | 329 | 0 | 0 / 0 |
| raw_l0 | structure | yes | strictly matched | spot shading, without spots in the ink colour | 0.00028 [0.000251, 0.000309] | 0.000457 [0.000413, 0.000491] | 0.243 [0.203, 0.289] | -0.000176 [-0.000199, -0.000147] | 0.614 [0.574, 0.662] | -0.444 [-0.519, -0.351] | 354 | 329 | 0 | 0 / 0 |
| raw_l1 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 2.85e-06 [2.44e-06, 3.28e-06] | 7.15e-06 [6.28e-06, 7.96e-06] | 0.116 [0.0812, 0.152] | -4.3e-06 [-4.93e-06, -3.65e-06] | 0.399 [0.356, 0.447] | -0.887 [-0.984, -0.771] | 354 | 329 | 0 | 0 / 0 |
| raw_l1 | structure | yes | strictly matched | spot shading, without spots in the ink colour | 0.000419 [0.000379, 0.000457] | 0.000995 [0.0009, 0.00107] | 0.127 [0.096, 0.164] | -0.000575 [-0.000636, -0.000508] | 0.422 [0.395, 0.456] | -0.816 [-0.881, -0.735] | 354 | 329 | 0 | 0 / 0 |
| raw_l2 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 1.6e-06 [1.35e-06, 1.87e-06] | 5.04e-05 [4.25e-05, 5.76e-05] | 0.065 [0.0436, 0.0925] | -4.88e-05 [-5.59e-05, -4.11e-05] | 0.0318 [0.0263, 0.0389] | -3 [-3.18, -2.73] | 354 | 329 | 0 | 0 / 0 |
| raw_l2 | structure | yes | strictly matched | spot shading, without spots in the ink colour | 0.000122 [9.84e-05, 0.000148] | 0.00177 [0.00155, 0.00198] | 0.0537 [0.0329, 0.0788] | -0.00165 [-0.00186, -0.00144] | 0.0689 [0.0561, 0.0848] | -2.52 [-2.76, -2.35] | 354 | 329 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 7.77e-07 [6.61e-07, 8.93e-07] | 9.74e-07 [8.53e-07, 1.12e-06] | 0.299 [0.252, 0.351] | -1.98e-07 [-3.24e-07, -8.98e-08] | 0.797 [0.699, 0.9] | -0.4 [-0.503, -0.29] | 354 | 329 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | strictly matched | spot shading, without spots in the ink colour | 8.21e-05 [7.39e-05, 9.05e-05] | 0.000132 [0.00012, 0.000142] | 0.215 [0.172, 0.261] | -4.97e-05 [-5.56e-05, -4.26e-05] | 0.623 [0.587, 0.666] | -0.461 [-0.555, -0.399] | 354 | 329 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 1.64e-05 [1.26e-05, 2.05e-05] | 4.49e-05 [3.77e-05, 5.12e-05] | 0.322 [0.276, 0.372] | -2.85e-05 [-3.53e-05, -2.23e-05] | 0.365 [0.291, 0.456] | -0.587 [-0.819, -0.391] | 354 | 329 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | strictly matched | spot shading, without spots in the ink colour | 0.0001 [9.04e-05, 0.00011] | 0.000142 [0.000128, 0.000154] | 0.35 [0.304, 0.402] | -4.15e-05 [-5.27e-05, -2.97e-05] | 0.707 [0.649, 0.773] | -0.277 [-0.382, -0.166] | 354 | 329 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 9.21e-07 [7.88e-07, 1.06e-06] | 2.19e-06 [1.93e-06, 2.44e-06] | 0.124 [0.0899, 0.163] | -1.27e-06 [-1.45e-06, -1.08e-06] | 0.421 [0.377, 0.471] | -0.854 [-0.945, -0.75] | 354 | 329 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | strictly matched | spot shading, without spots in the ink colour | 0.000124 [0.000112, 0.000135] | 0.000275 [0.000249, 0.000296] | 0.119 [0.088, 0.154] | -0.000151 [-0.000166, -0.000134] | 0.451 [0.423, 0.484] | -0.764 [-0.81, -0.695] | 354 | 329 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 4.07e-05 [3.25e-05, 4.87e-05] | 0.000114 [9.52e-05, 0.000133] | 0.22 [0.176, 0.263] | -7.32e-05 [-8.97e-05, -5.73e-05] | 0.357 [0.293, 0.432] | -0.638 [-0.762, -0.489] | 354 | 329 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | strictly matched | spot shading, without spots in the ink colour | 0.000295 [0.000266, 0.00032] | 0.000505 [0.000458, 0.000551] | 0.246 [0.2, 0.293] | -0.000211 [-0.000248, -0.000169] | 0.583 [0.535, 0.641] | -0.444 [-0.498, -0.366] | 354 | 329 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 6.42e-07 [5.42e-07, 7.54e-07] | 1.3e-05 [1.12e-05, 1.48e-05] | 0.0593 [0.0376, 0.0849] | -1.24e-05 [-1.41e-05, -1.06e-05] | 0.0494 [0.0412, 0.0597] | -2.71 [-2.84, -2.48] | 354 | 329 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | strictly matched | spot shading, without spots in the ink colour | 2.91e-05 [2.33e-05, 3.57e-05] | 0.000341 [0.000302, 0.000377] | 0.0537 [0.0329, 0.0788] | -0.000312 [-0.000348, -0.000274] | 0.0854 [0.0697, 0.104] | -2.46 [-2.7, -2.29] | 354 | 329 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | strictly matched | spot shading, without spots in the ink colour | 2.04e-05 [1.65e-05, 2.45e-05] | 0.000176 [0.000158, 0.000192] | 0.048 [0.0268, 0.0722] | -0.000155 [-0.000171, -0.000138] | 0.116 [0.0967, 0.14] | -2.23 [-2.4, -2] | 354 | 329 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | strictly matched | spot shading, without spots in the ink colour | 0.000905 [0.000745, 0.00108] | 0.00492 [0.00442, 0.00534] | 0.0508 [0.0285, 0.0763] | -0.00401 [-0.00438, -0.00357] | 0.184 [0.155, 0.216] | -1.9 [-2.1, -1.75] | 354 | 329 | 0 | 0 / 0 |
| raw_rgb | texture | yes | L2-matched, natural | even stroke weight | 3.13e-11 [2.52e-11, 3.83e-11] | 1.06e-10 [8.71e-11, 1.26e-10] | 0.204 [0.189, 0.217] | -7.46e-11 [-8.79e-11, -6.16e-11] | 0.296 [0.272, 0.319] | -0.923 [-0.981, -0.915] | 2160 | 1923 | 1145 | 0 / 0 |
| raw_rgb | structure | yes | L2-matched, natural | even stroke weight | 3.56e-06 [3.38e-06, 3.73e-06] | 3.53e-06 [3.35e-06, 3.69e-06] | 0.581 [0.56, 0.604] | 2.86e-08 [2.1e-08, 3.66e-08] | 1.01 [1.01, 1.01] | 0.000899 [0.000638, 0.0011] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | texture | yes | L2-matched, natural | even stroke weight | 1.79e-06 [1.66e-06, 1.92e-06] | 4.64e-06 [4.34e-06, 4.93e-06] | 0.116 [0.102, 0.128] | -2.84e-06 [-3.08e-06, -2.61e-06] | 0.387 [0.365, 0.409] | -0.771 [-0.8, -0.741] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | structure | yes | L2-matched, natural | even stroke weight | 0.000244 [0.000233, 0.000253] | 0.000303 [0.00029, 0.000316] | 0.219 [0.202, 0.236] | -5.88e-05 [-6.51e-05, -5.21e-05] | 0.806 [0.789, 0.825] | -0.263 [-0.276, -0.251] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | texture | yes | L2-matched, natural | even stroke weight | 2.22e-06 [2.08e-06, 2.36e-06] | 4.37e-06 [4.08e-06, 4.64e-06] | 0.456 [0.434, 0.477] | -2.15e-06 [-2.36e-06, -1.94e-06] | 0.509 [0.484, 0.535] | -0.0916 [-0.144, -0.0386] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | structure | yes | L2-matched, natural | even stroke weight | 0.000385 [0.000368, 0.000397] | 0.00024 [0.000231, 0.00025] | 0.923 [0.911, 0.933] | 0.000144 [0.000135, 0.000152] | 1.6 [1.57, 1.64] | 0.473 [0.452, 0.49] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | texture | yes | L2-matched, natural | even stroke weight | 1.58e-06 [1.47e-06, 1.67e-06] | 7.7e-07 [7.25e-07, 8.14e-07] | 0.716 [0.697, 0.733] | 8.08e-07 [7.13e-07, 9.01e-07] | 2.05 [1.93, 2.17] | 0.505 [0.446, 0.562] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | structure | yes | L2-matched, natural | even stroke weight | 0.000118 [0.000109, 0.000125] | 4.92e-05 [4.66e-05, 5.2e-05] | 0.731 [0.712, 0.75] | 6.84e-05 [6.12e-05, 7.52e-05] | 2.39 [2.24, 2.54] | 0.524 [0.475, 0.575] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | L2-matched, natural | even stroke weight | 5.74e-07 [5.31e-07, 6.15e-07] | 1.53e-06 [1.44e-06, 1.62e-06] | 0.0861 [0.0745, 0.099] | -9.55e-07 [-1.04e-06, -8.77e-07] | 0.375 [0.354, 0.397] | -0.794 [-0.829, -0.753] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | L2-matched, natural | even stroke weight | 7.03e-05 [6.71e-05, 7.32e-05] | 9.92e-05 [9.49e-05, 0.000104] | 0.156 [0.14, 0.17] | -2.89e-05 [-3.11e-05, -2.66e-05] | 0.709 [0.695, 0.725] | -0.309 [-0.327, -0.293] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | L2-matched, natural | even stroke weight | 1.55e-05 [1.41e-05, 1.69e-05] | 1.24e-05 [1.16e-05, 1.31e-05] | 0.315 [0.296, 0.335] | 3.15e-06 [1.99e-06, 4.24e-06] | 1.25 [1.16, 1.35] | -0.298 [-0.323, -0.273] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | L2-matched, natural | even stroke weight | 0.000108 [0.000105, 0.000111] | 0.000129 [0.000126, 0.000132] | 0.251 [0.233, 0.269] | -2.07e-05 [-2.31e-05, -1.81e-05] | 0.84 [0.821, 0.858] | -0.242 [-0.257, -0.228] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | L2-matched, natural | even stroke weight | 7.22e-07 [6.76e-07, 7.67e-07] | 1.41e-06 [1.32e-06, 1.5e-06] | 0.471 [0.448, 0.493] | -6.89e-07 [-7.56e-07, -6.23e-07] | 0.512 [0.487, 0.538] | -0.0721 [-0.117, -0.0121] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | L2-matched, natural | even stroke weight | 0.000112 [0.000107, 0.000116] | 7.09e-05 [6.8e-05, 7.41e-05] | 0.918 [0.907, 0.928] | 4.13e-05 [3.88e-05, 4.35e-05] | 1.58 [1.55, 1.62] | 0.49 [0.47, 0.513] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | L2-matched, natural | even stroke weight | 3.3e-05 [3.03e-05, 3.54e-05] | 2.2e-05 [2.05e-05, 2.35e-05] | 0.768 [0.751, 0.784] | 1.1e-05 [8.97e-06, 1.3e-05] | 1.5 [1.41, 1.6] | 0.401 [0.37, 0.433] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | L2-matched, natural | even stroke weight | 0.000311 [0.000302, 0.00032] | 0.000225 [0.000218, 0.000233] | 0.835 [0.818, 0.85] | 8.58e-05 [7.94e-05, 9.23e-05] | 1.38 [1.35, 1.42] | 0.369 [0.343, 0.393] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | L2-matched, natural | even stroke weight | 6.34e-07 [5.9e-07, 6.72e-07] | 3.12e-07 [2.95e-07, 3.28e-07] | 0.717 [0.697, 0.736] | 3.22e-07 [2.87e-07, 3.57e-07] | 2.03 [1.92, 2.14] | 0.53 [0.479, 0.582] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | L2-matched, natural | even stroke weight | 2.82e-05 [2.63e-05, 2.99e-05] | 1.17e-05 [1.11e-05, 1.23e-05] | 0.725 [0.705, 0.742] | 1.65e-05 [1.47e-05, 1.81e-05] | 2.41 [2.26, 2.56] | 0.524 [0.47, 0.574] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | L2-matched, natural | even stroke weight | 1.98e-05 [1.82e-05, 2.12e-05] | 8.66e-06 [8.12e-06, 9.2e-06] | 0.715 [0.696, 0.735] | 1.12e-05 [9.69e-06, 1.26e-05] | 2.29 [2.11, 2.48] | 0.502 [0.452, 0.542] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | L2-matched, natural | even stroke weight | 0.000906 [0.000847, 0.000955] | 0.00041 [0.000386, 0.000435] | 0.717 [0.697, 0.733] | 0.000496 [0.000443, 0.000546] | 2.21 [2.08, 2.35] | 0.509 [0.447, 0.553] | 2160 | 1923 | 0 | 0 / 0 |
| raw_rgb | texture | yes | L2-matched, natural | ink intensity | 3.13e-11 [2.52e-11, 3.83e-11] | 2.14e-10 [1.75e-10, 2.55e-10] | 0.153 [0.142, 0.167] | -1.82e-10 [-2.16e-10, -1.5e-10] | 0.147 [0.138, 0.158] | -1.59 [-1.61, -1.54] | 2160 | 1923 | 1141 | 0 / 0 |
| raw_rgb | structure | yes | L2-matched, natural | ink intensity | 3.56e-06 [3.38e-06, 3.73e-06] | 3.68e-06 [3.49e-06, 3.87e-06] | 0.377 [0.355, 0.401] | -1.26e-07 [-1.55e-07, -9.63e-08] | 0.966 [0.958, 0.974] | -0.00351 [-0.00497, -0.00248] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | texture | yes | L2-matched, natural | ink intensity | 1.79e-06 [1.66e-06, 1.92e-06] | 3.31e-06 [3.05e-06, 3.56e-06] | 0.13 [0.114, 0.144] | -1.51e-06 [-1.69e-06, -1.31e-06] | 0.543 [0.515, 0.577] | -0.769 [-0.803, -0.731] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | structure | yes | L2-matched, natural | ink intensity | 0.000244 [0.000233, 0.000253] | 0.000116 [0.00011, 0.000121] | 0.934 [0.923, 0.945] | 0.000128 [0.000121, 0.000134] | 2.1 [2.05, 2.16] | 0.699 [0.68, 0.727] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | texture | yes | L2-matched, natural | ink intensity | 2.22e-06 [2.08e-06, 2.36e-06] | 2.68e-06 [2.46e-06, 2.92e-06] | 0.681 [0.662, 0.701] | -4.53e-07 [-6.15e-07, -3.01e-07] | 0.831 [0.786, 0.881] | 0.373 [0.332, 0.41] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | structure | yes | L2-matched, natural | ink intensity | 0.000385 [0.000368, 0.000397] | 0.000118 [0.000113, 0.000123] | 0.988 [0.984, 0.993] | 0.000267 [0.000255, 0.000277] | 3.26 [3.16, 3.37] | 1.2 [1.18, 1.22] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | texture | yes | L2-matched, natural | ink intensity | 1.58e-06 [1.47e-06, 1.67e-06] | 1.02e-06 [9.64e-07, 1.08e-06] | 0.582 [0.562, 0.603] | 5.56e-07 [4.6e-07, 6.47e-07] | 1.54 [1.44, 1.64] | 0.206 [0.15, 0.256] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | structure | yes | L2-matched, natural | ink intensity | 0.000118 [0.000109, 0.000125] | 6.5e-05 [6.2e-05, 6.8e-05] | 0.587 [0.567, 0.607] | 5.26e-05 [4.59e-05, 5.92e-05] | 1.81 [1.7, 1.92] | 0.192 [0.146, 0.236] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | L2-matched, natural | ink intensity | 5.74e-07 [5.31e-07, 6.15e-07] | 1e-06 [9.3e-07, 1.08e-06] | 0.276 [0.256, 0.294] | -4.28e-07 [-4.82e-07, -3.72e-07] | 0.573 [0.543, 0.607] | -0.409 [-0.444, -0.374] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | L2-matched, natural | ink intensity | 7.03e-05 [6.71e-05, 7.32e-05] | 3.55e-05 [3.38e-05, 3.72e-05] | 0.943 [0.933, 0.952] | 3.49e-05 [3.29e-05, 3.66e-05] | 1.98 [1.93, 2.04] | 0.647 [0.623, 0.669] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | L2-matched, natural | ink intensity | 1.55e-05 [1.41e-05, 1.69e-05] | 5.27e-06 [4.89e-06, 5.64e-06] | 0.797 [0.778, 0.814] | 1.03e-05 [9.08e-06, 1.15e-05] | 2.95 [2.71, 3.21] | 0.56 [0.521, 0.595] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | L2-matched, natural | ink intensity | 0.000108 [0.000105, 0.000111] | 3.99e-05 [3.86e-05, 4.12e-05] | 0.984 [0.978, 0.989] | 6.85e-05 [6.6e-05, 7.11e-05] | 2.72 [2.65, 2.8] | 0.954 [0.934, 0.976] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | L2-matched, natural | ink intensity | 7.22e-07 [6.76e-07, 7.67e-07] | 8.37e-07 [7.68e-07, 9.12e-07] | 0.712 [0.692, 0.732] | -1.15e-07 [-1.64e-07, -6.74e-08] | 0.863 [0.816, 0.914] | 0.47 [0.429, 0.515] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | L2-matched, natural | ink intensity | 0.000112 [0.000107, 0.000116] | 3.4e-05 [3.24e-05, 3.57e-05] | 0.988 [0.984, 0.993] | 7.82e-05 [7.46e-05, 8.13e-05] | 3.3 [3.2, 3.4] | 1.2 [1.17, 1.23] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | L2-matched, natural | ink intensity | 3.3e-05 [3.03e-05, 3.54e-05] | 8.46e-06 [7.79e-06, 9.12e-06] | 0.975 [0.968, 0.982] | 2.46e-05 [2.23e-05, 2.66e-05] | 3.91 [3.65, 4.2] | 1.29 [1.26, 1.32] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | L2-matched, natural | ink intensity | 0.000311 [0.000302, 0.00032] | 7.84e-05 [7.54e-05, 8.13e-05] | 0.995 [0.992, 0.998] | 0.000232 [0.000225, 0.00024] | 3.96 [3.85, 4.09] | 1.36 [1.34, 1.38] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | L2-matched, natural | ink intensity | 6.34e-07 [5.9e-07, 6.72e-07] | 4e-07 [3.78e-07, 4.2e-07] | 0.591 [0.57, 0.612] | 2.34e-07 [1.99e-07, 2.68e-07] | 1.58 [1.49, 1.67] | 0.202 [0.153, 0.264] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | L2-matched, natural | ink intensity | 2.82e-05 [2.63e-05, 2.99e-05] | 1.55e-05 [1.48e-05, 1.62e-05] | 0.585 [0.565, 0.604] | 1.27e-05 [1.11e-05, 1.44e-05] | 1.82 [1.7, 1.94] | 0.203 [0.148, 0.262] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | L2-matched, natural | ink intensity | 1.98e-05 [1.82e-05, 2.12e-05] | 1.14e-05 [1.07e-05, 1.22e-05] | 0.582 [0.561, 0.601] | 8.4e-06 [7.01e-06, 9.82e-06] | 1.73 [1.61, 1.87] | 0.2 [0.161, 0.249] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | L2-matched, natural | ink intensity | 0.000906 [0.000847, 0.000955] | 0.000548 [0.000518, 0.000576] | 0.579 [0.559, 0.599] | 0.000358 [0.000306, 0.000405] | 1.65 [1.56, 1.76] | 0.199 [0.154, 0.237] | 2160 | 1923 | 0 | 0 / 0 |
| raw_rgb | texture | yes | L2-matched, natural | broad shading | 3.13e-11 [2.52e-11, 3.83e-11] | 1.26e-09 [1.02e-09, 1.54e-09] | 0.066 [0.0569, 0.0749] | -1.23e-09 [-1.51e-09, -9.89e-10] | 0.0248 [0.0223, 0.0286] | -3.01 [-3.07, -2.94] | 2160 | 1923 | 1071 | 0 / 0 |
| raw_rgb | structure | yes | L2-matched, natural | broad shading | 3.56e-06 [3.38e-06, 3.73e-06] | 3.46e-06 [3.29e-06, 3.62e-06] | 0.888 [0.876, 0.901] | 9.58e-08 [8.75e-08, 1.04e-07] | 1.03 [1.03, 1.03] | 0.00944 [0.00871, 0.0102] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | texture | yes | L2-matched, natural | broad shading | 1.79e-06 [1.66e-06, 1.92e-06] | 8.9e-06 [8.17e-06, 9.59e-06] | 0.0306 [0.0232, 0.0374] | -7.11e-06 [-7.75e-06, -6.44e-06] | 0.202 [0.188, 0.218] | -1.58 [-1.62, -1.53] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l0 | structure | yes | L2-matched, natural | broad shading | 0.000244 [0.000233, 0.000253] | 0.000632 [0.000605, 0.000658] | 0.0519 [0.0426, 0.0607] | -0.000388 [-0.000406, -0.000368] | 0.386 [0.377, 0.395] | -0.855 [-0.885, -0.824] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | texture | yes | L2-matched, natural | broad shading | 2.22e-06 [2.08e-06, 2.36e-06] | 2.56e-05 [2.37e-05, 2.74e-05] | 0.00556 [0.00278, 0.00878] | -2.34e-05 [-2.51e-05, -2.16e-05] | 0.0868 [0.0823, 0.0919] | -2.08 [-2.13, -2.05] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l1 | structure | yes | L2-matched, natural | broad shading | 0.000385 [0.000368, 0.000397] | 0.00205 [0.00197, 0.00212] | 0.00926 [0.00558, 0.0132] | -0.00166 [-0.00173, -0.00159] | 0.188 [0.183, 0.192] | -1.52 [-1.56, -1.5] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | texture | yes | L2-matched, natural | broad shading | 1.58e-06 [1.47e-06, 1.67e-06] | 3.53e-05 [3.35e-05, 3.69e-05] | 0.0194 [0.0136, 0.025] | -3.37e-05 [-3.53e-05, -3.19e-05] | 0.0447 [0.0422, 0.0477] | -2.82 [-2.89, -2.74] | 2160 | 1923 | 0 | 0 / 0 |
| raw_l2 | structure | yes | L2-matched, natural | broad shading | 0.000118 [0.000109, 0.000125] | 0.00174 [0.00165, 0.00183] | 0.0213 [0.0153, 0.0274] | -0.00162 [-0.00171, -0.00153] | 0.0675 [0.0631, 0.072] | -2.64 [-2.68, -2.57] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | texture | yes | L2-matched, natural | broad shading | 5.74e-07 [5.31e-07, 6.15e-07] | 2.55e-06 [2.35e-06, 2.75e-06] | 0.031 [0.0239, 0.0388] | -1.98e-06 [-2.16e-06, -1.8e-06] | 0.225 [0.21, 0.243] | -1.61 [-1.65, -1.56] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l0 | structure | yes | L2-matched, natural | broad shading | 7.03e-05 [6.71e-05, 7.32e-05] | 0.000228 [0.000218, 0.000238] | 0.0153 [0.0101, 0.0205] | -0.000158 [-0.000165, -0.00015] | 0.308 [0.302, 0.315] | -1.1 [-1.13, -1.08] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | texture | yes | L2-matched, natural | broad shading | 1.55e-05 [1.41e-05, 1.69e-05] | 6.38e-05 [5.95e-05, 6.81e-05] | 0.0653 [0.0551, 0.0753] | -4.83e-05 [-5.21e-05, -4.48e-05] | 0.243 [0.226, 0.262] | -1.05 [-1.1, -1.01] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l0 | structure | no | L2-matched, natural | broad shading | 0.000108 [0.000105, 0.000111] | 0.000227 [0.000219, 0.000235] | 0.0917 [0.0787, 0.103] | -0.000119 [-0.000125, -0.000113] | 0.477 [0.464, 0.49] | -0.614 [-0.639, -0.59] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | texture | yes | L2-matched, natural | broad shading | 7.22e-07 [6.76e-07, 7.67e-07] | 7.73e-06 [7.17e-06, 8.26e-06] | 0.00463 [0.00206, 0.00782] | -7.01e-06 [-7.49e-06, -6.47e-06] | 0.0934 [0.0887, 0.0987] | -2.05 [-2.08, -2] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l1 | structure | yes | L2-matched, natural | broad shading | 0.000112 [0.000107, 0.000116] | 0.000627 [0.000601, 0.000651] | 0.00648 [0.00322, 0.0101] | -0.000515 [-0.000535, -0.000493] | 0.179 [0.175, 0.183] | -1.59 [-1.62, -1.57] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | texture | yes | L2-matched, natural | broad shading | 3.3e-05 [3.03e-05, 3.54e-05] | 0.000231 [0.000216, 0.000247] | 0.0162 [0.0106, 0.0218] | -0.000198 [-0.000213, -0.000184] | 0.143 [0.134, 0.152] | -1.55 [-1.59, -1.51] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l1 | structure | no | L2-matched, natural | broad shading | 0.000311 [0.000302, 0.00032] | 0.00111 [0.00108, 0.00115] | 0.0171 [0.0119, 0.0229] | -0.0008 [-0.00083, -0.00077] | 0.28 [0.273, 0.286] | -1.15 [-1.19, -1.13] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | texture | yes | L2-matched, natural | broad shading | 6.34e-07 [5.9e-07, 6.72e-07] | 1.32e-05 [1.24e-05, 1.43e-05] | 0.0231 [0.0171, 0.0298] | -1.26e-05 [-1.37e-05, -1.18e-05] | 0.0479 [0.0441, 0.0515] | -2.81 [-2.86, -2.72] | 2160 | 1923 | 0 | 0 / 0 |
| haar_ll_l2 | structure | yes | L2-matched, natural | broad shading | 2.82e-05 [2.63e-05, 2.99e-05] | 0.000396 [0.000374, 0.000419] | 0.0227 [0.0162, 0.0288] | -0.000368 [-0.000391, -0.000347] | 0.0712 [0.066, 0.0759] | -2.64 [-2.68, -2.58] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | texture | yes | L2-matched, natural | broad shading | 1.98e-05 [1.82e-05, 2.12e-05] | 0.000237 [0.000226, 0.000246] | 0.0213 [0.015, 0.0271] | -0.000217 [-0.000226, -0.000207] | 0.0837 [0.0786, 0.0893] | -2.6 [-2.68, -2.51] | 2160 | 1923 | 0 | 0 / 0 |
| haar_hf_l2 | structure | no | L2-matched, natural | broad shading | 0.000906 [0.000847, 0.000955] | 0.00803 [0.00773, 0.00833] | 0.019 [0.0132, 0.0244] | -0.00713 [-0.0074, -0.00686] | 0.113 [0.107, 0.118] | -2.42 [-2.48, -2.34] | 2160 | 1923 | 0 | 0 / 0 |

## Gradient with respect to the variant image (secondary)

Medians over the images of the primary population; shares are of the squared gradient. HaarDISTS: only the first 800 of 2480 groups, the strata taking turns. A negative directional derivative means that a small step towards the clean reference lowers the loss. `share in own changed pixels` uses the mask of the variant itself: for the broad shading that is its own region in the word box.

| variant | objective | images | median gradient norm | median directional derivative | median share in own changed pixels | median share in character change mask | median share in character mask | median share in character cell | median descent cosine towards reference | images with undefined shares | share descending towards reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| character-changing | haardists_trained | 800 | 0.0135 | -0.000364 | 0.00122 | 0.00122 | 0.00122 | 0.0108 | 0.004 | 0 | 0.946 |
| character-changing | ce_teacher_forced | 2160 | 0.309 | -0.316 | 0.226 | 0.226 | 0.238 | 0.682 | 0.109 | 0 | 0.962 |
| character-changing | ce_context_free | 2160 | 0.298 | -0.297 | 0.22 | 0.22 | 0.224 | 0.667 | 0.107 | 0 | 0.961 |
| character-changing | feature_matching | 2160 | 0.0121 | -0.0103 | 0.119 | 0.119 | 0.115 | 0.412 | 0.0905 | 0 | 0.979 |
| dashed stroke weight | haardists_trained | 800 | 0.023 | -0.00113 | 0.00049 | 0.000476 | 0.000937 | 0.00574 | 0.00557 | 0 | 1 |
| dashed stroke weight | ce_teacher_forced | 2160 | 0.00165 | -0.000159 | 0.0359 | 0.0344 | 0.0589 | 0.202 | 0.0133 | 0 | 0.736 |
| dashed stroke weight | ce_context_free | 2160 | 0.0036 | -0.000408 | 0.0406 | 0.0381 | 0.0661 | 0.227 | 0.0147 | 0 | 0.73 |
| dashed stroke weight | feature_matching | 2160 | 0.0188 | -0.0246 | 0.119 | 0.0908 | 0.15 | 0.467 | 0.14 | 0 | 1 |
| ink intensity | haardists_trained | 800 | 0.0126 | -0.000574 | 0.00128 | 0.000718 | 0.00129 | 0.00882 | 0.00585 | 0 | 1 |
| ink intensity | ce_teacher_forced | 2160 | 0.0017 | -0.000135 | 0.0589 | 0.0349 | 0.0595 | 0.198 | 0.00992 | 0 | 0.836 |
| ink intensity | ce_context_free | 2160 | 0.00379 | -0.000352 | 0.0685 | 0.0387 | 0.0687 | 0.221 | 0.0106 | 0 | 0.83 |
| ink intensity | feature_matching | 2160 | 0.019 | -0.0155 | 0.103 | 0.0584 | 0.105 | 0.342 | 0.0825 | 0 | 1 |
| spot shading | haardists_trained | 800 | 0.0381 | -0.000622 | 0.0016 | 9.35e-05 | 0.000139 | 0.00409 | 0.00232 | 0 | 0.991 |
| spot shading | ce_teacher_forced | 2160 | 0.00323 | -0.000299 | 0.0751 | 0.0272 | 0.0458 | 0.293 | 0.0154 | 0 | 0.745 |
| spot shading | ce_context_free | 2160 | 0.00707 | -0.000828 | 0.0836 | 0.0305 | 0.0508 | 0.314 | 0.0176 | 0 | 0.744 |
| spot shading | feature_matching | 2160 | 0.0215 | -0.0152 | 0.258 | 0.0277 | 0.0458 | 0.559 | 0.0779 | 0 | 0.923 |
| even stroke weight | haardists_trained | 800 | 0.0125 | -0.000496 | 0.0014 | 0.000936 | 0.00177 | 0.0121 | 0.00538 | 0 | 0.979 |
| even stroke weight | ce_teacher_forced | 2160 | 0.00146 | -0.000105 | 0.0305 | 0.0202 | 0.0345 | 0.133 | 0.00897 | 0 | 0.766 |
| even stroke weight | ce_context_free | 2160 | 0.00327 | -0.00028 | 0.0339 | 0.023 | 0.038 | 0.15 | 0.00977 | 0 | 0.769 |
| even stroke weight | feature_matching | 2160 | 0.0162 | -0.0152 | 0.0736 | 0.0488 | 0.0715 | 0.292 | 0.0993 | 0 | 1 |
| broad shading | haardists_trained | 800 | 0.0908 | -0.00265 | 0.00657 | 8.73e-05 | 8.02e-05 | 0.00319 | 0.00367 | 0 | 1 |
| broad shading | ce_teacher_forced | 2160 | 0.00163 | -7.69e-05 | 0.324 | 0.0181 | 0.0272 | 0.156 | 0.00663 | 0 | 0.724 |
| broad shading | ce_context_free | 2160 | 0.00376 | -0.000233 | 0.324 | 0.0201 | 0.0299 | 0.169 | 0.00725 | 0 | 0.745 |
| broad shading | feature_matching | 2160 | 0.0203 | -0.0144 | 0.547 | 0.0181 | 0.0204 | 0.274 | 0.0768 | 0 | 1 |

## What the readers return (descriptive only)

`exact`: the same string; `case_insensitive`: letters and digits only. A generation of the independent recognizer that never reached its end counts as neither.

| image | string class | reader | images | reads the original string exact | reads the edited string exact | reads the original string case insensitive | reads the edited string case insensitive | unfinished readings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| candidate references, all | ordinary word | read_standard | 1269 | 0.994 | – | 0.996 | – | 0 |
| candidate references, all | ordinary word | read_context_free | 1269 | 0.991 | – | 0.994 | – | 0 |
| candidate references, all | ordinary word | read_independent | 1269 | 0.816 | – | 1 | – | 0 |
| candidate references, all | alphanumeric string | read_standard | 1269 | 0.827 | – | 0.831 | – | 0 |
| candidate references, all | alphanumeric string | read_context_free | 1269 | 0.824 | – | 0.827 | – | 0 |
| candidate references, all | alphanumeric string | read_independent | 1269 | 0.268 | – | 0.359 | – | 3 |
| references measured | ordinary word | read_standard | 965 | 1 | – | 1 | – | 0 |
| references measured | ordinary word | read_context_free | 965 | 0.997 | – | 0.997 | – | 0 |
| references measured | ordinary word | read_independent | 965 | 0.819 | – | 1 | – | 0 |
| references measured | alphanumeric string | read_standard | 958 | 1 | – | 1 | – | 0 |
| references measured | alphanumeric string | read_context_free | 958 | 0.971 | – | 0.972 | – | 0 |
| references measured | alphanumeric string | read_independent | 958 | 0.305 | – | 0.413 | – | 2 |
| character-changing | ordinary word | read_standard | 1080 | 0.037 | 0.956 | 0.037 | 0.956 | 0 |
| character-changing | ordinary word | read_context_free | 1080 | 0.0269 | 0.961 | 0.0269 | 0.961 | 0 |
| character-changing | ordinary word | read_independent | 1080 | 0.369 | 0.313 | 0.502 | 0.424 | 0 |
| character-changing | alphanumeric string | read_standard | 1080 | 0 | 0.983 | 0 | 0.983 | 0 |
| character-changing | alphanumeric string | read_context_free | 1080 | 0 | 0.971 | 0 | 0.971 | 0 |
| character-changing | alphanumeric string | read_independent | 1080 | 0.012 | 0.294 | 0.0148 | 0.392 | 2 |
| dashed stroke weight | ordinary word | read_standard | 1080 | 0.999 | 0 | 0.999 | 0 | 0 |
| dashed stroke weight | ordinary word | read_context_free | 1080 | 0.997 | 0 | 0.997 | 0 | 0 |
| dashed stroke weight | ordinary word | read_independent | 1080 | 0.831 | 0 | 1 | 0 | 0 |
| dashed stroke weight | alphanumeric string | read_standard | 1080 | 0.986 | 0.000926 | 0.989 | 0.000926 | 0 |
| dashed stroke weight | alphanumeric string | read_context_free | 1080 | 0.969 | 0.000926 | 0.972 | 0.000926 | 0 |
| dashed stroke weight | alphanumeric string | read_independent | 1080 | 0.292 | 0.000926 | 0.396 | 0.00185 | 1 |
| ink intensity | ordinary word | read_standard | 1080 | 0.999 | 0 | 0.999 | 0 | 0 |
| ink intensity | ordinary word | read_context_free | 1080 | 0.996 | 0 | 0.996 | 0 | 0 |
| ink intensity | ordinary word | read_independent | 1080 | 0.82 | 0 | 1 | 0 | 0 |
| ink intensity | alphanumeric string | read_standard | 1080 | 0.989 | 0 | 0.989 | 0 | 0 |
| ink intensity | alphanumeric string | read_context_free | 1080 | 0.965 | 0 | 0.966 | 0 | 0 |
| ink intensity | alphanumeric string | read_independent | 1080 | 0.288 | 0.000926 | 0.395 | 0.000926 | 2 |
| spot shading | ordinary word | read_standard | 1080 | 0.99 | 0 | 0.999 | 0 | 0 |
| spot shading | ordinary word | read_context_free | 1080 | 0.987 | 0 | 0.991 | 0 | 0 |
| spot shading | ordinary word | read_independent | 1080 | 0.839 | 0 | 0.998 | 0 | 0 |
| spot shading | alphanumeric string | read_standard | 1080 | 0.969 | 0.000926 | 0.981 | 0.00185 | 0 |
| spot shading | alphanumeric string | read_context_free | 1080 | 0.935 | 0.000926 | 0.942 | 0.00185 | 0 |
| spot shading | alphanumeric string | read_independent | 1080 | 0.303 | 0.000926 | 0.403 | 0.00278 | 2 |
| even stroke weight | ordinary word | read_standard | 1080 | 1 | 0 | 1 | 0 | 0 |
| even stroke weight | ordinary word | read_context_free | 1080 | 0.997 | 0 | 0.997 | 0 | 0 |
| even stroke weight | ordinary word | read_independent | 1080 | 0.817 | 0 | 1 | 0 | 0 |
| even stroke weight | alphanumeric string | read_standard | 1080 | 0.992 | 0 | 0.993 | 0 | 0 |
| even stroke weight | alphanumeric string | read_context_free | 1080 | 0.974 | 0 | 0.975 | 0 | 0 |
| even stroke weight | alphanumeric string | read_independent | 1080 | 0.29 | 0.000926 | 0.4 | 0.00185 | 2 |
| broad shading | ordinary word | read_standard | 1080 | 0.999 | 0 | 0.999 | 0 | 0 |
| broad shading | ordinary word | read_context_free | 1080 | 0.994 | 0 | 0.994 | 0 | 0 |
| broad shading | ordinary word | read_independent | 1080 | 0.88 | 0 | 1 | 0 | 0 |
| broad shading | alphanumeric string | read_standard | 1080 | 0.994 | 0 | 0.994 | 0 | 0 |
| broad shading | alphanumeric string | read_context_free | 1080 | 0.974 | 0 | 0.974 | 0 | 0 |
| broad shading | alphanumeric string | read_independent | 1080 | 0.331 | 0.000926 | 0.429 | 0.00185 | 3 |

## Selection

Every admission rule is geometric or about the range of colours; none uses a recognizer, except that the CLEAN reference must be read exactly. Large strokes, thin strokes at small sizes and uneven backgrounds are refused more often, so the pairs below are not balanced and the estimates hold for this mixture.

Shading and ink-intensity limits, and what they are measured against (the ink contrast is an RGB vector, not a luminance):

- Broad shading: the change of a pixel is projected on (ink colour - MEAN background of the changed character's cell) and divided by the squared length of that vector. Peak at most 0.5, step between neighbouring pixels at most 0.25, at most one connected region at or above 0.25 towards the ink. The strict spot shading has no such limit.
- Ink intensity: for every pixel with ink coverage of at least 0.5, the contrast to its OWN background is projected on (ink colour - own background) and divided by the same projection in the clean reference. At least 0.3 must remain.
- Placement: every such pixel has at least 0.5 of the cell's mean contrast, projected on the cell's contrast vector.

A natural background varies inside the cell, so a pixel can exceed a limit relative to its own background, or change the sign of a small luminance difference. Counted in the saved images (shading: changed pixels without ink, magnitude of the change along the pixel's own contrast; ink intensity: pixels with coverage of at least 0.5); descriptive only:

| variant | groups on natural backgrounds | pixels looked at | pixels above half of the local contrast | share of pixels above half of the local contrast | groups with a pixel above half of the local contrast | pixels above the full local contrast | share of pixels above the full local contrast | groups with a pixel above the full local contrast | pixels luminance difference reversed | share of pixels luminance difference reversed | groups with a pixel luminance difference reversed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ink intensity | 1187 | 379279 | – | – | – | – | – | – | 30 | 7.91e-05 | 6 |
| spot shading | 1193 | 231716 | 107439 | 0.464 | 1179 | 22958 | 0.0991 | 510 | – | – | – |
| broad shading | 1164 | 3130204 | 7052 | 0.00225 | 202 | 1205 | 0.000385 | 44 | – | – | – |

Character changes that the GENERATOR drew, discarded units included, and the share of the usable ones without each control:

| factor | level | drawn | complete | refused before any control | share without dashed stroke weight | share without ink intensity | share without spot shading | share without even stroke weight | share without broad shading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | all | 87400 | 10297 | 16633 | 0.699 | 0.165 | 0.182 | 0.552 | 0.211 |
| height | 16 | 21970 | 1699 | 3384 | 0.712 | 0.151 | 0.315 | 0.704 | 0.282 |
| height | 24 | 23793 | 2824 | 3757 | 0.732 | 0.151 | 0.103 | 0.616 | 0.16 |
| height | 32 | 24262 | 3303 | 4607 | 0.727 | 0.169 | 0.122 | 0.477 | 0.174 |
| height | 48 | 17375 | 2471 | 4885 | 0.581 | 0.202 | 0.206 | 0.34 | 0.249 |
| direction | stroke closure | 26674 | 5304 | 5441 | 0.481 | 0.284 | 0.223 | 0.275 | 0.196 |
| direction | stroke removal | 60726 | 4993 | 11192 | 0.792 | 0.114 | 0.165 | 0.67 | 0.218 |
| pair | 4-1 | 226 | 0 | 2 | 0.996 | 0.79 | 0.321 | 0.996 | 0.527 |
| pair | 6-5 | 2923 | 47 | 67 | 0.817 | 0.284 | 0.328 | 0.713 | 0.237 |
| pair | 8-0 | 713 | 18 | 20 | 0.908 | 0.062 | 0.202 | 0.14 | 0.294 |
| pair | 8-3 | 5451 | 110 | 111 | 0.803 | 0.201 | 0.285 | 0.331 | 0.173 |
| pair | 8-6 | 1044 | 12 | 33 | 0.876 | 0.478 | 0.24 | 0.589 | 0.429 |
| pair | 8-9 | 170 | 0 | 3 | 0.994 | 0.647 | 0.713 | 0.79 | 0.671 |
| pair | B-E | 4531 | 343 | 1129 | 0.494 | 0.183 | 0.495 | 0.268 | 0.42 |
| pair | B-P | 1741 | 34 | 412 | 0.854 | 0.175 | 0.314 | 0.594 | 0.509 |
| pair | E-F | 8079 | 2071 | 1758 | 0.492 | 0.0225 | 0.19 | 0.408 | 0.136 |
| pair | G-C | 2634 | 447 | 629 | 0.593 | 0.0633 | 0.144 | 0.489 | 0.175 |
| pair | O-C | 4600 | 206 | 1006 | 0.717 | 0.211 | 0.669 | 0.638 | 0.327 |
| pair | P-F | 2478 | 358 | 528 | 0.657 | 0.0662 | 0.0338 | 0.621 | 0.256 |
| pair | Q-O | 2312 | 909 | 579 | 0.226 | 0.0335 | 0.242 | 0.197 | 0.133 |
| pair | R-P | 5069 | 334 | 1171 | 0.842 | 0.0644 | 0.142 | 0.666 | 0.376 |
| pair | b-h | 1094 | 316 | 277 | 0.499 | 0.0796 | 0.0845 | 0.186 | 0.18 |
| pair | b-o | 1953 | 88 | 411 | 0.863 | 0.419 | 0.141 | 0.619 | 0.322 |
| pair | d-c | 2515 | 16 | 503 | 0.955 | 0.556 | 0.147 | 0.829 | 0.361 |
| pair | d-o | 2924 | 376 | 617 | 0.742 | 0.155 | 0.0811 | 0.51 | 0.233 |
| pair | e-c | 14379 | 940 | 2652 | 0.779 | 0.0964 | 0.0534 | 0.695 | 0.116 |
| pair | h-n | 4808 | 1630 | 1084 | 0.244 | 0.0285 | 0.0642 | 0.49 | 0.0824 |
| pair | j-i | 1190 | 265 | 258 | 0.455 | 0.411 | 0.117 | 0.361 | 0.0386 |
| pair | m-n | 2273 | 3 | 492 | 0.966 | 0.307 | 0.111 | 0.922 | 0.373 |
| pair | o-c | 6488 | 860 | 1243 | 0.769 | 0.157 | 0.0837 | 0.688 | 0.123 |
| pair | p-o | 2532 | 121 | 517 | 0.892 | 0.398 | 0.122 | 0.619 | 0.263 |
| pair | q-o | 1242 | 252 | 297 | 0.541 | 0.277 | 0.0593 | 0.258 | 0.107 |
| pair | t-l | 1525 | 110 | 306 | 0.87 | 0.25 | 0.0714 | 0.418 | 0.12 |
| pair | y-v | 2506 | 431 | 528 | 0.666 | 0.0551 | 0.0293 | 0.495 | 0.0566 |

Rejected draws: draw: no group with all five harmless controls: 49276; draw: no admitted pair in the word: 8082; no ink colour of this contrast on this background: 5346; two characters stay too close to each other: 1144; draw: no free place of this size in the image: 4.

Groups measured:

| population | factor | level | groups |
| --- | --- | --- | --- |
| primary | text_class | ordinary word | 1080 |
| primary | text_class | alphanumeric string | 1080 |
| primary | height | 16 | 540 |
| primary | height | 24 | 540 |
| primary | height | 32 | 540 |
| primary | height | 48 | 540 |
| primary | direction | stroke closure | 1216 |
| primary | direction | stroke removal | 944 |
| primary | pair | E-F | 380 |
| primary | pair | h-n | 354 |
| primary | pair | e-c | 174 |
| primary | pair | o-c | 169 |
| primary | pair | Q-O | 153 |
| primary | pair | G-C | 104 |
| primary | pair | b-h | 92 |
| primary | pair | y-v | 90 |
| primary | pair | P-F | 84 |
| primary | pair | 8-3 | 84 |
| primary | pair | d-o | 70 |
| primary | pair | R-P | 66 |
| primary | pair | j-i | 57 |
| primary | pair | q-o | 50 |
| primary | pair | B-E | 49 |
| primary | pair | 6-5 | 37 |
| primary | pair | O-C | 31 |
| primary | pair | t-l | 29 |
| primary | pair | p-o | 25 |
| primary | pair | b-o | 21 |
| primary | pair | B-P | 15 |
| primary | pair | 8-6 | 9 |
| primary | pair | 8-0 | 8 |
| primary | pair | d-c | 8 |
| primary | pair | m-n | 1 |
| primary | position | middle | 1153 |
| primary | position | first | 526 |
| primary | position | last | 481 |
| primary | font | TeX Gyre Heros Bold | 259 |
| primary | font | Google Sans | 222 |
| primary | font | TeX Gyre Heros | 220 |
| primary | font | TeX Gyre Adventor Bold | 214 |
| primary | font | DejaVu Sans Mono Bold | 190 |
| primary | font | DejaVu Sans | 188 |
| primary | font | DejaVu Serif | 181 |
| primary | font | DejaVu Sans Mono | 167 |
| primary | font | TeX Gyre Cursor Bold | 163 |
| primary | font | TeX Gyre Schola Bold | 154 |
| primary | font | TeX Gyre Pagella | 103 |
| primary | font | TeX Gyre Termes Bold | 99 |
| primary | digits changed, by class and height | letter, ordinary word, 16 px | 270 |
| primary | digits changed, by class and height | letter, ordinary word, 24 px | 270 |
| primary | digits changed, by class and height | letter, ordinary word, 32 px | 270 |
| primary | digits changed, by class and height | letter, ordinary word, 48 px | 270 |
| primary | digits changed, by class and height | letter, alphanumeric string, 32 px | 245 |
| primary | digits changed, by class and height | letter, alphanumeric string, 24 px | 242 |
| primary | digits changed, by class and height | letter, alphanumeric string, 16 px | 228 |
| primary | digits changed, by class and height | letter, alphanumeric string, 48 px | 227 |
| primary | digits changed, by class and height | digit, alphanumeric string, 48 px | 43 |
| primary | digits changed, by class and height | digit, alphanumeric string, 16 px | 42 |
| primary | digits changed, by class and height | digit, alphanumeric string, 24 px | 28 |
| primary | digits changed, by class and height | digit, alphanumeric string, 32 px | 25 |
| incomplete | text_class | ordinary word | 160 |
| incomplete | text_class | alphanumeric string | 160 |
| incomplete | height | 16 | 80 |
| incomplete | height | 24 | 80 |
| incomplete | height | 32 | 80 |
| incomplete | height | 48 | 80 |
| incomplete | direction | stroke removal | 169 |
| incomplete | direction | stroke closure | 151 |
| incomplete | pair | e-c | 53 |
| incomplete | pair | B-E | 32 |
| incomplete | pair | R-P | 30 |
| incomplete | pair | O-C | 20 |
| incomplete | pair | d-c | 19 |
| incomplete | pair | t-l | 16 |
| incomplete | pair | p-o | 15 |
| incomplete | pair | G-C | 13 |
| incomplete | pair | q-o | 12 |
| incomplete | pair | E-F | 11 |
| incomplete | pair | d-o | 11 |
| incomplete | pair | b-h | 10 |
| incomplete | pair | Q-O | 9 |
| incomplete | pair | m-n | 9 |
| incomplete | pair | b-o | 8 |
| incomplete | pair | o-c | 8 |
| incomplete | pair | y-v | 7 |
| incomplete | pair | 8-6 | 5 |
| incomplete | pair | j-i | 5 |
| incomplete | pair | 8-3 | 5 |
| incomplete | pair | 6-5 | 5 |
| incomplete | pair | B-P | 5 |
| incomplete | pair | P-F | 4 |
| incomplete | pair | 4-1 | 3 |
| incomplete | pair | 8-0 | 3 |
| incomplete | pair | 8-9 | 1 |
| incomplete | pair | h-n | 1 |
| incomplete | position | middle | 158 |
| incomplete | position | last | 93 |
| incomplete | position | first | 69 |
| incomplete | font | TeX Gyre Adventor Bold | 49 |
| incomplete | font | TeX Gyre Heros Bold | 46 |
| incomplete | font | TeX Gyre Heros | 33 |
| incomplete | font | DejaVu Sans Mono Bold | 29 |
| incomplete | font | TeX Gyre Schola Bold | 29 |
| incomplete | font | DejaVu Sans | 27 |
| incomplete | font | Google Sans | 23 |
| incomplete | font | TeX Gyre Cursor Bold | 22 |
| incomplete | font | DejaVu Sans Mono | 20 |
| incomplete | font | DejaVu Serif | 17 |
| incomplete | font | TeX Gyre Termes Bold | 14 |
| incomplete | font | TeX Gyre Pagella | 11 |
| incomplete | digits changed, by class and height | letter, ordinary word, 16 px | 40 |
| incomplete | digits changed, by class and height | letter, ordinary word, 24 px | 40 |
| incomplete | digits changed, by class and height | letter, ordinary word, 32 px | 40 |
| incomplete | digits changed, by class and height | letter, ordinary word, 48 px | 40 |
| incomplete | digits changed, by class and height | letter, alphanumeric string, 48 px | 37 |
| incomplete | digits changed, by class and height | letter, alphanumeric string, 24 px | 34 |
| incomplete | digits changed, by class and height | letter, alphanumeric string, 32 px | 34 |
| incomplete | digits changed, by class and height | letter, alphanumeric string, 16 px | 33 |
| incomplete | digits changed, by class and height | digit, alphanumeric string, 16 px | 7 |
| incomplete | digits changed, by class and height | digit, alphanumeric string, 24 px | 6 |
| incomplete | digits changed, by class and height | digit, alphanumeric string, 32 px | 6 |
| incomplete | digits changed, by class and height | digit, alphanumeric string, 48 px | 3 |

Fonts are not equally frequent at every height either: see `frequencies.csv`.

## Provenance

Test set of record: `/work/pixeltair_runs/phase1/diag_a/testset_full_round2`, seed 20261226. The generator code is that of the build (sha256 of all five files). The built files are the reference, not a regeneration: building again from the seed reproduces references, coverage and masks, but the even stroke-weight images can differ in the last float32 bit, depending on what the same process drew before.

## Checks on the real models

Groups compared directly with the unmodified loss code: 41. A deviation matters only next to the sensitivities: see the numerical floor in the tables above. Limits used for the direct comparisons: forward 0.02, forward_absolute 1e-06, ce 0.0001, feature 1e-05 (forward: relative, or else an absolute difference of at most forward_absolute; ce and feature: absolute). Context-free query positions after the end token, which no decoding reads: 5164 query positions, 0 that differ (diagnostic, not a check).

| check | largest deviation it was judged by | limit | cases |
| --- | --- | --- | --- |
| haardists_trained(reference, reference), canvas | 8.01e-07 | 1e-05 | 2480 |
| haardists_trained(reference, reference), word crop | 2.84e-07 | 1e-05 | 2480 |
| haardists_structure_on_high_bands(reference, reference), canvas | 0.000103 | 0.001 | 2480 |
| haardists_structure_on_high_bands(reference, reference), word crop | 2.98e-07 | 0.001 | 2480 |
| HaarDISTS.forward(reference, reference) | 2.05e-07 | 1e-05 | 82 |
| trained total against HaarDISTS.forward, canvas, relative | 0.000511 | 0.02 | 231 |
| trained total against HaarDISTS.forward, word crop, relative | 0.000292 | 0.02 | 231 |
| context-free readings, up to the end token, that differ from PARSeq(decode_ar=False, refine_iters=0) | 0 | 0 | 41 |
| teacher-forced cross-entropy against Recognizer.ce, one image at a time | 8.34e-07 | 0.0001 | 41 |
| rise of the teacher-forced cross-entropy against Recognizer.ce, one image at a time | 8.34e-07 | 0.0001 | 41 |
| context-free cross-entropy against PARSeq(decode_ar=False, refine_iters=0) | 1.01e-06 | 0.0001 | 41 |
| rise of the context-free cross-entropy against PARSeq(decode_ar=False, refine_iters=0) | 9.83e-07 | 0.0001 | 41 |
| feature matching (reference, reference) | 0 | 0 | 41 |
| feature matching against one image at a time | 4.84e-08 | 1e-05 | 41 |
| pixel L2 ratio | 0.000245 | 0.01 | 14311 |

HaarDISTS totals against `forward`: the table above leaves out comparisons that passed only by the absolute rule; this one leaves out none (a forward total of zero has no relative deviation and is counted).

| comparison | largest RAW relative deviation | largest absolute difference | cases | passed ONLY by the absolute rule | within the absolute limit | forward total of zero |
| --- | --- | --- | --- | --- | --- | --- |
| trained total against HaarDISTS.forward, canvas, relative | 0.000511 | 1.98e-07 | 231 | 0 | 231 | 0 |
| trained total against HaarDISTS.forward, word crop, relative | 0.000292 | 1.29e-05 | 231 | 0 | 211 | 0 |
