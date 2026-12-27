# RealCE quick look (counts only, nothing built)

Folder: `/mnt/sdb/text_restoration/RealCE/{train,val}`, a Chinese-English benchmark of phone photos
at three focal lengths (13mm, 26mm, 52mm; the 52mm photo is the sharp one).

| | train | val |
|---|---|---|
| images per focal length | 645 | 300 |
| images in `valid_list.txt` | 576 | 261 |
| annotation used here | `trans_annos_52mm_renov` | `annos` |
| annotated lines | 9,041 | 4,056 |
| containing Chinese | 6,645 | 2,913 |
| pure ASCII | 2,300, in 413 images | 1,137, in 183 images |
| ASCII with a letter | 1,967, in 358 images | 1,002, in 172 images |
| ASCII with a space (several words in one box) | 0 (spaces removed) | 374 |
| images whose text is all ASCII | 21 | 9 |

- Annotation: one quadrilateral (4 points) and one string per text LINE, not per word. The val files are
  mostly GB18030, 10 of 300 are UTF-8. Train strings are lower case without spaces and look like
  recognizer output (random sample: `adyinsratveserviceha`, `22sunverorde`, `jniversityof`). Train is
  not usable as ground truth. Val strings have case, spaces and punctuation and look hand-written.
- In the 261 listed val images, 900 lines are pure ASCII; 611 of them, in 122 images, pass
  `OCRLoss.usable` (no space, at most 25 characters, simple polygon); 509, in 104 images, also contain
  a letter. This is the text rule only: no recognizer or person checked that they are readable.
- Size: photos are roughly 1,000 to 3,000 px a side, nearly every one of a different size. Median height
  of an ASCII line with letters in val is 50 px, 10th percentile 28 px.
- Pairs: 13mm and 52mm have the same displayed size in 645/645 train and 300/300 val pairs, but only
  after applying the EXIF rotation (stored sizes differ in 138 train pairs and 1 val pair).
  They are registered, not pixel-exact: on 25 val pairs, local phase correlation gives a median shift
  of 2.8 px at full resolution (90th percentile of the pair medians 5.1 px).

Conclusion: not as it is. The val part could give a small second development set (about 100 images,
500 words) with a real rather than synthetic degradation; no run's training data (SA-Text) includes
RealCE. It would need 512x512 crops around English text, multi-word lines split or left out, Chinese
text in the same crop marked "ignore" for the spotters, and a readability check on the 52mm photo.
It suits reading accuracy, not pixel metrics (shifted pairs). The input would also differ in kind from the
benchmarks: a 13mm photo resampled to the 52mm frame, not a 128x128 image. Whether the released
ScaleSR base weights ever saw RealCE was not checked.
