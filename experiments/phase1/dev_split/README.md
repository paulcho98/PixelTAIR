# Development split for Phase 2

500 SA-Text crops from 500 different source photos, for choosing designs and weights in Phase 2, so that
Real-Text and the SA-Text test set are used for confirmation only.

## How it was drawn

`ScaleSR-p1/scripts/phase1/dev_split/build_dev_split.py --output <this folder>`; salt
`pixeltair-phase2-dev-20261226`.

- Pool: what the existing runs train from, i.e. every crop whose source photo is not the source of one of
  the 1,000 test ids (list hash 92298eb9... verified): 118,343 crops, 108,082 sources.
- Candidates: crops with at least one instance that passes `OCRLoss.usable` (printable ASCII, 1 to 25
  characters, PARSeq character set, polygon that does not cross itself): 114,472 crops, 104,598 sources.
  Whether PARSeq reads the clean crop (`require_gt_readable`) was not tested; no model was run.
- Sources: the first 500 in ascending order of sha256("SALT:source:SOURCE").
- Crop: among the candidates of a source, the one with the smallest sha256("SALT:crop:ID").
- Content: 1,050 text instances, 1,014 of them usable.
- Rows are in selection order, so the first N rows are a random sample too.

## Files

| file | content |
|---|---|
| `dev_manifest.jsonl` | rows as in `manifests/realtext.jsonl`; `lq` points to `lq_128/`, `hq` to the SA-Text image |
| `dev_ids.txt`, `dev_sources.txt` | crop ids and their sources, same order |
| `lq_128/<id>.png` | 128x128 input for the inference scripts |
| `lq/<id>.png` | 512x512 input exactly as the trainer would feed it |
| `phase2_exclude_ids.txt` | 1,559 ids: the 1,000 test ids and all 559 crops of the 500 sources |
| `images.jsonl` | per image: source, degradation seed, upscale mode, instance counts, file hashes |
| `split.json` | rules, counts, hashes |
| `REALCE_NOTE.md` | could RealCE be a second development set |

## Two sizes of the low-quality input

`scalesr/infer.py::resize_input`, as `scripts/oracle_text.py` calls it, always enlarges the manifest's `lq`
x4 (Lanczos), and `oracle_text.py` refuses an output that is not 512x512. A 512x512 file in the manifest
would therefore fail. The training degradation makes a 128x128 image and enlarges it to 512x512 as its
last step; `lq_128/` is that image before the enlargement, so it works like the benchmarks' 128x128 files.

Consequence: through the inference scripts the model does NOT see `lq/` exactly. The trainer enlarges with
a randomly drawn method, the scripts always with Lanczos. Median PSNR between the two 512x512
inputs: 48.8 dB where training drew bicubic (168 images), 41.3 dB bilinear (166), 32.4 dB area, i.e. pixel
blocks (166). The benchmarks have the same difference from training. Use the manifest for anything
compared with benchmark numbers; use `lq/` only to feed the model without the x4 step (`upscale=1`).

The degradation is `scalesr.data.satext.degraded` with `configs/degradation.yaml`, one CPU thread, seed =
first 4 bytes of sha256("SALT:lq:ID") shifted right by one. Use the files; do not make them again.

## Lines a Phase-2 training configuration needs

```yaml
data:
  exclude_ids: /work/pixeltair_runs/phase1/dev_split/phase2_exclude_ids.txt
  exclude_ids_sha256: aa93c3020056944c77a8dfecb4a2e0d7d2ee72341b5ba18293462726817eedde
```

The hash is `ids_sha256` of the sorted ids, not the hash of the file. Training then has 117,784 images
(559 fewer). Checked with `build_dev_split.py --output <this folder> --check`.

## Caveats

1. **Not held out from the existing runs.** These images were in the training pool of all six existing runs
   and were never held out from them. Each run drew 5,000 x 16 = 80,000 presentations from 118,343
   images with a shuffled loader, so not every image was necessarily seen. The split is held out only
   for runs trained with the new exclusion list. Comparing such a run with an existing checkpoint on
   this split favours the existing checkpoint.
2. **The trainer's built-in validation does not change.** `SATextDataset.held_out` contains crops that are left
   out WITHOUT being listed. The new list names every crop of the development sources, so none is
   added: `held_out` is the same 152 siblings of test images as before (checked, same id hash). Therefore
   `weights/pixeltair_validation_inputs.safetensors` and its `inputs_sha256` stay valid, and
   `scripts/build_validation_inputs.py` need not be run. The development split is not part of that
   validation; it has to be scored separately. If only the 500 development ids were listed, their 59
   siblings would enter `held_out`, and with `validation.every` above 0 the trainer would stop with
   "validation.inputs is not made from the held-out images of this data set". An existing run cannot be
   resumed with the new list: the set of training ids is part of the experiment that a resume compares.
3. **Training degradation, not the benchmark's levels.**
   - The three folders named in the task hold images and a viewing script, no degradation config or code;
     their SA-Text level folders are byte-identical to the test images the manifests use.
   - No config labelled level 1, 2 or 3 was found in the project, TAIR, UniT or DiT4SR folders searched. The TAIR
     training config has the same ranges as ours; UniT/DiT4SR's `params_realesrgan.yml` is milder but unlabelled.
   - So level 2 cannot be reproduced from disk. For scale, median PSNR of the enlarged input against the
     clean image (first 500 rows): level 1 21.9, level 2 21.9, level 3 20.5, this split 20.2 dB
     (different images, so only a rough guide: this split is about as hard as level 3).
4. **End-to-end spotter scores need extra work.** `scripts/oracle_text.py` reads the manifest as it is, but
   `scripts/eval/run_eval.py` knows only the data sets `realtext` and `satext`, each with its own
   ground-truth files. Spotter ground truth for this split has not been made.
