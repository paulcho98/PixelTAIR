# Image-quality metrics with the UniT definitions: a scorer for folders of restored images

Status: spec, 2026-12-25. Owner's decision: use the UniT definitions and identify the setting
behind the published table. Author: the planning session. Small tool; keep it small.

## Why

Our evaluation harness (scripts/eval/) scores text (TESTR, ABCNet v2, recognizer crops) and
compares conditions inside and outside the text boxes. It does not give the whole-image
quality numbers that the UniT / TAIR Agent tables list (PSNR, SSIM, LPIPS, DISTS, NIQE,
MANIQA, MUSIQ, CLIPIQA). ScaleSR's own scripts/evaluate.py uses other definitions (Y-channel
PSNR and SSIM, maniqa-pipal, clipiqa+, no NIQE), so its numbers cannot be put next to UniT's.

## The setting behind the published table (identified by the planner, to be confirmed by A1)

- Code: /work/DiT4SR/test/test.py. Metrics are made at :166-173 with
  `pyiqa.create_metric(name, device=...)` for the names `psnr`, `ssimc`, `lpips`, `dists`,
  `niqe`, `musiq`, `maniqa`, `clipiqa`, all with pyiqa's defaults.
- Images (:444-466): the restored image is saved as `<id>.png` and THAT 8-bit image is
  converted with `torchvision.transforms.ToTensor()` to float32 in [0, 1], batch of one,
  clamped to [0, 1]; the clean image `val_hq_pil` likewise. Every metric is called as
  `metric(restored, clean)` and reduced with `torch.mean(...).item()` (:475-482), the
  no-reference ones too.
- The script writes four variants per image to `final_img_metric/<id>.txt`: Full, Full (Norm),
  Crop (Avg), Crop Norm (Avg). THE PUBLISHED ROW IS "Full": whole image, no min-max
  normalisation, no crops. Evidence: DiT4SR/AAAI_Paper/suppl/supple_tab/metric_ir.tex names
  its source as `result_val/agentic_v2/headline_qwen3/metric_reagg.csv, realtext,
  hl3__agentctx, Full`, and that file's means are the printed row:
  PSNR 24.09, SSIM 0.7892, LPIPS 0.2718, DISTS 0.2210, NIQE 7.447, MANIQA 0.4191,
  MUSIQ 58.33, CLIPIQA 0.5706 (Real-Text, 847 images).
- Aggregate: the arithmetic mean over all images of the test set
  (DiT4SR/test/reaggregate_img_metrics.py).
- Environment that produced them (corrected after the plan check, G1-IQA-01):
  /envs/conda/dit4sr_env (pyiqa 0.1.14.1, torch 2.6.0+cu124, torchvision
  0.21.0+cu124), as the run logs show
  (DiT4SR/result_val/agentic_v2/logs/fullset_ctx/realtext__hl3__agentctx_a1_*.log and
  fullset_52/satext_lv2__hl3__agentctx_a1_*.log). The weights were then read from
  /labuser_home/.cache/torch/hub/pyiqa/, which no longer exists; files of the same names
  (MANIQA `ckpt_koniq10k.pt`, MUSIQ, DISTS, LPIPS alex, NIQE parameters) are now in
  /cache/torch/hub/pyiqa/, the `TORCH_HOME` of the shell. The CLIP
  weights of `clipiqa` were not seen there: find where pyiqa keeps them. RUN THE TOOL IN
  dit4sr_env. The environment unit_env has the same pyiqa version with torch 2.2.2; whether
  it gives the same numbers is for A1 to show, not to be assumed.
- TF32 (found by the implementer, verified by the planner): UniT's process computes float32
  matrix products and convolutions on the card in TF32. test.py does not set it itself: it
  imports pipelines/pipeline_dit4sr.py, that utils/vaehook.py (:72), that utils/devices.py,
  which switches `torch.backends.cuda.matmul.allow_tf32` and `torch.backends.cudnn.allow_tf32`
  on at import (:46-50). PyTorch's default for matrix products is off. Without it the records
  are NOT reproduced: on Real-Text the NIQE mean becomes 7.454 instead of 7.447 and single
  images differ by up to 1.3; MUSIQ and CLIPIQA move slightly. The tool therefore switches
  TF32 on and needs a CUDA card; it refuses another device.
- No FID: test.py computes none, and the current table has none. Out of scope.
- The other three variants are out of scope.

## The tool

`scripts/iqa/unit_iqa.py` (new folder; nothing under scripts/eval/, whose files are hashed
into every evaluation report, and nothing under scalesr/ or train.py, which are hashed into
every checkpoint).

    <dit4sr_env python> scripts/iqa/unit_iqa.py --manifest M.jsonl --images FOLDER \
        --output OUT.csv [--device cuda:0]

- Input: a manifest as scripts/oracle_text.py and scripts/eval/ use (one JSON object per
  line with `id` and `hq`), and a folder with `<id>.png` for exactly the manifest's ids:
  a missing image or a `.png` that the manifest does not name is an error. Other files in
  the folder (`<id>.json`, `COMPLETE`) are ignored.
- The clean image is the manifest row's `hq` file. No resizing anywhere: the restored and the
  clean image must have the same size, else an error naming the image.
- Computation: exactly as in "The setting" above, in the dit4sr_env environment. Runs without
  the scalesr package (standard library, torch, torchvision, PIL, pyiqa).
- Output: OUT.csv with one row per image (`id` and the eight values, full float precision)
  and a last row `mean`; next to it OUT.json with the provenance: manifest path and sha256,
  image folder, number of images, the metric names, versions of pyiqa, torch and torchvision,
  sha256 of this script, device, date. An existing OUT.csv is refused.
- A value that is not finite is an error naming the image and the metric. (Corrected after
  the plan check, G1-IQA-02: pyiqa's PSNR of two identical images is 80 dB, not infinite, so
  identical images are not a case this check has to catch, and no special handling is asked.)

## Acceptance

A1. THE DEFINITIONS ARE THE PUBLISHED ONES. Score UniT's own saved outputs with the tool and
    compare with UniT's own records:
    - Real-Text: images `DiT4SR/result_val/agentic_v2/headline_qwen3/realtext/hl3__agentctx/final_restored_img`
      (847), manifest `/work/pixeltair_runs/manifests/realtext.jsonl`.
    - SA-Text level 2: `.../headline_qwen3/satext_lv2/hl3__agentctx/final_restored_img`
      (1,000), manifest `.../manifests/satext_test_lv2.jsonl`.
    Per image, against the "Full" column of `final_img_metric/<id>.txt` (four decimals);
    means against `metric_reagg.csv` (column Full) and, for Real-Text, the printed row above.
    Pass (rule for the means corrected by the planner after the first acceptance run): at
    least 99 % of the images differ by at most 1e-3 from their record, for every metric; and
    the mean of the tool's values, each rounded to four decimals as the records are, equals
    the recorded mean to six decimals. (UniT's means are averages of the four-decimal
    records; comparing an unrounded average with them at printed precision fails by
    accident when a mean sits on a rounding edge, as the MANIQA mean of SA-Text level 2
    does: 0.486150 against 0.486148 with every image within 0.00005.) The tool itself keeps
    and averages full-precision values. For a metric that misses: measure its own
    repeatability (score the same folder twice) and report what explains the difference;
    do not widen the tolerance silently. This also proves that the manifest's `hq` files are
    the clean images UniT used.
A2. The file names of UniT's outputs are the manifest ids (847 and 1,000), nothing missing.
A3. Refusals: a missing image, an extra `.png`, a wrong size, an existing output file. A
    small test that runs without a GPU and without the metric weights is enough
    (`tests/pixeltair_iqa/`), plus one tiny end-to-end run on a few images.

## Then (after the code review, not part of the implementation task)

Score our folders with the tool on one card of 4-7:
- released ScaleSR weights: `pixeltair_runs/oracle/{realtext,satext_lv2}/` conditions no text,
  sentence, bind (on disk C0, C1, C4);
- step-1,000 weights of the bind + OCR loss run:
  `pixeltair_runs/trained_scores/bind_ocr_loss/step-1000/oracle/{realtext,satext_lv2}/`
  conditions no text and bind (C0, C4).
Results under `pixeltair_runs/iqa_unit/`. Table next to the published Real-Text rows
(TeReDiff, DreamClear, DiT4SR, the group's own row).

## Limits to state with the numbers

- Text-aware restoration trades these metrics against legible text; the no-reference ones
  reward sharpness. They complete the picture; the text scores stay the headline.
- Ours has the ground-truth text; the published rows read the text themselves.
