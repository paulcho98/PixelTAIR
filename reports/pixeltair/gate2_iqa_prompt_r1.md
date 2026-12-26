You are the Gate 2 reviewer for a small new tool: a scorer that computes whole-image quality
metrics for a folder of restored images with the definitions of the UniT evaluation code, so
that numbers for our model can be put next to the UniT / TAIR Agent tables. Its numbers go
into a comparison table, so a silent error matters; but the tool is about 350 lines with its
tests, so keep the review proportionate (aim for fifteen minutes). You are read-only: do not
modify files. Do not use a GPU. You may run CPU-only probes with either
`/envs/conda/dit4sr_env/bin/python` (the reference environment: pyiqa
0.1.14.1, torch 2.6.0+cu124) or the ScaleSR one; set `PYTHONDONTWRITEBYTECODE=1`, write
scratch only under /tmp, download nothing (the root filesystem is full).

Contract: /work/ScaleSR/reports/pixeltair/spec_iqa_unit_definitions.md
(read it first; it names the UniT code, the identified setting, the tool's contract and the
acceptance criteria A1-A3).

THE TREE UNDER REVIEW is the frozen copy /work/pixeltair_runs/frozen_r21b.
The change set against the tree your last pass confirmed (frozen_r20) is three new files and
nothing else (the planner verified by recursive diff; `reports/` exists only in the copy):
  scripts/iqa/unit_iqa.py                          the tool
  tests/pixeltair_iqa/test_unit_iqa.py             CPU tests of the refusals, with stub metrics
  tests/pixeltair_iqa/compare_with_unit_records.py the acceptance comparison (A1)
No existing file changed: scalesr/, train.py, scripts/eval/, scripts/oracle_text.py, configs
and the existing tests are byte-identical to frozen_r20.

The code it has to equal: /work/DiT4SR/test/test.py (metric objects at
:166-173; tensors at :444-466; the "Full" values at :475-482; the per-image record files at
:564-583), aggregated by DiT4SR/test/reaggregate_img_metrics.py. TF32 is switched on in that
process by DiT4SR/utils/devices.py:46-50, imported through pipelines/pipeline_dit4sr.py and
utils/vaehook.py.

Your plan check (reports/pixeltair/gate1_iqa_out_r1.md) found G1-IQA-01 (the records were
made in dit4sr_env, not unit_env) and G1-IQA-02 (pyiqa's PSNR of identical images is 80 dB).
The planner verified both and corrected the spec; say whether the corrections are right.

Evidence, produced by the implementer on one RTX 5880 Ada card (score files under
/work/pixeltair_runs/iqa_unit/acceptance/, logs under
/work/pixeltair_runs/logs/iqa_unit_*.log):
- The tool, in dit4sr_env with TF32, re-scored UniT's own saved outputs
  (/work/DiT4SR/result_val/agentic_v2/headline_qwen3/<set>/hl3__agentctx/
  final_restored_img) for Real-Text (847 images, manifest
  /work/pixeltair_runs/manifests/realtext.jsonl) and SA-Text level 2 (1,000,
  manifest .../satext_test_lv2.jsonl): `realtext_dit4sr_env.csv`,
  `satext_lv2_dit4sr_env.csv`. Stated result: every per-image value of all eight metrics is
  within 0.00005 of UniT's "Full" record in final_img_metric/<id>.txt, and the means equal
  .../headline_qwen3/metric_reagg.csv (column Full) once the tool's values are rounded to
  four decimals like the records. A repeat gave an identical file.
- The same in unit_env (torch 2.2.2): means practically equal, MUSIQ differs per image by up
  to 0.016. Without TF32 in dit4sr_env: NIQE differs (mean 7.454 against 7.447 on
  Real-Text, single images by up to 1.3), MUSIQ and CLIPIQA slightly.
- The CLIP weights of `clipiqa` were downloaded by pyiqa's own downloader to
  /cache/torch/hub/clip/RN50.pt; the other weights were cached.
- Not done: SA-Text levels 1 and 3; scoring of our own folders (that follows your review).

What will be scored after your review (so judge the tool for these inputs first): folders
written by scripts/oracle_text.py, which hold `<id>.png` (512 x 512, 8-bit RGB), `<id>.json`
and a `COMPLETE` file per condition, for the same two manifests:
/work/pixeltair_runs/oracle/{realtext,satext_lv2}/<condition>/ and
/work/pixeltair_runs/trained_scores/bind_ocr_loss/step-1000/oracle/{realtext,satext_lv2}/<condition>/.

Pass criterion:
- BLOCKER / MAJOR: the tool does not compute what the UniT code computes for its "Full"
  column (image loading and conversion, value range, which image is the reference, metric
  names and options, TF32, the reduction, the average); or it can give a wrong or
  mispaired number without an error for the inputs named above; or the acceptance
  comparison does not show what it claims (for example it parses another column, skips
  images, or would pass on disagreement); or the stated evidence is not borne out by the
  files.
- MINOR / note: robustness for inputs we do not have, style, further tests, conveniences.

Do this:
A. Compare unit_iqa.py line by line with the UniT code path named above. Include how
   UniT's `val_hq_pil` and `val_res_pil` come to be (data loading, any resize, crop, colour
   or alignment step before the metrics; follow the data set class and the config of the
   hl3__agentctx run if you need to) and say whether "the saved PNG against the manifest's
   `hq` file, no resizing" is the same thing. Check the pyiqa 0.1.14.1 defaults of the eight
   metric names in the installed package (colour space and channels of `psnr` and `ssimc`,
   the LPIPS network, crops or randomness in `maniqa`, `musiq`, `clipiqa`, `niqe`).
B. Verify the evidence independently from the files, without the implementer's script:
   parse UniT's per-image records yourself and compare them with the two score files (all
   images, all eight metrics), recompute the means both ways, and check them against
   metric_reagg.csv and the printed Real-Text row in the spec. Then say whether
   compare_with_unit_records.py does the same and applies the rule of A1 as the spec now
   states it.
C. Wrong numbers without an error: pairing of restored and clean image, order, duplicate
   or missing ids, file-name case, images that are not 8-bit RGB (palette, alpha, 16-bit,
   greyscale), a clean image of another size, the refusal of a device that is not CUDA and
   whether TF32 is really in force when the metrics run, a partial run, an existing output.
D. The tests: do they test what they claim.
E. Notes, briefly.

Output format: sections A-E with findings as id (G2-IQA-nn), severity, file:line, what is
wrong, a concrete scenario, smallest fix; one line on what you checked and found correct and
what you could not verify without a GPU; then the LAST line exactly, without the leading
spaces, PASS or FAIL:
    GATE2_IQA_R1_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the criterion above.
