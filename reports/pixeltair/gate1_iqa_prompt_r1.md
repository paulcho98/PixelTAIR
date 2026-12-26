You are the Gate 1 reviewer for a short plan. This is a LIGHT sanity pass, not a design
review: at most ten minutes. You are read-only: do not modify files, do not use a GPU.

The plan: /work/ScaleSR/reports/pixeltair/spec_iqa_unit_definitions.md
(a small tool that scores folders of restored images with the image-quality metric
definitions of the UniT evaluation code, and an acceptance check that reproduces UniT's
own recorded numbers). An implementer has already started building it; real code will be
reviewed separately. Your findings here are forwarded to the implementer.

Check ONLY these three things:
1. Existence: does everything the plan names actually exist and say what the plan claims?
   In particular: /work/DiT4SR/test/test.py at the cited lines (metric
   names, how the restored and clean tensors are made, which of the four variants is
   "Full"); DiT4SR/AAAI_Paper/suppl/supple_tab/metric_ir.tex and
   DiT4SR/result_val/agentic_v2/headline_qwen3/metric_reagg.csv (is the printed Real-Text
   row really the "Full" means of realtext / hl3__agentctx?); the result folders with
   final_restored_img and final_img_metric for realtext and satext_lv2; the manifests
   under /work/pixeltair_runs/manifests/ (do they carry `id` and `hq`, and
   do the ids match the file names of UniT's outputs?); the environment
   /envs/conda/unit_env with pyiqa 0.1.14.1; the claim that scripts/eval/
   is hashed recursively into evaluation reports and scalesr/ plus train.py into
   checkpoints, so that a new folder scripts/iqa/ changes neither.
2. Internal contradictions in the plan.
3. Requirements that cannot be implemented as written (for example: is the clean image
   that UniT's test.py loads really the manifest's `hq` file at the same size, or does
   UniT's data loading resize or crop it, so that "no resizing anywhere" could never
   reproduce the records? Look at how `val_hq_pil` is produced for Real-Text and SA-Text.)

Do not propose improvements, extra features or tests. Report at most the findings of these
three kinds, each as: id (G1-IQA-nn), what the plan says, what is actually there (file:line),
why it matters. If there is nothing, say so in one line. Then the LAST line exactly, without
the leading spaces, PASS or FAIL:
    GATE1_IQA_R1_VERDICT: PASS
FAIL only if something the plan relies on does not exist, contradicts itself, or cannot be
implemented as written.
