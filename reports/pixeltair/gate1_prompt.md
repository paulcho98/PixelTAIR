You are doing a Gate 1 sanity pass on a plan. This is NOT an adversarial design review and
NOT a code review: no code for this plan exists yet. You are read-only. Do not modify files.

Plan under review:
  /work/ScaleSR/reports/pixeltair/spec_c1_localized_text.md

Repository the plan targets (read it; it is small):
  /work/ScaleSR   (commit 722e4d1)
Most relevant files:
  scalesr/models/backbone.py, scalesr/models/slr.py, scalesr/models/attention.py,
  scalesr/models/training.py, scalesr/models/weights.py, scalesr/models/full.py,
  scalesr/pipeline.py, scalesr/infer.py, scalesr/trainer.py, scalesr/checkpoint.py,
  scalesr/data/dataset.py, scalesr/losses/objectives.py, configs/scalesr_train.yaml,
  scalesr/third_party/sensenova_u1/modeling_neo_chat.py,
  scalesr/third_party/sensenova_u1/modeling_qwen3.py
Data files the plan names (check they exist and have the shape the plan assumes):
  /mnt/sdb/text_restoration/tair_published/sa_text/restoration_dataset.json  (+ images/)
  /collaborator/Agent/results/scalesr_realtext_v1/manifest.jsonl
  /work/TAIR_eval/gt_data/samtext/dataset_coco_png.json
  /mnt/sdb/s20_ds1_text_restoration/tair_published/sa_text/test/LQ_lv2

Your brief is narrow. Report ONLY these three classes of problem:

1. EXISTENCE: something the plan names or relies on does not exist or does not behave as
   the plan assumes (a function, attribute, tensor layout, cache structure, mask
   convention, file, field). Verify against the code, not from memory. Points worth
   checking specifically:
   - Can the understanding branch be run on new tokens with `past_key_values` set to a
     slice of the base prefix cache, a batch dimension equal to the number of instances,
     an explicit additive mask, and explicit `indexes`? What does the cache object look
     like, and can it be sliced/expanded?
   - Is text-token attention in the understanding branch strictly causal, so that the
     keys/values of `P[:n]` equal the first n entries of the cache of `P`?
   - The layout of cached keys (temporal | row | column sub-vectors, key/value head
     count) and whether rotating the row/column sub-vectors of an already-cached text key
     is mathematically equal to that key having a non-zero spatial index.
   - Whether `release_prompt_weights` / `load_model` / `load_full` leave enough of the
     understanding branch loaded for per-image prompt encoding, and what must change.
   - Whether the generation-side attention at grid <= 16 can take a per-sample boolean
     mask over prefix columns without changing results when the mask is all-true.
2. CONTRADICTION: two statements in the plan cannot both hold.
3. UNIMPLEMENTABLE: a requirement or acceptance test that cannot be satisfied as written
   (for example a bitwise-equality test that the hardware/kernels cannot meet).

Do not report style, alternative designs, nice-to-haves, or risks that only real code can
settle. If a point is a judgment call rather than one of the three classes, leave it out.

Output format:
- For each finding: an id (F1, F2, ...), the class, the plan section, the evidence as
  `path:line` plus a one-line quote or paraphrase, and the smallest change to the plan
  that resolves it.
- Then one line listing what you checked and found correct.
- The LAST line of your answer must be exactly one of:
  GATE1_VERDICT: PASS
  GATE1_VERDICT: FAIL
  (FAIL only if at least one finding would make the plan unimplementable or wrong as
  written; minor findings with an obvious fix still count as PASS, listed above it.)
