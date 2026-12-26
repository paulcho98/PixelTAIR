You are doing round 2 (the final round) of a Gate 1 sanity pass on a plan. This is NOT an
adversarial design review and NOT a code review: no code for this plan exists yet. You are
read-only. Do not modify files.

Plan under review (revision 2):
  /work/ScaleSR/reports/pixeltair/spec_c1_localized_text.md

Repository the plan targets:
  /work/ScaleSR   (branch pixeltair-c1 off commit 722e4d1; no code changes yet)

Round 1 (a previous reviewer session) reported six findings, all accepted:
  F1 `<think>\n` is not a token-prefix of the base prefix (the tokenizer merges `\n\n`);
     attach after `<think>\n\n` (n = 371).
  F2 the reference append mask allows a token to attend to itself.
  F3 image columns are not "always visible" above grid 16 (sliding window).
  F4 all 1,000 SA-Text-test images are inside the proposed training json.
  F5 the evaluator's coco `rec` field loses non-ASCII characters; strings must come from
     the original annotations.
  F6 the TESTR Real-Text ground-truth archive (July) has 932 entries, the manifest 847.

Part A. For each of F1..F6, state RESOLVED or NOT RESOLVED against revision 2, with the
plan line you relied on.

Part B. Revision 2 adds new material: section 4.5 (OCR loss with a PARSeq recognizer),
the DINOv3 weight conversion and the four training configs in section 4.3, the scoring
wrapper in section 4.4, and acceptance tests 11-15. Sanity-check ONLY the new material,
and only for these three classes of problem:

1. EXISTENCE: something the plan names or relies on does not exist or does not behave as
   assumed. Verify against the files, not from memory. Points worth checking:
   - `/work/ScaleSR/weights/parseq-bb5792a6.pt` and the read-only checkout
     `/collaborator/Agent/models/parseq`: what the checkpoint contains, the input
     size and charset, whether the model code (strhub/models/parseq/model.py and its
     modules) can be used without pytorch_lightning, whether an encoder-feature output
     and a cross-entropy against a tokenized transcription are obtainable with gradients
     flowing to the input image (look for no_grad decorators or detached paths).
   - `/work/ScaleSR/weights/timm_convnext_large.dinov3_lvd1689m/model.safetensors`
     versus the keys `scalesr/losses/features.py::DINOFeatures` loads with strict=True
     through `scalesr/third_party/dinov3/convnext.py`: is a key-for-key conversion well
     defined (every expected key has a source, shapes compatible, including linear vs
     conv layouts and the `norm` / `norms.3` entries)?
   - The SA-Text polygon layout the crop relies on (16 points: 8 along the top edge in
     reading order, then 8 along the bottom edge reversed) in
     `/mnt/sdb/text_restoration/tair_published/sa_text/restoration_dataset.json`.
   - `/work/TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip` and the
     SA-Text-test ground truth, and whether the spotter evaluation code in
     `/work/TAIR_eval/{TESTR,ABCNetv2}` can be driven from a wrapper with
     an explicit ground-truth path without editing those repos.
   - Where the trainer's "final output" lives (`scalesr/trainer.py`,
     `scalesr/models/training.py`, `scalesr/losses/objectives.py`) so an extra loss term
     on it is well defined, and whether `weight_config` / `load_model` can carry the new
     config sections.
2. CONTRADICTION: two statements in the plan cannot both hold.
3. UNIMPLEMENTABLE: a requirement or acceptance test that cannot be satisfied as written.

Do not report style, alternative designs, nice-to-haves, or risks that only real code can
settle. If a point is a judgment call rather than one of the three classes, leave it out.

Output format:
- Part A: six lines.
- Part B: for each finding an id (G1, G2, ...), the class, the plan section, the evidence
  as `path:line` plus a one-line quote or paraphrase, and the smallest change to the plan
  that resolves it.
- Then one line listing what you checked and found correct.
- The LAST line of your answer must be exactly one of:
    GATE1_VERDICT: PASS
    GATE1_VERDICT: FAIL
  written without the leading spaces. FAIL only if a round-1 finding is NOT RESOLVED or a
  new finding makes the plan unimplementable or wrong as written; minor findings with an
  obvious fix still count as PASS, listed above it.
