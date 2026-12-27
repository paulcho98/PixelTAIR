# PixelTAIR Phase 2, Stage A (public copy of the result files)

Stage A of the ScaleSR-first Phase-2 plan: three matched partial-guidance training runs (condition-gated OCR
loss) and two zero-training diagnostics on the Stage-1 model `bind_ocr_loss`. State of 27 December 2026, about
20:45 KST: both diagnostics are complete; the training change is implemented and reviewed; no Stage-A run has
been trained yet.

| file | content |
|---|---|
| `FOR_PLANNING_SESSION.md` | START HERE: the two results in short, the state of the training runs, nine open questions |
| `STAGE_A_REPORT.md` | status log and every result table (the execution session's working record) |
| `spec/STAGE_A_SPEC.md` | definitions, the three gates, the four arms, the read-out, fixed before results |
| `trace_937_883/summary.md` | per-word trace: where the native reader's 937 words go (883 by TESTR) |
| `grounded_kv_probe/summary.md` | four-arm grounded word KV probe: all tables, both span rules, paired differences |
| `grounded_kv_probe/conditions.csv`, `background.csv` | the same numbers as tables |
| `grounded_kv_probe/HOW_THE_ARMS_WERE_BUILT.md` | teacher forcing, token spans, re-indexing, the checks and their tolerances |
| `grounded_kv_probe/HOW_THE_SCORES_ARE_DEFINED.md` | hinted / unhinted groups, hint status, background regions, denominators |

As in the rest of this repository, personal information is replaced by placeholders (`/work`, `/envs/...`,
`/config`, `/secrets`, `labuser`, `user`, `other-session`, `wandb-entity`), so the files name paths that do not
exist as such. Not here: the Phase-2 code (uncommitted), review transcripts, restored images, per-word tables.
