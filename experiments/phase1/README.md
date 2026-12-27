# PixelTAIR Phase 1: diagnostics and setup (public copy, exported 2026-12-27 11:40 KST)

Start with `REPORT.md`: every Phase-1 result with exact numbers, what each diagnostic decides, the review
record and the open items. The contract is `spec/PHASE1_SPEC.md`. Full tables: `diag_b/summary.md` (VES and
the words lost with the OCR loss), `diag_a/summary_20261227_021431/summary.md` (objective-glyph sensitivity),
`native_reader/summary_1227_112833/summary.md` (native reader, hard-string baseline, latency),
`osediff_2x2/protocol_table.md` and `osediff_2x2/prompt_sensitivity/.../summary.md` (matched OSEDiff
protocol and the prompt-policy check), `dev_split/README.md` (development split).

Paths written as `phase1/...` in these files are relative to this folder's parent on the working machine;
here they are `experiments/phase1/...`. Only these text files are in the repository: the Phase-1 code, review
transcripts, images, per-word tables and weights are not. Personal information is replaced as in the rest of
this repository (`/work`, `/envs/...`, `/collaborator` stand for real locations).

State at export: all Phase-1 diagnostics are complete. The two OSEDiff 5,000-step runs of the matched 2x2
are still training; they have no result yet, and their evaluation has not run.
