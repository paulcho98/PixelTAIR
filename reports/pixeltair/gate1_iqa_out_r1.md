<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

**G1-IQA-01 — Incorrect reference environment.** The plan (`spec_iqa_unit_definitions.md:33–36,55`) attributes the recorded scores to `unit_env`, Torch 2.2.2, and the `labmate` cache. Both actual runs used `dit4sr_env` and loaded weights from `/labuser_home/.cache/torch/hub/pyiqa/` (`DiT4SR/result_val/agentic_v2/logs/fullset_ctx/realtext__hl3__agentctx_a1_1784205941325528234_3682739.log:8,28–31` and `fullset_52/satext_lv2__hl3__agentctx_a1_1784265423306962563_227062.log:8,28–31`). That environment has Torch 2.6.0+cu124 (`dit4sr_env/lib/python3.9/site-packages/torch/version.py:4`). Both environments have pyiqa 0.1.14.1. A1 therefore compares across environments despite claiming the original environment.

**G1-IQA-02 — Identical-image PSNR is finite.** The plan (`spec_iqa_unit_definitions.md:61–63`) says identical images produce infinite PSNR and must be rejected. Installed pyiqa adds `eps=1e-8` to MSE (`unit_env/lib/python3.9/site-packages/pyiqa/archs/psnr_arch.py:20,39–40`), yielding 80 dB for identical images. The specified nonfinite-value check cannot detect that case.

GATE1_IQA_R1_VERDICT: FAIL
