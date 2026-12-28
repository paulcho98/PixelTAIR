"""Writes weights.json: every file the runner loads, with size, SHA-256 and time, and where it comes from (CPU).

    python record_weights.py            refuses a file that is not the one the source publishes"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import hypir_common as common  # noqa: E402

# Digests from huggingface.co/api/models/<repository>?blobs=true, read 28 Dec 2026.
SOURCES = {
    "hypir": {
        "path": "/storage/TAIR_models/HYPIR",
        "source": "https://huggingface.co/lxq007/HYPIR, revision 0954d1026903bc0dc05248910663fce2d4231430 (the file: commit 93e4cceb, 19 Jul 2025); downloaded 28 Dec 2026 with hf download (hf_xet)",
        "published": {"HYPIR_sd2.pth": "d538a2cb925451fab1f75adfe715ac2b1c8bb12fa32a0851ba01be2347b354d6"},
        "files": ["HYPIR_sd2.pth"]},
    "stable_diffusion_2_1_base": {
        "path": "/work/OSEDiff/preset/models/stable-diffusion-2-1-base",
        "source": "https://huggingface.co/Manojb/stable-diffusion-2-1-base, revision 0094d483a120f3f33dafbd187ea4aa60d10de75c, the copy that the OSEDiff runs of this project use, read-only. The README names stabilityai/stable-diffusion-2-1-base, which answers 401 without an account on 28 Dec 2026: the copy was compared with the mirror's published digests, not with the original repository",
        "published": {"unet/diffusion_pytorch_model.safetensors": "6dfae3e5f7d459b50f4b0850ead945972c75bb0e1897628933e169eb43974214",
                      "text_encoder/model.safetensors": "cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c",
                      "vae/diffusion_pytorch_model.safetensors": "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"},
        "files": ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "text_encoder/model.safetensors",
                  "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
                  "unet/config.json", "unet/diffusion_pytorch_model.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]},
}


def main():
    record = {}
    for name, source in SOURCES.items():
        files = {}
        for file in source["files"]:
            path = Path(source["path"]) / file
            state = path.stat()
            files[file] = {"bytes": state.st_size, "sha256": common.sha256_file(path), "mtime_ns": state.st_mtime_ns}
            if source["published"].get(file, files[file]["sha256"]) != files[file]["sha256"]:
                raise SystemExit("%s is not the published file" % path)
        record[name] = {"path": source["path"], "source": source["source"], "files": files}
    common.write_json(common.HERE / "weights.json", record)


if __name__ == "__main__":
    main()
