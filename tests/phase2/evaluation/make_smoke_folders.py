"""Three CONDITION folders of eight Real-Text images, cut from existing restorations, for a smoke run (CPU).

    python make_smoke_folders.py NEW_FOLDER

Writes NEW_FOLDER/{truth.jsonl,no_text,ground_truth_words,native_reader_words}. Copies only; prints the
command of the smoke run. The images are the first that have candidates of the reader and two words or more.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/phase2/evaluation"))
import build_conditions
import conditioning
import conventions
from conventions import RUNS, common

STEP = RUNS / "trained_scores/bind_ocr_loss/step-5000/oracle/realtext"
SOURCES = {"no_text": STEP / "C0", "ground_truth_words": STEP / "C4", "native_reader_words": build_conditions.READER_WORDS.parent / "restored/C4"}


def main():
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(parents=True)
    rows = common.parse_manifest(conventions.MANIFESTS["realtext"][0].read_bytes())
    reader = {row["id"]: row["instances"] for row in common.parse_manifest(build_conditions.READER_WORDS.read_bytes())}
    rows = [row for row in rows if len(reader[row["id"]]) > 1 and len(row["instances"]) > 1][:8]
    common.write_text(folder / "truth.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    for name, source in SOURCES.items():
        (folder / name / "C4").mkdir(parents=True)
        hints = []
        for row in rows:
            shutil.copyfile(source / (row["id"] + ".png"), folder / name / "C4" / (row["id"] + ".png"))
            shutil.copyfile(source / (row["id"] + ".json"), folder / name / "C4" / (row["id"] + ".json"))
            given = {"no_text": [], "native_reader_words": reader[row["id"]]}.get(name)
            if given is None:
                given = [dict(row["instances"][n], instance_index=n) for n in conditioning.selected(row["instances"])]
            hints.append(json.dumps({"id": row["id"], "instances": given}, ensure_ascii=False) + "\n")
        shutil.copyfile(source.parent / "run.json", folder / name / "run.json")
        common.write_text(folder / name / "hints.jsonl", "".join(hints))
        common.write_text(folder / name / "COMPLETE", "%d\n" % len(rows))
    print("score_conditions.py all --output %s/scores --card N --set realtext --manifest %s/truth.jsonl %s --no-text no_text "
          "--pair native_reader_words:no_text --pair ground_truth_words:native_reader_words" % (
              folder, folder, " ".join("--condition %s=%s/%s" % (name, folder, name) for name in SOURCES)))


if __name__ == "__main__":
    main()
