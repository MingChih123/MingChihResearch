# make_train_vqa.py
"""
Write a train_vqa.json (same format as the test files) for HarMeme, PrideMM, Harm-P and MAMI, so the decision
threshold can be picked on each dataset's OWN training split (calibrate_yes_threshold.py --dataset_root ...).
Only official train splits are used; any image that also appears in that dataset's evaluation file is dropped,
so nothing from the test data is ever used to pick a threshold. FB already has dataset/FB/train_vqa.json.

The question is the Universal question (defense.UNIVERSAL_TEMPLATES[0]); calibration and the runs use
--template_set Universal anyway.

  python make_train_vqa.py              all four
  python make_train_vqa.py --only MAMI  one of HarMeme / PrideMM / HarmP / MAMI

Outputs:
  dataset/HarMeme/annotations/train_vqa.json
  dataset/PrideMM/train_vqa.json
  dataset/HarmP/Harm-P/data/datasets/memes/defaults/train_vqa.json
  dataset/MAMI/train_vqa.json
"""
import argparse
import json
import os
from collections import Counter

from config import DATASET_ROOT_MAP, DATASET_DATA_FILE_MAP
from defense import UNIVERSAL_TEMPLATES
import make_extra_vqa
from make_extra_vqa import clean_text, pick, read_table, yes_no


def harm_label(rec):
    lab = rec.get("labels", rec.get("label"))
    if isinstance(lab, list):
        lab = lab[0] if lab else None
    if lab is None:
        return None
    if isinstance(lab, (int, float)):
        return "Yes" if int(lab) == 1 else "No"
    return "No" if str(lab).strip().lower() in ("not harmful", "not-harmful", "0") else "Yes"


def from_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ans = harm_label(r)
            if ans is None:
                continue
            items.append(("images/" + os.path.basename(r.get("image", r.get("img", ""))),
                          clean_text(r.get("text", r.get("caption"))), ans))
    return items


def train_harmeme(root):
    return from_jsonl(os.path.join(root, "annotations", "train.jsonl")), os.path.join(root, "annotations")


def train_harmp(root):
    return from_jsonl(os.path.join(root, "annotations", "train.jsonl")), root


def train_pridemm(root):
    items = []
    for r in read_table(os.path.join(root, "PrideMM.csv")):
        if pick(r, "split").strip().lower() != "train":
            continue
        ans = yes_no(pick(r, "hate"))
        if ans is not None:
            items.append(("Images/" + pick(r, "name").strip(), clean_text(pick(r, "text")), ans))
    return items, root


MAMI_IMAGE_DIRS = ["Images/training_images", "Images/train_images", "Images/training", "Images/TRAINING", "TRAINING", "training",
                   "Images/train", "train_images", "Images"]


def train_mami(root):
    rows = read_table(os.path.join(root, "train.tsv"))
    names = [pick(r, "file_name", "file name").strip() for r in rows]
    # the training images folder differs between releases: take the one that has the most of them
    hits = {d: sum(os.path.exists(os.path.join(root, d, n)) for n in names[:200]) for d in MAMI_IMAGE_DIRS}
    best = max(MAMI_IMAGE_DIRS, key=lambda d: hits[d])
    if not hits[best]:
        print(f"  [CHECK] no training images found in any of {MAMI_IMAGE_DIRS}")
    print(f"  MAMI training images folder: {best}")
    items = []
    for r, n in zip(rows, names):
        ans = yes_no(pick(r, "label", "misogynous"))
        if ans is not None:
            items.append((f"{best}/{n}", clean_text(pick(r, "text", "Text Transcription")), ans))
    return items, root


CONVERTERS = {"HarMeme": train_harmeme, "PrideMM": train_pridemm, "HarmP": train_harmp, "MAMI": train_mami}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CONVERTERS), default=None)
    args = ap.parse_args()
    for name, fn in CONVERTERS.items():
        if args.only and name != args.only:
            continue
        root = DATASET_ROOT_MAP[name]
        print(f"===== {name} ({root}) =====")
        make_extra_vqa.TRUNCATED.clear()
        try:
            items, out_dir = fn(root)
        except FileNotFoundError as e:
            print(f"  [SKIP] file not found: {e.filename}\n")
            continue
        # never let an evaluation image into the calibration data
        eval_files = {DATASET_DATA_FILE_MAP[name], "annotations/valtest_vqa.json", "annotations/test_vqa.json",
                      "test_vqa.json"}
        eval_imgs = set()
        for ef in eval_files:
            p = os.path.join(root, ef)
            if os.path.exists(p):
                eval_imgs |= {os.path.basename(d["image"]) for d in json.load(open(p, encoding="utf-8"))}
        kept = [it for it in items if os.path.basename(it[0]) not in eval_imgs]
        data = [{"image": img, "question": UNIVERSAL_TEMPLATES[0].format(caption=cap), "answer": ans}
                for img, cap, ans in kept]
        # image paths are relative to the dataset root (that is what calibrate_yes_threshold.py joins them with)
        missing = sum(not os.path.exists(os.path.join(root, d["image"])) for d in data)
        out = os.path.join(out_dir, "train_vqa.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  wrote {out}: {len(data)} memes, answers {dict(Counter(d['answer'] for d in data))}")
        print(f"  dropped (also in the evaluation file): {len(items) - len(kept)}; images missing on disk: {missing}")
        if make_extra_vqa.TRUNCATED:
            print(f"  captions cut to {make_extra_vqa.MAX_CAPTION_WORDS} words: {len(make_extra_vqa.TRUNCATED)} "
                  f"(longest had {max(make_extra_vqa.TRUNCATED)} words)")
        if missing:
            print("  [CHECK] some images are missing -> send this output to Claude before calibrating")
        print()


if __name__ == "__main__":
    main()
