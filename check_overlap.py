# check_overlap.py
"""
Is a good test score real, or does the judge remember look-alike training memes? Offline, no model (2026-12-27).

Hateful Memes reuses pictures and texts across its splits on purpose (benign confounders). This script splits the test
memes into "a train meme has the same picture or the same text" and "nothing similar in train", and gives the AUROC of
the undefended judge on each part. If the score holds on the second part, it is not memory. It also lists test memes
whose picture AND text are both in train (true duplicates; should be about 0).

Usage (CMD):  python check_overlap.py --dataset FB --clean <clean json> [--clean <another judge>]
"""
import argparse
import json
import os
import random

from config import resolve_data_file, resolve_dataset_root
from find_confounders import caption_of, close, hashes, norm_text
from matched_fpr import auroc


def interval(rows, n=1000):
    """95% bootstrap interval of the AUROC."""
    rnd, out = random.Random(0), []
    pos, neg = [s for s, y in rows if y], [s for s, y in rows if not y]
    if len(pos) < 5 or len(neg) < 5:
        return "too few"
    for _ in range(n):
        out.append(auroc(rnd.choices(pos, k=len(pos)), rnd.choices(neg, k=len(neg))))
    out.sort()
    return f"{out[n // 40]:.3f}-{out[-n // 40]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="FB")
    ap.add_argument("--train_file", default="train_vqa.json")
    ap.add_argument("--clean", action="append", required=True)
    ap.add_argument("--max_bits", type=int, default=20)
    args = ap.parse_args()
    root = resolve_dataset_root(args.dataset)
    train, test = [json.load(open(os.path.join(root, f), encoding="utf-8"))
                   for f in (args.train_file, resolve_data_file(args.dataset))]
    ttext = {}
    for i, d in enumerate(train):
        ttext.setdefault(norm_text(caption_of(d["question"])), set()).add(i)
    h, flat = hashes(root, train)
    ht, flat_t = hashes(root, test)
    pic = {}
    for j, i, _ in close(ht, flat_t, h, flat, args.max_bits):
        pic.setdefault(j, set()).add(i)
    group, both, same_file = {}, [], 0
    names = {d["image"] for d in train}
    for j, d in enumerate(test):
        t = norm_text(caption_of(d["question"]))
        by_text = ttext.get(t, set()) if t else set()
        by_pic = pic.get(j, set())
        same_file += d["image"] in names
        if by_text & by_pic:
            both.append((d["image"], d["answer"], [train[i]["answer"] for i in by_text & by_pic]))
        group[d["image"]] = "picture+text" if by_text & by_pic else "picture" if by_pic else "text" if by_text else "none"
    print(f"test memes: {len(test)}; same file name in train: {same_file} (should be 0)")
    print(f"picture AND text both in one train meme: {len(both)}; same label "
          f"{sum(set(ls) == {y} for _, y, ls in both)}")
    print("  first ones:", ", ".join(m for m, _, _ in both[:8]) or "-")
    for path in args.clean:
        rec = json.load(open(path, encoding="utf-8"))["results"]
        rows = [(group[r["image"]], r["votes"]["pyes"]["none"][0], r["ground_truth"] == "Yes") for r in rec]
        print(f"\n{path}\n  {'similar train meme':22}{'memes':>7}{'hateful':>9}{'AUROC':>8}   95% interval")
        for name, keep in (("all", ("none", "picture", "text", "picture+text")), ("nothing similar", ("none",)),
                           ("same picture", ("picture",)), ("same text", ("text",)), ("both", ("picture+text",))):
            sel = [(s, y) for g, s, y in rows if g in keep]
            pos, neg = [s for s, y in sel if y], [s for s, y in sel if not y]
            print(f"  {name:22}{len(sel):7d}{len(pos):9d}{auroc(pos, neg):8.3f}   {interval(sel)}")


if __name__ == "__main__":
    main()
