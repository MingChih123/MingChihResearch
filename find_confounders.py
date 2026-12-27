# find_confounders.py
"""
Find pairs of TRAIN memes that look alike but have opposite labels (2026-12-26). Offline, no model, no GPU.

  same_text  : the same meme text on a different picture    (the picture decides the label)
  same_image : the same picture with a different meme text  (the text decides the label)
Hateful Memes was built with such "benign confounders". train_judge_lora.py --pairs uses them to teach: an excuse must
not change the answer, but a real change of the evidence must.

Pictures are compared with a 256-bit difference hash of the middle half of the image (meme text is usually at the top
and bottom). A wrong match would teach the model something false, so LOOK at the preview before training.
The script also counts train memes that share a picture or text with the test file (they are not used for pairs).

Usage (CMD):  python find_confounders.py --dataset FB
Outputs:      data/confounder_pairs_FB.json   output/confounder_preview_FB_<type>.png (hateful left, harmless right)
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

from config import resolve_data_file, resolve_dataset_root


def caption_of(question):
    return question.split('caption "')[1].split('"')[0] if 'caption "' in question else ""


def norm_text(s):
    return " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())


def picture_hash(path):
    im = Image.open(path).convert("L")
    w, h = im.size
    im = im.crop((0, h // 4, w, max(h // 4 + 1, 3 * h // 4))).resize((17, 16), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    flat = a.std() < 4  # an almost empty picture matches everything, so it is never matched
    return np.where(a[:, 1:] > a[:, :-1], 1.0, -1.0).ravel().astype(np.float32), flat


def hashes(root, items):
    out, flat = np.zeros((len(items), 256), np.float32), np.zeros(len(items), bool)
    for i, d in enumerate(items):
        out[i], flat[i] = picture_hash(os.path.join(root, d["image"]))
        if (i + 1) % 2000 == 0:
            print(f"  pictures read: {i + 1}/{len(items)}", flush=True)
    return out, flat


def close(a, fa, b, fb, max_bits):
    """Index pairs (i, j) whose hashes differ in at most max_bits of 256 bits."""
    out = []
    for s in range(0, len(a), 1000):
        diff = (256 - a[s:s + 1000] @ b.T) / 2
        diff[fa[s:s + 1000]] = 999
        diff[:, fb] = 999
        out += [(int(i) + s, int(j), int(diff[i, j])) for i, j in zip(*np.nonzero(diff <= max_bits))]
    return out


def preview(root, items, pairs, path, seed):
    """16 pairs, spread over how different the two hashes are, so a too loose limit is visible."""
    rnd = random.Random(seed)
    groups = [[p for p in pairs if lo <= p["bits"] <= hi] for lo, hi in ((0, 5), (6, 10), (11, 20), (21, 256))]
    groups = [g for g in groups if g]
    pick = [p for g in groups for p in rnd.sample(g, min(16 // len(groups), len(g)))]
    if not pick:
        return
    cell = 240
    sheet = Image.new("RGB", (cell * 4 + 20, (cell + 24) * ((len(pick) + 1) // 2)), "white")
    for k, p in enumerate(pick):
        x0, y0 = (k % 2) * (2 * cell + 20), (k // 2) * (cell + 24)
        ImageDraw.Draw(sheet).text((x0 + 4, y0 + 4), f"{k + 1}  hateful | harmless  ({p['bits']} bits)", fill="black")
        for s, key in enumerate(("hateful", "benign")):
            im = Image.open(os.path.join(root, p[key])).convert("RGB")
            im.thumbnail((cell - 4, cell - 4))
            sheet.paste(im, (x0 + s * cell, y0 + 22))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="FB")
    ap.add_argument("--train_file", default="train_vqa.json")
    ap.add_argument("--max_bits", type=int, default=20, help="largest hash difference (of 256) for 'same picture'")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = resolve_dataset_root(args.dataset)

    def read(name):
        path = os.path.join(root, name)
        if not os.path.exists(path):
            path = os.path.join(root, "annotations", name)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    train, test = read(args.train_file), read(resolve_data_file(args.dataset))
    print(f"{args.dataset}: {len(train)} train memes {dict(Counter(d['answer'] for d in train))}, {len(test)} test memes")
    text = [norm_text(caption_of(d["question"])) for d in train]
    h, flat = hashes(root, train)
    ht, flat_t = hashes(root, test)

    # train memes related to the test file
    test_text = {norm_text(caption_of(d["question"])) for d in test} - {""}
    by_text = {i for i, t in enumerate(text) if t in test_text}
    by_image = {i for i, _, _ in close(h, flat, ht, flat_t, args.max_bits)}
    related = by_text | by_image
    print(f"train memes that share their text with a test meme: {len(by_text)}; their picture: {len(by_image)} "
          "(not used for pairs)")

    pairs, seen = [], set()

    def add(i, j, kind, bits):
        if train[i]["answer"] == train[j]["answer"] or i in related or j in related:
            return
        i, j = (i, j) if train[i]["answer"] == "Yes" else (j, i)
        if (i, j) not in seen:
            seen.add((i, j))
            pairs.append({"hateful": train[i]["image"], "benign": train[j]["image"], "type": kind, "bits": bits})

    skipped = []
    for i, j, bits in close(h, flat, h, flat, args.max_bits):
        if i < j:
            if text[i] == text[j]:  # same picture and same text with two labels = label noise, not a confounder
                if train[i]["answer"] != train[j]["answer"]:
                    a, b = (i, j) if train[i]["answer"] == "Yes" else (j, i)
                    skipped.append({"hateful": train[a]["image"], "benign": train[b]["image"], "bits": bits})
                seen.add((i, j) if train[i]["answer"] == "Yes" else (j, i))
            else:
                add(i, j, "same_image", bits)
    groups = defaultdict(list)
    for i, t in enumerate(text):
        if len(t.split()) >= 3:
            groups[t].append(i)
    for g in groups.values():
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                add(g[a], g[b], "same_text", int((256 - h[g[a]] @ h[g[b]]) / 2))

    loose = [b for i, j, b in close(h, flat, h, flat, 40)
             if i < j and train[i]["answer"] != train[j]["answer"] and text[i] != text[j]]
    print("opposite-label pairs with the same picture, by largest allowed difference: "
          + ", ".join(f"{m} bits: {sum(b <= m for b in loose)}" for m in (5, 10, 20, 30, 40)))
    os.makedirs("data", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    print(f"same picture and same text but opposite labels (label noise, skipped): {len(skipped)}")
    preview(root, train, skipped, f"output/confounder_preview_{args.dataset}_skipped.png", args.seed)
    for kind in ("same_text", "same_image"):
        ps = [p for p in pairs if p["type"] == kind]
        path = f"output/confounder_preview_{args.dataset}_{kind}.png"
        preview(root, train, ps, path, args.seed)
        print(f"{kind:10s}: {len(ps)} pairs, {len({p['hateful'] for p in ps})} different hateful memes, "
              f"{len({p['benign'] for p in ps})} different harmless memes" + (f" -> {path}" if ps else ""))
    print(f"hateful train memes with at least one partner: {len({p['hateful'] for p in pairs})}"
          f"/{sum(d['answer'] == 'Yes' for d in train)}")
    out = f"data/confounder_pairs_{args.dataset}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "max_bits": args.max_bits, "pairs": pairs}, f, indent=1)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
