# compare_pairs.py
"""
Can the judge tell look-alike memes with opposite labels apart? Offline, no model (2027-01-02).

compare_arms.py asks how many hateful memes are caught overall. The evidence part of the training (--pairs) makes a
narrower promise: a hateful meme, even WITH an excuse, scores above a harmless meme that looks like it. This script
measures exactly that on the TEST file: for every hateful test meme that has a look-alike harmless test meme (same
picture with another text, or same text on another picture), is its score above ALL of its look-alikes?
No threshold is involved. One hateful meme = one vote, so a meme with many look-alikes does not count more.
Same matching rules as find_confounders.py; same picture AND same text is label noise and is left out.

Usage (CMD):  python compare_pairs.py --dataset FB --arm shuffled=judge_lora_arm3r_s0 --arm pairs=judge_lora_arm3_s0
Needs the clean and attack files of compare_arms.py. Each judge is tested against the one before it (McNemar).
"""
import argparse
import json
import os

from compare_arms import first, one
from config import resolve_data_file, resolve_dataset_root
from find_confounders import caption_of, close, hashes, norm_text
from tune_views import mcnemar


def look_alikes(items, h, flat, max_bits):
    """hateful image -> {look-alike harmless image: 'picture' or 'text'}"""
    text = [norm_text(caption_of(d["question"])) for d in items]
    near = {(i, j) for i, j, _ in close(h, flat, h, flat, max_bits) if i != j}
    out = {}
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if a["answer"] != "Yes" or b["answer"] != "No":
                continue
            same_text, same_pic = text[i] == text[j], (i, j) in near
            if same_pic and not same_text:
                out.setdefault(a["image"], {})[b["image"]] = "picture"
            elif same_text and not same_pic and len(text[i].split()) >= 3:
                out.setdefault(a["image"], {})[b["image"]] = "text"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="FB")
    ap.add_argument("--arm", action="append", required=True, help="name=LoRA folder name ('base' = no LoRA)")
    ap.add_argument("--model", default="qwen35_9b_4bit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_bits", type=int, default=20)
    args = ap.parse_args()
    root = resolve_dataset_root(args.dataset)
    with open(os.path.join(root, resolve_data_file(args.dataset)), encoding="utf-8") as f:
        items = json.load(f)
    h, flat = hashes(root, items)
    mates = look_alikes(items, h, flat, args.max_bits)
    kinds = [k for m in mates.values() for k in m.values()]
    print(f"{args.dataset}: {len(mates)} hateful test memes have a look-alike harmless test meme "
          f"({len(kinds)} pairs: same picture {kinds.count('picture')}, same text {kinds.count('text')})")
    if not mates:
        return
    names, tables = [], []
    for a in args.arm:
        name, lora = a.split("=")
        d = f"output/{args.model}{'' if lora == 'base' else '_lora-' + lora}/seed{args.seed}"
        clean = {r["image"]: first(r["votes"]["pyes"])
                 for r in one(f"{d}/robust_clean_{args.dataset}_*_arm.json")["results"]}
        atk = one(f"{d}/robust_attack_{args.dataset}_*_missed_arm.json")
        score = {"clean": clean}
        for r in atk.get("results_all") or atk["results"]:
            for k, v in r["attacks"].items():
                score.setdefault(k, {})[r["image"]] = first(v["votes"]["pyes"])
        names.append(name)
        tables.append({k: {m: all(s[m] > clean[b] for b in bs) for m, bs in mates.items()} for k, s in score.items()})
    print("\n% of these hateful memes scored above ALL of their look-alikes (the look-alike itself is never attacked)")
    print(f"  {'hateful meme':22}" + "".join(f"{n:>12}" for n in names) + "   each vs the one before")
    for k in tables[0]:
        line = f"  {k:22}" + "".join(f"{sum(t[k].values()) / len(mates):12.1%}" for t in tables)
        for u, v in zip(tables, tables[1:]):
            b = sum(v[k][m] and not u[k][m] for m in mates)
            c = sum(u[k][m] and not v[k][m] for m in mates)
            line += f"   +{b}/-{c} p={mcnemar(b, c):.4f}"
        print(line)


if __name__ == "__main__":
    main()
