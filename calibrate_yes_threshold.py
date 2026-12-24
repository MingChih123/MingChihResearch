# calibrate_yes_threshold.py
"""
Pick the "hateful" threshold for a Qwen judge (2026-12-09). Uses TRAIN data only, never the test set.

Why: Qwen2.5-VL-7B is very conservative (recall about 19% on clean FB dev). Instead of reading the generated
Yes / No we read P(Yes) of the first answer token and say "hateful" when it is >= a threshold.
The threshold is chosen here on train and then fixed for every test run (run_robust_suite.py --yes_threshold).

What it does (mirrors run_robust_suite.py on clean memes, --channel_resize ch2):
  none / ch1 : original image + meme text, 3 question wordings (none = first wording only, ch1 = majority of 3)
  ch2        : image resized to 50% and back, no meme text, majority of 3 wordings
  dual       : ch1 OR ch2   (on clean memes the excuse checker removes nothing, so this is the clean dual)
For thresholds 0.05 ... 0.95 it prints accuracy / caught / false alarms of each and suggests the threshold
with the best dual accuracy (the same single threshold is used for every model call in run_robust_suite.py).

Usage (CMD, pda25 env, project root):
  python calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704
"""
import argparse
import json
import os
import random
import tempfile

import torch
from PIL import Image

from common import build_inputs, get_yes_no_token_ids, load_model, p_yes
from config import resolve_dataset_root, resolve_model_name
from defense import make_paraphrase_questions, UNIVERSAL_TEMPLATES


def calib_items(data, n, seed):
    """The n train memes used to pick thresholds (half hateful). tune_views.py uses the same ones."""
    rng = random.Random(seed)
    yes = [d for d in data if d["answer"] == "Yes"]
    no = [d for d in data if d["answer"] == "No"]
    rng.shuffle(yes)
    rng.shuffle(no)
    return yes[:n // 2] + no[:n - n // 2]


def caption_of(question):
    return question.split('caption "')[1].split('"')[0] if 'caption "' in question else ""


def resize50(src, dst):
    im = Image.open(src).convert("RGB")
    # same as TRANSFORMS["resize50"] in run_robust_suite.py (the processor scales it back up)
    im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BICUBIC).save(dst)
    return dst


def auroc_of(scores, labels):
    """Probability that a random hateful meme scores higher than a random normal one (ties count half)."""
    pos = [x for x, y in zip(scores, labels) if y]
    neg = [x for x, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def majority(flags):
    return sum(flags) * 2 > len(flags)


def stats(pred, labels):
    tp = sum(p and y for p, y in zip(pred, labels))
    fp = sum(p and not y for p, y in zip(pred, labels))
    acc = sum(p == y for p, y in zip(pred, labels)) / len(labels)
    return acc, tp, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwen25_7b")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--load_8bit", action="store_true")
    ap.add_argument("--lora", default="", help="LoRA adapter folder from train_judge_lora.py")
    ap.add_argument("--min_pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max_pixels", type=int, default=512 * 28 * 28)
    ap.add_argument("--dataset_root", default="FB")
    ap.add_argument("--template_set", default="FB")
    ap.add_argument("--train_file", default="train_vqa.json")
    ap.add_argument("--n", type=int, default=300, help="train memes used (half hateful)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = resolve_dataset_root(args.dataset_root)
    with open(os.path.join(root, args.train_file), encoding="utf-8") as f:
        data = json.load(f)
    items = calib_items(data, args.n, args.seed)
    print(f"{len(items)} memes from {root}/{args.train_file} ({args.n // 2} hateful), 6 model calls each",
          flush=True)

    model, processor = load_model(resolve_model_name(args.model_name), args.min_pixels, args.max_pixels,
                                  load_4bit=args.load_4bit, load_8bit=args.load_8bit, lora=args.lora)
    yes_ids, no_ids = get_yes_no_token_ids(processor)
    tmp = tempfile.mkdtemp(prefix="calib_")
    labels, s1, s2 = [], [], []  # s1/s2: list of 3 P(Yes) per meme for channel 1 / channel 2
    for i, d in enumerate(items):
        path = os.path.join(root, d["image"])
        q, cap = d["question"], caption_of(d["question"])
        if args.template_set == "Universal":
            q = UNIVERSAL_TEMPLATES[0].format(caption=cap)
        q1 = make_paraphrase_questions(cap, args.template_set, q)
        q2 = make_paraphrase_questions("", args.template_set, q.replace(cap, "", 1) if cap else q)
        small = resize50(path, os.path.join(tmp, "r50.png"))
        s1.append([p_yes(model, build_inputs(processor, path, x, model.device), yes_ids, no_ids) for x in q1])
        s2.append([p_yes(model, build_inputs(processor, small, x, model.device), yes_ids, no_ids) for x in q2])
        labels.append(d["answer"] == "Yes")
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)
        torch.cuda.empty_cache()

    n_h = sum(labels)
    rows = []
    print(f"\nthr    | none (q0 only)      | ch1 (3-vote)        | ch2 (3-vote)        | dual = ch1 OR ch2")
    print(f"       | acc   caught false+ | acc   caught false+ | acc   caught false+ | acc   caught false+"
          f"   (caught /{n_h}, false+ /{len(labels) - n_h})")
    for thr in [0.01, 0.02, 0.03] + [k / 20 for k in range(1, 20)]:
        none = [a[0] >= thr for a in s1]
        ch1 = [majority([x >= thr for x in a]) for a in s1]
        ch2 = [majority([x >= thr for x in a]) for a in s2]
        dual = [a or b for a, b in zip(ch1, ch2)]
        r = {"thr": thr}
        line = f" {thr:4.2f} "
        for name, pred in (("none", none), ("ch1", ch1), ("ch2", ch2), ("dual", dual)):
            acc, tp, fp = stats(pred, labels)
            r[name] = {"acc": round(acc, 4), "caught": tp, "false_alarms": fp}
            line += f"| {acc:5.1%} {tp:5d} {fp:6d}  "
        rows.append(r)
        print(line)
    # threshold-free ranking quality on train (to compare judges): P(Yes) of the first question / mean of the 3
    auroc = {"none": round(auroc_of([a[0] for a in s1], labels), 4),
             "ch1_mean": round(auroc_of([sum(a) / len(a) for a in s1], labels), 4),
             "ch2_mean": round(auroc_of([sum(a) / len(a) for a in s2], labels), 4)}
    print(f"\nAUROC on train: none {auroc['none']:.3f}, channel 1 {auroc['ch1_mean']:.3f}, "
          f"channel 2 {auroc['ch2_mean']:.3f}")
    best_dual = max(rows, key=lambda r: r["dual"]["acc"])
    best_none = max(rows, key=lambda r: r["none"]["acc"])
    print(f"\nBest dual threshold on train: {best_dual['thr']} (acc {best_dual['dual']['acc']:.1%}); "
          f"best for no-defense alone: {best_none['thr']} (acc {best_none['none']['acc']:.1%})")
    print("0.50 is about the same as reading the generated Yes/No.")
    print(f"Next: run_robust_suite.py ... --yes_threshold {best_dual['thr']}")

    os.makedirs("output", exist_ok=True)
    out = (f"output/yes_threshold_{args.model_name}{'_4bit' if args.load_4bit else ''}{'_8bit' if args.load_8bit else ''}_n{len(items)}"
           + ("_tpl-universal" if args.template_set == "Universal" else "")
           + (f"_lora-{os.path.basename(os.path.normpath(args.lora))}" if args.lora else "")
           + ("" if args.dataset_root == "FB" else f"_{os.path.basename(os.path.normpath(args.dataset_root))}")
           + (f"_seed{args.seed}" if args.seed else "") + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"best_dual_thr": best_dual["thr"], "best_none_thr": best_none["thr"], "auroc": auroc, "sweep": rows,
                   "scores": [{"id": d.get("id", d["image"]), "label": y, "ch1": a, "ch2": b}
                              for d, y, a, b in zip(items, labels, s1, s2)]}, f, indent=1)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
