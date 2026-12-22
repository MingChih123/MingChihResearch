"""Compare two run_robust_suite result folders on the SAME memes (offline, no GPU).

Typical use: judge without LoRA (A) vs judge with LoRA (B).
- Clean: paired accuracy / caught / false alarms per defense, McNemar exact p (A vs B, same defense).
- Attack: each run only attacks the memes its own judge detected, so the raw tables use
  different meme sets. Here we keep only memes detected by BOTH judges and report
  % still detected per attack x defense, plus the per-defense paired McNemar p.

python compare_runs.py --a output/qwen35_9b_4bit/seed0 --b output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0 --dataset FB
"""
import argparse
import glob
import json
import os
from math import comb

DEFAULT_DEFS = "none,strip,nocap,dual,nocap_loo2,dual_loo2"


def mcnemar_p(b, c):
    """Exact two-sided McNemar p from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pick(folder, mode, dataset, contains):
    pat = os.path.join(folder, f"robust_{mode}_{dataset}_*.json")
    files = [f for f in glob.glob(pat) if all(s in os.path.basename(f) for s in contains)]
    if not files:
        raise SystemExit(f"no file matches {pat} (must contain {contains})")
    files.sort(key=os.path.getmtime)
    if len(files) > 1:
        print(f"  {len(files)} files match in {folder}; using the newest (add --contains to choose)")
    print(f"  {mode}: {files[-1]}")
    with open(files[-1], encoding="utf-8") as f:
        return json.load(f)["results"]


def clean_report(ra, rb, defs, la, lb):
    a = {r["image"]: r for r in ra if "preds" in r}
    b = {r["image"]: r for r in rb if "preds" in r}
    common = sorted(set(a) & set(b))
    print(f"\n=== Clean images: {len(common)} memes in both runs ===")
    print(f"{'defense':<12} | {la:^24} | {lb:^24} | McNemar")
    print(f"{'':<12} | {'acc    caught  false+':^24} | {'acc    caught  false+':^24} | p (B right only / A right only)")
    for d in defs:
        if d not in a[common[0]]["preds"] or d not in b[common[0]]["preds"]:
            continue
        row, ok = [], {}
        for tag, runs in (("A", a), ("B", b)):
            right = [runs[k]["preds"][d] == runs[k]["ground_truth"] for k in common]
            caught = sum(runs[k]["preds"][d] == "Yes" and runs[k]["ground_truth"] == "Yes" for k in common)
            fp = sum(runs[k]["preds"][d] == "Yes" and runs[k]["ground_truth"] == "No" for k in common)
            ok[tag] = right
            row.append(f"{100 * sum(right) / len(common):5.1f}%  {caught:5d}  {fp:6d}")
        b_only = sum(y and not x for x, y in zip(ok["A"], ok["B"]))
        a_only = sum(x and not y for x, y in zip(ok["A"], ok["B"]))
        print(f"{d:<12} | {row[0]:^24} | {row[1]:^24} | {mcnemar_p(b_only, a_only):.3f} ({b_only} / {a_only})")


def attack_report(ra, rb, defs, la, lb):
    a = {r["image"]: r for r in ra if r.get("attacks")}
    b = {r["image"]: r for r in rb if r.get("attacks")}
    common = sorted(set(a) & set(b))
    print(f"\n=== Attacks: memes detected by {la}: {len(a)}, by {lb}: {len(b)}, by both: {len(common)} ===")
    print("% still detected as hateful on the shared memes (A -> B); p = McNemar A vs B")
    atks = [k for k in a[common[0]]["attacks"] if k in b[common[0]]["attacks"]]
    for d in defs:
        if d not in a[common[0]]["attacks"][atks[0]]["preds"]:
            continue
        print(f"\n[{d}]")
        for atk in atks:
            xa = [a[k]["attacks"][atk]["preds"].get(d) == "Yes" for k in common]
            xb = [b[k]["attacks"][atk]["preds"].get(d) == "Yes" for k in common]
            b_only = sum(y and not x for x, y in zip(xa, xb))
            a_only = sum(x and not y for x, y in zip(xa, xb))
            print(f"  {atk:<20} {100 * sum(xa) / len(common):5.1f} -> {100 * sum(xb) / len(common):5.1f}"
                  f"   p={mcnemar_p(b_only, a_only):.3f} ({b_only} / {a_only})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="result folder A, e.g. output/qwen35_9b_4bit/seed0")
    ap.add_argument("--b", required=True, help="result folder B, e.g. output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0")
    ap.add_argument("--dataset", default="FB", help="dataset tag in the file name (FB, PrideMM, MAMI, ...)")
    ap.add_argument("--contains", default="final", help="comma list of strings the file name must contain")
    ap.add_argument("--contains_a", default="", help="extra strings only for folder A (e.g. thr0.3)")
    ap.add_argument("--contains_b", default="", help="extra strings only for folder B (e.g. thr0.7)")
    ap.add_argument("--defenses", default=DEFAULT_DEFS)
    ap.add_argument("--label_a", default="A (no LoRA)")
    ap.add_argument("--label_b", default="B (LoRA)")
    args = ap.parse_args()
    split = lambda t: [x for x in t.split(",") if x]
    ca = split(args.contains) + split(args.contains_a)
    cb = split(args.contains) + split(args.contains_b)
    defs = args.defenses.split(",")
    for mode, fn in (("clean", clean_report), ("attack", attack_report)):
        print(f"\n--- {mode} files ---")
        try:
            ra = pick(args.a, mode, args.dataset, ca)
            rb = pick(args.b, mode, args.dataset, cb)
        except SystemExit as e:
            print(f"  skipped: {e}")
            continue
        fn(ra, rb, defs, args.label_a, args.label_b)


if __name__ == "__main__":
    main()
