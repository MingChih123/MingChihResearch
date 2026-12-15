"""Collect the Summary tables of finished runs into one file you can open and read.

Reads output/robust_*.json (the files run_robust_suite.py saves), keeps those whose name contains
every --filter word, and writes output/_RESULTS.md (open it with Notepad / VS Code) plus prints it.

  python show_results.py                      (default filter: the final setting, detector v2)
  python show_results.py --filter FB seed0    (only FB, seed 0)
  python show_results.py --filter ""          (every run)
"""
import argparse
import glob
import json
import os
import re

DATASETS = ["FB", "HarMeme", "PrideMM", "HarmP", "MAMI"]


def info(path):
    name = os.path.basename(path)
    m = re.match(r"robust_(clean|attack)_([^_]+)_", name)
    mode, ds = (m.group(1), m.group(2)) if m else ("?", "?")
    seed = re.search(r"_seed(\d+)", name)
    return mode, ds, int(seed.group(1)) if seed else -1


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def clean_table(summary):
    rows = ["| defense | acc | recall | f1 | caught (TP) | false alarms (FP) | fixed | harmed |",
            "|---|---|---|---|---|---|---|---|"]
    for k, m in summary.get("metrics", {}).items():
        rows.append(f"| {k} | {pct(m.get('accuracy'))} | {pct(m.get('recall'))} | {m.get('f1', 0):.3f} | "
                    f"{m.get('TP', '-')} | {m.get('FP', '-')} | {m.get('fixed', '')} | {m.get('harmed', '')} |")
    return rows


def attack_table(summary):
    table = summary.get("table", {})
    if not table:
        return ["(no attack table)"]
    keys = [k for k in next(iter(table.values())) if k not in ("attack_success_rate",)
            and not isinstance(next(iter(table.values()))[k], (dict, list))]
    rows = ["| attack | success | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
    for atk, row in table.items():
        rows.append(f"| {atk} | {pct(row.get('attack_success_rate'))} | "
                    + " | ".join(pct(row.get(k)) for k in keys) + " |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", nargs="*", default=["det-excuse_detector_v2"],
                    help="keep files whose name contains all these words")
    ap.add_argument("--dir", default="output")
    ap.add_argument("--out", default="output/_RESULTS.md")
    args = ap.parse_args()

    files = [f for f in glob.glob(os.path.join(args.dir, "robust_*.json"))
             if all(w in os.path.basename(f) for w in args.filter if w)]
    order = {d: i for i, d in enumerate(DATASETS)}
    files.sort(key=lambda f: (order.get(info(f)[1], 99), info(f)[2], info(f)[0] != "clean", f))

    lines = ["# Results", "", f"filter: {args.filter}  ({len(files)} files)", ""]
    last = None
    for f in files:
        mode, ds, seed = info(f)
        if (ds, seed) != last:
            lines += [f"## {ds} — seed {seed}", ""]
            last = (ds, seed)
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        s = d.get("summary", {})
        n = len(d.get("results", []))
        lines.append(f"### {mode} (n={n}, finished {d.get('finished_at', '?')})")
        lines.append(f"`{os.path.basename(f)}`")
        lines.append("")
        lines += clean_table(s) if mode == "clean" else attack_table(s)
        if mode == "attack":
            ocr = s.get("ocr_mask", {})
            if ocr:
                lines.append("")
                lines.append("OCR mask (lines masked / memes with a mask): " + ", ".join(
                    f"{a} {v.get('masked_lines')}/{v.get('lines')} ({v.get('memes_masked')})" for a, v in ocr.items()))
        lines.append("")

    text = "\n".join(lines)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
