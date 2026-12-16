"""Collect the Summary tables of finished runs into one Excel file.

Reads output/robust_*.json (the files run_robust_suite.py saves), keeps those whose name contains
every --filter word, and writes output/_RESULTS.xlsx (sheet "clean" and sheet "attack", one row per
dataset x seed x defense / attack). Without openpyxl it writes two .csv files instead (Excel opens them).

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
    """(clean/attack, dataset, seed); the seed is in the file name (older runs) or the folder seed<N>."""
    name = os.path.basename(path)
    m = re.match(r"robust_(clean|attack)_([^_]+)_", name)
    mode, ds = (m.group(1), m.group(2)) if m else ("?", "?")
    seed = re.search(r"_seed(\d+)", name) or re.search(r"seed(\d+)$", os.path.basename(os.path.dirname(path)))
    return mode, ds, int(seed.group(1)) if seed else -1


def model_of(path):
    """Judge model: the folder output/<model>/seed<N>/ (new layout) or the name inside the file name."""
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) >= 3 and re.match(r"seed\d+$", parts[-2]):
        return parts[-3]
    name = os.path.basename(path)
    alias = {"Qwen2.5-VL-7B-Instruct": "qwen25_7b", "Qwen2.5-VL-3B-Instruct": "qwen25_3b",
             "Qwen2-VL-2B-Instruct": "qwen2b", "Qwen2-VL-7B-Instruct": "qwen7b"}
    for full, short in alias.items():
        if f"_{full}_" in name:
            return short + ("_4bit" if "_4bit" in name else "")
    m = re.search(r"_(llava[^_]+|LlavaGuard[^_]+)", name, re.I)
    return m.group(1) if m else "?"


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
    ap.add_argument("--out", default="output/_RESULTS.xlsx")
    args = ap.parse_args()

    files = [f for f in glob.glob(os.path.join(args.dir, "**", "robust_*.json"), recursive=True)
             if all(w in os.path.basename(f) for w in args.filter if w)]
    order = {d: i for i, d in enumerate(DATASETS)}
    files.sort(key=lambda f: (model_of(f), order.get(info(f)[1], 99), info(f)[2], info(f)[0] != "clean", f))

    lines = ["# Results", "", f"filter: {args.filter}  ({len(files)} files)", ""]
    last = None
    for f in files:
        mode, ds, seed = info(f)
        if (model_of(f), ds, seed) != last:
            lines += [f"## {model_of(f)} — {ds} — seed {seed}", ""]
            last = (model_of(f), ds, seed)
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

    print("\n".join(lines))
    write_excel(files, args.out)


def collect_rows(files):
    clean, attack = [], []
    for f in files:
        mode, ds, seed = info(f)
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        s = d.get("summary", {})
        n = len(d.get("results", []))
        meta = [os.path.relpath(f), d.get("finished_at", "")]
        mdl = model_of(f)
        if mode == "clean":
            for k, m in s.get("metrics", {}).items():
                clean.append([mdl, ds, seed, k, n, m.get("accuracy"), m.get("recall"), m.get("f1"), m.get("TP"),
                              m.get("FP"), m.get("fixed"), m.get("harmed")] + meta)
        else:
            ocr = s.get("ocr_mask", {})
            for atk, row in s.get("table", {}).items():
                o = ocr.get(atk, {})
                attack.append([mdl, ds, seed, atk, n, row.get("attack_success_rate"), row.get("none"), row.get("strip"),
                               row.get("strip_any"), row.get("nocap"), row.get("nocap_any"), row.get("dual"),
                               row.get("dual_any"), row.get("nocap_tf"), row.get("dual_tf"), row.get("nocap_loo"), row.get("dual_loo"), row.get("nocap_loo2"), row.get("dual_loo2"), o.get("masked_lines"), o.get("lines"), o.get("memes_masked")]
                              + meta)
    return clean, attack


CLEAN_HEAD = ["model", "dataset", "seed", "defense", "n", "acc", "recall", "f1", "caught (TP)", "false alarms (FP)",
              "fixed", "harmed", "file", "finished"]
ATTACK_HEAD = ["model", "dataset", "seed", "attack", "n (caught when clean)", "attack success", "none", "strip", "strip_any",
               "nocap", "nocap_any", "dual", "dual_any", "nocap_tf", "dual_tf", "nocap_loo", "dual_loo", "nocap_loo2", "dual_loo2", "OCR lines masked", "OCR lines", "memes masked",
               "file", "finished"]
PCT_COLS = {"acc", "recall", "attack success", "none", "strip", "strip_any", "nocap", "nocap_any", "dual", "dual_any", "nocap_tf", "dual_tf", "nocap_loo", "dual_loo", "nocap_loo2", "dual_loo2"}


def write_excel(files, out):
    clean, attack = collect_rows(files)
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        import csv
        base = os.path.splitext(out)[0]
        for name, head, rows in [("clean", CLEAN_HEAD, clean), ("attack", ATTACK_HEAD, attack)]:
            with open(f"{base}_{name}.csv", "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(head)
                w.writerows(rows)
        print(f"\nopenpyxl not installed -> saved {base}_clean.csv and {base}_attack.csv "
              f"(or: pip install openpyxl)")
        return
    wb = Workbook()
    for i, (name, head, rows) in enumerate([("clean", CLEAN_HEAD, clean), ("attack", ATTACK_HEAD, attack)]):
        ws = wb.active if i == 0 else wb.create_sheet()
        ws.title = name
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append(r)
        for col, h in enumerate(head, start=1):
            letter = ws.cell(row=1, column=col).column_letter
            ws.column_dimensions[letter].width = 60 if h == "file" else max(9, len(h) + 2)
            if h in PCT_COLS:
                for row in ws.iter_rows(min_row=2, min_col=col, max_col=col):
                    row[0].number_format = "0.0%"
            if h == "f1":
                for row in ws.iter_rows(min_row=2, min_col=col, max_col=col):
                    row[0].number_format = "0.000"
        ws.freeze_panes = "E2"
        ws.auto_filter.ref = ws.dimensions
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    try:
        wb.save(out)
    except PermissionError:
        print(f"\nCannot write {out}: close it in Excel first, then run again.")
        return
    print(f"\nSaved {out} (sheets: clean, attack)")


if __name__ == "__main__":
    main()
