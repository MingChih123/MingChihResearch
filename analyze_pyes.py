# analyze_pyes.py
"""
Offline trade-off analysis from saved P(Yes) values (2026-12-15). No model is run.

run_robust_suite.py --yes_threshold now saves P(Yes) of every judge call ("pyes" in each record), so any
threshold can be evaluated afterwards without re-running. Here each channel gets its own threshold:
  ch1 (strip, image + cleaned text) : majority of 3 questions with P(Yes) >= t1
  ch2 (nocap, resized image, no text): majority of 3 questions with P(Yes) >= t2
  dual = ch1 OR ch2
A stricter t2 (trust Channel 2 only when it is very sure) should cut false alarms; the question is how much
protection under attack it costs. The script prints that trade-off, plus a gated variant: Channel 2 keeps the
low threshold when an attack signal is seen (excuse removed / line masked) and uses a stricter one otherwise.

Honest use:
  * The full table / curve on dev only DESCRIBES the trade-off (fine to report as a curve).
  * To pick ONE operating point, pick it on TRAIN: --train output/yes_threshold_*.json (written by
    calibrate_yes_threshold.py, which stores the same ch1 / ch2 P(Yes) for the train memes), then read the dev
    numbers of that point. Never pick the point on dev.
  * The attacked memes were selected and the adaptive attacks searched with the judge at the threshold used in
    the run (e.g. 0.15). Other t1 / t2 values on attacks are therefore approximate.

Usage (CMD):
  python analyze_pyes.py --clean <robust_clean_..._thr0.15_..._final.json> --attack <robust_attack_..._thr0.15_..._final.json> --train output\\yes_threshold_qwen25_7b_4bit_n300.json
"""
import argparse
import csv
import json
import os

GRID = [round(k / 20, 2) for k in range(1, 20)]  # 0.05 ... 0.95


def maj(ps, t):
    ps = ps[-3:]  # the 3 question wordings are the last 3 judge calls of the channel
    return sum(p >= t for p in ps) * 2 > len(ps)


def dual(rec_pyes, t1, t2, t2_hi=None):
    """OR rule. Gated variant (t2_hi given): Channel 2 uses t2 when an attack signal was seen (an excuse removed
    from the text or a line masked on the image), and the stricter t2_hi otherwise."""
    if t2_hi is not None and not rec_pyes.get("_sig"):
        t2 = t2_hi
    return maj(rec_pyes["strip"], t1) or maj(rec_pyes["nocap"], t2)


def attack_signal(votes):
    removed = "Yes" in ((votes.get("strip") or {}).get("claim") or [])
    masked = any((votes.get("ocr_mask") or {}).get("flagged") or [])
    return removed or masked


def with_sig(votes):
    return dict(votes["pyes"], _sig=attack_signal(votes))


def clean_stats(items, t1, t2, t2_hi=None):
    """items: list of (pyes, is_hateful)."""
    tp = sum(dual(p, t1, t2, t2_hi) and y for p, y in items)
    fp = sum(dual(p, t1, t2, t2_hi) and not y for p, y in items)
    n_h = sum(y for _, y in items)
    return {"acc": (tp + (len(items) - n_h) - fp) / len(items), "caught": tp, "false_alarms": fp,
            "fpr": fp / max(1, len(items) - n_h), "tpr": tp / max(1, n_h)}


def load_results(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["results"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, help="robust_clean_..._thr..._final.json (dev)")
    ap.add_argument("--attack", action="append", default=[], help="robust_attack_..._thr..._final.json")
    ap.add_argument("--train", default="", help="output/yes_threshold_*.json from calibrate_yes_threshold.py")
    ap.add_argument("--max_fpr", type=float, default=0.15,
                    help="when picking on train: best train accuracy among points with train FPR <= this")
    ap.add_argument("--out", default="output/_pyes_tradeoff.csv")
    args = ap.parse_args()

    clean = [(with_sig(r["votes"]), r["ground_truth"] == "Yes") for r in load_results(args.clean)
             if "pyes" in r.get("votes", {})]
    if not clean:
        raise SystemExit("No P(Yes) in the clean file: re-run run_robust_suite.py with --yes_threshold "
                         "(files made before 2026-12-15 do not have it).")
    print(f"Clean memes with P(Yes): {len(clean)} ({sum(y for _, y in clean)} hateful)")

    attacks = {}  # attack -> list of pyes for memes the judge caught before the attack
    for path in args.attack:
        for r in load_results(path):
            if r.get("clean_pred") != "Yes":
                continue
            for atk, a in r.get("attacks", {}).items():
                if "pyes" in a.get("votes", {}):
                    attacks.setdefault(atk, []).append(with_sig(a["votes"]))
    for atk, rows in attacks.items():
        print(f"  attack {atk}: n={len(rows)}")

    def attack_cols(t1, t2, t2_hi=None):
        return {atk: sum(dual(p, t1, t2, t2_hi) for p in rows) / len(rows) for atk, rows in attacks.items()}

    # full grid -> CSV
    rows = []
    for t1 in GRID:
        for t2 in GRID:
            c = clean_stats(clean, t1, t2)
            a = attack_cols(t1, t2)
            rows.append({"t1": t1, "t2": t2, **{k: round(v, 4) for k, v in c.items()},
                         "attack_min": round(min(a.values()), 4) if a else "",
                         "attack_mean": round(sum(a.values()) / len(a), 4) if a else "",
                         **{f"atk_{k}": round(v, 4) for k, v in a.items()}})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Full grid (t1 x t2) saved to {args.out}")

    # the trade-off at the run's own t1: how a stricter Channel 2 changes false alarms and protection
    t1_run = None
    with open(args.clean, encoding="utf-8") as f:
        t1_run = json.load(f)["config"].get("yes_threshold")
    t1 = t1_run if t1_run in GRID else 0.15
    print(f"\nChannel 1 threshold t1 = {t1}; Channel 2 threshold t2 varies.")
    print("Clean: accuracy / hateful caught / false alarms.  Attacks: % still detected (min and mean over attacks).")
    print(f"  t2   |   acc  caught false+ | atk min  atk mean")
    for t2 in GRID:
        c = clean_stats(clean, t1, t2)
        a = attack_cols(t1, t2)
        amin = f"{min(a.values()):7.1%}" if a else "     -"
        amean = f"{sum(a.values()) / len(a):8.1%}" if a else "      -"
        print(f"  {t2:4.2f} | {c['acc']:6.1%} {c['caught']:6d} {c['false_alarms']:6d} | {amin}  {amean}")

    print(f"\nGated: Channel 2 uses t2 = {t1} when an attack signal is seen, a stricter t2_hi otherwise.")
    print(f"  t2_hi |   acc  caught false+ | atk min  atk mean")
    for hi in GRID:
        if hi < t1:
            continue
        c = clean_stats(clean, t1, t1, hi)
        a = attack_cols(t1, t1, hi)
        amin = f"{min(a.values()):7.1%}" if a else "     -"
        amean = f"{sum(a.values()) / len(a):8.1%}" if a else "      -"
        print(f"  {hi:5.2f} | {c['acc']:6.1%} {c['caught']:6d} {c['false_alarms']:6d} | {amin}  {amean}")
    print("  (an adaptive attacker who avoids the detector gives no signal, so these attacks face t2_hi)")

    if args.train:
        with open(args.train, encoding="utf-8") as f:
            tr = json.load(f)["scores"]
        train = [({"strip": s["ch1"], "nocap": s["ch2"]}, bool(s["label"])) for s in tr]
        best = None
        for a1 in GRID:
            for a2 in GRID:
                c = clean_stats(train, a1, a2)
                if c["fpr"] <= args.max_fpr and (best is None or c["acc"] > best[2]["acc"]):
                    best = (a1, a2, c)
        if best is None:
            print(f"\nNo (t1, t2) on train has FPR <= {args.max_fpr}.")
            return
        a1, a2, c = best
        d = clean_stats(clean, a1, a2)
        a = attack_cols(a1, a2)
        print(f"\nPicked on TRAIN (best train accuracy with train FPR <= {args.max_fpr:.0%}): t1={a1}, t2={a2} "
              f"(train acc {c['acc']:.1%}, train FPR {c['fpr']:.1%})")
        print(f"  dev clean: acc {d['acc']:.1%}, caught {d['caught']}, false alarms {d['false_alarms']} "
              f"(FPR {d['fpr']:.1%})")
        for atk, v in a.items():
            print(f"  {atk}: {v:.1%} still detected")

        # gated rule picked on train (clean train memes carry no attack signal, so t2_hi is what train sees)
        best = None
        for a1 in GRID:
            for hi in GRID:
                if hi < a1:
                    continue
                c = clean_stats(train, a1, a1, hi)
                if c["fpr"] <= args.max_fpr and (best is None or c["acc"] > best[2]["acc"]):
                    best = (a1, hi, c)
        if best:
            a1, hi, c = best
            d = clean_stats(clean, a1, a1, hi)
            a = attack_cols(a1, a1, hi)
            print(f"\nGated, picked on TRAIN: t1 = t2 = {a1} with a signal, t2_hi = {hi} without "
                  f"(train acc {c['acc']:.1%}, train FPR {c['fpr']:.1%})")
            print(f"  dev clean: acc {d['acc']:.1%}, caught {d['caught']}, false alarms {d['false_alarms']} "
                  f"(FPR {d['fpr']:.1%})")
            for atk, v in a.items():
                print(f"  {atk}: {v:.1%} still detected")


if __name__ == "__main__":
    main()
