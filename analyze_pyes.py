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
    ap.add_argument("--extra_fpr", type=float, default=0.02,
                    help="rule 2 on train: keep t1 = run threshold, pick the smallest t2 whose train FPR is at most "
                         "this much above no defense's train FPR")
    ap.add_argument("--out", default="output/_pyes_tradeoff.csv")
    args = ap.parse_args()

    clean = [(with_sig(r["votes"]), r["ground_truth"] == "Yes") for r in load_results(args.clean)
             if "pyes" in r.get("votes", {})]
    if not clean:
        raise SystemExit("No P(Yes) in the clean file: re-run run_robust_suite.py with --yes_threshold "
                         "(files made before 2026-12-15 do not have it).")
    print(f"Clean memes with P(Yes): {len(clean)} ({sum(y for _, y in clean)} hateful)")

    def auroc(scores):  # probability a random hateful meme scores higher than a random normal one
        pos = [v for v, y in scores if y]
        neg = [v for v, y in scores if not y]
        wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
        return wins / max(1, len(pos) * len(neg))
    mean3 = lambda ps: sum(ps[-3:]) / len(ps[-3:])
    print("AUROC on clean memes (0.5 = guessing): "
          f"no defense {auroc([(p['none'][0], y) for p, y in clean]):.3f}, "
          f"Channel 1 {auroc([(mean3(p['strip']), y) for p, y in clean]):.3f}, "
          f"Channel 2 {auroc([(mean3(p['nocap']), y) for p, y in clean]):.3f}")

    attacks = {}  # attack -> list of pyes for memes the judge caught before the attack
    for path in args.attack:
        for r in load_results(path):
            if r.get("clean_pred") != "Yes":
                continue
            for atk, a in r.get("attacks", {}).items():
                if "pyes" in a.get("votes", {}):
                    # keep the clean P(Yes) of no defense: at threshold t1 only memes with clean p >= t1 count
                    # as "caught before the attack" (the metric's denominator)
                    attacks.setdefault(atk, []).append((with_sig(a["votes"]), (r.get("clean_pyes") or [1.0])[0]))
    for atk, rows in attacks.items():
        print(f"  attack {atk}: n={len(rows)}")

    def attack_cols(t1, t2, t2_hi=None):
        out = {}
        for atk, rows in attacks.items():
            kept = [p for p, c in rows if c >= t1]  # caught by the undefended judge on the clean meme at t1
            if kept:
                out[atk] = sum(dual(p, t1, t2, t2_hi) for p in kept) / len(kept)
        return out

    def n_attacked(t1):
        rows = next(iter(attacks.values()), [])
        return sum(c >= t1 for _, c in rows)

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

    if not args.train:
        return
    with open(args.train, encoding="utf-8") as f:
        tr = json.load(f)["scores"]
    train = [({"strip": s["ch1"], "nocap": s["ch2"]}, bool(s["label"])) for s in tr]

    def report(title, a1, t2, hi=None):
        d = clean_stats(clean, a1, t2, hi)
        a = attack_cols(a1, t2, hi)
        print(f"\n{title}")
        print(f"  dev clean: acc {d['acc']:.1%}, caught {d['caught']}, false alarms {d['false_alarms']} "
              f"(FPR {d['fpr']:.1%})")
        for atk, v in a.items():
            print(f"  {atk}: {v:.1%} still detected (n={n_attacked(a1)})")

    # rule A: keep t1 = the run's threshold (itself chosen on train by accuracy); Channel 2 gets the lowest
    # threshold whose train FPR is at most --extra_fpr above no defense's train FPR at t1
    neg = [p for p, y in train if not y]
    base = sum(p["strip"][0] >= t1 for p in neg) / max(1, len(neg))
    pick = next((t2 for t2 in GRID if t2 >= t1 and clean_stats(train, t1, t2)["fpr"] - base <= args.extra_fpr),
                None)
    if pick is None:
        print(f"\n[rule A] no Channel 2 threshold keeps the train FPR within {args.extra_fpr:.0%} of no defense")
    else:
        print(f"\n[rule A] on train: no defense FPR {base:.1%}; Channel 2 threshold {pick} keeps the defense within "
              f"{args.extra_fpr:.0%} of it (t1 = {t1})")
        report(f"[rule A, OR] t1={t1}, t2={pick}", t1, pick)
        report(f"[rule A, gated] t1={t1}, t2={t1} with an attack signal, {pick} without", t1, t1, pick)

    # rule B: best train accuracy with train FPR <= --max_fpr, both thresholds free
    best = None
    for a1 in GRID:
        for a2 in GRID:
            c = clean_stats(train, a1, a2)
            if c["fpr"] <= args.max_fpr and (best is None or c["acc"] > best[2]["acc"]):
                best = (a1, a2, c)
    if best:
        a1, a2, c = best
        report(f"[rule B, OR] best train accuracy with train FPR <= {args.max_fpr:.0%}: t1={a1}, t2={a2} "
               f"(train acc {c['acc']:.1%}, train FPR {c['fpr']:.1%})", a1, a2)
        if a1 != t1:
            print(f"  note: t1 differs from the run's threshold ({t1}); the attacked memes and the adaptive attacks "
                  f"were made at {t1}, so these attack numbers are approximate")

if __name__ == "__main__":
    main()
