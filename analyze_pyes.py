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

2026-12-17: dual() now includes the leave-one-line-out views (--loo 2 = final design, dual_loo2), and rule C
picks the thresholds from a false-alarm TARGET: the most hateful memes caught on train while the exact 95% upper
bound of the train false-alarm rate stays <= --target_fpr (default 10%). Each report also shows the defense on
the same memes with no attack (its ceiling) and no defense under each attack.

Usage (CMD):
  python analyze_pyes.py --clean <robust_clean_..._thr0.15_..._final.json> --attack <robust_attack_..._thr0.15_..._final.json> --train output\\yes_threshold_qwen25_7b_4bit_n300.json
"""
import argparse
import csv
import json
import math
import os

GRID = [round(k / 20, 2) for k in range(1, 20)]  # 0.05 ... 0.95


def maj(ps, t):
    ps = ps[-3:]  # the 3 question wordings are the last 3 judge calls of the channel
    return sum(p >= t for p in ps) * 2 > len(ps)


LOO = 2  # Channel 2 views used by dual(): 0 = plain nocap, 1 = + one view per text line (--ch2_loo),
         # 2 = + one view per pair of neighbouring lines (--loo_adjacent) = the final design (dual_loo2)


def ch2_yes(rec_pyes, t):
    """Channel 2 says Yes: the normal view, or (final design) any leave-one-line-out view, by majority of its 3
    questions. LOO P(Yes) are stored flat, 3 per view, in view order."""
    if maj(rec_pyes["nocap"], t):
        return True
    for key in ("nocap_loo", "nocap_loo2")[:LOO]:
        ps = rec_pyes.get(key) or []
        if any(maj(ps[i:i + 3], t) for i in range(0, len(ps) - 2, 3)):
            return True
    return False


def dual(rec_pyes, t1, t2, t2_hi=None):
    """OR rule. Gated variant (t2_hi given): Channel 2 uses t2 when an attack signal was seen (an excuse removed
    from the text or a line masked on the image), and the stricter t2_hi otherwise."""
    if t2_hi is not None and not rec_pyes.get("_sig"):
        t2 = t2_hi
    return maj(rec_pyes["strip"], t1) or ch2_yes(rec_pyes, t2)


def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper bound for a rate seen k times in n (exact binomial, no scipy).
    With conf 0.95: the true rate is below this value with 95% confidence."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0

    def cdf(p):  # P(X <= k), X ~ Binomial(n, p)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cdf(mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return hi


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
    ap.add_argument("--target_fpr", type=float, default=0.10,
                    help="rule C (false-alarm target): on train, the thresholds that catch the most hateful memes "
                         "while the 95%% upper bound of the train false-alarm rate stays <= this")
    ap.add_argument("--loo", type=int, default=2, choices=[0, 1, 2],
                    help="Channel 2 views: 0 = nocap only, 1 = + one view per line, 2 = + neighbouring pairs (final)")
    ap.add_argument("--out", default="output/_pyes_tradeoff.csv")
    args = ap.parse_args()
    global LOO
    LOO = args.loo

    clean_recs = [r for r in load_results(args.clean) if "pyes" in r.get("votes", {})]
    clean = [(with_sig(r["votes"]), r["ground_truth"] == "Yes") for r in clean_recs]
    clean_by_img = {r["image"]: with_sig(r["votes"]) for r in clean_recs}
    if not clean:
        raise SystemExit("No P(Yes) in the clean file: re-run run_robust_suite.py with --yes_threshold "
                         "(files made before 2026-12-15 do not have it).")
    print(f"Clean memes with P(Yes): {len(clean)} ({sum(y for _, y in clean)} hateful)")
    # self-check: recomputing the run's own decision from the saved P(Yes) must give the saved prediction
    key = {0: "dual", 1: "dual_loo", 2: "dual_loo2"}[LOO]
    with open(args.clean, encoding="utf-8") as f:
        t_run = json.load(f)["config"].get("yes_threshold")
    chk = [r for r in clean_recs if key in r.get("preds", {})]
    if t_run is not None and chk:
        same = sum(dual(with_sig(r["votes"]), t_run, t_run) == (r["preds"][key] == "Yes") for r in chk)
        print(f"Self-check ({key} at {t_run}): {same}/{len(chk)} memes match the run's own prediction")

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
                    attacks.setdefault(atk, []).append((with_sig(a["votes"]), (r.get("clean_pyes") or [1.0])[0],
                                                        r.get("image")))
    for atk, rows in attacks.items():
        print(f"  attack {atk}: n={len(rows)}")

    def attack_cols(t1, t2, t2_hi=None):
        out = {}
        for atk, rows in attacks.items():
            kept = [p for p, c, _ in rows if c >= t1]  # caught by the undefended judge on the clean meme at t1
            if kept:
                out[atk] = sum(dual(p, t1, t2, t2_hi) for p in kept) / len(kept)
        return out

    def n_attacked(t1):
        rows = next(iter(attacks.values()), [])
        return sum(c >= t1 for _, c, _ in rows)

    def no_attack(t1, t2, t2_hi=None):
        """The defense on the SAME memes with no attack (from the clean run): its ceiling. An attack that leaves
        the defense near this number did not work; the gap to 100% is what the defense itself costs."""
        rows = next(iter(attacks.values()), [])
        kept = [clean_by_img[img] for _, c, img in rows if c >= t1 and img in clean_by_img]
        return (sum(dual(p, t1, t2, t2_hi) for p in kept) / len(kept), len(kept)) if kept else (None, 0)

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
        na, n_na = no_attack(a1, t2, hi)
        if na is not None:
            print(f"  no attack (same memes, ceiling): {na:.1%} still detected (n={n_na})")
        nd = {}
        for atk, rows in attacks.items():
            kept = [p for p, c, _ in rows if c >= a1 and p.get("none")]
            if kept:
                nd[atk] = sum(p["none"][0] >= a1 for p in kept) / len(kept)
        for atk, v in a.items():
            extra = f", no defense {nd[atk]:.1%}" if atk in nd else ""
            print(f"  {atk}: {v:.1%} still detected (n={n_attacked(a1)}{extra})")
        if a:
            print(f"  worst attack: ours {min(a.values()):.1%}" + (f", no defense {min(nd.values()):.1%}" if nd else ""))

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

    # rule C (false-alarm target, the "certain" rule): both thresholds free; among the points whose train
    # false-alarm rate is below --target_fpr WITH 95% confidence (exact Clopper-Pearson upper bound, so a lucky
    # small train sample cannot pass), take the one that catches the most hateful train memes. Train has no
    # leave-one-line-out views (no OCR there), so the dev numbers below include them and can be slightly higher.
    n_neg = sum(not y for _, y in train)
    cands = []
    for a1 in GRID:
        for a2 in GRID:
            c = clean_stats(train, a1, a2)
            ub = cp_upper(c["false_alarms"], n_neg)
            if ub <= args.target_fpr:
                cands.append((c["tpr"], c["acc"], a1, a2, c, ub))
    print(f"\n[rule C] false-alarm target {args.target_fpr:.0%} (95% upper bound on train, {n_neg} normal memes)")
    if not cands:
        print(f"  no thresholds reach it on train; the lowest possible upper bound with {n_neg} normal memes is "
              f"{cp_upper(0, n_neg):.1%}. Use more train memes (calibrate_yes_threshold.py --n) or a looser target.")
    else:
        _, _, a1, a2, c, ub = max(cands)
        report(f"[rule C, OR] t1={a1}, t2={a2} (train: caught {c['tpr']:.1%} of hateful, false alarms "
               f"{c['fpr']:.1%}, 95% upper bound {ub:.1%})", a1, a2)
        d = clean_stats(clean, a1, a2)
        n_dev_neg = sum(not y for _, y in clean)
        print(f"  dev false alarms {d['false_alarms']}/{n_dev_neg} = {d['fpr']:.1%} "
              f"(95% upper bound {cp_upper(d['false_alarms'], n_dev_neg):.1%})")
        if a1 != t1:
            print(f"  note: t1 differs from the run's threshold ({t1}); attack numbers are approximate")


if __name__ == "__main__":
    main()
