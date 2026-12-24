# tune_views.py
"""
Why does Channel 2 raise so many false alarms on text-heavy memes, and which rule fixes it? (2026-12-24, offline)

Channel 2 reads the normal small image plus one view per painted-over text line / pair of lines, and any Yes counts.
More text lines = more views = more chances that one view of a harmless meme passes the threshold by luck.

Rules compared (t1 = Channel 1 threshold, t2 = normal Channel 2 view):
  same : every painted view uses t2 (the current design, dual_loo2)
  own  : painted views get their own, stricter threshold t3 >= t2
  rise : a painted view counts only if P(Yes) >= t2 AND painting the line raised P(Yes) by at least d
         (an excuse hides the hate, so removing it should raise P(Yes) a lot; removing a normal line should not)
A "stricter when there are more lines" rule is left out on purpose: the attacker could add lines to raise the bar.

Step 1 (no GPU, files that already exist): where do the false alarms come from?
  python tune_views.py --clean <robust_clean_...json>
Step 2: write the 300 threshold-picking train memes as a data file, run run_robust_suite.py on it (clean + attacks)
  python tune_views.py --make_subset PrideMM
Step 3: pick every rule's thresholds on train for the same false-alarm target, then read the test numbers once
  python tune_views.py --train_clean ... --train_attack ... --clean ... --attack ...
"""
import argparse
import json
import math
import os

GRID = [round(k / 20, 2) for k in range(1, 20)]
RISES = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]


def med(ps):
    """Majority of 3 questions with P >= t is the same as median >= t."""
    return sorted(ps)[len(ps) // 2]


def painted_views(p):
    out = []
    for key in ("nocap_loo", "nocap_loo2"):
        ps = p.get(key) or []
        out += [ps[i:i + 3] for i in range(0, len(ps) - 2, 3)]
    return out


def bits(flags):
    return sum(1 << i for i, f in enumerate(flags) if f)


def count(x):
    return bin(x).count("1")


class Group:
    """A list of memes; every rule's answers are bit masks (one bit per meme), so the full grid is fast."""

    def __init__(self, pyes):
        self.n = len(pyes)
        none = [p["none"][0] if p.get("none") else 0.0 for p in pyes]
        m1 = [med(p["strip"][-3:]) for p in pyes]
        base = [p["nocap"][-3:] for p in pyes]
        m2 = [med(b) for b in base]
        views = [painted_views(p) for p in pyes]
        top = [max([med(v) for v in vs], default=-1.0) for vs in views]
        self.none = {t: bits(x >= t for x in none) for t in GRID}
        self.ch1 = {t: bits(x >= t for x in m1) for t in GRID}
        self.ch2 = {t: bits(x >= t for x in m2) for t in GRID}
        self.painted = {t: bits(x >= t for x in top) for t in GRID}
        self.rise = {(t, d): bits(any(sum(q >= t and q - b0 >= d - 1e-9 for q, b0 in zip(v, b)) * 2 > len(v)
                                      for v in vs) for vs, b in zip(views, base)) for t in GRID for d in RISES}

    def answer(self, rule, th):
        if rule == "none":
            return self.none[th[0]]
        out = self.ch1[th[0]] | self.ch2[th[1]]
        if rule == "rise":
            return out | self.rise[(th[1], th[2])]
        return out | self.painted[th[1] if rule == "same" else th[2]]

    def rate(self, rule, th):
        return count(self.answer(rule, th)) / max(1, self.n)


def options(rule):
    if rule == "none":
        return [(t,) for t in GRID]
    if rule == "same":
        return [(a, b) for a in GRID for b in GRID]
    if rule == "own":
        return [(a, b, c) for a in GRID for b in GRID for c in GRID if c >= b]
    return [(a, b, d) for a in GRID for b in GRID for d in RISES]


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["results"], d["config"].get("yes_threshold")


def clean_groups(path):
    recs, thr = load(path)
    recs = [r for r in recs if "pyes" in r.get("votes", {})]
    if not recs:
        raise SystemExit(f"No P(Yes) in {path}")
    chk = [r for r in recs if "dual_loo2" in r.get("preds", {})]
    if thr in GRID and chk:
        got = Group([r["votes"]["pyes"] for r in chk]).answer("same", (thr, thr))
        same = sum(bool(got >> i & 1) == (r["preds"]["dual_loo2"] == "Yes") for i, r in enumerate(chk))
        print(f"Self-check {os.path.basename(path)[:40]}...: {same}/{len(chk)} match the run's own dual_loo2")
    side = {y: [r["votes"]["pyes"] for r in recs if r["ground_truth"] == y] for y in ("Yes", "No")}
    return side, thr


def attack_groups(path):
    out = {}
    for r in load(path)[0]:
        if r.get("clean_pred") != "Yes" or r.get("ground_truth") != "Yes":
            continue
        for atk, a in r.get("attacks", {}).items():
            if "pyes" in a.get("votes", {}):
                out.setdefault(atk, []).append(a["votes"]["pyes"])
    if not out:
        raise SystemExit(f"No attacked memes with P(Yes) in {path}")
    return {k: Group(v) for k, v in out.items()}


def diagnose(side, t):
    print(f"\nWho raised the alarm at threshold {t}? (first match: Channel 1, normal Channel 2 view, painted view only)")
    print("  text lines |        harmless memes: n  ch1  ch2  painted  FPR |     hateful memes: n  ch1  ch2  painted  caught")
    for lo, hi in ((0, 0), (1, 2), (3, 4), (5, 99), (0, 99)):
        cells = []
        for y in ("No", "Yes"):
            # one single-line view per unmasked line, so the number of nocap_loo views = lines read (at most 8)
            ps = [p for p in side[y] if lo <= len(p.get("nocap_loo") or []) // 3 <= hi]
            g = Group(ps)
            a, b, c = g.ch1[t], g.ch2[t], g.painted[t]
            parts = (count(a), count(b & ~a), count(c & ~a & ~b))
            cells.append(f"{g.n:3d} {parts[0]:4d} {parts[1]:4d} {parts[2]:8d}  {sum(parts) / max(1, g.n):6.1%}")
        name = "all" if (lo, hi) == (0, 99) else f"{lo}-{hi}" if hi < 99 else f"{lo}+"
        print(f"  {name:>10} | {'':24}{cells[0]} | {'':18}{cells[1]}")


def pick(rule, side, attacks, target):
    """On train: harmless FPR <= target, then the most attacked memes still caught in the worst attack, then the most
    clean hateful memes caught, then the fewest false alarms."""
    best = None
    for th in options(rule):
        fpr = side["No"].rate(rule, th)
        if fpr > target:
            continue
        key = (min(g.rate(rule, th) for g in attacks.values()), side["Yes"].rate(rule, th), -fpr)
        if best is None or key > best[0]:
            best = (key, th)
    return best


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def compare(train, train_atk, test, test_atk, targets):
    for target in targets:
        print(f"\n===== false-alarm target {target:.0%} (thresholds picked on train only) =====")
        print("rule  thresholds           | train FPR worst-atk | test FPR  caught    acc | worst-atk mean-atk")
        answers = {}
        for rule in ("none", "same", "own", "rise"):
            got = pick(rule, train, train_atk, target)
            if got is None:
                print(f"{rule:5} nothing reaches this target on train")
                continue
            (worst, _, nfpr), th = got
            fp, tp = count(test["No"].answer(rule, th)), count(test["Yes"].answer(rule, th))
            nn, ny = test["No"].n, test["Yes"].n
            atk = {k: g.rate(rule, th) for k, g in test_atk.items()}
            answers[rule] = th
            print(f"{rule:5} {str(th):20} | {-nfpr:8.1%} {worst:9.1%} | {fp / nn:7.1%} {tp / ny:7.1%} "
                  f"{(tp + nn - fp) / (nn + ny):6.1%} | {min(atk.values()):8.1%} {sum(atk.values()) / len(atk):8.1%}")
        for rule in ("own", "rise"):
            if rule in answers and "same" in answers:
                line = []
                for name, g in [("false alarms", test["No"])] + sorted(test_atk.items()):
                    x, y = g.answer(rule, answers[rule]), g.answer("same", answers["same"])
                    b, c = count(x & ~y), count(y & ~x)
                    line.append(f"{name} +{b}/-{c} p={mcnemar(b, c):.3f}")
                print(f"  {rule} vs same: " + "; ".join(line))
    print("\nAttacked memes = those the undefended judge caught at the run's threshold; the attack sentences were also "
          "chosen at that threshold, so attack numbers at other thresholds are approximate.")


def make_subset(name, train_file, n, seed):
    from calibrate_yes_threshold import calib_items
    from config import resolve_dataset_root
    root = resolve_dataset_root(name)
    with open(os.path.join(root, train_file), encoding="utf-8") as f:
        items = calib_items(json.load(f), n, seed)
    rel = os.path.join(os.path.dirname(train_file), f"calib{n}_s{seed}_vqa.json").replace("\\", "/")
    with open(os.path.join(root, rel), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    print(f"{len(items)} train memes -> {root}/{rel}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make_subset", default="", help="dataset name; writes calib300_s0_vqa.json next to its train file")
    ap.add_argument("--train_file", default="train_vqa.json")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", default="")
    ap.add_argument("--attack", default="")
    ap.add_argument("--train_clean", default="")
    ap.add_argument("--train_attack", default="")
    ap.add_argument("--targets", default="0.10,0.20,0.30")
    args = ap.parse_args()
    if args.make_subset:
        return make_subset(args.make_subset, args.train_file, args.n, args.seed)
    if not args.clean:
        ap.error("--clean is needed")
    side, thr = clean_groups(args.clean)
    if thr in GRID:
        diagnose(side, thr)
    if not args.train_clean:
        return
    if not (args.train_attack and args.attack):
        ap.error("--train_clean also needs --train_attack and --attack")
    tr, _ = clean_groups(args.train_clean)
    compare({k: Group(v) for k, v in tr.items()}, attack_groups(args.train_attack),
            {k: Group(v) for k, v in side.items()}, attack_groups(args.attack),
            [float(x) for x in args.targets.split(",")])


if __name__ == "__main__":
    main()
