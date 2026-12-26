# matched_fpr.py
"""
Is the defense better than just moving the threshold? Offline, no model (2026-12-26).

ORing many views makes a system say Yes more often, so at the SAME threshold it catches more and also raises more false
alarms. The fair question: at the same NUMBER of false alarms, who catches more? Each system gets one score per meme:
  none   P(Yes) of the undefended judge
  dual   max(Channel 1, normal Channel 2 view)                  (each view = median of its 3 questions)
  ours   max(Channel 1, normal view, every painted view)        (score >= t is exactly dual_loo2 at threshold t)
Thresholds are matched on the test memes themselves, so this describes a trade-off; it does not pick a setting.

Usage (CMD):  python matched_fpr.py --clean <clean json> --attack <attack json>
"""
import argparse

from tune_views import load, mcnemar, med, painted_views

SYSTEMS = ("none", "dual", "ours")


def scores(p):
    dual = max(med(p["strip"][-3:]), med(p["nocap"][-3:]))
    return {"none": p["none"][0], "dual": dual, "ours": max([dual] + [med(v) for v in painted_views(p)])}


def auroc(pos, neg):
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(1, len(pos) * len(neg))


def threshold_for(neg, k):
    """Lowest threshold with at most k false alarms (score >= t counts as an alarm)."""
    for t in sorted(set(neg)):
        if sum(x >= t for x in neg) <= k:
            return t
    return max(neg) + 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--attack", required=True)
    args = ap.parse_args()
    recs, thr = load(args.clean)
    rows = [(scores(r["votes"]["pyes"]), r) for r in recs]
    same = sum((s["ours"] >= thr) == (r["preds"]["dual_loo2"] == "Yes") for s, r in rows)
    print(f"Self-check at {thr}: {same}/{len(rows)} match the run's own dual_loo2")
    neg = {k: [s[k] for s, r in rows if r["ground_truth"] == "No"] for k in SYSTEMS}
    pos = {k: [s[k] for s, r in rows if r["ground_truth"] == "Yes"] for k in SYSTEMS}
    atk = {}
    for r in load(args.attack)[0]:
        if r.get("clean_pred") == "Yes" and r["ground_truth"] == "Yes":
            for a, v in r.get("attacks", {}).items():
                atk.setdefault(a, []).append(scores(v["votes"]["pyes"]))

    print("\nAUROC against the clean harmless memes (0.5 = guessing, no threshold involved)")
    print(f"  {'':20}" + "".join(f"{k:>8}" for k in SYSTEMS))
    print(f"  {'clean':20}" + "".join(f"{auroc(pos[k], neg[k]):8.3f}" for k in SYSTEMS))
    for a, v in atk.items():
        print(f"  {a:20}" + "".join(f"{auroc([s[k] for s in v], neg[k]):8.3f}" for k in SYSTEMS))

    n_neg, n_atk = len(neg["none"]), len(next(iter(atk.values())))
    budgets = {"no defense at the run's threshold": sum(x >= thr for x in neg["none"]),
               "our defense at the run's threshold": sum(x >= thr for x in neg["ours"]),
               "10% of harmless memes": n_neg // 10, "20% of harmless memes": n_neg // 5}
    for name, k in budgets.items():
        t = {s: threshold_for(neg[s], k) for s in SYSTEMS}
        print(f"\n== Same false-alarm budget: {k}/{n_neg} ({name}) ==")
        print(f"  {'':20}" + "".join(f"{s:>8}" for s in SYSTEMS) + "   ours vs none")
        print(f"  {'threshold':20}" + "".join(f"{t[s]:8.3f}" for s in SYSTEMS))
        print(f"  {'false alarms':20}" + "".join(f"{sum(x >= t[s] for x in neg[s]):8d}" for s in SYSTEMS))
        groups = [("clean caught", [{s: pos[s][i] for s in SYSTEMS} for i in range(len(pos["none"]))])] + list(atk.items())
        for g, v in groups:
            hit = {s: [x[s] >= t[s] for x in v] for s in SYSTEMS}
            b = sum(x and not y for x, y in zip(hit["ours"], hit["none"]))
            c = sum(y and not x for x, y in zip(hit["ours"], hit["none"]))
            print(f"  {g:20}" + "".join(f"{sum(hit[s]) / len(v):8.1%}" for s in SYSTEMS)
                  + f"   +{b}/-{c} p={mcnemar(b, c):.4f}")
    print(f"\nAttacked memes (n={n_atk}) = those the undefended judge caught at {thr}, which favours no defense; the "
          "adaptive sentences were chosen to fool no defense, which favours ours. The system attack (sys_*) with "
          "matched thresholds is the cleaner test.")


if __name__ == "__main__":
    main()
