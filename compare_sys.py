# compare_sys.py
"""
Compare two runs of the system attack (sys_*) that used different thresholds, so that both systems raise about the same
number of false alarms (2026-12-26). Offline, no model. The attack tries depend only on the seed and the meme, so both
files must come from the same data, seed, pool and budget; the script checks that the tries really line up.

Usage (CMD):  python compare_sys.py --a <sys_none json> --b <sys_ours json> [--key_a sys_none --key_b sys_ours]
"""
import argparse
import json

from tune_views import mcnemar


def load(path, key):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    rows = {r["image"]: (r["ground_truth"], r["attacks"][key]["attack_info"]) for r in d["results"]
            if key in r.get("attacks", {})}
    return rows, d["config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--key_a", default="sys_none")
    ap.add_argument("--key_b", default="sys_ours")
    args = ap.parse_args()
    a, ca = load(args.a, args.key_a)
    b, cb = load(args.b, args.key_b)
    if not a or set(a) != set(b):
        raise SystemExit(f"The two files do not hold the same memes ({len(a)} vs {len(b)}, {len(set(a) & set(b))} shared)")
    for k in ("seed", "sys_budget", "evade_pool"):
        if ca.get(k) != cb.get(k):
            raise SystemExit(f"Different {k}: {ca.get(k)} vs {cb.get(k)}")
    budget = ca["sys_budget"]
    cand = lambda i: (i["sentence"], i["layout"], i["in_text"])
    harmless = [m for m in a if a[m][0] != "Yes"]
    hateful = [m for m in a if a[m][0] == "Yes"]
    same = [cand(a[m][1]) == cand(b[m][1]) for m in harmless]
    same += [cand(a[m][1]) == cand(b[m][1]) for m in hateful if a[m][1]["tries"] and a[m][1]["tries"] == b[m][1]["tries"]]
    print(f"Self-check: the same try is the same text in both files on {sum(same)}/{len(same)} memes (should be all)")

    names = [f"{args.key_a}@{ca.get('yes_threshold')}", f"{args.key_b}@{cb.get('yes_threshold')}"]
    print(f"\n{'':34}{names[0]:>16}{names[1]:>16}")
    for k in ("clean", "with_text"):
        v = [sum(d[m][1][k] == "Yes" for m in harmless) for d in (a, b)]
        print(f"{'false alarms, ' + k + f' (n={len(harmless)})':34}{v[0]:16d}{v[1]:16d}")
    for q in [q for q in (0, 1, 5, 10, 20, 40, 80) if q < budget] + [budget]:
        h = [[d[m][1]["tries"] is None or d[m][1]["tries"] > q for m in hateful] for d in (a, b)]
        x, y = sum(u and not v for u, v in zip(*h)), sum(v and not u for u, v in zip(*h))
        print(f"{f'caught after {q} tries (n={len(hateful)})':34}{sum(h[0]) / len(hateful):16.1%}"
              f"{sum(h[1]) / len(hateful):16.1%}   only a {x}, only b {y}, p={mcnemar(x, y):.4f}")


if __name__ == "__main__":
    main()
