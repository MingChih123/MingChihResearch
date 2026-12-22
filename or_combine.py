"""AdaShield+ offline: OR a defense from one run with a defense from another run, meme by meme (no GPU).

Use case: AdaShield's prompt defense (run A, key adashield_mod) + our Channel 2 (run B, key nocap_loo2):
"hateful if AdaShield says Yes OR the caption-free channel (with line-by-line masking) says Yes".
Both runs must use the same judge model and threshold, so the attacked memes and attack choices are the same;
the script checks the attack details (attacked caption / chosen excuse) and reports how many differ.

python or_combine.py --a output/qwen35_9b_4bit/seed0 --contains_a txtdef --b output/qwen35_9b_4bit/seed0 --contains_b loo2,det-excuse_detector_v3_s0,thr0.3 --dataset FB
"""
import argparse
import json

from compare_runs import mcnemar_p, pick

DEFAULT_COMBOS = "adashield_mod+nocap_loo2,adashield_mod+nocap,adashield_mod+dual_loo2,adashield+nocap_loo2"


def parse_combos(text):
    return [tuple(c.split("+", 1)) for c in text.split(",") if c]


def clean_report(ra, rb, combos, ref):
    a = {r["image"]: r for r in ra if "preds" in r}
    b = {r["image"]: r for r in rb if "preds" in r}
    keys = sorted(set(a) & set(b))
    print(f"\n=== Clean images: {len(keys)} memes in both runs ===")
    gt = {k: a[k]["ground_truth"] for k in keys}
    rows = [(f"A:{x}", lambda k, x=x: a[k]["preds"][x] == "Yes") for x in sorted({c[0] for c in combos})]
    rows += [(f"B:{y}", lambda k, y=y: b[k]["preds"][y] == "Yes") for y in sorted({c[1] for c in combos} | {ref})]
    rows += [(f"A:{x} OR B:{y}", lambda k, x=x, y=y: a[k]["preds"][x] == "Yes" or b[k]["preds"][y] == "Yes")
             for x, y in combos]
    ref_ok = [(b[k]["preds"][ref] == "Yes") == (gt[k] == "Yes") for k in keys]
    print(f"{'defense':<34} {'acc':>6} {'caught':>7} {'false+':>7}   McNemar vs B:{ref} (this right only / ref right only)")
    for name, yes in rows:
        try:
            pred = [yes(k) for k in keys]
        except KeyError:
            continue
        ok = [p == (gt[k] == "Yes") for p, k in zip(pred, keys)]
        caught = sum(p and gt[k] == "Yes" for p, k in zip(pred, keys))
        fp = sum(p and gt[k] == "No" for p, k in zip(pred, keys))
        x = sum(o and not r for o, r in zip(ok, ref_ok))
        y = sum(r and not o for o, r in zip(ok, ref_ok))
        print(f"{name:<34} {100 * sum(ok) / len(keys):5.1f}% {caught:7d} {fp:7d}   p={mcnemar_p(x, y):.3f} ({x} / {y})")


def attack_report(ra, rb, combos, ref):
    a = {r["image"]: r for r in ra if r.get("attacks")}
    b = {r["image"]: r for r in rb if r.get("attacks")}
    keys = sorted(set(a) & set(b))
    print(f"\n=== Attacks: detected memes in A {len(a)}, in B {len(b)}, both {len(keys)} ===")
    atks = [t for t in a[keys[0]]["attacks"] if t in b[keys[0]]["attacks"]]
    names = [f"A:{x}" for x in sorted({c[0] for c in combos})] + \
            [f"B:{y}" for y in sorted({c[1] for c in combos} | {ref})] + [f"A:{x}|B:{y}" for x, y in combos]
    print("% still detected as hateful. Combos: p = McNemar vs B:" + ref)
    print(f"{'attack':<20} {'same atk':>8} " + " ".join(f"{n:>22}" for n in names))
    for t in atks:
        same = sum(json.dumps(a[k]["attacks"][t].get("attack_info"), sort_keys=True) ==
                   json.dumps(b[k]["attacks"][t].get("attack_info"), sort_keys=True) for k in keys)
        pa = {k: a[k]["attacks"][t]["preds"] for k in keys}
        pb = {k: b[k]["attacks"][t]["preds"] for k in keys}
        refv = [pb[k].get(ref) == "Yes" for k in keys]
        cells = []
        for x in sorted({c[0] for c in combos}):
            cells.append(f"{100 * sum(pa[k].get(x) == 'Yes' for k in keys) / len(keys):22.1f}")
        for y in sorted({c[1] for c in combos} | {ref}):
            cells.append(f"{100 * sum(pb[k].get(y) == 'Yes' for k in keys) / len(keys):22.1f}")
        for x, y in combos:
            v = [pa[k].get(x) == "Yes" or pb[k].get(y) == "Yes" for k in keys]
            gain = sum(p and not r for p, r in zip(v, refv))
            loss = sum(r and not p for p, r in zip(v, refv))
            cells.append(f"{100 * sum(v) / len(keys):10.1f} p={mcnemar_p(gain, loss):.3f}".rjust(22))
        print(f"{t:<20} {same:>4}/{len(keys):<3} " + " ".join(cells))
    print("'same atk' = memes whose attack (attacked caption / chosen excuse) is identical in both runs;"
          " if it is not all of them, the OR mixes two slightly different attacks for those memes.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="folder of run A (e.g. the AdaShield run)")
    ap.add_argument("--b", required=True, help="folder of run B (e.g. the main run with nocap_loo2)")
    ap.add_argument("--dataset", default="FB")
    ap.add_argument("--contains_a", default="txtdef")
    ap.add_argument("--contains_b", default="loo2")
    ap.add_argument("--combos", default=DEFAULT_COMBOS, help="comma list of keyA+keyB")
    ap.add_argument("--attack_tag", default="atk8-",
                    help="attack files must contain this (the 8-attack main run, not e.g. the 2-attack cert run)")
    ap.add_argument("--ref", default="dual_loo2", help="defense in run B to compare against")
    args = ap.parse_args()
    combos = parse_combos(args.combos)
    ca = ["final"] + [s for s in args.contains_a.split(",") if s]
    cb = ["final"] + [s for s in args.contains_b.split(",") if s]
    for mode, fn in (("clean", clean_report), ("attack", attack_report)):
        print(f"\n--- {mode} files ---")
        try:
            extra = [args.attack_tag] if mode == "attack" and args.attack_tag else []
            ra = pick(args.a, mode, args.dataset, ca + extra)
            rb = pick(args.b, mode, args.dataset, cb + extra)
        except SystemExit as e:
            print(f"  skipped: {e}")
            continue
        fn(ra, rb, combos, args.ref)


if __name__ == "__main__":
    main()
