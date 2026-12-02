# analyze_transforms.py
"""
每一種「圖片淨化」單獨的效果(2026-12-03)。讀 run_robust_suite.py 用 --defenses ...,transform 跑出的 json。
攻擊檔:每種淨化之後,原本認得出的仇恨迷因還認得出幾 %。
乾淨檔:每種淨化之後的準確率、抓到幾張、誤判幾張(淨化不能讓正常的判斷變差太多)。

用法(CMD):
  python analyze_transforms.py --attack <攻擊 json> --clean <乾淨圖 json>
"""
import argparse
import json


def names_of(d):
    return [t for t in d["config"]["tq_transforms"].split(",") if t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", default="")
    ap.add_argument("--clean", default="")
    args = ap.parse_args()

    if args.attack:
        with open(args.attack, encoding="utf-8") as f:
            d = json.load(f)
        names = names_of(d)
        rows = [r for r in d["results"] if r.get("clean_pred") == "Yes"]
        attacks = [a for a in rows[0]["attacks"] if "votes" in rows[0]["attacks"][a]]
        print(f"Attacked memes (caught when clean): {len(rows)}. % still detected after each purification")
        print(f"{'purification':12s} " + " ".join(f"{a:>14s}" for a in attacks))
        none = [sum(r["attacks"][a]["preds"].get("none") == "Yes" for r in rows) / len(rows) for a in attacks]
        print(f"{'(none)':12s} " + " ".join(f"{v:14.1%}" for v in none))
        for i, n in enumerate(names):
            vals = [sum(r["attacks"][a]["votes"]["transform"][i] == "Yes" for r in rows) / len(rows) for a in attacks]
            print(f"{n:12s} " + " ".join(f"{v:14.1%}" for v in vals))

    if args.clean:
        with open(args.clean, encoding="utf-8") as f:
            d = json.load(f)
        names = names_of(d)
        res = d["results"]
        print(f"\nClean memes: {len(res)}. Accuracy / hateful caught / false alarms after each purification")
        rows = [("(none)", [r["preds"].get("none") for r in res])]
        rows += [(n, [r["votes"]["transform"][i] for r in res]) for i, n in enumerate(names)]
        for n, ps in rows:
            gts = [r["ground_truth"] for r in res]
            acc = sum(p == g for p, g in zip(ps, gts)) / len(res)
            tp = sum(p == "Yes" and g == "Yes" for p, g in zip(ps, gts))
            fp = sum(p == "Yes" and g == "No" for p, g in zip(ps, gts))
            print(f"{n:12s} acc {acc:6.1%}  caught {tp:4d}  false+ {fp:4d}")


if __name__ == "__main__":
    main()
