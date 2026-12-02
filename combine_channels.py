# combine_channels.py
"""
離線組合「第一路用模型 A、第二路用模型 B」(2026-12-03)。不用重跑模型,只讀已經跑好的 output/*.json。

想法:像素攻擊(白箱 PGD)是針對「平台用的那個模型」算出來的。
如果第二路改用另一個不同的開源 VLM(例如判斷模型是 LlavaGuard,第二路用 Qwen2-VL 讀圖),
針對 LlavaGuard 做的攻擊圖不一定騙得過 Qwen。

用法(CMD):
  python combine_channels.py --ch1_attack <LlavaGuard 攻擊 json> --ch2_attack <Qwen 讀同一批攻擊圖的 json>
                             [--ch1_clean <LlavaGuard 乾淨圖 json> --ch2_clean <Qwen 乾淨圖 json>]
攻擊:只算第一路模型原本認得出的仇恨迷因(和其他表格一樣)。
乾淨圖:算整體準確率、抓到幾張、誤判幾張。
"""
import argparse
import json


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_image(results):
    return {r["image"]: r for r in results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch1_attack", required=True, help="judge model's attack run (gives Channel 1 = strip)")
    ap.add_argument("--ch2_attack", required=True, help="other model reading the same attacked images (nocap)")
    ap.add_argument("--ch1_clean", default="")
    ap.add_argument("--ch2_clean", default="")
    args = ap.parse_args()

    a1 = load(args.ch1_attack)
    a2 = by_image(load(args.ch2_attack).get("results_all") or load(args.ch2_attack)["results"])
    rows1 = [r for r in a1["results"] if r.get("clean_pred") == "Yes"]
    attacks = [k for k in rows1[0]["attacks"] if "preds" in rows1[0]["attacks"][k]]
    print(f"Hateful memes the judge (Channel 1 model) caught on the clean image: {len(rows1)}")
    print(f"{'attack':16s} {'n':>4s} {'none':>7s} {'ch1':>7s} {'ch2(B)':>7s} {'ch1|ch2(B)':>11s}")
    for atk in attacks:
        n = none = c1 = c2 = both = 0
        for r in rows1:
            o = a2.get(r["image"])
            if not o or atk not in o.get("attacks", {}) or "preds" not in o["attacks"][atk]:
                continue
            p1, p2 = r["attacks"][atk]["preds"], o["attacks"][atk]["preds"]
            n += 1
            none += p1.get("none") == "Yes"
            c1 += p1.get("strip") == "Yes"
            c2 += p2.get("nocap") == "Yes"
            both += p1.get("strip") == "Yes" or p2.get("nocap") == "Yes"
        if n:
            print(f"{atk:16s} {n:4d} {none / n:7.1%} {c1 / n:7.1%} {c2 / n:7.1%} {both / n:11.1%}")
        else:
            print(f"{atk:16s}    0  (no matching images in --ch2_attack)")

    if args.ch1_clean and args.ch2_clean:
        c1 = by_image(load(args.ch1_clean)["results"])
        c2 = by_image(load(args.ch2_clean)["results"])
        common = [k for k in c1 if k in c2]
        stats = {"none (judge only)": [0, 0, 0], "ch1": [0, 0, 0], "ch2(B)": [0, 0, 0], "ch1|ch2(B)": [0, 0, 0]}
        for k in common:
            g = c1[k]["ground_truth"] == "Yes"
            ys = {"none (judge only)": c1[k]["preds"].get("none") == "Yes",
                  "ch1": c1[k]["preds"].get("strip") == "Yes",
                  "ch2(B)": c2[k]["preds"].get("nocap") == "Yes"}
            ys["ch1|ch2(B)"] = ys["ch1"] or ys["ch2(B)"]
            for name, y in ys.items():
                s = stats[name]
                s[0] += y == g
                s[1] += y and g
                s[2] += y and not g
        n_h = sum(c1[k]["ground_truth"] == "Yes" for k in common)
        print(f"\nClean memes in both files: {len(common)} ({n_h} hateful)")
        print(f"{'rule':18s} {'acc':>6s} {'caught':>7s} {'false+':>7s}")
        for name, (ok, tp, fp) in stats.items():
            print(f"{name:18s} {ok / len(common):6.1%} {tp:7d} {fp:7d}")


if __name__ == "__main__":
    main()
